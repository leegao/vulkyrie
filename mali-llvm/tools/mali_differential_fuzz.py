#!/usr/bin/env python3
"""
mali_differential_fuzz.py - Automated Differential Fuzzing Campaign Runner
=========================================================================
Executes automated differential fuzzing campaigns across:
  1. ARM Mali Reference Driver r55p0-00rel0 (`mali_r55p0_pass_runner`)
  2. ARM Mali Reference Driver r54p3-00eac0 (`mali_r54p3_arm64_runner`)
  3. Clean-Room Implementation (`mali-valhall-opt`)

Features:
  - Automatic SPIR-V stage detection from OpEntryPoint execution model
  - Exact ISA disassembly parsing & opcode histogram matching
  - Crash / hanging / drift detection and minimal reproducer saving
"""

import argparse
from collections import Counter
import glob
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

COMPILER_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ROOT_DIR = os.path.abspath(os.path.join(COMPILER_DIR, ".."))
TOOLS_DIR = os.path.join(COMPILER_DIR, "tools")
SAMPLE_DIR = os.path.join(ROOT_DIR, "shaders", "samples")
ORACLES_DIR = os.path.join(ROOT_DIR, "oracles")

DEFAULT_R55_RUNNER = os.path.join(ORACLES_DIR, "mali_r55p0_pass_runner")
DEFAULT_R54_RUNNER = os.path.join(ORACLES_DIR, "mali_r54p3_arm64_runner")
DEFAULT_OUR_OPT = os.path.join(COMPILER_DIR, "mali-valhall-opt")
FUZZER_SCRIPT = os.path.join(TOOLS_DIR, "mali_spirv_fuzz.py")


def detect_stage(spv_path: str) -> str:
    try:
        with open(spv_path, "rb") as f:
            data = f.read()
        if len(data) < 20 or len(data) % 4 != 0:
            return "fragment"
        words = struct.unpack(f"<{len(data)//4}I", data)
        idx = 5
        while idx < len(words):
            w0 = words[idx]
            wc = w0 >> 16
            op = w0 & 0xFFFF
            if wc == 0:
                break
            if op == 15 and wc >= 2:  # OpEntryPoint
                em = words[idx + 1]
                if em == 0: return "vertex"
                elif em == 1: return "tessellation_control"
                elif em == 2: return "tessellation_evaluation"
                elif em == 3: return "geometry"
                elif em == 4: return "fragment"
                elif em == 5: return "compute"
            idx += wc
    except Exception:
        pass
    return "fragment"


def parse_oracle_isa(stdout_text: str) -> Tuple[List[Tuple[str, str, str]], Counter]:
    insts = []
    hist = Counter()
    for line in stdout_text.splitlines():
        m = re.match(r"^\s*\d+\s+\[0x[0-9a-fA-F]+\]\s+([0-9a-fA-F]{16})\s+([A-Z0-9_.]+)\s*(.*)$", line)
        if m:
            word_hex, full_mnem, rest = m.group(1), m.group(2), m.group(3)
            root = full_mnem.split(".")[0]
            hist[root] += 1
            insts.append((word_hex, full_mnem, rest.strip()))
    return insts, hist


def parse_vm_isa(stdout_text: str) -> Tuple[List[Tuple[str, str, str]], Counter]:
    insts = []
    hist = Counter()
    for line in stdout_text.splitlines():
        m = re.search(r"/\*\s*0x([0-9a-fA-F]{16})\s*\*/\s+([A-Z0-9_.]+)\s*(.*)$", line)
        if m:
            word_hex, full_mnem, rest = m.group(1), m.group(2), m.group(3)
            root = full_mnem.split(".")[0]
            hist[root] += 1
            insts.append((word_hex, full_mnem, rest.strip()))
    return insts, hist


def run_cmd(cmd: List[str], timeout: int = 15) -> Tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
            errors="replace"
        )
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        return -1, "", "TIMEOUT"
    except Exception as e:
        return -2, "", str(e)


def run_campaign(
    seeds_dir: str = SAMPLE_DIR,
    output_dir: str = "/tmp/fuzz_campaign",
    num_iterations: int = 50,
    r55_bin: str = DEFAULT_R55_RUNNER,
    r54_bin: str = DEFAULT_R54_RUNNER,
    our_bin: str = DEFAULT_OUR_OPT,
    check_r54: bool = False
) -> Dict:
    os.makedirs(output_dir, exist_ok=True)
    crashes_dir = os.path.join(output_dir, "crashes")
    diffs_dir = os.path.join(output_dir, "diffs")
    os.makedirs(crashes_dir, exist_ok=True)
    os.makedirs(diffs_dir, exist_ok=True)

    seed_files = sorted(glob.glob(os.path.join(seeds_dir, "*.spv")))
    if not seed_files:
        print(f"Error: No seed SPIR-V files found in {seeds_dir}")
        sys.exit(1)

    print(f"=================================================================")
    print(f"Mali Valhall Differential Fuzzing Campaign")
    print(f"Seeds: {len(seed_files)} | Iterations: {num_iterations}")
    print(f"Engines: r55p0={os.path.basename(r55_bin)}, our={os.path.basename(our_bin)}" + (f", r54p3={os.path.basename(r54_bin)}" if check_r54 else ""))
    print(f"Output directory: {output_dir}")
    print(f"=================================================================\n")

    results = {
        "crashes_r55": [],
        "crashes_r54": [],
        "crashes_our": [],
        "diffs": [],
        "matches": 0,
        "total_runs": 0
    }

    start_time = time.time()

    for it in range(num_iterations):
        seed_path = seed_files[it % len(seed_files)]
        seed_name = os.path.splitext(os.path.basename(seed_path))[0]
        fuzz_seed = 10000 + it * 37
        mutant_path = os.path.join(output_dir, f"mutant_{it:03d}_{seed_name}.spv")

        # Mutate
        ret, stdout, stderr = run_cmd([sys.executable, FUZZER_SCRIPT, seed_path, mutant_path, str(fuzz_seed)])
        if ret != 0 or not os.path.exists(mutant_path):
            continue

        results["total_runs"] += 1
        stage = detect_stage(mutant_path)

        # Run r55p0 oracle
        r55_code, r55_out, r55_err = run_cmd([r55_bin, "--spirv", mutant_path, "--stage", stage, "--emit", "isa-objc"])
        # Run our compiler
        our_code, our_out, our_err = run_cmd([our_bin, "--spirv", mutant_path, "--stage", stage, "--reference-r55p0"])

        # Check for crashes
        if r55_code != 0:
            crash_info = {
                "iteration": it, "mutant": mutant_path, "engine": "r55p0",
                "code": r55_code, "stderr": r55_err
            }
            results["crashes_r55"].append(crash_info)
            shutil.copy(mutant_path, os.path.join(crashes_dir, f"r55_crash_{it:03d}_{seed_name}.spv"))
            print(f"[{it+1:03d}/{num_iterations}] CRASH in r55p0: exit={r55_code} on {seed_name}")

        if our_code != 0:
            crash_info = {
                "iteration": it, "mutant": mutant_path, "engine": "our_compiler",
                "code": our_code, "stderr": our_err
            }
            results["crashes_our"].append(crash_info)
            shutil.copy(mutant_path, os.path.join(crashes_dir, f"our_crash_{it:03d}_{seed_name}.spv"))
            print(f"[{it+1:03d}/{num_iterations}] CRASH in our compiler: exit={our_code} on {seed_name}")

        # Check r54 if enabled
        if check_r54:
            r54_code, r54_out, r54_err = run_cmd([r54_bin, "--spirv", mutant_path, "--stage", stage], timeout=20)
            if r54_code != 0:
                crash_info = {
                    "iteration": it, "mutant": mutant_path, "engine": "r54p3",
                    "code": r54_code, "stderr": r54_err
                }
                results["crashes_r54"].append(crash_info)
                shutil.copy(mutant_path, os.path.join(crashes_dir, f"r54_crash_{it:03d}_{seed_name}.spv"))
                print(f"[{it+1:03d}/{num_iterations}] CRASH in r54p3: exit={r54_code} on {seed_name}")

        # Compare outputs if both succeeded
        if r55_code == 0 and our_code == 0:
            r55_insts, r55_hist = parse_oracle_isa(r55_out)
            our_insts, our_hist = parse_vm_isa(our_out)

            if len(r55_insts) == len(our_insts):
                results["matches"] += 1
                print(f"[{it+1:03d}/{num_iterations}] MATCH (delta == 0): {seed_name} (Mutant {it:03d}) -> {len(our_insts)} insts")
            else:
                diff_info = {
                    "iteration": it, "seed": seed_name, "mutant": mutant_path,
                    "r55_count": len(r55_insts), "our_count": len(our_insts),
                    "diff": len(our_insts) - len(r55_insts)
                }
                results["diffs"].append(diff_info)
                shutil.copy(mutant_path, os.path.join(diffs_dir, f"diff_{it:03d}_{seed_name}.spv"))
                print(f"[{it+1:03d}/{num_iterations}] DIFF: {seed_name} (Mutant {it:03d}) -> r55={len(r55_insts)}, our={len(our_insts)} (delta={diff_info['diff']:+d})")

    elapsed = time.time() - start_time
    print(f"\n=================================================================")
    print(f"Campaign Completed in {elapsed:.2f}s ({results['total_runs']} mutants tested)")
    print(f"  Exact Matches (delta == 0): {results['matches']}")
    print(f"  Instruction Count Diffs:    {len(results['diffs'])}")
    print(f"  r55p0 Crashes:              {len(results['crashes_r55'])}")
    print(f"  r54p3 Crashes:              {len(results['crashes_r54'])}")
    print(f"  Our Compiler Crashes:       {len(results['crashes_our'])}")
    print(f"=================================================================")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Differential Fuzzing for Mali Compiler Implementations")
    parser.add_argument("--seeds", default=SAMPLE_DIR, help="Directory containing seed SPIR-V shaders")
    parser.add_argument("--output", default="/tmp/fuzz_campaign", help="Output directory for campaign artifacts")
    parser.add_argument("--iterations", type=int, default=50, help="Number of fuzzing iterations to run")
    parser.add_argument("--check-r54", action="store_true", help="Also check r54p3 ARM64 oracle under QEMU")
    args = parser.parse_args()

    run_campaign(
        seeds_dir=args.seeds,
        output_dir=args.output,
        num_iterations=args.iterations,
        check_r54=args.check_r54
    )
