"""SPIR-V shader shrinking via third_party/prebuilts/spirv-tools/spirv-reduce."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
from typing import Optional

from .runners import CompilerPaths, detect_spirv_stage


@dataclass
class ShrinkResult:
    """Outcome of running spirv-reduce on a diverging shader."""

    ok: bool
    input_path: str
    output_path: str
    orig_bytes: int
    reduced_bytes: int
    error: str = ""

    @property
    def reduction_pct(self) -> float:
        if self.orig_bytes <= 0:
            return 0.0
        return max(0.0, 100.0 * (1.0 - self.reduced_bytes / self.orig_bytes))


def locate_spirv_tools(repo_root: str) -> Optional[Path]:
    """Return path to third_party/prebuilts/spirv-tools containing spirv-reduce."""
    cand = Path(repo_root).resolve() / "third_party" / "prebuilts" / "spirv-tools"
    if (cand / "spirv-reduce").is_file():
        return cand
    return None


def shrink_diverging_shader(
    repo_root: str,
    paths: CompilerPaths,
    spv_path: str,
    output_path: str,
    target_pass: Optional[str] = None,
    stage: str = "auto",
    step_limit: int = 80,
    timeout_sec: int = 120,
) -> ShrinkResult:
    """Shrink a diverging SPIR-V shader using spirv-reduce while preserving divergence.

    The interestingness test checks that:
      1. The candidate shader passes spirv-val (or is accepted by both compilers),
      2. Both ddk_google_r54p3_compiler and mali-valhall-opt compile it cleanly (rc == 0),
      3. The divergence still reproduces (nonzero IED at target_pass if given, or
         nonzero final ISA IED otherwise).
    """
    orig_bytes = os.path.getsize(spv_path) if os.path.exists(spv_path) else 0
    spv_tools = locate_spirv_tools(repo_root)
    if not spv_tools:
        return ShrinkResult(False, spv_path, output_path, orig_bytes, orig_bytes, "third_party/prebuilts/spirv-tools/spirv-reduce not found")
    if not paths.r54_oracle or not paths.mali_llvm:
        return ShrinkResult(False, spv_path, output_path, orig_bytes, orig_bytes, "Both ddk_google_r54p3_compiler and mali-valhall-opt are required")

    resolved_stage = detect_spirv_stage(spv_path) if stage == "auto" else stage
    spirv_reduce = str(spv_tools / "spirv-reduce")
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="spv_shrink_") as tmpdir:
        test_script = Path(tmpdir) / "interesting.py"
        target_arg = repr(target_pass) if target_pass else "None"
        test_script.write_text(
            f"""#!/usr/bin/env python3
import sys
sys.path.insert(0, {repr(str(Path(repo_root).resolve()))})
from tools.diff_spirv.runners import CompilerPaths, run_mali_llvm, run_r54_oracle
from tools.diff_spirv.ied import align_ied
from tools.diff_spirv.waterfall import check_single_pass_divergence

cand = sys.argv[1]
paths = CompilerPaths(r54_oracle={repr(paths.r54_oracle)}, mali_llvm={repr(paths.mali_llvm)})
target_pass = {target_arg}
stage = {repr(resolved_stage)}

if target_pass:
    div = check_single_pass_divergence(paths, cand, target_pass, stage=stage, timeout_sec=10)
    sys.exit(0 if (div is not None and div.ied > 0.0) else 1)

r54 = run_r54_oracle(paths.r54_oracle, cand, stage=stage, timeout_sec=10, include_mbs2=False)
if not r54.ok:
    sys.exit(1)
vm = run_mali_llvm(paths.mali_llvm, cand, stage=stage, reference="r54p3", timeout_sec=10)
if not vm.ok:
    sys.exit(1)
aln = align_ied(r54.insts, vm.insts, keep_rows=False)
sys.exit(0 if aln.ied > 0.0 else 1)
""",
            encoding="utf-8",
        )
        os.chmod(test_script, os.stat(test_script).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

        cmd = [
            spirv_reduce,
            f"--step-limit={step_limit}",
            "-o", str(out_p),
            spv_path,
            "--",
            sys.executable,
            str(test_script),
        ]
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                errors="replace",
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            if out_p.exists() and out_p.stat().st_size > 0:
                return ShrinkResult(True, spv_path, str(out_p), orig_bytes, out_p.stat().st_size, "partial (timeout)")
            shutil.copy2(spv_path, out_p)
            return ShrinkResult(False, spv_path, str(out_p), orig_bytes, orig_bytes, f"timeout ({timeout_sec}s)")

        if out_p.exists() and out_p.stat().st_size > 0:
            return ShrinkResult(True, spv_path, str(out_p), orig_bytes, out_p.stat().st_size)

        shutil.copy2(spv_path, out_p)
        err_msg = proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else f"rc={proc.returncode}"
        return ShrinkResult(False, spv_path, str(out_p), orig_bytes, orig_bytes, err_msg)
