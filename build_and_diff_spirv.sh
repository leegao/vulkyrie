#!/usr/bin/env bash
# ==============================================================================
# build_and_diff_spirv.sh
#
# Builds the clean-room ARM Mali Valhall compiler (mali-valhall-opt) and, when
# present, the x86-64 r55p0 oracle harness (mali_r55p0_pass_runner) and the
# ARM64 Bionic r54p3 oracle harness (mali_r54p3_arm64_runner), then runs a
# side-by-side instruction & opcode histogram diff on any SPIR-V binary (.spv)
# or directory of SPIR-V binaries.
#
# Usage:
#   ./build_and_diff_spirv.sh <shader.spv> [vertex|fragment|compute|auto]
#   ./build_and_diff_spirv.sh --bisect <shader.spv> [vertex|fragment|compute|auto]
#   ./build_and_diff_spirv.sh --dir <spirv_directory>
#   ./build_and_diff_spirv.sh --build-only
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Point the r55p0 oracle runner at the bundled libMali-Gxx_r55p0-00rel0.so.
# The runner (oracles/mali_r55p0_pass_runner.cpp) honors $MALI_R55P0_SO first,
# so exporting it here pins the library to the copy shipped in this repo.
R55P0_SO="${SCRIPT_DIR}/oracles/mali_offline_compiler/graphics/libMali-Gxx_r55p0-00rel0.so"
if [[ -r "${R55P0_SO}" ]]; then
    export MALI_R55P0_SO="${R55P0_SO}"
fi

# Locate source root (supports running from repo root, parent dir, or output dir)
if [[ -f "${SCRIPT_DIR}/CMakeLists.txt" && -d "${SCRIPT_DIR}/src" ]]; then
    REPO_ROOT="${SCRIPT_DIR}"
elif [[ -f "${SCRIPT_DIR}/mali-llvm/CMakeLists.txt" ]]; then
    REPO_ROOT="${SCRIPT_DIR}/mali-llvm"
elif [[ -f "${SCRIPT_DIR}/../../../../work_b4/mali_valhall_compiler/mali-llvm/CMakeLists.txt" ]]; then
    REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../../work_b4/mali_valhall_compiler/mali-llvm" && pwd)"
elif [[ -f "${SCRIPT_DIR}/../../../work/mali-llvm_extracted/mali-llvm/CMakeLists.txt" ]]; then
    REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../work/mali-llvm_extracted/mali-llvm" && pwd)"
else
    echo "[ERROR] Cannot locate mali-llvm source root (CMakeLists.txt + src/)." >&2
    exit 1
fi

BUILD_DIR="${REPO_ROOT}/build"
OPT_BIN="${REPO_ROOT}/mali-valhall-opt"
BISECT_BIN="${REPO_ROOT}/mali-pass-bisect"

echo "======================================================================"
echo " [1/2] Ensuring mali-valhall-opt & mali-pass-bisect are built (${REPO_ROOT})"
echo "======================================================================"
if [[ "${1:-}" == "--build-only" || ! -x "${OPT_BIN}" || "${REPO_ROOT}/src/ValhallMachinePasses.cpp" -nt "${OPT_BIN}" ]]; then
    if command -v cmake >/dev/null 2>&1; then
        mkdir -p "${BUILD_DIR}"
        cmake -S "${REPO_ROOT}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release >/dev/null
        cmake --build "${BUILD_DIR}" -j"$(nproc 2>/dev/null || echo 4)"
        cp "${BUILD_DIR}/mali-valhall-opt" "${OPT_BIN}"
        [[ -x "${BUILD_DIR}/mali-pass-bisect" ]] && cp "${BUILD_DIR}/mali-pass-bisect" "${BISECT_BIN}" || true
    elif [[ -f "${REPO_ROOT}/Makefile" ]]; then
        make -C "${REPO_ROOT}" -j"$(nproc 2>/dev/null || echo 4)"
    else
        LLVM21_DIR="${LLVM21_DIR:-${REPO_ROOT}/../third_party/prebuilts/llvm-21}"
        g++ -O2 -std=c++17 -Wall -Wextra -I"${REPO_ROOT}/include" -I"${REPO_ROOT}/include/mali" -I"${REPO_ROOT}/include/valhall" -I"${REPO_ROOT}/include/cmpbe" -isystem "${LLVM21_DIR}/include" "${REPO_ROOT}/src/"*.cpp "${REPO_ROOT}/tools/mali_valhall_opt.cpp" -Wl,--start-group "${LLVM21_DIR}/lib/"*.a -Wl,--end-group -ldl -lpthread -lm -o "${OPT_BIN}"
    fi
    echo "  -> Built ${OPT_BIN} from source."
else
    echo "  -> ${OPT_BIN} is up-to-date."
fi

if [[ -f "${REPO_ROOT}/tools/mali_pass_bisect.cpp" && ( ! -x "${BISECT_BIN}" || "${REPO_ROOT}/tools/mali_pass_bisect.cpp" -nt "${BISECT_BIN}" ) ]]; then
    g++ -O2 -std=c++17 -Wall "${REPO_ROOT}/tools/mali_pass_bisect.cpp" -o "${BISECT_BIN}"
    echo "  -> Built ${BISECT_BIN} from source."
fi

# Build or locate optional r55p0 and r54p3 reference oracle binaries
ORACLES_DIR=""
if [[ -d "${SCRIPT_DIR}/oracles" ]]; then
    ORACLES_DIR="${SCRIPT_DIR}/oracles"
elif [[ -d "${REPO_ROOT}/../oracles" ]]; then
    ORACLES_DIR="${REPO_ROOT}/../oracles"
fi

if [[ -n "${ORACLES_DIR}" && ( ! -x "${ORACLES_DIR}/mali_r55p0_pass_runner" || ! -x "${ORACLES_DIR}/mali_r54p3_arm64_runner" ) ]]; then
    if [[ -f "${ORACLES_DIR}/Makefile" ]]; then
        make -C "${ORACLES_DIR}" -j2 >/dev/null 2>&1 || true
    fi
fi

R55_BIN=""
for cand in \
    "${SCRIPT_DIR}/mali_r55p0_pass_runner" \
    "${SCRIPT_DIR}/oracles/mali_r55p0_pass_runner" \
    "${REPO_ROOT}/oracles/mali_r55p0_pass_runner" \
    "${SCRIPT_DIR}/../../../artifacts/file_generation/ttl=63d/output/mali_r55p0_pass_runner"; do
    if [[ -x "${cand}" ]]; then
        R55_BIN="$(cd "$(dirname "${cand}")" && pwd)/$(basename "${cand}")"
        break
    fi
done

R54_BIN=""
for cand in \
    "${SCRIPT_DIR}/mali_r54p3_arm64_runner" \
    "${SCRIPT_DIR}/oracles/mali_r54p3_arm64_runner" \
    "${REPO_ROOT}/oracles/mali_r54p3_arm64_runner" \
    "${SCRIPT_DIR}/../../../artifacts/file_generation/ttl=63d/output/mali_r54p3_arm64_runner"; do
    if [[ -x "${cand}" ]]; then
        R54_BIN="$(cd "$(dirname "${cand}")" && pwd)/$(basename "${cand}")"
        break
    fi
done

if [[ "${1:-}" == "--build-only" ]]; then
    echo "======================================================================"
    echo " Build complete (--build-only specified)."
    echo "======================================================================"
    exit 0
fi

if [[ "${1:-}" == "--bisect" ]]; then
    shift
    if [[ $# -lt 1 ]]; then
        echo "Usage: $0 --bisect <shader.spv> [vertex|fragment|compute]" >&2
        exit 1
    fi
    SPV_FILE="$1"
    STG_ARG="${2:-frag}"
    exec "${BISECT_BIN}" --spirv "${SPV_FILE}" --stage "${STG_ARG}" --opt-bin "${OPT_BIN}" --r55-bin "${R55_BIN}"
fi

if [[ $# -lt 1 ]]; then
    echo "Usage:"
    echo "  $0 <shader.spv> [vertex|fragment|compute|auto]"
    echo "  $0 --dir <spirv_dir>"
    echo "  $0 --build-only"
    exit 0
fi

python3 - "${OPT_BIN}" "${R55_BIN}" "${R54_BIN}" "$@" <<'PYEOF'
import os, sys, struct, subprocess, re
from collections import Counter

opt_bin = sys.argv[1]
r55_bin = sys.argv[2]
r54_bin = sys.argv[3]
args = sys.argv[4:]

def detect_stage(spv_path):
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
    return "fragment"

def parse_oracle_isa(stdout_text):
    insts = []
    hist = Counter()
    for line in stdout_text.splitlines():
        m = re.match(r"^\s*\d+\s+\[0x[0-9a-fA-F]+\]\s+([0-9a-fA-F]{16})\s+([A-Za-z0-9_.]+)\s*(.*)$", line)
        if m:
            word_hex, full_mnem, rest = m.group(1), m.group(2), m.group(3)
            root = full_mnem.split(".")[0]
            hist[root] += 1
            insts.append((word_hex, full_mnem, rest.strip()))
    return insts, hist

def parse_vm_isa(stdout_text):
    insts = []
    hist = Counter()
    for line in stdout_text.splitlines():
        m = re.search(r"/\*\s*0x([0-9a-fA-F]{16})\s*\*/\s+([A-Za-z0-9_.]+)\s*(.*)$", line)
        if m:
            word_hex, full_mnem, rest = m.group(1), m.group(2), m.group(3)
            root = full_mnem.split(".")[0]
            hist[root] += 1
            insts.append((word_hex, full_mnem, rest.strip()))
    return insts, hist

def diff_single(spv_path, stage_arg="auto"):
    stg = detect_stage(spv_path) if stage_arg == "auto" else stage_arg
    print("=" * 78)
    print(f" [2/2] SHADER: {os.path.basename(spv_path)} ({os.path.getsize(spv_path)} bytes) | STAGE: {stg}")
    print("=" * 78)

    p_vm55 = subprocess.run([opt_bin, "--spirv", spv_path, "--stage", stg, "--reference-r55p0"],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")
    vm55_insts, vm55_hist = parse_vm_isa(p_vm55.stdout)

    p_vm54 = subprocess.run([opt_bin, "--spirv", spv_path, "--stage", stg, "--reference-r54p3"],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")
    vm54_insts, vm54_hist = parse_vm_isa(p_vm54.stdout)

    r55_insts, r55_hist = [], Counter()
    if r55_bin and os.path.exists(r55_bin):
        p_r55 = subprocess.run([r55_bin, "--spirv", spv_path, "--stage", stg, "--emit", "isa-objc"],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")
        r55_insts, r55_hist = parse_oracle_isa(p_r55.stdout)

    r54_insts, r54_hist = [], Counter()
    if r54_bin and os.path.exists(r54_bin):
        p_r54 = subprocess.run([r54_bin, "--spirv", spv_path, "--stage", stg],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")
        r54_insts, r54_hist = parse_oracle_isa(p_r54.stdout)

    print(f"  - r55p0 Oracle (libMali-Gxx_r55p0)      : {len(r55_insts):4d} instructions")
    print(f"  - mali-valhall-opt (--reference-r55p0)  : {len(vm55_insts):4d} instructions (delta = {len(vm55_insts) - len(r55_insts):+d})")
    if r54_insts:
        print(f"  - r54p3 Oracle (libGLES_mali.so arm64)  : {len(r54_insts):4d} instructions")
    print(f"  - mali-valhall-opt (--reference-r54p3)  : {len(vm54_insts):4d} instructions")

    print("\n--- Opcode Histogram Comparison (r55p0 Oracle vs mali-valhall-opt --reference-r55p0) ---")
    print(f"  {'Opcode Root':<18} | {'r55p0 Oracle':>12} | {'mali-valhall-opt':>16} | {'Delta':>7}")
    print("  " + "-" * 62)
    for k in sorted(set(r55_hist) | set(vm55_hist)):
        c1 = r55_hist.get(k, 0)
        c2 = vm55_hist.get(k, 0)
        mark = "==" if c1 == c2 else f"{c2 - c1:+d}"
        print(f"  {k:<18} | {c1:12d} | {c2:16d} | {mark:>7}")

    print("\n--- Side-by-Side Disassembled Instruction Listing (First 45 Instructions) ---")
    print(f"  {'Idx':>3} | {'r55p0 Reference Oracle':<38} | {'mali-valhall-opt (--reference-r55p0)':<38}")
    print("  " + "-" * 86)
    max_n = min(45, max(len(r55_insts), len(vm55_insts)))
    for i in range(max_n):
        s1 = f"{r55_insts[i][1]} {r55_insts[i][2]}"[:38] if i < len(r55_insts) else "<end>"
        s2 = f"{vm55_insts[i][1]} {vm55_insts[i][2]}"[:38] if i < len(vm55_insts) else "<end>"
        print(f"  {i:3d} | {s1:<38} | {s2:<38}")

if args[0] == "--dir" and len(args) >= 2:
    spv_dir = args[1]
    files = sorted(os.path.join(spv_dir, f) for f in os.listdir(spv_dir) if f.endswith(".spv"))
    exact = 0
    near5 = 0
    print(f"Evaluating {len(files)} SPIR-V shaders in {spv_dir}...")
    print(f"{'Shader':<30} | {'Stage':<8} | {'r55p0':>6} | {'VM(r55)':>7} | {'VM(r54)':>7} | {'Delta':>6}")
    print("-" * 76)
    for fp in files:
        stg = detect_stage(fp)
        p_r55 = subprocess.run([r55_bin, "--spirv", fp, "--stage", stg, "--emit", "isa-objc"],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace") if (r55_bin and os.path.exists(r55_bin)) else None
        r55_i = parse_oracle_isa(p_r55.stdout)[0] if p_r55 else []
        p_vm55 = subprocess.run([opt_bin, "--spirv", fp, "--stage", stg, "--reference-r55p0"],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")
        vm55_i = parse_vm_isa(p_vm55.stdout)[0]
        p_vm54 = subprocess.run([opt_bin, "--spirv", fp, "--stage", stg, "--reference-r54p3"],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")
        vm54_i = parse_vm_isa(p_vm54.stdout)[0]
        d = len(vm55_i) - len(r55_i)
        if d == 0: exact += 1
        if abs(d) <= 5: near5 += 1
        print(f"{os.path.basename(fp):<30} | {stg:<8} | {len(r55_i):6d} | {len(vm55_i):7d} | {len(vm54_i):7d} | {d:+6d}")
    print("-" * 76)
    print(f"Total: {len(files)} | Exact Count Match: {exact} | Within +/-5 Instructions: {near5}")
else:
    stg_arg = args[1] if len(args) >= 2 else "auto"
    diff_single(args[0], stg_arg)
PYEOF