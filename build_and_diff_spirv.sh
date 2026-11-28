#!/usr/bin/env bash
# build_and_diff_spirv.sh
#
# Builds mali-valhall-opt (and optional oracle runners when present) via CMake,
# then delegates 3-way SPIR-V comparison (ddk r54p3 vs libMali r55p0 vs mali-llvm),
# IED scoring, sideband execution context comparison, and multi-layer bisection
# to tools/diff_spirv/cli.py.
#
# Usage:
#   ./build_and_diff_spirv.sh <shader.spv> [vertex|fragment|compute|auto]
#   ./build_and_diff_spirv.sh --bisect <shader.spv> [--pass <name>]
#   ./build_and_diff_spirv.sh --dir <spirv_directory> [--json-out report.json]
#   ./build_and_diff_spirv.sh --tar <spirv.tar.xz> --sample 200 --seed 42
#   ./build_and_diff_spirv.sh --build-only
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -f "${SCRIPT_DIR}/CMakeLists.txt" && -d "${SCRIPT_DIR}/mali-llvm" ]]; then
    TOP_ROOT="${SCRIPT_DIR}"
    MALI_ROOT="${SCRIPT_DIR}/mali-llvm"
elif [[ -f "${SCRIPT_DIR}/CMakeLists.txt" && -d "${SCRIPT_DIR}/src" ]]; then
    MALI_ROOT="${SCRIPT_DIR}"
    TOP_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
else
    echo "[ERROR] Cannot locate repository root (CMakeLists.txt + mali-llvm/)." >&2
    exit 1
fi

BUILD_DIR="${TOP_ROOT}/build"
OPT_BIN="${BUILD_DIR}/mali-llvm/mali-valhall-opt"

if [[ "${1:-}" == "--build-only" || ! -x "${OPT_BIN}" || "${MALI_ROOT}/src/ValhallMachinePasses.cpp" -nt "${OPT_BIN}" ]]; then
    if command -v cmake >/dev/null 2>&1; then
        cmake -S "${TOP_ROOT}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release >/dev/null
        cmake --build "${BUILD_DIR}" --target mali-valhall-opt mali-pass-bisect -j"$(nproc 2>/dev/null || echo 4)"
    else
        LLVM21_DIR="${LLVM21_DIR:-${TOP_ROOT}/third_party/prebuilts/llvm-21}"
        mkdir -p "$(dirname "${OPT_BIN}")"
        g++ -O2 -std=c++17 -Wall -Wextra \
            -I"${MALI_ROOT}/include" -I"${MALI_ROOT}/include/mali" \
            -I"${MALI_ROOT}/include/valhall" -I"${MALI_ROOT}/include/cmpbe" \
            -isystem "${LLVM21_DIR}/include" \
            "${MALI_ROOT}/src/"*.cpp "${MALI_ROOT}/tools/mali_valhall_opt.cpp" \
            -Wl,--start-group "${LLVM21_DIR}/lib/"*.a -Wl,--end-group \
            -ldl -lpthread -lm -o "${OPT_BIN}"
    fi
fi

if [[ "${1:-}" == "--build-only" ]]; then
    echo "Build complete: ${OPT_BIN}"
    exit 0
fi

PYTHONPATH="${TOP_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
    exec python3 -m tools.diff_spirv.cli --repo-root "${TOP_ROOT}" --opt-bin "${OPT_BIN}" "$@"