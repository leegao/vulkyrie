"""Subprocess runners and binary discovery for the 3-way Valhall compiler comparison."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import struct
import subprocess
import time
from typing import Dict, List, Optional

from .disasm_norm import ValhallInst, parse_mali_llvm_disasm, parse_oracle_disasm
from .sideband import (
    SidebandContext,
    parse_mali_llvm_sideband,
    parse_mbs2_c_struct,
)


@dataclass
class CompilerPaths:
    """Resolved paths to the three compiler binaries."""

    r54_oracle: Optional[str] = None
    r55_oracle: Optional[str] = None
    mali_llvm: Optional[str] = None
    r55_lib_dir: Optional[str] = None


@dataclass
class CompilerRunResult:
    """Result of compiling a single SPIR-V shader with one compiler."""

    compiler: str
    ok: bool
    returncode: int
    stage: str
    insts: List[ValhallInst]
    sideband: SidebandContext
    raw_stdout: str
    raw_stderr: str
    elapsed_ms: float
    error: str = ""


def detect_spirv_stage(spv_path: str) -> str:
    """Inspect OpEntryPoint in a SPIR-V binary and return its stage name."""
    try:
        data = Path(spv_path).read_bytes()
    except OSError:
        return "fragment"
    if len(data) < 20 or len(data) % 4 != 0:
        return "fragment"
    words = struct.unpack(f"<{len(data) // 4}I", data)
    idx = 5
    stage_map = {
        0: "vertex",
        1: "tessellation_control",
        2: "tessellation_evaluation",
        3: "geometry",
        4: "fragment",
        5: "compute",
    }
    while idx < len(words):
        w0 = words[idx]
        wc = w0 >> 16
        op = w0 & 0xFFFF
        if wc == 0:
            break
        if op == 15 and wc >= 2:  # OpEntryPoint
            return stage_map.get(words[idx + 1], "fragment")
        idx += wc
    return "fragment"


def _first_executable(candidates: List[Optional[str]]) -> Optional[str]:
    for cand in candidates:
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return os.path.abspath(cand)
    return None


def discover_compilers(
    repo_root: str,
    r54_bin: Optional[str] = None,
    r55_bin: Optional[str] = None,
    opt_bin: Optional[str] = None,
    r55_lib_dir: Optional[str] = None,
) -> CompilerPaths:
    """Locate ddk_google_r54p3_compiler, mali_r55p0_pass_runner, and mali-valhall-opt."""
    root = Path(repo_root).resolve()

    resolved_opt = _first_executable([
        opt_bin,
        os.environ.get("MALI_VALHALL_OPT"),
        str(root / "build" / "mali-llvm" / "mali-valhall-opt"),
        str(root / "mali-llvm" / "build" / "mali-valhall-opt"),
        str(root / "mali-llvm" / "mali-valhall-opt"),
    ])

    resolved_r54 = _first_executable([
        r54_bin,
        os.environ.get("DDK_GOOGLE_R54P3_COMPILER"),
        str(root / "build" / "oracles" / "ddk_google_r54p3_compiler"),
        str(root / "third_party" / "prebuilts" / "oracles" / "ddk_google_r54p3_compiler"),
        str(root / "oracles" / "build" / "ddk_google_r54p3_compiler"),
        str(root / "oracles" / "ddk_google_r54p3_compiler"),
        str(root.parent / "oracle_prebuilt" / "ddk_google_r54p3_compiler"),
    ])

    resolved_r55 = _first_executable([
        r55_bin,
        os.environ.get("MALI_R55P0_RUNNER"),
        str(root / "build" / "oracles" / "mali_r55p0_pass_runner"),
        str(root / "oracles" / "build" / "mali_r55p0_pass_runner"),
        str(root / "oracles" / "mali_r55p0_pass_runner"),
    ])

    resolved_r55_lib_dir = r55_lib_dir or os.environ.get("MALI_R55P0_LIB_DIR")
    if not resolved_r55_lib_dir:
        for cand_dir in [
            root / "oracles",
            root / "oracles" / "mali_offline_compiler" / "graphics",
            root,
            root.parent / "user_uploaded_files" / "ttl=63d" / "user_uploaded",
        ]:
            if (cand_dir / "libMali-Gxx_r55p0-00rel0.so").exists():
                resolved_r55_lib_dir = str(cand_dir.resolve())
                break

    return CompilerPaths(
        r54_oracle=resolved_r54,
        r55_oracle=resolved_r55,
        mali_llvm=resolved_opt,
        r55_lib_dir=resolved_r55_lib_dir,
    )


def _build_r54_env(oracle_bin: str) -> Dict[str, str]:
    """Build environment variables so ddk_google_r54p3_compiler finds guest .so and libmali_jit.so."""
    env = os.environ.copy()
    odir = str(Path(oracle_bin).resolve().parent)

    # Walk up from the oracle binary directory to find ddk/libGLES_mali.so
    ddk_dir: Optional[str] = None
    cur = Path(odir)
    for _ in range(6):
        for sub in ["ddk", "oracles/ddk"]:
            cand = cur / sub / "libGLES_mali.so"
            if cand.exists():
                ddk_dir = str(cur / sub)
                break
        if ddk_dir:
            break
        if cur.parent == cur:
            break
        cur = cur.parent

    ld_parts = [odir]
    if ddk_dir:
        ld_parts.append(ddk_dir)
    prev_ld = env.get("LD_LIBRARY_PATH", "")
    if prev_ld:
        ld_parts.append(prev_ld)
    env["LD_LIBRARY_PATH"] = ":".join(ld_parts)

    libcpp = Path(odir) / "libc++_shared.so"
    if not libcpp.exists() and ddk_dir:
        libcpp = Path(ddk_dir) / "libc++_shared.so"
    driver = Path(odir) / "libGLES_mali.so"
    if not driver.exists() and ddk_dir:
        driver = Path(ddk_dir) / "libGLES_mali.so"
    if not env.get("MALI_AOT_LIBCPP_SO") and libcpp.exists():
        env["MALI_AOT_LIBCPP_SO"] = str(libcpp)
    if not env.get("MALI_AOT_DRIVER_SO") and driver.exists():
        env["MALI_AOT_DRIVER_SO"] = str(driver)
    return env


def _map_stage_for_r54(stage: str) -> str:
    return {
        "tessellation_control": "tesc",
        "tessellation_evaluation": "tese",
        "geometry": "geom",
    }.get(stage, stage)


def run_r54_oracle(
    oracle_bin: str,
    spv_path: str,
    stage: str = "auto",
    timeout_sec: int = 20,
    include_mbs2: bool = True,
) -> CompilerRunResult:
    """Invoke ddk_google_r54p3_compiler and parse normalized ISA + MBS2 sideband context."""
    resolved_stage = detect_spirv_stage(spv_path) if stage == "auto" else stage
    cmd = [
        oracle_bin,
        "--spirv", spv_path,
        "--stage", _map_stage_for_r54(resolved_stage),
        "--emit", "isa",
        "--timeout", str(max(5, timeout_sec - 2)),
    ]
    if include_mbs2:
        cmd.append("--mbs2")

    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            env=_build_r54_env(oracle_bin),
            timeout=timeout_sec,
        )
        elapsed_ms = (time.monotonic() - t0) * 1000.0
    except subprocess.TimeoutExpired:
        return CompilerRunResult(
            compiler="r54p3",
            ok=False,
            returncode=-1,
            stage=resolved_stage,
            insts=[],
            sideband=SidebandContext(compiler="r54p3", stage=resolved_stage),
            raw_stdout="",
            raw_stderr="",
            elapsed_ms=(time.monotonic() - t0) * 1000.0,
            error=f"timeout ({timeout_sec}s)",
        )

    insts = parse_oracle_disasm(proc.stdout)
    sb = parse_mbs2_c_struct(proc.stdout, compiler="r54p3", stage=resolved_stage)
    if sb.inst_count is None and insts:
        sb.inst_count = len(insts)
        sb.code_bytes = len(insts) * 8

    ok = proc.returncode == 0 and len(insts) > 0
    err = "" if ok else (proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else f"rc={proc.returncode}, 0 insts")
    return CompilerRunResult(
        compiler="r54p3",
        ok=ok,
        returncode=proc.returncode,
        stage=resolved_stage,
        insts=insts,
        sideband=sb,
        raw_stdout=proc.stdout,
        raw_stderr=proc.stderr,
        elapsed_ms=elapsed_ms,
        error=err,
    )


def run_r55_oracle(
    runner_bin: str,
    spv_path: str,
    stage: str = "auto",
    timeout_sec: int = 20,
    lib_dir: Optional[str] = None,
) -> CompilerRunResult:
    """Invoke mali_r55p0_pass_runner and parse normalized ISA + MBS2 sideband context."""
    resolved_stage = detect_spirv_stage(spv_path) if stage == "auto" else stage
    env = os.environ.copy()
    if lib_dir:
        prev_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{lib_dir}:{prev_ld}" if prev_ld else lib_dir

    cmd = [runner_bin, "--spirv", spv_path, "--stage", resolved_stage, "--emit", "isa-objc"]
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            env=env,
            timeout=timeout_sec,
        )
        elapsed_ms = (time.monotonic() - t0) * 1000.0
    except subprocess.TimeoutExpired:
        return CompilerRunResult(
            compiler="r55p0",
            ok=False,
            returncode=-1,
            stage=resolved_stage,
            insts=[],
            sideband=SidebandContext(compiler="r55p0", stage=resolved_stage),
            raw_stdout="",
            raw_stderr="",
            elapsed_ms=(time.monotonic() - t0) * 1000.0,
            error=f"timeout ({timeout_sec}s)",
        )

    insts = parse_oracle_disasm(proc.stdout)
    sb = parse_mbs2_c_struct(proc.stdout, compiler="r55p0", stage=resolved_stage)
    if sb.inst_count is None and insts:
        sb.inst_count = len(insts)
        sb.code_bytes = len(insts) * 8

    ok = proc.returncode == 0 and len(insts) > 0
    err = "" if ok else (proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else f"rc={proc.returncode}, 0 insts")
    return CompilerRunResult(
        compiler="r55p0",
        ok=ok,
        returncode=proc.returncode,
        stage=resolved_stage,
        insts=insts,
        sideband=sb,
        raw_stdout=proc.stdout,
        raw_stderr=proc.stderr,
        elapsed_ms=elapsed_ms,
        error=err,
    )


def run_mali_llvm(
    opt_bin: str,
    spv_path: str,
    stage: str = "auto",
    reference: str = "r54p3",
    timeout_sec: int = 20,
    emit_bisect: bool = False,
) -> CompilerRunResult:
    """Invoke mali-valhall-opt and parse normalized ISA + sideband execution context."""
    resolved_stage = detect_spirv_stage(spv_path) if stage == "auto" else stage
    ref_flag = "--reference-r54p3" if reference == "r54p3" else "--reference-r55p0"
    cmd = [opt_bin, "--spirv", spv_path, "--stage", resolved_stage, ref_flag]
    if emit_bisect:
        cmd.append("--emit-bisect")

    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            timeout=timeout_sec,
        )
        elapsed_ms = (time.monotonic() - t0) * 1000.0
    except subprocess.TimeoutExpired:
        return CompilerRunResult(
            compiler="mali-llvm",
            ok=False,
            returncode=-1,
            stage=resolved_stage,
            insts=[],
            sideband=SidebandContext(compiler="mali-llvm", stage=resolved_stage),
            raw_stdout="",
            raw_stderr="",
            elapsed_ms=(time.monotonic() - t0) * 1000.0,
            error=f"timeout ({timeout_sec}s)",
        )

    insts = parse_mali_llvm_disasm(proc.stdout)
    sb = parse_mali_llvm_sideband(proc.stdout, stage=resolved_stage)
    if sb.inst_count is None and insts:
        sb.inst_count = len(insts)
        sb.code_bytes = len(insts) * 8

    ok = proc.returncode == 0 and len(insts) > 0
    err = "" if ok else (proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else f"rc={proc.returncode}, 0 insts")
    return CompilerRunResult(
        compiler="mali-llvm",
        ok=ok,
        returncode=proc.returncode,
        stage=resolved_stage,
        insts=insts,
        sideband=sb,
        raw_stdout=proc.stdout,
        raw_stderr=proc.stderr,
        elapsed_ms=elapsed_ms,
        error=err,
    )
