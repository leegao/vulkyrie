"""Multi-layer pipeline bisection comparing lifted DDK r54p3 vs mali-llvm.

Parses structured [BISECT:<LAYER>] telemetry emitted by:
  - ddk_google_r54p3_compiler --emit bisect
  - mali-valhall-opt --reference-r54p3 --emit-bisect

Aligns matching passes across LIR, LIR2LLVM, NEWPM, MIR, and OBJC layers,
pinpoints the earliest divergence at each layer, supports --pass and --stop-at
IR drill-downs, and provides parallel batch bisection sweeps over directories
or sampled .tar.xz corpora.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import random
import re
import subprocess
import tarfile
import tempfile
from typing import Dict, List, Optional, Tuple

from .runners import CompilerPaths, _build_r54_env, _map_stage_for_r54, detect_spirv_stage


@dataclass
class BisectStep:
    """Single pass checkpoint in a compiler's bisect trace."""

    layer: str  # LIR, LIR2LLVM, NEWPM, NEWPM_EXIT, MIR, OBJC
    pass_name: str
    step: Optional[int] = None
    bbs: int = 0
    insts: int = 0
    hist: Dict[str, int] = field(default_factory=dict)


@dataclass
class LayerDivergence:
    """Summary of where r54p3 and mali-llvm first diverge within one pipeline layer."""

    layer: str
    matched_steps: int
    first_div_pass: Optional[str]
    r54_bbs: int
    vm_bbs: int
    r54_insts: int
    vm_insts: int
    r54_hist: Dict[str, int] = field(default_factory=dict)
    vm_hist: Dict[str, int] = field(default_factory=dict)
    rows: List[Tuple[str, Optional[BisectStep], Optional[BisectStep]]] = field(default_factory=list)
    first_div_row_idx: Optional[int] = None


@dataclass
class BisectShaderRecord:
    """Compact per-shader bisection result for batch corpus attribution."""

    shader: str
    stage: str
    r54_ok: bool
    vm_ok: bool
    r54_rc: int
    vm_rc: int
    vm_last_pass: Optional[str] = None
    vm_error: str = ""
    first_div_by_layer: Dict[str, Optional[str]] = field(default_factory=dict)
    counts_by_layer: Dict[str, Dict[str, int]] = field(default_factory=dict)


_BISECT_LINE_RE = re.compile(
    r"^\[BISECT:([A-Z0-9_]+)\]\s*(?:step=(\d+)\s+)?pass=([^\s]+)\s+bbs=(\d+)\s+insts=(\d+)(?:\s+hist=(.*))?$"
)
_OBJC_LINE_RE = re.compile(
    r"^\[BISECT:OBJC\]\s+clauses=(\d+)\s+instrs=(\d+)\s+bytes=(\d+)\s+hist=\{(.*)\}$"
)


def _parse_hist(raw: Optional[str]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    if not raw:
        return out
    for part in raw.strip().split(","):
        part = part.strip()
        if ":" in part:
            k, v = part.rsplit(":", 1)
            try:
                out[k.strip()] = int(v.strip())
            except ValueError:
                pass
    return out


def parse_bisect_trace(stdout_text: str) -> List[BisectStep]:
    """Parse all [BISECT:*] lines from oracle or mali-valhall-opt stdout."""
    steps: List[BisectStep] = []
    for line in stdout_text.splitlines():
        line = line.strip()
        m = _BISECT_LINE_RE.match(line)
        if m:
            layer = m.group(1)
            if layer == "NEWPM_EXIT":
                layer = "NEWPM"
            steps.append(
                BisectStep(
                    layer=layer,
                    step=int(m.group(2)) if m.group(2) is not None else None,
                    pass_name=m.group(3),
                    bbs=int(m.group(4)),
                    insts=int(m.group(5)),
                    hist=_parse_hist(m.group(6)),
                )
            )
            continue
        m_obj = _OBJC_LINE_RE.match(line)
        if m_obj:
            steps.append(
                BisectStep(
                    layer="OBJC",
                    pass_name="OBJC",
                    bbs=int(m_obj.group(1)),
                    insts=int(m_obj.group(2)),
                    hist=_parse_hist(m_obj.group(4)),
                )
            )
    return steps


_BISECT_PASS_ALIASES: Dict[str, str] = {
    "simplifycfg": "malisimplifycfg",
    "simplifycfgpass": "malisimplifycfg",
    "dce": "dcepass",
    "gvn": "gvnpass",
    "adce": "adcepass",
    "slpvectorizer": "slpvectorizerpass",
    "loopunroll": "loopunrollpass",
    "isel": "valhalldagtodagisel",
    "valhallglobaloutputmodifiers": "valhallpropagateoutputmodifiers",
    "valhallglobalinputmodifiers": "valhallpropagateinputmodifiers",
    "valhallscp": "valhallsmallconstantpropagation",
    "valhallgcp": "valhallglobalconstprop",
    "valhallinstrpatcher": "valhallinstructionpatcher",
    "maliidvsvariantpass": "maliidvsvariants",
    "malisinkeosintrinsics": "malisinkeosintrinsics",
    "maliexpandlibcalls": "maliexpandlibcalls",
    "malilatesimplifycfg": "malilatesimplifycfg",
    "maliloopschedule": "maliloopschedule",
}


def _norm_pass_name(name: str) -> str:
    raw = name.lower().replace("-", "").replace("_", "").replace(":", "").strip()
    return _BISECT_PASS_ALIASES.get(raw, raw)


def last_completed_pass(steps: List[BisectStep]) -> Optional[str]:
    """Return '<LAYER>:<pass>' for the last recorded bisect checkpoint before completion or crash."""
    if not steps:
        return None
    last = steps[-1]
    return f"{last.layer}:{last.pass_name}"


def _lcs_align_steps(
    r54_list: List[BisectStep],
    vm_list: List[BisectStep],
) -> Dict[int, BisectStep]:
    """Align r54p3 bisect checkpoints to mali-llvm checkpoints via LCS on normalized pass names.

    Using LCS rather than greedy occurrence-index matching preserves relative
    pipeline position when mali-llvm executes additional intermediate passes
    (for example, an extra MaliIC invocation before MaliLoadStoreVectorizer).
    """
    n = len(r54_list)
    m = len(vm_list)
    k54 = [_norm_pass_name(s.pass_name) for s in r54_list]
    kvm = [_norm_pass_name(s.pass_name) for s in vm_list]

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        ki = k54[i]
        row_i = dp[i]
        row_next = dp[i + 1]
        for j in range(m - 1, -1, -1):
            if ki == kvm[j]:
                row_i[j] = 1 + row_next[j + 1]
            else:
                a = row_next[j]
                b = row_i[j + 1]
                row_i[j] = a if a >= b else b

    matched: Dict[int, BisectStep] = {}
    i = 0
    j = 0
    while i < n and j < m:
        if k54[i] == kvm[j] and dp[i][j] == 1 + dp[i + 1][j + 1]:
            matched[i] = vm_list[j]
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            i += 1
        else:
            j += 1
    return matched


def compare_bisect_traces(
    r54_steps: List[BisectStep],
    vm_steps: List[BisectStep],
) -> List[LayerDivergence]:
    """Compare r54p3 and mali-llvm bisect traces layer by layer."""
    layers = ["LIR", "LIR2LLVM", "NEWPM", "MIR"]
    results: List[LayerDivergence] = []

    for layer in layers:
        l_r54 = [
            s for s in r54_steps
            if s.layer == layer and not (layer == "LIR" and s.insts == 0 and s.bbs == 0)
        ]
        l_vm = [s for s in vm_steps if s.layer == layer]

        aligned = _lcs_align_steps(l_r54, l_vm)
        rows: List[Tuple[str, Optional[BisectStep], Optional[BisectStep]]] = []
        first_div: Optional[Tuple[int, str, BisectStep, BisectStep]] = None

        for idx, s54 in enumerate(l_r54):
            svm = aligned.get(idx)
            row_idx = len(rows)
            rows.append((s54.pass_name, s54, svm))
            if svm is not None and first_div is None:
                if s54.insts != svm.insts or s54.bbs != svm.bbs:
                    first_div = (row_idx, s54.pass_name, s54, svm)

        if first_div is not None:
            r_idx, pname, s54, svm = first_div
            results.append(
                LayerDivergence(
                    layer=layer,
                    matched_steps=sum(1 for _, a, b in rows if a and b),
                    first_div_pass=pname,
                    r54_bbs=s54.bbs,
                    vm_bbs=svm.bbs,
                    r54_insts=s54.insts,
                    vm_insts=svm.insts,
                    r54_hist=s54.hist,
                    vm_hist=svm.hist,
                    rows=rows,
                    first_div_row_idx=r_idx,
                )
            )
        else:
            last_54 = l_r54[-1] if l_r54 else None
            last_vm = l_vm[-1] if l_vm else None
            results.append(
                LayerDivergence(
                    layer=layer,
                    matched_steps=sum(1 for _, a, b in rows if a and b),
                    first_div_pass=None,
                    r54_bbs=last_54.bbs if last_54 else 0,
                    vm_bbs=last_vm.bbs if last_vm else 0,
                    r54_insts=last_54.insts if last_54 else 0,
                    vm_insts=last_vm.insts if last_vm else 0,
                    r54_hist=last_54.hist if last_54 else {},
                    vm_hist=last_vm.hist if last_vm else {},
                    rows=rows,
                    first_div_row_idx=None,
                )
            )
    return results


def run_stop_at_dump(
    paths: CompilerPaths,
    spv_path: str,
    stop_at_pass: str,
    stage: str = "auto",
    timeout_sec: int = 25,
    max_lines: int = 120,
) -> Tuple[bool, str]:
    """Run ddk_google_r54p3_compiler --stop-at <pass> and return the captured IR dump."""
    if not paths.r54_oracle:
        return False, "[ERROR] ddk_google_r54p3_compiler not found"
    resolved_stage = detect_spirv_stage(spv_path) if stage == "auto" else stage
    try:
        proc = subprocess.run(
            [
                paths.r54_oracle,
                "--spirv", spv_path,
                "--stage", _map_stage_for_r54(resolved_stage),
                "--stop-at", stop_at_pass,
                "--timeout", str(max(5, timeout_sec - 2)),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            env=_build_r54_env(paths.r54_oracle),
            timeout=timeout_sec,
        )
    except subprocess.TimeoutExpired:
        return False, f"[ERROR] --stop-at {stop_at_pass} timed out ({timeout_sec}s)"

    ir_lines = proc.stdout.splitlines()
    out_lines = ir_lines[:max_lines]
    if len(ir_lines) > max_lines:
        out_lines.append(f"  ... ({len(ir_lines) - max_lines} more lines truncated)")
    if not out_lines and proc.stderr.strip():
        out_lines.append(proc.stderr.strip())
    return proc.returncode == 0, "\n".join(out_lines)


def _exec_bisect_pair(
    paths: CompilerPaths,
    spv_path: str,
    stage: str = "auto",
    timeout_sec: int = 25,
) -> Tuple[str, int, int, str, List[BisectStep], List[BisectStep], List[LayerDivergence]]:
    resolved_stage = detect_spirv_stage(spv_path) if stage == "auto" else stage
    r54_rc = -1
    vm_rc = -1
    vm_err = ""
    r54_steps: List[BisectStep] = []
    vm_steps: List[BisectStep] = []

    try:
        p54 = subprocess.run(
            [
                paths.r54_oracle,
                "--spirv", spv_path,
                "--stage", _map_stage_for_r54(resolved_stage),
                "--emit", "bisect",
                "--timeout", str(max(5, timeout_sec - 2)),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            env=_build_r54_env(paths.r54_oracle),
            timeout=timeout_sec,
        )
        r54_rc = p54.returncode
        r54_steps = parse_bisect_trace(p54.stdout)
    except subprocess.TimeoutExpired:
        r54_rc = -124

    try:
        pvm = subprocess.run(
            [
                paths.mali_llvm,
                "--spirv", spv_path,
                "--stage", resolved_stage,
                "--reference-r54p3",
                "--emit-bisect",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            timeout=timeout_sec,
        )
        vm_rc = pvm.returncode
        vm_steps = parse_bisect_trace(pvm.stdout)
        if vm_rc != 0:
            err_lines = pvm.stderr.strip().splitlines()
            vm_err = err_lines[-1] if err_lines else f"rc={vm_rc}"
    except subprocess.TimeoutExpired:
        vm_rc = -124
        vm_err = f"timeout ({timeout_sec}s)"

    divs = compare_bisect_traces(r54_steps, vm_steps)
    return resolved_stage, r54_rc, vm_rc, vm_err, r54_steps, vm_steps, divs


def run_bisection(
    paths: CompilerPaths,
    spv_path: str,
    stage: str = "auto",
    timeout_sec: int = 25,
    pass_filter: Optional[str] = None,
    stop_at: Optional[str] = None,
) -> Tuple[List[LayerDivergence], str]:
    """Run both ddk_google_r54p3_compiler and mali-valhall-opt in bisect mode and format report."""
    if not paths.r54_oracle or not paths.mali_llvm:
        missing = []
        if not paths.r54_oracle:
            missing.append("ddk_google_r54p3_compiler")
        if not paths.mali_llvm:
            missing.append("mali-valhall-opt")
        return [], f"[ERROR] Bisection requires both compilers; missing: {', '.join(missing)}"

    resolved_stage, r54_rc, vm_rc, vm_err, _, vm_steps, divs = _exec_bisect_pair(
        paths, spv_path, stage=stage, timeout_sec=timeout_sec
    )

    lines: List[str] = []
    lines.append("=" * 84)
    lines.append(f" MULTI-LAYER PIPELINE BISECTION (ddk r54p3 vs mali-llvm) | stage={resolved_stage}")
    lines.append(f" Shader: {spv_path}")
    if vm_rc != 0:
        lines.append(
            f" WARNING: mali-llvm exited rc={vm_rc} after {last_completed_pass(vm_steps) or '<none>'} ({vm_err})"
        )
    if r54_rc != 0:
        lines.append(f" WARNING: ddk_google_r54p3_compiler exited rc={r54_rc}")
    lines.append("=" * 84)
    lines.append(
        f"  {'Layer':<10} | {'Matched':>7} | {'First Divergence Pass':<28} | {'r54 (BB/Inst)':>13} | {'vm (BB/Inst)':>13}"
    )
    lines.append("  " + "-" * 80)
    for d in divs:
        p_label = d.first_div_pass or "<aligned / no matched diff>"
        lines.append(
            f"  {d.layer:<10} | {d.matched_steps:7d} | {p_label:<28} | "
            f"{d.r54_bbs:4d}/{d.r54_insts:<8d} | {d.vm_bbs:4d}/{d.vm_insts:<8d}"
        )

    for d in divs:
        if not d.rows:
            continue
        lines.append(f"\n--- Layer [{d.layer}] Pass-by-Pass Trace ---")
        lines.append(f"  {'Pass':<34} | {'r54p3 BB/Inst':>13} | {'mali-llvm BB/Inst':>17} | {'Delta':>7}")
        lines.append("  " + "-" * 78)
        for row_idx, (pname, s54, svm) in enumerate(d.rows):
            c54 = f"{s54.bbs}/{s54.insts}" if s54 else "-"
            cvm = f"{svm.bbs}/{svm.insts}" if svm else "-"
            if s54 and svm:
                delta = f"{svm.insts - s54.insts:+d}"
                is_first = (
                    row_idx == d.first_div_row_idx
                    if d.first_div_row_idx is not None
                    else pname == d.first_div_pass
                )
                mark = "  <-- FIRST DIV" if is_first else ""
            else:
                delta = "n/a"
                mark = ""
            lines.append(f"  {pname:<34} | {c54:>13} | {cvm:>17} | {delta:>7}{mark}")

    if pass_filter:
        p_ir = subprocess.run(
            [
                paths.r54_oracle,
                "--spirv", spv_path,
                "--stage", _map_stage_for_r54(resolved_stage),
                "--emit", "all",
                "--pass", pass_filter,
                "--timeout", str(max(5, timeout_sec - 2)),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            env=_build_r54_env(paths.r54_oracle),
            timeout=timeout_sec,
        )
        lines.append(f"\n--- r54p3 Oracle IR Drill-Down (--pass {pass_filter}) ---")
        ir_lines = p_ir.stdout.splitlines()
        lines.extend(ir_lines[:80])
        if len(ir_lines) > 80:
            lines.append(f"  ... ({len(ir_lines) - 80} more lines truncated)")

        p_vm_ir = subprocess.run(
            [
                paths.mali_llvm,
                "--spirv", spv_path,
                "--stage", resolved_stage,
                "--reference-r54p3",
                "--emit", "all",
                "--pass", pass_filter,
                "--debug-attribution",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            timeout=timeout_sec,
        )
        lines.append(f"\n--- mali-llvm IR Drill-Down (--pass {pass_filter}) ---")
        vm_ir_lines = p_vm_ir.stdout.splitlines()
        lines.extend(vm_ir_lines[:80])
        if len(vm_ir_lines) > 80:
            lines.append(f"  ... ({len(vm_ir_lines) - 80} more lines truncated)")

    if stop_at:
        _, dump_txt = run_stop_at_dump(
            paths, spv_path, stop_at_pass=stop_at, stage=resolved_stage, timeout_sec=timeout_sec
        )
        lines.append(f"\n--- r54p3 Oracle Early-Stop IR (--stop-at {stop_at}) ---")
        lines.append(dump_txt)

        p_vm_stop = subprocess.run(
            [
                paths.mali_llvm,
                "--spirv", spv_path,
                "--stage", resolved_stage,
                "--reference-r54p3",
                "--emit", "all",
                "--stop-at", stop_at,
                "--debug-attribution",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            timeout=timeout_sec,
        )
        lines.append(f"\n--- mali-llvm Early-Stop IR (--stop-at {stop_at}) ---")
        vm_stop_lines = p_vm_stop.stdout.splitlines()
        lines.extend(vm_stop_lines[:120])
        if len(vm_stop_lines) > 120:
            lines.append(f"  ... ({len(vm_stop_lines) - 120} more lines truncated)")

    return divs, "\n".join(lines)


def _bisect_one_shader(paths: CompilerPaths, spv_path: str, timeout_sec: int) -> BisectShaderRecord:
    resolved_stage, r54_rc, vm_rc, vm_err, _, vm_steps, divs = _exec_bisect_pair(
        paths, spv_path, stage="auto", timeout_sec=timeout_sec
    )
    first_div: Dict[str, Optional[str]] = {}
    counts: Dict[str, Dict[str, int]] = {}
    for d in divs:
        first_div[d.layer] = d.first_div_pass
        counts[d.layer] = {
            "matched": d.matched_steps,
            "r54_bbs": d.r54_bbs,
            "vm_bbs": d.vm_bbs,
            "r54_insts": d.r54_insts,
            "vm_insts": d.vm_insts,
        }
    return BisectShaderRecord(
        shader=os.path.basename(spv_path),
        stage=resolved_stage,
        r54_ok=(r54_rc == 0),
        vm_ok=(vm_rc == 0),
        r54_rc=r54_rc,
        vm_rc=vm_rc,
        vm_last_pass=last_completed_pass(vm_steps),
        vm_error=vm_err,
        first_div_by_layer=first_div,
        counts_by_layer=counts,
    )


def format_bisect_sweep_summary(records: List[BisectShaderRecord]) -> str:
    """Render an aggregated pass-attribution table across a batch bisection sweep."""
    total = len(records)
    both_ok = [r for r in records if r.r54_ok and r.vm_ok]
    crashed = [r for r in records if not r.vm_ok]

    lines: List[str] = []
    lines.append("=" * 90)
    lines.append(f" BATCH PIPELINE BISECTION SUMMARY (N={total} shaders)")
    lines.append("=" * 90)
    lines.append(f"  r54p3 succeeded          : {sum(1 for r in records if r.r54_ok)} / {total}")
    lines.append(f"  mali-llvm succeeded      : {sum(1 for r in records if r.vm_ok)} / {total}")
    lines.append(f"  Both succeeded (aligned) : {len(both_ok)} / {total}")
    lines.append(f"  mali-llvm failed/crashed : {len(crashed)} / {total}")

    if crashed:
        crash_passes = Counter(r.vm_last_pass or "<before first bisect>" for r in crashed)
        lines.append("\n--- mali-llvm Crash Attribution (Last Completed Pass Before Failure) ---")
        for pname, cnt in crash_passes.most_common():
            lines.append(f"  {pname:<38} : {cnt:4d}")

    for layer in ("LIR", "LIR2LLVM", "NEWPM", "MIR"):
        ctr = Counter(
            r.first_div_by_layer.get(layer) or "<aligned/unmatched>"
            for r in both_ok
        )
        lines.append(f"\n--- First Divergence Pass Attribution: [{layer}] (N={len(both_ok)}) ---")
        for pname, cnt in ctr.most_common(10):
            pct = 100.0 * cnt / len(both_ok) if both_ok else 0.0
            lines.append(f"  {pname:<38} : {cnt:4d} ({pct:5.1f}%)")

    return "\n".join(lines)


def run_bisect_sweep(
    paths: CompilerPaths,
    spv_files: List[str],
    jobs: int = 4,
    timeout_sec: int = 25,
    json_out: Optional[str] = None,
) -> Tuple[List[BisectShaderRecord], str]:
    """Run parallel multi-layer bisection across a list of SPIR-V files."""
    if not paths.r54_oracle or not paths.mali_llvm:
        return [], "[ERROR] Batch bisection requires both ddk_google_r54p3_compiler and mali-valhall-opt"

    records: List[BisectShaderRecord] = []
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        futs = {pool.submit(_bisect_one_shader, paths, p, timeout_sec): p for p in spv_files}
        for fut in as_completed(futs):
            records.append(fut.result())

    records.sort(key=lambda r: r.shader)
    report = format_bisect_sweep_summary(records)

    if json_out:
        out_path = Path(json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "total": len(records),
            "both_ok": sum(1 for r in records if r.r54_ok and r.vm_ok),
            "vm_failed": sum(1 for r in records if not r.vm_ok),
            "records": [asdict(r) for r in records],
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return records, report


def run_bisect_tar_sweep(
    paths: CompilerPaths,
    tar_path: str,
    sample_size: int = 200,
    seed: int = 42,
    jobs: int = 4,
    timeout_sec: int = 25,
    json_out: Optional[str] = None,
    keep_extracted_dir: Optional[str] = None,
) -> Tuple[List[BisectShaderRecord], str]:
    """Deterministically sample N .spv files from a .tar.xz corpus and run batch bisection."""
    with tarfile.open(tar_path, "r:*") as tf:
        spv_members = [m for m in tf.getmembers() if m.isfile() and m.name.endswith(".spv")]
        spv_members.sort(key=lambda m: m.name)
        rng = random.Random(seed)
        chosen = (
            spv_members
            if sample_size <= 0 or sample_size >= len(spv_members)
            else rng.sample(spv_members, sample_size)
        )
        chosen.sort(key=lambda m: m.name)

        if keep_extracted_dir:
            out_dir = Path(keep_extracted_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            extracted: List[str] = []
            for m in chosen:
                dst = out_dir / Path(m.name).name
                with tf.extractfile(m) as src:
                    if src is not None:
                        dst.write_bytes(src.read())
                        extracted.append(str(dst))
            return run_bisect_sweep(paths, extracted, jobs=jobs, timeout_sec=timeout_sec, json_out=json_out)

        with tempfile.TemporaryDirectory(prefix="diff_spirv_bisect_") as tmpdir:
            extracted = []
            for m in chosen:
                dst = Path(tmpdir) / Path(m.name).name
                with tf.extractfile(m) as src:
                    if src is not None:
                        dst.write_bytes(src.read())
                        extracted.append(str(dst))
            return run_bisect_sweep(paths, extracted, jobs=jobs, timeout_sec=timeout_sec, json_out=json_out)
