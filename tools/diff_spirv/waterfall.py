"""First-divergence waterfall harness comparing ddk_google_r54p3_compiler and mali-llvm.

Walks matched passes in pipeline order (LIR2LLVM -> NewPM -> Valhall MIR -> Final ISA),
extracts intermediate IR in a single canonical disassembly format, stops at the
first pass where canonical IR diverges (IED > 0 or BB mismatch), and presents a
side-by-side diff with debug-mode mali-llvm instruction attribution.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import statistics
import subprocess
from typing import Dict, List, Optional, Sequence, Tuple

from .ir.canonical import CanonicalProgram, format_canonical_disasm, parse_all_passes_dump, parse_pass_dump
from .ir.edit_distance import IRAlignmentResult, align_canonical_ir, format_side_by_side
from .passes.registry import DEFAULT_WATERFALL_CHECKPOINTS, PassSpec, canonicalize_pass_name, norm_pass_key
from .runners import CompilerPaths, _build_r54_env, _map_stage_for_r54, detect_spirv_stage


@dataclass
class PassCheckOutcome:
    """Comparison result at one checkpoint pass in the waterfall."""

    layer: str
    pass_name: str
    emit_mode: str
    r54_ok: bool
    vm_ok: bool
    r54_bbs: int = 0
    vm_bbs: int = 0
    r54_insts: int = 0
    vm_insts: int = 0
    ied: float = 0.0
    op_ed: float = 0.0
    field_ed: float = 0.0
    similarity_pct: float = 100.0
    diverged: bool = False
    r54_prog: Optional[CanonicalProgram] = None
    vm_prog: Optional[CanonicalProgram] = None
    alignment: Optional[IRAlignmentResult] = None
    error: str = ""


@dataclass
class WaterfallResult:
    """Full first-divergence waterfall report for a single shader."""

    shader: str
    path: str
    stage: str
    checkpoints: List[PassCheckOutcome] = field(default_factory=list)
    first_divergence: Optional[PassCheckOutcome] = None
    attribution_creators: Dict[str, int] = field(default_factory=dict)
    attribution_touchers: Dict[str, int] = field(default_factory=dict)
    top_op_dels: List[Tuple[str, int]] = field(default_factory=list)
    top_op_inss: List[Tuple[str, int]] = field(default_factory=list)
    top_op_subs: List[Tuple[str, str, int]] = field(default_factory=list)


def _run_oracle_pass_dump(
    oracle_bin: str,
    spv_path: str,
    spec: PassSpec,
    stage: str,
    timeout_sec: int,
) -> Tuple[bool, str]:
    cmd = [
        oracle_bin,
        "--spirv", spv_path,
        "--stage", _map_stage_for_r54(stage),
        "--timeout", str(max(5, timeout_sec - 2)),
    ]
    if spec.emit_mode == "isa":
        cmd.extend(["--emit", "isa"])
    else:
        cmd.extend(["--emit", spec.emit_mode, "--pass", spec.oracle_name])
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
        return proc.returncode == 0, proc.stdout
    except subprocess.TimeoutExpired:
        return False, ""


def _run_vm_pass_dump(
    opt_bin: str,
    spv_path: str,
    spec: PassSpec,
    stage: str,
    timeout_sec: int,
    debug_attribution: bool = True,
) -> Tuple[bool, str]:
    cmd = [
        opt_bin,
        "--spirv", spv_path,
        "--stage", stage,
        "--reference-r54p3",
    ]
    if spec.emit_mode != "isa":
        cmd.extend(["--emit", spec.emit_mode, "--stop-at", spec.vm_name])
    if debug_attribution and spec.emit_mode != "isa":
        cmd.append("--debug-attribution")
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            timeout=timeout_sec,
        )
        return proc.returncode == 0, proc.stdout
    except subprocess.TimeoutExpired:
        return False, ""


def _find_spec_by_name(pass_name: str) -> Optional[PassSpec]:
    key = norm_pass_key(canonicalize_pass_name(pass_name))
    for spec in DEFAULT_WATERFALL_CHECKPOINTS:
        if norm_pass_key(spec.canonical) == key or norm_pass_key(spec.vm_name) == key:
            return spec
    return None


def check_single_pass_divergence(
    paths: CompilerPaths,
    spv_path: str,
    pass_name: str,
    stage: str = "auto",
    timeout_sec: int = 20,
    debug_attribution: bool = True,
    keep_rows: bool = True,
) -> Optional[PassCheckOutcome]:
    """Compare ddk_google_r54p3_compiler and mali-llvm at one specific pass checkpoint."""
    spec = _find_spec_by_name(pass_name)
    if spec is None or not paths.r54_oracle or not paths.mali_llvm:
        return None
    resolved_stage = detect_spirv_stage(spv_path) if stage == "auto" else stage
    return _eval_checkpoint(
        paths, spv_path, spec, resolved_stage,
        timeout_sec=timeout_sec, debug_attribution=debug_attribution, keep_rows=keep_rows,
    )


def _eval_checkpoint(
    paths: CompilerPaths,
    spv_path: str,
    spec: PassSpec,
    stage: str,
    timeout_sec: int = 20,
    debug_attribution: bool = True,
    keep_rows: bool = True,
) -> PassCheckOutcome:
    ok54, out54 = _run_oracle_pass_dump(paths.r54_oracle, spv_path, spec, stage, timeout_sec)
    okvm, outvm = _run_vm_pass_dump(
        paths.mali_llvm, spv_path, spec, stage, timeout_sec, debug_attribution=debug_attribution
    )
    if not ok54 or not okvm:
        return PassCheckOutcome(
            layer=spec.layer,
            pass_name=spec.canonical,
            emit_mode=spec.emit_mode,
            r54_ok=ok54,
            vm_ok=okvm,
            diverged=False,
            error=f"compile failed (r54={ok54}, vm={okvm})",
        )

    p54 = parse_pass_dump(out54, spec.emit_mode, compiler="r54p3", pass_name=spec.canonical)
    pvm = parse_pass_dump(outvm, spec.emit_mode, compiler="mali-llvm", pass_name=spec.canonical)
    if not p54.insts or not pvm.insts:
        return PassCheckOutcome(
            layer=spec.layer,
            pass_name=spec.canonical,
            emit_mode=spec.emit_mode,
            r54_ok=bool(p54.insts),
            vm_ok=bool(pvm.insts),
            r54_bbs=p54.blocks,
            vm_bbs=pvm.blocks,
            r54_insts=len(p54.insts),
            vm_insts=len(pvm.insts),
            diverged=False,
            error="empty pass output (pass may not run for this shader stage)",
        )

    aln = align_canonical_ir(p54.insts, pvm.insts, keep_rows=keep_rows)
    diverged = (aln.ied > 0.0) or (p54.blocks != pvm.blocks)
    return PassCheckOutcome(
        layer=spec.layer,
        pass_name=spec.canonical,
        emit_mode=spec.emit_mode,
        r54_ok=True,
        vm_ok=True,
        r54_bbs=p54.blocks,
        vm_bbs=pvm.blocks,
        r54_insts=len(p54.insts),
        vm_insts=len(pvm.insts),
        ied=aln.ied,
        op_ed=aln.op_ed,
        field_ed=aln.field_ed,
        similarity_pct=aln.similarity_pct,
        diverged=diverged,
        r54_prog=p54 if keep_rows else None,
        vm_prog=pvm if keep_rows else None,
        alignment=aln,
    )


def _summarize_attribution(aln: IRAlignmentResult) -> Tuple[Dict[str, int], Dict[str, int]]:
    creators: Counter = Counter()
    touchers: Counter = Counter()
    for row in aln.rows:
        if row.kind == "MATCH" or not row.vm_inst or not row.vm_inst.attr:
            continue
        if row.vm_inst.attr.created_by:
            creators[row.vm_inst.attr.created_by] += 1
        for tp in row.vm_inst.attr.touched_by:
            touchers[tp] += 1
    return dict(creators.most_common()), dict(touchers.most_common())


def run_waterfall_diff(
    paths: CompilerPaths,
    spv_path: str,
    stage: str = "auto",
    checkpoints: Optional[Sequence[PassSpec]] = None,
    timeout_sec: int = 20,
    debug_attribution: bool = True,
    stop_on_first: bool = True,
    keep_rows: bool = True,
) -> WaterfallResult:
    """Walk matched passes in pipeline order and stop at the first canonical IR divergence."""
    resolved_stage = detect_spirv_stage(spv_path) if stage == "auto" else stage
    specs = list(checkpoints) if checkpoints is not None else DEFAULT_WATERFALL_CHECKPOINTS
    res = WaterfallResult(
        shader=os.path.basename(spv_path),
        path=spv_path,
        stage=resolved_stage,
    )

    for spec in specs:
        outcome = _eval_checkpoint(
            paths,
            spv_path,
            spec,
            resolved_stage,
            timeout_sec=timeout_sec,
            debug_attribution=debug_attribution,
            keep_rows=keep_rows,
        )
        res.checkpoints.append(outcome)
        if outcome.diverged and res.first_divergence is None:
            res.first_divergence = outcome
            if outcome.alignment is not None:
                res.top_op_dels = outcome.alignment.op_dels.most_common(10)
                res.top_op_inss = outcome.alignment.op_inss.most_common(10)
                res.top_op_subs = [
                    (a, b, c) for (a, b), c in outcome.alignment.op_subs.most_common(10)
                ]
                if keep_rows:
                    res.attribution_creators, res.attribution_touchers = _summarize_attribution(
                        outcome.alignment
                    )
            if stop_on_first:
                break

    return res


def format_waterfall_report(
    res: WaterfallResult,
    max_rows: int = 70,
    show_attribution: bool = True,
) -> str:
    """Render a human-readable first-divergence waterfall report with side-by-side IR."""
    lines: List[str] = []
    lines.append("=" * 100)
    lines.append(f" FIRST-DIVERGENCE WATERFALL | {res.shader} | stage={res.stage}")
    lines.append("=" * 100)
    lines.append(
        f"  {'Layer':<9} | {'Pass':<32} | {'r54 BB/I':>9} | {'vm BB/I':>9} | {'IED':>7} | {'Sim%':>6} | Status"
    )
    lines.append("  " + "-" * 96)
    for ck in res.checkpoints:
        status = "FIRST DIV" if ck is res.first_divergence else ("DIV" if ck.diverged else ("SKIP" if ck.error else "MATCH"))
        lines.append(
            f"  {ck.layer:<9} | {ck.pass_name:<32} | "
            f"{ck.r54_bbs:2d}/{ck.r54_insts:<6d} | {ck.vm_bbs:2d}/{ck.vm_insts:<6d} | "
            f"{ck.ied:7.2f} | {ck.similarity_pct:5.1f}% | {status}"
        )

    fd = res.first_divergence
    if fd is None:
        lines.append("\nAll checked passes aligned (IED = 0.00).")
        return "\n".join(lines)

    lines.append(
        f"\n--- Side-by-Side Canonical {fd.layer} Disasm at First Divergence: {fd.pass_name} "
        f"(IED={fd.ied:.2f}, Op-ED={fd.op_ed:.2f}, Field-ED={fd.field_ed:.2f}, Sim={fd.similarity_pct:.1f}%) ---"
    )
    if fd.alignment is not None:
        lines.append(
            format_side_by_side(
                fd.alignment,
                left_label=f"r54p3 ({fd.pass_name})",
                right_label=f"mali-llvm ({fd.pass_name})",
                max_rows=max_rows,
                show_attribution=show_attribution,
            )
        )

    if res.top_op_dels or res.top_op_inss or res.top_op_subs:
        lines.append("\n--- Opcode Deltas at First Divergence ---")
        if res.top_op_dels:
            lines.append("  Missing in mali-llvm (DEL): " + ", ".join(f"{op}:{c}" for op, c in res.top_op_dels[:8]))
        if res.top_op_inss:
            lines.append("  Extra in mali-llvm   (INS): " + ", ".join(f"{op}:{c}" for op, c in res.top_op_inss[:8]))
        if res.top_op_subs:
            lines.append("  Substituted          (SUB): " + ", ".join(f"{a}->{b}:{c}" for a, b, c in res.top_op_subs[:8]))

    if show_attribution and (res.attribution_creators or res.attribution_touchers):
        lines.append("\n--- Debug Attribution Chain (Diverging mali-llvm Instructions) ---")
        if res.attribution_creators:
            lines.append(
                "  Created by passes : "
                + ", ".join(f"{p}({c})" for p, c in list(res.attribution_creators.items())[:8])
            )
        if res.attribution_touchers:
            lines.append(
                "  Touched by passes : "
                + ", ".join(f"{p}({c})" for p, c in list(res.attribution_touchers.items())[:8])
            )

    return "\n".join(lines)


# Fast checkpoints used for batch 200-shader waterfall sweeps: checks the
# earliest layer boundaries first so every shader stops in 1-4 invocations.
BATCH_WATERFALL_CHECKPOINTS: List[PassSpec] = [
    PassSpec("LIR2LLVM", "DummyModulePass", "DummyModulePass", "lir2llvm", "llvm-ir"),
    PassSpec("NEWPM", "MaliScalarizer", "MaliScalarizer", "MaliScalarizer", "llvm-ir"),
    PassSpec("NEWPM", "MaliIC", "MaliIC", "MaliIC", "llvm-ir"),
    PassSpec("NEWPM", "MaliSplitSelects", "MaliSplitSelects", "MaliSplitSelects", "llvm-ir"),
    PassSpec("MIR", "ValhallDAGToDAGISel", "ValhallDAGToDAGISel", "ValhallDAGToDAGISel", "isa-ir"),
    PassSpec("MIR", "ValhallPeepholeOptimizer", "ValhallPeepholeOptimizer", "ValhallPeepholeOptimizer", "isa-ir"),
    PassSpec("MIR", "ValhallFinalize", "ValhallFinalize", "ValhallFinalize", "isa-ir"),
    PassSpec("ISA", "FinalISA", "FinalISA", "FinalISA", "isa"),
]


def run_waterfall_sweep(
    paths: CompilerPaths,
    spv_files: List[str],
    jobs: int = 8,
    timeout_sec: int = 20,
    json_out: Optional[str] = None,
    checkpoints: Optional[Sequence[PassSpec]] = None,
    stop_on_first: bool = True,
) -> Tuple[Dict[str, object], str]:
    """Run first-divergence waterfall sweep across a corpus of SPIR-V shaders."""
    ck_list = list(checkpoints) if checkpoints is not None else BATCH_WATERFALL_CHECKPOINTS

    def _one(fp: str) -> WaterfallResult:
        return run_waterfall_diff(
            paths,
            fp,
            stage="auto",
            checkpoints=ck_list,
            timeout_sec=timeout_sec,
            debug_attribution=True,
            stop_on_first=stop_on_first,
            keep_rows=True,
        )

    results: List[WaterfallResult] = []
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        futs = {pool.submit(_one, fp): fp for fp in spv_files}
        for fut in as_completed(futs):
            results.append(fut.result())

    results.sort(key=lambda r: r.shader)

    first_pass_ctr: Counter = Counter()
    first_layer_ctr: Counter = Counter()
    op_del_ctr: Counter = Counter()
    op_ins_ctr: Counter = Counter()
    op_sub_ctr: Counter = Counter()
    attr_creator_ctr: Counter = Counter()
    attr_toucher_ctr: Counter = Counter()
    per_shader_records: List[Dict[str, object]] = []

    for r in results:
        fd = r.first_divergence
        if fd is None:
            first_pass_ctr["<aligned>"] += 1
            first_layer_ctr["<aligned>"] += 1
        else:
            first_pass_ctr[f"{fd.layer}:{fd.pass_name}"] += 1
            first_layer_ctr[fd.layer] += 1
            for op, c in r.top_op_dels:
                op_del_ctr[op] += c
            for op, c in r.top_op_inss:
                op_ins_ctr[op] += c
            for a, b, c in r.top_op_subs:
                op_sub_ctr[(a, b)] += c
            for p, c in r.attribution_creators.items():
                attr_creator_ctr[p] += c
            for p, c in r.attribution_touchers.items():
                attr_toucher_ctr[p] += c

        per_shader_records.append({
            "shader": r.shader,
            "stage": r.stage,
            "first_div_layer": fd.layer if fd else None,
            "first_div_pass": fd.pass_name if fd else None,
            "first_div_ied": round(fd.ied, 2) if fd else 0.0,
            "first_div_sim_pct": round(fd.similarity_pct, 1) if fd else 100.0,
            "r54_insts": fd.r54_insts if fd else 0,
            "vm_insts": fd.vm_insts if fd else 0,
            "r54_bbs": fd.r54_bbs if fd else 0,
            "vm_bbs": fd.vm_bbs if fd else 0,
            "top_op_dels": r.top_op_dels[:5],
            "top_op_inss": r.top_op_inss[:5],
            "top_op_subs": r.top_op_subs[:5],
            "attribution_creators": r.attribution_creators,
            "attribution_touchers": r.attribution_touchers,
        })

    summary = {
        "total_shaders": len(results),
        "first_divergence_by_layer": dict(first_layer_ctr.most_common()),
        "first_divergence_by_pass": dict(first_pass_ctr.most_common()),
        "top_op_dels": [{"op": op, "count": c} for op, c in op_del_ctr.most_common(20)],
        "top_op_inss": [{"op": op, "count": c} for op, c in op_ins_ctr.most_common(20)],
        "top_op_subs": [{"r54": a, "vm": b, "count": c} for (a, b), c in op_sub_ctr.most_common(20)],
        "top_attribution_creators": dict(attr_creator_ctr.most_common(15)),
        "top_attribution_touchers": dict(attr_toucher_ctr.most_common(15)),
        "shaders": per_shader_records,
    }

    if json_out:
        out_p = Path(json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines: List[str] = []
    lines.append("=" * 92)
    lines.append(f" FIRST-DIVERGENCE WATERFALL SWEEP SUMMARY (N={len(results)} shaders)")
    lines.append("=" * 92)
    lines.append("\n--- First Divergence by Pass ---")
    for pname, cnt in first_pass_ctr.most_common():
        pct = 100.0 * cnt / max(len(results), 1)
        lines.append(f"  {pname:<42} : {cnt:4d} ({pct:5.1f}%)")
    lines.append("\n--- Top Missing Opcodes in mali-llvm at First Divergence (DEL) ---")
    for op, cnt in op_del_ctr.most_common(12):
        lines.append(f"  {op:<42} : {cnt:6d}")
    lines.append("\n--- Top Extra Opcodes in mali-llvm at First Divergence (INS) ---")
    for op, cnt in op_ins_ctr.most_common(12):
        lines.append(f"  {op:<42} : {cnt:6d}")
    lines.append("\n--- Top Substituted Opcodes at First Divergence (SUB) ---")
    for (a, b), cnt in op_sub_ctr.most_common(12):
        lines.append(f"  {a} -> {b:<28} : {cnt:6d}")
    if attr_creator_ctr:
        lines.append("\n--- Top Attribution Creators for Diverging Instructions ---")
        for p, cnt in attr_creator_ctr.most_common(10):
            lines.append(f"  {p:<42} : {cnt:6d}")
    if len(shader_rows) > 1:
        from collections import Counter, defaultdict
        stage_groups = defaultdict(list)
        first_div_counts = Counter()
        pareto = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))  # layer -> op -> [abs_sum, signed_sum, shader_cnt]
        for r in shader_rows:
            stage_groups[r["stage"]].append(r)
            first_div_counts[r.get("first_div", "UNKNOWN")] += 1
            for ltag, dmap in (r.get("op_deltas") or {}).items():
                for op, d in dmap.items():
                    rec = pareto[ltag][op]
                    rec[0] += abs(d)
                    rec[1] += d
                    rec[2] += 1

        lines.append("")
        lines.append("  --- Stage 1 Ledger: First-Divergence Buckets ---")
        for fd, cnt in first_div_counts.most_common():
            lines.append(f"    {fd:<38} : {cnt:3d} shaders")

        lines.append("")
        lines.append("  --- Stage 1 Ledger: Per-Stage Layer Summary (Mean IED / Mean Sim%) ---")
        for st in sorted(stage_groups):
            srows = stage_groups[st]
            parts = []
            for ltag in ("LIR2LLVM:lir2llvm", "NEWPM:DummyModulePassExit", "MIR:ValhallDAGToDAGISel", "ISA:FinalISA"):
                vs = [r["passes"][ltag] for r in srows if ltag in r["passes"]]
                if vs:
                    parts.append(f"{ltag.split(':')[0]}={statistics.mean(v['ied'] for v in vs):.1f}({statistics.mean(v['sim_pct'] for v in vs):.0f}%)")
            lines.append(f"    {st:<10} (N={len(srows):2d}) | " + "  ".join(parts))

        lines.append("")
        lines.append("  --- Stage 1 Ledger: Top Opcode-Delta Pareto by Layer (|vm - r54| across corpus) ---")
        ledger_pareto = {}
        for ltag in ("LIR2LLVM:lir2llvm", "NEWPM:DummyModulePassExit", "MIR:ValhallDAGToDAGISel", "ISA:FinalISA"):
            items = sorted(pareto[ltag].items(), key=lambda kv: kv[1][0], reverse=True)[:8]
            ledger_pareto[ltag] = [{"op": op, "abs_delta": v[0], "net_delta": v[1], "shaders": v[2]} for op, v in items]
            if items:
                lines.append(f"    [{ltag}]")
                for op, (ab, net, sc) in items:
                    lines.append(f"      {op:<34} | abs={ab:5d} | net={net:+6d} | shaders={sc:3d}")

        summary["ledger"] = {
            "first_div_buckets": dict(first_div_counts),
            "opcode_pareto": ledger_pareto,
        }
        if json_out:
            Path(json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary, "\n".join(lines)


# Ordered checkpoints for full per-pass IR-edit-distance gap tracking across layers.
PASS_GAP_CHECKPOINTS: List[Tuple[str, str, str]] = [
    ("LIR2LLVM", "lir2llvm", "llvm-ir"),
    ("NEWPM", "mali-simplifycfg", "llvm-ir"),
    ("NEWPM", "MaliScalarizer", "llvm-ir"),
    ("NEWPM", "DCEPass", "llvm-ir"),
    ("NEWPM", "GVNPass", "llvm-ir"),
    ("NEWPM", "MaliOptimizeNode", "llvm-ir"),
    ("NEWPM", "MaliIC", "llvm-ir"),
    ("NEWPM", "MaliUniformAllocation", "llvm-ir"),
    ("NEWPM", "MaliLoadStoreVectorizer", "llvm-ir"),
    ("NEWPM", "MaliSplitSelects", "llvm-ir"),
    ("NEWPM", "DummyModulePassExit", "llvm-ir"),
    ("MIR", "ValhallDAGToDAGISel", "isa-ir"),
    ("MIR", "ValhallTexCombine", "isa-ir"),
    ("MIR", "ValhallMachineOptimizeNode", "isa-ir"),
    ("MIR", "ValhallAllocateFAU", "isa-ir"),
    ("MIR", "ValhallPropagateOutputModifiers", "isa-ir"),
    ("MIR", "ValhallPeepholeOptimizer", "isa-ir"),
    ("MIR", "ValhallExpandBlend", "isa-ir"),
    ("MIR", "ValhallFinalize", "isa-ir"),
    ("ISA", "FinalISA", "isa"),
]


def _index_pass_blocks(blocks: List[Tuple[str, CanonicalProgram]]) -> Dict[str, CanonicalProgram]:
    """Index parsed pass snapshots by normalized canonical pass key (first occurrence)."""
    by_key: Dict[str, CanonicalProgram] = {}
    for pname, prog in blocks:
        key = norm_pass_key(canonicalize_pass_name(pname))
        if key not in by_key:
            by_key[key] = prog
    return by_key



def _opcode_deltas(r54_insts, vm_insts) -> Dict[str, int]:
    """Return signed opcode count deltas (vm - r54) for non-zero diffs."""
    from collections import Counter
    c54 = Counter(ins.op for ins in r54_insts)
    cvm = Counter(ins.op for ins in vm_insts)
    out: Dict[str, int] = {}
    for op in set(c54) | set(cvm):
        d = cvm[op] - c54[op]
        if d != 0:
            out[op] = d
    return out

def _eval_shader_pass_gaps(
    paths: CompilerPaths,
    spv_path: str,
    timeout_sec: int = 25,
) -> Dict[str, object]:
    """Capture all LLVM-IR, MIR, and ISA pass snapshots for one shader in 3+3 calls."""
    stage = detect_spirv_stage(spv_path)
    r54_env = _build_r54_env(paths.r54_oracle)

    def _run(cmd: List[str], env: Optional[Dict[str, str]] = None) -> str:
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
            return proc.stdout if proc.returncode == 0 else ""
        except subprocess.TimeoutExpired:
            return ""

    per_pass: Dict[str, Dict[str, float]] = {}
    op_deltas: Dict[str, Dict[str, int]] = {}

    llvm_ck = [(l, p) for l, p, m in PASS_GAP_CHECKPOINTS if m == "llvm-ir"]
    llvm_keys = {norm_pass_key(canonicalize_pass_name(p)) for _, p in llvm_ck}
    llvm_passes_arg = ",".join(p for _, p in llvm_ck)

    r54_llvm = _index_pass_blocks(
        parse_all_passes_dump(
            _run([paths.r54_oracle, "--spirv", spv_path, "--stage", _map_stage_for_r54(stage), "--emit", "llvm-ir", "--timeout", str(max(5, timeout_sec - 2))], r54_env),
            "llvm-ir", "r54p3", keep_keys=llvm_keys,
        )
    )
    vm_llvm = _index_pass_blocks(
        parse_all_passes_dump(
            _run([paths.mali_llvm, "--spirv", spv_path, "--stage", stage, "--reference-r54p3", "--emit", "llvm-ir", "--passes", llvm_passes_arg]),
            "llvm-ir", "mali-llvm", keep_keys=llvm_keys,
        )
    )
    for layer, pname in llvm_ck:
        key = norm_pass_key(canonicalize_pass_name(pname))
        p54, pvm = r54_llvm.get(key), vm_llvm.get(key)
        if p54 is not None and pvm is not None and p54.insts and pvm.insts:
            aln = align_canonical_ir(p54.insts, pvm.insts, keep_rows=False)
            per_pass[f"{layer}:{pname}"] = {
                "ied": aln.ied, "op_ed": aln.op_ed, "field_ed": aln.field_ed,
                "sim_pct": aln.similarity_pct, "r54_n": len(p54.insts), "vm_n": len(pvm.insts),
            }
            if f"{layer}:{pname}" in ("LIR2LLVM:lir2llvm", "NEWPM:DummyModulePassExit", "MIR:ValhallDAGToDAGISel"):
                op_deltas[f"{layer}:{pname}"] = _opcode_deltas(p54.insts, pvm.insts)
    del r54_llvm, vm_llvm

    mir_ck = [(l, p) for l, p, m in PASS_GAP_CHECKPOINTS if m == "isa-ir"]
    mir_keys = {norm_pass_key(canonicalize_pass_name(p)) for _, p in mir_ck}
    mir_passes_arg = ",".join(p for _, p in mir_ck)

    r54_mir = _index_pass_blocks(
        parse_all_passes_dump(
            _run([paths.r54_oracle, "--spirv", spv_path, "--stage", _map_stage_for_r54(stage), "--emit", "isa-ir", "--timeout", str(max(5, timeout_sec - 2))], r54_env),
            "isa-ir", "r54p3", keep_keys=mir_keys,
        )
    )
    vm_mir = _index_pass_blocks(
        parse_all_passes_dump(
            _run([paths.mali_llvm, "--spirv", spv_path, "--stage", stage, "--reference-r54p3", "--emit", "isa-ir", "--passes", mir_passes_arg]),
            "isa-ir", "mali-llvm", keep_keys=mir_keys,
        )
    )
    for layer, pname in mir_ck:
        key = norm_pass_key(canonicalize_pass_name(pname))
        p54, pvm = r54_mir.get(key), vm_mir.get(key)
        if p54 is not None and pvm is not None and p54.insts and pvm.insts:
            aln = align_canonical_ir(p54.insts, pvm.insts, keep_rows=False)
            per_pass[f"{layer}:{pname}"] = {
                "ied": aln.ied, "op_ed": aln.op_ed, "field_ed": aln.field_ed,
                "sim_pct": aln.similarity_pct, "r54_n": len(p54.insts), "vm_n": len(pvm.insts),
            }
            if f"{layer}:{pname}" in ("LIR2LLVM:lir2llvm", "NEWPM:DummyModulePassExit", "MIR:ValhallDAGToDAGISel"):
                op_deltas[f"{layer}:{pname}"] = _opcode_deltas(p54.insts, pvm.insts)
    del r54_mir, vm_mir

    r54_isa = _index_pass_blocks(
        parse_all_passes_dump(
            _run([paths.r54_oracle, "--spirv", spv_path, "--stage", _map_stage_for_r54(stage), "--emit", "isa", "--timeout", str(max(5, timeout_sec - 2))], r54_env),
            "isa", "r54p3",
        )
    )
    vm_isa = _index_pass_blocks(
        parse_all_passes_dump(
            _run([paths.mali_llvm, "--spirv", spv_path, "--stage", stage, "--reference-r54p3"]),
            "isa", "mali-llvm",
        )
    )
    p54, pvm = r54_isa.get("finalisa"), vm_isa.get("finalisa")
    if p54 is not None and pvm is not None and p54.insts and pvm.insts:
        aln = align_canonical_ir(p54.insts, pvm.insts, keep_rows=False)
        per_pass["ISA:FinalISA"] = {
            "ied": aln.ied, "op_ed": aln.op_ed, "field_ed": aln.field_ed,
            "sim_pct": aln.similarity_pct, "r54_n": len(p54.insts), "vm_n": len(pvm.insts),
        }
        op_deltas["ISA:FinalISA"] = _opcode_deltas(p54.insts, pvm.insts)

    first_div = "EXACT"
    for layer, pname, _ in PASS_GAP_CHECKPOINTS:
        tag = f"{layer}:{pname}"
        if tag in per_pass and per_pass[tag]["ied"] > 0.0:
            first_div = tag
            break
    return {
        "shader": os.path.basename(spv_path),
        "stage": stage,
        "first_div": first_div,
        "passes": per_pass,
        "op_deltas": op_deltas,
    }


def run_pass_gap_sweep(
    paths: CompilerPaths,
    spv_files: List[str],
    jobs: int = 8,
    timeout_sec: int = 25,
    json_out: Optional[str] = None,
) -> Tuple[Dict[str, object], str]:
    """Compute per-pass IR edit-distance gaps across all layers for a shader corpus."""
    shader_rows: List[Dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        futs = [pool.submit(_eval_shader_pass_gaps, paths, fp, timeout_sec) for fp in spv_files]
        for fut in as_completed(futs):
            shader_rows.append(fut.result())
    shader_rows.sort(key=lambda r: str(r["shader"]))

    pass_summaries: List[Dict[str, object]] = []
    for layer, pname, mode in PASS_GAP_CHECKPOINTS:
        tag = f"{layer}:{pname}"
        vals = [r["passes"][tag] for r in shader_rows if tag in r["passes"]]
        if not vals:
            continue
        ieds = [v["ied"] for v in vals]
        op_eds = [v["op_ed"] for v in vals]
        fld_eds = [v["field_ed"] for v in vals]
        sims = [v["sim_pct"] for v in vals]
        r54_ns = [v["r54_n"] for v in vals]
        vm_ns = [v["vm_n"] for v in vals]
        pass_summaries.append({
            "layer": layer,
            "pass": pname,
            "tag": tag,
            "n": len(vals),
            "mean_ied": round(statistics.mean(ieds), 2),
            "median_ied": round(statistics.median(ieds), 2),
            "mean_op_ed": round(statistics.mean(op_eds), 2),
            "mean_field_ed": round(statistics.mean(fld_eds), 2),
            "mean_sim_pct": round(statistics.mean(sims), 1),
            "median_sim_pct": round(statistics.median(sims), 1),
            "mean_r54_insts": round(statistics.mean(r54_ns), 1),
            "mean_vm_insts": round(statistics.mean(vm_ns), 1),
        })

    summary = {
        "total_shaders": len(shader_rows),
        "per_pass": pass_summaries,
        "shaders": shader_rows,
    }
    if json_out:
        out_p = Path(json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines: List[str] = [
        "=" * 108,
        f" PER-PASS IR EDIT-DISTANCE GAP REPORT (N={len(shader_rows)} shaders | Top-Down Pipeline View)",
        "=" * 108,
        f"  {'Layer:Pass':<38} | {'N':>4} | {'r54 I':>6} | {'vm I':>6} | {'Mean IED':>8} | {'OpED':>7} | {'FldED':>6} | {'MeanSim':>7} | {'dIED':>7}",
        "  " + "-" * 104,
    ]
    prev_ied: Optional[float] = None
    for row in pass_summaries:
        delta_s = f"{row['mean_ied'] - prev_ied:+7.2f}" if prev_ied is not None else "    ---"
        prev_ied = row["mean_ied"]
        lines.append(
            f"  {row['tag']:<38} | {row['n']:4d} | {row['mean_r54_insts']:6.1f} | {row['mean_vm_insts']:6.1f} | "
            f"{row['mean_ied']:8.2f} | {row['mean_op_ed']:7.2f} | {row['mean_field_ed']:6.2f} | "
            f"{row['mean_sim_pct']:6.1f}% | {delta_s}"
        )
    return summary, "\n".join(lines)
