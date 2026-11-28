"""Multi-layer pipeline bisection comparing lifted DDK r54p3 vs mali-llvm.

Parses structured [BISECT:<LAYER>] telemetry emitted by:
  - panthor_r54p3_oracle --emit bisect
  - mali-valhall-opt --reference-r54p3 --emit-bisect

Aligns matching passes across LIR, LIR2LLVM, NEWPM, MIR, and OBJC layers,
pinpoints the earliest divergence at each layer, and optionally drills into
a specific pass IR dump using panthor_r54p3_oracle --pass <name>.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import subprocess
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


def _norm_pass_name(name: str) -> str:
    return name.lower().replace("-", "").replace("_", "")


def compare_bisect_traces(
    r54_steps: List[BisectStep],
    vm_steps: List[BisectStep],
) -> List[LayerDivergence]:
    """Compare r54p3 and mali-llvm bisect traces layer by layer."""
    layers = ["LIR", "LIR2LLVM", "NEWPM", "MIR"]
    results: List[LayerDivergence] = []

    for layer in layers:
        l_r54 = [s for s in r54_steps if s.layer == layer]
        l_vm = [s for s in vm_steps if s.layer == layer]

        # Match passes sequentially by normalized pass name (skipping zero-inst no-op hooks in r54p3)
        vm_by_norm: Dict[str, List[BisectStep]] = {}
        for s in l_vm:
            vm_by_norm.setdefault(_norm_pass_name(s.pass_name), []).append(s)

        used_idx: Dict[str, int] = {}
        rows: List[Tuple[str, Optional[BisectStep], Optional[BisectStep]]] = []
        first_div: Optional[Tuple[str, BisectStep, BisectStep]] = None

        for s54 in l_r54:
            # r54p3 logs insts=0 for skipped/disabled LIR hooks
            if layer == "LIR" and s54.insts == 0 and s54.bbs == 0:
                continue
            key = _norm_pass_name(s54.pass_name)
            cands = vm_by_norm.get(key, [])
            idx = used_idx.get(key, 0)
            svm = cands[idx] if idx < len(cands) else None
            if svm is not None:
                used_idx[key] = idx + 1
            rows.append((s54.pass_name, s54, svm))
            if svm is not None and first_div is None:
                if s54.insts != svm.insts or s54.bbs != svm.bbs:
                    first_div = (s54.pass_name, s54, svm)

        if first_div is not None:
            pname, s54, svm = first_div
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
                )
            )
    return results


def run_bisection(
    paths: CompilerPaths,
    spv_path: str,
    stage: str = "auto",
    timeout_sec: int = 25,
    pass_filter: Optional[str] = None,
) -> Tuple[List[LayerDivergence], str]:
    """Run both panthor_r54p3_oracle and mali-valhall-opt in bisect mode and format report."""
    resolved_stage = detect_spirv_stage(spv_path) if stage == "auto" else stage
    if not paths.r54_oracle or not paths.mali_llvm:
        missing = []
        if not paths.r54_oracle:
            missing.append("panthor_r54p3_oracle")
        if not paths.mali_llvm:
            missing.append("mali-valhall-opt")
        return [], f"[ERROR] Bisection requires both compilers; missing: {', '.join(missing)}"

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

    r54_steps = parse_bisect_trace(p54.stdout)
    vm_steps = parse_bisect_trace(pvm.stdout)
    divs = compare_bisect_traces(r54_steps, vm_steps)

    lines: List[str] = []
    lines.append("=" * 84)
    lines.append(f" MULTI-LAYER PIPELINE BISECTION (ddk r54p3 vs mali-llvm) | stage={resolved_stage}")
    lines.append(f" Shader: {spv_path}")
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
        for pname, s54, svm in d.rows:
            c54 = f"{s54.bbs}/{s54.insts}" if s54 else "-"
            cvm = f"{svm.bbs}/{svm.insts}" if svm else "-"
            if s54 and svm:
                delta = f"{svm.insts - s54.insts:+d}"
                mark = "  <-- FIRST DIV" if pname == d.first_div_pass else ""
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

    return divs, "\n".join(lines)
