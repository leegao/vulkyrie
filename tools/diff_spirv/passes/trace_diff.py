"""Pass and analysis execution-trace comparison ('shape-of-analyses run' similarity)."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import subprocess
from typing import Dict, List, Optional, Sequence, Tuple

from ..runners import CompilerPaths, _build_r54_env, _map_stage_for_r54, detect_spirv_stage
from .registry import canonicalize_pass_name, norm_pass_key


@dataclass
class TraceEntry:
    """Single pass or analysis invocation recorded by --traces or --emit bisect."""

    layer: str
    step: int
    pass_name: str
    ddk_name: str
    kind: str = "transform"  # "transform" or "analysis"
    slot_rva: Optional[str] = None
    scope: str = "fn"


@dataclass
class LayerShapeSimilarity:
    """Order-preserving and set-level similarity of passes/analyses run in one layer."""

    layer: str
    r54_count: int
    vm_count: int
    lcs_len: int
    seq_edit_distance: int
    lcs_overlap_pct: float
    jaccard_pct: float
    missing_in_vm: List[str] = field(default_factory=list)
    extra_in_vm: List[str] = field(default_factory=list)


_TRACE_RE = re.compile(
    r"^\[TRACE:([A-Z0-9_]+)\]\s+step=(\d+)\s+pass=([^\s]+)\s+ddk=([^\s]+)\s+kind=([^\s]+)"
    r"(?:\s+slot_rva=(0x[0-9a-fA-F]+))?(?:\s+scope=([^\s]+))?"
)
_BISECT_PASS_RE = re.compile(
    r"^\[BISECT:([A-Z0-9_]+)\]\s*(?:step=(\d+)\s+)?pass=([^\s]+)"
)


def parse_trace_output(stdout_text: str) -> List[TraceEntry]:
    """Parse [TRACE:*] (or [BISECT:*] fallback) lines into ordered TraceEntry records."""
    entries: List[TraceEntry] = []
    for raw in stdout_text.splitlines():
        s = raw.strip()
        m = _TRACE_RE.match(s)
        if m:
            entries.append(
                TraceEntry(
                    layer=m.group(1),
                    step=int(m.group(2)),
                    pass_name=m.group(3),
                    ddk_name=m.group(4),
                    kind=m.group(5),
                    slot_rva=m.group(6),
                    scope=m.group(7) or "fn",
                )
            )
            continue
        mb = _BISECT_PASS_RE.match(s)
        if mb:
            layer = mb.group(1)
            if layer == "NEWPM_EXIT":
                continue
            pname = mb.group(3)
            entries.append(
                TraceEntry(
                    layer=layer,
                    step=int(mb.group(2)) if mb.group(2) else len(entries) + 1,
                    pass_name=pname,
                    ddk_name=canonicalize_pass_name(pname),
                    kind="transform",
                )
            )
    return entries


def _lcs_and_edit_distance(a: Sequence[str], b: Sequence[str]) -> Tuple[int, int]:
    n, m = len(a), len(b)
    dp_lcs = [[0] * (m + 1) for _ in range(n + 1)]
    dp_ed = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp_ed[i][0] = i
    for j in range(m + 1):
        dp_ed[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if a[i - 1] == b[j - 1]:
                dp_lcs[i][j] = dp_lcs[i - 1][j - 1] + 1
                dp_ed[i][j] = dp_ed[i - 1][j - 1]
            else:
                dp_lcs[i][j] = max(dp_lcs[i - 1][j], dp_lcs[i][j - 1])
                dp_ed[i][j] = 1 + min(dp_ed[i - 1][j], dp_ed[i][j - 1], dp_ed[i - 1][j - 1])
    return dp_lcs[n][m], dp_ed[n][m]


def compare_trace_shapes(
    r54_entries: Sequence[TraceEntry],
    vm_entries: Sequence[TraceEntry],
    include_analyses: bool = False,
) -> List[LayerShapeSimilarity]:
    """Compare ordered pass/analysis traces layer-by-layer using DDK equivalence tags."""
    layers = ["LIR", "LIR2LLVM", "NEWPM", "MIR"]
    out: List[LayerShapeSimilarity] = []
    for layer in layers:
        l54 = [
            norm_pass_key(e.ddk_name)
            for e in r54_entries
            if e.layer == layer and (include_analyses or e.kind == "transform")
        ]
        lvm = [
            norm_pass_key(e.ddk_name)
            for e in vm_entries
            if e.layer == layer and (include_analyses or e.kind == "transform")
        ]
        # Keep display names for set diff
        disp54: Dict[str, str] = {
            norm_pass_key(e.ddk_name): e.ddk_name
            for e in r54_entries
            if e.layer == layer and (include_analyses or e.kind == "transform")
        }
        dispvm: Dict[str, str] = {
            norm_pass_key(e.ddk_name): e.ddk_name
            for e in vm_entries
            if e.layer == layer and (include_analyses or e.kind == "transform")
        }
        lcs_len, ed = _lcs_and_edit_distance(l54, lvm)
        denom = max(len(l54), len(lvm), 1)
        lcs_pct = 100.0 * lcs_len / denom
        s54, svm = set(l54), set(lvm)
        union = s54 | svm
        jaccard = 100.0 * len(s54 & svm) / max(len(union), 1)
        missing = sorted(disp54[k] for k in (s54 - svm))
        extra = sorted(dispvm[k] for k in (svm - s54))
        out.append(
            LayerShapeSimilarity(
                layer=layer,
                r54_count=len(l54),
                vm_count=len(lvm),
                lcs_len=lcs_len,
                seq_edit_distance=ed,
                lcs_overlap_pct=round(lcs_pct, 1),
                jaccard_pct=round(jaccard, 1),
                missing_in_vm=missing,
                extra_in_vm=extra,
            )
        )
    return out


def run_trace_shape_comparison(
    paths: CompilerPaths,
    spv_path: str,
    stage: str = "auto",
    timeout_sec: int = 20,
) -> Tuple[List[LayerShapeSimilarity], str]:
    """Run --traces on mali-llvm and --traces/--emit bisect on oracle, and format shape similarity."""
    if not paths.r54_oracle or not paths.mali_llvm:
        return [], "[ERROR] Trace comparison requires both ddk_google_r54p3_compiler and mali-valhall-opt"

    resolved_stage = detect_spirv_stage(spv_path) if stage == "auto" else stage

    # Try oracle --traces first (supported on debug oracle builds); fall back to --emit bisect.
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
            "--traces",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        timeout=timeout_sec,
    )

    e54 = parse_trace_output(p54.stdout)
    evm = parse_trace_output(pvm.stdout)
    shapes = compare_trace_shapes(e54, evm, include_analyses=False)
    analyses_run = [e.ddk_name for e in evm if e.kind == "analysis"]

    lines: List[str] = [
        "=" * 92,
        f" PASS & ANALYSIS TRACE SHAPE COMPARISON | {spv_path} | stage={resolved_stage}",
        "=" * 92,
        f"  {'Layer':<10} | {'r54':>4} | {'vm':>4} | {'LCS':>4} | {'SeqED':>5} | {'LCS%':>6} | {'Jaccard%':>8}",
        "  " + "-" * 58,
    ]
    for sh in shapes:
        lines.append(
            f"  {sh.layer:<10} | {sh.r54_count:4d} | {sh.vm_count:4d} | {sh.lcs_len:4d} | "
            f"{sh.seq_edit_distance:5d} | {sh.lcs_overlap_pct:5.1f}% | {sh.jaccard_pct:7.1f}%"
        )
    lines.append(f"\n  mali-llvm analyses invoked ({len(analyses_run)}): {', '.join(analyses_run[:12])}" +
                 (f" ... (+{len(analyses_run)-12} more)" if len(analyses_run) > 12 else ""))
    for sh in shapes:
        if sh.missing_in_vm:
            lines.append(f"  [{sh.layer}] Missing in mali-llvm: {', '.join(sh.missing_in_vm[:10])}")
        if sh.extra_in_vm:
            lines.append(f"  [{sh.layer}] Extra in mali-llvm  : {', '.join(sh.extra_in_vm[:10])}")
    return shapes, "\n".join(lines)
