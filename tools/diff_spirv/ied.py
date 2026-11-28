"""Instruction/structure-aware Edit Distance (IED) and structural diff alignment.

Computes IED = Op-ED + Field-ED via dynamic programming over normalized ValhallInst
sequences:
  - Identical opcode & fields (type, mode, slot, flow): cost 0.0
  - Same opcode, differing fields: 0.25 per differing field (max 1.0)
  - Different opcode (substitution): cost 1.0 (Op-ED)
  - Insertion / Deletion: cost 1.0 (Op-ED)
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .disasm_norm import ValhallInst

FieldDiff = Tuple[str, str, str]  # (field_name, ref_val, cand_val)


@dataclass(frozen=True)
class AlignedRow:
    """Single row in a structural instruction alignment trace."""

    tag: str  # "EQ", "FIELD", "SUB", "DEL", "INS"
    ref_idx: Optional[int]
    ref_inst: Optional[ValhallInst]
    cand_idx: Optional[int]
    cand_inst: Optional[ValhallInst]
    field_diffs: Tuple[FieldDiff, ...] = ()
    cost: float = 0.0


@dataclass
class AlignmentResult:
    """Full IED score, alignment trace, and mismatch histograms for a pair of shaders."""

    ied: float
    op_ed: float
    field_ed: float
    similarity_pct: float
    ref_count: int
    cand_count: int
    aligned_rows: List[AlignedRow] = field(default_factory=list)
    op_subs: Counter = field(default_factory=Counter)
    op_dels: Counter = field(default_factory=Counter)
    op_inss: Counter = field(default_factory=Counter)
    field_diffs: Counter = field(default_factory=Counter)
    operand_mismatch_count: int = 0

    @property
    def count_delta(self) -> int:
        return self.cand_count - self.ref_count

    def to_summary_dict(self) -> Dict[str, object]:
        return {
            "ied": self.ied,
            "op_ed": self.op_ed,
            "field_ed": self.field_ed,
            "similarity_pct": self.similarity_pct,
            "ref_count": self.ref_count,
            "cand_count": self.cand_count,
            "count_delta": self.count_delta,
            "operand_mismatch_count": self.operand_mismatch_count,
        }


def inst_sub_cost(a: ValhallInst, b: ValhallInst) -> Tuple[float, float, float, Tuple[FieldDiff, ...]]:
    """Return (total_cost, op_cost, field_cost, field_diffs) for substituting a -> b."""
    if a.op != b.op:
        return 1.0, 1.0, 0.0, ()
    diffs: List[FieldDiff] = []
    if a.type_str != b.type_str:
        diffs.append(("type", a.type_str, b.type_str))
    if a.mode_str != b.mode_str:
        diffs.append(("mode", a.mode_str, b.mode_str))
    if a.slot_str != b.slot_str:
        diffs.append(("slot", a.slot_str, b.slot_str))
    if a.flow_str != b.flow_str:
        diffs.append(("flow", a.flow_str, b.flow_str))
    fc = len(diffs) * 0.25
    return fc, 0.0, fc, tuple(diffs)


def align_ied(
    ref_insts: Sequence[ValhallInst],
    cand_insts: Sequence[ValhallInst],
    keep_rows: bool = True,
) -> AlignmentResult:
    """Compute optimal instruction-aware alignment and IED between ref and cand."""
    m, n = len(ref_insts), len(cand_insts)
    dp: List[List[Tuple[float, float, float]]] = [[(0.0, 0.0, 0.0)] * (n + 1) for _ in range(m + 1)]
    bt: List[List[Optional[str]]] = [[None] * (n + 1) for _ in range(m + 1)]

    for i in range(1, m + 1):
        dp[i][0] = (float(i), float(i), 0.0)
        bt[i][0] = "del"
    for j in range(1, n + 1):
        dp[0][j] = (float(j), float(j), 0.0)
        bt[0][j] = "ins"

    for i in range(1, m + 1):
        ai = ref_insts[i - 1]
        dp_prev = dp[i - 1]
        dp_curr = dp[i]
        bt_curr = bt[i]
        for j in range(1, n + 1):
            sc, so, sf, _ = inst_sub_cost(ai, cand_insts[j - 1])
            p_diag = dp_prev[j - 1]
            c_sub = (p_diag[0] + sc, p_diag[1] + so, p_diag[2] + sf)
            p_up = dp_prev[j]
            c_del = (p_up[0] + 1.0, p_up[1] + 1.0, p_up[2])
            p_left = dp_curr[j - 1]
            c_ins = (p_left[0] + 1.0, p_left[1] + 1.0, p_left[2])

            best = c_sub
            act = "sub"
            if c_del[0] < best[0]:
                best = c_del
                act = "del"
            if c_ins[0] < best[0]:
                best = c_ins
                act = "ins"
            dp_curr[j] = best
            bt_curr[j] = act

    op_subs: Counter = Counter()
    op_dels: Counter = Counter()
    op_inss: Counter = Counter()
    field_diffs_counter: Counter = Counter()
    aligned_rev: List[AlignedRow] = []
    operand_mismatches = 0

    i, j = m, n
    while i > 0 or j > 0:
        act = bt[i][j]
        if act == "sub":
            ai = ref_insts[i - 1]
            bj = cand_insts[j - 1]
            sc, _, _, diffs = inst_sub_cost(ai, bj)
            if ai.op != bj.op:
                op_subs[(ai.op, bj.op)] += 1
                tag = "SUB"
            elif diffs:
                for k, av, bv in diffs:
                    field_diffs_counter[(ai.op, k, av, bv)] += 1
                tag = "FIELD"
                if ai.norm_operands != bj.norm_operands:
                    operand_mismatches += 1
            else:
                tag = "EQ"
                if ai.norm_operands != bj.norm_operands:
                    operand_mismatches += 1
            if keep_rows:
                aligned_rev.append(AlignedRow(tag, i - 1, ai, j - 1, bj, diffs, sc))
            i -= 1
            j -= 1
        elif act == "del":
            ai = ref_insts[i - 1]
            op_dels[ai.op] += 1
            if keep_rows:
                aligned_rev.append(AlignedRow("DEL", i - 1, ai, None, None, (), 1.0))
            i -= 1
        else:
            bj = cand_insts[j - 1]
            op_inss[bj.op] += 1
            if keep_rows:
                aligned_rev.append(AlignedRow("INS", None, None, j - 1, bj, (), 1.0))
            j -= 1

    aligned_rev.reverse()
    ied, op_ed, field_ed = dp[m][n]
    denom = max(m, n, 1)
    sim = max(0.0, 1.0 - ied / denom) * 100.0

    return AlignmentResult(
        ied=round(ied, 2),
        op_ed=round(op_ed, 2),
        field_ed=round(field_ed, 2),
        similarity_pct=round(sim, 1),
        ref_count=m,
        cand_count=n,
        aligned_rows=aligned_rev,
        op_subs=op_subs,
        op_dels=op_dels,
        op_inss=op_inss,
        field_diffs=field_diffs_counter,
        operand_mismatch_count=operand_mismatches,
    )


def format_structural_diff(
    result: AlignmentResult,
    left_label: str,
    right_label: str,
    max_rows: int = 60,
    show_raw: bool = False,
    col_width: int = 44,
) -> str:
    """Format a normalized side-by-side structural diff table from an AlignmentResult."""
    tag_map = {"EQ": "==", "FIELD": "~F", "SUB": "!=", "DEL": "--", "INS": "++"}
    lines: List[str] = []
    lines.append(
        f"--- Structural Diff ({left_label} vs {right_label}) | "
        f"IED={result.ied:.2f} (Op-ED={result.op_ed:.2f}, Field-ED={result.field_ed:.2f}, "
        f"Sim={result.similarity_pct:.1f}%) ---"
    )
    lines.append(
        f"  {'Op':<2} | {'L#':>3} | {left_label:<{col_width}} | {'R#':>3} | {right_label:<{col_width}} | Notes"
    )
    lines.append("  " + "-" * (2 * col_width + 32))

    shown = result.aligned_rows[:max_rows]
    for row in shown:
        sym = tag_map.get(row.tag, "??")
        lidx = f"{row.ref_idx:3d}" if row.ref_idx is not None else "  -"
        ridx = f"{row.cand_idx:3d}" if row.cand_idx is not None else "  -"
        if row.ref_inst is not None:
            ltxt = row.ref_inst.raw_text if show_raw else row.ref_inst.norm_text
        else:
            ltxt = "<missing>"
        if row.cand_inst is not None:
            rtxt = row.cand_inst.raw_text if show_raw else row.cand_inst.norm_text
        else:
            rtxt = "<missing>"

        notes = ""
        if row.tag == "FIELD" and row.field_diffs:
            notes = "; ".join(f"{k}:{av or '-'}->{bv or '-'}" for k, av, bv in row.field_diffs)
        elif row.tag == "SUB" and row.ref_inst and row.cand_inst:
            notes = f"{row.ref_inst.op}->{row.cand_inst.op}"

        lines.append(
            f"  {sym:<2} | {lidx} | {ltxt[:col_width]:<{col_width}} | {ridx} | {rtxt[:col_width]:<{col_width}} | {notes}"
        )

    if len(result.aligned_rows) > max_rows:
        lines.append(f"  ... ({len(result.aligned_rows) - max_rows} more aligned rows omitted)")
    return "\n".join(lines)
