"""Weighted edit-distance alignment and side-by-side rendering over CanonicalInst streams."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .canonical import CanonicalInst


@dataclass
class IRAlignmentRow:
    """Single aligned pair in a canonical IR diff."""

    kind: str  # "MATCH", "FIELD", "SUB", "DEL", "INS"
    r54_inst: Optional[CanonicalInst]
    vm_inst: Optional[CanonicalInst]
    cost: float
    notes: str = ""


@dataclass
class IRAlignmentResult:
    """Edit distance breakdown over two canonical IR instruction sequences."""

    ied: float
    op_ed: float
    field_ed: float
    r54_len: int
    vm_len: int
    similarity_pct: float
    op_subs: Counter = field(default_factory=Counter)
    op_dels: Counter = field(default_factory=Counter)
    op_inss: Counter = field(default_factory=Counter)
    field_diffs: Counter = field(default_factory=Counter)
    rows: List[IRAlignmentRow] = field(default_factory=list)

    @property
    def count_delta(self) -> int:
        return self.vm_len - self.r54_len

    def to_summary_dict(self) -> Dict[str, object]:
        return {
            "ied": round(self.ied, 3),
            "op_ed": round(self.op_ed, 3),
            "field_ed": round(self.field_ed, 3),
            "r54_len": self.r54_len,
            "vm_len": self.vm_len,
            "count_delta": self.count_delta,
            "similarity_pct": round(self.similarity_pct, 2),
        }


def _inst_sub_cost(a: CanonicalInst, b: CanonicalInst) -> Tuple[float, float, List[str]]:
    """Return (op_cost, field_cost, diff_notes) between two canonical instructions."""
    if a.op != b.op:
        return 1.0, 0.0, [f"op:{a.op}->{b.op}"]
    field_cost = 0.0
    notes: List[str] = []
    if a.dst_type and b.dst_type and a.dst_type != b.dst_type:
        field_cost += 0.25
        notes.append(f"type:{a.dst_type}->{b.dst_type}")
    if a.modifiers != b.modifiers:
        field_cost += 0.25
        notes.append(f"mod:{'.'.join(a.modifiers) or '-'}->{'.'.join(b.modifiers) or '-'}")
    if a.flags != b.flags:
        field_cost += 0.125
        notes.append(f"flags:{','.join(a.flags) or '-'}->{','.join(b.flags) or '-'}")
    if len(a.operands) != len(b.operands):
        field_cost += 0.125
        notes.append(f"arity:{len(a.operands)}->{len(b.operands)}")
    return 0.0, min(field_cost, 0.75), notes


def align_canonical_ir(
    r54_insts: List[CanonicalInst],
    vm_insts: List[CanonicalInst],
    keep_rows: bool = True,
) -> IRAlignmentResult:
    """Compute weighted Levenshtein edit distance (IED = Op-ED + Field-ED) on canonical IR."""
    n = len(r54_insts)
    m = len(vm_insts)

    if n == 0 and m == 0:
        return IRAlignmentResult(0.0, 0.0, 0.0, 0, 0, 100.0)

    # Fast O(m) two-row (and banded for large shaders) DP when full backtrace rows are not requested.
    if not keep_rows:
        INF = 1e18
        band = max(128, abs(n - m) + 96) if max(n, m) > 350 else max(n, m) + 1
        prev_tot = [float(j) for j in range(m + 1)]
        prev_op = [float(j) for j in range(m + 1)]
        prev_fl = [0.0] * (m + 1)
        for i in range(1, n + 1):
            ai = r54_insts[i - 1]
            ai_op = ai.op
            ai_ty = ai.dst_type
            ai_mod = ai.modifiers
            ai_flg = ai.flags
            ai_ar = len(ai.operands)
            lo = max(1, i - band)
            hi = min(m, i + band)
            cur_tot = [INF] * (m + 1)
            cur_op = [0.0] * (m + 1)
            cur_fl = [0.0] * (m + 1)
            if lo == 1:
                cur_tot[0] = float(i)
                cur_op[0] = float(i)
            for j in range(lo, hi + 1):
                bj = vm_insts[j - 1]
                if ai_op != bj.op:
                    op_c, fld_c = 1.0, 0.0
                else:
                    op_c = 0.0
                    fld_c = 0.0
                    if ai_ty and bj.dst_type and ai_ty != bj.dst_type:
                        fld_c += 0.25
                    if ai_mod != bj.modifiers:
                        fld_c += 0.25
                    if ai_flg != bj.flags:
                        fld_c += 0.125
                    if ai_ar != len(bj.operands):
                        fld_c += 0.125
                    if fld_c > 0.75:
                        fld_c = 0.75
                sub_t = prev_tot[j - 1] + op_c + fld_c
                del_t = prev_tot[j] + 1.0
                ins_t = cur_tot[j - 1] + 1.0
                if sub_t <= del_t and sub_t <= ins_t:
                    cur_tot[j] = sub_t
                    cur_op[j] = prev_op[j - 1] + op_c
                    cur_fl[j] = prev_fl[j - 1] + fld_c
                elif del_t <= ins_t:
                    cur_tot[j] = del_t
                    cur_op[j] = prev_op[j] + 1.0
                    cur_fl[j] = prev_fl[j]
                else:
                    cur_tot[j] = ins_t
                    cur_op[j] = cur_op[j - 1] + 1.0
                    cur_fl[j] = cur_fl[j - 1]
            prev_tot, prev_op, prev_fl = cur_tot, cur_op, cur_fl
        total_ied = prev_tot[m]
        op_ed = prev_op[m]
        field_ed = prev_fl[m]
        denom = max(n, m, 1)
        sim_pct = max(0.0, 100.0 * (1.0 - total_ied / denom))
        return IRAlignmentResult(
            ied=total_ied,
            op_ed=op_ed,
            field_ed=field_ed,
            r54_len=n,
            vm_len=m,
            similarity_pct=sim_pct,
        )

    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    bt = [[0] * (m + 1) for _ in range(n + 1)]  # 0=diag, 1=del(r54), 2=ins(vm)

    for i in range(1, n + 1):
        dp[i][0] = float(i)
        bt[i][0] = 1
    for j in range(1, m + 1):
        dp[0][j] = float(j)
        bt[0][j] = 2

    for i in range(1, n + 1):
        ai = r54_insts[i - 1]
        row_prev = dp[i - 1]
        row_cur = dp[i]
        bt_cur = bt[i]
        for j in range(1, m + 1):
            op_c, fld_c, _ = _inst_sub_cost(ai, vm_insts[j - 1])
            sub_cost = row_prev[j - 1] + op_c + fld_c
            del_cost = row_prev[j] + 1.0
            ins_cost = row_cur[j - 1] + 1.0
            if sub_cost <= del_cost and sub_cost <= ins_cost:
                row_cur[j] = sub_cost
                bt_cur[j] = 0
            elif del_cost <= ins_cost:
                row_cur[j] = del_cost
                bt_cur[j] = 1
            else:
                row_cur[j] = ins_cost
                bt_cur[j] = 2

    # Backtrace
    op_ed = 0.0
    field_ed = 0.0
    op_subs: Counter = Counter()
    op_dels: Counter = Counter()
    op_inss: Counter = Counter()
    field_diffs: Counter = Counter()
    rows: List[IRAlignmentRow] = []

    i, j = n, m
    while i > 0 or j > 0:
        move = bt[i][j]
        if move == 0 and i > 0 and j > 0:
            a, b = r54_insts[i - 1], vm_insts[j - 1]
            op_c, fld_c, notes = _inst_sub_cost(a, b)
            op_ed += op_c
            field_ed += fld_c
            if op_c > 0:
                op_subs[(a.op, b.op)] += 1
                kind = "SUB"
            elif fld_c > 0:
                for note in notes:
                    field_diffs[(a.op, note)] += 1
                kind = "FIELD"
            else:
                kind = "MATCH"
            if keep_rows:
                rows.append(IRAlignmentRow(kind, a, b, op_c + fld_c, "; ".join(notes)))
            i -= 1
            j -= 1
        elif move == 1 and i > 0:
            a = r54_insts[i - 1]
            op_ed += 1.0
            op_dels[a.op] += 1
            if keep_rows:
                rows.append(IRAlignmentRow("DEL", a, None, 1.0, "missing in mali-llvm"))
            i -= 1
        else:
            b = vm_insts[j - 1]
            op_ed += 1.0
            op_inss[b.op] += 1
            if keep_rows:
                rows.append(IRAlignmentRow("INS", None, b, 1.0, "extra in mali-llvm"))
            j -= 1

    rows.reverse()
    total_ied = op_ed + field_ed
    denom = max(n, m, 1)
    sim_pct = max(0.0, 100.0 * (1.0 - total_ied / denom))
    return IRAlignmentResult(
        ied=total_ied,
        op_ed=op_ed,
        field_ed=field_ed,
        r54_len=n,
        vm_len=m,
        similarity_pct=sim_pct,
        op_subs=op_subs,
        op_dels=op_dels,
        op_inss=op_inss,
        field_diffs=field_diffs,
        rows=rows,
    )


def format_side_by_side(
    aln: IRAlignmentResult,
    left_label: str = "ddk r54p3",
    right_label: str = "mali-llvm",
    max_rows: int = 80,
    show_attribution: bool = True,
    col_width: int = 44,
) -> str:
    """Format a side-by-side canonical IR diff with optional mali-llvm attribution."""
    lines: List[str] = []
    hdr = f"  {'St':<5} | {left_label:<{col_width}} | {right_label:<{col_width}}"
    if show_attribution:
        hdr += " | Attribution (mali-llvm)"
    lines.append(hdr)
    lines.append("  " + "-" * (len(hdr) - 2))

    sym_map = {"MATCH": "==", "FIELD": "~F", "SUB": "!= ", "DEL": "--", "INS": "++"}
    shown = 0
    for row in aln.rows:
        if shown >= max_rows:
            lines.append(f"  ... ({len(aln.rows) - shown} more aligned rows truncated)")
            break
        left_s = row.r54_inst.canonical_text() if row.r54_inst else "<missing>"
        right_s = row.vm_inst.canonical_text() if row.vm_inst else "<missing>"
        if len(left_s) > col_width:
            left_s = left_s[: col_width - 3] + "..."
        if len(right_s) > col_width:
            right_s = right_s[: col_width - 3] + "..."
        st = sym_map.get(row.kind, row.kind[:3])
        line = f"  {st:<5} | {left_s:<{col_width}} | {right_s:<{col_width}}"
        if show_attribution:
            attr_s = ""
            if row.vm_inst and row.vm_inst.attr:
                attr_s = row.vm_inst.attr.format_short()
            elif row.notes and row.kind != "MATCH":
                attr_s = row.notes
            line += f" | {attr_s}"
        lines.append(line)
        shown += 1

    return "\n".join(lines)
