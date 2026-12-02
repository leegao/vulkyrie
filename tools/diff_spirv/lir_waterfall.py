"""First-divergence LIR waterfall comparator and corpus-wide LIR pass-gap profiler.

Compares CMPBE LIR pass-by-pass execution between the DDK r54p3 reference
compiler (`ddk_google_r54p3_compiler --emit lir`) and `mali-valhall-opt --emit lir`.
Aligns repeated pass occurrences via LCS, stops at the earliest diverging LIR
pass (by basic-block count or active LIR node count), and renders a detailed
per-block and per-opcode diagnostic breakdown for root-causing Layer 1 gaps.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import difflib
import re
import subprocess

from .runners import CompilerPaths, _build_r54_env, _map_stage_for_r54, detect_spirv_stage

# Human-readable CMPBE LIR opcode table matching `enum class cmpbe_op` in
# `mali-llvm/include/cmpbe/CmpbeLIRPasses.h`.
CMPBE_OP_NAMES: Tuple[str, ...] = (
    "NOP", "CONST_FLOAT", "CONST_INT", "CONST_VEC", "ALLOCA", "LOAD_VAR",
    "STORE_VAR", "LD_ATTR", "ST_ATTR", "LD_VAR_INTERP", "LD_UNIFORM",
    "LEA_BUF", "LD_BUFFER", "ST_BUFFER", "RODATA_LOAD", "TEX_2D", "TEX_FETCH",
    "TEX_GATHER", "IMAGE_WRITE", "IMAGE_QUERY_SIZE", "FADD", "FSUB", "FMUL",
    "FDIV", "FMA", "FNEG", "FABS", "FFLOOR", "FCEIL", "FFRACT", "FSQRT",
    "FRSQ", "FEXP2", "FLOG2", "FSIN", "FCOS", "FMIN", "FMAX", "FCLAMP",
    "FMIX", "DOT", "IADD", "ISUB", "IMUL", "UDIV", "SDIV", "UMOD", "SREM",
    "INEG", "NOT", "AND", "OR", "XOR", "SHL", "LSHR", "ASHR", "BFINS", "UBFE",
    "SBFE", "BITREV", "BITCOUNT", "UMIN", "SMIN", "UMAX", "SMAX", "UCLAMP",
    "SCLAMP", "CAST_F2S", "CAST_F2U", "CAST_S2F", "CAST_U2F", "CAST_F2F",
    "CAST_I2I", "BITCAST", "FCMP", "ICMP", "LOGICAL_OP", "SELECT", "PHI",
    "VECTOR_COMBINE", "SWIZZLE", "INSERT_ELEMENT", "EMIT_VERTEX",
    "END_PRIMITIVE", "CONTROL_BARRIER", "DPDX", "DPDY", "FIND_UMSB",
    "SUBGROUP_ADD", "IABS", "FREXP", "LDEXP_OP", "ATAN_OP", "PACK_HALF2X16",
    "UNPACK_HALF2X16", "SUBGROUP_BALLOT", "SUBGROUP_SHUFFLE", "IDPADD",
    "MKVEC", "FWIDTH", "ATOMIC_RMW", "SUBGROUP_OP", "ZS_EMIT", "DISCARD",
    "ST_TILE", "BR", "CONDBR", "SWITCH", "RET",
)


def cmpbe_op_name(op_token: str) -> str:
    """Translate `opN` into `CMPBE_OP_NAMES[N]` when in range."""
    if op_token.startswith("op") and op_token[2:].isdigit():
        idx = int(op_token[2:])
        if 0 <= idx < len(CMPBE_OP_NAMES):
            return CMPBE_OP_NAMES[idx]
    return op_token


@dataclass
class LirPassSnapshot:
    """Captured state of a single CMPBE LIR pass checkpoint."""

    step: int
    pass_name: str
    bbs: int
    nodes: int
    top_opcodes: Dict[str, int] = field(default_factory=dict)
    bb_nodes: Dict[str, List[str]] = field(default_factory=dict)
    op_hist: Dict[str, int] = field(default_factory=dict)


@dataclass
class LirWaterfallRow:
    """Aligned comparison of one LIR pass between r54p3 and mali-llvm."""

    pass_name: str
    occ: int
    r54: Optional[LirPassSnapshot]
    vm: Optional[LirPassSnapshot]
    d_bb: int
    d_nodes: int
    diverged: bool


@dataclass
class LirWaterfallResult:
    """Complete LIR waterfall comparison for a single SPIR-V shader."""

    shader: str
    stage: str
    r54_ok: bool
    vm_ok: bool
    r54_err: str = ""
    vm_err: str = ""
    rows: List[LirWaterfallRow] = field(default_factory=list)
    first_div_idx: Optional[int] = None


_LIR_PASS_HDR_RE = re.compile(
    r"^===\s*\[CMPBE LIR PASS #(\d+):\s*([^\]]+)\]\s*BBs=(\d+)\s+LIRNodes=(\d+)"
    r"(?:\s+TopOpcodes=\{([^}]*)\})?\s*===$"
)
_LIR_NODE_RE = re.compile(r"^%\d+\s*=\s*([A-Za-z0-9_.\-]+)")


def _parse_top_opcodes(raw: Optional[str]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    if not raw:
        return out
    for part in raw.split(","):
        part = part.strip()
        if ":" in part:
            k, v = part.rsplit(":", 1)
            try:
                out[k.strip()] = int(v.strip())
            except ValueError:
                pass
    return out


def parse_lir_passes(stdout_text: str, *, drop_empty_oracle: bool = False) -> List[LirPassSnapshot]:
    """Parse all `=== [CMPBE LIR PASS ...] ===` blocks from `--emit lir` output."""
    snaps: List[LirPassSnapshot] = []
    cur: Optional[LirPassSnapshot] = None
    cur_bb = "entry"
    for raw_line in stdout_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = _LIR_PASS_HDR_RE.match(line)
        if m:
            cur = LirPassSnapshot(
                step=int(m.group(1)),
                pass_name=m.group(2).strip(),
                bbs=int(m.group(3)),
                nodes=int(m.group(4)),
                top_opcodes=_parse_top_opcodes(m.group(5)),
            )
            snaps.append(cur)
            cur_bb = "entry"
            continue
        if line.startswith("==="):
            cur = None
            continue
        if cur is None:
            continue
        if line.endswith(":") and not line.startswith("%"):
            cur_bb = line[:-1]
            cur.bb_nodes.setdefault(cur_bb, [])
            continue
        mn = _LIR_NODE_RE.match(line)
        if mn:
            op_tok = mn.group(1)
            cur.bb_nodes.setdefault(cur_bb, []).append(line)
            cur.op_hist[op_tok] = cur.op_hist.get(op_tok, 0) + 1

    if drop_empty_oracle:
        # In r54p3, module-scoped or skipped LIR passes report BBs=0 LIRNodes=0.
        snaps = [s for s in snaps if not (s.bbs == 0 and s.nodes == 0)]
    return snaps


def align_lir_passes(
    r54_snaps: List[LirPassSnapshot],
    vm_snaps: List[LirPassSnapshot],
) -> List[LirWaterfallRow]:
    """Align r54p3 and mali-llvm LIR pass sequences via Longest Common Subsequence."""
    n, m = len(r54_snaps), len(vm_snaps)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        rn = r54_snaps[i].pass_name
        for j in range(m - 1, -1, -1):
            if rn == vm_snaps[j].pass_name:
                dp[i][j] = 1 + dp[i + 1][j + 1]
            else:
                dp[i][j] = dp[i + 1][j] if dp[i + 1][j] >= dp[i][j + 1] else dp[i][j + 1]

    matched_pairs: List[Tuple[Optional[LirPassSnapshot], Optional[LirPassSnapshot]]] = []
    i = j = 0
    while i < n and j < m:
        if r54_snaps[i].pass_name == vm_snaps[j].pass_name:
            matched_pairs.append((r54_snaps[i], vm_snaps[j]))
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            matched_pairs.append((r54_snaps[i], None))
            i += 1
        else:
            j += 1
    while i < n:
        matched_pairs.append((r54_snaps[i], None))
        i += 1

    occ_counts: Dict[str, int] = defaultdict(int)
    rows: List[LirWaterfallRow] = []
    for r_s, v_s in matched_pairs:
        pname = r_s.pass_name if r_s is not None else v_s.pass_name
        occ_counts[pname] += 1
        occ = occ_counts[pname]
        if r_s is not None and v_s is not None:
            d_bb = v_s.bbs - r_s.bbs
            d_nodes = v_s.nodes - r_s.nodes
            diverged = (d_bb != 0) or (d_nodes != 0)
        else:
            d_bb = 0
            d_nodes = 0
            diverged = False
        rows.append(
            LirWaterfallRow(
                pass_name=pname,
                occ=occ,
                r54=r_s,
                vm=v_s,
                d_bb=d_bb,
                d_nodes=d_nodes,
                diverged=diverged,
            )
        )
    return rows


def _exec_lir_cmd(cmd: List[str], *, env: Optional[Dict[str, str]], timeout: int) -> Tuple[bool, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            timeout=timeout,
            env=env,
        )
        ok = proc.returncode == 0
        err = "" if ok else (proc.stderr.strip()[:200] or f"rc={proc.returncode}")
        return ok, proc.stdout, err
    except subprocess.TimeoutExpired:
        return False, "", f"timeout({timeout}s)"
    except Exception as exc:
        return False, "", str(exc)


def run_lir_waterfall(
    spv_path: Path,
    bins: CompilerPaths,
    stage: str = "auto",
    timeout: int = 20,
    *,
    emit_full_r54: bool = True,
) -> LirWaterfallResult:
    """Execute both compilers with LIR emission and align their LIR pass traces."""
    spv_str = str(spv_path)
    resolved_stage = detect_spirv_stage(spv_str) if stage == "auto" else stage
    r54_cmd = [
        bins.r54_oracle,
        "--spirv", spv_str,
        "--stage", _map_stage_for_r54(resolved_stage),
        "--emit", "lir-full" if emit_full_r54 else "lir",
        "--timeout", str(max(5, timeout - 2)),
    ]
    vm_cmd = [
        bins.mali_llvm,
        "--spirv", spv_str,
        "--stage", resolved_stage,
        "--reference-r54p3",
        "--emit", "lir",
    ]
    r54_ok, r54_out, r54_err = _exec_lir_cmd(r54_cmd, env=_build_r54_env(bins.r54_oracle), timeout=timeout)
    vm_ok, vm_out, vm_err = _exec_lir_cmd(vm_cmd, env=None, timeout=timeout)
    res = LirWaterfallResult(
        shader=spv_str,
        stage=resolved_stage,
        r54_ok=r54_ok,
        vm_ok=vm_ok,
        r54_err=r54_err,
        vm_err=vm_err,
    )
    if not (r54_ok and vm_ok):
        return res

    r54_snaps = parse_lir_passes(r54_out, drop_empty_oracle=True)
    vm_snaps = parse_lir_passes(vm_out, drop_empty_oracle=False)
    res.rows = align_lir_passes(r54_snaps, vm_snaps)
    for idx, row in enumerate(res.rows):
        if row.diverged:
            res.first_div_idx = idx
            break
    return res


def _fmt_hist(hist: Dict[str, int], *, translate: bool = False, limit: int = 4) -> str:
    if not hist:
        return "-"
    items = sorted(hist.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
    parts = [f"{cmpbe_op_name(k) if translate else k}:{v}" for k, v in items]
    return ",".join(parts)



_VM_TO_CANON_OP = {
    "CONST_INT": "CONST",
    "CONST_FLOAT": "CONST",
    "CONST_VEC": "CONST",
    "LD_BUFFER": "LD_BUF",
    "ST_BUFFER": "ST_BUF",
    "LD_VAR_INTERP": "LD_VAR",
    "BR": "BRANCH",
    "CONDBR": "COND_BRANCH",
    "VECTOR_COMBINE": "COMBINE",
    "SWIZZLE": "EXTRACT",
}


def _canonical_lir_op(op_token: str, *, is_vm: bool) -> str:
    """Normalize r54p3 (`CONST.i32`) and mali-llvm (`op2`) opcodes to comparable keys."""
    if is_vm:
        name = cmpbe_op_name(op_token)
        return _VM_TO_CANON_OP.get(name, name)
    base = op_token.split(".", 1)[0]
    return base


def _format_vm_node_line(nline: str) -> str:
    """Replace raw `opN` token in a mali-llvm LIR line with its readable opcode name."""
    m = _LIR_NODE_RE.match(nline)
    if not m:
        return nline
    tok = m.group(1)
    readable = cmpbe_op_name(tok)
    if readable == tok:
        return nline
    return nline[: m.start(1)] + readable + nline[m.end(1) :]


def _flatten_bb_nodes(snap: LirPassSnapshot, *, is_vm: bool) -> Tuple[List[str], List[str]]:
    """Flatten a snapshot's BBs and nodes into (align_keys, display_lines)."""
    keys: List[str] = []
    display: List[str] = []
    for bb_name, nodes in snap.bb_nodes.items():
        keys.append("<BB>")
        display.append(f"[{bb_name}] ({len(nodes)} nodes)")
        for nline in nodes:
            m = _LIR_NODE_RE.match(nline)
            op_tok = m.group(1) if m else nline
            keys.append(_canonical_lir_op(op_tok, is_vm=is_vm))
            display.append(_format_vm_node_line(nline) if is_vm else nline)
    return keys, display


def format_lir_side_by_side(
    r54_snap: LirPassSnapshot,
    vm_snap: LirPassSnapshot,
    pass_label: str,
    *,
    max_rows: int = 60,
    col_width: int = 52,
) -> List[str]:
    """Render an aligned two-sided side-by-side LIR diff between r54p3 and mali-llvm."""
    r_keys, r_disp = _flatten_bb_nodes(r54_snap, is_vm=False)
    v_keys, v_disp = _flatten_bb_nodes(vm_snap, is_vm=True)

    sm = difflib.SequenceMatcher(a=r_keys, b=v_keys, autojunk=False)
    aligned: List[Tuple[str, str, str]] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                aligned.append(("==", r_disp[i1 + k], v_disp[j1 + k]))
        elif tag == "replace":
            n_r = i2 - i1
            n_v = j2 - j1
            n_common = min(n_r, n_v)
            for k in range(n_common):
                aligned.append(("!=", r_disp[i1 + k], v_disp[j1 + k]))
            for k in range(n_common, n_r):
                aligned.append(("--", r_disp[i1 + k], "<missing>"))
            for k in range(n_common, n_v):
                aligned.append(("++", "<missing>", v_disp[j1 + k]))
        elif tag == "delete":
            for k in range(i1, i2):
                aligned.append(("--", r_disp[k], "<missing>"))
        elif tag == "insert":
            for k in range(j1, j2):
                aligned.append(("++", "<missing>", v_disp[k]))

    def _trunc(s: str) -> str:
        return s if len(s) <= col_width else s[: col_width - 3] + "..."

    out: List[str] = []
    out.append(
        f"  {'St':3s} | {f'r54p3 ({pass_label})':{col_width}s} | {f'mali-llvm ({pass_label})':{col_width}s}"
    )
    out.append("  " + "-" * (col_width * 2 + 10))
    for st, r_s, v_s in aligned[:max_rows]:
        out.append(f"  {st:3s} | {_trunc(r_s):{col_width}s} | {_trunc(v_s):{col_width}s}")
    if len(aligned) > max_rows:
        out.append(f"  ... ({len(aligned) - max_rows} more aligned rows truncated)")

    # Canonical opcode delta summary
    r_cnt = Counter(k for k in r_keys if k != "<BB>")
    v_cnt = Counter(k for k in v_keys if k != "<BB>")
    all_ops = sorted(set(r_cnt) | set(v_cnt))
    deltas = [(op, v_cnt[op] - r_cnt[op], r_cnt[op], v_cnt[op]) for op in all_ops if v_cnt[op] != r_cnt[op]]
    if deltas:
        deltas.sort(key=lambda x: (-abs(x[1]), x[0]))
        summary = ", ".join(f"{op}:{r}->{v}({d:+d})" for op, d, r, v in deltas[:12])
        out.append("")
        out.append(f"  Canonical Op Deltas (r54->vm): {summary}")
    return out


def format_lir_waterfall_report(
    res: LirWaterfallResult,
    *,
    stop_on_first: bool = True,
    max_rows: int = 45,
) -> str:
    """Format a single-shader LIR waterfall report for terminal inspection."""
    lines: List[str] = []
    lines.append("=" * 114)
    lines.append(f" LIR FIRST-DIVERGENCE WATERFALL | {res.shader} | stage={res.stage}")
    lines.append("=" * 114)
    if not res.r54_ok or not res.vm_ok:
        lines.append(f"  ERROR: r54_ok={res.r54_ok} ({res.r54_err}) | vm_ok={res.vm_ok} ({res.vm_err})")
        return "\n".join(lines)

    lines.append(
        f"  {'Pass':34s} | {'r54 BB/N':>10s} | {'vm BB/N':>10s} | {'dBB':>4s} | {'dN':>5s} | "
        f"{'r54 TopOpcodes':20s} | {'Status'}"
    )
    lines.append("  " + "-" * 110)

    display_rows = res.rows
    if stop_on_first and res.first_div_idx is not None:
        display_rows = res.rows[: res.first_div_idx + 1]

    for idx, row in enumerate(display_rows):
        label = row.pass_name if row.occ == 1 else f"{row.pass_name}#{row.occ}"
        r_str = f"{row.r54.bbs}/{row.r54.nodes}" if row.r54 else "-"
        v_str = f"{row.vm.bbs}/{row.vm.nodes}" if row.vm else "-"
        dbb_str = f"{row.d_bb:+d}" if (row.r54 and row.vm) else "-"
        dn_str = f"{row.d_nodes:+d}" if (row.r54 and row.vm) else "-"
        r_top = _fmt_hist(row.r54.top_opcodes, limit=3) if row.r54 else "-"
        if row.r54 is None or row.vm is None:
            st = "UNMATCHED"
        elif idx == res.first_div_idx:
            st = "FIRST DIV"
        elif row.diverged:
            st = "DIV"
        else:
            st = "MATCH"
        lines.append(
            f"  {label:34s} | {r_str:>10s} | {v_str:>10s} | {dbb_str:>4s} | {dn_str:>5s} | "
            f"{r_top:20s} | {st}"
        )

    if res.first_div_idx is None:
        lines.append("\n  Result: ALL matched CMPBE LIR passes match in BBs and LIRNodes!")
        return "\n".join(lines)

    div_row = res.rows[res.first_div_idx]
    lines.append("")
    lines.append(
        f"--- First Diverging LIR Pass: {div_row.pass_name}#{div_row.occ} "
        f"(r54={div_row.r54.bbs} BBs / {div_row.r54.nodes} nodes vs "
        f"vm={div_row.vm.bbs} BBs / {div_row.vm.nodes} nodes, "
        f"dBB={div_row.d_bb:+d}, dNodes={div_row.d_nodes:+d}) ---"
    )
    if div_row.r54 and div_row.r54.top_opcodes:
        lines.append(f"  r54p3 TopOpcodes : {_fmt_hist(div_row.r54.top_opcodes, limit=8)}")
    if div_row.r54 and div_row.r54.bb_nodes:
        r_bb_summary = ", ".join(f"{bb.split()[0]}:{len(ns)}" for bb, ns in div_row.r54.bb_nodes.items())
        lines.append(f"  r54p3 BBs        : {r_bb_summary or '(none)'}")
    if div_row.vm:
        bb_summary = ", ".join(f"{bb}:{len(ns)}" for bb, ns in div_row.vm.bb_nodes.items())
        lines.append(f"  mali-llvm BBs    : {bb_summary or '(none)'}")
        lines.append(f"  mali-llvm Ops    : {_fmt_hist(div_row.vm.op_hist, translate=True, limit=12)}")
    if div_row.r54 and div_row.vm and div_row.r54.bb_nodes:
        pass_label = div_row.pass_name if div_row.occ == 1 else f"{div_row.pass_name}#{div_row.occ}"
        lines.append("")
        lines.append(f"--- Side-by-Side LIR Diff at First Divergence: {pass_label} (up to {max_rows} rows) ---")
        lines.extend(format_lir_side_by_side(div_row.r54, div_row.vm, pass_label, max_rows=max_rows))
    elif div_row.vm:
        lines.append("")
        lines.append(f"  mali-llvm LIR nodes at {div_row.pass_name} (up to {max_rows} lines):")
        shown = 0
        for bb_name, nodes in div_row.vm.bb_nodes.items():
            lines.append(f"    {bb_name}: ({len(nodes)} nodes)")
            for nline in nodes:
                if shown >= max_rows:
                    lines.append(f"    ... ({div_row.vm.nodes - shown} more nodes truncated)")
                    break
                m = _LIR_NODE_RE.match(nline)
                op_label = cmpbe_op_name(m.group(1)) if m else ""
                lines.append(f"      {nline:42s}  ; {op_label}")
                shown += 1
            if shown >= max_rows:
                break

    return "\n".join(lines)


def run_lir_waterfall_sweep(
    spv_files: List[Path],
    bins: CompilerPaths,
    *,
    jobs: int = 4,
    timeout: int = 20,
) -> Tuple[dict, str]:
    """Run LIR waterfall across a directory of SPIR-V shaders and aggregate per-pass gaps."""
    results: List[LirWaterfallResult] = []
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        futs = {ex.submit(run_lir_waterfall, p, bins, "auto", timeout, emit_full_r54=False): p for p in spv_files}
        for fut in as_completed(futs):
            results.append(fut.result())
    results.sort(key=lambda r: r.shader)

    pass_order: List[str] = []
    pass_stats: Dict[str, Dict[str, float]] = {}
    first_div_counts: Counter = Counter()
    ok_count = 0
    exact_all_count = 0

    for res in results:
        if not (res.r54_ok and res.vm_ok):
            first_div_counts["COMPILE_ERROR"] += 1
            continue
        ok_count += 1
        if res.first_div_idx is None:
            exact_all_count += 1
            first_div_counts["EXACT_LIR_MATCH"] += 1
        else:
            dr = res.rows[res.first_div_idx]
            key = dr.pass_name if dr.occ == 1 else f"{dr.pass_name}#{dr.occ}"
            first_div_counts[key] += 1

        for row in res.rows:
            if row.r54 is None or row.vm is None:
                continue
            key = row.pass_name if row.occ == 1 else f"{row.pass_name}#{row.occ}"
            if key not in pass_stats:
                pass_order.append(key)
                pass_stats[key] = {
                    "n": 0,
                    "bb_match": 0,
                    "node_match": 0,
                    "both_match": 0,
                    "r54_bb": 0.0,
                    "vm_bb": 0.0,
                    "r54_n": 0.0,
                    "vm_n": 0.0,
                    "abs_dbb": 0.0,
                    "abs_dn": 0.0,
                }
            st = pass_stats[key]
            st["n"] += 1
            if row.d_bb == 0:
                st["bb_match"] += 1
            if row.d_nodes == 0:
                st["node_match"] += 1
            if not row.diverged:
                st["both_match"] += 1
            st["r54_bb"] += row.r54.bbs
            st["vm_bb"] += row.vm.bbs
            st["r54_n"] += row.r54.nodes
            st["vm_n"] += row.vm.nodes
            st["abs_dbb"] += abs(row.d_bb)
            st["abs_dn"] += abs(row.d_nodes)

    lines: List[str] = []
    lines.append("=" * 116)
    lines.append(
        f" CORPUS LIR PASS-BY-PASS GAP REPORT (N={len(spv_files)} | Compiled={ok_count}/{len(spv_files)} | "
        f"ExactAllLIR={exact_all_count}/{ok_count})"
    )
    lines.append("=" * 116)
    lines.append(
        f"  {'LIR Pass':34s} | {'N':>4s} | {'BB==%':>6s} | {'N==%':>6s} | "
        f"{'r54 BB/N':>11s} | {'vm BB/N':>11s} | {'|dBB|':>6s} | {'|dNodes|':>8s}"
    )
    lines.append("  " + "-" * 112)
    summary_passes: Dict[str, dict] = {}
    for key in pass_order:
        st = pass_stats[key]
        n = int(st["n"])
        if n == 0:
            continue
        bb_pct = 100.0 * st["bb_match"] / n
        n_pct = 100.0 * st["node_match"] / n
        r54_bb = st["r54_bb"] / n
        vm_bb = st["vm_bb"] / n
        r54_n = st["r54_n"] / n
        vm_n = st["vm_n"] / n
        abs_dbb = st["abs_dbb"] / n
        abs_dn = st["abs_dn"] / n
        summary_passes[key] = {
            "n": n,
            "bb_exact_pct": round(bb_pct, 2),
            "node_exact_pct": round(n_pct, 2),
            "mean_r54_bb": round(r54_bb, 2),
            "mean_vm_bb": round(vm_bb, 2),
            "mean_r54_nodes": round(r54_n, 2),
            "mean_vm_nodes": round(vm_n, 2),
            "mean_abs_dbb": round(abs_dbb, 2),
            "mean_abs_dnodes": round(abs_dn, 2),
        }
        lines.append(
            f"  {key:34s} | {n:4d} | {bb_pct:5.1f}% | {n_pct:5.1f}% | "
            f"{r54_bb:4.1f}/{r54_n:6.1f} | {vm_bb:4.1f}/{vm_n:6.1f} | "
            f"{abs_dbb:6.2f} | {abs_dn:8.2f}"
        )

    lines.append("")
    lines.append("--- First Diverging LIR Pass Distribution ---")
    for pname, cnt in first_div_counts.most_common():
        lines.append(f"  {pname:36s}: {cnt:4d}")

    payload = {
        "total_shaders": len(spv_files),
        "compiled_both": ok_count,
        "exact_all_lir": exact_all_count,
        "first_div_counts": dict(first_div_counts),
        "passes": summary_passes,
        "shaders": [
            {
                "shader": Path(r.shader).name,
                "stage": r.stage,
                "r54_ok": r.r54_ok,
                "vm_ok": r.vm_ok,
                "first_div_pass": (
                    None
                    if r.first_div_idx is None
                    else (
                        r.rows[r.first_div_idx].pass_name
                        if r.rows[r.first_div_idx].occ == 1
                        else f"{r.rows[r.first_div_idx].pass_name}#{r.rows[r.first_div_idx].occ}"
                    )
                ),
                "legalize_cfg": (
                    {
                        "r54_bb": r.rows[0].r54.bbs,
                        "vm_bb": r.rows[0].vm.bbs,
                        "r54_nodes": r.rows[0].r54.nodes,
                        "vm_nodes": r.rows[0].vm.nodes,
                    }
                    if r.rows and r.rows[0].r54 and r.rows[0].vm
                    else None
                ),
            }
            for r in results
        ],
    }
    return payload, "\n".join(lines)


def extract_pass_block(raw_text: str, pass_name: str, occ: int = 1) -> Optional[str]:
    """Extract the full header + body lines for the Nth occurrence of pass_name."""
    lines = raw_text.splitlines()
    seen = 0
    capturing = False
    out: List[str] = []
    for line in lines:
        m = _LIR_PASS_HDR_RE.match(line.strip())
        if m:
            if capturing:
                break
            pname = m.group(2).strip()
            if pname == pass_name:
                seen += 1
                if seen == occ:
                    capturing = True
                    out.append(line)
            continue
        if capturing:
            if line.startswith("===") or line.startswith("---"):
                break
            out.append(line)
    return "\n".join(out) if out else None


def run_lir_full_diff(
    spv_path: Path,
    paths: CompilerPaths,
    pass_spec: str,
    stage: str = "auto",
) -> str:
    """Side-by-side full LIR dump of r54p3 (--emit lir-full) vs mali-llvm (--emit lir)."""
    pass_name = pass_spec
    occ = 1
    if "#" in pass_spec:
        parts = pass_spec.rsplit("#", 1)
        pass_name = parts[0]
        try:
            occ = max(1, int(parts[1]))
        except ValueError:
            occ = 1

    resolved_stage = (detect_spirv_stage(spv_path) if (not stage or stage == "auto") else stage) or "auto"
    oracle_bin = Path(paths.r54_oracle)
    full_oracle = Path(spv_path).resolve().parents[3] / "oracles_repo" / "build" / "ddk_google_r54p3_compiler"
    if full_oracle.exists():
        oracle_bin = full_oracle
    r54_cmd = [
        str(oracle_bin),
        "--emit", "lir-full",
        "--pass", pass_name,
        "--stage", _map_stage_for_r54(resolved_stage),
        "--spirv", str(spv_path),
    ]
    vm_cmd = [
        str(paths.mali_llvm),
        "--emit", "lir",
        "--reference-r54p3",
        "--stage", resolved_stage,
        "--spirv", str(spv_path),
    ]
    r54_proc = subprocess.run(
        r54_cmd, capture_output=True, text=True, timeout=60, env=_build_r54_env(str(oracle_bin))
    )
    vm_proc = subprocess.run(vm_cmd, capture_output=True, text=True, timeout=60)

    r54_block = extract_pass_block(r54_proc.stdout + "\n" + r54_proc.stderr, pass_name, occ)
    vm_block = extract_pass_block(vm_proc.stdout + "\n" + vm_proc.stderr, pass_name, occ)

    out = [
        "=" * 100,
        f" FULL LIR SIDE-BY-SIDE: {spv_path.name} ({resolved_stage}) @ {pass_name}#{occ}",
        "=" * 100,
        "--- r54p3 (--emit lir-full) ---",
        r54_block if r54_block else f"<not found: {pass_name}#{occ}>",
        "",
        "--- mali-llvm (--emit lir) ---",
        vm_block if vm_block else f"<not found: {pass_name}#{occ}>",
        "=" * 100,
    ]
    return "\n".join(out)
