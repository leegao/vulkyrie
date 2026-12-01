"""Unified canonical IR parser and disassembler for ddk_google_r54p3_compiler and mali-llvm.

Parses intermediate pass dumps across all four compiler layers (LIR, LLVM-IR,
Valhall MIR / ISA-IR, and final Valhall ISA) into a single CanonicalProgram
representation and renders both compilers in the exact same textual disasm format.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Dict, List, Optional, Tuple

from ..disasm_norm import ValhallInst, parse_mali_llvm_disasm, parse_oracle_disasm


@dataclass
class AttrInfo:
    """Debug-mode instruction attribution parsed from mali-llvm `; @attr ...` comments."""

    attr_id: str = ""
    created_by: str = ""
    touched_by: List[str] = field(default_factory=list)
    origin: str = ""

    def format_short(self) -> str:
        parts: List[str] = []
        if self.attr_id:
            parts.append(self.attr_id)
        if self.created_by:
            parts.append(f"+{self.created_by}")
        if self.touched_by:
            parts.append(f"~{','.join(self.touched_by)}")
        if self.origin:
            parts.append(f"<-{self.origin}")
        return " ".join(parts)


@dataclass
class CanonicalInst:
    """Normalized instruction shared across LIR, LLVM-IR, MIR, and ISA layers."""

    layer: str                                # "LIR", "LLVM-IR", "MIR", "ISA"
    bb: str                                   # Normalized basic block label (e.g. "bb0")
    op: str                                   # Canonical opcode root
    dst_type: str = ""                        # Normalized result type (e.g. "f32", "v4f32", "i32")
    operands: Tuple[str, ...] = field(default_factory=tuple)
    flags: Tuple[str, ...] = field(default_factory=tuple)
    modifiers: Tuple[str, ...] = field(default_factory=tuple)
    raw: str = ""
    attr: Optional[AttrInfo] = None

    def canonical_text(self) -> str:
        """Render instruction in the unified cross-compiler canonical disasm format."""
        parts: List[str] = [self.op]
        if self.dst_type:
            parts[0] = f"{self.op}.{self.dst_type}"
        if self.modifiers:
            parts[0] += "." + ".".join(self.modifiers)
        if self.operands:
            parts.append(", ".join(self.operands))
        if self.flags:
            parts.append("[" + " ".join(self.flags) + "]")
        return " ".join(parts)


@dataclass
class CanonicalProgram:
    """Canonicalized single-pass IR snapshot from one compiler."""

    layer: str
    pass_name: str
    compiler: str
    blocks: int
    insts: List[CanonicalInst]
    raw_text: str = ""


_ATTR_RE = re.compile(
    r";\s*@attr\s+id=([^\s]+)(?:\s+created=([^\s]+))?(?:\s+touched=\[([^\]]*)\])?(?:\s+origin=([^\s]+))?"
)


def _extract_attr(line: str) -> Tuple[str, Optional[AttrInfo]]:
    m = _ATTR_RE.search(line)
    if not m:
        return line, None
    touched = [x.strip() for x in (m.group(3) or "").split(",") if x.strip()]
    info = AttrInfo(
        attr_id=m.group(1) or "",
        created_by=m.group(2) or "",
        touched_by=touched,
        origin=m.group(4) or "",
    )
    return line[: m.start()].rstrip(), info


# ---------------------------------------------------------------------------
# Layer 2: LLVM-IR Canonicalization (LIR2LLVM + NewPM)
# ---------------------------------------------------------------------------

# Maps numeric @llvm.bifrost.<id> intrinsics emitted by mali-llvm to the
# symbolic @llvm.bifrost.<name> intrinsics emitted by ddk_google_r54p3_compiler.
_BIFROST_INTRINSIC_CANON: Dict[str, str] = {
    "llvm.bifrost.2587": "llvm.bifrost.get.attribute.index",
    "llvm.bifrost.2588": "llvm.bifrost.get.buffer.of",
    "llvm.bifrost.2590": "llvm.bifrost.get.cumulative.coverage",
    "llvm.bifrost.2598": "llvm.bifrost.get.internal.blend.descriptor",
    "llvm.bifrost.get.blend.descriptor": "llvm.bifrost.get.internal.blend.descriptor",
    "llvm.bifrost.2610": "llvm.bifrost.get.sample.centroid.id",
    "llvm.bifrost.2651": "llvm.bifrost.ld.attr",
    "llvm.bifrost.2665": "llvm.bifrost.ld.uniform",
    "llvm.bifrost.2667": "llvm.bifrost.ld.var",
    "llvm.bifrost.2473": "llvm.bifrost.atest",
    "llvm.bifrost.2479": "llvm.bifrost.blend",
    "llvm.bifrost.2508": "llvm.bifrost.discard",
    "llvm.bifrost.2826": "llvm.bifrost.st.var",
    "llvm.bifrost.2827": "llvm.bifrost.st.pos",
    "llvm.mali.isnan": "llvm.bifrost.isnan",
    "llvm.mali.fclamp": "llvm.mali.fclamp",
    "llvm.mali.fneg": "fneg",
    "llvm.mali.tex.2d": "llvm.bifrost.texture",
    "llvm.bifrost.texture.conv": "llvm.bifrost.texture",
    "llvm.bifrost.ld.var.sys.center": "llvm.bifrost.ld.var.sys",
}

_LLVM_TYPE_PAT = re.compile(r"<(\d+)\s*x\s*(float|half|double|i\d+)>|\b(float|half|double|i1|i8|i16|i32|i64|void)\b")


def _norm_llvm_type(raw_ty: str) -> str:
    s = raw_ty.strip()
    m = re.match(r"^<(\d+)\s*x\s*(float|half|double|i\d+)>$", s)
    if m:
        elem = {"float": "f32", "half": "f16", "double": "f64"}.get(m.group(2), m.group(2))
        return f"v{m.group(1)}{elem}"
    return {"float": "f32", "half": "f16", "double": "f64"}.get(s, s)


def _canon_intrinsic_name(raw_name: str) -> str:
    name = raw_name.lstrip("@")
    # Strip trailing overload suffixes like .v4f32, .f32, .i1.f32, .f16
    base = re.sub(r"(\.(v\d+)?[fi]\d+)+$", "", name)
    if base in _BIFROST_INTRINSIC_CANON:
        return _BIFROST_INTRINSIC_CANON[base]
    # Check prefix matches (e.g., llvm.bifrost.texture.conv.*)
    for prefix, target in _BIFROST_INTRINSIC_CANON.items():
        if base.startswith(prefix):
            return target
    return base


def _norm_llvm_const(tok: str) -> str:
    t = tok.strip()
    if re.match(r"^-?\d+\.\d+([eE][+-]?\d+)?$", t):
        try:
            v = float(t)
            return f"#{v:.4g}"
        except ValueError:
            return t
    if re.match(r"^0x[0-9a-fA-F]+$", t):
        # IEEE-754 double hex literal used by LLVM IR (e.g. 0x4000000000000000 == 2.0)
        if len(t) == 18:
            import struct
            try:
                v = struct.unpack(">d", bytes.fromhex(t[2:]))[0]
                return f"#{v:.4g}"
            except Exception:
                pass
        return t.lower()
    if re.match(r"^-?\d+$", t):
        return f"#{t}"
    return t


def _split_llvm_pass_blocks(raw_text: str) -> List[Tuple[str, str]]:
    """Split multi-pass LLVM IR stdout into (pass_name, body) chunks."""
    header_re = re.compile(r"^===\s*\[(?:NewPM PASS|LIR2LLVM PASS|STAGE|PASS):\s*([^\]]+)\](.*)===$")
    chunks: List[Tuple[str, List[str]]] = []
    cur_name: Optional[str] = None
    cur_lines: List[str] = []
    for line in raw_text.splitlines():
        m = header_re.match(line.strip())
        if m:
            if cur_name is not None:
                chunks.append((cur_name, cur_lines))
            ddk_m = re.search(r"\(ddk=([^)]+)\)", m.group(2))
            cur_name = ddk_m.group(1).strip() if ddk_m else m.group(1).strip()
            cur_lines = []
        elif cur_name is not None:
            cur_lines.append(line)
    if cur_name is not None:
        chunks.append((cur_name, cur_lines))
    return [(n, "\n".join(ls)) for n, ls in chunks]


def parse_llvm_ir_dump(
    raw_text: str,
    compiler: str,
    pass_name: str = "llvm-ir",
    occurrence: int = 0,
) -> CanonicalProgram:
    """Parse oracle or mali-llvm LLVM-IR dump into a CanonicalProgram."""
    chunks = _split_llvm_pass_blocks(raw_text)
    selected_text = raw_text
    selected_pass = pass_name
    if chunks:
        pn_low = (pass_name or "").lower()
        pn_strip = pn_low[:-4] if pn_low.endswith("pass") and len(pn_low) > 4 else pn_low
        matched = [
            c for c in chunks
            if pn_low and (
                c[0].lower() == pn_low
                or pn_low in c[0].lower()
                or (pn_strip and c[0].lower() == pn_strip)
            )
        ]
        pool = matched if matched else chunks
        idx = min(occurrence, len(pool) - 1)
        selected_pass, selected_text = pool[idx]

    insts: List[CanonicalInst] = []
    ssa_map: Dict[str, str] = {}
    bb_count = 0
    cur_bb = "bb0"
    in_fn = False

    def map_ssa(name: str) -> str:
        if name not in ssa_map:
            ssa_map[name] = f"%v{len(ssa_map)}"
        return ssa_map[name]

    for raw_line in selected_text.splitlines():
        clean_line, attr = _extract_attr(raw_line)
        # Strip trailing LLVM IR comments (; preds = ..., ; ...)
        if ";" in clean_line:
            clean_line = clean_line.split(";", 1)[0]
        s = clean_line.strip()
        if not s:
            continue
        if s.startswith("define "):
            in_fn = True
            bb_count = max(bb_count, 1)
            cur_bb = "bb0"
            continue
        if not in_fn:
            continue
        if s == "}":
            break
        if s.endswith(":") and not s.startswith("%"):
            cur_bb = f"bb{bb_count}"
            bb_count += 1
            continue

        # Strip trailing metadata/comments (!foo, [offset=N], /* ... */)
        body = re.sub(r"/\*.*?\*/", "", s)
        body = re.sub(r"\[offset=\d+\]", "", body)
        body = re.sub(r"\s+![A-Za-z0-9_.-]+(\s+![0-9]+)?", "", body).strip()

        dst_ssa: Optional[str] = None
        if body.startswith("%") and "=" in body:
            lhs, rhs = body.split("=", 1)
            dst_ssa = lhs.strip()
            map_ssa(dst_ssa)
            body = rhs.strip()

        # Extract fast-math / integer flags
        flags: List[str] = []
        toks = body.split()
        if not toks:
            continue
        op = toks[0]
        rest = body[len(op):].strip()

        # Handle `call [flags] [ret_ty] @callee(...)`
        dst_type = ""
        operands: List[str] = []
        if op == "call":
            # Consume fast-math flags before return type or @callee
            f_toks = rest.split()
            idx = 0
            while idx < len(f_toks) and f_toks[idx] in ("contract", "nnan", "ninf", "nsz", "arcp", "fast", "malinnan", "tail", "musttail"):
                if f_toks[idx] in ("nsz", "nnan", "contract", "fast"):
                    flags.append(f_toks[idx])
                idx += 1
            rest_after_flags = " ".join(f_toks[idx:])
            at_pos = rest_after_flags.find("@")
            if at_pos >= 0:
                ty_part = rest_after_flags[:at_pos].strip()
                # Strip function pointer signature like `(float, float, ...)`
                ty_part = re.sub(r"\([^)]*\)", "", ty_part).strip()
                m_ty = _LLVM_TYPE_PAT.search(ty_part)
                if m_ty:
                    dst_type = _norm_llvm_type(m_ty.group(0))
                callee_and_args = rest_after_flags[at_pos:]
                m_cal = re.match(r"^(@[A-Za-z0-9_.$]+)\s*(.*)$", callee_and_args)
                if m_cal:
                    canon_callee = _canon_intrinsic_name(m_cal.group(1))
                    if canon_callee == "fneg":
                        op = "fneg"
                    else:
                        op = f"call:@{canon_callee}"
                    arg_str = m_cal.group(2).strip()
                    if arg_str.startswith("(") and arg_str.endswith(")"):
                        arg_str = arg_str[1:-1]
                    for arg in [a.strip() for a in arg_str.split(",") if a.strip()]:
                        # Strip leading type token(s)
                        a_clean = re.sub(r"^(?:<\d+\s*x\s*\w+>|float|half|double|i\d+|metadata)\s+", "", arg).strip()
                        if a_clean.startswith("%"):
                            operands.append(map_ssa(a_clean.split()[0]))
                        elif a_clean.startswith("!"):
                            operands.append("!md")
                        elif a_clean == "undef":
                            operands.append("undef")
                        else:
                            operands.append(_norm_llvm_const(a_clean.split()[0]))
        else:
            # Standard LLVM instruction (fmul, fadd, fneg, select, extractelement, insertelement, shufflevector, ret, br, ...)
            f_toks = rest.split()
            idx = 0
            while idx < len(f_toks) and f_toks[idx] in ("contract", "nnan", "ninf", "nsz", "arcp", "fast", "nsw", "nuw", "exact", "malinnan"):
                if f_toks[idx] in ("nsz", "nnan", "contract", "fast", "nsw", "nuw"):
                    flags.append(f_toks[idx])
                idx += 1
            rest_after = " ".join(f_toks[idx:])
            m_ty = _LLVM_TYPE_PAT.match(rest_after)
            if m_ty:
                dst_type = _norm_llvm_type(m_ty.group(0))
                rest_after = rest_after[m_ty.end():].strip()
            for arg in [a.strip() for a in rest_after.split(",") if a.strip()]:
                a_clean = re.sub(r"^(?:<\d+\s*x\s*\w+>|float|half|double|i\d+|label)\s+", "", arg).strip()
                if a_clean.startswith("%"):
                    operands.append(map_ssa(a_clean.split()[0]))
                elif a_clean == "undef":
                    operands.append("undef")
                else:
                    operands.append(_norm_llvm_const(a_clean.split()[0]))

        insts.append(
            CanonicalInst(
                layer="LLVM-IR",
                bb=cur_bb,
                op=op,
                dst_type=dst_type,
                operands=tuple(operands),
                flags=tuple(sorted(set(flags))),
                raw=raw_line.strip(),
                attr=attr,
            )
        )

    return CanonicalProgram(
        layer="LLVM-IR",
        pass_name=selected_pass,
        compiler=compiler,
        blocks=max(bb_count, 1 if insts else 0),
        insts=insts,
        raw_text=selected_text,
    )


# ---------------------------------------------------------------------------
# Layer 3: Valhall MIR / ISA-IR Canonicalization
# ---------------------------------------------------------------------------

# Normalize oracle LLVM MIR opcode names and mali-llvm MIR mnemonics into one
# shared canonical opcode vocabulary.
_MIR_OP_PREFIX_MAP: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"^BLEND_FRAG_TERM.*"), "BLEND"),
    (re.compile(r"^BLEND_FRAG.*"), "BLEND"),
    (re.compile(r"^BLEND(?:\.|$)"), "BLEND"),
    (re.compile(r"^LD_VAR_IMM.*"), "LD_VAR_IMM"),
    (re.compile(r"^LD_VAR_SPECIAL.*"), "LD_VAR_SPECIAL"),
    (re.compile(r"^LD_VAR(?:\.|_|$)"), "LD_VAR"),
    (re.compile(r"^LD_ATTR_IMM.*"), "LD_ATTR_IMM"),
    (re.compile(r"^LD_ATTR.*"), "LD_ATTR"),
    (re.compile(r"^LD_PKA.*"), "LD_PKA"),
    (re.compile(r"^LD_BUFFER.*"), "LD_BUFFER"),
    (re.compile(r"^LD_TILE.*"), "LD_TILE"),
    (re.compile(r"^ST_CVT.*"), "ST_CVT"),
    (re.compile(r"^ST_TILE.*"), "ST_TILE"),
    (re.compile(r"^VAR_TEX_SINGLE.*"), "VAR_TEX_SINGLE"),
    (re.compile(r"^TEX_SINGLE.*"), "TEX_SINGLE"),
    (re.compile(r"^TEX_DUAL.*"), "TEX_DUAL"),
    (re.compile(r"^TEXS_2D.*"), "TEX_SINGLE"),
    (re.compile(r"^TEX_FETCH.*"), "TEX_FETCH"),
    (re.compile(r"^PSEUDO_FCLAMP_0_1.*"), "FCLAMP_0_1"),
    (re.compile(r"^FCLAMP.*"), "FCLAMP_0_1"),
    (re.compile(r"^FMA(?:\.|_|$)"), "FMA"),
    (re.compile(r"^FMUL(?:\.|_|$)"), "FMUL"),
    (re.compile(r"^FADD(?:\.|_|$)"), "FADD"),
    (re.compile(r"^FNEG(?:\.|_|$)"), "FNEG"),
    (re.compile(r"^FMIN(?:\.|_|$)"), "FMIN"),
    (re.compile(r"^FMAX(?:\.|_|$)"), "FMAX"),
    (re.compile(r"^FCMP_OR.*"), "FCMP"),
    (re.compile(r"^FCMP_AND.*"), "FCMP"),
    (re.compile(r"^FCMP(?:\.|_|$)"), "FCMP"),
    (re.compile(r"^ICMP(?:\.|_|$)"), "ICMP"),
    (re.compile(r"^CSEL(?:\.|_|$)"), "CSEL"),
    (re.compile(r"^IADD(?:\.|_|$)"), "IADD"),
    (re.compile(r"^IMUL(?:\.|_|$)"), "IMUL"),
    (re.compile(r"^IMAD(?:\.|_|$)"), "IMAD"),
    (re.compile(r"^MOV_IMM.*"), "MOV_IMM"),
    (re.compile(r"^MOV(?:\.|_|$)"), "MOV"),
    (re.compile(r"^LEA_ATTR_IMM.*"), "LEA_ATTR_IMM"),
    (re.compile(r"^LEA_BUF_IMM.*"), "LEA_BUF_IMM"),
    (re.compile(r"^BRANCHZ.*"), "BRANCHZ"),
    (re.compile(r"^BRANCHZI.*"), "BRANCHZI"),
    (re.compile(r"^JUMP.*"), "JUMP"),
    (re.compile(r"^LOAD(?:\.|_|$)"), "LOAD"),
    (re.compile(r"^STORE(?:\.|_|$)"), "STORE"),
    (re.compile(r"^CALL_NOSTACK_NORET_BLEND.*"), "CALL_BLEND"),
    (re.compile(r"^PSEUDO_CALL_BLEND.*"), "CALL_BLEND"),
]

_MIR_SKIP_OPS = {"IMPLICIT_DEF", "KILL", "DBG_VALUE", "CFI_INSTRUCTION"}


def _canon_mir_opcode(raw_op: str) -> Tuple[str, str, List[str]]:
    """Extract (canonical_op, dst_type, modifiers) from a MIR opcode token."""
    mods: List[str] = []
    for mod in ("clamp_0_1", "clamp_m1_1", "clamp_0_inf", "discard", "end", "skip"):
        if f".{mod}" in raw_op or f"_{mod}" in raw_op:
            mods.append(mod)

    dst_type = ""
    m_ty = re.search(r"[._](v\d+[fiu]\d+|[fiu]\d+)(?:[._]|$)", raw_op)
    if m_ty:
        dst_type = m_ty.group(1)

    for pat, canon in _MIR_OP_PREFIX_MAP:
        if pat.match(raw_op):
            return canon, dst_type, sorted(set(mods))

    root = raw_op.split(".")[0]
    return root, dst_type, sorted(set(mods))


def _split_mir_pass_blocks(raw_text: str) -> List[Tuple[str, str]]:
    header_re = re.compile(r"^===\s*\[PASS:\s*([^\]]+)\].*===$")
    chunks: List[Tuple[str, List[str]]] = []
    cur_name: Optional[str] = None
    cur_lines: List[str] = []
    for line in raw_text.splitlines():
        m = header_re.match(line.strip())
        if m:
            if cur_name is not None:
                chunks.append((cur_name, cur_lines))
            cur_name = m.group(1).strip()
            cur_lines = []
        elif cur_name is not None:
            cur_lines.append(line)
    if cur_name is not None:
        chunks.append((cur_name, cur_lines))
    return [(n, "\n".join(ls)) for n, ls in chunks]


def parse_mir_dump(
    raw_text: str,
    compiler: str,
    pass_name: str = "mir",
    occurrence: int = 0,
) -> CanonicalProgram:
    """Parse oracle LLVM MIR or mali-llvm MIR dump into a CanonicalProgram."""
    chunks = _split_mir_pass_blocks(raw_text)
    selected_text = raw_text
    selected_pass = pass_name
    if chunks:
        pn_low = (pass_name or "").lower()
        matched = [
            c for c in chunks
            if pn_low and (c[0].lower() == pn_low or pn_low in c[0].lower())
        ]
        pool = matched if matched else chunks
        idx = min(occurrence, len(pool) - 1)
        selected_pass, selected_text = pool[idx]

    insts: List[CanonicalInst] = []
    vreg_map: Dict[str, str] = {}
    bb_count = 0
    cur_bb = "bb0"

    def map_reg(tok: str) -> str:
        t = tok.strip().replace("<kill>", "")
        # Oracle virtual reg: %5:gp64regs or %5.subreg_0:gp64regs
        m = re.match(r"^(%\d+|%vreg\d+)", t)
        if m:
            base = m.group(1)
            if base not in vreg_map:
                vreg_map[base] = f"%r{len(vreg_map)}"
            return vreg_map[base]
        # Physical reg: $r0, $h120, R0, R61
        m_phys = re.match(r"^\$?([rRhH]\d+)", t)
        if m_phys:
            return m_phys.group(1).lower()
        if t.startswith("FAU["):
            return "fau"
        if re.match(r"^#?-?\d+(\.\d+)?$", t):
            return t if t.startswith("#") else f"#{t}"
        return t

    for raw_line in selected_text.splitlines():
        clean_line, attr = _extract_attr(raw_line)
        s = clean_line.strip()
        if not s or s.startswith("#") or s.startswith(";") or s.startswith("Function Live Ins:") or s.startswith("liveins:") or s.startswith("successors:"):
            continue
        if re.match(r"^bb\.\d+", s):
            cur_bb = f"bb{bb_count}"
            bb_count += 1
            continue

        # Handle oracle SSA and post-RA forms: `%5:gp64regs = ...` or `renamable $r0 = ...`
        body = re.sub(r"^(?:(?:renamable|early-clobber|dead|undef)\s+)+", "", s)
        dst_tok: Optional[str] = None
        if "=" in body and (body.startswith("%") or body.startswith("$")):
            lhs, rhs = body.split("=", 1)
            dst_tok = map_reg(lhs.strip().split()[0])
            body = rhs.strip()

        toks = body.split()
        if not toks:
            continue

        # Consume MIR fast-math flags before opcode
        flags: List[str] = []
        idx = 0
        while idx < len(toks) and toks[idx] in ("nnan", "nsz", "ninf", "contract", "arcp", "fast", "nsw", "nuw", "killed"):
            if toks[idx] != "killed":
                flags.append(toks[idx])
            idx += 1
        if idx >= len(toks):
            continue

        raw_op = toks[idx]
        if raw_op in _MIR_SKIP_OPS:
            continue
        canon_op, dst_type, mods = _canon_mir_opcode(raw_op)

        # Parse operand list
        rest = " ".join(toks[idx + 1 :])
        # Strip LLVM MIR memory-operand (:: (...)) and implicit/debug tails
        rest = re.sub(r"\s*::\s*\(.*$", "", rest)
        rest = re.sub(r",\s*implicit(?:-def)?\s+.*$", "", rest)
        operands: List[str] = []
        if dst_tok:
            operands.append(dst_tok)
        for arg in [a.strip() for a in rest.split(",") if a.strip()]:
            # Strip leading qualifiers like `killed`, `undef`, `dead`
            a_toks = [x for x in arg.split() if x not in ("killed", "undef", "dead", "renamable")]
            if not a_toks:
                continue
            operands.append(map_reg(a_toks[0]))

        insts.append(
            CanonicalInst(
                layer="MIR",
                bb=cur_bb,
                op=canon_op,
                dst_type=dst_type,
                operands=tuple(operands[:6]),
                flags=tuple(sorted(set(flags))),
                modifiers=tuple(mods),
                raw=raw_line.strip(),
                attr=attr,
            )
        )

    return CanonicalProgram(
        layer="MIR",
        pass_name=selected_pass,
        compiler=compiler,
        blocks=max(bb_count, 1 if insts else 0),
        insts=insts,
        raw_text=selected_text,
    )


# ---------------------------------------------------------------------------
# Layer 1 (LIR) & Layer 4 (ISA) Adapters
# ---------------------------------------------------------------------------

def parse_lir_dump(raw_text: str, compiler: str, pass_name: str = "lir") -> CanonicalProgram:
    """Parse LIR pass summary or node dump into a CanonicalProgram."""
    insts: List[CanonicalInst] = []
    bb_count = 0
    cur_bb = "bb0"
    for raw_line in raw_text.splitlines():
        clean_line, attr = _extract_attr(raw_line)
        s = clean_line.strip()
        if not s:
            continue
        m_hdr = re.search(r"BBs=(\d+)\s+LIRNodes=(\d+)", s)
        if m_hdr:
            bb_count = max(bb_count, int(m_hdr.group(1)))
            continue
        if s.endswith(":") and not s.startswith("%"):
            cur_bb = f"bb{bb_count}"
            bb_count += 1
            continue
        m_node = re.match(r"^%\d+\s*=\s*(op\d+)\s+(.*)$", s)
        if m_node:
            insts.append(
                CanonicalInst(
                    layer="LIR",
                    bb=cur_bb,
                    op=m_node.group(1),
                    operands=tuple(m_node.group(2).split()),
                    raw=raw_line.strip(),
                    attr=attr,
                )
            )
    return CanonicalProgram(
        layer="LIR",
        pass_name=pass_name,
        compiler=compiler,
        blocks=max(bb_count, 1 if insts else 0),
        insts=insts,
        raw_text=raw_text,
    )


def parse_isa_to_canonical(raw_text: str, compiler: str) -> CanonicalProgram:
    """Wrap existing Valhall ISA disasm normalizer into a CanonicalProgram."""
    vinsts: List[ValhallInst] = (
        parse_oracle_disasm(raw_text) if compiler == "r54p3" else parse_mali_llvm_disasm(raw_text)
    )
    insts: List[CanonicalInst] = []
    for vi in vinsts:
        mods: List[str] = list(vi.modes) + list(vi.slots) + list(vi.flows)
        insts.append(
            CanonicalInst(
                layer="ISA",
                bb="bb0",
                op=vi.op,
                dst_type=".".join(vi.types),
                operands=tuple(vi.norm_operands),
                modifiers=tuple(mods),
                raw=f"{vi.raw_mnemonic} {vi.raw_operands}".strip(),
            )
        )
    return CanonicalProgram(
        layer="ISA",
        pass_name="FinalISA",
        compiler=compiler,
        blocks=1 if insts else 0,
        insts=insts,
        raw_text="",
    )


def parse_pass_dump(
    raw_text: str,
    emit_mode: str,
    compiler: str,
    pass_name: str,
    occurrence: int = 0,
) -> CanonicalProgram:
    """Dispatch raw pass output to the matching canonical IR parser."""
    if emit_mode == "lir":
        return parse_lir_dump(raw_text, compiler=compiler, pass_name=pass_name)
    if emit_mode == "llvm-ir":
        return parse_llvm_ir_dump(raw_text, compiler=compiler, pass_name=pass_name, occurrence=occurrence)
    if emit_mode == "isa-ir":
        return parse_mir_dump(raw_text, compiler=compiler, pass_name=pass_name, occurrence=occurrence)
    return parse_isa_to_canonical(raw_text, compiler=compiler)


def format_canonical_disasm(prog: CanonicalProgram, include_attribution: bool = True) -> str:
    """Render a CanonicalProgram in the unified cross-compiler textual disassembly format."""
    lines: List[str] = [
        f"; Canonical {prog.layer} Disasm | compiler={prog.compiler} | pass={prog.pass_name} | bbs={prog.blocks} | insts={len(prog.insts)}"
    ]
    cur_bb = None
    for idx, inst in enumerate(prog.insts):
        if inst.bb != cur_bb:
            cur_bb = inst.bb
            lines.append(f"{cur_bb}:")
        attr_suffix = ""
        if include_attribution and inst.attr:
            short = inst.attr.format_short()
            if short:
                attr_suffix = f"   ; [{short}]"
        lines.append(f"  {idx:3d}: {inst.canonical_text()}{attr_suffix}")
    return "\n".join(lines)


def _normalize_stage_header_name(raw_name: str) -> str:
    low = raw_name.lower()
    if "lir2llvm" in low or "dummymodulepass entry" in low:
        return "lir2llvm"
    if "dummymodulepass exit" in low or "post-newpm" in low:
        return "DummyModulePassExit"
    return raw_name.strip()


def parse_all_passes_dump(
    raw_text: str,
    emit_mode: str,
    compiler: str,
    keep_keys: Optional[set] = None,
) -> List[Tuple[str, CanonicalProgram]]:
    """Parse pass blocks from a single-shot --emit llvm-ir or --emit isa-ir dump."""
    def _norm(s: str) -> str:
        return s.lower().replace("-", "").replace("_", "").replace(":", "").strip()

    if emit_mode == "llvm-ir":
        chunks = _split_llvm_pass_blocks(raw_text)
        out: List[Tuple[str, CanonicalProgram]] = []
        seen: set = set()
        for raw_name, body in chunks:
            pname = _normalize_stage_header_name(raw_name)
            k = _norm(pname)
            if keep_keys is not None and k not in keep_keys:
                continue
            if k in seen:
                continue
            seen.add(k)
            prog = parse_llvm_ir_dump(body, compiler=compiler, pass_name=pname)
            prog.raw_text = ""
            if prog.insts:
                out.append((pname, prog))
        return out
    if emit_mode == "isa-ir":
        chunks = _split_mir_pass_blocks(raw_text)
        out = []
        seen = set()
        for raw_name, body in chunks:
            pname = raw_name.strip()
            k = _norm(pname)
            if keep_keys is not None and k not in keep_keys:
                continue
            if k in seen:
                continue
            seen.add(k)
            prog = parse_mir_dump(body, compiler=compiler, pass_name=pname)
            prog.raw_text = ""
            if prog.insts:
                out.append((pname, prog))
        return out
    prog = parse_pass_dump(raw_text, emit_mode, compiler=compiler, pass_name="FinalISA")
    prog.raw_text = ""
    return [("FinalISA", prog)] if prog.insts else []
