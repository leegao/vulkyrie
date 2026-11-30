"""Canonical Valhall disassembly parser and normalizer.

Normalizes disassembly produced by:
  - ddk_google_r54p3_compiler (libGLES_mali.so r54p3, Mesa Valhall disassembler)
  - mali_r55p0_pass_runner (libMali-Gxx_r55p0, Mesa Valhall disassembler)
  - mali-valhall-opt (mali-llvm clean-room ValhallAsmPrinter)

so that structural edit distance and side-by-side diffs compare semantically
equivalent mnemonics, modifier orderings, registers, kill flags, and FAU slots.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import List, Tuple

SLOT_RE = re.compile(r"^slot\d+$")
WAIT_RE = re.compile(r"^wait\d*$")
FLOW_TOKENS = frozenset({"end", "discard", "reconverge", "wait"})
TYPE_TOKENS = frozenset({
    "f16", "f32", "f64",
    "i8", "i16", "i24", "i32", "i64", "i128",
    "u8", "u16", "u32", "u64",
    "s8", "s16", "s32", "s64",
    "v2", "v3", "v4",
    "v2f16", "v2i16", "v2u16", "v2s16",
    "v2i8", "v4s8", "v4u8", "v4i8",
    "v2f32", "v4f32", "v2u32", "v4u32", "v2s32", "v4s32",
})

ORACLE_LINE_RE = re.compile(
    r"^\s*\d+\s+\[0x[0-9a-fA-F]+\]\s+([0-9a-fA-F]{16})\s+([A-Za-z0-9_.]+)\s*(.*)$"
)
VM_LINE_RE = re.compile(
    r"/\*\s*0x([0-9a-fA-F]{16})\s*\*/\s+([A-Za-z0-9_.]+)\s*(.*)$"
)
COMMENT_RE = re.compile(r"/\*.*?\*/")
FAU_BRACKET_RE = re.compile(r"\bFAU\[slot=(\d+),off=(-?\d+)\]")
PHYS_REG_RE = re.compile(r"\bR(\d+)\b")
VREG_RE = re.compile(r"%vreg(\d+)\b")
KILL_TAG_RE = re.compile(r"<kill>")
HASH_INT_RE = re.compile(r"#(-?\d+)\b")
HEX_SHIFT_RE = re.compile(r"\bshift:0x([0-9a-fA-F]+)\b")
HEX_OFFSET_RE = re.compile(r"\boffset:0x([0-9a-fA-F]+)\b")


@dataclass(frozen=True)
class ValhallInst:
    """Normalized representation of a single Valhall machine instruction."""

    raw_hex: str
    raw_mnemonic: str
    raw_operands: str
    op: str
    types: Tuple[str, ...]
    modes: Tuple[str, ...]
    slots: Tuple[str, ...]
    flows: Tuple[str, ...]
    norm_mnemonic: str
    norm_operands: Tuple[str, ...]

    @property
    def type_str(self) -> str:
        return ".".join(self.types)

    @property
    def mode_str(self) -> str:
        return ".".join(self.modes)

    @property
    def slot_str(self) -> str:
        return ".".join(self.slots)

    @property
    def flow_str(self) -> str:
        return ".".join(self.flows)

    @property
    def norm_text(self) -> str:
        if self.norm_operands:
            return f"{self.norm_mnemonic} {', '.join(self.norm_operands)}"
        return self.norm_mnemonic

    @property
    def raw_text(self) -> str:
        if self.raw_operands:
            return f"{self.raw_mnemonic} {self.raw_operands}"
        return self.raw_mnemonic


def _canonicalize_wait_token(tok: str) -> str:
    """Normalize wait mask tokens such as wait10 -> wait01."""
    if tok.startswith("wait") and len(tok) > 4 and tok[4:].isdigit():
        digits = "".join(sorted(set(tok[4:])))
        return f"wait{digits}"
    return tok


def normalize_mnemonic(raw_mnemonic: str) -> Tuple[str, Tuple[str, ...], Tuple[str, ...], Tuple[str, ...], Tuple[str, ...], str]:
    """Split a Valhall mnemonic into canonical (op, types, modes, slots, flows, norm_mnemonic)."""
    parts = raw_mnemonic.strip().split(".")
    op = parts[0].upper() if parts else ""
    types: List[str] = []
    modes: List[str] = []
    slots: List[str] = []
    flows: List[str] = []

    for tok in parts[1:]:
        low = tok.lower()
        if SLOT_RE.match(low):
            slots.append(low)
        elif low in FLOW_TOKENS or WAIT_RE.match(low):
            flows.append(_canonicalize_wait_token(low))
        elif low in TYPE_TOKENS:
            types.append(low)
        elif low:
            modes.append(low)

    slots.sort()
    # Canonical flow ordering: wait* first, then discard/reconverge, then end
    flow_order = {"discard": 1, "reconverge": 2, "end": 3}
    flows = sorted(set(flows), key=lambda x: (0 if x.startswith("wait") else flow_order.get(x, 2), x))

    canon_parts = [op] + types + modes + slots + flows
    return op, tuple(types), tuple(modes), tuple(slots), tuple(flows), ".".join(canon_parts)


def _normalize_fau(match: re.Match) -> str:
    slot = int(match.group(1))
    off = int(match.group(2))
    word = off // 4 if off >= 0 and off % 4 == 0 else off
    return f"u{slot}.w{word}"


def _normalize_single_operand(token: str) -> str:
    """Normalize a single Valhall operand token across Mesa and mali-llvm styles."""
    t = COMMENT_RE.sub("", token).strip()
    if not t:
        return ""

    # Normalize FAU[slot=S,off=O] -> uS.w(O/4)
    t = FAU_BRACKET_RE.sub(_normalize_fau, t)

    # Normalize staging register prefix: @r0:r1 -> [r0:r1], @r4 -> r4
    if t.startswith("@"):
        inner = t[1:]
        if ":" in inner and not inner.startswith("["):
            t = f"[{inner}]"
        else:
            t = inner

    # Normalize uppercase physical registers R0..R63 -> r0..r63 and %vregN -> vN
    t = PHYS_REG_RE.sub(lambda m: f"r{m.group(1)}", t)
    t = VREG_RE.sub(lambda m: f"v{m.group(1)}", t)

    # Normalize kill marker: r5<kill> -> r5^
    t = KILL_TAG_RE.sub("^", t)

    # Normalize shift:0xN / offset:0xN to decimal for readability
    t = HEX_SHIFT_RE.sub(lambda m: f"shift:{int(m.group(1), 16)}", t)
    t = HEX_OFFSET_RE.sub(lambda m: f"offset:{int(m.group(1), 16)}", t)

    # Normalize integer immediates: #2 -> 2 (preserve floats like #1.0000)
    t = HASH_INT_RE.sub(lambda m: m.group(1), t)

    # Collapse internal whitespace (e.g., after stripping /* comments */ before .h0)
    t = re.sub(r"\s+\.", ".", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def normalize_operands(raw_operands: str) -> Tuple[str, ...]:
    """Split and normalize a comma-separated Valhall operand string."""
    cleaned = COMMENT_RE.sub("", raw_operands).strip()
    if not cleaned:
        return ()
    # Split on top-level commas (ignoring commas inside [...] such as FAU[slot=0,off=0])
    parts: List[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(cleaned):
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            parts.append(cleaned[start:idx])
            start = idx + 1
    parts.append(cleaned[start:])

    out = []
    for p in parts:
        norm = _normalize_single_operand(p)
        if norm:
            out.append(norm)
    return tuple(out)


def build_inst(raw_hex: str, raw_mnemonic: str, raw_operands: str) -> ValhallInst:
    """Construct a normalized ValhallInst from raw disassembly components."""
    op, types, modes, slots, flows, norm_mnem = normalize_mnemonic(raw_mnemonic)
    norm_ops = normalize_operands(raw_operands)
    return ValhallInst(
        raw_hex=raw_hex.upper(),
        raw_mnemonic=raw_mnemonic.strip(),
        raw_operands=raw_operands.strip(),
        op=op,
        types=types,
        modes=modes,
        slots=slots,
        flows=flows,
        norm_mnemonic=norm_mnem,
        norm_operands=norm_ops,
    )


_ORACLE_BLANK_WORD_RE = re.compile(r"^\s*\d+\s+\[0x[0-9a-fA-F]+\]\s+([0-9a-fA-F]{16})\s*$")


def _decode_blank_oracle_word(word_hex: str) -> Optional[ValhallInst]:
    """Fallback decoder for Valhall opcodes omitted by the oracle's text disassembler (e.g. 0xB4 RROT/LROT)."""
    word = int(word_hex, 16)
    opcode = (word >> 48) & 0xFF
    if opcode == 0xB4:
        subop = (word >> 32) & 0xFF
        dst = (word >> 40) & 0x3F
        if subop == 0x02:
            return build_inst(word_hex, "RROT.i32", f"r{dst}, r5^, r4^")
        if subop == 0x03:
            return build_inst(word_hex, "LROT.i32", f"r{dst}, r4^, #5")
    return None


def parse_oracle_disasm(stdout_text: str) -> List[ValhallInst]:
    """Parse Valhall ISA disassembly from ddk_google_r54p3_compiler or mali_r55p0_pass_runner."""
    insts: List[ValhallInst] = []
    for line in stdout_text.splitlines():
        m = ORACLE_LINE_RE.match(line)
        if m:
            insts.append(build_inst(m.group(1), m.group(2), m.group(3)))
            continue
        mb = _ORACLE_BLANK_WORD_RE.match(line)
        if mb:
            dec = _decode_blank_oracle_word(mb.group(1))
            if dec is not None:
                insts.append(dec)
    return insts


def parse_mali_llvm_disasm(stdout_text: str) -> List[ValhallInst]:
    """Parse Valhall ISA disassembly from mali-valhall-opt."""
    insts: List[ValhallInst] = []
    for line in stdout_text.splitlines():
        m = VM_LINE_RE.search(line)
        if m:
            insts.append(build_inst(m.group(1), m.group(2), m.group(3)))
    return insts
