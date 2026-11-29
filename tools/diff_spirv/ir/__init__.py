"""Unified canonical IR disassembly and edit distance across LIR, LLVM-IR, MIR, and ISA."""

from .canonical import (
    AttrInfo,
    CanonicalInst,
    CanonicalProgram,
    format_canonical_disasm,
    parse_isa_to_canonical,
    parse_lir_dump,
    parse_llvm_ir_dump,
    parse_mir_dump,
    parse_pass_dump,
)
from .edit_distance import (
    IRAlignmentResult,
    IRAlignmentRow,
    align_canonical_ir,
    format_side_by_side,
)

__all__ = [
    "AttrInfo",
    "CanonicalInst",
    "CanonicalProgram",
    "IRAlignmentResult",
    "IRAlignmentRow",
    "align_canonical_ir",
    "format_canonical_disasm",
    "format_side_by_side",
    "parse_isa_to_canonical",
    "parse_lir_dump",
    "parse_llvm_ir_dump",
    "parse_mir_dump",
    "parse_pass_dump",
]
