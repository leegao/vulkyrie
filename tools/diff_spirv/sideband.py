"""Sideband execution context extraction and 3-way comparison.

Extracts and compares non-ISA shader execution metadata across:
  - ddk_google_r54p3_compiler (MBS2 C struct or equiv-bundle JSON)
  - mali_r55p0_pass_runner (MBS2 C struct)
  - mali-valhall-opt (E2E compiler report: physical regs, RegMode, FAU slots,
    .rodata tables, SPIR-V OpVariable storage classes)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from typing import Dict, List, Optional, Tuple


@dataclass
class SidebandContext:
    """Normalized shader execution metadata (descriptors, FAUs, registers, resources)."""

    compiler: str
    stage: str = "unknown"
    hw_core: str = "-"
    code_bytes: Optional[int] = None
    inst_count: Optional[int] = None
    work_regs: Optional[int] = None
    reg_mode: Optional[str] = None
    fau_slots: Optional[int] = None
    uniform_buffers: Optional[int] = None
    storage_buffers: Optional[int] = None
    images_textures: Optional[int] = None
    inputs: Optional[int] = None
    outputs: Optional[int] = None
    rodata_tables: Optional[int] = None
    descriptor_sets: Optional[int] = None
    workgroup_size: Optional[Tuple[int, int, int]] = None
    fsha_flags: Optional[str] = None
    symbols: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "compiler": self.compiler,
            "stage": self.stage,
            "hw_core": self.hw_core,
            "code_bytes": self.code_bytes,
            "inst_count": self.inst_count,
            "work_regs": self.work_regs,
            "reg_mode": self.reg_mode,
            "fau_slots": self.fau_slots,
            "uniform_buffers": self.uniform_buffers,
            "storage_buffers": self.storage_buffers,
            "images_textures": self.images_textures,
            "inputs": self.inputs,
            "outputs": self.outputs,
            "rodata_tables": self.rodata_tables,
            "descriptor_sets": self.descriptor_sets,
            "workgroup_size": list(self.workgroup_size) if self.workgroup_size else None,
            "fsha_flags": self.fsha_flags,
            "symbols": self.symbols,
        }


_SSYM_RE = re.compile(
    r"static const cmpbe_chunk_SSYM\s+(SSYM_\d+)\s*=\s*\{\s*\(uint32_t\)\s*0x([0-9a-fA-F]+),",
    re.MULTILINE,
)
_CMMN_RE = re.compile(
    r"static const cmpbe_chunk_CMMN\s+\w+\s*=\s*\{(.*?)\};",
    re.DOTALL,
)
_VEHW_RE = re.compile(
    r"static const cmpbe_chunk_VEHW\s+\w+\s*=\s*\{\s*\(cmpbe_chunk_VEHW_core\)\s*0x([0-9a-fA-F]+),",
    re.MULTILINE,
)
_OBJC_RE = re.compile(r"static const cmpbe_chunk_OBJC\s+\w+\s*=\s*\{\s*(\d+),")
_EBIN_RE = re.compile(r"static const cmpbe_chunk_EBIN\s+\w+\s*=\s*\{(.*?)\};", re.DOTALL)
_VLKN_RE = re.compile(
    r"static const cmpbe_chunk_VLKN\s+\w+\s*=\s*\{\s*\(uint16_t\)\s*0x([0-9a-fA-F]+),",
    re.MULTILINE,
)
_KWGS_RE = re.compile(
    r"static const cmpbe_chunk_KWGS\s+\w+\s*=\s*\{\s*"
    r"\(uint32_t\)\s*0x([0-9a-fA-F]+),\s*"
    r"\(uint32_t\)\s*0x([0-9a-fA-F]+),\s*"
    r"\(uint32_t\)\s*0x([0-9a-fA-F]+),",
    re.MULTILINE,
)
_UBUF_RE = re.compile(
    r"static const cmpbe_chunk_UBUF\s+\w+\s*=\s*\{\s*\(uint32_t\)\s*0x([0-9a-fA-F]+),",
    re.MULTILINE,
)
_SYMB_STR_RE = re.compile(r'static const uint8_t b_\d+\[\] = "([^"]+)";')
_RODATA_BYTES_RE = re.compile(r"\.rodata:\s*//\s*(\d+)\s*bytes")


def parse_mbs2_c_struct(text: str, compiler: str, stage: str = "unknown") -> SidebandContext:
    """Parse deserialized cmpbe_chunk_MBS2 C struct text from r54p3 or r55p0 oracle."""
    ctx = SidebandContext(compiler=compiler, stage=stage)

    m_hw = _VEHW_RE.search(text)
    if m_hw:
        ctx.hw_core = f"0x{m_hw.group(1).lower()}"

    m_objc = _OBJC_RE.search(text)
    if m_objc:
        ctx.code_bytes = int(m_objc.group(1))
        ctx.inst_count = ctx.code_bytes // 8

    # Map SSYM_N -> symbol count
    ssym_counts: Dict[str, int] = {
        m.group(1): int(m.group(2), 16) for m in _SSYM_RE.finditer(text)
    }

    # CMMN layout: VELA, SSYM(inp), SSYM(out), SSYM(uni), SSYM(img), SSYM(samp), SSYM(ssbo), UBUF,
    #              u16, u16, u32(nof_fcst), a_fcst, u32(nof_ebin), a_ebin, ...
    m_cmmn = _CMMN_RE.search(text)
    if m_cmmn:
        body = m_cmmn.group(1)
        ssyms = re.findall(r"\b(SSYM_\d+)\b", body)
        if len(ssyms) >= 6:
            ctx.inputs = ssym_counts.get(ssyms[0], 0)
            ctx.outputs = ssym_counts.get(ssyms[1], 0)
            ctx.images_textures = ssym_counts.get(ssyms[3], 0) + ssym_counts.get(ssyms[4], 0)
            ctx.storage_buffers = ssym_counts.get(ssyms[5], 0)
            suni_count = ssym_counts.get(ssyms[2], 0)
            m_ubuf = _UBUF_RE.search(text)
            ubuf_count = int(m_ubuf.group(1), 16) if m_ubuf else 0
            ctx.uniform_buffers = max(suni_count, ubuf_count)
        u32s = re.findall(r"\(uint32_t\)\s*0x([0-9a-fA-F]+)", body)
        if u32s:
            ctx.fau_slots = int(u32s[0], 16)

    m_ebin = _EBIN_RE.search(text)
    if m_ebin:
        ebin_body = m_ebin.group(1)
        u16s = re.findall(r"\(uint16_t\)\s*0x([0-9a-fA-F]+)", ebin_body)
        # EBIN u16 fields: [0]=variant/pad, [1]=stack/flags, [2]=reg_mode (0x20=R32, 0x40=R64), [3]=work_regs/slots
        if len(u16s) >= 3:
            reg_mode_val = int(u16s[2], 16)
            if reg_mode_val in (32, 64):
                ctx.reg_mode = f"R{reg_mode_val}"
        if len(u16s) >= 4:
            ctx.work_regs = int(u16s[3], 16)
        m_fsha = re.search(r"\(cmpbe_chunk_FSHA_flags\)\s*0x([0-9a-fA-F]+)", ebin_body)
        if m_fsha:
            ctx.fsha_flags = f"0x{m_fsha.group(1).lower()}"

    m_vlkn = _VLKN_RE.search(text)
    if m_vlkn:
        ctx.descriptor_sets = int(m_vlkn.group(1), 16)

    m_kwgs = _KWGS_RE.search(text)
    if m_kwgs:
        ctx.workgroup_size = (
            int(m_kwgs.group(1), 16),
            int(m_kwgs.group(2), 16),
            int(m_kwgs.group(3), 16),
        )

    m_ro = _RODATA_BYTES_RE.search(text)
    if m_ro:
        ctx.rodata_tables = 1 if int(m_ro.group(1)) > 0 else 0

    syms = [m.group(1) for m in _SYMB_STR_RE.finditer(text) if m.group(1) != "main"]
    ctx.symbols = syms[:16]
    return ctx


def parse_equiv_bundle_json(text: str, compiler: str = "r54p3") -> Optional[SidebandContext]:
    """Parse ddk_google_r54p3_compiler --emit equiv-bundle JSON output."""
    start = text.find("{")
    if start < 0:
        return None
    try:
        data = json.loads(text[start:])
    except json.JSONDecodeError:
        return None
    mbs2 = data.get("mbs2_context", {})
    ebins = mbs2.get("ebins", [])
    e0 = ebins[0] if ebins else {}
    return SidebandContext(
        compiler=compiler,
        stage=str(data.get("stage", "unknown")),
        hw_core=str(data.get("gpu_id", "-")),
        code_bytes=e0.get("size_bytes"),
        inst_count=e0.get("instruction_count"),
        fau_slots=mbs2.get("nof_fcst"),
        uniform_buffers=mbs2.get("nof_suni"),
        storage_buffers=mbs2.get("nof_s3bo"),
        images_textures=mbs2.get("nof_simg"),
        inputs=mbs2.get("nof_sinp"),
        outputs=mbs2.get("nof_sout"),
    )


def parse_mali_llvm_sideband(text: str, stage: str = "unknown") -> SidebandContext:
    """Parse sideband metadata from mali-valhall-opt stdout."""
    ctx = SidebandContext(compiler="mali-llvm", stage=stage)

    m_cpu = re.search(r"CPU=([^,)\s]+)", text)
    if m_cpu:
        ctx.hw_core = m_cpu.group(1)

    m_hdr = re.search(
        r"\[F\]\s+Emitted Valhall.*?\((\d+)\s+words\s*/\s*(\d+)\s+bytes,\s*"
        r"(\d+)\s+physical regs,\s*RegMode=(R\d+),\s*FAU=(\d+)\s+slots\)",
        text,
    )
    if m_hdr:
        ctx.inst_count = int(m_hdr.group(1))
        ctx.code_bytes = int(m_hdr.group(2))
        ctx.work_regs = int(m_hdr.group(3))
        ctx.reg_mode = m_hdr.group(4)
        ctx.fau_slots = int(m_hdr.group(5))

    m_ro = re.search(r"Promoted \.rodata Tables\s*:\s*(\d+)", text)
    if m_ro:
        ctx.rodata_tables = int(m_ro.group(1))

    # Count SPIR-V OpVariable storage classes from section [A]
    # StorageClass: 0=UniformConstant(img/tex), 1=Input, 2=Uniform, 3=Output, 12=StorageBuffer
    sc_counts: Dict[int, int] = {}
    for m_var in re.finditer(r"OpVariable\s+%\d+\s+StorageClass\((\d+)\)", text):
        sc = int(m_var.group(1))
        sc_counts[sc] = sc_counts.get(sc, 0) + 1
    if sc_counts:
        ctx.images_textures = sc_counts.get(0, 0)
        ctx.inputs = sc_counts.get(1, 0)
        ctx.uniform_buffers = sc_counts.get(2, 0)
        ctx.outputs = sc_counts.get(3, 0)
        ctx.storage_buffers = sc_counts.get(12, 0)

    return ctx


def _fmt_val(v: object) -> str:
    if v is None:
        return "-"
    if isinstance(v, tuple):
        return "x".join(str(x) for x in v)
    return str(v)


def format_sideband_comparison(
    r54: Optional[SidebandContext],
    r55: Optional[SidebandContext],
    vm: Optional[SidebandContext],
) -> str:
    """Render a 3-way sideband execution context comparison table."""
    rows = [
        ("Target / HW Core", "hw_core"),
        ("Code Size (bytes)", "code_bytes"),
        ("Instruction Count", "inst_count"),
        ("Register Mode", "reg_mode"),
        ("Work / Phys Regs", "work_regs"),
        ("FAU / FCST Slots", "fau_slots"),
        ("Uniform Buffers", "uniform_buffers"),
        ("Storage Buffers (SSBO)", "storage_buffers"),
        ("Images / Textures", "images_textures"),
        ("Shader Inputs", "inputs"),
        ("Shader Outputs", "outputs"),
        ("Descriptor Sets (VLKN)", "descriptor_sets"),
        ("Promoted .rodata", "rodata_tables"),
        ("Workgroup Size (KWGS)", "workgroup_size"),
        ("FSHA Flags", "fsha_flags"),
    ]
    lines: List[str] = []
    lines.append("--- Sideband Execution Context Comparison (Descriptors, FAUs, Regs, Resources) ---")
    lines.append(f"  {'Attribute':<24} | {'ddk r54p3':>14} | {'libMali r55p0':>14} | {'mali-llvm':>14} | Status")
    lines.append("  " + "-" * 84)
    for label, attr in rows:
        v54 = getattr(r54, attr, None) if r54 else None
        v55 = getattr(r55, attr, None) if r55 else None
        vvm = getattr(vm, attr, None) if vm else None
        if v54 is None and v55 is None and vvm is None:
            continue
        status = ""
        if v54 is not None and vvm is not None and v54 != vvm:
            status = "DIFF(vm!=r54)"
        elif v54 is not None and v55 is not None and v54 != v55:
            status = "DIFF(r55!=r54)"
        elif v54 is not None and vvm is not None and v54 == vvm:
            status = "MATCH"
        lines.append(
            f"  {label:<24} | {_fmt_val(v54):>14} | {_fmt_val(v55):>14} | {_fmt_val(vvm):>14} | {status}"
        )
    return "\n".join(lines)
