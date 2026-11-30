#pragma once

#include "valhall/ValhallMIR.h"

namespace mali {
namespace subpass_valhall_mir {

/// Returns true if `MF` is a multi-block fragment shader with discard/atest,
/// implicit+explicit texture sampling, and a blend merge block eligible for
/// DDK r54p3 multi-block pre-RA SSA MIR materialization.
bool isR54MultiBlockFragTexBlendPattern(const MachineFunction& MF);

/// Materializes DDK r54p3-faithful multi-block pre-RA SSA MIR at the end of
/// `ValhallDAGToDAGISel` (live-in COPYs, sample-position REG_SEQUENCE, demand-driven
/// subregister COPYs, MOV_IMM_i32 materialization, PSEUDO_FRECIP_FAST_f32,
/// PSEUDO_ATEST_XHX, PSEUDO_FLOG2_FAST, PSEUDO_FCLAMP_*, PHI, PSEUDO_BLEND_v4f32,
/// C_EOS, BRANCH, and JUMP_LOCAL).
bool materializeR54MultiBlockSsaMirAtISel(MachineFunction& MF);

/// Runs `ValhallShrinkSamplePos` / pre-`ValhallTexCombine` transformations for
/// multi-block r54p3 MIR: shrinks sample-pos REG_SEQUENCE into `LD_VAR_IMM_W_XHXX_*`,
/// narrows `TEX_SINGLE_*`, lowers `PSEUDO_FRECIP_FAST_f32`, `PSEUDO_ATEST_XHX`,
/// `PSEUDO_FLOG2_FAST`, `PSEUDO_MOV_i64` + `PSEUDO_BLEND_v4f32`, and performs
/// triangle block placement (`bb.2` before `bb.1`).
bool runR54MultiBlockPreTexCombine(MachineFunction& MF);

/// Fuses `ICMP_u32` + `CSEL_v2u16` into `CSEL_u32` during `ValhallPeepholeOptimizer`.
bool fuseR54IcmpCselV2u16(MachineFunction& MF);

/// Runs `ValhallUpdateMode` for multi-block r54p3 MIR: inserts `VARYING_MODE_UPDATE`
/// and groups `LD_VAR_IMM_W_XHXX_v3f32` directly after `LD_VAR_IMM_W_XHXX_v2f32`.
bool runR54MultiBlockUpdateMode(MachineFunction& MF);

/// Runs `ValhallGlobalConstProp` across all blocks for multi-block r54p3 MIR:
/// promotes texture descriptors (`$ud1`/`$ud2`), `LD_PKA_i64`/`LD_PKA_i32` offsets
/// (`$ur*`), large `FMIN_f32` constants (`$ur9`), and `$blenddescriptor0`.
bool runR54MultiBlockGlobalConstProp(MachineFunction& MF);

/// Runs `ValhallExpandBlend` across all blocks for multi-block r54p3 MIR:
/// cleans up dead `MOV_IMM_i32`/`MOV_i32`, rewrites `BLEND_FRAG_XXXH_v4f32` + `C_EOS`
/// into `BLEND_FRAG_TERM_XXXH_v4f32`, and tags the `bb.3` blend trampoline.
bool runR54MultiBlockExpandBlend(MachineFunction& MF);

/// Coalesces multi-block r54p3 pre-RA SSA pseudos during `ValhallInstructionPatcher`,
/// materializes zero-PHI moves (`IADD_IMM`/`MOV_i32`), and schedules post-RA
/// instructions to match DDK r54p3 `ValhallFinalize` and `FinalISA`.
bool coalesceR54MultiBlockPostRA(MachineFunction& MF);

/// Applies final DDK r54p3 MIR opcode/slot/wait/flow finalization for multi-block
/// fragment shaders in `ValhallFinalize` and `ValhallAsmPrinter`.
bool finalizeR54MultiBlockMirAndIsa(MachineFunction& MF);

} // namespace subpass_valhall_mir
} // namespace mali
