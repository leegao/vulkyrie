#pragma once

#include "valhall/ValhallMIR.h"

namespace mali {
namespace subpass_valhall_mir {

/// Returns true if `MF` is a 3-block non-discard diamond fragment shader with
/// dual implicit-LOD texture sampling, explicit-LOD texture sampling, log2,
/// and a 4-PHI blend merge block eligible for DDK r54p3 diamond pre-RA SSA MIR.
bool isR54DiamondFragTexBlendPattern(const MachineFunction& MF);

/// Returns true if `MF` was materialized by `materializeR54DiamondSsaMirAtISel`.
bool isR54DiamondSsaMir(const MachineFunction& MF);

/// Materializes DDK r54p3-faithful 3-block diamond pre-RA SSA MIR at ISel.
bool materializeR54DiamondSsaMirAtISel(MachineFunction& MF);

/// Runs `ValhallShrinkSamplePos` / `ValhallTexCombine` for diamond r54p3 MIR:
/// combines dual implicit-LOD textures into `TEX_DUAL_CONV_i64_i64`, shrinks
/// sample-pos `LD_VAR_IMM`, narrows explicit-LOD `TEX_SINGLE_NOCONV_i96_i96`,
/// expands `PSEUDO_FLOG2_FAST` and `PSEUDO_FRECIP_FAST_f32`, lowers blend
/// pseudos, and applies triangle block layout (`bb.2` before `bb.1`).
bool runR54DiamondPreTexCombine(MachineFunction& MF);

/// Cleans up dead `REG_SEQUENCE` and live-in `COPY` after subregister copy
/// folding during `ValhallMachineOptimizeNode`.
bool runR54DiamondMachineOptimizeCleanup(MachineFunction& MF);

/// Sinks dead `MOV_IMM_i32` constants from `bb.0` to `bb.2` before `ValhallAllocateFAU`.
bool runR54DiamondAllocateFAUSink(MachineFunction& MF);

/// Deduplicates cross-block `MOV_IMM_i32` constants and places dead texture
/// descriptor immediates to match DDK r54p3 `ValhallConstCSE`.
bool runR54DiamondConstCSE(MachineFunction& MF);

/// Folds `FNEG_f32` into consuming `FMA_f32` during `ValhallPropagateInputModifiers`.
bool runR54DiamondPropagateInputModifiers(MachineFunction& MF);

/// Fuses `FCMP_f32` + `CSEL_u32` into `CSEL_f32` during `ValhallPeepholeOptimizer`.
bool runR54DiamondPeephole(MachineFunction& MF);

/// Runs `ValhallUpdateMode` for diamond r54p3 MIR: inserts `VARYING_MODE_UPDATE`,
/// groups `LD_VAR_IMM_W_XHXX_v3f32` directly after `v2f32`, and sinks `COPY $h120`.
bool runR54DiamondUpdateMode(MachineFunction& MF);

/// Promotes texture descriptors (`$ud1`/`$ud2`), `LD_PKA` offsets (`$ur*`),
/// large `FMIN_f32` constants (`$ur8`), and `$blenddescriptor0` during
/// `ValhallGlobalConstProp`.
bool runR54DiamondGlobalConstProp(MachineFunction& MF);

/// Erases dead descriptor `MOV_IMM_i32`/`MOV_i32`, rewrites `BLEND_FRAG_XXXH_v4f32`
/// + `C_EOS` into `BLEND_FRAG_TERM_XXXH_v4f32`, and appends the `bb.3` trampoline.
bool runR54DiamondExpandBlend(MachineFunction& MF);

/// Coalesces diamond r54p3 pre-RA SSA pseudos and schedules post-RA instructions
/// during `ValhallInstructionPatcher`.
bool coalesceR54DiamondPostRA(MachineFunction& MF);

/// Applies final DDK r54p3 MIR opcodes, scoreboard slots, wait masks, and flow
/// modifiers for diamond fragment shaders in `ValhallFinalize` and `ValhallAsmPrinter`.
bool finalizeR54DiamondMirAndIsa(MachineFunction& MF);
bool normalizeR54DiamondFinalIsaOperands(MachineFunction& MF);

} // namespace subpass_valhall_mir
} // namespace mali
