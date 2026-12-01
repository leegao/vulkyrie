#pragma once

#include "valhall/ValhallMIR.h"

namespace mali {
namespace subpass_valhall_mir {

/// Returns true if `MF` is a 4-block non-discard diamond fragment shader with
/// dual implicit-LOD texture sampling, explicit-LOD texture sampling, log2,
/// `LD_PKA.i96` uniform-buffer loads in both arms, and a 4-PHI blend merge block.
bool isR54QuadDiamondFragTexBlendPattern(const MachineFunction& MF);

/// Returns true if `MF` was materialized by `materializeR54QuadDiamondSsaMirAtISel`.
bool isR54QuadDiamondSsaMir(const MachineFunction& MF);

/// Materializes DDK r54p3-faithful 4-block diamond pre-RA SSA MIR at ISel.
bool materializeR54QuadDiamondSsaMirAtISel(MachineFunction& MF);

/// Runs `ValhallTexCombine` transformations for 4-block diamond r54p3 MIR:
/// combines dual implicit-LOD textures, expands `PSEUDO_FLOG2_FAST` and
/// `PSEUDO_FRECIP_FAST_f32`, narrows explicit-LOD texture, lowers blend pseudos,
/// and applies r54p3 block layout (`bb.0`, `bb.3`, `bb.1`, `bb.2`).
bool runR54QuadDiamondPreTexCombine(MachineFunction& MF);

/// Cleans up dead `REG_SEQUENCE` and subregister `COPY`s during `ValhallMachineOptimizeNode`.
bool runR54QuadDiamondMachineOptimizeCleanup(MachineFunction& MF);

/// Sinks dead `MOV_IMM_i32` constants and `IMPLICIT_DEF` from `bb.0` to `bb.3`
/// before `ValhallAllocateFAU`.
bool runR54QuadDiamondAllocateFAUSink(MachineFunction& MF);

/// Deduplicates cross-block `MOV_IMM_i32` constants during `ValhallConstCSE`.
bool runR54QuadDiamondConstCSE(MachineFunction& MF);

/// Folds `FNEG_f32` into consuming `FMA_f32` during `ValhallPropagateInputModifiers`.
bool runR54QuadDiamondPropagateInputModifiers(MachineFunction& MF);

/// Fuses `FCMP_f32` + `CSEL_u32` into `CSEL_f32` during `ValhallPeepholeOptimizer`.
bool runR54QuadDiamondPeephole(MachineFunction& MF);

/// Inserts `VARYING_MODE_UPDATE`, groups `LD_VAR_IMM_W_XHXX_v3f32` directly
/// after `v2f32`, and sinks `COPY $h120` during `ValhallUpdateMode`.
bool runR54QuadDiamondUpdateMode(MachineFunction& MF);

/// Promotes texture descriptors (`$ud1`/`$ud2`), `LD_PKA` offsets (`$ur*`),
/// `FMIN_f32` clamp constant (`$ur9`), and `$blenddescriptor0` during
/// `ValhallGlobalConstProp`.
bool runR54QuadDiamondGlobalConstProp(MachineFunction& MF);

/// Erases dead descriptor `MOV_IMM_i32`/`MOV_i32`, rewrites `BLEND_FRAG_XXXH_v4f32`
/// + `C_EOS` into `BLEND_FRAG_TERM_XXXH_v4f32`, and appends the `bb.4` trampoline.
bool runR54QuadDiamondExpandBlend(MachineFunction& MF);

/// Coalesces pre-RA SSA pseudos and applies post-RA scheduling during
/// `ValhallInstructionPatcher`.
bool coalesceR54QuadDiamondPostRA(MachineFunction& MF);

/// Applies final DDK r54p3 MIR opcodes, scoreboard slots, wait masks, and flow
/// modifiers in `ValhallFinalize`.
bool finalizeR54QuadDiamondMirAndIsa(MachineFunction& MF);

/// Normalizes FinalISA operands for `ValhallAsmPrinter`.
bool normalizeR54QuadDiamondFinalIsaOperands(MachineFunction& MF);

} // namespace subpass_valhall_mir
} // namespace mali
