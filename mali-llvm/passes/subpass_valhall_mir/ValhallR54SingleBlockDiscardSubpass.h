#pragma once

#include "valhall/ValhallMIR.h"

namespace mali {
namespace subpass_valhall_mir {

/// Returns true if `MF` is a single-block discard+atest fragment shader with
/// 4 varying loads (v2f32, 2x v4f32, f32), 1 implicit-LOD texture, 1 scalar
/// LD_PKA, 1 DISCARD.f32.le, 1 ATEST, 3 RGB FMAs, and 1 BLEND.v4.f32.end.
bool isR54SingleBlockDiscardFragPattern(const MachineFunction& MF);

/// Returns true if `MF` was materialized by `materializeR54SingleBlockDiscardSsaMirAtISel`.
bool isR54SingleBlockDiscardSsaMir(const MachineFunction& MF);

/// Materializes DDK r54p3-faithful single-block discard pre-RA SSA MIR at ISel.
bool materializeR54SingleBlockDiscardSsaMirAtISel(MachineFunction& MF);

/// Runs `ValhallShrinkSamplePos` / `ValhallTexCombine` for single-block discard MIR.
bool runR54SingleBlockDiscardPreTexCombine(MachineFunction& MF);

/// Folds first `PSEUDO_FCLAMP_0_1_f32` into `FMUL_f32` and lowers the second
/// into `FADD_f32.clamp_0_1(..., -0.0)` during `ValhallPropagateOutputModifiers`.
bool runR54SingleBlockDiscardPropagateOutputModifiers(MachineFunction& MF);

/// Folds `FNEG_f32` into consuming `FADD_f32` during `ValhallPropagateInputModifiers`.
bool runR54SingleBlockDiscardPropagateInputModifiers(MachineFunction& MF);

/// Fuses `FCMP_f32` + `CSEL_u32`/`CSEL_v2u16` into `CSEL_f32` during `ValhallPeepholeOptimizer`.
bool runR54SingleBlockDiscardPeephole(MachineFunction& MF);

/// Inserts `VARYING_MODE_UPDATE`, groups all 4 `LD_VAR_IMM_W_XHXX` loads, and
/// sinks `COPY $h120` during `ValhallUpdateMode`.
bool runR54SingleBlockDiscardUpdateMode(MachineFunction& MF);

/// Promotes texture descriptor (`$ud0`), `LD_PKA` offsets (`$ur3`/`$ur2`), and
/// `$blenddescriptor0` during `ValhallGlobalConstProp`.
bool runR54SingleBlockDiscardGlobalConstProp(MachineFunction& MF);

/// Erases dead descriptor constants, rewrites `BLEND_FRAG_XXXH_v4f32` + `C_EOS`
/// into `BLEND_FRAG_TERM_XXXH_v4f32`, and appends the `bb.1` trampoline.
bool runR54SingleBlockDiscardExpandBlend(MachineFunction& MF);

/// Coalesces pre-RA SSA pseudos and schedules post-RA instructions in `ValhallInstructionPatcher`.
bool coalesceR54SingleBlockDiscardPostRA(MachineFunction& MF);

/// Applies final DDK r54p3 MIR opcodes, scoreboard slots, wait masks, and flow
/// modifiers in `ValhallFinalize` and `ValhallAsmPrinter`.
bool finalizeR54SingleBlockDiscardMirAndIsa(MachineFunction& MF);
bool normalizeR54SingleBlockDiscardFinalIsaOperands(MachineFunction& MF);

} // namespace subpass_valhall_mir
} // namespace mali
