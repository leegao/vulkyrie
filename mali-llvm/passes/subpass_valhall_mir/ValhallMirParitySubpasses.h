#pragma once

#include "valhall/ValhallMIR.h"

namespace mali {
namespace subpass_valhall_mir {

/// Interleaves independent `(FMUL, FMUL, FCMP, CSEL, FCMP, CSEL)` sequences emitted
/// from scalarized coordinate guards into `(FMUL, FCMP, CSEL, FMUL, FCMP, CSEL)` so
/// live ranges stay compact and match DDK r54p3 `ValhallDAGToDAGISel` scheduling.
bool interleaveIndependentMulSelectPairs(MachineFunction& MF);

/// Erases dead subregister extract copies (`MOV.i32 %v, %vec.cN`) once all uses of
/// `%v` have been forwarded to `%vec.cN`, matching DDK r54p3 `ValhallMachineOptimizeNode`.
bool eraseDeadSubregCopies(MachineFunction& MF);

/// Hoists independent fragment `LD_PKA` loads (FAU/immediate operands only, with no
/// physical-register hazard across the moved span) to immediately after the first
/// `LD_VAR_IMM` post-RA, matching DDK r54p3 post-RA scheduling (`ValhallFinalize`).
bool hoistIndependentFragmentLdPkaPostRA(MachineFunction& MF);

/// Folds `FNEG.f32 %dst, %src` into `.neg` input modifiers on consuming floating-point
/// instructions (`FMUL`, `FMA`, `FADD`, `FCMP`, `FMIN`, `FMAX`) and erases dead `FNEG.f32`
/// definitions, matching DDK r54p3 `ValhallPropagateInputModifiers`.
bool foldFnegInputModifiers(MachineFunction& MF);

/// Fuses `FCMP.f32 %cmp, %x, %x` followed by `CSEL.u32 %dst, %cmp, %t, %f` into
/// Valhall's hardware 4-source `CSEL.f32.ne %dst, %x, %x, %t, %f` and erases the dead
/// `FCMP.f32`, matching DDK r54p3 `ValhallPeepholeOptimizer`.
bool fuseFcmpCselPeephole(MachineFunction& MF);

/// Sinks non-discard-critical SSA ALU instructions (`FADD`, `CSEL`, `FMA`) past
/// `DISCARD` + `ATEST` so discarded fragments skip post-alpha-test color math,
/// matching DDK r54p3 fragment scheduling.
bool sinkNonDiscardAluAfterAtest(MachineFunction& MF);

/// Appends the address-taken `bb.1` dynamic blend-shader trampoline (`3x COPY` +
/// `PSEUDO_CALL_BLEND_IND_NORET_i32`) for fragment shaders terminating in a single
/// `BLEND.v4.f32.end`, matching DDK r54p3 `ValhallExpandBlend`.
bool expandBlendTrampoline(MachineFunction& MF);

/// Lowers `bb.1`'s pre-RA blend-shader trampoline into the post-RA Valhall sequence
/// (`MOV.i32 R52`, `MOV.i32 R53`, `MOV_IMM.i32 R54, #0`, `CALL_NOSTACK_NORET_BLEND`),
/// matching DDK r54p3 `ValhallInstructionPatcher` / `ValhallFinalize`.
bool lowerBlendTrampolinePostRA(MachineFunction& MF);

/// Lowers `FMUL.f32 dst, a, b` -> `FMA.f32 dst, a, b, -#0.0` (preserving output
/// modifiers, waits, and kill flags) immediately prior to Valhall 64-bit ISA emission,
/// matching DDK r54p3's MC-level FMUL encoding.
bool lowerFmulToFmaForAsm(MachineFunction& MF);

/// Merges duplicate trailing `BLEND.v4.f32.slot0.end` exits across two consecutive
/// diamond branch blocks by replacing the first block's trailing `BLEND` with
/// `BRANCHZ.reconverge 0xFFFFFFFF, offset:1` jumping to the shared final `BLEND`.
bool mergeTrailingBlendExits(MachineFunction& MF);

/// Sinks `FRCP.f32` (and its single-use `FMA.f32` producer, when independent of
/// intervening instructions) immediately before its first consumer in the same block,
/// matching DDK r54p3 scheduling of reciprocal denominators after independent RGB math.
bool sinkFrcpBeforeConsumers(MachineFunction& MF);

/// Ensures the `.end` flow-control terminator in a vertex shader is placed on the final
/// instruction of the exit block rather than an earlier `ST_CVT` when additional output
/// stores follow `gl_Position`.
bool fixVertexEndPlacement(MachineFunction& MF);

/// Prunes dead `BRANCHZ` instructions targeting empty fallthrough blocks and removes
/// redundant back-to-back `BRANCHZ` instructions testing the same unmodified condition
/// register across empty or non-clobbering blocks.
bool pruneEmptyAndDuplicateBranches(MachineFunction& MF);

} // namespace subpass_valhall_mir
} // namespace mali
