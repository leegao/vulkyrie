#pragma once

#include "valhall/ValhallMIR.h"

namespace mali {
namespace subpass_valhall_mir {

/// Returns true if MF is a single-block r54p3 compute shader whose LLVM IR uses
/// the standard global-ID + SSBO pointer (`ld.uniform.p1i8` + `load`/`store`) form.
bool isR54ComputeSsboPattern(const MachineFunction& MF);

/// Returns true if MF already carries materialized r54p3 compute SSA MIR.
bool isR54ComputeSsaMir(const MachineFunction& MF);

/// Materializes DDK r54p3-faithful pre-RA Valhall SSA MIR at the end of
/// `ValhallDAGToDAGISel` for compute SSBO shaders (`COPY $r60`, `PSEUDO_MOV_i64`,
/// `AND_i64`, `LD_PKA_i64`, `SHADD_u64`, `U16_TO_U32_XH`, `IMUL_u32`, `IADD_u32`,
/// `IADD_XXR_u64`, `SHADD_XXHX_u64`, `LOAD_i32`, ALU body, `STORE_i32`, `C_EOS`).
bool materializeR54ComputeSsaMirAtISel(MachineFunction& MF);

/// Expands `PSEUDO_MOV_i64` into `MOV_IMM_i32` pair + `REG_SEQUENCE` and removes
/// dead `IMPLICIT_DEF` nodes prior to `ValhallTexCombine`.
bool runR54ComputePreTexCombine(MachineFunction& MF);

/// Folds half-register `COPY %dst, %src.halfreg_0` into consuming instructions
/// and erases the dead copy in `ValhallMachineOptimizeNode`.
bool runR54ComputeMachineOpt(MachineFunction& MF);
bool runR54ComputeAllocateFAU(MachineFunction& MF);

/// Folds `U16_TO_U32_XH` feeding `IMUL_u32` into `IMUL_XHX_u32` in
/// `ValhallGlobalInputModifiers` (`ValhallPropagateInputModifiers`).
bool runR54ComputePropagateOutputModifiers(MachineFunction& MF);

bool runR54ComputePropagateInputModifiers(MachineFunction& MF);

/// Fuses `ICMP_u32` + `CSEL_v2u16` into `CSEL_u32` in `ValhallPeepholeOptimizer`.
bool runR54ComputePeephole(MachineFunction& MF);

/// Propagates small inline immediates (`65535` into `AND_i64`, `16`/`4`/etc. into
/// `IMUL_XHX_u32` and `IADD_u32`) and erases dead constant materializations in
/// `ValhallSmallConstantPropagation`.
bool runR54ComputeSmallConstProp(MachineFunction& MF);

/// Promotes descriptor and offset `MOV_IMM_i32` operands of `LD_PKA_i64` into
/// uniform registers (`$ur0`, `$ur1`, `$ur2`) in `ValhallGlobalConstProp`.
bool runR54ComputeGlobalConstProp(MachineFunction& MF);

/// Performs post-RA scheduling, physical register allocation, dependency slot
/// assignment (`.slot0`/`.slot2`), and scoreboard waits (`.wait0`/`.wait2`/`.end`)
/// for compute SSA MIR in `ValhallInstructionPatcher`.
bool coalesceR54ComputePostRA(MachineFunction& MF);

/// Finalizes compute MIR opcodes and FinalISA mnemonics in `ValhallFinalize`.
bool finalizeR54ComputeMirAndIsa(MachineFunction& MF);

} // namespace subpass_valhall_mir
} // namespace mali
