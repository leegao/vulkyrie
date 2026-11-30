#pragma once

#include "valhall/ValhallMIR.h"

namespace mali {
namespace subpass_valhall_mir {

/// Materializes DDK r54p3-faithful pre-RA Valhall SSA MIR at the end of
/// `ValhallDAGToDAGISel` for fragment shaders with varying/texture/blend pipelines:
/// live-in `COPY $h120/$h123`, half-register sample-position `REG_SEQUENCE`,
/// demand-driven subregister `COPY`s, `MOV_IMM_i32` constant materialization
/// (`getMovImm`), texture coordinate/descriptor `REG_SEQUENCE` + `TEX_SINGLE_CONV_i128_i64`,
/// `PSEUDO_FCLAMP_0_1_f32`, blend channel `REG_SEQUENCE`, `PSEUDO_MOV_i64`,
/// `PSEUDO_BLEND_v4f32`, and `C_EOS`.
bool materializeR54SsaMirAtISel(MachineFunction& MF);

/// Runs `ValhallShrinkSamplePos` transformations matching DDK r54p3 before
/// `ValhallTexCombine`: folds half-register sample-position `REG_SEQUENCE` into
/// `LD_VAR_IMM_W_XHXX_v2f32`, narrows 2-channel-used `TEX_SINGLE_CONV_i128_i64`
/// to `TEX_SINGLE_CONV_i64_i64`, and lowers `PSEUDO_MOV_i64` + `PSEUDO_BLEND_v4f32`
/// into `MOV_i32 $blenddescriptor0w0/w1` + `REG_SEQUENCE` + `BLEND_FRAG_XXXH_v4f32`.
bool runR54ShrinkSamplePosAndPreTexCombine(MachineFunction& MF);

/// Folds subregister `COPY %dst, %vec.cN` into consuming instructions and erases
/// the dead `COPY`s, matching DDK r54p3 `ValhallMachineOptimizeNode`.
bool foldAndEraseSubregCopiesR54(MachineFunction& MF);

/// Deduplicates identical `MOV_IMM_i32` instructions within each basic block,
/// matching DDK r54p3 `ValhallConstCSE`.
bool runR54ConstCSE(MachineFunction& MF);

/// Inserts `VARYING_MODE_UPDATE` before `LD_VAR_IMM_W_XHXX_v2f32` and sinks
/// `COPY $h120` past `LD_VAR_SPECIAL_W_f32`, matching DDK r54p3 `ValhallUpdateMode`.
bool runR54UpdateMode(MachineFunction& MF);

/// Propagates small inline-encodable `MOV_IMM_i32` constants (`0`, `1.0f`, `-1.0f`,
/// `2.0f`, etc.) into ALU consumers (`CSEL`, `FMA`, `FMUL`, `FADD`) and erases
/// dead `MOV_IMM_i32` definitions, matching DDK r54p3 `ValhallSmallConstantPropagation`.
bool runR54SmallConstantPropagation(MachineFunction& MF);

/// Promotes constant descriptor/uniform `REG_SEQUENCE` and `MOV_IMM_i32` operands on
/// `TEX_SINGLE`, `LD_PKA`, and `BLEND_FRAG` into FAU/uniform register operands
/// (`$ud0`, `$ur3`/`$ur2`, `$blenddescriptor0`), matching DDK r54p3 `ValhallGlobalConstProp`.
bool runR54GlobalConstProp(MachineFunction& MF);

/// Cleans up dead `MOV_IMM_i32`/`MOV_i32` definitions left unused after
/// `ValhallGlobalConstProp`, rewrites `BLEND_FRAG_XXXH_v4f32` + `C_EOS` into
/// `BLEND_FRAG_TERM_XXXH_v4f32`, and ensures `bb.1` blend trampoline MIR opcodes match
/// DDK r54p3 `ValhallExpandBlend`.
bool runR54ExpandBlend(MachineFunction& MF);

/// Coalesces pre-RA SSA pseudos (`VARYING_MODE_UPDATE`, `COPY`, `REG_SEQUENCE`)
/// during post-RA lowering in `ValhallInstructionPatcher` and schedules independent
/// post-texture `FMA` instructions together to match DDK r54p3 post-RA scheduling.
bool coalesceR54MirPreRegAllocPatch(MachineFunction& MF);

/// Finalizes `LD_VAR_IMM_W_XHXX_v2f32` -> `LD_VAR_IMM_W_v2f32` and
/// `BLEND_FRAG_TERM_XXXH_v4f32` -> `BLEND_FRAG_TERM_v4f32` in `ValhallFinalize`.
bool finalizeR54MirOpcodes(MachineFunction& MF);

} // namespace subpass_valhall_mir
} // namespace mali
