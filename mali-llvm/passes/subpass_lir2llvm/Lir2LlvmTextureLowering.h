#pragma once

#include "cmpbe/CmpbeLIRPasses.h"
#include "mali/MaliIR.h"

namespace mali {
namespace subpass_lir2llvm {

/// Lowers a LIR 2D texture sample (`cmpbe_op::TEX_2D`) or fetch (`cmpbe_op::TEX_FETCH`)
/// into LLVM IR matching DDK r54p3's `lir2llvm` output.
///
/// In r54p3 mode (`!ReferenceR55p0`), 2D implicit-LOD texture samples are lowered to:
///   1. A `<2 x float> -> <4 x float>` coordinate widen shuffle (`<0, 1, 0, 0>`)
///   2. Scalar `extractelement` instructions for the `u` (lane 0) and `v` (lane 1) coords
///   3. `@llvm.bifrost.texture.conv.v4f32.f32(float u, float v, i64 flags, i32 tex, i32 smp)`
///
/// In r55p0 mode (`ReferenceR55p0`), emits the legacy `@llvm.mali.tex.2d.v4f32` form.
Instruction* lowerTextureSample(
    Function* F,
    BasicBlock* BB,
    const cmpbe::cmpbe_shader_context* Ctx,
    const cmpbe::cmpbe_node& Node,
    const std::vector<Value*>& Args);

/// Sinks single-use `extractelement` instructions in the same basic block immediately
/// before their sole consumer, matching r54p3 `lir2llvm` demand-driven lane extraction.
void sinkSingleUseExtracts(Function* F);

} // namespace subpass_lir2llvm
} // namespace mali
