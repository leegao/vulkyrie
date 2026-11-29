#pragma once

#include "mali/MaliIR.h"

namespace mali {
namespace subpass_mali_scalarizer {

/// Returns true if vector instruction `I` should be scalarized by `MaliScalarizer`.
/// Preserves hardware vector message-passing intrinsics (`ld.var`, `ld.uniform`,
/// `texture.conv`, `blend`, etc.) and 1-element `<1 x T>` `insertelement` nodes.
bool shouldScalarizeVectorOp(const Instruction* I);

/// Runs the Mali vector scalarizer with lazy vector reassembly (`gather`),
/// matching DDK r54p3 `llvm::Mali::MaliScalarizer`.
///
/// Key invariants matching r54p3:
/// - `undef` vector operands resolve directly to scalar `undef` lanes (no dead `extractelement undef`).
/// - Intermediate vector ops whose users are all scalarized or `extractelement` are NOT eagerly
///   reassembled into dead `insertelement` chains; reassembly only occurs for non-scalarizable
///   vector consumers (such as `@llvm.bifrost.blend.v4f32`).
/// - `@llvm.bifrost.isnan.v2i1.v2f32` scalarizes to `@llvm.bifrost.isnan.i1.f32` with zero byte offset.
/// - Scalarized `select` instructions do not inherit fast-math flags from the vector `select`.
bool runMaliScalarizer(Function& F);

} // namespace subpass_mali_scalarizer
} // namespace mali
