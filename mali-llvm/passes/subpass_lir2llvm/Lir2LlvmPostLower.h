#pragma once

#include "cmpbe/CmpbeLIRPasses.h"
#include "mali/MaliIR.h"

#include <cstddef>

namespace mali {
namespace subpass_lir2llvm {

/// Runs post-lowering IR canonicalization passes that match DDK r54p3's `lir2llvm`
/// output for fragment shaders:
///   - Erases dead `extractelement` instructions left behind by vector-combine folds.
///   - Sinks secondary `ld.var` groups in the entry block to immediately before their
///     first in-block consumer when no discard is present.
///   - Sinks cross-block `extractelement` and pure `recip.fast` instructions to before
///     their earliest in-block consumer.
///   - Unifies multiple identical fragment `blend + ret void` exits into a single
///     shared exit block with a `phi <4 x float>` and r54p3 diamond block ordering.
void runR54FragmentPostLowerCleanup(
    Function* F,
    const cmpbe::cmpbe_shader_context* Ctx,
    size_t LirBlockOffset,
    bool HasDiscardInShader);

/// Creates a `zeroinitializer` constant vector value of the given vector type.
Value* getOrCreateZeroInitializer(Function* F, Type* VecTy);

} // namespace subpass_lir2llvm
} // namespace mali
