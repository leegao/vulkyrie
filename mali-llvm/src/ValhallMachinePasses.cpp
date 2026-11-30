#include "valhall/ValhallMachinePasses.h"

namespace mali {
namespace Valhall {

char ValhallTexLoweringLegacy::ID        = 0;
char ValhallPreISelLegacy::ID            = 0;
char ValhallDAGToDAGISel::ID             = 0;
char ValhallPilotOffset::ID              = 0;
char ValhallQuadDivergentTex::ID         = 0;
char ValhallTruncateImmediates::ID       = 0;
char ValhallShrinkSamplePos::ID          = 0;
char ValhallTexCombine::ID               = 0;
char ValhallMachineOptimizeNode::ID      = 0;
char ValhallAllocateFAU::ID              = 0;
char ValhallConstCSE::ID                 = 0;
char ValhallOptimizeRegSequence::ID      = 0;
char ValhallGlobalOutputModifiers::ID    = 0;
char ValhallGlobalInputModifiers::ID     = 0;
char ValhallPeepholeOptimizer::ID        = 0;
char ValhallUpdateMode::ID               = 0;
char ValhallSmallConstantPropagation::ID = 0;
char ValhallGlobalConstProp::ID          = 0;
char ValhallHoistLargeRegSequence::ID    = 0;
char ValhallProcessImplicitDefs::ID      = 0;
char ValhallExpandBlend::ID              = 0;
char ValhallShrinkRayTri::ID             = 0;
char ValhallSplitEnterSIMD::ID           = 0;
char ValhallConvergence::ID              = 0;
char ValhallBreakLiveRange::ID           = 0;
char ValhallCreateImmSequence::ID        = 0;
char ValhallUnspiller::ID                = 0;
char ValhallSIMDStateSaveRestore::ID     = 0;
char ValhallPostRALICM::ID               = 0;
char ValhallSpillVectorizer::ID          = 0;
char ValhallLateUpdateMode::ID           = 0;
char ValhallInstructionPatcher::ID       = 0;
char ValhallPostRAOptimizeNode::ID       = 0;
char ValhallSingleBackEdge::ID           = 0;
char ValhallLegalizeEmptyBlocks::ID      = 0;
char ValhallPreAntiDepSched::ID          = 0;
char ValhallFixupBlendComponents::ID     = 0;
char ValhallExpandViewportTransform::ID  = 0;
char ValhallFixedWaits::ID               = 0;
char ValhallClauseDepAnalysis::ID        = 0;
char ValhallFinalize::ID                 = 0;
char ValhallStaticInstrCount::ID         = 0;
char ValhallAsmPrinter::ID               = 0;

} // namespace Valhall
} // namespace mali
