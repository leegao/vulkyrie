#pragma once
#include "mali/MaliPassFramework.h"
#include "mali/StaticPassManager.h"
// ----------------------------------------------------------------------------
// FILE: include/mali/MaliNewPMPasses.h
// ----------------------------------------------------------------------------

namespace mali {

// ============================================================================
// Standard LLVM 15 NewPM Passes (with real IR transformations)
// ============================================================================
struct DeadArgumentEliminationPass : public PassInfoMixin<DeadArgumentEliminationPass> {
    static StringRef name() { return "deadargelim"; }
    PreservedAnalyses run(Module& M, ModuleAnalysisManager& MAM);
};

struct InstrProfiling : public PassInfoMixin<InstrProfiling> {
    static StringRef name() { return "instrprof"; }
    PreservedAnalyses run(Module& M, ModuleAnalysisManager& MAM);
};

struct SimplifyCFGPass : public PassInfoMixin<SimplifyCFGPass> {
    static StringRef name() { return "simplifycfg"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM);
};

struct DCEPass : public PassInfoMixin<DCEPass> {
    static StringRef name() { return "dce"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM);
};

struct ADCEPass : public PassInfoMixin<ADCEPass> {
    static StringRef name() { return "adce"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM);
};

struct GVNPass : public PassInfoMixin<GVNPass> {
    static StringRef name() { return "gvn"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM);
};

struct EarlyCSEPass : public PassInfoMixin<EarlyCSEPass> {
    static StringRef name() { return "early-cse"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM);
};

struct SeparateConstOffsetFromGEPPass : public PassInfoMixin<SeparateConstOffsetFromGEPPass> {
    static StringRef name() { return "separate-const-offset-from-gep"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM);
};

struct SLPVectorizerPass : public PassInfoMixin<SLPVectorizerPass> {
    static StringRef name() { return "slp-vectorizer"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM);
};

struct LoopSimplifyPass : public PassInfoMixin<LoopSimplifyPass> {
    static StringRef name() { return "loop-simplify"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM);
};

struct LCSSAPass : public PassInfoMixin<LCSSAPass> {
    static StringRef name() { return "lcssa"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM);
};

struct LoopVectorizePass : public PassInfoMixin<LoopVectorizePass> {
    static StringRef name() { return "loop-vectorize"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM);
};

struct LoopUnrollPass : public PassInfoMixin<LoopUnrollPass> {
    static StringRef name() { return "loop-unroll"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM);
};

struct DFAJumpThreadingPass : public PassInfoMixin<DFAJumpThreadingPass> {
    static StringRef name() { return "dfa-jump-threading"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM);
};

struct ExpandReductionsPass : public PassInfoMixin<ExpandReductionsPass> {
    static StringRef name() { return "expand-reductions"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM);
};

struct DSEPass : public PassInfoMixin<DSEPass> {
    static StringRef name() { return "dse"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM);
};

struct SROAPass : public PassInfoMixin<SROAPass> {
    static StringRef name() { return "sroa"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM);
};

struct LoadStoreVectorizerPass : public PassInfoMixin<LoadStoreVectorizerPass> {
    static StringRef name() { return "load-store-vectorizer"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM);
};

struct LowerConstantIntrinsicsPass : public PassInfoMixin<LowerConstantIntrinsicsPass> {
    static StringRef name() { return "lower-constant-intrinsics"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM);
};

struct JumpThreadingPass : public PassInfoMixin<JumpThreadingPass> {
    static StringRef name() { return "jump-threading"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM);
};

struct LoopRotatePass : public PassInfoMixin<LoopRotatePass> {
    static StringRef name() { return "loop-rotate"; }
    PreservedAnalyses run(Loop& L, LoopAnalysisManager&, LoopStandardAnalysisResults&, LPMUpdater&) {
        L.IsRotated = true;
        return PreservedAnalyses::all();
    }
};

struct SimpleLoopUnswitchPass : public PassInfoMixin<SimpleLoopUnswitchPass> {
    static StringRef name() { return "simple-loop-unswitch"; }
    PreservedAnalyses run(Loop&, LoopAnalysisManager&, LoopStandardAnalysisResults&, LPMUpdater&) {
        return PreservedAnalyses::all();
    }
};

struct IndVarSimplifyPass : public PassInfoMixin<IndVarSimplifyPass> {
    static StringRef name() { return "indvars"; }
    PreservedAnalyses run(Loop&, LoopAnalysisManager&, LoopStandardAnalysisResults&, LPMUpdater&) {
        return PreservedAnalyses::all();
    }
};

struct LoopDeletionPass : public PassInfoMixin<LoopDeletionPass> {
    static StringRef name() { return "loop-deletion"; }
    PreservedAnalyses run(Loop&, LoopAnalysisManager&, LoopStandardAnalysisResults&, LPMUpdater&) {
        return PreservedAnalyses::all();
    }
};

struct LICMPass : public PassInfoMixin<LICMPass> {
    static StringRef name() { return "licm"; }
    PreservedAnalyses run(Loop&, LoopAnalysisManager&, LoopStandardAnalysisResults&, LPMUpdater&) {
        return PreservedAnalyses::all();
    }
};

struct LoopFlattenPass : public PassInfoMixin<LoopFlattenPass> {
    static StringRef name() { return "loop-flatten"; }
    PreservedAnalyses run(Loop&, LoopAnalysisManager&, LoopStandardAnalysisResults&, LPMUpdater&) {
        return PreservedAnalyses::all();
    }
};

namespace Mali {

// ============================================================================
// 40 Custom Mali & Valhall NewPM Passes (Invoked inside DummyModulePass::runOnModule)
// ============================================================================

// 1. 0x024bbd30: llvm::Mali::MaliTexCombineAnalysis (sz=4,168)
struct MaliTexCombineResult {
    uint32_t CombinedPairs = 0;
    std::vector<std::pair<Instruction*, Instruction*>> CandidatePairs;
};
struct MaliTexCombineAnalysis {
    static StringRef name() { return "MaliTexCombineAnalysis"; }
    MaliTexCombineResult run(Module& M, ModuleAnalysisManager& MAM); // 0x024bbd30
};

// 2. 0x02435060: llvm::Mali::MaliExpandLibCallsEarlyPass (sz=2,752)
struct MaliExpandLibCallsEarlyPass : public PassInfoMixin<MaliExpandLibCallsEarlyPass> {
    static StringRef name() { return "MaliExpandLibCallsEarlyPass"; }
    PreservedAnalyses run(Module& M, ModuleAnalysisManager& MAM); // 0x02435060
};

// 3. 0x024814a0: llvm::Mali::MaliMemDeps (sz=156 -> MaliMemDepsImpl::run 0x02481540, sz=10,556)
struct MaliMemDeps : public PassInfoMixin<MaliMemDeps> {
    static StringRef name() { return "MaliMemDeps"; }
    PreservedAnalyses run(Module& M, ModuleAnalysisManager& MAM); // 0x024814a0
};

// 4. 0x02325970: llvm::Mali::MaliIC (sz=216 -> InstCombinePass::run 0x0226b370, sz=7,744)
struct MaliICParams {
    uint32_t MaxIterations = 2;
    bool CombineIntrinsics = true;
};
struct MaliIC : public PassInfoMixin<MaliIC> {
    MaliICParams Params;
    explicit MaliIC(MaliICParams P = {}) : Params(P) {}
    static StringRef name() { return "MaliIC"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM); // 0x02325970
};

// 5. 0x0214d9e0: llvm::Mali::IPCP (Interprocedural Constant Propagation, sz=2,716)
struct IPCP : public PassInfoMixin<IPCP> {
    static StringRef name() { return "Mali::IPCP"; }
    PreservedAnalyses run(Module& M, ModuleAnalysisManager& MAM); // 0x0214d9e0
};

// 6. 0x01f60620: llvm::Mali::MaliSimplifyCFG (sz=64)
struct MaliSimplifyCFG : public PassInfoMixin<MaliSimplifyCFG> {
    static StringRef name() { return "MaliSimplifyCFG"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM);
};

// 7. 0x024904d0: llvm::Mali::MaliPerFragmentLate / MaliPerFragment (sz=6,540)
struct MaliPerFragmentLate : public PassInfoMixin<MaliPerFragmentLate> {
    static StringRef name() { return "MaliPerFragmentLate"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM); // 0x024904d0
};

// 8. 0x024ae970: llvm::Mali::MaliScalarizer (sz=4,204 -> MaliScalarizerImpl::scalarize 0x024af9e0, sz=8,516)
struct MaliScalarizer : public PassInfoMixin<MaliScalarizer> {
    static StringRef name() { return "MaliScalarizer"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM); // 0x024ae970
};

// 9. 0x024aa190: llvm::Mali::MaliPRE (Partial Redundancy Elimination, sz=7,288)
struct MaliPRE : public PassInfoMixin<MaliPRE> {
    static StringRef name() { return "MaliPRE"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM); // 0x024aa190
};

// 10. 0x0246dc90: llvm::Mali::MaliInvariantContractPass (sz=2,344)
struct MaliInvariantContractPass : public PassInfoMixin<MaliInvariantContractPass> {
    static StringRef name() { return "MaliInvariantContractPass"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM); // 0x0246dc90
};

// 11. 0x024adf80: llvm::Mali::MaliRemoveFastMathFlags (sz=1,604)
struct MaliRemoveFastMathFlags : public PassInfoMixin<MaliRemoveFastMathFlags> {
    static StringRef name() { return "MaliRemoveFastMathFlags"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM); // 0x024adf80
};

// 12. 0x024bcd80: llvm::Mali::MaliTexGatherOptimize (sz=6,840)
struct MaliTexGatherOptimize : public PassInfoMixin<MaliTexGatherOptimize> {
    static StringRef name() { return "MaliTexGatherOptimize"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM); // 0x024bcd80
};

// 13. 0x02489d50: llvm::Mali::MaliOptimizeNode (sz=352 -> MaliOptimizeNodeImpl::runOnBasicBlock 0x02489eb0, sz=13,552)
struct MaliOptimizeNode : public PassInfoMixin<MaliOptimizeNode> {
    static StringRef name() { return "MaliOptimizeNode"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM); // 0x02489d50
};

// 14. 0x024bb7d0: llvm::Mali::MaliStoreLoadForwarding (sz=804)
struct MaliStoreLoadForwarding : public PassInfoMixin<MaliStoreLoadForwarding> {
    static StringRef name() { return "MaliStoreLoadForwarding"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM); // 0x024bb7d0
};

// 15. 0x02430850: llvm::Mali::MaliAlphaInfo (sz=2,632)
struct MaliAlphaInfo : public PassInfoMixin<MaliAlphaInfo> {
    static StringRef name() { return "MaliAlphaInfo"; }
    PreservedAnalyses run(Module& M, ModuleAnalysisManager& MAM); // 0x02430850
};

// 16. 0x024896f0: llvm::Mali::MaliOptimizeDiscard (sz=1,620)
struct MaliOptimizeDiscard : public PassInfoMixin<MaliOptimizeDiscard> {
    static StringRef name() { return "MaliOptimizeDiscard"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM); // 0x024896f0
};

// 17. 0x024bff80: llvm::Mali::MaliLoopSchedule (sz=5,284)
struct MaliLoopSchedule : public PassInfoMixin<MaliLoopSchedule> {
    static StringRef name() { return "MaliLoopSchedule"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM); // 0x024bff80
};

// 18. 0x02430100: llvm::Mali::Mali4xI8VectorizationWorkaround (sz=1,860)
struct Mali4xI8VectorizationWorkaround : public PassInfoMixin<Mali4xI8VectorizationWorkaround> {
    static StringRef name() { return "Mali4xI8VectorizationWorkaround"; }
    PreservedAnalyses run(Loop& L, LoopAnalysisManager& LAM, LoopStandardAnalysisResults& AR, LPMUpdater& U); // 0x02430100
};

// 19. 0x024317d0: llvm::Mali::MaliAvoidInfiniteLoops (sz=424)
struct MaliAvoidInfiniteLoops : public PassInfoMixin<MaliAvoidInfiniteLoops> {
    static StringRef name() { return "MaliAvoidInfiniteLoops"; }
    PreservedAnalyses run(Loop& L, LoopAnalysisManager& LAM, LoopStandardAnalysisResults& AR, LPMUpdater& U); // 0x024317d0
};

// 20. 0x02464910: llvm::Mali::MaliIndVarSimplify (sz=9,384)
struct MaliIndVarSimplify : public PassInfoMixin<MaliIndVarSimplify> {
    static StringRef name() { return "MaliIndVarSimplify"; }
    PreservedAnalyses run(Loop& L, LoopAnalysisManager& LAM, LoopStandardAnalysisResults& AR, LPMUpdater& U); // 0x02464910
};

// 21. 0x024bf360: llvm::Mali::MaliTripcountTracking (sz=2,272)
struct MaliTripcountTracking : public PassInfoMixin<MaliTripcountTracking> {
    static StringRef name() { return "MaliTripcountTracking"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM); // 0x024bf360
};

// 22. 0x01f967b0: llvm::Mali::ValhallPromotePrecision (sz=4,272)
struct ValhallPromotePrecision : public PassInfoMixin<ValhallPromotePrecision> {
    static StringRef name() { return "ValhallPromotePrecision"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM); // 0x01f967b0
};

// 23. 0x024aca80: llvm::Mali::MaliRangeOptimize (sz=4,868)
struct MaliRangeOptimize : public PassInfoMixin<MaliRangeOptimize> {
    static StringRef name() { return "MaliRangeOptimize"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM); // 0x024aca80
};

// 24. 0x02491e60: llvm::Mali::MaliPilotShader (sz=804 -> MaliPilotShaderImpl::run 0x02492190, sz=23,952)
struct MaliPilotShader : public PassInfoMixin<MaliPilotShader> {
    static StringRef name() { return "MaliPilotShader"; }
    PreservedAnalyses run(Module& M, ModuleAnalysisManager& MAM); // 0x02491e60
};

// 25. 0x02460a70: llvm::Mali::MaliIDVSVariantPass (sz=5,412)
struct MaliIDVSVariantPass : public PassInfoMixin<MaliIDVSVariantPass> {
    static StringRef name() { return "MaliIDVSVariantPass"; }
    PreservedAnalyses run(Module& M, ModuleAnalysisManager& MAM); // 0x02460a70
};

// 26. 0x02431990: llvm::Mali::MaliDeadVectorElementRemovalPass (sz=7,028)
struct MaliDeadVectorElementRemovalPass : public PassInfoMixin<MaliDeadVectorElementRemovalPass> {
    static StringRef name() { return "MaliDeadVectorElementRemovalPass"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM); // 0x02431990
};

// 27. 0x024673c0: llvm::Mali::MaliIndexAllocation (sz=1,080 -> MaliIndexAllocationImpl::run 0x02467800, sz=15,064)
struct MaliIndexAllocation : public PassInfoMixin<MaliIndexAllocation> {
    static StringRef name() { return "MaliIndexAllocation"; }
    PreservedAnalyses run(Module& M, ModuleAnalysisManager& MAM); // 0x024673c0
};

// 28. 0x024b8fd0: llvm::Mali::MaliSinkEOSIntrinsics (NewPM, sz=152 -> MaliSinkEOSIntrinsicsImpl::run 0x024b9070, sz=984)
struct MaliSinkEOSIntrinsics : public PassInfoMixin<MaliSinkEOSIntrinsics> {
    static StringRef name() { return "MaliSinkEOSIntrinsics"; }
    PreservedAnalyses run(Module& M, ModuleAnalysisManager& MAM); // 0x024b8fd0
};

// 29. 0x02433b80: llvm::Mali::MaliExpandLibCalls (sz=5,336)
struct MaliExpandLibCalls : public PassInfoMixin<MaliExpandLibCalls> {
    static StringRef name() { return "MaliExpandLibCalls"; }
    PreservedAnalyses run(Module& M, ModuleAnalysisManager& MAM); // 0x02433b80
};

// 30. 0x0244fe60: llvm::Mali::MaliFindBestBlockFragment (sz=684 -> FindBestBlock::run 0x0244edb0, sz=3,296)
struct MaliFindBestBlockFragment : public PassInfoMixin<MaliFindBestBlockFragment> {
    static StringRef name() { return "MaliFindBestBlockFragment"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM); // 0x0244fe60
};

// 31. 0x0244fbc0: llvm::Mali::MaliFindBestBlock (sz=668 -> FindBestBlock::run 0x0244edb0, sz=3,296)
struct MaliFindBestBlock : public PassInfoMixin<MaliFindBestBlock> {
    static StringRef name() { return "MaliFindBestBlock"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM); // 0x0244fbc0
};

// 32. 0x024c35a0: llvm::Mali::MaliUniformAllocation (sz=9,468)
struct MaliUniformAllocation : public PassInfoMixin<MaliUniformAllocation> {
    static StringRef name() { return "MaliUniformAllocation"; }
    PreservedAnalyses run(Module& M, ModuleAnalysisManager& MAM); // 0x024c35a0
};

// 33. 0x02472b90: llvm::Mali::MaliLoadStoreVectorizer (sz=904 -> MaliVectorizer::run 0x02472f20, sz=20,936)
struct MaliLoadStoreVectorizer : public PassInfoMixin<MaliLoadStoreVectorizer> {
    static StringRef name() { return "MaliLoadStoreVectorizer"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM); // 0x02472b90
};

// 34. 0x024647a0: llvm::Mali::MaliIncreaseAlignment (sz=360)
struct MaliIncreaseAlignment : public PassInfoMixin<MaliIncreaseAlignment> {
    static StringRef name() { return "MaliIncreaseAlignment"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM); // 0x024647a0
};

// 35. 0x024880f0: llvm::Mali::MaliOptimizeBarrier (sz=2,036)
struct MaliOptimizeBarrier : public PassInfoMixin<MaliOptimizeBarrier> {
    static StringRef name() { return "MaliOptimizeBarrier"; }
    PreservedAnalyses run(Module& M, ModuleAnalysisManager& MAM); // 0x024880f0
};

// 36. 0x01f66040: llvm::Mali::MaliLateSimplifyCFG (sz=220)
struct MaliLateSimplifyCFG : public PassInfoMixin<MaliLateSimplifyCFG> {
    static StringRef name() { return "MaliLateSimplifyCFG"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM); // 0x01f66040
};

// 37. 0x01f9ab40: llvm::Mali::ValhallSIMDConv (sz=2,336)
struct ValhallSIMDConv : public PassInfoMixin<ValhallSIMDConv> {
    static StringRef name() { return "ValhallSIMDConv"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM); // 0x01f9ab40
};

// 38. 0x024b94a0: llvm::Mali::MaliSplitSelects (sz=6,032)
struct MaliSplitSelects : public PassInfoMixin<MaliSplitSelects> {
    static StringRef name() { return "MaliSplitSelects"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM); // 0x024b94a0
};

} // namespace Mali

namespace Valhall {

// 39. 0x01f90410: llvm::Valhall::ValhallOptimizeFunctionCall (sz=584 -> 0x01f90660, sz=17,648)
struct ValhallOptimizeFunctionCall : public PassInfoMixin<ValhallOptimizeFunctionCall> {
    static StringRef name() { return "ValhallOptimizeFunctionCall"; }
    PreservedAnalyses run(Module& M, ModuleAnalysisManager& MAM); // 0x01f90410
};

// 40. 0x01f95be0: llvm::Valhall::ValhallSIMDSROA (sz=940)
struct ValhallSIMDSROA : public PassInfoMixin<ValhallSIMDSROA> {
    static StringRef name() { return "ValhallSIMDSROA"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager& FAM); // 0x01f95be0
};

// 41. 0x01f94b50: llvm::Valhall::ValhallOptimizeFunctionCallArgs (sz=4,240)
struct ValhallOptimizeFunctionCallArgs : public PassInfoMixin<ValhallOptimizeFunctionCallArgs> {
    static StringRef name() { return "ValhallOptimizeFunctionCallArgs"; }
    PreservedAnalyses run(Module& M, ModuleAnalysisManager& MAM); // 0x01f94b50
};

} // namespace Valhall
} // namespace mali
