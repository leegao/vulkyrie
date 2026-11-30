#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "mali/MaliIntrinsics.h"
#include "mali/MaliLegacyPasses.h"
#include "mali/MaliMetadata.h"
#include "mali/MaliNewPMPasses.h"
#include "mali/MaliPassFramework.h"
#include "mali/StaticPassManager.h"
#include "subpass_mali_scalarizer/MaliScalarizerSubpass.h"

namespace mali {

namespace Mali {

// ============================================================================
// 0x01f5aa30 (r55p0: 0x004ec390): DummyModulePass::runOnModule(llvm::Module&)
// Constructs and executes the complete NewPM IR pipeline!
// ============================================================================
char DummyModulePass::ID = 0;

bool DummyModulePass::runOnModule(Module& M) {
    LoopAnalysisManager LAM;
    FunctionAnalysisManager FAM;
    ModuleAnalysisManager MAM;
    MAM.registerPass("MaliTexCombineAnalysis");

    MaliTexCombineAnalysis TexCombAnalysis;
    TexCombAnalysis.run(M, MAM);

    ModulePassManager MPM;

    // Step 1-3: Early Module Passes
    MPM.addPass(MaliExpandLibCallsEarlyPass());
    MPM.addPass(MaliMemDeps());
    MPM.addPass(Valhall::ValhallOptimizeFunctionCall());

    // Step 4-5: NewPM_FPM_0
    {
        FunctionPassManager FPM0;
        FPM0.addPass(Valhall::ValhallSIMDSROA());
        MPM.addPass(createModuleToFunctionPassAdaptor(std::move(FPM0)));
    }

    // Step 6-7: Interprocedural Constant Propagation & DeadArgElim
    MPM.addPass(IPCP());
    MPM.addPass(DeadArgumentEliminationPass());

    // Step 8-21: NewPM_FPM_1 — Main Scalarization, PRE, GVN, Invariant/FastMath, TexGather
    {
        FunctionPassManager FPM1;
        FPM1.addPass(SimplifyCFGPass());
        FPM1.addPass(MaliPerFragmentLate());
        FPM1.addPass(MaliScalarizer());
        FPM1.addPass(DCEPass());
        FPM1.addPass(MaliPRE());
        FPM1.addPass(GVNPass());
        FPM1.addPass(MaliInvariantContractPass());
        FPM1.addPass(MaliRemoveFastMathFlags());
        FPM1.addPass(MaliTexGatherOptimize());
        FPM1.addPass(MaliOptimizeNode());
        FPM1.addPass(MaliIC());
        FPM1.addPass(SimplifyCFGPass());
        FPM1.addPass(SeparateConstOffsetFromGEPPass());
        FPM1.addPass(MaliStoreLoadForwarding());
        MPM.addPass(createModuleToFunctionPassAdaptor(std::move(FPM1)));
    }

    // Step 22: MaliAlphaInfo
    MPM.addPass(MaliAlphaInfo());

    // Step 23-45: NewPM_FPM_2 — SLP, Loop Optimizations, Unrolling, Precision Promotion, Range Opt
    {
        FunctionPassManager FPM2;
        FPM2.addPass(MaliOptimizeDiscard());
        FPM2.addPass(SLPVectorizerPass());
        FPM2.addPass(GVNPass());
        FPM2.addPass(LoopSimplifyPass());
        FPM2.addPass(LCSSAPass());
        FPM2.addPass(MaliLoopSchedule());
        FPM2.addPass(MaliPRE());

        {
            LoopPassManager LPM0;
            LPM0.addPass(LoopRotatePass());
            LPM0.addPass(SimpleLoopUnswitchPass());
            LPM0.addPass(IndVarSimplifyPass());
            LPM0.addPass(LoopDeletionPass());
            LPM0.addPass(LICMPass());
            FPM2.addPass(createFunctionToLoopPassAdaptor(std::move(LPM0), /*UseMemorySSA=*/true));
        }

        {
            LoopPassManager LPM1a;
            LPM1a.addPass(Mali4xI8VectorizationWorkaround());
            FPM2.addPass(LoopSimplifyPass());
            FPM2.addPass(LCSSAPass());
            FPM2.addPass(createFunctionToLoopPassAdaptor(std::move(LPM1a)));
        }

        FPM2.addPass(LoopVectorizePass());

        {
            LoopPassManager LPM1b;
            LPM1b.addPass(LoopRotatePass());
            LPM1b.addPass(LoopDeletionPass());
            FPM2.addPass(createFunctionToLoopPassAdaptor(std::move(LPM1b)));
        }

        FPM2.addPass(LoopUnrollPass());
        FPM2.addPass(EarlyCSEPass());

        {
            LoopPassManager LPM2;
            LPM2.addPass(SimpleLoopUnswitchPass());
            LPM2.addPass(MaliAvoidInfiniteLoops());
            LPM2.addPass(LoopFlattenPass());
            LPM2.addPass(MaliIndVarSimplify());
            FPM2.addPass(createFunctionToLoopPassAdaptor(std::move(LPM2)));
        }

        FPM2.addPass(DFAJumpThreadingPass());
        FPM2.addPass(MaliTripcountTracking());
        FPM2.addPass(SimplifyCFGPass());
        FPM2.addPass(ExpandReductionsPass());
        FPM2.addPass(MaliOptimizeNode());
        FPM2.addPass(MaliIC());
        FPM2.addPass(ValhallPromotePrecision());
        FPM2.addPass(MaliIC());
        FPM2.addPass(EarlyCSEPass());
        FPM2.addPass(DSEPass());
        FPM2.addPass(MaliRangeOptimize());
        MPM.addPass(createModuleToFunctionPassAdaptor(std::move(FPM2)));
    }

    // Step 46-48: Pilot Shader, CallArg Remat, IDVS Variant Splitting
    MPM.addPass(MaliPilotShader());
    MPM.addPass(Valhall::ValhallOptimizeFunctionCallArgs());
    MPM.addPass(MaliIDVSVariantPass());

    // Step 49: NewPM_FPM_3 — Dead Vector Element Removal & Cleanup
    {
        FunctionPassManager FPM3;
        FPM3.addPass(MaliDeadVectorElementRemovalPass());
        FPM3.addPass(SROAPass());
        FPM3.addPass(SimplifyCFGPass());
        FPM3.addPass(MaliPerFragmentLate());
        FPM3.addPass(ADCEPass());
        MPM.addPass(createModuleToFunctionPassAdaptor(std::move(FPM3)));
    }

    // Step 50-52: Index Allocation, Sink EOS, Expand LibCalls
    MPM.addPass(MaliIndexAllocation());
    MPM.addPass(MaliSinkEOSIntrinsics());
    MPM.addPass(MaliExpandLibCalls());

    // Step 53: NewPM_FPM_3b — FindBestBlock Hoisting/Sinking & DSE
    {
        FunctionPassManager FPM3b;
        FPM3b.addPass(SimplifyCFGPass());
        FPM3b.addPass(MaliFindBestBlockFragment());
        FPM3b.addPass(MaliFindBestBlock());
        FPM3b.addPass(DSEPass());
        MPM.addPass(createModuleToFunctionPassAdaptor(std::move(FPM3b)));
    }

    // Step 54: Uniform & FAU Allocation
    MPM.addPass(MaliUniformAllocation());

    // Step 55: NewPM_FPM_4 — Load/Store Vectorization, Alignment, JumpThreading
    {
        FunctionPassManager FPM4;
        FPM4.addPass(MaliLoadStoreVectorizer());
        FPM4.addPass(GVNPass());
        FPM4.addPass(LoadStoreVectorizerPass());
        FPM4.addPass(MaliIncreaseAlignment());
        FPM4.addPass(MaliIC());
        FPM4.addPass(SROAPass());
        FPM4.addPass(LowerConstantIntrinsicsPass());
        FPM4.addPass(JumpThreadingPass());
        MPM.addPass(createModuleToFunctionPassAdaptor(std::move(FPM4)));
    }

    // Step 56: Barrier Optimization
    MPM.addPass(MaliOptimizeBarrier());

    // Step 57: NewPM_FPM_4b — Late SimplifyCFG, ValhallSIMDConv, MaliSplitSelects
    {
        FunctionPassManager FPM4b;
        FPM4b.addPass(MaliOptimizeNode());
        FPM4b.addPass(MaliLateSimplifyCFG());
        FPM4b.addPass(ValhallSIMDConv());
        FPM4b.addPass(DCEPass());
        FPM4b.addPass(MaliSplitSelects());
        FPM4b.addPass(LoopSimplifyPass());
        FPM4b.addPass(LCSSAPass());
        {
            LoopPassManager LPM3;
            LPM3.addPass(LoopDeletionPass());
            FPM4b.addPass(createFunctionToLoopPassAdaptor(std::move(LPM3)));
        }
        MPM.addPass(createModuleToFunctionPassAdaptor(std::move(FPM4b)));
    }

    MPM.run(M, MAM);
    LastExecutedNewPMPasses = MPM.getExecutionTrace();

    if (M.EmitBisect && !M.Functions.empty()) {
        const Function* F = M.Functions.front().get();
        size_t totalInsts = 0;
        std::map<std::string, size_t> hist;
        for (const auto& BB : F->Blocks) {
            totalInsts += BB->InstList.size();
            for (const auto& I : BB->InstList) {
                std::string k = (I->OpcodeName == "call" && !I->IntrinsicName.empty())
                                    ? ("call:" + I->IntrinsicName)
                                    : I->OpcodeName;
                hist[k]++;
            }
        }
        std::cout << "[BISECT:NEWPM_EXIT] pass=DummyModulePassExit bbs=" << F->Blocks.size()
                  << " insts=" << totalInsts << " hist={";
        bool first = true;
        for (const auto& kv : hist) {
            if (!first) std::cout << ", ";
            std::cout << kv.first << ":" << kv.second;
            first = false;
        }
        std::cout << "}\n";
    }

    if (M.DebugOpts && !M.DebugOpts->Stopped && !M.Functions.empty()) {
        const Function* F = M.Functions.front().get();
        if (M.DebugOpts->shouldEmitPass("llvm-ir", "DummyModulePassExit")) {
            std::cout << "=== [NewPM PASS: DummyModulePassExit] LLVM IR ===\n"
                      << F->printIR(M.DebugOpts->DebugAttribution);
        }
        if (M.DebugOpts->shouldStopAfter("DummyModulePassExit")) {
            M.DebugOpts->Stopped = true;
        }
    }
    for (auto& F : M.Functions) {
        if (!F->isDeclaration() && !F->IsPilotShader) {
            auto* MD = M.getOrInsertNamedMetadata("mali.ir.snapshot.after_newpm");
            MD->addOperand(std::make_unique<MDNode>(F->getName().str(), std::vector<std::string>{F->printIR()}));
        }
    }
    return true;
}

Pass* createDummyModulePass() {
    return new DummyModulePass();
}

} // namespace Mali
} // namespace mali
