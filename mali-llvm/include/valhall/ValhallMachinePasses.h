#pragma once
#include "llvm_compat/LLVMCompat.h"
#include "valhall/ValhallTargetMachine.h"
#include "mali/StaticPassManager.h"
// ----------------------------------------------------------------------------
// FILE: include/valhall/ValhallMachinePasses.h
// ----------------------------------------------------------------------------

namespace llvm {
namespace Valhall {

// ============================================================================
// 37 Custom llvm::Valhall Pre-ISel, ISelDAG, MachineSSA, Convergence, RA, and
// Clause Finalization Passes (Extracted from 0x01e48340 .. 0x01fcfbf0)
// ============================================================================

// 1. 0x01fb5ff0: ValhallTexLoweringLegacy (runOnFunction at 0x01fb6030 -> 0x01fb5210, sz=3,552)
class ValhallTexLoweringLegacy : public FunctionPass {
public:
    static char ID;
    ValhallTexLoweringLegacy() : FunctionPass(ID) {}
    StringRef getPassName() const override { return "ValhallTexLowering"; }
    bool runOnFunction(Function& F) override;
};
Pass* createValhallTexLoweringLegacy(); // 0x01fb5ff0

// 2. 0x01f39f50: ValhallPreISelLegacy (runOnFunction at 0x01f3a030 -> 0x01f386b0, sz=6,300)
class ValhallPreISelLegacy : public FunctionPass {
public:
    static char ID;
    ValhallPreISelLegacy() : FunctionPass(ID) {}
    StringRef getPassName() const override { return "ValhallPreISel"; }
    bool runOnFunction(Function& F) override;
};
Pass* createValhallPreISelLegacy(); // 0x01f39f50

// 3. 0x01f72fe0: ValhallDAGToDAGISel (Select at 0x01f73320, sz=63,212; LowerOperation at 0x01fd0a60, sz=45,800)
class ValhallDAGToDAGISel : public MachineFunctionPass {
public:
    static char ID;
    ValhallDAGToDAGISel() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "Valhall DAG->DAG Pattern Instruction Selection"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};
Pass* createValhallISelDAG(); // 0x01f72fe0

// 4. 0x01f286e0: ValhallPilotOffset (runOnMachineFunction at 0x01f28790, sz=8,264)
class ValhallPilotOffset : public MachineFunctionPass {
public:
    static char ID;
    ValhallPilotOffset() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "ValhallPilotOffset"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};
Pass* createValhallPilotOffset(); // 0x01f286e0

// 5. 0x01f3b970: ValhallQuadDivergentTex (runOnMachineFunction at 0x01f3ba10, sz=1,972)
class ValhallQuadDivergentTex : public MachineFunctionPass {
public:
    static char ID;
    ValhallQuadDivergentTex() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "ValhallQuadDivergentTex"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};

// 6. 0x01fb7ed0: ValhallTruncateImmediates (runOnMachineFunction at 0x01fb7f60, sz=976)
class ValhallTruncateImmediates : public MachineFunctionPass {
public:
    static char ID;
    ValhallTruncateImmediates() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "ValhallTruncateImmediates"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};

// 7. 0x01f3e3b0: ValhallShrinkSamplePos (Fragment only, runOnMachineFunction at 0x01f3e450, sz=5,352)
class ValhallShrinkSamplePos : public MachineFunctionPass {
public:
    static char ID;
    ValhallShrinkSamplePos() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "ValhallShrinkSamplePos"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};
Pass* createValhallShrinkSamplePos(); // 0x01f3e3b0

// 8. 0x01fa37d0: ValhallTexCombine (runOnMachineFunction at 0x01fa39c0, sz=14,832)
class ValhallTexCombine : public MachineFunctionPass {
public:
    static char ID;
    ValhallTexCombine() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "ValhallTexCombine"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};

// 9. 0x01f0b6e0: ValhallMachineOptimizeNode (runOnMachineFunction at 0x01f0b930 -> optimizeInstruction 0x01f0bba0, sz=38,900)
class ValhallMachineOptimizeNode : public MachineFunctionPass {
public:
    static char ID;
    ValhallMachineOptimizeNode() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "ValhallMachineOptimizeNode"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
    static bool optimizeInstruction(MachineInstr& MI); // 0x01f0bba0
};

// 10. 0x01e48340: ValhallAllocateFAU (runOnMachineFunction at 0x01e485d0, sz=3,964; allocFAU at 0x01e49610, sz=2,368)
class ValhallAllocateFAU : public MachineFunctionPass {
public:
    static char ID;
    ValhallAllocateFAU() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "ValhallAllocateFAU"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};

// 11. 0x01e5e9e0: ValhallConstCSE (runOnMachineFunction at 0x01e5ec40, sz=6,008)
class ValhallConstCSE : public MachineFunctionPass {
public:
    static char ID;
    ValhallConstCSE() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "ValhallConstCSE"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};

// 12. 0x01f1d590: ValhallOptimizeRegSequence (runOnMachineFunction at 0x01f1d630, sz=2,756)
class ValhallOptimizeRegSequence : public MachineFunctionPass {
public:
    static char ID;
    ValhallOptimizeRegSequence() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "ValhallOptimizeRegSequence"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};

// 13. 0x01ea3570: ValhallGlobalOutputModifiers (runOnMachineFunction at 0x01ea36a0, sz=11,928)
class ValhallGlobalOutputModifiers : public MachineFunctionPass {
public:
    static char ID;
    ValhallGlobalOutputModifiers() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "ValhallGlobalOutputModifiers"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};

// 14. 0x01e952f0: ValhallGlobalInputModifiers (runOnMachineFunction at 0x01e95630 -> analyzeInputMod 0x01e95bf0, sz=12,892)
class ValhallGlobalInputModifiers : public MachineFunctionPass {
public:
    static char ID;
    ValhallGlobalInputModifiers() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "ValhallGlobalInputModifiers"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};

// 15. 0x01f20150: ValhallPeepholeOptimizer (runOnMachineFunction at 0x01f201f0, sz=27,160)
class ValhallPeepholeOptimizer : public MachineFunctionPass {
public:
    static char ID;
    ValhallPeepholeOptimizer() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "ValhallPeepholeOptimizer"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};
Pass* createValhallPeepholeOptimizer(); // 0x01f20150

// 16. 0x01fc5ee0: ValhallUpdateMode (Fragment only, runOnMachineFunction at 0x01fc6310, sz=7,268)
class ValhallUpdateMode : public MachineFunctionPass {
public:
    static char ID;
    ValhallUpdateMode() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "ValhallUpdateMode"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};

// 17. 0x01f42190: ValhallSmallConstantPropagation ("valhall-scp", runOnMachineFunction at 0x01f42230, sz=800)
class ValhallSmallConstantPropagation : public MachineFunctionPass {
public:
    static char ID;
    ValhallSmallConstantPropagation() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "valhall-scp"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};
Pass* createValhallSmallConstantPropagationPass(); // 0x01f42190

// 18. 0x01e8a2b0: ValhallGlobalConstProp ("valhall-gcp", runOnMachineFunction at 0x01e8a4b0, sz=3,692)
class ValhallGlobalConstProp : public MachineFunctionPass {
public:
    static char ID;
    ValhallGlobalConstProp() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "valhall-gcp"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};

// 19. 0x01ea9690: ValhallHoistLargeRegSequence ("ValhallHoistRegSequence", tTUx only, runOnMachineFunction at 0x01ea9820, sz=6,340)
class ValhallHoistLargeRegSequence : public MachineFunctionPass {
public:
    static char ID;
    ValhallHoistLargeRegSequence() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "ValhallHoistRegSequence"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};
Pass* createValhallHoistLargeRegSequence(); // 0x01ea9690

// 20. 0x01f3a750: ValhallProcessImplicitDefs (runOnMachineFunction at 0x01f3a7f0, sz=2,932)
class ValhallProcessImplicitDefs : public MachineFunctionPass {
public:
    static char ID;
    ValhallProcessImplicitDefs() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "ValhallProcessImplicitDefs"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};

// 21. 0x01e63580: ValhallExpandBlend (Fragment & Blend only, runOnMachineFunction at 0x01e63780, sz=2,612)
class ValhallExpandBlend : public MachineFunctionPass {
public:
    static char ID;
    ValhallExpandBlend() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "ValhallExpandBlend"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};

// 22. 0x01f40cc0: ValhallShrinkRayTri (tTUx only, runOnMachineFunction at 0x01f40d60, sz=3,624)
class ValhallShrinkRayTri : public MachineFunctionPass {
public:
    static char ID;
    ValhallShrinkRayTri() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "ValhallShrinkRayTri"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};
Pass* createValhallShrinkRayTriPass(); // 0x01f40cc0

// 23. 0x01f4daa0: ValhallSplitEnterSIMD (tTUx only, runOnMachineFunction at 0x01f4db40, sz=1,040)
class ValhallSplitEnterSIMD : public MachineFunctionPass {
public:
    static char ID;
    ValhallSplitEnterSIMD() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "ValhallSplitEnterSIMD"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};
Pass* createValhallSplitEnterSIMDPass(); // 0x01f4daa0

// 24. 0x01e61210: ValhallConvergence (runOnMachineFunction at 0x01e61490, sz=4,024)
class ValhallConvergence : public MachineFunctionPass {
public:
    static char ID;
    ValhallConvergence() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "ValhallConvergence"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};
Pass* createValhallConvergencePass(); // 0x01e61210

// 25. 0x01e50860: ValhallBreakLiveRange (runOnMachineFunction at 0x01e50980, sz=3,896)
class ValhallBreakLiveRange : public MachineFunctionPass {
public:
    static char ID;
    ValhallBreakLiveRange() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "ValhallBreakLiveRange"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};

// 26. 0x01e62a50: ValhallCreateImmSequence (runOnMachineFunction at 0x01e62af0, sz=1,160)
class ValhallCreateImmSequence : public MachineFunctionPass {
public:
    static char ID;
    ValhallCreateImmSequence() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "ValhallCreateImmSequence"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};

// 27. 0x01fc1760: ValhallUnspiller (runOnMachineFunction at 0x01fc1800, sz=13,356)
class ValhallUnspiller : public MachineFunctionPass {
public:
    static char ID;
    ValhallUnspiller() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "ValhallUnspiller"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};
Pass* createValhallUnspiller(); // 0x01fc1760

// 28. 0x01f3c7d0: ValhallSIMDStateSaveRestore (tTUx only, runOnMachineFunction at 0x01f3c870, sz=5,432)
class ValhallSIMDStateSaveRestore : public MachineFunctionPass {
public:
    static char ID;
    ValhallSIMDStateSaveRestore() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "ValhallSIMDStateSaveRestore"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};

// 29. 0x01f313b0: ValhallPostRALICM (runOnMachineFunction at 0x01f31800, sz=13,416)
class ValhallPostRALICM : public MachineFunctionPass {
public:
    static char ID;
    ValhallPostRALICM() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "ValhallPostRALICM"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};
Pass* createValhallPostRALICM(); // 0x01f313b0

// 30. 0x01f44840: ValhallSpillVectorizer ("valhall-spill-vectorizer", runOnMachineFunction at 0x01f448c0, sz=15,908)
class ValhallSpillVectorizer : public MachineFunctionPass {
public:
    static char ID;
    ValhallSpillVectorizer() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "valhall-spill-vectorizer"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};
Pass* createValhallSpillVectorizer(); // 0x01f44840

// 31. 0x01f08ed0: ValhallLateUpdateMode (Fragment only, runOnMachineFunction at 0x01f092e0, sz=2,240)
class ValhallLateUpdateMode : public MachineFunctionPass {
public:
    static char ID;
    ValhallLateUpdateMode() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "ValhallLateUpdateMode"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};
Pass* createValhallLateUpdateMode(); // 0x01f08ed0

// 32. 0x01f00930: ValhallInstructionPatcher ("ValhallInstrPatcher", runOnMachineFunction at 0x01f009e0, sz=15,620)
class ValhallInstructionPatcher : public MachineFunctionPass {
public:
    static char ID;
    ValhallInstructionPatcher() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "ValhallInstrPatcher"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};

// 33. 0x01f353e0: ValhallPostRAOptimizeNode (runOnMachineFunction at 0x01f35480, sz=4,560)
class ValhallPostRAOptimizeNode : public MachineFunctionPass {
public:
    static char ID;
    ValhallPostRAOptimizeNode() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "ValhallPostRAOptimizeNode"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};
Pass* createValhallPostRAOptimizeNode(); // 0x01f353e0

// 34. 0x01f3ff40: ValhallSingleBackEdge (runOnMachineFunction at 0x01f3fff0 -> 0x01f400e0, sz=1,496)
class ValhallSingleBackEdge : public MachineFunctionPass {
public:
    static char ID;
    ValhallSingleBackEdge() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "ValhallSingleBackEdge"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};
Pass* createValhallSingleBackEdge(); // 0x01f3ff40

// 35. 0x01f0a1a0: ValhallLegalizeEmptyBlocks ("valhall-legalize-empty-blocks", runOnMachineFunction at 0x01f0a240, sz=568)
class ValhallLegalizeEmptyBlocks : public MachineFunctionPass {
public:
    static char ID;
    ValhallLegalizeEmptyBlocks() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "valhall-legalize-empty-blocks"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};
Pass* createValhallLegalizeEmptyBlocks(); // 0x01f0a1a0

// 36. 0x01f37250: ValhallPreAntiDepSched (runOnMachineFunction at 0x01f372f0, sz=2,436)
class ValhallPreAntiDepSched : public MachineFunctionPass {
public:
    static char ID;
    ValhallPreAntiDepSched() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "ValhallPreAntiDepSched"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};
Pass* createValhallPreAntiDepSched(); // 0x01f37250

// 37. 0x01e86df0: ValhallFixupBlendComponents (Fragment only, runOnMachineFunction at 0x01e86e70, sz=10,064)
class ValhallFixupBlendComponents : public MachineFunctionPass {
public:
    static char ID;
    ValhallFixupBlendComponents() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "ValhallFixupBlendComponents"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};

// 38. 0x01e66780: ValhallExpandViewportTransform (Vert/Tesc/Geom/Tese/GLES1 only, runOnMachineFunction at 0x01e66970 -> expandVertexEpilogue 0x01e66a70, sz=11,000)
class ValhallExpandViewportTransform : public MachineFunctionPass {
public:
    static char ID;
    ValhallExpandViewportTransform() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "ValhallExpandViewportTransform"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};

// 39. 0x01fcfbf0: ValhallFixedWaits (runOnMachineFunction at 0x01fcd8e0, sz=8,964)
class ValhallFixedWaits : public MachineFunctionPass {
public:
    static char ID;
    ValhallFixedWaits() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "ValhallFixedWaits"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};
Pass* createValhallFixedWaits(); // 0x01fcfbf0

// 40. 0x01e59030: ValhallClauseDepAnalysis (runOnMachineFunction at 0x01e52ff0, sz=24,632)
class ValhallClauseDepAnalysis : public MachineFunctionPass {
public:
    static char ID;
    uint32_t ComputedHazardCount = 0;
    ValhallClauseDepAnalysis() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "ValhallClauseDepAnalysis"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};

// 41. 0x01e6b770: ValhallFinalize (runOnMachineFunction at 0x01e6bc10, sz=31,000 -> doGreedySlotAllocation 0x01e74ae0, sz=15,824)
class ValhallFinalize : public MachineFunctionPass {
public:
    static char ID;
    ValhallFinalize() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "ValhallFinalize"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};

// 42. 0x01f4e550: ValhallStaticInstrCount (runOnMachineFunction at 0x01f4f820 -> compute 0x01f505f0, sz=26,852)
class ValhallStaticInstrCount : public MachineFunctionPass {
public:
    static char ID;
    ValhallStaticInstrCount() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "ValhallStaticInstrCount"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};

// 43. 0x01e4d650: ValhallAsmPrinter (emitInstruction at 0x01e4d7a0, sz=2,060; emitFunctionBodyEnd at 0x01e4dfc0, sz=484)
class ValhallAsmPrinter : public MachineFunctionPass {
public:
    static char ID;
    ValhallAsmPrinter() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "Valhall Assembly Printer"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};

} // namespace Valhall

// Global llvm:: factory functions matching libGLES_mali.so symbol table
Pass* createValhallQuadDivergentTex();               // 0x01f3b970
Pass* createValhallTruncateImmediates();             // 0x01fb7ed0
Pass* createValhallTexCombine();                     // 0x01fa37d0
Pass* createValhallMachineOptimizeNode();            // 0x01f0b6e0
Pass* createValhallAllocateFAU();                    // 0x01e48340
Pass* createValhallConstCSE();                       // 0x01e5e9e0
Pass* createValhallOptimizeRegSequence();            // 0x01f1d590
Pass* createValhallGlobalOutputModifiers();          // 0x01ea3570
Pass* createValhallGlobalInputModifiers();           // 0x01e952f0
Pass* createValhallUpdateMode();                     // 0x01fc5ee0
Pass* createValhallGlobalConstProp();                // 0x01e8a2b0
Pass* createValhallProcessImplicitDefs();            // 0x01f3a750
Pass* createValhallExpandBlend();                    // 0x01e63580
Pass* createValhallBreakLiveRange();                 // 0x01e50860
Pass* createValhallCreateImmSequence();              // 0x01e62a50
Pass* createValhallSIMDStateSaveRestore();           // 0x01f3c7d0
Pass* createValhallInstructionPatcher();             // 0x01f00930
Pass* createValhallFixupBlendComponents();           // 0x01e86df0
Pass* createValhallExpandViewportTransformPostRA();  // 0x01e66780
Pass* createValhallClauseDepAnalysis();              // 0x01e59030
Pass* createValhallFinalize();                       // 0x01e6b770
Pass* createValhallStaticInstrCount();               // 0x01f4e550

// Factory createPassByArgument helper for all 131 StaticPassManager passes
std::unique_ptr<Pass> createStaticPipelinePassByArg(const std::string& Arg);
} // namespace llvm
