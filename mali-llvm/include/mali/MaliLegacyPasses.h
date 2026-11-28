#pragma once
#include "llvm_compat/LLVMCompat.h"
#include "mali/StaticPassManager.h"
#include "mali/MaliMetadata.h"
// ----------------------------------------------------------------------------
// FILE: include/mali/MaliLegacyPasses.h
// ----------------------------------------------------------------------------

namespace llvm {
namespace Mali {

// ============================================================================
// 16 Custom llvm::Mali Legacy Module, Function, and MachineFunction Passes
// ============================================================================

// 1. 0x01f59110: DummyModulePass (runOnModule at 0x01f5aa30, sz=23,048)
class DummyModulePass : public ModulePass {
public:
    static char ID;
    std::vector<std::string> LastExecutedNewPMPasses;
    DummyModulePass() : ModulePass(ID) {}
    StringRef getPassName() const override { return "DummyModulePass (Mali NewPM Bridge)"; }
    bool runOnModule(Module& M) override; // Defined in DummyModulePassNewPM.cpp
};
Pass* createDummyModulePass(); // 0x01f59110

// 2. 0x024d0730: MaliVectElemConstPropLegacy (runOnFunction at 0x024d1180, sz=104 -> tryFold 0x024d0790, sz=1,600)
class MaliVectElemConstPropLegacy : public FunctionPass {
public:
    static char ID;
    MaliVectElemConstPropLegacy() : FunctionPass(ID) {}
    StringRef getPassName() const override { return "MaliVectElemConstProp"; }
    bool runOnFunction(Function& F) override;
};
Pass* createMaliVectElemConstPropLegacy(); // 0x024d0730

// 3. 0x024b9450: MaliSinkEOSIntrinsicsLegacy (runOnModule at 0x024b9490 -> 0x024b9070, sz=984)
class MaliSinkEOSIntrinsicsLegacy : public ModulePass {
public:
    static char ID;
    MaliSinkEOSIntrinsicsLegacy() : ModulePass(ID) {}
    StringRef getPassName() const override { return "mali-sink-eos-intrinsics"; }
    bool runOnModule(Module& M) override;
};
Pass* createMaliSinkEOSIntrinsicsLegacyPass(); // 0x024b9450

// 4. 0x024511e0: MaliFunctionOrderLegacy (runOnModule at 0x02451220 -> 0x02450f70, sz=624)
class MaliFunctionOrderLegacy : public ModulePass {
public:
    static char ID;
    MaliFunctionOrderLegacy() : ModulePass(ID) {}
    StringRef getPassName() const override { return "MaliFunctionOrder"; }
    bool runOnModule(Module& M) override;
};
Pass* createMaliFunctionOrderLegacy(); // 0x024511e0

// 5. 0x0240ba70: MaliCodeGenPrepareLegacy (runOnModule at 0x0240cc40, sz=872 -> prepareFunction 0x02404410, sz=26,856)
class MaliCodeGenPrepareLegacy : public ModulePass {
public:
    static char ID;
    MaliCodeGenPrepareLegacy() : ModulePass(ID) {}
    StringRef getPassName() const override { return "MaliCodeGenPrepare"; }
    bool runOnModule(Module& M) override;
    static bool removeUselessSubgroupShufflesAndRotates(Module& M); // 0x024041f0
    static bool prepareFunction(const MaliModuleMD& MD, Function& F); // 0x02404410
    static bool ensureSingleBackedge(Function& F); // 0x0240ad00
};
Pass* createMaliCodeGenPrepareLegacyPass(); // 0x0240ba70

// 6. 0x0244a6f0: MaliFeaturePresenceLegacy (runOnModule at 0x0244b300 -> 0x02447dd0, sz=10,520)
class MaliFeaturePresenceLegacy : public ModulePass {
public:
    static char ID;
    MaliFeaturePresenceLegacy() : ModulePass(ID) {}
    StringRef getPassName() const override { return "MaliFeaturePresence"; }
    bool runOnModule(Module& M) override;
};
Pass* createMaliFeaturePresenceLegacy(); // 0x0244a6f0

// 7. 0x02451ce0: MaliGlobalVarAllocLegacy (runOnModule at 0x02452fe0 -> 0x02451420, sz=2,228)
class MaliGlobalVarAllocLegacy : public ModulePass {
public:
    static char ID;
    MaliGlobalVarAllocLegacy() : ModulePass(ID) {}
    StringRef getPassName() const override { return "MaliGlobalVarAlloc"; }
    bool runOnModule(Module& M) override;
};
Pass* createMaliGlobalVarAllocLegacy(); // 0x02451ce0

// 8. 0x024bf320: MaliTextureSkipLegacy (Fragment only, runOnFunction at 0x024bf310 -> 0x024befd0, sz=672)
class MaliTextureSkipLegacy : public FunctionPass {
public:
    static char ID;
    MaliTextureSkipLegacy() : FunctionPass(ID) {}
    StringRef getPassName() const override { return "MaliTextureSkip"; }
    bool runOnFunction(Function& F) override;
};
Pass* createMaliTextureSkipLegacyPass(); // 0x024bf320

// 9. 0x024901b0: MaliOptimizeSubgroupLegacy (Compute/OpenCL only, runOnFunction at 0x024903e0 -> 0x0248ec30, sz=5,500)
class MaliOptimizeSubgroupLegacy : public FunctionPass {
public:
    static char ID;
    MaliOptimizeSubgroupLegacy() : FunctionPass(ID) {}
    StringRef getPassName() const override { return "MaliOptimizeSubgroup"; }
    bool runOnFunction(Function& F) override;
};
Pass* createMaliOptimizeSubgroupLegacyPass(); // 0x024901b0

// 10. 0x0245e890: MaliHWIssuesWarpVariantLegacy (runOnFunction at 0x024609b0 -> 0x0245db30, sz=3,412)
class MaliHWIssuesWarpVariantLegacy : public FunctionPass {
public:
    static char ID;
    MaliHWIssuesWarpVariantLegacy() : FunctionPass(ID) {}
    StringRef getPassName() const override { return "MaliHWIssuesWarpVariant"; }
    bool runOnFunction(Function& F) override;
};
Pass* createMaliHWIssuesWarpVariantLegacyPass(); // 0x0245e890

// 11. 0x02454300: MaliHWIssuesOptimizeMakeInvariantLegacy (Gen 2/3/4 only, runOnFunction at 0x0245bbe0 -> 0x024530c0, sz=4,668)
class MaliHWIssuesOptimizeMakeInvariantLegacy : public FunctionPass {
public:
    static char ID;
    MaliHWIssuesOptimizeMakeInvariantLegacy() : FunctionPass(ID) {}
    StringRef getPassName() const override { return "MaliHWIssuesOptimizeMakeInvariant"; }
    bool runOnFunction(Function& F) override;
};
Pass* createMaliHWIssuesOptimizeMakeInvariantLegacyPass(); // 0x02454300

// 12. 0x0245d7d0: MaliHWIssuesSelectMakeInvariantLegacy (runOnFunction at 0x0245d9d0 -> 0x0245be90, sz=6,464)
class MaliHWIssuesSelectMakeInvariantLegacy : public FunctionPass {
public:
    static char ID;
    MaliHWIssuesSelectMakeInvariantLegacy() : FunctionPass(ID) {}
    StringRef getPassName() const override { return "MaliHWIssuesSelectMakeInvariant"; }
    bool runOnFunction(Function& F) override;
};
Pass* createMaliHWIssuesSelectMakeInvariantLegacyPass(); // 0x0245d7d0

// 13. 0x024d1a10: MaliVectorTransformLegacy (runOnFunction at 0x024d24f0 -> 0x024d1290, sz=1,908)
class MaliVectorTransformLegacy : public FunctionPass {
public:
    static char ID;
    MaliVectorTransformLegacy() : FunctionPass(ID) {}
    StringRef getPassName() const override { return "MaliVectorTransform"; }
    bool runOnFunction(Function& F) override;
};
Pass* createMaliVectorTransformLegacy(); // 0x024d1a10

// 14. 0x023fe480: MaliRemoveKillFlag (runOnMachineFunction at 0x023fe520, sz=124)
class MaliRemoveKillFlag : public MachineFunctionPass {
public:
    static char ID;
    MaliRemoveKillFlag() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "MaliRemoveKillFlag"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};
Pass* createMaliRemoveKillFlagPass(); // 0x023fe480

// 15. 0x02424f80: MaliPreRegAlloc (runOnMachineFunction at 0x02425020, sz=28)
class MaliPreRegAlloc : public MachineFunctionPass {
public:
    static char ID;
    MaliPreRegAlloc() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "MaliPreRegAlloc"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};
Pass* createMaliPreRegAlloc(); // 0x02424f80

// 16. 0x027f4580: MaliFIElimination ("mali-fi-elimination", runOnMachineFunction at 0x027f4c30, sz=528)
class MaliFIElimination : public MachineFunctionPass {
public:
    static char ID;
    MaliFIElimination() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "mali-fi-elimination"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};
Pass* createMaliFIElimination(); // 0x027f4580

} // namespace Mali

// 17. 0x027e46d0: llvm::MaliVRegLiveOverLoops (runOnMachineFunction at 0x027e3c80, sz=2,364)
class MaliVRegLiveOverLoops : public MachineFunctionPass {
public:
    static char ID;
    MaliVRegLiveOverLoops() : MachineFunctionPass(ID) {}
    StringRef getPassName() const override { return "MaliVRegLiveOverLoops"; }
    bool runOnMachineFunction(MachineFunction& MF) override;
};
Pass* createMaliVRegLiveOverLoops(); // 0x027e46d0
} // namespace llvm
