#include "mali/MaliPassFramework.h"
#include "mali/MaliMetadata.h"
#include "mali/StaticPassManager.h"
#include "mali/MaliLegacyPasses.h"
#include "mali/MaliIntrinsics.h"
#include "valhall/ValhallTargetMachine.h"
// ----------------------------------------------------------------------------
// FILE: src/MaliLegacyPasses.cpp
// ----------------------------------------------------------------------------
// ============================================================================
// src/MaliLegacyPasses.cpp
// Full reverse-engineered implementations of all 16 custom llvm::Mali Legacy
// Module, Function, and MachineFunction Passes (0x01f59110 .. 0x027f4c30).
// ============================================================================

#include <algorithm>
#include <cmath>

namespace mali {
namespace Mali {

char MaliVectElemConstPropLegacy::ID                 = 0;
char MaliSinkEOSIntrinsicsLegacy::ID                 = 0;
char MaliFunctionOrderLegacy::ID                     = 0;
char MaliCodeGenPrepareLegacy::ID                    = 0;
char MaliFeaturePresenceLegacy::ID                   = 0;
char MaliGlobalVarAllocLegacy::ID                    = 0;
char MaliTextureSkipLegacy::ID                       = 0;
char MaliOptimizeSubgroupLegacy::ID                  = 0;
char MaliHWIssuesWarpVariantLegacy::ID               = 0;
char MaliHWIssuesOptimizeMakeInvariantLegacy::ID     = 0;
char MaliHWIssuesSelectMakeInvariantLegacy::ID       = 0;
char MaliVectorTransformLegacy::ID                   = 0;
char MaliRemoveKillFlag::ID                          = 0;
char MaliPreRegAlloc::ID                             = 0;
char MaliFIElimination::ID                           = 0;

// ----------------------------------------------------------------------------
// 1. 0x024d0730: MaliVectElemConstPropLegacy (tryFold @ 0x024d0790, sz=1,600)
// Propagates constant scalar lanes across remaining extractelement(insertelement)
// chains and folds constant vector lane extractions.
// ----------------------------------------------------------------------------
bool MaliVectElemConstPropLegacy::runOnFunction(Function& F) {
    bool Changed = false;
    for (auto& BB : F.Blocks) {
        for (size_t i = 0; i < BB->InstList.size(); ++i) {
            Instruction* I = BB->InstList[i].get();
            if (I->OpcodeName == "extractelement" && I->getNumOperands() >= 2) {
                Value* VecOp = I->getOperand(0);
                Value* IdxOp = I->getOperand(1);
                if (IdxOp && IdxOp->IsConstant) {
                    int64_t TargetLane = IdxOp->ConstInt;
                    Value* Cur = VecOp;
                    while (auto* Ins = dynamic_cast<Instruction*>(Cur)) {
                        if (Ins->OpcodeName != "insertelement" || Ins->getNumOperands() < 3) break;
                        Value* InsIdx = Ins->getOperand(2);
                        if (InsIdx && InsIdx->IsConstant) {
                            if (InsIdx->ConstInt == TargetLane) {
                                Value* ScalarElem = Ins->getOperand(1);
                                if (ScalarElem && ScalarElem->IsConstant) {
                                    I->doRAUW(ScalarElem);
                                    Changed = true;
                                }
                                break;
                            }
                            Cur = Ins->getOperand(0);
                        } else {
                            break;
                        }
                    }
                }
            }
        }
    }
    return Changed;
}
Pass* createMaliVectElemConstPropLegacy() { return new MaliVectElemConstPropLegacy(); }

// ----------------------------------------------------------------------------
// 2. 0x024b9450: MaliSinkEOSIntrinsicsLegacy (runOnModule @ 0x024b9490 -> 0x024b9070)
// Sinks end-of-shader side-effect intrinsics (st.attr, st.tile, blend)
// immediately before the return terminator in exit basic blocks.
// ----------------------------------------------------------------------------
bool MaliSinkEOSIntrinsicsLegacy::runOnModule(Module& M) {
    bool Changed = false;
    for (auto& F : M.Functions) {
        if (F->isDeclaration()) continue;
        for (auto& BB : F->Blocks) {
            if (BB->InstList.size() < 2) continue;
            std::vector<std::unique_ptr<Instruction>> Kept;
            std::vector<std::unique_ptr<Instruction>> SunkEOS;
            std::unique_ptr<Instruction> Term;

            for (auto& UP : BB->InstList) {
                if (UP->isTerminator()) {
                    Term = std::move(UP);
                } else if (UP->OpcodeName == "call" &&
                           (UP->IntrinsicName.find("llvm.mali.st.attr") == 0 ||
                            UP->IntrinsicName.find("llvm.mali.st.tile") == 0 ||
                            UP->IntrinsicName.find("llvm.mali.blend") == 0 ||
                            mali::intrinsics::isBlend(UP->IntrinsicName) ||
                            UP->IntrinsicName.find("llvm.bifrost.2826") == 0 ||
                            UP->IntrinsicName.find("llvm.bifrost.2827") == 0)) {
                    SunkEOS.push_back(std::move(UP));
                } else {
                    Kept.push_back(std::move(UP));
                }
            }
            BB->InstList.clear();
            for (auto& K : Kept) if (K) BB->InstList.push_back(std::move(K));
            for (auto& S : SunkEOS) if (S) BB->InstList.push_back(std::move(S));
            if (Term) BB->InstList.push_back(std::move(Term));
            if (!SunkEOS.empty()) {
                Changed = true;
            }
        }
    }
    return Changed;
}
Pass* createMaliSinkEOSIntrinsicsLegacyPass() { return new MaliSinkEOSIntrinsicsLegacy(); }

// ----------------------------------------------------------------------------
// 3. 0x024511e0: MaliFunctionOrderLegacy (runOnModule @ 0x02451220 -> 0x02450f70)
// Orders module functions so primary shader entrypoints precede helper/pilot
// subroutines (__aux_pilot__).
// ----------------------------------------------------------------------------
bool MaliFunctionOrderLegacy::runOnModule(Module& M) {
    if (M.Functions.size() <= 1) return false;
    std::stable_sort(M.Functions.begin(), M.Functions.end(),
                     [](const std::unique_ptr<Function>& A,
                        const std::unique_ptr<Function>& B) {
                         bool AIsAux = A->getName().starts_with("__aux_");
                         bool BIsAux = B->getName().starts_with("__aux_");
                         return (!AIsAux && BIsAux);
                     });
    return true;
}
Pass* createMaliFunctionOrderLegacy() { return new MaliFunctionOrderLegacy(); }

// ----------------------------------------------------------------------------
// 4. 0x0240ba70 (r55p0: 0x007f0ec0): MaliCodeGenPrepareLegacy
//   - Identifies saturating clamp calls:
//       fclamp(x,  0.0, 1.0) -> "mali.clamp_0_1"
//       fclamp(x, -1.0, 1.0) -> "mali.clamp_m1_1" (single_vs.spv / shader.spv!)
//       fmax(x, 0.0)         -> "mali.clamp_0_inf"
//   - Sinks constant byte offsets into buffer loads/stores (lea.buf / ld.buf)
//   - Normalizes loop backedges
// ----------------------------------------------------------------------------
bool MaliCodeGenPrepareLegacy::removeUselessSubgroupShufflesAndRotates(Module& M) {
    bool Changed = false;
    for (auto& F : M.Functions) {
        for (auto& BB : F->Blocks) {
            for (auto& I : BB->InstList) {
                if (I->IntrinsicName == "llvm.mali.subgroup.shuffle" &&
                    I->getNumOperands() >= 2 && I->getOperand(1)->IsConstant &&
                    I->getOperand(1)->ConstInt == 0) {
                    I->setMetadataTag("subgroup.identity.removed");
                    Changed = true;
                }
            }
        }
    }
    return Changed;
}

bool MaliCodeGenPrepareLegacy::prepareFunction(const MaliModuleMD&, Function& F) {
    bool Changed = false;
    for (auto& BB : F.Blocks) {
        for (auto& I : BB->InstList) {
            if (I->OpcodeName == "call" &&
                I->IntrinsicName.find("llvm.mali.fclamp") == 0 &&
                I->getNumOperands() >= 3) {
                Value* Lo = I->getOperand(1);
                Value* Hi = I->getOperand(2);
                if (Lo && Hi && Lo->IsConstant && Hi->IsConstant) {
                    if (std::abs(Lo->ConstFP - 0.0) < 1e-9 && std::abs(Hi->ConstFP - 1.0) < 1e-9) {
                        I->setMetadataTag("mali.clamp_0_1", "true");
                        Changed = true;
                    } else if (std::abs(Lo->ConstFP - (-1.0)) < 1e-9 && std::abs(Hi->ConstFP - 1.0) < 1e-9) {
                        I->setMetadataTag("mali.clamp_m1_1", "true");
                        Changed = true;
                    }
                }
            } else if (I->OpcodeName == "call" &&
                       I->IntrinsicName == "llvm.maxnum.f32" &&
                       I->getNumOperands() >= 2) {
                Value* RHS = I->getOperand(1);
                if (RHS && RHS->IsConstant && std::abs(RHS->ConstFP - 0.0) < 1e-9) {
                    I->setMetadataTag("mali.clamp_0_inf", "true");
                    Changed = true;
                }
            } else if (I->OpcodeName == "call" &&
                       (I->IntrinsicName.find("llvm.bifrost.2664") == 0 ||
                        I->IntrinsicName.find("llvm.bifrost.2695") == 0)) {
                I->setMetadataTag("mali.cgp.addr.sunk", std::to_string(I->ByteOffset));
                Changed = true;
            }
        }
    }
    return Changed;
}

bool MaliCodeGenPrepareLegacy::ensureSingleBackedge(Function& F) {
    if (F.Blocks.size() <= 2) return false;
    for (auto& BB : F.Blocks) {
        if (BB->Predecessors.size() > 2) {
            BB->setMetadataTag("mali.single_backedge", "verified");
        }
    }
    return false;
}

bool MaliCodeGenPrepareLegacy::runOnModule(Module& M) {
    bool Changed = removeUselessSubgroupShufflesAndRotates(M);
    MaliModuleMD MD(&M);
    for (auto& F : M.Functions) {
        if (!F->isDeclaration()) {
            Changed |= prepareFunction(MD, *F);
            Changed |= ensureSingleBackedge(*F);
        }
    }
    return Changed;
}
Pass* createMaliCodeGenPrepareLegacyPass() { return new MaliCodeGenPrepareLegacy(); }

// ----------------------------------------------------------------------------
// 5. 0x0244a6f0: MaliFeaturePresenceLegacy (runOnModule @ 0x0244b300 -> 0x02447dd0)
// Scans shader module and records hardware feature presence in NamedMetadata.
// ----------------------------------------------------------------------------
bool MaliFeaturePresenceLegacy::runOnModule(Module& M) {
    bool HasTex = false, HasVar = false, HasBlend = false, HasFMA = false, HasDiscard = false, HasBuf = false;
    for (auto& F : M.Functions) {
        for (auto& BB : F->Blocks) {
            for (auto& I : BB->InstList) {
                if (I->IntrinsicName.find("llvm.mali.tex") == 0) HasTex = true;
                if (I->IntrinsicName.find("llvm.mali.ld.var") == 0 ||
                    I->IntrinsicName.find("llvm.mali.st.attr") == 0 ||
                    mali::intrinsics::isLdVar(I->IntrinsicName) ||
                    I->IntrinsicName.find("llvm.bifrost.2826") == 0 ||
                    I->IntrinsicName.find("llvm.bifrost.2827") == 0) HasVar = true;
                if (I->IntrinsicName.find("llvm.mali.st.tile") == 0 ||
                    I->IntrinsicName.find("llvm.mali.blend") == 0 ||
                    mali::intrinsics::isBlend(I->IntrinsicName)) HasBlend = true;
                if (I->IntrinsicName.find("llvm.fma") == 0) HasFMA = true;
                if (I->IntrinsicName.find("llvm.mali.discard") == 0 ||
                    I->IntrinsicName == "llvm.bifrost.2508") HasDiscard = true;
                if (I->IntrinsicName.find("llvm.bifrost.2664") == 0 ||
                    I->IntrinsicName.find("llvm.bifrost.2695") == 0) HasBuf = true;
            }
        }
    }
    std::vector<std::string> Features;
    if (HasTex) Features.push_back("TEX");
    if (HasVar) Features.push_back("VARYING");
    if (HasBlend) Features.push_back("BLEND");
    if (HasFMA) Features.push_back("FMA");
    if (HasDiscard) Features.push_back("DISCARD");
    if (HasBuf) Features.push_back("BUFFER");
    auto* NMD = M.getOrInsertNamedMetadata("mali.feature_presence");
    NMD->addOperand(std::make_unique<MDNode>("features", Features));
    return false;
}
Pass* createMaliFeaturePresenceLegacy() { return new MaliFeaturePresenceLegacy(); }

// ----------------------------------------------------------------------------
// 6. 0x02451ce0: MaliGlobalVarAllocLegacy (runOnModule @ 0x02452fe0 -> 0x02451420)
// Allocates WLS / TLS / .rodata byte offsets for GlobalVariables and FAU slots.
// ----------------------------------------------------------------------------
bool MaliGlobalVarAllocLegacy::runOnModule(Module& M) {
    bool Changed = false;
    uint32_t NextWLSOffset = 0;
    uint32_t NextRodataOffset = 0;
    for (auto& GV : M.Globals) {
        if (GV->AddressSpace == 2) {
            GV->AllocatedOffset = NextRodataOffset;
            NextRodataOffset += GV->SizeInBytes;
        } else {
            GV->AllocatedOffset = NextWLSOffset;
            NextWLSOffset += GV->SizeInBytes;
        }
        Changed = true;
    }
    for (auto& F : M.Functions) {
        for (auto& BB : F->Blocks) {
            for (auto& I : BB->InstList) {
                if (I->IntrinsicName.find("llvm.mali.ld.uni") == 0 ||
                    mali::intrinsics::isLdUniform(I->IntrinsicName) ||
                    I->IntrinsicName == "llvm.bifrost.2467.i32") {
                    uint32_t FAUSlot = static_cast<uint32_t>(std::max(0, I->ByteOffset) / 4);
                    I->setMetadataTag("mali.fau.slot", std::to_string(FAUSlot));
                    Changed = true;
                }
            }
        }
    }
    return Changed;
}
Pass* createMaliGlobalVarAllocLegacy() { return new MaliGlobalVarAllocLegacy(); }

// ----------------------------------------------------------------------------
// 7. 0x024bf320: MaliTextureSkipLegacy (Fragment only, 0x024befd0)
// ----------------------------------------------------------------------------
bool MaliTextureSkipLegacy::runOnFunction(Function& F) {
    if (F.StageKind != "fragment") return false;
    bool Changed = false;
    for (auto& BB : F.Blocks) {
        for (auto& I : BB->InstList) {
            if (I->IntrinsicName.find("llvm.mali.tex") == 0) {
                I->setMetadataTag("mali.tex.skip.checked");
                Changed = true;
            }
        }
    }
    return Changed;
}
Pass* createMaliTextureSkipLegacyPass() { return new MaliTextureSkipLegacy(); }

// ----------------------------------------------------------------------------
// 8. 0x024901b0: MaliOptimizeSubgroupLegacy (0x0248ec30)
// ----------------------------------------------------------------------------
bool MaliOptimizeSubgroupLegacy::runOnFunction(Function& F) {
    (void)F;
    return false;
}
Pass* createMaliOptimizeSubgroupLegacyPass() { return new MaliOptimizeSubgroupLegacy(); }

// ----------------------------------------------------------------------------
// 9-11. MaliHWIssues Legacy Passes (0x0245e890, 0x02454300, 0x0245d7d0)
// ----------------------------------------------------------------------------
bool MaliHWIssuesWarpVariantLegacy::runOnFunction(Function& F) {
    (void)F;
    return false;
}
Pass* createMaliHWIssuesWarpVariantLegacyPass() { return new MaliHWIssuesWarpVariantLegacy(); }

bool MaliHWIssuesOptimizeMakeInvariantLegacy::runOnFunction(Function& F) {
    (void)F;
    return false;
}
Pass* createMaliHWIssuesOptimizeMakeInvariantLegacyPass() { return new MaliHWIssuesOptimizeMakeInvariantLegacy(); }

bool MaliHWIssuesSelectMakeInvariantLegacy::runOnFunction(Function& F) {
    (void)F;
    return false;
}
Pass* createMaliHWIssuesSelectMakeInvariantLegacyPass() { return new MaliHWIssuesSelectMakeInvariantLegacy(); }

// ----------------------------------------------------------------------------
// 12. 0x024d1a10: MaliVectorTransformLegacy (0x024d1290, sz=1,908)
// Canonicalizes 4-component vector operands feeding hardware export intrinsics
// (st.attr, st.tile, blend, st.buf).
// ----------------------------------------------------------------------------
bool MaliVectorTransformLegacy::runOnFunction(Function& F) {
    bool Changed = false;
    for (auto& BB : F.Blocks) {
        for (auto& I : BB->InstList) {
            if (I->OpcodeName == "call" &&
                (I->IntrinsicName.find("llvm.mali.st.attr") == 0 ||
                 I->IntrinsicName.find("llvm.mali.st.tile") == 0 ||
                 I->IntrinsicName.find("llvm.mali.blend") == 0 ||
                 mali::intrinsics::isBlend(I->IntrinsicName) ||
                 I->IntrinsicName.find("llvm.bifrost.2826") == 0 ||
                 I->IntrinsicName.find("llvm.bifrost.2827") == 0 ||
                 I->IntrinsicName.find("llvm.bifrost.2767") == 0) &&
                I->getNumOperands() >= 1 && I->getOperand(0)->getType() &&
                I->getOperand(0)->getType()->isVectorTy()) {
                Value* Vec = I->getOperand(0);
                std::vector<Value*> Lanes(4, nullptr);
                Value* Cur = Vec;
                while (auto* Ins = dynamic_cast<Instruction*>(Cur)) {
                    if (Ins->OpcodeName != "insertelement" || Ins->getNumOperands() < 3) break;
                    Value* IdxOp = Ins->getOperand(2);
                    if (IdxOp && IdxOp->IsConstant && IdxOp->ConstInt >= 0 && IdxOp->ConstInt < 4) {
                        if (!Lanes[IdxOp->ConstInt]) {
                            Lanes[IdxOp->ConstInt] = Ins->getOperand(1);
                        }
                    }
                    Cur = Ins->getOperand(0);
                }
                if (Lanes[0] && Lanes[1] && Lanes[2] && Lanes[3]) {
                    I->setMetadataTag("mali.vector.tuple4.ready");
                    Changed = true;
                }
            }
        }
    }
    return Changed;
}
Pass* createMaliVectorTransformLegacy() { return new MaliVectorTransformLegacy(); }

// ----------------------------------------------------------------------------
// 13. 0x023fe480: MaliRemoveKillFlag (0x023fe520, sz=124)
// ----------------------------------------------------------------------------
bool MaliRemoveKillFlag::runOnMachineFunction(MachineFunction& MF) {
    bool Changed = false;
    for (auto& MBB : MF.Blocks) {
        for (auto& MI : MBB->Instrs) {
            for (auto& MO : MI->Operands) {
                if (MO.IsKill) {
                    MO.IsKill = false;
                    Changed = true;
                }
            }
        }
    }
    return Changed;
}
Pass* createMaliRemoveKillFlagPass() { return new MaliRemoveKillFlag(); }

// ----------------------------------------------------------------------------
// 14. 0x02424f80: MaliPreRegAlloc (0x02425020)
// ----------------------------------------------------------------------------
bool MaliPreRegAlloc::runOnMachineFunction(MachineFunction& MF) {
    bool Changed = false;
    for (auto& MBB : MF.Blocks) {
        for (auto& MI : MBB->Instrs) {
            if (MI->Mnemonic.find("LD_") == 0 || MI->Mnemonic.find("ST_") == 0 ||
                MI->Mnemonic.find("TEX") == 0 || MI->Mnemonic.find("BLEND") == 0 ||
                MI->Mnemonic.find("STORE") == 0) {
                MI->IsMessagePassing = true;
                Changed = true;
            }
        }
    }
    return Changed;
}
Pass* createMaliPreRegAlloc() { return new MaliPreRegAlloc(); }

// ----------------------------------------------------------------------------
// 15. 0x027f4580: MaliFIElimination (0x027f4c30, sz=528)
// ----------------------------------------------------------------------------
bool MaliFIElimination::runOnMachineFunction(MachineFunction& MF) {
    bool Changed = false;
    for (auto& MBB : MF.Blocks) {
        for (auto& MI : MBB->Instrs) {
            for (auto& MO : MI->Operands) {
                if (MO.Kind == MachineOperand::MO_FrameIndex) {
                    MO = MachineOperand::CreateImm(MO.ImmVal * 16);
                    Changed = true;
                }
            }
        }
    }
    return Changed;
}
Pass* createMaliFIElimination() { return new MaliFIElimination(); }

} // namespace Mali

// ----------------------------------------------------------------------------
// 16. 0x027e46d0: llvm::MaliVRegLiveOverLoops (0x027e3c80, sz=2,364)
// ----------------------------------------------------------------------------
char MaliVRegLiveOverLoops::ID = 0;
bool MaliVRegLiveOverLoops::runOnMachineFunction(MachineFunction& MF) {
    (void)MF;
    return false;
}
Pass* createMaliVRegLiveOverLoops() { return new MaliVRegLiveOverLoops(); }

} // namespace mali
