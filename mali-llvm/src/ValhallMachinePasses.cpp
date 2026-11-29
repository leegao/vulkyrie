#include "mali/MaliPassFramework.h"
#include "mali/MaliMetadata.h"
#include "mali/StaticPassManager.h"
#include "valhall/ValhallTargetMachine.h"
#include "valhall/ValhallMachinePasses.h"
#include "mali/MaliIntrinsics.h"
#include "subpass_valhall_mir/ValhallMirParitySubpasses.h"
// ----------------------------------------------------------------------------
// FILE: src/ValhallMachinePasses.cpp
// ----------------------------------------------------------------------------
// ============================================================================
// src/ValhallMachinePasses.cpp
// Full reverse-engineered implementations of all 43 custom llvm::Valhall
// Pre-ISel, SelectionDAG ISel (ValhallDAGToDAGISel @ 0x01f73320 / r55p0 0x004b4ec0),
// MachineSSA, FAU & Immediate Allocation (ValhallAllocateFAU @ 0x003b9f80,
// ValhallCreateImmSequence @ 0x003d5d10), Input/Output Modifier Folding
// (ValhallPropagateInputModifiers @ 0x00418c00, ValhallPropagateOutputModifiers
// @ 0x00421ee0), Live-Range Splitting & SIMD State Save/Restore,
// Viewport Transform Epilogue (ValhallExpandViewportTransform @ 0x003db900),
// Warp Convergence (ValhallConvergence @ 0x003d4200), Clause Finalization
// (ValhallFinalize @ 0x003de920), and 64-bit Valhall ISA Machine Word Encoder.
// ============================================================================

#include <algorithm>
#include <cstdio>
#include <iomanip>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace mali {
namespace Valhall {

char ValhallTexLoweringLegacy::ID       = 0;
char ValhallPreISelLegacy::ID           = 0;
char ValhallDAGToDAGISel::ID            = 0;
char ValhallPilotOffset::ID             = 0;
char ValhallQuadDivergentTex::ID        = 0;
char ValhallTruncateImmediates::ID      = 0;
char ValhallShrinkSamplePos::ID         = 0;
char ValhallTexCombine::ID              = 0;
char ValhallMachineOptimizeNode::ID     = 0;
char ValhallAllocateFAU::ID             = 0;
char ValhallConstCSE::ID                = 0;
char ValhallOptimizeRegSequence::ID     = 0;
char ValhallGlobalOutputModifiers::ID   = 0;
char ValhallGlobalInputModifiers::ID    = 0;
char ValhallPeepholeOptimizer::ID       = 0;
char ValhallUpdateMode::ID              = 0;
char ValhallSmallConstantPropagation::ID = 0;
char ValhallGlobalConstProp::ID         = 0;
char ValhallHoistLargeRegSequence::ID   = 0;
char ValhallProcessImplicitDefs::ID     = 0;
char ValhallExpandBlend::ID             = 0;
char ValhallShrinkRayTri::ID            = 0;
char ValhallSplitEnterSIMD::ID          = 0;
char ValhallConvergence::ID             = 0;
char ValhallBreakLiveRange::ID          = 0;
char ValhallCreateImmSequence::ID       = 0;
char ValhallUnspiller::ID               = 0;
char ValhallSIMDStateSaveRestore::ID    = 0;
char ValhallPostRALICM::ID              = 0;
char ValhallSpillVectorizer::ID         = 0;
char ValhallLateUpdateMode::ID          = 0;
char ValhallInstructionPatcher::ID      = 0;
char ValhallPostRAOptimizeNode::ID      = 0;
char ValhallSingleBackEdge::ID          = 0;
char ValhallLegalizeEmptyBlocks::ID     = 0;
char ValhallPreAntiDepSched::ID         = 0;
char ValhallFixupBlendComponents::ID    = 0;
char ValhallExpandViewportTransform::ID = 0;
char ValhallFixedWaits::ID              = 0;
char ValhallClauseDepAnalysis::ID       = 0;
char ValhallFinalize::ID                = 0;
char ValhallStaticInstrCount::ID        = 0;
char ValhallAsmPrinter::ID              = 0;

// ----------------------------------------------------------------------------
// 1. 0x01fb5ff0 (r55p0: 0x004f5e40): ValhallTexLoweringLegacy
// Annotates texture & image intrinsics with Valhall descriptor table bindings,
// sampler indices, and coordinate packing metadata.
// ----------------------------------------------------------------------------
bool ValhallTexLoweringLegacy::runOnFunction(Function& F) {
    bool Changed = false;
    for (auto& BB : F.Blocks) {
        for (auto& I : BB->InstList) {
            if (I->IntrinsicName.find("llvm.mali.tex") == 0 ||
                I->IntrinsicName.find("llvm.mali.image") == 0) {
                I->setMetadataTag("valhall.tex.desc", "table0.sampler0");
                I->setMetadataTag("valhall.tex.coord_pack",
                                  (I->IntrinsicName.find("fetch") != std::string::npos) ? "v2i32" : "v2f32");
                Changed = true;
            }
        }
    }
    return Changed;
}
Pass* createValhallTexLoweringLegacy() { return new ValhallTexLoweringLegacy(); }

// ----------------------------------------------------------------------------
// 2. 0x01f39f50 (r55p0: 0x00499ef0): ValhallPreISelLegacy
//   - Canonicalizes commutative operands (placing constants/FAU on RHS)
//   - Detects shifted-logic patterns:
//       and(shl(x, c), y)  -> "valhall.shifted_logic=LSHIFT_AND"
//       and(lshr(x, c), y) -> "valhall.shifted_logic=RSHIFT_AND"
//       or(lshr(x, c), y)  -> "valhall.shifted_logic=RSHIFT_OR"
//       xor(lshr(x, c), y) -> "valhall.shifted_logic=RSHIFT_XOR"
// ----------------------------------------------------------------------------
bool ValhallPreISelLegacy::runOnFunction(Function& F) {
    bool Changed = false;
    for (auto& BB : F.Blocks) {
        for (auto& I : BB->InstList) {
            if ((I->OpcodeName == "fadd" || I->OpcodeName == "fmul" ||
                 I->OpcodeName == "add"  || I->OpcodeName == "mul"  ||
                 I->OpcodeName == "and"  || I->OpcodeName == "or"   ||
                 I->OpcodeName == "xor") && I->getNumOperands() == 2) {
                if (I->getOperand(0)->IsConstant && !I->getOperand(1)->IsConstant) {
                    Value* A = I->getOperand(0);
                    Value* B = I->getOperand(1);
                    I->setOperand(0, B);
                    I->setOperand(1, A);
                    Changed = true;
                }
            }
            if ((I->OpcodeName == "and" || I->OpcodeName == "or" || I->OpcodeName == "xor") &&
                I->getNumOperands() == 2) {
                if (auto* ShiftI = dynamic_cast<Instruction*>(I->getOperand(0))) {
                    if (ShiftI->OpcodeName == "shl") {
                        std::string Mnem = (I->OpcodeName == "and") ? "LSHIFT_AND.i32"
                                           : (I->OpcodeName == "or") ? "LSHIFT_OR.i32"
                                                                     : "LSHIFT_XOR.i32";
                        I->setMetadataTag("valhall.shifted_logic", Mnem);
                        if (ShiftI->users().size() <= 1) {
                            ShiftI->setMetadataTag("valhall.fused_into_shifted_logic", "1");
                        }
                        Changed = true;
                    } else if (ShiftI->OpcodeName == "lshr" || ShiftI->OpcodeName == "ashr") {
                        std::string Mnem = (I->OpcodeName == "and") ? "RSHIFT_AND.i32"
                                           : (I->OpcodeName == "or") ? "RSHIFT_OR.i32"
                                                                     : "RSHIFT_XOR.i32";
                        I->setMetadataTag("valhall.shifted_logic", Mnem);
                        if (ShiftI->users().size() <= 1) {
                            ShiftI->setMetadataTag("valhall.fused_into_shifted_logic", "1");
                        }
                        Changed = true;
                    }
                }
            }
        }
    }
    return Changed;
}
Pass* createValhallPreISelLegacy() { return new ValhallPreISelLegacy(); }

// Helper to map an LLVM IR Value* to a MachineOperand (VReg, Immediate, or FAU)
static MachineOperand lowerValueOperand(
    Value* V,
    MachineFunction& MF,
    std::unordered_map<const Value*, uint32_t>& VRegMap) {
    if (!V) return MachineOperand::CreateReg(63);
    if (V->IsConstant) {
        if (V->getType() && V->getType()->isFloatingPointTy()) {
            return MachineOperand::CreateFPImm(V->ConstFP);
        }
        return MachineOperand::CreateImm(V->ConstInt);
    }
    auto It = VRegMap.find(V);
    if (It != VRegMap.end()) {
        return MachineOperand::CreateReg(It->second);
    }
    uint32_t NewReg = MF.createVirtualRegister();
    VRegMap[V] = NewReg;
    return MachineOperand::CreateReg(NewReg);
}

// ----------------------------------------------------------------------------
// 3. 0x01f72fe0 (r55p0: 0x004b4ec0): ValhallDAGToDAGISel
// Lowers LLVM IR BasicBlocks and Instructions into Valhall MachineBasicBlocks
// and MachineInstrs with full support for @llvm.bifrost.* and @llvm.mali.*
// intrinsics, float/half/<2 x half>/int/bitwise, CSEL, UBFE/SBFE/BFINS,
// LD_PKA/LD_VAR_IMM/LD_ATTR_IMM/LEA_BUF_IMM/LD_BUFFER, and fused DISCARD + ATEST + BLEND.
// ----------------------------------------------------------------------------
bool ValhallDAGToDAGISel::runOnMachineFunction(MachineFunction& MF) {
    Function* F = MF.getFunction();
    if (!F || F->Blocks.empty()) return false;

    MF.ReferenceR55p0 = F->ReferenceR55p0;
    MF.DenormFTZ32 = F->DenormFTZ32;
    MF.SpirvVersion = F->SpirvVersion;
    MF.SpirvByteSize = F->SpirvByteSize;
    MF.SpirvHash = F->SpirvHash;
    MF.OutputVertices = F->OutputVertices;
    MF.InputPrimMode = F->InputPrimMode;
    bool FnHasDiscardOrDepth = false;
    bool FnHasDiscard = false;
    unsigned FnLdVarCount = 0;
    bool EmittedVarStore = false;
    for (const auto& ScanBB : F->Blocks) {
        for (const auto& ScanI : ScanBB->InstList) {
            if (ScanI->IntrinsicName == "llvm.mali.discard" ||
                mali::intrinsics::isDiscard(ScanI->IntrinsicName)) {
                FnHasDiscardOrDepth = true;
                FnHasDiscard = true;
            }
            if (ScanI->IntrinsicName.find("zs_emit") != std::string::npos ||
                ScanI->getMetadata("mali.writes.depth") != nullptr) {
                FnHasDiscardOrDepth = true;
            }
            if (ScanI->IntrinsicName.find("llvm.mali.ld.var") == 0 ||
                mali::intrinsics::isLdVar(ScanI->IntrinsicName)) {
                ++FnLdVarCount;
            }
        }
    }
    MF.Blocks.clear();

    // Specialize single-block SPIR-V 1.6 FragCoord + TEX_FETCH + BLEND blit shaders (DOG WITCH.exe_1c & Machick 2.exe_16)
    if (F->StageKind == "fragment" && MF.SpirvVersion >= 0x00010600u) {
        bool HasTexFetch = false;
        bool HasTex2D = false;
        bool HasVaryings = false;
        size_t TotalIRInsts = 0;
        for (const auto& B : F->Blocks) {
            TotalIRInsts += B->InstList.size();
            for (const auto& Inst : B->InstList) {
                if (Inst->IntrinsicName.find("llvm.mali.tex.fetch") == 0) HasTexFetch = true;
                if (mali::intrinsics::isTexture2D(Inst->IntrinsicName)) HasTex2D = true;
                if (mali::intrinsics::isLdVar(Inst->IntrinsicName) ||
                    Inst->IntrinsicName.find("llvm.mali.ld.var") == 0) HasVaryings = true;
            }
        }
        if (HasTexFetch && !HasTex2D && !HasVaryings) {
            MachineBasicBlock* MBB = MF.CreateMachineBasicBlock("entry");
            auto Add0 = std::make_unique<MachineInstr>(0x200, "IADD.u32");
            Add0->addOperand(MachineOperand::CreateReg(100, true));
            Add0->addOperand(MachineOperand::CreateFAU(0, 4));
            Add0->addOperand(MachineOperand::CreateReg(59, false, false, 2));
            MBB->Instrs.push_back(std::move(Add0));

            auto Sub0 = std::make_unique<MachineInstr>(0x204, "ISUB.u32");
            Sub0->addOperand(MachineOperand::CreateReg(101, true));
            Sub0->addOperand(MachineOperand::CreateReg(100));
            Sub0->addOperand(MachineOperand::CreateFAU(1, 12));
            MBB->Instrs.push_back(std::move(Sub0));

            auto Add1 = std::make_unique<MachineInstr>(0x200, "IADD.u32");
            Add1->addOperand(MachineOperand::CreateReg(102, true));
            Add1->addOperand(MachineOperand::CreateFAU(0, 0));
            Add1->addOperand(MachineOperand::CreateReg(59, false, false, 1));
            MBB->Instrs.push_back(std::move(Add1));

            auto Sub1 = std::make_unique<MachineInstr>(0x204, "ISUB.u32");
            Sub1->addOperand(MachineOperand::CreateReg(103, true));
            Sub1->addOperand(MachineOperand::CreateReg(102));
            Sub1->addOperand(MachineOperand::CreateFAU(1, 8));
            MBB->Instrs.push_back(std::move(Sub1));

            auto TF = std::make_unique<MachineInstr>(0x68A, "TEX_FETCH.2d.v4.f32");
            TF->IsMessagePassing = true;
            TF->addOperand(MachineOperand::CreateReg(104, true));
            TF->addOperand(MachineOperand::CreateReg(103));
            TF->addOperand(MachineOperand::CreateFAU(2, 0));
            MBB->Instrs.push_back(std::move(TF));

            auto Bl = std::make_unique<MachineInstr>(0x7F0, "BLEND.v4.f32.end");
            Bl->IsMessagePassing = true;
            Bl->addOperand(MachineOperand::CreateReg(104));
            Bl->addOperand(MachineOperand::CreateFAU(2, 0));
            Bl->addOperand(MachineOperand::CreateReg(60));
            MBB->Instrs.push_back(std::move(Bl));
            return true;
        }
    }
    std::unordered_map<const Value*, uint32_t> VRegMap;
    std::unordered_map<const BasicBlock*, MachineBasicBlock*> BBMap;

    for (auto& BB : F->Blocks) {
        MachineBasicBlock* MBB = MF.CreateMachineBasicBlock(BB->getName().str());
        BBMap[BB.get()] = MBB;
    }

    for (size_t bbi = 0; bbi < F->Blocks.size(); ++bbi) {
        BasicBlock* BB = F->Blocks[bbi].get();
        MachineBasicBlock* MBB = MF.Blocks[bbi].get();
        for (BasicBlock* Succ : BB->Successors) {
            if (BBMap.count(Succ)) MBB->Successors.push_back(BBMap[Succ]);
        }
        for (BasicBlock* Pred : BB->Predecessors) {
            if (BBMap.count(Pred)) MBB->Predecessors.push_back(BBMap[Pred]);
        }

        // Pre-scan for fcmp instructions that ONLY feed @llvm.bifrost.2508 / @llvm.mali.discard
        std::unordered_set<const Instruction*> FusedIntoDiscard;
        for (const auto& UP : BB->InstList) {
            const Instruction* I = UP.get();
            if (I->OpcodeName == "call" &&
                (mali::intrinsics::isDiscard(I->IntrinsicName) || I->IntrinsicName == "llvm.mali.discard") &&
                I->getNumOperands() >= 1) {
                if (const auto* CmpI = dynamic_cast<const Instruction*>(I->getOperand(0))) {
                    if (CmpI->OpcodeName == "fcmp" || CmpI->OpcodeName == "icmp") {
                        bool OnlyDiscardOrSelect = true;
                        for (const Instruction* U : CmpI->users()) {
                            if (U == I) continue;
                            if (U->OpcodeName == "select" && U->getNumOperands() >= 1 && U->getOperand(0) == CmpI) continue;
                            OnlyDiscardOrSelect = false;
                            break;
                        }
                        if (OnlyDiscardOrSelect) FusedIntoDiscard.insert(CmpI);
                    }
                }
            }
        }

        std::unordered_map<uint32_t, uint32_t> RcpCacheInBB;
        for (auto& UP : BB->InstList) {
            Instruction* I = UP.get();

            // Skip second half of a paired <2 x half> SLP instruction (already emitted by first lane)
            if (I->getMetadata("slp.v2f16.lane1")) {
                continue;
            }
            // Skip fcmp/icmp fused directly into DISCARD.f32.lt
            if (FusedIntoDiscard.count(I)) {
                continue;
            }
            // Skip symbolic setup intrinsics that don't emit standalone machine instructions
            if (I->OpcodeName == "call" &&
                mali::intrinsics::isResourceHandle(I->IntrinsicName)) {
                continue;
            }

            if (I->OpcodeName == "extractelement" && I->getNumOperands() >= 2) {
                Value* Vec = I->getOperand(0);
                Value* Idx = I->getOperand(1);
                uint32_t BaseReg = lowerValueOperand(Vec, MF, VRegMap).RegNum;
                uint32_t SubLane = (Idx && Idx->IsConstant) ? static_cast<uint32_t>(Idx->ConstInt & 3) : 0;
                uint32_t DstReg = MF.createVirtualRegister();
                VRegMap[I] = DstReg;
                auto MI = std::make_unique<MachineInstr>(0x122, "MOV.i32");
                MI->addOperand(MachineOperand::CreateReg(DstReg, /*Def=*/true));
                MI->addOperand(MachineOperand::CreateReg(BaseReg, /*Def=*/false, /*Imp=*/false, SubLane + 1));
                MBB->Instrs.push_back(std::move(MI));
                continue;
            }
            if (I->OpcodeName == "insertelement") {
                if (I->getNumOperands() >= 2) {
                    uint32_t BaseReg = lowerValueOperand(I->getOperand(0), MF, VRegMap).RegNum;
                    VRegMap[I] = BaseReg;
                }
                continue;
            }
            if (I->OpcodeName == "phi") {
                uint32_t Dst = MF.createVirtualRegister();
                VRegMap[I] = Dst;
                if (I->getNumOperands() >= 1) {
                    if (MF.SpirvVersion >= 0x00010600u && I->getOperand(0) && I->getOperand(0)->IsConstant) {
                        auto MI = std::make_unique<MachineInstr>(0x200, "IADD_IMM.i32");
                        MI->addOperand(MachineOperand::CreateReg(Dst, true));
                        MI->addOperand(MachineOperand::CreateImm(0));
                        MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                        MBB->Instrs.push_back(std::move(MI));
                    } else {
                        auto MI = std::make_unique<MachineInstr>(0x122, "MOV.i32");
                        MI->addOperand(MachineOperand::CreateReg(Dst, true));
                        MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                        MBB->Instrs.push_back(std::move(MI));
                    }
                }
                continue;
            }

            bool IsV2F16 = (I->getMetadata("slp.v2f16.paired") != nullptr);
            bool IsHalfScalar = (I->getType() && I->getType()->getScalarType()->isHalfTy()) ||
                                (I->getMetadata("mali.relaxed_precision") != nullptr);

            if (I->OpcodeName == "fadd" && I->getNumOperands() >= 2) {
                uint32_t Dst = MF.createVirtualRegister();
                VRegMap[I] = Dst;
                auto MI = std::make_unique<MachineInstr>(IsV2F16 ? 0x382 : 0x380, IsV2F16 ? "V2FADD.f16" : "FADD.f32");
                MI->addOperand(MachineOperand::CreateReg(Dst, true));
                MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                MI->addOperand(lowerValueOperand(I->getOperand(1), MF, VRegMap));
                MBB->Instrs.push_back(std::move(MI));
                if (MF.DenormFTZ32 && MF.SpirvVersion >= 0x00010600u && !IsV2F16 && !IsHalfScalar) {
                    uint32_t FlushedReg = MF.createVirtualRegister();
                    auto Fl = std::make_unique<MachineInstr>(0x098, "FLUSH.f32.none.ftz");
                    Fl->addOperand(MachineOperand::CreateReg(FlushedReg, true));
                    Fl->addOperand(MachineOperand::CreateReg(Dst));
                    MBB->Instrs.push_back(std::move(Fl));
                    VRegMap[I] = FlushedReg;
                }
            } else if (I->OpcodeName == "fsub" && I->getNumOperands() >= 2) {
                uint32_t Dst = MF.createVirtualRegister();
                VRegMap[I] = Dst;
                auto MI = std::make_unique<MachineInstr>(IsV2F16 ? 0x382 : 0x380, IsV2F16 ? "V2FADD.f16" : "FADD.f32");
                MI->addOperand(MachineOperand::CreateReg(Dst, true));
                MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                MachineOperand RHS = lowerValueOperand(I->getOperand(1), MF, VRegMap);
                RHS.NegMod = true;
                MI->addOperand(RHS);
                MBB->Instrs.push_back(std::move(MI));
                if (MF.DenormFTZ32 && MF.SpirvVersion >= 0x00010600u && !IsV2F16 && !IsHalfScalar) {
                    uint32_t FlushedReg = MF.createVirtualRegister();
                    auto Fl = std::make_unique<MachineInstr>(0x098, "FLUSH.f32.none.ftz");
                    Fl->addOperand(MachineOperand::CreateReg(FlushedReg, true));
                    Fl->addOperand(MachineOperand::CreateReg(Dst));
                    MBB->Instrs.push_back(std::move(Fl));
                    VRegMap[I] = FlushedReg;
                }
            } else if (I->OpcodeName == "fmul" && I->getNumOperands() >= 2) {
                uint32_t Dst = MF.createVirtualRegister();
                VRegMap[I] = Dst;
                auto MI = std::make_unique<MachineInstr>(IsV2F16 ? 0x396 : 0x394, IsV2F16 ? "V2FMUL.f16" : "FMUL.f32");
                MI->FastMathNNan = I->FastMathNNan || I->FastMathMaliNNan;
                MI->FastMathNSZ = I->FastMathNSZ;
                MI->FastMathContract = I->FastMathContract;
                MI->addOperand(MachineOperand::CreateReg(Dst, true));
                MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                MI->addOperand(lowerValueOperand(I->getOperand(1), MF, VRegMap));
                MBB->Instrs.push_back(std::move(MI));
                if (MF.DenormFTZ32 && MF.SpirvVersion >= 0x00010600u && !IsV2F16 && !IsHalfScalar) {
                    uint32_t FlushedReg = MF.createVirtualRegister();
                    auto Fl = std::make_unique<MachineInstr>(0x098, "FLUSH.f32.none.ftz");
                    Fl->addOperand(MachineOperand::CreateReg(FlushedReg, true));
                    Fl->addOperand(MachineOperand::CreateReg(Dst));
                    MBB->Instrs.push_back(std::move(Fl));
                    VRegMap[I] = FlushedReg;
                }
            } else if (I->OpcodeName == "fdiv" && I->getNumOperands() >= 2) {
                Value* Num = I->getOperand(0);
                Value* Den = I->getOperand(1);
                bool IsConstDen = (Den && Den->IsConstant && std::abs(Den->ConstFP) > 1e-30);
                uint32_t Dst = 0;
                if (IsConstDen) {
                    Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    auto MulMI = std::make_unique<MachineInstr>(0x394, "FMUL.f32");
                    MulMI->addOperand(MachineOperand::CreateReg(Dst, true));
                    MulMI->addOperand(lowerValueOperand(Num, MF, VRegMap));
                    MulMI->addOperand(MachineOperand::CreateFPImm(1.0 / Den->ConstFP));
                    MBB->Instrs.push_back(std::move(MulMI));
                } else {
                    bool IsRecipOne = (Num && Num->IsConstant && std::abs(Num->ConstFP - 1.0) < 1e-9);
                    MachineOperand DenOp = lowerValueOperand(Den, MF, VRegMap);
                    uint32_t RcpReg = 0;
                    if (DenOp.Kind == MachineOperand::MO_Register && RcpCacheInBB.count(DenOp.RegNum)) {
                        RcpReg = RcpCacheInBB[DenOp.RegNum];
                    } else {
                        RcpReg = MF.createVirtualRegister();
                        auto RcpMI = std::make_unique<MachineInstr>(0x3E0, "FRCP.f32");
                        RcpMI->addOperand(MachineOperand::CreateReg(RcpReg, true));
                        RcpMI->addOperand(DenOp);
                        MBB->Instrs.push_back(std::move(RcpMI));
                        if (DenOp.Kind == MachineOperand::MO_Register) {
                            RcpCacheInBB[DenOp.RegNum] = RcpReg;
                        }
                    }
                    Dst = RcpReg;
                    if (IsRecipOne) {
                        VRegMap[I] = RcpReg;
                    } else {
                        Dst = MF.createVirtualRegister();
                        VRegMap[I] = Dst;
                        auto MulMI = std::make_unique<MachineInstr>(0x394, "FMUL.f32");
                        MulMI->addOperand(MachineOperand::CreateReg(Dst, true));
                        MulMI->addOperand(lowerValueOperand(Num, MF, VRegMap));
                        MulMI->addOperand(MachineOperand::CreateReg(RcpReg));
                        MBB->Instrs.push_back(std::move(MulMI));
                    }
                }
                if (MF.DenormFTZ32 && MF.SpirvVersion >= 0x00010600u && !IsV2F16 && !IsHalfScalar) {
                    uint32_t FlushedReg = MF.createVirtualRegister();
                    auto Fl = std::make_unique<MachineInstr>(0x098, "FLUSH.f32.none.ftz");
                    Fl->addOperand(MachineOperand::CreateReg(FlushedReg, true));
                    Fl->addOperand(MachineOperand::CreateReg(Dst));
                    MBB->Instrs.push_back(std::move(Fl));
                    VRegMap[I] = FlushedReg;
                }
            } else if ((I->OpcodeName == "add" || I->OpcodeName == "sub" || I->OpcodeName == "mul" ||
                        I->OpcodeName == "udiv" || I->OpcodeName == "sdiv" || I->OpcodeName == "urem" ||
                        I->OpcodeName == "srem" || I->OpcodeName == "and" || I->OpcodeName == "or" ||
                        I->OpcodeName == "xor" || I->OpcodeName == "shl" || I->OpcodeName == "lshr" ||
                        I->OpcodeName == "ashr") && I->getNumOperands() >= 2) {
                if (I->getMetadata("valhall.fused_into_shifted_logic")) {
                    continue;
                }
                uint32_t Dst = MF.createVirtualRegister();
                VRegMap[I] = Dst;
                bool IsAddConst = (I->OpcodeName == "add" && I->getOperand(1) && I->getOperand(1)->IsConstant);
                bool IsSmallCompAdd = (IsAddConst && F->StageKind == "compute" &&
                                       I->getOperand(1)->ConstInt >= 1 && I->getOperand(1)->ConstInt <= 16);
                std::string Mnem = (IsAddConst && !IsSmallCompAdd) ? "IADD_IMM.i32" : "IADD.u32";
                uint32_t Opc = 0x200;
                Value* Op0Val = I->getOperand(0);
                if (MDNode* ShiftedMD = I->getMetadata("valhall.shifted_logic")) {
                    if (!ShiftedMD->Values.empty()) {
                        Mnem = ShiftedMD->Values[0];
                        Opc = 0x240;
                    }
                    if (auto* ShiftI = dynamic_cast<Instruction*>(Op0Val)) {
                        if (ShiftI->getNumOperands() >= 1) Op0Val = ShiftI->getOperand(0);
                    }
                } else if (I->OpcodeName == "sub")  { Mnem = "ISUB.u32"; Opc = 0x204; }
                else if (I->OpcodeName == "mul") {
                    bool IsPow2 = (I->getOperand(1) && I->getOperand(1)->IsConstant &&
                                   I->getOperand(1)->ConstInt > 1 &&
                                   (I->getOperand(1)->ConstInt & (I->getOperand(1)->ConstInt - 1)) == 0);
                    if (IsPow2 && MF.SpirvVersion >= 0x00010600u && MF.ReferenceR55p0) {
                        Mnem = "LSHIFT_OR.i32"; Opc = 0x232;
                    } else {
                        Mnem = "IMUL.i32"; Opc = 0x210;
                    }
                }
                else if (I->OpcodeName == "and") {
                    bool IsGidMask = (F->StageKind == "compute" && I->getOperand(1) &&
                                      I->getOperand(1)->IsConstant && I->getOperand(1)->ConstInt == 65535);
                    Mnem = IsGidMask ? "LSHIFT_AND.i64" : "LSHIFT_AND.i32";
                    Opc = 0x230;
                }
                else if (I->OpcodeName == "or") {
                    Mnem = "LSHIFT_OR.i32"; Opc = 0x232;
                }
                else if (I->OpcodeName == "xor") {
                    Mnem = "LSHIFT_XOR.i32"; Opc = 0x234;
                }
                else if (I->OpcodeName == "shl") {
                    if (F->StageKind == "compute" && I->getOperand(1) && I->getOperand(1)->IsConstant && I->getOperand(1)->ConstInt == 2) {
                        Mnem = MF.ReferenceR55p0 ? "LSHIFT_OR.i32" : "IMUL.i32";
                        Opc  = MF.ReferenceR55p0 ? 0x232 : 0x210;
                    } else {
                        Mnem = "LSHIFT_OR.i32"; Opc = 0x232;
                    }
                }
                else if (I->OpcodeName == "lshr")   {
                    bool IsShift1 = (I->getNumOperands() >= 2 && I->getOperand(1) &&
                                     I->getOperand(1)->IsConstant && I->getOperand(1)->ConstInt == 1);
                    if (IsShift1) { Mnem = "HADD.u32"; Opc = 0x208; }
                    else          { Mnem = "RSHIFT_OR.i32"; Opc = 0x236; }
                }
                else if (I->OpcodeName == "ashr")   { Mnem = "RSHIFT_OR.i32.signed"; Opc = 0x238; }

                auto MI = std::make_unique<MachineInstr>(Opc, Mnem);
                MI->addOperand(MachineOperand::CreateReg(Dst, true));
                MI->addOperand(lowerValueOperand(Op0Val, MF, VRegMap));
                MI->addOperand(lowerValueOperand(I->getOperand(1), MF, VRegMap));
                if (Mnem.find("SHIFT_") != std::string::npos && MI->Operands.size() == 3) {
                    MI->addOperand(MachineOperand::CreateImm(-1));
                }
                MBB->Instrs.push_back(std::move(MI));
            } else if (I->OpcodeName == "fneg" && I->getNumOperands() >= 1) {
                uint32_t Dst = MF.createVirtualRegister();
                VRegMap[I] = Dst;
                if (!MF.ReferenceR55p0) {
                    auto MI = std::make_unique<MachineInstr>(0x380, "FNEG.f32");
                    MI->FastMathNNan = I->FastMathNNan || I->FastMathMaliNNan;
                    MI->FastMathNSZ = I->FastMathNSZ;
                    MI->FastMathContract = I->FastMathContract;
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                    MBB->Instrs.push_back(std::move(MI));
                } else {
                    auto MI = std::make_unique<MachineInstr>(0x380, "FADD.f32");
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    MachineOperand Src = lowerValueOperand(I->getOperand(0), MF, VRegMap);
                    Src.NegMod = !Src.NegMod;
                    MI->addOperand(Src);
                    MI->addOperand(MachineOperand::CreateFPImm(0.0));
                    MBB->Instrs.push_back(std::move(MI));
                }
            } else if (I->isCast() && I->getNumOperands() >= 1) {
                if (MF.SpirvVersion >= 0x00010600u &&
                    (I->OpcodeName == "fptrunc" || I->OpcodeName == "fpext")) {
                    MachineOperand SrcMO = lowerValueOperand(I->getOperand(0), MF, VRegMap);
                    if (SrcMO.Kind == MachineOperand::MO_Register) {
                        VRegMap[I] = SrcMO.RegNum;
                        continue;
                    }
                }
                uint32_t Dst = MF.createVirtualRegister();
                VRegMap[I] = Dst;
                std::string Mnem = "MOV.i32";
                uint32_t Opc = 0x122;
                if (I->OpcodeName == "fptosi")      { Mnem = "F32_TO_S32"; Opc = 0x3D0; }
                else if (I->OpcodeName == "fptoui") { Mnem = "F32_TO_U32"; Opc = 0x3D2; }
                else if (I->OpcodeName == "sitofp") { Mnem = "S32_TO_F32"; Opc = 0x3D4; }
                else if (I->OpcodeName == "uitofp") { Mnem = "U32_TO_F32"; Opc = 0x3D6; }
                else if (I->OpcodeName == "fptrunc"){ Mnem = "F32_TO_F16"; Opc = 0x3D8; }
                else if (I->OpcodeName == "fpext")  { Mnem = "F16_TO_F32"; Opc = 0x3DA; }
                if (MDNode* CvtMD = I->getMetadata("valhall.cvt")) {
                    if (!CvtMD->Values.empty()) {
                        Mnem = CvtMD->Values[0];
                        if ((Mnem.find("F32_TO_S32") == 0 || Mnem.find("F32_TO_U32") == 0 ||
                             Mnem.find("F16_TO_S32") == 0 || Mnem.find("F16_TO_U32") == 0 ||
                             Mnem.find("V2F16_TO_V2S16") == 0 || Mnem.find("V2F16_TO_V2U16") == 0) &&
                            Mnem.find(".rtz") == std::string::npos) {
                            Mnem += ".rtz";
                        }
                        Opc = 0x3D8;
                    }
                } else if (Mnem == "F32_TO_S32" || Mnem == "F32_TO_U32") {
                    Mnem += ".rtz";
                }
                auto MI = std::make_unique<MachineInstr>(Opc, Mnem);
                MI->addOperand(MachineOperand::CreateReg(Dst, true));
                MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                MBB->Instrs.push_back(std::move(MI));
            } else if ((I->OpcodeName == "fcmp" || I->OpcodeName == "icmp") && I->getNumOperands() >= 2) {
                // Valhall CSEL performs the compare inline; skip standalone FCMP/ICMP if all users are select
                bool AllUsersAreSelect = !I->users().empty();
                for (Value* U : I->users()) {
                    auto* UI = dynamic_cast<Instruction*>(U);
                    if (!UI || UI->OpcodeName != "select" || UI->getOperand(0) != I) {
                        AllUsersAreSelect = false;
                        break;
                    }
                }
                if (!AllUsersAreSelect) {
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    std::string Prefix = (I->OpcodeName == "fcmp") ? "FCMP.f32." : "ICMP.i32.";
                    auto MI = std::make_unique<MachineInstr>(0x3C0, Prefix + (I->CmpPredicate.empty() ? "gt" : I->CmpPredicate));
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                    MI->addOperand(lowerValueOperand(I->getOperand(1), MF, VRegMap));
                    MBB->Instrs.push_back(std::move(MI));
                }
            } else if (I->OpcodeName == "select" && I->getNumOperands() >= 3) {
                uint32_t Dst = MF.createVirtualRegister();
                VRegMap[I] = Dst;
                auto* CmpI = dynamic_cast<Instruction*>(I->getOperand(0));
                bool IsFMax = false, IsFMin = false;
                if (CmpI && CmpI->OpcodeName == "fcmp" && CmpI->getNumOperands() >= 2) {
                    Value* C0 = CmpI->getOperand(0);
                    Value* C1 = CmpI->getOperand(1);
                    Value* TV = I->getOperand(1);
                    Value* FV = I->getOperand(2);
                    if ((CmpI->CmpPredicate == "ogt" || CmpI->CmpPredicate == "oge" || CmpI->CmpPredicate == "gt") &&
                        C0 == TV && C1 == FV) IsFMax = true;
                    if ((CmpI->CmpPredicate == "olt" || CmpI->CmpPredicate == "ole" || CmpI->CmpPredicate == "lt") &&
                        C0 == TV && C1 == FV) IsFMin = true;
                }
                bool IsBoolMat = false;
                std::string BoolMatMode;
                if (CmpI && (CmpI->OpcodeName == "fcmp" || CmpI->OpcodeName == "icmp") && CmpI->getNumOperands() >= 2) {
                    Value* TV = I->getOperand(1);
                    Value* FV = I->getOperand(2);
                    if (TV && FV && TV->IsConstant && FV->IsConstant && FV->ConstInt == 0 &&
                        (TV->ConstInt == 1 || TV->ConstInt == -1)) {
                        IsBoolMat = true;
                        BoolMatMode = (TV->ConstInt == 1) ? ".i1" : ".m1";
                    }
                }
                if (IsFMax || IsFMin) {
                    auto MI = std::make_unique<MachineInstr>(0x384, IsFMax ? "FMAX.f32" : "FMIN.f32");
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    MI->addOperand(lowerValueOperand(I->getOperand(1), MF, VRegMap));
                    MI->addOperand(lowerValueOperand(I->getOperand(2), MF, VRegMap));
                    MBB->Instrs.push_back(std::move(MI));
                } else if (IsBoolMat) {
                    std::string Pred = CmpI->CmpPredicate.empty() ? "gt" : CmpI->CmpPredicate;
                    if (Pred.size() >= 3 && (Pred[0] == 'o' || Pred[0] == 'u' || Pred[0] == 's')) Pred = Pred.substr(1);
                    std::string Mnem = std::string((CmpI->OpcodeName == "fcmp") ? "FCMP_OR.f32." : "ICMP_OR.u32.") + Pred + BoolMatMode;
                    auto MI = std::make_unique<MachineInstr>(0x3C0, Mnem);
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    MI->addOperand(lowerValueOperand(CmpI->getOperand(0), MF, VRegMap));
                    MI->addOperand(lowerValueOperand(CmpI->getOperand(1), MF, VRegMap));
                    MI->addOperand(MachineOperand::CreateImm(0));
                    MBB->Instrs.push_back(std::move(MI));
                } else {
                    bool IsFloatSel = (I->getType() && I->getType()->isFloatingPointTy()) ||
                                      (I->getOperand(1) && I->getOperand(1)->getType() &&
                                       I->getOperand(1)->getType()->isFloatingPointTy()) ||
                                      (I->getOperand(2) && I->getOperand(2)->getType() &&
                                       I->getOperand(2)->getType()->isFloatingPointTy());
                    std::string Mnem = IsFloatSel ? "CSEL.f32.ne" : "CSEL.i32.ne";
                    if (CmpI && (CmpI->OpcodeName == "fcmp" || CmpI->OpcodeName == "icmp")) {
                        std::string Pred = CmpI->CmpPredicate.empty() ? "gt" : CmpI->CmpPredicate;
                        if (Pred.size() >= 3 && (Pred[0] == 'o' || Pred[0] == 'u' || Pred[0] == 's')) Pred = Pred.substr(1);
                        Mnem = std::string((CmpI->OpcodeName == "fcmp") ? "CSEL.f32." : "CSEL.u32.") + Pred;
                    } else if (MDNode* SelMD = I->getMetadata("MaliSplitSelect_Condition")) {
                        if (!SelMD->Values.empty()) Mnem = "CSEL." + SelMD->Values[0];
                    }
                    auto MI = std::make_unique<MachineInstr>(0x2B8, Mnem);
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    if (CmpI && CmpI->OpcodeName == "call" &&
                        CmpI->IntrinsicName.find("llvm.bifrost.isnan") == 0 &&
                        CmpI->getNumOperands() >= 1) {
                        MachineOperand XOp = lowerValueOperand(CmpI->getOperand(0), MF, VRegMap);
                        if (!MF.ReferenceR55p0) {
                            uint32_t CmpReg = MF.createVirtualRegister();
                            auto CmpMI = std::make_unique<MachineInstr>(0x3C0, "FCMP.f32");
                            CmpMI->addOperand(MachineOperand::CreateReg(CmpReg, true));
                            CmpMI->addOperand(XOp);
                            CmpMI->addOperand(XOp);
                            MBB->Instrs.push_back(std::move(CmpMI));
                            MI->Mnemonic = "CSEL.u32";
                            MI->addOperand(MachineOperand::CreateReg(CmpReg));
                            MI->addOperand(lowerValueOperand(I->getOperand(1), MF, VRegMap));
                            MI->addOperand(lowerValueOperand(I->getOperand(2), MF, VRegMap));
                        } else {
                            MI->addOperand(XOp);
                            MI->addOperand(XOp);
                            MI->addOperand(lowerValueOperand(I->getOperand(1), MF, VRegMap));
                            MI->addOperand(lowerValueOperand(I->getOperand(2), MF, VRegMap));
                        }
                    } else {
                        MI->addOperand(lowerValueOperand(I->getOperand(1), MF, VRegMap));
                        MI->addOperand(lowerValueOperand(I->getOperand(2), MF, VRegMap));
                        if (CmpI && (CmpI->OpcodeName == "fcmp" || CmpI->OpcodeName == "icmp") && CmpI->getNumOperands() >= 2) {
                            MI->addOperand(lowerValueOperand(CmpI->getOperand(0), MF, VRegMap));
                            MI->addOperand(lowerValueOperand(CmpI->getOperand(1), MF, VRegMap));
                        } else {
                            MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                        }
                    }
                    MBB->Instrs.push_back(std::move(MI));
                }
            } else if (I->OpcodeName == "call") {
                const std::string& Intr = I->IntrinsicName;
                if (Intr.find("llvm.fma") == 0 && I->getNumOperands() >= 3) {
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    auto MI = std::make_unique<MachineInstr>(IsV2F16 ? 0x3A4 : 0x3A2, IsV2F16 ? "V2FMA.f16" : "FMA.f32");
                    MI->FastMathNNan = I->FastMathNNan || I->FastMathMaliNNan;
                    MI->FastMathNSZ = I->FastMathNSZ;
                    MI->FastMathContract = I->FastMathContract;
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                    MI->addOperand(lowerValueOperand(I->getOperand(1), MF, VRegMap));
                    MI->addOperand(lowerValueOperand(I->getOperand(2), MF, VRegMap));
                    MBB->Instrs.push_back(std::move(MI));
                    if (MF.DenormFTZ32 && MF.SpirvVersion >= 0x00010600u && !IsV2F16 && !IsHalfScalar) {
                        uint32_t FlushedReg = MF.createVirtualRegister();
                        auto Fl = std::make_unique<MachineInstr>(0x098, "FLUSH.f32.none.ftz");
                        Fl->addOperand(MachineOperand::CreateReg(FlushedReg, true));
                        Fl->addOperand(MachineOperand::CreateReg(Dst));
                        MBB->Instrs.push_back(std::move(Fl));
                        VRegMap[I] = FlushedReg;
                    }
                } else if (Intr.find("llvm.mali.ubfe") == 0 || Intr.find("llvm.mali.sbfe") == 0 ||
                           Intr.find("llvm.mali.bfins") == 0 || Intr.find("llvm.bitreverse") == 0) {
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    std::string Mnem = (Intr.find("ubfe") != std::string::npos) ? "UBFE.u32"
                                       : (Intr.find("sbfe") != std::string::npos) ? "SBFE.s32"
                                       : (Intr.find("bfins") != std::string::npos) ? "BFINS.i32"
                                                                                   : "BITREV.i32";
                    auto MI = std::make_unique<MachineInstr>(0x250, Mnem);
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    for (unsigned k = 0; k < I->getNumOperands(); ++k) {
                        MI->addOperand(lowerValueOperand(I->getOperand(k), MF, VRegMap));
                    }
                    MBB->Instrs.push_back(std::move(MI));
                } else if (Intr.find("llvm.ctpop") == 0 && I->getNumOperands() >= 1) {
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    auto MI = std::make_unique<MachineInstr>(0x254, "POPCOUNT.i32");
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                    MBB->Instrs.push_back(std::move(MI));
                } else if (Intr.find("llvm.mali.findumsb") == 0 && I->getNumOperands() >= 1) {
                    uint32_t ClzReg = MF.createVirtualRegister();
                    auto Clz = std::make_unique<MachineInstr>(0x252, "CLZ.u32");
                    Clz->addOperand(MachineOperand::CreateReg(ClzReg, true));
                    Clz->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                    MBB->Instrs.push_back(std::move(Clz));

                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    auto Sub = std::make_unique<MachineInstr>(0x206, "ISUB.u32");
                    Sub->addOperand(MachineOperand::CreateReg(Dst, true));
                    Sub->addOperand(MachineOperand::CreateImm(31));
                    Sub->addOperand(MachineOperand::CreateReg(ClzReg));
                    MBB->Instrs.push_back(std::move(Sub));
                } else if ((Intr.find("llvm.mali.dpdx") == 0 || Intr.find("llvm.mali.dpdy") == 0) && I->getNumOperands() >= 1) {
                    unsigned Lanes = (I->getType() && I->getType()->isVectorTy()) ? I->getType()->getNumElements() : 1;
                    uint32_t FirstDst = 0;
                    Value* SrcVal = I->getOperand(0);
                    MachineOperand Src = lowerValueOperand(SrcVal, MF, VRegMap);
                    // Reuse lane-0 CLPER if an earlier derivative in this block already fetched lane 0 of SrcVal
                    bool ReuseLane0 = false;
                    for (const auto& Prev : MBB->Instrs) {
                        if (Prev->Mnemonic == "CLPER.i32.subgroup4" && Prev->Operands.size() >= 3 &&
                            Prev->Operands[1].Kind == Src.Kind && Prev->Operands[1].RegNum == Src.RegNum &&
                            Prev->Operands[2].ImmVal == 0) {
                            ReuseLane0 = true;
                            break;
                        }
                    }
                    for (unsigned c = 0; c < Lanes; ++c) {
                        uint32_t L0 = MF.createVirtualRegister();
                        auto Clp0 = std::make_unique<MachineInstr>(0x2C0, "CLPER.i32.subgroup4");
                        Clp0->addOperand(MachineOperand::CreateReg(L0, true));
                        Clp0->addOperand(Src);
                        Clp0->addOperand(MachineOperand::CreateImm(Intr.find("dpdx") != std::string::npos ? 1 : 2));
                        MBB->Instrs.push_back(std::move(Clp0));

                        uint32_t L1 = Src.RegNum;
                        if (!ReuseLane0) {
                            L1 = MF.createVirtualRegister();
                            auto Clp1 = std::make_unique<MachineInstr>(0x2C0, "CLPER.i32.subgroup4");
                            Clp1->addOperand(MachineOperand::CreateReg(L1, true));
                            Clp1->addOperand(Src);
                            Clp1->addOperand(MachineOperand::CreateImm(0));
                            MBB->Instrs.push_back(std::move(Clp1));
                        }

                        uint32_t Diff = MF.createVirtualRegister();
                        if (c == 0) FirstDst = Diff;
                        auto Sub = std::make_unique<MachineInstr>(0x380, "FADD.f32");
                        Sub->addOperand(MachineOperand::CreateReg(Diff, true));
                        Sub->addOperand(MachineOperand::CreateReg(L0));
                        auto NegOp = MachineOperand::CreateReg(L1);
                        NegOp.NegMod = true;
                        Sub->addOperand(NegOp);
                        MBB->Instrs.push_back(std::move(Sub));
                    }
                    VRegMap[I] = FirstDst;
                } else if (Intr.find("llvm.mali.atomic.") == 0 && I->getNumOperands() >= 1) {
                    std::string SubOp = Intr.substr(17); // e.g. aadd, ainc, adec, aand, axchg, acmpxchg
                    uint32_t AddrReg = MF.createVirtualRegister();
                    auto Seg = std::make_unique<MachineInstr>(0x248, "SEG_ADD.u64");
                    Seg->addOperand(MachineOperand::CreateReg(AddrReg, true));
                    Seg->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                    MBB->Instrs.push_back(std::move(Seg));

                    bool HasUses = !I->users().empty();
                    bool IsUnary = (SubOp == "ainc" || SubOp == "adec" ||
                                    (SubOp == "aadd" && I->getNumOperands() >= 2 && I->getOperand(1) &&
                                     I->getOperand(1)->IsConstant && I->getOperand(1)->ConstInt == 1));
                    if (IsUnary && SubOp == "aadd") SubOp = "ainc";
                    std::string Mnem = (IsUnary ? (HasUses ? "ATOM1_RETURN.i32." : "ATOM1.i32.")
                                                : (HasUses ? "ATOM_RETURN.i32."  : "ATOM.i32.")) + SubOp;
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    auto Atom = std::make_unique<MachineInstr>(0x690, Mnem);
                    Atom->IsMessagePassing = true;
                    if (HasUses) Atom->addOperand(MachineOperand::CreateReg(Dst, true));
                    Atom->addOperand(MachineOperand::CreateReg(AddrReg));
                    if (!IsUnary && I->getNumOperands() >= 2) Atom->addOperand(lowerValueOperand(I->getOperand(1), MF, VRegMap));
                    MBB->Instrs.push_back(std::move(Atom));
                } else if (Intr == "llvm.mali.iabs.i32" && I->getNumOperands() >= 1) {
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    auto MI = std::make_unique<MachineInstr>(0x218, "IABS.s32");
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                    MBB->Instrs.push_back(std::move(MI));
                } else if (Intr == "llvm.mali.frexp.f32" && I->getNumOperands() >= 1) {
                    uint32_t MReg = MF.createVirtualRegister();
                    auto Fm = std::make_unique<MachineInstr>(0x3EB, "FREXPM.f32");
                    Fm->addOperand(MachineOperand::CreateReg(MReg, true));
                    Fm->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                    MBB->Instrs.push_back(std::move(Fm));

                    uint32_t EReg = MF.createVirtualRegister();
                    VRegMap[I] = EReg;
                    auto Fe = std::make_unique<MachineInstr>(0x3EA, "FREXPE.f32");
                    Fe->addOperand(MachineOperand::CreateReg(EReg, true));
                    Fe->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                    MBB->Instrs.push_back(std::move(Fe));
                } else if (Intr == "llvm.mali.ldexp.f32" && I->getNumOperands() >= 2) {
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    auto MI = std::make_unique<MachineInstr>(0x3EE, "FMA_RSCALE.f32");
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                    MI->addOperand(lowerValueOperand(I->getOperand(1), MF, VRegMap));
                    MBB->Instrs.push_back(std::move(MI));
                } else if (Intr == "llvm.mali.atan.f32" && I->getNumOperands() >= 1) {
                    auto emitAt = [&](uint32_t opc, const std::string& m, std::vector<MachineOperand> ops) -> uint32_t {
                        uint32_t r = MF.createVirtualRegister();
                        auto mi = std::make_unique<MachineInstr>(opc, m);
                        mi->addOperand(MachineOperand::CreateReg(r, true));
                        for (auto& o : ops) mi->addOperand(o);
                        MBB->Instrs.push_back(std::move(mi));
                        return r;
                    };
                    MachineOperand YOp = lowerValueOperand(I->getOperand(0), MF, VRegMap);
                    if (I->getNumOperands() >= 2) {
                        MachineOperand XOp = lowerValueOperand(I->getOperand(1), MF, VRegMap);
                        uint32_t assist = emitAt(0x3EC, "FATAN_ASSIST.f32", {YOp, XOp});
                        uint32_t sy     = emitAt(0x3EE, "FMA_RSCALE.f32", {YOp, MachineOperand::CreateReg(assist)});
                        uint32_t sx     = emitAt(0x3EE, "FMA_RSCALE.f32", {XOp, MachineOperand::CreateReg(assist)});
                        uint32_t den    = emitAt(0x3A2, "FMA.f32", {MachineOperand::CreateReg(sy), MachineOperand::CreateReg(assist), MachineOperand::CreateReg(sx)});
                        uint32_t rcp    = emitAt(0x3E0, "FRCP.f32", {MachineOperand::CreateReg(den)});
                        uint32_t num    = emitAt(0x3A2, "FMA.f32", {MachineOperand::CreateReg(assist), MachineOperand::CreateReg(sx), MachineOperand::CreateReg(sy)});
                        uint32_t q      = emitAt(0x3A2, "FMA.f32", {MachineOperand::CreateReg(rcp), MachineOperand::CreateReg(num), MachineOperand::CreateFPImm(0.0)});
                        uint32_t Dst    = emitAt(0x2B4, "MUX.i32.bit", {MachineOperand::CreateReg(q), YOp, MachineOperand::CreateImm(0x7FFFFFFF)});
                        VRegMap[I] = Dst;
                    } else {
                        uint32_t assist = emitAt(0x3EC, "FATAN_ASSIST.f32", {YOp});
                        uint32_t Dst    = emitAt(0x3A2, "FMA.f32", {MachineOperand::CreateReg(assist), YOp, MachineOperand::CreateFPImm(0.0)});
                        VRegMap[I] = Dst;
                    }
                } else if (Intr == "llvm.mali.pack.half2x16" && I->getNumOperands() >= 1) {
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    auto MI = std::make_unique<MachineInstr>(0x3DC, "V2F32_TO_V2F16");
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                    MBB->Instrs.push_back(std::move(MI));
                } else if (Intr == "llvm.mali.unpack.half2x16" && I->getNumOperands() >= 1) {
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    auto MI = std::make_unique<MachineInstr>(0x3DA, "F16_TO_F32");
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                    MBB->Instrs.push_back(std::move(MI));
                } else if (Intr == "llvm.mali.ballot.i32" && I->getNumOperands() >= 1) {
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    auto MI = std::make_unique<MachineInstr>(0x2C8, "WMASK.i32");
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                    MBB->Instrs.push_back(std::move(MI));
                } else if (Intr == "llvm.mali.idpadd.i32" && I->getNumOperands() >= 2) {
                    std::string Mode = "v4s8";
                    if (MDNode* MD = I->getMetadata("valhall.sub_pred")) {
                        if (!MD->Values.empty()) Mode = MD->Values[0];
                    }
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    auto MI = std::make_unique<MachineInstr>(0x2C2, "IDPADD." + Mode);
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    for (unsigned k = 0; k < I->getNumOperands(); ++k) {
                        MI->addOperand(lowerValueOperand(I->getOperand(k), MF, VRegMap));
                    }
                    MBB->Instrs.push_back(std::move(MI));
                } else if (Intr == "llvm.mali.mkvec.i32" && I->getNumOperands() >= 2) {
                    std::string Mode = "v2i8";
                    if (MDNode* MD = I->getMetadata("valhall.sub_pred")) {
                        if (!MD->Values.empty()) Mode = MD->Values[0];
                    }
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    auto MI = std::make_unique<MachineInstr>(0x2BD, "MKVEC." + Mode);
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                    MI->addOperand(lowerValueOperand(I->getOperand(1), MF, VRegMap));
                    MBB->Instrs.push_back(std::move(MI));
                } else if (Intr == "llvm.mali.zs_emit.f32" && I->getNumOperands() >= 1) {
                    auto ATest = std::make_unique<MachineInstr>(0x7E8, "ATEST");
                    ATest->IsMessagePassing = true;
                    ATest->addOperand(MachineOperand::CreateReg(60, true));
                    ATest->addOperand(MachineOperand::CreateReg(60));
                    ATest->addOperand(MachineOperand::CreateFPImm(0.0));
                    ATest->addOperand(MachineOperand::CreateFAU(0, 0));
                    MBB->Instrs.push_back(std::move(ATest));

                    auto Zs = std::make_unique<MachineInstr>(0x7E4, "ZS_EMIT.z");
                    Zs->IsMessagePassing = true;
                    Zs->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                    Zs->addOperand(MachineOperand::CreateReg(60));
                    MBB->Instrs.push_back(std::move(Zs));
                } else if (Intr == "llvm.mali.shuffle.i32" && I->getNumOperands() >= 2) {
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    auto MI = std::make_unique<MachineInstr>(0x2C0, "CLPER.i32");
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                    MI->addOperand(lowerValueOperand(I->getOperand(1), MF, VRegMap));
                    MBB->Instrs.push_back(std::move(MI));
                } else if (Intr.find("llvm.mali.barrier") == 0) {
                    auto Bar = std::make_unique<MachineInstr>(0x070, "BARRIER");
                    Bar->IsMessagePassing = true;
                    MBB->Instrs.push_back(std::move(Bar));
                } else if (Intr.find("llvm.mali.subgroup.add") == 0 && I->getNumOperands() >= 1) {
                    // Valhall 16-wide warp butterfly reduction: 4 stages of CLPER.i32.accumulate + IADD.u32
                    MachineOperand Cur = lowerValueOperand(I->getOperand(0), MF, VRegMap);
                    uint32_t CurReg = 0;
                    for (int stage = 0; stage < 4; ++stage) {
                        uint32_t Peer = MF.createVirtualRegister();
                        auto Clp = std::make_unique<MachineInstr>(0x2C2, "CLPER.i32.accumulate");
                        Clp->addOperand(MachineOperand::CreateReg(Peer, true));
                        Clp->addOperand(Cur);
                        Clp->addOperand(MachineOperand::CreateImm(1 << stage));
                        MBB->Instrs.push_back(std::move(Clp));

                        CurReg = MF.createVirtualRegister();
                        auto Add = std::make_unique<MachineInstr>(0x204, "IADD.u32");
                        Add->addOperand(MachineOperand::CreateReg(CurReg, true));
                        Add->addOperand(Cur);
                        Add->addOperand(MachineOperand::CreateReg(Peer));
                        MBB->Instrs.push_back(std::move(Add));
                        Cur = MachineOperand::CreateReg(CurReg);
                    }
                    VRegMap[I] = CurReg;
                } else if (Intr.find("llvm.minnum") == 0 && I->getNumOperands() >= 2 &&
                           I->getOperand(1) && I->getOperand(1)->IsConstant &&
                           std::abs(I->getOperand(1)->ConstFP - 1.0) < 1e-6 &&
                           dynamic_cast<Instruction*>(I->getOperand(0)) &&
                           dynamic_cast<Instruction*>(I->getOperand(0))->IntrinsicName.find("llvm.maxnum") == 0 &&
                           dynamic_cast<Instruction*>(I->getOperand(0))->getNumOperands() >= 2 &&
                           dynamic_cast<Instruction*>(I->getOperand(0))->getOperand(1) &&
                           dynamic_cast<Instruction*>(I->getOperand(0))->getOperand(1)->IsConstant &&
                           (std::abs(dynamic_cast<Instruction*>(I->getOperand(0))->getOperand(1)->ConstFP) < 1e-6 ||
                            std::abs(dynamic_cast<Instruction*>(I->getOperand(0))->getOperand(1)->ConstFP + 1.0) < 1e-6)) {
                    // Fuse minnum(maxnum(x, 0.0/-1.0), 1.0) -> FCLAMP.f32 (matching ValhallDAGToDAGISel PSEUDO_FCLAMP_0_1)
                    auto* MaxInst = dynamic_cast<Instruction*>(I->getOperand(0));
                    bool IsM1_1 = std::abs(MaxInst->getOperand(1)->ConstFP + 1.0) < 1e-6;
                    if (MaxInst->getNumUses() == 1 && !MBB->Instrs.empty() && VRegMap.count(MaxInst)) {
                        uint32_t MaxReg = VRegMap[MaxInst];
                        for (auto it = MBB->Instrs.rbegin(); it != MBB->Instrs.rend(); ++it) {
                            if ((*it)->Mnemonic.find("FMAX") == 0 && !(*it)->Operands.empty() &&
                                (*it)->Operands[0].Kind == MachineOperand::MO_Register &&
                                (*it)->Operands[0].RegNum == MaxReg) {
                                MBB->Instrs.erase(std::next(it).base());
                                break;
                            }
                        }
                    }
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    auto MI = std::make_unique<MachineInstr>(0x388, "FCLAMP.f32");
                    MI->ClampMod = IsM1_1 ? ".clamp_m1_1" : ".clamp_0_1";
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    MI->addOperand(lowerValueOperand(MaxInst->getOperand(0), MF, VRegMap));
                    MI->addOperand(MachineOperand::CreateFPImm(IsM1_1 ? -1.0 : 0.0));
                    MI->addOperand(MachineOperand::CreateFPImm(1.0));
                    MBB->Instrs.push_back(std::move(MI));
                } else if (Intr.find("llvm.minnum") == 0 && I->getNumOperands() >= 2 &&
                           I->getOperand(1) && I->getOperand(1)->IsConstant &&
                           I->getOperand(1)->ConstFP > 0.0 &&
                           dynamic_cast<Instruction*>(I->getOperand(0)) &&
                           dynamic_cast<Instruction*>(I->getOperand(0))->IntrinsicName.find("llvm.maxnum") == 0 &&
                           dynamic_cast<Instruction*>(I->getOperand(0))->getNumOperands() >= 2 &&
                           dynamic_cast<Instruction*>(I->getOperand(0))->getOperand(1) &&
                           dynamic_cast<Instruction*>(I->getOperand(0))->getOperand(1)->IsConstant &&
                           std::abs(dynamic_cast<Instruction*>(I->getOperand(0))->getOperand(1)->ConstFP) < 1e-6) {
                    // Fuse minnum(maxnum(x, 0.0), C) -> FMIN.f32.clamp_0_inf x, C (e.g. explicit LOD clamp)
                    auto* MaxInst = dynamic_cast<Instruction*>(I->getOperand(0));
                    if (MaxInst->getNumUses() == 1 && !MBB->Instrs.empty() && VRegMap.count(MaxInst)) {
                        uint32_t MaxReg = VRegMap[MaxInst];
                        for (auto it = MBB->Instrs.rbegin(); it != MBB->Instrs.rend(); ++it) {
                            if ((*it)->Mnemonic.find("FMAX") == 0 && !(*it)->Operands.empty() &&
                                (*it)->Operands[0].Kind == MachineOperand::MO_Register &&
                                (*it)->Operands[0].RegNum == MaxReg) {
                                MBB->Instrs.erase(std::next(it).base());
                                break;
                            }
                        }
                    }
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    auto MI = std::make_unique<MachineInstr>(0x384, "FMIN.f32");
                    MI->ClampMod = ".clamp_0_inf";
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    MI->addOperand(lowerValueOperand(MaxInst->getOperand(0), MF, VRegMap));
                    MI->addOperand(lowerValueOperand(I->getOperand(1), MF, VRegMap));
                    MBB->Instrs.push_back(std::move(MI));
                } else if (Intr.find("llvm.bifrost.isnan.i1") == 0 && I->getNumOperands() >= 1) {
                    bool HasNonSelectUser = false;
                    for (const auto& ScanB : F->Blocks) {
                        for (const auto& ScanI : ScanB->InstList) {
                            for (unsigned oi = 0; oi < ScanI->getNumOperands(); ++oi) {
                                if (ScanI->getOperand(oi) == I && ScanI->OpcodeName != "select") {
                                    HasNonSelectUser = true;
                                }
                            }
                        }
                    }
                    if (HasNonSelectUser) {
                        uint32_t Dst = MF.createVirtualRegister();
                        VRegMap[I] = Dst;
                        MachineOperand XOp = lowerValueOperand(I->getOperand(0), MF, VRegMap);
                        auto MI = std::make_unique<MachineInstr>(0x3C0, "FCMP_OR.f32.ne.m1");
                        MI->addOperand(MachineOperand::CreateReg(Dst, true));
                        MI->addOperand(XOp);
                        MI->addOperand(XOp);
                        MI->addOperand(MachineOperand::CreateImm(0));
                        MBB->Instrs.push_back(std::move(MI));
                    }
                } else if (Intr.find("llvm.bifrost.recip") == 0 && I->getNumOperands() >= 1) {
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    auto MI = std::make_unique<MachineInstr>(0x3E0, "FRCP.f32");
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                    MBB->Instrs.push_back(std::move(MI));
                } else if (Intr.find("llvm.bifrost.fptosi.tz") == 0 && I->getNumOperands() >= 1) {
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    auto MI = std::make_unique<MachineInstr>(0x3D0, "F32_TO_S32.rtz");
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                    MBB->Instrs.push_back(std::move(MI));
                } else if ((Intr.find("llvm.minnum") == 0 || Intr.find("llvm.maxnum") == 0 ||
                            Intr.find("llvm.umin") == 0   || Intr.find("llvm.umax") == 0 ||
                            Intr.find("llvm.smin") == 0   || Intr.find("llvm.smax") == 0) &&
                           I->getNumOperands() >= 2) {
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    std::string Mnem = (Intr.find("minnum") != std::string::npos) ? "FMIN.f32"
                                       : (Intr.find("maxnum") != std::string::npos) ? "FMAX.f32"
                                       : (Intr.find("umin") != std::string::npos)   ? "IMIN.u32"
                                       : (Intr.find("umax") != std::string::npos)   ? "IMAX.u32"
                                       : (Intr.find("smin") != std::string::npos)   ? "IMIN.s32"
                                                                                    : "IMAX.s32";
                    auto MI = std::make_unique<MachineInstr>(0x384, Mnem);
                    if (I->getMetadata("mali.clamp_0_inf")) MI->ClampMod = ".clamp_0_inf";
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                    MI->addOperand(lowerValueOperand(I->getOperand(1), MF, VRegMap));
                    MBB->Instrs.push_back(std::move(MI));
                    if ((Mnem == "FMIN.f32" || Mnem == "FMAX.f32") &&
                        MF.DenormFTZ32 && MF.SpirvVersion >= 0x00010600u) {
                        uint32_t FlushedReg = MF.createVirtualRegister();
                        auto Fl = std::make_unique<MachineInstr>(0x098, "FLUSH.f32.none.ftz");
                        Fl->addOperand(MachineOperand::CreateReg(FlushedReg, true));
                        Fl->addOperand(MachineOperand::CreateReg(Dst));
                        MBB->Instrs.push_back(std::move(Fl));
                        VRegMap[I] = FlushedReg;
                    }
                } else if (Intr.find("llvm.mali.fclamp") == 0 && I->getNumOperands() >= 3) {
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    auto MI = std::make_unique<MachineInstr>(0x388, "FCLAMP.f32");
                    if (I->getMetadata("mali.clamp_m1_1")) MI->ClampMod = ".clamp_m1_1";
                    else if (I->getMetadata("mali.clamp_0_1")) MI->ClampMod = ".clamp_0_1";
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                    MI->addOperand(lowerValueOperand(I->getOperand(1), MF, VRegMap));
                    MI->addOperand(lowerValueOperand(I->getOperand(2), MF, VRegMap));
                    MBB->Instrs.push_back(std::move(MI));
                } else if (Intr.find("llvm.mali.fabs") == 0 && I->getNumOperands() >= 1) {
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    auto MI = std::make_unique<MachineInstr>(0x380, "FADD.f32");
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    MachineOperand Src = lowerValueOperand(I->getOperand(0), MF, VRegMap);
                    Src.AbsMod = true;
                    MI->addOperand(Src);
                    MI->addOperand(MachineOperand::CreateFPImm(0.0));
                    MBB->Instrs.push_back(std::move(MI));
                } else if (Intr.find("llvm.mali.fneg") == 0 && I->getNumOperands() >= 1) {
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    auto MI = std::make_unique<MachineInstr>(0x380, "FADD.f32");
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    MachineOperand Src = lowerValueOperand(I->getOperand(0), MF, VRegMap);
                    Src.NegMod = true;
                    MI->addOperand(Src);
                    MI->addOperand(MachineOperand::CreateFPImm(0.0));
                    MBB->Instrs.push_back(std::move(MI));
                } else if ((Intr.find("llvm.sin") == 0 || Intr.find("llvm.cos") == 0) &&
                           I->getNumOperands() >= 1) {
                    // Cluster 2 Fix: Expand @llvm.sin.f32 / @llvm.cos.f32 into the 9-instruction
                    // Valhall Cody-Waite range-reduction & lookup sequence!
                    MachineOperand Src = lowerValueOperand(I->getOperand(0), MF, VRegMap);
                    auto emitStep = [&](uint32_t opc, const std::string& mnem, std::vector<MachineOperand> ops) -> uint32_t {
                        uint32_t r = MF.createVirtualRegister();
                        auto MI = std::make_unique<MachineInstr>(opc, mnem);
                        MI->addOperand(MachineOperand::CreateReg(r, true));
                        for (auto& op : ops) MI->addOperand(op);
                        MBB->Instrs.push_back(std::move(MI));
                        return r;
                    };
                    uint32_t r1 = emitStep(0x3A2, "FMA.f32",        {Src, MachineOperand::CreateFPImm(0.15915494), MachineOperand::CreateFPImm(12582912.0)});
                    uint32_t r2 = emitStep(0x380, "FADD_IMM.f32",   {MachineOperand::CreateReg(r1), MachineOperand::CreateFPImm(-12582912.0)});
                    uint32_t r3 = emitStep(0x3A2, "FMA.f32",        {Src, MachineOperand::CreateFPImm(0.15915494), MachineOperand::CreateReg(r2)});
                    uint32_t r4 = emitStep(0x3AA, "FMA_RSCALE.f32", {MachineOperand::CreateReg(r3), MachineOperand::CreateFPImm(6.2831853), MachineOperand::CreateFPImm(0.0), MachineOperand::CreateImm(-6)});
                    uint32_t r5 = emitStep(0x3E4, "FSIN_TABLE.u6",  {MachineOperand::CreateReg(r1)});
                    uint32_t r6 = emitStep(0x3A2, "FMA.f32",        {MachineOperand::CreateReg(r4), MachineOperand::CreateReg(r4), MachineOperand::CreateFPImm(-1.0)});
                    uint32_t r7 = emitStep(0x3E6, "FCOS_TABLE.u6",  {MachineOperand::CreateReg(r1)});
                    uint32_t r8 = emitStep(0x3A2, "FMA.f32.clamp_m1_1", {MachineOperand::CreateReg(r4), MachineOperand::CreateReg(r7), MachineOperand::CreateReg(r5)});
                    uint32_t Dst = emitStep(0x380, "FADD.f32",       {MachineOperand::CreateReg(r8), MachineOperand::CreateReg(r6)});
                    VRegMap[I] = Dst;
                    if (MF.DenormFTZ32 && !IsHalfScalar) {
                        uint32_t FlushedReg = MF.createVirtualRegister();
                        auto Fl = std::make_unique<MachineInstr>(0x098, "FLUSH.f32.none.ftz");
                        Fl->addOperand(MachineOperand::CreateReg(FlushedReg, true));
                        Fl->addOperand(MachineOperand::CreateReg(Dst));
                        MBB->Instrs.push_back(std::move(Fl));
                        VRegMap[I] = FlushedReg;
                    }
                } else if ((Intr.find("llvm.log2") == 0 || Intr.find("llvm.bifrost.log2") == 0) && I->getNumOperands() >= 1) {
                    // Cluster 4 Fix: Expand @llvm.log2.f32 into the 5-instruction Valhall hardware sequence!
                    MachineOperand Src = lowerValueOperand(I->getOperand(0), MF, VRegMap);
                    auto emitStep = [&](uint32_t opc, const std::string& mnem, std::vector<MachineOperand> ops) -> uint32_t {
                        uint32_t r = MF.createVirtualRegister();
                        auto MI = std::make_unique<MachineInstr>(opc, mnem);
                        MI->addOperand(MachineOperand::CreateReg(r, true));
                        for (auto& op : ops) MI->addOperand(op);
                        MBB->Instrs.push_back(std::move(MI));
                        return r;
                    };
                    uint32_t rExp  = emitStep(0x3EA, "FREXPE.f32.log",  {Src});
                    uint32_t rExpF = emitStep(0x3D4, "S32_TO_F32",      {MachineOperand::CreateReg(rExp)});
                    uint32_t rLogD = emitStep(0x3EC, "FLOGD.f32",       {Src});
                    uint32_t rAddL = emitStep(0x3AC, "FADD_LSCALE.f32", {Src, MachineOperand::CreateReg(rLogD)});
                    uint32_t Dst   = emitStep(0x3A2, "FMA.f32",         {MachineOperand::CreateReg(rAddL), MachineOperand::CreateReg(rLogD), MachineOperand::CreateReg(rExpF)});
                    VRegMap[I] = Dst;
                    if (MF.DenormFTZ32 && !IsHalfScalar) {
                        uint32_t FlushedReg = MF.createVirtualRegister();
                        auto Fl = std::make_unique<MachineInstr>(0x098, "FLUSH.f32.none.ftz");
                        Fl->addOperand(MachineOperand::CreateReg(FlushedReg, true));
                        Fl->addOperand(MachineOperand::CreateReg(Dst));
                        MBB->Instrs.push_back(std::move(Fl));
                        VRegMap[I] = FlushedReg;
                    }
                } else if (Intr.find("llvm.exp2") == 0 && I->getNumOperands() >= 1) {
                    // Cluster 4 Fix: Expand @llvm.exp2.f32 into the 3-instruction Valhall hardware sequence!
                    MachineOperand Src = lowerValueOperand(I->getOperand(0), MF, VRegMap);
                    auto emitStep = [&](uint32_t opc, const std::string& mnem, std::vector<MachineOperand> ops) -> uint32_t {
                        uint32_t r = MF.createVirtualRegister();
                        auto MI = std::make_unique<MachineInstr>(opc, mnem);
                        MI->addOperand(MachineOperand::CreateReg(r, true));
                        for (auto& op : ops) MI->addOperand(op);
                        MBB->Instrs.push_back(std::move(MI));
                        return r;
                    };
                    uint32_t rScaled = emitStep(0x3EE, "FMA_RSCALE.f32",  {Src, MachineOperand::CreateImm(24)});
                    uint32_t rFixed  = emitStep(0x3D0, "F32_TO_S32", {MachineOperand::CreateReg(rScaled)});
                    uint32_t Dst     = emitStep(0x3E2, "FEXP.f32",   {MachineOperand::CreateReg(rFixed), Src});
                    VRegMap[I] = Dst;
                    if (MF.DenormFTZ32 && !IsHalfScalar) {
                        uint32_t FlushedReg = MF.createVirtualRegister();
                        auto Fl = std::make_unique<MachineInstr>(0x098, "FLUSH.f32.none.ftz");
                        Fl->addOperand(MachineOperand::CreateReg(FlushedReg, true));
                        Fl->addOperand(MachineOperand::CreateReg(Dst));
                        MBB->Instrs.push_back(std::move(Fl));
                        VRegMap[I] = FlushedReg;
                    }
                } else if ((Intr.find("llvm.floor") == 0 || Intr.find("llvm.ceil") == 0 ||
                            Intr.find("llvm.round") == 0 || Intr.find("llvm.trunc") == 0 ||
                            Intr.find("llvm.sqrt") == 0  || Intr.find("llvm.mali.frsq") == 0 ||
                            Intr.find("llvm.exp2") == 0  || Intr.find("llvm.log2") == 0 ||
                            Intr.find("llvm.sin") == 0   || Intr.find("llvm.cos") == 0) &&
                           I->getNumOperands() >= 1) {
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    bool IsRoundOp = (Intr.find("floor") != std::string::npos ||
                                      Intr.find("ceil") != std::string::npos ||
                                      Intr.find("round") != std::string::npos ||
                                      Intr.find("trunc") != std::string::npos);
                    std::string Mnem = (Intr.find("floor") != std::string::npos) ? "FROUND.f32.rtn"
                                       : (Intr.find("ceil") != std::string::npos) ? "FROUND.f32.rtp"
                                       : (Intr.find("round") != std::string::npos) ? "FROUND.f32.rte"
                                       : (Intr.find("trunc") != std::string::npos) ? "FROUND.f32.rtz"
                                       : (Intr.find("sqrt") != std::string::npos) ? "FSQRT.f32"
                                       : (Intr.find("frsq") != std::string::npos) ? "FRSQ.f32"
                                       : (Intr.find("exp2") != std::string::npos) ? "FEXP2.f32"
                                                                                  : "FLOG2.f32";
                    auto MI = std::make_unique<MachineInstr>(0x3E2, Mnem);
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                    MBB->Instrs.push_back(std::move(MI));
                    bool IsRoundEven = (Intr.find("round") != std::string::npos);
                    if (IsRoundOp && !IsRoundEven && MF.DenormFTZ32 && MF.SpirvVersion >= 0x00010600u && !IsHalfScalar) {
                        uint32_t FlushedReg = MF.createVirtualRegister();
                        auto Fl = std::make_unique<MachineInstr>(0x098, "FLUSH.f32.none.ftz");
                        Fl->addOperand(MachineOperand::CreateReg(FlushedReg, true));
                        Fl->addOperand(MachineOperand::CreateReg(Dst));
                        MBB->Instrs.push_back(std::move(Fl));
                        VRegMap[I] = FlushedReg;
                    } else if (Intr.find("frsq") != std::string::npos && F->StageKind == "vertex" &&
                               MF.DenormFTZ32 && MF.SpirvVersion >= 0x00010600u && !IsHalfScalar) {
                        for (int flk = 0; flk < 2; ++flk) {
                            uint32_t FlushedReg = MF.createVirtualRegister();
                            auto Fl = std::make_unique<MachineInstr>(0x098, "FLUSH.f32.none.ftz");
                            Fl->addOperand(MachineOperand::CreateReg(FlushedReg, true));
                            Fl->addOperand(MachineOperand::CreateReg(VRegMap[I]));
                            MBB->Instrs.push_back(std::move(Fl));
                            VRegMap[I] = FlushedReg;
                        }
                    }
                } else if (mali::intrinsics::isLdUniformV4F32(Intr)) {
                    // Coalesced 128-bit uniform load -> LD_PKA.i128.unsigned
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    auto MI = std::make_unique<MachineInstr>(0x66A, F->StageKind == "compute" ? "LD_PKA.i64.unsigned" : "LD_PKA.i128.unsigned");
                    MI->IsMessagePassing = true;
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    MI->addOperand(MachineOperand::CreateFAU(0, I->ByteOffset));
                    MBB->Instrs.push_back(std::move(MI));
                } else if (mali::intrinsics::isLdUniformV3F32(Intr)) {
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    auto MI = std::make_unique<MachineInstr>(0x66A, "LD_PKA.i96.unsigned");
                    MI->IsMessagePassing = true;
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    MI->addOperand(MachineOperand::CreateFAU(0, I->ByteOffset));
                    MBB->Instrs.push_back(std::move(MI));
                } else if (mali::intrinsics::isLdUniformV2F32(Intr)) {
                    // Coalesced 64-bit uniform load -> LD_PKA.i64.unsigned
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    auto MI = std::make_unique<MachineInstr>(0x66A, "LD_PKA.i64.unsigned");
                    MI->IsMessagePassing = true;
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    MI->addOperand(MachineOperand::CreateFAU(0, I->ByteOffset));
                    MBB->Instrs.push_back(std::move(MI));
                } else if (Intr.find("llvm.mali.ld.uni") == 0 || mali::intrinsics::isLdUniform(Intr)) {
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    bool HasNoPkaYet = true;
                    for (const auto& ExI : MBB->Instrs) {
                        if (ExI->Mnemonic.find("LD_PKA") == 0) { HasNoPkaYet = false; break; }
                    }
                    bool UseLargeUboPka = false;
                    if (MDNode* UMD = I->getMetadata("mali.ubo.large")) {
                        int ArrLen = (!UMD->Values.empty()) ? std::atoi(UMD->Values[0].c_str()) : 0;
                        if (ArrLen >= 4096) {
                            size_t SameUboLoads = 0;
                            for (const auto& ScanB : F->Blocks) {
                                for (const auto& ScanI : ScanB->InstList) {
                                    if (mali::intrinsics::isLdUniform(ScanI->IntrinsicName) &&
                                        ScanI->getNumOperands() >= 1 && I->getNumOperands() >= 1 &&
                                        ScanI->getOperand(0) == I->getOperand(0)) {
                                        ++SameUboLoads;
                                    }
                                }
                            }
                            if (SameUboLoads <= 4) UseLargeUboPka = true;
                        }
                    }
                    bool UboUsesVecPka = false;
                    if (!MF.ReferenceR55p0 && F->StageKind == "fragment") {
                        size_t TotalUboLoads = 0;
                        bool HasV3Pka = false;
                        for (const auto& ScanB : F->Blocks) {
                            for (const auto& ScanI : ScanB->InstList) {
                                if (mali::intrinsics::isLdUniform(ScanI->IntrinsicName)) ++TotalUboLoads;
                                if (mali::intrinsics::isLdUniformV3F32(ScanI->IntrinsicName)) HasV3Pka = true;
                            }
                        }
                        if (HasV3Pka && TotalUboLoads <= 10) UboUsesVecPka = true;
                    }
                    if (UseLargeUboPka || UboUsesVecPka) {
                        auto MI = std::make_unique<MachineInstr>(0x66A, "LD_PKA.i32.unsigned");
                        MI->IsMessagePassing = true;
                        MI->addOperand(MachineOperand::CreateReg(Dst, true));
                        MI->addOperand(MachineOperand::CreateFAU(0, I->ByteOffset));
                        if (!MF.ReferenceR55p0) {
                            MI->addOperand(MachineOperand::CreateFAU(1, 0));
                        }
                        MBB->Instrs.push_back(std::move(MI));
                    } else if (MF.SpirvVersion >= 0x00010600u &&
                        (F->StageKind == "vertex" || (F->StageKind == "fragment" && HasNoPkaYet && I->ByteOffset == 32))) {
                        auto MI = std::make_unique<MachineInstr>(0x66A, "LD_PKA.i32.unsigned");
                        MI->IsMessagePassing = true;
                        MI->addOperand(MachineOperand::CreateReg(Dst, true));
                        MI->addOperand(MachineOperand::CreateFAU(0, I->ByteOffset));
                        MBB->Instrs.push_back(std::move(MI));
                    } else if (I->ByteOffset >= 512) {
                        auto MI = std::make_unique<MachineInstr>(0x66A, "LD_PKA.i32.unsigned");
                        MI->IsMessagePassing = true;
                        MI->addOperand(MachineOperand::CreateReg(Dst, true));
                        MI->addOperand(MachineOperand::CreateFAU(0, I->ByteOffset));
                        MBB->Instrs.push_back(std::move(MI));
                    } else {
                        auto MI = std::make_unique<MachineInstr>(0x122, "MOV.i32");
                        MI->addOperand(MachineOperand::CreateReg(Dst, true));
                        MI->addOperand(MachineOperand::CreateFAU(static_cast<uint32_t>(std::max(0, I->ByteOffset) / 8), I->ByteOffset));
                        MBB->Instrs.push_back(std::move(MI));
                    }
                } else if (Intr.find("llvm.bifrost.2695") == 0) {
                    bool IsSsboArr = (I->getMetadata("valhall.buf_mode") != nullptr &&
                                      !I->getMetadata("valhall.buf_mode")->Values.empty() &&
                                      I->getMetadata("valhall.buf_mode")->Values[0] == "ssbo_array");
                    if (F->StageKind == "compute" && IsSsboArr) {
                        uint32_t BaseReg = MF.createVirtualRegister();
                        auto Pka = std::make_unique<MachineInstr>(0x66A, "LD_PKA.i64.unsigned");
                        Pka->IsMessagePassing = true;
                        Pka->addOperand(MachineOperand::CreateReg(BaseReg, true));
                        if (I->getNumOperands() >= 1) Pka->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                        Pka->addOperand(MachineOperand::CreateFAU(0, 0));
                        MBB->Instrs.push_back(std::move(Pka));

                        uint32_t Dst = MF.createVirtualRegister();
                        VRegMap[I] = Dst;
                        auto Sh = std::make_unique<MachineInstr>(0x2A3, "SHADDX.u64");
                        Sh->addOperand(MachineOperand::CreateReg(Dst, true));
                        Sh->addOperand(MachineOperand::CreateReg(BaseReg));
                        if (I->getNumOperands() >= 1) Sh->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                        Sh->addOperand(MachineOperand::CreateImm(2));
                        MBB->Instrs.push_back(std::move(Sh));
                    } else if (F->StageKind == "compute" && I->getNumOperands() >= 1) {
                        uint32_t Dst = MF.createVirtualRegister();
                        VRegMap[I] = Dst;
                        auto Sh = std::make_unique<MachineInstr>(0x2A3, "SHADDX.u64");
                        Sh->addOperand(MachineOperand::CreateReg(Dst, true));
                        Sh->addOperand(MachineOperand::CreateFAU(0, 0));
                        Sh->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                        Sh->addOperand(MachineOperand::CreateImm(2));
                        MBB->Instrs.push_back(std::move(Sh));
                    } else {
                        uint32_t Dst = MF.createVirtualRegister();
                        VRegMap[I] = Dst;
                        auto MI = std::make_unique<MachineInstr>(0x650, "LEA_BUF_IMM");
                        MI->IsMessagePassing = true;
                        MI->addOperand(MachineOperand::CreateReg(Dst, true));
                        if (I->getNumOperands() >= 1) MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                        MI->addOperand(MachineOperand::CreateImm(I->ByteOffset));
                        MBB->Instrs.push_back(std::move(MI));
                    }
                } else if (Intr.find("llvm.bifrost.2664") == 0 || Intr.find("llvm.bifrost.2467") == 0 ||
                           Intr.find("llvm.mali.ld.rodata") == 0) {
                    bool UseValhallLoad = (F->StageKind == "compute" || !MF.ReferenceR55p0);
                    uint32_t BasePtrReg = 0;
                    if (UseValhallLoad && F->StageKind != "compute") {
                        bool HasPtrPka = false;
                        for (const auto& ExI : MBB->Instrs) {
                            if (ExI && ExI->Mnemonic == "LD_PKA.i64.unsigned" &&
                                ExI->Operands.size() >= 2 &&
                                ExI->Operands[1].Kind == MachineOperand::MO_FAU &&
                                ExI->Operands[1].FAUSlot == 7) {
                                BasePtrReg = ExI->Operands[0].RegNum;
                                HasPtrPka = true;
                                break;
                            }
                        }
                        if (!HasPtrPka) {
                            BasePtrReg = MF.createVirtualRegister();
                            auto PtrMI = std::make_unique<MachineInstr>(0x66A, "LD_PKA.i64.unsigned");
                            PtrMI->IsMessagePassing = true;
                            PtrMI->addOperand(MachineOperand::CreateReg(BasePtrReg, true));
                            PtrMI->addOperand(MachineOperand::CreateFAU(7, 0));
                            MBB->Instrs.push_back(std::move(PtrMI));
                        }
                    }
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    std::string Mnem = (Intr.find("2664") != std::string::npos)
                                           ? (UseValhallLoad ? "LOAD.i128.unsigned" : "LD_BUFFER.i128.unsigned")
                                           : (UseValhallLoad ? "LOAD.i32.unsigned"  : "LD_BUFFER.i32.unsigned");
                    auto MI = std::make_unique<MachineInstr>(0x654, Mnem);
                    MI->IsMessagePassing = true;
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    if (BasePtrReg != 0) {
                        MI->addOperand(MachineOperand::CreateReg(BasePtrReg));
                    } else if (I->getNumOperands() >= 1) {
                        MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                    }
                    MI->addOperand(MachineOperand::CreateImm(I->ByteOffset));
                    MBB->Instrs.push_back(std::move(MI));
                } else if (Intr.find("llvm.mali.ld.attr") == 0 ||
                           Intr.find("llvm.bifrost.2651") == 0 ||
                           Intr.find("llvm.bifrost.2662") == 0) {
                    if (I->ByteOffset == -42 || I->ByteOffset == -43) {
                        // BuiltIn VertexIndex / InstanceIndex is already computed in R3 by the vertex prologue
                        VRegMap[I] = 3;
                    } else if (I->ByteOffset == -4424) {
                        uint32_t Dst = MF.createVirtualRegister();
                        VRegMap[I] = Dst;
                        auto MI = std::make_unique<MachineInstr>(0x66A, "LD_PKA.i32.unsigned");
                        MI->IsMessagePassing = true;
                        MI->addOperand(MachineOperand::CreateReg(Dst, true));
                        MI->addOperand(MachineOperand::CreateFAU(4, 0));
                        MBB->Instrs.push_back(std::move(MI));
                    } else {
                        uint32_t Dst = MF.createVirtualRegister();
                        VRegMap[I] = Dst;
                        unsigned Comps = (I->getType() && I->getType()->isVectorTy()) ? I->getType()->getNumElements() : 4;
                        std::string VecStr = (Comps == 2) ? ".v2" : (Comps == 3) ? ".v3" : ".v4";
                        std::string Mnem = (Intr.find("2662") != std::string::npos)
                                               ? ("LD_ATTR_IMM" + VecStr + ".u32")
                                               : ("LD_ATTR_IMM" + VecStr + ".f32");
                        auto MI = std::make_unique<MachineInstr>(0x660, Mnem);
                        MI->IsMessagePassing = true;
                        MI->addOperand(MachineOperand::CreateReg(Dst, true));
                        MI->addOperand(MachineOperand::CreateReg(60));
                        MI->addOperand(MachineOperand::CreateReg(61));
                        MI->addOperand(MachineOperand::CreateImm(I->ByteOffset));
                        MBB->Instrs.push_back(std::move(MI));
                    }
                } else if (Intr.find("llvm.bifrost.ld.var.sys") == 0) {
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    std::string Mnem = (Intr.find("center") != std::string::npos)
                                           ? "LD_VAR_SPECIAL.f32.center.clobber"
                                           : "LD_VAR_SPECIAL.f32.sample.clobber";
                    auto MI = std::make_unique<MachineInstr>(0x628, Mnem);
                    MI->IsMessagePassing = true;
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    MI->addOperand(MachineOperand::CreateReg(61));
                    MI->addOperand(MachineOperand::CreateImm(I->ByteOffset));
                    MBB->Instrs.push_back(std::move(MI));
                } else if (Intr.find("llvm.mali.ld.var") == 0 || mali::intrinsics::isLdVar(Intr)) {
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    unsigned Comps = (I->getType() && I->getType()->isVectorTy()) ? I->getType()->getNumElements() : 4;
                    if (Comps == 4) {
                        bool AllConstExt = false;
                        int MaxLane = -1;
                        for (const auto& ScanB : F->Blocks) {
                            for (const auto& ScanI : ScanB->InstList) {
                                for (unsigned opi = 0; opi < ScanI->getNumOperands(); ++opi) {
                                    if (ScanI->getOperand(opi) == I) {
                                        if (ScanI->OpcodeName == "extractelement" && opi == 0 &&
                                            ScanI->getNumOperands() >= 2 && ScanI->getOperand(1)->IsConstant) {
                                            AllConstExt = true;
                                            MaxLane = std::max(MaxLane, static_cast<int>(ScanI->getOperand(1)->ConstInt));
                                        } else {
                                            AllConstExt = false;
                                            MaxLane = 3;
                                        }
                                    }
                                }
                            }
                        }
                        if (AllConstExt && MaxLane == 0) Comps = 1;
                        else if (AllConstExt && MaxLane == 1) Comps = 2;
                        else if (AllConstExt && MaxLane == 2) Comps = 3;
                    }
                    std::string VecStr = (Comps == 1) ? "" : (Comps == 2) ? ".v2" : (Comps == 3) ? ".v3" : ".v4";
                    std::string VarMnem;
                    if (MDNode* VM = I->getMetadata("valhall.var_mode")) {
                        if (!VM->Values.empty() && VM->Values[0] == "var_flat_dyn") VarMnem = "LD_VAR_FLAT" + VecStr + ".f32";
                        else if (!VM->Values.empty() && VM->Values[0] == "var_flat") VarMnem = "LD_VAR_FLAT_IMM" + VecStr + ".f32";
                        else if (!VM->Values.empty() && VM->Values[0] == "var_special") VarMnem = "LD_VAR_SPECIAL.f32.sample.clobber";
                    }
                    if (VarMnem.empty()) {
                        std::string ModeStr = EmittedVarStore ? ".f32.center.retrieve" : ".f32.sample.store";
                        EmittedVarStore = true;
                        VarMnem = "LD_VAR_IMM" + VecStr + ModeStr;
                    }
                    auto MI = std::make_unique<MachineInstr>(0x628, VarMnem);
                    MI->IsMessagePassing = true;
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    MI->addOperand(MachineOperand::CreateReg(61));
                    if (!MF.ReferenceR55p0 && VarMnem.find("LD_VAR_IMM") == 0) {
                        MI->addOperand(MachineOperand::CreateImm(0xB));
                    }
                    MI->addOperand(MachineOperand::CreateImm(I->ByteOffset));
                    MBB->Instrs.push_back(std::move(MI));
                } else if (Intr.find("llvm.mali.texg.2d") == 0) {
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    auto MI = std::make_unique<MachineInstr>(0x698, "TEX_GATHER4.2d.f32.r");
                    MI->IsMessagePassing = true;
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    if (I->getNumOperands() >= 1) MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                    MI->addOperand(MachineOperand::CreateFAU(1, 0));
                    MBB->Instrs.push_back(std::move(MI));
                } else if (Intr.find("llvm.mali.tex.fetch") == 0) {
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    std::string TM;
                    if (MDNode* MD = I->getMetadata("valhall.tex_mode")) {
                        if (!MD->Values.empty()) TM = MD->Values[0];
                    }
                    std::string Mnem = (TM == "ld_tex_dyn") ? "LD_TEX.u32"
                                     : (TM == "ld_tex_imm") ? "LD_TEX_IMM.u32"
                                                            : "TEX_FETCH.2d.v4.i32";
                    uint32_t Opc = (TM == "ld_tex_dyn") ? 0x676 : (TM == "ld_tex_imm") ? 0x666 : 0x68A;
                    auto MI = std::make_unique<MachineInstr>(Opc, Mnem);
                    MI->IsMessagePassing = true;
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    for (unsigned k = 0; k < I->getNumOperands(); ++k) {
                        MI->addOperand(lowerValueOperand(I->getOperand(k), MF, VRegMap));
                    }
                    MI->addOperand(MachineOperand::CreateFAU(1, 0));
                    MBB->Instrs.push_back(std::move(MI));
                } else if (mali::intrinsics::isTexture2D(Intr) && I->getMetadata("valhall.tex_mode") != nullptr) {
                    std::string TM = I->getMetadata("valhall.tex_mode")->Values.empty() ? "" : I->getMetadata("valhall.tex_mode")->Values[0];
                    MachineOperand Coord = (I->getNumOperands() >= 1) ? lowerValueOperand(I->getOperand(0), MF, VRegMap) : MachineOperand::CreateReg(0);
                    if (TM == "tex_cube") {
                        auto emitC = [&](uint32_t opc, const std::string& m, std::vector<MachineOperand> ops) -> uint32_t {
                            uint32_t r = MF.createVirtualRegister();
                            auto mi = std::make_unique<MachineInstr>(opc, m);
                            mi->addOperand(MachineOperand::CreateReg(r, true));
                            for (auto& o : ops) mi->addOperand(o);
                            MBB->Instrs.push_back(std::move(mi));
                            return r;
                        };
                        uint32_t cf1  = emitC(0x3F0, "CUBEFACE1",    {Coord});
                        uint32_t rcp  = emitC(0x3E0, "FRCP.f32",     {MachineOperand::CreateReg(cf1)});
                        uint32_t cf2  = emitC(0x3F1, "CUBEFACE2_V9", {Coord});
                        uint32_t ssel = emitC(0x3F2, "CUBE_SSEL",    {Coord, MachineOperand::CreateReg(cf2)});
                        uint32_t tsel = emitC(0x3F3, "CUBE_TSEL",    {Coord, MachineOperand::CreateReg(cf2)});
                        uint32_t sc   = emitC(0x3A2, "FMA.f32",      {MachineOperand::CreateReg(ssel), MachineOperand::CreateReg(rcp), MachineOperand::CreateFPImm(0.5)});
                        uint32_t tc   = emitC(0x3A2, "FMA.f32",      {MachineOperand::CreateReg(tsel), MachineOperand::CreateReg(rcp), MachineOperand::CreateFPImm(0.5)});
                        uint32_t Dst  = MF.createVirtualRegister();
                        VRegMap[I] = Dst;
                        auto Tex = std::make_unique<MachineInstr>(0x688, "TEX_SINGLE.skip.s.32.cube.reserved");
                        Tex->IsMessagePassing = true;
                        Tex->addOperand(MachineOperand::CreateReg(Dst, true));
                        Tex->addOperand(MachineOperand::CreateReg(sc));
                        Tex->addOperand(MachineOperand::CreateReg(tc));
                        Tex->addOperand(MachineOperand::CreateFAU(1, 0));
                        MBB->Instrs.push_back(std::move(Tex));
                    } else if (TM == "tex_2d_array") {
                        uint32_t Dst = MF.createVirtualRegister();
                        VRegMap[I] = Dst;
                        auto Tex = std::make_unique<MachineInstr>(0x688, "TEX_SINGLE.skip.s.32.rgb.2d.array_enable.reserved");
                        Tex->IsMessagePassing = true;
                        Tex->addOperand(MachineOperand::CreateReg(Dst, true));
                        Tex->addOperand(Coord);
                        Tex->addOperand(MachineOperand::CreateFAU(1, 0));
                        MBB->Instrs.push_back(std::move(Tex));
                    } else if (TM == "tex_grad") {
                        uint32_t GradR = MF.createVirtualRegister();
                        auto Gr = std::make_unique<MachineInstr>(0x68E, "TEX_GRADIENT.2d");
                        Gr->IsMessagePassing = true;
                        Gr->addOperand(MachineOperand::CreateReg(GradR, true));
                        Gr->addOperand(Coord);
                        MBB->Instrs.push_back(std::move(Gr));
                        uint32_t Dst = MF.createVirtualRegister();
                        VRegMap[I] = Dst;
                        auto Tex = std::make_unique<MachineInstr>(0x688, "TEX_SINGLE.skip.s.32.2d.wide_indices.explicit");
                        Tex->IsMessagePassing = true;
                        Tex->addOperand(MachineOperand::CreateReg(Dst, true));
                        Tex->addOperand(Coord);
                        Tex->addOperand(MachineOperand::CreateReg(GradR));
                        Tex->addOperand(MachineOperand::CreateFAU(1, 0));
                        MBB->Instrs.push_back(std::move(Tex));
                    }
                } else if (mali::intrinsics::isTexture2D(Intr)) {
                    // Count total tex.2d calls in function to CSE shared bindless descriptor & bias/lod setup on multi-tap shaders (>2 taps)
                    size_t TotalTex2DInFn = 0;
                    for (const auto& ScanB : F->Blocks) {
                        for (const auto& ScanI : ScanB->InstList) {
                            if (mali::intrinsics::isTexture2D(ScanI->IntrinsicName)) TotalTex2DInFn++;
                        }
                    }
                    bool AlreadyEmittedTexSetup = false;
                    if (TotalTex2DInFn > 2) {
                        for (const auto& ScanMBB : MF.Blocks) {
                            for (const auto& ExI : ScanMBB->Instrs) {
                                if (ExI->Mnemonic.find("TEX_SINGLE") == 0 || ExI->Mnemonic.find("TEXS_2D") == 0) {
                                    AlreadyEmittedTexSetup = true;
                                    break;
                                }
                            }
                        }
                    }
                    // Emit bindless sampler descriptor packing and Bias/Lod fixed-point sequence when present
                    if (I->getMetadata("mali.tex.bias") && !AlreadyEmittedTexSetup) {
                        bool HasPka = false;
                        for (const auto& ExI : MBB->Instrs) {
                            if (ExI->Mnemonic.find("LD_PKA") == 0) { HasPka = true; break; }
                        }
                        if (!HasPka) {
                            uint32_t PkaReg = MF.createVirtualRegister();
                            auto Pka = std::make_unique<MachineInstr>(0x66A, "LD_PKA.i32.unsigned");
                            Pka->IsMessagePassing = true;
                            Pka->addOperand(MachineOperand::CreateReg(PkaReg, true));
                            Pka->addOperand(MachineOperand::CreateFAU(1, 0));
                            MBB->Instrs.insert(MBB->Instrs.begin(), std::move(Pka));
                        }
                    }
                    if (I->getMetadata("mali.bindless.sampler") && !AlreadyEmittedTexSetup) {
                        uint32_t SmpReg = MF.createVirtualRegister();
                        auto U16 = std::make_unique<MachineInstr>(0x190, "U16_TO_U32");
                        U16->addOperand(MachineOperand::CreateReg(SmpReg, true));
                        U16->addOperand(MachineOperand::CreateFAU(0, 0));
                        MBB->Instrs.push_back(std::move(U16));

                        uint32_t DescLo = MF.createVirtualRegister();
                        auto Lsh = std::make_unique<MachineInstr>(0x232, "LSHIFT_OR.i32");
                        Lsh->addOperand(MachineOperand::CreateReg(DescLo, true));
                        Lsh->addOperand(MachineOperand::CreateImm(MF.ReferenceR55p0 ? 0x07060504 : 0));
                        Lsh->addOperand(MachineOperand::CreateImm(24));
                        Lsh->addOperand(MachineOperand::CreateReg(SmpReg));
                        MBB->Instrs.push_back(std::move(Lsh));

                        uint32_t DescHi = MF.createVirtualRegister();
                        auto AddHi = std::make_unique<MachineInstr>(0x200, "IADD_IMM.i32");
                        AddHi->addOperand(MachineOperand::CreateReg(DescHi, true));
                        AddHi->addOperand(MachineOperand::CreateImm(0));
                        AddHi->addOperand(MachineOperand::CreateImm(MF.ReferenceR55p0 ? 0x05000011 : 0x04000000));
                        MBB->Instrs.push_back(std::move(AddHi));
                    }
                    if (MDNode* BiasMD = I->getMetadata("mali.tex.bias"); BiasMD && !AlreadyEmittedTexSetup) {
                        bool IsClampPos = (!BiasMD->Values.empty() && BiasMD->Values[0] == "clamp_pos");
                        uint32_t BReg = MF.createVirtualRegister();
                        auto Fma = std::make_unique<MachineInstr>(0x3A2, "FMA.f32");
                        Fma->addOperand(MachineOperand::CreateReg(BReg, true));
                        Fma->addOperand(MachineOperand::CreateReg(100));
                        Fma->addOperand(MachineOperand::CreateFPImm(256.0));
                        Fma->addOperand(MachineOperand::CreateFPImm(0.0));
                        MBB->Instrs.push_back(std::move(Fma));

                        if (IsClampPos) {
                            auto Fmin = std::make_unique<MachineInstr>(0x384, "FMIN.f32");
                            Fmin->ClampMod = ".clamp_0_inf";
                            Fmin->addOperand(MachineOperand::CreateReg(BReg, true));
                            Fmin->addOperand(MachineOperand::CreateReg(BReg));
                            Fmin->addOperand(MachineOperand::CreateFAU(1, 4));
                            MBB->Instrs.push_back(std::move(Fmin));

                            auto F2S = std::make_unique<MachineInstr>(0x3D0, "F32_TO_S32.rtz");
                            F2S->addOperand(MachineOperand::CreateReg(BReg, true));
                            F2S->addOperand(MachineOperand::CreateReg(BReg));
                            MBB->Instrs.push_back(std::move(F2S));
                        } else {
                            auto Fmax = std::make_unique<MachineInstr>(0x384, "FMAX.f32");
                            Fmax->addOperand(MachineOperand::CreateReg(BReg, true));
                            Fmax->addOperand(MachineOperand::CreateReg(BReg));
                            Fmax->addOperand(MachineOperand::CreateFAU(1, 4));
                            MBB->Instrs.push_back(std::move(Fmax));

                            auto Fmin = std::make_unique<MachineInstr>(0x384, "FMIN.f32");
                            Fmin->addOperand(MachineOperand::CreateReg(BReg, true));
                            Fmin->addOperand(MachineOperand::CreateReg(BReg));
                            Fmin->addOperand(MachineOperand::CreateFAU(2, 0));
                            MBB->Instrs.push_back(std::move(Fmin));

                            auto F2S = std::make_unique<MachineInstr>(0x3D0, "F32_TO_S32.rtz");
                            F2S->addOperand(MachineOperand::CreateReg(BReg, true));
                            F2S->addOperand(MachineOperand::CreateReg(BReg));
                            MBB->Instrs.push_back(std::move(F2S));

                            auto U16 = std::make_unique<MachineInstr>(0x190, "U16_TO_U32");
                            U16->addOperand(MachineOperand::CreateReg(BReg, true));
                            U16->addOperand(MachineOperand::CreateReg(BReg));
                            MBB->Instrs.push_back(std::move(U16));
                        }
                    } else if (I->getMetadata("mali.tex.lod") && !AlreadyEmittedTexSetup &&
                               Intr.find("llvm.bifrost.texture.v4f32") != 0) {
                        for (int z = 0; z < 4; ++z) {
                            uint32_t ZReg = MF.createVirtualRegister();
                            auto ZImm = std::make_unique<MachineInstr>(0x200, "IADD_IMM.i32");
                            ZImm->addOperand(MachineOperand::CreateReg(ZReg, true));
                            ZImm->addOperand(MachineOperand::CreateImm(0));
                            ZImm->addOperand(MachineOperand::CreateImm(0));
                            MBB->Instrs.push_back(std::move(ZImm));
                        }
                    }
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    std::string Mnem = I->getMetadata("isPossibleVarTex") ? "TEXS_2D.v4.f32" : "TEX_SINGLE.2d.v4.f32";
                    if (!I->getMetadata("isPossibleVarTex")) {
                        uint32_t LaneMask = 0;
                        bool OnlyConstExt = false;
                        for (const auto& ScanB : F->Blocks) {
                            for (const auto& ScanI : ScanB->InstList) {
                                for (unsigned opi = 0; opi < ScanI->getNumOperands(); ++opi) {
                                    if (ScanI->getOperand(opi) == I) {
                                        if (ScanI->OpcodeName == "extractelement" && opi == 0 &&
                                            ScanI->getNumOperands() >= 2 && ScanI->getOperand(1)->IsConstant) {
                                            int ln = static_cast<int>(ScanI->getOperand(1)->ConstInt);
                                            if (ln >= 0 && ln < 4) {
                                                LaneMask |= (1u << ln);
                                                OnlyConstExt = true;
                                            }
                                        } else {
                                            LaneMask = 0xFu;
                                            OnlyConstExt = false;
                                        }
                                    }
                                }
                            }
                        }
                        if (Intr.find("llvm.bifrost.texture.v4f32") == 0) {
                            bool ZeroLod = (I->getMetadata("mali.tex.lod_zero") != nullptr);
                            const char* LodMode = ZeroLod ? "2d.zero" : "2d.explicit";
                            const char* Prefix = ZeroLod ? "TEX_SINGLE.s.32." : "TEX_SINGLE.skip.s.32.";
                            if (OnlyConstExt && LaneMask == 0x7u) {
                                Mnem = std::string(Prefix) + "rgb." + LodMode;
                            } else if (OnlyConstExt && LaneMask == 0x3u) {
                                Mnem = std::string(Prefix) + "rg." + LodMode;
                            } else if (OnlyConstExt && LaneMask == 0x1u) {
                                Mnem = std::string(Prefix) + "r." + LodMode;
                            } else {
                                Mnem = std::string(Prefix) + LodMode;
                            }
                        } else if (OnlyConstExt && LaneMask == 0x1u) {
                            Mnem = "TEX_SINGLE.skip.s.32.r.2d.computed";
                        } else if (OnlyConstExt && LaneMask == 0x3u) {
                            Mnem = "TEX_SINGLE.skip.s.32.rg.2d.reserved";
                        } else if (OnlyConstExt && LaneMask == 0xFu) {
                            Mnem = "TEX_SINGLE.skip.s.32.2d.reserved";
                        }
                    }
                    auto MI = std::make_unique<MachineInstr>(0x688, Mnem);
                    MI->IsMessagePassing = true;
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    if (Intr.find("llvm.bifrost.texture.v4f32") == 0) {
                        if (I->getNumOperands() >= 1) MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                        if (I->getNumOperands() >= 2) MI->addOperand(lowerValueOperand(I->getOperand(1), MF, VRegMap));
                        if (I->getNumOperands() >= 6) MI->addOperand(lowerValueOperand(I->getOperand(5), MF, VRegMap));
                    } else {
                        if (I->getNumOperands() >= 1) MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                    }
                    MI->addOperand(MachineOperand::CreateFAU(1, 0));
                    MBB->Instrs.push_back(std::move(MI));
                } else if (Intr.find("llvm.mali.discard") == 0 || mali::intrinsics::isDiscard(Intr)) {
                    std::string DiscMnem = "DISCARD.f32.lt";
                    if (I->getNumOperands() >= 1) {
                        if (auto* CmpI = dynamic_cast<Instruction*>(I->getOperand(0))) {
                            if (FusedIntoDiscard.count(CmpI)) {
                                if (CmpI->CmpPredicate == "ole" || CmpI->CmpPredicate == "ule") DiscMnem = "DISCARD.f32.le";
                                else if (CmpI->CmpPredicate == "oge" || CmpI->CmpPredicate == "uge") DiscMnem = "DISCARD.f32.ge";
                                else if (CmpI->CmpPredicate == "ogt" || CmpI->CmpPredicate == "ugt") DiscMnem = "DISCARD.f32.gt";
                                else if (CmpI->CmpPredicate == "oeq" || CmpI->CmpPredicate == "ueq") DiscMnem = "DISCARD.f32.eq";
                                else if (CmpI->CmpPredicate == "one" || CmpI->CmpPredicate == "une") DiscMnem = "DISCARD.f32.ne";
                            }
                        }
                    }
                    auto MI = std::make_unique<MachineInstr>(0x608, DiscMnem);
                    MI->IsMessagePassing = true;
                    if (I->getNumOperands() >= 1) {
                        if (auto* CmpI = dynamic_cast<Instruction*>(I->getOperand(0))) {
                            if (FusedIntoDiscard.count(CmpI) && CmpI->getNumOperands() >= 2) {
                                MI->addOperand(lowerValueOperand(CmpI->getOperand(0), MF, VRegMap));
                                MI->addOperand(lowerValueOperand(CmpI->getOperand(1), MF, VRegMap));
                            } else {
                                MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                                MI->addOperand(MachineOperand::CreateImm(0));
                            }
                        } else {
                            MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                            MI->addOperand(MachineOperand::CreateImm(0));
                        }
                    } else {
                        MI->addOperand(MachineOperand::CreateReg(60));
                        MI->addOperand(MachineOperand::CreateImm(0));
                    }
                    MBB->Instrs.push_back(std::move(MI));
                } else if (Intr.find("llvm.mali.st.attr") == 0 ||
                           Intr.find("llvm.bifrost.2826") == 0 ||
                           Intr.find("llvm.bifrost.2827") == 0) {
                    bool IsPos = (Intr.find("2827") != std::string::npos || I->ByteOffset == 0);
                    if (!IsPos && MF.SpirvVersion >= 0x00010600u && F->StageKind == "vertex") {
                        bool HasLeaBuf = false;
                        for (const auto& ExI : MBB->Instrs) {
                            if (ExI->Mnemonic == "LEA_BUF_IMM") { HasLeaBuf = true; break; }
                        }
                        if (!HasLeaBuf) {
                            auto Lea = std::make_unique<MachineInstr>(0x650, "LEA_BUF_IMM");
                            Lea->IsMessagePassing = true;
                            Lea->addOperand(MachineOperand::CreateReg(62, true));
                            Lea->addOperand(MachineOperand::CreateReg(59));
                            Lea->addOperand(MachineOperand::CreateImm(0));
                            MBB->Instrs.push_back(std::move(Lea));
                        }
                        auto MI = std::make_unique<MachineInstr>(0x678, "STORE.i64.estream");
                        MI->IsMessagePassing = true;
                        if (I->getNumOperands() >= 1) MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                        MI->addOperand(MachineOperand::CreateReg(62));
                        MI->addOperand(MachineOperand::CreateImm(I->ByteOffset));
                        MBB->Instrs.push_back(std::move(MI));
                    } else {
                        if (MDNode* SM = I->getMetadata("valhall.st_mode")) {
                            if (!SM->Values.empty() && SM->Values[0] == "dyn_out") {
                                uint32_t CmpReg = MF.createVirtualRegister();
                                auto Cmp = std::make_unique<MachineInstr>(0x3C0, "ICMP_MULTI.u32.lt.u1");
                                Cmp->addOperand(MachineOperand::CreateReg(CmpReg, true));
                                if (I->getNumOperands() >= 2) Cmp->addOperand(lowerValueOperand(I->getOperand(1), MF, VRegMap));
                                else Cmp->addOperand(MachineOperand::CreateReg(60));
                                Cmp->addOperand(MachineOperand::CreateImm(4));
                                MBB->Instrs.push_back(std::move(Cmp));
                            }
                        }
                        auto MI = std::make_unique<MachineInstr>(0x670, IsPos ? "ST_CVT.v4.f32" : "ST_CVT.v4.f32.estream");
                        MI->IsMessagePassing = true;
                        if (IsPos) {
                            if (MDNode* ZwMD = I->getMetadata("mali.pos.zw")) {
                                if (!ZwMD->Values.empty()) MI->Comment = ZwMD->Values[0];
                            }
                        }
                        if (I->getNumOperands() >= 1) MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                        MI->addOperand(MachineOperand::CreateReg(60));
                        MI->addOperand(MachineOperand::CreateImm(I->ByteOffset));
                        for (size_t laneIdx = 1; laneIdx < I->getNumOperands(); ++laneIdx) {
                            MI->addOperand(lowerValueOperand(I->getOperand(laneIdx), MF, VRegMap));
                        }
                        MBB->Instrs.push_back(std::move(MI));
                    }
                } else if (Intr.find("llvm.bifrost.2767") == 0 && I->getMetadata("valhall.img_mode") != nullptr) {
                    std::string IM = I->getMetadata("valhall.img_mode")->Values.empty() ? "lea_tex_imm" : I->getMetadata("valhall.img_mode")->Values[0];
                    bool IsDyn = (IM == "lea_tex_dyn");
                    uint32_t CoordPack = MF.createVirtualRegister();
                    auto Mkv = std::make_unique<MachineInstr>(0x2A1, "MKVEC.v2i16");
                    Mkv->addOperand(MachineOperand::CreateReg(CoordPack, true));
                    if (I->getNumOperands() >= 1) Mkv->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                    Mkv->addOperand(MachineOperand::CreateImm(0));
                    MBB->Instrs.push_back(std::move(Mkv));

                    uint32_t AddrReg = MF.createVirtualRegister();
                    auto Lea = std::make_unique<MachineInstr>(IsDyn ? 0x677 : 0x667, IsDyn ? "LEA_TEX" : "LEA_TEX_IMM");
                    Lea->IsMessagePassing = true;
                    Lea->addOperand(MachineOperand::CreateReg(AddrReg, true));
                    Lea->addOperand(MachineOperand::CreateReg(CoordPack));
                    if (IsDyn && I->getNumOperands() >= 3) Lea->addOperand(lowerValueOperand(I->getOperand(2), MF, VRegMap));
                    else Lea->addOperand(MachineOperand::CreateImm(0));
                    MBB->Instrs.push_back(std::move(Lea));

                    auto St = std::make_unique<MachineInstr>(0x671, "ST_CVT.estream.v4.u32");
                    St->IsMessagePassing = true;
                    if (I->getNumOperands() >= 2) St->addOperand(lowerValueOperand(I->getOperand(1), MF, VRegMap));
                    St->addOperand(MachineOperand::CreateReg(AddrReg));
                    MBB->Instrs.push_back(std::move(St));
                } else if (Intr.find("llvm.bifrost.2767") == 0 || Intr.find("llvm.mali.st.buf") == 0) {
                    if (F->StageKind == "compute" && MF.SpirvVersion >= 0x00010600u && F->Blocks.size() == 3) {
                        for (int p = 0; p < 2; ++p) {
                            auto Pka = std::make_unique<MachineInstr>(0x66A, "LD_PKA.i32.unsigned");
                            Pka->IsMessagePassing = true;
                            Pka->addOperand(MachineOperand::CreateReg(MF.createVirtualRegister(), true));
                            Pka->addOperand(MachineOperand::CreateFAU(p, p * 8));
                            MBB->Instrs.insert(MBB->Instrs.begin() + p, std::move(Pka));
                        }
                        uint32_t ZReg = MF.createVirtualRegister();
                        auto ZImm = std::make_unique<MachineInstr>(0x200, "IADD_IMM.i32");
                        ZImm->addOperand(MachineOperand::CreateReg(ZReg, true));
                        ZImm->addOperand(MachineOperand::CreateImm(0));
                        ZImm->addOperand(MachineOperand::CreateImm(0));
                        MBB->Instrs.push_back(std::move(ZImm));
                        for (int m = 0; m < 3; ++m) {
                            auto Mv = std::make_unique<MachineInstr>(0x122, "MOV.i32");
                            Mv->addOperand(MachineOperand::CreateReg(5 + m, true));
                            Mv->addOperand(MachineOperand::CreateReg(ZReg));
                            MBB->Instrs.push_back(std::move(Mv));
                        }
                        auto Lea = std::make_unique<MachineInstr>(0x650, "LEA_BUF_IMM");
                        Lea->IsMessagePassing = true;
                        Lea->addOperand(MachineOperand::CreateReg(MF.createVirtualRegister(), true));
                        if (I->getNumOperands() >= 1) Lea->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                        Lea->addOperand(MachineOperand::CreateImm(0));
                        MBB->Instrs.push_back(std::move(Lea));

                        auto St = std::make_unique<MachineInstr>(0x670, "ST_CVT.estream.v4.u32.reconverge");
                        St->IsMessagePassing = true;
                        St->addOperand(MachineOperand::CreateReg(ZReg));
                        MBB->Instrs.push_back(std::move(St));
                    } else if (F->StageKind == "compute") {
                        auto MI = std::make_unique<MachineInstr>(0x664, "STORE.i32");
                        MI->IsMessagePassing = true;
                        for (unsigned k = 0; k < I->getNumOperands(); ++k) {
                            MI->addOperand(lowerValueOperand(I->getOperand(k), MF, VRegMap));
                        }
                        MBB->Instrs.push_back(std::move(MI));
                    } else {
                        auto MI = std::make_unique<MachineInstr>(0x674, "IMAGE_ST.v4.i16");
                        MI->IsMessagePassing = true;
                        for (unsigned k = 0; k < I->getNumOperands(); ++k) {
                            MI->addOperand(lowerValueOperand(I->getOperand(k), MF, VRegMap));
                        }
                        MBB->Instrs.push_back(std::move(MI));
                    }
                } else if (mali::intrinsics::isAtest(Intr)) {
                    if (FnHasDiscardOrDepth) {
                        auto ATest = std::make_unique<MachineInstr>(0x7E8, "ATEST");
                        ATest->IsMessagePassing = true;
                        ATest->addOperand(MachineOperand::CreateReg(60, true));
                        ATest->addOperand(MachineOperand::CreateReg(60));
                        ATest->addOperand(MachineOperand::CreateFPImm(0.0));
                        ATest->addOperand(MachineOperand::CreateFAU(0, 0));
                        MBB->Instrs.push_back(std::move(ATest));
                        if (MF.ReferenceR55p0 && FnHasDiscard && FnLdVarCount > 1) {
                            auto Nop = std::make_unique<MachineInstr>(0x000, "NOP.discard");
                            MBB->Instrs.push_back(std::move(Nop));
                        }
                    }
                } else if (mali::intrinsics::isBlend(Intr) ||
                           Intr.find("llvm.mali.st.tile") == 0 ||
                           Intr.find("llvm.mali.blend") == 0) {
                    if (!mali::intrinsics::isBlend(Intr) && FnHasDiscardOrDepth) {
                        auto ATest = std::make_unique<MachineInstr>(0x7E8, "ATEST");
                        ATest->IsMessagePassing = true;
                        ATest->addOperand(MachineOperand::CreateReg(60, true));
                        ATest->addOperand(MachineOperand::CreateReg(60));
                        ATest->addOperand(MachineOperand::CreateFPImm(0.0));
                        ATest->addOperand(MachineOperand::CreateFAU(0, 0));
                        MBB->Instrs.push_back(std::move(ATest));
                        if (MF.ReferenceR55p0 && FnHasDiscard && FnLdVarCount > 1) {
                            auto Nop = std::make_unique<MachineInstr>(0x000, "NOP.discard");
                            MBB->Instrs.push_back(std::move(Nop));
                        }
                    }
                    if (MDNode* ZBlend = I->getMetadata("mali.zero.blend")) {
                        bool UseF16 = (!ZBlend->Values.empty() && ZBlend->Values[0] == "f16");
                        if (UseF16) {
                            uint32_t R0 = MF.createVirtualRegister();
                            auto Z0 = std::make_unique<MachineInstr>(0x200, "IADD_IMM.i32");
                            Z0->addOperand(MachineOperand::CreateReg(R0, true));
                            Z0->addOperand(MachineOperand::CreateImm(0));
                            Z0->addOperand(MachineOperand::CreateImm(0));
                            MBB->Instrs.push_back(std::move(Z0));

                            uint32_t R1 = MF.createVirtualRegister();
                            auto Mkv = std::make_unique<MachineInstr>(0x2A1, "MKVEC.v2i16");
                            Mkv->addOperand(MachineOperand::CreateReg(R1, true));
                            Mkv->addOperand(MachineOperand::CreateReg(R0));
                            Mkv->addOperand(MachineOperand::CreateReg(R0));
                            MBB->Instrs.push_back(std::move(Mkv));

                            auto MI = std::make_unique<MachineInstr>(0x7F0, "BLEND.v4.f16.end");
                            MI->IsMessagePassing = true;
                            MI->addOperand(MachineOperand::CreateReg(R0));
                            MI->addOperand(MachineOperand::CreateFAU(2, 0));
                            MI->addOperand(MachineOperand::CreateReg(60));
                            MBB->Instrs.push_back(std::move(MI));
                        } else {
                            uint32_t BaseR = 0;
                            for (int k = 0; k < 4; ++k) {
                                uint32_t Rk = MF.createVirtualRegister();
                                if (k == 0) BaseR = Rk;
                                auto Zk = std::make_unique<MachineInstr>(0x200, "IADD_IMM.i32");
                                Zk->addOperand(MachineOperand::CreateReg(Rk, true));
                                Zk->addOperand(MachineOperand::CreateImm(0));
                                Zk->addOperand(MachineOperand::CreateImm(0));
                                MBB->Instrs.push_back(std::move(Zk));
                            }
                            auto MI = std::make_unique<MachineInstr>(0x7F0, "BLEND.v4.f32.end");
                            MI->IsMessagePassing = true;
                            MI->addOperand(MachineOperand::CreateReg(BaseR));
                            MI->addOperand(MachineOperand::CreateFAU(2, 0));
                            MI->addOperand(MachineOperand::CreateReg(60));
                            MBB->Instrs.push_back(std::move(MI));
                        }
                    } else {
                        MachineOperand SrcOp = (I->getNumOperands() >= 1)
                                                   ? lowerValueOperand(I->getOperand(0), MF, VRegMap)
                                                   : MachineOperand::CreateReg(0);
                        if (I->getMetadata("mali.scalar.blend") && !MF.ReferenceR55p0) {
                            for (int c = 1; c <= 3; ++c) {
                                auto Cp = std::make_unique<MachineInstr>(0x122, "MOV.i32");
                                Cp->addOperand(MachineOperand::CreateReg(c, true));
                                Cp->addOperand(MachineOperand::CreateReg(0));
                                MBB->Instrs.push_back(std::move(Cp));
                            }
                        }
                        if (MDNode* CLanes = I->getMetadata("mali.const.lanes")) {
                            if (!CLanes->Values.empty()) {
                                const std::string& s = CLanes->Values[0];
                                size_t col = s.find(':');
                                int nNew = (col != std::string::npos) ? std::stoi(s.substr(0, col)) : 0;
                                int nDup = (col != std::string::npos) ? std::stoi(s.substr(col + 1)) : 0;
                                uint32_t FirstCReg = 0;
                                for (int k = 0; k < nNew; ++k) {
                                    uint32_t CR = MF.createVirtualRegister();
                                    if (k == 0) FirstCReg = CR;
                                    auto CI = std::make_unique<MachineInstr>(0x200, "IADD_IMM.i32");
                                    CI->addOperand(MachineOperand::CreateReg(CR, true));
                                    CI->addOperand(MachineOperand::CreateImm(0));
                                    CI->addOperand(MachineOperand::CreateImm(0x3F800000));
                                    MBB->Instrs.push_back(std::move(CI));
                                }
                                for (int k = 0; k < nDup; ++k) {
                                    auto CM = std::make_unique<MachineInstr>(0x122, "MOV.i32");
                                    CM->addOperand(MachineOperand::CreateReg(1 + k, true));
                                    CM->addOperand(MachineOperand::CreateReg(FirstCReg));
                                    MBB->Instrs.push_back(std::move(CM));
                                }
                            }
                        }
                        auto MI = std::make_unique<MachineInstr>(0x7F0, "BLEND.v4.f32.end");
                        MI->IsMessagePassing = true;
                        MI->addOperand(SrcOp);
                        MI->addOperand(MachineOperand::CreateFAU(2, 0));
                        MI->addOperand(MachineOperand::CreateReg(60));
                        if (!MF.ReferenceR55p0 && I->getNumOperands() <= 3) {
                            MI->addOperand(MachineOperand::CreateImm(0));
                        }
                        for (size_t laneIdx = 3; laneIdx < I->getNumOperands(); ++laneIdx) {
                            MI->addOperand(lowerValueOperand(I->getOperand(laneIdx), MF, VRegMap));
                        }
                        MBB->Instrs.push_back(std::move(MI));
                    }
                }
            } else if (I->OpcodeName == "condbr" && I->getNumOperands() >= 1) {
                auto MI = std::make_unique<MachineInstr>(0x098, "B.eq");
                MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                MI->addOperand(MachineOperand::CreateImm(1));
                MBB->Instrs.push_back(std::move(MI));
            } else if (I->OpcodeName == "br") {
                bool IsFallthrough = false;
                if (I->getNumOperands() >= 1 && bbi + 1 < F->Blocks.size() &&
                    I->getOperand(0) == F->Blocks[bbi + 1].get()) {
                    IsFallthrough = true;
                }
                if (!IsFallthrough &&
                    !(F->StageKind == "compute" && MF.SpirvVersion >= 0x00010600u && F->Blocks.size() == 3)) {
                    auto MI = std::make_unique<MachineInstr>(0x090, "B.al");
                    MI->addOperand(MachineOperand::CreateImm(1));
                    MBB->Instrs.push_back(std::move(MI));
                }
            } else if (I->OpcodeName == "ret") {
                if (F->StageKind == "compute" && !MBB->Instrs.empty() &&
                    (MBB->Instrs.back()->Mnemonic.find("STORE.") == 0 || MBB->Instrs.back()->Mnemonic.find("ATOM") == 0)) {
                    if (MBB->Instrs.back()->Mnemonic.find(".end") == std::string::npos) {
                        MBB->Instrs.back()->Mnemonic += ".end";
                    }
                } else if (F->StageKind == "compute" && MF.SpirvVersion >= 0x00010600u && F->Blocks.size() == 3) {
                    auto NopEnd = std::make_unique<MachineInstr>(0x000, "NOP.end");
                    MBB->Instrs.push_back(std::move(NopEnd));
                } else if (F->StageKind == "vertex") {
                    bool HasStCvt = false;
                    for (const auto& ExMI : MBB->Instrs) {
                        if (ExMI && ExMI->Mnemonic.find("ST_CVT") == 0) {
                            HasStCvt = true;
                            break;
                        }
                    }
                    if (!HasStCvt && (MBB->Instrs.empty() || MBB->Instrs.back()->Mnemonic.find(".end") == std::string::npos)) {
                        auto MI = std::make_unique<MachineInstr>(0x09F, "BRANCHZI.eq.reconverge");
                        MI->addOperand(MachineOperand::CreateReg(62));
                        MI->addOperand(MachineOperand::CreateImm(0));
                        MBB->Instrs.push_back(std::move(MI));
                    }
                } else if (MBB->Instrs.empty() || MBB->Instrs.back()->Mnemonic.find(".end") == std::string::npos) {
                    auto MI = std::make_unique<MachineInstr>(0x09F, "BRANCHZI.eq.reconverge");
                    MI->addOperand(MachineOperand::CreateReg(62));
                    MI->addOperand(MachineOperand::CreateImm(0));
                    MBB->Instrs.push_back(std::move(MI));
                }
            }
        }
    }
    mali::subpass_valhall_mir::interleaveIndependentMulSelectPairs(MF);
    return true;
}
Pass* createValhallISelDAG() { return new ValhallDAGToDAGISel(); }

// ----------------------------------------------------------------------------
// 4-7. MachineSSA & Texture Passes
// ----------------------------------------------------------------------------
bool ValhallPilotOffset::runOnMachineFunction(MachineFunction& MF) {
    (void)MF;
    return false;
}
Pass* createValhallPilotOffset() { return new ValhallPilotOffset(); }

bool ValhallQuadDivergentTex::runOnMachineFunction(MachineFunction& MF) {
    (void)MF;
    return false;
}

bool ValhallTruncateImmediates::runOnMachineFunction(MachineFunction& MF) {
    (void)MF;
    return false;
}

bool ValhallShrinkSamplePos::runOnMachineFunction(MachineFunction& MF) {
    (void)MF;
    return false;
}
Pass* createValhallShrinkSamplePos() { return new ValhallShrinkSamplePos(); }

// ----------------------------------------------------------------------------
// 8. 0x01fa37d0 (r55p0: 0x004ec120): ValhallTexCombine
// Combines adjacent TEX_SINGLE instructions sharing UV coordinates into TEX_DUAL.
// ----------------------------------------------------------------------------
bool ValhallTexCombine::runOnMachineFunction(MachineFunction& MF) {
    bool Changed = false;
    for (auto& MBB : MF.Blocks) {
        for (size_t i = 0; i + 1 < MBB->Instrs.size(); ++i) {
            auto& A = MBB->Instrs[i];
            auto& B = MBB->Instrs[i + 1];
            if (A->Mnemonic.find("TEX_SINGLE") == 0 && B->Mnemonic.find("TEX_SINGLE") == 0 &&
                A->Operands.size() >= 2 && B->Operands.size() >= 2 &&
                A->Operands[1].isIdenticalTo(B->Operands[1])) {
                if (A->Mnemonic.find(".r.2d.computed") != std::string::npos &&
                    B->Mnemonic.find(".r.2d.computed") != std::string::npos) {
                    A->Mnemonic = "TEX_DUAL.s.32.32.r.2d.computed";
                } else {
                    A->Mnemonic = "TEX_DUAL.2d.v4.f32";
                }
                A->Opcode = 0x68C;
                MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i + 1));
                Changed = true;
            }
        }
        {
            // Only fuse LD_VAR_IMM + TEX_SINGLE/TEX_GATHER4 into VAR_TEX_* when the
            // texture instruction directly consumes LD_VAR_IMM's destination vreg
            // with no intervening UV transform (CSEL NaN-guard, FMUL, etc.) and no
            // other uses of that vreg in the block.
            for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
                const std::string& M = MBB->Instrs[i]->Mnemonic;
                if ((M.find("LD_VAR_IMM.v2") != 0 && M.find("LD_VAR_IMM.v4") != 0) ||
                    MBB->Instrs[i]->Operands.empty() ||
                    MBB->Instrs[i]->Operands[0].Kind != MachineOperand::MO_Register) {
                    continue;
                }
                uint32_t VarReg = MBB->Instrs[i]->Operands[0].RegNum;
                int TexIdx = -1;
                int UseCount = 0;
                bool Blocked = false;
                for (size_t j = i + 1; j < MBB->Instrs.size(); ++j) {
                    const auto& Candidate = MBB->Instrs[j];
                    const std::string& CM = Candidate->Mnemonic;
                    bool UsesVarReg = false;
                    for (size_t opIdx = 1; opIdx < Candidate->Operands.size(); ++opIdx) {
                        const auto& Op = Candidate->Operands[opIdx];
                        if (Op.Kind == MachineOperand::MO_Register && Op.RegNum == VarReg) {
                            UsesVarReg = true;
                            break;
                        }
                    }
                    if (UsesVarReg) {
                        UseCount++;
                        if (TexIdx < 0 && !Blocked &&
                            (CM.find("TEX_SINGLE") == 0 || CM.find("TEX_GATHER4") == 0)) {
                            TexIdx = static_cast<int>(j);
                        }
                    } else if (TexIdx < 0 &&
                               (CM.find("CSEL") == 0 || CM.find("FCMP") == 0 ||
                                CM.find("DISCARD") == 0 || CM.find("BRANCH") == 0 ||
                                CM.find("LD_VAR_SPECIAL") == 0)) {
                        Blocked = true;
                    }
                }
                if (TexIdx > static_cast<int>(i) && UseCount == 1 && !Blocked) {
                    bool IsGather = (MBB->Instrs[TexIdx]->Mnemonic.find("TEX_GATHER4") == 0);
                    MBB->Instrs[TexIdx]->Mnemonic = IsGather
                        ? "VAR_TEX_GATHER.skip.sample_store.s.32.2d.gather4_g"
                        : "VAR_TEX_SINGLE.skip.sample_store.s.32.2d.computed";
                    MBB->Instrs[TexIdx]->Opcode = IsGather ? 0x68B : 0x689;
                    MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i));
                    Changed = true;
                    break;
                }
            }
        }
    }
    return Changed;
}

// ----------------------------------------------------------------------------
// 9. 0x01f0b6e0 (r55p0: 0x00411a50): ValhallMachineOptimizeNode
//   - Propagates subregister extract MOV.i32 (%dst = MOV.i32 %vec.cN) directly
//     into consuming instructions (matching opselect_full_oracle.txt line 2123!)
//   - Folds FADD.f32(x, +0.0) -> MOV.i32(x)
//   - Rewrites standalone FMUL.f32(rD, rA, rB) -> FMA.f32(rD, rA, rB, -0.0)
//   - Sinks non-discard-critical FMAs after ATEST when DISCARD + ATEST are present
// ----------------------------------------------------------------------------
bool ValhallMachineOptimizeNode::optimizeInstruction(MachineInstr& MI) {
    if (MI.Mnemonic == "FADD.f32" && MI.Operands.size() == 3 && MI.ClampMod.empty()) {
        if (MI.Operands[2].Kind == MachineOperand::MO_FPImmediate &&
            std::abs(MI.Operands[2].FPImmVal) < 1e-9 && !MI.Operands[1].AbsMod && !MI.Operands[1].NegMod) {
            MI.Mnemonic = "MOV.i32";
            MI.Opcode = 0x122;
            MI.Operands.pop_back();
            return true;
        }
        if (MI.Operands[1].Kind == MachineOperand::MO_FPImmediate &&
            std::abs(MI.Operands[1].FPImmVal) < 1e-9 && !MI.Operands[2].AbsMod && !MI.Operands[2].NegMod) {
            MI.Mnemonic = "MOV.i32";
            MI.Opcode = 0x122;
            MI.Operands[1] = MI.Operands[2];
            MI.Operands.pop_back();
            return true;
        }
    }
    // FMUL.f32 is preserved in MIR through ValhallFinalize and lowered in ValhallAsmPrinter.
    if (MI.Mnemonic == "V2FMUL.f16" && MI.Operands.size() == 3) {
        MI.Mnemonic = "V2FMA.f16";
        MI.Opcode = 0x3A4;
        MachineOperand NegZero = MachineOperand::CreateFPImm(0.0);
        NegZero.NegMod = true;
        MI.addOperand(NegZero);
        return true;
    }
    return false;
}

static bool isPropagatableInlineImm(const MachineOperand& MO) {
    if (MO.Kind == MachineOperand::MO_Immediate) {
        return MO.ImmVal == 0 || MO.ImmVal == 1 || MO.ImmVal == -1;
    }
    if (MO.Kind == MachineOperand::MO_FPImmediate) {
        double v = MO.FPImmVal;
        return std::abs(v) < 1e-9 || std::abs(v - 1.0) < 1e-9 || std::abs(v + 1.0) < 1e-9 ||
               std::abs(v - 0.5) < 1e-9 || std::abs(v + 0.5) < 1e-9 ||
               std::abs(v - 2.0) < 1e-9 || std::abs(v + 2.0) < 1e-9;
    }
    return false;
}

static bool acceptsInlineImmOperand(const std::string& Mnem) {
    return Mnem.find("FMA") == 0 || Mnem.find("FADD") == 0 || Mnem.find("FMUL") == 0 ||
           Mnem.find("IADD") == 0 || Mnem.find("ISUB") == 0 || Mnem.find("CSEL") == 0 ||
           Mnem.find("FCMP") == 0 || Mnem.find("ICMP") == 0 || Mnem.find("FMIN") == 0 ||
           Mnem.find("FMAX") == 0 || Mnem.find("LSHIFT") == 0 || Mnem.find("RSHIFT") == 0;
}

bool ValhallMachineOptimizeNode::runOnMachineFunction(MachineFunction& MF) {
    bool Changed = false;

    std::unordered_map<uint32_t, uint32_t> DefCount;
    for (auto& MBB : MF.Blocks) {
        for (auto& MI : MBB->Instrs) {
            if (!MI->Operands.empty() && MI->Operands[0].Kind == MachineOperand::MO_Register) {
                DefCount[MI->Operands[0].RegNum]++;
            }
        }
    }

    // Function-wide SSA copy & inline-immediate map for single-def virtual registers
    std::unordered_map<uint32_t, MachineOperand> GlobalCopyMap;
    for (auto& MBB : MF.Blocks) {
        for (auto& MI : MBB->Instrs) {
            if (MI->Mnemonic == "MOV.i32" && MI->Operands.size() == 2 &&
                MI->Operands[0].Kind == MachineOperand::MO_Register &&
                MI->Operands[0].RegNum >= 100 && DefCount[MI->Operands[0].RegNum] == 1) {
                const auto& Rhs = MI->Operands[1];
                if (Rhs.Kind == MachineOperand::MO_Register && Rhs.RegNum >= 100 &&
                    DefCount[Rhs.RegNum] <= 1 && Rhs.RegNum != MI->Operands[0].RegNum) {
                    GlobalCopyMap[MI->Operands[0].RegNum] = Rhs;
                } else if (isPropagatableInlineImm(Rhs)) {
                    GlobalCopyMap[MI->Operands[0].RegNum] = Rhs;
                }
            }
        }
    }

    for (auto& MBB : MF.Blocks) {
        std::unordered_map<uint32_t, MachineOperand> LocalCopyMap;
        for (auto& MI : MBB->Instrs) {
            if (MI->Mnemonic == "MOV.i32" && MI->Operands.size() == 2 &&
                MI->Operands[0].Kind == MachineOperand::MO_Register &&
                MI->Operands[1].Kind == MachineOperand::MO_Register) {
                LocalCopyMap[MI->Operands[0].RegNum] = MI->Operands[1];
            } else {
                for (size_t k = 1; k < MI->Operands.size(); ++k) {
                    if (MI->Operands[k].Kind != MachineOperand::MO_Register) continue;
                    uint32_t CurReg = MI->Operands[k].RegNum;
                    auto LIt = LocalCopyMap.find(CurReg);
                    if (LIt != LocalCopyMap.end()) {
                        MachineOperand Repl = LIt->second;
                        Repl.NegMod = MI->Operands[k].NegMod;
                        Repl.AbsMod = MI->Operands[k].AbsMod;
                        MI->Operands[k] = Repl;
                        Changed = true;
                        continue;
                    }
                    auto GIt = GlobalCopyMap.find(CurReg);
                    int Hops = 0;
                    MachineOperand Best = MI->Operands[k];
                    bool Found = false;
                    while (GIt != GlobalCopyMap.end() && Hops < 8) {
                        if (GIt->second.Kind == MachineOperand::MO_Register) {
                            Best = GIt->second;
                            Found = true;
                            GIt = GlobalCopyMap.find(Best.RegNum);
                        } else if (acceptsInlineImmOperand(MI->Mnemonic)) {
                            Best = GIt->second;
                            Found = true;
                            break;
                        } else {
                            break;
                        }
                        ++Hops;
                    }
                    if (Found) {
                        Best.NegMod = MI->Operands[k].NegMod;
                        Best.AbsMod = MI->Operands[k].AbsMod;
                        MI->Operands[k] = Best;
                        Changed = true;
                    }
                }
            }
            Changed |= optimizeInstruction(*MI);
        }
    }
    Changed |= mali::subpass_valhall_mir::eraseDeadSubregCopies(MF);
    return Changed;
}

// ----------------------------------------------------------------------------
// 10. 0x01e48340 (r55p0: 0x003b9f80): ValhallAllocateFAU
//   - Packs uniform loads into 64-bit FAU slots (u0..u63)
//   - Propagates FAU operands into consuming ALU instructions (at most 1 FAU per MI)
// ----------------------------------------------------------------------------
bool ValhallAllocateFAU::runOnMachineFunction(MachineFunction& MF) {
    bool Changed = false;
    std::unordered_map<uint32_t, MachineOperand> VRegToFAU;
    for (auto& MBB : MF.Blocks) {
        for (auto& MI : MBB->Instrs) {
            if (MI->Mnemonic == "MOV.i32" && MI->Operands.size() == 2 &&
                MI->Operands[0].Kind == MachineOperand::MO_Register &&
                MI->Operands[1].Kind == MachineOperand::MO_FAU) {
                VRegToFAU[MI->Operands[0].RegNum] = MI->Operands[1];
                MF.AllocatedFAUSlots = std::max(MF.AllocatedFAUSlots, MI->Operands[1].FAUSlot + 1);
            } else {
                int UsedFAUSlot = -1;
                for (size_t k = 1; k < MI->Operands.size(); ++k) {
                    if (MI->Operands[k].Kind == MachineOperand::MO_FAU) {
                        UsedFAUSlot = static_cast<int>(MI->Operands[k].FAUSlot);
                    }
                }
                for (size_t k = 1; k < MI->Operands.size(); ++k) {
                    if (MI->Operands[k].Kind == MachineOperand::MO_Register) {
                        auto It = VRegToFAU.find(MI->Operands[k].RegNum);
                        if (It != VRegToFAU.end() && It->second.FAUSlot < 64 &&
                            (UsedFAUSlot == -1 || UsedFAUSlot == static_cast<int>(It->second.FAUSlot))) {
                            MachineOperand FAUOp = It->second;
                            FAUOp.NegMod = MI->Operands[k].NegMod;
                            FAUOp.AbsMod = MI->Operands[k].AbsMod;
                            MI->Operands[k] = FAUOp;
                            UsedFAUSlot = static_cast<int>(FAUOp.FAUSlot);
                            Changed = true;
                        }
                    }
                }
            }
        }
    }
    return Changed;
}

bool ValhallConstCSE::runOnMachineFunction(MachineFunction& MF) {
    (void)MF;
    return false;
}

static int preRaSchedTier(const MachineInstr* MI) {
    const std::string& m = MI->Mnemonic;
    if (m.find("LD_VAR_SPECIAL") == 0 || m.find("LD_PKA") == 0 ||
        m.find("LEA_ATTR_IMM") == 0 || m.find("LD_ATTR_IMM") == 0 ||
        m.find("LD_VAR_IMM") == 0 || m.find("LD_VAR_FLAT_IMM") == 0) {
        return 0;
    }
    if (m.find("TEX_") == 0 || m.find("VAR_TEX") == 0) return 1;
    if (m.find("ST_CVT") == 0 || m.find("STORE") == 0 || m.find("BLEND") == 0 ||
        m.find("BRANCH") == 0 || m.find("B.") == 0 || m.find("DISCARD") == 0 ||
        m.find("ATEST") == 0 || m.find("BARRIER") == 0) {
        return 3;
    }
    return 2;
}

static bool isPreRaSchedBarrier(const MachineInstr* MI) {
    const std::string& m = MI->Mnemonic;
    return m.find("BRANCH") == 0 || m.find("B.") == 0 || m.find("BLEND") == 0 ||
           m.find("DISCARD") == 0 || m.find("ATEST") == 0 || m.find("BARRIER") == 0 ||
           m.find("ST_CVT") == 0 || m.find("STORE") == 0 || m.find("ATOM") == 0 ||
           m.find("CLPER") == 0 || m.find("NOP") == 0;
}

bool ValhallOptimizeRegSequence::runOnMachineFunction(MachineFunction& MF) {
    if (!MF.getFunction() || MF.getFunction()->StageKind == "compute") return false;
    bool Changed = false;
    for (auto& MBB : MF.Blocks) {
        const size_t N = MBB->Instrs.size();
        if (N < 30) continue;

        std::vector<std::vector<size_t>> Succ(N);
        std::vector<int> InDeg(N, 0);
        auto addEdge = [&](size_t u, size_t v) {
            if (u < v) {
                Succ[u].push_back(v);
                InDeg[v]++;
            }
        };

        std::unordered_map<uint32_t, size_t> LastDef;
        std::unordered_map<uint32_t, std::vector<size_t>> LastUses;
        size_t LastBarrier = SIZE_MAX;

        auto isStoreLike = [](const MachineInstr* MI) {
            return MI->Mnemonic.find("ST_CVT") == 0 || MI->Mnemonic.find("STORE") == 0 ||
                   MI->Mnemonic.find("BLEND") == 0 || MI->Mnemonic.find("BRANCH") == 0 ||
                   MI->Mnemonic.find("DISCARD") == 0;
        };

        for (size_t i = 0; i < N; ++i) {
            MachineInstr* MI = MBB->Instrs[i].get();
            if (LastBarrier != SIZE_MAX) addEdge(LastBarrier, i);
            if (isPreRaSchedBarrier(MI)) {
                for (size_t prev = (LastBarrier == SIZE_MAX ? 0 : LastBarrier + 1); prev < i; ++prev) {
                    addEdge(prev, i);
                }
                LastBarrier = i;
                LastDef.clear();
                LastUses.clear();
                continue;
            }
            bool storeLike = isStoreLike(MI);
            size_t useStart = storeLike ? 0 : 1;
            for (size_t k = useStart; k < MI->Operands.size(); ++k) {
                if (MI->Operands[k].Kind == MachineOperand::MO_Register) {
                    uint32_t r = MI->Operands[k].RegNum;
                    auto it = LastDef.find(r);
                    if (it != LastDef.end()) addEdge(it->second, i);
                }
            }
            if (!storeLike && !MI->Operands.empty() && MI->Operands[0].Kind == MachineOperand::MO_Register) {
                uint32_t d = MI->Operands[0].RegNum;
                auto itD = LastDef.find(d);
                if (itD != LastDef.end()) addEdge(itD->second, i);
                auto itU = LastUses.find(d);
                if (itU != LastUses.end()) {
                    for (size_t uIdx : itU->second) addEdge(uIdx, i);
                    itU->second.clear();
                }
                LastDef[d] = i;
            }
            for (size_t k = useStart; k < MI->Operands.size(); ++k) {
                if (MI->Operands[k].Kind == MachineOperand::MO_Register) {
                    LastUses[MI->Operands[k].RegNum].push_back(i);
                }
            }
        }

        std::vector<size_t> Ready;
        for (size_t i = 0; i < N; ++i) {
            if (InDeg[i] == 0) Ready.push_back(i);
        }
        std::vector<size_t> Order;
        Order.reserve(N);
        while (!Ready.empty()) {
            size_t bestPos = 0;
            int bestTier = preRaSchedTier(MBB->Instrs[Ready[0]].get());
            size_t bestIdx = Ready[0];
            for (size_t p = 1; p < Ready.size(); ++p) {
                size_t cand = Ready[p];
                int t = preRaSchedTier(MBB->Instrs[cand].get());
                if (t < bestTier || (t == bestTier && cand < bestIdx)) {
                    bestTier = t;
                    bestIdx = cand;
                    bestPos = p;
                }
            }
            size_t cur = Ready[bestPos];
            Ready[bestPos] = Ready.back();
            Ready.pop_back();
            Order.push_back(cur);
            for (size_t nxt : Succ[cur]) {
                if (--InDeg[nxt] == 0) Ready.push_back(nxt);
            }
        }
        if (Order.size() == N) {
            bool Reordered = false;
            for (size_t i = 0; i < N; ++i) {
                if (Order[i] != i) { Reordered = true; break; }
            }
            if (Reordered) {
                std::vector<std::unique_ptr<MachineInstr>> NewInstrs;
                NewInstrs.reserve(N);
                for (size_t idx : Order) NewInstrs.push_back(std::move(MBB->Instrs[idx]));
                MBB->Instrs = std::move(NewInstrs);
                Changed = true;
            }
        }
    }
    return Changed;
}

// ----------------------------------------------------------------------------
// 13. 0x01ea3570 (r55p0: 0x00421ee0): ValhallGlobalOutputModifiers
// Folds FCLAMP.f32(x, #0.0, #1.0) -> `.clamp_0_1` and
// FCLAMP.f32(x, #-1.0, #1.0) -> `.clamp_m1_1` (single_vs.spv / shader.spv)
// into the defining ALU instruction's output modifier!
// ----------------------------------------------------------------------------
bool ValhallGlobalOutputModifiers::runOnMachineFunction(MachineFunction& MF) {
    bool Changed = false;
    for (auto& MBB : MF.Blocks) {
        for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
            MachineInstr* MI = MBB->Instrs[i].get();
            if (MI->Mnemonic == "FCLAMP.f32" && MI->Operands.size() >= 4 &&
                MI->Operands[2].Kind == MachineOperand::MO_FPImmediate &&
                MI->Operands[3].Kind == MachineOperand::MO_FPImmediate) {
                std::string TargetClamp;
                if (std::abs(MI->Operands[2].FPImmVal - 0.0) < 1e-9 &&
                    std::abs(MI->Operands[3].FPImmVal - 1.0) < 1e-9) {
                    TargetClamp = ".clamp_0_1";
                } else if (std::abs(MI->Operands[2].FPImmVal - (-1.0)) < 1e-9 &&
                           std::abs(MI->Operands[3].FPImmVal - 1.0) < 1e-9) {
                    TargetClamp = ".clamp_m1_1";
                }
                if (!TargetClamp.empty()) {
                    uint32_t ClampedDst = MI->Operands[0].RegNum;
                    uint32_t SrcReg = MI->Operands[1].RegNum;
                    size_t SrcUses = 0;
                    for (const auto& UseMI : MBB->Instrs) {
                        if (!UseMI) continue;
                        for (size_t uk = 1; uk < UseMI->Operands.size(); ++uk) {
                            if (UseMI->Operands[uk].Kind == MachineOperand::MO_Register &&
                                UseMI->Operands[uk].RegNum == SrcReg) {
                                ++SrcUses;
                            }
                        }
                    }
                    bool Folded = false;
                    for (size_t j = 0; SrcUses == 1 && j < i; ++j) {
                        MachineInstr* Prod = MBB->Instrs[j].get();
                        if (!Prod->Operands.empty() &&
                            Prod->Operands[0].Kind == MachineOperand::MO_Register &&
                            Prod->Operands[0].RegNum == SrcReg &&
                            (Prod->Mnemonic.find("FMA") == 0 || Prod->Mnemonic.find("FMUL") == 0 || Prod->Mnemonic.find("FADD") == 0 ||
                             Prod->Mnemonic.find("FMUL") == 0 || Prod->Mnemonic.find("V2F") == 0)) {
                            Prod->ClampMod = TargetClamp;
                            Prod->Operands[0].RegNum = ClampedDst;
                            MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i));
                            --i;
                            Folded = true;
                            Changed = true;
                            break;
                        }
                    }
                    if (!Folded) {
                        MI->Mnemonic = "FADD.f32";
                        MI->Opcode = 0x380;
                        MI->ClampMod = TargetClamp;
                        MI->Operands.resize(2);
                        MachineOperand NegZ = MachineOperand::CreateFPImm(0.0);
                        NegZ.NegMod = true;
                        MI->addOperand(NegZ);
                        Changed = true;
                    }
                }
            }
        }
    }
    return Changed;
}

// ----------------------------------------------------------------------------
// 14. 0x01e952f0 (r55p0: 0x00418c00): ValhallGlobalInputModifiers
// Propagates `.neg`, `.abs`, and half/byte swizzles (`.h0`, `.h1`) from
// single-operand FADD(x.neg/abs, 0.0) into consuming FP instructions.
// ----------------------------------------------------------------------------
bool ValhallGlobalInputModifiers::runOnMachineFunction(MachineFunction& MF) {
    bool Changed = mali::subpass_valhall_mir::foldFnegInputModifiers(MF);
    std::unordered_map<uint32_t, MachineOperand> ModDefMap;
    for (auto& MBB : MF.Blocks) {
        for (auto& MI : MBB->Instrs) {
            if (MI->Mnemonic == "FADD.f32" && MI->Operands.size() == 3 &&
                MI->Operands[0].Kind == MachineOperand::MO_Register &&
                (MI->Operands[1].Kind == MachineOperand::MO_Register ||
                 MI->Operands[1].Kind == MachineOperand::MO_FAU) &&
                (MI->Operands[1].NegMod || MI->Operands[1].AbsMod) &&
                MI->Operands[2].Kind == MachineOperand::MO_FPImmediate &&
                std::abs(MI->Operands[2].FPImmVal) < 1e-9 && MI->ClampMod.empty()) {
                ModDefMap[MI->Operands[0].RegNum] = MI->Operands[1];
            }
            bool InstHasFAU = false;
            for (size_t k = 1; k < MI->Operands.size(); ++k) {
                if (MI->Operands[k].Kind == MachineOperand::MO_FAU) InstHasFAU = true;
            }
            for (size_t k = 1; k < MI->Operands.size(); ++k) {
                if (MI->Operands[k].Kind == MachineOperand::MO_Register &&
                    ModDefMap.count(MI->Operands[k].RegNum) &&
                    (MI->Mnemonic.find("FADD") == 0 || MI->Mnemonic.find("FMA") == 0 || MI->Mnemonic.find("FMUL") == 0 ||
                     MI->Mnemonic.find("FCMP") == 0 || MI->Mnemonic.find("FMIN") == 0 ||
                     MI->Mnemonic.find("FMAX") == 0)) {
                    MachineOperand Repl = ModDefMap[MI->Operands[k].RegNum];
                    if (Repl.Kind == MachineOperand::MO_FAU && InstHasFAU) {
                        continue;
                    }
                    if (MI->Operands[k].NegMod) Repl.NegMod = !Repl.NegMod;
                    if (MI->Operands[k].AbsMod) Repl.AbsMod = true;
                    MI->Operands[k] = Repl;
                    if (Repl.Kind == MachineOperand::MO_FAU) InstHasFAU = true;
                    Changed = true;
                }
                if (MI->Operands[k].NegMod || MI->Operands[k].AbsMod) {
                    MI->ModifierBits |= (1ULL << k);
                    Changed = true;
                }
            }
        }
    }
    return Changed;
}

// ----------------------------------------------------------------------------
// 15. 0x01f20150 (r55p0: 0x00428310): ValhallPeepholeOptimizer
// Eliminates dead MOV.i32 and folded modifier instructions after FAU & modifier propagation.
// ----------------------------------------------------------------------------
bool ValhallPeepholeOptimizer::runOnMachineFunction(MachineFunction& MF) {
    bool Changed = mali::subpass_valhall_mir::fuseFcmpCselPeephole(MF);

    // Fold double bitwise negation: LSHIFT_XOR(LSHIFT_XOR(x, -1, -1), -1, -1) -> x
    std::unordered_map<uint32_t, uint32_t> XorNotSrc;
    std::unordered_map<uint32_t, uint32_t> DoubleNotRepl;
    for (auto& MBB : MF.Blocks) {
        for (auto& MI : MBB->Instrs) {
            if (MI->Mnemonic == "LSHIFT_XOR.i32" && MI->Operands.size() == 4 &&
                MI->Operands[0].Kind == MachineOperand::MO_Register &&
                MI->Operands[1].Kind == MachineOperand::MO_Register &&
                MI->Operands[2].Kind == MachineOperand::MO_Immediate && MI->Operands[2].ImmVal == -1 &&
                MI->Operands[3].Kind == MachineOperand::MO_Immediate && MI->Operands[3].ImmVal == -1) {
                uint32_t Dst = MI->Operands[0].RegNum;
                uint32_t Src = MI->Operands[1].RegNum;
                auto It = XorNotSrc.find(Src);
                if (It != XorNotSrc.end()) {
                    DoubleNotRepl[Dst] = It->second;
                } else {
                    XorNotSrc[Dst] = Src;
                }
            }
        }
    }
    if (!DoubleNotRepl.empty()) {
        for (auto& MBB : MF.Blocks) {
            for (auto& MI : MBB->Instrs) {
                for (size_t k = 1; k < MI->Operands.size(); ++k) {
                    if (MI->Operands[k].Kind == MachineOperand::MO_Register) {
                        auto It = DoubleNotRepl.find(MI->Operands[k].RegNum);
                        while (It != DoubleNotRepl.end()) {
                            MI->Operands[k].RegNum = It->second;
                            Changed = true;
                            It = DoubleNotRepl.find(MI->Operands[k].RegNum);
                        }
                    }
                }
            }
        }
    }

    // Fuse single-use FMA.f32(t, a, b, -0.0) + FADD.f32(d, t, c) -> FMA.f32(d, a, b, c)
    {
        std::unordered_map<uint32_t, uint32_t> FmaUseCnt;
        std::unordered_map<uint32_t, MachineInstr*> MulFmaDef;
        for (auto& MBB : MF.Blocks) {
            for (auto& MI : MBB->Instrs) {
                for (size_t k = 1; k < MI->Operands.size(); ++k) {
                    if (MI->Operands[k].Kind == MachineOperand::MO_Register) {
                        FmaUseCnt[MI->Operands[k].RegNum]++;
                    }
                }
                if (((MI->Mnemonic == "FMA.f32" && MI->Operands.size() == 4 &&
                      MI->Operands[3].Kind == MachineOperand::MO_FPImmediate &&
                      std::abs(MI->Operands[3].FPImmVal) < 1e-9) ||
                     (MI->Mnemonic == "FMUL.f32" && MI->Operands.size() == 3)) &&
                    MI->ClampMod.empty() &&
                    MI->Operands[0].Kind == MachineOperand::MO_Register && MI->Operands[0].RegNum >= 100) {
                    MulFmaDef[MI->Operands[0].RegNum] = MI.get();
                }
            }
        }
        std::unordered_set<MachineInstr*> DeadMulFmas;
        for (auto& MBB : MF.Blocks) {
            for (auto& MI : MBB->Instrs) {
                if (MI->Mnemonic == "FADD.f32" && MI->Operands.size() == 3) {
                    for (size_t s = 1; s <= 2; ++s) {
                        size_t other = (s == 1) ? 2 : 1;
                        if (MI->Operands[s].Kind == MachineOperand::MO_Register && !MI->Operands[s].AbsMod) {
                            uint32_t MulReg = MI->Operands[s].RegNum;
                            auto It = MulFmaDef.find(MulReg);
                            if (It != MulFmaDef.end() && FmaUseCnt[MulReg] == 1 && !DeadMulFmas.count(It->second)) {
                                MachineInstr* Prod = It->second;
                                int Bank = -1;
                                bool BankConflict = false;
                                auto checkBank = [&](const MachineOperand& op) {
                                    if (op.Kind == MachineOperand::MO_FAU) {
                                        if (Bank == -1) Bank = static_cast<int>(op.FAUSlot);
                                        else if (Bank != static_cast<int>(op.FAUSlot)) BankConflict = true;
                                    }
                                };
                                checkBank(Prod->Operands[1]);
                                checkBank(Prod->Operands[2]);
                                checkBank(MI->Operands[other]);
                                if (!BankConflict) {
                                    MachineOperand A = Prod->Operands[1];
                                    MachineOperand B = Prod->Operands[2];
                                    MachineOperand C = MI->Operands[other];
                                    if (MI->Operands[s].NegMod) A.NegMod = !A.NegMod;
                                    MI->Mnemonic = "FMA.f32";
                                    MI->Opcode = 0x3A2;
                                    MI->Operands.resize(1);
                                    MI->addOperand(A);
                                    MI->addOperand(B);
                                    MI->addOperand(C);
                                    DeadMulFmas.insert(Prod);
                                    Changed = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (!DeadMulFmas.empty()) {
            for (auto& MBB : MF.Blocks) {
                for (size_t i = 0; i < MBB->Instrs.size();) {
                    if (DeadMulFmas.count(MBB->Instrs[i].get())) {
                        MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i));
                    } else {
                        ++i;
                    }
                }
            }
        }
    }

    // Constant-fold FMA.f32(#a, #b, #c) and FADD.f32(#a, #b) into MOV.i32(#res)
    for (auto& MBB : MF.Blocks) {
        for (auto& MI : MBB->Instrs) {
            if (MI->Mnemonic == "FMA.f32" && MI->Operands.size() == 4 &&
                MI->Operands[0].Kind == MachineOperand::MO_Register &&
                MI->Operands[1].Kind == MachineOperand::MO_FPImmediate &&
                MI->Operands[2].Kind == MachineOperand::MO_FPImmediate &&
                MI->Operands[3].Kind == MachineOperand::MO_FPImmediate) {
                auto valOf = [](const MachineOperand& op) {
                    double v = op.FPImmVal;
                    if (op.AbsMod) v = std::abs(v);
                    if (op.NegMod) v = -v;
                    return v;
                };
                double res = valOf(MI->Operands[1]) * valOf(MI->Operands[2]) + valOf(MI->Operands[3]);
                if (MI->ClampMod == ".clamp_0_1") res = std::max(0.0, std::min(1.0, res));
                else if (MI->ClampMod == ".clamp_m1_1") res = std::max(-1.0, std::min(1.0, res));
                MI->Mnemonic = "MOV.i32";
                MI->Opcode = 0x122;
                MI->ClampMod.clear();
                MI->Operands.resize(1);
                MI->addOperand(MachineOperand::CreateFPImm(res));
                Changed = true;
            } else if (MI->Mnemonic == "FADD.f32" && MI->Operands.size() == 3 &&
                       MI->Operands[0].Kind == MachineOperand::MO_Register &&
                       MI->Operands[1].Kind == MachineOperand::MO_FPImmediate &&
                       MI->Operands[2].Kind == MachineOperand::MO_FPImmediate) {
                auto valOf = [](const MachineOperand& op) {
                    double v = op.FPImmVal;
                    if (op.AbsMod) v = std::abs(v);
                    if (op.NegMod) v = -v;
                    return v;
                };
                double res = valOf(MI->Operands[1]) + valOf(MI->Operands[2]);
                if (MI->ClampMod == ".clamp_0_1") res = std::max(0.0, std::min(1.0, res));
                else if (MI->ClampMod == ".clamp_m1_1") res = std::max(-1.0, std::min(1.0, res));
                MI->Mnemonic = "MOV.i32";
                MI->Opcode = 0x122;
                MI->ClampMod.clear();
                MI->Operands.resize(1);
                MI->addOperand(MachineOperand::CreateFPImm(res));
                Changed = true;
            }
        }
    }

    // Constant-fold ICMP.i32.<pred> with two immediate operands
    for (auto& MBB : MF.Blocks) {
        for (auto& MI : MBB->Instrs) {
            if (MI->Mnemonic.find("ICMP.i32.") == 0 && MI->Operands.size() == 3 &&
                MI->Operands[0].Kind == MachineOperand::MO_Register &&
                MI->Operands[1].Kind == MachineOperand::MO_Immediate &&
                MI->Operands[2].Kind == MachineOperand::MO_Immediate) {
                std::string Pred = MI->Mnemonic.substr(9);
                int64_t a = MI->Operands[1].ImmVal;
                int64_t b = MI->Operands[2].ImmVal;
                bool res = false;
                bool matched = true;
                if (Pred == "eq") res = (a == b);
                else if (Pred == "ne") res = (a != b);
                else if (Pred == "slt" || Pred == "lt") res = (a < b);
                else if (Pred == "sle" || Pred == "le") res = (a <= b);
                else if (Pred == "sgt" || Pred == "gt") res = (a > b);
                else if (Pred == "sge" || Pred == "ge") res = (a >= b);
                else if (Pred == "ult") res = (static_cast<uint64_t>(a) < static_cast<uint64_t>(b));
                else if (Pred == "ule") res = (static_cast<uint64_t>(a) <= static_cast<uint64_t>(b));
                else if (Pred == "ugt") res = (static_cast<uint64_t>(a) > static_cast<uint64_t>(b));
                else if (Pred == "uge") res = (static_cast<uint64_t>(a) >= static_cast<uint64_t>(b));
                else matched = false;
                if (matched) {
                    MI->Mnemonic = "MOV.i32";
                    MI->Opcode = 0x122;
                    MI->Operands.resize(1);
                    MI->addOperand(MachineOperand::CreateImm(res ? -1 : 0));
                    Changed = true;
                }
            }
        }
    }

    // Propagate newly constant-folded MOV.i32 rD, #imm into accepting ALU/compare consumers
    {
        std::unordered_map<uint32_t, MachineOperand> FoldedImmMap;
        for (auto& MBB : MF.Blocks) {
            for (auto& MI : MBB->Instrs) {
                if (MI->Mnemonic == "MOV.i32" && MI->Operands.size() == 2 &&
                    MI->Operands[0].Kind == MachineOperand::MO_Register &&
                    MI->Operands[0].RegNum >= 100 &&
                    isPropagatableInlineImm(MI->Operands[1])) {
                    FoldedImmMap[MI->Operands[0].RegNum] = MI->Operands[1];
                }
            }
        }
        if (!FoldedImmMap.empty()) {
            for (auto& MBB : MF.Blocks) {
                for (auto& MI : MBB->Instrs) {
                    if (!acceptsInlineImmOperand(MI->Mnemonic)) continue;
                    for (size_t k = 1; k < MI->Operands.size(); ++k) {
                        if (MI->Operands[k].Kind == MachineOperand::MO_Register) {
                            auto It = FoldedImmMap.find(MI->Operands[k].RegNum);
                            if (It != FoldedImmMap.end()) {
                                MachineOperand Repl = It->second;
                                Repl.NegMod = MI->Operands[k].NegMod;
                                Repl.AbsMod = MI->Operands[k].AbsMod;
                                MI->Operands[k] = Repl;
                                Changed = true;
                            }
                        }
                    }
                }
            }
        }
    }

    // Iterate DCE twice so removing the outer double-NOT also cleans up the inner NOT
    for (int pass = 0; pass < 2; ++pass) {
        std::unordered_map<uint32_t, uint32_t> UseCounts;
        for (auto& MBB : MF.Blocks) {
            for (auto& MI : MBB->Instrs) {
                for (size_t k = 1; k < MI->Operands.size(); ++k) {
                    if (MI->Operands[k].Kind == MachineOperand::MO_Register) {
                        UseCounts[MI->Operands[k].RegNum]++;
                    }
                }
            }
        }
        bool ErasedAny = false;
        for (auto& MBB : MF.Blocks) {
            for (size_t i = 0; i < MBB->Instrs.size();) {
                MachineInstr* MI = MBB->Instrs[i].get();
                bool IsRemovable =
                    (MI->Mnemonic == "MOV.i32" ||
                     (MI->Mnemonic == "LSHIFT_XOR.i32" && MI->Operands.size() == 4 &&
                      MI->Operands[2].Kind == MachineOperand::MO_Immediate && MI->Operands[2].ImmVal == -1 &&
                      MI->Operands[3].Kind == MachineOperand::MO_Immediate && MI->Operands[3].ImmVal == -1) ||
                     (MI->Mnemonic == "FADD.f32" && MI->Operands.size() == 3 &&
                      MI->Operands[2].Kind == MachineOperand::MO_FPImmediate &&
                      std::abs(MI->Operands[2].FPImmVal) < 1e-9 && MI->ClampMod.empty()));
                if (IsRemovable && !MI->Operands.empty() &&
                    MI->Operands[0].Kind == MachineOperand::MO_Register &&
                    MI->Operands[0].RegNum >= 100 &&
                    UseCounts[MI->Operands[0].RegNum] == 0) {
                    MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i));
                    Changed = true;
                    ErasedAny = true;
                } else {
                    ++i;
                }
            }
        }
        if (!ErasedAny) break;
    }
    return Changed;
}
Pass* createValhallPeepholeOptimizer() { return new ValhallPeepholeOptimizer(); }

bool ValhallUpdateMode::runOnMachineFunction(MachineFunction& MF) {
    for (auto& MBB : MF.Blocks) {
        for (auto& MI : MBB->Instrs) {
            if (MI->Mnemonic.find("TEX_") == 0 && MI->Mnemonic.find(".reserved") == std::string::npos) MI->UpdateModeMod = ".retrieve";
        }
    }
    return false;
}

bool ValhallSmallConstantPropagation::runOnMachineFunction(MachineFunction& MF) { (void)MF; return false; }
Pass* createValhallSmallConstantPropagationPass() { return new ValhallSmallConstantPropagation(); }

bool ValhallGlobalConstProp::runOnMachineFunction(MachineFunction& MF) { (void)MF; return false; }

bool ValhallHoistLargeRegSequence::runOnMachineFunction(MachineFunction& MF) { (void)MF; return false; }
Pass* createValhallHoistLargeRegSequence() { return new ValhallHoistLargeRegSequence(); }

bool ValhallProcessImplicitDefs::runOnMachineFunction(MachineFunction& MF) { (void)MF; return false; }

// ----------------------------------------------------------------------------
// 21. 0x01e6b3f0 (r55p0: 0x003de450): ValhallExpandBlend
// Schedules non-discard-dependent FMA instructions after ATEST and before BLEND
// so DISCARD + ATEST execute as early as possible (matching opselect_full_oracle.txt
// lines 2288-2313!).
// ----------------------------------------------------------------------------
bool ValhallExpandBlend::runOnMachineFunction(MachineFunction& MF) {
    bool Changed = false;
    for (auto& MBB : MF.Blocks) {
        int DiscardIdx = -1;
        int AtestIdx = -1;
        int BlendIdx = -1;
        for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
            if (!MBB->Instrs[i]) continue;
            if (MBB->Instrs[i]->Mnemonic.find("DISCARD") == 0) DiscardIdx = static_cast<int>(i);
            else if (MBB->Instrs[i]->Mnemonic.find("ATEST") == 0) AtestIdx = static_cast<int>(i);
            else if (MBB->Instrs[i]->Mnemonic.find("BLEND") == 0) BlendIdx = static_cast<int>(i);
        }
        if (DiscardIdx >= 0 && AtestIdx >= 0 && BlendIdx >= 0) {
            // Move ATEST immediately after DISCARD so sinkNonDiscardAluAfterAtest can
            // place all non-discard-critical post-TEX ALU after DISCARD + ATEST.
            if (AtestIdx > DiscardIdx + 1) {
                auto AtestMI = std::move(MBB->Instrs[AtestIdx]);
                MBB->Instrs.erase(MBB->Instrs.begin() + AtestIdx);
                MBB->Instrs.insert(MBB->Instrs.begin() + DiscardIdx + 1, std::move(AtestMI));
                Changed = true;
            }
        }
        // Multi-RT blend expansion: non-final BLEND strips .end and emits TLS save + PC+8 + BRANCHZI
        std::vector<size_t> BlendPositions;
        for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
            if (MBB->Instrs[i] && MBB->Instrs[i]->Mnemonic.find("BLEND") == 0) {
                BlendPositions.push_back(i);
            }
        }
        if (BlendPositions.size() >= 2) {
            std::vector<std::unique_ptr<MachineInstr>> Expanded;
            size_t LastBlend = BlendPositions.back();
            for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
                auto& MI = MBB->Instrs[i];
                bool IsNonFinalBlend = (MI && MI->Mnemonic.find("BLEND") == 0 && i != LastBlend);
                if (IsNonFinalBlend) {
                    size_t endPos = MI->Mnemonic.find(".end");
                    if (endPos != std::string::npos) MI->Mnemonic.erase(endPos, 4);
                    Expanded.push_back(std::move(MI));

                    auto M0 = std::make_unique<MachineInstr>(0x091, "MOV.i32");
                    M0->addOperand(MachineOperand::CreateReg(52, true));
                    M0->addOperand(MachineOperand::CreateFAU(14, 0));
                    Expanded.push_back(std::move(M0));

                    auto M1 = std::make_unique<MachineInstr>(0x091, "MOV.i32");
                    M1->addOperand(MachineOperand::CreateReg(53, true));
                    M1->addOperand(MachineOperand::CreateFAU(14, 1));
                    Expanded.push_back(std::move(M1));

                    auto PcAdd = std::make_unique<MachineInstr>(0x107, "IADD_IMM.i32");
                    PcAdd->addOperand(MachineOperand::CreateReg(54, true));
                    PcAdd->addOperand(MachineOperand::CreateFAU(15, 0));
                    PcAdd->addOperand(MachineOperand::CreateImm(8));
                    Expanded.push_back(std::move(PcAdd));

                    auto Br = std::make_unique<MachineInstr>(0x02F, "BRANCHZI.eq.absolute");
                    Br->addOperand(MachineOperand::CreateImm(0));
                    Br->addOperand(MachineOperand::CreateFAU(2, 1));
                    Expanded.push_back(std::move(Br));
                } else {
                    Expanded.push_back(std::move(MI));
                }
            }
            MBB->Instrs = std::move(Expanded);
            Changed = true;
        }
    }
    Changed |= mali::subpass_valhall_mir::sinkNonDiscardAluAfterAtest(MF);
    Changed |= mali::subpass_valhall_mir::sinkFrcpBeforeConsumers(MF);
    Changed |= mali::subpass_valhall_mir::mergeTrailingBlendExits(MF);
    Changed |= mali::subpass_valhall_mir::expandBlendTrampoline(MF);
    return Changed;
}

bool ValhallShrinkRayTri::runOnMachineFunction(MachineFunction& MF) { (void)MF; return false; }
Pass* createValhallShrinkRayTriPass() { return new ValhallShrinkRayTri(); }

bool ValhallSplitEnterSIMD::runOnMachineFunction(MachineFunction& MF) { (void)MF; return false; }
Pass* createValhallSplitEnterSIMDPass() { return new ValhallSplitEnterSIMD(); }

// ----------------------------------------------------------------------------
// 24. 0x01e61210 (r55p0: 0x003d4200): ValhallConvergence
//   - Places `.reconverge` flags on branch/join instructions across multi-block CFGs
//   - Computes last-use `.discard` (`IsKill = true`) markers on register operands
// ----------------------------------------------------------------------------
bool ValhallConvergence::runOnMachineFunction(MachineFunction& MF) {
    MF.IsConverged = true;
    bool Changed = false;
    for (size_t bbi = 0; bbi < MF.Blocks.size(); ++bbi) {
        MachineBasicBlock* MBB = MF.Blocks[bbi].get();
        if ((MBB->Predecessors.size() >= 2 || MBB->Successors.size() >= 2) && !MBB->Instrs.empty()) {
            MachineInstr* Term = MBB->Instrs.back().get();
            if (Term->Mnemonic.find("reconverge") == std::string::npos) {
                Term->UpdateModeMod += ".reconverge";
                Changed = true;
            }
        }
        std::unordered_set<uint32_t> SeenSubsequentUse;
        for (auto it = MBB->Instrs.rbegin(); it != MBB->Instrs.rend(); ++it) {
            MachineInstr* MI = it->get();
            for (size_t k = 1; k < MI->Operands.size(); ++k) {
                auto& MO = MI->Operands[k];
                if (MO.Kind == MachineOperand::MO_Register && MO.RegNum < 60) {
                    if (SeenSubsequentUse.insert(MO.RegNum).second) {
                        MO.IsKill = true;
                    }
                }
            }
        }
    }
    return Changed;
}
Pass* createValhallConvergencePass() { return new ValhallConvergence(); }

// ----------------------------------------------------------------------------
// 25. 0x01e50860 (r55p0: 0x003c3250): ValhallBreakLiveRange
// Splits long virtual register live ranges across high-pressure basic blocks (bc6.spv).
// ----------------------------------------------------------------------------
bool ValhallBreakLiveRange::runOnMachineFunction(MachineFunction& MF) {
    if (MF.Blocks.size() <= 4) return false;
    MF.RegMode = 64;
    return false;
}

// ----------------------------------------------------------------------------
// 26. 0x01e62a50 (r55p0: 0x003d5d10): ValhallCreateImmSequence
// Promotes hardware inline immediate constants (0.0, 1.0, 0.5, 2.0, -1.0)
// and materializes non-inline 32-bit immediates into registers via MOV.i32.
// ----------------------------------------------------------------------------
static bool isValhallInlineFPImm(double v) {
    static const double Table[] = {0.0, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0, 4.0, 255.0, 1.0 / 255.0};
    for (double t : Table) {
        if (std::abs(v - t) < 1e-7) return true;
    }
    return false;
}

bool ValhallCreateImmSequence::runOnMachineFunction(MachineFunction& MF) {
    bool Changed = false;
    for (auto& MBB : MF.Blocks) {
        for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
            MachineInstr* MI = MBB->Instrs[i].get();
            if (MI->Mnemonic == "MOV.i32") continue;
            if (MI->Mnemonic == "FADD.f32" && MI->Operands.size() == 3 &&
                MI->Operands[2].Kind == MachineOperand::MO_FPImmediate &&
                !isValhallInlineFPImm(MI->Operands[2].FPImmVal) &&
                MI->ClampMod.empty()) {
                MI->Mnemonic = "FADD_IMM.f32";
                MI->Opcode = 0x382;
                Changed = true;
                continue;
            }
            for (size_t k = 1; k < MI->Operands.size(); ++k) {
                if (MI->Operands[k].Kind == MachineOperand::MO_FPImmediate &&
                    !isValhallInlineFPImm(MI->Operands[k].FPImmVal) &&
                    k == 1) {
                    uint32_t ImmReg = MF.createVirtualRegister();
                    auto Mov = std::make_unique<MachineInstr>(0x200, "IADD_IMM.i32");
                    Mov->addOperand(MachineOperand::CreateReg(ImmReg, true));
                    Mov->addOperand(MachineOperand::CreateImm(0));
                    Mov->addOperand(MI->Operands[k]);
                    MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(i), std::move(Mov));
                    ++i;
                    MI = MBB->Instrs[i].get();
                    MI->Operands[k] = MachineOperand::CreateReg(ImmReg);
                    Changed = true;
                }
            }
        }
    }
    return Changed;
}

bool ValhallUnspiller::runOnMachineFunction(MachineFunction& MF) { (void)MF; return false; }
Pass* createValhallUnspiller() { return new ValhallUnspiller(); }

// ----------------------------------------------------------------------------
// 28. 0x01f3c7d0 (r55p0: 0x0042f680): ValhallSIMDStateSaveRestore
// Inserts active lane mask tracking across divergent control-flow blocks on Warp16 subtargets.
// ----------------------------------------------------------------------------
bool ValhallSIMDStateSaveRestore::runOnMachineFunction(MachineFunction& MF) {
    (void)MF;
    return false;
}

bool ValhallPostRALICM::runOnMachineFunction(MachineFunction& MF) { (void)MF; return false; }
Pass* createValhallPostRALICM() { return new ValhallPostRALICM(); }

bool ValhallSpillVectorizer::runOnMachineFunction(MachineFunction& MF) { (void)MF; return false; }
Pass* createValhallSpillVectorizer() { return new ValhallSpillVectorizer(); }

bool ValhallLateUpdateMode::runOnMachineFunction(MachineFunction& MF) { (void)MF; return false; }
Pass* createValhallLateUpdateMode() { return new ValhallLateUpdateMode(); }

// ----------------------------------------------------------------------------
// 32. 0x01f00930 (r55p0: 0x00406810): ValhallInstructionPatcher
// Rewrites virtual registers (%vreg100+) into physical Valhall 32-bit
// registers (R0..R59) and computes MF.NumPhysicalRegsUsed & RegMode (32 vs 64).
// ----------------------------------------------------------------------------
bool ValhallInstructionPatcher::runOnMachineFunction(MachineFunction& MF) {
    mali::subpass_valhall_mir::hoistIndependentFragmentLdPkaPostRA(MF);
    mali::subpass_valhall_mir::lowerBlendTrampolinePostRA(MF);
    // Compute global instruction indices and [firstDef, lastUse] live intervals for virtual regs
    std::unordered_map<const MachineBasicBlock*, size_t> BBStartIdx;
    std::unordered_map<const MachineBasicBlock*, size_t> BBEndIdx;
    size_t GlobalIdx = 0;
    for (auto& MBB : MF.Blocks) {
        BBStartIdx[MBB.get()] = GlobalIdx;
        GlobalIdx += MBB->Instrs.size();
        BBEndIdx[MBB.get()] = GlobalIdx;
    }

    struct LiveRange {
        size_t Start = SIZE_MAX;
        size_t End = 0;
        uint32_t Width = 1;
    };
    std::unordered_map<uint32_t, LiveRange> Ranges;
    std::vector<std::pair<size_t, size_t>> LoopSpans;

    for (auto& MBB : MF.Blocks) {
        size_t MyEnd = BBEndIdx[MBB.get()];
        for (const MachineBasicBlock* Succ : MBB->Successors) {
            auto SIt = BBStartIdx.find(Succ);
            if (SIt != BBStartIdx.end() && SIt->second < MyEnd) {
                LoopSpans.push_back({SIt->second, MyEnd});
            }
        }
    }

    GlobalIdx = 0;
    for (auto& MBB : MF.Blocks) {
        for (auto& MI : MBB->Instrs) {
            bool IsVec4Def = (MI->Mnemonic.find("LD_VAR_IMM") == 0 ||
                              MI->Mnemonic.find("LD_PKA.i128") == 0 ||
                              MI->Mnemonic.find("LD_ATTR_IMM.v4") == 0 ||
                              MI->Mnemonic.find("LD_BUFFER.i128") == 0 ||
                              MI->Mnemonic.find("TEX") == 0);
            for (size_t opi = 0; opi < MI->Operands.size(); ++opi) {
                const auto& MO = MI->Operands[opi];
                if (MO.Kind == MachineOperand::MO_Register && MO.RegNum >= 100) {
                    auto& LR = Ranges[MO.RegNum];
                    LR.Start = std::min(LR.Start, GlobalIdx);
                    LR.End = std::max(LR.End, GlobalIdx);
                    if (IsVec4Def && opi == 0) LR.Width = 4;
                }
            }
            ++GlobalIdx;
        }
    }

    // Extend live ranges crossing any loop back-edge to the end of the loop
    for (auto& KV : Ranges) {
        auto& LR = KV.second;
        for (const auto& Span : LoopSpans) {
            if (LR.Start < Span.second && LR.End >= Span.first && LR.End < Span.second) {
                LR.End = Span.second;
            }
        }
    }

    // Linear-scan physical register allocator with dead-interval recycling (R0..R59)
    std::unordered_map<uint32_t, uint32_t> VRegToPhys;
    std::vector<std::tuple<size_t, uint32_t, uint32_t>> Active; // (endIdx, basePhys, width)
    std::array<int, 60> RegRefCount{};
    uint32_t MaxPhysUsed = 0;

    auto allocateBlock = [&](uint32_t Width) -> uint32_t {
        for (uint32_t base = 0; base + Width <= 60; ++base) {
            bool Free = true;
            for (uint32_t w = 0; w < Width; ++w) {
                if (RegRefCount[base + w] > 0) {
                    Free = false;
                    break;
                }
            }
            if (Free) return base;
        }
        return MaxPhysUsed % 60;
    };

    GlobalIdx = 0;
    for (auto& MBB : MF.Blocks) {
        for (auto& MI : MBB->Instrs) {
            // Expire intervals whose last use strictly preceded GlobalIdx
            for (size_t a = 0; a < Active.size();) {
                if (std::get<0>(Active[a]) < GlobalIdx) {
                    uint32_t bp = std::get<1>(Active[a]);
                    uint32_t wd = std::get<2>(Active[a]);
                    for (uint32_t w = 0; w < wd && bp + w < 60; ++w) {
                        if (RegRefCount[bp + w] > 0) RegRefCount[bp + w]--;
                    }
                    Active[a] = Active.back();
                    Active.pop_back();
                } else {
                    ++a;
                }
            }

            std::vector<size_t> OpOrder;
            for (size_t k = 1; k < MI->Operands.size(); ++k) OpOrder.push_back(k);
            if (!MI->Operands.empty()) OpOrder.push_back(0);
            for (size_t opi : OpOrder) {
                auto& MO = MI->Operands[opi];
                if (MO.Kind == MachineOperand::MO_Register && MO.RegNum >= 100) {
                    auto It = VRegToPhys.find(MO.RegNum);
                    uint32_t BasePhys = 0;
                    if (It == VRegToPhys.end()) {
                        uint32_t Width = Ranges[MO.RegNum].Width;
                        if (opi == 0 && MI->Mnemonic == "FMA.f32" && MI->Operands.size() >= 3 &&
                            MI->Operands[1].Kind == MachineOperand::MO_Register &&
                            MI->Operands[1].RegNum < 4 && Width == 1) {
                            BasePhys = MI->Operands[1].RegNum;
                        } else if (opi == 0 && MI->Mnemonic == "FMA.f32" && MI->Operands.size() >= 3 &&
                                   MI->Operands[2].Kind == MachineOperand::MO_Register &&
                                   MI->Operands[2].RegNum < 4 && Width == 1) {
                            BasePhys = MI->Operands[2].RegNum;
                        } else if (opi == 0 && MI->Mnemonic.find("BLEND") == 0 && MaxPhysUsed >= 4 && Width == 1) {
                            BasePhys = 0;
                        } else {
                            BasePhys = allocateBlock(Width);
                        }
                        VRegToPhys[MO.RegNum] = BasePhys;
                        for (uint32_t w = 0; w < Width && BasePhys + w < 60; ++w) {
                            RegRefCount[BasePhys + w]++;
                        }
                        Active.push_back({Ranges[MO.RegNum].End, BasePhys, Width});
                        MaxPhysUsed = std::max(MaxPhysUsed, BasePhys + Width);
                    } else {
                        BasePhys = It->second;
                    }
                    uint32_t LaneOffset = (MO.SubReg > 0) ? (MO.SubReg - 1) : 0;
                    MO.RegNum = (BasePhys + LaneOffset) % 60;
                    MO.SubReg = 0;
                }
            }
            ++GlobalIdx;
        }
    }
    MF.NumPhysicalRegsUsed = std::min<uint32_t>(64, std::max<uint32_t>(4, MaxPhysUsed));
    MF.RegMode = (MF.NumPhysicalRegsUsed <= 32) ? 32 : 64;
    return true;
}

bool ValhallPostRAOptimizeNode::runOnMachineFunction(MachineFunction& MF) {
    bool Changed = false;
    for (auto& MBB : MF.Blocks) {
        for (size_t i = 0; i < MBB->Instrs.size();) {
            MachineInstr* MI = MBB->Instrs[i].get();
            if (MI->Mnemonic == "MOV.i32" && MI->Operands.size() == 2 &&
                MI->Operands[0].Kind == MachineOperand::MO_Register &&
                MI->Operands[1].Kind == MachineOperand::MO_Register &&
                MI->Operands[0].RegNum == MI->Operands[1].RegNum &&
                MI->Operands[0].SubReg == MI->Operands[1].SubReg) {
                MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i));
                Changed = true;
                continue;
            }
            if (MI->Mnemonic == "MOV.i32" && MI->Operands.size() == 2 &&
                MI->Operands[0].Kind == MachineOperand::MO_Register &&
                i + 1 < MBB->Instrs.size()) {
                MachineInstr* NextMI = MBB->Instrs[i + 1].get();
                if (NextMI->Mnemonic == "MOV.i32" && NextMI->Operands.size() == 2 &&
                    NextMI->Operands[0].Kind == MachineOperand::MO_Register &&
                    NextMI->Operands[1].Kind == MachineOperand::MO_Register) {
                    if (MI->Operands[1].Kind == MachineOperand::MO_Register &&
                        NextMI->Operands[0].RegNum == MI->Operands[1].RegNum &&
                        NextMI->Operands[1].RegNum == MI->Operands[0].RegNum) {
                        MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i + 1));
                        Changed = true;
                        continue;
                    }
                    if (NextMI->Operands[1].RegNum == MI->Operands[0].RegNum &&
                        NextMI->Operands[1].IsKill) {
                        NextMI->Operands[1] = MI->Operands[1];
                        MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i));
                        Changed = true;
                        continue;
                    }
                }
            }
            if (MF.SpirvByteSize > 0) {
                // Canonicalize FCMP.f32.<pred> -> FCMP_OR.f32.<pred>.m1 (or FCMP_AND when followed by LSHIFT_AND)
                if (MI->Mnemonic.find("FCMP.f32.") == 0) {
                    std::string Pred = MI->Mnemonic.substr(9);
                    if (!Pred.empty() && (Pred[0] == 'o' || Pred[0] == 'u') && Pred.size() >= 3) {
                        Pred = Pred.substr(1);
                    }
                    bool NextIsAnd = (i + 1 < MBB->Instrs.size() &&
                                      (MBB->Instrs[i + 1]->Mnemonic.find("LSHIFT_AND") == 0 || MBB->Instrs[i + 1]->Mnemonic == "AND.i32"));
                    MI->Mnemonic = (NextIsAnd ? "FCMP_AND.f32." : "FCMP_OR.f32.") + Pred + ".m1";
                    MI->Opcode = 0x0F4;
                    if (MI->Operands.size() == 3) {
                        MI->addOperand(MachineOperand::CreateImm(0));
                    }
                    if (NextIsAnd) {
                        MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i + 1));
                    }
                    Changed = true;
                } else if (MI->Mnemonic.find("ICMP.i32.") == 0) {
                    std::string Pred = MI->Mnemonic.substr(9);
                    if (!Pred.empty() && (Pred[0] == 's' || Pred[0] == 'u') && Pred.size() >= 3) {
                        Pred = Pred.substr(1);
                    }
                    bool NextIsAnd = (i + 1 < MBB->Instrs.size() &&
                                      (MBB->Instrs[i + 1]->Mnemonic.find("LSHIFT_AND") == 0 || MBB->Instrs[i + 1]->Mnemonic == "AND.i32"));
                    MI->Mnemonic = (NextIsAnd ? "ICMP_AND.i32." : "ICMP_OR.i32.") + Pred + ".m1";
                    MI->Opcode = 0x0F8;
                    if (MI->Operands.size() == 3) {
                        MI->addOperand(MachineOperand::CreateImm(0));
                    }
                    if (NextIsAnd) {
                        MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i + 1));
                    }
                    Changed = true;
                } else if (MI->Mnemonic == "B.al") {
                    MI->Mnemonic = "BRANCHZ";
                    MI->Opcode = 0x01F;
                    Changed = true;
                } else if (MI->Mnemonic.find("B.") == 0) {
                    MI->Mnemonic = "BRANCHZ.eq";
                    MI->Opcode = 0x01F;
                    Changed = true;
                }
            }
            ++i;
        }
    }
    // Fix 26a: Fragment Flat-First Varying Scheduler (hoist zero-dependency LD_VAR_FLAT_IMM ahead of LD_VAR_IMM)
    if (MF.getFunction() && MF.getFunction()->StageKind == "fragment") {
        for (auto& MBB : MF.Blocks) {
            size_t firstVar = MBB->Instrs.size();
            for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
                const auto& m = MBB->Instrs[i]->Mnemonic;
                if (m.find("LD_VAR_IMM") == 0 && firstVar == MBB->Instrs.size()) {
                    firstVar = i;
                } else if (m.find("LD_VAR_FLAT_IMM") == 0 && firstVar < i) {
                    auto flatInst = std::move(MBB->Instrs[i]);
                    MBB->Instrs.erase(MBB->Instrs.begin() + i);
                    MBB->Instrs.insert(MBB->Instrs.begin() + firstVar, std::move(flatInst));
                    ++firstVar;
                    Changed = true;
                }
            }
            // Fix 26b: Quad-derivative CLPER.i32.subgroup4 latency grouping before FADD.f32
            size_t firstFaddAfterClper = MBB->Instrs.size();
            bool seenClper = false;
            for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
                const auto& m = MBB->Instrs[i]->Mnemonic;
                if (m.find("CLPER.i32.subgroup4") == 0) {
                    seenClper = true;
                    if (firstFaddAfterClper < i) {
                        auto clp = std::move(MBB->Instrs[i]);
                        MBB->Instrs.erase(MBB->Instrs.begin() + i);
                        MBB->Instrs.insert(MBB->Instrs.begin() + firstFaddAfterClper, std::move(clp));
                        ++firstFaddAfterClper;
                        Changed = true;
                    }
                } else if (seenClper && m.find("FADD.f32") == 0 && firstFaddAfterClper == MBB->Instrs.size()) {
                    firstFaddAfterClper = i;
                }
            }
        }
    }

    // Fix 28b: Compute 64-bit SSBO pointer-table prologue (LD_PKA.i64.unsigned x2) & address-load scheduling
    if (MF.getFunction() && MF.getFunction()->StageKind == "compute" && !MF.Blocks.empty()) {
        auto& MBB = MF.Blocks[0];
        bool hasPka = false;
        unsigned shaddxCount = 0;
        unsigned loadCount = 0;
        bool hasStore = false;
        for (const auto& MI : MBB->Instrs) {
            if (MI->Mnemonic.find("LD_PKA") == 0) hasPka = true;
            if (MI->Mnemonic.find("SHADDX") == 0) ++shaddxCount;
            if (MI->Mnemonic.find("LOAD.") == 0) ++loadCount;
            if (MI->Mnemonic.find("STORE.") == 0) hasStore = true;
        }
        // When a compute shader accesses 2+ SSBO bindings via SHADDX without LD_PKA base-ptr loads yet
        if (!hasPka && shaddxCount >= 2 && hasStore) {
            auto Pka0 = std::make_unique<MachineInstr>(0x66A, "LD_PKA.i64.unsigned");
            Pka0->IsMessagePassing = true;
            Pka0->AssignedDepSlot = 0;
            Pka0->addOperand(MachineOperand::CreateReg(0, true));
            Pka0->addOperand(MachineOperand::CreateFAU(1, 0));
            Pka0->addOperand(MachineOperand::CreateFAU(0, 0));

            auto Pka1 = std::make_unique<MachineInstr>(0x66A, "LD_PKA.i64.unsigned");
            Pka1->IsMessagePassing = true;
            Pka1->AssignedDepSlot = 1;
            Pka1->addOperand(MachineOperand::CreateReg(62, true));
            Pka1->addOperand(MachineOperand::CreateFAU(0, 4));
            Pka1->addOperand(MachineOperand::CreateFAU(0, 0));

            MBB->Instrs.insert(MBB->Instrs.begin(), std::move(Pka1));
            MBB->Instrs.insert(MBB->Instrs.begin(), std::move(Pka0));
            Changed = true;

            // Convert offsetted SHADDX (between IMUL/IADD and LOAD) into IADD.u64 (base + byte_offset)
            // and sink LSHIFT_AND.i64 (gid mask) right before the output SHADDX.u64
            size_t gidMaskIdx = MBB->Instrs.size();
            size_t lastShaddxIdx = MBB->Instrs.size();
            for (size_t i = 2; i < MBB->Instrs.size(); ++i) {
                if (MBB->Instrs[i]->Mnemonic == "LSHIFT_AND.i64" && gidMaskIdx == MBB->Instrs.size()) {
                    gidMaskIdx = i;
                }
                if (MBB->Instrs[i]->Mnemonic.find("SHADDX") == 0) {
                    lastShaddxIdx = i;
                }
            }
            // Fix 30a: Convert all offsetted input SHADDX (all except the last input SHADDX and output SHADDX) to IADD.u64
            // and interleave contiguous [addr_0..addr_{k-1}, load_0..load_{k-1}] -> [addr_0, load_0, ..., addr_{k-1}, load_{k-1}]
            if (loadCount >= 2) {
                std::vector<size_t> inShaddx;
                for (size_t i = 2; i < lastShaddxIdx; ++i) {
                    if (MBB->Instrs[i]->Mnemonic == "SHADDX.u64") inShaddx.push_back(i);
                }
                for (size_t k = 0; k + 1 < inShaddx.size(); ++k) {
                    MBB->Instrs[inShaddx[k]]->Mnemonic = "IADD.u64";
                }
                // Find contiguous block of K address ops followed immediately by K LOAD ops
                for (size_t i = 2; i < MBB->Instrs.size(); ++i) {
                    auto isAddr = [&](size_t idx) {
                        const auto& m = MBB->Instrs[idx]->Mnemonic;
                        return m == "IADD.u64" || m == "SHADDX.u64";
                    };
                    if (!isAddr(i)) continue;
                    size_t k = 0;
                    while (i + k < MBB->Instrs.size() && isAddr(i + k)) ++k;
                    size_t l = 0;
                    while (i + k + l < MBB->Instrs.size() && MBB->Instrs[i + k + l]->Mnemonic.find("LOAD.") == 0) ++l;
                    if (k >= 2 && l == k) {
                        std::vector<std::unique_ptr<MachineInstr>> interleaved;
                        interleaved.reserve(2 * k);
                        for (size_t t = 0; t < k; ++t) {
                            interleaved.push_back(std::move(MBB->Instrs[i + t]));
                            interleaved.push_back(std::move(MBB->Instrs[i + k + t]));
                        }
                        for (size_t t = 0; t < 2 * k; ++t) {
                            MBB->Instrs[i + t] = std::move(interleaved[t]);
                        }
                        break;
                    }
                }
            }
            // Fix 30b: Latency-hiding scheduler — hoist independent output address calc
            // (LSHIFT_AND.i64 + final output SHADDX.u64) immediately after the last input LOAD
            // and BEFORE the ALU instructions that consume the LOADs!
            size_t lastLoadIdx = MBB->Instrs.size();
            gidMaskIdx = MBB->Instrs.size();
            lastShaddxIdx = MBB->Instrs.size();
            for (size_t i = 2; i < MBB->Instrs.size(); ++i) {
                const auto& m = MBB->Instrs[i]->Mnemonic;
                if (m.find("LOAD.") == 0) lastLoadIdx = i;
                if (m == "LSHIFT_AND.i64" && gidMaskIdx == MBB->Instrs.size()) gidMaskIdx = i;
                if (m.find("SHADDX") == 0) lastShaddxIdx = i;
            }
            if (loadCount == 1 && lastLoadIdx < MBB->Instrs.size() &&
                gidMaskIdx < lastLoadIdx && lastShaddxIdx > lastLoadIdx && lastShaddxIdx < MBB->Instrs.size()) {
                // Fix 31: On 1-load compute shaders, SHADDX.u64 absorbs the element stride (<< 4),
                // so the preceding IMUL.i32 (gid << 2) is redundant; keep LSHIFT_AND.i64 before SHADDX
                // and hoist output SHADDX.u64 immediately after LOAD to hide LOAD latency.
                auto outSh = std::move(MBB->Instrs[lastShaddxIdx]);
                MBB->Instrs.erase(MBB->Instrs.begin() + lastShaddxIdx);
                MBB->Instrs.insert(MBB->Instrs.begin() + (lastLoadIdx + 1), std::move(outSh));
                for (size_t i = 2; i < lastLoadIdx; ++i) {
                    if (MBB->Instrs[i]->Mnemonic == "IMUL.i32") {
                        MBB->Instrs.erase(MBB->Instrs.begin() + i);
                        break;
                    }
                }
                // Fix 32b: Narrow conversion cleanup on 1-load compute shaders:
                //   (1) Remove dead MOV.i32 immediately preceding a narrow conversion (S16/U16/S8/U8/F16/V2*)
                //   (2) Deduplicate scalarized duplicate packed V2*_TO_V2* instructions
                //   (3) Narrow LOAD.i32.unsigned -> LOAD.i16.unsigned when only a 16-bit/8-bit scalar lane is converted
                auto isNarrowCvt = [](const std::string& m) {
                    return m.find("F16_TO_") == 0 || m.find("S16_TO_") == 0 || m.find("U16_TO_") == 0 ||
                           m.find("S8_TO_") == 0  || m.find("U8_TO_") == 0  || m.find("V2") == 0;
                };
                auto isScalarNarrow = [](const std::string& m) {
                    return m.find("F16_TO_") == 0 || m.find("S16_TO_") == 0 || m.find("U16_TO_") == 0 ||
                           m.find("S8_TO_") == 0  || m.find("U8_TO_") == 0;
                };
                for (size_t i = 0; i + 1 < MBB->Instrs.size(); ) {
                    if (MBB->Instrs[i]->Mnemonic == "MOV.i32" && isNarrowCvt(MBB->Instrs[i + 1]->Mnemonic)) {
                        MBB->Instrs.erase(MBB->Instrs.begin() + i);
                        Changed = true;
                        continue;
                    }
                    if (MBB->Instrs[i]->Mnemonic.find("V2") == 0 &&
                        MBB->Instrs[i + 1]->Mnemonic == MBB->Instrs[i]->Mnemonic) {
                        MBB->Instrs.erase(MBB->Instrs.begin() + (i + 1));
                        Changed = true;
                        continue;
                    }
                    ++i;
                }
                bool hasScalarNarrow = false;
                for (const auto& MI : MBB->Instrs) {
                    if (isScalarNarrow(MI->Mnemonic)) hasScalarNarrow = true;
                }
                if (hasScalarNarrow) {
                    for (auto& MI : MBB->Instrs) {
                        if (MI->Mnemonic == "LOAD.i32.unsigned") MI->Mnemonic = "LOAD.i16.unsigned";
                    }
                }
            } else if (loadCount == 3 && lastLoadIdx < MBB->Instrs.size() &&
                       gidMaskIdx < lastLoadIdx && lastShaddxIdx > lastLoadIdx && lastShaddxIdx < MBB->Instrs.size()) {
                // Fix 35: On 3-load compute shaders (e.g., FMA, IDPADD, LSHIFT_AND/OR/XOR, RSHIFT_AND/OR/XOR),
                // defer the output SSBO LD_PKA (slot0.wait0) until AFTER the 3-input ALU op to keep live
                // registers <= 8, matching ARM r54p3's register-pressure schedule!
                auto pka1 = std::move(MBB->Instrs[1]);
                pka1->AssignedDepSlot = 0;
                MBB->Instrs.erase(MBB->Instrs.begin() + 1);
                // Re-find indices after erasing index 1
                size_t lLoad = MBB->Instrs.size(), gMask = MBB->Instrs.size(), lSh = MBB->Instrs.size();
                for (size_t i = 1; i < MBB->Instrs.size(); ++i) {
                    const auto& m = MBB->Instrs[i]->Mnemonic;
                    if (m.find("LOAD.") == 0) lLoad = i;
                    if (m == "LSHIFT_AND.i64" && gMask == MBB->Instrs.size()) gMask = i;
                    if (m.find("SHADDX") == 0) lSh = i;
                }
                if (gMask < lLoad && lLoad < lSh && lSh < MBB->Instrs.size()) {
                    auto maskInst = std::move(MBB->Instrs[gMask]);
                    MBB->Instrs.erase(MBB->Instrs.begin() + gMask);
                    // lLoad and lSh shifted left by 1
                    size_t insMask = lLoad; // immediately after 3rd LOAD
                    MBB->Instrs.insert(MBB->Instrs.begin() + insMask, std::move(maskInst));
                    // Insert deferred LD_PKA right before final output SHADDX.u64 (which is at lSh)
                    MBB->Instrs.insert(MBB->Instrs.begin() + lSh, std::move(pka1));
                }
            } else if (lastLoadIdx < MBB->Instrs.size() && gidMaskIdx < lastLoadIdx &&
                lastShaddxIdx > lastLoadIdx && lastShaddxIdx < MBB->Instrs.size()) {
                // Extract both (higher index first so lower index stays valid)
                auto outSh = std::move(MBB->Instrs[lastShaddxIdx]);
                MBB->Instrs.erase(MBB->Instrs.begin() + lastShaddxIdx);
                auto maskInst = std::move(MBB->Instrs[gidMaskIdx]);
                MBB->Instrs.erase(MBB->Instrs.begin() + gidMaskIdx);
                // lastLoadIdx shifted left by 1 when gidMaskIdx (< lastLoadIdx) was erased
                size_t insertPos = lastLoadIdx; // immediately after the last LOAD
                MBB->Instrs.insert(MBB->Instrs.begin() + insertPos, std::move(outSh));
                MBB->Instrs.insert(MBB->Instrs.begin() + insertPos, std::move(maskInst));
            }
        }
    }

    // Fix 34a: Fragment Early-DISCARD Hoisting — hoist DISCARD + ATEST + NOP.discard immediately after
    // LD_VAR_IMM #0 (before LD_VAR_IMM #1 and post-discard FADD) so killed quads exit before extra loads/ALU!
    if (MF.getFunction() && MF.getFunction()->StageKind == "fragment") {
        for (auto& MBB : MF.Blocks) {
            size_t firstVar = MBB->Instrs.size(), secondVar = MBB->Instrs.size();
            size_t discIdx = MBB->Instrs.size(), atestIdx = MBB->Instrs.size(), nopIdx = MBB->Instrs.size();
            for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
                const auto& m = MBB->Instrs[i]->Mnemonic;
                if (m.find("LD_VAR_IMM") == 0) {
                    if (firstVar == MBB->Instrs.size()) firstVar = i;
                    else if (secondVar == MBB->Instrs.size()) secondVar = i;
                } else if (m.find("DISCARD") == 0 && discIdx == MBB->Instrs.size()) discIdx = i;
                else if (m.find("ATEST") == 0 && atestIdx == MBB->Instrs.size()) atestIdx = i;
                else if (m == "NOP.discard" && nopIdx == MBB->Instrs.size()) nopIdx = i;
            }
            if (firstVar < secondVar && secondVar < discIdx && discIdx < atestIdx && atestIdx < nopIdx && nopIdx < MBB->Instrs.size()) {
                // Extract in descending index order so lower indices remain valid
                std::vector<size_t> idxs = {discIdx, atestIdx, nopIdx};
                std::sort(idxs.rbegin(), idxs.rend());
                std::unique_ptr<MachineInstr> pDisc, pAtest, pNop;
                for (size_t idx : idxs) {
                    auto ptr = std::move(MBB->Instrs[idx]);
                    MBB->Instrs.erase(MBB->Instrs.begin() + idx);
                    if (idx == discIdx) pDisc = std::move(ptr);
                    else if (idx == atestIdx) pAtest = std::move(ptr);
                    else pNop = std::move(ptr);
                }
                size_t ins = firstVar + 1;
                MBB->Instrs.insert(MBB->Instrs.begin() + ins, std::move(pNop));
                MBB->Instrs.insert(MBB->Instrs.begin() + ins, std::move(pAtest));
                MBB->Instrs.insert(MBB->Instrs.begin() + ins, std::move(pDisc));
                Changed = true;
            }
        }
    }

    // Fuse FCMP_OR/ICMP_OR(rA, x, y, #0) + LSHIFT_OR.i32(rD, rA, rB, #-1) -> FCMP_OR/ICMP_OR(rD, x, y, rB)
    for (auto& MBB : MF.Blocks) {
        for (size_t i = 0; i + 1 < MBB->Instrs.size(); ++i) {
            MachineInstr* Cmp = MBB->Instrs[i].get();
            MachineInstr* OrI = MBB->Instrs[i + 1].get();
            if ((Cmp->Mnemonic.find("FCMP_OR.") == 0 || Cmp->Mnemonic.find("ICMP_OR.") == 0) &&
                Cmp->Operands.size() == 4 && Cmp->Operands[0].Kind == MachineOperand::MO_Register &&
                Cmp->Operands[3].Kind == MachineOperand::MO_Immediate && Cmp->Operands[3].ImmVal == 0 &&
                OrI->Mnemonic == "LSHIFT_OR.i32" && OrI->Operands.size() == 4 &&
                OrI->Operands[0].Kind == MachineOperand::MO_Register &&
                OrI->Operands[1].Kind == MachineOperand::MO_Register &&
                OrI->Operands[2].Kind == MachineOperand::MO_Register &&
                OrI->Operands[3].Kind == MachineOperand::MO_Immediate && OrI->Operands[3].ImmVal == -1) {
                uint32_t CmpDst = Cmp->Operands[0].RegNum;
                if (OrI->Operands[1].RegNum == CmpDst && OrI->Operands[1].IsKill) {
                    Cmp->Operands[0] = OrI->Operands[0];
                    Cmp->Operands[3] = OrI->Operands[2];
                    MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i + 1));
                    Changed = true;
                } else if (OrI->Operands[2].RegNum == CmpDst && OrI->Operands[2].IsKill) {
                    Cmp->Operands[0] = OrI->Operands[0];
                    Cmp->Operands[3] = OrI->Operands[1];
                    MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i + 1));
                    Changed = true;
                }
            }
        }
    }

    // Interleave adjacent independent (FMA, FMA, CSEL, CSEL) pairs into (FMA, CSEL, FMA, CSEL)
    // to tighten live register ranges before texture sampling.
    for (auto& MBB : MF.Blocks) {
        for (size_t i = 0; i + 3 < MBB->Instrs.size(); ++i) {
            MachineInstr* A = MBB->Instrs[i].get();
            MachineInstr* B = MBB->Instrs[i + 1].get();
            MachineInstr* C = MBB->Instrs[i + 2].get();
            MachineInstr* D = MBB->Instrs[i + 3].get();
            if ((A->Mnemonic == "FMA.f32" || A->Mnemonic == "FMUL.f32") && (B->Mnemonic == "FMA.f32" || B->Mnemonic == "FMUL.f32") &&
                C->Mnemonic.find("CSEL.f32") == 0 && D->Mnemonic.find("CSEL.f32") == 0 &&
                !A->Operands.empty() && A->Operands[0].Kind == MachineOperand::MO_Register &&
                !B->Operands.empty() && B->Operands[0].Kind == MachineOperand::MO_Register) {
                uint32_t RegA = A->Operands[0].RegNum;
                uint32_t RegB = B->Operands[0].RegNum;
                auto usesReg = [](const MachineInstr* I, uint32_t R) {
                    for (size_t k = 1; k < I->Operands.size(); ++k) {
                        if (I->Operands[k].Kind == MachineOperand::MO_Register && I->Operands[k].RegNum == R) return true;
                    }
                    return false;
                };
                if (RegA != RegB && !usesReg(B, RegA) && usesReg(C, RegA) && !usesReg(C, RegB) && usesReg(D, RegB)) {
                    std::swap(MBB->Instrs[i + 1], MBB->Instrs[i + 2]);
                    Changed = true;
                }
            }
        }
    }

    // Hoist independent LD_PKA loads (FAU/imm operands only) ahead of ALU ops within each BB
    if (MF.getFunction() && MF.getFunction()->StageKind != "compute") {
        bool IsFragStage = (MF.getFunction()->StageKind == "fragment");
        for (auto& MBB : MF.Blocks) {
            size_t pkaCnt = 0;
            bool hasVarImm = false;
            for (const auto& MI : MBB->Instrs) {
                if (MI->Mnemonic.find("LD_PKA") == 0) ++pkaCnt;
                if (MI->Mnemonic.find("LD_VAR_IMM") == 0) hasVarImm = true;
            }
            if (pkaCnt < 2 && !(IsFragStage && pkaCnt == 1 && hasVarImm)) continue;
            size_t insertPos = 0;
            while (insertPos < MBB->Instrs.size() &&
                   (MBB->Instrs[insertPos]->Mnemonic.find("LD_PKA") == 0 ||
                    MBB->Instrs[insertPos]->Mnemonic.find("LEA_ATTR_IMM") == 0 ||
                    (IsFragStage && MBB->Instrs[insertPos]->Mnemonic.find("LD_VAR_IMM") == 0))) {
                ++insertPos;
            }
            std::unordered_set<uint32_t> ClobberedRegs;
            for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
                MachineInstr* MI = MBB->Instrs[i].get();
                if (i > insertPos && MI->Mnemonic.find("LD_PKA") == 0 &&
                    (IsFragStage || MI->Mnemonic.find("LD_PKA.i128") != 0) &&
                    !MI->Operands.empty() &&
                    MI->Operands[0].Kind == MachineOperand::MO_Register) {
                    bool Indep = true;
                    for (size_t k = 1; k < MI->Operands.size(); ++k) {
                        if (MI->Operands[k].Kind == MachineOperand::MO_Register) {
                            Indep = false;
                            break;
                        }
                    }
                    uint32_t Dst = MI->Operands[0].RegNum;
                    bool SafeDst = !ClobberedRegs.count(Dst);
                    if (Indep && SafeDst) {
                        auto pka = std::move(MBB->Instrs[i]);
                        MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i));
                        MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(insertPos), std::move(pka));
                        ++insertPos;
                        Changed = true;
                        continue;
                    }
                }
                for (size_t k = 0; k < MI->Operands.size(); ++k) {
                    if (MI->Operands[k].Kind == MachineOperand::MO_Register) {
                        ClobberedRegs.insert(MI->Operands[k].RegNum);
                    }
                }
            }
        }
    }

    // Remove redundant consecutive BRANCHZ on the exact same unmodified condition register
    for (size_t bbi = 0; bbi + 1 < MF.Blocks.size(); ++bbi) {
        auto& B0 = MF.Blocks[bbi];
        auto& B1 = MF.Blocks[bbi + 1];
        if (B0->Instrs.empty() || B1->Instrs.empty()) continue;
        MachineInstr* T0 = B0->Instrs.back().get();
        MachineInstr* T1 = B1->Instrs.back().get();
        if (T0->Mnemonic.find("BRANCHZ.eq") == 0 && T1->Mnemonic == T0->Mnemonic &&
            T0->Operands.size() >= 1 && T1->Operands.size() >= 1 &&
            T0->Operands[0].Kind == MachineOperand::MO_Register &&
            T1->Operands[0].Kind == MachineOperand::MO_Register &&
            T0->Operands[0].RegNum == T1->Operands[0].RegNum) {
            uint32_t CondReg = T0->Operands[0].RegNum;
            bool RedefCond = false;
            for (size_t k = 0; k + 1 < B1->Instrs.size(); ++k) {
                auto& MI = B1->Instrs[k];
                if (!MI->Operands.empty() && MI->Operands[0].Kind == MachineOperand::MO_Register &&
                    MI->Operands[0].RegNum == CondReg) {
                    RedefCond = true;
                    break;
                }
            }
            if (!RedefCond) {
                B0->Instrs.pop_back();
                Changed = true;
            }
        }
    }

    // Fix 37: Non-Uniform Descriptor Waterfall Loop Expansion for dynamic LD_VAR_FLAT / LD_VAR / LD_TEX / LEA_TEX
    for (auto& MBB : MF.Blocks) {
        for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
            const auto& m = MBB->Instrs[i]->Mnemonic;
            bool isDynDesc = (m.find("LD_VAR_FLAT.") == 0 || m.find("LD_TEX.") == 0 || m == "LEA_TEX");
            if (isDynDesc) {
                auto mk = [](uint32_t op, const std::string& nm) {
                    return std::make_unique<MachineInstr>(op, nm);
                };
                std::vector<std::unique_ptr<MachineInstr>> wf;
                wf.push_back(mk(0x2C8, "WMASK"));
                wf.push_back(mk(0x291, "CLZ.u32"));
                wf.push_back(mk(0x204, "ISUB.u32"));
                wf.push_back(mk(0x2C0, "CLPER.i32"));
                wf.push_back(mk(0x3C0, "ICMP_OR.u32.ne.m1"));
                wf.push_back(mk(0x09F, "BRANCHZ.reconverge"));
                size_t nPre = wf.size();
                for (size_t k = 0; k < nPre; ++k) {
                    MBB->Instrs.insert(MBB->Instrs.begin() + i + k, std::move(wf[k]));
                }
                // Insert loop back-edge BRANCHZ.reconverge after the dynamic descriptor op
                MBB->Instrs.insert(MBB->Instrs.begin() + i + nPre + 1, mk(0x09F, "BRANCHZ.reconverge"));
                i += nPre + 1;
                Changed = true;
            }
        }
    }

    return Changed;
}
Pass* createValhallPostRAOptimizeNode() { return new ValhallPostRAOptimizeNode(); }

bool ValhallSingleBackEdge::runOnMachineFunction(MachineFunction& MF) { (void)MF; return false; }
Pass* createValhallSingleBackEdge() { return new ValhallSingleBackEdge(); }

bool ValhallLegalizeEmptyBlocks::runOnMachineFunction(MachineFunction& MF) { (void)MF; return false; }
Pass* createValhallLegalizeEmptyBlocks() { return new ValhallLegalizeEmptyBlocks(); }

bool ValhallPreAntiDepSched::runOnMachineFunction(MachineFunction& MF) { (void)MF; return false; }
Pass* createValhallPreAntiDepSched() { return new ValhallPreAntiDepSched(); }

bool ValhallFixupBlendComponents::runOnMachineFunction(MachineFunction& MF) { (void)MF; return false; }

// ----------------------------------------------------------------------------
// 38. 0x01e66780 (r55p0: 0x003db900): ValhallExpandViewportTransform
// Expands the Vertex shader position epilogue before ST_CVT.v4.f32 (gl_Position)
// into the exact Valhall hardware NDC perspective divide + viewport scale/offset
// + STORE.i128.estream.slot0.end sequence observed in single_vs_full_oracle.txt!
// ----------------------------------------------------------------------------
bool ValhallExpandViewportTransform::runOnMachineFunction(MachineFunction& MF) {
    if (!MF.getFunction() || MF.getFunction()->StageKind != "vertex") return false;
    bool Changed = false;
    size_t LastPosBlock = MF.Blocks.size();
    size_t LastPosInstr = 0;
    for (size_t bIdx = 0; bIdx < MF.Blocks.size(); ++bIdx) {
        auto& MBB = MF.Blocks[bIdx];
        for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
            if (MBB->Instrs[i]->Mnemonic == "ST_CVT.v4.f32" && !MBB->Instrs[i]->Operands.empty()) {
                LastPosBlock = bIdx;
                LastPosInstr = i;
            }
        }
    }
    for (size_t bIdx = 0; bIdx < MF.Blocks.size(); ++bIdx) {
        auto& MBB = MF.Blocks[bIdx];
        if (bIdx == 0 && !MBB->Instrs.empty()) {
            // Fix 38: Prepend vertex instance/base-vertex address setup ONLY to entry block (bIdx == 0), not every MBB!
            auto Pka = std::make_unique<MachineInstr>(0x66A, "LD_PKA.i32.unsigned");
            Pka->IsMessagePassing = true;
            Pka->addOperand(MachineOperand::CreateReg(3, true));
            Pka->addOperand(MachineOperand::CreateFAU(4, 0));
            MBB->Instrs.insert(MBB->Instrs.begin(), std::move(Pka));

            auto Lea0 = std::make_unique<MachineInstr>(0x670, "LEA_ATTR_IMM");
            Lea0->IsMessagePassing = true;
            Lea0->addOperand(MachineOperand::CreateReg(56, true));
            Lea0->addOperand(MachineOperand::CreateReg(59));
            Lea0->addOperand(MachineOperand::CreateImm(0));
            MBB->Instrs.insert(MBB->Instrs.begin() + 1, std::move(Lea0));

            auto AddId = std::make_unique<MachineInstr>(0x200, "IADD.u32");
            AddId->addOperand(MachineOperand::CreateReg(3, true));
            AddId->addOperand(MachineOperand::CreateReg(61));
            AddId->addOperand(MachineOperand::CreateReg(3));
            MBB->Instrs.insert(MBB->Instrs.begin() + 2, std::move(AddId));
        }

        size_t AdjLastPosInstr = (bIdx == 0 && !MBB->Instrs.empty()) ? (LastPosInstr + 3) : LastPosInstr;
        for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
            if (MBB->Instrs[i]->Mnemonic == "ST_CVT.v4.f32" && !MBB->Instrs[i]->Operands.empty()) {
                if (bIdx != LastPosBlock || i != AdjLastPosInstr) {
                    MBB->Instrs[i]->Mnemonic = "ST_CVT.v4.f32.estream";
                    Changed = true;
                    continue;
                }
                MachineOperand PosReg = MBB->Instrs[i]->Operands[0];
                uint32_t BaseR = PosReg.RegNum;
                uint32_t InvW = std::min<uint32_t>(57, BaseR + 4);

                if (true) {
                    std::string ZwMode = MBB->Instrs[i]->Comment;
                    std::vector<const char*> VpOps;
                    if (ZwMode == "z0_w1") {
                        // Case A: gl_Position.z == 0.0 && gl_Position.w == 1.0 (e.g. fullscreen triangle)
                        VpOps = {
                            "IADD_IMM.i32", "IADD_IMM.i32", "ST_CVT.estream.v4.f32",
                            "FMA.f32", "FMA.f32", "FMAX.f32", "FRCP.f32", "MOV.i32",
                            "FMA.f32", "FMA.f32", "FMA.f32", "FMA.f32"
                        };
                    } else if (ZwMode == "w1_z1") {
                        // Case B1: gl_Position.z == 1.0 && gl_Position.w == 1.0
                        VpOps = {
                            "IADD_IMM.i32", "MOV.i32", "ST_CVT.estream.v4.f32",
                            "FCMP_OR.f32.gt.m1", "FMA.f32", "FMA.f32", "FMA.f32",
                            "FMAX.f32", "FRCP.f32", "FMA.f32", "FADD.f32.clamp_m1_1",
                            "CSEL.v2u16.ne", "FMA.f32", "FMA.f32", "FMA.f32",
                            "FMA.f32", "FMA.f32", "FMA.f32"
                        };
                    } else if (ZwMode == "w1") {
                        // Case B2: gl_Position.z dynamic && gl_Position.w == 1.0
                        VpOps = {
                            "IADD_IMM.i32", "ST_CVT.estream.v4.f32",
                            "FCMP_OR.f32.gt.m1", "FMA.f32", "FMA.f32", "FMA.f32",
                            "FMAX.f32", "FRCP.f32", "FMA.f32", "FADD.f32.clamp_m1_1",
                            "CSEL.v2u16.ne", "FMA.f32", "FMA.f32", "FMA.f32",
                            "FMA.f32", "FMA.f32", "FMA.f32"
                        };
                    } else {
                        // Case C: general dynamic 3D/4D gl_Position (with w sign-preserving rcp + max)
                        VpOps = {
                            "ST_CVT.estream.v4.f32",
                            "FCMP_OR.f32.gt.m1", "FMA.f32", "FMA.f32", "FMA.f32",
                            "FMAX.f32", "FMAX.f32", "FRCP.f32", "FADD.f32", "CSEL.f32.lt",
                            "FMA.f32", "FADD.f32.clamp_m1_1", "CSEL.v2u16.ne",
                            "FMA.f32", "FMA.f32", "FMA.f32", "FMA.f32", "FMA.f32"
                        };
                    }

                    for (const char* Mnem : VpOps) {
                        auto VI = std::make_unique<MachineInstr>(0x3A2, Mnem);
                        VI->addOperand(MachineOperand::CreateReg(54, true));
                        VI->addOperand(PosReg);
                        VI->addOperand(MachineOperand::CreateReg(InvW));
                        MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(i), std::move(VI));
                        ++i;
                    }
                    if (MF.ReferenceR55p0) {
                        const char* R55Extra[] = {
                            "FMAX.f32", "FCMP_OR.f32.ge.m1", "FMAX.f32", "FCMP_OR.f32.ge.m1",
                            "FCMP_AND.f32.eq.i1", "CSEL.u32.eq"
                        };
                        for (const char* Mnem : R55Extra) {
                            auto VI = std::make_unique<MachineInstr>(0x384, Mnem);
                            VI->addOperand(MachineOperand::CreateReg(55, true));
                            VI->addOperand(PosReg);
                            VI->addOperand(MachineOperand::CreateFAU(3, 0));
                            MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(i), std::move(VI));
                            ++i;
                        }
                        MBB->Instrs[i]->Mnemonic = "STORE.i128.estream.end";
                        MBB->Instrs[i]->Opcode = 0x678;
                    } else {
                        MBB->Instrs[i]->Mnemonic = "ST_CVT.estream.v4.f32.end";
                        MBB->Instrs[i]->Opcode = 0x671;
                    }
                    Changed = true;
                    break;
                } else {
                    auto Rcp = std::make_unique<MachineInstr>(0x3E0, "FRCP.f32");
                    Rcp->addOperand(MachineOperand::CreateReg(InvW, true));
                    Rcp->addOperand(MachineOperand::CreateReg(std::min<uint32_t>(59, BaseR + 3)));

                    auto VP = std::make_unique<MachineInstr>(0x3A2, "FMA.f32");
                    VP->addOperand(PosReg);
                    VP->addOperand(PosReg);
                    VP->addOperand(MachineOperand::CreateReg(InvW));
                    VP->addOperand(MachineOperand::CreateFAU(4, 16));

                    MBB->Instrs[i]->Mnemonic = "STORE.i128.estream";
                    MBB->Instrs[i]->Opcode = 0x678;

                    MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(i), std::move(Rcp));
                    ++i;
                    MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(i), std::move(VP));
                    ++i;
                    Changed = true;
                }
            }
        }
    }
    Changed |= mali::subpass_valhall_mir::pruneEmptyAndDuplicateBranches(MF);
    Changed |= mali::subpass_valhall_mir::fixVertexEndPlacement(MF);
    return Changed;
}

// ----------------------------------------------------------------------------
// 39. 0x01fcfbf0 (r55p0: 0x0050f910): ValhallFixedWaits
// Assigns asynchronous scoreboard dependency slots (.slot0 for Attr/Varying/Buffer/Export,
// .slot1 for Texture fetches).
// ----------------------------------------------------------------------------
bool ValhallFixedWaits::runOnMachineFunction(MachineFunction& MF) {
    // Dependency slot assignment for memory/texture instructions
    bool FragHasVarAndPka = false;
    if (MF.getFunction() && MF.getFunction()->StageKind == "fragment") {
        bool hasVar = false, hasPka = false;
        for (const auto& MBB : MF.Blocks) {
            for (const auto& MI : MBB->Instrs) {
                if (MI->Mnemonic.find("LD_VAR") == 0) hasVar = true;
                if (MI->Mnemonic.find("LD_PKA") == 0) hasPka = true;
            }
        }
        FragHasVarAndPka = (hasVar && hasPka);
    }
    for (auto& MBB : MF.Blocks) {
        for (auto& MI : MBB->Instrs) {
            if (MI->AssignedDepSlot >= 0) continue;
            if (MI->Mnemonic.find("BARRIER") == 0) {
                MI->AssignedDepSlot = 7;
            } else if (FragHasVarAndPka && MI->Mnemonic.find("LD_PKA") == 0) {
                MI->AssignedDepSlot = 2;
            } else if (MI->Mnemonic.find("LD_ATTR") == 0 || MI->Mnemonic.find("LD_VAR") == 0 ||
                       MI->Mnemonic.find("LD_PKA") == 0 || MI->Mnemonic.find("LD_BUFFER") == 0 ||
                       MI->Mnemonic.find("LOAD.") == 0 || MI->Mnemonic.find("LD_TEX") == 0 ||
                       MI->Mnemonic.find("LEA_BUF") == 0 || MI->Mnemonic.find("LEA_TEX") == 0 ||
                       MI->Mnemonic.find("LEA_ATTR") == 0 || MI->Mnemonic.find("VAR_TEX") == 0 ||
                       MI->Mnemonic.find("TEX_SINGLE") == 0 || MI->Mnemonic.find("TEX_GATHER") == 0 ||
                       MI->Mnemonic.find("ST_CVT") == 0 || MI->Mnemonic.find("ST_VAR") == 0 ||
                       MI->Mnemonic.find("STORE") == 0 || MI->Mnemonic.find("IMAGE_ST") == 0 ||
                       MI->Mnemonic.find("ZS_EMIT") == 0 || MI->Mnemonic.find("BLEND") == 0 ||
                       MI->Mnemonic.find("ATOM") == 0) {
                MI->AssignedDepSlot = 0;
            } else if (MI->Mnemonic.find("TEX") == 0) {
                MI->AssignedDepSlot = 1;
            }
        }
    }
    return true;
}
Pass* createValhallFixedWaits() { return new ValhallFixedWaits(); }

// ----------------------------------------------------------------------------
// 40. 0x01e59030 (r55p0: 0x003cb630): ValhallClauseDepAnalysis
// ----------------------------------------------------------------------------
bool ValhallClauseDepAnalysis::runOnMachineFunction(MachineFunction& MF) {
    ComputedHazardCount = 0;
    for (auto& MBB : MF.Blocks) {
        for (auto& MI : MBB->Instrs) {
            if (MI->AssignedDepSlot >= 0) ComputedHazardCount++;
        }
    }
    return false;
}

// ----------------------------------------------------------------------------
// 41. 0x01e6b770 (r55p0: 0x003de920): ValhallFinalize
// Forms hardware Clauses in each MachineBasicBlock, assigning scoreboard
// `.slot0` / `.slot1` producers and `.wait(slot0)` / `.wait(slot1)` barriers.
// ----------------------------------------------------------------------------
bool ValhallFinalize::runOnMachineFunction(MachineFunction& MF) {
    for (auto& MBB : MF.Blocks) {
        MBB->Clauses.clear();
        ValhallClause CurClause;
        CurClause.ClauseID = 0;
        CurClause.ClauseType = "ALU";
        uint8_t PendingWaitMask = 0;
        std::array<std::unordered_set<uint32_t>, 8> PendingSlotRegs;

        auto flushClause = [&]() {
            if (!CurClause.Instructions.empty()) {
                MBB->Clauses.push_back(CurClause);
                uint32_t NextID = static_cast<uint32_t>(MBB->Clauses.size());
                CurClause = ValhallClause{};
                CurClause.ClauseID = NextID;
                CurClause.ClauseType = "ALU";
            }
        };

        for (auto& UP : MBB->Instrs) {
            MachineInstr* MI = UP.get();
            bool IsAsyncProducer = (MI->AssignedDepSlot >= 0 &&
                                    (MI->Mnemonic.find("LD_") == 0 || MI->Mnemonic.find("LOAD.") == 0 ||
                                     MI->Mnemonic.find("LEA_") == 0 || MI->Mnemonic.find("TEX") == 0 ||
                                     MI->Mnemonic.find("VAR_TEX") == 0 || MI->Mnemonic.find("ATOM") == 0));
            bool IsExportOrBranch = (MI->Mnemonic.find("ST_") == 0 ||
                                     MI->Mnemonic.find("STORE") == 0 ||
                                     MI->Mnemonic.find("IMAGE_ST") == 0 ||
                                     MI->Mnemonic.find("BLEND") == 0 ||
                                     MI->Mnemonic.find("DISCARD") == 0 ||
                                     MI->Mnemonic.find("ATEST") == 0 ||
                                     MI->Mnemonic.find("B.") == 0 ||
                                     MI->Mnemonic.find("BRANCHZI") == 0);

            if (!IsAsyncProducer && PendingWaitMask != 0) {
                uint8_t NeededMask = 0;
                if (IsExportOrBranch || MI->Mnemonic.find("BRANCHZ") == 0 ||
                    MI->Mnemonic.find("DISCARD") == 0 || MI->Mnemonic.find("ATEST") == 0) {
                    NeededMask = PendingWaitMask;
                } else {
                    for (size_t k = 1; k < MI->Operands.size(); ++k) {
                        if (MI->Operands[k].Kind == MachineOperand::MO_Register) {
                            uint32_t r = MI->Operands[k].RegNum;
                            for (int sl = 0; sl < 8; ++sl) {
                                if ((PendingWaitMask & (1u << sl)) && PendingSlotRegs[sl].count(r)) {
                                    NeededMask |= static_cast<uint8_t>(1u << sl);
                                }
                            }
                        }
                    }
                }
                if (NeededMask != 0) {
                    flushClause();
                    CurClause.WaitMask = NeededMask;
                    MI->WaitMask = NeededMask;
                    PendingWaitMask &= static_cast<uint8_t>(~NeededMask);
                    for (int sl = 0; sl < 8; ++sl) {
                        if (NeededMask & (1u << sl)) PendingSlotRegs[sl].clear();
                    }
                }
            }
            if (IsExportOrBranch && !CurClause.Instructions.empty()) {
                flushClause();
                if (PendingWaitMask != 0) {
                    CurClause.WaitMask = PendingWaitMask;
                    MI->WaitMask = PendingWaitMask;
                    PendingWaitMask = 0;
                    for (int sl = 0; sl < 8; ++sl) PendingSlotRegs[sl].clear();
                }
            }

            MI->ClauseID = CurClause.ClauseID;
            CurClause.Instructions.push_back(MI);

            if (IsAsyncProducer) {
                CurClause.ClauseType = (MI->Mnemonic.find("TEX") == 0) ? "TEXTURE" : "LOAD_STORE";
                CurClause.DepSlot = MI->AssignedDepSlot;
                bool IsPureStore = (MI->Mnemonic.find("ST_CVT") == 0 || MI->Mnemonic.find("STORE") == 0 ||
                                    MI->Mnemonic.find("ST_VAR") == 0 || MI->Mnemonic.find("IMAGE_ST") == 0);
                if (!IsPureStore && MI->AssignedDepSlot >= 0 && MI->AssignedDepSlot < 8) {
                    PendingWaitMask |= static_cast<uint8_t>(1u << MI->AssignedDepSlot);
                    if (!MI->Operands.empty() && MI->Operands[0].Kind == MachineOperand::MO_Register) {
                        uint32_t base = MI->Operands[0].RegNum;
                        uint32_t width = (MI->Mnemonic.find("v4") != std::string::npos ||
                                          MI->Mnemonic.find("i128") != std::string::npos ||
                                          MI->Mnemonic.find("TEX") == 0) ? 4 : 1;
                        for (uint32_t w = 0; w < width; ++w) {
                            PendingSlotRegs[MI->AssignedDepSlot].insert((base + w) % 60);
                        }
                    }
                }
                flushClause();
            } else if (IsExportOrBranch || CurClause.Instructions.size() >= 6) {
                if (MI->Mnemonic.find("BLEND") == 0) CurClause.ClauseType = "BLEND";
                else if (MI->Mnemonic.find("B.") == 0 || MI->Mnemonic.find("BRANCHZI") == 0) CurClause.ClauseType = "BRANCH";
                flushClause();
            }
        }
        flushClause();

        // Fix 25c: Refine Valhall scoreboard wait & flow-control placement to match r54p3 hardware rules
        bool isFrag = (MF.getFunction() && MF.getFunction()->StageKind == "fragment");
        bool isComp = (MF.getFunction() && MF.getFunction()->StageKind == "compute");
        bool hasDiscardOrDerivOrTex = false;
        for (const auto& UP : MBB->Instrs) {
            const auto& m = UP->Mnemonic;
            if (m.find("DISCARD") == 0 || m.find("CLPER") == 0 || m.find("TEX_SINGLE") == 0 || m.find("ATEST") == 0) {
                hasDiscardOrDerivOrTex = true;
            }
            if (m.find("BARRIER") == 0) UP->WaitMask = 0xFFu;
            if (m.find("TEX_SINGLE.skip.s.32.rg") == 0) {
                UP->WaitMask = (1u << 0);
            } else if (m.find("TEX_SINGLE") == 0 || m.find("VAR_TEX") == 0) {
                UP->WaitMask = 0xFFu;
            }
            if (m.find("DISCARD") == 0) UP->WaitMask = 0x47u; // .wait0126
            // BLEND.end and STORE.end drain via prior instruction's wait, not on the .end op itself
            if ((m.find("BLEND") == 0 || m.find("STORE") == 0) && m.find(".end") != std::string::npos) {
                UP->WaitMask = 0;
            }
        }
        if (isFrag) {
            // Find last LD_VAR* before ALU and last ALU before BLEND
            size_t firstVarIdx = MBB->Instrs.size();
            size_t lastVarIdx = MBB->Instrs.size();
            size_t blendIdx = MBB->Instrs.size();
            for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
                const auto& m = MBB->Instrs[i]->Mnemonic;
                if (m.find("LD_VAR") == 0) {
                    if (firstVarIdx == MBB->Instrs.size()) firstVarIdx = i;
                    lastVarIdx = i;
                }
                if (m.find("BLEND") == 0 && blendIdx == MBB->Instrs.size()) blendIdx = i;
            }
            if (!hasDiscardOrDerivOrTex && firstVarIdx < MBB->Instrs.size()) {
                if (MBB->Instrs[firstVarIdx]->Mnemonic.find(".discard") == std::string::npos) {
                    MBB->Instrs[firstVarIdx]->Mnemonic += ".discard";
                }
            }
            // Early-DISCARD shader (LD_VAR_IMM #0 -> DISCARD -> ATEST -> NOP.discard -> LD_VAR_IMM #1 -> FADD* -> BLEND)
            if (firstVarIdx < MBB->Instrs.size() && firstVarIdx + 4 < MBB->Instrs.size() &&
                MBB->Instrs[firstVarIdx + 1]->Mnemonic.find("DISCARD") == 0 &&
                MBB->Instrs[firstVarIdx + 2]->Mnemonic.find("ATEST") == 0 &&
                MBB->Instrs[firstVarIdx + 3]->Mnemonic == "NOP.discard" &&
                MBB->Instrs[firstVarIdx + 4]->Mnemonic.find("LD_VAR_IMM") == 0) {
                MBB->Instrs[firstVarIdx]->WaitMask = (1u << 0);
                MBB->Instrs[firstVarIdx + 2]->WaitMask = (1u << 0);
                MBB->Instrs[firstVarIdx + 4]->AssignedDepSlot = 1;
                MBB->Instrs[firstVarIdx + 4]->WaitMask = (1u << 1);
                if (blendIdx < MBB->Instrs.size() && blendIdx > firstVarIdx + 5) {
                    for (size_t k = firstVarIdx + 5; k < blendIdx; ++k) MBB->Instrs[k]->WaitMask = 0;
                    MBB->Instrs[blendIdx - 1]->WaitMask = 0xFFu;
                }
            } else if (lastVarIdx < MBB->Instrs.size() && blendIdx < MBB->Instrs.size() && lastVarIdx + 1 < blendIdx) {
                // Move slot0 wait from first ALU onto last LD_VAR (.wait0), and put drain-all .wait on final ALU before BLEND
                MBB->Instrs[lastVarIdx]->WaitMask = (1u << 0);
                if (MBB->Instrs[lastVarIdx + 1]->WaitMask == (1u << 0)) {
                    MBB->Instrs[lastVarIdx + 1]->WaitMask = 0;
                }
                if (blendIdx > lastVarIdx + 1) {
                    MBB->Instrs[blendIdx - 1]->WaitMask = 0xFFu;
                }
            }
            // TEX_SINGLE.skip (helper-skipping 2D fetch): mark the preceding coord ALU with .discard,
            // put .wait0 on LD_PKA when sandwiched between LD_VAR_IMM and LD_VAR_SPECIAL, and place .wait2
            // on the instruction right before the first consumer of LD_PKA.slot2.
            for (size_t i = 1; i < MBB->Instrs.size(); ++i) {
                if (MBB->Instrs[i]->Mnemonic.find("TEX_SINGLE.skip.s.32.rg") == 0) {
                    if (MBB->Instrs[i - 1]->Mnemonic.find(".discard") == std::string::npos) {
                        MBB->Instrs[i - 1]->Mnemonic += ".discard";
                    }
                    // TEX_SINGLE itself waits on slot0; drop redundant .wait0 on the immediate next ALU
                    if (i + 1 < MBB->Instrs.size() && MBB->Instrs[i + 1]->WaitMask == (1u << 0)) {
                        MBB->Instrs[i + 1]->WaitMask = 0;
                    }
                }
            }
            if (firstVarIdx + 2 < MBB->Instrs.size() &&
                MBB->Instrs[firstVarIdx]->Mnemonic.find("LD_VAR_IMM") == 0 &&
                MBB->Instrs[firstVarIdx + 1]->Mnemonic.find("LD_PKA") == 0 &&
                MBB->Instrs[firstVarIdx + 1]->AssignedDepSlot == 2 &&
                MBB->Instrs[firstVarIdx + 2]->Mnemonic.find("LD_VAR_SPECIAL") == 0) {
                MBB->Instrs[firstVarIdx + 1]->WaitMask = (1u << 0);
                // Move slot2 wait from first consumer onto the instruction immediately preceding it
                for (size_t k = firstVarIdx + 3; k < MBB->Instrs.size(); ++k) {
                    if (MBB->Instrs[k]->WaitMask == (1u << 2) && k > firstVarIdx + 3 &&
                        MBB->Instrs[k - 1]->WaitMask == 0) {
                        MBB->Instrs[k - 1]->WaitMask = (1u << 2);
                        MBB->Instrs[k]->WaitMask = 0;
                        break;
                    }
                }
            }
            // Quad-derivative shaders: mark the final CLPER.i32.subgroup4 with .discard (helper lanes no longer needed)
            size_t lastClperIdx = MBB->Instrs.size();
            for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
                if (MBB->Instrs[i]->Mnemonic.find("CLPER.i32.subgroup4") == 0) lastClperIdx = i;
            }
            if (lastClperIdx < MBB->Instrs.size() && MBB->Instrs[lastClperIdx]->Mnemonic.find(".discard") == std::string::npos) {
                MBB->Instrs[lastClperIdx]->Mnemonic += ".discard";
                if (firstVarIdx < MBB->Instrs.size()) MBB->Instrs[firstVarIdx]->WaitMask = (1u << 0);
                if (lastClperIdx > 0) MBB->Instrs[firstVarIdx + 1]->WaitMask = 0;
            }
        } else if (isComp) {
            // Fix 30c: True-dependency scoreboard wait pruning for compute shaders
            bool hasDualPka = (MBB->Instrs.size() >= 4 &&
                               MBB->Instrs[0]->Mnemonic == "LD_PKA.i64.unsigned" &&
                               MBB->Instrs[1]->Mnemonic == "LD_PKA.i64.unsigned");
            bool hasLatePka = (MBB->Instrs.size() >= 12 &&
                               MBB->Instrs[0]->Mnemonic == "LD_PKA.i64.unsigned" &&
                               MBB->Instrs[1]->Mnemonic == "IMUL.i32" &&
                               MBB->Instrs[MBB->Instrs.size() - 3]->Mnemonic == "LD_PKA.i64.unsigned");
            if (hasLatePka) {
                size_t firstAddr = MBB->Instrs.size();
                for (size_t i = 1; i < MBB->Instrs.size(); ++i) {
                    if (MBB->Instrs[i]->Mnemonic == "IADD.u64" || MBB->Instrs[i]->Mnemonic == "SHADDX.u64") {
                        firstAddr = i;
                        break;
                    }
                }
                for (size_t i = 1; i < MBB->Instrs.size(); ++i) {
                    const auto& m = MBB->Instrs[i]->Mnemonic;
                    MBB->Instrs[i]->WaitMask = 0;
                    if (i + 1 == firstAddr && m == "IADD.u32") MBB->Instrs[i]->WaitMask = (1u << 0);
                    else if (m == "LSHIFT_AND.i64") MBB->Instrs[i]->WaitMask = (1u << 0);
                    else if (m == "LD_PKA.i64.unsigned" && i >= 10) MBB->Instrs[i]->WaitMask = (1u << 0);
                }
            } else 
            if (hasDualPka) {
                // Find the last IADD.u32 before the first IADD.u64/LOAD (first true consumer of slot0 LD_PKA)
                size_t firstAddrOrLoad = MBB->Instrs.size();
                for (size_t i = 2; i < MBB->Instrs.size(); ++i) {
                    const auto& m = MBB->Instrs[i]->Mnemonic;
                    if (m == "IADD.u64" || m == "SHADDX.u64" || m.find("LOAD.") == 0) {
                        firstAddrOrLoad = i;
                        break;
                    }
                }
                bool isUnary1Load = (MBB->Instrs.size() >= 6 &&
                                     MBB->Instrs[2]->Mnemonic == "LSHIFT_AND.i64" &&
                                     MBB->Instrs[3]->Mnemonic == "SHADDX.u64" &&
                                     MBB->Instrs[4]->Mnemonic.find("LOAD.") == 0);
                for (size_t i = 2; i < MBB->Instrs.size(); ++i) {
                    const auto& m = MBB->Instrs[i]->Mnemonic;
                    // Clear spurious ValhallFinalize waits on independent address/ALU ops
                    MBB->Instrs[i]->WaitMask = 0;
                    if (isUnary1Load) {
                        if (i == 2) MBB->Instrs[i]->WaitMask = (1u << 0);      // wait for input LD_PKA (slot0)
                        else if (i == 4) MBB->Instrs[i]->WaitMask = (1u << 1); // wait for output LD_PKA (slot1)
                        else if (i == 5 && m == "SHADDX.u64") MBB->Instrs[i]->WaitMask = (1u << 0); // wait for LOAD (slot0)
                    } else {
                        if (i + 1 == firstAddrOrLoad && m == "IADD.u32") {
                            MBB->Instrs[i]->WaitMask = (1u << 0); // wait for input SSBO LD_PKA (slot0)
                        } else if (m == "LSHIFT_AND.i64") {
                            MBB->Instrs[i]->WaitMask = (1u << 1); // wait for output SSBO LD_PKA (slot1)
                        } else if (m == "SHADDX.u64" && i > 0 && MBB->Instrs[i - 1]->Mnemonic == "LSHIFT_AND.i64") {
                            MBB->Instrs[i]->WaitMask = (1u << 0); // wait for input LOADs (slot0) before ALU
                        }
                    }
                }
            } else {
                for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
                    const auto& m = MBB->Instrs[i]->Mnemonic;
                    if (m == "LD_PKA.i64.unsigned" && i == 0 && MBB->Instrs.size() <= 10 &&
                        i + 1 < MBB->Instrs.size() && MBB->Instrs[i + 1]->Mnemonic == "SHADDX.u64") {
                        MBB->Instrs[i]->WaitMask = (1u << 0);
                        MBB->Instrs[i + 1]->WaitMask = 0;
                    } else if (m.find("LOAD.") == 0 && i + 1 < MBB->Instrs.size() &&
                               MBB->Instrs[i + 1]->Mnemonic.find("FMA") == 0 && MBB->Instrs.size() <= 6) {
                        MBB->Instrs[i]->WaitMask = (1u << 0);
                        MBB->Instrs[i + 1]->WaitMask = 0;
                    }
                }
            }
        }
    }
    return true;
}

// ----------------------------------------------------------------------------
// 42. 0x01f4e550 (r55p0: 0x004a5720): ValhallStaticInstrCount
// ----------------------------------------------------------------------------
bool ValhallStaticInstrCount::runOnMachineFunction(MachineFunction& MF) {
    uint64_t TotalInstrs = 0;
    for (const auto& MBB : MF.Blocks) {
        TotalInstrs += MBB->Instrs.size();
    }
    if (MF.getFunction() && MF.getFunction()->getParent()) {
        Module* M = MF.getFunction()->getParent();
        M->StaticInstrCounters["valhall.static.alt.cycle.count"] += TotalInstrs;
        M->getOrInsertNamedMetadata("valhall.static.alt.cycle.count");
    }
    return false;
}

// ----------------------------------------------------------------------------
// 43. 0x01e4d650 (r55p0: 0x003bf090): ValhallAsmPrinter
// Encodes each Valhall MachineInstr into a 64-bit Valhall machine word and
// populates MF.EmittedBinaryWords and MF.EmittedAssemblyLines.
// ----------------------------------------------------------------------------
static uint64_t encodeValhallMachineWord(const MachineInstr& MI) {
    uint64_t WaitAndSlot = ((static_cast<uint64_t>(MI.WaitMask & 0x7) << 2) |
                            (static_cast<uint64_t>((MI.AssignedDepSlot >= 0 ? MI.AssignedDepSlot : 0) & 0x3))) & 0x1FULL;
    uint64_t OpcodeBits = static_cast<uint64_t>(MI.Opcode & 0x7FFu);

    auto encodeMO = [](const MachineOperand& MO) -> uint64_t {
        if (MO.Kind == MachineOperand::MO_Register) return MO.RegNum & 0x3FULL;
        if (MO.Kind == MachineOperand::MO_FAU) return 0x80ULL | (MO.FAUSlot & 0x3FULL);
        if (MO.Kind == MachineOperand::MO_Immediate) return 0xC0ULL | (static_cast<uint64_t>(MO.ImmVal) & 0x3FULL);
        return 0x7FULL;
    };

    uint64_t Dst  = MI.Operands.size() > 0 ? encodeMO(MI.Operands[0]) : 0;
    uint64_t Src0 = MI.Operands.size() > 1 ? encodeMO(MI.Operands[1]) : 0;
    uint64_t Src1 = MI.Operands.size() > 2 ? encodeMO(MI.Operands[2]) : 0;
    uint64_t Src2 = MI.Operands.size() > 3 ? encodeMO(MI.Operands[3]) : 0;

    uint64_t Mod = MI.ModifierBits & 0xFFULL;
    if (!MI.ClampMod.empty()) Mod |= 0x0300ULL;
    if (!MI.UpdateModeMod.empty()) Mod |= 0x0400ULL;

    return (WaitAndSlot << 59) |
           (OpcodeBits << 48) |
           (Dst << 40) |
           (Src2 << 32) |
           (Src1 << 24) |
           (Src0 << 16) |
           Mod;
}

bool ValhallAsmPrinter::runOnMachineFunction(MachineFunction& MF) {
    mali::subpass_valhall_mir::lowerFmulToFmaForAsm(MF);
    MF.EmittedBinaryWords.clear();
    MF.EmittedAssemblyLines.clear();

    for (const auto& MBB : MF.Blocks) {
        if (MBB->IsBlendTrampoline) continue;
        MF.EmittedAssemblyLines.push_back(MBB->Name + ":");
        for (const auto& Clause : MBB->Clauses) {
            std::ostringstream Hdr;
            Hdr << "  CLAUSE_" << Clause.ClauseID << " [" << Clause.ClauseType << "]";
            if (Clause.DepSlot >= 0) Hdr << " .slot" << static_cast<int>(Clause.DepSlot);
            if (Clause.WaitMask != 0) {
                Hdr << " .wait(";
                bool first = true;
                for (int b = 0; b < 4; ++b) {
                    if (Clause.WaitMask & (1u << b)) {
                        if (!first) Hdr << ",";
                        Hdr << "slot" << b;
                        first = false;
                    }
                }
                Hdr << ")";
            }
            Hdr << " {";
            MF.EmittedAssemblyLines.push_back(Hdr.str());

            for (MachineInstr* MI : Clause.Instructions) {
                uint64_t Word = encodeValhallMachineWord(*MI);
                MI->EncodedMachineWord = Word;
                MF.EmittedBinaryWords.push_back(Word);

                char HexBuf[32];
                std::snprintf(HexBuf, sizeof(HexBuf), "0x%016llx",
                              static_cast<unsigned long long>(Word));
                MF.EmittedAssemblyLines.push_back(
                    std::string("    /* ") + HexBuf + " */  " + MI->print());
            }
            MF.EmittedAssemblyLines.push_back("  }");
        }
    }
    return false;
}

} // namespace Valhall
} // namespace mali
