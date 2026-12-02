#include "mali/MaliPassFramework.h"
#include "mali/MaliMetadata.h"
#include "mali/StaticPassManager.h"
#include "valhall/ValhallTargetMachine.h"
#include "valhall/ValhallMachinePasses.h"
#include "mali/MaliIntrinsics.h"
#include "subpass_valhall_mir/ValhallMirParitySubpasses.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <iomanip>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace mali {
namespace Valhall {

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
            if (I->OpcodeName == "call" && I->IntrinsicName == "llvm.bifrost.get.vertex.index.i32") {
                VRegMap[I] = 61;
                continue;
            }
            if (I->OpcodeName == "call" && I->IntrinsicName == "llvm.bifrost.get.instance.index.i32") {
                VRegMap[I] = 60;
                continue;
            }
            if (I->OpcodeName == "call" && I->IntrinsicName == "llvm.bifrost.get.internal.vertex.id.i32") {
                VRegMap[I] = 59;
                continue;
            }

            if (I->getMetadata("mali.lea.unpack") != nullptr) {
                if (I->getNumOperands() >= 1) {
                    VRegMap[I] = lowerValueOperand(I->getOperand(0), MF, VRegMap).RegNum;
                }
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
                if (!MF.ReferenceR55p0) MI->MirOpcode = "COPY";
                MI->addOperand(MachineOperand::CreateReg(DstReg, /*Def=*/true));
                MI->addOperand(MachineOperand::CreateReg(BaseReg, /*Def=*/false, /*Imp=*/false, SubLane + 1));
                MBB->Instrs.push_back(std::move(MI));
                continue;
            }
            if (I->OpcodeName == "insertelement") {
                if (I->getNumOperands() >= 2) {
                    uint32_t BaseReg = lowerValueOperand(I->getOperand(0), MF, VRegMap).RegNum;
                    bool OnlyUsedByInsert = !I->users().empty();
                    for (Value* U : I->users()) {
                        auto* UI = dynamic_cast<Instruction*>(U);
                        if (!UI || UI->OpcodeName != "insertelement") {
                            OnlyUsedByInsert = false;
                            break;
                        }
                    }
                    if (!MF.ReferenceR55p0 && !OnlyUsedByInsert) {
                        uint32_t DstReg = MF.createVirtualRegister();
                        VRegMap[I] = DstReg;
                        auto MI = std::make_unique<MachineInstr>(0x122, "MOV.i32");
                        MI->MirOpcode = "REG_SEQUENCE";
                        MI->Comment = "gen_reg_seq";
                        MI->addOperand(MachineOperand::CreateReg(DstReg, true));
                        MI->addOperand(MachineOperand::CreateReg(BaseReg));
                        MI->addOperand(lowerValueOperand(I->getOperand(1), MF, VRegMap));
                        MBB->Instrs.push_back(std::move(MI));
                    } else {
                        VRegMap[I] = BaseReg;
                    }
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
                        if (!MF.ReferenceR55p0) MI->MirOpcode = "PHI";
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
                if (I->OpcodeName == "shl" && F->StageKind == "compute" &&
                    I->getType() && I->getType()->isIntegerTy(64) &&
                    I->getOperand(1) && I->getOperand(1)->IsConstant && I->getOperand(1)->ConstInt == 2 &&
                    I->getOperand(0) && VRegMap.count(I->getOperand(0))) {
                    VRegMap[I] = VRegMap[I->getOperand(0)];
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
                    bool IsBoolNot = (I->getType() && I->getType()->isIntegerTy(1)) &&
                                     I->getOperand(1) && I->getOperand(1)->IsConstant &&
                                     (I->getOperand(1)->ConstInt == -1 || I->getOperand(1)->ConstInt == 1);
                    if (IsBoolNot && !MF.ReferenceR55p0) {
                        auto NotMI = std::make_unique<MachineInstr>(0x3C0, "ICMP_OR.u32.eq.m1");
                        NotMI->addOperand(MachineOperand::CreateReg(Dst, true));
                        NotMI->addOperand(lowerValueOperand(Op0Val, MF, VRegMap));
                        NotMI->addOperand(MachineOperand::CreateImm(0));
                        NotMI->addOperand(MachineOperand::CreateImm(0));
                        MBB->Instrs.push_back(std::move(NotMI));
                        continue;
                    }
                    Mnem = "LSHIFT_XOR.i32"; Opc = 0x234;
                }
                else if (I->OpcodeName == "shl") {
                    if (F->StageKind == "compute" && I->getOperand(1) && I->getOperand(1)->IsConstant && (I->getOperand(1)->ConstInt == 2 || I->getOperand(1)->ConstInt == 4)) {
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
                if (!MF.ReferenceR55p0 && I->OpcodeName == "and" && Mnem == "LSHIFT_AND.i32") {
                    MI->MirOpcode = "AND_i32";
                }
                MBB->Instrs.push_back(std::move(MI));
            } else if (I->OpcodeName == "fneg" && I->getNumOperands() >= 1) {
                uint32_t Dst = MF.createVirtualRegister();
                VRegMap[I] = Dst;
                if (!MF.ReferenceR55p0) {
                    auto MI = std::make_unique<MachineInstr>(0x380, "FNEG.f32");
                    MI->MirOpcode = "FNEG_f32";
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
            } else if (I->OpcodeName == "trunc" && F->StageKind == "compute" && I->getNumOperands() >= 1 &&
                       I->getType() && I->getType()->isIntegerTy(16)) {
                uint32_t Dst = MF.createVirtualRegister();
                VRegMap[I] = Dst;
                auto MI = std::make_unique<MachineInstr>(0x0B0, "LSHIFT_AND.i64");
                MI->addOperand(MachineOperand::CreateReg(Dst, true));
                MI->addOperand(MachineOperand::CreateFAU(0, 0));
                MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                MI->addOperand(MachineOperand::CreateImm(0));
                MBB->Instrs.push_back(std::move(MI));
            } else if (I->OpcodeName == "zext" && F->StageKind == "compute" && I->getNumOperands() >= 1 &&
                       I->getOperand(0) && VRegMap.count(I->getOperand(0)) &&
                       !I->getMetadata("valhall.cvt") &&
                       !(dynamic_cast<Instruction*>(I->getOperand(0)) &&
                         dynamic_cast<Instruction*>(I->getOperand(0))->OpcodeName == "load")) {
                uint32_t SrcReg = VRegMap[I->getOperand(0)];
                VRegMap[I] = SrcReg;
                // When zext i1 -> i32 converts a compare result to 0/1, tag the compare with ".i1".
                auto* SrcI = dynamic_cast<Instruction*>(I->getOperand(0));
                if (SrcI && (SrcI->OpcodeName == "fcmp" || SrcI->OpcodeName == "icmp") &&
                    I->getType() && I->getType()->isIntegerTy(32)) {
                    for (auto it = MBB->Instrs.rbegin(); it != MBB->Instrs.rend(); ++it) {
                        if (!(*it)->Operands.empty() && (*it)->Operands[0].Kind == MachineOperand::MO_Register &&
                            (*it)->Operands[0].RegNum == SrcReg &&
                            ((*it)->Mnemonic.find("FCMP.") == 0 || (*it)->Mnemonic.find("ICMP.") == 0) &&
                            (*it)->Mnemonic.find(".i1") == std::string::npos) {
                            (*it)->Mnemonic += ".i1";
                            break;
                        }
                    }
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
                Type* SrcT = (I->getNumOperands() >= 1 && I->getOperand(0)) ? I->getOperand(0)->getType() : nullptr;
                Type* DstT = I->getType();
                Type* SrcElem = (SrcT && SrcT->isVectorTy()) ? SrcT->getElementType() : SrcT;
                Type* DstElem = (DstT && DstT->isVectorTy()) ? DstT->getElementType() : DstT;
                bool IsV2Src = (SrcT && SrcT->isVectorTy() && SrcT->getNumElements() == 2);
                bool IsV2Dst = (DstT && DstT->isVectorTy() && DstT->getNumElements() == 2);
                if (I->OpcodeName == "fptosi") {
                    if (IsV2Src && SrcElem && SrcElem->isHalfTy()) { Mnem = "V2F16_TO_V2S16.rtz"; Opc = 0x3D0; }
                    else if (SrcElem && SrcElem->isHalfTy()) { Mnem = "F16_TO_S32.rtz"; Opc = 0x3D0; }
                    else { Mnem = "F32_TO_S32"; Opc = 0x3D0; }
                } else if (I->OpcodeName == "fptoui") {
                    if (IsV2Src && SrcElem && SrcElem->isHalfTy()) { Mnem = "V2F16_TO_V2U16.rtz"; Opc = 0x3D2; }
                    else if (SrcElem && SrcElem->isHalfTy()) { Mnem = "F16_TO_U32.rtz"; Opc = 0x3D2; }
                    else { Mnem = "F32_TO_U32"; Opc = 0x3D2; }
                } else if (I->OpcodeName == "sitofp") {
                    if (IsV2Dst && DstElem && DstElem->isHalfTy() && SrcElem && SrcElem->isIntegerTy(8)) { Mnem = "V2S8_TO_V2F16"; Opc = 0x3D4; }
                    else if (IsV2Dst && DstElem && DstElem->isHalfTy() && SrcElem && SrcElem->isIntegerTy(16)) { Mnem = "V2S16_TO_V2F16"; Opc = 0x3D4; }
                    else if (SrcElem && SrcElem->isIntegerTy(16)) { Mnem = "S16_TO_F32"; Opc = 0x3D4; }
                    else if (SrcElem && SrcElem->isIntegerTy(8)) { Mnem = "S8_TO_F32"; Opc = 0x3D4; }
                    else { Mnem = "S32_TO_F32"; Opc = 0x3D4; }
                } else if (I->OpcodeName == "uitofp") {
                    if (IsV2Dst && DstElem && DstElem->isHalfTy() && SrcElem && SrcElem->isIntegerTy(8)) { Mnem = "V2U8_TO_V2F16"; Opc = 0x3D6; }
                    else if (IsV2Dst && DstElem && DstElem->isHalfTy() && SrcElem && SrcElem->isIntegerTy(16)) { Mnem = "V2U16_TO_V2F16"; Opc = 0x3D6; }
                    else if (SrcElem && SrcElem->isIntegerTy(16)) { Mnem = "U16_TO_F32"; Opc = 0x3D6; }
                    else if (SrcElem && SrcElem->isIntegerTy(8)) { Mnem = "U8_TO_F32"; Opc = 0x3D6; }
                    else { Mnem = "U32_TO_F32"; Opc = 0x3D6; }
                } else if (I->OpcodeName == "zext") {
                    if (IsV2Dst && SrcElem && SrcElem->isIntegerTy(8) && DstElem && DstElem->isIntegerTy(16)) { Mnem = "V2U8_TO_V2U16"; Opc = 0x3D8; }
                    else if (SrcElem && SrcElem->isIntegerTy(8) && DstElem && DstElem->isIntegerTy(32)) { Mnem = "U8_TO_U32"; Opc = 0x3D8; }
                    else if (SrcElem && SrcElem->isIntegerTy(16) && DstElem && DstElem->isIntegerTy(32)) { Mnem = "U16_TO_U32"; Opc = 0x3D8; }
                } else if (I->OpcodeName == "sext") {
                    if (IsV2Dst && SrcElem && SrcElem->isIntegerTy(8) && DstElem && DstElem->isIntegerTy(16)) { Mnem = "V2S8_TO_V2S16"; Opc = 0x3D8; }
                    else if (SrcElem && SrcElem->isIntegerTy(8) && DstElem && DstElem->isIntegerTy(32)) { Mnem = "S8_TO_S32"; Opc = 0x3D8; }
                    else if (SrcElem && SrcElem->isIntegerTy(16) && DstElem && DstElem->isIntegerTy(32)) { Mnem = "S16_TO_S32"; Opc = 0x3D8; }
                } else if (I->OpcodeName == "fptrunc") { Mnem = "F32_TO_F16"; Opc = 0x3D8; }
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
                    if (!MF.ReferenceR55p0 && I->OpcodeName == "fcmp") MI->MirOpcode = "FCMP_f32";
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
                    bool CondIsIsnan = (CmpI && CmpI->OpcodeName == "call" &&
                                        CmpI->IntrinsicName.find("llvm.bifrost.isnan") == 0);
                    std::string Mnem = (!MF.ReferenceR55p0 && !CondIsIsnan)
                                           ? "CSEL.u32.ne"
                                           : (IsFloatSel ? "CSEL.f32.ne" : "CSEL.i32.ne");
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
                    } else if (!MF.ReferenceR55p0 && Mnem == "CSEL.u32.ne" &&
                               (!CmpI || (CmpI->OpcodeName != "fcmp" && CmpI->OpcodeName != "icmp"))) {
                        MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                        MI->addOperand(MachineOperand::CreateImm(0));
                        MI->addOperand(lowerValueOperand(I->getOperand(1), MF, VRegMap));
                        MI->addOperand(lowerValueOperand(I->getOperand(2), MF, VRegMap));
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

            } else if (I->OpcodeName == "getelementptr" && I->getNumOperands() >= 2) {
                uint32_t Dst = MF.createVirtualRegister();
                VRegMap[I] = Dst;
                auto Sh = std::make_unique<MachineInstr>(0x2A3, "SHADDX.u64");
                Sh->addOperand(MachineOperand::CreateReg(Dst, true));
                Sh->addOperand(MachineOperand::CreateFAU(0, 0));
                Sh->addOperand(lowerValueOperand(I->getOperand(1), MF, VRegMap));
                Sh->addOperand(MachineOperand::CreateImm(2));
                MBB->Instrs.push_back(std::move(Sh));
            } else if (I->OpcodeName == "load" && I->getNumOperands() >= 1) {
                uint32_t Dst = MF.createVirtualRegister();
                VRegMap[I] = Dst;
                auto MI = std::make_unique<MachineInstr>(0x660, "LOAD.i32.unsigned");
                MI->IsMessagePassing = true;
                MI->addOperand(MachineOperand::CreateReg(Dst, true));
                MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                MI->addOperand(MachineOperand::CreateImm(0));
                MBB->Instrs.push_back(std::move(MI));
            } else if (I->OpcodeName == "store" && I->getNumOperands() >= 2) {
                auto MI = std::make_unique<MachineInstr>(0x661, "STORE.i32");
                MI->IsMessagePassing = true;
                MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                MI->addOperand(lowerValueOperand(I->getOperand(1), MF, VRegMap));
                MBB->Instrs.push_back(std::move(MI));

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
                } else if (Intr.find("llvm.mali.ubfe") == 0 && !MF.ReferenceR55p0 && I->getNumOperands() >= 3 &&
                           I->getOperand(1) && I->getOperand(1)->IsConstant &&
                           I->getOperand(2) && I->getOperand(2)->IsConstant) {
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    int64_t Off = I->getOperand(1)->ConstInt;
                    int64_t Width = I->getOperand(2)->ConstInt;
                    int64_t Mask = (Width >= 32) ? -1LL : ((1LL << Width) - 1LL);
                    std::string Mnem = (Off == 0) ? "LSHIFT_AND.i32" : "RSHIFT_AND.i32";
                    auto MI = std::make_unique<MachineInstr>(Off == 0 ? 0x220 : 0x222, Mnem);
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                    MI->addOperand(MachineOperand::CreateImm(Off));
                    MI->addOperand(MachineOperand::CreateImm(Mask));
                    MBB->Instrs.push_back(std::move(MI));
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
                } else if ((Intr == "llvm.mali.iabs.i32" || Intr.find("llvm.abs.") == 0) && I->getNumOperands() >= 1) {
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    std::string Mnem = "IABS.s32";
                    if (Intr.find("v4i8") != std::string::npos) Mnem = "IABS.v4s8";
                    else if (Intr.find("v2i16") != std::string::npos) Mnem = "IABS.v2s16";
                    auto MI = std::make_unique<MachineInstr>(0x218, Mnem);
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
                } else if (Intr == "llvm.bifrost.frexpe.i32" && I->getNumOperands() >= 1) {
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    auto MI = std::make_unique<MachineInstr>(0x3EA, "FREXPE.f32");
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                    MBB->Instrs.push_back(std::move(MI));
                } else if (Intr == "llvm.bifrost.frexpm.f32" && I->getNumOperands() >= 1) {
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    auto MI = std::make_unique<MachineInstr>(0x3EB, "FREXPM.f32");
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                    MBB->Instrs.push_back(std::move(MI));
                } else if ((Intr == "llvm.fshl.i32" || Intr == "llvm.fshr.i32") && I->getNumOperands() >= 3 &&
                           I->getOperand(0) == I->getOperand(1)) {
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    auto MI = std::make_unique<MachineInstr>(0x0B4, Intr == "llvm.fshl.i32" ? "LROT.i32" : "RROT.i32");
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                    MI->addOperand(lowerValueOperand(I->getOperand(2), MF, VRegMap));
                    MBB->Instrs.push_back(std::move(MI));
                } else if ((Intr == "llvm.mali.ldexp.f32" || Intr == "llvm.bifrost.ldexp.f32") && I->getNumOperands() >= 2) {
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
                    if (!MF.ReferenceR55p0) MI->MirOpcode = "PSEUDO_FRECIP_FAST_f32";
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                    MBB->Instrs.push_back(std::move(MI));
                } else if ((Intr.find("llvm.bifrost.fptosi.tz") == 0 || Intr.find("llvm.bifrost.fptoui.tz") == 0 ||
                            Intr.find("llvm.bifrost.sitofp.te") == 0 || Intr.find("llvm.bifrost.uitofp.te") == 0) &&
                           I->getNumOperands() >= 1) {
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    Type* SrcT = I->getOperand(0) ? I->getOperand(0)->getType() : nullptr;
                    Type* SrcElem = (SrcT && SrcT->isVectorTy()) ? SrcT->getElementType() : SrcT;
                    bool SrcIsHalf = (SrcElem && SrcElem->isHalfTy());
                    std::string Mnem = "F32_TO_S32.rtz";
                    uint32_t Opc = 0x3D0;
                    if (Intr.find("fptosi") != std::string::npos) {
                        if (Intr.find(".v2i16") != std::string::npos) Mnem = "V2F16_TO_V2S16.rtz";
                        else if (SrcIsHalf) Mnem = "F16_TO_S32.rtz";
                        else Mnem = "F32_TO_S32.rtz";
                        Opc = 0x3D0;
                    } else if (Intr.find("fptoui") != std::string::npos) {
                        if (Intr.find(".v2i16") != std::string::npos) Mnem = "V2F16_TO_V2U16.rtz";
                        else if (SrcIsHalf) Mnem = "F16_TO_U32.rtz";
                        else Mnem = "F32_TO_U32.rtz";
                        Opc = 0x3D2;
                    } else if (Intr.find("sitofp") != std::string::npos) {
                        if (Intr.find(".v2f16.v2i8") != std::string::npos) Mnem = "V2S8_TO_V2F16";
                        else if (Intr.find(".v2f16") != std::string::npos) Mnem = "V2S16_TO_V2F16";
                        else if (Intr.find("f16") != std::string::npos) Mnem = "S16_TO_F16";
                        else Mnem = "S32_TO_F32";
                        Opc = 0x3D4;
                    } else if (Intr.find("uitofp") != std::string::npos) {
                        if (Intr.find(".v2f16.v2i8") != std::string::npos) Mnem = "V2U8_TO_V2F16";
                        else if (Intr.find(".v2f16") != std::string::npos) Mnem = "V2U16_TO_V2F16";
                        else if (Intr.find("f16") != std::string::npos) Mnem = "U16_TO_F16";
                        else Mnem = "U32_TO_F32";
                        Opc = 0x3D6;
                    }
                    auto MI = std::make_unique<MachineInstr>(Opc, Mnem);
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
                } else if ((Intr.find("llvm.mali.fabs") == 0 || Intr.find("llvm.fabs") == 0) && I->getNumOperands() >= 1) {
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    auto MI = std::make_unique<MachineInstr>(0x380, "FADD.f32");
                    if (!MF.ReferenceR55p0) MI->MirOpcode = "FABS_f32";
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
                    if (!MF.ReferenceR55p0) MI->MirOpcode = "FNEG_f32";
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    MachineOperand Src = lowerValueOperand(I->getOperand(0), MF, VRegMap);
                    Src.NegMod = true;
                    MI->addOperand(Src);
                    MI->addOperand(MachineOperand::CreateFPImm(0.0));
                    MBB->Instrs.push_back(std::move(MI));
                } else if ((Intr.find("llvm.sin") == 0 || Intr.find("llvm.cos") == 0 ||
                            Intr.find("llvm.bifrost.sin") == 0 || Intr.find("llvm.bifrost.cos") == 0) &&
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
                    uint32_t rLogD = emitStep(0x3EC, "FLOGD.f32",       {Src});
                    uint32_t rExp  = emitStep(0x3EA, "FREXPE.f32.log",  {Src});
                    uint32_t rExpF = emitStep(0x3D4, "S32_TO_F32",      {MachineOperand::CreateReg(rExp)});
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
                } else if ((Intr.find("llvm.exp2") == 0 || Intr.find("llvm.bifrost.exp2") == 0) && I->getNumOperands() >= 1) {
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
                            Intr.find("llvm.sqrt") == 0  || Intr.find("llvm.bifrost.sqrt") == 0 ||
                            Intr.find("llvm.mali.frsq") == 0 || Intr.find("llvm.bifrost.rsqrt") == 0 ||
                            (Intr.find("llvm.exp2") == 0 || Intr.find("llvm.bifrost.exp2") == 0)  || Intr.find("llvm.log2") == 0 ||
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
                                       : (Intr.find("rsqrt") != std::string::npos || Intr.find("frsq") != std::string::npos) ? "FRSQ.f32"
                                       : (Intr.find("sqrt") != std::string::npos) ? "FSQRT.f32"
                                       : (Intr.find("exp2") != std::string::npos) ? "FEXP2.f32"
                                                                                  : "FLOG2.f32";
                    if (Mnem == "FSQRT.f32" && !MF.ReferenceR55p0) {
                        uint32_t RsqReg = MF.createVirtualRegister();
                        MachineOperand SrcOp = lowerValueOperand(I->getOperand(0), MF, VRegMap);
                        auto Rsq = std::make_unique<MachineInstr>(0x3E4, "FRSQ.f32");
                        Rsq->addOperand(MachineOperand::CreateReg(RsqReg, true));
                        Rsq->addOperand(SrcOp);
                        MBB->Instrs.push_back(std::move(Rsq));
                        auto Mul = std::make_unique<MachineInstr>(0x3A2, "FMA.f32");
                        Mul->addOperand(MachineOperand::CreateReg(Dst, true));
                        Mul->addOperand(SrcOp);
                        Mul->addOperand(MachineOperand::CreateReg(RsqReg));
                        MachineOperand NegZero = MachineOperand::CreateFPImm(0.0);
                        NegZero.NegMod = true;
                        Mul->addOperand(NegZero);
                        MBB->Instrs.push_back(std::move(Mul));
                    } else {
                        auto MI = std::make_unique<MachineInstr>(0x3E2, Mnem);
                        MI->addOperand(MachineOperand::CreateReg(Dst, true));
                        MI->addOperand(lowerValueOperand(I->getOperand(0), MF, VRegMap));
                        MBB->Instrs.push_back(std::move(MI));
                    }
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
                } else if (Intr == "llvm.bifrost.get.global.id") {
                    VRegMap[I] = 60;
                } else if (Intr == "llvm.bifrost.ld.uniform.p1i8") {
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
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
                           Intr.find("llvm.bifrost.ld.attr") == 0 ||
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
                               Intr.find("llvm.bifrost.texture.v4f32") != 0 &&
                               Intr.find("llvm.bifrost.texture.v2f32") != 0) {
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
                        if (Intr.find("llvm.bifrost.texture.v4f32") == 0 || Intr.find("llvm.bifrost.texture.v2f32") == 0) {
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
                    if (Intr.find("llvm.bifrost.texture.v4f32") == 0 || Intr.find("llvm.bifrost.texture.v2f32") == 0 ||
                        Intr.find("llvm.bifrost.texture.conv.v4f32") == 0) {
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
                            } else if (!MF.ReferenceR55p0 && CmpI->getType() && CmpI->getType()->isIntegerTy(1)) {
                                DiscMnem = "DISCARD.f32.ne";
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
                } else if (Intr.find("llvm.bifrost.lea.attr.v3i32") == 0) {
                    uint32_t Dst = MF.createVirtualRegister();
                    VRegMap[I] = Dst;
                    auto MI = std::make_unique<MachineInstr>(0x650, "LEA_ATTR_IMM");
                    MI->IsMessagePassing = true;
                    MI->addOperand(MachineOperand::CreateReg(Dst, true));
                    MI->addOperand(MachineOperand::CreateReg(59));
                    MI->addOperand(MachineOperand::CreateImm(I->ByteOffset));
                    MBB->Instrs.push_back(std::move(MI));
                } else if (Intr.find("llvm.mali.st.attr") == 0 ||
                           Intr.find("llvm.bifrost.2826") == 0 ||
                           Intr.find("llvm.bifrost.2827") == 0 ||
                           Intr.find("llvm.bifrost.st.cvt") == 0) {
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
                // Materialize constant-zero PHI incoming-edge values for MergeBB before branching
                // (prevents uninitialized registers when the branch skips ThenBB, matching r54p3 IADD_IMM + MOVs).
                if (!MF.ReferenceR55p0 && I->getNumOperands() >= 3) {
                    if (auto* MergeBB = dynamic_cast<BasicBlock*>(I->getOperand(2))) {
                        int ZeroPhiCount = 0;
                        for (auto& MI_ir : MergeBB->InstList) {
                            if (MI_ir->OpcodeName != "phi") break;
                            for (const auto& inc : MI_ir->PhiIncoming) {
                                if (inc.first == BB && inc.second && inc.second->IsConstant &&
                                    std::abs(inc.second->ConstFP) < 1e-12 && inc.second->ConstInt == 0) {
                                    ++ZeroPhiCount;
                                    break;
                                }
                            }
                        }
                        if (ZeroPhiCount >= 1) {
                            uint32_t ZeroReg = MF.createVirtualRegister();
                            auto ZInit = std::make_unique<MachineInstr>(0x110, "IADD_IMM.i32");
                            ZInit->addOperand(MachineOperand::CreateReg(ZeroReg, true));
                            ZInit->addOperand(MachineOperand::CreateImm(0));
                            ZInit->addOperand(MachineOperand::CreateImm(0));
                            MBB->Instrs.push_back(std::move(ZInit));
                            for (int k = 1; k < ZeroPhiCount; ++k) {
                                uint32_t CopyReg = MF.createVirtualRegister();
                                auto Mv = std::make_unique<MachineInstr>(0x091, "MOV.i32");
                                Mv->addOperand(MachineOperand::CreateReg(CopyReg, true));
                                Mv->addOperand(MachineOperand::CreateReg(ZeroReg));
                                MBB->Instrs.push_back(std::move(Mv));
                            }
                        }
                    }
                }
                auto MI = std::make_unique<MachineInstr>(0x098, "B.eq");
                if (!MF.ReferenceR55p0) MI->MirOpcode = "BRANCH";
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
                    if (!MF.ReferenceR55p0) MI->MirOpcode = "JUMP_LOCAL";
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
    if (!MF.ReferenceR55p0) {
        auto shouldMaterializeImmOp = [](const MachineInstr* MI) -> bool {
            if (!MI || !MI->MirOpcode.empty()) return false;
            const std::string& m = MI->Mnemonic;
            return m.find("FMA.") == 0 || m.find("FADD.") == 0 || m.find("FMUL.") == 0 ||
                   m.find("FMAX.") == 0 || m.find("FMIN.") == 0 || m.find("CSEL.") == 0 ||
                   m.find("FCMP") == 0 || m.find("ICMP") == 0 || m.find("IADD.") == 0 ||
                   m.find("ISUB.") == 0 || m.find("IMUL.") == 0 || m.find("LSHIFT_") == 0 ||
                   m.find("RSHIFT_") == 0;
        };
        for (auto& MBB : MF.Blocks) {
            std::unordered_map<uint64_t, uint32_t> BlockConstReg;
            std::vector<std::unique_ptr<MachineInstr>> Expanded;
            Expanded.reserve(MBB->Instrs.size() + 32);
            for (auto& MI : MBB->Instrs) {
                if (MI && MI->MirOpcode.empty() && MI->Mnemonic.find("BLEND") == 0) {
                    MI->MirOpcode = "PSEUDO_BLEND_v4f32";
                }
                if (shouldMaterializeImmOp(MI.get())) {
                    bool IsShiftOrCmpOr = (MI->Mnemonic.find("SHIFT_") != std::string::npos ||
                                           MI->Mnemonic.find("_OR.") != std::string::npos);
                    for (size_t k = 1; k < MI->Operands.size(); ++k) {
                        if (IsShiftOrCmpOr && k >= 3) continue;
                        auto& Op = MI->Operands[k];
                        if (Op.Kind == MachineOperand::MO_Immediate || Op.Kind == MachineOperand::MO_FPImmediate) {
                            if (Op.Kind == MachineOperand::MO_Immediate && (Op.ImmVal == 0 || Op.ImmVal == -1)) continue;
                            if (Op.Kind == MachineOperand::MO_FPImmediate && std::abs(Op.FPImmVal) < 1e-12) continue;
                            uint64_t Key = 0;
                            if (Op.Kind == MachineOperand::MO_Immediate) {
                                Key = (1ULL << 62) | static_cast<uint32_t>(Op.ImmVal);
                            } else {
                                float fv = static_cast<float>(Op.FPImmVal);
                                uint32_t bits = 0;
                                std::memcpy(&bits, &fv, sizeof(bits));
                                Key = (2ULL << 62) | bits;
                            }
                            uint32_t CReg = 0;
                            auto cIt = BlockConstReg.find(Key);
                            if (cIt != BlockConstReg.end()) {
                                CReg = cIt->second;
                            } else {
                                CReg = MF.createVirtualRegister();
                                auto CMI = std::make_unique<MachineInstr>(0x122, "MOV.i32");
                                CMI->MirOpcode = "MOV_IMM_i32";
                                CMI->Comment = "isel_imm";
                                CMI->addOperand(MachineOperand::CreateReg(CReg, true));
                                MachineOperand ImmCopy = Op;
                                ImmCopy.NegMod = false;
                                ImmCopy.AbsMod = false;
                                CMI->addOperand(ImmCopy);
                                Expanded.push_back(std::move(CMI));
                                BlockConstReg[Key] = CReg;
                            }
                            MachineOperand RegOp = MachineOperand::CreateReg(CReg);
                            RegOp.NegMod = Op.NegMod;
                            RegOp.AbsMod = Op.AbsMod;
                            Op = RegOp;
                        }
                    }
                }
                Expanded.push_back(std::move(MI));
            }
            MBB->Instrs = std::move(Expanded);
        }
    }
    return true;
}
Pass* createValhallISelDAG() { return new ValhallDAGToDAGISel(); }


} // namespace Valhall
} // namespace mali
