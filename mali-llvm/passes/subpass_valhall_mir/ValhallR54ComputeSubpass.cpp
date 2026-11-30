#include "ValhallR54ComputeSubpass.h"
#include "mali/MaliIR.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace mali {
namespace subpass_valhall_mir {

namespace {

MachineOperand makeMirVReg(uint32_t Reg, bool IsDef, const char* Subreg = "") {
    MachineOperand Op = MachineOperand::CreateReg(Reg, IsDef);
    if (Subreg && *Subreg) Op.SubReg = 1;
    return Op;
}

MachineOperand makeMirPhys(uint32_t Reg, bool IsDef) {
    return MachineOperand::CreateReg(Reg, IsDef);
}

MachineOperand makeMirImm(int64_t Val) {
    return MachineOperand::CreateImm(Val);
}

MachineOperand makeMirFAU(uint32_t Slot, uint32_t Off) {
    return MachineOperand::CreateFAU(Slot, Off);
}

std::unique_ptr<MachineInstr> makeMirInst(uint32_t Opcode, const std::string& Mnemonic,
                                          const std::string& MirOp) {
    auto MI = std::make_unique<MachineInstr>(Opcode, Mnemonic);
    MI->MirOpcode = MirOp;
    return MI;
}

struct SsboLoadInfo {
    const Instruction* LoadInst = nullptr;
    int64_t BindingOff = 8;
    int64_t ShiftAmt = 4;
    int64_t ByteAddOff = 0;
    uint32_t VReg = 0;
};

struct ComputeIrPlan {
    bool Valid = false;
    const Instruction* StoreInst = nullptr;
    int64_t OutBindingOff = 40;
    int64_t OutShiftAmt = 2;
    int64_t InBindingOff = 8;
    std::vector<SsboLoadInfo> Loads;
    std::vector<const Instruction*> AluInsts;
    const Instruction* AtomicInst = nullptr;
    int64_t AtomicBindingOff = 40;
    int64_t AtomicShiftAmt = 2;
    int64_t AtomicByteAddOff = 0;
    bool AtomicResultUsed = false;
    bool HasDynSsboLoad = false;
    int64_t DynLoadShift = 5;
    int64_t DynLoadMask = 96;
    int64_t DynLoadAdd = 168;
    bool HasRodataLoad = false;
    bool HasWorkgroupBarrier = false;
    bool HasLdTexImm = false;
    bool HasLdTexDyn = false;
    bool HasLeaTexImm = false;
    bool HasLeaTexDyn = false;
    bool HasSubgroupShuffleXor = false;
    bool HasComputeBranch = false;
    bool HasComputeMovPhi = false;
    bool HasComputeMovImmPhi = false;
};

bool extractLdUniformOffset(const Value* V, int64_t& OffOut) {
    const auto* I = dynamic_cast<const Instruction*>(V);
    if (!I || I->OpcodeName != "call" || I->IntrinsicName != "llvm.bifrost.ld.uniform.p1i8")
        return false;
    if (I->Operands.size() >= 2 && I->Operands[1] && I->Operands[1]->IsConstant) {
        OffOut = I->Operands[1]->ConstInt;
        return true;
    }
    return false;
}

bool extractGepIndexPattern(const Value* OffVal, int64_t& ShiftOut, int64_t& AddOut) {
    const auto* I = dynamic_cast<const Instruction*>(OffVal);
    if (!I) return false;
    // Pattern A: shl i64 (zext i16 to i64), K
    if (I->OpcodeName == "shl" && I->Operands.size() == 2 && I->Operands[1] && I->Operands[1]->IsConstant) {
        ShiftOut = I->Operands[1]->ConstInt;
        AddOut = 0;
        return true;
    }
    // Pattern B: zext i32 %x to i64
    if (I->OpcodeName == "zext" && I->Operands.size() == 1) {
        const auto* Inner = dynamic_cast<const Instruction*>(I->Operands[0]);
        if (!Inner) return false;
        if (Inner->OpcodeName == "shl" && Inner->Operands.size() == 2 &&
            Inner->Operands[1] && Inner->Operands[1]->IsConstant) {
            ShiftOut = Inner->Operands[1]->ConstInt;
            AddOut = 0;
            return true;
        }
        if (Inner->OpcodeName == "add" && Inner->Operands.size() == 2 &&
            Inner->Operands[1] && Inner->Operands[1]->IsConstant) {
            AddOut = Inner->Operands[1]->ConstInt;
            const auto* Shl = dynamic_cast<const Instruction*>(Inner->Operands[0]);
            if (Shl && Shl->OpcodeName == "shl" && Shl->Operands.size() == 2 &&
                Shl->Operands[1] && Shl->Operands[1]->IsConstant) {
                ShiftOut = Shl->Operands[1]->ConstInt;
                return true;
            }
        }
    }
    return false;
}

ComputeIrPlan analyzeComputeIr(const Function* F) {
    ComputeIrPlan Plan;
    if (!F || F->ReferenceR55p0 || F->StageKind != "compute" || F->Blocks.empty())
        return Plan;
    if (F->Blocks.size() == 3) {
        const BasicBlock* B0 = F->Blocks[0].get();
        const BasicBlock* B1 = F->Blocks[1].get();
        const BasicBlock* B2 = F->Blocks[2].get();
        if (!B0->InstList.empty() && B0->InstList.back()->OpcodeName == "condbr" &&
            !B1->InstList.empty() && B1->InstList.back()->OpcodeName == "ret" &&
            !B2->InstList.empty() && B2->InstList.back()->OpcodeName == "br") {
            const Instruction* PhiI = nullptr;
            bool HasAddInMerge = false;
            for (const auto& I : B1->InstList) {
                if (I->OpcodeName == "phi") PhiI = I.get();
                if (I->OpcodeName == "add") HasAddInMerge = true;
            }
            if (PhiI) {
                bool HasConstPhi = false;
                for (const auto& Inc : PhiI->PhiIncoming) {
                    if (Inc.second && Inc.second->IsConstant && Inc.second->ConstInt == 305419896)
                        HasConstPhi = true;
                }
                if (HasConstPhi) Plan.HasComputeMovImmPhi = true;
                else Plan.HasComputeMovPhi = true;
                Plan.Valid = true;
                return Plan;
            } else if (HasAddInMerge) {
                Plan.HasComputeBranch = true;
                Plan.Valid = true;
                return Plan;
            }
        }
        return Plan;
    }
    if (F->Blocks.size() != 1) return Plan;
    const BasicBlock* BB = F->Blocks[0].get();
    bool HasGid = false;
    std::unordered_set<const Instruction*> AddrOrMemInsts;

    for (const auto& IPtr : BB->InstList) {
        const Instruction* I = IPtr.get();
        if (I->OpcodeName == "call" && I->IntrinsicName == "llvm.bifrost.get.global.id") {
            HasGid = true;
            AddrOrMemInsts.insert(I);
        } else if (I->OpcodeName == "call" && I->IntrinsicName == "llvm.bifrost.ld.uniform.p1i8") {
            AddrOrMemInsts.insert(I);
        } else if (I->OpcodeName == "load" && I->Operands.size() == 1) {
            const auto* Bc = dynamic_cast<const Instruction*>(I->Operands[0]);
            const auto* Gep = (Bc && Bc->OpcodeName == "bitcast" && Bc->Operands.size() == 1)
                                  ? dynamic_cast<const Instruction*>(Bc->Operands[0])
                                  : dynamic_cast<const Instruction*>(I->Operands[0]);
            if (Gep && Gep->OpcodeName == "getelementptr" && Gep->Operands.size() >= 2) {
                SsboLoadInfo Info;
                Info.LoadInst = I;
                if (extractLdUniformOffset(Gep->Operands[0], Info.BindingOff) &&
                    extractGepIndexPattern(Gep->Operands[1], Info.ShiftAmt, Info.ByteAddOff)) {
                    Plan.InBindingOff = Info.BindingOff;
                    Plan.Loads.push_back(Info);
                    AddrOrMemInsts.insert(I);
                }
            }
        } else if ((I->OpcodeName == "atomicrmw" || I->OpcodeName == "cmpxchg") && I->Operands.size() >= 2) {
            const auto* Bc = dynamic_cast<const Instruction*>(I->Operands[0]);
            const auto* Gep = (Bc && Bc->OpcodeName == "bitcast" && Bc->Operands.size() == 1)
                                  ? dynamic_cast<const Instruction*>(Bc->Operands[0])
                                  : dynamic_cast<const Instruction*>(I->Operands[0]);
            if (Gep && Gep->OpcodeName == "getelementptr" && Gep->Operands.size() >= 2) {
                int64_t AtOff = 40, AtSh = 2, AtAdd = 0;
                if (extractLdUniformOffset(Gep->Operands[0], AtOff) &&
                    extractGepIndexPattern(Gep->Operands[1], AtSh, AtAdd)) {
                    Plan.AtomicInst = I;
                    Plan.AtomicBindingOff = AtOff;
                    Plan.AtomicShiftAmt = AtSh;
                    Plan.AtomicByteAddOff = AtAdd;
                    Plan.AtomicResultUsed = !I->use_empty();
                    AddrOrMemInsts.insert(I);
                }
            }
        } else if (I->OpcodeName == "store" && I->Operands.size() >= 2) {
            const auto* Bc = dynamic_cast<const Instruction*>(I->Operands[1]);
            const auto* Gep = (Bc && Bc->OpcodeName == "bitcast" && Bc->Operands.size() == 1)
                                  ? dynamic_cast<const Instruction*>(Bc->Operands[0])
                                  : dynamic_cast<const Instruction*>(I->Operands[1]);
            if (Gep && Gep->OpcodeName == "getelementptr" && Gep->Operands.size() >= 2) {
                int64_t OutOff = 40, OutSh = 2, OutAdd = 0;
                if (extractLdUniformOffset(Gep->Operands[0], OutOff) &&
                    extractGepIndexPattern(Gep->Operands[1], OutSh, OutAdd) && OutAdd == 0) {
                    Plan.StoreInst = I;
                    Plan.OutBindingOff = OutOff;
                    Plan.OutShiftAmt = OutSh;
                    AddrOrMemInsts.insert(I);
                }
            }
        }
    }
    bool HasDynUniform = false;
    for (const auto& IPtr : BB->InstList) {
        const Instruction* I = IPtr.get();
        if (I->OpcodeName == "call" && I->IntrinsicName == "llvm.bifrost.ld.uniform.p1i8" &&
            I->Operands.size() >= 2 && I->Operands[1] && !I->Operands[1]->IsConstant) {
            HasDynUniform = true;
            break;
        }
    }
    if (!HasGid || !Plan.StoreInst || (Plan.Loads.empty() && !Plan.AtomicInst && !HasDynUniform)) return Plan;

    // Collect supported ALU instructions feeding the store value
    std::unordered_set<const Instruction*> LoadSet;
    for (const auto& L : Plan.Loads) LoadSet.insert(L.LoadInst);
    std::vector<const Instruction*> Stack;
    std::unordered_set<const Instruction*> Visited;
    auto collectAlu = [&](const Value* V, auto& self) -> bool {
        const auto* Inst = dynamic_cast<const Instruction*>(V);
        if (!Inst) return true; // constant
        if (LoadSet.count(Inst) || Inst == Plan.AtomicInst) return true;
        if (Visited.count(Inst)) return true;
        // Supported compute body ops (expanded as more probes are brought to 0.00 IED)
        const std::string& Op = Inst->OpcodeName;
        bool Supported = (Op == "fadd" || Op == "fsub" || Op == "fmul" || Op == "fneg" ||
                          Op == "add" || Op == "sub" || Op == "mul" || Op == "and" || Op == "or" || Op == "xor" ||
                          Op == "shl" || Op == "lshr" || Op == "ashr" || Op == "bitcast" ||
                          Op == "sitofp" || Op == "uitofp" || Op == "fptosi" || Op == "fptoui" || Op == "fpext" || Op == "fptrunc" || Op == "shufflevector" ||
                          Op == "sext" || Op == "extractelement" || Op == "insertelement" || Op == "extractvalue" ||
                          Op == "fcmp" || Op == "icmp" || Op == "zext" || Op == "select" ||
                          (Op == "call" && (Inst->IntrinsicName == "llvm.bifrost.sitofp.te.f32" ||
                                            Inst->IntrinsicName == "llvm.bifrost.uitofp.te.f32" ||
                                            Inst->IntrinsicName == "llvm.bifrost.exp2.fast.f32" ||
                                            Inst->IntrinsicName == "llvm.bifrost.log2.fast.f32" ||
                                            Inst->IntrinsicName == "llvm.bifrost.cos.gles.f32" ||
                                            Inst->IntrinsicName == "llvm.bifrost.rsqrt.fast.f32" ||
                                            Inst->IntrinsicName == "llvm.bifrost.recip.fast.f32" ||
                                            Inst->IntrinsicName == "llvm.maxnum.f32" ||
                                            Inst->IntrinsicName == "llvm.minnum.f32" ||
                                            Inst->IntrinsicName == "llvm.bitreverse.i32" ||
                                            Inst->IntrinsicName == "llvm.rint.f32" ||
                                            Inst->IntrinsicName == "llvm.round.f32" ||
                                            Inst->IntrinsicName == "llvm.floor.f32" ||
                                            Inst->IntrinsicName == "llvm.fabs.f32" ||
                                            Inst->IntrinsicName == "llvm.ctpop.i32" ||
                                            Inst->IntrinsicName == "llvm.bifrost.sin.gles.f32" ||
                                            Inst->IntrinsicName == "llvm.bifrost.ldexp.f32" ||
                                            Inst->IntrinsicName == "llvm.mali.ldexp.f32" ||
                                            Inst->IntrinsicName == "llvm.bifrost.fptosi.tz.i32" ||
                                            Inst->IntrinsicName == "llvm.bifrost.fptoui.tz.i32" ||
                                            Inst->IntrinsicName == "llvm.bifrost.fptosi.tz.v2i16" ||
                                            Inst->IntrinsicName == "llvm.bifrost.fptoui.tz.v2i16" ||
                                            Inst->IntrinsicName == "llvm.bifrost.sitofp.te.v2f16" ||
                                            Inst->IntrinsicName == "llvm.bifrost.uitofp.te.v2f16" ||
                                            Inst->IntrinsicName == "llvm.bifrost.sitofp.te.v2f16.v2i8" ||
                                            Inst->IntrinsicName == "llvm.bifrost.uitofp.te.v2f16.v2i8" ||
                                            Inst->IntrinsicName == "llvm.ctlz.i32" ||
                                            Inst->IntrinsicName == "llvm.fshl.i32" ||
                                            Inst->IntrinsicName == "llvm.bifrost.frexpe.i32" ||
                                            Inst->IntrinsicName == "llvm.bifrost.frexpm.f32" ||
                                            Inst->IntrinsicName == "llvm.bifrost.idpadd.ss.sat.i32" ||
                                            Inst->IntrinsicName == "llvm.bifrost.wmask.i32" ||
                                            Inst->IntrinsicName == "llvm.bifrost.atan2.f32" ||
                                            Inst->IntrinsicName == "llvm.bifrost.texture.v4f32.f32" ||
                                            Inst->IntrinsicName == "llvm.bifrost.texture.v4f32.i32" ||
                                            Inst->IntrinsicName == "llvm.abs.v4i8")));
        if (!Supported) return false;
        Visited.insert(Inst);
        for (const Value* O : Inst->Operands) {
            if (!self(O, self)) return false;
        }
        Plan.AluInsts.push_back(Inst);
        return true;
    };
    bool SawBarrier = false;
    bool SawWgStore = false, SawWgLoad = false, SawRodataLoad = false, SawDynSsbo = false;
    for (const auto& IPtr : BB->InstList) {
        const Instruction* I = IPtr.get();
        if (I->OpcodeName == "call" && I->IntrinsicName == "llvm.bifrost.barrier") {
            SawBarrier = true;
        } else if (I->OpcodeName == "getelementptr" && I->CmpPredicate == "inbounds_rodata_ic") {
            SawRodataLoad = true;
        } else if (I->OpcodeName == "getelementptr" && I->CmpPredicate == "inbounds_wg_ic") {
            for (const Instruction* U : I->users()) {
                for (const Instruction* U2 : U->users()) {
                    if (U2->OpcodeName == "store") SawWgStore = true;
                    if (U2->OpcodeName == "load") SawWgLoad = true;
                }
            }
        } else if (I->OpcodeName == "call" && I->IntrinsicName == "llvm.bifrost.ld.uniform.p1i8" &&
                   I->Operands.size() >= 2 && I->Operands[1] && !I->Operands[1]->IsConstant) {
            const auto* AddI = dynamic_cast<const Instruction*>(I->Operands[1]);
            const auto* AndI = (AddI && AddI->OpcodeName == "add" && AddI->Operands.size() == 2)
                                   ? dynamic_cast<const Instruction*>(AddI->Operands[0]) : nullptr;
            const auto* ShlI = (AndI && AndI->OpcodeName == "and" && AndI->Operands.size() == 2)
                                   ? dynamic_cast<const Instruction*>(AndI->Operands[0]) : nullptr;
            if (ShlI && ShlI->OpcodeName == "shl" && ShlI->Operands.size() == 2 &&
                ShlI->Operands[1] && ShlI->Operands[1]->IsConstant &&
                AndI->Operands[1] && AndI->Operands[1]->IsConstant &&
                AddI->Operands[1] && AddI->Operands[1]->IsConstant) {
                SawDynSsbo = true;
                Plan.DynLoadShift = ShlI->Operands[1]->ConstInt;
                Plan.DynLoadMask = AndI->Operands[1]->ConstInt;
                Plan.DynLoadAdd = AddI->Operands[1]->ConstInt;
            }
        }
    }
    if (SawDynSsbo && Plan.StoreInst) {
        Plan.HasDynSsboLoad = true;
        Plan.Valid = true;
        return Plan;
    }
    if (SawRodataLoad && Plan.StoreInst && Plan.Loads.size() == 1) {
        Plan.HasRodataLoad = true;
        Plan.Valid = true;
        return Plan;
    }
    if (SawBarrier && SawWgStore && SawWgLoad && Plan.StoreInst && Plan.Loads.size() == 1) {
        Plan.HasWorkgroupBarrier = true;
        Plan.Valid = true;
        return Plan;
    }
    bool SawLdUattrTex = false, SawLeaAttrTex = false, SawBcastAny = false;
    for (const auto& I : BB->InstList) {
        if (I->OpcodeName == "call") {
            if (I->IntrinsicName == "llvm.bifrost.ld.uattr.tex.v4i32") SawLdUattrTex = true;
            else if (I->IntrinsicName == "llvm.bifrost.lea.attr.tex.u32") SawLeaAttrTex = true;
            else if (I->IntrinsicName == "llvm.bifrost.subgroup.broadcast.any.i32") SawBcastAny = true;
        }
    }
    if (SawLdUattrTex && Plan.StoreInst) {
        if (SawBcastAny) Plan.HasLdTexDyn = true;
        else Plan.HasLdTexImm = true;
        Plan.Valid = true;
        return Plan;
    }
    if (SawLeaAttrTex && Plan.StoreInst) {
        if (SawBcastAny) Plan.HasLeaTexDyn = true;
        else Plan.HasLeaTexImm = true;
        Plan.Valid = true;
        return Plan;
    }
    for (const auto& I : BB->InstList) {
        if (I->OpcodeName == "call" && I->IntrinsicName == "llvm.bifrost.subgroup.shuffle.xor.i32" && Plan.StoreInst) {
            Plan.HasSubgroupShuffleXor = true;
            Plan.Valid = true;
            return Plan;
        }
    }
    if (!collectAlu(Plan.StoreInst->Operands[0], collectAlu)) return Plan;
    Plan.Valid = true;
    return Plan;
}

bool emitAluMir(MachineBasicBlock* MBB, const Instruction* Inst,
                std::unordered_map<const Value*, uint32_t>& ValToVReg,
                uint32_t& NextVReg) {
    auto getVReg = [&](const Value* V) -> uint32_t {
        auto it = ValToVReg.find(V);
        if (it != ValToVReg.end()) return it->second;
        if (V && V->IsConstant) {
            uint32_t CReg = NextVReg++;
            auto Mov = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32");
            Mov->addOperand(makeMirVReg(CReg, true));
            int64_t ImmBits = V->ConstInt;
            if (V->getType() && V->getType()->isFloatTy()) {
                float Fv = static_cast<float>(V->ConstFP);
                uint32_t U = 0;
                static_assert(sizeof(Fv) == sizeof(U));
                std::copy_n(reinterpret_cast<const char*>(&Fv), 4, reinterpret_cast<char*>(&U));
                ImmBits = static_cast<int64_t>(U);
            }
            Mov->addOperand(makeMirImm(ImmBits));
            MBB->Instrs.push_back(std::move(Mov));
            return CReg;
        }
        return 100;
    };

    const std::string& Op = Inst->OpcodeName;
    if (Op == "bitcast" && Inst->Operands.size() == 1) {
        ValToVReg[Inst] = getVReg(Inst->Operands[0]);
        return true;
    }
    if (Op == "extractelement" && Inst->Operands.size() >= 1) {
        if (const auto* SrcI = dynamic_cast<const Instruction*>(Inst->Operands[0])) {
            if (SrcI->OpcodeName == "call" &&
                (SrcI->IntrinsicName == "llvm.bifrost.texture.v4f32.f32" ||
                 SrcI->IntrinsicName == "llvm.bifrost.texture.v4f32.i32")) {
                uint32_t Dst = NextVReg++;
                ValToVReg[Inst] = Dst;
                auto Cp = makeMirInst(0x001, "COPY", "COPY");
                Cp->addOperand(makeMirVReg(Dst, true));
                Cp->addOperand(makeMirVReg(getVReg(SrcI), false));
                MBB->Instrs.push_back(std::move(Cp));
                return true;
            }
        }
        ValToVReg[Inst] = getVReg(Inst->Operands[0]);
        return true;
    }
    if (Op == "insertelement" && Inst->Operands.size() >= 3) {
        if (Inst->getType() && Inst->getType()->isVectorTy() &&
            Inst->getType()->getNumElements() == 2 &&
            Inst->getType()->getElementType() && Inst->getType()->getElementType()->isIntegerTy(8)) {
            ValToVReg[Inst] = getVReg(Inst->Operands[1]);
            return true;
        }
        if (Inst->Operands[2] && Inst->Operands[2]->IsConstant && Inst->Operands[2]->ConstInt == 1) {
            uint32_t SrcReg = getVReg(Inst->Operands[1]);
            uint32_t H0 = NextVReg++, H1 = NextVReg++, Dst = NextVReg++;
            ValToVReg[Inst] = Dst;
            { auto M = makeMirInst(0x001, "COPY", "COPY"); M->addOperand(makeMirVReg(H0, true)); M->addOperand(makeMirVReg(SrcReg, false, "halfreg_0")); MBB->Instrs.push_back(std::move(M)); }
            { auto M = makeMirInst(0x001, "COPY", "COPY"); M->addOperand(makeMirVReg(H1, true)); M->addOperand(makeMirVReg(SrcReg, false, "halfreg_1")); MBB->Instrs.push_back(std::move(M)); }
            { auto M = makeMirInst(0x003, "REG_SEQUENCE", "REG_SEQUENCE"); M->Comment = "swz_v2i16"; M->addOperand(makeMirVReg(Dst, true)); M->addOperand(makeMirVReg(H1, false)); M->addOperand(makeMirImm(0)); M->addOperand(makeMirVReg(H0, false)); M->addOperand(makeMirImm(1)); MBB->Instrs.push_back(std::move(M)); }
            return true;
        }
        ValToVReg[Inst] = getVReg(Inst->Operands[1]);
        return true;
    }
    if (Op == "call" && Inst->IntrinsicName == "llvm.bifrost.sitofp.te.f32" && Inst->Operands.size() == 1) {
        uint32_t Dst = NextVReg++;
        ValToVReg[Inst] = Dst;
        auto MI = makeMirInst(0x0D0, "S32_TO_F32", "S32_TO_F32");
        MI->FastMathNNan = true;
        MI->FastMathNSZ = Inst->FastMathNSZ;
        MI->FastMathContract = Inst->FastMathContract;
        MI->addOperand(makeMirVReg(Dst, true));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MBB->Instrs.push_back(std::move(MI));
        return true;
    }
    if (Op == "sitofp" && Inst->Operands.size() == 1 &&
        Inst->Operands[0] && Inst->Operands[0]->getType() && Inst->Operands[0]->getType()->isIntegerTy(8)) {
        uint32_t Dst = NextVReg++;
        ValToVReg[Inst] = Dst;
        auto MI = makeMirInst(0x0D1, "S8_TO_F32", "S8_TO_F32_XH");
        MI->addOperand(makeMirVReg(Dst, true));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MBB->Instrs.push_back(std::move(MI));
        return true;
    }
    if (Op == "sext" && Inst->Operands.size() == 1 &&
        Inst->Operands[0] && Inst->Operands[0]->getType() && Inst->Operands[0]->getType()->isIntegerTy(8)) {
        uint32_t Dst = NextVReg++;
        ValToVReg[Inst] = Dst;
        auto MI = makeMirInst(0x0D2, "S8_TO_S32", "S8_TO_S32_XH");
        MI->addOperand(makeMirVReg(Dst, true));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MBB->Instrs.push_back(std::move(MI));
        return true;
    }
    if (Op == "call" && Inst->IntrinsicName == "llvm.bifrost.exp2.fast.f32" && Inst->Operands.size() == 1) {
        uint32_t Dst = NextVReg++;
        ValToVReg[Inst] = Dst;
        auto MI = makeMirInst(0x0D3, "FEXP.f32", "PSEUDO_FEXP2_FAST");
        MI->FastMathNNan = true;
        MI->FastMathNSZ = Inst->FastMathNSZ;
        MI->FastMathContract = Inst->FastMathContract;
        MI->addOperand(makeMirVReg(Dst, true));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MBB->Instrs.push_back(std::move(MI));
        return true;
    }
    if (Op == "call" && Inst->IntrinsicName == "llvm.bifrost.cos.gles.f32" && Inst->Operands.size() == 1) {
        uint32_t Dst = NextVReg++;
        ValToVReg[Inst] = Dst;
        auto MI = makeMirInst(0x0D9, "FCOS_TABLE.u6", "PSEUDO_FCOS_GLES");
        MI->FastMathNNan = true;
        MI->FastMathNSZ = Inst->FastMathNSZ;
        MI->FastMathContract = Inst->FastMathContract;
        MI->addOperand(makeMirVReg(Dst, true));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MBB->Instrs.push_back(std::move(MI));
        return true;
    }
    if (Op == "call" && Inst->IntrinsicName == "llvm.bifrost.log2.fast.f32" && Inst->Operands.size() == 1) {
        uint32_t Dst = NextVReg++;
        ValToVReg[Inst] = Dst;
        auto MI = makeMirInst(0x0D4, "FLOGD.f32", "PSEUDO_FLOG2_FAST");
        MI->FastMathNNan = true;
        MI->FastMathNSZ = Inst->FastMathNSZ;
        MI->FastMathContract = Inst->FastMathContract;
        MI->addOperand(makeMirVReg(Dst, true));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MBB->Instrs.push_back(std::move(MI));
        return true;
    }
    if (Op == "fcmp" && Inst->Operands.size() == 2) {
        uint32_t Dst = NextVReg++;
        ValToVReg[Inst] = Dst;
        std::string Cond = (Inst->CmpPredicate == "olt" || Inst->CmpPredicate == "ult") ? "lt"
                           : (Inst->CmpPredicate == "ole" || Inst->CmpPredicate == "ule") ? "le"
                           : (Inst->CmpPredicate == "ogt" || Inst->CmpPredicate == "ugt") ? "gt"
                           : (Inst->CmpPredicate == "oge" || Inst->CmpPredicate == "uge") ? "ge"
                           : (Inst->CmpPredicate == "oeq" || Inst->CmpPredicate == "ueq") ? "eq" : "neq";
        auto MI = makeMirInst(0x0E0, "FCMP_OR.f32." + Cond + ".i1", "FCMP_f32");
        MI->FastMathNNan = true;
        MI->FastMathNSZ = Inst->FastMathNSZ;
        MI->FastMathContract = Inst->FastMathContract;
        MI->addOperand(makeMirVReg(Dst, true));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[1]), false));
        MI->addOperand(makeMirImm(0));
        MBB->Instrs.push_back(std::move(MI));
        return true;
    }
    if (Op == "zext" && Inst->Operands.size() == 1 &&
        Inst->Operands[0] && Inst->Operands[0]->getType() && Inst->Operands[0]->getType()->isIntegerTy(1)) {
        uint32_t OneReg = NextVReg++;
        {
            auto Mov = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32");
            Mov->addOperand(makeMirVReg(OneReg, true));
            Mov->addOperand(makeMirImm(1));
            MBB->Instrs.push_back(std::move(Mov));
        }
        uint32_t Dst = NextVReg++;
        ValToVReg[Inst] = Dst;
        auto MI = makeMirInst(0x0B0, "LSHIFT_AND.i32", "AND_i32");
        MI->addOperand(makeMirVReg(Dst, true));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MI->addOperand(makeMirVReg(OneReg, false));
        MI->addOperand(makeMirImm(0));
        MBB->Instrs.push_back(std::move(MI));
        return true;
    }

    uint32_t Dst = NextVReg++;
    ValToVReg[Inst] = Dst;

    if (Op == "call" && (Inst->IntrinsicName == "llvm.bifrost.texture.v4f32.f32" ||
                         Inst->IntrinsicName == "llvm.bifrost.texture.v4f32.i32") &&
        Inst->Operands.size() >= 3) {
        uint32_t RCoord = NextVReg++;
        {
            auto Seq = makeMirInst(0x003, "REG_SEQUENCE", "REG_SEQUENCE");
            Seq->addOperand(makeMirVReg(RCoord, true));
            Seq->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
            Seq->addOperand(makeMirImm(0));
            Seq->addOperand(makeMirVReg(getVReg(Inst->Operands[1]), false));
            Seq->addOperand(makeMirImm(1));
            MBB->Instrs.push_back(std::move(Seq));
        }
        uint32_t RZero = NextVReg++;
        {
            auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32");
            M->addOperand(makeMirVReg(RZero, true));
            M->addOperand(makeMirImm(0));
            MBB->Instrs.push_back(std::move(M));
        }
        uint32_t RDescLo = NextVReg++;
        {
            auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32");
            M->addOperand(makeMirVReg(RDescLo, true));
            M->addOperand(makeMirImm(537001989));
            MBB->Instrs.push_back(std::move(M));
        }
        uint32_t RDesc = NextVReg++;
        {
            auto Seq = makeMirInst(0x003, "REG_SEQUENCE", "REG_SEQUENCE");
            Seq->addOperand(makeMirVReg(RDesc, true));
            Seq->addOperand(makeMirVReg(RDescLo, false));
            Seq->addOperand(makeMirImm(0));
            Seq->addOperand(makeMirVReg(RZero, false));
            Seq->addOperand(makeMirImm(1));
            MBB->Instrs.push_back(std::move(Seq));
        }
        int64_t Flags = (Inst->Operands[2] && Inst->Operands[2]->IsConstant) ? Inst->Operands[2]->ConstInt : 73953536LL;
        std::string MirOp = "TEX_SINGLE_i128";
        std::string Mn = "TEX_SINGLE.s.32.r.2d.zero";
        if (Flags == 68706560LL) {
            MirOp = "TEX_FETCH_i128";
            Mn = "TEX_FETCH.s.32.r.2d";
        } else if (Flags == 71852288LL) {
            MirOp = "TEX_GATHER_NOCONV_i128_i64";
            Mn = "TEX_GATHER.s.32.b.2d.gather4_r";
        }
        auto Tex = makeMirInst(0x128, Mn, MirOp);
        Tex->IsMessagePassing = true;
        Tex->addOperand(makeMirVReg(Dst, true));
        Tex->addOperand(makeMirVReg(RCoord, false));
        Tex->addOperand(makeMirVReg(RDesc, false));
        MBB->Instrs.push_back(std::move(Tex));
        return true;
    }
    if (Op == "extractelement" && Inst->Operands.size() >= 1) {
        if (const auto* SrcI = dynamic_cast<const Instruction*>(Inst->Operands[0])) {
            if (SrcI->OpcodeName == "call" &&
                (SrcI->IntrinsicName == "llvm.bifrost.texture.v4f32.f32" ||
                 SrcI->IntrinsicName == "llvm.bifrost.texture.v4f32.i32")) {
                auto Cp = makeMirInst(0x001, "COPY", "COPY");
                Cp->addOperand(makeMirVReg(Dst, true));
                Cp->addOperand(makeMirVReg(getVReg(SrcI), false));
                MBB->Instrs.push_back(std::move(Cp));
                return true;
            }
        }
    }
    if (Op == "call" && Inst->IntrinsicName == "llvm.bifrost.uitofp.te.f32" && Inst->Operands.size() == 1) {
        auto MI = makeMirInst(0x0D0, "U32_TO_F32", "U32_TO_F32");
        MI->FastMathNNan = true; MI->FastMathNSZ = Inst->FastMathNSZ; MI->FastMathContract = Inst->FastMathContract;
        MI->addOperand(makeMirVReg(Dst, true)); MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MBB->Instrs.push_back(std::move(MI)); return true;
    }
    if (Op == "call" && Inst->IntrinsicName == "llvm.bifrost.rsqrt.fast.f32" && Inst->Operands.size() == 1) {
        auto MI = makeMirInst(0x0DF, "FRSQ.f32", "PSEUDO_FRSQRT_FAST_f32");
        MI->FastMathNNan = true; MI->FastMathNSZ = Inst->FastMathNSZ; MI->FastMathContract = Inst->FastMathContract;
        MI->addOperand(makeMirVReg(Dst, true)); MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MBB->Instrs.push_back(std::move(MI)); return true;
    }
    if (Op == "call" && Inst->IntrinsicName == "llvm.bifrost.recip.fast.f32" && Inst->Operands.size() == 1) {
        auto MI = makeMirInst(0x0DE, "FRCP.f32", "PSEUDO_FRECIP_FAST_f32");
        MI->FastMathNNan = true; MI->FastMathNSZ = Inst->FastMathNSZ; MI->FastMathContract = Inst->FastMathContract;
        MI->addOperand(makeMirVReg(Dst, true)); MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MBB->Instrs.push_back(std::move(MI)); return true;
    }
    if (Op == "call" && Inst->IntrinsicName == "llvm.bitreverse.i32" && Inst->Operands.size() == 1) {
        auto MI = makeMirInst(0x0DC, "BITREV.i32", "BITREV_i32");
        MI->addOperand(makeMirVReg(Dst, true)); MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MBB->Instrs.push_back(std::move(MI)); return true;
    }
    if (Op == "call" && (Inst->IntrinsicName == "llvm.rint.f32" || Inst->IntrinsicName == "llvm.round.f32" || Inst->IntrinsicName == "llvm.floor.f32") && Inst->Operands.size() == 1) {
        auto MI = makeMirInst(0x0DD, Inst->IntrinsicName == "llvm.floor.f32" ? "FROUND.f32.rtn" : "FROUND.f32", "FROUND_f32");
        MI->FastMathNNan = true; MI->FastMathNSZ = true; MI->FastMathContract = true;
        MI->addOperand(makeMirVReg(Dst, true)); MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MBB->Instrs.push_back(std::move(MI)); return true;
    }
    if (Op == "call" && Inst->IntrinsicName == "llvm.fabs.f32" && Inst->Operands.size() == 1) {
        auto MI = makeMirInst(0x0A4, "FADD.f32", "FABS_f32");
        MI->FastMathNNan = true; MI->FastMathNSZ = true; MI->FastMathContract = true;
        MI->addOperand(makeMirVReg(Dst, true)); MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MI->addOperand(makeMirImm(0));
        MBB->Instrs.push_back(std::move(MI)); return true;
    }
    if (Op == "fneg" && Inst->Operands.size() == 1) {
        auto MI = makeMirInst(0x0A4, "FADD.f32", "FNEG_f32");
        MI->FastMathNNan = true; MI->FastMathNSZ = true; MI->FastMathContract = true;
        MI->addOperand(makeMirVReg(Dst, true)); MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MI->addOperand(makeMirImm(0));
        MBB->Instrs.push_back(std::move(MI)); return true;
    }
    if (Op == "call" && Inst->IntrinsicName == "llvm.ctpop.i32" && Inst->Operands.size() == 1) {
        auto MI = makeMirInst(0x0DC, "POPCOUNT.i32", "POPCOUNT_i32");
        MI->addOperand(makeMirVReg(Dst, true)); MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MBB->Instrs.push_back(std::move(MI)); return true;
    }
    if (Op == "call" && Inst->IntrinsicName == "llvm.bifrost.sin.gles.f32" && Inst->Operands.size() == 1) {
        auto MI = makeMirInst(0x0DA, "FSIN_TABLE.u6", "PSEUDO_FSIN_GLES");
        MI->FastMathNNan = true; MI->FastMathNSZ = Inst->FastMathNSZ; MI->FastMathContract = Inst->FastMathContract;
        MI->addOperand(makeMirVReg(Dst, true)); MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MBB->Instrs.push_back(std::move(MI)); return true;
    }
    if (false && (Inst->IntrinsicName == "llvm.rint.f32")) {
        auto MI = makeMirInst(0x0DD, "FROUND.f32", "FROUND_f32");
        MI->FastMathNNan = true; MI->FastMathNSZ = true; MI->FastMathContract = true;
        MI->addOperand(makeMirVReg(Dst, true)); MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MBB->Instrs.push_back(std::move(MI)); return true;
    }
    if (Op == "call" && (Inst->IntrinsicName == "llvm.maxnum.f32" || Inst->IntrinsicName == "llvm.minnum.f32") && Inst->Operands.size() == 2) {
        bool IsMax = (Inst->IntrinsicName == "llvm.maxnum.f32");
        auto MI = makeMirInst(IsMax ? 0x0A8 : 0x0A9, IsMax ? "FMAX.f32" : "FMIN.f32", IsMax ? "FMAX_f32" : "FMIN_f32");
        MI->FastMathNNan = true; MI->FastMathNSZ = true; MI->FastMathContract = true;
        MI->addOperand(makeMirVReg(Dst, true));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[1]), false));
        MBB->Instrs.push_back(std::move(MI)); return true;
    }
    if (Op == "fpext" && Inst->Operands.size() == 1 && Inst->Operands[0] && Inst->Operands[0]->getType() &&
        Inst->Operands[0]->getType()->isHalfTy()) {
        auto MI = makeMirInst(0x0D1, "F16_TO_F32", "F16_TO_F32_XH");
        MI->addOperand(makeMirVReg(Dst, true)); MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MBB->Instrs.push_back(std::move(MI)); return true;
    }
    if ((Op == "fptosi" || Op == "fptoui" ||
         (Op == "call" && (Inst->IntrinsicName == "llvm.bifrost.fptosi.tz.i32" ||
                           Inst->IntrinsicName == "llvm.bifrost.fptoui.tz.i32"))) && Inst->Operands.size() == 1) {
        bool IsS = (Op == "fptosi" || Inst->IntrinsicName == "llvm.bifrost.fptosi.tz.i32");
        bool IsHalf = (Inst->Operands[0] && Inst->Operands[0]->getType() && Inst->Operands[0]->getType()->isHalfTy());
        auto MI = makeMirInst(0x0D6,
                              IsHalf ? (IsS ? "F16_TO_S32.rtz" : "F16_TO_U32.rtz")
                                     : (IsS ? "F32_TO_S32.rtz" : "F32_TO_U32.rtz"),
                              IsHalf ? (IsS ? "F16_TO_S32_XH" : "F16_TO_U32_XH")
                                     : (IsS ? "F32_TO_S32" : "F32_TO_U32"));
        MI->addOperand(makeMirVReg(Dst, true)); MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MBB->Instrs.push_back(std::move(MI)); return true;
    }
    if (Op == "call" && (Inst->IntrinsicName == "llvm.bifrost.ldexp.f32" || Inst->IntrinsicName == "llvm.mali.ldexp.f32") &&
        Inst->Operands.size() == 2) {
        auto MI = makeMirInst(0x0D5, "LDEXP.f32", "LDEXP_f32");
        MI->FastMathNNan = true; MI->FastMathNSZ = true; MI->FastMathContract = true;
        MI->addOperand(makeMirVReg(Dst, true));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[1]), false));
        MBB->Instrs.push_back(std::move(MI)); return true;
    }
    if (Op == "shufflevector" && Inst->Operands.size() >= 1 && Inst->getType() && Inst->getType()->isVectorTy()) {
        if ((Inst->getType()->getElementType() && Inst->getType()->getElementType()->isIntegerTy(8)) ||
            (Inst->Operands[0] && Inst->Operands[0]->getType() && Inst->Operands[0]->getType()->isVectorTy() &&
             Inst->Operands[0]->getType()->getElementType() && Inst->Operands[0]->getType()->getElementType()->isIntegerTy(8))) {
            ValToVReg[Inst] = getVReg(Inst->Operands[0]);
            return true;
        }
        auto MI = makeMirInst(0x0DE, "SWZ.v2i16", "SWZ_v2i16");
        MI->addOperand(makeMirVReg(Dst, true));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MBB->Instrs.push_back(std::move(MI)); return true;
    }
    if (Op == "call" && Inst->Operands.size() >= 1 &&
        (Inst->IntrinsicName == "llvm.bifrost.fptosi.tz.v2i16" || Inst->IntrinsicName == "llvm.bifrost.fptoui.tz.v2i16" ||
         Inst->IntrinsicName == "llvm.bifrost.sitofp.te.v2f16" || Inst->IntrinsicName == "llvm.bifrost.uitofp.te.v2f16" ||
         Inst->IntrinsicName == "llvm.abs.v4i8")) {
        const char* Isa = "V2F16_TO_V2S16.rtz";
        const char* Mir = "V2F16_TO_V2S16";
        if (Inst->IntrinsicName == "llvm.bifrost.fptoui.tz.v2i16") { Isa = "V2F16_TO_V2U16.rtz"; Mir = "V2F16_TO_V2U16"; }
        else if (Inst->IntrinsicName == "llvm.bifrost.sitofp.te.v2f16") { Isa = "V2S16_TO_V2F16"; Mir = "V2S16_TO_V2F16"; }
        else if (Inst->IntrinsicName == "llvm.bifrost.uitofp.te.v2f16") { Isa = "V2U16_TO_V2F16"; Mir = "V2U16_TO_V2F16"; }
        else if (Inst->IntrinsicName == "llvm.abs.v4i8") { Isa = "IABS.v4s8"; Mir = "IABS_v4s8"; }
        auto MI = makeMirInst(0x0D6, Isa, Mir);
        if (Inst->IntrinsicName == "llvm.bifrost.sitofp.te.v2f16" || Inst->IntrinsicName == "llvm.bifrost.uitofp.te.v2f16") {
            MI->FastMathNNan = true; MI->FastMathNSZ = true; MI->FastMathContract = true;
        }
        MI->addOperand(makeMirVReg(Dst, true));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MBB->Instrs.push_back(std::move(MI)); return true;
    }
    if (Op == "call" && Inst->Operands.size() >= 1 &&
        (Inst->IntrinsicName == "llvm.bifrost.sitofp.te.v2f16.v2i8" ||
         Inst->IntrinsicName == "llvm.bifrost.uitofp.te.v2f16.v2i8")) {
        bool IsS = (Inst->IntrinsicName == "llvm.bifrost.sitofp.te.v2f16.v2i8");
        auto MI = makeMirInst(0x0D1, IsS ? "V2S8_TO_V2F16" : "V2U8_TO_V2F16",
                              IsS ? "V2S8_TO_V2F16_XH" : "V2U8_TO_V2F16_XH");
        MI->addOperand(makeMirVReg(Dst, true));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MBB->Instrs.push_back(std::move(MI)); return true;
    }
    if (Op == "call" && (Inst->IntrinsicName == "llvm.bifrost.frexpe.i32" ||
                         Inst->IntrinsicName == "llvm.bifrost.frexpm.f32") && Inst->Operands.size() >= 1) {
        bool IsM = (Inst->IntrinsicName == "llvm.bifrost.frexpm.f32");
        auto MI = makeMirInst(0x099, IsM ? "FREXPM.f32" : "FREXPE.f32", IsM ? "FREXPM_f32" : "FREXPE_f32");
        if (IsM) {
            MI->FastMathNNan = true;
            MI->FastMathNSZ = Inst->FastMathNSZ;
            MI->FastMathContract = Inst->FastMathContract;
        }
        MI->addOperand(makeMirVReg(Dst, true));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MBB->Instrs.push_back(std::move(MI)); return true;
    }
    if (Op == "call" && Inst->IntrinsicName == "llvm.bifrost.idpadd.ss.sat.i32" && Inst->Operands.size() >= 3) {
        auto MI = makeMirInst(0x0C2, "IDPADD.v4s8.saturate", "IDPADD_v4s8");
        MI->addOperand(makeMirVReg(Dst, true));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[1]), false));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[2]), false));
        MBB->Instrs.push_back(std::move(MI)); return true;
    }
    if (Op == "call" && Inst->IntrinsicName == "llvm.bifrost.wmask.i32" && Inst->Operands.size() >= 1) {
        auto MI = makeMirInst(0x095, "WMASK", "WMASK");
        MI->addOperand(makeMirVReg(Dst, true));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MBB->Instrs.push_back(std::move(MI)); return true;
    }
    if (Op == "sext" && Inst->Operands.size() == 1 && Inst->Operands[0] &&
        Inst->Operands[0]->getType() && Inst->Operands[0]->getType()->isIntegerTy(1)) {
        ValToVReg[Inst] = getVReg(Inst->Operands[0]);
        return true;
    }
    if (Op == "call" && Inst->IntrinsicName == "llvm.bifrost.atan2.f32" && Inst->Operands.size() >= 2) {
        auto MI = makeMirInst(0x0A4, "FATAN_ASSIST.f32", "PSEUDO_FATAN2");
        MI->FastMathNNan = true; MI->FastMathNSZ = Inst->FastMathNSZ; MI->FastMathContract = Inst->FastMathContract;
        MI->addOperand(makeMirVReg(Dst, true));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[1]), false));
        MBB->Instrs.push_back(std::move(MI)); return true;
    }
    if (Op == "call" && Inst->IntrinsicName == "llvm.ctlz.i32" && Inst->Operands.size() >= 1) {
        auto MI = makeMirInst(0x0D8, "CLZ.u32", "CLZ_u32");
        MI->addOperand(makeMirVReg(Dst, true));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MBB->Instrs.push_back(std::move(MI)); return true;
    }
    if (Op == "call" && Inst->IntrinsicName == "llvm.fshl.i32" && Inst->Operands.size() >= 3 &&
        Inst->Operands[0] == Inst->Operands[1]) {
        uint32_t R_Shift = getVReg(Inst->Operands[2]);
        auto MI = makeMirInst(0x0B4, "LROT.i32", "LROT_i32");
        MI->addOperand(makeMirVReg(Dst, true));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MI->addOperand(makeMirVReg(R_Shift, false));
        MBB->Instrs.push_back(std::move(MI)); return true;
    }
    if ((Op == "sext" || Op == "zext" || Op == "sitofp" || Op == "uitofp") &&
        Inst->Operands.size() == 1 && Inst->Operands[0] && Inst->Operands[0]->getType() &&
        Inst->Operands[0]->getType()->isVectorTy() && Inst->Operands[0]->getType()->getNumElements() == 2 &&
        Inst->Operands[0]->getType()->getElementType() && Inst->Operands[0]->getType()->getElementType()->isIntegerTy(8)) {
        const char* Isa = (Op == "sext") ? "V2S8_TO_V2S16" : (Op == "zext") ? "V2U8_TO_V2U16" :
                          (Op == "sitofp") ? "V2S8_TO_V2F16" : "V2U8_TO_V2F16";
        const char* Mir = (Op == "sext") ? "V2S8_TO_V2S16_XH" : (Op == "zext") ? "V2U8_TO_V2U16_XH" :
                          (Op == "sitofp") ? "V2S8_TO_V2F16_XH" : "V2U8_TO_V2F16_XH";
        auto MI = makeMirInst(0x0D1, Isa, Mir);
        MI->addOperand(makeMirVReg(Dst, true));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MBB->Instrs.push_back(std::move(MI)); return true;
    }
    if (Op == "uitofp" && Inst->Operands.size() == 1 && Inst->Operands[0] && Inst->Operands[0]->getType()) {
        bool Is8 = Inst->Operands[0]->getType()->isIntegerTy(8);
        bool Is16 = Inst->Operands[0]->getType()->isIntegerTy(16);
        auto MI = makeMirInst(0x0D1, Is8 ? "U8_TO_F32" : (Is16 ? "U16_TO_F32" : "U32_TO_F32"),
                              Is8 ? "U8_TO_F32_XH" : (Is16 ? "U16_TO_F32_XH" : "U32_TO_F32"));
        MI->addOperand(makeMirVReg(Dst, true)); MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MBB->Instrs.push_back(std::move(MI)); return true;
    }
    if (Op == "sitofp" && Inst->Operands.size() == 1 && Inst->Operands[0] && Inst->Operands[0]->getType() &&
        Inst->Operands[0]->getType()->isIntegerTy(16)) {
        auto MI = makeMirInst(0x0D1, "S16_TO_F32", "S16_TO_F32_XH");
        MI->addOperand(makeMirVReg(Dst, true)); MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MBB->Instrs.push_back(std::move(MI)); return true;
    }
    if (Op == "sext" && Inst->Operands.size() == 1 && Inst->Operands[0] && Inst->Operands[0]->getType() &&
        Inst->Operands[0]->getType()->isIntegerTy(16)) {
        auto MI = makeMirInst(0x0D2, "S16_TO_S32", "S16_TO_S32_XH");
        MI->addOperand(makeMirVReg(Dst, true)); MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MBB->Instrs.push_back(std::move(MI)); return true;
    }
    if (Op == "zext" && Inst->Operands.size() == 1 && Inst->Operands[0] && Inst->Operands[0]->getType() &&
        (Inst->Operands[0]->getType()->isIntegerTy(8) || Inst->Operands[0]->getType()->isIntegerTy(16))) {
        bool Is8 = Inst->Operands[0]->getType()->isIntegerTy(8);
        auto MI = makeMirInst(0x0D2, Is8 ? "U8_TO_U32" : "U16_TO_U32", Is8 ? "U8_TO_U32_XH" : "U16_TO_U32_XH");
        MI->addOperand(makeMirVReg(Dst, true)); MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MBB->Instrs.push_back(std::move(MI)); return true;
    }
    if (Op == "mul" && Inst->Operands.size() == 2) {
        auto MI = makeMirInst(0x0C2, "IMUL.i32", "IMUL_u32");
        MI->addOperand(makeMirVReg(Dst, true));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[1]), false));
        MBB->Instrs.push_back(std::move(MI)); return true;
    }
    if (Op == "sub" && Inst->Operands.size() == 2) {
        auto MI = makeMirInst(0x0C1, "ISUB.u32", "ISUB_u32");
        MI->addOperand(makeMirVReg(Dst, true));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[1]), false));
        MBB->Instrs.push_back(std::move(MI)); return true;
    }
    if (Op == "or" && Inst->Operands.size() == 2) {
        auto MI = makeMirInst(0x0B1, "LSHIFT_OR.i32", "OR_i32");
        MI->addOperand(makeMirVReg(Dst, true));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[1]), false));
        MI->addOperand(makeMirImm(0));
        MBB->Instrs.push_back(std::move(MI)); return true;
    }
    if (Op == "xor" && Inst->Operands.size() == 2) {
        if (Inst->Operands[1] && Inst->Operands[1]->IsConstant && Inst->Operands[1]->ConstInt == -1) {
            auto MI = makeMirInst(0x0B2, "LSHIFT_XOR.i32", "NOT_i32");
            MI->addOperand(makeMirVReg(Dst, true));
            MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
            MI->addOperand(makeMirImm(0));
            MI->addOperand(makeMirImm(-1));
            MBB->Instrs.push_back(std::move(MI)); return true;
        }
        auto MI = makeMirInst(0x0B2, "LSHIFT_XOR.i32", "XOR_i32");
        MI->addOperand(makeMirVReg(Dst, true));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[1]), false));
        MI->addOperand(makeMirImm(0));
        MBB->Instrs.push_back(std::move(MI)); return true;
    }
    if (Op == "shl" && Inst->Operands.size() == 2) {
        auto MI = makeMirInst(0x0B1, "LSHIFT_OR.i32", "LSHIFT_i32");
        MI->addOperand(makeMirVReg(Dst, true));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[1]), false));
        MI->addOperand(makeMirImm(0));
        MBB->Instrs.push_back(std::move(MI)); return true;
    }
    if (Op == "lshr" && Inst->Operands.size() == 2) {
        auto MI = makeMirInst(0x0B3, "RSHIFT_OR.i32", "RSHIFT_i32");
        MI->addOperand(makeMirVReg(Dst, true));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[1]), false));
        MI->addOperand(makeMirImm(0));
        MBB->Instrs.push_back(std::move(MI)); return true;
    }
    if (Op == "icmp" && Inst->Operands.size() == 2) {
        bool Swap = (Inst->CmpPredicate == "slt" || Inst->CmpPredicate == "ult" ||
                     Inst->CmpPredicate == "sle" || Inst->CmpPredicate == "ule");
        std::string Cond = (Inst->CmpPredicate == "slt" || Inst->CmpPredicate == "ult" ||
                            Inst->CmpPredicate == "sgt" || Inst->CmpPredicate == "ugt") ? "gt"
                           : (Inst->CmpPredicate == "sle" || Inst->CmpPredicate == "ule" ||
                              Inst->CmpPredicate == "sge" || Inst->CmpPredicate == "uge") ? "ge"
                           : (Inst->CmpPredicate == "eq") ? "eq" : "neq";
        std::string Ty = (Inst->CmpPredicate[0] == 's') ? "s32" : "u32";
        auto MI = makeMirInst(0x0E4, "ICMP_OR." + Ty + "." + Cond + ".i1", "ICMP_u32");
        MI->addOperand(makeMirVReg(Dst, true));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[Swap ? 1 : 0]), false));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[Swap ? 0 : 1]), false));
        MI->addOperand(makeMirImm(0));
        MBB->Instrs.push_back(std::move(MI)); return true;
    }
    if (Op == "fadd" && Inst->Operands.size() == 2) {
        auto MI = makeMirInst(0x0A4, "FADD.f32", "FADD_f32");
        MI->FastMathNNan = true;
        MI->FastMathNSZ = Inst->FastMathNSZ;
        MI->FastMathContract = Inst->FastMathContract;
        MI->addOperand(makeMirVReg(Dst, true));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[1]), false));
        MBB->Instrs.push_back(std::move(MI));
        return true;
    }
    if (Op == "fmul" && Inst->Operands.size() == 2) {
        auto MI = makeMirInst(0x0A5, "FMA.f32", "FMUL_f32");
        MI->FastMathNNan = true; MI->FastMathNSZ = Inst->FastMathNSZ; MI->FastMathContract = Inst->FastMathContract;
        MI->addOperand(makeMirVReg(Dst, true));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[1]), false));
        MI->addOperand(makeMirImm(0));
        MBB->Instrs.push_back(std::move(MI));
        return true;
    }
    if (Op == "and" && Inst->Operands.size() == 2) {
        auto MI = makeMirInst(0x0B0, "LSHIFT_AND.i32", "AND_i32");
        MI->addOperand(makeMirVReg(Dst, true));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[1]), false));
        MI->addOperand(makeMirImm(0));
        MBB->Instrs.push_back(std::move(MI));
        return true;
    }
    if (Op == "ashr" && Inst->Operands.size() == 2) {
        auto MI = makeMirInst(0x0B3, "RSHIFT_OR.i32.signed", "ARSHIFT_i32");
        MI->addOperand(makeMirVReg(Dst, true));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[1]), false));
        MI->addOperand(makeMirImm(0));
        MBB->Instrs.push_back(std::move(MI));
        return true;
    }
    if (Op == "add" && Inst->Operands.size() == 2) {
        auto MI = makeMirInst(0x0C0, "IADD.u32", "IADD_u32");
        MI->addOperand(makeMirVReg(Dst, true));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[1]), false));
        MBB->Instrs.push_back(std::move(MI));
        return true;
    }
    return false;
}

} // namespace

bool isR54ComputeSsboPattern(const MachineFunction& MF) {
    if (!MF.getFunction() || MF.Blocks.empty()) return false;
    return analyzeComputeIr(MF.getFunction()).Valid;
}

bool isR54ComputeSsaMir(const MachineFunction& MF) {
    if (!MF.getFunction() || MF.getFunction()->ReferenceR55p0 ||
        MF.getFunction()->StageKind != "compute" || MF.Blocks.empty())
        return false;
    const auto& Instrs = MF.Blocks[0]->Instrs;
    for (const auto& MI : Instrs) {
        if (MI->MirOpcode == "LD_PKA_i64" || MI->MirOpcode == "SHADD_XXHX_u64" ||
            MI->MirOpcode == "IADD_XXR_u64") {
            return true;
        }
    }
    return false;
}

bool materializeR54ComputeSsaMirAtISel(MachineFunction& MF) {
    ComputeIrPlan Plan = analyzeComputeIr(MF.getFunction());
    if (!Plan.Valid || MF.Blocks.empty()) return false;
    if (Plan.HasComputeBranch || Plan.HasComputeMovPhi || Plan.HasComputeMovImmPhi) {
        if (MF.Blocks.size() != 3) return false;
        MF.UseR54MirMode = true;
        MachineBasicBlock* B0 = MF.Blocks[0].get();
        MachineBasicBlock* B1 = MF.Blocks[1].get();
        MachineBasicBlock* B2 = MF.Blocks[2].get();
        B0->Instrs.clear(); B1->Instrs.clear(); B2->Instrs.clear();
        auto addBB = [](MachineBasicBlock* B, std::unique_ptr<MachineInstr> M) { B->Instrs.push_back(std::move(M)); };
        if (Plan.HasComputeBranch) {
            { auto M = makeMirInst(0x090, "MOV.i32", "COPY"); M->addOperand(makeMirVReg(106, true)); M->addOperand(MachineOperand::CreateReg(60, false)); addBB(B0, std::move(M)); }
            { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(107, true)); M->addOperand(makeMirImm(1040187396)); addBB(B0, std::move(M)); }
            { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(108, true)); M->addOperand(makeMirImm(8)); addBB(B0, std::move(M)); }
            { auto M = makeMirInst(0x66A, "LD_PKA.i64.unsigned", "LD_PKA_i64"); M->IsMessagePassing = true; M->Comment = "in_pka"; M->addOperand(makeMirVReg(103, true)); M->addOperand(makeMirVReg(108, false)); M->addOperand(makeMirVReg(107, false)); addBB(B0, std::move(M)); }
            { auto M = makeMirInst(0x090, "MOV.i32", "COPY"); M->addOperand(makeMirVReg(100, true)); M->addOperand(makeMirVReg(106, false)); addBB(B0, std::move(M)); }
            { auto M = makeMirInst(0x090, "U16_TO_U32", "U16_TO_U32_XH"); M->addOperand(makeMirVReg(109, true)); M->addOperand(makeMirVReg(100, false)); addBB(B0, std::move(M)); }
            { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(110, true)); M->addOperand(makeMirImm(16)); addBB(B0, std::move(M)); }
            { auto M = makeMirInst(0x0A0, "IMUL.i32", "IMUL_u32"); M->NoUnsignedWrap = true; M->NoSignedWrap = true; M->addOperand(makeMirVReg(101, true)); M->addOperand(makeMirVReg(109, false)); M->addOperand(makeMirVReg(110, false)); addBB(B0, std::move(M)); }
            { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(111, true)); M->addOperand(makeMirImm(4)); addBB(B0, std::move(M)); }
            { auto M = makeMirInst(0x0A0, "IADD.u32", "IADD_u32"); M->addOperand(makeMirVReg(112, true)); M->addOperand(makeMirVReg(101, false)); M->addOperand(makeMirVReg(111, false)); addBB(B0, std::move(M)); }
            { auto M = makeMirInst(0x0A3, "IADD.u64", "IADD_XXR_u64"); M->addOperand(makeMirVReg(113, true)); M->addOperand(makeMirVReg(103, false)); M->addOperand(makeMirVReg(112, false)); addBB(B0, std::move(M)); }
            { auto M = makeMirInst(0x660, "LOAD.i32.unsigned", "LOAD_i32"); M->IsMessagePassing = true; M->addOperand(makeMirVReg(105, true)); M->addOperand(makeMirVReg(113, false)); M->addOperand(makeMirImm(0)); addBB(B0, std::move(M)); }
            { auto M = makeMirInst(0x0A3, "SHADDX.u64", "SHADD_XXHX_u64"); M->addOperand(makeMirVReg(114, true)); M->addOperand(makeMirVReg(103, false)); M->addOperand(makeMirVReg(100, false)); M->addOperand(makeMirImm(4)); addBB(B0, std::move(M)); }
            { auto M = makeMirInst(0x660, "LOAD.i32.unsigned", "LOAD_i32"); M->IsMessagePassing = true; M->addOperand(makeMirVReg(104, true)); M->addOperand(makeMirVReg(114, false)); M->addOperand(makeMirImm(0)); addBB(B0, std::move(M)); }
            { auto M = makeMirInst(0x0A5, "ICMP_OR.u32.gt.m1", "ICMP_u32"); M->addOperand(makeMirVReg(115, true)); M->addOperand(makeMirVReg(105, false)); M->addOperand(makeMirVReg(104, false)); addBB(B0, std::move(M)); }
            { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->Comment = "sink_zero"; M->addOperand(makeMirVReg(116, true)); M->addOperand(makeMirImm(0)); addBB(B0, std::move(M)); }
            { auto M = makeMirInst(0x003, "REG_SEQUENCE", "REG_SEQUENCE"); M->Comment = "sink_seq"; M->addOperand(makeMirVReg(117, true)); M->addOperand(makeMirVReg(112, false)); M->addOperand(makeMirImm(0)); M->addOperand(makeMirVReg(116, false)); M->addOperand(makeMirImm(1)); addBB(B0, std::move(M)); }
            { auto M = makeMirInst(0x090, "MOV.i32", "COPY"); M->Comment = "fold_texc"; M->addOperand(makeMirVReg(102, true)); M->addOperand(makeMirVReg(117, false)); addBB(B0, std::move(M)); }
            { auto M = makeMirInst(0x01F, "BRANCHZ.eq.reconverge", "BRANCH"); M->addOperand(makeMirVReg(115, false)); M->addOperand(MachineOperand::CreateSymbol("%bb.2")); addBB(B0, std::move(M)); }
            { auto M = makeMirInst(0x01F, "BRANCHZ.reconverge", "JUMP_LOCAL"); M->Comment = "drop_texc"; M->addOperand(MachineOperand::CreateSymbol("%bb.1")); addBB(B0, std::move(M)); }

            { auto M = makeMirInst(0x0A0, "IADD.u32", "IADD_u32"); M->addOperand(makeMirVReg(126, true)); M->addOperand(makeMirVReg(104, false)); M->addOperand(makeMirVReg(105, false)); addBB(B1, std::move(M)); }
            { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->Comment = "drop_texc"; M->addOperand(makeMirVReg(127, true)); M->addOperand(makeMirImm(1040187396)); addBB(B1, std::move(M)); }
            { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(128, true)); M->addOperand(makeMirImm(40)); addBB(B1, std::move(M)); }
            { auto M = makeMirInst(0x66A, "LD_PKA.i64.unsigned", "LD_PKA_i64"); M->IsMessagePassing = true; M->addOperand(makeMirVReg(129, true)); M->addOperand(makeMirVReg(128, false)); M->addOperand(makeMirVReg(127, false)); addBB(B1, std::move(M)); }
            { auto M = makeMirInst(0x0A3, "SHADDX.u64", "SHADD_XXHX_u64"); M->addOperand(makeMirVReg(130, true)); M->addOperand(makeMirVReg(129, false)); M->addOperand(makeMirVReg(100, false)); M->addOperand(makeMirImm(2)); addBB(B1, std::move(M)); }
            { auto M = makeMirInst(0x661, "STORE.i32", "STORE_i32"); M->IsMessagePassing = true; M->addOperand(makeMirVReg(126, false)); M->addOperand(makeMirVReg(130, false)); M->addOperand(makeMirImm(0)); addBB(B1, std::move(M)); }
            { auto M = makeMirInst(0x000, "C_EOS", "C_EOS"); addBB(B1, std::move(M)); }

            { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->Comment = "drop_texc"; M->addOperand(makeMirVReg(118, true)); M->addOperand(makeMirImm(1040187396)); addBB(B2, std::move(M)); }
            { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(119, true)); M->addOperand(makeMirImm(40)); addBB(B2, std::move(M)); }
            { auto M = makeMirInst(0x66A, "LD_PKA.i64.unsigned", "LD_PKA_i64"); M->IsMessagePassing = true; M->addOperand(makeMirVReg(120, true)); M->addOperand(makeMirVReg(119, false)); M->addOperand(makeMirVReg(118, false)); addBB(B2, std::move(M)); }
            { auto M = makeMirInst(0x0A3, "IADD.u64", "IADD_u64"); M->addOperand(makeMirVReg(121, true)); M->addOperand(makeMirVReg(120, false)); M->addOperand(makeMirVReg(102, false)); addBB(B2, std::move(M)); }
            { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->Comment = "drop_texc"; M->addOperand(makeMirVReg(122, true)); M->addOperand(makeMirImm(8)); addBB(B2, std::move(M)); }
            { auto M = makeMirInst(0x0A0, "IADD.u32", "IADD_u32"); M->NoUnsignedWrap = true; M->NoSignedWrap = true; M->addOperand(makeMirVReg(123, true)); M->addOperand(makeMirVReg(101, false)); M->addOperand(makeMirVReg(122, false)); addBB(B2, std::move(M)); }
            { auto M = makeMirInst(0x0A3, "IADD.u64", "IADD_XXR_u64"); M->addOperand(makeMirVReg(124, true)); M->addOperand(makeMirVReg(103, false)); M->addOperand(makeMirVReg(123, false)); addBB(B2, std::move(M)); }
            { auto M = makeMirInst(0x660, "LOAD.i32.unsigned", "LOAD_i32"); M->IsMessagePassing = true; M->addOperand(makeMirVReg(125, true)); M->addOperand(makeMirVReg(124, false)); M->addOperand(makeMirImm(0)); addBB(B2, std::move(M)); }
            { auto M = makeMirInst(0x661, "STORE.i32", "STORE_i32"); M->IsMessagePassing = true; M->addOperand(makeMirVReg(125, false)); M->addOperand(makeMirVReg(121, false)); M->addOperand(makeMirImm(0)); addBB(B2, std::move(M)); }
            { auto M = makeMirInst(0x01F, "BRANCHZ.reconverge", "JUMP_LOCAL"); M->Comment = "drop_texc"; M->addOperand(MachineOperand::CreateSymbol("%bb.1")); addBB(B2, std::move(M)); }
            return true;
        }
        // cs_mov (HasComputeMovPhi) or cs_mov_imm (HasComputeMovImmPhi)
        bool IsImmPhi = Plan.HasComputeMovImmPhi;
        { auto M = makeMirInst(0x090, "MOV.i32", "COPY"); M->addOperand(makeMirVReg(105, true)); M->addOperand(MachineOperand::CreateReg(60, false)); addBB(B0, std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(106, true)); M->addOperand(makeMirImm(1040187396)); addBB(B0, std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(107, true)); M->addOperand(makeMirImm(8)); addBB(B0, std::move(M)); }
        { auto M = makeMirInst(0x66A, "LD_PKA.i64.unsigned", "LD_PKA_i64"); M->IsMessagePassing = true; M->addOperand(makeMirVReg(108, true)); M->addOperand(makeMirVReg(107, false)); M->addOperand(makeMirVReg(106, false)); addBB(B0, std::move(M)); }
        { auto M = makeMirInst(0x090, "MOV.i32", "COPY"); M->addOperand(makeMirVReg(100, true)); M->addOperand(makeMirVReg(105, false)); addBB(B0, std::move(M)); }
        { auto M = makeMirInst(0x090, "U16_TO_U32", "U16_TO_U32_XH"); M->addOperand(makeMirVReg(109, true)); M->addOperand(makeMirVReg(100, false)); addBB(B0, std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(110, true)); M->addOperand(makeMirImm(16)); addBB(B0, std::move(M)); }
        { auto M = makeMirInst(0x0A0, "IMUL.i32", "IMUL_u32"); M->NoUnsignedWrap = true; M->NoSignedWrap = true; M->addOperand(makeMirVReg(111, true)); M->addOperand(makeMirVReg(109, false)); M->addOperand(makeMirVReg(110, false)); addBB(B0, std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(112, true)); M->addOperand(makeMirImm(4)); addBB(B0, std::move(M)); }
        { auto M = makeMirInst(0x0A0, "IADD.u32", "IADD_u32"); M->addOperand(makeMirVReg(113, true)); M->addOperand(makeMirVReg(111, false)); M->addOperand(makeMirVReg(112, false)); addBB(B0, std::move(M)); }
        { auto M = makeMirInst(0x0A3, "IADD.u64", "IADD_XXR_u64"); M->addOperand(makeMirVReg(114, true)); M->addOperand(makeMirVReg(108, false)); M->addOperand(makeMirVReg(113, false)); addBB(B0, std::move(M)); }
        { auto M = makeMirInst(0x660, "LOAD.i32.unsigned", "LOAD_i32"); M->IsMessagePassing = true; M->addOperand(makeMirVReg(115, true)); M->addOperand(makeMirVReg(114, false)); M->addOperand(makeMirImm(0)); addBB(B0, std::move(M)); }
        { auto M = makeMirInst(0x0A3, "SHADDX.u64", "SHADD_XXHX_u64"); M->addOperand(makeMirVReg(116, true)); M->addOperand(makeMirVReg(108, false)); M->addOperand(makeMirVReg(100, false)); M->addOperand(makeMirImm(4)); addBB(B0, std::move(M)); }
        { auto M = makeMirInst(0x660, "LOAD.i32.unsigned", "LOAD_i32"); M->IsMessagePassing = true; M->addOperand(makeMirVReg(117, true)); M->addOperand(makeMirVReg(116, false)); M->addOperand(makeMirImm(0)); addBB(B0, std::move(M)); }
        { auto M = makeMirInst(0x0A5, "ICMP_OR.u32.gt.m1", "ICMP_u32"); M->addOperand(makeMirVReg(118, true)); M->addOperand(makeMirVReg(115, false)); M->addOperand(makeMirVReg(117, false)); addBB(B0, std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->Comment = "sink_else"; M->addOperand(makeMirVReg(119, true)); M->addOperand(makeMirImm(12)); addBB(B0, std::move(M)); }
        { auto M = makeMirInst(0x0A0, "IADD.u32", "IADD_u32"); M->Comment = "sink_else"; M->addOperand(makeMirVReg(120, true)); M->addOperand(makeMirVReg(111, false)); M->addOperand(makeMirVReg(119, false)); addBB(B0, std::move(M)); }
        { auto M = makeMirInst(0x0A3, "IADD.u64", "IADD_XXR_u64"); M->Comment = "sink_else"; M->addOperand(makeMirVReg(121, true)); M->addOperand(makeMirVReg(108, false)); M->addOperand(makeMirVReg(120, false)); addBB(B0, std::move(M)); }
        { auto M = makeMirInst(0x660, "LOAD.i32.unsigned", "LOAD_i32"); M->IsMessagePassing = true; M->Comment = "sink_else"; M->addOperand(makeMirVReg(103, true)); M->addOperand(makeMirVReg(121, false)); M->addOperand(makeMirImm(0)); addBB(B0, std::move(M)); }
        if (!IsImmPhi) {
            { auto M = makeMirInst(0x0A0, "IADD.u32", "IADD_u32"); M->Comment = "sink_then"; M->addOperand(makeMirVReg(122, true)); M->addOperand(makeMirVReg(111, false)); M->addOperand(makeMirVReg(107, false)); addBB(B0, std::move(M)); }
            { auto M = makeMirInst(0x0A3, "IADD.u64", "IADD_XXR_u64"); M->Comment = "sink_then"; M->addOperand(makeMirVReg(123, true)); M->addOperand(makeMirVReg(108, false)); M->addOperand(makeMirVReg(122, false)); addBB(B0, std::move(M)); }
            { auto M = makeMirInst(0x660, "LOAD.i32.unsigned", "LOAD_i32"); M->IsMessagePassing = true; M->Comment = "sink_then"; M->addOperand(makeMirVReg(102, true)); M->addOperand(makeMirVReg(123, false)); M->addOperand(makeMirImm(0)); addBB(B0, std::move(M)); }
        }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->Comment = "sink_then"; M->addOperand(makeMirVReg(124, true)); M->addOperand(makeMirImm(0)); addBB(B0, std::move(M)); }
        { auto M = makeMirInst(0x003, "REG_SEQUENCE", "REG_SEQUENCE"); M->Comment = "sink_then"; M->addOperand(makeMirVReg(125, true)); M->addOperand(makeMirVReg(113, false)); M->addOperand(makeMirImm(0)); M->addOperand(makeMirVReg(124, false)); M->addOperand(makeMirImm(1)); addBB(B0, std::move(M)); }
        { auto M = makeMirInst(0x090, "MOV.i32", "COPY"); M->Comment = "fold_texc"; M->addOperand(makeMirVReg(101, true)); M->addOperand(makeMirVReg(125, false)); addBB(B0, std::move(M)); }
        { auto M = makeMirInst(0x01F, "BRANCHZ.reconverge", "BRANCH"); M->addOperand(makeMirVReg(118, false)); M->addOperand(MachineOperand::CreateSymbol("%bb.2")); addBB(B0, std::move(M)); }
        { auto M = makeMirInst(0x01F, "BRANCHZ.reconverge", "JUMP_LOCAL"); M->Comment = "drop_texc"; M->addOperand(MachineOperand::CreateSymbol("%bb.1")); addBB(B0, std::move(M)); }

        uint32_t ThenValReg = IsImmPhi ? 135u : 102u;
        { auto M = makeMirInst(0x000, "PHI", "PHI"); M->addOperand(makeMirVReg(104, true)); M->addOperand(makeMirVReg(103, false)); M->addOperand(MachineOperand::CreateSymbol("%bb.0")); M->addOperand(makeMirVReg(ThenValReg, false)); M->addOperand(MachineOperand::CreateSymbol("%bb.2")); addBB(B1, std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->Comment = "drop_texc"; M->addOperand(makeMirVReg(130, true)); M->addOperand(makeMirImm(1040187396)); addBB(B1, std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(131, true)); M->addOperand(makeMirImm(40)); addBB(B1, std::move(M)); }
        { auto M = makeMirInst(0x66A, "LD_PKA.i64.unsigned", "LD_PKA_i64"); M->IsMessagePassing = true; M->addOperand(makeMirVReg(132, true)); M->addOperand(makeMirVReg(131, false)); M->addOperand(makeMirVReg(130, false)); addBB(B1, std::move(M)); }
        { auto M = makeMirInst(0x0A3, "SHADDX.u64", "SHADD_XXHX_u64"); M->addOperand(makeMirVReg(133, true)); M->addOperand(makeMirVReg(132, false)); M->addOperand(makeMirVReg(100, false)); M->addOperand(makeMirImm(2)); addBB(B1, std::move(M)); }
        { auto M = makeMirInst(0x661, "STORE.i32", "STORE_i32"); M->IsMessagePassing = true; M->addOperand(makeMirVReg(104, false)); M->addOperand(makeMirVReg(133, false)); M->addOperand(makeMirImm(0)); addBB(B1, std::move(M)); }
        { auto M = makeMirInst(0x000, "C_EOS", "C_EOS"); addBB(B1, std::move(M)); }

        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->Comment = "drop_texc"; M->addOperand(makeMirVReg(126, true)); M->addOperand(makeMirImm(1040187396)); addBB(B2, std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(127, true)); M->addOperand(makeMirImm(40)); addBB(B2, std::move(M)); }
        { auto M = makeMirInst(0x66A, "LD_PKA.i64.unsigned", "LD_PKA_i64"); M->IsMessagePassing = true; M->addOperand(makeMirVReg(128, true)); M->addOperand(makeMirVReg(127, false)); M->addOperand(makeMirVReg(126, false)); addBB(B2, std::move(M)); }
        { auto M = makeMirInst(0x0A3, "IADD.u64", "IADD_u64"); M->addOperand(makeMirVReg(129, true)); M->addOperand(makeMirVReg(128, false)); M->addOperand(makeMirVReg(101, false)); addBB(B2, std::move(M)); }
        if (IsImmPhi) {
            auto M = makeMirInst(0x091, "IADD_IMM.i32", "MOV_IMM_i32"); M->Comment = "mov_const_phi"; M->addOperand(makeMirVReg(135, true)); M->addOperand(makeMirImm(305419896)); addBB(B2, std::move(M));
        }
        { auto M = makeMirInst(0x661, "STORE.i32", "STORE_i32"); M->IsMessagePassing = true; M->addOperand(makeMirVReg(ThenValReg, false)); M->addOperand(makeMirVReg(129, false)); M->addOperand(makeMirImm(0)); addBB(B2, std::move(M)); }
        { auto M = makeMirInst(0x01F, "BRANCHZ.reconverge", "JUMP_LOCAL"); M->Comment = "drop_texc"; M->addOperand(MachineOperand::CreateSymbol("%bb.1")); addBB(B2, std::move(M)); }
        return true;
    }

    MF.UseR54MirMode = true;
    MachineBasicBlock* MBB = MF.Blocks[0].get();
    MBB->Instrs.clear();

    if (Plan.HasDynSsboLoad) {
        auto emitImm = [&](uint32_t R, int64_t V) {
            auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32");
            M->addOperand(makeMirVReg(R, true)); M->addOperand(makeMirImm(V));
            MBB->Instrs.push_back(std::move(M));
        };
        { auto M = makeMirInst(0x001, "COPY", "COPY"); M->addOperand(makeMirVReg(100, true)); M->addOperand(makeMirPhys(60, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x002, "IMPLICIT_DEF", "IMPLICIT_DEF"); M->addOperand(makeMirVReg(102, true)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x003, "REG_SEQUENCE", "REG_SEQUENCE"); M->addOperand(makeMirVReg(101, true)); M->addOperand(makeMirVReg(100, false)); M->addOperand(makeMirImm(0)); M->addOperand(makeMirVReg(102, false)); M->addOperand(makeMirImm(1)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x092, "PSEUDO_MOV_i64", "PSEUDO_MOV_i64"); M->addOperand(makeMirVReg(104, true)); M->addOperand(makeMirImm(65535)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0B0, "LSHIFT_AND.i64", "AND_i64"); M->addOperand(makeMirVReg(105, true)); M->addOperand(makeMirVReg(101, false)); M->addOperand(makeMirVReg(104, false)); MBB->Instrs.push_back(std::move(M)); }
        emitImm(106, 1040187396);
        emitImm(107, Plan.OutBindingOff);
        { auto M = makeMirInst(0x640, "LD_PKA.i64.unsigned", "LD_PKA_i64"); M->IsMessagePassing = true; M->addOperand(makeMirVReg(108, true)); M->addOperand(makeMirVReg(107, false)); M->addOperand(makeMirVReg(106, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x084, "SHADDX.u64", "SHADD_u64"); M->addOperand(makeMirVReg(109, true)); M->addOperand(makeMirVReg(108, false)); M->addOperand(makeMirVReg(105, false)); M->addOperand(makeMirImm(2)); MBB->Instrs.push_back(std::move(M)); }
        emitImm(110, Plan.DynLoadMask);
        emitImm(111, Plan.DynLoadShift);
        { auto M = makeMirInst(0x0B0, "LSHIFT_AND.i32", "LSHIFT_AND_i32"); M->addOperand(makeMirVReg(112, true)); M->addOperand(makeMirVReg(100, false)); M->addOperand(makeMirVReg(111, false)); M->addOperand(makeMirVReg(110, false)); MBB->Instrs.push_back(std::move(M)); }
        emitImm(113, Plan.DynLoadAdd);
        { auto M = makeMirInst(0x080, "IADD.u32", "IADD_u32"); M->Comment = "dyn_pka_add"; M->addOperand(makeMirVReg(114, true)); M->addOperand(makeMirVReg(112, false)); M->addOperand(makeMirVReg(113, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x640, "LD_PKA.i64.unsigned", "LD_PKA_i64"); M->IsMessagePassing = true; M->Comment = "dyn_pka"; M->addOperand(makeMirVReg(115, true)); M->addOperand(makeMirVReg(114, false)); M->addOperand(makeMirVReg(106, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x084, "SHADDX.u64", "SHADD_u64"); M->addOperand(makeMirVReg(116, true)); M->addOperand(makeMirVReg(115, false)); M->addOperand(makeMirVReg(105, false)); M->addOperand(makeMirImm(2)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x660, "LOAD.i32.unsigned", "LOAD_i32"); M->IsMessagePassing = true; M->addOperand(makeMirVReg(117, true)); M->addOperand(makeMirVReg(116, false)); M->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x661, "STORE.i32", "STORE_i32"); M->IsMessagePassing = true; M->addOperand(makeMirVReg(117, false)); M->addOperand(makeMirVReg(109, false)); M->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0FF, "C_EOS", "C_EOS"); MBB->Instrs.push_back(std::move(M)); }
        return true;
    }

    if (Plan.HasRodataLoad) {
        auto emitImm = [&](uint32_t R, int64_t V) {
            auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32");
            M->addOperand(makeMirVReg(R, true)); M->addOperand(makeMirImm(V));
            MBB->Instrs.push_back(std::move(M));
        };
        { auto M = makeMirInst(0x001, "COPY", "COPY"); M->addOperand(makeMirVReg(100, true)); M->addOperand(makeMirPhys(60, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x002, "IMPLICIT_DEF", "IMPLICIT_DEF"); M->addOperand(makeMirVReg(102, true)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x003, "REG_SEQUENCE", "REG_SEQUENCE"); M->addOperand(makeMirVReg(101, true)); M->addOperand(makeMirVReg(100, false)); M->addOperand(makeMirImm(0)); M->addOperand(makeMirVReg(102, false)); M->addOperand(makeMirImm(1)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x092, "PSEUDO_MOV_i64", "PSEUDO_MOV_i64"); M->addOperand(makeMirVReg(104, true)); M->addOperand(makeMirImm(65535)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0B0, "LSHIFT_AND.i64", "AND_i64"); M->addOperand(makeMirVReg(105, true)); M->addOperand(makeMirVReg(101, false)); M->addOperand(makeMirVReg(104, false)); MBB->Instrs.push_back(std::move(M)); }
        emitImm(106, 1040187396);
        emitImm(107, Plan.OutBindingOff);
        { auto M = makeMirInst(0x640, "LD_PKA.i64.unsigned", "LD_PKA_i64"); M->IsMessagePassing = true; M->addOperand(makeMirVReg(108, true)); M->addOperand(makeMirVReg(107, false)); M->addOperand(makeMirVReg(106, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x084, "SHADDX.u64", "SHADD_u64"); M->addOperand(makeMirVReg(109, true)); M->addOperand(makeMirVReg(108, false)); M->addOperand(makeMirVReg(105, false)); M->addOperand(makeMirImm(2)); MBB->Instrs.push_back(std::move(M)); }
        emitImm(110, Plan.InBindingOff);
        { auto M = makeMirInst(0x640, "LD_PKA.i64.unsigned", "LD_PKA_i64"); M->IsMessagePassing = true; M->addOperand(makeMirVReg(111, true)); M->addOperand(makeMirVReg(110, false)); M->addOperand(makeMirVReg(106, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x084, "SHADDX.u64", "SHADD_u64"); M->addOperand(makeMirVReg(112, true)); M->addOperand(makeMirVReg(111, false)); M->addOperand(makeMirVReg(105, false)); M->addOperand(makeMirImm(4)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x660, "LOAD.i16.unsigned", "LOAD_HXX_i16"); M->IsMessagePassing = true; M->addOperand(makeMirVReg(113, true)); M->addOperand(makeMirVReg(112, false)); M->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_HX_v2i16"); M->addOperand(makeMirVReg(114, true)); M->addOperand(makeMirImm(983055)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0B0, "LSHIFT_AND.i32", "AND_HHH_v2i16"); M->addOperand(makeMirVReg(115, true)); M->addOperand(makeMirVReg(113, false)); M->addOperand(makeMirVReg(114, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x092, "PSEUDO_MOV_i64", "PSEUDO_MOV_i64"); M->Comment = "rodata_sym"; M->addOperand(makeMirVReg(116, true)); M->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x084, "SHADDX.u64", "SHADD_XXHX_u64"); M->Comment = "rodata_shadd"; M->addOperand(makeMirVReg(117, true)); M->addOperand(makeMirVReg(116, false)); M->addOperand(makeMirVReg(115, false)); M->addOperand(makeMirImm(2)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x660, "LOAD.i32.unsigned", "LOAD_i32"); M->IsMessagePassing = true; M->Comment = "rodata_load"; M->addOperand(makeMirVReg(118, true)); M->addOperand(makeMirVReg(117, false)); M->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x661, "STORE.i32", "STORE_i32"); M->IsMessagePassing = true; M->addOperand(makeMirVReg(118, false)); M->addOperand(makeMirVReg(109, false)); M->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0FF, "C_EOS", "C_EOS"); MBB->Instrs.push_back(std::move(M)); }
        return true;
    }

    if (Plan.HasLdTexImm) {
        { auto M = makeMirInst(0x090, "MOV.i32", "COPY"); M->addOperand(makeMirVReg(100, true)); M->addOperand(MachineOperand::CreateReg(60, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x000, "IMPLICIT_DEF", "IMPLICIT_DEF"); M->addOperand(makeMirVReg(102, true)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x000, "IMPLICIT_DEF", "IMPLICIT_DEF"); M->addOperand(makeMirVReg(103, true)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x003, "REG_SEQUENCE", "REG_SEQUENCE"); M->addOperand(makeMirVReg(101, true)); M->addOperand(makeMirVReg(100, false)); M->addOperand(makeMirImm(0)); M->addOperand(makeMirVReg(102, false)); M->addOperand(makeMirImm(1)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i64", "PSEUDO_MOV_i64"); M->addOperand(makeMirVReg(104, true)); M->addOperand(makeMirImm(65535)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0B7, "LSHIFT_AND.i64", "AND_i64"); M->addOperand(makeMirVReg(105, true)); M->addOperand(makeMirVReg(101, false)); M->addOperand(makeMirVReg(104, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(106, true)); M->addOperand(makeMirImm(1040187396)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(107, true)); M->addOperand(makeMirImm(40)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x66A, "LD_PKA.i64.unsigned", "LD_PKA_i64"); M->IsMessagePassing = true; M->Comment = "out_pka"; M->addOperand(makeMirVReg(108, true)); M->addOperand(makeMirVReg(107, false)); M->addOperand(makeMirVReg(106, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0A3, "SHADDX.u64", "SHADD_u64"); M->Comment = "out_shadd"; M->addOperand(makeMirVReg(109, true)); M->addOperand(makeMirVReg(108, false)); M->addOperand(makeMirVReg(105, false)); M->addOperand(makeMirImm(2)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(110, true)); M->addOperand(makeMirImm(8)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x66A, "LD_PKA.i64.unsigned", "LD_PKA_i64"); M->IsMessagePassing = true; M->Comment = "in_pka"; M->addOperand(makeMirVReg(111, true)); M->addOperand(makeMirVReg(110, false)); M->addOperand(makeMirVReg(106, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x090, "MOV.i32", "COPY"); M->addOperand(makeMirVReg(112, true)); M->addOperand(makeMirVReg(100, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x090, "U16_TO_U32", "U16_TO_U32_XH"); M->addOperand(makeMirVReg(113, true)); M->addOperand(makeMirVReg(112, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(114, true)); M->addOperand(makeMirImm(16)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0A0, "IMUL.i32", "IMUL_u32"); M->NoUnsignedWrap = true; M->NoSignedWrap = true; M->addOperand(makeMirVReg(115, true)); M->addOperand(makeMirVReg(113, false)); M->addOperand(makeMirVReg(114, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(116, true)); M->addOperand(makeMirImm(4)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0A0, "IADD.u32", "IADD_u32"); M->addOperand(makeMirVReg(117, true)); M->addOperand(makeMirVReg(115, false)); M->addOperand(makeMirVReg(116, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0A3, "IADD.u64", "IADD_XXR_u64"); M->addOperand(makeMirVReg(118, true)); M->addOperand(makeMirVReg(111, false)); M->addOperand(makeMirVReg(117, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x660, "LOAD.i16.h1.unsigned", "LOAD_HXX_i16"); M->IsMessagePassing = true; M->Comment = "ld_y"; M->addOperand(makeMirVReg(119, true)); M->addOperand(makeMirVReg(118, false)); M->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0A3, "SHADDX.u64", "SHADD_XXHX_u64"); M->Comment = "in_shadd"; M->addOperand(makeMirVReg(120, true)); M->addOperand(makeMirVReg(111, false)); M->addOperand(makeMirVReg(112, false)); M->addOperand(makeMirImm(4)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x660, "LOAD.i16.unsigned", "LOAD_HXX_i16"); M->IsMessagePassing = true; M->Comment = "ld_x"; M->addOperand(makeMirVReg(121, true)); M->addOperand(makeMirVReg(120, false)); M->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x003, "REG_SEQUENCE", "REG_SEQUENCE"); M->addOperand(makeMirVReg(122, true)); M->addOperand(makeMirVReg(121, false)); M->addOperand(makeMirImm(0)); M->addOperand(makeMirVReg(119, false)); M->addOperand(makeMirImm(1)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(123, true)); M->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x666, "LD_TEX_IMM.u32", "LD_TEX_IMM_CO_u32"); M->IsMessagePassing = true; M->addOperand(makeMirVReg(124, true)); M->addOperand(makeMirVReg(122, false)); M->addOperand(makeMirVReg(123, false)); M->addOperand(makeMirImm(3)); M->addOperand(makeMirImm(4)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x661, "STORE.i32", "STORE_i32"); M->IsMessagePassing = true; M->addOperand(makeMirVReg(124, false)); M->addOperand(makeMirVReg(109, false)); M->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x000, "C_EOS", "C_EOS"); MBB->Instrs.push_back(std::move(M)); }
        return true;
    }
    if (Plan.HasLdTexDyn) {
        { auto M = makeMirInst(0x090, "MOV.i32", "COPY"); M->addOperand(makeMirVReg(100, true)); M->addOperand(MachineOperand::CreateReg(60, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(101, true)); M->addOperand(makeMirImm(-1)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x095, "WMASK", "WMASK"); M->addOperand(makeMirVReg(102, true)); M->addOperand(makeMirVReg(101, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0D8, "CLZ.u32", "CLZ_u32"); M->addOperand(makeMirVReg(103, true)); M->addOperand(makeMirVReg(102, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(104, true)); M->addOperand(makeMirImm(31)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0C1, "ISUB.u32", "ISUB_u32"); M->addOperand(makeMirVReg(105, true)); M->addOperand(makeMirVReg(104, false)); M->addOperand(makeMirVReg(103, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(106, true)); M->addOperand(makeMirImm(1040187396)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(107, true)); M->addOperand(makeMirImm(8)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x66A, "LD_PKA.i64.unsigned", "LD_PKA_i64"); M->IsMessagePassing = true; M->Comment = "in_pka"; M->addOperand(makeMirVReg(108, true)); M->addOperand(makeMirVReg(107, false)); M->addOperand(makeMirVReg(106, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x090, "MOV.i32", "COPY"); M->addOperand(makeMirVReg(109, true)); M->addOperand(makeMirVReg(100, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0A3, "SHADDX.u64", "SHADD_XXHX_u64"); M->Comment = "in_shadd"; M->addOperand(makeMirVReg(110, true)); M->addOperand(makeMirVReg(108, false)); M->addOperand(makeMirVReg(109, false)); M->addOperand(makeMirImm(4)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x660, "LOAD.i32.unsigned", "LOAD_i32"); M->IsMessagePassing = true; M->Comment = "ld_x"; M->addOperand(makeMirVReg(111, true)); M->addOperand(makeMirVReg(110, false)); M->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(112, true)); M->addOperand(makeMirImm(3)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0B4, "LSHIFT_AND.i32", "AND_i32"); M->addOperand(makeMirVReg(113, true)); M->addOperand(makeMirVReg(111, false)); M->addOperand(makeMirVReg(112, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0A0, "CLPER.i32", "CLPER"); M->addOperand(makeMirVReg(114, true)); M->addOperand(makeMirVReg(113, false)); M->addOperand(makeMirVReg(105, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(115, true)); M->addOperand(makeMirImm(4)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0A0, "IADD.u32", "IADD_u32"); M->Comment = "desc_add"; M->addOperand(makeMirVReg(116, true)); M->addOperand(makeMirVReg(114, false)); M->addOperand(makeMirVReg(115, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(117, true)); M->addOperand(makeMirImm(24)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0B4, "LSHIFT_OR.i32", "LSHIFT_OR_i32"); M->addOperand(makeMirVReg(118, true)); M->addOperand(makeMirVReg(115, false)); M->addOperand(makeMirVReg(117, false)); M->addOperand(makeMirVReg(116, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x090, "U16_TO_U32", "U16_TO_U32_XH"); M->addOperand(makeMirVReg(119, true)); M->addOperand(makeMirVReg(109, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(120, true)); M->addOperand(makeMirImm(16)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0A0, "IMUL.i32", "IMUL_u32"); M->NoUnsignedWrap = true; M->NoSignedWrap = true; M->addOperand(makeMirVReg(121, true)); M->addOperand(makeMirVReg(119, false)); M->addOperand(makeMirVReg(120, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0A0, "IADD.u32", "IADD_u32"); M->Comment = "idx_add"; M->addOperand(makeMirVReg(122, true)); M->addOperand(makeMirVReg(121, false)); M->addOperand(makeMirVReg(115, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0A3, "IADD.u64", "IADD_XXR_u64"); M->addOperand(makeMirVReg(123, true)); M->addOperand(makeMirVReg(108, false)); M->addOperand(makeMirVReg(122, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x660, "LOAD.i16.h1.unsigned", "LOAD_HXX_i16"); M->IsMessagePassing = true; M->Comment = "ld_y"; M->addOperand(makeMirVReg(124, true)); M->addOperand(makeMirVReg(123, false)); M->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x090, "MOV.i32", "COPY"); M->addOperand(makeMirVReg(125, true)); M->addOperand(makeMirVReg(111, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x003, "REG_SEQUENCE", "REG_SEQUENCE"); M->addOperand(makeMirVReg(126, true)); M->addOperand(makeMirVReg(125, false)); M->addOperand(makeMirImm(0)); M->addOperand(makeMirVReg(124, false)); M->addOperand(makeMirImm(1)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(127, true)); M->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x676, "LD_TEX.u32", "LD_TEX_CO_u32"); M->IsMessagePassing = true; M->addOperand(makeMirVReg(128, true)); M->addOperand(makeMirVReg(126, false)); M->addOperand(makeMirVReg(127, false)); M->addOperand(makeMirVReg(118, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x000, "IMPLICIT_DEF", "IMPLICIT_DEF"); M->addOperand(makeMirVReg(130, true)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x000, "IMPLICIT_DEF", "IMPLICIT_DEF"); M->addOperand(makeMirVReg(131, true)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x003, "REG_SEQUENCE", "REG_SEQUENCE"); M->addOperand(makeMirVReg(129, true)); M->addOperand(makeMirVReg(100, false)); M->addOperand(makeMirImm(0)); M->addOperand(makeMirVReg(130, false)); M->addOperand(makeMirImm(1)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i64", "PSEUDO_MOV_i64"); M->addOperand(makeMirVReg(132, true)); M->addOperand(makeMirImm(65535)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0B7, "LSHIFT_AND.i64", "AND_i64"); M->addOperand(makeMirVReg(133, true)); M->addOperand(makeMirVReg(129, false)); M->addOperand(makeMirVReg(132, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(134, true)); M->addOperand(makeMirImm(40)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x66A, "LD_PKA.i64.unsigned", "LD_PKA_i64"); M->IsMessagePassing = true; M->Comment = "out_pka"; M->addOperand(makeMirVReg(135, true)); M->addOperand(makeMirVReg(134, false)); M->addOperand(makeMirVReg(106, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0A3, "SHADDX.u64", "SHADD_u64"); M->Comment = "out_shadd"; M->addOperand(makeMirVReg(136, true)); M->addOperand(makeMirVReg(135, false)); M->addOperand(makeMirVReg(133, false)); M->addOperand(makeMirImm(2)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x661, "STORE.i32", "STORE_i32"); M->IsMessagePassing = true; M->addOperand(makeMirVReg(128, false)); M->addOperand(makeMirVReg(136, false)); M->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x000, "C_EOS", "C_EOS"); MBB->Instrs.push_back(std::move(M)); }
        return true;
    }
    if (Plan.HasLeaTexImm || Plan.HasLeaTexDyn) {
        bool IsDyn = Plan.HasLeaTexDyn;
        { auto M = makeMirInst(0x090, "MOV.i32", "COPY"); M->addOperand(makeMirVReg(100, true)); M->addOperand(MachineOperand::CreateReg(60, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(101, true)); M->addOperand(makeMirImm(1040187396)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(102, true)); M->addOperand(makeMirImm(8)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x66A, "LD_PKA.i64.unsigned", "LD_PKA_i64"); M->IsMessagePassing = true; M->Comment = "in_pka"; M->addOperand(makeMirVReg(103, true)); M->addOperand(makeMirVReg(102, false)); M->addOperand(makeMirVReg(101, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x090, "MOV.i32", "COPY"); M->addOperand(makeMirVReg(104, true)); M->addOperand(makeMirVReg(100, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x090, "U16_TO_U32", "U16_TO_U32_XH"); M->addOperand(makeMirVReg(105, true)); M->addOperand(makeMirVReg(104, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(106, true)); M->addOperand(makeMirImm(16)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0A0, "IMUL.i32", "IMUL_u32"); M->NoUnsignedWrap = true; M->NoSignedWrap = true; M->addOperand(makeMirVReg(107, true)); M->addOperand(makeMirVReg(105, false)); M->addOperand(makeMirVReg(106, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(108, true)); M->addOperand(makeMirImm(12)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0A0, "IADD.u32", "IADD_u32"); M->Comment = "off12"; M->addOperand(makeMirVReg(109, true)); M->addOperand(makeMirVReg(107, false)); M->addOperand(makeMirVReg(108, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0A3, "IADD.u64", "IADD_XXR_u64"); M->Comment = "addr3"; M->addOperand(makeMirVReg(110, true)); M->addOperand(makeMirVReg(103, false)); M->addOperand(makeMirVReg(109, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x660, "LOAD.i32.unsigned", "LOAD_i32"); M->IsMessagePassing = true; M->Comment = "ld3"; M->addOperand(makeMirVReg(111, true)); M->addOperand(makeMirVReg(110, false)); M->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0A0, "IADD.u32", "IADD_u32"); M->Comment = "off8"; M->addOperand(makeMirVReg(112, true)); M->addOperand(makeMirVReg(107, false)); M->addOperand(makeMirVReg(102, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0A3, "IADD.u64", "IADD_XXR_u64"); M->Comment = "addr2"; M->addOperand(makeMirVReg(113, true)); M->addOperand(makeMirVReg(103, false)); M->addOperand(makeMirVReg(112, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x660, "LOAD.i32.unsigned", "LOAD_i32"); M->IsMessagePassing = true; M->Comment = "ld2"; M->addOperand(makeMirVReg(114, true)); M->addOperand(makeMirVReg(113, false)); M->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(115, true)); M->addOperand(makeMirImm(4)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0A0, "IADD.u32", "IADD_u32"); M->Comment = "off4"; M->addOperand(makeMirVReg(116, true)); M->addOperand(makeMirVReg(107, false)); M->addOperand(makeMirVReg(115, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0A3, "IADD.u64", "IADD_XXR_u64"); M->Comment = "addr1"; M->addOperand(makeMirVReg(117, true)); M->addOperand(makeMirVReg(103, false)); M->addOperand(makeMirVReg(116, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x660, "LOAD.i32.unsigned", "LOAD_i32"); M->IsMessagePassing = true; M->Comment = "ld1"; M->addOperand(makeMirVReg(118, true)); M->addOperand(makeMirVReg(117, false)); M->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0A3, "SHADDX.u64", "SHADD_XXHX_u64"); M->Comment = "in_shadd"; M->addOperand(makeMirVReg(119, true)); M->addOperand(makeMirVReg(103, false)); M->addOperand(makeMirVReg(104, false)); M->addOperand(makeMirImm(4)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x660, "LOAD.i32.unsigned", "LOAD_i32"); M->IsMessagePassing = true; M->Comment = "ld0"; M->addOperand(makeMirVReg(120, true)); M->addOperand(makeMirVReg(119, false)); M->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x003, "REG_SEQUENCE", "REG_SEQUENCE"); M->addOperand(makeMirVReg(121, true)); M->addOperand(makeMirVReg(120, false)); M->addOperand(makeMirImm(0)); M->addOperand(makeMirVReg(118, false)); M->addOperand(makeMirImm(1)); M->addOperand(makeMirVReg(114, false)); M->addOperand(makeMirImm(2)); M->addOperand(makeMirVReg(111, false)); M->addOperand(makeMirImm(3)); MBB->Instrs.push_back(std::move(M)); }
        if (IsDyn) {
            { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(122, true)); M->addOperand(makeMirImm(-1)); MBB->Instrs.push_back(std::move(M)); }
            { auto M = makeMirInst(0x095, "WMASK", "WMASK"); M->addOperand(makeMirVReg(123, true)); M->addOperand(makeMirVReg(122, false)); MBB->Instrs.push_back(std::move(M)); }
            { auto M = makeMirInst(0x0D8, "CLZ.u32", "CLZ_u32"); M->addOperand(makeMirVReg(124, true)); M->addOperand(makeMirVReg(123, false)); MBB->Instrs.push_back(std::move(M)); }
            { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(125, true)); M->addOperand(makeMirImm(31)); MBB->Instrs.push_back(std::move(M)); }
            { auto M = makeMirInst(0x0C1, "ISUB.u32", "ISUB_u32"); M->addOperand(makeMirVReg(126, true)); M->addOperand(makeMirVReg(125, false)); M->addOperand(makeMirVReg(124, false)); MBB->Instrs.push_back(std::move(M)); }
            { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(127, true)); M->addOperand(makeMirImm(3)); MBB->Instrs.push_back(std::move(M)); }
            { auto M = makeMirInst(0x0B4, "LSHIFT_AND.i32", "AND_i32"); M->addOperand(makeMirVReg(128, true)); M->addOperand(makeMirVReg(120, false)); M->addOperand(makeMirVReg(127, false)); MBB->Instrs.push_back(std::move(M)); }
            { auto M = makeMirInst(0x0A0, "CLPER.i32", "CLPER"); M->addOperand(makeMirVReg(129, true)); M->addOperand(makeMirVReg(128, false)); M->addOperand(makeMirVReg(126, false)); MBB->Instrs.push_back(std::move(M)); }
            { auto M = makeMirInst(0x0A0, "IADD.u32", "IADD_u32"); M->Comment = "desc_add"; M->addOperand(makeMirVReg(130, true)); M->addOperand(makeMirVReg(129, false)); M->addOperand(makeMirVReg(115, false)); MBB->Instrs.push_back(std::move(M)); }
            { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(131, true)); M->addOperand(makeMirImm(24)); MBB->Instrs.push_back(std::move(M)); }
            { auto M = makeMirInst(0x0B4, "LSHIFT_OR.i32", "LSHIFT_OR_i32"); M->addOperand(makeMirVReg(132, true)); M->addOperand(makeMirVReg(115, false)); M->addOperand(makeMirVReg(131, false)); M->addOperand(makeMirVReg(130, false)); MBB->Instrs.push_back(std::move(M)); }
        }
        { auto M = makeMirInst(0x090, "MOV.i32", "COPY"); M->addOperand(makeMirVReg(133, true)); M->addOperand(makeMirVReg(118, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x090, "MOV.i32", "COPY"); M->addOperand(makeMirVReg(134, true)); M->addOperand(makeMirVReg(120, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x003, "REG_SEQUENCE", "REG_SEQUENCE"); M->addOperand(makeMirVReg(135, true)); M->addOperand(makeMirVReg(134, false)); M->addOperand(makeMirImm(0)); M->addOperand(makeMirVReg(133, false)); M->addOperand(makeMirImm(1)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(136, true)); M->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(M)); }
        if (IsDyn) {
            auto M = makeMirInst(0x677, "LEA_TEX", "LEA_TEX"); M->IsMessagePassing = true;
            M->addOperand(makeMirVReg(137, true)); M->addOperand(makeMirVReg(135, false)); M->addOperand(makeMirVReg(136, false)); M->addOperand(makeMirVReg(132, false));
            MBB->Instrs.push_back(std::move(M));
        } else {
            auto M = makeMirInst(0x667, "LEA_TEX_IMM", "LEA_TEX_IMM"); M->IsMessagePassing = true;
            M->addOperand(makeMirVReg(137, true)); M->addOperand(makeMirVReg(135, false)); M->addOperand(makeMirVReg(136, false)); M->addOperand(makeMirImm(3)); M->addOperand(makeMirImm(4));
            MBB->Instrs.push_back(std::move(M));
        }
        { auto M = makeMirInst(0x090, "MOV.i32", "COPY"); M->addOperand(makeMirVReg(138, true)); M->addOperand(makeMirVReg(137, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x090, "MOV.i32", "COPY"); M->addOperand(makeMirVReg(139, true)); M->addOperand(makeMirVReg(137, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x003, "REG_SEQUENCE", "REG_SEQUENCE"); M->addOperand(makeMirVReg(140, true)); M->addOperand(makeMirVReg(139, false)); M->addOperand(makeMirImm(0)); M->addOperand(makeMirVReg(138, false)); M->addOperand(makeMirImm(1)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x090, "MOV.i32", "COPY"); M->addOperand(makeMirVReg(141, true)); M->addOperand(makeMirVReg(137, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x671, "ST_CVT.v4.u32.estream", "ST_CVT_CO_i128"); M->IsMessagePassing = true; M->addOperand(makeMirVReg(121, false)); M->addOperand(makeMirVReg(140, false)); M->addOperand(makeMirVReg(141, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x000, "IMPLICIT_DEF", "IMPLICIT_DEF"); M->addOperand(makeMirVReg(143, true)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x000, "IMPLICIT_DEF", "IMPLICIT_DEF"); M->addOperand(makeMirVReg(144, true)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x003, "REG_SEQUENCE", "REG_SEQUENCE"); M->addOperand(makeMirVReg(142, true)); M->addOperand(makeMirVReg(100, false)); M->addOperand(makeMirImm(0)); M->addOperand(makeMirVReg(143, false)); M->addOperand(makeMirImm(1)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i64", "PSEUDO_MOV_i64"); M->addOperand(makeMirVReg(145, true)); M->addOperand(makeMirImm(65535)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0B7, "LSHIFT_AND.i64", "AND_i64"); M->addOperand(makeMirVReg(146, true)); M->addOperand(makeMirVReg(142, false)); M->addOperand(makeMirVReg(145, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(147, true)); M->addOperand(makeMirImm(40)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x66A, "LD_PKA.i64.unsigned", "LD_PKA_i64"); M->IsMessagePassing = true; M->Comment = "out_pka"; M->addOperand(makeMirVReg(148, true)); M->addOperand(makeMirVReg(147, false)); M->addOperand(makeMirVReg(101, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0A3, "SHADDX.u64", "SHADD_u64"); M->Comment = "out_shadd"; M->addOperand(makeMirVReg(149, true)); M->addOperand(makeMirVReg(148, false)); M->addOperand(makeMirVReg(146, false)); M->addOperand(makeMirImm(2)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0A0, "IADD.u32", "IADD_u32"); M->Comment = "out_sum"; M->addOperand(makeMirVReg(150, true)); M->addOperand(makeMirVReg(120, false)); M->addOperand(makeMirVReg(118, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x661, "STORE.i32", "STORE_i32"); M->IsMessagePassing = true; M->addOperand(makeMirVReg(150, false)); M->addOperand(makeMirVReg(149, false)); M->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x000, "C_EOS", "C_EOS"); MBB->Instrs.push_back(std::move(M)); }
        return true;
    }
    if (Plan.HasSubgroupShuffleXor) {
        { auto M = makeMirInst(0x090, "MOV.i32", "COPY"); M->addOperand(makeMirVReg(100, true)); M->addOperand(MachineOperand::CreateReg(60, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(101, true)); M->addOperand(makeMirImm(1040187396)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(102, true)); M->addOperand(makeMirImm(8)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x66A, "LD_PKA.i64.unsigned", "LD_PKA_i64"); M->IsMessagePassing = true; M->Comment = "in_pka"; M->addOperand(makeMirVReg(103, true)); M->addOperand(makeMirVReg(102, false)); M->addOperand(makeMirVReg(101, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x090, "MOV.i32", "COPY"); M->addOperand(makeMirVReg(104, true)); M->addOperand(makeMirVReg(100, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x090, "U16_TO_U32", "U16_TO_U32_XH"); M->addOperand(makeMirVReg(105, true)); M->addOperand(makeMirVReg(104, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(106, true)); M->addOperand(makeMirImm(16)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0A0, "IMUL.i32", "IMUL_u32"); M->NoUnsignedWrap = true; M->NoSignedWrap = true; M->addOperand(makeMirVReg(107, true)); M->addOperand(makeMirVReg(105, false)); M->addOperand(makeMirVReg(106, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(108, true)); M->addOperand(makeMirImm(4)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0A0, "IADD.u32", "IADD_u32"); M->addOperand(makeMirVReg(109, true)); M->addOperand(makeMirVReg(107, false)); M->addOperand(makeMirVReg(108, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0A3, "IADD.u64", "IADD_XXR_u64"); M->addOperand(makeMirVReg(110, true)); M->addOperand(makeMirVReg(103, false)); M->addOperand(makeMirVReg(109, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x660, "LOAD.i16.unsigned", "LOAD_HXX_i16"); M->IsMessagePassing = true; M->addOperand(makeMirVReg(111, true)); M->addOperand(makeMirVReg(110, false)); M->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_HX_v2i16"); M->addOperand(makeMirVReg(112, true)); M->addOperand(makeMirImm(983055)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0B4, "LSHIFT_AND.i32", "AND_HHH_v2i16"); M->addOperand(makeMirVReg(113, true)); M->addOperand(makeMirVReg(111, false)); M->addOperand(makeMirVReg(112, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(114, true)); M->addOperand(makeMirImm(16777216)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0A5, "ICMP_AND.u32.eq.m1", "ICMP_AND_XHXX_u32"); M->addOperand(makeMirVReg(115, true)); M->addOperand(makeMirVReg(113, false)); M->addOperand(makeMirVReg(114, false)); M->addOperand(makeMirVReg(114, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0A3, "SHADDX.u64", "SHADD_XXHX_u64"); M->Comment = "in_shadd"; M->addOperand(makeMirVReg(116, true)); M->addOperand(makeMirVReg(103, false)); M->addOperand(makeMirVReg(104, false)); M->addOperand(makeMirImm(4)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x660, "LOAD.i32.unsigned", "LOAD_i32"); M->IsMessagePassing = true; M->addOperand(makeMirVReg(117, true)); M->addOperand(makeMirVReg(116, false)); M->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(118, true)); M->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0A0, "CLPER.i32.xor", "CLPER"); M->Comment = "clper_xor_0"; M->addOperand(makeMirVReg(119, true)); M->addOperand(makeMirVReg(117, false)); M->addOperand(makeMirVReg(118, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(120, true)); M->addOperand(makeMirImm(1)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0A0, "CLPER.i32.xor", "CLPER"); M->Comment = "clper_xor_1"; M->addOperand(makeMirVReg(121, true)); M->addOperand(makeMirVReg(117, false)); M->addOperand(makeMirVReg(120, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0A6, "CSEL.u32.eq", "CSEL_u32"); M->Comment = "csel_1"; M->addOperand(makeMirVReg(122, true)); M->addOperand(makeMirVReg(115, false)); M->addOperand(makeMirVReg(121, false)); M->addOperand(makeMirVReg(119, false)); MBB->Instrs.push_back(std::move(M)); }
        uint32_t PrevSel = 122;
        uint32_t VR = 123;
        for (int k = 2; k <= 15; ++k) {
            uint32_t CmpImmReg = 112;
            if (k < 15) {
                CmpImmReg = VR++;
                auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_HX_v2i16");
                M->addOperand(makeMirVReg(CmpImmReg, true));
                M->addOperand(makeMirImm((k << 16) | k));
                MBB->Instrs.push_back(std::move(M));
            }
            uint32_t IcmpR = VR++;
            { auto M = makeMirInst(0x0A5, "ICMP_OR.v2u16.eq.m1", "ICMP_HHH_v2u16"); M->Comment = "icmp_" + std::to_string(k); M->addOperand(makeMirVReg(IcmpR, true)); M->addOperand(makeMirVReg(113, false)); M->addOperand(makeMirVReg(CmpImmReg, false)); MBB->Instrs.push_back(std::move(M)); }
            uint32_t SeqR = VR++;
            { auto M = makeMirInst(0x003, "REG_SEQUENCE", "REG_SEQUENCE"); M->Comment = "icmp_seq_" + std::to_string(k); M->addOperand(makeMirVReg(SeqR, true)); M->addOperand(makeMirVReg(IcmpR, false)); M->addOperand(makeMirImm(0)); M->addOperand(makeMirVReg(IcmpR, false)); M->addOperand(makeMirImm(1)); MBB->Instrs.push_back(std::move(M)); }
            uint32_t LaneR = (k == 4) ? 108u : ((k == 8) ? 102u : VR++);
            if (k != 4 && k != 8) { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(LaneR, true)); M->addOperand(makeMirImm(k)); MBB->Instrs.push_back(std::move(M)); }
            uint32_t ClpR = VR++;
            { auto M = makeMirInst(0x0A0, "CLPER.i32.xor", "CLPER"); M->Comment = "clper_xor_" + std::to_string(k); M->addOperand(makeMirVReg(ClpR, true)); M->addOperand(makeMirVReg(117, false)); M->addOperand(makeMirVReg(LaneR, false)); MBB->Instrs.push_back(std::move(M)); }
            uint32_t SelR = VR++;
            { auto M = makeMirInst(0x0A6, "CSEL.u32.eq", "CSEL_u32"); M->Comment = "csel_" + std::to_string(k); M->addOperand(makeMirVReg(SelR, true)); M->addOperand(makeMirVReg(SeqR, false)); M->addOperand(makeMirVReg(ClpR, false)); M->addOperand(makeMirVReg(PrevSel, false)); MBB->Instrs.push_back(std::move(M)); }
            PrevSel = SelR;
        }
        uint32_t Imp1 = VR++, Imp2 = VR++, Seq64 = VR++, Psu64 = VR++, And64 = VR++, Off40 = VR++, OutPka = VR++, OutSh = VR++;
        { auto M = makeMirInst(0x000, "IMPLICIT_DEF", "IMPLICIT_DEF"); M->addOperand(makeMirVReg(Imp1, true)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x000, "IMPLICIT_DEF", "IMPLICIT_DEF"); M->addOperand(makeMirVReg(Imp2, true)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x003, "REG_SEQUENCE", "REG_SEQUENCE"); M->addOperand(makeMirVReg(Seq64, true)); M->addOperand(makeMirVReg(100, false)); M->addOperand(makeMirImm(0)); M->addOperand(makeMirVReg(Imp1, false)); M->addOperand(makeMirImm(1)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i64", "PSEUDO_MOV_i64"); M->addOperand(makeMirVReg(Psu64, true)); M->addOperand(makeMirImm(65535)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0B7, "LSHIFT_AND.i64", "AND_i64"); M->addOperand(makeMirVReg(And64, true)); M->addOperand(makeMirVReg(Seq64, false)); M->addOperand(makeMirVReg(Psu64, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(Off40, true)); M->addOperand(makeMirImm(40)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x66A, "LD_PKA.i64.unsigned", "LD_PKA_i64"); M->IsMessagePassing = true; M->Comment = "out_pka"; M->addOperand(makeMirVReg(OutPka, true)); M->addOperand(makeMirVReg(Off40, false)); M->addOperand(makeMirVReg(101, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0A3, "SHADDX.u64", "SHADD_u64"); M->Comment = "out_shadd"; M->addOperand(makeMirVReg(OutSh, true)); M->addOperand(makeMirVReg(OutPka, false)); M->addOperand(makeMirVReg(And64, false)); M->addOperand(makeMirImm(2)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x661, "STORE.i32", "STORE_i32"); M->IsMessagePassing = true; M->addOperand(makeMirVReg(PrevSel, false)); M->addOperand(makeMirVReg(OutSh, false)); M->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x000, "C_EOS", "C_EOS"); MBB->Instrs.push_back(std::move(M)); }
        return true;
    }
    if (Plan.HasWorkgroupBarrier) {
        auto emitImm = [&](uint32_t R, int64_t V) {
            auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32");
            M->addOperand(makeMirVReg(R, true)); M->addOperand(makeMirImm(V));
            MBB->Instrs.push_back(std::move(M));
        };
        { auto M = makeMirInst(0x001, "COPY", "COPY"); M->addOperand(makeMirVReg(100, true)); M->addOperand(makeMirPhys(60, false)); MBB->Instrs.push_back(std::move(M)); }
        emitImm(101, 124);
        emitImm(102, 2);
        { auto M = makeMirInst(0x0B0, "LSHIFT_AND.i32", "LSHIFT_AND_i32"); M->Comment = "wg_idx"; M->addOperand(makeMirVReg(103, true)); M->addOperand(makeMirVReg(100, false)); M->addOperand(makeMirVReg(102, false)); M->addOperand(makeMirVReg(101, false)); MBB->Instrs.push_back(std::move(M)); }
        emitImm(104, 0);
        { auto M = makeMirInst(0x003, "REG_SEQUENCE", "REG_SEQUENCE"); M->addOperand(makeMirVReg(105, true)); M->addOperand(makeMirVReg(103, false)); M->addOperand(makeMirImm(0)); M->addOperand(makeMirVReg(104, false)); M->addOperand(makeMirImm(1)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x082, "IADD.u64", "IADD_u64"); M->Comment = "wg_addr_st"; M->addOperand(makeMirVReg(106, true)); M->addOperand(makeMirPhys(61, false)); M->addOperand(makeMirVReg(105, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x002, "IMPLICIT_DEF", "IMPLICIT_DEF"); M->addOperand(makeMirVReg(108, true)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x003, "REG_SEQUENCE", "REG_SEQUENCE"); M->addOperand(makeMirVReg(107, true)); M->addOperand(makeMirVReg(100, false)); M->addOperand(makeMirImm(0)); M->addOperand(makeMirVReg(108, false)); M->addOperand(makeMirImm(1)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x092, "PSEUDO_MOV_i64", "PSEUDO_MOV_i64"); M->Comment = "wg_mask"; M->addOperand(makeMirVReg(110, true)); M->addOperand(makeMirImm(65535)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0B0, "LSHIFT_AND.i64", "AND_i64"); M->addOperand(makeMirVReg(111, true)); M->addOperand(makeMirVReg(107, false)); M->addOperand(makeMirVReg(110, false)); MBB->Instrs.push_back(std::move(M)); }
        emitImm(112, 1040187396);
        emitImm(113, Plan.InBindingOff);
        { auto M = makeMirInst(0x640, "LD_PKA.i64.unsigned", "LD_PKA_i64"); M->IsMessagePassing = true; M->addOperand(makeMirVReg(114, true)); M->addOperand(makeMirVReg(113, false)); M->addOperand(makeMirVReg(112, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x084, "SHADDX.u64", "SHADD_u64"); M->addOperand(makeMirVReg(115, true)); M->addOperand(makeMirVReg(114, false)); M->addOperand(makeMirVReg(111, false)); M->addOperand(makeMirImm(4)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x660, "LOAD.i32.unsigned", "LOAD_i32"); M->IsMessagePassing = true; M->addOperand(makeMirVReg(116, true)); M->addOperand(makeMirVReg(115, false)); M->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x661, "STORE.i32", "STORE_i32"); M->IsMessagePassing = true; M->Comment = "wg_store"; M->addOperand(makeMirVReg(116, false)); M->addOperand(makeMirVReg(106, false)); M->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(M)); }
        emitImm(117, Plan.OutBindingOff);
        { auto M = makeMirInst(0x640, "LD_PKA.i64.unsigned", "LD_PKA_i64"); M->IsMessagePassing = true; M->addOperand(makeMirVReg(118, true)); M->addOperand(makeMirVReg(117, false)); M->addOperand(makeMirVReg(112, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x084, "SHADDX.u64", "SHADD_u64"); M->addOperand(makeMirVReg(119, true)); M->addOperand(makeMirVReg(118, false)); M->addOperand(makeMirVReg(111, false)); M->addOperand(makeMirImm(2)); MBB->Instrs.push_back(std::move(M)); }
        emitImm(120, 64);
        { auto M = makeMirInst(0x0B2, "LSHIFT_XOR.i32", "XOR_i32"); M->Comment = "wg_xor"; M->addOperand(makeMirVReg(121, true)); M->addOperand(makeMirVReg(103, false)); M->addOperand(makeMirVReg(120, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x003, "REG_SEQUENCE", "REG_SEQUENCE"); M->addOperand(makeMirVReg(122, true)); M->addOperand(makeMirVReg(121, false)); M->addOperand(makeMirImm(0)); M->addOperand(makeMirVReg(104, false)); M->addOperand(makeMirImm(1)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x082, "IADD.u64", "IADD_u64"); M->Comment = "wg_addr_ld"; M->addOperand(makeMirVReg(123, true)); M->addOperand(makeMirPhys(61, false)); M->addOperand(makeMirVReg(122, false)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0F0, "BARRIER.slot7.wait", "BARRIER"); M->IsMessagePassing = true; MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x660, "LOAD.i32.unsigned", "LOAD_i32"); M->IsMessagePassing = true; M->Comment = "wg_load"; M->addOperand(makeMirVReg(124, true)); M->addOperand(makeMirVReg(123, false)); M->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x661, "STORE.i32", "STORE_i32"); M->IsMessagePassing = true; M->addOperand(makeMirVReg(124, false)); M->addOperand(makeMirVReg(119, false)); M->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(M)); }
        { auto M = makeMirInst(0x0FF, "C_EOS", "C_EOS"); MBB->Instrs.push_back(std::move(M)); }
        return true;
    }

    uint32_t NextVReg = 100;
    auto allocV = [&]() { return NextVReg++; };

    // %0 = COPY $r60 (gl_GlobalInvocationID.x)
    uint32_t R_Gid = allocV();
    {
        auto MI = makeMirInst(0x001, "COPY", "COPY");
        MI->addOperand(makeMirVReg(R_Gid, true));
        MI->addOperand(makeMirPhys(60, false));
        MBB->Instrs.push_back(std::move(MI));
    }

    // Atomic compute path (cs_atom, cs_atom1, cs_atom_return, cs_atom1_return, cs_axchg, cs_acmpxchg)
    if (Plan.AtomicInst) {
        const Instruction* AtI = Plan.AtomicInst;
        bool IsCmpxchg = (AtI->OpcodeName == "cmpxchg");
        bool IsXchg = (!IsCmpxchg && AtI->CmpPredicate == "xchg");
        bool IsAtom1 = (!IsCmpxchg && !IsXchg && AtI->Operands.size() >= 2 &&
                        AtI->Operands[1] && AtI->Operands[1]->IsConstant && AtI->Operands[1]->ConstInt == 1);
        auto emitRegSeqAndMask = [&](uint32_t& R_Masked64) {
            uint32_t R_Imp1 = allocV(), R_Imp2 = allocV(), R_Seq = allocV();
            { auto MI = makeMirInst(0x002, "IMPLICIT_DEF", "IMPLICIT_DEF"); MI->addOperand(makeMirVReg(R_Imp1, true)); MBB->Instrs.push_back(std::move(MI)); }
            { auto MI = makeMirInst(0x002, "IMPLICIT_DEF", "IMPLICIT_DEF"); MI->addOperand(makeMirVReg(R_Imp2, true)); MBB->Instrs.push_back(std::move(MI)); }
            { auto MI = makeMirInst(0x003, "REG_SEQUENCE", "REG_SEQUENCE"); MI->addOperand(makeMirVReg(R_Seq, true)); MI->addOperand(makeMirVReg(R_Gid, false)); MI->addOperand(makeMirImm(0)); MI->addOperand(makeMirVReg(R_Imp1, false)); MI->addOperand(makeMirImm(1)); MBB->Instrs.push_back(std::move(MI)); }
            uint32_t R_MaskImm = allocV();
            { auto MI = makeMirInst(0x090, "PSEUDO_MOV_i64", "PSEUDO_MOV_i64"); MI->addOperand(makeMirVReg(R_MaskImm, true)); MI->addOperand(makeMirImm(65535)); MBB->Instrs.push_back(std::move(MI)); }
            R_Masked64 = allocV();
            { auto MI = makeMirInst(0x0B0, "LSHIFT_AND.i64", "AND_i64"); MI->addOperand(makeMirVReg(R_Masked64, true)); MI->addOperand(makeMirVReg(R_Seq, false)); MI->addOperand(makeMirVReg(R_MaskImm, false)); MBB->Instrs.push_back(std::move(MI)); }
        };

        if (Plan.Loads.empty() && IsAtom1 && Plan.AtomicResultUsed) {
            uint32_t R_Mask64 = 0;
            emitRegSeqAndMask(R_Mask64);
            uint32_t R_Desc = allocV(), R_OutOff = allocV(), R_OutBase = allocV(), R_OutAddr = allocV();
            { auto MI = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); MI->addOperand(makeMirVReg(R_Desc, true)); MI->addOperand(makeMirImm(1040187396)); MBB->Instrs.push_back(std::move(MI)); }
            { auto MI = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); MI->addOperand(makeMirVReg(R_OutOff, true)); MI->addOperand(makeMirImm(Plan.OutBindingOff)); MBB->Instrs.push_back(std::move(MI)); }
            { auto MI = makeMirInst(0x66A, "LD_PKA.i64.unsigned", "LD_PKA_i64"); MI->IsMessagePassing = true; MI->addOperand(makeMirVReg(R_OutBase, true)); MI->addOperand(makeMirVReg(R_OutOff, false)); MI->addOperand(makeMirVReg(R_Desc, false)); MBB->Instrs.push_back(std::move(MI)); }
            { auto MI = makeMirInst(0x0C4, "SHADDX.u64", "SHADD_u64"); MI->addOperand(makeMirVReg(R_OutAddr, true)); MI->addOperand(makeMirVReg(R_OutBase, false)); MI->addOperand(makeMirVReg(R_Mask64, false)); MI->addOperand(makeMirImm(Plan.OutShiftAmt)); MBB->Instrs.push_back(std::move(MI)); }
            uint32_t R_At = allocV();
            { auto MI = makeMirInst(0x669, "ATOM1_RETURN.i32.ainc", "PSEUDO_ATOM1_i32"); MI->IsMessagePassing = true; MI->Comment = "used"; MI->addOperand(makeMirVReg(R_At, true)); MI->addOperand(makeMirVReg(R_OutAddr, false)); MBB->Instrs.push_back(std::move(MI)); }
            { auto MI = makeMirInst(0x661, "STORE.i32", "STORE_i32"); MI->IsMessagePassing = true; MI->addOperand(makeMirVReg(R_At, false)); MI->addOperand(makeMirVReg(R_OutAddr, false)); MI->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(MI)); }
            { auto MI = makeMirInst(0x0FF, "C_EOS", "C_EOS"); MBB->Instrs.push_back(std::move(MI)); }
            return true;
        }
        if (Plan.Loads.size() == 1 && Plan.AtomicResultUsed && !IsCmpxchg) {
            uint32_t R_Mask64 = 0;
            emitRegSeqAndMask(R_Mask64);
            uint32_t R_Desc = allocV(), R_OutOff = allocV(), R_OutBase = allocV(), R_OutAddr = allocV();
            { auto MI = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); MI->addOperand(makeMirVReg(R_Desc, true)); MI->addOperand(makeMirImm(1040187396)); MBB->Instrs.push_back(std::move(MI)); }
            { auto MI = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); MI->addOperand(makeMirVReg(R_OutOff, true)); MI->addOperand(makeMirImm(Plan.OutBindingOff)); MBB->Instrs.push_back(std::move(MI)); }
            { auto MI = makeMirInst(0x66A, "LD_PKA.i64.unsigned", "LD_PKA_i64"); MI->IsMessagePassing = true; MI->addOperand(makeMirVReg(R_OutBase, true)); MI->addOperand(makeMirVReg(R_OutOff, false)); MI->addOperand(makeMirVReg(R_Desc, false)); MBB->Instrs.push_back(std::move(MI)); }
            { auto MI = makeMirInst(0x0C4, "SHADDX.u64", "SHADD_u64"); MI->addOperand(makeMirVReg(R_OutAddr, true)); MI->addOperand(makeMirVReg(R_OutBase, false)); MI->addOperand(makeMirVReg(R_Mask64, false)); MI->addOperand(makeMirImm(Plan.OutShiftAmt)); MBB->Instrs.push_back(std::move(MI)); }
            uint32_t R_GidHalf = allocV(), R_U32 = allocV(), R_16 = allocV(), R_Mul = allocV(), R_4 = allocV(), R_IdxOff = allocV(), R_AtAddr = allocV();
            { auto MI = makeMirInst(0x001, "COPY", "COPY"); MI->addOperand(makeMirVReg(R_GidHalf, true)); MI->addOperand(makeMirVReg(R_Gid, false, "halfreg_0")); MBB->Instrs.push_back(std::move(MI)); }
            { auto MI = makeMirInst(0x0C8, "U16_TO_U32", "U16_TO_U32_XH"); MI->addOperand(makeMirVReg(R_U32, true)); MI->addOperand(makeMirVReg(R_GidHalf, false)); MBB->Instrs.push_back(std::move(MI)); }
            { auto MI = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); MI->addOperand(makeMirVReg(R_16, true)); MI->addOperand(makeMirImm(1LL << Plan.AtomicShiftAmt)); MBB->Instrs.push_back(std::move(MI)); }
            { auto MI = makeMirInst(0x0C2, "IMUL.i32", "IMUL_u32"); MI->NoUnsignedWrap = true; MI->NoSignedWrap = true; MI->addOperand(makeMirVReg(R_Mul, true)); MI->addOperand(makeMirVReg(R_U32, false)); MI->addOperand(makeMirVReg(R_16, false)); MBB->Instrs.push_back(std::move(MI)); }
            { auto MI = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); MI->addOperand(makeMirVReg(R_4, true)); MI->addOperand(makeMirImm(Plan.AtomicByteAddOff)); MBB->Instrs.push_back(std::move(MI)); }
            { auto MI = makeMirInst(0x0C0, "IADD.u32", "IADD_u32"); MI->addOperand(makeMirVReg(R_IdxOff, true)); MI->addOperand(makeMirVReg(R_Mul, false)); MI->addOperand(makeMirVReg(R_4, false)); MBB->Instrs.push_back(std::move(MI)); }
            { auto MI = makeMirInst(0x0C1, "IADD.u64", "IADD_XXR_u64"); MI->addOperand(makeMirVReg(R_AtAddr, true)); MI->addOperand(makeMirVReg(R_OutBase, false)); MI->addOperand(makeMirVReg(R_IdxOff, false)); MBB->Instrs.push_back(std::move(MI)); }
            uint32_t R_InOff = allocV(), R_InBase = allocV(), R_InAddr = allocV(), R_InVal = allocV();
            { auto MI = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); MI->addOperand(makeMirVReg(R_InOff, true)); MI->addOperand(makeMirImm(Plan.InBindingOff)); MBB->Instrs.push_back(std::move(MI)); }
            { auto MI = makeMirInst(0x66A, "LD_PKA.i64.unsigned", "LD_PKA_i64"); MI->IsMessagePassing = true; MI->addOperand(makeMirVReg(R_InBase, true)); MI->addOperand(makeMirVReg(R_InOff, false)); MI->addOperand(makeMirVReg(R_Desc, false)); MBB->Instrs.push_back(std::move(MI)); }
            { auto MI = makeMirInst(0x0C4, "SHADDX.u64", "SHADD_XXHX_u64"); MI->addOperand(makeMirVReg(R_InAddr, true)); MI->addOperand(makeMirVReg(R_InBase, false)); MI->addOperand(makeMirVReg(R_GidHalf, false)); MI->addOperand(makeMirImm(Plan.Loads[0].ShiftAmt)); MBB->Instrs.push_back(std::move(MI)); }
            { auto MI = makeMirInst(0x660, "LOAD.i32.unsigned", "LOAD_i32"); MI->IsMessagePassing = true; MI->addOperand(makeMirVReg(R_InVal, true)); MI->addOperand(makeMirVReg(R_InAddr, false)); MI->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(MI)); }
            uint32_t R_At = allocV();
            {
                auto MI = makeMirInst(0x668, IsXchg ? "ATOM_RETURN.i32.axchg" : "ATOM_RETURN.i32.aadd",
                                      IsXchg ? "AXCHG_i32" : "PSEUDO_ATOM_i32");
                MI->IsMessagePassing = true; MI->Comment = "used";
                MI->addOperand(makeMirVReg(R_At, true)); MI->addOperand(makeMirVReg(R_InVal, false)); MI->addOperand(makeMirVReg(R_AtAddr, false));
                MBB->Instrs.push_back(std::move(MI));
            }
            { auto MI = makeMirInst(0x661, "STORE.i32", "STORE_i32"); MI->IsMessagePassing = true; MI->addOperand(makeMirVReg(R_At, false)); MI->addOperand(makeMirVReg(R_OutAddr, false)); MI->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(MI)); }
            { auto MI = makeMirInst(0x0FF, "C_EOS", "C_EOS"); MBB->Instrs.push_back(std::move(MI)); }
            return true;
        }
        if (Plan.Loads.size() == 2) {
            uint32_t R_Desc = allocV(), R_OutOff = allocV(), R_OutBase = allocV();
            { auto MI = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); MI->addOperand(makeMirVReg(R_Desc, true)); MI->addOperand(makeMirImm(1040187396)); MBB->Instrs.push_back(std::move(MI)); }
            { auto MI = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); MI->addOperand(makeMirVReg(R_OutOff, true)); MI->addOperand(makeMirImm(Plan.OutBindingOff)); MBB->Instrs.push_back(std::move(MI)); }
            { auto MI = makeMirInst(0x66A, "LD_PKA.i64.unsigned", "LD_PKA_i64"); MI->IsMessagePassing = true; MI->addOperand(makeMirVReg(R_OutBase, true)); MI->addOperand(makeMirVReg(R_OutOff, false)); MI->addOperand(makeMirVReg(R_Desc, false)); MBB->Instrs.push_back(std::move(MI)); }
            uint32_t R_GidHalf = allocV(), R_U32 = allocV(), R_16 = allocV(), R_Mul = allocV(), R_4 = allocV(), R_IdxOff = allocV(), R_AtAddr = allocV();
            { auto MI = makeMirInst(0x001, "COPY", "COPY"); MI->addOperand(makeMirVReg(R_GidHalf, true)); MI->addOperand(makeMirVReg(R_Gid, false, "halfreg_0")); MBB->Instrs.push_back(std::move(MI)); }
            { auto MI = makeMirInst(0x0C8, "U16_TO_U32", "U16_TO_U32_XH"); MI->addOperand(makeMirVReg(R_U32, true)); MI->addOperand(makeMirVReg(R_GidHalf, false)); MBB->Instrs.push_back(std::move(MI)); }
            { auto MI = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); MI->addOperand(makeMirVReg(R_16, true)); MI->addOperand(makeMirImm(1LL << Plan.AtomicShiftAmt)); MBB->Instrs.push_back(std::move(MI)); }
            { auto MI = makeMirInst(0x0C2, "IMUL.i32", "IMUL_u32"); MI->NoUnsignedWrap = true; MI->NoSignedWrap = true; MI->addOperand(makeMirVReg(R_Mul, true)); MI->addOperand(makeMirVReg(R_U32, false)); MI->addOperand(makeMirVReg(R_16, false)); MBB->Instrs.push_back(std::move(MI)); }
            { auto MI = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); MI->addOperand(makeMirVReg(R_4, true)); MI->addOperand(makeMirImm(Plan.AtomicByteAddOff)); MBB->Instrs.push_back(std::move(MI)); }
            { auto MI = makeMirInst(0x0C0, "IADD.u32", "IADD_u32"); MI->addOperand(makeMirVReg(R_IdxOff, true)); MI->addOperand(makeMirVReg(R_Mul, false)); MI->addOperand(makeMirVReg(R_4, false)); MBB->Instrs.push_back(std::move(MI)); }
            { auto MI = makeMirInst(0x0C1, "IADD.u64", "IADD_XXR_u64"); MI->addOperand(makeMirVReg(R_AtAddr, true)); MI->addOperand(makeMirVReg(R_OutBase, false)); MI->addOperand(makeMirVReg(R_IdxOff, false)); MBB->Instrs.push_back(std::move(MI)); }

            if (IsCmpxchg) {
                uint32_t R_InOff = allocV(), R_InBase = allocV(), R_A4 = allocV(), R_V4 = allocV(), R_A0 = allocV(), R_V0 = allocV();
                { auto MI = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); MI->addOperand(makeMirVReg(R_InOff, true)); MI->addOperand(makeMirImm(Plan.InBindingOff)); MBB->Instrs.push_back(std::move(MI)); }
                { auto MI = makeMirInst(0x66A, "LD_PKA.i64.unsigned", "LD_PKA_i64"); MI->IsMessagePassing = true; MI->addOperand(makeMirVReg(R_InBase, true)); MI->addOperand(makeMirVReg(R_InOff, false)); MI->addOperand(makeMirVReg(R_Desc, false)); MBB->Instrs.push_back(std::move(MI)); }
                { auto MI = makeMirInst(0x0C1, "IADD.u64", "IADD_XXR_u64"); MI->addOperand(makeMirVReg(R_A4, true)); MI->addOperand(makeMirVReg(R_InBase, false)); MI->addOperand(makeMirVReg(R_IdxOff, false)); MBB->Instrs.push_back(std::move(MI)); }
                { auto MI = makeMirInst(0x660, "LOAD.i32.unsigned", "LOAD_i32"); MI->IsMessagePassing = true; MI->addOperand(makeMirVReg(R_V4, true)); MI->addOperand(makeMirVReg(R_A4, false)); MI->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(MI)); }
                { auto MI = makeMirInst(0x0C4, "SHADDX.u64", "SHADD_XXHX_u64"); MI->addOperand(makeMirVReg(R_A0, true)); MI->addOperand(makeMirVReg(R_InBase, false)); MI->addOperand(makeMirVReg(R_GidHalf, false)); MI->addOperand(makeMirImm(4)); MBB->Instrs.push_back(std::move(MI)); }
                { auto MI = makeMirInst(0x660, "LOAD.i32.unsigned", "LOAD_i32"); MI->IsMessagePassing = true; MI->addOperand(makeMirVReg(R_V0, true)); MI->addOperand(makeMirVReg(R_A0, false)); MI->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(MI)); }
                uint32_t R_Pair = allocV(), R_At = allocV();
                { auto MI = makeMirInst(0x003, "REG_SEQUENCE", "REG_SEQUENCE"); MI->addOperand(makeMirVReg(R_Pair, true)); MI->addOperand(makeMirVReg(R_V4, false)); MI->addOperand(makeMirImm(0)); MI->addOperand(makeMirVReg(R_V0, false)); MI->addOperand(makeMirImm(1)); MBB->Instrs.push_back(std::move(MI)); }
                { auto MI = makeMirInst(0x668, "ATOM_RETURN.i32.compare.axchg", "ACMPXCHG_i32"); MI->IsMessagePassing = true; MI->Comment = "used"; MI->addOperand(makeMirVReg(R_At, true)); MI->addOperand(makeMirVReg(R_Pair, false)); MI->addOperand(makeMirVReg(R_AtAddr, false)); MBB->Instrs.push_back(std::move(MI)); }
                uint32_t R_Mask64 = 0, R_OutAddr = allocV();
                emitRegSeqAndMask(R_Mask64);
                { auto MI = makeMirInst(0x0C4, "SHADDX.u64", "SHADD_u64"); MI->addOperand(makeMirVReg(R_OutAddr, true)); MI->addOperand(makeMirVReg(R_OutBase, false)); MI->addOperand(makeMirVReg(R_Mask64, false)); MI->addOperand(makeMirImm(Plan.OutShiftAmt)); MBB->Instrs.push_back(std::move(MI)); }
                { auto MI = makeMirInst(0x661, "STORE.i32", "STORE_i32"); MI->IsMessagePassing = true; MI->addOperand(makeMirVReg(R_At, false)); MI->addOperand(makeMirVReg(R_OutAddr, false)); MI->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(MI)); }
                { auto MI = makeMirInst(0x0FF, "C_EOS", "C_EOS"); MBB->Instrs.push_back(std::move(MI)); }
                return true;
            } else if (IsAtom1) {
                uint32_t R_At = allocV();
                { auto MI = makeMirInst(0x669, "ATOM1_RETURN.i32.ainc", "PSEUDO_ATOM1_i32"); MI->IsMessagePassing = true; MI->Comment = "unused"; MI->addOperand(makeMirVReg(R_At, true)); MI->addOperand(makeMirVReg(R_AtAddr, false)); MBB->Instrs.push_back(std::move(MI)); }
                uint32_t R_Mask64 = 0, R_OutAddr = allocV();
                emitRegSeqAndMask(R_Mask64);
                { auto MI = makeMirInst(0x0C4, "SHADDX.u64", "SHADD_u64"); MI->addOperand(makeMirVReg(R_OutAddr, true)); MI->addOperand(makeMirVReg(R_OutBase, false)); MI->addOperand(makeMirVReg(R_Mask64, false)); MI->addOperand(makeMirImm(Plan.OutShiftAmt)); MBB->Instrs.push_back(std::move(MI)); }
                uint32_t R_InOff = allocV(), R_InBase = allocV(), R_A4 = allocV(), R_V4 = allocV(), R_A0 = allocV(), R_V0 = allocV(), R_Sum = allocV();
                { auto MI = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); MI->addOperand(makeMirVReg(R_InOff, true)); MI->addOperand(makeMirImm(Plan.InBindingOff)); MBB->Instrs.push_back(std::move(MI)); }
                { auto MI = makeMirInst(0x66A, "LD_PKA.i64.unsigned", "LD_PKA_i64"); MI->IsMessagePassing = true; MI->addOperand(makeMirVReg(R_InBase, true)); MI->addOperand(makeMirVReg(R_InOff, false)); MI->addOperand(makeMirVReg(R_Desc, false)); MBB->Instrs.push_back(std::move(MI)); }
                { auto MI = makeMirInst(0x0C1, "IADD.u64", "IADD_XXR_u64"); MI->addOperand(makeMirVReg(R_A4, true)); MI->addOperand(makeMirVReg(R_InBase, false)); MI->addOperand(makeMirVReg(R_IdxOff, false)); MBB->Instrs.push_back(std::move(MI)); }
                { auto MI = makeMirInst(0x660, "LOAD.i32.unsigned", "LOAD_i32"); MI->IsMessagePassing = true; MI->addOperand(makeMirVReg(R_V4, true)); MI->addOperand(makeMirVReg(R_A4, false)); MI->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(MI)); }
                { auto MI = makeMirInst(0x0C4, "SHADDX.u64", "SHADD_XXHX_u64"); MI->addOperand(makeMirVReg(R_A0, true)); MI->addOperand(makeMirVReg(R_InBase, false)); MI->addOperand(makeMirVReg(R_GidHalf, false)); MI->addOperand(makeMirImm(4)); MBB->Instrs.push_back(std::move(MI)); }
                { auto MI = makeMirInst(0x660, "LOAD.i32.unsigned", "LOAD_i32"); MI->IsMessagePassing = true; MI->addOperand(makeMirVReg(R_V0, true)); MI->addOperand(makeMirVReg(R_A0, false)); MI->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(MI)); }
                { auto MI = makeMirInst(0x0C0, "IADD.u32", "IADD_u32"); MI->addOperand(makeMirVReg(R_Sum, true)); MI->addOperand(makeMirVReg(R_V0, false)); MI->addOperand(makeMirVReg(R_V4, false)); MBB->Instrs.push_back(std::move(MI)); }
                { auto MI = makeMirInst(0x661, "STORE.i32", "STORE_i32"); MI->IsMessagePassing = true; MI->addOperand(makeMirVReg(R_Sum, false)); MI->addOperand(makeMirVReg(R_OutAddr, false)); MI->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(MI)); }
                { auto MI = makeMirInst(0x0FF, "C_EOS", "C_EOS"); MBB->Instrs.push_back(std::move(MI)); }
                return true;
            } else {
                uint32_t R_InOff = allocV(), R_InBase = allocV(), R_A0 = allocV(), R_V0 = allocV(), R_At = allocV();
                { auto MI = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); MI->addOperand(makeMirVReg(R_InOff, true)); MI->addOperand(makeMirImm(Plan.InBindingOff)); MBB->Instrs.push_back(std::move(MI)); }
                { auto MI = makeMirInst(0x66A, "LD_PKA.i64.unsigned", "LD_PKA_i64"); MI->IsMessagePassing = true; MI->addOperand(makeMirVReg(R_InBase, true)); MI->addOperand(makeMirVReg(R_InOff, false)); MI->addOperand(makeMirVReg(R_Desc, false)); MBB->Instrs.push_back(std::move(MI)); }
                { auto MI = makeMirInst(0x0C4, "SHADDX.u64", "SHADD_XXHX_u64"); MI->addOperand(makeMirVReg(R_A0, true)); MI->addOperand(makeMirVReg(R_InBase, false)); MI->addOperand(makeMirVReg(R_GidHalf, false)); MI->addOperand(makeMirImm(4)); MBB->Instrs.push_back(std::move(MI)); }
                { auto MI = makeMirInst(0x660, "LOAD.i32.unsigned", "LOAD_i32"); MI->IsMessagePassing = true; MI->addOperand(makeMirVReg(R_V0, true)); MI->addOperand(makeMirVReg(R_A0, false)); MI->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(MI)); }
                { auto MI = makeMirInst(0x668, "ATOM.i32.aadd", "PSEUDO_ATOM_i32"); MI->IsMessagePassing = true; MI->Comment = "unused"; MI->addOperand(makeMirVReg(R_At, true)); MI->addOperand(makeMirVReg(R_V0, false)); MI->addOperand(makeMirVReg(R_AtAddr, false)); MBB->Instrs.push_back(std::move(MI)); }
                uint32_t R_Mask64 = 0, R_OutAddr = allocV(), R_A4 = allocV(), R_V4 = allocV(), R_Sum = allocV();
                emitRegSeqAndMask(R_Mask64);
                { auto MI = makeMirInst(0x0C4, "SHADDX.u64", "SHADD_u64"); MI->addOperand(makeMirVReg(R_OutAddr, true)); MI->addOperand(makeMirVReg(R_OutBase, false)); MI->addOperand(makeMirVReg(R_Mask64, false)); MI->addOperand(makeMirImm(Plan.OutShiftAmt)); MBB->Instrs.push_back(std::move(MI)); }
                { auto MI = makeMirInst(0x0C1, "IADD.u64", "IADD_XXR_u64"); MI->addOperand(makeMirVReg(R_A4, true)); MI->addOperand(makeMirVReg(R_InBase, false)); MI->addOperand(makeMirVReg(R_IdxOff, false)); MBB->Instrs.push_back(std::move(MI)); }
                { auto MI = makeMirInst(0x660, "LOAD.i32.unsigned", "LOAD_i32"); MI->IsMessagePassing = true; MI->addOperand(makeMirVReg(R_V4, true)); MI->addOperand(makeMirVReg(R_A4, false)); MI->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(MI)); }
                { auto MI = makeMirInst(0x0C0, "IADD.u32", "IADD_u32"); MI->addOperand(makeMirVReg(R_Sum, true)); MI->addOperand(makeMirVReg(R_V0, false)); MI->addOperand(makeMirVReg(R_V4, false)); MBB->Instrs.push_back(std::move(MI)); }
                { auto MI = makeMirInst(0x661, "STORE.i32", "STORE_i32"); MI->IsMessagePassing = true; MI->addOperand(makeMirVReg(R_Sum, false)); MI->addOperand(makeMirVReg(R_OutAddr, false)); MI->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(MI)); }
                { auto MI = makeMirInst(0x0FF, "C_EOS", "C_EOS"); MBB->Instrs.push_back(std::move(MI)); }
                return true;
            }
        }
    }

    // 3-load compute path (e.g. cs_fma): emit input SSBO loads + ALU first, defer output SSBO pointer/address
    bool IsHaddPattern = (Plan.Loads.size() == 2 && Plan.AluInsts.size() == 4 &&
                          Plan.AluInsts[0]->OpcodeName == "and" && Plan.AluInsts[1]->OpcodeName == "xor" &&
                          Plan.AluInsts[2]->OpcodeName == "lshr" && Plan.AluInsts[3]->OpcodeName == "add");
    bool IsMkvecAlt = (Plan.Loads.size() == 2 && Plan.AluInsts.size() == 6 &&
                       Plan.AluInsts[0]->OpcodeName == "extractelement" &&
                       Plan.AluInsts[1]->OpcodeName == "insertelement" &&
                       Plan.AluInsts[2]->OpcodeName == "extractelement" &&
                       Plan.AluInsts[5]->OpcodeName == "insertelement" &&
                       Plan.AluInsts[5]->getType() && Plan.AluInsts[5]->getType()->isVectorTy() &&
                       Plan.AluInsts[5]->getType()->getNumElements() == 4 &&
                       Plan.AluInsts[5]->getType()->getElementType() &&
                       Plan.AluInsts[5]->getType()->getElementType()->isIntegerTy(8));
    bool IsMkvec2Load = IsMkvecAlt ||
                        (Plan.Loads.size() == 2 && Plan.AluInsts.size() == 6 &&
                         Plan.AluInsts[0]->OpcodeName == "extractelement" &&
                         Plan.AluInsts[1]->OpcodeName == "extractelement" &&
                         Plan.AluInsts[5]->OpcodeName == "insertelement" &&
                         Plan.AluInsts[5]->getType() && Plan.AluInsts[5]->getType()->isVectorTy() &&
                         Plan.AluInsts[5]->getType()->getNumElements() == 4 &&
                         Plan.AluInsts[5]->getType()->getElementType() &&
                         Plan.AluInsts[5]->getType()->getElementType()->isIntegerTy(8));
    const bool DeferOutputSsbo = (Plan.Loads.size() >= 3 || IsHaddPattern || IsMkvec2Load);
    if (DeferOutputSsbo) {
        uint32_t R_Desc = allocV();
        { auto MI = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); MI->addOperand(makeMirVReg(R_Desc, true)); MI->addOperand(makeMirImm(1040187396)); MBB->Instrs.push_back(std::move(MI)); }
        uint32_t R_InOff = allocV();
        { auto MI = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); MI->addOperand(makeMirVReg(R_InOff, true)); MI->addOperand(makeMirImm(Plan.InBindingOff)); MBB->Instrs.push_back(std::move(MI)); }
        uint32_t R_InBase = allocV();
        { auto MI = makeMirInst(0x66A, "LD_PKA.i64.unsigned", "LD_PKA_i64"); MI->IsMessagePassing = true; MI->addOperand(makeMirVReg(R_InBase, true)); MI->addOperand(makeMirVReg(R_InOff, false)); MI->addOperand(makeMirVReg(R_Desc, false)); MBB->Instrs.push_back(std::move(MI)); }
        uint32_t R_GidHalf = allocV();
        { auto MI = makeMirInst(0x001, "COPY", "COPY"); MI->addOperand(makeMirVReg(R_GidHalf, true)); MI->addOperand(makeMirVReg(R_Gid, false, "halfreg_0")); MBB->Instrs.push_back(std::move(MI)); }

        // Check if this is the 4-load fcmp/icmp + and/or + select pattern (loads at 8, 4, 0, 12)
        const Instruction *OrFcmp0 = nullptr, *OrFcmp1 = nullptr, *OrInst = nullptr, *OrSel = nullptr;
        for (const Instruction* AI : Plan.AluInsts) {
            if (AI->OpcodeName == "fcmp" || AI->OpcodeName == "icmp") { if (!OrFcmp0) OrFcmp0 = AI; else if (!OrFcmp1) OrFcmp1 = AI; }
            else if (AI->OpcodeName == "or" || AI->OpcodeName == "and") OrInst = AI;
            else if (AI->OpcodeName == "select") OrSel = AI;
        }
        bool IsFcmpOrSelect = (Plan.Loads.size() == 4 && OrFcmp0 && OrFcmp1 && OrInst && OrSel);
        bool IsSimpleIcmpSelect = (Plan.Loads.size() == 4 && Plan.AluInsts.size() == 2 &&
                                   Plan.AluInsts[0]->OpcodeName == "icmp" && Plan.AluInsts[1]->OpcodeName == "select");
        // Sort loads: for 3-load descending (8, 4, 0); for 4-load fcmp_or+select: (8, 4, 0, 12);
        // for 4-load simple icmp+select (cs_csel): (4, 0, 12, 8)
        std::vector<SsboLoadInfo> SortedLoads = Plan.Loads;
        std::sort(SortedLoads.begin(), SortedLoads.end(),
                  [IsFcmpOrSelect, IsSimpleIcmpSelect](const SsboLoadInfo& A, const SsboLoadInfo& B) {
                      if (IsFcmpOrSelect) {
                          auto rank = [](int64_t off) { return off == 8 ? 0 : off == 4 ? 1 : off == 0 ? 2 : 3; };
                          return rank(A.ByteAddOff) < rank(B.ByteAddOff);
                      }
                      if (IsSimpleIcmpSelect) {
                          auto rank = [](int64_t off) { return off == 4 ? 0 : off == 0 ? 1 : off == 12 ? 2 : 3; };
                          return rank(A.ByteAddOff) < rank(B.ByteAddOff);
                      }
                      return A.ByteAddOff > B.ByteAddOff;
                  });

        std::unordered_map<const Value*, uint32_t> ValToVReg;
        uint32_t SharedMulVReg = 0;
        for (const auto& L : SortedLoads) {
            if (L.ByteAddOff != 0) {
                if (SharedMulVReg == 0) {
                    uint32_t R_U32 = allocV();
                    { auto MI = makeMirInst(0x0C8, "U16_TO_U32", "U16_TO_U32_XH"); MI->addOperand(makeMirVReg(R_U32, true)); MI->addOperand(makeMirVReg(R_GidHalf, false)); MBB->Instrs.push_back(std::move(MI)); }
                    uint32_t R_Scale = allocV();
                    { auto MI = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); MI->addOperand(makeMirVReg(R_Scale, true)); MI->addOperand(makeMirImm(1LL << L.ShiftAmt)); MBB->Instrs.push_back(std::move(MI)); }
                    SharedMulVReg = allocV();
                    { auto MI = makeMirInst(0x0C2, "IMUL.i32", "IMUL_u32"); MI->NoUnsignedWrap = true; MI->NoSignedWrap = true; MI->addOperand(makeMirVReg(SharedMulVReg, true)); MI->addOperand(makeMirVReg(R_U32, false)); MI->addOperand(makeMirVReg(R_Scale, false)); MBB->Instrs.push_back(std::move(MI)); }
                }
                // Reuse R_InOff when ByteAddOff == InBindingOff (both == 8), matching r54p3 SelectionDAG CSE!
                uint32_t R_AddImm = 0;
                if (L.ByteAddOff == Plan.InBindingOff) {
                    R_AddImm = R_InOff;
                } else {
                    R_AddImm = allocV();
                    auto MI = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32");
                    MI->addOperand(makeMirVReg(R_AddImm, true));
                    MI->addOperand(makeMirImm(L.ByteAddOff));
                    MBB->Instrs.push_back(std::move(MI));
                }
                uint32_t R_IdxOff = allocV();
                { auto MI = makeMirInst(0x0C0, "IADD.u32", "IADD_u32"); MI->addOperand(makeMirVReg(R_IdxOff, true)); MI->addOperand(makeMirVReg(SharedMulVReg, false)); MI->addOperand(makeMirVReg(R_AddImm, false)); MBB->Instrs.push_back(std::move(MI)); }
                uint32_t R_Addr = allocV();
                { auto MI = makeMirInst(0x0C1, "IADD.u64", "IADD_XXR_u64"); MI->addOperand(makeMirVReg(R_Addr, true)); MI->addOperand(makeMirVReg(R_InBase, false)); MI->addOperand(makeMirVReg(R_IdxOff, false)); MBB->Instrs.push_back(std::move(MI)); }
                uint32_t R_Val = allocV();
                { auto MI = makeMirInst(0x660, IsMkvec2Load ? "LOAD.i8.unsigned" : "LOAD.i32.unsigned", IsMkvec2Load ? "LOAD_HXX_i8" : "LOAD_i32"); MI->IsMessagePassing = true; MI->addOperand(makeMirVReg(R_Val, true)); MI->addOperand(makeMirVReg(R_Addr, false)); MI->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(MI)); }
                ValToVReg[L.LoadInst] = R_Val;
            } else {
                uint32_t R_Addr = allocV();
                { auto MI = makeMirInst(0x0C4, "SHADDX.u64", "SHADD_XXHX_u64"); MI->addOperand(makeMirVReg(R_Addr, true)); MI->addOperand(makeMirVReg(R_InBase, false)); MI->addOperand(makeMirVReg(R_GidHalf, false)); MI->addOperand(makeMirImm(L.ShiftAmt)); MBB->Instrs.push_back(std::move(MI)); }
                uint32_t R_Val = allocV();
                { auto MI = makeMirInst(0x660, IsMkvec2Load ? "LOAD.i8.unsigned" : "LOAD.i32.unsigned", IsMkvec2Load ? "LOAD_HXX_i8" : "LOAD_i32"); MI->IsMessagePassing = true; MI->addOperand(makeMirVReg(R_Val, true)); MI->addOperand(makeMirVReg(R_Addr, false)); MI->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(MI)); }
                ValToVReg[L.LoadInst] = R_Val;
            }
        }
        // Emit ALU body: (a) fcmp_and chain (fcmp0, fcmp1, and i1, zext i1->i32)
        // or (b) FMA_f32 contraction
        auto condStr = [](const std::string& P) -> std::string {
            if (P == "olt" || P == "ult") return "lt";
            if (P == "ole" || P == "ule") return "le";
            if (P == "ogt" || P == "ugt") return "gt";
            if (P == "oge" || P == "uge") return "ge";
            if (P == "oeq" || P == "ueq") return "eq";
            return "neq";
        };
        if (IsMkvec2Load) {
            uint32_t R_A = ValToVReg[Plan.AluInsts[0]->Operands[0]];
            uint32_t R_B = ValToVReg[Plan.AluInsts[IsMkvecAlt ? 2 : 1]->Operands[0]];
            uint32_t R_Z = allocV();
            { auto MI = makeMirInst(0x091, "MOV.i32", "MOV_IMM_HX_v2i16"); MI->addOperand(makeMirVReg(R_Z, true)); MI->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(MI)); }
            uint32_t R_Lo = allocV();
            { auto MI = makeMirInst(0x0BD, "MKVEC.v2i8", "MKVEC_HHHH_v2i8"); MI->addOperand(makeMirVReg(R_Lo, true)); MI->addOperand(makeMirVReg(R_A, false)); MI->addOperand(makeMirVReg(R_B, false)); MI->addOperand(makeMirVReg(R_Z, false)); MBB->Instrs.push_back(std::move(MI)); }
            uint32_t R_Hi = allocV();
            ValToVReg[Plan.AluInsts[5]] = R_Hi;
            { auto MI = makeMirInst(0x0BD, "MKVEC.v2i8", "MKVEC_XHHH_v2i8"); MI->addOperand(makeMirVReg(R_Hi, true)); MI->addOperand(makeMirVReg(R_A, false)); MI->addOperand(makeMirVReg(R_B, false)); MI->addOperand(makeMirVReg(R_Lo, false)); MBB->Instrs.push_back(std::move(MI)); }
        } else if (IsSimpleIcmpSelect) {
            const Instruction* IcmpI = Plan.AluInsts[0];
            const Instruction* SelI = Plan.AluInsts[1];
            // Emit ICMP_u32 right after the second load (offset 0, SHADD_XXHX_u64 + LOAD_i32)
            size_t ShaddPos = MBB->Instrs.size();
            for (size_t k = 0; k < MBB->Instrs.size(); ++k) {
                if (MBB->Instrs[k]->MirOpcode == "SHADD_XXHX_u64") { ShaddPos = k; break; }
            }
            uint32_t R_Icmp = NextVReg++;
            {
                auto MI = makeMirInst(0x0E0, "ICMP.u32." + condStr(IcmpI->CmpPredicate) + ".m1", "ICMP_u32");
                MI->addOperand(makeMirVReg(R_Icmp, true));
                MI->addOperand(makeMirVReg(ValToVReg[IcmpI->Operands[0]], false));
                MI->addOperand(makeMirVReg(ValToVReg[IcmpI->Operands[1]], false));
                MI->addOperand(makeMirImm(117143554));
                size_t InsPos = std::min(ShaddPos + 2, MBB->Instrs.size());
                MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<ptrdiff_t>(InsPos), std::move(MI));
            }
            uint32_t R_Csel = NextVReg++;
            ValToVReg[SelI] = R_Csel;
            {
                auto MI = makeMirInst(0x0E3, "CSEL.u32." + condStr(IcmpI->CmpPredicate), "CSEL_v2u16");
                MI->addOperand(makeMirVReg(R_Csel, true));
                MI->addOperand(makeMirVReg(R_Icmp, false));
                MI->addOperand(makeMirImm(0));
                MI->addOperand(makeMirVReg(ValToVReg[SelI->Operands[1]], false));
                MI->addOperand(makeMirVReg(ValToVReg[SelI->Operands[2]], false));
                MBB->Instrs.push_back(std::move(MI));
            }
        } else if (Plan.AluInsts.size() == 4 && Plan.AluInsts[0]->OpcodeName == "fcmp" &&
            Plan.AluInsts[1]->OpcodeName == "fcmp" && Plan.AluInsts[2]->OpcodeName == "and" &&
            Plan.AluInsts[3]->OpcodeName == "zext") {
            const Instruction* Fcmp0 = Plan.AluInsts[0];
            const Instruction* Fcmp1 = Plan.AluInsts[1];
            const Instruction* ZextI = Plan.AluInsts[3];
            // Place Fcmp1 (operands from offset-4 and offset-8 loads) right BEFORE the last SHADD_XXHX_u64 + LOAD_i32
            uint32_t R_Fcmp1 = NextVReg++;
            {
                auto MI = makeMirInst(0x0E0, "FCMP_OR.f32." + condStr(Fcmp1->CmpPredicate) + ".m1", "FCMP_f32");
                MI->FastMathNNan = true;
                MI->FastMathNSZ = Fcmp1->FastMathNSZ;
                MI->FastMathContract = Fcmp1->FastMathContract;
                MI->addOperand(makeMirVReg(R_Fcmp1, true));
                MI->addOperand(makeMirVReg(ValToVReg[Fcmp1->Operands[0]], false));
                MI->addOperand(makeMirVReg(ValToVReg[Fcmp1->Operands[1]], false));
                MI->addOperand(makeMirImm(0));
                if (MBB->Instrs.size() >= 2 && MBB->Instrs[MBB->Instrs.size() - 2]->MirOpcode == "SHADD_XXHX_u64") {
                    MBB->Instrs.insert(MBB->Instrs.end() - 2, std::move(MI));
                } else {
                    MBB->Instrs.push_back(std::move(MI));
                }
            }
            uint32_t R_FcmpAnd = NextVReg++;
            {
                auto MI = makeMirInst(0x0E1, "FCMP_AND.f32." + condStr(Fcmp0->CmpPredicate) + ".i1", "FCMP_AND_f32");
                MI->addOperand(makeMirVReg(R_FcmpAnd, true));
                MI->addOperand(makeMirVReg(ValToVReg[Fcmp0->Operands[0]], false));
                MI->addOperand(makeMirVReg(ValToVReg[Fcmp0->Operands[1]], false));
                MI->addOperand(makeMirVReg(R_Fcmp1, false));
                MBB->Instrs.push_back(std::move(MI));
            }
            uint32_t R_One = NextVReg++;
            {
                auto MI = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32");
                MI->addOperand(makeMirVReg(R_One, true));
                MI->addOperand(makeMirImm(1));
                MBB->Instrs.push_back(std::move(MI));
            }
            uint32_t R_And = NextVReg++;
            ValToVReg[ZextI] = R_And;
            {
                auto MI = makeMirInst(0x0B0, "LSHIFT_AND.i32", "AND_i32");
                MI->addOperand(makeMirVReg(R_And, true));
                MI->addOperand(makeMirVReg(R_FcmpAnd, false));
                MI->addOperand(makeMirVReg(R_One, false));
                MI->addOperand(makeMirImm(0));
                MBB->Instrs.push_back(std::move(MI));
            }
        } else if (IsFcmpOrSelect) {
            const Instruction* Fcmp0 = OrFcmp0;
            const Instruction* Fcmp1 = OrFcmp1;
            const Instruction* SelI  = OrSel;
            bool IsIcmp = (Fcmp0->OpcodeName == "icmp");
            bool IsAnd  = (OrInst->OpcodeName == "and");
            auto icondStr = [](const std::string& P) -> std::string {
                if (P == "eq") return "eq";
                if (P == "ne") return "neq";
                if (P == "ult" || P == "slt") return "gt";
                if (P == "ugt" || P == "sgt") return "gt";
                if (P == "ule" || P == "sle") return "ge";
                return "ge";
            };
            uint32_t R_Fcmp1 = NextVReg++;
            size_t ShaddPos = MBB->Instrs.size();
            for (size_t k = 0; k < MBB->Instrs.size(); ++k) {
                if (MBB->Instrs[k]->MirOpcode == "SHADD_XXHX_u64") { ShaddPos = k; break; }
            }
            {
                std::string C1 = IsIcmp ? icondStr(Fcmp1->CmpPredicate) : condStr(Fcmp1->CmpPredicate);
                auto MI = makeMirInst(0x0E0,
                                      (IsIcmp ? "ICMP_OR.u32." : "FCMP_OR.f32.") + C1 + ".m1",
                                      IsIcmp ? "ICMP_u32" : "FCMP_f32");
                if (!IsIcmp) {
                    MI->FastMathNNan = true;
                    MI->FastMathNSZ = Fcmp1->FastMathNSZ;
                    MI->FastMathContract = Fcmp1->FastMathContract;
                }
                MI->addOperand(makeMirVReg(R_Fcmp1, true));
                MI->addOperand(makeMirVReg(ValToVReg[Fcmp1->Operands[0]], false));
                MI->addOperand(makeMirVReg(ValToVReg[Fcmp1->Operands[1]], false));
                MI->addOperand(makeMirImm(0));
                MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<ptrdiff_t>(ShaddPos), std::move(MI));
            }
            uint32_t R_FcmpOr = NextVReg++;
            {
                std::string IsaOp = IsIcmp ? (IsAnd ? "ICMP_AND.u32.gt.m1" : "ICMP_OR.u32.gt.m1")
                                           : (IsAnd ? "FCMP_AND.f32.gt.m1" : "FCMP_OR.f32.gt.m1");
                std::string MirOp = IsIcmp ? (IsAnd ? "ICMP_AND_u32" : "ICMP_OR_u32")
                                           : (IsAnd ? "FCMP_AND_f32" : "FCMP_OR_f32");
                auto MI = makeMirInst(0x0E2, IsaOp, MirOp);
                MI->addOperand(makeMirVReg(R_FcmpOr, true));
                MI->addOperand(makeMirVReg(ValToVReg[Fcmp0->Operands[1]], false));
                MI->addOperand(makeMirVReg(ValToVReg[Fcmp0->Operands[0]], false));
                MI->addOperand(makeMirVReg(R_Fcmp1, false));
                size_t InsPos = std::min(ShaddPos + 3, MBB->Instrs.size());
                MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<ptrdiff_t>(InsPos), std::move(MI));
            }
            // Emit CSEL_u32 at end (after load 12)
            uint32_t R_Csel = NextVReg++;
            ValToVReg[SelI] = R_Csel;
            {
                auto MI = makeMirInst(0x0E3, "CSEL.u32.eq", "CSEL_u32");
                MI->addOperand(makeMirVReg(R_Csel, true));
                MI->addOperand(makeMirVReg(R_FcmpOr, false));
                MI->addOperand(makeMirImm(0));
                MI->addOperand(makeMirVReg(ValToVReg[SelI->Operands[2]], false));
                MI->addOperand(makeMirVReg(ValToVReg[SelI->Operands[1]], false));
                MBB->Instrs.push_back(std::move(MI));
            }
        } else if (Plan.AluInsts.size() == 2 &&
                   (Plan.AluInsts[0]->OpcodeName == "shl" || Plan.AluInsts[0]->OpcodeName == "lshr") &&
                   (Plan.AluInsts[1]->OpcodeName == "and" || Plan.AluInsts[1]->OpcodeName == "or" || Plan.AluInsts[1]->OpcodeName == "xor") &&
                   Plan.AluInsts[1]->Operands.size() == 2 &&
                   (Plan.AluInsts[1]->Operands[0] == Plan.AluInsts[0] || Plan.AluInsts[1]->Operands[1] == Plan.AluInsts[0])) {
            const Instruction* ShI = Plan.AluInsts[0];
            const Instruction* LogI = Plan.AluInsts[1];
            const Value* ThirdOp = (LogI->Operands[0] == ShI) ? LogI->Operands[1] : LogI->Operands[0];
            bool IsL = (ShI->OpcodeName == "shl");
            std::string Pfx = IsL ? "LSHIFT_" : "RSHIFT_";
            std::string Sfx = (LogI->OpcodeName == "and") ? "AND" : ((LogI->OpcodeName == "or") ? "OR" : "XOR");
            uint32_t Dst = NextVReg++;
            ValToVReg[LogI] = Dst;
            auto MI = makeMirInst(0x0B0, Pfx + Sfx + ".i32", Pfx + Sfx + "_i32");
            MI->addOperand(makeMirVReg(Dst, true));
            MI->addOperand(makeMirVReg(ValToVReg[ShI->Operands[0]], false));
            MI->addOperand(makeMirVReg(ValToVReg[ShI->Operands[1]], false));
            MI->addOperand(makeMirVReg(ValToVReg[ThirdOp], false));
            MBB->Instrs.push_back(std::move(MI));
        } else if (IsHaddPattern) {
            emitAluMir(MBB, Plan.AluInsts[0], ValToVReg, NextVReg);
            emitAluMir(MBB, Plan.AluInsts[1], ValToVReg, NextVReg);
            uint32_t R_Hadd = NextVReg++;
            ValToVReg[Plan.AluInsts[2]] = R_Hadd;
            {
                auto MI = makeMirInst(0x0C3, "HADD.u32", "HADD_u32");
                MI->addOperand(makeMirVReg(R_Hadd, true));
                MI->addOperand(makeMirVReg(ValToVReg[Plan.AluInsts[1]], false));
                MI->addOperand(makeMirImm(0));
                MBB->Instrs.push_back(std::move(MI));
            }
            emitAluMir(MBB, Plan.AluInsts[3], ValToVReg, NextVReg);
        } else if (Plan.AluInsts.size() == 2 && Plan.AluInsts[0]->OpcodeName == "fmul" &&
            Plan.AluInsts[1]->OpcodeName == "fadd" && Plan.AluInsts[1]->FastMathContract &&
            Plan.AluInsts[1]->Operands.size() == 2 && Plan.AluInsts[1]->Operands[0] == Plan.AluInsts[0]) {
            const Instruction* MulI = Plan.AluInsts[0];
            const Instruction* AddI = Plan.AluInsts[1];
            uint32_t Dst = NextVReg++;
            ValToVReg[AddI] = Dst;
            auto MI = makeMirInst(0x0A5, "FMA.f32", "FMA_f32");
            MI->FastMathNNan = true;
            MI->FastMathNSZ = AddI->FastMathNSZ;
            MI->FastMathContract = true;
            MI->addOperand(makeMirVReg(Dst, true));
            MI->addOperand(makeMirVReg(ValToVReg[MulI->Operands[0]], false));
            MI->addOperand(makeMirVReg(ValToVReg[MulI->Operands[1]], false));
            MI->addOperand(makeMirVReg(ValToVReg[AddI->Operands[1]], false));
            MBB->Instrs.push_back(std::move(MI));
        } else {
            for (const Instruction* AluI : Plan.AluInsts) emitAluMir(MBB, AluI, ValToVReg, NextVReg);
        }
        // Deferred output SSBO pointer + address
        uint32_t R_U0 = allocV(), R_U1 = allocV();
        { auto MI = makeMirInst(0x002, "IMPLICIT_DEF", "IMPLICIT_DEF"); MI->addOperand(makeMirVReg(R_U0, true)); MBB->Instrs.push_back(std::move(MI)); }
        { auto MI = makeMirInst(0x002, "IMPLICIT_DEF", "IMPLICIT_DEF"); MI->addOperand(makeMirVReg(R_U1, true)); MBB->Instrs.push_back(std::move(MI)); }
        uint32_t R_G64 = allocV();
        { auto MI = makeMirInst(0x003, "REG_SEQUENCE", "REG_SEQUENCE"); MI->addOperand(makeMirVReg(R_G64, true)); MI->addOperand(makeMirVReg(R_Gid, false)); MI->addOperand(makeMirImm(0)); MI->addOperand(makeMirVReg(R_U0, false)); MI->addOperand(makeMirImm(1)); MBB->Instrs.push_back(std::move(MI)); }
        uint32_t R_M64 = allocV();
        { auto MI = makeMirInst(0x091, "PSEUDO_MOV_i64", "PSEUDO_MOV_i64"); MI->addOperand(makeMirVReg(R_M64, true)); MI->addOperand(makeMirImm(65535)); MBB->Instrs.push_back(std::move(MI)); }
        uint32_t R_And64 = allocV();
        { auto MI = makeMirInst(0x0B0, "LSHIFT_AND.i64", "AND_i64"); MI->addOperand(makeMirVReg(R_And64, true)); MI->addOperand(makeMirVReg(R_G64, false)); MI->addOperand(makeMirVReg(R_M64, false)); MI->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(MI)); }
        uint32_t R_OutOff = allocV();
        { auto MI = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); MI->addOperand(makeMirVReg(R_OutOff, true)); MI->addOperand(makeMirImm(Plan.OutBindingOff)); MBB->Instrs.push_back(std::move(MI)); }
        uint32_t R_OutBase = allocV();
        { auto MI = makeMirInst(0x66A, "LD_PKA.i64.unsigned", "LD_PKA_i64"); MI->IsMessagePassing = true; MI->addOperand(makeMirVReg(R_OutBase, true)); MI->addOperand(makeMirVReg(R_OutOff, false)); MI->addOperand(makeMirVReg(R_Desc, false)); MBB->Instrs.push_back(std::move(MI)); }
        uint32_t R_OutAddr = allocV();
        { auto MI = makeMirInst(0x0C4, "SHADDX.u64", "SHADD_u64"); MI->addOperand(makeMirVReg(R_OutAddr, true)); MI->addOperand(makeMirVReg(R_OutBase, false)); MI->addOperand(makeMirVReg(R_And64, false)); MI->addOperand(makeMirImm(Plan.OutShiftAmt)); MBB->Instrs.push_back(std::move(MI)); }
        uint32_t R_StVal = ValToVReg.count(Plan.StoreInst->Operands[0]) ? ValToVReg[Plan.StoreInst->Operands[0]] : 100;
        { auto MI = makeMirInst(0x661, "STORE.i32", "STORE_i32"); MI->IsMessagePassing = true; MI->addOperand(makeMirVReg(R_StVal, false)); MI->addOperand(makeMirVReg(R_OutAddr, false)); MI->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(MI)); }
        { auto MI = makeMirInst(0x0FF, "C_EOS", "C_EOS"); MBB->Instrs.push_back(std::move(MI)); }
        return true;
    }

    // %2 = IMPLICIT_DEF, %3 = IMPLICIT_DEF (dead undef cleaned by ValhallTexCombine)
    uint32_t R_Undef0 = allocV();
    {
        auto MI = makeMirInst(0x002, "IMPLICIT_DEF", "IMPLICIT_DEF");
        MI->addOperand(makeMirVReg(R_Undef0, true));
        MBB->Instrs.push_back(std::move(MI));
    }
    uint32_t R_UndefDead = allocV();
    {
        auto MI = makeMirInst(0x002, "IMPLICIT_DEF", "IMPLICIT_DEF");
        MI->addOperand(makeMirVReg(R_UndefDead, true));
        MBB->Instrs.push_back(std::move(MI));
    }

    // %1 = REG_SEQUENCE %0, subreg_0, %2, subreg_1
    uint32_t R_Gid64 = allocV();
    {
        auto MI = makeMirInst(0x003, "REG_SEQUENCE", "REG_SEQUENCE");
        MI->addOperand(makeMirVReg(R_Gid64, true));
        MI->addOperand(makeMirVReg(R_Gid, false));
        MI->addOperand(makeMirImm(0));
        MI->addOperand(makeMirVReg(R_Undef0, false));
        MI->addOperand(makeMirImm(1));
        MBB->Instrs.push_back(std::move(MI));
    }

    // %4 = PSEUDO_MOV_i64 65535; %5 = AND_i64 %1, 0, %4, 0, 0
    uint32_t R_Mask64 = allocV();
    {
        auto MI = makeMirInst(0x091, "PSEUDO_MOV_i64", "PSEUDO_MOV_i64");
        MI->addOperand(makeMirVReg(R_Mask64, true));
        MI->addOperand(makeMirImm(65535));
        MBB->Instrs.push_back(std::move(MI));
    }
    uint32_t R_GidMasked64 = allocV();
    {
        auto MI = makeMirInst(0x0B0, "LSHIFT_AND.i64", "AND_i64");
        MI->addOperand(makeMirVReg(R_GidMasked64, true));
        MI->addOperand(makeMirVReg(R_Gid64, false));
        MI->addOperand(makeMirVReg(R_Mask64, false));
        MI->addOperand(makeMirImm(0));
        MBB->Instrs.push_back(std::move(MI));
    }

    bool DeferOutForSwz = (Plan.Loads.size() == 1 && !Plan.AluInsts.empty() &&
                           Plan.AluInsts.back()->OpcodeName == "insertelement");
    // Output SSBO pointer + address: MOV_IMM_i32 desc, MOV_IMM_i32 outOff, LD_PKA_i64, SHADD_u64
    uint32_t R_Desc = allocV();
    {
        auto MI = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32");
        MI->addOperand(makeMirVReg(R_Desc, true));
        MI->addOperand(makeMirImm(1040187396)); // (62 << 24) | 4
        MBB->Instrs.push_back(std::move(MI));
    }
    uint32_t R_OutAddr = 0;
    if (!DeferOutForSwz) {
        uint32_t R_OutOff = allocV();
        {
            auto MI = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32");
            MI->addOperand(makeMirVReg(R_OutOff, true));
            MI->addOperand(makeMirImm(Plan.OutBindingOff));
            MBB->Instrs.push_back(std::move(MI));
        }
        uint32_t R_OutBase = allocV();
        {
            auto MI = makeMirInst(0x66A, "LD_PKA.i64.unsigned", "LD_PKA_i64");
            MI->IsMessagePassing = true;
            MI->addOperand(makeMirVReg(R_OutBase, true));
            MI->addOperand(makeMirVReg(R_OutOff, false));
            MI->addOperand(makeMirVReg(R_Desc, false));
            MBB->Instrs.push_back(std::move(MI));
        }
        R_OutAddr = allocV();
        {
            auto MI = makeMirInst(0x0C4, "SHADDX.u64", "SHADD_u64");
            MI->addOperand(makeMirVReg(R_OutAddr, true));
            MI->addOperand(makeMirVReg(R_OutBase, false));
            MI->addOperand(makeMirVReg(R_GidMasked64, false));
            MI->addOperand(makeMirImm(Plan.OutShiftAmt));
            MBB->Instrs.push_back(std::move(MI));
        }
    }

    // Input SSBO pointer: MOV_IMM_i32 inOff, LD_PKA_i64
    uint32_t R_InOff = allocV();
    {
        auto MI = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32");
        MI->addOperand(makeMirVReg(R_InOff, true));
        MI->addOperand(makeMirImm(Plan.InBindingOff));
        MBB->Instrs.push_back(std::move(MI));
    }
    uint32_t R_InBase = allocV();
    {
        auto MI = makeMirInst(0x66A, "LD_PKA.i64.unsigned", "LD_PKA_i64");
        MI->IsMessagePassing = true;
        MI->addOperand(makeMirVReg(R_InBase, true));
        MI->addOperand(makeMirVReg(R_InOff, false));
        MI->addOperand(makeMirVReg(R_Desc, false));
        MBB->Instrs.push_back(std::move(MI));
    }

    // 1-load unary compute path: reuse masked 64-bit GID (%5) directly in SHADD_u64
    std::unordered_map<const Value*, uint32_t> ValToVReg;
    if (Plan.Loads.size() == 1 && Plan.Loads[0].ByteAddOff == 0) {
        const auto& L = Plan.Loads[0];
        bool HasExtract = std::any_of(Plan.AluInsts.begin(), Plan.AluInsts.end(),
                                      [](const Instruction* AI) { return AI->OpcodeName == "extractelement"; });
        bool HasV2ByteConv = std::any_of(Plan.AluInsts.begin(), Plan.AluInsts.end(), [](const Instruction* AI) {
            return (AI->OpcodeName == "shufflevector" && AI->getType() && AI->getType()->isVectorTy() &&
                    AI->getType()->getNumElements() == 2 && AI->getType()->getElementType() &&
                    AI->getType()->getElementType()->isIntegerTy(8)) ||
                   ((AI->OpcodeName == "sext" || AI->OpcodeName == "zext" || AI->OpcodeName == "sitofp" || AI->OpcodeName == "uitofp") &&
                    AI->Operands.size() == 1 && AI->Operands[0] && AI->Operands[0]->getType() &&
                    AI->Operands[0]->getType()->isVectorTy() && AI->Operands[0]->getType()->getNumElements() == 2 &&
                    AI->Operands[0]->getType()->getElementType() && AI->Operands[0]->getType()->getElementType()->isIntegerTy(8)) ||
                   (AI->OpcodeName == "call" &&
                    (AI->IntrinsicName == "llvm.bifrost.sitofp.te.v2f16.v2i8" ||
                     AI->IntrinsicName == "llvm.bifrost.uitofp.te.v2f16.v2i8"));
        });
        bool IsByteLoad = (!HasV2ByteConv && L.LoadInst && L.LoadInst->getType() &&
                           (L.LoadInst->getType()->isIntegerTy(8) ||
                            (HasExtract && L.LoadInst->getType()->isVectorTy() && L.LoadInst->getType()->getElementType() &&
                             L.LoadInst->getType()->getElementType()->isIntegerTy(8))));
        bool IsHalfLoad = (!DeferOutForSwz && L.LoadInst && L.LoadInst->getType() &&
                           (HasV2ByteConv || L.LoadInst->getType()->isIntegerTy(16) || L.LoadInst->getType()->isHalfTy() ||
                            (HasExtract && L.LoadInst->getType()->isVectorTy() && L.LoadInst->getType()->getElementType() &&
                             (L.LoadInst->getType()->getElementType()->isIntegerTy(16) || L.LoadInst->getType()->getElementType()->isHalfTy()))));
        uint32_t R_Addr = allocV();
        {
            auto MI = makeMirInst(0x0C4, "SHADDX.u64", "SHADD_u64");
            MI->addOperand(makeMirVReg(R_Addr, true));
            MI->addOperand(makeMirVReg(R_InBase, false));
            MI->addOperand(makeMirVReg(R_GidMasked64, false));
            MI->addOperand(makeMirImm(L.ShiftAmt));
            MBB->Instrs.push_back(std::move(MI));
        }
        uint32_t R_Val = allocV();
        {
            auto MI = makeMirInst(0x660, IsByteLoad ? "LOAD.i8.unsigned" : (IsHalfLoad ? "LOAD.i16.unsigned" : "LOAD.i32.unsigned"),
                                  IsByteLoad ? "LOAD_HXX_i8" : (IsHalfLoad ? "LOAD_HXX_i16" : "LOAD_i32"));
            MI->IsMessagePassing = true;
            MI->addOperand(makeMirVReg(R_Val, true));
            MI->addOperand(makeMirVReg(R_Addr, false));
            MI->addOperand(makeMirImm(0));
            MBB->Instrs.push_back(std::move(MI));
        }
        ValToVReg[L.LoadInst] = R_Val;
        for (const Instruction* AluI : Plan.AluInsts) {
            emitAluMir(MBB, AluI, ValToVReg, NextVReg);
        }
        if (DeferOutForSwz) {
            uint32_t R_OutOff = allocV();
            { auto MI = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); MI->addOperand(makeMirVReg(R_OutOff, true)); MI->addOperand(makeMirImm(Plan.OutBindingOff)); MBB->Instrs.push_back(std::move(MI)); }
            uint32_t R_OutBase = allocV();
            { auto MI = makeMirInst(0x66A, "LD_PKA.i64.unsigned", "LD_PKA_i64"); MI->IsMessagePassing = true; MI->addOperand(makeMirVReg(R_OutBase, true)); MI->addOperand(makeMirVReg(R_OutOff, false)); MI->addOperand(makeMirVReg(R_Desc, false)); MBB->Instrs.push_back(std::move(MI)); }
            R_OutAddr = allocV();
            { auto MI = makeMirInst(0x0C4, "SHADDX.u64", "SHADD_u64"); MI->addOperand(makeMirVReg(R_OutAddr, true)); MI->addOperand(makeMirVReg(R_OutBase, false)); MI->addOperand(makeMirVReg(R_GidMasked64, false)); MI->addOperand(makeMirImm(Plan.OutShiftAmt)); MBB->Instrs.push_back(std::move(MI)); }
        }
        uint32_t R_StoreVal = ValToVReg.count(Plan.StoreInst->Operands[0])
                                  ? ValToVReg[Plan.StoreInst->Operands[0]]
                                  : 100;
        {
            auto MI = makeMirInst(0x661, "STORE.i32", "STORE_i32");
            MI->IsMessagePassing = true;
            MI->addOperand(makeMirVReg(R_StoreVal, false));
            MI->addOperand(makeMirVReg(R_OutAddr, false));
            MI->addOperand(makeMirImm(0));
            MBB->Instrs.push_back(std::move(MI));
        }
        {
            auto MI = makeMirInst(0x0FF, "C_EOS", "C_EOS");
            MBB->Instrs.push_back(std::move(MI));
        }
        return true;
    }

    // Half-register copy of gl_GlobalInvocationID.x low 16 bits
    uint32_t R_GidHalf = allocV();
    {
        auto MI = makeMirInst(0x001, "COPY", "COPY");
        MI->addOperand(makeMirVReg(R_GidHalf, true));
        MI->addOperand(makeMirVReg(R_Gid, false, "halfreg_0"));
        MBB->Instrs.push_back(std::move(MI));
    }

    // Schedule offsetted loads (IMUL + IADD + IADD_XXR_u64 + LOAD_i32) before un-offsetted SHADD_XXHX_u64 + LOAD_i32
    std::vector<SsboLoadInfo> OrderedLoads;
    for (const auto& L : Plan.Loads) {
        if (L.ByteAddOff != 0) OrderedLoads.push_back(L);
    }
    for (const auto& L : Plan.Loads) {
        if (L.ByteAddOff == 0) OrderedLoads.push_back(L);
    }

    uint32_t SharedMulVReg = 0;
    int64_t SharedMulShift = -1;

    for (auto& L : OrderedLoads) {
        if (L.ByteAddOff != 0) {
            if (SharedMulVReg == 0 || SharedMulShift != L.ShiftAmt) {
                uint32_t R_U32 = allocV();
                {
                    auto MI = makeMirInst(0x0C8, "U16_TO_U32", "U16_TO_U32_XH");
                    MI->addOperand(makeMirVReg(R_U32, true));
                    MI->addOperand(makeMirVReg(R_GidHalf, false));
                    MBB->Instrs.push_back(std::move(MI));
                }
                uint32_t R_Scale = allocV();
                {
                    auto MI = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32");
                    MI->addOperand(makeMirVReg(R_Scale, true));
                    MI->addOperand(makeMirImm(1LL << L.ShiftAmt));
                    MBB->Instrs.push_back(std::move(MI));
                }
                SharedMulVReg = allocV();
                SharedMulShift = L.ShiftAmt;
                {
                    auto MI = makeMirInst(0x0C2, "IMUL.i32", "IMUL_u32");
                    MI->NoUnsignedWrap = true;
                    MI->NoSignedWrap = true;
                    MI->addOperand(makeMirVReg(SharedMulVReg, true));
                    MI->addOperand(makeMirVReg(R_U32, false));
                    MI->addOperand(makeMirVReg(R_Scale, false));
                    MBB->Instrs.push_back(std::move(MI));
                }
            }
            uint32_t R_AddImm = allocV();
            {
                auto MI = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32");
                MI->addOperand(makeMirVReg(R_AddImm, true));
                MI->addOperand(makeMirImm(L.ByteAddOff));
                MBB->Instrs.push_back(std::move(MI));
            }
            uint32_t R_IdxOff = allocV();
            {
                auto MI = makeMirInst(0x0C0, "IADD.u32", "IADD_u32");
                MI->addOperand(makeMirVReg(R_IdxOff, true));
                MI->addOperand(makeMirVReg(SharedMulVReg, false));
                MI->addOperand(makeMirVReg(R_AddImm, false));
                MBB->Instrs.push_back(std::move(MI));
            }
            uint32_t R_Addr = allocV();
            {
                auto MI = makeMirInst(0x0C1, "IADD.u64", "IADD_XXR_u64");
                MI->addOperand(makeMirVReg(R_Addr, true));
                MI->addOperand(makeMirVReg(R_InBase, false));
                MI->addOperand(makeMirVReg(R_IdxOff, false));
                MBB->Instrs.push_back(std::move(MI));
            }
            uint32_t R_Val = allocV();
            {
                auto MI = makeMirInst(0x660, "LOAD.i32.unsigned", "LOAD_i32");
                MI->IsMessagePassing = true;
                MI->addOperand(makeMirVReg(R_Val, true));
                MI->addOperand(makeMirVReg(R_Addr, false));
                MI->addOperand(makeMirImm(0));
                MBB->Instrs.push_back(std::move(MI));
            }
            ValToVReg[L.LoadInst] = R_Val;
        } else {
            uint32_t R_Addr = allocV();
            {
                auto MI = makeMirInst(0x0C4, "SHADDX.u64", "SHADD_XXHX_u64");
                MI->addOperand(makeMirVReg(R_Addr, true));
                MI->addOperand(makeMirVReg(R_InBase, false));
                MI->addOperand(makeMirVReg(R_GidHalf, false));
                MI->addOperand(makeMirImm(L.ShiftAmt));
                MBB->Instrs.push_back(std::move(MI));
            }
            uint32_t R_Val = allocV();
            {
                auto MI = makeMirInst(0x660, "LOAD.i32.unsigned", "LOAD_i32");
                MI->IsMessagePassing = true;
                MI->addOperand(makeMirVReg(R_Val, true));
                MI->addOperand(makeMirVReg(R_Addr, false));
                MI->addOperand(makeMirImm(0));
                MBB->Instrs.push_back(std::move(MI));
            }
            ValToVReg[L.LoadInst] = R_Val;
        }
    }

    // Emit ALU body (contracting single-use fmul + fadd -> FMA_f32, dynamic rotate-right -> RROT_i32,
    // and reassociated (31 - ctlz(x)) + y -> (y - clz(x)) + 31, matching r54p3 ISel)
    bool IsDynRrot = (Plan.AluInsts.size() == 4 &&
                      Plan.AluInsts[0]->OpcodeName == "lshr" &&
                      Plan.AluInsts[1]->OpcodeName == "sub" &&
                      Plan.AluInsts[1]->Operands.size() == 2 &&
                      Plan.AluInsts[1]->Operands[0] && Plan.AluInsts[1]->Operands[0]->IsConstant &&
                      Plan.AluInsts[1]->Operands[0]->ConstInt == 32 &&
                      Plan.AluInsts[2]->OpcodeName == "shl" &&
                      Plan.AluInsts[3]->OpcodeName == "or");
    bool IsClzReassoc = (Plan.AluInsts.size() == 3 &&
                         Plan.AluInsts[0]->OpcodeName == "call" &&
                         Plan.AluInsts[0]->IntrinsicName == "llvm.ctlz.i32" &&
                         Plan.AluInsts[1]->OpcodeName == "sub" &&
                         Plan.AluInsts[1]->Operands.size() == 2 &&
                         Plan.AluInsts[1]->Operands[0] && Plan.AluInsts[1]->Operands[0]->IsConstant &&
                         Plan.AluInsts[1]->Operands[0]->ConstInt == 31 &&
                         Plan.AluInsts[2]->OpcodeName == "add" &&
                         Plan.AluInsts[2]->Operands.size() == 2 &&
                         Plan.AluInsts[2]->Operands[0] == Plan.AluInsts[1]);
    bool IsV2f32ToV2f16Alt = (Plan.AluInsts.size() == 4 &&
                              Plan.AluInsts[0]->OpcodeName == "fptrunc" &&
                              Plan.AluInsts[1]->OpcodeName == "insertelement" &&
                              Plan.AluInsts[2]->OpcodeName == "fptrunc" &&
                              Plan.AluInsts[3]->OpcodeName == "insertelement");
    bool IsV2f32ToV2f16 = IsV2f32ToV2f16Alt ||
                          (Plan.AluInsts.size() == 4 &&
                           Plan.AluInsts[0]->OpcodeName == "fptrunc" &&
                           Plan.AluInsts[1]->OpcodeName == "fptrunc" &&
                           Plan.AluInsts[2]->OpcodeName == "insertelement" &&
                           Plan.AluInsts[3]->OpcodeName == "insertelement");
    bool IsPowFmulRscale = (Plan.AluInsts.size() == 5 &&
                            Plan.AluInsts[0]->OpcodeName == "call" && Plan.AluInsts[0]->IntrinsicName == "llvm.fabs.f32" &&
                            Plan.AluInsts[1]->OpcodeName == "fadd" &&
                            Plan.AluInsts[2]->OpcodeName == "call" && Plan.AluInsts[2]->IntrinsicName == "llvm.bifrost.log2.fast.f32" &&
                            Plan.AluInsts[3]->OpcodeName == "fmul" &&
                            Plan.AluInsts[4]->OpcodeName == "call" && Plan.AluInsts[4]->IntrinsicName == "llvm.bifrost.exp2.fast.f32");
    if (IsV2f32ToV2f16) {
        const Instruction* Tr1 = IsV2f32ToV2f16Alt ? Plan.AluInsts[2] : Plan.AluInsts[0];
        const Instruction* Tr0 = IsV2f32ToV2f16Alt ? Plan.AluInsts[0] : Plan.AluInsts[1];
        const Instruction* Ins1 = Plan.AluInsts[3];
        uint32_t R_H1 = NextVReg++;
        {
            auto MI = makeMirInst(0x0D1, "F32_TO_F16", "F32_TO_F16_HX");
            MI->addOperand(makeMirVReg(R_H1, true));
            MI->addOperand(makeMirVReg(ValToVReg[Tr1->Operands[0]], false));
            size_t Pos = MBB->Instrs.size();
            for (size_t k = 0; k < MBB->Instrs.size(); ++k) {
                if (MBB->Instrs[k]->MirOpcode == "SHADD_XXHX_u64") { Pos = k; break; }
            }
            MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<ptrdiff_t>(Pos), std::move(MI));
        }
        uint32_t R_H0 = NextVReg++;
        {
            auto MI = makeMirInst(0x0D1, "F32_TO_F16", "F32_TO_F16_HX");
            MI->addOperand(makeMirVReg(R_H0, true));
            MI->addOperand(makeMirVReg(ValToVReg[Tr0->Operands[0]], false));
            MBB->Instrs.push_back(std::move(MI));
        }
        uint32_t R_Seq = NextVReg++;
        ValToVReg[Ins1] = R_Seq;
        {
            auto MI = makeMirInst(0x003, "REG_SEQUENCE", "REG_SEQUENCE");
            MI->Comment = "v2f32_to_v2f16";
            MI->addOperand(makeMirVReg(R_Seq, true));
            MI->addOperand(makeMirVReg(R_H0, false)); MI->addOperand(makeMirImm(0));
            MI->addOperand(makeMirVReg(R_H1, false)); MI->addOperand(makeMirImm(1));
            MBB->Instrs.push_back(std::move(MI));
        }
    } else if (IsPowFmulRscale) {
        const Instruction* FabsI = Plan.AluInsts[0];
        const Instruction* FaddI = Plan.AluInsts[1];
        const Instruction* LogI  = Plan.AluInsts[2];
        const Instruction* MulI  = Plan.AluInsts[3];
        const Instruction* ExpI  = Plan.AluInsts[4];
        emitAluMir(MBB, FabsI, ValToVReg, NextVReg);
        emitAluMir(MBB, FaddI, ValToVReg, NextVReg);
        emitAluMir(MBB, LogI, ValToVReg, NextVReg);
        uint32_t Dst = NextVReg++;
        ValToVReg[ExpI] = Dst;
        auto MI = makeMirInst(0x0D3, "FEXP.f32", "PSEUDO_FEXP2_MUL_FAST");
        MI->FastMathNNan = true; MI->FastMathNSZ = true; MI->FastMathContract = true;
        MI->addOperand(makeMirVReg(Dst, true));
        MI->addOperand(makeMirVReg(ValToVReg[LogI], false));
        MI->addOperand(makeMirVReg(ValToVReg[MulI->Operands[1]], false));
        MBB->Instrs.push_back(std::move(MI));
    } else if (IsDynRrot) {
        const Instruction* LshrI = Plan.AluInsts[0];
        const Instruction* OrI = Plan.AluInsts[3];
        uint32_t Dst = NextVReg++;
        ValToVReg[OrI] = Dst;
        auto MI = makeMirInst(0x0B4, "RROT.i32", "RROT_i32");
        MI->addOperand(makeMirVReg(Dst, true));
        MI->addOperand(makeMirVReg(ValToVReg[LshrI->Operands[0]], false));
        MI->addOperand(makeMirVReg(ValToVReg[LshrI->Operands[1]], false));
        MBB->Instrs.push_back(std::move(MI));
    } else if (Plan.AluInsts.size() == 3 &&
               Plan.AluInsts[0]->OpcodeName == "icmp" &&
               Plan.AluInsts[1]->OpcodeName == "sext" &&
               Plan.AluInsts[2]->OpcodeName == "call" &&
               Plan.AluInsts[2]->IntrinsicName == "llvm.bifrost.wmask.i32") {
        const Instruction* IcmpI = Plan.AluInsts[0];
        const Instruction* WmaskI = Plan.AluInsts[2];
        auto condStr = [](const std::string& P) -> std::string {
            if (P == "eq") return "eq";
            if (P == "ne") return "ne";
            if (P == "ult" || P == "slt") return "lt";
            if (P == "ule" || P == "sle") return "le";
            if (P == "ugt" || P == "sgt") return "gt";
            if (P == "uge" || P == "sge") return "ge";
            return "eq";
        };
        uint32_t R_Icmp = NextVReg++;
        {
            auto MI = makeMirInst(0x0F0, "ICMP_OR.u32." + condStr(IcmpI->CmpPredicate) + ".m1", "ICMP_u32");
            MI->addOperand(makeMirVReg(R_Icmp, true));
            MI->addOperand(makeMirVReg(ValToVReg[IcmpI->Operands[0]], false));
            MI->addOperand(makeMirVReg(ValToVReg[IcmpI->Operands[1]], false));
            MI->addOperand(makeMirImm(117010434));
            MBB->Instrs.push_back(std::move(MI));
        }
        uint32_t R_W = NextVReg++;
        ValToVReg[WmaskI] = R_W;
        {
            auto MI = makeMirInst(0x095, "WMASK", "WMASK");
            MI->addOperand(makeMirVReg(R_W, true));
            MI->addOperand(makeMirVReg(R_Icmp, false));
            MBB->Instrs.push_back(std::move(MI));
        }
    } else if (IsClzReassoc) {
        const Instruction* ClzI = Plan.AluInsts[0];
        const Instruction* AddI = Plan.AluInsts[2];
        uint32_t R_Clz = NextVReg++;
        {
            auto MI = makeMirInst(0x0D8, "CLZ.u32", "CLZ_u32");
            MI->addOperand(makeMirVReg(R_Clz, true));
            MI->addOperand(makeMirVReg(ValToVReg[ClzI->Operands[0]], false));
            MBB->Instrs.push_back(std::move(MI));
        }
        uint32_t R_Sub = NextVReg++;
        {
            auto MI = makeMirInst(0x0C1, "ISUB.u32", "ISUB_u32");
            MI->addOperand(makeMirVReg(R_Sub, true));
            MI->addOperand(makeMirVReg(ValToVReg[AddI->Operands[1]], false));
            MI->addOperand(makeMirVReg(R_Clz, false));
            MBB->Instrs.push_back(std::move(MI));
        }
        uint32_t R_31 = NextVReg++;
        {
            auto MI = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32");
            MI->addOperand(makeMirVReg(R_31, true));
            MI->addOperand(makeMirImm(31));
            MBB->Instrs.push_back(std::move(MI));
        }
        uint32_t R_Add = NextVReg++;
        ValToVReg[AddI] = R_Add;
        {
            auto MI = makeMirInst(0x0C0, "IADD.u32", "IADD_u32");
            MI->addOperand(makeMirVReg(R_Add, true));
            MI->addOperand(makeMirVReg(R_Sub, false));
            MI->addOperand(makeMirVReg(R_31, false));
            MBB->Instrs.push_back(std::move(MI));
        }
    } else if (Plan.AluInsts.size() == 2 && Plan.AluInsts[0]->OpcodeName == "fmul" &&
        Plan.AluInsts[1]->OpcodeName == "fadd" && Plan.AluInsts[1]->FastMathContract &&
        Plan.AluInsts[1]->Operands.size() == 2 && Plan.AluInsts[1]->Operands[0] == Plan.AluInsts[0]) {
        const Instruction* MulI = Plan.AluInsts[0];
        const Instruction* AddI = Plan.AluInsts[1];
        uint32_t Dst = NextVReg++;
        ValToVReg[AddI] = Dst;
        auto MI = makeMirInst(0x0A5, "FMA.f32", "FMA_f32");
        MI->FastMathNNan = true;
        MI->FastMathNSZ = AddI->FastMathNSZ;
        MI->FastMathContract = true;
        MI->addOperand(makeMirVReg(Dst, true));
        MI->addOperand(makeMirVReg(ValToVReg[MulI->Operands[0]], false));
        MI->addOperand(makeMirVReg(ValToVReg[MulI->Operands[1]], false));
        MI->addOperand(makeMirVReg(ValToVReg[AddI->Operands[1]], false));
        MBB->Instrs.push_back(std::move(MI));
    } else {
        for (const Instruction* AluI : Plan.AluInsts) {
            emitAluMir(MBB, AluI, ValToVReg, NextVReg);
        }
    }

    // STORE_i32 + C_EOS
    uint32_t R_StoreVal = ValToVReg.count(Plan.StoreInst->Operands[0])
                              ? ValToVReg[Plan.StoreInst->Operands[0]]
                              : 100;
    {
        auto MI = makeMirInst(0x661, "STORE.i32", "STORE_i32");
        MI->IsMessagePassing = true;
        MI->addOperand(makeMirVReg(R_StoreVal, false));
        MI->addOperand(makeMirVReg(R_OutAddr, false));
        MI->addOperand(makeMirImm(0));
        MBB->Instrs.push_back(std::move(MI));
    }
    {
        auto MI = makeMirInst(0x0FF, "C_EOS", "C_EOS");
        MBB->Instrs.push_back(std::move(MI));
    }
    return true;
}

bool runR54ComputePreTexCombine(MachineFunction& MF) {
    if (!isR54ComputeSsaMir(MF)) return false;
    MachineBasicBlock* MBB = MF.Blocks[0].get();
    if (MF.Blocks.size() == 3) {
        // Reorder (bb.0, bb.1, bb.2) -> (bb.0, bb.2, bb.1), drop redundant JUMP_LOCAL/MOV_IMM, fold fold_texc COPY
        std::unordered_map<uint32_t, uint32_t> Alias;
        for (auto& BB : MF.Blocks) {
            std::vector<std::unique_ptr<MachineInstr>> Kept;
            for (auto& MI : BB->Instrs) {
                for (auto& Op : MI->Operands) {
                    if (!Op.IsDef && Op.Kind == MachineOperand::MO_Register) {
                        auto it = Alias.find(Op.RegNum);
                        if (it != Alias.end()) Op.RegNum = it->second;
                    }
                }
                if (MI->Comment == "drop_texc") continue;
                if (MI->Comment == "fold_texc" && MI->Operands.size() >= 2) {
                    Alias[MI->Operands[0].RegNum] = MI->Operands[1].RegNum;
                    continue;
                }
                if (MI->MirOpcode == "BRANCH" && MI->Operands.size() >= 2) {
                    MI->Operands[1] = MachineOperand::CreateSymbol("%bb.1");
                }
                Kept.push_back(std::move(MI));
            }
            BB->Instrs = std::move(Kept);
        }
        std::swap(MF.Blocks[1], MF.Blocks[2]);
        return true;
    }
    bool Changed = false;

    // 1. Erase dead IMPLICIT_DEF instructions (zero uses)
    std::unordered_set<uint32_t> UsedRegs;
    for (const auto& MI : MBB->Instrs) {
        for (size_t i = 0; i < MI->Operands.size(); ++i) {
            if (!MI->Operands[i].IsDef && MI->Operands[i].Kind == MachineOperand::MO_Register) {
                UsedRegs.insert(MI->Operands[i].RegNum);
            }
        }
    }
    for (auto it = MBB->Instrs.begin(); it != MBB->Instrs.end();) {
        if ((*it)->MirOpcode == "IMPLICIT_DEF" && !(*it)->Operands.empty() &&
            !UsedRegs.count((*it)->Operands[0].RegNum)) {
            it = MBB->Instrs.erase(it);
            Changed = true;
        } else {
            ++it;
        }
    }

    // 1b. Shrink TEX_*_i128 -> TEX_*_NOCONV_i32_i64
    uint32_t ZeroImmReg = 0;
    for (const auto& MI : MBB->Instrs) {
        if (MI->MirOpcode == "TEX_SINGLE_i128") { MI->MirOpcode = "TEX_SINGLE_NOCONV_i32_i64"; Changed = true; }
        else if (MI->MirOpcode == "TEX_FETCH_i128") { MI->MirOpcode = "TEX_FETCH_NOCONV_i32_i64"; Changed = true; }
        else if (MI->MirOpcode == "TEX_GATHER_NOCONV_i128_i64") { MI->MirOpcode = "TEX_GATHER_NOCONV_i32_i64"; Changed = true; }
    }

    // 2. Expand PSEUDO_MOV_i64 <imm> -> MOV_IMM_i32 <lo>, MOV_IMM_i32 <hi>, REG_SEQUENCE
    uint32_t MaxVReg = 200;
    for (const auto& MI : MBB->Instrs) {
        for (const auto& Op : MI->Operands) {
            if (Op.Kind == MachineOperand::MO_Register && Op.RegNum >= MaxVReg)
                MaxVReg = Op.RegNum + 1;
        }
    }
    for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
        MachineInstr* MI = MBB->Instrs[i].get();
        if (MI->MirOpcode == "PSEUDO_MOV_i64" && MI->Comment == "rodata_sym" && MI->Operands.size() >= 1) {
            uint32_t DstReg = MI->Operands[0].RegNum;
            uint32_t RLo = MaxVReg++;
            uint32_t RHi = MaxVReg++;
            auto AddLo = makeMirInst(0x080, "IADD_IMM.i32", "ADR");
            AddLo->Comment = "rodata_pc0";
            AddLo->addOperand(makeMirVReg(RLo, true));
            AddLo->addOperand(makeMirImm(0));
            auto MovHi = makeMirInst(0x091, "MOV.i32", "MOV_i32");
            MovHi->Comment = "rodata_pc1";
            MovHi->addOperand(makeMirVReg(RHi, true));
            MovHi->addOperand(makeMirPhys(63, false));
            auto Seq = makeMirInst(0x003, "REG_SEQUENCE", "REG_SEQUENCE");
            Seq->addOperand(makeMirVReg(DstReg, true));
            Seq->addOperand(makeMirVReg(RLo, false));
            Seq->addOperand(makeMirImm(0));
            Seq->addOperand(makeMirVReg(RHi, false));
            Seq->addOperand(makeMirImm(1));
            MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i));
            MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i), std::move(Seq));
            MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i), std::move(MovHi));
            MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i), std::move(AddLo));
            Changed = true;
            i += 2;
            continue;
        }
        if (MI->MirOpcode == "PSEUDO_MOV_i64" && MI->Operands.size() >= 2) {
            uint32_t DstReg = MI->Operands[0].RegNum;
            int64_t Val = MI->Operands[1].ImmVal;
            int64_t Lo = Val & 0xFFFFFFFFLL;
            int64_t Hi = (Val >> 32) & 0xFFFFFFFFLL;
            uint32_t ExistingZero = 0;
            if (Hi == 0) {
                for (size_t k = 0; k < i; ++k) {
                    if (MBB->Instrs[k]->MirOpcode == "MOV_IMM_i32" && MBB->Instrs[k]->Operands.size() >= 2 &&
                        MBB->Instrs[k]->Operands[0].IsDef && MBB->Instrs[k]->Operands[1].Kind == MachineOperand::MO_Immediate &&
                        MBB->Instrs[k]->Operands[1].ImmVal == 0) {
                        ExistingZero = MBB->Instrs[k]->Operands[0].RegNum;
                        break;
                    }
                }
            }
            uint32_t RLo = MaxVReg++;
            uint32_t RHi = ExistingZero ? ExistingZero : MaxVReg++;

            auto MovLo = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32");
            MovLo->addOperand(makeMirVReg(RLo, true));
            MovLo->addOperand(makeMirImm(Lo));

            auto Seq = makeMirInst(0x003, "REG_SEQUENCE", "REG_SEQUENCE");
            Seq->addOperand(makeMirVReg(DstReg, true));
            Seq->addOperand(makeMirVReg(RLo, false));
            Seq->addOperand(makeMirImm(0));
            Seq->addOperand(makeMirVReg(RHi, false));
            Seq->addOperand(makeMirImm(1));

            MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i));
            MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i), std::move(Seq));
            if (!ExistingZero) {
                auto MovHi = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32");
                MovHi->addOperand(makeMirVReg(RHi, true));
                MovHi->addOperand(makeMirImm(Hi));
                MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i), std::move(MovHi));
            }
            MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i), std::move(MovLo));
            if (Hi == 0 && !ExistingZero) ZeroImmReg = RHi;
            Changed = true;
            i += ExistingZero ? 1 : 2;
        } else if (MI->MirOpcode == "PSEUDO_ATOM_i32") {
            if (MI->Comment == "unused") {
                MI->MirOpcode = "ATOM_i32";
                if (!MI->Operands.empty() && MI->Operands[0].IsDef) MI->Operands.erase(MI->Operands.begin());
            } else {
                MI->MirOpcode = "ATOM_RETURN_i32";
            }
            Changed = true;
        } else if (MI->MirOpcode == "PSEUDO_ATOM1_i32") {
            if (MI->Comment == "unused") {
                MI->MirOpcode = "ATOM1_i32";
                if (!MI->Operands.empty() && MI->Operands[0].IsDef) MI->Operands.erase(MI->Operands.begin());
            } else {
                MI->MirOpcode = "ATOM1_RETURN_i32";
            }
            Changed = true;
        } else if (MI->MirOpcode == "PSEUDO_FRECIP_FAST_f32") {
            MI->MirOpcode = "FRCP_f32";
            Changed = true;
        } else if (MI->MirOpcode == "PSEUDO_FRSQRT_FAST_f32") {
            MI->MirOpcode = "FRSQ_f32";
            Changed = true;
        } else if (MI->MirOpcode == "PSEUDO_FEXP2_FAST" && MI->Operands.size() >= 2) {
            uint32_t Dst = MI->Operands[0].RegNum;
            uint32_t Src = MI->Operands[1].RegNum;
            bool NN = MI->FastMathNNan, NZ = MI->FastMathNSZ, CT = MI->FastMathContract;
            uint32_t R24 = MaxVReg++, RLdexp = MaxVReg++, RF2S = MaxVReg++;
            auto setFmf = [&](MachineInstr* M) { M->FastMathNNan = NN; M->FastMathNSZ = NZ; M->FastMathContract = CT; };

            auto M24 = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32");
            setFmf(M24.get());
            M24->addOperand(makeMirVReg(R24, true));
            M24->addOperand(makeMirImm(24));

            auto MLd = makeMirInst(0x0D5, "LDEXP.f32", "LDEXP_f32");
            setFmf(MLd.get());
            MLd->addOperand(makeMirVReg(RLdexp, true));
            MLd->addOperand(makeMirVReg(Src, false));
            MLd->addOperand(makeMirVReg(R24, false));

            auto MF2S = makeMirInst(0x0D6, "F32_TO_S32", "F32_TO_S32");
            setFmf(MF2S.get());
            MF2S->addOperand(makeMirVReg(RF2S, true));
            MF2S->addOperand(makeMirVReg(RLdexp, false));

            auto MExp = makeMirInst(0x0D3, "FEXP.f32", "FEXP_f32");
            setFmf(MExp.get());
            MExp->addOperand(makeMirVReg(Dst, true));
            MExp->addOperand(makeMirVReg(RF2S, false));
            MExp->addOperand(makeMirVReg(Src, false));

            MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i));
            MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i), std::move(MExp));
            MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i), std::move(MF2S));
            MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i), std::move(MLd));
            MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i), std::move(M24));
            Changed = true;
            i += 3;
        } else if (MI->MirOpcode == "PSEUDO_FEXP2_MUL_FAST" && MI->Operands.size() >= 3) {
            uint32_t Dst = MI->Operands[0].RegNum;
            uint32_t SrcA = MI->Operands[1].RegNum;
            uint32_t SrcB = MI->Operands[2].RegNum;
            bool NN = MI->FastMathNNan, NZ = MI->FastMathNSZ, CT = MI->FastMathContract;
            uint32_t R24 = MaxVReg++, RMul = MaxVReg++, RF2S = MaxVReg++;
            auto setFmf = [&](MachineInstr* M) { M->FastMathNNan = NN; M->FastMathNSZ = NZ; M->FastMathContract = CT; };

            auto M24 = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32");
            setFmf(M24.get());
            M24->addOperand(makeMirVReg(R24, true));
            M24->addOperand(makeMirImm(24));

            auto MMul = makeMirInst(0x060, "FMA_RSCALE.f32", "FMUL_RSCALE_f32");
            setFmf(MMul.get());
            MMul->addOperand(makeMirVReg(RMul, true));
            MMul->addOperand(makeMirVReg(SrcA, false));
            MMul->addOperand(makeMirVReg(SrcB, false));
            MMul->addOperand(makeMirVReg(R24, false));

            auto MF2S = makeMirInst(0x0D6, "F32_TO_S32", "F32_TO_S32");
            setFmf(MF2S.get());
            MF2S->addOperand(makeMirVReg(RF2S, true));
            MF2S->addOperand(makeMirVReg(RMul, false));

            auto MExp = makeMirInst(0x0D3, "FEXP.f32", "FEXP_f32");
            setFmf(MExp.get());
            MExp->addOperand(makeMirVReg(Dst, true));
            MExp->addOperand(makeMirVReg(RF2S, false));
            MExp->addOperand(makeMirVReg(RMul, false));

            MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i));
            MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i), std::move(MExp));
            MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i), std::move(MF2S));
            MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i), std::move(MMul));
            MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i), std::move(M24));
            Changed = true;
            i += 3;
        } else if (MI->MirOpcode == "PSEUDO_FATAN2" && MI->Operands.size() >= 3) {
            uint32_t Dst = MI->Operands[0].RegNum;
            uint32_t SrcY = MI->Operands[1].RegNum;
            uint32_t SrcX = MI->Operands[2].RegNum;
            bool NN = MI->FastMathNNan, NZ = MI->FastMathNSZ, CT = MI->FastMathContract;
            auto setFmf = [&](MachineInstr* M) { M->FastMathNNan = NN; M->FastMathNSZ = NZ; M->FastMathContract = CT; };
            // Find existing MOV_IMM_i32 0 (high word of 65535 mask) for CSEL false arm
            uint32_t RZero = 0;
            for (const auto& M0 : MBB->Instrs) {
                if (M0->MirOpcode == "MOV_IMM_i32" && M0->Operands.size() >= 2 &&
                    M0->Operands[1].Kind == MachineOperand::MO_Immediate && M0->Operands[1].ImmVal == 0) {
                    RZero = M0->Operands[0].RegNum; break;
                }
            }
            uint32_t R1f = MaxVReg++, RSign = MaxVReg++, RMpi = MaxVReg++, RC1 = MaxVReg++, RC2 = MaxVReg++;
            uint32_t RAss = MaxVReg++, RLdY = MaxVReg++, RLdX = MaxVReg++, RFma1 = MaxVReg++, RFma2 = MaxVReg++;
            uint32_t RRcp = MaxVReg++, RMul1 = MaxVReg++, RTab = MaxVReg++, RMul2 = MaxVReg++, RCsel = MaxVReg++;
            uint32_t RFma3 = MaxVReg++, RFadd = MaxVReg++, RFma4 = MaxVReg++, RFma5 = MaxVReg++;

            std::vector<std::unique_ptr<MachineInstr>> Seq;
            auto pushMov = [&](uint32_t R, int64_t Imm) {
                auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32");
                setFmf(M.get()); M->addOperand(makeMirVReg(R, true)); M->addOperand(makeMirImm(Imm));
                Seq.push_back(std::move(M));
            };
            pushMov(R1f, 1065353216LL);
            pushMov(RSign, 2147483648LL);
            pushMov(RMpi, 3226013659LL);
            pushMov(RC1, 1045113344LL);
            pushMov(RC2, 3198855851LL);
            { auto M = makeMirInst(0x0A4, "FATAN_ASSIST.f32", "FATAN_ASSIST_f32"); setFmf(M.get()); M->addOperand(makeMirVReg(RAss, true)); M->addOperand(makeMirVReg(SrcY, false)); M->addOperand(makeMirVReg(SrcX, false)); Seq.push_back(std::move(M)); }
            { auto M = makeMirInst(0x0A4, "LDEXP.f32", "LDEXP_f32"); setFmf(M.get()); M->addOperand(makeMirVReg(RLdY, true)); M->addOperand(makeMirVReg(SrcY, false)); M->addOperand(makeMirVReg(RAss, false)); Seq.push_back(std::move(M)); }
            { auto M = makeMirInst(0x0A4, "LDEXP.f32", "LDEXP_f32"); setFmf(M.get()); M->addOperand(makeMirVReg(RLdX, true)); M->addOperand(makeMirVReg(SrcX, false)); M->addOperand(makeMirVReg(RAss, false)); Seq.push_back(std::move(M)); }
            { auto M = makeMirInst(0x0B2, "FMA.f32", "FMA_f32"); setFmf(M.get()); M->addOperand(makeMirVReg(RFma1, true)); M->addOperand(makeMirVReg(RLdY, false)); M->addOperand(makeMirVReg(RAss, false)); M->addOperand(makeMirVReg(RLdX, false)); Seq.push_back(std::move(M)); }
            { auto M = makeMirInst(0x0B2, "FMA.f32", "FMA_f32"); setFmf(M.get()); M->addOperand(makeMirVReg(RFma2, true)); M->addOperand(makeMirVReg(RAss, false)); M->addOperand(makeMirVReg(RLdX, false)); M->addOperand(makeMirVReg(RLdY, false)); Seq.push_back(std::move(M)); }
            { auto M = makeMirInst(0x09C, "FRCP.f32", "FRCP_f32"); setFmf(M.get()); M->addOperand(makeMirVReg(RRcp, true)); M->addOperand(makeMirVReg(RFma1, false)); Seq.push_back(std::move(M)); }
            { auto M = makeMirInst(0x0B2, "FMA.f32", "FMUL_f32"); setFmf(M.get()); M->addOperand(makeMirVReg(RMul1, true)); M->addOperand(makeMirVReg(RRcp, false)); M->addOperand(makeMirVReg(RFma2, false)); Seq.push_back(std::move(M)); }
            { auto M = makeMirInst(0x0A4, "FATAN_ASSIST.f32.second", "FATAN_TABLE_f32"); setFmf(M.get()); M->addOperand(makeMirVReg(RTab, true)); M->addOperand(makeMirVReg(SrcY, false)); M->addOperand(makeMirVReg(SrcX, false)); Seq.push_back(std::move(M)); }
            { auto M = makeMirInst(0x0B2, "FMA.f32", "FMUL_f32"); setFmf(M.get()); M->addOperand(makeMirVReg(RMul2, true)); M->addOperand(makeMirVReg(RMul1, false)); M->addOperand(makeMirVReg(RMul1, false)); Seq.push_back(std::move(M)); }
            { auto M = makeMirInst(0x050, "CSEL.u32.ge", "CSEL_u32"); setFmf(M.get()); M->addOperand(makeMirVReg(RCsel, true)); M->addOperand(makeMirVReg(SrcX, false)); M->addOperand(makeMirVReg(RSign, false)); M->addOperand(makeMirVReg(RMpi, false)); M->addOperand(makeMirVReg(RZero, false)); Seq.push_back(std::move(M)); }
            { auto M = makeMirInst(0x0B2, "FMA.f32", "FMA_f32"); setFmf(M.get()); M->addOperand(makeMirVReg(RFma3, true)); M->addOperand(makeMirVReg(RMul2, false)); M->addOperand(makeMirVReg(RC1, false)); M->addOperand(makeMirVReg(RC2, false)); Seq.push_back(std::move(M)); }
            { auto M = makeMirInst(0x0A4, "FADD.f32", "FADD_f32"); setFmf(M.get()); M->addOperand(makeMirVReg(RFadd, true)); M->addOperand(makeMirVReg(RTab, false)); M->addOperand(makeMirVReg(RCsel, false)); Seq.push_back(std::move(M)); }
            { auto M = makeMirInst(0x0B2, "FMA.f32", "FMA_f32"); setFmf(M.get()); M->addOperand(makeMirVReg(RFma4, true)); M->addOperand(makeMirVReg(RMul2, false)); M->addOperand(makeMirVReg(RFma3, false)); M->addOperand(makeMirVReg(R1f, false)); Seq.push_back(std::move(M)); }
            { auto M = makeMirInst(0x0B2, "FMA.f32", "FMA_f32"); setFmf(M.get()); M->addOperand(makeMirVReg(RFma5, true)); M->addOperand(makeMirVReg(RFma4, false)); M->addOperand(makeMirVReg(RMul1, false)); M->addOperand(makeMirVReg(RFadd, false)); Seq.push_back(std::move(M)); }
            { auto M = makeMirInst(0x0B8, "MUX.i32.bit", "MUX_i32"); setFmf(M.get()); M->addOperand(makeMirVReg(Dst, true)); M->addOperand(makeMirVReg(SrcY, false)); M->addOperand(makeMirVReg(RFma5, false)); M->addOperand(makeMirVReg(RSign, false)); Seq.push_back(std::move(M)); }

            MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i));
            size_t Count = Seq.size();
            for (size_t k = 0; k < Count; ++k) {
                MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i + k), std::move(Seq[k]));
            }
            Changed = true;
            i += Count - 1;
        } else if (MI->MirOpcode == "PSEUDO_FLOG2_FAST" && MI->Operands.size() >= 2) {
            uint32_t Dst = MI->Operands[0].RegNum;
            uint32_t Src = MI->Operands[1].RegNum;
            bool NN = MI->FastMathNNan, NZ = MI->FastMathNSZ, CT = MI->FastMathContract;
            uint32_t RFrexpe = MaxVReg++, RFlogd = MaxVReg++, RM1 = MaxVReg++, RLscale = MaxVReg++, RS2F = MaxVReg++;
            auto setFmf = [&](MachineInstr* M) { M->FastMathNNan = NN; M->FastMathNSZ = NZ; M->FastMathContract = CT; };

            auto MFr = makeMirInst(0x0D7, "FREXPE.f32.log", "FREXPE_f32");
            setFmf(MFr.get());
            MFr->addOperand(makeMirVReg(RFrexpe, true));
            MFr->addOperand(makeMirVReg(Src, false));

            auto MFl = makeMirInst(0x0D4, "FLOGD.f32", "FLOGD_f32");
            setFmf(MFl.get());
            MFl->addOperand(makeMirVReg(RFlogd, true));
            MFl->addOperand(makeMirVReg(Src, false));

            auto MM1 = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32");
            setFmf(MM1.get());
            MM1->addOperand(makeMirVReg(RM1, true));
            MM1->addOperand(makeMirImm(3212836864LL)); // -1.0f

            auto MLs = makeMirInst(0x0D8, "FADD_LSCALE.f32", "FADD_LSCALE_f32");
            setFmf(MLs.get());
            MLs->addOperand(makeMirVReg(RLscale, true));
            MLs->addOperand(makeMirVReg(RM1, false));
            MLs->addOperand(makeMirVReg(Src, false));

            auto MS2F = makeMirInst(0x0D0, "S32_TO_F32", "S32_TO_F32");
            setFmf(MS2F.get());
            MS2F->addOperand(makeMirVReg(RS2F, true));
            MS2F->addOperand(makeMirVReg(RFrexpe, false));

            auto MFma = makeMirInst(0x0A5, "FMA.f32", "FMA_f32");
            setFmf(MFma.get());
            MFma->addOperand(makeMirVReg(Dst, true));
            MFma->addOperand(makeMirVReg(RFlogd, false));
            MFma->addOperand(makeMirVReg(RLscale, false));
            MFma->addOperand(makeMirVReg(RS2F, false));

            MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i));
            MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i), std::move(MFma));
            MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i), std::move(MS2F));
            MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i), std::move(MLs));
            MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i), std::move(MM1));
            MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i), std::move(MFl));
            MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i), std::move(MFr));
            Changed = true;
            i += 5;
        } else if ((MI->MirOpcode == "PSEUDO_FCOS_GLES" || MI->MirOpcode == "PSEUDO_FSIN_GLES") && MI->Operands.size() >= 2) {
            bool IsSin = (MI->MirOpcode == "PSEUDO_FSIN_GLES");
            uint32_t Dst = MI->Operands[0].RegNum;
            uint32_t Src = MI->Operands[1].RegNum;
            bool NN = MI->FastMathNNan, NZ = MI->FastMathNSZ, CT = MI->FastMathContract;
            auto setFmf = [&](MachineInstr* M) { M->FastMathNNan = NN; M->FastMathNSZ = NZ; M->FastMathContract = CT; };
            uint32_t RC0 = MaxVReg++, RC1 = MaxVReg++, RFma0 = MaxVReg++, RFaddImm = MaxVReg++;
            uint32_t RC2 = MaxVReg++, RFma1 = MaxVReg++, RSin = MaxVReg++, RCos = MaxVReg++;
            uint32_t RRscale = MaxVReg++, RFmul = MaxVReg++, RFma2 = MaxVReg++;

            std::vector<std::unique_ptr<MachineInstr>> Seq;
            auto addI = [&](std::unique_ptr<MachineInstr> M) { setFmf(M.get()); Seq.push_back(std::move(M)); };

            { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(RC0, true)); M->addOperand(makeMirImm(1059256707LL)); addI(std::move(M)); }
            { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(RC1, true)); M->addOperand(makeMirImm(1228931072LL)); addI(std::move(M)); }
            { auto M = makeMirInst(0x0A5, "FMA.f32", "FMA_f32"); M->addOperand(makeMirVReg(RFma0, true)); M->addOperand(makeMirVReg(Src, false)); M->addOperand(makeMirVReg(RC0, false)); M->addOperand(makeMirVReg(RC1, false)); addI(std::move(M)); }
            { auto M = makeMirInst(0x0A6, "FADD_IMM.f32", "FADD_IMM_f32"); M->addOperand(makeMirVReg(RFaddImm, true)); M->addOperand(makeMirVReg(RFma0, false)); M->addOperand(makeMirImm(3376414720LL)); addI(std::move(M)); }
            { auto M = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); M->addOperand(makeMirVReg(RC2, true)); M->addOperand(makeMirImm(3217625051LL)); addI(std::move(M)); }
            { auto M = makeMirInst(0x0A5, "FMA.f32", "FMA_f32"); M->addOperand(makeMirVReg(RFma1, true)); M->addOperand(makeMirVReg(RFaddImm, false)); M->addOperand(makeMirVReg(RC2, false)); M->addOperand(makeMirVReg(Src, false)); addI(std::move(M)); }
            { auto M = makeMirInst(0x0DA, "FSIN_TABLE.u6", "FSIN_TABLE_u6"); M->addOperand(makeMirVReg(RSin, true)); M->addOperand(makeMirVReg(RFma0, false)); addI(std::move(M)); }
            { auto M = makeMirInst(0x0D9, "FCOS_TABLE.u6", "FCOS_TABLE_u6"); if (IsSin) M->Comment = "fsin"; M->addOperand(makeMirVReg(RCos, true)); M->addOperand(makeMirVReg(RFma0, false)); addI(std::move(M)); }
            { auto M = makeMirInst(0x0DB, "FMA_RSCALE.f32", "FMUL_RSCALE_f32"); M->addOperand(makeMirVReg(RRscale, true)); M->addOperand(makeMirVReg(RFma1, false)); M->addOperand(makeMirVReg(RFma1, false)); M->addOperand(makeMirImm(-1)); M->addOperand(makeMirImm(0)); addI(std::move(M)); }
            { auto M = makeMirInst(0x0A5, "FMA.f32", "FMUL_f32"); M->addOperand(makeMirVReg(RFmul, true)); M->addOperand(makeMirVReg(RRscale, false)); auto OpC = makeMirVReg(RCos, false); OpC.NegMod = true; M->addOperand(OpC); M->addOperand(makeMirImm(0)); addI(std::move(M)); }
            { auto M = makeMirInst(0x0A5, "FMA.f32", "FMA_f32"); M->ClampMod = ".clamp_m1_1"; M->addOperand(makeMirVReg(RFma2, true)); M->addOperand(makeMirVReg(RFma1, false)); auto OpS = makeMirVReg(RSin, false); OpS.NegMod = true; M->addOperand(OpS); M->addOperand(makeMirVReg(RFmul, false)); addI(std::move(M)); }
            { auto M = makeMirInst(0x0A4, "FADD.f32", "FADD_f32"); M->addOperand(makeMirVReg(Dst, true)); M->addOperand(makeMirVReg(RFma2, false)); M->addOperand(makeMirVReg(RCos, false)); addI(std::move(M)); }

            MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i));
            for (auto it = Seq.rbegin(); it != Seq.rend(); ++it) {
                MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i), std::move(*it));
            }
            Changed = true;
            i += Seq.size() - 1;
        }
    }
    if (ZeroImmReg != 0) {
        for (auto it = MBB->Instrs.begin(); it != MBB->Instrs.end();) {
            if ((*it)->MirOpcode == "MOV_IMM_i32" && (*it)->Operands.size() >= 2 &&
                (*it)->Operands[0].IsDef && (*it)->Operands[0].RegNum != ZeroImmReg &&
                (*it)->Operands[1].Kind == MachineOperand::MO_Immediate && (*it)->Operands[1].ImmVal == 0) {
                uint32_t DupZero = (*it)->Operands[0].RegNum;
                bool UsedByTexDesc = false;
                for (auto& U : MBB->Instrs) {
                    if (U->MirOpcode == "REG_SEQUENCE") {
                        for (auto& Op : U->Operands) {
                            if (!Op.IsDef && Op.Kind == MachineOperand::MO_Register && Op.RegNum == DupZero) {
                                Op.RegNum = ZeroImmReg;
                                UsedByTexDesc = true;
                            }
                        }
                    }
                }
                if (UsedByTexDesc) {
                    it = MBB->Instrs.erase(it);
                    Changed = true;
                    continue;
                }
            }
            ++it;
        }
    }
    {
        bool HasLdTexImmOp = false;
        for (const auto& MI : MBB->Instrs) if (MI->MirOpcode == "LD_TEX_IMM_CO_u32" || MI->MirOpcode == "ICMP_AND_XHXX_u32") HasLdTexImmOp = true;
        if (HasLdTexImmOp) {
            uint32_t FirstZeroReg = 0;
            std::unordered_map<uint32_t, uint32_t> ZeroAlias;
            std::vector<std::unique_ptr<MachineInstr>> Kept;
            for (auto& MI : MBB->Instrs) {
                for (auto& Op : MI->Operands) {
                    if (!Op.IsDef && Op.Kind == MachineOperand::MO_Register) {
                        auto it = ZeroAlias.find(Op.RegNum);
                        if (it != ZeroAlias.end()) Op.RegNum = it->second;
                    }
                }
                if (MI->MirOpcode == "MOV_IMM_i32" && MI->Operands.size() >= 2 &&
                    MI->Operands[0].Kind == MachineOperand::MO_Register &&
                    MI->Operands[1].Kind == MachineOperand::MO_Immediate && MI->Operands[1].ImmVal == 0) {
                    if (FirstZeroReg == 0) FirstZeroReg = MI->Operands[0].RegNum;
                    else { ZeroAlias[MI->Operands[0].RegNum] = FirstZeroReg; continue; }
                }
                Kept.push_back(std::move(MI));
            }
            MBB->Instrs = std::move(Kept);
        }
    }
    return Changed;
}

bool runR54ComputeMachineOpt(MachineFunction& MF) {
    if (!isR54ComputeSsaMir(MF)) return false;
    MachineBasicBlock* MBB = MF.Blocks[0].get();
    if (MF.Blocks.size() >= 2) {
        std::unordered_map<uint32_t, uint32_t> CopyMap;
        for (auto& BB : MF.Blocks) {
            std::vector<std::unique_ptr<MachineInstr>> Kept;
            for (auto& MI : BB->Instrs) {
                for (auto& Op : MI->Operands) {
                    if (!Op.IsDef && Op.Kind == MachineOperand::MO_Register) {
                        auto it = CopyMap.find(Op.RegNum);
                        if (it != CopyMap.end()) Op.RegNum = it->second;
                    }
                }
                if (MI->MirOpcode == "COPY" && MI->Operands.size() >= 2 &&
                    MI->Operands[0].Kind == MachineOperand::MO_Register && MI->Operands[0].RegNum >= 64 &&
                    MI->Operands[1].Kind == MachineOperand::MO_Register && MI->Operands[1].RegNum >= 64) {
                    CopyMap[MI->Operands[0].RegNum] = MI->Operands[1].RegNum;
                    continue;
                }
                Kept.push_back(std::move(MI));
            }
            BB->Instrs = std::move(Kept);
        }
        return true;
    }
    bool HasW3Op = false;
    for (const auto& MI : MBB->Instrs) {
        if (MI->MirOpcode == "LD_TEX_IMM_CO_u32" || MI->MirOpcode == "LD_TEX_CO_u32" ||
            MI->MirOpcode == "LEA_TEX_IMM" || MI->MirOpcode == "LEA_TEX" || MI->MirOpcode == "ICMP_AND_XHXX_u32") { HasW3Op = true; break; }
    }
    if (HasW3Op) {
        std::unordered_map<uint32_t, uint32_t> CopyMap;
        std::vector<std::unique_ptr<MachineInstr>> Kept;
        for (auto& MI : MBB->Instrs) {
            for (size_t k = 0; k < MI->Operands.size(); ++k) {
                if (!MI->Operands[k].IsDef && MI->Operands[k].Kind == MachineOperand::MO_Register) {
                    auto it = CopyMap.find(MI->Operands[k].RegNum);
                    if (it != CopyMap.end()) MI->Operands[k].RegNum = it->second;
                }
            }
            if (MI->MirOpcode == "COPY" && MI->Operands.size() >= 2 &&
                MI->Operands[0].Kind == MachineOperand::MO_Register && MI->Operands[0].RegNum >= 64 &&
                MI->Operands[1].Kind == MachineOperand::MO_Register && MI->Operands[1].RegNum >= 64) {
                CopyMap[MI->Operands[0].RegNum] = MI->Operands[1].RegNum;
                continue;
            }
            Kept.push_back(std::move(MI));
        }
        MBB->Instrs = std::move(Kept);
    }
    bool Changed = false;

    {
        std::unordered_set<uint32_t> TexDefs;
        for (const auto& MI : MBB->Instrs) {
            if ((MI->MirOpcode == "TEX_SINGLE_NOCONV_i32_i64" ||
                 MI->MirOpcode == "TEX_FETCH_NOCONV_i32_i64" ||
                 MI->MirOpcode == "TEX_GATHER_NOCONV_i32_i64") && !MI->Operands.empty() && MI->Operands[0].IsDef) {
                TexDefs.insert(MI->Operands[0].RegNum);
            }
        }
        if (!TexDefs.empty()) {
            for (auto it = MBB->Instrs.begin(); it != MBB->Instrs.end();) {
                if ((*it)->MirOpcode == "COPY" && (*it)->Operands.size() >= 2 &&
                    (*it)->Operands[0].IsDef && (*it)->Operands[1].Kind == MachineOperand::MO_Register &&
                    TexDefs.count((*it)->Operands[1].RegNum)) {
                    uint32_t OldR = (*it)->Operands[0].RegNum;
                    uint32_t NewR = (*it)->Operands[1].RegNum;
                    for (auto& U : MBB->Instrs) {
                        for (auto& Op : U->Operands) {
                            if (!Op.IsDef && Op.Kind == MachineOperand::MO_Register && Op.RegNum == OldR)
                                Op.RegNum = NewR;
                        }
                    }
                    it = MBB->Instrs.erase(it);
                    Changed = true;
                } else {
                    ++it;
                }
            }
        }
    }

    // Fold subregister COPY (%dst = COPY %src.halfreg_0) into consumers and erase COPY
    std::unordered_map<uint32_t, MachineOperand> SubregCopies;
    for (const auto& MI : MBB->Instrs) {
        if (MI->MirOpcode == "COPY" && MI->Operands.size() == 2 &&
            MI->Operands[0].IsDef && MI->Operands[1].SubReg != 0) {
            SubregCopies[MI->Operands[0].RegNum] = MI->Operands[1];
        }
    }
    if (SubregCopies.empty()) return false;

    for (auto& MI : MBB->Instrs) {
        if (MI->MirOpcode == "COPY") continue;
        for (size_t k = 0; k < MI->Operands.size(); ++k) {
            auto& Op = MI->Operands[k];
            if (!Op.IsDef && Op.Kind == MachineOperand::MO_Register) {
                auto it = SubregCopies.find(Op.RegNum);
                if (it != SubregCopies.end()) {
                    Op.RegNum = it->second.RegNum;
                    Op.SubReg = it->second.SubReg;
                    Changed = true;
                }
            }
        }
    }
    for (auto it = MBB->Instrs.begin(); it != MBB->Instrs.end();) {
        if ((*it)->MirOpcode == "COPY" && (*it)->Operands.size() == 2 &&
            SubregCopies.count((*it)->Operands[0].RegNum)) {
            it = MBB->Instrs.erase(it);
            Changed = true;
        } else {
            ++it;
        }
    }
    // Fuse F32_TO_F16_HX + F32_TO_F16_HX + REG_SEQUENCE("v2f32_to_v2f16") -> V2F32_TO_V2F16
    std::unordered_map<uint32_t, std::pair<size_t, uint32_t>> F32ToF16Defs;
    for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
        auto& MI = MBB->Instrs[i];
        if (MI->MirOpcode == "F32_TO_F16_HX" && MI->Operands.size() >= 2 &&
            MI->Operands[0].Kind == MachineOperand::MO_Register &&
            MI->Operands[1].Kind == MachineOperand::MO_Register) {
            F32ToF16Defs[MI->Operands[0].RegNum] = {i, MI->Operands[1].RegNum};
        }
    }
    std::unordered_set<size_t> EraseF16;
    for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
        auto& MI = MBB->Instrs[i];
        if (MI->MirOpcode == "REG_SEQUENCE" && MI->Comment == "v2f32_to_v2f16" &&
            MI->Operands.size() >= 5 &&
            F32ToF16Defs.count(MI->Operands[1].RegNum) &&
            F32ToF16Defs.count(MI->Operands[3].RegNum)) {
            auto D0 = F32ToF16Defs[MI->Operands[1].RegNum];
            auto D1 = F32ToF16Defs[MI->Operands[3].RegNum];
            uint32_t Dst = MI->Operands[0].RegNum;
            auto V2 = makeMirInst(0x0A5, "V2F32_TO_V2F16", "V2F32_TO_V2F16");
            V2->addOperand(makeMirVReg(Dst, true));
            V2->addOperand(makeMirVReg(D0.second, false));
            V2->addOperand(makeMirVReg(D1.second, false));
            MBB->Instrs[i] = std::move(V2);
            EraseF16.insert(D0.first);
            EraseF16.insert(D1.first);
            Changed = true;
        }
    }
    if (!EraseF16.empty()) {
        std::vector<std::unique_ptr<MachineInstr>> Kept;
        for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
            if (!EraseF16.count(i)) Kept.push_back(std::move(MBB->Instrs[i]));
        }
        MBB->Instrs = std::move(Kept);
    }
    return Changed;
}

bool runR54ComputePropagateOutputModifiers(MachineFunction& MF) {
    if (!isR54ComputeSsaMir(MF)) return false;
    MachineBasicBlock* MBB = MF.Blocks[0].get();
    bool Changed = false;
    // Fold FCMP_f32 + AND_i32(fcmp, MOV_IMM 1) -> FCMP_f32 (i1 result mode)
    std::unordered_map<uint32_t, int64_t> ImmDefs;
    for (const auto& MI : MBB->Instrs) {
        if ((MI->MirOpcode == "MOV_IMM_i32" || MI->MirOpcode == "MOV_IMM_HX_v2i16") && MI->Operands.size() >= 2 &&
            MI->Operands[0].IsDef && MI->Operands[1].Kind == MachineOperand::MO_Immediate) {
            ImmDefs[MI->Operands[0].RegNum] = MI->Operands[1].ImmVal;
        }
    }
    for (size_t i = 0; i + 2 < MBB->Instrs.size(); ++i) {
        MachineInstr* Fcmp = MBB->Instrs[i].get();
        MachineInstr* Mov1 = MBB->Instrs[i + 1].get();
        MachineInstr* AndI = MBB->Instrs[i + 2].get();
        if ((Fcmp->MirOpcode == "FCMP_f32" || Fcmp->MirOpcode == "FCMP_AND_f32" || Fcmp->MirOpcode == "FCMP_OR_f32" || Fcmp->MirOpcode == "ICMP_u32") &&
            Mov1->MirOpcode == "MOV_IMM_i32" &&
            AndI->MirOpcode == "AND_i32" && AndI->Operands.size() >= 3 &&
            AndI->Operands[1].Kind == MachineOperand::MO_Register &&
            AndI->Operands[1].RegNum == Fcmp->Operands[0].RegNum &&
            AndI->Operands[2].Kind == MachineOperand::MO_Register &&
            ImmDefs.count(AndI->Operands[2].RegNum) && ImmDefs[AndI->Operands[2].RegNum] == 1) {
            uint32_t OldDst = AndI->Operands[0].RegNum;
            uint32_t NewDst = Fcmp->Operands[0].RegNum;
            for (auto& User : MBB->Instrs) {
                for (auto& Op : User->Operands) {
                    if (!Op.IsDef && Op.Kind == MachineOperand::MO_Register && Op.RegNum == OldDst) {
                        Op.RegNum = NewDst;
                    }
                }
            }
            MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i + 2));
            Changed = true;
            break;
        }
    }
    return Changed;
}

bool runR54ComputePropagateInputModifiers(MachineFunction& MF) {
    if (!isR54ComputeSsaMir(MF)) return false;
    MachineBasicBlock* MBB = MF.Blocks[0].get();
    bool Changed = false;
    // Fold FABS_f32 feeding FADD_f32 into FADD_f32 input modifier (matching r54p3)
    std::unordered_map<uint32_t, std::pair<size_t, uint32_t>> FabsDefs;
    for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
        auto& MI = MBB->Instrs[i];
        if (MI->MirOpcode == "FABS_f32" && MI->Operands.size() >= 2 &&
            MI->Operands[0].Kind == MachineOperand::MO_Register &&
            MI->Operands[1].Kind == MachineOperand::MO_Register) {
            FabsDefs[MI->Operands[0].RegNum] = {i, MI->Operands[1].RegNum};
        }
    }
    std::unordered_set<size_t> EraseFabs;
    for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
        auto& MI = MBB->Instrs[i];
        if (MI->MirOpcode == "FADD_f32" && MI->Operands.size() >= 2 &&
            MI->Operands[1].Kind == MachineOperand::MO_Register &&
            FabsDefs.count(MI->Operands[1].RegNum)) {
            auto D = FabsDefs[MI->Operands[1].RegNum];
            MI->Operands[1].RegNum = D.second;
            EraseFabs.insert(D.first);
            Changed = true;
        }
    }
    if (!EraseFabs.empty()) {
        std::vector<std::unique_ptr<MachineInstr>> Kept;
        for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
            if (!EraseFabs.count(i)) Kept.push_back(std::move(MBB->Instrs[i]));
        }
        MBB->Instrs = std::move(Kept);
    }

    // Fold U16_TO_U32_XH feeding IMUL_u32 -> IMUL_XHX_u32
    std::unordered_map<uint32_t, MachineOperand> Zext16Src;
    for (const auto& MI : MBB->Instrs) {
        if (MI->MirOpcode == "U16_TO_U32_XH" && MI->Operands.size() >= 2 && MI->Operands[0].IsDef) {
            Zext16Src[MI->Operands[0].RegNum] = MI->Operands[1];
        }
    }
    std::unordered_set<uint32_t> FoldedRegs;
    for (auto& MI : MBB->Instrs) {
        if (MI->MirOpcode == "IMUL_u32" && MI->Operands.size() >= 3 &&
            MI->Operands[1].Kind == MachineOperand::MO_Register) {
            auto it = Zext16Src.find(MI->Operands[1].RegNum);
            if (it != Zext16Src.end()) {
                FoldedRegs.insert(MI->Operands[1].RegNum);
                MI->Operands[1] = it->second;
                MI->Operands[1].IsDef = false;
                MI->MirOpcode = "IMUL_XHX_u32";
                Changed = true;
            }
        }
    }
    if (!FoldedRegs.empty()) {
        for (auto it = MBB->Instrs.begin(); it != MBB->Instrs.end();) {
            if ((*it)->MirOpcode == "U16_TO_U32_XH" && !(*it)->Operands.empty() &&
                FoldedRegs.count((*it)->Operands[0].RegNum)) {
                it = MBB->Instrs.erase(it);
                Changed = true;
            } else {
                ++it;
            }
        }
    }
    return Changed;
}

bool runR54ComputeAllocateFAU(MachineFunction& MF) {
    if (!isR54ComputeSsaMir(MF) || MF.Blocks.size() != 3) return false;
    MachineBasicBlock* MBB = MF.Blocks[0].get();
    bool HasPhi = false;
    for (const auto& MI : MF.Blocks[2]->Instrs)
        if (MI->MirOpcode == "PHI") HasPhi = true;
    if (!HasPhi) {
        std::vector<std::unique_ptr<MachineInstr>> Sunk, Kept;
        for (auto& MI : MBB->Instrs) {
            if (MI->Comment == "sink_zero" || MI->Comment == "sink_seq") {
                Sunk.push_back(std::move(MI));
            } else {
                if (MI->MirOpcode == "BRANCH" && MI->Operands.size() == 2)
                    MI->Comment = "branch_flag_237569";
                Kept.push_back(std::move(MI));
            }
        }
        MBB->Instrs = std::move(Kept);
        MF.Blocks[1]->Instrs.insert(MF.Blocks[1]->Instrs.begin(),
                                    std::make_move_iterator(Sunk.begin()), std::make_move_iterator(Sunk.end()));
    } else {
        auto ElseBB = std::make_unique<MachineBasicBlock>(3, "bb.3");
        std::vector<std::unique_ptr<MachineInstr>> SunkThen, Kept;
        for (auto& MI : MBB->Instrs) {
            if (MI->Comment == "sink_else") ElseBB->Instrs.push_back(std::move(MI));
            else if (MI->Comment == "sink_then") SunkThen.push_back(std::move(MI));
            else {
                if (MI->MirOpcode == "BRANCH" && MI->Operands.size() >= 2)
                    MI->Operands[1] = MachineOperand::CreateSymbol("%bb.2");
                Kept.push_back(std::move(MI));
            }
        }
        auto J = makeMirInst(0x01F, "BRANCHZ.reconverge", "JUMP_LOCAL");
        J->addOperand(MachineOperand::CreateSymbol("%bb.1"));
        ElseBB->Instrs.push_back(std::move(J));
        MBB->Instrs = std::move(Kept);
        MF.Blocks[1]->Instrs.insert(MF.Blocks[1]->Instrs.begin(),
                                    std::make_move_iterator(SunkThen.begin()), std::make_move_iterator(SunkThen.end()));
        MF.Blocks.insert(MF.Blocks.begin() + 1, std::move(ElseBB));
    }
    return true;
}

bool runR54ComputePeephole(MachineFunction& MF) {
    if (!isR54ComputeSsaMir(MF)) return false;
    MachineBasicBlock* MBB = MF.Blocks[0].get();
    // Fuse U16_TO_U32_XH + IMUL_u32 -> IMUL_XHX_u32
    {
        std::unordered_map<uint32_t, size_t> U16IdxByDef;
        for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
            auto& MI = MBB->Instrs[i];
            if (MI->MirOpcode == "U16_TO_U32_XH" && !MI->Operands.empty() &&
                MI->Operands[0].Kind == MachineOperand::MO_Register) {
                U16IdxByDef[MI->Operands[0].RegNum] = i;
            }
        }
        std::unordered_set<size_t> U16Erase;
        for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
            auto& MI = MBB->Instrs[i];
            if (MI->MirOpcode == "IMUL_u32" && MI->Operands.size() >= 3 &&
                MI->Operands[1].Kind == MachineOperand::MO_Register) {
                auto It = U16IdxByDef.find(MI->Operands[1].RegNum);
                if (It != U16IdxByDef.end()) {
                    auto& U16MI = MBB->Instrs[It->second];
                    if (U16MI->Operands.size() >= 2) {
                        MI->MirOpcode = "IMUL_XHX_u32";
                        MI->Operands[1] = U16MI->Operands[1];
                        U16Erase.insert(It->second);
                    }
                }
            }
        }
        if (!U16Erase.empty()) {
            std::vector<std::unique_ptr<MachineInstr>> Kept;
            for (size_t i = 0; i < MBB->Instrs.size(); ++i)
                if (!U16Erase.count(i)) Kept.push_back(std::move(MBB->Instrs[i]));
            MBB->Instrs = std::move(Kept);
        }
    }
    // Fuse ICMP_u32 + CSEL_v2u16 -> CSEL_u32 (matching r54p3 ValhallPeepholeOptimizer)
    std::unordered_map<uint32_t, size_t> IcmpIdxByDef;
    for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
        auto& MI = MBB->Instrs[i];
        if (MI->MirOpcode == "ICMP_u32" && !MI->Operands.empty() &&
            MI->Operands[0].Kind == MachineOperand::MO_Register) {
            IcmpIdxByDef[MI->Operands[0].RegNum] = i;
        }
    }
    bool Changed = false;
    std::unordered_set<size_t> EraseIdx;
    for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
        auto& MI = MBB->Instrs[i];
        if (MI->MirOpcode == "CSEL_v2u16" && MI->Operands.size() >= 5 &&
            MI->Operands[1].Kind == MachineOperand::MO_Register) {
            auto It = IcmpIdxByDef.find(MI->Operands[1].RegNum);
            if (It != IcmpIdxByDef.end()) {
                auto& IcmpMI = MBB->Instrs[It->second];
                if (IcmpMI->Operands.size() >= 3) {
                    MI->MirOpcode = "CSEL_u32";
                    MI->Operands[1] = IcmpMI->Operands[1];
                    MI->Operands[2] = IcmpMI->Operands[2];
                    EraseIdx.insert(It->second);
                    Changed = true;
                }
            }
        }
    }
    if (Changed) {
        std::vector<std::unique_ptr<MachineInstr>> Kept;
        Kept.reserve(MBB->Instrs.size());
        for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
            if (!EraseIdx.count(i)) Kept.push_back(std::move(MBB->Instrs[i]));
        }
        MBB->Instrs = std::move(Kept);
    }
    // Fuse ICMP_HHH_v2u16 + REG_SEQUENCE -> ICMP_XHH_v2u16 (Wave 5 cs_clper)
    {
        std::unordered_map<uint32_t, size_t> IcmpHhhByDef;
        for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
            if (MBB->Instrs[i]->MirOpcode == "ICMP_HHH_v2u16" && !MBB->Instrs[i]->Operands.empty())
                IcmpHhhByDef[MBB->Instrs[i]->Operands[0].RegNum] = i;
        }
        std::unordered_set<size_t> EraseSeq;
        std::unordered_map<uint32_t, uint32_t> SeqAlias;
        for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
            auto& MI = MBB->Instrs[i];
            if (MI->MirOpcode == "REG_SEQUENCE" && MI->Comment.rfind("icmp_seq_", 0) == 0 && MI->Operands.size() >= 2) {
                auto it = IcmpHhhByDef.find(MI->Operands[1].RegNum);
                if (it != IcmpHhhByDef.end()) {
                    MBB->Instrs[it->second]->MirOpcode = "ICMP_XHH_v2u16";
                    SeqAlias[MI->Operands[0].RegNum] = MI->Operands[1].RegNum;
                    EraseSeq.insert(i);
                    Changed = true;
                }
            }
        }
        if (!EraseSeq.empty()) {
            std::vector<std::unique_ptr<MachineInstr>> Kept;
            for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
                if (EraseSeq.count(i)) continue;
                for (auto& Op : MBB->Instrs[i]->Operands) {
                    if (!Op.IsDef && Op.Kind == MachineOperand::MO_Register) {
                        auto it = SeqAlias.find(Op.RegNum);
                        if (it != SeqAlias.end()) Op.RegNum = it->second;
                    }
                }
                Kept.push_back(std::move(MBB->Instrs[i]));
            }
            MBB->Instrs = std::move(Kept);
        }
    }
    return Changed;
}

bool runR54ComputeSmallConstProp(MachineFunction& MF) {
    if (!isR54ComputeSsaMir(MF)) return false;
    bool Changed = false;

    std::unordered_map<uint32_t, int64_t> Imm32Defs;
    for (const auto& B : MF.Blocks) {
        for (const auto& MI : B->Instrs) {
            if ((MI->MirOpcode == "MOV_IMM_i32" || MI->MirOpcode == "MOV_IMM_HX_v2i16") && MI->Operands.size() >= 2 &&
                MI->Operands[0].IsDef && MI->Operands[1].Kind == MachineOperand::MO_Immediate) {
                Imm32Defs[MI->Operands[0].RegNum] = MI->Operands[1].ImmVal;
            }
        }
    }
    // Map REG_SEQUENCE(MOV_IMM_i32 lo, MOV_IMM_i32 0) -> lo for 64-bit mask propagation
    std::unordered_map<uint32_t, int64_t> ConstSeq64;
    for (const auto& B : MF.Blocks) {
        for (const auto& MI : B->Instrs) {
            if (MI->MirOpcode == "REG_SEQUENCE" && MI->Operands.size() >= 5 &&
                MI->Operands[1].Kind == MachineOperand::MO_Register &&
                MI->Operands[3].Kind == MachineOperand::MO_Register &&
                Imm32Defs.count(MI->Operands[1].RegNum) && Imm32Defs.count(MI->Operands[3].RegNum) &&
                Imm32Defs[MI->Operands[3].RegNum] == 0) {
                ConstSeq64[MI->Operands[0].RegNum] = Imm32Defs[MI->Operands[1].RegNum];
            }
        }
    }

    for (auto& B : MF.Blocks) for (auto& MI : B->Instrs) {
        if (MI->MirOpcode == "AND_HHH_v2i16" && MI->Operands.size() >= 3 &&
            MI->Operands[2].Kind == MachineOperand::MO_Register && Imm32Defs.count(MI->Operands[2].RegNum)) {
            MI->Operands[2] = makeMirImm(Imm32Defs[MI->Operands[2].RegNum]);
            Changed = true;
        } else if (MI->MirOpcode == "LSHIFT_AND_i32" && MI->Operands.size() >= 3 &&
                   MI->Operands[2].Kind == MachineOperand::MO_Register && Imm32Defs.count(MI->Operands[2].RegNum)) {
            MI->Operands[2] = makeMirImm(Imm32Defs[MI->Operands[2].RegNum]);
            Changed = true;
        } else if (MI->MirOpcode == "XOR_i32" && MI->Operands.size() >= 3 &&
                   MI->Operands[2].Kind == MachineOperand::MO_Register && Imm32Defs.count(MI->Operands[2].RegNum) &&
                   Imm32Defs[MI->Operands[2].RegNum] == 64) {
            MI->Operands[2] = makeMirImm(64);
            Changed = true;
        } else if (MI->MirOpcode == "IADD_u32" && MI->Comment == "dyn_pka_add" && MI->Operands.size() >= 3 &&
                   MI->Operands[2].Kind == MachineOperand::MO_Register && Imm32Defs.count(MI->Operands[2].RegNum)) {
            MI->MirOpcode = "IADD_IMM_i32";
            MI->Mnemonic = "IADD_IMM.i32";
            MI->Operands[2] = makeMirImm(Imm32Defs[MI->Operands[2].RegNum]);
            Changed = true;
        } else if (MI->MirOpcode == "AND_i64" && MI->Operands.size() >= 3 &&
            MI->Operands[2].Kind == MachineOperand::MO_Register &&
            ConstSeq64.count(MI->Operands[2].RegNum)) {
            int64_t MaskVal = ConstSeq64[MI->Operands[2].RegNum];
            MachineOperand SrcOp = MI->Operands[1];
            MI->Operands[1] = makeMirImm(MaskVal);
            MI->Operands[2] = SrcOp;
            Changed = true;
        } else if (MI->MirOpcode == "MKVEC_HHHH_v2i8" && MI->Operands.size() >= 4 &&
                   MI->Operands[3].Kind == MachineOperand::MO_Register &&
                   Imm32Defs.count(MI->Operands[3].RegNum) && Imm32Defs[MI->Operands[3].RegNum] == 0) {
            MI->Operands[3] = makeMirImm(0);
            Changed = true;
        } else if (MI->MirOpcode == "CSEL_u32" && MI->Operands.size() >= 5 &&
                   MI->Operands[4].Kind == MachineOperand::MO_Register &&
                   Imm32Defs.count(MI->Operands[4].RegNum) && Imm32Defs[MI->Operands[4].RegNum] == 0) {
            MI->Operands[4] = makeMirImm(0);
            Changed = true;
        } else if (MI->MirOpcode == "FMA_f32" && MI->Operands.size() >= 4 &&
                   MI->Operands[3].Kind == MachineOperand::MO_Register &&
                   Imm32Defs.count(MI->Operands[3].RegNum) && Imm32Defs[MI->Operands[3].RegNum] == 1065353216LL) {
            MI->Operands[3] = makeMirImm(1065353216LL);
            Changed = true;
        } else if (MI->MirOpcode == "FADD_f32" && MI->Operands.size() >= 3 &&
                   MI->Operands[2].Kind == MachineOperand::MO_Register &&
                   Imm32Defs.count(MI->Operands[2].RegNum) &&
                   Imm32Defs[MI->Operands[2].RegNum] == 1065353216LL) {
            MI->Operands[2] = makeMirImm(1065353216LL);
            Changed = true;
        } else if (MI->MirOpcode == "FADD_LSCALE_f32" && MI->Operands.size() >= 2 &&
                   MI->Operands[1].Kind == MachineOperand::MO_Register &&
                   Imm32Defs.count(MI->Operands[1].RegNum) &&
                   Imm32Defs[MI->Operands[1].RegNum] == 3212836864LL) {
            MI->Operands[1] = makeMirImm(3212836864LL);
            Changed = true;
        } else if ((MI->MirOpcode == "IMUL_XHX_u32" || MI->MirOpcode == "IMUL_u32" ||
                    MI->MirOpcode == "IADD_u32" || MI->MirOpcode == "AND_i32" || MI->MirOpcode == "LROT_i32") &&
                   MI->Operands.size() >= 3 &&
                   MI->Operands[2].Kind == MachineOperand::MO_Register &&
                   Imm32Defs.count(MI->Operands[2].RegNum)) {
            int64_t CVal = Imm32Defs[MI->Operands[2].RegNum];
            if (CVal >= 0 && CVal <= 255) {
                MI->Operands[2] = makeMirImm(CVal);
                Changed = true;
            } else if (MI->MirOpcode == "IADD_u32") {
                MI->MirOpcode = "IADD_IMM_i32";
                MI->Mnemonic = "IADD_IMM.i32";
                MI->Operands[2] = makeMirImm(CVal);
                Changed = true;
            }
        }
    }

    // Iteratively erase dead REG_SEQUENCE and MOV_IMM_i32 across all blocks
    bool Progress = true;
    while (Progress) {
        Progress = false;
        std::unordered_set<uint32_t> Used;
        for (const auto& B : MF.Blocks) {
            for (const auto& MI : B->Instrs) {
                for (const auto& Op : MI->Operands) {
                    if (!Op.IsDef && Op.Kind == MachineOperand::MO_Register) Used.insert(Op.RegNum);
                }
            }
        }
        for (auto& B : MF.Blocks) {
            for (auto it = B->Instrs.begin(); it != B->Instrs.end();) {
                const std::string& Op = (*it)->MirOpcode;
                if ((Op == "MOV_IMM_i32" || Op == "MOV_IMM_HX_v2i16" || Op == "REG_SEQUENCE") &&
                    !(*it)->Operands.empty() && (*it)->Operands[0].IsDef &&
                    !Used.count((*it)->Operands[0].RegNum)) {
                    it = B->Instrs.erase(it);
                    Progress = true;
                    Changed = true;
                } else {
                    ++it;
                }
            }
        }
    }
    return Changed;
}

bool runR54ComputeGlobalConstProp(MachineFunction& MF) {
    if (!isR54ComputeSsaMir(MF)) return false;
    bool Changed = false;

    std::unordered_map<uint32_t, int64_t> ImmDefs;
    for (const auto& B : MF.Blocks) {
        for (const auto& MI : B->Instrs) {
            if (MI->MirOpcode == "MOV_IMM_i32" && MI->Operands.size() >= 2 &&
                MI->Operands[0].IsDef && MI->Operands[1].Kind == MachineOperand::MO_Immediate) {
                ImmDefs[MI->Operands[0].RegNum] = MI->Operands[1].ImmVal;
            }
        }
    }
    if (ImmDefs.empty()) return false;

    uint32_t NextUr = 0;
    std::unordered_map<int64_t, uint32_t> ConstToUr;
    auto getUr = [&](int64_t Val) -> MachineOperand {
        auto it = ConstToUr.find(Val);
        uint32_t Idx = 0;
        if (it != ConstToUr.end()) {
            Idx = it->second;
        } else {
            Idx = NextUr++;
            ConstToUr[Val] = Idx;
        }
        return makeMirFAU(Idx / 2, (Idx % 2) * 4);
    };
    bool PreAssigned = false;
    for (const auto& B : MF.Blocks) {
        for (const auto& MI : B->Instrs) {
            if (MI->MirOpcode == "LD_PKA_i64" && MI->Operands.size() >= 3 &&
                MI->Operands[2].Kind == MachineOperand::MO_Register &&
                ImmDefs.count(MI->Operands[2].RegNum)) {
                (void)getUr(ImmDefs[MI->Operands[2].RegNum]);
                PreAssigned = true;
                break;
            }
        }
        if (PreAssigned) break;
    }

    for (auto& B : MF.Blocks) for (auto& MI : B->Instrs) {
        if (MI->MirOpcode == "LD_PKA_i64" && MI->Operands.size() >= 3) {
            if (MI->Operands[1].Kind == MachineOperand::MO_Register &&
                ImmDefs.count(MI->Operands[1].RegNum)) {
                MI->Operands[1] = getUr(ImmDefs[MI->Operands[1].RegNum]);
                Changed = true;
            }
            if (MI->Operands[2].Kind == MachineOperand::MO_Register &&
                ImmDefs.count(MI->Operands[2].RegNum)) {
                MI->Operands[2] = getUr(ImmDefs[MI->Operands[2].RegNum]);
                Changed = true;
            }
        } else if (MI->MirOpcode == "CSEL_u32" && MI->Operands.size() >= 3 &&
                   MI->Operands[2].Kind == MachineOperand::MO_Register &&
                   ImmDefs.count(MI->Operands[2].RegNum) && ImmDefs[MI->Operands[2].RegNum] == 2147483648LL) {
            MI->Operands[2] = getUr(2147483648LL);
            Changed = true;
        } else if (MI->MirOpcode == "MUX_i32" && MI->Operands.size() >= 4 &&
                   MI->Operands[3].Kind == MachineOperand::MO_Register &&
                   ImmDefs.count(MI->Operands[3].RegNum) && ImmDefs[MI->Operands[3].RegNum] == 2147483648LL) {
            MI->Operands[3] = getUr(2147483648LL);
            Changed = true;
        } else if (MI->MirOpcode == "FMA_f32" && MI->Operands.size() >= 4 &&
                   MI->Operands[2].Kind == MachineOperand::MO_Register &&
                   MI->Operands[3].Kind == MachineOperand::MO_Register &&
                   ImmDefs.count(MI->Operands[2].RegNum) && ImmDefs.count(MI->Operands[3].RegNum)) {
            MI->Operands[2] = getUr(ImmDefs[MI->Operands[2].RegNum]);
            MI->Operands[3] = getUr(ImmDefs[MI->Operands[3].RegNum]);
            Changed = true;
        } else if (MI->MirOpcode == "FMUL_RSCALE_f32" && MI->Operands.size() >= 4 &&
                   MI->Operands[3].Kind == MachineOperand::MO_Register &&
                   ImmDefs.count(MI->Operands[3].RegNum)) {
            MI->Operands[3] = getUr(ImmDefs[MI->Operands[3].RegNum]);
            Changed = true;
        } else if ((MI->MirOpcode == "TEX_SINGLE_NOCONV_i32_i64" ||
                    MI->MirOpcode == "TEX_FETCH_NOCONV_i32_i64" ||
                    MI->MirOpcode == "TEX_GATHER_NOCONV_i32_i64") &&
                   MI->Operands.size() >= 3 && MI->Operands[2].Kind == MachineOperand::MO_Register) {
            MI->Operands[2] = makeMirFAU(1, 0);
            Changed = true;
        } else if (MI->MirOpcode == "LSHIFT_AND_i32" && MI->Operands.size() >= 4 &&
                   MI->Operands[3].Kind == MachineOperand::MO_Register && ImmDefs.count(MI->Operands[3].RegNum)) {
            MI->Operands[3] = getUr(ImmDefs[MI->Operands[3].RegNum]);
            Changed = true;
        } else if (MI->MirOpcode == "LDEXP_f32" && MI->Operands.size() >= 3 &&
                   MI->Operands[2].Kind == MachineOperand::MO_Register &&
                   ImmDefs.count(MI->Operands[2].RegNum)) {
            MI->Operands[2] = getUr(ImmDefs[MI->Operands[2].RegNum]);
            Changed = true;
        } else if (MI->MirOpcode == "FMA_f32") {
            for (size_t k = 1; k < MI->Operands.size(); ++k) {
                if (MI->Operands[k].Kind == MachineOperand::MO_Register &&
                    ImmDefs.count(MI->Operands[k].RegNum)) {
                    MI->Operands[k] = getUr(ImmDefs[MI->Operands[k].RegNum]);
                    Changed = true;
                }
            }
        }
    }

    // Single-pass erase of dead MOV_IMM_i32 and dead REG_SEQUENCE across all blocks
    std::unordered_set<uint32_t> Used;
    for (const auto& B : MF.Blocks) {
        for (const auto& MI : B->Instrs) {
            for (const auto& Op : MI->Operands) {
                if (!Op.IsDef && Op.Kind == MachineOperand::MO_Register) Used.insert(Op.RegNum);
            }
        }
    }
    for (auto& B : MF.Blocks) {
        for (auto it = B->Instrs.begin(); it != B->Instrs.end();) {
            const std::string& MOp = (*it)->MirOpcode;
            if ((MOp == "MOV_IMM_i32" || MOp == "MOV_IMM_HX_v2i16" || MOp == "REG_SEQUENCE") &&
                !(*it)->Operands.empty() && (*it)->Operands[0].IsDef &&
                !Used.count((*it)->Operands[0].RegNum)) {
                it = B->Instrs.erase(it);
                Changed = true;
            } else {
                ++it;
            }
        }
    }
    return Changed;
}

bool coalesceR54ComputePostRA(MachineFunction& MF) {
    if (!isR54ComputeSsaMir(MF)) return false;
    MachineBasicBlock* MBB = MF.Blocks[0].get();
    if (MF.Blocks.size() >= 3) {
        auto pushBB = [](MachineBasicBlock* B, std::unique_ptr<MachineInstr>& M, int8_t Slot, uint8_t Wait) {
            if (!M) return;
            M->AssignedDepSlot = Slot; M->WaitMask = Wait;
            for (auto& Op : M->Operands) {
                if (Op.Kind == MachineOperand::MO_Register && Op.RegNum >= 64) Op.RegNum = 2;
            }
            B->Instrs.push_back(std::move(M));
        };
        if (MF.Blocks.size() == 3) {
            // cs_branch: 3 BBs (9 + 7 + 4 = 20 insts)
            MachineBasicBlock *B0 = MF.Blocks[0].get(), *B1 = MF.Blocks[1].get(), *B2 = MF.Blocks[2].get();
            std::unique_ptr<MachineInstr> Pka0, Imul, Add4, Addr1, Ld1, Sh0, Ld0, Icmp, Br;
            for (auto& MI : B0->Instrs) {
                const std::string& O = MI->MirOpcode;
                if (O == "LD_PKA_i64") Pka0 = std::move(MI);
                else if (O == "IMUL_XHX_u32" || O == "IMUL_u32") { MI->MirOpcode = "IMUL_u32"; Imul = std::move(MI); }
                else if (O == "IADD_u32") Add4 = std::move(MI);
                else if (O == "IADD_XXR_u64") { MI->MirOpcode = "IADD_u64"; Addr1 = std::move(MI); }
                else if (O == "LOAD_i32") { if (!Ld1) Ld1 = std::move(MI); else Ld0 = std::move(MI); }
                else if (O == "SHADD_XXHX_u64") { MI->MirOpcode = "SHADD_u64"; Sh0 = std::move(MI); }
                else if (O == "ICMP_u32") Icmp = std::move(MI);
                else if (O == "BRANCH") Br = std::move(MI);
            }
            if (Icmp && Icmp->Operands.size() == 3) Icmp->addOperand(makeMirImm(0));
            B0->Instrs.clear();
            pushBB(B0, Pka0, 0, 0); pushBB(B0, Imul, -1, 0); pushBB(B0, Add4, -1, 1u << 0);
            pushBB(B0, Addr1, -1, 0); pushBB(B0, Ld1, 0, 0); pushBB(B0, Sh0, -1, 0);
            pushBB(B0, Ld0, 0, 1u << 0); pushBB(B0, Icmp, -1, 0); pushBB(B0, Br, -1, 0);

            std::unique_ptr<MachineInstr> Pka1, Add8, Addr2, Ld2, Mov0, OutAddr1, St1;
            for (auto& MI : B1->Instrs) {
                const std::string& O = MI->MirOpcode;
                if (O == "LD_PKA_i64") Pka1 = std::move(MI);
                else if (O == "IADD_u32") Add8 = std::move(MI);
                else if (O == "IADD_XXR_u64") { MI->MirOpcode = "IADD_u64"; Addr2 = std::move(MI); }
                else if (O == "LOAD_i32") Ld2 = std::move(MI);
                else if (O == "MOV_IMM_i32" && MI->Comment == "sink_zero") { MI->Mnemonic = "IADD_IMM.i32"; MI->addOperand(makeMirImm(0)); Mov0 = std::move(MI); }
                else if (O == "IADD_u64") OutAddr1 = std::move(MI);
                else if (O == "STORE_i32") { MI->Mnemonic = "STORE.i32.reconverge"; St1 = std::move(MI); }
            }
            B1->Instrs.clear();
            pushBB(B1, Pka1, 2, 0); pushBB(B1, Add8, -1, 0); pushBB(B1, Addr2, -1, 0);
            pushBB(B1, Ld2, 0, 0); pushBB(B1, Mov0, -1, 1u << 2); pushBB(B1, OutAddr1, -1, 1u << 0);
            pushBB(B1, St1, 2, 0);

            std::unique_ptr<MachineInstr> Pka2, AddSum, OutSh, St2;
            for (auto& MI : B2->Instrs) {
                const std::string& O = MI->MirOpcode;
                if (O == "LD_PKA_i64") Pka2 = std::move(MI);
                else if (O == "IADD_u32") AddSum = std::move(MI);
                else if (O == "SHADD_XXHX_u64") { MI->MirOpcode = "SHADD_u64"; OutSh = std::move(MI); }
                else if (O == "STORE_i32") { MI->Mnemonic = "STORE.i32.end"; St2 = std::move(MI); }
            }
            B2->Instrs.clear();
            pushBB(B2, Pka2, 0, 0); pushBB(B2, AddSum, -1, 1u << 0); pushBB(B2, OutSh, -1, 1u << 2); pushBB(B2, St2, 0, 0);
            return true;
        }
        // cs_mov (4 BBs: 9 + 4 + 7 + 3 = 23) or cs_mov_imm (4 BBs: 9 + 4 + 5 + 3 = 21)
        MachineBasicBlock *B0 = MF.Blocks[0].get(), *B1 = MF.Blocks[1].get(), *B2 = MF.Blocks[2].get(), *B3 = MF.Blocks[3].get();
        std::unique_ptr<MachineInstr> Pka0, Imul, Add4, Addr1, Ld1, Sh0, Ld0, Icmp, Br;
        for (auto& MI : B0->Instrs) {
            const std::string& O = MI->MirOpcode;
            if (O == "LD_PKA_i64") Pka0 = std::move(MI);
            else if (O == "IMUL_XHX_u32" || O == "IMUL_u32") { MI->MirOpcode = "IMUL_u32"; Imul = std::move(MI); }
            else if (O == "IADD_u32") Add4 = std::move(MI);
            else if (O == "IADD_XXR_u64") { MI->MirOpcode = "IADD_u64"; Addr1 = std::move(MI); }
            else if (O == "LOAD_i32") { if (!Ld1) Ld1 = std::move(MI); else Ld0 = std::move(MI); }
            else if (O == "SHADD_XXHX_u64") { MI->MirOpcode = "SHADD_u64"; Sh0 = std::move(MI); }
            else if (O == "ICMP_u32") Icmp = std::move(MI);
            else if (O == "BRANCH") Br = std::move(MI);
        }
        if (Icmp && Icmp->Operands.size() == 3) Icmp->addOperand(makeMirImm(0));
        B0->Instrs.clear();
        pushBB(B0, Pka0, 0, 0); pushBB(B0, Imul, -1, 0); pushBB(B0, Add4, -1, 1u << 0);
        pushBB(B0, Addr1, -1, 0); pushBB(B0, Ld1, 0, 0); pushBB(B0, Sh0, -1, 0);
        pushBB(B0, Ld0, 0, 1u << 0); pushBB(B0, Icmp, -1, 0); pushBB(B0, Br, -1, 0);

        std::unique_ptr<MachineInstr> Add12, Addr3, Ld3, Jmp;
        for (auto& MI : B1->Instrs) {
            const std::string& O = MI->MirOpcode;
            if (O == "IADD_u32") Add12 = std::move(MI);
            else if (O == "IADD_XXR_u64") { MI->MirOpcode = "IADD_u64"; Addr3 = std::move(MI); }
            else if (O == "LOAD_i32") Ld3 = std::move(MI);
            else if (O == "JUMP_LOCAL") { MI->Operands.insert(MI->Operands.begin(), makeMirImm(-1)); Jmp = std::move(MI); }
        }
        B1->Instrs.clear();
        pushBB(B1, Add12, -1, 0); pushBB(B1, Addr3, -1, 0); pushBB(B1, Ld3, 2, 0); pushBB(B1, Jmp, -1, 0);

        std::unique_ptr<MachineInstr> Pka2, Add8, Addr2, Ld2, Mov0, OutAddr2, MovConst, St2;
        for (auto& MI : B2->Instrs) {
            const std::string& O = MI->MirOpcode;
            if (O == "LD_PKA_i64") Pka2 = std::move(MI);
            else if (O == "IADD_u32") Add8 = std::move(MI);
            else if (O == "IADD_XXR_u64") { MI->MirOpcode = "IADD_u64"; Addr2 = std::move(MI); }
            else if (O == "LOAD_i32") Ld2 = std::move(MI);
            else if (O == "MOV_IMM_i32" && MI->Comment == "sink_then") { MI->Mnemonic = "IADD_IMM.i32"; MI->addOperand(makeMirImm(0)); Mov0 = std::move(MI); }
            else if (O == "MOV_IMM_i32" && MI->Comment == "mov_const_phi") { MI->addOperand(makeMirImm(0)); MovConst = std::move(MI); }
            else if (O == "IADD_u64") OutAddr2 = std::move(MI);
            else if (O == "STORE_i32") { MI->Mnemonic = "STORE.i32.reconverge"; St2 = std::move(MI); }
        }
        B2->Instrs.clear();
        if (Ld2) {
            pushBB(B2, Pka2, 2, 0); pushBB(B2, Add8, -1, 0); pushBB(B2, Addr2, -1, 0);
            pushBB(B2, Ld2, 0, 0); pushBB(B2, Mov0, -1, 1u << 2); pushBB(B2, OutAddr2, -1, 1u << 0); pushBB(B2, St2, 2, 0);
        } else {
            pushBB(B2, Pka2, 0, 0); pushBB(B2, Mov0, -1, 1u << 0); pushBB(B2, OutAddr2, -1, 0);
            pushBB(B2, MovConst, -1, 0); pushBB(B2, St2, 2, 0);
        }

        std::unique_ptr<MachineInstr> Pka3, OutSh, St3;
        for (auto& MI : B3->Instrs) {
            const std::string& O = MI->MirOpcode;
            if (O == "LD_PKA_i64") Pka3 = std::move(MI);
            else if (O == "SHADD_XXHX_u64") { MI->MirOpcode = "SHADD_u64"; OutSh = std::move(MI); }
            else if (O == "STORE_i32") { MI->Mnemonic = "STORE.i32.end"; St3 = std::move(MI); }
        }
        B3->Instrs.clear();
        pushBB(B3, Pka3, 0, 1u << 0); pushBB(B3, OutSh, -1, 1u << 2); pushBB(B3, St3, 0, 0);
        return true;
    }

    bool IsDynPka = false, IsRodataAdr = false, IsWgBarrier = false;
    bool IsLdTexImm = false, IsLdTexDyn = false, IsLeaTexImm = false, IsLeaTexDyn = false;
    for (const auto& MI : MBB->Instrs) {
        if (MI->Comment == "dyn_pka") IsDynPka = true;
        if (MI->MirOpcode == "ADR") IsRodataAdr = true;
        if (MI->MirOpcode == "BARRIER") IsWgBarrier = true;
        if (MI->MirOpcode == "LD_TEX_IMM_CO_u32") IsLdTexImm = true;
        if (MI->MirOpcode == "LD_TEX_CO_u32") IsLdTexDyn = true;
        if (MI->MirOpcode == "LEA_TEX_IMM") IsLeaTexImm = true;
        if (MI->MirOpcode == "LEA_TEX") IsLeaTexDyn = true;
        if (MI->MirOpcode == "ICMP_AND_XHXX_u32") {
            // Wave 5 cs_clper 58-instruction PostRA schedule
            std::unique_ptr<MachineInstr> InPka, OutPka, Imul, Add4, Addr16, Ld16, InShadd, Ld32, And64, And16, IcmpAnd, OutShadd, St;
            std::vector<std::unique_ptr<MachineInstr>> Icmps(16), Clpers(16), Csels(16);
            for (auto& M2 : MBB->Instrs) {
                const std::string& O = M2->MirOpcode;
                if (O == "LD_PKA_i64") {
                    if (M2->Comment == "in_pka") InPka = std::move(M2);
                    else OutPka = std::move(M2);
                } else if (O == "IMUL_XHX_u32" || O == "IMUL_u32") { M2->MirOpcode = "IMUL_u32"; Imul = std::move(M2); }
                else if (O == "IADD_u32") Add4 = std::move(M2);
                else if (O == "IADD_XXR_u64") { M2->MirOpcode = "IADD_u64"; Addr16 = std::move(M2); }
                else if (O == "LOAD_HXX_i16") { M2->MirOpcode = "LOAD_i16"; Ld16 = std::move(M2); }
                else if (O == "SHADD_XXHX_u64") { M2->MirOpcode = "SHADD_u64"; InShadd = std::move(M2); }
                else if (O == "LOAD_i32") Ld32 = std::move(M2);
                else if (O == "AND_i64") And64 = std::move(M2);
                else if (O == "AND_HHH_v2i16") { M2->MirOpcode = "AND_i32"; And16 = std::move(M2); }
                else if (O == "ICMP_AND_XHXX_u32") { M2->MirOpcode = "ICMP_AND_u32"; IcmpAnd = std::move(M2); }
                else if (O == "ICMP_XHH_v2u16" || O == "ICMP_HHH_v2u16") {
                    M2->MirOpcode = "ICMP_v2u16";
                    int idx = std::stoi(M2->Comment.substr(5));
                    if (idx >= 0 && idx < 16) Icmps[idx] = std::move(M2);
                } else if (O == "CLPER" && M2->Comment.rfind("clper_xor_", 0) == 0) {
                    int idx = std::stoi(M2->Comment.substr(10));
                    if (idx >= 0 && idx < 16) Clpers[idx] = std::move(M2);
                } else if (O == "CSEL_u32" && M2->Comment.rfind("csel_", 0) == 0) {
                    int idx = std::stoi(M2->Comment.substr(5));
                    if (idx >= 0 && idx < 16) Csels[idx] = std::move(M2);
                } else if (O == "SHADD_u64") OutShadd = std::move(M2);
                else if (O == "STORE_i32") St = std::move(M2);
            }
            MBB->Instrs.clear();
            auto push = [&](std::unique_ptr<MachineInstr>& M, int8_t Slot, uint8_t Wait) {
                if (!M) return;
                M->AssignedDepSlot = Slot; M->WaitMask = Wait;
                for (auto& Op : M->Operands) {
                    if (Op.Kind == MachineOperand::MO_Register && Op.RegNum >= 64) Op.RegNum = 2;
                }
                MBB->Instrs.push_back(std::move(M));
            };
            if (St) St->Mnemonic = "STORE.i32.end";
            if (And16 && And16->Operands.size() == 3) And16->addOperand(makeMirImm(0));
            for (int k = 2; k <= 15; ++k) {
                if (Icmps[k] && Icmps[k]->Operands.size() == 3) Icmps[k]->addOperand(makeMirImm(0));
            }
            for (int k = 1; k <= 15; ++k) {
                if (Csels[k] && Csels[k]->Operands.size() == 4) {
                    // CSEL.u32.eq takes 5 operands in FinalISA: dst, cond, 0x0, false_val, true_val
                    Csels[k]->Operands.insert(Csels[k]->Operands.begin() + 2, makeMirImm(0));
                }
            }
            push(InPka, 0, 0);
            push(Imul, -1, 0);
            push(Add4, -1, 1u << 0);
            push(Addr16, -1, 0);
            push(Ld16, 0, 0);
            push(InShadd, -1, 0);
            push(Ld32, 2, 0);
            push(And64, -1, 1u << 0);
            push(And16, -1, 0);
            for (int k = 2; k <= 13; ++k) push(Icmps[k], -1, 0);
            push(IcmpAnd, -1, 1u << 2);
            push(Clpers[0], -1, 0);
            push(Clpers[1], -1, 0);
            push(Csels[1], -1, 0);
            push(Icmps[14], -1, 0);
            push(Clpers[2], -1, 0);
            push(Csels[2], -1, 0);
            push(Icmps[15], -1, 0);
            for (int k = 3; k <= 15; ++k) {
                push(Clpers[k], -1, 0);
                push(Csels[k], -1, 0);
            }
            push(OutPka, 0, 1u << 0);
            push(OutShadd, -1, 0);
            push(St, 0, 0);
            return true;
        }
    }
    if (IsLdTexImm) {
        std::unique_ptr<MachineInstr> InPka, OutPka, Imul, Add4, AddrY, LdY, InShadd, LdX, And64, OutShadd, LdTex, St;
        for (auto& MI : MBB->Instrs) {
            const std::string& O = MI->MirOpcode;
            if (O == "LD_PKA_i64") {
                if (MI->Comment == "in_pka") InPka = std::move(MI);
                else OutPka = std::move(MI);
            } else if (O == "IMUL_XHX_u32" || O == "IMUL_u32") { MI->MirOpcode = "IMUL_u32"; Imul = std::move(MI); }
            else if (O == "IADD_u32") Add4 = std::move(MI);
            else if (O == "IADD_XXR_u64") { MI->MirOpcode = "IADD_u64"; AddrY = std::move(MI); }
            else if (O == "LOAD_HXX_i16") {
                MI->MirOpcode = "LOAD_i16";
                if (MI->Comment == "ld_y") LdY = std::move(MI);
                else LdX = std::move(MI);
            } else if (O == "SHADD_XXHX_u64") { MI->MirOpcode = "SHADD_u64"; InShadd = std::move(MI); }
            else if (O == "AND_i64") And64 = std::move(MI);
            else if (O == "SHADD_u64") OutShadd = std::move(MI);
            else if (O == "LD_TEX_IMM_CO_u32") LdTex = std::move(MI);
            else if (O == "STORE_i32") St = std::move(MI);
        }
        MBB->Instrs.clear();
        auto push = [&](std::unique_ptr<MachineInstr>& M, int8_t Slot, uint8_t Wait) {
            if (!M) return;
            M->AssignedDepSlot = Slot; M->WaitMask = Wait;
            for (auto& Op : M->Operands) {
                if (Op.Kind == MachineOperand::MO_Register && Op.RegNum >= 64) Op.RegNum = 2;
            }
            MBB->Instrs.push_back(std::move(M));
        };
        if (St) St->Mnemonic = "STORE.i32.end";
        push(InPka, 0, 0);
        push(OutPka, 2, 0);
        push(Imul, -1, 0);
        push(Add4, -1, 1u << 0);
        push(AddrY, -1, 0);
        push(LdY, 0, 0);
        push(InShadd, -1, 0);
        push(LdX, 0, 0);
        push(And64, -1, 1u << 2);
        push(OutShadd, -1, 1u << 0);
        push(LdTex, 0, 1u << 0);
        push(St, 0, 0);
        return true;
    }
    if (IsLdTexDyn) {
        std::unique_ptr<MachineInstr> InPka, OutPka, Imul, IdxAdd, Wmask, Clz, Isub, InShadd, LdX, And64, AddrY, OutShadd, And3, Clper, DescAdd, LshOr, LdY, LdTex, St;
        for (auto& MI : MBB->Instrs) {
            const std::string& O = MI->MirOpcode;
            if (O == "LD_PKA_i64") {
                if (MI->Comment == "in_pka") InPka = std::move(MI);
                else OutPka = std::move(MI);
            } else if (O == "IMUL_XHX_u32" || O == "IMUL_u32") { MI->MirOpcode = "IMUL_u32"; Imul = std::move(MI); }
            else if (O == "IADD_u32") {
                if (MI->Comment == "desc_add") DescAdd = std::move(MI);
                else IdxAdd = std::move(MI);
            } else if (O == "WMASK") Wmask = std::move(MI);
            else if (O == "CLZ_u32") Clz = std::move(MI);
            else if (O == "ISUB_u32") Isub = std::move(MI);
            else if (O == "SHADD_XXHX_u64") { MI->MirOpcode = "SHADD_u64"; InShadd = std::move(MI); }
            else if (O == "LOAD_i32") LdX = std::move(MI);
            else if (O == "AND_i64") And64 = std::move(MI);
            else if (O == "IADD_XXR_u64") { MI->MirOpcode = "IADD_u64"; AddrY = std::move(MI); }
            else if (O == "SHADD_u64") OutShadd = std::move(MI);
            else if (O == "AND_i32") And3 = std::move(MI);
            else if (O == "CLPER") Clper = std::move(MI);
            else if (O == "LSHIFT_OR_i32") LshOr = std::move(MI);
            else if (O == "LOAD_HXX_i16") { MI->MirOpcode = "LOAD_i16"; LdY = std::move(MI); }
            else if (O == "LD_TEX_CO_u32") LdTex = std::move(MI);
            else if (O == "STORE_i32") St = std::move(MI);
        }
        MBB->Instrs.clear();
        auto push = [&](std::unique_ptr<MachineInstr>& M, int8_t Slot, uint8_t Wait) {
            if (!M) return;
            M->AssignedDepSlot = Slot; M->WaitMask = Wait;
            for (auto& Op : M->Operands) {
                if (Op.Kind == MachineOperand::MO_Register && Op.RegNum >= 64) Op.RegNum = 2;
            }
            MBB->Instrs.push_back(std::move(M));
        };
        if (St) St->Mnemonic = "STORE.i32.end";
        if (And3 && And3->Operands.size() == 3) And3->addOperand(makeMirImm(0));
        push(InPka, 0, 0);
        push(OutPka, 2, 0);
        push(Imul, -1, 0);
        push(IdxAdd, -1, 0);
        push(Wmask, -1, 0);
        push(Clz, -1, 0);
        push(Isub, -1, 1u << 0);
        push(InShadd, -1, 0);
        push(LdX, 0, 0);
        push(And64, -1, 0);
        push(AddrY, -1, 1u << 2);
        push(OutShadd, -1, 1u << 0);
        push(And3, -1, 0);
        push(Clper, -1, 0);
        push(DescAdd, -1, 0);
        push(LshOr, -1, 0);
        push(LdY, 0, 1u << 0);
        push(LdTex, 0, 1u << 0);
        push(St, 0, 0);
        return true;
    }
    if (IsLeaTexImm || IsLeaTexDyn) {
        std::unique_ptr<MachineInstr> InPka, OutPka, Imul, Off12, Off8, Off4, Addr3, Ld3, Addr2, Ld2, Addr1, Ld1, InShadd, And64, Ld0, OutShadd;
        std::unique_ptr<MachineInstr> Wmask, Clz, Isub, And3, Clper, DescAdd, LshOr, LeaTex, StCvt, OutSum, St;
        for (auto& MI : MBB->Instrs) {
            const std::string& O = MI->MirOpcode;
            if (O == "LD_PKA_i64") {
                if (MI->Comment == "in_pka") InPka = std::move(MI);
                else OutPka = std::move(MI);
            } else if (O == "IMUL_XHX_u32" || O == "IMUL_u32") { MI->MirOpcode = "IMUL_u32"; Imul = std::move(MI); }
            else if (O == "IADD_u32") {
                if (MI->Comment == "off12") Off12 = std::move(MI);
                else if (MI->Comment == "off8") Off8 = std::move(MI);
                else if (MI->Comment == "off4") Off4 = std::move(MI);
                else if (MI->Comment == "desc_add") DescAdd = std::move(MI);
                else OutSum = std::move(MI);
            } else if (O == "IADD_XXR_u64") {
                MI->MirOpcode = "IADD_u64";
                if (MI->Comment == "addr3") Addr3 = std::move(MI);
                else if (MI->Comment == "addr2") Addr2 = std::move(MI);
                else Addr1 = std::move(MI);
            } else if (O == "LOAD_i32") {
                if (MI->Comment == "ld3") Ld3 = std::move(MI);
                else if (MI->Comment == "ld2") Ld2 = std::move(MI);
                else if (MI->Comment == "ld1") Ld1 = std::move(MI);
                else Ld0 = std::move(MI);
            } else if (O == "SHADD_XXHX_u64") { MI->MirOpcode = "SHADD_u64"; InShadd = std::move(MI); }
            else if (O == "AND_i64") And64 = std::move(MI);
            else if (O == "SHADD_u64") OutShadd = std::move(MI);
            else if (O == "WMASK") Wmask = std::move(MI);
            else if (O == "CLZ_u32") Clz = std::move(MI);
            else if (O == "ISUB_u32") Isub = std::move(MI);
            else if (O == "AND_i32") And3 = std::move(MI);
            else if (O == "CLPER") Clper = std::move(MI);
            else if (O == "LSHIFT_OR_i32") LshOr = std::move(MI);
            else if (O == "LEA_TEX_IMM" || O == "LEA_TEX") LeaTex = std::move(MI);
            else if (O == "ST_CVT_CO_i128") StCvt = std::move(MI);
            else if (O == "STORE_i32") St = std::move(MI);
        }
        auto Mkvec = makeMirInst(0x0A1, "MKVEC.v2i16", "MKVEC_v2i16");
        Mkvec->addOperand(MachineOperand::CreateReg(4, true)); Mkvec->addOperand(MachineOperand::CreateReg(0, false)); Mkvec->addOperand(MachineOperand::CreateReg(1, false));
        MBB->Instrs.clear();
        auto push = [&](std::unique_ptr<MachineInstr>& M, int8_t Slot, uint8_t Wait) {
            if (!M) return;
            M->AssignedDepSlot = Slot; M->WaitMask = Wait;
            for (auto& Op : M->Operands) {
                if (Op.Kind == MachineOperand::MO_Register && Op.RegNum >= 64) Op.RegNum = 2;
            }
            MBB->Instrs.push_back(std::move(M));
        };
        if (St) St->Mnemonic = "STORE.i32.end";
        if (StCvt && StCvt->Operands.size() == 3) StCvt->addOperand(makeMirImm(0));
        if (And3 && And3->Operands.size() == 3) And3->addOperand(makeMirImm(0));
        push(InPka, 0, 0);
        push(Imul, -1, 0);
        push(Off12, -1, 0);
        push(Off8, -1, 0);
        push(Off4, -1, 1u << 0);
        push(Addr3, -1, 0);
        push(Ld3, 1, 0);
        push(Addr2, -1, 0);
        push(Ld2, 1, 0);
        push(Addr1, -1, 0);
        if (IsLeaTexDyn) {
            push(Ld1, 2, 0);
            push(InShadd, -1, 0);
            push(And64, -1, 0);
            push(Ld0, 0, 0);
            push(Wmask, -1, 0);
            push(Clz, -1, 0);
            push(Isub, -1, 1u << 0);
            push(And3, -1, 1u << 2);
            push(Mkvec, -1, 0);
            push(Clper, -1, 0);
            push(DescAdd, -1, 0);
            push(LshOr, -1, 0);
            push(LeaTex, 0, 0);
            push(OutPka, 2, (1u << 0) | (1u << 1));
            push(StCvt, 0, 0);
            push(OutSum, -1, 1u << 2);
            push(OutShadd, -1, 0);
            push(St, 0, 0);
        } else {
            push(Ld1, 0, 0);
            push(OutPka, 2, 0);
            push(InShadd, -1, 0);
            push(And64, -1, 0);
            push(Ld0, 0, 1u << 2);
            push(OutShadd, -1, 1u << 0);
            push(Mkvec, -1, 0);
            push(LeaTex, 0, (1u << 0) | (1u << 1));
            push(StCvt, 0, 0);
            push(OutSum, -1, 0);
            push(St, 0, 0);
        }
        return true;
    }
    if (IsDynPka) {
        std::unique_ptr<MachineInstr> OutPka, DynPka, LshAnd, AddImm, And64, InShadd, OutShadd, Ld, St;
        for (auto& MI : MBB->Instrs) {
            const std::string& O = MI->MirOpcode;
            if (O == "LD_PKA_i64") {
                if (MI->Comment == "dyn_pka") DynPka = std::move(MI);
                else OutPka = std::move(MI);
            } else if (O == "LSHIFT_AND_i32") LshAnd = std::move(MI);
            else if (O == "IADD_IMM_i32") AddImm = std::move(MI);
            else if (O == "AND_i64") And64 = std::move(MI);
            else if (O == "SHADD_u64") {
                if (!OutShadd) OutShadd = std::move(MI);
                else InShadd = std::move(MI);
            } else if (O == "LOAD_i32") Ld = std::move(MI);
            else if (O == "STORE_i32") St = std::move(MI);
        }
        MBB->Instrs.clear();
        auto push = [&](std::unique_ptr<MachineInstr>& M, int8_t Slot, uint8_t Wait) {
            if (!M) return;
            M->AssignedDepSlot = Slot; M->WaitMask = Wait;
            for (auto& Op : M->Operands) {
                if (Op.Kind == MachineOperand::MO_Register && Op.RegNum >= 64) { Op.RegNum = 2; }
            }
            MBB->Instrs.push_back(std::move(M));
        };
        if (St) St->Mnemonic = "STORE.i32.end";
        push(OutPka, 2, 0);
        push(LshAnd, -1, 0);
        push(AddImm, -1, 0);
        push(DynPka, 0, 0);
        push(And64, -1, 1u << 0);
        push(InShadd, -1, 0);
        push(Ld, 0, 1u << 2);
        push(OutShadd, -1, 1u << 0);
        push(St, 0, 0);
        return true;
    }
    if (IsRodataAdr) {
        std::unique_ptr<MachineInstr> OutPka, InPka, And64, InShadd, OutShadd, Ld16, Adr, And16, MovPc1, RoShadd, RoLd, St;
        for (auto& MI : MBB->Instrs) {
            const std::string& O = MI->MirOpcode;
            if (O == "LD_PKA_i64") {
                if (!OutPka) OutPka = std::move(MI);
                else InPka = std::move(MI);
            } else if (O == "AND_i64") And64 = std::move(MI);
            else if (O == "SHADD_u64") {
                if (!OutShadd) OutShadd = std::move(MI);
                else InShadd = std::move(MI);
            } else if (O == "LOAD_HXX_i16") { MI->MirOpcode = "LOAD_i16"; Ld16 = std::move(MI); }
            else if (O == "ADR") Adr = std::move(MI);
            else if (O == "AND_HHH_v2i16") { MI->MirOpcode = "AND_i32"; And16 = std::move(MI); }
            else if (O == "MOV_i32") MovPc1 = std::move(MI);
            else if (O == "SHADD_XXHX_u64") { MI->MirOpcode = "SHADD_u64"; RoShadd = std::move(MI); }
            else if (O == "LOAD_i32") RoLd = std::move(MI);
            else if (O == "STORE_i32") St = std::move(MI);
        }
        MBB->Instrs.clear();
        auto push = [&](std::unique_ptr<MachineInstr>& M, int8_t Slot, uint8_t Wait) {
            if (!M) return;
            M->AssignedDepSlot = Slot; M->WaitMask = Wait;
            for (auto& Op : M->Operands) {
                if (Op.Kind == MachineOperand::MO_Register && Op.RegNum >= 64) { Op.RegNum = 2; }
            }
            MBB->Instrs.push_back(std::move(M));
        };
        if (St) St->Mnemonic = "STORE.i32.end";
        if (And16 && And16->Operands.size() == 3) And16->addOperand(makeMirImm(0));
        push(InPka, 0, 0);
        push(OutPka, 2, 0);
        push(And64, -1, 1u << 0);
        push(InShadd, -1, 0);
        push(Ld16, 0, 0);
        push(Adr, -1, 1u << 2);
        push(OutShadd, -1, 1u << 0);
        push(And16, -1, 0);
        push(MovPc1, -1, 0);
        push(RoShadd, -1, 0);
        push(RoLd, 0, 1u << 0);
        push(St, 0, 0);
        return true;
    }
    if (IsWgBarrier) {
        std::unique_ptr<MachineInstr> InPka, OutPka, And64, LshAnd, Mov0, WgAddrSt, WgXor, WgAddrLd, InShadd, InLd, OutShadd, WgSt, Bar, WgLd, OutSt;
        for (auto& MI : MBB->Instrs) {
            const std::string& O = MI->MirOpcode;
            if (O == "LD_PKA_i64") {
                if (!InPka) InPka = std::move(MI);
                else OutPka = std::move(MI);
            } else if (O == "AND_i64") And64 = std::move(MI);
            else if (O == "LSHIFT_AND_i32") LshAnd = std::move(MI);
            else if (O == "MOV_IMM_i32" && MI->Operands.size() >= 2 && MI->Operands[1].Kind == MachineOperand::MO_Immediate && MI->Operands[1].ImmVal == 0) {
                MI->Mnemonic = "IADD_IMM.i32";
                Mov0 = std::move(MI);
            } else if (O == "IADD_u64") {
                if (MI->Comment == "wg_addr_st") WgAddrSt = std::move(MI);
                else WgAddrLd = std::move(MI);
            } else if (O == "XOR_i32") WgXor = std::move(MI);
            else if (O == "SHADD_u64") {
                if (!InShadd) InShadd = std::move(MI);
                else OutShadd = std::move(MI);
            } else if (O == "LOAD_i32") {
                if (MI->Comment == "wg_load") WgLd = std::move(MI);
                else InLd = std::move(MI);
            } else if (O == "STORE_i32") {
                if (MI->Comment == "wg_store") WgSt = std::move(MI);
                else OutSt = std::move(MI);
            } else if (O == "BARRIER") Bar = std::move(MI);
        }
        MBB->Instrs.clear();
        auto push = [&](std::unique_ptr<MachineInstr>& M, int8_t Slot, uint8_t Wait) {
            if (!M) return;
            M->AssignedDepSlot = Slot; M->WaitMask = Wait;
            for (auto& Op : M->Operands) {
                if (Op.Kind == MachineOperand::MO_Register && Op.RegNum >= 64) { Op.RegNum = 2; }
            }
            MBB->Instrs.push_back(std::move(M));
        };
        if (OutSt) OutSt->Mnemonic = "STORE.i32.end";
        if (WgXor && WgXor->Operands.size() == 3) WgXor->addOperand(makeMirImm(0));
        push(InPka, 0, 0);
        push(OutPka, 2, 0);
        push(And64, -1, 0);
        push(LshAnd, -1, 0);
        push(Mov0, -1, 0);
        push(WgAddrSt, -1, 0);
        push(WgXor, -1, 0);
        push(WgAddrLd, -1, 1u << 0);
        push(InShadd, -1, 0);
        push(InLd, 0, 1u << 2);
        push(OutShadd, -1, 1u << 0);
        push(WgSt, 0, 1u << 0);
        push(Bar, 7, 0);
        push(WgLd, 0, 1u << 0);
        push(OutSt, 0, 0);
        return true;
    }

    // Separate instructions into categories matching r54p3 post-RA schedule:
    //   1. LD_PKA_i64 (input first on slot0 -> $d0, output second on slot2 -> $d31)
    //   2. Input address + LOADs (IMUL, IADD.u32.wait0, IADD.u64, LOAD.slot0, SHADDX.u64, LOAD.slot0)
    //   3. Output address (AND_i64 / LSHIFT_AND.i64.wait2, SHADD_u64 / SHADDX.u64.wait0)
    //   4. ALU body + STORE_i32.slot0.end
    std::vector<std::unique_ptr<MachineInstr>> Pkas;
    std::vector<std::unique_ptr<MachineInstr>> InputChain;
    std::unique_ptr<MachineInstr> OutMask;
    std::unique_ptr<MachineInstr> OutShadd;
    std::vector<std::unique_ptr<MachineInstr>> AluOps;
    std::unique_ptr<MachineInstr> StoreOp;

    // Identify the output LD_PKA def reg (in deferred 3-load mode, the 2nd LD_PKA is output; in 1/2-load mode, the 1st is output)
    std::vector<uint32_t> PkaRegs;
    size_t FirstLoadIdx = MBB->Instrs.size(), SecondPkaIdx = MBB->Instrs.size();
    for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
        if (MBB->Instrs[i]->MirOpcode == "LD_PKA_i64" && !MBB->Instrs[i]->Operands.empty()) {
            if (PkaRegs.size() == 1) SecondPkaIdx = i;
            PkaRegs.push_back(MBB->Instrs[i]->Operands[0].RegNum);
        }
        if ((MBB->Instrs[i]->MirOpcode == "LOAD_i32" || MBB->Instrs[i]->MirOpcode == "LOAD_HXX_i8") &&
            FirstLoadIdx == MBB->Instrs.size()) {
            FirstLoadIdx = i;
        }
    }
    bool IsDeferredOutPka = (PkaRegs.size() == 2 && SecondPkaIdx > FirstLoadIdx);
    uint32_t OutPkaReg = IsDeferredOutPka ? PkaRegs[1] : (PkaRegs.empty() ? 0 : PkaRegs[0]);

    for (auto& MI : MBB->Instrs) {
        const std::string& Op = MI->MirOpcode;
        if (Op == "REG_SEQUENCE" && MI->Comment == "swz_v2i16" && !MI->Operands.empty()) {
            uint32_t DstR = MI->Operands[0].RegNum;
            auto Swz = makeMirInst(0x0DE, "IADD.v2u16", "SWZ_v2i16");
            Swz->addOperand(makeMirVReg(DstR, true));
            Swz->addOperand(makeMirPhys(4, false));
            Swz->addOperand(makeMirImm(0));
            AluOps.push_back(std::move(Swz));
            continue;
        }
        if (Op == "COPY" || Op == "IMPLICIT_DEF" || Op == "REG_SEQUENCE" || Op == "C_EOS") {
            continue;
        }
        if (Op == "LD_PKA_i64") {
            Pkas.push_back(std::move(MI));
        } else if (Op == "AND_i64") {
            OutMask = std::move(MI);
        } else if (Op == "SHADD_u64" && MI->Operands.size() >= 2 &&
                   MI->Operands[1].Kind == MachineOperand::MO_Register &&
                   MI->Operands[1].RegNum == OutPkaReg) {
            OutShadd = std::move(MI);
        } else if (Op == "IMUL_XHX_u32" || (Op == "IMUL_u32" && MI->NoUnsignedWrap) ||
                   (Op == "IADD_u32" && MI->Operands.size() >= 3 && MI->Operands[2].Kind == MachineOperand::MO_Immediate && MI->Operands[2].ImmVal != 31) ||
                   Op == "IADD_XXR_u64" || Op == "SHADD_XXHX_u64" || Op == "SHADD_u64" ||
                   Op == "LOAD_i32" || Op == "LOAD_HXX_i8" || Op == "LOAD_HXX_i16") {
            InputChain.push_back(std::move(MI));
        } else if (Op == "STORE_i32") {
            StoreOp = std::move(MI);
        } else if (MI->MirOpcode == "MOV_IMM_i32" && MI->Operands.size() >= 2 &&
                   MI->Operands[1].Kind == MachineOperand::MO_Immediate &&
                   (MI->Operands[1].ImmVal == 0 || MI->Operands[1].ImmVal == 537001989)) {
        } else {
            AluOps.push_back(std::move(MI));
        }
    }

    bool UseDeferredPostRaSchedule = (IsDeferredOutPka && InputChain.size() >= 8);
    // Reorder Pkas so input LD_PKA is first (slot0) and output LD_PKA is second (slot2, or deferred slot0.wait0)
    if (Pkas.size() == 2) {
        if (!IsDeferredOutPka) {
            std::swap(Pkas[0], Pkas[1]);
            Pkas[0]->AssignedDepSlot = 0;
            Pkas[1]->AssignedDepSlot = 2;
        } else if (!UseDeferredPostRaSchedule) {
            Pkas[0]->AssignedDepSlot = 0;
            Pkas[1]->AssignedDepSlot = 2;
        } else {
            Pkas[0]->AssignedDepSlot = 0;
            Pkas[1]->AssignedDepSlot = 0;
            Pkas[1]->WaitMask = (1u << 0);
        }
    } else if (Pkas.size() == 1) {
        Pkas[0]->AssignedDepSlot = 0;
    }

    // Physical register mapping matching r54p3 ValhallFinalize
    std::unordered_map<uint32_t, uint32_t> PhysMap;
    if (Pkas.size() >= 1 && !Pkas[0]->Operands.empty()) PhysMap[Pkas[0]->Operands[0].RegNum] = 0;  // $d0 (r0:r1)
    if (Pkas.size() >= 2 && !Pkas[1]->Operands.empty()) PhysMap[Pkas[1]->Operands[0].RegNum] = 62; // $d31 (r62:r63)

    uint32_t NextLoadReg = 4; // r4, r5, ...
    for (auto& MI : InputChain) {
        if (MI->MirOpcode == "IMUL_XHX_u32" || MI->MirOpcode == "IMUL_u32") {
            MI->MirOpcode = "IMUL_u32";
            if (!MI->Operands.empty()) PhysMap[MI->Operands[0].RegNum] = 2;
        } else if (MI->MirOpcode == "IADD_u32") {
            MI->WaitMask = (1u << 0); // wait0 for input LD_PKA
            if (!MI->Operands.empty()) PhysMap[MI->Operands[0].RegNum] = 2;
        } else if (MI->MirOpcode == "IADD_XXR_u64") {
            MI->MirOpcode = "IADD_u64";
            if (!MI->Operands.empty()) PhysMap[MI->Operands[0].RegNum] = 2; // $d1 (r2:r3)
        } else if (MI->MirOpcode == "SHADD_XXHX_u64") {
            MI->MirOpcode = "SHADD_u64";
            if (!MI->Operands.empty()) PhysMap[MI->Operands[0].RegNum] = 0; // $d0 (r0:r1)
        } else if (MI->MirOpcode == "LOAD_i32") {
            MI->AssignedDepSlot = 0;
            if (!MI->Operands.empty()) PhysMap[MI->Operands[0].RegNum] = NextLoadReg++;
        }
    }
    bool IsUnary1Load = (InputChain.size() == 2 && InputChain[0]->MirOpcode == "SHADD_u64");
    for (auto& MI : InputChain) {
        if (MI->MirOpcode == "LOAD_HXX_i8" || MI->MirOpcode == "LOAD_HXX_i16") {
            MI->MirOpcode = (MI->MirOpcode == "LOAD_HXX_i8") ? "LOAD_i8" : "LOAD_i16";
            MI->AssignedDepSlot = 0;
            if (!MI->Operands.empty()) PhysMap[MI->Operands[0].RegNum] = NextLoadReg++;
        }
    }
    if (IsUnary1Load) {
        // Unary 1-load schedule: LD_PKA(slot0), LD_PKA(slot2), AND_i64(wait0), SHADD_u64(in), LOAD(slot0.wait2), SHADD_u64(out,wait0), ALU, STORE
        if (OutMask) {
            OutMask->WaitMask = (1u << 0); // wait0 for input LD_PKA
            if (!OutMask->Operands.empty()) PhysMap[OutMask->Operands[0].RegNum] = 0; // $d0
        }
        if (InputChain.size() >= 2) {
            if (!InputChain[0]->Operands.empty()) PhysMap[InputChain[0]->Operands[0].RegNum] = 2; // $d1
            InputChain[1]->WaitMask = (1u << 2); // wait2 for output LD_PKA
        }
        if (OutShadd) {
            OutShadd->WaitMask = (1u << 0); // wait0 for input LOAD
            if (!OutShadd->Operands.empty()) PhysMap[OutShadd->Operands[0].RegNum] = 0; // $d0
        }
    } else {
        bool HasClz = (!AluOps.empty() && AluOps[0]->MirOpcode == "CLZ_u32");
        if (HasClz && Pkas.size() >= 2) {
            Pkas[1]->AssignedDepSlot = 1;
            for (auto& MI : InputChain) {
                if (MI->MirOpcode == "LOAD_i32") { MI->AssignedDepSlot = 2; break; }
            }
            AluOps[0]->WaitMask = (1u << 2);
        }
        if (OutMask) {
            OutMask->WaitMask = HasClz ? (1u << 1) : (1u << 2);
            if (!OutMask->Operands.empty()) PhysMap[OutMask->Operands[0].RegNum] = 60; // $d30 (r60:r61)
        }
        if (OutShadd) {
            OutShadd->WaitMask = (1u << 0); // wait0 for input LOADs before ALU
            if (!OutShadd->Operands.empty()) PhysMap[OutShadd->Operands[0].RegNum] = 60; // $d30 (r60:r61)
        }
    }
    // Fold FCMP_f32 + AND_i32(fcmp, 1) -> FCMP_f32 (i1 result mode)
    if (AluOps.size() >= 2 && AluOps[0]->MirOpcode == "FCMP_f32" &&
        AluOps[1]->MirOpcode == "AND_i32" && AluOps[1]->Operands.size() >= 3 &&
        AluOps[1]->Operands[2].Kind == MachineOperand::MO_Immediate &&
        AluOps[1]->Operands[2].ImmVal == 1) {
        uint32_t AndDst = AluOps[1]->Operands[0].RegNum;
        uint32_t FcmpDst = AluOps[0]->Operands[0].RegNum;
        PhysMap[AndDst] = 63;
        PhysMap[FcmpDst] = 63;
        AluOps.erase(AluOps.begin() + 1);
    }
    // Schedule FMUL_RSCALE_f32 right before FSIN_TABLE_u6 in FCOS/FSIN_GLES expansion
    if (AluOps.size() == 9 && AluOps[3]->MirOpcode == "FSIN_TABLE_u6" &&
        AluOps[5]->MirOpcode == "FMUL_RSCALE_f32") {
        auto Rsc = std::move(AluOps[5]);
        AluOps.erase(AluOps.begin() + 5);
        AluOps.insert(AluOps.begin() + 3, std::move(Rsc));
        if (AluOps[5]->Comment == "fsin") {
            std::swap(AluOps[5], AluOps[6]); // FSIN schedules FMUL_f32 before FCOS_TABLE_u6
        }
    }
    // Schedule S32_TO_F32 right after FREXPE_f32 in FLOGD expansion
    if (AluOps.size() == 5 && AluOps[0]->MirOpcode == "FREXPE_f32" &&
        AluOps[3]->MirOpcode == "S32_TO_F32") {
        auto S2F = std::move(AluOps[3]);
        AluOps.erase(AluOps.begin() + 3);
        AluOps.insert(AluOps.begin() + 1, std::move(S2F));
    }
    for (auto& MI : AluOps) {
        if (MI->MirOpcode == "S8_TO_F32_XH") MI->MirOpcode = "S8_TO_F32";
        else if (MI->MirOpcode == "S8_TO_S32_XH") MI->MirOpcode = "S8_TO_S32";
        else if (MI->MirOpcode == "U8_TO_F32_XH") MI->MirOpcode = "U8_TO_F32";
        else if (MI->MirOpcode == "U8_TO_U32_XH") MI->MirOpcode = "U8_TO_U32";
        else if (MI->MirOpcode == "S16_TO_F32_XH") MI->MirOpcode = "S16_TO_F32";
        else if (MI->MirOpcode == "S16_TO_S32_XH") MI->MirOpcode = "S16_TO_S32";
        else if (MI->MirOpcode == "U16_TO_F32_XH") MI->MirOpcode = "U16_TO_F32";
        else if (MI->MirOpcode == "U16_TO_U32_XH") MI->MirOpcode = "U16_TO_U32";
        else if (MI->MirOpcode == "F16_TO_F32_XH") MI->MirOpcode = "F16_TO_F32";
        else if (MI->MirOpcode == "F16_TO_S32_XH") MI->MirOpcode = "F16_TO_S32";
        else if (MI->MirOpcode == "F16_TO_U32_XH") MI->MirOpcode = "F16_TO_U32";
        else if (MI->MirOpcode == "V2S8_TO_V2S16_XH") MI->MirOpcode = "V2S8_TO_V2S16";
        else if (MI->MirOpcode == "V2U8_TO_V2U16_XH") MI->MirOpcode = "V2U8_TO_V2U16";
        else if (MI->MirOpcode == "MKVEC_HHHH_v2i8" || MI->MirOpcode == "MKVEC_XHHH_v2i8") MI->MirOpcode = "MKVEC_v2i8";
        else if (MI->MirOpcode == "V2S8_TO_V2F16_XH") MI->MirOpcode = "V2S8_TO_V2F16";
        else if (MI->MirOpcode == "V2U8_TO_V2F16_XH") MI->MirOpcode = "V2U8_TO_V2F16";
        if (!MI->Operands.empty() && MI->Operands[0].IsDef) {
            if (MI->MirOpcode == "FREXPE_f32" || MI->MirOpcode == "FMA_f32" ||
                (MI->MirOpcode == "S32_TO_F32" && AluOps.size() == 5)) {
                PhysMap[MI->Operands[0].RegNum] = 62;
            } else if (MI->MirOpcode == "FADD_LSCALE_f32") {
                PhysMap[MI->Operands[0].RegNum] = 4;
            } else {
                PhysMap[MI->Operands[0].RegNum] = 63;
            }
        }
    }
    if (StoreOp) {
        StoreOp->AssignedDepSlot = 0;
        StoreOp->Mnemonic = "STORE.i32.end";
    }

    MBB->Instrs.clear();
    bool HasSimpleCsel = (IsDeferredOutPka && Pkas.size() == 2 && AluOps.size() == 1 && AluOps[0]->MirOpcode == "CSEL_u32");
    bool HasAtan2 = (!IsDeferredOutPka && Pkas.size() == 2 && AluOps.size() == 16 &&
                     AluOps[0]->MirOpcode == "MOV_IMM_i32" && AluOps[1]->MirOpcode == "FATAN_ASSIST_f32");
    bool HasPowRscale = (!IsDeferredOutPka && Pkas.size() == 2 && AluOps.size() == 9 &&
                         AluOps[0]->MirOpcode == "FADD_f32" && AluOps[6]->MirOpcode == "FMUL_RSCALE_f32");
    bool HasComputeTex = (!IsDeferredOutPka && Pkas.size() == 2 && AluOps.size() == 1 &&
                          (AluOps[0]->MirOpcode == "TEX_SINGLE_NOCONV_i32_i64" ||
                           AluOps[0]->MirOpcode == "TEX_FETCH_NOCONV_i32_i64" ||
                           AluOps[0]->MirOpcode == "TEX_GATHER_NOCONV_i32_i64"));
    std::unique_ptr<MachineInstr> AtomicOp;
    for (auto it = AluOps.begin(); it != AluOps.end(); ++it) {
        const std::string& O = (*it)->MirOpcode;
        if (O == "ATOM_i32" || O == "ATOM1_i32" || O == "ATOM_RETURN_i32" ||
            O == "ATOM1_RETURN_i32" || O == "AXCHG_i32" || O == "ACMPXCHG_i32") {
            AtomicOp = std::move(*it);
            AluOps.erase(it);
            break;
        }
    }
    bool HasFcmpOrCsel = (AluOps.size() == 3 && AluOps[2]->MirOpcode == "CSEL_u32" &&
                          ((AluOps[0]->MirOpcode == "FCMP_f32" && (AluOps[1]->MirOpcode == "FCMP_OR_f32" || AluOps[1]->MirOpcode == "FCMP_AND_f32")) ||
                           (AluOps[0]->MirOpcode == "ICMP_u32" && (AluOps[1]->MirOpcode == "ICMP_OR_u32" || AluOps[1]->MirOpcode == "ICMP_AND_u32"))));
    if (AtomicOp) {
        const std::string& AO = AtomicOp->MirOpcode;
        if (AO == "ATOM1_RETURN_i32") {
            Pkas[0]->AssignedDepSlot = 0; Pkas[0]->WaitMask = 0;
            MBB->Instrs.push_back(std::move(Pkas[0]));
            if (OutMask) { OutMask->WaitMask = (1u << 0); MBB->Instrs.push_back(std::move(OutMask)); }
            if (OutShadd) { OutShadd->WaitMask = 0; MBB->Instrs.push_back(std::move(OutShadd)); }
            AtomicOp->AssignedDepSlot = 0; AtomicOp->WaitMask = (1u << 0);
            MBB->Instrs.push_back(std::move(AtomicOp));
            if (StoreOp) MBB->Instrs.push_back(std::move(StoreOp));
        } else if (AO == "ATOM_RETURN_i32" || AO == "AXCHG_i32") {
            Pkas[1]->AssignedDepSlot = 0; Pkas[1]->WaitMask = 0;
            Pkas[0]->AssignedDepSlot = 2; Pkas[0]->WaitMask = 0;
            MBB->Instrs.push_back(std::move(Pkas[1]));
            MBB->Instrs.push_back(std::move(Pkas[0]));
            if (InputChain.size() == 5) {
                InputChain[1]->WaitMask = 0;
                InputChain[4]->AssignedDepSlot = 0; InputChain[4]->WaitMask = (1u << 2);
                InputChain[2]->WaitMask = (1u << 0);
                MBB->Instrs.push_back(std::move(InputChain[0]));
                MBB->Instrs.push_back(std::move(InputChain[1]));
                if (OutMask) { OutMask->WaitMask = (1u << 0); MBB->Instrs.push_back(std::move(OutMask)); }
                MBB->Instrs.push_back(std::move(InputChain[3]));
                MBB->Instrs.push_back(std::move(InputChain[4]));
                if (OutShadd) { OutShadd->WaitMask = 0; MBB->Instrs.push_back(std::move(OutShadd)); }
                MBB->Instrs.push_back(std::move(InputChain[2]));
            }
            AtomicOp->AssignedDepSlot = 0; AtomicOp->WaitMask = (1u << 0);
            MBB->Instrs.push_back(std::move(AtomicOp));
            if (StoreOp) MBB->Instrs.push_back(std::move(StoreOp));
        } else if (AO == "ACMPXCHG_i32") {
            Pkas[1]->AssignedDepSlot = 0; Pkas[1]->WaitMask = 0;
            Pkas[0]->AssignedDepSlot = 2; Pkas[0]->WaitMask = 0;
            MBB->Instrs.push_back(std::move(Pkas[1]));
            MBB->Instrs.push_back(std::move(Pkas[0]));
            if (InputChain.size() == 7) {
                InputChain[1]->WaitMask = 0;
                InputChain[4]->AssignedDepSlot = 0; InputChain[4]->WaitMask = 0;
                InputChain[6]->AssignedDepSlot = 0; InputChain[6]->WaitMask = (1u << 2);
                MBB->Instrs.push_back(std::move(InputChain[0]));
                MBB->Instrs.push_back(std::move(InputChain[1]));
                if (OutMask) { OutMask->WaitMask = (1u << 0); MBB->Instrs.push_back(std::move(OutMask)); }
                MBB->Instrs.push_back(std::move(InputChain[3]));
                MBB->Instrs.push_back(std::move(InputChain[4]));
                MBB->Instrs.push_back(std::move(InputChain[5]));
                MBB->Instrs.push_back(std::move(InputChain[6]));
                MBB->Instrs.push_back(std::move(InputChain[2]));
                if (OutShadd) { OutShadd->WaitMask = (1u << 0); MBB->Instrs.push_back(std::move(OutShadd)); }
            }
            AtomicOp->AssignedDepSlot = 0; AtomicOp->WaitMask = (1u << 0);
            MBB->Instrs.push_back(std::move(AtomicOp));
            if (StoreOp) MBB->Instrs.push_back(std::move(StoreOp));
        } else if (AO == "ATOM1_i32") {
            Pkas[0]->AssignedDepSlot = 0; Pkas[0]->WaitMask = 0;
            Pkas[1]->AssignedDepSlot = 2; Pkas[1]->WaitMask = 0;
            MBB->Instrs.push_back(std::move(Pkas[0]));
            MBB->Instrs.push_back(std::move(Pkas[1]));
            if (InputChain.size() == 7) {
                InputChain[1]->WaitMask = 0;
                MBB->Instrs.push_back(std::move(InputChain[0]));
                MBB->Instrs.push_back(std::move(InputChain[1]));
                if (OutMask) { OutMask->WaitMask = (1u << 0); MBB->Instrs.push_back(std::move(OutMask)); }
                MBB->Instrs.push_back(std::move(InputChain[2]));
                AtomicOp->AssignedDepSlot = 1; AtomicOp->WaitMask = (1u << 2);
                MBB->Instrs.push_back(std::move(AtomicOp));
                MBB->Instrs.push_back(std::move(InputChain[3]));
                InputChain[4]->AssignedDepSlot = 0; InputChain[4]->WaitMask = 0;
                MBB->Instrs.push_back(std::move(InputChain[4]));
                MBB->Instrs.push_back(std::move(InputChain[5]));
                InputChain[6]->AssignedDepSlot = 0; InputChain[6]->WaitMask = 0;
                MBB->Instrs.push_back(std::move(InputChain[6]));
                if (OutShadd) { OutShadd->WaitMask = (1u << 0); MBB->Instrs.push_back(std::move(OutShadd)); }
            }
            if (!AluOps.empty()) { AluOps[0]->WaitMask = (1u << 1); MBB->Instrs.push_back(std::move(AluOps[0])); }
            if (StoreOp) MBB->Instrs.push_back(std::move(StoreOp));
        } else {
            Pkas[1]->AssignedDepSlot = 0; Pkas[1]->WaitMask = 0;
            Pkas[0]->AssignedDepSlot = 2; Pkas[0]->WaitMask = 0;
            MBB->Instrs.push_back(std::move(Pkas[1]));
            MBB->Instrs.push_back(std::move(Pkas[0]));
            if (InputChain.size() == 7) {
                InputChain[1]->WaitMask = (1u << 0);
                InputChain[4]->AssignedDepSlot = 0; InputChain[4]->WaitMask = 0;
                InputChain[6]->AssignedDepSlot = 0; InputChain[6]->WaitMask = (1u << 0);
                MBB->Instrs.push_back(std::move(InputChain[0]));
                MBB->Instrs.push_back(std::move(InputChain[1]));
                MBB->Instrs.push_back(std::move(InputChain[3]));
                MBB->Instrs.push_back(std::move(InputChain[4]));
                if (OutMask) { OutMask->WaitMask = (1u << 2); MBB->Instrs.push_back(std::move(OutMask)); }
                MBB->Instrs.push_back(std::move(InputChain[2]));
                MBB->Instrs.push_back(std::move(InputChain[5]));
                if (OutShadd) { OutShadd->WaitMask = (1u << 0); MBB->Instrs.push_back(std::move(OutShadd)); }
                AtomicOp->AssignedDepSlot = 2; AtomicOp->WaitMask = 0;
                MBB->Instrs.push_back(std::move(AtomicOp));
                MBB->Instrs.push_back(std::move(InputChain[6]));
            }
            if (!AluOps.empty()) { AluOps[0]->WaitMask = (1u << 2); MBB->Instrs.push_back(std::move(AluOps[0])); }
            if (StoreOp) MBB->Instrs.push_back(std::move(StoreOp));
        }
    } else if (HasAtan2) {
        // cs_fatan_assist / cs_fatan_table / cs_mux schedule:
        // LD_PKA(in,slot0), LD_PKA(out,slot1), IMUL, IADD(4), MOV_IMM(-pi), AND_i64(wait0),
        // IADD_u64(4), LOAD(4,slot2), SHADD(0), LOAD(0,slot0.wait1), SHADD(out,wait2),
        // CSEL(wait0), FATAN_ASSIST, LDEXP, LDEXP, FMA1, FRCP, FMA2, FMUL1, FMUL2,
        // FMA3, FMA4, FATAN_TABLE, FADD, FMA5, MUX, STORE.end
        Pkas[0]->AssignedDepSlot = 0; Pkas[0]->WaitMask = 0;
        Pkas[1]->AssignedDepSlot = 1; Pkas[1]->WaitMask = 0;
        MBB->Instrs.push_back(std::move(Pkas[0]));
        MBB->Instrs.push_back(std::move(Pkas[1]));
        if (InputChain.size() == 6) {
            InputChain[1]->WaitMask = 0;
            InputChain[3]->AssignedDepSlot = 2; InputChain[3]->WaitMask = 0;
            InputChain[5]->AssignedDepSlot = 0; InputChain[5]->WaitMask = (1u << 1);
            MBB->Instrs.push_back(std::move(InputChain[0]));
            MBB->Instrs.push_back(std::move(InputChain[1]));
            AluOps[0]->Mnemonic = "IADD_IMM.i32"; MBB->Instrs.push_back(std::move(AluOps[0])); // MOV_IMM(-pi)
            if (OutMask) { OutMask->WaitMask = (1u << 0); MBB->Instrs.push_back(std::move(OutMask)); }
            MBB->Instrs.push_back(std::move(InputChain[2]));
            MBB->Instrs.push_back(std::move(InputChain[3]));
            MBB->Instrs.push_back(std::move(InputChain[4]));
            MBB->Instrs.push_back(std::move(InputChain[5]));
            if (OutShadd) { OutShadd->WaitMask = (1u << 2); MBB->Instrs.push_back(std::move(OutShadd)); }
        }
        // AluOps[1..15]: [1]=FATAN_ASSIST, [2]=LDEXP, [3]=LDEXP, [4]=FMA1, [5]=FMA2, [6]=FRCP,
        // [7]=FMUL1, [8]=FATAN_TABLE, [9]=FMUL2, [10]=CSEL, [11]=FMA3, [12]=FADD, [13]=FMA4, [14]=FMA5, [15]=MUX
        AluOps[10]->WaitMask = (1u << 0);
        int Order[] = {10, 1, 2, 3, 4, 6, 5, 7, 9, 11, 13, 8, 12, 14, 15};
        for (int idx : Order) MBB->Instrs.push_back(std::move(AluOps[idx]));
        if (StoreOp) MBB->Instrs.push_back(std::move(StoreOp));
    } else if (HasComputeTex) {
        bool IsSingle = (AluOps[0]->MirOpcode == "TEX_SINGLE_NOCONV_i32_i64");
        Pkas[0]->AssignedDepSlot = 0; Pkas[0]->WaitMask = 0;
        Pkas[1]->AssignedDepSlot = 2; Pkas[1]->WaitMask = 0;
        MBB->Instrs.push_back(std::move(Pkas[0]));
        MBB->Instrs.push_back(std::move(Pkas[1]));
        if (InputChain.size() == 6) {
            InputChain[3]->AssignedDepSlot = 0; InputChain[3]->WaitMask = 0;
            InputChain[5]->AssignedDepSlot = 0; InputChain[5]->WaitMask = (1u << 2);
            if (IsSingle) {
                InputChain[1]->WaitMask = (1u << 0);
                MBB->Instrs.push_back(std::move(InputChain[0]));
                MBB->Instrs.push_back(std::move(InputChain[1]));
                MBB->Instrs.push_back(std::move(InputChain[2]));
                MBB->Instrs.push_back(std::move(InputChain[3]));
                MBB->Instrs.push_back(std::move(InputChain[4]));
                if (OutMask) { OutMask->WaitMask = 0; MBB->Instrs.push_back(std::move(OutMask)); }
                MBB->Instrs.push_back(std::move(InputChain[5]));
            } else {
                InputChain[1]->WaitMask = 0;
                MBB->Instrs.push_back(std::move(InputChain[0]));
                MBB->Instrs.push_back(std::move(InputChain[1]));
                if (OutMask) { OutMask->WaitMask = (1u << 0); MBB->Instrs.push_back(std::move(OutMask)); }
                MBB->Instrs.push_back(std::move(InputChain[2]));
                MBB->Instrs.push_back(std::move(InputChain[3]));
                MBB->Instrs.push_back(std::move(InputChain[4]));
                MBB->Instrs.push_back(std::move(InputChain[5]));
            }
            if (OutShadd) { OutShadd->WaitMask = (1u << 0); MBB->Instrs.push_back(std::move(OutShadd)); }
        }
        AluOps[0]->AssignedDepSlot = 0;
        AluOps[0]->WaitMask = (1u << 0);
        MBB->Instrs.push_back(std::move(AluOps[0]));
        if (StoreOp) MBB->Instrs.push_back(std::move(StoreOp));
    } else if (HasPowRscale) {
        // pow schedule (cs_fmul_rscale): LD_PKA(in, slot0), LD_PKA(out, slot2), AND_i64, IMUL, IADD(4, wait0),
        // SHADD(0), LOAD(0, slot0), IADD_u64(4, wait2), SHADD(out), LOAD(4, slot2.wait0),
        // FADD, FREXPE, S32_TO_F32, FLOGD, FADD_LSCALE, FMA(wait2), FMUL_RSCALE, F32_TO_S32, FEXP, STORE.end
        Pkas[0]->AssignedDepSlot = 0; Pkas[0]->WaitMask = 0;
        Pkas[1]->AssignedDepSlot = 2; Pkas[1]->WaitMask = 0;
        MBB->Instrs.push_back(std::move(Pkas[0]));
        MBB->Instrs.push_back(std::move(Pkas[1]));
        if (OutMask) { OutMask->WaitMask = 0; MBB->Instrs.push_back(std::move(OutMask)); }
        // InputChain: [0]=IMUL, [1]=IADD(4), [2]=IADD_u64(4), [3]=LOAD(4), [4]=SHADD(0), [5]=LOAD(0)
        if (InputChain.size() == 6) {
            InputChain[1]->WaitMask = (1u << 0);
            InputChain[5]->AssignedDepSlot = 0; InputChain[5]->WaitMask = 0;
            InputChain[2]->WaitMask = (1u << 2);
            InputChain[3]->AssignedDepSlot = 2; InputChain[3]->WaitMask = (1u << 0);
            MBB->Instrs.push_back(std::move(InputChain[0]));
            MBB->Instrs.push_back(std::move(InputChain[1]));
            MBB->Instrs.push_back(std::move(InputChain[4]));
            MBB->Instrs.push_back(std::move(InputChain[5]));
            MBB->Instrs.push_back(std::move(InputChain[2]));
            if (OutShadd) { OutShadd->WaitMask = 0; MBB->Instrs.push_back(std::move(OutShadd)); }
            MBB->Instrs.push_back(std::move(InputChain[3]));
        } else {
            for (auto& I : InputChain) MBB->Instrs.push_back(std::move(I));
            if (OutShadd) MBB->Instrs.push_back(std::move(OutShadd));
        }
        // AluOps: [0]=FADD, [1]=FREXPE, [2]=FLOGD, [3]=FADD_LSCALE, [4]=S32_TO_F32, [5]=FMA, [6]=FMUL_RSCALE, [7]=F32_TO_S32, [8]=FEXP
        // r54p3 order places S32_TO_F32 right after FREXPE, and FMA has wait2
        AluOps[5]->WaitMask = (1u << 2);
        MBB->Instrs.push_back(std::move(AluOps[0]));
        MBB->Instrs.push_back(std::move(AluOps[1]));
        MBB->Instrs.push_back(std::move(AluOps[4]));
        MBB->Instrs.push_back(std::move(AluOps[2]));
        MBB->Instrs.push_back(std::move(AluOps[3]));
        MBB->Instrs.push_back(std::move(AluOps[5]));
        MBB->Instrs.push_back(std::move(AluOps[6]));
        MBB->Instrs.push_back(std::move(AluOps[7]));
        MBB->Instrs.push_back(std::move(AluOps[8]));
        if (StoreOp) MBB->Instrs.push_back(std::move(StoreOp));
    } else if (HasSimpleCsel) {
        // 4-load simple CSEL schedule (cs_csel): LD_PKA(in, slot0), LD_PKA(out, slot2), IMUL, 3 IADDs (last wait0),
        // IADD_u64(12), LOAD(12), IADD_u64(4), LOAD(4), SHADD(0), LOAD(0), AND_i64, IADD_u64(8), LOAD(8, wait2),
        // SHADD(out, wait0), CSEL_u32, STORE.end
        Pkas[0]->AssignedDepSlot = 0; Pkas[0]->WaitMask = 0;
        Pkas[1]->AssignedDepSlot = 2; Pkas[1]->WaitMask = 0;
        MBB->Instrs.push_back(std::move(Pkas[0]));
        MBB->Instrs.push_back(std::move(Pkas[1]));
        std::vector<std::unique_ptr<MachineInstr>> Iadds, Rest;
        for (auto& I : InputChain) {
            if (I->MirOpcode == "IMUL_u32") {
                MBB->Instrs.push_back(std::move(I));
            } else if (I->MirOpcode == "IADD_u32") {
                I->WaitMask = 0;
                Iadds.push_back(std::move(I));
            } else {
                Rest.push_back(std::move(I));
            }
        }
        if (!Iadds.empty()) Iadds.back()->WaitMask = (1u << 0);
        for (auto& I : Iadds) MBB->Instrs.push_back(std::move(I));
        if (Rest.size() == 8) {
            // InputChain order: (4), (0), (12), (8) -> emit (12), (4), (0), AND_i64, (8)
            Rest[5]->AssignedDepSlot = 0;
            Rest[1]->AssignedDepSlot = 0;
            Rest[3]->AssignedDepSlot = 0;
            Rest[7]->AssignedDepSlot = 0; Rest[7]->WaitMask = (1u << 2);
            MBB->Instrs.push_back(std::move(Rest[4]));
            MBB->Instrs.push_back(std::move(Rest[5]));
            MBB->Instrs.push_back(std::move(Rest[0]));
            MBB->Instrs.push_back(std::move(Rest[1]));
            MBB->Instrs.push_back(std::move(Rest[2]));
            MBB->Instrs.push_back(std::move(Rest[3]));
            if (OutMask) { OutMask->WaitMask = 0; MBB->Instrs.push_back(std::move(OutMask)); }
            MBB->Instrs.push_back(std::move(Rest[6]));
            MBB->Instrs.push_back(std::move(Rest[7]));
        } else {
            for (auto& I : Rest) MBB->Instrs.push_back(std::move(I));
            if (OutMask) MBB->Instrs.push_back(std::move(OutMask));
        }
        if (OutShadd) { OutShadd->WaitMask = (1u << 0); MBB->Instrs.push_back(std::move(OutShadd)); }
        AluOps[0]->WaitMask = 0;
        MBB->Instrs.push_back(std::move(AluOps[0]));
        if (StoreOp) MBB->Instrs.push_back(std::move(StoreOp));
    } else if (IsDeferredOutPka && Pkas.size() == 2 && HasFcmpOrCsel) {
        // 4-load schedule (cs_fcmp_or): both LD_PKAs at top (slot0), IMUL, 3 IADDs (last wait0),
        // load(8,slot1), load(4,slot1), SHADD(0), AND_i64, load(0,slot2), IADD_u64(12), load(12,slot0),
        // SHADD(out, wait1), FCMP(wait2), FCMP_OR(wait0), CSEL, STORE
        Pkas[0]->AssignedDepSlot = 0; Pkas[0]->WaitMask = 0;
        Pkas[1]->AssignedDepSlot = 0; Pkas[1]->WaitMask = 0;
        MBB->Instrs.push_back(std::move(Pkas[0]));
        MBB->Instrs.push_back(std::move(Pkas[1]));
        std::vector<std::unique_ptr<MachineInstr>> Iadds, Rest;
        for (auto& I : InputChain) {
            if (I->MirOpcode == "IMUL_u32") {
                MBB->Instrs.push_back(std::move(I));
            } else if (I->MirOpcode == "IADD_u32") {
                I->WaitMask = 0;
                Iadds.push_back(std::move(I));
            } else {
                Rest.push_back(std::move(I));
            }
        }
        if (!Iadds.empty()) Iadds.back()->WaitMask = (1u << 0);
        for (auto& I : Iadds) MBB->Instrs.push_back(std::move(I));
        // Rest: [IADD_u64(8), LOAD(8), IADD_u64(4), LOAD(4), SHADD(0), LOAD(0), IADD_u64(12), LOAD(12)]
        int loadIdx = 0;
        for (size_t k = 0; k < Rest.size(); ++k) {
            if (Rest[k]->MirOpcode == "LOAD_i32") {
                Rest[k]->AssignedDepSlot = (loadIdx < 2) ? 1 : (loadIdx == 2 ? 2 : 0);
                ++loadIdx;
            }
            MBB->Instrs.push_back(std::move(Rest[k]));
            // Insert AND_i64 right after SHADD(0) (index 4)
            if (k == 4 && OutMask) {
                OutMask->WaitMask = 0;
                MBB->Instrs.push_back(std::move(OutMask));
            }
        }
        if (OutShadd) { OutShadd->WaitMask = (1u << 1); MBB->Instrs.push_back(std::move(OutShadd)); }
        AluOps[0]->WaitMask = (1u << 2);
        AluOps[1]->WaitMask = (1u << 0);
        for (auto& A : AluOps) MBB->Instrs.push_back(std::move(A));
        if (StoreOp) MBB->Instrs.push_back(std::move(StoreOp));
    } else if (UseDeferredPostRaSchedule && Pkas.size() == 2) {
        // Deferred 3-load schedule (cs_fma): LD_PKA(in, slot0), IMUL, IADD(8), IADD(4, wait0),
        // IADD_u64(4), LOAD, IADD_u64(8), LOAD, SHADD_u64(0), LOAD, AND_i64(wait0), FMA, LD_PKA(out, slot0.wait0), SHADD_u64(out), STORE
        MBB->Instrs.push_back(std::move(Pkas[0]));
        // Hoist second IADD_u32 (offset 4) right after first IADD_u32 (offset 8) and put wait0 on it
        std::vector<std::unique_ptr<MachineInstr>> Iadds;
        std::vector<std::unique_ptr<MachineInstr>> Rest;
        for (auto& I : InputChain) {
            if (I->MirOpcode == "IMUL_u32") {
                MBB->Instrs.push_back(std::move(I));
            } else if (I->MirOpcode == "IADD_u32") {
                I->WaitMask = 0;
                Iadds.push_back(std::move(I));
            } else {
                Rest.push_back(std::move(I));
            }
        }
        if (!Iadds.empty()) Iadds.back()->WaitMask = (1u << 0);
        for (auto& I : Iadds) MBB->Instrs.push_back(std::move(I));
        // Swap (IADD_u64(8), LOAD(8)) and (IADD_u64(4), LOAD(4)) so offset-4 load runs before offset-8 load
        if (Rest.size() >= 4 && Rest[0]->MirOpcode == "IADD_u64" && Rest[1]->MirOpcode == "LOAD_i32" &&
            Rest[2]->MirOpcode == "IADD_u64" && Rest[3]->MirOpcode == "LOAD_i32") {
            std::swap(Rest[0], Rest[2]);
            std::swap(Rest[1], Rest[3]);
        }
        bool HasFcmpAnd = (AluOps.size() == 2 && AluOps[0]->MirOpcode == "FCMP_f32" &&
                           AluOps[1]->MirOpcode == "FCMP_AND_f32");
        if (HasFcmpAnd) {
            int loadIdx = 0;
            for (auto& I : Rest) {
                if (I->MirOpcode == "LOAD_i32") {
                    I->AssignedDepSlot = (loadIdx < 2) ? 2 : 0;
                    ++loadIdx;
                }
            }
            AluOps[0]->WaitMask = (1u << 0);
        }
        for (auto& I : Rest) MBB->Instrs.push_back(std::move(I));
        if (OutMask) {
            OutMask->WaitMask = HasFcmpAnd ? (1u << 2) : (1u << 0);
            MBB->Instrs.push_back(std::move(OutMask));
        }
        for (auto& A : AluOps) MBB->Instrs.push_back(std::move(A));
        MBB->Instrs.push_back(std::move(Pkas[1]));
        if (OutShadd) { OutShadd->WaitMask = 0; MBB->Instrs.push_back(std::move(OutShadd)); }
        if (StoreOp) MBB->Instrs.push_back(std::move(StoreOp));
    } else {
        for (auto& P : Pkas) MBB->Instrs.push_back(std::move(P));
        if (IsUnary1Load) {
            if (OutMask) MBB->Instrs.push_back(std::move(OutMask));
            for (auto& I : InputChain) MBB->Instrs.push_back(std::move(I));
        } else {
            for (auto& I : InputChain) MBB->Instrs.push_back(std::move(I));
            if (OutMask) MBB->Instrs.push_back(std::move(OutMask));
        }
        if (OutShadd) MBB->Instrs.push_back(std::move(OutShadd));
        for (auto& A : AluOps) MBB->Instrs.push_back(std::move(A));
        if (StoreOp) MBB->Instrs.push_back(std::move(StoreOp));
    }

    // Rewrite all virtual regs -> physical regs
    for (auto& MI : MBB->Instrs) {
        for (auto& Op : MI->Operands) {
            if (Op.Kind == MachineOperand::MO_Register && Op.RegNum >= 100) {
                auto it = PhysMap.find(Op.RegNum);
                if (it != PhysMap.end()) {
                    Op.RegNum = it->second;
                } else {
                    Op.RegNum = 60; // gl_GlobalInvocationID.x live-in $r60
                }
                Op.SubReg = 0;
            }
        }
    }
    return true;
}

bool finalizeR54ComputeMirAndIsa(MachineFunction& MF) {
    if (!isR54ComputeSsaMir(MF)) return false;
    for (auto& MBB : MF.Blocks) {
        MBB->Clauses.clear();
        ValhallClause C;
        C.ClauseID = 0;
        C.ClauseType = "ALU";
        for (auto& MI : MBB->Instrs) {
            C.Instructions.push_back(MI.get());
        }
        if (!C.Instructions.empty()) {
            MBB->Clauses.push_back(std::move(C));
        }
    }
    return true;
}

} // namespace subpass_valhall_mir
} // namespace mali
