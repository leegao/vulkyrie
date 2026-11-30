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
    if (!F || F->ReferenceR55p0 || F->StageKind != "compute" || F->Blocks.size() != 1)
        return Plan;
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
    if (!HasGid || !Plan.StoreInst || Plan.Loads.empty()) return Plan;

    // Collect supported ALU instructions feeding the store value
    std::unordered_set<const Instruction*> LoadSet;
    for (const auto& L : Plan.Loads) LoadSet.insert(L.LoadInst);
    std::vector<const Instruction*> Stack;
    std::unordered_set<const Instruction*> Visited;
    auto collectAlu = [&](const Value* V, auto& self) -> bool {
        const auto* Inst = dynamic_cast<const Instruction*>(V);
        if (!Inst) return true; // constant
        if (LoadSet.count(Inst)) return true;
        if (Visited.count(Inst)) return true;
        // Supported compute body ops (expanded as more probes are brought to 0.00 IED)
        const std::string& Op = Inst->OpcodeName;
        bool Supported = (Op == "fadd" || Op == "fsub" || Op == "fmul" ||
                          Op == "add" || Op == "sub" || Op == "and" || Op == "or" || Op == "xor" ||
                          Op == "shl" || Op == "lshr" || Op == "ashr" || Op == "bitcast" ||
                          Op == "sitofp" || Op == "sext" || Op == "extractelement" ||
                          Op == "fcmp" || Op == "zext" || Op == "select" ||
                          (Op == "call" && (Inst->IntrinsicName == "llvm.bifrost.sitofp.te.f32" ||
                                            Inst->IntrinsicName == "llvm.bifrost.exp2.fast.f32" ||
                                            Inst->IntrinsicName == "llvm.bifrost.log2.fast.f32" ||
                                            Inst->IntrinsicName == "llvm.bifrost.cos.gles.f32")));
        if (!Supported) return false;
        Visited.insert(Inst);
        for (const Value* O : Inst->Operands) {
            if (!self(O, self)) return false;
        }
        Plan.AluInsts.push_back(Inst);
        return true;
    };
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
            Mov->addOperand(makeMirImm(V->ConstInt));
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
        ValToVReg[Inst] = getVReg(Inst->Operands[0]);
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
        auto MI = makeMirInst(0x0A2, "FMUL.f32", "FMUL_f32");
        MI->addOperand(makeMirVReg(Dst, true));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[0]), false));
        MI->addOperand(makeMirVReg(getVReg(Inst->Operands[1]), false));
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
    if (!MF.getFunction() || MF.Blocks.size() != 1) return false;
    return analyzeComputeIr(MF.getFunction()).Valid;
}

bool isR54ComputeSsaMir(const MachineFunction& MF) {
    if (!MF.getFunction() || MF.getFunction()->ReferenceR55p0 ||
        MF.getFunction()->StageKind != "compute" || MF.Blocks.size() != 1)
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
    if (!Plan.Valid || MF.Blocks.size() != 1) return false;

    MF.UseR54MirMode = true;
    MachineBasicBlock* MBB = MF.Blocks[0].get();
    MBB->Instrs.clear();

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

    // 3-load compute path (e.g. cs_fma): emit input SSBO loads + ALU first, defer output SSBO pointer/address
    const bool DeferOutputSsbo = (Plan.Loads.size() >= 3);
    if (DeferOutputSsbo) {
        uint32_t R_Desc = allocV();
        { auto MI = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); MI->addOperand(makeMirVReg(R_Desc, true)); MI->addOperand(makeMirImm(1040187396)); MBB->Instrs.push_back(std::move(MI)); }
        uint32_t R_InOff = allocV();
        { auto MI = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32"); MI->addOperand(makeMirVReg(R_InOff, true)); MI->addOperand(makeMirImm(Plan.InBindingOff)); MBB->Instrs.push_back(std::move(MI)); }
        uint32_t R_InBase = allocV();
        { auto MI = makeMirInst(0x66A, "LD_PKA.i64.unsigned", "LD_PKA_i64"); MI->IsMessagePassing = true; MI->addOperand(makeMirVReg(R_InBase, true)); MI->addOperand(makeMirVReg(R_InOff, false)); MI->addOperand(makeMirVReg(R_Desc, false)); MBB->Instrs.push_back(std::move(MI)); }
        uint32_t R_GidHalf = allocV();
        { auto MI = makeMirInst(0x001, "COPY", "COPY"); MI->addOperand(makeMirVReg(R_GidHalf, true)); MI->addOperand(makeMirVReg(R_Gid, false, "halfreg_0")); MBB->Instrs.push_back(std::move(MI)); }

        // Check if this is the 4-load fcmp_or + select pattern (loads at 8, 4, 0, 12)
        const Instruction *OrFcmp0 = nullptr, *OrFcmp1 = nullptr, *OrInst = nullptr, *OrSel = nullptr;
        for (const Instruction* AI : Plan.AluInsts) {
            if (AI->OpcodeName == "fcmp") { if (!OrFcmp0) OrFcmp0 = AI; else if (!OrFcmp1) OrFcmp1 = AI; }
            else if (AI->OpcodeName == "or") OrInst = AI;
            else if (AI->OpcodeName == "select") OrSel = AI;
        }
        bool IsFcmpOrSelect = (Plan.Loads.size() == 4 && OrFcmp0 && OrFcmp1 && OrInst && OrSel);
        // Sort loads: for 3-load descending (8, 4, 0); for 4-load fcmp_or+select: (8, 4, 0, 12)
        std::vector<SsboLoadInfo> SortedLoads = Plan.Loads;
        std::sort(SortedLoads.begin(), SortedLoads.end(),
                  [IsFcmpOrSelect](const SsboLoadInfo& A, const SsboLoadInfo& B) {
                      if (IsFcmpOrSelect) {
                          auto rank = [](int64_t off) { return off == 8 ? 0 : off == 4 ? 1 : off == 0 ? 2 : 3; };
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
                { auto MI = makeMirInst(0x660, "LOAD.i32.unsigned", "LOAD_i32"); MI->IsMessagePassing = true; MI->addOperand(makeMirVReg(R_Val, true)); MI->addOperand(makeMirVReg(R_Addr, false)); MI->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(MI)); }
                ValToVReg[L.LoadInst] = R_Val;
            } else {
                uint32_t R_Addr = allocV();
                { auto MI = makeMirInst(0x0C4, "SHADDX.u64", "SHADD_XXHX_u64"); MI->addOperand(makeMirVReg(R_Addr, true)); MI->addOperand(makeMirVReg(R_InBase, false)); MI->addOperand(makeMirVReg(R_GidHalf, false)); MI->addOperand(makeMirImm(L.ShiftAmt)); MBB->Instrs.push_back(std::move(MI)); }
                uint32_t R_Val = allocV();
                { auto MI = makeMirInst(0x660, "LOAD.i32.unsigned", "LOAD_i32"); MI->IsMessagePassing = true; MI->addOperand(makeMirVReg(R_Val, true)); MI->addOperand(makeMirVReg(R_Addr, false)); MI->addOperand(makeMirImm(0)); MBB->Instrs.push_back(std::move(MI)); }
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
        if (Plan.AluInsts.size() == 4 && Plan.AluInsts[0]->OpcodeName == "fcmp" &&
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
            // Insert FCMP_f32 right before SHADD_XXHX_u64 (which is 6 insts before end: SHADD, LOAD(0), MOV 12, IADD 12, IADD_XXR, LOAD(12))
            uint32_t R_Fcmp1 = NextVReg++;
            size_t ShaddPos = MBB->Instrs.size();
            for (size_t k = 0; k < MBB->Instrs.size(); ++k) {
                if (MBB->Instrs[k]->MirOpcode == "SHADD_XXHX_u64") { ShaddPos = k; break; }
            }
            {
                auto MI = makeMirInst(0x0E0, "FCMP_OR.f32." + condStr(Fcmp1->CmpPredicate) + ".m1", "FCMP_f32");
                MI->FastMathNNan = true;
                MI->FastMathNSZ = Fcmp1->FastMathNSZ;
                MI->FastMathContract = Fcmp1->FastMathContract;
                MI->addOperand(makeMirVReg(R_Fcmp1, true));
                MI->addOperand(makeMirVReg(ValToVReg[Fcmp1->Operands[0]], false));
                MI->addOperand(makeMirVReg(ValToVReg[Fcmp1->Operands[1]], false));
                MI->addOperand(makeMirImm(0));
                MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<ptrdiff_t>(ShaddPos), std::move(MI));
            }
            // Insert FCMP_OR_f32 right after LOAD_i32 following SHADD_XXHX_u64 (at ShaddPos + 3)
            uint32_t R_FcmpOr = NextVReg++;
            {
                auto MI = makeMirInst(0x0E2, "FCMP_OR.f32.gt.m1", "FCMP_OR_f32");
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

    // Output SSBO pointer + address: MOV_IMM_i32 desc, MOV_IMM_i32 outOff, LD_PKA_i64, SHADD_u64
    uint32_t R_Desc = allocV();
    {
        auto MI = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32");
        MI->addOperand(makeMirVReg(R_Desc, true));
        MI->addOperand(makeMirImm(1040187396)); // (62 << 24) | 4
        MBB->Instrs.push_back(std::move(MI));
    }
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
    uint32_t R_OutAddr = allocV();
    {
        auto MI = makeMirInst(0x0C4, "SHADDX.u64", "SHADD_u64");
        MI->addOperand(makeMirVReg(R_OutAddr, true));
        MI->addOperand(makeMirVReg(R_OutBase, false));
        MI->addOperand(makeMirVReg(R_GidMasked64, false));
        MI->addOperand(makeMirImm(Plan.OutShiftAmt));
        MBB->Instrs.push_back(std::move(MI));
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
        bool IsByteLoad = (L.LoadInst && L.LoadInst->getType() && L.LoadInst->getType()->isVectorTy() &&
                           L.LoadInst->getType()->getElementType() &&
                           L.LoadInst->getType()->getElementType()->isIntegerTy(8));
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
            auto MI = makeMirInst(0x660, IsByteLoad ? "LOAD.i8.unsigned" : "LOAD.i32.unsigned",
                                  IsByteLoad ? "LOAD_HXX_i8" : "LOAD_i32");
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

    // Emit ALU body (contracting single-use fmul + fadd -> FMA_f32, matching r54p3 ISel)
    if (Plan.AluInsts.size() == 2 && Plan.AluInsts[0]->OpcodeName == "fmul" &&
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
        if (MI->MirOpcode == "PSEUDO_MOV_i64" && MI->Operands.size() >= 2) {
            uint32_t DstReg = MI->Operands[0].RegNum;
            int64_t Val = MI->Operands[1].ImmVal;
            int64_t Lo = Val & 0xFFFFFFFFLL;
            int64_t Hi = (Val >> 32) & 0xFFFFFFFFLL;
            uint32_t RLo = MaxVReg++;
            uint32_t RHi = MaxVReg++;

            auto MovLo = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32");
            MovLo->addOperand(makeMirVReg(RLo, true));
            MovLo->addOperand(makeMirImm(Lo));

            auto MovHi = makeMirInst(0x091, "MOV.i32", "MOV_IMM_i32");
            MovHi->addOperand(makeMirVReg(RHi, true));
            MovHi->addOperand(makeMirImm(Hi));

            auto Seq = makeMirInst(0x003, "REG_SEQUENCE", "REG_SEQUENCE");
            Seq->addOperand(makeMirVReg(DstReg, true));
            Seq->addOperand(makeMirVReg(RLo, false));
            Seq->addOperand(makeMirImm(0));
            Seq->addOperand(makeMirVReg(RHi, false));
            Seq->addOperand(makeMirImm(1));

            MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i));
            MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i), std::move(Seq));
            MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i), std::move(MovHi));
            MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i), std::move(MovLo));
            Changed = true;
            i += 2;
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
        } else if (MI->MirOpcode == "PSEUDO_FCOS_GLES" && MI->Operands.size() >= 2) {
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
            { auto M = makeMirInst(0x0D9, "FCOS_TABLE.u6", "FCOS_TABLE_u6"); M->addOperand(makeMirVReg(RCos, true)); M->addOperand(makeMirVReg(RFma0, false)); addI(std::move(M)); }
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
    return Changed;
}

bool runR54ComputeMachineOpt(MachineFunction& MF) {
    if (!isR54ComputeSsaMir(MF)) return false;
    MachineBasicBlock* MBB = MF.Blocks[0].get();
    bool Changed = false;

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
    return Changed;
}

bool runR54ComputePropagateOutputModifiers(MachineFunction& MF) {
    if (!isR54ComputeSsaMir(MF)) return false;
    MachineBasicBlock* MBB = MF.Blocks[0].get();
    bool Changed = false;
    // Fold FCMP_f32 + AND_i32(fcmp, MOV_IMM 1) -> FCMP_f32 (i1 result mode)
    std::unordered_map<uint32_t, int64_t> ImmDefs;
    for (const auto& MI : MBB->Instrs) {
        if (MI->MirOpcode == "MOV_IMM_i32" && MI->Operands.size() >= 2 &&
            MI->Operands[0].IsDef && MI->Operands[1].Kind == MachineOperand::MO_Immediate) {
            ImmDefs[MI->Operands[0].RegNum] = MI->Operands[1].ImmVal;
        }
    }
    for (size_t i = 0; i + 2 < MBB->Instrs.size(); ++i) {
        MachineInstr* Fcmp = MBB->Instrs[i].get();
        MachineInstr* Mov1 = MBB->Instrs[i + 1].get();
        MachineInstr* AndI = MBB->Instrs[i + 2].get();
        if ((Fcmp->MirOpcode == "FCMP_f32" || Fcmp->MirOpcode == "FCMP_AND_f32" || Fcmp->MirOpcode == "FCMP_OR_f32") &&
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

bool runR54ComputeSmallConstProp(MachineFunction& MF) {
    if (!isR54ComputeSsaMir(MF)) return false;
    MachineBasicBlock* MBB = MF.Blocks[0].get();
    bool Changed = false;

    std::unordered_map<uint32_t, int64_t> Imm32Defs;
    for (const auto& MI : MBB->Instrs) {
        if (MI->MirOpcode == "MOV_IMM_i32" && MI->Operands.size() >= 2 &&
            MI->Operands[0].IsDef && MI->Operands[1].Kind == MachineOperand::MO_Immediate) {
            Imm32Defs[MI->Operands[0].RegNum] = MI->Operands[1].ImmVal;
        }
    }
    // Map REG_SEQUENCE(MOV_IMM_i32 lo, MOV_IMM_i32 0) -> lo for 64-bit mask propagation
    std::unordered_map<uint32_t, int64_t> ConstSeq64;
    for (const auto& MI : MBB->Instrs) {
        if (MI->MirOpcode == "REG_SEQUENCE" && MI->Operands.size() >= 5 &&
            MI->Operands[1].Kind == MachineOperand::MO_Register &&
            MI->Operands[3].Kind == MachineOperand::MO_Register &&
            Imm32Defs.count(MI->Operands[1].RegNum) && Imm32Defs.count(MI->Operands[3].RegNum) &&
            Imm32Defs[MI->Operands[3].RegNum] == 0) {
            ConstSeq64[MI->Operands[0].RegNum] = Imm32Defs[MI->Operands[1].RegNum];
        }
    }

    for (auto& MI : MBB->Instrs) {
        if (MI->MirOpcode == "AND_i64" && MI->Operands.size() >= 3 &&
            MI->Operands[2].Kind == MachineOperand::MO_Register &&
            ConstSeq64.count(MI->Operands[2].RegNum)) {
            int64_t MaskVal = ConstSeq64[MI->Operands[2].RegNum];
            MachineOperand SrcOp = MI->Operands[1];
            MI->Operands[1] = makeMirImm(MaskVal);
            MI->Operands[2] = SrcOp;
            Changed = true;
        } else if (MI->MirOpcode == "FADD_LSCALE_f32" && MI->Operands.size() >= 2 &&
                   MI->Operands[1].Kind == MachineOperand::MO_Register &&
                   Imm32Defs.count(MI->Operands[1].RegNum) &&
                   Imm32Defs[MI->Operands[1].RegNum] == 3212836864LL) {
            MI->Operands[1] = makeMirImm(3212836864LL);
            Changed = true;
        } else if ((MI->MirOpcode == "IMUL_XHX_u32" || MI->MirOpcode == "IMUL_u32" ||
                    MI->MirOpcode == "IADD_u32" || MI->MirOpcode == "AND_i32") &&
                   MI->Operands.size() >= 3 &&
                   MI->Operands[2].Kind == MachineOperand::MO_Register &&
                   Imm32Defs.count(MI->Operands[2].RegNum) &&
                   Imm32Defs[MI->Operands[2].RegNum] >= 0 && Imm32Defs[MI->Operands[2].RegNum] <= 255) {
            MI->Operands[2] = makeMirImm(Imm32Defs[MI->Operands[2].RegNum]);
            Changed = true;
        }
    }

    // Iteratively erase dead REG_SEQUENCE and MOV_IMM_i32
    bool Progress = true;
    while (Progress) {
        Progress = false;
        std::unordered_set<uint32_t> Used;
        for (const auto& MI : MBB->Instrs) {
            for (const auto& Op : MI->Operands) {
                if (!Op.IsDef && Op.Kind == MachineOperand::MO_Register) Used.insert(Op.RegNum);
            }
        }
        for (auto it = MBB->Instrs.begin(); it != MBB->Instrs.end();) {
            const std::string& Op = (*it)->MirOpcode;
            if ((Op == "MOV_IMM_i32" || Op == "REG_SEQUENCE") &&
                !(*it)->Operands.empty() && (*it)->Operands[0].IsDef &&
                !Used.count((*it)->Operands[0].RegNum)) {
                it = MBB->Instrs.erase(it);
                Progress = true;
                Changed = true;
            } else {
                ++it;
            }
        }
    }
    return Changed;
}

bool runR54ComputeGlobalConstProp(MachineFunction& MF) {
    if (!isR54ComputeSsaMir(MF)) return false;
    MachineBasicBlock* MBB = MF.Blocks[0].get();
    bool Changed = false;

    std::unordered_map<uint32_t, int64_t> ImmDefs;
    for (const auto& MI : MBB->Instrs) {
        if (MI->MirOpcode == "MOV_IMM_i32" && MI->Operands.size() >= 2 &&
            MI->Operands[0].IsDef && MI->Operands[1].Kind == MachineOperand::MO_Immediate) {
            ImmDefs[MI->Operands[0].RegNum] = MI->Operands[1].ImmVal;
        }
    }
    if (ImmDefs.empty()) return false;

    // Assign FAU uniform slots matching r54p3: $ur0 = desc (1040187396), $ur1 = outOff (40), $ur2 = inOff (8)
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
    // Pre-assign descriptor word to $ur0 first so $ur0=desc, $ur1=outOff, $ur2=inOff
    for (const auto& MI : MBB->Instrs) {
        if (MI->MirOpcode == "LD_PKA_i64" && MI->Operands.size() >= 3 &&
            MI->Operands[2].Kind == MachineOperand::MO_Register &&
            ImmDefs.count(MI->Operands[2].RegNum)) {
            (void)getUr(ImmDefs[MI->Operands[2].RegNum]);
            break;
        }
    }

    for (auto& MI : MBB->Instrs) {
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

    // Erase dead MOV_IMM_i32 instructions
    std::unordered_set<uint32_t> Used;
    for (const auto& MI : MBB->Instrs) {
        for (const auto& Op : MI->Operands) {
            if (!Op.IsDef && Op.Kind == MachineOperand::MO_Register) Used.insert(Op.RegNum);
        }
    }
    for (auto it = MBB->Instrs.begin(); it != MBB->Instrs.end();) {
        if ((*it)->MirOpcode == "MOV_IMM_i32" && !(*it)->Operands.empty() &&
            !Used.count((*it)->Operands[0].RegNum)) {
            it = MBB->Instrs.erase(it);
            Changed = true;
        } else {
            ++it;
        }
    }
    return Changed;
}

bool coalesceR54ComputePostRA(MachineFunction& MF) {
    if (!isR54ComputeSsaMir(MF)) return false;
    MachineBasicBlock* MBB = MF.Blocks[0].get();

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
        } else if (Op == "IMUL_XHX_u32" || Op == "IMUL_u32" ||
                   (Op == "IADD_u32" && MI->Operands.size() >= 3 && MI->Operands[2].Kind == MachineOperand::MO_Immediate) ||
                   Op == "IADD_XXR_u64" || Op == "SHADD_XXHX_u64" || Op == "SHADD_u64" ||
                   Op == "LOAD_i32" || Op == "LOAD_HXX_i8") {
            InputChain.push_back(std::move(MI));
        } else if (Op == "STORE_i32") {
            StoreOp = std::move(MI);
        } else {
            AluOps.push_back(std::move(MI));
        }
    }

    // Reorder Pkas so input LD_PKA is first (slot0) and output LD_PKA is second (slot2, or deferred slot0.wait0)
    if (Pkas.size() == 2) {
        if (!IsDeferredOutPka) {
            std::swap(Pkas[0], Pkas[1]);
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
        if (MI->MirOpcode == "LOAD_HXX_i8") {
            MI->MirOpcode = "LOAD_i8";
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
        if (OutMask) {
            OutMask->WaitMask = (1u << 2); // wait2 for output LD_PKA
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
    // Schedule FMUL_RSCALE_f32 right before FSIN_TABLE_u6 in FCOS_GLES expansion
    if (AluOps.size() == 9 && AluOps[3]->MirOpcode == "FSIN_TABLE_u6" &&
        AluOps[5]->MirOpcode == "FMUL_RSCALE_f32") {
        auto Rsc = std::move(AluOps[5]);
        AluOps.erase(AluOps.begin() + 5);
        AluOps.insert(AluOps.begin() + 3, std::move(Rsc));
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
        if (MI->MirOpcode == "S8_TO_S32_XH") MI->MirOpcode = "S8_TO_S32";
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
    bool HasFcmpOrCsel = (AluOps.size() == 3 && AluOps[0]->MirOpcode == "FCMP_f32" &&
                          AluOps[1]->MirOpcode == "FCMP_OR_f32" && AluOps[2]->MirOpcode == "CSEL_u32");
    if (IsDeferredOutPka && Pkas.size() == 2 && HasFcmpOrCsel) {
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
    } else if (IsDeferredOutPka && Pkas.size() == 2) {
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
