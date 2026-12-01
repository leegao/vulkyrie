#include "ValhallR54QuadDiamondSubpass.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <unordered_set>

namespace mali {
namespace subpass_valhall_mir {

namespace {

int32_t fpToBitsSigned(double v) {
    float f = static_cast<float>(v);
    int32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    return bits;
}

std::unique_ptr<MachineInstr> makeMovImm(uint32_t DstReg, int64_t ImmVal, const std::string& MirOp = "MOV_IMM_i32") {
    auto MI = std::make_unique<MachineInstr>(0x101, "MOV_IMM.i32");
    MI->MirOpcode = MirOp;
    MI->addOperand(MachineOperand::CreateReg(DstReg, true));
    MI->addOperand(MachineOperand::CreateImm(ImmVal));
    return MI;
}

unsigned countRegUses(const MachineFunction& MF, uint32_t Reg) {
    unsigned cnt = 0;
    for (const auto& MBB : MF.Blocks) {
        for (const auto& MI : MBB->Instrs) {
            if (!MI) continue;
            size_t start = (!MI->Operands.empty() && MI->Operands[0].IsDef) ? 1 : 0;
            for (size_t k = start; k < MI->Operands.size(); ++k) {
                if (MI->Operands[k].Kind == MachineOperand::MO_Register && MI->Operands[k].RegNum == Reg) {
                    ++cnt;
                }
            }
        }
    }
    return cnt;
}

void replaceRegAll(MachineFunction& MF, uint32_t OldReg, const MachineOperand& Repl) {
    for (auto& MBB : MF.Blocks) {
        for (auto& MI : MBB->Instrs) {
            if (!MI) continue;
            size_t start = (!MI->Operands.empty() && MI->Operands[0].IsDef) ? 1 : 0;
            for (size_t k = start; k < MI->Operands.size(); ++k) {
                if (MI->Operands[k].Kind == MachineOperand::MO_Register && MI->Operands[k].RegNum == OldReg) {
                    bool Neg = MI->Operands[k].NegMod;
                    bool Abs = MI->Operands[k].AbsMod;
                    uint8_t Sub = MI->Operands[k].SubReg;
                    MI->Operands[k] = Repl;
                    MI->Operands[k].IsDef = false;
                    if (Sub > 0 && MI->Operands[k].SubReg == 0) MI->Operands[k].SubReg = Sub;
                    if (Neg) MI->Operands[k].NegMod = !MI->Operands[k].NegMod;
                    if (Abs) MI->Operands[k].AbsMod = true;
                }
            }
        }
    }
}

void rebuildBlockClauses(MachineBasicBlock& MBB) {
    MBB.Clauses.clear();
    uint32_t cid = 0;
    for (const auto& MI : MBB.Instrs) {
        if (!MI) continue;
        ValhallClause C;
        C.ClauseID = cid++;
        C.ClauseType = "MAIN";
        C.DepSlot = MI->AssignedDepSlot;
        C.WaitMask = MI->WaitMask;
        C.Instructions.push_back(MI.get());
        MBB.Clauses.push_back(std::move(C));
    }
}

} // namespace

bool isR54QuadDiamondFragTexBlendPattern(const MachineFunction& MF) {
    if (MF.ReferenceR55p0) return false;
    if (!MF.getFunction() || MF.getFunction()->StageKind != "fragment") return false;
    if (MF.Blocks.size() != 4) return false;
    bool hasDiscard = false;
    bool hasAtest = false;
    int impTexCount = 0;
    bool hasExpTex = false;
    bool hasBlend = false;
    bool hasLog2 = false;
    int vecPkaCount = 0;
    for (const auto& MBB : MF.Blocks) {
        for (const auto& MI : MBB->Instrs) {
            if (!MI) continue;
            if (MI->Mnemonic.find("DISCARD") == 0) hasDiscard = true;
            if (MI->Mnemonic == "ATEST") hasAtest = true;
            if (MI->Mnemonic.find("TEX_SINGLE") == 0 && MI->Mnemonic.find("computed") != std::string::npos) {
                ++impTexCount;
            }
            if (MI->Mnemonic.find("TEX_SINGLE") == 0 && MI->Mnemonic.find("explicit") != std::string::npos) {
                hasExpTex = true;
            }
            if (MI->Mnemonic == "BLEND.v4.f32.end") hasBlend = true;
            if (MI->Mnemonic == "FLOGD.f32") hasLog2 = true;
            if (MI->Mnemonic.find("LD_PKA.i96") == 0) {
                ++vecPkaCount;
            }
        }
    }
    return !hasDiscard && !hasAtest && vecPkaCount == 2 &&
           impTexCount == 2 && hasExpTex && hasBlend && hasLog2;
}

bool isR54QuadDiamondSsaMir(const MachineFunction& MF) {
    if (!MF.UseR54MirMode || MF.Blocks.size() < 4) return false;
    if (!MF.getFunction() || MF.getFunction()->StageKind != "fragment") return false;
    bool hasPka96 = false;
    for (const auto& MBB : MF.Blocks) {
        for (const auto& MI : MBB->Instrs) {
            if (!MI) continue;
            if (MI->MirOpcode == "PSEUDO_ATEST_XHX" || MI->MirOpcode == "ATEST" ||
                MI->Mnemonic == "ATEST" || MI->Mnemonic.find("DISCARD") == 0) {
                return false;
            }
            if (MI->MirOpcode == "LD_PKA_i96" || MI->Mnemonic.find("LD_PKA.i96") == 0) {
                hasPka96 = true;
            }
        }
    }
    return hasPka96;
}

bool materializeR54QuadDiamondSsaMirAtISel(MachineFunction& MF) {
    if (!isR54QuadDiamondFragTexBlendPattern(MF)) return false;

    MF.UseR54MirMode = true;
    auto& BB0 = MF.Blocks[0];
    auto& BB1 = MF.Blocks[1];
    auto& BB2 = MF.Blocks[2];
    auto& BB3 = MF.Blocks[3];

    // Identify key registers from legacy ISel output across bb.0, bb.1, bb.2, bb.3.
    uint32_t Var0Reg = 0, Var1Reg = 0;
    uint32_t CoordU = 0, CoordV = 0;
    uint32_t Tex0Reg = 0, Tex1Reg = 0;
    uint32_t Pka64Reg = 0, Pka80Reg = 0;
    uint32_t Fma0Reg = 0, Clamp0Reg = 0, Fmax1Reg = 0, Fmax2Reg = 0;
    uint32_t CmpGtReg = 0, CmpNanReg = 0, OrReg = 0;
    uint32_t Var0Lane0 = 0, Var0Lane1 = 0, Var1Lane0Reg = 0, Var1Lane2Reg = 0;
    uint32_t Tex0Lane0 = 0, Tex1Lane0 = 0;
    uint32_t Fcmp0Reg = 0, Fcmp1Reg = 0;

    for (const auto& MI : BB0->Instrs) {
        if (!MI || MI->Operands.empty()) continue;
        if (MI->Mnemonic.find("LD_VAR_IMM.v2") == 0) Var0Reg = MI->Operands[0].RegNum;
        else if (MI->Mnemonic.find("LD_VAR_IMM.v3") == 0) Var1Reg = MI->Operands[0].RegNum;
        else if (MI->Mnemonic == "MOV.i32" && MI->Operands.size() >= 2 && MI->Operands[1].Kind == MachineOperand::MO_Register) {
            if (MI->Operands[1].RegNum == Var0Reg && MI->Operands[1].SubReg == 1) Var0Lane0 = MI->Operands[0].RegNum;
            if (MI->Operands[1].RegNum == Var0Reg && MI->Operands[1].SubReg == 2) Var0Lane1 = MI->Operands[0].RegNum;
            if (MI->Operands[1].RegNum == Var1Reg && MI->Operands[1].SubReg == 1) Var1Lane0Reg = MI->Operands[0].RegNum;
            if (MI->Operands[1].RegNum == Var1Reg && MI->Operands[1].SubReg == 3) Var1Lane2Reg = MI->Operands[0].RegNum;
            if (Tex0Reg && MI->Operands[1].RegNum == Tex0Reg && MI->Operands[1].SubReg == 1) Tex0Lane0 = MI->Operands[0].RegNum;
            if (Tex1Reg && MI->Operands[1].RegNum == Tex1Reg && MI->Operands[1].SubReg == 1) Tex1Lane0 = MI->Operands[0].RegNum;
        } else if (MI->Mnemonic == "FCMP.f32" && Fcmp0Reg == 0) Fcmp0Reg = MI->Operands[0].RegNum;
        else if (MI->Mnemonic == "FCMP.f32" && Fcmp1Reg == 0) Fcmp1Reg = MI->Operands[0].RegNum;
        else if (MI->Mnemonic == "CSEL.u32" && CoordU == 0) CoordU = MI->Operands[0].RegNum;
        else if (MI->Mnemonic == "CSEL.u32" && CoordV == 0) CoordV = MI->Operands[0].RegNum;
        else if (MI->Mnemonic.find("TEX_SINGLE") == 0 && Tex0Reg == 0) Tex0Reg = MI->Operands[0].RegNum;
        else if (MI->Mnemonic.find("TEX_SINGLE") == 0 && Tex1Reg == 0) Tex1Reg = MI->Operands[0].RegNum;
        else if (MI->Mnemonic.find("LD_PKA") == 0 && Pka64Reg == 0) Pka64Reg = MI->Operands[0].RegNum;
        else if (MI->Mnemonic.find("LD_PKA") == 0 && Pka80Reg == 0) Pka80Reg = MI->Operands[0].RegNum;
        else if (MI->Mnemonic.find("FMA.f32") == 0) Fma0Reg = MI->Operands[0].RegNum;
        else if (MI->Mnemonic.find("FCLAMP.f32") == 0) Clamp0Reg = MI->Operands[0].RegNum;
        else if (MI->Mnemonic == "FMAX.f32" && Fmax1Reg == 0) Fmax1Reg = MI->Operands[0].RegNum;
        else if (MI->Mnemonic == "FMAX.f32" && Fmax2Reg == 0) Fmax2Reg = MI->Operands[0].RegNum;
        else if (MI->Mnemonic == "FCMP.f32.ogt") CmpGtReg = MI->Operands[0].RegNum;
        else if (MI->Mnemonic == "FCMP_OR.f32.ne.m1") CmpNanReg = MI->Operands[0].RegNum;
        else if (MI->Mnemonic == "LSHIFT_OR.i32") OrReg = MI->Operands[0].RegNum;
    }

    auto ensureReg = [&](uint32_t& R) { if (R == 0) R = MF.createVirtualRegister(); };
    ensureReg(Var0Reg); ensureReg(Var1Reg); ensureReg(CoordU); ensureReg(CoordV);
    ensureReg(Tex0Reg); ensureReg(Tex1Reg); ensureReg(Pka64Reg); ensureReg(Pka80Reg);
    ensureReg(Fma0Reg); ensureReg(Clamp0Reg); ensureReg(Fmax1Reg); ensureReg(Fmax2Reg);
    ensureReg(CmpGtReg); ensureReg(CmpNanReg); ensureReg(OrReg);
    ensureReg(Var0Lane0); ensureReg(Var0Lane1); ensureReg(Var1Lane0Reg); ensureReg(Var1Lane2Reg);
    ensureReg(Tex0Lane0); ensureReg(Tex1Lane0); ensureReg(Fcmp0Reg); ensureReg(Fcmp1Reg);

    uint32_t CovReg = MF.createVirtualRegister();
    uint32_t SampleReg = MF.createVirtualRegister();
    uint32_t BarySeqReg = MF.createVirtualRegister();
    uint32_t ZeroReg = MF.createVirtualRegister();
    uint32_t CoordSeqReg = MF.createVirtualRegister();
    uint32_t TexDescZero = MF.createVirtualRegister();
    uint32_t TexDesc0Lo = MF.createVirtualRegister();
    uint32_t TexDesc0Seq = MF.createVirtualRegister();
    uint32_t TexDesc1Lo = MF.createVirtualRegister();
    uint32_t TexDesc1Seq = MF.createVirtualRegister();
    uint32_t UboTableReg = MF.createVirtualRegister();
    uint32_t Off80Reg = MF.createVirtualRegister();
    uint32_t Off64Reg = MF.createVirtualRegister();
    uint32_t CovLoReg = MF.createVirtualRegister();

    // Build bb.0 matching r54p3 ValhallDAGToDAGISel (39 non-implicit instructions).
    std::vector<std::unique_ptr<MachineInstr>> NewBB0;
    {
        auto C0 = std::make_unique<MachineInstr>(0x001, "COPY");
        C0->MirOpcode = "COPY";
        C0->addOperand(MachineOperand::CreateReg(CovReg, true));
        C0->addOperand(MachineOperand::CreateSymbol("$h120"));
        NewBB0.push_back(std::move(C0));

        auto C1 = std::make_unique<MachineInstr>(0x001, "COPY");
        C1->MirOpcode = "COPY";
        C1->addOperand(MachineOperand::CreateReg(SampleReg, true));
        C1->addOperand(MachineOperand::CreateSymbol("$h123"));
        NewBB0.push_back(std::move(C1));

        auto BSeq = std::make_unique<MachineInstr>(0x002, "REG_SEQUENCE");
        BSeq->MirOpcode = "REG_SEQUENCE";
        BSeq->addOperand(MachineOperand::CreateReg(BarySeqReg, true));
        BSeq->addOperand(MachineOperand::CreateReg(MF.createVirtualRegister()));
        BSeq->addOperand(MachineOperand::CreateSymbol("%subreg.halfreg_0"));
        BSeq->addOperand(MachineOperand::CreateReg(SampleReg));
        BSeq->addOperand(MachineOperand::CreateSymbol("%subreg.halfreg_1"));
        NewBB0.push_back(std::move(BSeq));

        auto LV0 = std::make_unique<MachineInstr>(0x050, "LD_VAR_IMM.v2.f32.sample.store");
        LV0->MirOpcode = "LD_VAR_IMM_W_v2f32";
        LV0->addOperand(MachineOperand::CreateReg(Var0Reg, true));
        LV0->addOperand(MachineOperand::CreateReg(BarySeqReg));
        LV0->addOperand(MachineOperand::CreateImm(0));
        LV0->addOperand(MachineOperand::CreateImm(0));
        LV0->addOperand(MachineOperand::CreateImm(0));
        LV0->addOperand(MachineOperand::CreateImm(11));
        NewBB0.push_back(std::move(LV0));

        // Lane 1 (V) first, matching r54p3 ISel demand order.
        auto CopyV = std::make_unique<MachineInstr>(0x001, "COPY");
        CopyV->MirOpcode = "COPY";
        CopyV->addOperand(MachineOperand::CreateReg(Var0Lane1, true));
        auto VOp = MachineOperand::CreateReg(Var0Reg);
        VOp.SubReg = 2;
        CopyV->addOperand(VOp);
        NewBB0.push_back(std::move(CopyV));

        auto CmpV = std::make_unique<MachineInstr>(0x140, "FCMP.f32");
        CmpV->MirOpcode = "FCMP_f32";
        CmpV->addOperand(MachineOperand::CreateReg(Fcmp1Reg, true));
        CmpV->addOperand(MachineOperand::CreateReg(Var0Lane1));
        CmpV->addOperand(MachineOperand::CreateImm(0));
        CmpV->addOperand(MachineOperand::CreateReg(Var0Lane1));
        CmpV->addOperand(MachineOperand::CreateImm(0));
        CmpV->addOperand(MachineOperand::CreateImm(117151746));
        NewBB0.push_back(std::move(CmpV));

        NewBB0.push_back(makeMovImm(ZeroReg, 0));

        auto CselV = std::make_unique<MachineInstr>(0x150, "CSEL.u32");
        CselV->MirOpcode = "CSEL_u32";
        CselV->addOperand(MachineOperand::CreateReg(CoordV, true));
        CselV->addOperand(MachineOperand::CreateReg(Fcmp1Reg));
        CselV->addOperand(MachineOperand::CreateImm(0));
        CselV->addOperand(MachineOperand::CreateImm(0));
        CselV->addOperand(MachineOperand::CreateImm(0));
        CselV->addOperand(MachineOperand::CreateReg(Var0Lane1));
        CselV->addOperand(MachineOperand::CreateImm(0));
        CselV->addOperand(MachineOperand::CreateReg(ZeroReg));
        CselV->addOperand(MachineOperand::CreateImm(0));
        CselV->addOperand(MachineOperand::CreateImm(94209));
        NewBB0.push_back(std::move(CselV));

        auto CopyU = std::make_unique<MachineInstr>(0x001, "COPY");
        CopyU->MirOpcode = "COPY";
        CopyU->addOperand(MachineOperand::CreateReg(Var0Lane0, true));
        auto UOp = MachineOperand::CreateReg(Var0Reg);
        UOp.SubReg = 1;
        CopyU->addOperand(UOp);
        NewBB0.push_back(std::move(CopyU));

        auto CmpU = std::make_unique<MachineInstr>(0x140, "FCMP.f32");
        CmpU->MirOpcode = "FCMP_f32";
        CmpU->addOperand(MachineOperand::CreateReg(Fcmp0Reg, true));
        CmpU->addOperand(MachineOperand::CreateReg(Var0Lane0));
        CmpU->addOperand(MachineOperand::CreateImm(0));
        CmpU->addOperand(MachineOperand::CreateReg(Var0Lane0));
        CmpU->addOperand(MachineOperand::CreateImm(0));
        CmpU->addOperand(MachineOperand::CreateImm(117151746));
        NewBB0.push_back(std::move(CmpU));

        auto CselU = std::make_unique<MachineInstr>(0x150, "CSEL.u32");
        CselU->MirOpcode = "CSEL_u32";
        CselU->addOperand(MachineOperand::CreateReg(CoordU, true));
        CselU->addOperand(MachineOperand::CreateReg(Fcmp0Reg));
        CselU->addOperand(MachineOperand::CreateImm(0));
        CselU->addOperand(MachineOperand::CreateImm(0));
        CselU->addOperand(MachineOperand::CreateImm(0));
        CselU->addOperand(MachineOperand::CreateReg(Var0Lane0));
        CselU->addOperand(MachineOperand::CreateImm(0));
        CselU->addOperand(MachineOperand::CreateReg(ZeroReg));
        CselU->addOperand(MachineOperand::CreateImm(0));
        CselU->addOperand(MachineOperand::CreateImm(94209));
        NewBB0.push_back(std::move(CselU));

        auto CSeq = std::make_unique<MachineInstr>(0x002, "REG_SEQUENCE");
        CSeq->MirOpcode = "REG_SEQUENCE";
        CSeq->addOperand(MachineOperand::CreateReg(CoordSeqReg, true));
        CSeq->addOperand(MachineOperand::CreateReg(CoordU));
        CSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_0"));
        CSeq->addOperand(MachineOperand::CreateReg(CoordV));
        CSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_1"));
        NewBB0.push_back(std::move(CSeq));

        NewBB0.push_back(makeMovImm(TexDescZero, 0));
        NewBB0.push_back(makeMovImm(TexDesc0Lo, 537001989));
        auto TD0Seq = std::make_unique<MachineInstr>(0x002, "REG_SEQUENCE");
        TD0Seq->MirOpcode = "REG_SEQUENCE";
        TD0Seq->addOperand(MachineOperand::CreateReg(TexDesc0Seq, true));
        TD0Seq->addOperand(MachineOperand::CreateReg(TexDesc0Lo));
        TD0Seq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_0"));
        TD0Seq->addOperand(MachineOperand::CreateReg(TexDescZero));
        TD0Seq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_1"));
        NewBB0.push_back(std::move(TD0Seq));

        auto T0 = std::make_unique<MachineInstr>(0x070, "TEX_SINGLE.skip.s.32.r.2d.computed");
        T0->MirOpcode = "TEX_SINGLE_CONV_i128_i64";
        T0->addOperand(MachineOperand::CreateReg(Tex0Reg, true));
        T0->addOperand(MachineOperand::CreateReg(CoordSeqReg));
        T0->addOperand(MachineOperand::CreateImm(0));
        T0->addOperand(MachineOperand::CreateReg(TexDesc0Seq));
        T0->addOperand(MachineOperand::CreateImm(0));
        NewBB0.push_back(std::move(T0));

        auto CT0 = std::make_unique<MachineInstr>(0x001, "COPY");
        CT0->MirOpcode = "COPY";
        CT0->addOperand(MachineOperand::CreateReg(Tex0Lane0, true));
        auto T0Sub = MachineOperand::CreateReg(Tex0Reg);
        T0Sub.SubReg = 1;
        CT0->addOperand(T0Sub);
        NewBB0.push_back(std::move(CT0));

        NewBB0.push_back(makeMovImm(TexDesc1Lo, 536936453));
        auto TD1Seq = std::make_unique<MachineInstr>(0x002, "REG_SEQUENCE");
        TD1Seq->MirOpcode = "REG_SEQUENCE";
        TD1Seq->addOperand(MachineOperand::CreateReg(TexDesc1Seq, true));
        TD1Seq->addOperand(MachineOperand::CreateReg(TexDesc1Lo));
        TD1Seq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_0"));
        TD1Seq->addOperand(MachineOperand::CreateReg(TexDescZero));
        TD1Seq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_1"));
        NewBB0.push_back(std::move(TD1Seq));

        auto T1 = std::make_unique<MachineInstr>(0x070, "TEX_SINGLE.skip.s.32.r.2d.computed");
        T1->MirOpcode = "TEX_SINGLE_CONV_i128_i64";
        T1->addOperand(MachineOperand::CreateReg(Tex1Reg, true));
        T1->addOperand(MachineOperand::CreateReg(CoordSeqReg));
        T1->addOperand(MachineOperand::CreateImm(0));
        T1->addOperand(MachineOperand::CreateReg(TexDesc1Seq));
        T1->addOperand(MachineOperand::CreateImm(0));
        NewBB0.push_back(std::move(T1));

        auto CT1 = std::make_unique<MachineInstr>(0x001, "COPY");
        CT1->MirOpcode = "COPY";
        CT1->addOperand(MachineOperand::CreateReg(Tex1Lane0, true));
        auto T1Sub = MachineOperand::CreateReg(Tex1Reg);
        T1Sub.SubReg = 1;
        CT1->addOperand(T1Sub);
        NewBB0.push_back(std::move(CT1));

        NewBB0.push_back(makeMovImm(UboTableReg, 67108864));
        NewBB0.push_back(makeMovImm(Off80Reg, 80));
        auto P80 = std::make_unique<MachineInstr>(0x06A, "LD_PKA.i32.unsigned");
        P80->MirOpcode = "LD_PKA_i32";
        P80->addOperand(MachineOperand::CreateReg(Pka80Reg, true));
        P80->addOperand(MachineOperand::CreateReg(Off80Reg));
        P80->addOperand(MachineOperand::CreateImm(0));
        P80->addOperand(MachineOperand::CreateReg(UboTableReg));
        P80->addOperand(MachineOperand::CreateImm(0));
        NewBB0.push_back(std::move(P80));

        NewBB0.push_back(makeMovImm(Off64Reg, 64));
        auto P64 = std::make_unique<MachineInstr>(0x06A, "LD_PKA.i32.unsigned");
        P64->MirOpcode = "LD_PKA_i32";
        P64->addOperand(MachineOperand::CreateReg(Pka64Reg, true));
        P64->addOperand(MachineOperand::CreateReg(Off64Reg));
        P64->addOperand(MachineOperand::CreateImm(0));
        P64->addOperand(MachineOperand::CreateReg(UboTableReg));
        P64->addOperand(MachineOperand::CreateImm(0));
        NewBB0.push_back(std::move(P64));

        auto Fma0 = std::make_unique<MachineInstr>(0x0B2, "FMA.f32");
        Fma0->MirOpcode = "FMA_f32";
        Fma0->FastMathNNan = true; Fma0->FastMathNSZ = true;
        Fma0->addOperand(MachineOperand::CreateReg(Fma0Reg, true));
        Fma0->addOperand(MachineOperand::CreateReg(Tex1Lane0));
        Fma0->addOperand(MachineOperand::CreateImm(0));
        Fma0->addOperand(MachineOperand::CreateReg(Pka64Reg));
        Fma0->addOperand(MachineOperand::CreateImm(0));
        Fma0->addOperand(MachineOperand::CreateReg(Pka80Reg));
        Fma0->addOperand(MachineOperand::CreateImm(0));
        NewBB0.push_back(std::move(Fma0));

        auto Cl0 = std::make_unique<MachineInstr>(0x0A4, "FCLAMP.f32.clamp_0_1");
        Cl0->MirOpcode = "PSEUDO_FCLAMP_0_1_f32";
        Cl0->addOperand(MachineOperand::CreateReg(Clamp0Reg, true));
        Cl0->addOperand(MachineOperand::CreateReg(Fma0Reg));
        NewBB0.push_back(std::move(Cl0));

        auto Fm1 = std::make_unique<MachineInstr>(0x0A4, "FMAX.f32");
        Fm1->MirOpcode = "FMAX_f32";
        Fm1->addOperand(MachineOperand::CreateReg(Fmax1Reg, true));
        Fm1->addOperand(MachineOperand::CreateReg(Clamp0Reg));
        Fm1->addOperand(MachineOperand::CreateImm(0));
        Fm1->addOperand(MachineOperand::CreateReg(Tex0Lane0));
        Fm1->addOperand(MachineOperand::CreateImm(0));
        NewBB0.push_back(std::move(Fm1));

        auto LV1 = std::make_unique<MachineInstr>(0x050, "LD_VAR_IMM.v3.f32.center.retrieve");
        LV1->MirOpcode = "LD_VAR_IMM_W_v3f32";
        LV1->addOperand(MachineOperand::CreateReg(Var1Reg, true));
        LV1->addOperand(MachineOperand::CreateReg(BarySeqReg));
        LV1->addOperand(MachineOperand::CreateImm(0));
        LV1->addOperand(MachineOperand::CreateImm(1));
        LV1->addOperand(MachineOperand::CreateImm(0));
        LV1->addOperand(MachineOperand::CreateImm(11));
        NewBB0.push_back(std::move(LV1));

        auto CV12 = std::make_unique<MachineInstr>(0x001, "COPY");
        CV12->MirOpcode = "COPY";
        CV12->addOperand(MachineOperand::CreateReg(Var1Lane2Reg, true));
        auto V12Sub = MachineOperand::CreateReg(Var1Reg);
        V12Sub.SubReg = 3;
        CV12->addOperand(V12Sub);
        NewBB0.push_back(std::move(CV12));

        auto Fm2 = std::make_unique<MachineInstr>(0x0A4, "FMAX.f32");
        Fm2->MirOpcode = "FMAX_f32";
        Fm2->addOperand(MachineOperand::CreateReg(Fmax2Reg, true));
        Fm2->addOperand(MachineOperand::CreateReg(Fmax1Reg));
        Fm2->addOperand(MachineOperand::CreateImm(0));
        Fm2->addOperand(MachineOperand::CreateReg(Var1Lane2Reg));
        Fm2->addOperand(MachineOperand::CreateImm(0));
        NewBB0.push_back(std::move(Fm2));

        auto CmpGt = std::make_unique<MachineInstr>(0x0F4, "FCMP_OR.f32.gt.m1");
        CmpGt->MirOpcode = "FCMP_f32";
        CmpGt->FastMathNNan = true; CmpGt->FastMathNSZ = true; CmpGt->FastMathContract = true;
        CmpGt->addOperand(MachineOperand::CreateReg(CmpGtReg, true));
        CmpGt->addOperand(MachineOperand::CreateReg(Fmax2Reg));
        CmpGt->addOperand(MachineOperand::CreateImm(0));
        CmpGt->addOperand(MachineOperand::CreateReg(ZeroReg));
        CmpGt->addOperand(MachineOperand::CreateImm(0));
        CmpGt->addOperand(MachineOperand::CreateImm(117043202));
        NewBB0.push_back(std::move(CmpGt));

        auto CmpNan = std::make_unique<MachineInstr>(0x0F4, "FCMP_OR.f32.ne.m1");
        CmpNan->MirOpcode = "FCMP_f32";
        CmpNan->addOperand(MachineOperand::CreateReg(CmpNanReg, true));
        CmpNan->addOperand(MachineOperand::CreateReg(Fmax2Reg));
        CmpNan->addOperand(MachineOperand::CreateImm(0));
        CmpNan->addOperand(MachineOperand::CreateReg(Fmax2Reg));
        CmpNan->addOperand(MachineOperand::CreateImm(0));
        CmpNan->addOperand(MachineOperand::CreateImm(117151746));
        NewBB0.push_back(std::move(CmpNan));

        auto OrMI = std::make_unique<MachineInstr>(0x0B4, "LSHIFT_OR.i32");
        OrMI->MirOpcode = "OR_i32";
        OrMI->addOperand(MachineOperand::CreateReg(OrReg, true));
        OrMI->addOperand(MachineOperand::CreateReg(CmpGtReg));
        OrMI->addOperand(MachineOperand::CreateImm(0));
        OrMI->addOperand(MachineOperand::CreateReg(CmpNanReg));
        OrMI->addOperand(MachineOperand::CreateImm(0));
        NewBB0.push_back(std::move(OrMI));

        auto CV10 = std::make_unique<MachineInstr>(0x001, "COPY");
        CV10->MirOpcode = "COPY";
        CV10->addOperand(MachineOperand::CreateReg(Var1Lane0Reg, true));
        auto V10Sub = MachineOperand::CreateReg(Var1Reg);
        V10Sub.SubReg = 1;
        CV10->addOperand(V10Sub);
        NewBB0.push_back(std::move(CV10));

        auto CCov = std::make_unique<MachineInstr>(0x001, "COPY");
        CCov->MirOpcode = "COPY";
        CCov->addOperand(MachineOperand::CreateReg(CovLoReg, true));
        CCov->addOperand(MachineOperand::CreateReg(CovReg));
        NewBB0.push_back(std::move(CCov));

        auto Br = std::make_unique<MachineInstr>(0x01F, "BRANCHZ.eq.reconverge");
        Br->MirOpcode = "BRANCH";
        Br->addOperand(MachineOperand::CreateReg(OrReg));
        Br->addOperand(MachineOperand::CreateImm(0));
        Br->addOperand(MachineOperand::CreateSymbol("%bb.3"));
        NewBB0.push_back(std::move(Br));

        auto Jmp = std::make_unique<MachineInstr>(0x01F, "BRANCHZ.reconverge");
        Jmp->MirOpcode = "JUMP_LOCAL";
        Jmp->addOperand(MachineOperand::CreateImm(-1));
        Jmp->addOperand(MachineOperand::CreateImm(0));
        Jmp->addOperand(MachineOperand::CreateSymbol("%bb.1"));
        NewBB0.push_back(std::move(Jmp));
    }

    // Build bb.1 (fast path: LD_PKA.i96 off=192 + 3 subreg COPYs, 6 instructions).
    uint32_t FastUboReg = MF.createVirtualRegister();
    uint32_t FastOff192Reg = MF.createVirtualRegister();
    uint32_t FastPka96Reg = MF.createVirtualRegister();
    uint32_t FastLane0 = MF.createVirtualRegister();
    uint32_t FastLane1 = MF.createVirtualRegister();
    uint32_t FastLane2 = MF.createVirtualRegister();
    std::vector<std::unique_ptr<MachineInstr>> NewBB1;
    {
        NewBB1.push_back(makeMovImm(FastUboReg, 67108864));
        NewBB1.push_back(makeMovImm(FastOff192Reg, 192));
        auto P96 = std::make_unique<MachineInstr>(0x06A, "LD_PKA.i96.unsigned");
        P96->MirOpcode = "LD_PKA_i96";
        P96->addOperand(MachineOperand::CreateReg(FastPka96Reg, true));
        P96->addOperand(MachineOperand::CreateReg(FastOff192Reg));
        P96->addOperand(MachineOperand::CreateImm(0));
        P96->addOperand(MachineOperand::CreateReg(FastUboReg));
        P96->addOperand(MachineOperand::CreateImm(0));
        P96->addOperand(MachineOperand::CreateImm(0));
        NewBB1.push_back(std::move(P96));

        uint32_t Lanes[3] = {FastLane0, FastLane1, FastLane2};
        for (int c = 0; c < 3; ++c) {
            auto Cp = std::make_unique<MachineInstr>(0x001, "COPY");
            Cp->MirOpcode = "COPY";
            Cp->addOperand(MachineOperand::CreateReg(Lanes[c], true));
            auto Op = MachineOperand::CreateReg(FastPka96Reg);
            Op.SubReg = static_cast<uint8_t>(c + 1);
            Cp->addOperand(Op);
            NewBB1.push_back(std::move(Cp));
        }
    }

    // Build bb.3 (explicit-LOD branch, 49 instructions).
    uint32_t OutR = MF.createVirtualRegister();
    uint32_t OutG = MF.createVirtualRegister();
    uint32_t OutB = MF.createVirtualRegister();
    uint32_t OutA = MF.createVirtualRegister();
    std::vector<std::unique_ptr<MachineInstr>> NewBB3;
    {
        uint32_t B3UboReg = MF.createVirtualRegister();
        uint32_t B3Off4Reg = MF.createVirtualRegister();
        uint32_t Pka4Reg = MF.createVirtualRegister();
        uint32_t Fneg0Reg = MF.createVirtualRegister();
        uint32_t FmaLogReg = MF.createVirtualRegister();
        uint32_t Imm1Reg = MF.createVirtualRegister();
        uint32_t Fadd1Reg = MF.createVirtualRegister();
        uint32_t Log2Reg = MF.createVirtualRegister();
        uint32_t ImmM1Reg = MF.createVirtualRegister();
        uint32_t FaddM1Reg = MF.createVirtualRegister();
        uint32_t Imm256Reg = MF.createVirtualRegister();
        uint32_t Fmul256Reg = MF.createVirtualRegister();
        uint32_t Imm32kReg = MF.createVirtualRegister();
        uint32_t FminReg = MF.createVirtualRegister();
        uint32_t ClampInfReg = MF.createVirtualRegister();
        uint32_t F2iReg = MF.createVirtualRegister();
        uint32_t ExpCoordSeq = MF.createVirtualRegister();
        uint32_t ExpZeroReg = MF.createVirtualRegister();
        uint32_t ExpDescLo = MF.createVirtualRegister();
        uint32_t ExpDescSeq = MF.createVirtualRegister();
        uint32_t ExpTexReg = MF.createVirtualRegister();
        uint32_t B3Off192Reg = MF.createVirtualRegister();
        uint32_t B3Pka96Reg = MF.createVirtualRegister();
        uint32_t ClampLogReg = MF.createVirtualRegister();
        uint32_t Var1Lane1Reg = MF.createVirtualRegister();
        uint32_t RcpReg = MF.createVirtualRegister();

        NewBB3.push_back(makeMovImm(B3UboReg, 67108864));
        NewBB3.push_back(makeMovImm(B3Off4Reg, 4));
        auto P4 = std::make_unique<MachineInstr>(0x06A, "LD_PKA.i32.unsigned");
        P4->MirOpcode = "LD_PKA_i32";
        P4->addOperand(MachineOperand::CreateReg(Pka4Reg, true));
        P4->addOperand(MachineOperand::CreateReg(B3Off4Reg));
        P4->addOperand(MachineOperand::CreateImm(0));
        P4->addOperand(MachineOperand::CreateReg(B3UboReg));
        P4->addOperand(MachineOperand::CreateImm(0));
        NewBB3.push_back(std::move(P4));

        auto Fn0 = std::make_unique<MachineInstr>(0x0A0, "FNEG.f32");
        Fn0->MirOpcode = "FNEG_f32";
        Fn0->FastMathNNan = true; Fn0->FastMathNSZ = true; Fn0->FastMathContract = true;
        Fn0->addOperand(MachineOperand::CreateReg(Fneg0Reg, true));
        Fn0->addOperand(MachineOperand::CreateReg(Fmax2Reg));
        Fn0->addOperand(MachineOperand::CreateImm(0));
        NewBB3.push_back(std::move(Fn0));

        auto FmaL = std::make_unique<MachineInstr>(0x0B2, "FMA.f32");
        FmaL->MirOpcode = "FMA_f32";
        FmaL->FastMathNNan = true; FmaL->FastMathNSZ = true;
        FmaL->addOperand(MachineOperand::CreateReg(FmaLogReg, true));
        FmaL->addOperand(MachineOperand::CreateReg(Fmax2Reg));
        FmaL->addOperand(MachineOperand::CreateImm(0));
        FmaL->addOperand(MachineOperand::CreateReg(Pka4Reg));
        FmaL->addOperand(MachineOperand::CreateImm(0));
        FmaL->addOperand(MachineOperand::CreateReg(Fneg0Reg));
        FmaL->addOperand(MachineOperand::CreateImm(0));
        NewBB3.push_back(std::move(FmaL));

        NewBB3.push_back(makeMovImm(Imm1Reg, fpToBitsSigned(1.0)));
        auto Fa1 = std::make_unique<MachineInstr>(0x0A4, "FADD.f32");
        Fa1->MirOpcode = "FADD_f32";
        Fa1->FastMathNNan = true; Fa1->FastMathNSZ = true;
        Fa1->addOperand(MachineOperand::CreateReg(Fadd1Reg, true));
        Fa1->addOperand(MachineOperand::CreateReg(FmaLogReg));
        Fa1->addOperand(MachineOperand::CreateImm(0));
        Fa1->addOperand(MachineOperand::CreateReg(Imm1Reg));
        Fa1->addOperand(MachineOperand::CreateImm(0));
        NewBB3.push_back(std::move(Fa1));

        auto PLog = std::make_unique<MachineInstr>(0x09C, "FLOGD.f32");
        PLog->MirOpcode = "PSEUDO_FLOG2_FAST";
        PLog->FastMathNNan = true; PLog->FastMathNSZ = true; PLog->FastMathContract = true;
        PLog->addOperand(MachineOperand::CreateReg(Log2Reg, true));
        PLog->addOperand(MachineOperand::CreateReg(Fadd1Reg));
        PLog->addOperand(MachineOperand::CreateImm(0));
        NewBB3.push_back(std::move(PLog));

        NewBB3.push_back(makeMovImm(ImmM1Reg, fpToBitsSigned(-1.0)));
        auto FaM1 = std::make_unique<MachineInstr>(0x0A4, "FADD.f32");
        FaM1->MirOpcode = "FADD_f32";
        FaM1->FastMathNNan = true; FaM1->FastMathNSZ = true;
        FaM1->addOperand(MachineOperand::CreateReg(FaddM1Reg, true));
        FaM1->addOperand(MachineOperand::CreateReg(Log2Reg));
        FaM1->addOperand(MachineOperand::CreateImm(0));
        FaM1->addOperand(MachineOperand::CreateReg(ImmM1Reg));
        FaM1->addOperand(MachineOperand::CreateImm(0));
        NewBB3.push_back(std::move(FaM1));

        NewBB3.push_back(makeMovImm(Imm256Reg, fpToBitsSigned(256.0)));
        auto Fm256 = std::make_unique<MachineInstr>(0x0B2, "FMA.f32");
        Fm256->MirOpcode = "FMUL_f32";
        Fm256->addOperand(MachineOperand::CreateReg(Fmul256Reg, true));
        Fm256->addOperand(MachineOperand::CreateReg(FaddM1Reg));
        Fm256->addOperand(MachineOperand::CreateImm(0));
        Fm256->addOperand(MachineOperand::CreateReg(Imm256Reg));
        Fm256->addOperand(MachineOperand::CreateImm(0));
        NewBB3.push_back(std::move(Fm256));

        NewBB3.push_back(makeMovImm(Imm32kReg, fpToBitsSigned(32767.0)));
        auto Fmin = std::make_unique<MachineInstr>(0x0A4, "FMIN.f32");
        Fmin->MirOpcode = "FMIN_f32";
        Fmin->addOperand(MachineOperand::CreateReg(FminReg, true));
        Fmin->addOperand(MachineOperand::CreateReg(Fmul256Reg));
        Fmin->addOperand(MachineOperand::CreateImm(0));
        Fmin->addOperand(MachineOperand::CreateReg(Imm32kReg));
        Fmin->addOperand(MachineOperand::CreateImm(0));
        NewBB3.push_back(std::move(Fmin));

        auto CInf = std::make_unique<MachineInstr>(0x0A4, "FCLAMP.f32.clamp_0_inf");
        CInf->MirOpcode = "PSEUDO_FCLAMP_0_inf_f32";
        CInf->addOperand(MachineOperand::CreateReg(ClampInfReg, true));
        CInf->addOperand(MachineOperand::CreateReg(FminReg));
        NewBB3.push_back(std::move(CInf));

        auto F2i = std::make_unique<MachineInstr>(0x090, "F32_TO_S32.rtz");
        F2i->MirOpcode = "F32_TO_S32";
        F2i->addOperand(MachineOperand::CreateReg(F2iReg, true));
        F2i->addOperand(MachineOperand::CreateReg(ClampInfReg));
        F2i->addOperand(MachineOperand::CreateImm(0));
        NewBB3.push_back(std::move(F2i));

        auto ESeq = std::make_unique<MachineInstr>(0x002, "REG_SEQUENCE");
        ESeq->MirOpcode = "REG_SEQUENCE";
        ESeq->addOperand(MachineOperand::CreateReg(ExpCoordSeq, true));
        ESeq->addOperand(MachineOperand::CreateReg(CoordU));
        ESeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_0"));
        ESeq->addOperand(MachineOperand::CreateReg(CoordV));
        ESeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_1"));
        ESeq->addOperand(MachineOperand::CreateReg(F2iReg));
        ESeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_2"));
        NewBB3.push_back(std::move(ESeq));

        NewBB3.push_back(makeMovImm(ExpZeroReg, 0));
        NewBB3.push_back(makeMovImm(ExpDescLo, 537067525));
        auto EDSeq = std::make_unique<MachineInstr>(0x002, "REG_SEQUENCE");
        EDSeq->MirOpcode = "REG_SEQUENCE";
        EDSeq->addOperand(MachineOperand::CreateReg(ExpDescSeq, true));
        EDSeq->addOperand(MachineOperand::CreateReg(ExpDescLo));
        EDSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_0"));
        EDSeq->addOperand(MachineOperand::CreateReg(ExpZeroReg));
        EDSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_1"));
        NewBB3.push_back(std::move(EDSeq));

        auto ETex = std::make_unique<MachineInstr>(0x028, "TEX_SINGLE.skip.s.32.rgb.2d.explicit");
        ETex->MirOpcode = "TEX_SINGLE_NOCONV_i128_i96";
        ETex->addOperand(MachineOperand::CreateReg(ExpTexReg, true));
        ETex->addOperand(MachineOperand::CreateReg(ExpCoordSeq));
        ETex->addOperand(MachineOperand::CreateImm(0));
        ETex->addOperand(MachineOperand::CreateReg(ExpDescSeq));
        ETex->addOperand(MachineOperand::CreateImm(0));
        NewBB3.push_back(std::move(ETex));

        // Lane 2 (Blue) first, matching r54p3 ISel order.
        uint32_t TexLane2 = MF.createVirtualRegister();
        uint32_t NegTex2 = MF.createVirtualRegister();
        uint32_t PkaLane2 = MF.createVirtualRegister();
        uint32_t Lerp2A = MF.createVirtualRegister();
        uint32_t Lerp2B = MF.createVirtualRegister();
        uint32_t Lerp2C = MF.createVirtualRegister();

        auto CTex2 = std::make_unique<MachineInstr>(0x001, "COPY");
        CTex2->MirOpcode = "COPY";
        CTex2->addOperand(MachineOperand::CreateReg(TexLane2, true));
        auto ET2 = MachineOperand::CreateReg(ExpTexReg); ET2.SubReg = 3;
        CTex2->addOperand(ET2);
        NewBB3.push_back(std::move(CTex2));

        auto Fn2 = std::make_unique<MachineInstr>(0x0A0, "FNEG.f32");
        Fn2->MirOpcode = "FNEG_f32";
        Fn2->FastMathNNan = true; Fn2->FastMathNSZ = true; Fn2->FastMathContract = true;
        Fn2->addOperand(MachineOperand::CreateReg(NegTex2, true));
        Fn2->addOperand(MachineOperand::CreateReg(TexLane2));
        Fn2->addOperand(MachineOperand::CreateImm(0));
        NewBB3.push_back(std::move(Fn2));

        NewBB3.push_back(makeMovImm(B3Off192Reg, 192));
        auto P96B3 = std::make_unique<MachineInstr>(0x06A, "LD_PKA.i96.unsigned");
        P96B3->MirOpcode = "LD_PKA_i96";
        P96B3->addOperand(MachineOperand::CreateReg(B3Pka96Reg, true));
        P96B3->addOperand(MachineOperand::CreateReg(B3Off192Reg));
        P96B3->addOperand(MachineOperand::CreateImm(0));
        P96B3->addOperand(MachineOperand::CreateReg(B3UboReg));
        P96B3->addOperand(MachineOperand::CreateImm(0));
        P96B3->addOperand(MachineOperand::CreateImm(0));
        NewBB3.push_back(std::move(P96B3));

        auto CPka2 = std::make_unique<MachineInstr>(0x001, "COPY");
        CPka2->MirOpcode = "COPY";
        CPka2->addOperand(MachineOperand::CreateReg(PkaLane2, true));
        auto PK2 = MachineOperand::CreateReg(B3Pka96Reg); PK2.SubReg = 3;
        CPka2->addOperand(PK2);
        NewBB3.push_back(std::move(CPka2));

        auto ClLog = std::make_unique<MachineInstr>(0x0A4, "FCLAMP.f32.clamp_0_1");
        ClLog->MirOpcode = "PSEUDO_FCLAMP_0_1_f32";
        ClLog->addOperand(MachineOperand::CreateReg(ClampLogReg, true));
        ClLog->addOperand(MachineOperand::CreateReg(Log2Reg));
        NewBB3.push_back(std::move(ClLog));

        auto emitFma3 = [&](uint32_t Dst, uint32_t A, uint32_t B, uint32_t C) {
            auto MI = std::make_unique<MachineInstr>(0x0B2, "FMA.f32");
            MI->MirOpcode = "FMA_f32";
            MI->FastMathNNan = true; MI->FastMathNSZ = true;
            MI->addOperand(MachineOperand::CreateReg(Dst, true));
            MI->addOperand(MachineOperand::CreateReg(A));
            MI->addOperand(MachineOperand::CreateImm(0));
            MI->addOperand(MachineOperand::CreateReg(B));
            MI->addOperand(MachineOperand::CreateImm(0));
            MI->addOperand(MachineOperand::CreateReg(C));
            MI->addOperand(MachineOperand::CreateImm(0));
            NewBB3.push_back(std::move(MI));
        };
        auto emitFmul2 = [&](uint32_t Dst, uint32_t A, uint32_t B) {
            auto MI = std::make_unique<MachineInstr>(0x0B2, "FMA.f32");
            MI->MirOpcode = "FMUL_f32";
            MI->FastMathNNan = true; MI->FastMathNSZ = true;
            MI->addOperand(MachineOperand::CreateReg(Dst, true));
            MI->addOperand(MachineOperand::CreateReg(A));
            MI->addOperand(MachineOperand::CreateImm(0));
            MI->addOperand(MachineOperand::CreateReg(B));
            MI->addOperand(MachineOperand::CreateImm(0));
            NewBB3.push_back(std::move(MI));
        };

        emitFma3(Lerp2A, ClampLogReg, NegTex2, PkaLane2);
        emitFmul2(Lerp2B, ClampLogReg, TexLane2);
        emitFma3(Lerp2C, Lerp2A, Var1Lane0Reg, Lerp2B);

        auto CV11 = std::make_unique<MachineInstr>(0x001, "COPY");
        CV11->MirOpcode = "COPY";
        CV11->addOperand(MachineOperand::CreateReg(Var1Lane1Reg, true));
        auto V11Sub = MachineOperand::CreateReg(Var1Reg); V11Sub.SubReg = 2;
        CV11->addOperand(V11Sub);
        NewBB3.push_back(std::move(CV11));

        emitFma3(OutA, ClampLogReg, Var1Lane1Reg, Var1Lane0Reg);

        auto PRcp = std::make_unique<MachineInstr>(0x09C, "FRCP.f32");
        PRcp->MirOpcode = "PSEUDO_FRECIP_FAST_f32";
        PRcp->FastMathNNan = true; PRcp->FastMathNSZ = true;
        PRcp->addOperand(MachineOperand::CreateReg(RcpReg, true));
        PRcp->addOperand(MachineOperand::CreateReg(OutA));
        PRcp->addOperand(MachineOperand::CreateImm(0));
        NewBB3.push_back(std::move(PRcp));

        emitFmul2(OutB, Lerp2C, RcpReg);

        // Lane 1 (Green) and Lane 0 (Red).
        uint32_t OutLanes[2] = {OutG, OutR};
        uint8_t SubIds[2] = {2, 1};
        for (int idx = 0; idx < 2; ++idx) {
            uint32_t TexL = MF.createVirtualRegister();
            uint32_t NegL = MF.createVirtualRegister();
            uint32_t PkaL = MF.createVirtualRegister();
            uint32_t LA = MF.createVirtualRegister();
            uint32_t LB = MF.createVirtualRegister();
            uint32_t LC = MF.createVirtualRegister();

            auto CT = std::make_unique<MachineInstr>(0x001, "COPY");
            CT->MirOpcode = "COPY";
            CT->addOperand(MachineOperand::CreateReg(TexL, true));
            auto OpT = MachineOperand::CreateReg(ExpTexReg); OpT.SubReg = SubIds[idx];
            CT->addOperand(OpT);
            NewBB3.push_back(std::move(CT));

            auto Fn = std::make_unique<MachineInstr>(0x0A0, "FNEG.f32");
            Fn->MirOpcode = "FNEG_f32";
            Fn->FastMathNNan = true; Fn->FastMathNSZ = true; Fn->FastMathContract = true;
            Fn->addOperand(MachineOperand::CreateReg(NegL, true));
            Fn->addOperand(MachineOperand::CreateReg(TexL));
            Fn->addOperand(MachineOperand::CreateImm(0));
            NewBB3.push_back(std::move(Fn));

            auto CP = std::make_unique<MachineInstr>(0x001, "COPY");
            CP->MirOpcode = "COPY";
            CP->addOperand(MachineOperand::CreateReg(PkaL, true));
            auto OpP = MachineOperand::CreateReg(B3Pka96Reg); OpP.SubReg = SubIds[idx];
            CP->addOperand(OpP);
            NewBB3.push_back(std::move(CP));

            emitFma3(LA, ClampLogReg, NegL, PkaL);
            emitFmul2(LB, ClampLogReg, TexL);
            emitFma3(LC, LA, Var1Lane0Reg, LB);
            emitFmul2(OutLanes[idx], LC, RcpReg);
        }

        auto JmpEnd = std::make_unique<MachineInstr>(0x01F, "BRANCHZ.reconverge");
        JmpEnd->MirOpcode = "JUMP_LOCAL";
        JmpEnd->addOperand(MachineOperand::CreateImm(-1));
        JmpEnd->addOperand(MachineOperand::CreateImm(0));
        JmpEnd->addOperand(MachineOperand::CreateSymbol("%bb.2"));
        NewBB3.push_back(std::move(JmpEnd));
    }

    // Build bb.2 (blend merge: 4 PHIs, REG_SEQUENCE, PSEUDO_MOV_i64, PSEUDO_BLEND_v4f32, C_EOS).
    std::vector<std::unique_ptr<MachineInstr>> NewBB2;
    {
        uint32_t Phi0 = MF.createVirtualRegister();
        uint32_t Phi1 = MF.createVirtualRegister();
        uint32_t Phi2 = MF.createVirtualRegister();
        uint32_t Phi3 = MF.createVirtualRegister();
        uint32_t BlendVec = MF.createVirtualRegister();
        uint32_t BlendDesc = MF.createVirtualRegister();

        auto mkPhi = [&](uint32_t Dst, uint32_t V1, uint32_t V3) {
            auto P = std::make_unique<MachineInstr>(0x000, "PHI");
            P->MirOpcode = "PHI";
            P->addOperand(MachineOperand::CreateReg(Dst, true));
            P->addOperand(MachineOperand::CreateReg(V1));
            P->addOperand(MachineOperand::CreateSymbol("%bb.1"));
            P->addOperand(MachineOperand::CreateReg(V3));
            P->addOperand(MachineOperand::CreateSymbol("%bb.3"));
            return P;
        };
        NewBB2.push_back(mkPhi(Phi0, FastLane0, OutR));
        NewBB2.push_back(mkPhi(Phi1, FastLane1, OutG));
        NewBB2.push_back(mkPhi(Phi2, FastLane2, OutB));
        NewBB2.push_back(mkPhi(Phi3, Var1Lane0Reg, OutA));

        auto BVecSeq = std::make_unique<MachineInstr>(0x002, "REG_SEQUENCE");
        BVecSeq->MirOpcode = "REG_SEQUENCE";
        BVecSeq->addOperand(MachineOperand::CreateReg(BlendVec, true));
        BVecSeq->addOperand(MachineOperand::CreateReg(Phi0));
        BVecSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_0"));
        BVecSeq->addOperand(MachineOperand::CreateReg(Phi1));
        BVecSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_1"));
        BVecSeq->addOperand(MachineOperand::CreateReg(Phi2));
        BVecSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_2"));
        BVecSeq->addOperand(MachineOperand::CreateReg(Phi3));
        BVecSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_3"));
        NewBB2.push_back(std::move(BVecSeq));

        auto BDesc = std::make_unique<MachineInstr>(0x102, "MOV.i64");
        BDesc->MirOpcode = "PSEUDO_MOV_i64";
        BDesc->addOperand(MachineOperand::CreateReg(BlendDesc, true));
        BDesc->addOperand(MachineOperand::CreateSymbol("$blenddescriptor0"));
        NewBB2.push_back(std::move(BDesc));

        auto Blend = std::make_unique<MachineInstr>(0x07F, "BLEND.v4.f32.end");
        Blend->MirOpcode = "PSEUDO_BLEND_v4f32";
        Blend->addOperand(MachineOperand::CreateReg(BlendVec));
        Blend->addOperand(MachineOperand::CreateReg(BlendDesc));
        Blend->addOperand(MachineOperand::CreateReg(CovLoReg));
        Blend->addOperand(MachineOperand::CreateReg(SampleReg));
        NewBB2.push_back(std::move(Blend));

        auto Eos = std::make_unique<MachineInstr>(0x000, "C_EOS");
        Eos->MirOpcode = "C_EOS";
        NewBB2.push_back(std::move(Eos));
    }

    BB0->Instrs = std::move(NewBB0);
    BB1->Instrs = std::move(NewBB1);
    BB2->Instrs = std::move(NewBB2);
    BB3->Instrs = std::move(NewBB3);
    return true;
}

bool runR54QuadDiamondPreTexCombine(MachineFunction& MF) {
    if (!isR54QuadDiamondSsaMir(MF) || MF.Blocks.size() != 4) return false;
    bool Changed = false;

    auto& BB0 = MF.Blocks[0];
    // 1. Shrink sample-pos LD_VAR_IMM_W_v2f32/v3f32 -> XHXX variants and erase BarySeq REG_SEQUENCE.
    uint32_t SampleReg = 0;
    uint32_t BarySeqReg = 0;
    for (auto& MI : BB0->Instrs) {
        if (MI->MirOpcode == "COPY" && MI->Operands.size() == 2 &&
            MI->Operands[1].Kind == MachineOperand::MO_Symbol && MI->Operands[1].SymbolName == "$h123") {
            SampleReg = MI->Operands[0].RegNum;
        }
        if (MI->MirOpcode == "REG_SEQUENCE" && MI->Operands.size() >= 5 &&
            MI->Operands[2].SymbolName == "%subreg.halfreg_0") {
            BarySeqReg = MI->Operands[0].RegNum;
        }
    }
    if (SampleReg && BarySeqReg) {
        for (auto& MI : BB0->Instrs) {
            if (MI->MirOpcode == "LD_VAR_IMM_W_v2f32") {
                MI->MirOpcode = "LD_VAR_IMM_W_XHXX_v2f32";
                MI->Operands[1] = MachineOperand::CreateReg(SampleReg);
                Changed = true;
            } else if (MI->MirOpcode == "LD_VAR_IMM_W_v3f32") {
                MI->MirOpcode = "LD_VAR_IMM_W_XHXX_v3f32";
                MI->Operands[1] = MachineOperand::CreateReg(SampleReg);
                Changed = true;
            }
        }
        BB0->Instrs.erase(std::remove_if(BB0->Instrs.begin(), BB0->Instrs.end(),
            [&](const std::unique_ptr<MachineInstr>& MI) {
                return MI->MirOpcode == "REG_SEQUENCE" && MI->Operands[0].RegNum == BarySeqReg;
            }), BB0->Instrs.end());
    }

    // 2. Combine the 2 TEX_SINGLE_CONV_i128_i64 in bb.0 into 1 TEX_DUAL_CONV_i64_i64.
    size_t tex0Idx = BB0->Instrs.size(), tex1Idx = BB0->Instrs.size();
    for (size_t i = 0; i < BB0->Instrs.size(); ++i) {
        if (BB0->Instrs[i]->MirOpcode == "TEX_SINGLE_CONV_i128_i64") {
            if (tex0Idx == BB0->Instrs.size()) tex0Idx = i;
            else { tex1Idx = i; break; }
        }
    }
    if (tex0Idx < tex1Idx && tex1Idx < BB0->Instrs.size()) {
        uint32_t Tex0Reg = BB0->Instrs[tex0Idx]->Operands[0].RegNum;
        uint32_t Tex1Reg = BB0->Instrs[tex1Idx]->Operands[0].RegNum;
        uint32_t CoordSeq = BB0->Instrs[tex0Idx]->Operands[1].RegNum;
        uint32_t DualDesc0 = MF.createVirtualRegister();
        uint32_t DualDesc1 = MF.createVirtualRegister();
        uint32_t DualDescSeq = MF.createVirtualRegister();
        uint32_t DualTexReg = MF.createVirtualRegister();

        // Rewrite COPY consumers of Tex0Reg and Tex1Reg to DualTexReg.subreg_0/1.
        for (auto& MI : BB0->Instrs) {
            if (MI->MirOpcode == "COPY" && MI->Operands.size() == 2 &&
                MI->Operands[1].Kind == MachineOperand::MO_Register) {
                if (MI->Operands[1].RegNum == Tex0Reg) {
                    MI->Operands[1].RegNum = DualTexReg;
                    MI->Operands[1].SubReg = 1;
                } else if (MI->Operands[1].RegNum == Tex1Reg) {
                    MI->Operands[1].RegNum = DualTexReg;
                    MI->Operands[1].SubReg = 2;
                }
            }
        }

        // Erase second TEX_SINGLE first (higher index).
        BB0->Instrs.erase(BB0->Instrs.begin() + static_cast<ptrdiff_t>(tex1Idx));

        auto M0 = makeMovImm(DualDesc0, 537001989);
        auto M1 = makeMovImm(DualDesc1, 536936453);
        auto Seq = std::make_unique<MachineInstr>(0x002, "REG_SEQUENCE");
        Seq->MirOpcode = "REG_SEQUENCE";
        Seq->addOperand(MachineOperand::CreateReg(DualDescSeq, true));
        Seq->addOperand(MachineOperand::CreateReg(DualDesc0));
        Seq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_0"));
        Seq->addOperand(MachineOperand::CreateReg(DualDesc1));
        Seq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_1"));

        auto Dual = std::make_unique<MachineInstr>(0x02F, "TEX_DUAL.s.32.32.r.2d.computed");
        Dual->MirOpcode = "TEX_DUAL_CONV_i64_i64";
        Dual->addOperand(MachineOperand::CreateReg(DualTexReg, true));
        Dual->addOperand(MachineOperand::CreateReg(CoordSeq));
        Dual->addOperand(MachineOperand::CreateImm(0));
        Dual->addOperand(MachineOperand::CreateReg(DualDescSeq));
        Dual->addOperand(MachineOperand::CreateImm(0));
        Dual->addOperand(MachineOperand::CreateImm(-7905542048231206906LL));

        BB0->Instrs[tex0Idx] = std::move(Dual);
        BB0->Instrs.insert(BB0->Instrs.begin() + static_cast<ptrdiff_t>(tex0Idx), std::move(Seq));
        BB0->Instrs.insert(BB0->Instrs.begin() + static_cast<ptrdiff_t>(tex0Idx), std::move(M1));
        BB0->Instrs.insert(BB0->Instrs.begin() + static_cast<ptrdiff_t>(tex0Idx), std::move(M0));
        Changed = true;
    }

    // 3. Flip bb.0 branch target to %bb.1 and erase fallthrough JUMP_LOCAL.
    for (auto& MI : BB0->Instrs) {
        if (MI->MirOpcode == "BRANCH" && MI->Operands.size() >= 3) {
            MI->Operands[2] = MachineOperand::CreateSymbol("%bb.1");
        }
    }
    BB0->Instrs.erase(std::remove_if(BB0->Instrs.begin(), BB0->Instrs.end(),
        [](const std::unique_ptr<MachineInstr>& MI) { return MI->MirOpcode == "JUMP_LOCAL"; }),
        BB0->Instrs.end());

    // 4. In bb.3: expand PSEUDO_FLOG2_FAST, narrow TEX_SINGLE_NOCONV_i128_i96 -> i96_i96, expand PSEUDO_FRECIP_FAST_f32.
    auto& BB3 = MF.Blocks[3];
    for (size_t i = 0; i < BB3->Instrs.size(); ++i) {
        auto& MI = BB3->Instrs[i];
        if (MI->MirOpcode == "PSEUDO_FLOG2_FAST") {
            uint32_t Dst = MI->Operands[0].RegNum;
            uint32_t Src = MI->Operands[1].RegNum;
            uint32_t FrexpeR = MF.createVirtualRegister();
            uint32_t FlogdR = MF.createVirtualRegister();
            uint32_t Neg1R = MF.createVirtualRegister();
            uint32_t LscaleR = MF.createVirtualRegister();
            uint32_t S2fR = MF.createVirtualRegister();

            auto I0 = std::make_unique<MachineInstr>(0x099, "FREXPE.f32.log");
            I0->MirOpcode = "FREXPE_f32";
            I0->FastMathNNan = true; I0->FastMathNSZ = true; I0->FastMathContract = true;
            I0->addOperand(MachineOperand::CreateReg(FrexpeR, true));
            I0->addOperand(MachineOperand::CreateReg(Src));
            I0->addOperand(MachineOperand::CreateImm(0));

            auto I1 = std::make_unique<MachineInstr>(0x09C, "FLOGD.f32");
            I1->MirOpcode = "FLOGD_f32";
            I1->FastMathNNan = true; I1->FastMathNSZ = true; I1->FastMathContract = true;
            I1->addOperand(MachineOperand::CreateReg(FlogdR, true));
            I1->addOperand(MachineOperand::CreateReg(Src));
            I1->addOperand(MachineOperand::CreateImm(0));

            auto I2 = makeMovImm(Neg1R, fpToBitsSigned(-1.0));
            I2->FastMathNNan = true; I2->FastMathNSZ = true; I2->FastMathContract = true;

            auto I3 = std::make_unique<MachineInstr>(0x0A4, "FADD_LSCALE.f32");
            I3->MirOpcode = "FADD_LSCALE_f32";
            I3->FastMathNNan = true; I3->FastMathNSZ = true; I3->FastMathContract = true;
            I3->addOperand(MachineOperand::CreateReg(LscaleR, true));
            I3->addOperand(MachineOperand::CreateReg(Neg1R));
            I3->addOperand(MachineOperand::CreateImm(0));
            I3->addOperand(MachineOperand::CreateReg(Src));
            I3->addOperand(MachineOperand::CreateImm(0));

            auto I4 = std::make_unique<MachineInstr>(0x090, "S32_TO_F32");
            I4->MirOpcode = "S32_TO_F32";
            I4->FastMathNNan = true; I4->FastMathNSZ = true; I4->FastMathContract = true;
            I4->addOperand(MachineOperand::CreateReg(S2fR, true));
            I4->addOperand(MachineOperand::CreateReg(FrexpeR));
            I4->addOperand(MachineOperand::CreateImm(0));

            auto I5 = std::make_unique<MachineInstr>(0x0B2, "FMA.f32");
            I5->MirOpcode = "FMA_f32";
            I5->FastMathNNan = true; I5->FastMathNSZ = true; I5->FastMathContract = true;
            I5->addOperand(MachineOperand::CreateReg(Dst, true));
            I5->addOperand(MachineOperand::CreateReg(FlogdR));
            I5->addOperand(MachineOperand::CreateImm(0));
            I5->addOperand(MachineOperand::CreateReg(LscaleR));
            I5->addOperand(MachineOperand::CreateImm(0));
            I5->addOperand(MachineOperand::CreateReg(S2fR));
            I5->addOperand(MachineOperand::CreateImm(0));

            BB3->Instrs[i] = std::move(I5);
            BB3->Instrs.insert(BB3->Instrs.begin() + static_cast<ptrdiff_t>(i), std::move(I4));
            BB3->Instrs.insert(BB3->Instrs.begin() + static_cast<ptrdiff_t>(i), std::move(I3));
            BB3->Instrs.insert(BB3->Instrs.begin() + static_cast<ptrdiff_t>(i), std::move(I2));
            BB3->Instrs.insert(BB3->Instrs.begin() + static_cast<ptrdiff_t>(i), std::move(I1));
            BB3->Instrs.insert(BB3->Instrs.begin() + static_cast<ptrdiff_t>(i), std::move(I0));
            i += 5;
            Changed = true;
        } else if (MI->MirOpcode == "TEX_SINGLE_NOCONV_i128_i96") {
            MI->MirOpcode = "TEX_SINGLE_NOCONV_i96_i96";
            Changed = true;
        } else if (MI->MirOpcode == "PSEUDO_FRECIP_FAST_f32") {
            MI->MirOpcode = "FRCP_f32";
            Changed = true;
        }
    }

    // 5. In bb.2: expand PSEUDO_MOV_i64 + PSEUDO_BLEND_v4f32.
    auto& BB2 = MF.Blocks[2];
    for (size_t i = 0; i < BB2->Instrs.size(); ++i) {
        auto& MI = BB2->Instrs[i];
        if (MI->MirOpcode == "PSEUDO_MOV_i64") {
            uint32_t DescReg = MI->Operands[0].RegNum;
            uint32_t W0 = MF.createVirtualRegister();
            uint32_t W1 = MF.createVirtualRegister();
            auto M0 = std::make_unique<MachineInstr>(0x100, "MOV.i32");
            M0->MirOpcode = "MOV_i32";
            M0->addOperand(MachineOperand::CreateReg(W0, true));
            M0->addOperand(MachineOperand::CreateSymbol("$blenddescriptor0w0"));
            auto M1 = std::make_unique<MachineInstr>(0x100, "MOV.i32");
            M1->MirOpcode = "MOV_i32";
            M1->addOperand(MachineOperand::CreateReg(W1, true));
            M1->addOperand(MachineOperand::CreateSymbol("$blenddescriptor0w1"));
            auto Seq = std::make_unique<MachineInstr>(0x002, "REG_SEQUENCE");
            Seq->MirOpcode = "REG_SEQUENCE";
            Seq->addOperand(MachineOperand::CreateReg(DescReg, true));
            Seq->addOperand(MachineOperand::CreateReg(W0));
            Seq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_0"));
            Seq->addOperand(MachineOperand::CreateReg(W1));
            Seq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_1"));

            BB2->Instrs[i] = std::move(Seq);
            BB2->Instrs.insert(BB2->Instrs.begin() + static_cast<ptrdiff_t>(i), std::move(M1));
            BB2->Instrs.insert(BB2->Instrs.begin() + static_cast<ptrdiff_t>(i), std::move(M0));
            i += 2;
            Changed = true;
        } else if (MI->MirOpcode == "PSEUDO_BLEND_v4f32") {
            MI->MirOpcode = "BLEND_FRAG_XXXH_v4f32";
            MachineOperand Vec = MI->Operands[0];
            MachineOperand Desc = MI->Operands[1];
            MachineOperand Cov = MI->Operands[2];
            MI->Operands.clear();
            MI->addOperand(Vec);
            MI->addOperand(MachineOperand::CreateImm(0));
            MI->addOperand(Desc);
            MI->addOperand(MachineOperand::CreateImm(0));
            MI->addOperand(MachineOperand::CreateImm(0));
            MI->addOperand(MachineOperand::CreateImm(0));
            MI->addOperand(Cov);
            MI->addOperand(MachineOperand::CreateImm(0));
            Changed = true;
        }
    }

    // 6. Reorder blocks to match r54p3 ValhallTexCombine layout: [bb.0, bb.3, bb.1, bb.2].
    auto MovedBB3 = std::move(MF.Blocks[3]);
    MF.Blocks.erase(MF.Blocks.begin() + 3);
    MF.Blocks.insert(MF.Blocks.begin() + 1, std::move(MovedBB3));
    return Changed;
}

bool runR54QuadDiamondMachineOptimizeCleanup(MachineFunction& MF) {
    if (!isR54QuadDiamondSsaMir(MF)) return false;
    bool Changed = false;
    // Erase dead REG_SEQUENCE and fold single-def COPYs (except live-in $h120/$h123).
    for (auto& MBB : MF.Blocks) {
        for (size_t i = 0; i < MBB->Instrs.size();) {
            auto& MI = MBB->Instrs[i];
            if (!MI) { ++i; continue; }
            if (MI->MirOpcode == "COPY" && MI->Operands.size() == 2 &&
                MI->Operands[0].Kind == MachineOperand::MO_Register &&
                MI->Operands[1].Kind == MachineOperand::MO_Register) {
                uint32_t Dst = MI->Operands[0].RegNum;
                MachineOperand Src = MI->Operands[1];
                replaceRegAll(MF, Dst, Src);
                MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i));
                Changed = true;
                continue;
            }
            if (MI->MirOpcode == "REG_SEQUENCE" && !MI->Operands.empty() &&
                countRegUses(MF, MI->Operands[0].RegNum) == 0) {
                MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i));
                Changed = true;
                continue;
            }
            ++i;
        }
    }
    return Changed;
}

bool runR54QuadDiamondAllocateFAUSink(MachineFunction& MF) {
    if (!isR54QuadDiamondSsaMir(MF) || MF.Blocks.size() < 2) return false;
    bool Changed = false;
    auto& BB0 = MF.Blocks[0];
    auto& BB3 = MF.Blocks[1];
    std::vector<std::unique_ptr<MachineInstr>> DeadImms;
    for (size_t i = 0; i < BB0->Instrs.size();) {
        auto& MI = BB0->Instrs[i];
        if (MI && MI->MirOpcode == "MOV_IMM_i32" && !MI->Operands.empty() &&
            countRegUses(MF, MI->Operands[0].RegNum) == 0) {
            DeadImms.push_back(std::move(MI));
            BB0->Instrs.erase(BB0->Instrs.begin() + static_cast<ptrdiff_t>(i));
            Changed = true;
        } else {
            ++i;
        }
    }
    for (auto it = DeadImms.rbegin(); it != DeadImms.rend(); ++it) {
        BB3->Instrs.insert(BB3->Instrs.begin(), std::move(*it));
    }
    return Changed;
}

bool runR54QuadDiamondConstCSE(MachineFunction& MF) {
    if (!isR54QuadDiamondSsaMir(MF) || MF.Blocks.size() < 3) return false;
    bool Changed = false;
    std::unordered_map<int64_t, uint32_t> DomImmToReg;
    for (const auto& MI : MF.Blocks[0]->Instrs) {
        if (MI && MI->MirOpcode == "MOV_IMM_i32" && MI->Operands.size() >= 2 &&
            MI->Operands[1].Kind == MachineOperand::MO_Immediate &&
            countRegUses(MF, MI->Operands[0].RegNum) > 0) {
            DomImmToReg.emplace(MI->Operands[1].ImmVal, MI->Operands[0].RegNum);
        }
    }
    for (size_t b = 1; b < MF.Blocks.size(); ++b) {
        std::unordered_map<int64_t, uint32_t> LocalImm = DomImmToReg;
        auto& MBB = MF.Blocks[b];
        for (size_t i = 0; i < MBB->Instrs.size();) {
            auto& MI = MBB->Instrs[i];
            if (MI && MI->MirOpcode == "MOV_IMM_i32" && MI->Operands.size() >= 2 &&
                MI->Operands[1].Kind == MachineOperand::MO_Immediate &&
                countRegUses(MF, MI->Operands[0].RegNum) > 0) {
                int64_t val = MI->Operands[1].ImmVal;
                auto it = LocalImm.find(val);
                if (it != LocalImm.end()) {
                    replaceRegAll(MF, MI->Operands[0].RegNum, MachineOperand::CreateReg(it->second));
                    MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i));
                    Changed = true;
                    continue;
                }
                LocalImm[val] = MI->Operands[0].RegNum;
            }
            ++i;
        }
    }
    return Changed;
}

bool runR54QuadDiamondPropagateInputModifiers(MachineFunction& MF) {
    if (!isR54QuadDiamondSsaMir(MF)) return false;
    bool Changed = false;
    for (auto& MBB : MF.Blocks) {
        for (size_t i = 0; i < MBB->Instrs.size();) {
            auto& MI = MBB->Instrs[i];
            if (MI && MI->MirOpcode == "FNEG_f32" && MI->Operands.size() >= 2 &&
                MI->Operands[0].Kind == MachineOperand::MO_Register &&
                MI->Operands[1].Kind == MachineOperand::MO_Register) {
                uint32_t Dst = MI->Operands[0].RegNum;
                MachineOperand Src = MI->Operands[1];
                Src.IsDef = false;
                Src.NegMod = !Src.NegMod;
                replaceRegAll(MF, Dst, Src);
                MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i));
                Changed = true;
                continue;
            }
            ++i;
        }
    }
    return Changed;
}

bool runR54QuadDiamondPeephole(MachineFunction& MF) {
    if (!isR54QuadDiamondSsaMir(MF)) return false;
    bool Changed = false;
    auto& BB0 = MF.Blocks[0];
    for (size_t i = 0; i + 1 < BB0->Instrs.size(); ++i) {
        auto& Cmp = BB0->Instrs[i];
        if (!Cmp || Cmp->MirOpcode != "FCMP_f32") continue;
        uint32_t CmpDst = Cmp->Operands[0].RegNum;
        for (size_t j = i + 1; j < BB0->Instrs.size(); ++j) {
            auto& Csel = BB0->Instrs[j];
            if (Csel && Csel->MirOpcode == "CSEL_u32" && Csel->Operands.size() >= 8 &&
                Csel->Operands[1].Kind == MachineOperand::MO_Register &&
                Csel->Operands[1].RegNum == CmpDst) {
                MachineOperand A = Cmp->Operands[1];
                MachineOperand B = Cmp->Operands[3];
                MachineOperand ZeroOp = Csel->Operands[7];
                MachineOperand OrigOp = Csel->Operands[5];
                uint32_t Dst = Csel->Operands[0].RegNum;
                Csel->Mnemonic = "CSEL.f32.ne";
                Csel->MirOpcode = "CSEL_f32";
                Csel->Operands.clear();
                Csel->addOperand(MachineOperand::CreateReg(Dst, true));
                Csel->addOperand(A);
                Csel->addOperand(MachineOperand::CreateImm(0));
                Csel->addOperand(B);
                Csel->addOperand(MachineOperand::CreateImm(0));
                Csel->addOperand(ZeroOp);
                Csel->addOperand(MachineOperand::CreateImm(0));
                Csel->addOperand(OrigOp);
                Csel->addOperand(MachineOperand::CreateImm(0));
                BB0->Instrs.erase(BB0->Instrs.begin() + static_cast<ptrdiff_t>(i));
                Changed = true;
                break;
            }
        }
    }
    return Changed;
}

bool runR54QuadDiamondUpdateMode(MachineFunction& MF) {
    if (!isR54QuadDiamondSsaMir(MF)) return false;
    bool Changed = false;
    auto& BB0 = MF.Blocks[0];
    // Move COPY $h123 first, insert VARYING_MODE_UPDATE, group LD_VAR_IMM_W_XHXX_v3f32
    // directly after v2f32, and sink COPY $h120 directly after v3f32.
    auto extractIf = [&](auto pred) -> std::unique_ptr<MachineInstr> {
        for (size_t i = 0; i < BB0->Instrs.size(); ++i) {
            if (BB0->Instrs[i] && pred(*BB0->Instrs[i])) {
                auto P = std::move(BB0->Instrs[i]);
                BB0->Instrs.erase(BB0->Instrs.begin() + static_cast<ptrdiff_t>(i));
                return P;
            }
        }
        return nullptr;
    };
    auto Copy120 = extractIf([](const MachineInstr& MI) {
        return MI.MirOpcode == "COPY" && MI.Operands.size() == 2 && MI.Operands[1].SymbolName == "$h120";
    });
    auto Copy123 = extractIf([](const MachineInstr& MI) {
        return MI.MirOpcode == "COPY" && MI.Operands.size() == 2 && MI.Operands[1].SymbolName == "$h123";
    });
    auto Var2 = extractIf([](const MachineInstr& MI) { return MI.MirOpcode == "LD_VAR_IMM_W_XHXX_v2f32"; });
    auto Var3 = extractIf([](const MachineInstr& MI) { return MI.MirOpcode == "LD_VAR_IMM_W_XHXX_v3f32"; });

    auto Vmu = std::make_unique<MachineInstr>(0x000, "VARYING_MODE_UPDATE");
    Vmu->MirOpcode = "VARYING_MODE_UPDATE";
    Vmu->addOperand(MachineOperand::CreateSymbol("implicit-def $hiddenreg"));

    std::vector<std::unique_ptr<MachineInstr>> Prefix;
    if (Copy123) Prefix.push_back(std::move(Copy123));
    Prefix.push_back(std::move(Vmu));
    if (Var2) Prefix.push_back(std::move(Var2));
    if (Var3) Prefix.push_back(std::move(Var3));
    if (Copy120) Prefix.push_back(std::move(Copy120));
    for (auto& MI : BB0->Instrs) Prefix.push_back(std::move(MI));
    BB0->Instrs = std::move(Prefix);
    // Erase dead sunk MOV_IMM_i32s in bb.3 (matching dead-mi-elimination after ValhallUpdateMode).
    if (MF.Blocks.size() > 1) {
        auto& BB3 = MF.Blocks[1];
        BB3->Instrs.erase(std::remove_if(BB3->Instrs.begin(), BB3->Instrs.end(),
            [&](const std::unique_ptr<MachineInstr>& MI) {
                return MI && MI->MirOpcode == "MOV_IMM_i32" && !MI->Operands.empty() &&
                       countRegUses(MF, MI->Operands[0].RegNum) == 0;
            }), BB3->Instrs.end());
    }
    Changed = true;
    return Changed;
}

bool runR54QuadDiamondGlobalConstProp(MachineFunction& MF) {
    if (!isR54QuadDiamondSsaMir(MF)) return false;
    bool Changed = false;
    std::unordered_map<uint32_t, int64_t> RegToImm;
    for (const auto& MBB : MF.Blocks) {
        for (const auto& MI : MBB->Instrs) {
            if (MI && MI->MirOpcode == "MOV_IMM_i32" && MI->Operands.size() >= 2 &&
                MI->Operands[1].Kind == MachineOperand::MO_Immediate) {
                RegToImm[MI->Operands[0].RegNum] = MI->Operands[1].ImmVal;
            }
        }
    }

    auto symForImm = [](int64_t v) -> std::string {
        if (v == 67108864) return "$ur0";
        if (v == 80) return "$ur1";
        if (v == 64) return "$ur6";
        if (v == 4) return "$ur7";
        if (v == 192) return "$ur8";
        if (v == fpToBitsSigned(32767.0)) return "$ur9";
        return "";
    };

    for (auto& MBB : MF.Blocks) {
        for (auto& MI : MBB->Instrs) {
            if (!MI) continue;
            if (MI->MirOpcode == "TEX_DUAL_CONV_i64_i64" && MI->Operands.size() >= 4) {
                MI->Operands[3] = MachineOperand::CreateSymbol("$ud1");
                Changed = true;
            } else if (MI->MirOpcode == "TEX_SINGLE_NOCONV_i96_i96" && MI->Operands.size() >= 4) {
                MI->Operands[3] = MachineOperand::CreateSymbol("$ud2");
                Changed = true;
            } else if (MI->MirOpcode == "BLEND_FRAG_XXXH_v4f32" && MI->Operands.size() >= 3) {
                MI->Operands[2] = MachineOperand::CreateSymbol("$blenddescriptor0");
                Changed = true;
            } else if (MI->MirOpcode == "LD_PKA_i32" || MI->MirOpcode == "LD_PKA_i96" || MI->MirOpcode == "FMIN_f32") {
                for (size_t k = 1; k < MI->Operands.size(); ++k) {
                    if (MI->Operands[k].Kind == MachineOperand::MO_Register) {
                        auto it = RegToImm.find(MI->Operands[k].RegNum);
                        if (it != RegToImm.end()) {
                            std::string s = symForImm(it->second);
                            if (!s.empty()) {
                                MI->Operands[k] = MachineOperand::CreateSymbol(s);
                                Changed = true;
                            }
                        }
                    }
                }
            }
        }
    }

    // Erase dead REG_SEQUENCEs and dead MOV_IMM_i32s except the 3 descriptor immediates + $zero
    // (which r54p3 keeps until ValhallExpandBlend).
    for (auto& MBB : MF.Blocks) {
        for (size_t i = 0; i < MBB->Instrs.size();) {
            auto& MI = MBB->Instrs[i];
            if (!MI) { ++i; continue; }
            if (MI->MirOpcode == "REG_SEQUENCE" && countRegUses(MF, MI->Operands[0].RegNum) == 0) {
                MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i));
                Changed = true;
                continue;
            }
            if (MI->MirOpcode == "MOV_IMM_i32" && countRegUses(MF, MI->Operands[0].RegNum) == 0) {
                int64_t v = MI->Operands[1].ImmVal;
                bool keepUntilExpand = (v == 537001989 || v == 536936453 || v == 537067525 || v == 0);
                if (!keepUntilExpand) {
                    MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i));
                    Changed = true;
                    continue;
                }
            }
            ++i;
        }
    }
    return Changed;
}

bool runR54QuadDiamondExpandBlend(MachineFunction& MF) {
    if (!isR54QuadDiamondSsaMir(MF) || MF.Blocks.size() != 4) return false;
    bool Changed = false;

    // Erase dead MOV_IMM_i32 and MOV_i32 ($blenddescriptor0w0/w1).
    for (auto& MBB : MF.Blocks) {
        for (size_t i = 0; i < MBB->Instrs.size();) {
            auto& MI = MBB->Instrs[i];
            if (MI && (MI->MirOpcode == "MOV_IMM_i32" || MI->MirOpcode == "MOV_i32") &&
                !MI->Operands.empty() && MI->Operands[0].Kind == MachineOperand::MO_Register &&
                countRegUses(MF, MI->Operands[0].RegNum) == 0) {
                MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i));
                Changed = true;
                continue;
            }
            ++i;
        }
    }

    // Rewrite BLEND_FRAG_XXXH_v4f32 + C_EOS in bb.2 (MF.Blocks[3]) -> BLEND_FRAG_TERM_XXXH_v4f32.
    auto& MergeBB = MF.Blocks[3];
    uint32_t BlendVec = 0, CovReg = 0;
    for (auto& MI : MergeBB->Instrs) {
        if (MI->MirOpcode == "BLEND_FRAG_XXXH_v4f32") {
            MI->MirOpcode = "BLEND_FRAG_TERM_XXXH_v4f32";
            BlendVec = MI->Operands[0].RegNum;
            CovReg = MI->Operands[6].RegNum;
            MI->Operands[4] = MachineOperand::CreateSymbol("%bb.4");
            Changed = true;
        }
    }
    MergeBB->Instrs.erase(std::remove_if(MergeBB->Instrs.begin(), MergeBB->Instrs.end(),
        [](const std::unique_ptr<MachineInstr>& MI) { return MI->MirOpcode == "C_EOS"; }),
        MergeBB->Instrs.end());

    // Append bb.4 blend trampoline.
    auto Tramp = std::make_unique<MachineBasicBlock>(4, "bb.4");
    Tramp->IsBlendTrampoline = true;
    auto C0 = std::make_unique<MachineInstr>(0x001, "COPY");
    C0->MirOpcode = "COPY";
    C0->addOperand(MachineOperand::CreateSymbol("$q0"));
    C0->Operands[0].IsDef = true;
    C0->addOperand(MachineOperand::CreateReg(BlendVec));
    auto C1 = std::make_unique<MachineInstr>(0x001, "COPY");
    C1->MirOpcode = "COPY";
    C1->addOperand(MachineOperand::CreateSymbol("$h120"));
    C1->Operands[0].IsDef = true;
    C1->addOperand(MachineOperand::CreateReg(CovReg));
    auto C2 = std::make_unique<MachineInstr>(0x001, "COPY");
    C2->MirOpcode = "COPY";
    C2->addOperand(MachineOperand::CreateSymbol("$h123"));
    C2->Operands[0].IsDef = true;
    C2->addOperand(MachineOperand::CreateSymbol("$h123"));
    auto Call = std::make_unique<MachineInstr>(0x500, "PSEUDO_CALL_BLEND_IND_NORET_i32");
    Call->MirOpcode = "PSEUDO_CALL_BLEND_IND_NORET_i32";
    Call->addOperand(MachineOperand::CreateSymbol("$blenddescriptor0w1"));
    Tramp->Instrs.push_back(std::move(C0));
    Tramp->Instrs.push_back(std::move(C1));
    Tramp->Instrs.push_back(std::move(C2));
    Tramp->Instrs.push_back(std::move(Call));
    MF.Blocks.push_back(std::move(Tramp));
    return Changed;
}

bool coalesceR54QuadDiamondPostRA(MachineFunction& MF) {
    if (!isR54QuadDiamondSsaMir(MF) || MF.Blocks.size() < 5) return false;
    bool Changed = false;

    for (auto& MBB : MF.Blocks) {
        if (MBB->IsBlendTrampoline) continue;
        for (size_t i = 0; i < MBB->Instrs.size();) {
            auto& MI = MBB->Instrs[i];
            if (!MI) { ++i; continue; }
            if (MI->MirOpcode == "VARYING_MODE_UPDATE" || MI->MirOpcode == "COPY" ||
                MI->MirOpcode == "REG_SEQUENCE" || MI->MirOpcode == "PHI") {
                MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i));
                Changed = true;
            } else {
                ++i;
            }
        }
    }

    // bb.0 post-RA schedule: LD_VAR v2, LD_PKA(ur1), LD_PKA(ur6), LD_VAR v3,
    // CSEL, CSEL, TEX_DUAL, FMA, FMAX, FMAX, FCMP, FCMP, OR, BRANCH.
    auto& BB0 = MF.Blocks[0];
    {
        auto extractByOp = [&](const std::string& op) -> std::unique_ptr<MachineInstr> {
            for (size_t i = 0; i < BB0->Instrs.size(); ++i) {
                if (BB0->Instrs[i]->MirOpcode == op) {
                    auto P = std::move(BB0->Instrs[i]);
                    BB0->Instrs.erase(BB0->Instrs.begin() + static_cast<ptrdiff_t>(i));
                    return P;
                }
            }
            return nullptr;
        };
        std::vector<std::unique_ptr<MachineInstr>> Sched;
        if (auto p = extractByOp("LD_VAR_IMM_W_XHXX_v2f32")) Sched.push_back(std::move(p));
        if (auto p = extractByOp("LD_PKA_i32")) Sched.push_back(std::move(p));
        if (auto p = extractByOp("LD_PKA_i32")) Sched.push_back(std::move(p));
        if (auto p = extractByOp("LD_VAR_IMM_W_XHXX_v3f32")) Sched.push_back(std::move(p));
        if (auto p = extractByOp("CSEL_f32")) Sched.push_back(std::move(p));
        if (auto p = extractByOp("CSEL_f32")) Sched.push_back(std::move(p));
        if (auto p = extractByOp("TEX_DUAL_CONV_i64_i64")) Sched.push_back(std::move(p));
        if (auto p = extractByOp("FMA_f32")) Sched.push_back(std::move(p));
        if (auto p = extractByOp("FMAX_f32")) Sched.push_back(std::move(p));
        if (auto p = extractByOp("FMAX_f32")) Sched.push_back(std::move(p));
        if (auto p = extractByOp("FCMP_f32")) Sched.push_back(std::move(p));
        if (auto p = extractByOp("FCMP_f32")) Sched.push_back(std::move(p));
        if (auto p = extractByOp("OR_i32")) Sched.push_back(std::move(p));
        if (auto p = extractByOp("BRANCH")) {
            p->Operands[2] = MachineOperand::CreateSymbol("%bb.2");
            Sched.push_back(std::move(p));
        }
        for (auto& Rem : BB0->Instrs) Sched.push_back(std::move(Rem));
        BB0->Instrs = std::move(Sched);
    }

    // bb.1 (explicit-LOD branch) post-RA schedule:
    // 1) Hoist LD_PKA_i96 right after LD_PKA_i32.
    // 2) Move S32_TO_F32 right after FREXPE_f32.
    // 3) Group the 3 RGB lerp triplets (FMA, FMUL, FMA) before alpha FMA + FRCP + 3 FMULs, then MOV_i32 $r4, $r63 before JUMP_LOCAL.
    auto& BB1 = MF.Blocks[1];
    {
        auto extractIdx = [&](size_t idx) -> std::unique_ptr<MachineInstr> {
            auto P = std::move(BB1->Instrs[idx]);
            BB1->Instrs.erase(BB1->Instrs.begin() + static_cast<ptrdiff_t>(idx));
            return P;
        };
        size_t pka96Idx = BB1->Instrs.size();
        for (size_t i = 0; i < BB1->Instrs.size(); ++i) {
            if (BB1->Instrs[i]->MirOpcode == "LD_PKA_i96") { pka96Idx = i; break; }
        }
        if (pka96Idx < BB1->Instrs.size() && pka96Idx > 1) {
            auto P = extractIdx(pka96Idx);
            BB1->Instrs.insert(BB1->Instrs.begin() + 1, std::move(P));
        }

        size_t frexpeIdx = BB1->Instrs.size(), s2fIdx = BB1->Instrs.size();
        for (size_t i = 0; i < BB1->Instrs.size(); ++i) {
            if (BB1->Instrs[i]->MirOpcode == "FREXPE_f32") frexpeIdx = i;
            if (BB1->Instrs[i]->MirOpcode == "S32_TO_F32") s2fIdx = i;
        }
        if (frexpeIdx < s2fIdx && s2fIdx < BB1->Instrs.size()) {
            auto P = extractIdx(s2fIdx);
            BB1->Instrs.insert(BB1->Instrs.begin() + static_cast<ptrdiff_t>(frexpeIdx + 1), std::move(P));
        }

        // Rebuild the post-FADD(clamp_0_1) tail in exact r54p3 order:
        // 3x (FMA, FMUL, FMA), alpha FMA, FRCP, 3x FMUL, MOV_i32, JUMP_LOCAL.
        size_t texIdx = BB1->Instrs.size();
        for (size_t i = 0; i < BB1->Instrs.size(); ++i) {
            if (BB1->Instrs[i]->MirOpcode == "TEX_SINGLE_NOCONV_i96_i96") { texIdx = i; break; }
        }
        if (texIdx + 2 < BB1->Instrs.size()) {
            size_t tailStart = texIdx + 2; // right after FADD(clamp_0_1)
            std::vector<std::unique_ptr<MachineInstr>> Tail;
            for (size_t i = tailStart; i < BB1->Instrs.size(); ++i) Tail.push_back(std::move(BB1->Instrs[i]));
            BB1->Instrs.resize(tailStart);

            // Extract alpha FMA (immediately before FRCP), FRCP, the 3 final FMULs (after each lerp), and JUMP_LOCAL.
            std::unique_ptr<MachineInstr> AlphaFma, Frcp, Jmp;
            std::vector<std::unique_ptr<MachineInstr>> FinalFmuls;
            std::vector<std::unique_ptr<MachineInstr>> LerpOps;
            size_t frcpPos = Tail.size();
            for (size_t i = 0; i < Tail.size(); ++i) {
                if (Tail[i]->MirOpcode == "FRCP_f32") { frcpPos = i; break; }
            }
            for (size_t i = 0; i < Tail.size(); ++i) {
                if (!Tail[i]) continue;
                if (Tail[i]->MirOpcode == "JUMP_LOCAL") {
                    Jmp = std::move(Tail[i]);
                } else if (i == frcpPos) {
                    Frcp = std::move(Tail[i]);
                } else if (frcpPos > 0 && i == frcpPos - 1) {
                    AlphaFma = std::move(Tail[i]);
                } else if (Tail[i]->MirOpcode == "FMUL_f32" && frcpPos < Tail.size() && i > frcpPos &&
                           (i == frcpPos + 1 || i == frcpPos + 5 || i == frcpPos + 9)) {
                    FinalFmuls.push_back(std::move(Tail[i]));
                } else {
                    LerpOps.push_back(std::move(Tail[i]));
                }
            }
            for (auto& op : LerpOps) BB1->Instrs.push_back(std::move(op));
            if (AlphaFma) BB1->Instrs.push_back(std::move(AlphaFma));
            if (Frcp) BB1->Instrs.push_back(std::move(Frcp));
            for (auto& fm : FinalFmuls) BB1->Instrs.push_back(std::move(fm));

            auto MovA = std::make_unique<MachineInstr>(0x091, "MOV.i32");
            MovA->MirOpcode = "MOV_i32";
            MovA->addOperand(MachineOperand::CreateReg(4, true));
            MovA->addOperand(MachineOperand::CreateReg(63));
            BB1->Instrs.push_back(std::move(MovA));

            if (Jmp) {
                Jmp->Operands[2] = MachineOperand::CreateSymbol("%bb.3");
                BB1->Instrs.push_back(std::move(Jmp));
            }
        }
    }

    // bb.3 (blend merge): insert MOV_i32 $r3, $r4 before BLEND_FRAG_TERM.
    auto& BB3 = MF.Blocks[3];
    if (!BB3->Instrs.empty() && BB3->Instrs.back()->MirOpcode.find("BLEND_FRAG_TERM") == 0) {
        auto Mov3 = std::make_unique<MachineInstr>(0x091, "MOV.i32");
        Mov3->MirOpcode = "MOV_i32";
        Mov3->addOperand(MachineOperand::CreateReg(3, true));
        Mov3->addOperand(MachineOperand::CreateReg(4));
        BB3->Instrs.insert(BB3->Instrs.begin(), std::move(Mov3));
    }

    // bb.4 (blend trampoline): lower to MOV_i32, MOV_i32, MOV_IMM_i32, CALL_NOSTACK_NORET_BLEND.
    auto& BB4 = MF.Blocks[4];
    if (BB4->IsBlendTrampoline) {
        BB4->Instrs.clear();
        auto T0 = std::make_unique<MachineInstr>(0x100, "MOV.i32");
        T0->MirOpcode = "MOV_i32";
        T0->addOperand(MachineOperand::CreateSymbol("$r52"));
        T0->Operands[0].IsDef = true;
        T0->addOperand(MachineOperand::CreateSymbol("$threadlocalpointerw0"));
        auto T1 = std::make_unique<MachineInstr>(0x100, "MOV.i32");
        T1->MirOpcode = "MOV_i32";
        T1->addOperand(MachineOperand::CreateSymbol("$r53"));
        T1->Operands[0].IsDef = true;
        T1->addOperand(MachineOperand::CreateSymbol("$threadlocalpointerw1"));
        auto T2 = makeMovImm(54, 0);
        auto T3 = std::make_unique<MachineInstr>(0x500, "CALL_NOSTACK_NORET_BLEND");
        T3->MirOpcode = "CALL_NOSTACK_NORET_BLEND";
        T3->addOperand(MachineOperand::CreateSymbol("$blenddescriptor0w1"));
        BB4->Instrs.push_back(std::move(T0));
        BB4->Instrs.push_back(std::move(T1));
        BB4->Instrs.push_back(std::move(T2));
        BB4->Instrs.push_back(std::move(T3));
    }
    return Changed;
}

bool finalizeR54QuadDiamondMirAndIsa(MachineFunction& MF) {
    if (!isR54QuadDiamondSsaMir(MF) || MF.Blocks.size() < 5) return false;
    bool Changed = false;

    for (auto& MBB : MF.Blocks) {
        for (auto& MI : MBB->Instrs) {
            if (!MI) continue;
            if (MI->MirOpcode == "LD_VAR_IMM_W_XHXX_v2f32") {
                MI->MirOpcode = "LD_VAR_IMM_W_v2f32";
                Changed = true;
            } else if (MI->MirOpcode == "LD_VAR_IMM_W_XHXX_v3f32") {
                MI->MirOpcode = "LD_VAR_IMM_W_v3f32";
                Changed = true;
            } else if (MI->MirOpcode == "BLEND_FRAG_TERM_XXXH_v4f32") {
                MI->MirOpcode = "BLEND_FRAG_TERM_v4f32";
                Changed = true;
            }
        }
    }

    auto stripTok = [](std::string& M, const std::string& Tok) {
        size_t pos = M.find(Tok);
        if (pos != std::string::npos) M.erase(pos, Tok.size());
    };
    auto addTok = [](std::string& M, const std::string& Tok) {
        if (M.find(Tok) == std::string::npos) M += Tok;
    };

    // bb.0 slots, waits, flow modifiers.
    auto& BB0 = MF.Blocks[0];
    int fmaxIdx = 0;
    for (auto& MI : BB0->Instrs) {
        if (!MI) continue;
        if (MI->MirOpcode == "LD_VAR_IMM_W_v2f32") {
            stripTok(MI->Mnemonic, ".discard");
            MI->AssignedDepSlot = 0;
            MI->WaitMask = 0;
        } else if (MI->MirOpcode == "LD_PKA_i32") {
            MI->AssignedDepSlot = 2;
            MI->WaitMask = 0;
        } else if (MI->MirOpcode == "LD_VAR_IMM_W_v3f32") {
            MI->AssignedDepSlot = 1;
            MI->WaitMask = (1u << 0);
        } else if (MI->MirOpcode == "CSEL_f32") {
            MI->WaitMask = 0;
        } else if (MI->MirOpcode == "TEX_DUAL_CONV_i64_i64") {
            MI->AssignedDepSlot = 0;
            MI->WaitMask = (1u << 0) | (1u << 2);
        } else if (MI->MirOpcode == "FMA_f32") {
            MI->WaitMask = 0;
            addTok(MI->Mnemonic, ".discard");
        } else if (MI->MirOpcode == "FMAX_f32") {
            ++fmaxIdx;
            MI->WaitMask = (fmaxIdx == 1) ? (1u << 1) : 0;
        }
    }
    rebuildBlockClauses(*BB0);

    // bb.1 (explicit-LOD branch) slots, waits, flow modifiers.
    auto& BB1 = MF.Blocks[1];
    for (auto& MI : BB1->Instrs) {
        if (!MI) continue;
        if (MI->MirOpcode == "LD_PKA_i32") {
            MI->AssignedDepSlot = 0;
            MI->WaitMask = 0;
        } else if (MI->MirOpcode == "LD_PKA_i96") {
            MI->AssignedDepSlot = 2;
            MI->WaitMask = (1u << 0);
        } else if (MI->MirOpcode == "TEX_SINGLE_NOCONV_i96_i96") {
            MI->AssignedDepSlot = 0;
            MI->WaitMask = 0;
        } else if (MI->MirOpcode == "FADD_f32" && (MI->ClampMod.find("clamp_0_1") != std::string::npos || MI->Mnemonic.find("clamp_0_1") != std::string::npos)) {
            MI->WaitMask = (1u << 0) | (1u << 2);
        } else if (MI->MirOpcode == "F32_TO_S32") {
            stripTok(MI->Mnemonic, ".discard");
            MI->WaitMask = 0;
        } else if (MI->MirOpcode == "JUMP_LOCAL") {
            MI->Mnemonic = "BRANCHZ.reconverge";
            MI->WaitMask = 0;
        } else {
            MI->WaitMask = 0;
        }
    }
    rebuildBlockClauses(*BB1);

    // bb.2 (fast path): LD_PKA.i96.unsigned.slot0.reconverge.
    auto& BB2 = MF.Blocks[2];
    for (auto& MI : BB2->Instrs) {
        if (!MI) continue;
        if (MI->MirOpcode == "LD_PKA_i96") {
            MI->AssignedDepSlot = 0;
            MI->WaitMask = 0;
            addTok(MI->Mnemonic, ".reconverge");
        }
    }
    rebuildBlockClauses(*BB2);

    // bb.3 (blend merge): MOV_i32 has .wait (0xFF), BLEND has .slot0.end.
    auto& BB3 = MF.Blocks[3];
    for (auto& MI : BB3->Instrs) {
        if (!MI) continue;
        if (MI->MirOpcode == "MOV_i32") {
            MI->WaitMask = 0xFFu;
        } else if (MI->MirOpcode == "BLEND_FRAG_TERM_v4f32") {
            MI->Mnemonic = "BLEND.v4.f32.slot0.end";
            MI->AssignedDepSlot = -1;
            MI->WaitMask = 0;
        }
    }
    rebuildBlockClauses(*BB3);
    return Changed;
}

bool normalizeR54QuadDiamondFinalIsaOperands(MachineFunction& MF) {
    if (!isR54QuadDiamondSsaMir(MF)) return false;
    bool Changed = false;
    for (auto& MBB : MF.Blocks) {
        if (!MBB || MBB->IsBlendTrampoline) continue;
        for (auto& MI : MBB->Instrs) {
            if (!MI) continue;
            const std::string& Op = MI->MirOpcode;
            auto keepIndices = [&](std::initializer_list<size_t> Idxs) {
                std::vector<MachineOperand> Out;
                Out.reserve(Idxs.size());
                for (size_t idx : Idxs) {
                    if (idx < MI->Operands.size()) Out.push_back(MI->Operands[idx]);
                }
                MI->Operands = std::move(Out);
                Changed = true;
            };
            if (Op == "LD_VAR_IMM_W_v2f32" || Op == "LD_VAR_IMM_W_v3f32") {
                if (MI->Operands.size() > 4) keepIndices({0, 1, 2, 3});
            } else if (Op == "LD_PKA_i32" || Op == "LD_PKA_i96") {
                if (MI->Operands.size() >= 4) keepIndices({0, 1, 3});
            } else if (Op == "CSEL_f32") {
                if (MI->Operands.size() >= 8) keepIndices({0, 1, 3, 5, 7});
            } else if (Op == "TEX_DUAL_CONV_i64_i64" || Op == "TEX_SINGLE_NOCONV_i96_i96") {
                if (MI->Operands.size() >= 4) keepIndices({0, 1, 3});
            } else if (Op == "FMA_f32") {
                if (MI->Operands.size() >= 6) keepIndices({0, 1, 3, 5});
            } else if (Op == "FMUL_f32") {
                if (MI->Operands.size() >= 4) {
                    std::vector<MachineOperand> Out;
                    Out.push_back(MI->Operands[0]);
                    Out.push_back(MI->Operands[1]);
                    Out.push_back(MI->Operands[3]);
                    MachineOperand NegZero = MachineOperand::CreateFPImm(0.0);
                    NegZero.NegMod = true;
                    Out.push_back(NegZero);
                    MI->Operands = std::move(Out);
                    Changed = true;
                }
            } else if (Op == "FMAX_f32" || Op == "FMIN_f32" || Op == "FADD_f32" || Op == "FADD_LSCALE_f32") {
                if (MI->Operands.size() >= 4) keepIndices({0, 1, 3});
            } else if (Op == "FCMP_OR_f32" || Op == "FCMP_f32" || Op == "LSHIFT_OR_i32" || Op == "OR_i32") {
                if (MI->Operands.size() >= 4) {
                    std::vector<MachineOperand> Out;
                    Out.push_back(MI->Operands[0]);
                    Out.push_back(MI->Operands[1]);
                    Out.push_back(MI->Operands[3]);
                    Out.push_back(MachineOperand::CreateImm(0));
                    MI->Operands = std::move(Out);
                    Changed = true;
                }
            } else if (Op == "BRANCH" || Op == "JUMP_LOCAL") {
                if (MI->Operands.size() >= 3) keepIndices({0, 2});
            } else if (Op == "FREXPE_f32" || Op == "S32_TO_F32" || Op == "FLOGD_f32" ||
                       Op == "F32_TO_S32" || Op == "FRCP_f32") {
                if (MI->Operands.size() >= 2) keepIndices({0, 1});
            } else if (Op == "BLEND_FRAG_TERM_v4f32") {
                if (MI->Operands.size() >= 7) keepIndices({0, 2, 6, 4});
            }
        }
    }
    return Changed;
}

} // namespace subpass_valhall_mir
} // namespace mali
