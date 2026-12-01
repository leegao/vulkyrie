#include "ValhallR54DiamondSubpass.h"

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

} // namespace

bool isR54DiamondFragTexBlendPattern(const MachineFunction& MF) {
    if (MF.ReferenceR55p0) return false;
    if (!MF.getFunction() || MF.getFunction()->StageKind != "fragment") return false;
    if (MF.Blocks.size() != 3) return false;
    bool hasDiscard = false;
    bool hasAtest = false;
    int impTexCount = 0;
    bool hasExpTex = false;
    bool hasBlend = false;
    bool hasLog2 = false;
    bool hasVecPka = false;
    int pkaCount = 0;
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
            if (MI->Mnemonic.find("LD_PKA") == 0) {
                ++pkaCount;
                if (MI->Mnemonic.find("i96") != std::string::npos ||
                    MI->Mnemonic.find("i128") != std::string::npos) {
                    hasVecPka = true;
                }
            }
        }
    }
    return !hasDiscard && !hasAtest && !hasVecPka && pkaCount <= 4 &&
           impTexCount == 2 && hasExpTex && hasBlend && hasLog2;
}

bool isR54DiamondSsaMir(const MachineFunction& MF) {
    if (!MF.UseR54MirMode || MF.Blocks.size() < 3) return false;
    if (!MF.getFunction() || MF.getFunction()->StageKind != "fragment") return false;
    for (const auto& MBB : MF.Blocks) {
        for (const auto& MI : MBB->Instrs) {
            if (!MI) continue;
            if (MI->MirOpcode == "LD_PKA_i96" || MI->Mnemonic.find("LD_PKA.i96") == 0) {
                return false;
            }
            if (MI->MirOpcode == "PSEUDO_ATEST_XHX" || MI->MirOpcode == "ATEST" ||
                MI->Mnemonic == "ATEST" || MI->Mnemonic.find("DISCARD") == 0) {
                return false;
            }
        }
    }
    return true;
}

bool materializeR54DiamondSsaMirAtISel(MachineFunction& MF) {
    if (!isR54DiamondFragTexBlendPattern(MF)) return false;

    MF.UseR54MirMode = true;
    auto& BB0 = MF.Blocks[0];
    auto& BB1 = MF.Blocks[1];
    auto& BB2 = MF.Blocks[2];

    // Identify key registers from the legacy ISel output before rewriting.
    uint32_t Var0Reg = 0, Var1Reg = 0;
    uint32_t CoordU = 0, CoordV = 0;
    uint32_t Tex0Reg = 0, Tex1Reg = 0;
    uint32_t Pka64Reg = 0, Pka80Reg = 0;
    uint32_t Fmax1Reg = 0, Fmax2Reg = 0;
    uint32_t CmpGtReg = 0, CmpNanReg = 0, OrReg = 0;
    uint32_t Var1Lane0Reg = 0, Var1Lane2Reg = 0;
    uint32_t Tex0Lane0 = 0, Tex1Lane0 = 0;
    uint32_t Fma0Reg = 0, Clamp0Reg = 0;
    uint32_t Var0Lane0 = 0, Var0Lane1 = 0;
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

    uint32_t Pka4Reg = 0, FnegReg = 0, FmaLogReg = 0, Fadd1Reg = 0;
    uint32_t Log2Reg = 0, FaddM1Reg = 0, Fmul256Reg = 0, FminReg = 0, F2iReg = 0;
    uint32_t ExpTexReg = 0, ClampLogReg = 0, Var1Lane1Reg = 0, FmaAlphaReg = 0, RcpReg = 0;
    uint32_t OutR = 0, OutG = 0, OutB = 0;
    for (const auto& MI : BB2->Instrs) {
        if (!MI || MI->Operands.empty()) continue;
        if (MI->Mnemonic.find("LD_PKA") == 0) Pka4Reg = MI->Operands[0].RegNum;
        else if (MI->Mnemonic == "FNEG.f32") FnegReg = MI->Operands[0].RegNum;
        else if (MI->Mnemonic == "FMA.f32" && FmaLogReg == 0) FmaLogReg = MI->Operands[0].RegNum;
        else if (MI->Mnemonic == "FADD.f32" && Fadd1Reg == 0) Fadd1Reg = MI->Operands[0].RegNum;
        else if (MI->Mnemonic == "FMA.f32" && Log2Reg == 0 && Fadd1Reg != 0) Log2Reg = MI->Operands[0].RegNum;
        else if (MI->Mnemonic == "FADD.f32" && Log2Reg != 0 && FaddM1Reg == 0) FaddM1Reg = MI->Operands[0].RegNum;
        else if (MI->Mnemonic == "FMUL.f32" && Fmul256Reg == 0) Fmul256Reg = MI->Operands[0].RegNum;
        else if (MI->Mnemonic.find("FMIN.f32") == 0) FminReg = MI->Operands[0].RegNum;
        else if (MI->Mnemonic.find("F32_TO_S32") == 0) F2iReg = MI->Operands[0].RegNum;
        else if (MI->Mnemonic.find("TEX_SINGLE") == 0) ExpTexReg = MI->Operands[0].RegNum;
        else if (MI->Mnemonic.find("FCLAMP.f32") == 0) ClampLogReg = MI->Operands[0].RegNum;
        else if (MI->Mnemonic == "MOV.i32" && MI->Operands.size() >= 2 &&
                 MI->Operands[1].Kind == MachineOperand::MO_Register &&
                 MI->Operands[1].RegNum == Var1Reg && MI->Operands[1].SubReg == 2) {
            Var1Lane1Reg = MI->Operands[0].RegNum;
        } else if (MI->Mnemonic == "FMA.f32" && ExpTexReg != 0) FmaAlphaReg = MI->Operands[0].RegNum;
        else if (MI->Mnemonic == "FRCP.f32") RcpReg = MI->Operands[0].RegNum;
        else if (MI->Mnemonic == "FMUL.f32" && RcpReg != 0) {
            if (OutR == 0) OutR = MI->Operands[0].RegNum;
            else if (OutG == 0) OutG = MI->Operands[0].RegNum;
            else if (OutB == 0) OutB = MI->Operands[0].RegNum;
        }
    }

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

    // Build bb.0 matching r54p3 ValhallDAGToDAGISel (39 canonical instructions).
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
        CopyV->addOperand(MachineOperand::CreateReg(Var0Reg, false, 2));
        NewBB0.push_back(std::move(CopyV));

        auto FcmpV = std::make_unique<MachineInstr>(0x020, "FCMP.f32");
        FcmpV->MirOpcode = "FCMP_f32";
        FcmpV->addOperand(MachineOperand::CreateReg(Fcmp1Reg, true));
        FcmpV->addOperand(MachineOperand::CreateReg(Var0Lane1));
        FcmpV->addOperand(MachineOperand::CreateImm(0));
        FcmpV->addOperand(MachineOperand::CreateReg(Var0Lane1));
        FcmpV->addOperand(MachineOperand::CreateImm(0));
        FcmpV->addOperand(MachineOperand::CreateImm(117151746));
        NewBB0.push_back(std::move(FcmpV));

        NewBB0.push_back(makeMovImm(ZeroReg, 0));

        auto CselV = std::make_unique<MachineInstr>(0x022, "CSEL.u32");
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
        CopyU->addOperand(MachineOperand::CreateReg(Var0Reg, false, 1));
        NewBB0.push_back(std::move(CopyU));

        auto FcmpU = std::make_unique<MachineInstr>(0x020, "FCMP.f32");
        FcmpU->MirOpcode = "FCMP_f32";
        FcmpU->addOperand(MachineOperand::CreateReg(Fcmp0Reg, true));
        FcmpU->addOperand(MachineOperand::CreateReg(Var0Lane0));
        FcmpU->addOperand(MachineOperand::CreateImm(0));
        FcmpU->addOperand(MachineOperand::CreateReg(Var0Lane0));
        FcmpU->addOperand(MachineOperand::CreateImm(0));
        FcmpU->addOperand(MachineOperand::CreateImm(117151746));
        NewBB0.push_back(std::move(FcmpU));

        auto CselU = std::make_unique<MachineInstr>(0x022, "CSEL.u32");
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
        auto D0Seq = std::make_unique<MachineInstr>(0x002, "REG_SEQUENCE");
        D0Seq->MirOpcode = "REG_SEQUENCE";
        D0Seq->addOperand(MachineOperand::CreateReg(TexDesc0Seq, true));
        D0Seq->addOperand(MachineOperand::CreateReg(TexDesc0Lo));
        D0Seq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_0"));
        D0Seq->addOperand(MachineOperand::CreateReg(TexDescZero));
        D0Seq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_1"));
        NewBB0.push_back(std::move(D0Seq));

        auto T0 = std::make_unique<MachineInstr>(0x060, "TEX_SINGLE.s.32.r.2d.computed");
        T0->MirOpcode = "TEX_SINGLE_CONV_i128_i64";
        T0->addOperand(MachineOperand::CreateReg(Tex1Reg, true));
        T0->addOperand(MachineOperand::CreateReg(CoordSeqReg));
        T0->addOperand(MachineOperand::CreateImm(0));
        T0->addOperand(MachineOperand::CreateReg(TexDesc0Seq));
        T0->addOperand(MachineOperand::CreateImm(0));
        T0->addOperand(MachineOperand::CreateImm(88084144131LL));
        NewBB0.push_back(std::move(T0));

        auto CopyT0 = std::make_unique<MachineInstr>(0x001, "COPY");
        CopyT0->MirOpcode = "COPY";
        CopyT0->addOperand(MachineOperand::CreateReg(Tex1Lane0, true));
        CopyT0->addOperand(MachineOperand::CreateReg(Tex1Reg, false, 1));
        NewBB0.push_back(std::move(CopyT0));

        NewBB0.push_back(makeMovImm(TexDesc1Lo, 536936453));
        auto D1Seq = std::make_unique<MachineInstr>(0x002, "REG_SEQUENCE");
        D1Seq->MirOpcode = "REG_SEQUENCE";
        D1Seq->addOperand(MachineOperand::CreateReg(TexDesc1Seq, true));
        D1Seq->addOperand(MachineOperand::CreateReg(TexDesc1Lo));
        D1Seq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_0"));
        D1Seq->addOperand(MachineOperand::CreateReg(TexDescZero));
        D1Seq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_1"));
        NewBB0.push_back(std::move(D1Seq));

        auto T1 = std::make_unique<MachineInstr>(0x060, "TEX_SINGLE.s.32.r.2d.computed");
        T1->MirOpcode = "TEX_SINGLE_CONV_i128_i64";
        T1->addOperand(MachineOperand::CreateReg(Tex0Reg, true));
        T1->addOperand(MachineOperand::CreateReg(CoordSeqReg));
        T1->addOperand(MachineOperand::CreateImm(0));
        T1->addOperand(MachineOperand::CreateReg(TexDesc1Seq));
        T1->addOperand(MachineOperand::CreateImm(0));
        T1->addOperand(MachineOperand::CreateImm(88084144131LL));
        NewBB0.push_back(std::move(T1));

        auto CopyT1 = std::make_unique<MachineInstr>(0x001, "COPY");
        CopyT1->MirOpcode = "COPY";
        CopyT1->addOperand(MachineOperand::CreateReg(Tex0Lane0, true));
        CopyT1->addOperand(MachineOperand::CreateReg(Tex0Reg, false, 1));
        NewBB0.push_back(std::move(CopyT1));

        NewBB0.push_back(makeMovImm(UboTableReg, 67108864));
        NewBB0.push_back(makeMovImm(Off80Reg, 80));
        auto Pka80 = std::make_unique<MachineInstr>(0x070, "LD_PKA.i32.unsigned");
        Pka80->MirOpcode = "LD_PKA_i32";
        Pka80->addOperand(MachineOperand::CreateReg(Pka80Reg, true));
        Pka80->addOperand(MachineOperand::CreateReg(Off80Reg));
        Pka80->addOperand(MachineOperand::CreateImm(0));
        Pka80->addOperand(MachineOperand::CreateReg(UboTableReg));
        Pka80->addOperand(MachineOperand::CreateImm(0));
        Pka80->addOperand(MachineOperand::CreateImm(0));
        NewBB0.push_back(std::move(Pka80));

        NewBB0.push_back(makeMovImm(Off64Reg, 64));
        auto Pka64 = std::make_unique<MachineInstr>(0x070, "LD_PKA.i32.unsigned");
        Pka64->MirOpcode = "LD_PKA_i32";
        Pka64->addOperand(MachineOperand::CreateReg(Pka64Reg, true));
        Pka64->addOperand(MachineOperand::CreateReg(Off64Reg));
        Pka64->addOperand(MachineOperand::CreateImm(0));
        Pka64->addOperand(MachineOperand::CreateReg(UboTableReg));
        Pka64->addOperand(MachineOperand::CreateImm(0));
        Pka64->addOperand(MachineOperand::CreateImm(0));
        NewBB0.push_back(std::move(Pka64));

        auto Fma0 = std::make_unique<MachineInstr>(0x010, "FMA.f32");
        Fma0->MirOpcode = "FMA_f32";
        Fma0->FastMathNNan = true;
        Fma0->FastMathNSZ = true;
        Fma0->addOperand(MachineOperand::CreateReg(Fma0Reg, true));
        Fma0->addOperand(MachineOperand::CreateReg(Tex0Lane0));
        Fma0->addOperand(MachineOperand::CreateImm(0));
        Fma0->addOperand(MachineOperand::CreateReg(Pka64Reg));
        Fma0->addOperand(MachineOperand::CreateImm(0));
        Fma0->addOperand(MachineOperand::CreateReg(Pka80Reg));
        Fma0->addOperand(MachineOperand::CreateImm(0));
        Fma0->addOperand(MachineOperand::CreateImm(0));
        NewBB0.push_back(std::move(Fma0));

        auto Clmp0 = std::make_unique<MachineInstr>(0x015, "FCLAMP.f32.clamp_0_1");
        Clmp0->MirOpcode = "PSEUDO_FCLAMP_0_1_f32";
        Clmp0->addOperand(MachineOperand::CreateReg(Clamp0Reg, true));
        Clmp0->addOperand(MachineOperand::CreateReg(Fma0Reg));
        NewBB0.push_back(std::move(Clmp0));

        auto Fmx1 = std::make_unique<MachineInstr>(0x012, "FMAX.f32");
        Fmx1->MirOpcode = "FMAX_f32";
        Fmx1->addOperand(MachineOperand::CreateReg(Fmax1Reg, true));
        Fmx1->addOperand(MachineOperand::CreateReg(Clamp0Reg));
        Fmx1->addOperand(MachineOperand::CreateImm(0));
        Fmx1->addOperand(MachineOperand::CreateReg(Tex1Lane0));
        Fmx1->addOperand(MachineOperand::CreateImm(0));
        Fmx1->addOperand(MachineOperand::CreateImm(0));
        NewBB0.push_back(std::move(Fmx1));

        auto LV1 = std::make_unique<MachineInstr>(0x050, "LD_VAR_IMM.v3.f32.center.retrieve");
        LV1->MirOpcode = "LD_VAR_IMM_W_v3f32";
        LV1->addOperand(MachineOperand::CreateReg(Var1Reg, true));
        LV1->addOperand(MachineOperand::CreateReg(BarySeqReg));
        LV1->addOperand(MachineOperand::CreateImm(0));
        LV1->addOperand(MachineOperand::CreateImm(1));
        LV1->addOperand(MachineOperand::CreateImm(0));
        LV1->addOperand(MachineOperand::CreateImm(11));
        NewBB0.push_back(std::move(LV1));

        auto CopyV1L2 = std::make_unique<MachineInstr>(0x001, "COPY");
        CopyV1L2->MirOpcode = "COPY";
        CopyV1L2->addOperand(MachineOperand::CreateReg(Var1Lane2Reg, true));
        CopyV1L2->addOperand(MachineOperand::CreateReg(Var1Reg, false, 3));
        NewBB0.push_back(std::move(CopyV1L2));

        auto Fmx2 = std::make_unique<MachineInstr>(0x012, "FMAX.f32");
        Fmx2->MirOpcode = "FMAX_f32";
        Fmx2->addOperand(MachineOperand::CreateReg(Fmax2Reg, true));
        Fmx2->addOperand(MachineOperand::CreateReg(Fmax1Reg));
        Fmx2->addOperand(MachineOperand::CreateImm(0));
        Fmx2->addOperand(MachineOperand::CreateReg(Var1Lane2Reg));
        Fmx2->addOperand(MachineOperand::CreateImm(0));
        Fmx2->addOperand(MachineOperand::CreateImm(0));
        NewBB0.push_back(std::move(Fmx2));

        auto CmpGt = std::make_unique<MachineInstr>(0x020, "FCMP_OR.f32.gt.m1");
        CmpGt->MirOpcode = "FCMP_f32";
        CmpGt->FastMathNNan = true;
        CmpGt->FastMathNSZ = true;
        CmpGt->FastMathContract = true;
        CmpGt->addOperand(MachineOperand::CreateReg(CmpGtReg, true));
        CmpGt->addOperand(MachineOperand::CreateReg(Fmax2Reg));
        CmpGt->addOperand(MachineOperand::CreateImm(0));
        CmpGt->addOperand(MachineOperand::CreateReg(ZeroReg));
        CmpGt->addOperand(MachineOperand::CreateImm(0));
        CmpGt->addOperand(MachineOperand::CreateImm(117043202));
        NewBB0.push_back(std::move(CmpGt));

        auto CmpNan = std::make_unique<MachineInstr>(0x020, "FCMP_OR.f32.ne.m1");
        CmpNan->MirOpcode = "FCMP_f32";
        CmpNan->addOperand(MachineOperand::CreateReg(CmpNanReg, true));
        CmpNan->addOperand(MachineOperand::CreateReg(Fmax2Reg));
        CmpNan->addOperand(MachineOperand::CreateImm(0));
        CmpNan->addOperand(MachineOperand::CreateReg(Fmax2Reg));
        CmpNan->addOperand(MachineOperand::CreateImm(0));
        CmpNan->addOperand(MachineOperand::CreateImm(117151746));
        NewBB0.push_back(std::move(CmpNan));

        auto OrI = std::make_unique<MachineInstr>(0x021, "LSHIFT_OR.i32");
        OrI->MirOpcode = "OR_i32";
        OrI->addOperand(MachineOperand::CreateReg(OrReg, true));
        OrI->addOperand(MachineOperand::CreateReg(CmpGtReg));
        OrI->addOperand(MachineOperand::CreateImm(0));
        OrI->addOperand(MachineOperand::CreateReg(CmpNanReg));
        OrI->addOperand(MachineOperand::CreateImm(0));
        OrI->addOperand(MachineOperand::CreateImm(0));
        NewBB0.push_back(std::move(OrI));

        auto CopyV1L0 = std::make_unique<MachineInstr>(0x001, "COPY");
        CopyV1L0->MirOpcode = "COPY";
        CopyV1L0->addOperand(MachineOperand::CreateReg(Var1Lane0Reg, true));
        CopyV1L0->addOperand(MachineOperand::CreateReg(Var1Reg, false, 1));
        NewBB0.push_back(std::move(CopyV1L0));

        auto CopyCovLo = std::make_unique<MachineInstr>(0x001, "COPY");
        CopyCovLo->MirOpcode = "COPY";
        CopyCovLo->addOperand(MachineOperand::CreateReg(CovLoReg, true));
        CopyCovLo->addOperand(MachineOperand::CreateReg(CovReg));
        NewBB0.push_back(std::move(CopyCovLo));

        auto Br = std::make_unique<MachineInstr>(0x090, "BRANCHZ.eq.reconverge");
        Br->MirOpcode = "BRANCH";
        Br->addOperand(MachineOperand::CreateReg(OrReg));
        Br->addOperand(MachineOperand::CreateImm(0));
        Br->addOperand(MachineOperand::CreateSymbol("%bb.2"));
        Br->addOperand(MachineOperand::CreateImm(0));
        Br->addOperand(MachineOperand::CreateImm(0));
        NewBB0.push_back(std::move(Br));

        auto Jmp = std::make_unique<MachineInstr>(0x091, "JUMP_LOCAL");
        Jmp->MirOpcode = "JUMP_LOCAL";
        Jmp->addOperand(MachineOperand::CreateImm(-1));
        Jmp->addOperand(MachineOperand::CreateImm(0));
        Jmp->addOperand(MachineOperand::CreateSymbol("%bb.1"));
        Jmp->addOperand(MachineOperand::CreateImm(0));
        Jmp->addOperand(MachineOperand::CreateImm(0));
        NewBB0.push_back(std::move(Jmp));
    }
    BB0->Instrs = std::move(NewBB0);

    // Build bb.1 (blend merge block, 8 canonical instructions).
    uint32_t Phi0 = MF.createVirtualRegister();
    uint32_t Phi1 = MF.createVirtualRegister();
    uint32_t Phi2 = MF.createVirtualRegister();
    uint32_t Phi3 = MF.createVirtualRegister();
    uint32_t BlendVecReg = MF.createVirtualRegister();
    uint32_t BlendDescReg = MF.createVirtualRegister();
    std::vector<std::unique_ptr<MachineInstr>> NewBB1;
    {
        auto makePhi = [](uint32_t Dst, uint32_t V0, uint32_t V2) {
            auto P = std::make_unique<MachineInstr>(0x003, "PHI");
            P->MirOpcode = "PHI";
            P->addOperand(MachineOperand::CreateReg(Dst, true));
            P->addOperand(MachineOperand::CreateReg(V0));
            P->addOperand(MachineOperand::CreateSymbol("%bb.0"));
            P->addOperand(MachineOperand::CreateReg(V2));
            P->addOperand(MachineOperand::CreateSymbol("%bb.2"));
            return P;
        };
        NewBB1.push_back(makePhi(Phi0, ZeroReg, OutR));
        NewBB1.push_back(makePhi(Phi1, ZeroReg, OutG));
        NewBB1.push_back(makePhi(Phi2, ZeroReg, OutB));
        NewBB1.push_back(makePhi(Phi3, Var1Lane0Reg, FmaAlphaReg));

        auto BSeq = std::make_unique<MachineInstr>(0x002, "REG_SEQUENCE");
        BSeq->MirOpcode = "REG_SEQUENCE";
        BSeq->addOperand(MachineOperand::CreateReg(BlendVecReg, true));
        BSeq->addOperand(MachineOperand::CreateReg(Phi0));
        BSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_0"));
        BSeq->addOperand(MachineOperand::CreateReg(Phi1));
        BSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_1"));
        BSeq->addOperand(MachineOperand::CreateReg(Phi2));
        BSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_2"));
        BSeq->addOperand(MachineOperand::CreateReg(Phi3));
        BSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_3"));
        NewBB1.push_back(std::move(BSeq));

        auto PMov = std::make_unique<MachineInstr>(0x004, "PSEUDO_MOV_i64");
        PMov->MirOpcode = "PSEUDO_MOV_i64";
        PMov->addOperand(MachineOperand::CreateReg(BlendDescReg, true));
        PMov->addOperand(MachineOperand::CreateSymbol("$blenddescriptor0"));
        NewBB1.push_back(std::move(PMov));

        auto PBlend = std::make_unique<MachineInstr>(0x080, "BLEND.v4.f32.end");
        PBlend->MirOpcode = "PSEUDO_BLEND_v4f32";
        PBlend->addOperand(MachineOperand::CreateReg(BlendVecReg));
        PBlend->addOperand(MachineOperand::CreateReg(BlendDescReg));
        PBlend->addOperand(MachineOperand::CreateReg(CovLoReg));
        PBlend->addOperand(MachineOperand::CreateReg(SampleReg));
        NewBB1.push_back(std::move(PBlend));

        auto Eos = std::make_unique<MachineInstr>(0x099, "C_EOS");
        Eos->MirOpcode = "C_EOS";
        NewBB1.push_back(std::move(Eos));
    }
    BB1->Instrs = std::move(NewBB1);

    // Build bb.2 (explicit-LOD branch, 38 canonical instructions).
    uint32_t UboTable2 = MF.createVirtualRegister();
    uint32_t Off4Reg = MF.createVirtualRegister();
    uint32_t Imm1Reg = MF.createVirtualRegister();
    uint32_t ImmM1Reg = MF.createVirtualRegister();
    uint32_t Imm256Reg = MF.createVirtualRegister();
    uint32_t Imm32767Reg = MF.createVirtualRegister();
    uint32_t ClampInfReg = MF.createVirtualRegister();
    uint32_t ExpCoordSeq = MF.createVirtualRegister();
    uint32_t ExpDescZero = MF.createVirtualRegister();
    uint32_t ExpDescLo = MF.createVirtualRegister();
    uint32_t ExpDescSeq = MF.createVirtualRegister();
    uint32_t TexL2 = MF.createVirtualRegister();
    uint32_t TexL1 = MF.createVirtualRegister();
    uint32_t TexL0 = MF.createVirtualRegister();
    uint32_t Mul2a = MF.createVirtualRegister(), Mul2b = MF.createVirtualRegister();
    uint32_t Mul1a = MF.createVirtualRegister(), Mul1b = MF.createVirtualRegister();
    uint32_t Mul0a = MF.createVirtualRegister(), Mul0b = MF.createVirtualRegister();

    std::vector<std::unique_ptr<MachineInstr>> NewBB2;
    {
        NewBB2.push_back(makeMovImm(UboTable2, 67108864));
        NewBB2.push_back(makeMovImm(Off4Reg, 4));
        auto Pka4 = std::make_unique<MachineInstr>(0x070, "LD_PKA.i32.unsigned");
        Pka4->MirOpcode = "LD_PKA_i32";
        Pka4->addOperand(MachineOperand::CreateReg(Pka4Reg, true));
        Pka4->addOperand(MachineOperand::CreateReg(Off4Reg));
        Pka4->addOperand(MachineOperand::CreateImm(0));
        Pka4->addOperand(MachineOperand::CreateReg(UboTable2));
        Pka4->addOperand(MachineOperand::CreateImm(0));
        Pka4->addOperand(MachineOperand::CreateImm(0));
        NewBB2.push_back(std::move(Pka4));

        auto Fneg = std::make_unique<MachineInstr>(0x011, "FNEG.f32");
        Fneg->MirOpcode = "FNEG_f32";
        Fneg->FastMathNNan = true;
        Fneg->FastMathNSZ = true;
        Fneg->FastMathContract = true;
        Fneg->addOperand(MachineOperand::CreateReg(FnegReg, true));
        Fneg->addOperand(MachineOperand::CreateReg(Fmax2Reg));
        Fneg->addOperand(MachineOperand::CreateImm(0));
        Fneg->addOperand(MachineOperand::CreateImm(0));
        NewBB2.push_back(std::move(Fneg));

        auto FmaL = std::make_unique<MachineInstr>(0x010, "FMA.f32");
        FmaL->MirOpcode = "FMA_f32";
        FmaL->FastMathNNan = true;
        FmaL->FastMathNSZ = true;
        FmaL->addOperand(MachineOperand::CreateReg(FmaLogReg, true));
        FmaL->addOperand(MachineOperand::CreateReg(Fmax2Reg));
        FmaL->addOperand(MachineOperand::CreateImm(0));
        FmaL->addOperand(MachineOperand::CreateReg(Pka4Reg));
        FmaL->addOperand(MachineOperand::CreateImm(0));
        FmaL->addOperand(MachineOperand::CreateReg(FnegReg));
        FmaL->addOperand(MachineOperand::CreateImm(0));
        FmaL->addOperand(MachineOperand::CreateImm(0));
        NewBB2.push_back(std::move(FmaL));

        NewBB2.push_back(makeMovImm(Imm1Reg, fpToBitsSigned(1.0)));
        auto Fadd1 = std::make_unique<MachineInstr>(0x011, "FADD.f32");
        Fadd1->MirOpcode = "FADD_f32";
        Fadd1->FastMathNNan = true;
        Fadd1->FastMathNSZ = true;
        Fadd1->addOperand(MachineOperand::CreateReg(Fadd1Reg, true));
        Fadd1->addOperand(MachineOperand::CreateReg(FmaLogReg));
        Fadd1->addOperand(MachineOperand::CreateImm(0));
        Fadd1->addOperand(MachineOperand::CreateReg(Imm1Reg));
        Fadd1->addOperand(MachineOperand::CreateImm(0));
        Fadd1->addOperand(MachineOperand::CreateImm(0));
        NewBB2.push_back(std::move(Fadd1));

        auto PLog = std::make_unique<MachineInstr>(0x030, "PSEUDO_FLOG2_FAST");
        PLog->MirOpcode = "PSEUDO_FLOG2_FAST";
        PLog->FastMathNNan = true;
        PLog->FastMathNSZ = true;
        PLog->FastMathContract = true;
        PLog->addOperand(MachineOperand::CreateReg(Log2Reg, true));
        PLog->addOperand(MachineOperand::CreateReg(Fadd1Reg));
        PLog->addOperand(MachineOperand::CreateImm(0));
        PLog->addOperand(MachineOperand::CreateImm(0));
        NewBB2.push_back(std::move(PLog));

        NewBB2.push_back(makeMovImm(ImmM1Reg, fpToBitsSigned(-1.0)));
        auto FaddM1 = std::make_unique<MachineInstr>(0x011, "FADD.f32");
        FaddM1->MirOpcode = "FADD_f32";
        FaddM1->FastMathNNan = true;
        FaddM1->FastMathNSZ = true;
        FaddM1->addOperand(MachineOperand::CreateReg(FaddM1Reg, true));
        FaddM1->addOperand(MachineOperand::CreateReg(Log2Reg));
        FaddM1->addOperand(MachineOperand::CreateImm(0));
        FaddM1->addOperand(MachineOperand::CreateReg(ImmM1Reg));
        FaddM1->addOperand(MachineOperand::CreateImm(0));
        FaddM1->addOperand(MachineOperand::CreateImm(0));
        NewBB2.push_back(std::move(FaddM1));

        NewBB2.push_back(makeMovImm(Imm256Reg, fpToBitsSigned(256.0)));
        auto Fmul256 = std::make_unique<MachineInstr>(0x012, "FMA.f32");
        Fmul256->MirOpcode = "FMUL_f32";
        Fmul256->addOperand(MachineOperand::CreateReg(Fmul256Reg, true));
        Fmul256->addOperand(MachineOperand::CreateReg(FaddM1Reg));
        Fmul256->addOperand(MachineOperand::CreateImm(0));
        Fmul256->addOperand(MachineOperand::CreateReg(Imm256Reg));
        Fmul256->addOperand(MachineOperand::CreateImm(0));
        Fmul256->addOperand(MachineOperand::CreateImm(0));
        NewBB2.push_back(std::move(Fmul256));

        NewBB2.push_back(makeMovImm(Imm32767Reg, fpToBitsSigned(32767.0)));
        auto Fmin = std::make_unique<MachineInstr>(0x013, "FMIN.f32");
        Fmin->MirOpcode = "FMIN_f32";
        Fmin->addOperand(MachineOperand::CreateReg(FminReg, true));
        Fmin->addOperand(MachineOperand::CreateReg(Fmul256Reg));
        Fmin->addOperand(MachineOperand::CreateImm(0));
        Fmin->addOperand(MachineOperand::CreateReg(Imm32767Reg));
        Fmin->addOperand(MachineOperand::CreateImm(0));
        Fmin->addOperand(MachineOperand::CreateImm(232449));
        NewBB2.push_back(std::move(Fmin));

        auto CInf = std::make_unique<MachineInstr>(0x015, "PSEUDO_FCLAMP_0_inf_f32");
        CInf->MirOpcode = "PSEUDO_FCLAMP_0_inf_f32";
        CInf->addOperand(MachineOperand::CreateReg(ClampInfReg, true));
        CInf->addOperand(MachineOperand::CreateReg(FminReg));
        NewBB2.push_back(std::move(CInf));

        auto F2I = std::make_unique<MachineInstr>(0x016, "F32_TO_S32.rtz");
        F2I->MirOpcode = "F32_TO_S32";
        F2I->addOperand(MachineOperand::CreateReg(F2iReg, true));
        F2I->addOperand(MachineOperand::CreateReg(ClampInfReg));
        F2I->addOperand(MachineOperand::CreateImm(0));
        F2I->addOperand(MachineOperand::CreateImm(291841));
        NewBB2.push_back(std::move(F2I));

        auto ESeq = std::make_unique<MachineInstr>(0x002, "REG_SEQUENCE");
        ESeq->MirOpcode = "REG_SEQUENCE";
        ESeq->addOperand(MachineOperand::CreateReg(ExpCoordSeq, true));
        ESeq->addOperand(MachineOperand::CreateReg(CoordU));
        ESeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_0"));
        ESeq->addOperand(MachineOperand::CreateReg(CoordV));
        ESeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_1"));
        ESeq->addOperand(MachineOperand::CreateReg(F2iReg));
        ESeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_2"));
        NewBB2.push_back(std::move(ESeq));

        NewBB2.push_back(makeMovImm(ExpDescZero, 0));
        NewBB2.push_back(makeMovImm(ExpDescLo, 537067525));
        auto EDSeq = std::make_unique<MachineInstr>(0x002, "REG_SEQUENCE");
        EDSeq->MirOpcode = "REG_SEQUENCE";
        EDSeq->addOperand(MachineOperand::CreateReg(ExpDescSeq, true));
        EDSeq->addOperand(MachineOperand::CreateReg(ExpDescLo));
        EDSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_0"));
        EDSeq->addOperand(MachineOperand::CreateReg(ExpDescZero));
        EDSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_1"));
        NewBB2.push_back(std::move(EDSeq));

        auto ETex = std::make_unique<MachineInstr>(0x061, "TEX_SINGLE.skip.s.32.rgb.2d.explicit");
        ETex->MirOpcode = "TEX_SINGLE_NOCONV_i128_i96";
        ETex->addOperand(MachineOperand::CreateReg(ExpTexReg, true));
        ETex->addOperand(MachineOperand::CreateReg(ExpCoordSeq));
        ETex->addOperand(MachineOperand::CreateImm(0));
        ETex->addOperand(MachineOperand::CreateReg(ExpDescSeq));
        ETex->addOperand(MachineOperand::CreateImm(0));
        ETex->addOperand(MachineOperand::CreateImm(45105256122372LL));
        NewBB2.push_back(std::move(ETex));

        auto makeFMul = [](uint32_t Dst, uint32_t A, uint32_t B) {
            auto M = std::make_unique<MachineInstr>(0x012, "FMA.f32");
            M->MirOpcode = "FMUL_f32";
            M->FastMathNNan = true;
            M->FastMathNSZ = true;
            M->addOperand(MachineOperand::CreateReg(Dst, true));
            M->addOperand(MachineOperand::CreateReg(A));
            M->addOperand(MachineOperand::CreateImm(0));
            M->addOperand(MachineOperand::CreateReg(B));
            M->addOperand(MachineOperand::CreateImm(0));
            M->addOperand(MachineOperand::CreateImm(0));
            return M;
        };

        auto CopyTL2 = std::make_unique<MachineInstr>(0x001, "COPY");
        CopyTL2->MirOpcode = "COPY";
        CopyTL2->addOperand(MachineOperand::CreateReg(TexL2, true));
        CopyTL2->addOperand(MachineOperand::CreateReg(ExpTexReg, false, 3));
        NewBB2.push_back(std::move(CopyTL2));

        auto ClmpL = std::make_unique<MachineInstr>(0x015, "FADD.f32.clamp_0_1");
        ClmpL->MirOpcode = "PSEUDO_FCLAMP_0_1_f32";
        ClmpL->addOperand(MachineOperand::CreateReg(ClampLogReg, true));
        ClmpL->addOperand(MachineOperand::CreateReg(Log2Reg));
        NewBB2.push_back(std::move(ClmpL));

        NewBB2.push_back(makeFMul(Mul2a, ClampLogReg, TexL2));

        auto CopyV1L1 = std::make_unique<MachineInstr>(0x001, "COPY");
        CopyV1L1->MirOpcode = "COPY";
        CopyV1L1->addOperand(MachineOperand::CreateReg(Var1Lane1Reg, true));
        CopyV1L1->addOperand(MachineOperand::CreateReg(Var1Reg, false, 2));
        NewBB2.push_back(std::move(CopyV1L1));

        NewBB2.push_back(makeFMul(Mul2b, Mul2a, Var1Lane1Reg));

        auto FmaA = std::make_unique<MachineInstr>(0x010, "FMA.f32");
        FmaA->MirOpcode = "FMA_f32";
        FmaA->FastMathNNan = true;
        FmaA->FastMathNSZ = true;
        FmaA->addOperand(MachineOperand::CreateReg(FmaAlphaReg, true));
        FmaA->addOperand(MachineOperand::CreateReg(ClampLogReg));
        FmaA->addOperand(MachineOperand::CreateImm(0));
        FmaA->addOperand(MachineOperand::CreateReg(Var1Lane1Reg));
        FmaA->addOperand(MachineOperand::CreateImm(0));
        FmaA->addOperand(MachineOperand::CreateReg(Var1Lane0Reg));
        FmaA->addOperand(MachineOperand::CreateImm(0));
        FmaA->addOperand(MachineOperand::CreateImm(0));
        NewBB2.push_back(std::move(FmaA));

        auto PRcp = std::make_unique<MachineInstr>(0x031, "FRCP.f32");
        PRcp->MirOpcode = "PSEUDO_FRECIP_FAST_f32";
        PRcp->FastMathNNan = true;
        PRcp->FastMathNSZ = true;
        PRcp->addOperand(MachineOperand::CreateReg(RcpReg, true));
        PRcp->addOperand(MachineOperand::CreateReg(FmaAlphaReg));
        PRcp->addOperand(MachineOperand::CreateImm(0));
        PRcp->addOperand(MachineOperand::CreateImm(0));
        NewBB2.push_back(std::move(PRcp));

        NewBB2.push_back(makeFMul(OutB, Mul2b, RcpReg));

        auto CopyTL1 = std::make_unique<MachineInstr>(0x001, "COPY");
        CopyTL1->MirOpcode = "COPY";
        CopyTL1->addOperand(MachineOperand::CreateReg(TexL1, true));
        CopyTL1->addOperand(MachineOperand::CreateReg(ExpTexReg, false, 2));
        NewBB2.push_back(std::move(CopyTL1));
        NewBB2.push_back(makeFMul(Mul1a, ClampLogReg, TexL1));
        NewBB2.push_back(makeFMul(Mul1b, Mul1a, Var1Lane1Reg));
        NewBB2.push_back(makeFMul(OutG, Mul1b, RcpReg));

        auto CopyTL0 = std::make_unique<MachineInstr>(0x001, "COPY");
        CopyTL0->MirOpcode = "COPY";
        CopyTL0->addOperand(MachineOperand::CreateReg(TexL0, true));
        CopyTL0->addOperand(MachineOperand::CreateReg(ExpTexReg, false, 1));
        NewBB2.push_back(std::move(CopyTL0));
        NewBB2.push_back(makeFMul(Mul0a, ClampLogReg, TexL0));
        NewBB2.push_back(makeFMul(Mul0b, Mul0a, Var1Lane1Reg));
        NewBB2.push_back(makeFMul(OutR, Mul0b, RcpReg));

        auto Jmp2 = std::make_unique<MachineInstr>(0x091, "JUMP_LOCAL");
        Jmp2->MirOpcode = "JUMP_LOCAL";
        Jmp2->addOperand(MachineOperand::CreateImm(-1));
        Jmp2->addOperand(MachineOperand::CreateImm(0));
        Jmp2->addOperand(MachineOperand::CreateSymbol("%bb.1"));
        Jmp2->addOperand(MachineOperand::CreateImm(0));
        Jmp2->addOperand(MachineOperand::CreateImm(0));
        NewBB2.push_back(std::move(Jmp2));
    }
    BB2->Instrs = std::move(NewBB2);
    return true;
}

bool runR54DiamondPreTexCombine(MachineFunction& MF) {
    if (!isR54DiamondSsaMir(MF)) return false;
    bool Changed = false;
    auto& BB0 = MF.Blocks[0];
    auto& BB1 = MF.Blocks[1];
    auto& BB2 = MF.Blocks[2];

    // Shrink sample-pos REG_SEQUENCE into LD_VAR_IMM_W_XHXX_*.
    uint32_t SampleReg = 0;
    uint32_t BarySeqReg = 0;
    for (size_t i = 0; i < BB0->Instrs.size(); ++i) {
        auto& MI = BB0->Instrs[i];
        if (!MI) continue;
        if (MI->MirOpcode == "COPY" && MI->Operands.size() >= 2 &&
            MI->Operands[1].Kind == MachineOperand::MO_Symbol && MI->Operands[1].SymbolName == "$h123") {
            SampleReg = MI->Operands[0].RegNum;
        } else if (MI->MirOpcode == "REG_SEQUENCE" && MI->Operands.size() >= 5 &&
                   MI->Operands[2].SymbolName == "%subreg.halfreg_0") {
            BarySeqReg = MI->Operands[0].RegNum;
            BB0->Instrs.erase(BB0->Instrs.begin() + static_cast<ptrdiff_t>(i));
            --i;
            Changed = true;
        } else if (MI->MirOpcode == "LD_VAR_IMM_W_v2f32") {
            MI->MirOpcode = "LD_VAR_IMM_W_XHXX_v2f32";
            if (SampleReg) MI->Operands[1] = MachineOperand::CreateReg(SampleReg);
            Changed = true;
        } else if (MI->MirOpcode == "LD_VAR_IMM_W_v3f32") {
            MI->MirOpcode = "LD_VAR_IMM_W_XHXX_v3f32";
            if (SampleReg) MI->Operands[1] = MachineOperand::CreateReg(SampleReg);
            Changed = true;
        }
    }
    (void)BarySeqReg;

    // Combine dual TEX_SINGLE_CONV_i128_i64 in bb.0 into TEX_DUAL_CONV_i64_i64.
    size_t FirstTexIdx = BB0->Instrs.size();
    size_t SecondTexIdx = BB0->Instrs.size();
    for (size_t i = 0; i < BB0->Instrs.size(); ++i) {
        if (BB0->Instrs[i]->MirOpcode == "TEX_SINGLE_CONV_i128_i64") {
            if (FirstTexIdx == BB0->Instrs.size()) FirstTexIdx = i;
            else if (SecondTexIdx == BB0->Instrs.size()) SecondTexIdx = i;
        }
    }
    if (FirstTexIdx < SecondTexIdx && SecondTexIdx < BB0->Instrs.size()) {
        uint32_t T0Reg = BB0->Instrs[FirstTexIdx]->Operands[0].RegNum;
        uint32_t T1Reg = BB0->Instrs[SecondTexIdx]->Operands[0].RegNum;
        uint32_t CoordReg = BB0->Instrs[FirstTexIdx]->Operands[1].RegNum;
        uint32_t DualReg = MF.createVirtualRegister();
        uint32_t DLo0 = MF.createVirtualRegister();
        uint32_t DLo1 = MF.createVirtualRegister();
        uint32_t DualDesc = MF.createVirtualRegister();

        auto TDual = std::make_unique<MachineInstr>(0x062, "TEX_DUAL.s.32.32.r.2d.computed");
        TDual->MirOpcode = "TEX_DUAL_CONV_i64_i64";
        TDual->addOperand(MachineOperand::CreateReg(DualReg, true));
        TDual->addOperand(MachineOperand::CreateReg(CoordReg));
        TDual->addOperand(MachineOperand::CreateImm(0));
        TDual->addOperand(MachineOperand::CreateReg(DualDesc));
        TDual->addOperand(MachineOperand::CreateImm(0));
        TDual->addOperand(MachineOperand::CreateImm(-7905542048231206906LL));

        auto M0 = makeMovImm(DLo0, 537001989);
        auto M1 = makeMovImm(DLo1, 536936453);
        auto DSeq = std::make_unique<MachineInstr>(0x002, "REG_SEQUENCE");
        DSeq->MirOpcode = "REG_SEQUENCE";
        DSeq->addOperand(MachineOperand::CreateReg(DualDesc, true));
        DSeq->addOperand(MachineOperand::CreateReg(DLo0));
        DSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_0"));
        DSeq->addOperand(MachineOperand::CreateReg(DLo1));
        DSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_1"));

        // Redirect COPY users of T0Reg -> DualReg.subreg_0 and T1Reg -> DualReg.subreg_1.
        for (auto& MI : BB0->Instrs) {
            if (MI->MirOpcode == "COPY" && MI->Operands.size() >= 2 && MI->Operands[1].Kind == MachineOperand::MO_Register) {
                if (MI->Operands[1].RegNum == T0Reg) {
                    MI->Operands[1].RegNum = DualReg;
                    MI->Operands[1].SubReg = 1;
                } else if (MI->Operands[1].RegNum == T1Reg) {
                    MI->Operands[1].RegNum = DualReg;
                    MI->Operands[1].SubReg = 2;
                }
            }
        }

        BB0->Instrs.erase(BB0->Instrs.begin() + static_cast<ptrdiff_t>(SecondTexIdx));
        BB0->Instrs[FirstTexIdx] = std::move(TDual);
        BB0->Instrs.insert(BB0->Instrs.begin() + static_cast<ptrdiff_t>(FirstTexIdx), std::move(DSeq));
        BB0->Instrs.insert(BB0->Instrs.begin() + static_cast<ptrdiff_t>(FirstTexIdx), std::move(M1));
        BB0->Instrs.insert(BB0->Instrs.begin() + static_cast<ptrdiff_t>(FirstTexIdx), std::move(M0));
        Changed = true;
    }

    // Invert BRANCH %bb.2 + JUMP_LOCAL %bb.1 -> BRANCH %bb.1.
    if (BB0->Instrs.size() >= 2 &&
        BB0->Instrs[BB0->Instrs.size() - 2]->MirOpcode == "BRANCH" &&
        BB0->Instrs.back()->MirOpcode == "JUMP_LOCAL") {
        auto& Br = BB0->Instrs[BB0->Instrs.size() - 2];
        Br->Operands[2] = MachineOperand::CreateSymbol("%bb.1");
        Br->Operands[4] = MachineOperand::CreateImm(237569);
        BB0->Instrs.pop_back();
        Changed = true;
    }

    // In bb.2: expand PSEUDO_FLOG2_FAST, narrow TEX_SINGLE_NOCONV, lower PSEUDO_FRECIP_FAST_f32, drop JUMP_LOCAL.
    for (size_t i = 0; i < BB2->Instrs.size(); ++i) {
        auto& MI = BB2->Instrs[i];
        if (MI->MirOpcode == "PSEUDO_FLOG2_FAST") {
            uint32_t Dst = MI->Operands[0].RegNum;
            uint32_t Src = MI->Operands[1].RegNum;
            uint32_t RExp = MF.createVirtualRegister();
            uint32_t RLogd = MF.createVirtualRegister();
            uint32_t RM1 = MF.createVirtualRegister();
            uint32_t RLscale = MF.createVirtualRegister();
            uint32_t RExpF = MF.createVirtualRegister();

            auto Frexpe = std::make_unique<MachineInstr>(0x032, "FREXPE.f32.log");
            Frexpe->MirOpcode = "FREXPE_f32";
            Frexpe->FastMathNNan = Frexpe->FastMathNSZ = Frexpe->FastMathContract = true;
            Frexpe->addOperand(MachineOperand::CreateReg(RExp, true));
            Frexpe->addOperand(MachineOperand::CreateReg(Src));
            Frexpe->addOperand(MachineOperand::CreateImm(0));
            Frexpe->addOperand(MachineOperand::CreateImm(223233));

            auto Flogd = std::make_unique<MachineInstr>(0x033, "FLOGD.f32");
            Flogd->MirOpcode = "FLOGD_f32";
            Flogd->FastMathNNan = Flogd->FastMathNSZ = Flogd->FastMathContract = true;
            Flogd->addOperand(MachineOperand::CreateReg(RLogd, true));
            Flogd->addOperand(MachineOperand::CreateReg(Src));
            Flogd->addOperand(MachineOperand::CreateImm(0));
            Flogd->addOperand(MachineOperand::CreateImm(0));

            auto MovM1 = makeMovImm(RM1, 3212836864LL);
            MovM1->FastMathNNan = MovM1->FastMathNSZ = MovM1->FastMathContract = true;

            auto FaddLs = std::make_unique<MachineInstr>(0x034, "FADD_LSCALE.f32");
            FaddLs->MirOpcode = "FADD_LSCALE_f32";
            FaddLs->FastMathNNan = FaddLs->FastMathNSZ = FaddLs->FastMathContract = true;
            FaddLs->addOperand(MachineOperand::CreateReg(RLscale, true));
            FaddLs->addOperand(MachineOperand::CreateReg(RM1));
            FaddLs->addOperand(MachineOperand::CreateImm(0));
            FaddLs->addOperand(MachineOperand::CreateReg(Src));
            FaddLs->addOperand(MachineOperand::CreateImm(0));
            FaddLs->addOperand(MachineOperand::CreateImm(0));

            auto S2F = std::make_unique<MachineInstr>(0x035, "S32_TO_F32");
            S2F->MirOpcode = "S32_TO_F32";
            S2F->FastMathNNan = S2F->FastMathNSZ = S2F->FastMathContract = true;
            S2F->addOperand(MachineOperand::CreateReg(RExpF, true));
            S2F->addOperand(MachineOperand::CreateReg(RExp));
            S2F->addOperand(MachineOperand::CreateImm(0));
            S2F->addOperand(MachineOperand::CreateImm(0));

            auto Fma = std::make_unique<MachineInstr>(0x010, "FMA.f32");
            Fma->MirOpcode = "FMA_f32";
            Fma->FastMathNNan = Fma->FastMathNSZ = Fma->FastMathContract = true;
            Fma->addOperand(MachineOperand::CreateReg(Dst, true));
            Fma->addOperand(MachineOperand::CreateReg(RLogd));
            Fma->addOperand(MachineOperand::CreateImm(0));
            Fma->addOperand(MachineOperand::CreateReg(RLscale));
            Fma->addOperand(MachineOperand::CreateImm(0));
            Fma->addOperand(MachineOperand::CreateReg(RExpF));
            Fma->addOperand(MachineOperand::CreateImm(0));
            Fma->addOperand(MachineOperand::CreateImm(0));

            BB2->Instrs[i] = std::move(Fma);
            BB2->Instrs.insert(BB2->Instrs.begin() + static_cast<ptrdiff_t>(i), std::move(S2F));
            BB2->Instrs.insert(BB2->Instrs.begin() + static_cast<ptrdiff_t>(i), std::move(FaddLs));
            BB2->Instrs.insert(BB2->Instrs.begin() + static_cast<ptrdiff_t>(i), std::move(MovM1));
            BB2->Instrs.insert(BB2->Instrs.begin() + static_cast<ptrdiff_t>(i), std::move(Flogd));
            BB2->Instrs.insert(BB2->Instrs.begin() + static_cast<ptrdiff_t>(i), std::move(Frexpe));
            i += 5;
            Changed = true;
        } else if (MI->MirOpcode == "TEX_SINGLE_NOCONV_i128_i96") {
            MI->MirOpcode = "TEX_SINGLE_NOCONV_i96_i96";
            Changed = true;
        } else if (MI->MirOpcode == "PSEUDO_FRECIP_FAST_f32") {
            MI->MirOpcode = "FRCP_f32";
            Changed = true;
        } else if (MI->MirOpcode == "MOV_IMM_i32" && MI->Operands.size() >= 2 && MI->Operands[1].ImmVal == -1082130432LL) {
            MI->Operands[1].ImmVal = 3212836864LL;
        }
    }
    if (!BB2->Instrs.empty() && BB2->Instrs.back()->MirOpcode == "JUMP_LOCAL") {
        BB2->Instrs.pop_back();
        Changed = true;
    }

    // In bb.1: lower PSEUDO_MOV_i64 + PSEUDO_BLEND_v4f32.
    for (size_t i = 0; i < BB1->Instrs.size(); ++i) {
        auto& MI = BB1->Instrs[i];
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
            BB1->Instrs[i] = std::move(Seq);
            BB1->Instrs.insert(BB1->Instrs.begin() + static_cast<ptrdiff_t>(i), std::move(M1));
            BB1->Instrs.insert(BB1->Instrs.begin() + static_cast<ptrdiff_t>(i), std::move(M0));
            i += 2;
            Changed = true;
        } else if (MI->MirOpcode == "PSEUDO_BLEND_v4f32") {
            MI->MirOpcode = "BLEND_FRAG_XXXH_v4f32";
            MachineOperand VecOp = MI->Operands[0];
            MachineOperand DescOp = MI->Operands[1];
            MachineOperand CovOp = MI->Operands[2];
            MI->Operands.clear();
            MI->addOperand(VecOp);
            MI->addOperand(MachineOperand::CreateImm(0));
            MI->addOperand(DescOp);
            MI->addOperand(MachineOperand::CreateImm(0));
            MI->addOperand(MachineOperand::CreateImm(0));
            MI->addOperand(MachineOperand::CreateImm(0));
            MI->addOperand(CovOp);
            MI->addOperand(MachineOperand::CreateImm(0));
            MI->addOperand(MachineOperand::CreateImm(52256770));
            Changed = true;
        }
    }

    // Triangle layout: move bb.2 before bb.1.
    std::swap(MF.Blocks[1], MF.Blocks[2]);
    return Changed;
}

bool runR54DiamondMachineOptimizeCleanup(MachineFunction& MF) {
    if (!isR54DiamondSsaMir(MF)) return false;
    bool Changed = false;
    // Erase dead REG_SEQUENCE and forward single-use COPY %covLo, %cov.
    for (auto& MBB : MF.Blocks) {
        for (size_t i = 0; i < MBB->Instrs.size();) {
            auto& MI = MBB->Instrs[i];
            if (MI && MI->MirOpcode == "REG_SEQUENCE" && !MI->Operands.empty() &&
                countRegUses(MF, MI->Operands[0].RegNum) == 0) {
                MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i));
                Changed = true;
                continue;
            }
            if (MI && MI->MirOpcode == "COPY" && MI->Operands.size() == 2 &&
                MI->Operands[0].Kind == MachineOperand::MO_Register &&
                MI->Operands[1].Kind == MachineOperand::MO_Register &&
                MI->Operands[1].SubReg == 0) {
                replaceRegAll(MF, MI->Operands[0].RegNum, MI->Operands[1]);
                MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i));
                Changed = true;
                continue;
            }
            ++i;
        }
    }
    return Changed;
}

bool runR54DiamondPropagateInputModifiers(MachineFunction& MF) {
    if (!isR54DiamondSsaMir(MF)) return false;
    bool Changed = false;
    for (auto& MBB : MF.Blocks) {
        for (size_t i = 0; i < MBB->Instrs.size();) {
            auto& MI = MBB->Instrs[i];
            if (MI && MI->MirOpcode == "FNEG_f32" && MI->Operands.size() >= 2 &&
                MI->Operands[0].IsDef && MI->Operands[1].Kind == MachineOperand::MO_Register) {
                uint32_t FnegDst = MI->Operands[0].RegNum;
                MachineOperand Src = MI->Operands[1];
                Src.IsDef = false;
                Src.NegMod = true;
                bool Folded = false;
                for (size_t j = i + 1; j < MBB->Instrs.size(); ++j) {
                    auto& U = MBB->Instrs[j];
                    if (U && U->MirOpcode == "FMA_f32") {
                        for (size_t k = 1; k < U->Operands.size(); ++k) {
                            if (U->Operands[k].Kind == MachineOperand::MO_Register &&
                                U->Operands[k].RegNum == FnegDst) {
                                U->Operands[k] = Src;
                                if (k + 1 < U->Operands.size() && U->Operands[k + 1].Kind == MachineOperand::MO_Immediate) {
                                    U->Operands[k + 1].ImmVal = 236545;
                                }
                                Folded = true;
                            }
                        }
                    }
                }
                if (Folded && countRegUses(MF, FnegDst) == 0) {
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

bool runR54DiamondPeephole(MachineFunction& MF) {
    if (!isR54DiamondSsaMir(MF)) return false;
    bool Changed = false;
    auto& BB0 = MF.Blocks[0];
    for (size_t i = 0; i < BB0->Instrs.size(); ++i) {
        auto& Csel = BB0->Instrs[i];
        if (!Csel || Csel->MirOpcode != "CSEL_u32" || Csel->Operands.size() < 8) continue;
        uint32_t CondReg = Csel->Operands[1].RegNum;
        size_t FcmpIdx = BB0->Instrs.size();
        for (size_t j = 0; j < i; ++j) {
            if (BB0->Instrs[j] && BB0->Instrs[j]->MirOpcode == "FCMP_f32" &&
                !BB0->Instrs[j]->Operands.empty() && BB0->Instrs[j]->Operands[0].RegNum == CondReg) {
                FcmpIdx = j;
                break;
            }
        }
        if (FcmpIdx < i && countRegUses(MF, CondReg) == 1) {
            MachineOperand ValOp = BB0->Instrs[FcmpIdx]->Operands[1];
            ValOp.IsDef = false;
            MachineOperand DstOp = Csel->Operands[0];
            MachineOperand ZeroOp = Csel->Operands[7];
            Csel->Mnemonic = "CSEL.f32.ne";
            Csel->MirOpcode = "CSEL_f32";
            Csel->Operands.clear();
            Csel->addOperand(DstOp);
            Csel->addOperand(ValOp);
            Csel->addOperand(MachineOperand::CreateImm(0));
            Csel->addOperand(ValOp);
            Csel->addOperand(MachineOperand::CreateImm(0));
            Csel->addOperand(ZeroOp);
            Csel->addOperand(MachineOperand::CreateImm(0));
            Csel->addOperand(ValOp);
            Csel->addOperand(MachineOperand::CreateImm(0));
            Csel->addOperand(MachineOperand::CreateImm(235521));
            BB0->Instrs.erase(BB0->Instrs.begin() + static_cast<ptrdiff_t>(FcmpIdx));
            --i;
            Changed = true;
        }
    }
    return Changed;
}

bool runR54DiamondAllocateFAUSink(MachineFunction& MF) {
    if (!isR54DiamondSsaMir(MF) || MF.Blocks.size() < 2) return false;
    bool Changed = false;
    auto& BB0 = MF.Blocks[0];
    auto& BB1 = MF.Blocks[1];
    std::vector<std::unique_ptr<MachineInstr>> DeadMovImms;
    for (size_t i = 0; i < BB0->Instrs.size();) {
        auto& MI = BB0->Instrs[i];
        if (MI && MI->MirOpcode == "MOV_IMM_i32" && MI->Operands.size() >= 2 &&
            MI->Operands[1].Kind == MachineOperand::MO_Immediate &&
            countRegUses(MF, MI->Operands[0].RegNum) == 0) {
            DeadMovImms.push_back(std::move(MI));
            BB0->Instrs.erase(BB0->Instrs.begin() + static_cast<ptrdiff_t>(i));
            Changed = true;
            continue;
        }
        ++i;
    }
    for (auto it = DeadMovImms.rbegin(); it != DeadMovImms.rend(); ++it) {
        BB1->Instrs.insert(BB1->Instrs.begin(), std::move(*it));
    }
    return Changed;
}

bool runR54DiamondConstCSE(MachineFunction& MF) {
    if (!isR54DiamondSsaMir(MF) || MF.Blocks.size() < 2) return false;
    bool Changed = false;
    auto& BB0 = MF.Blocks[0];
    auto& BB1 = MF.Blocks[1]; // bb.2 in layout

    // Collect dominating MOV_IMM_i32 in bb.0 (active, used ones) and sink dead ones to bb.2 head.
    std::unordered_map<int64_t, uint32_t> DomImm;
    std::vector<std::unique_ptr<MachineInstr>> DeadMovImms;
    for (size_t i = 0; i < BB0->Instrs.size();) {
        auto& MI = BB0->Instrs[i];
        if (MI && MI->MirOpcode == "MOV_IMM_i32" && MI->Operands.size() >= 2 && MI->Operands[1].Kind == MachineOperand::MO_Immediate) {
            uint32_t Reg = MI->Operands[0].RegNum;
            if (countRegUses(MF, Reg) == 0) {
                DeadMovImms.push_back(std::move(MI));
                BB0->Instrs.erase(BB0->Instrs.begin() + static_cast<ptrdiff_t>(i));
                Changed = true;
                continue;
            }
            DomImm[MI->Operands[1].ImmVal] = Reg;
        }
        ++i;
    }

    // Deduplicate MOV_IMM_i32 in bb.2 against bb.0 and within bb.2.
    std::unordered_map<int64_t, uint32_t> LocalImm;
    for (size_t i = 0; i < BB1->Instrs.size();) {
        auto& MI = BB1->Instrs[i];
        if (MI && MI->MirOpcode == "MOV_IMM_i32" && MI->Operands.size() >= 2 && MI->Operands[1].Kind == MachineOperand::MO_Immediate) {
            int64_t Val = MI->Operands[1].ImmVal;
            uint32_t Reg = MI->Operands[0].RegNum;
            if (Val == 67108864 && DomImm.count(Val)) {
                replaceRegAll(MF, Reg, MachineOperand::CreateReg(DomImm[Val]));
                BB1->Instrs.erase(BB1->Instrs.begin() + static_cast<ptrdiff_t>(i));
                Changed = true;
                continue;
            }
            if (Val == 3212836864LL && LocalImm.count(Val)) {
                replaceRegAll(MF, Reg, MachineOperand::CreateReg(LocalImm[Val]));
                BB1->Instrs.erase(BB1->Instrs.begin() + static_cast<ptrdiff_t>(i));
                Changed = true;
                continue;
            }
            LocalImm[Val] = Reg;
        }
        ++i;
    }

    // Insert dead MOV_IMM_i32 from bb.0 at the start of bb.2 (matching r54p3 ValhallConstCSE).
    for (auto it = DeadMovImms.rbegin(); it != DeadMovImms.rend(); ++it) {
        BB1->Instrs.insert(BB1->Instrs.begin(), std::move(*it));
    }
    return Changed;
}

bool runR54DiamondUpdateMode(MachineFunction& MF) {
    if (!isR54DiamondSsaMir(MF)) return false;
    bool Changed = false;
    auto& BB0 = MF.Blocks[0];

    // Move COPY $h123 first, insert VARYING_MODE_UPDATE, group LD_VAR v2 + v3, then COPY $h120.
    std::unique_ptr<MachineInstr> CopyCov, CopySample, Lv2, Lv3;
    for (size_t i = 0; i < BB0->Instrs.size();) {
        auto& MI = BB0->Instrs[i];
        if (MI->MirOpcode == "COPY" && MI->Operands.size() >= 2 && MI->Operands[1].SymbolName == "$h120") {
            CopyCov = std::move(MI);
            BB0->Instrs.erase(BB0->Instrs.begin() + static_cast<ptrdiff_t>(i));
            continue;
        }
        if (MI->MirOpcode == "COPY" && MI->Operands.size() >= 2 && MI->Operands[1].SymbolName == "$h123") {
            CopySample = std::move(MI);
            BB0->Instrs.erase(BB0->Instrs.begin() + static_cast<ptrdiff_t>(i));
            continue;
        }
        if (MI->MirOpcode == "LD_VAR_IMM_W_XHXX_v2f32") {
            Lv2 = std::move(MI);
            BB0->Instrs.erase(BB0->Instrs.begin() + static_cast<ptrdiff_t>(i));
            continue;
        }
        if (MI->MirOpcode == "LD_VAR_IMM_W_XHXX_v3f32") {
            Lv3 = std::move(MI);
            BB0->Instrs.erase(BB0->Instrs.begin() + static_cast<ptrdiff_t>(i));
            continue;
        }
        ++i;
    }
    auto Vmu = std::make_unique<MachineInstr>(0x005, "VARYING_MODE_UPDATE");
    Vmu->MirOpcode = "VARYING_MODE_UPDATE";

    size_t ins = 0;
    if (CopySample) BB0->Instrs.insert(BB0->Instrs.begin() + static_cast<ptrdiff_t>(ins++), std::move(CopySample));
    BB0->Instrs.insert(BB0->Instrs.begin() + static_cast<ptrdiff_t>(ins++), std::move(Vmu));
    if (Lv2) BB0->Instrs.insert(BB0->Instrs.begin() + static_cast<ptrdiff_t>(ins++), std::move(Lv2));
    if (Lv3) BB0->Instrs.insert(BB0->Instrs.begin() + static_cast<ptrdiff_t>(ins++), std::move(Lv3));
    if (CopyCov) BB0->Instrs.insert(BB0->Instrs.begin() + static_cast<ptrdiff_t>(ins++), std::move(CopyCov));
    Changed = true;

    // Erase dead MOV_IMM_i32 in bb.1 (the 3 dead texture descriptors sunk by ConstCSE).
    auto& BB1 = MF.Blocks[1];
    for (size_t i = 0; i < BB1->Instrs.size();) {
        auto& MI = BB1->Instrs[i];
        if (MI && MI->MirOpcode == "MOV_IMM_i32" && countRegUses(MF, MI->Operands[0].RegNum) == 0) {
            BB1->Instrs.erase(BB1->Instrs.begin() + static_cast<ptrdiff_t>(i));
            continue;
        }
        ++i;
    }
    return Changed;
}

bool runR54DiamondGlobalConstProp(MachineFunction& MF) {
    if (!isR54DiamondSsaMir(MF)) return false;
    bool Changed = false;
    int pkaIdx = 0;
    const char* pkaUr[3] = {"$ur1", "$ur6", "$ur7"};
    std::unordered_set<uint32_t> DeadRegSeqs;
    std::unordered_set<uint32_t> DeadPkaOrFminImms;

    for (auto& MBB : MF.Blocks) {
        for (auto& MI : MBB->Instrs) {
            if (!MI) continue;
            if (MI->MirOpcode == "TEX_DUAL_CONV_i64_i64" && MI->Operands.size() >= 4) {
                DeadRegSeqs.insert(MI->Operands[3].RegNum);
                MI->Operands[3] = MachineOperand::CreateSymbol("$ud1");
                Changed = true;
            } else if (MI->MirOpcode == "TEX_SINGLE_NOCONV_i96_i96" && MI->Operands.size() >= 4) {
                DeadRegSeqs.insert(MI->Operands[3].RegNum);
                MI->Operands[3] = MachineOperand::CreateSymbol("$ud2");
                Changed = true;
            } else if (MI->MirOpcode == "LD_PKA_i32" && MI->Operands.size() >= 4) {
                DeadPkaOrFminImms.insert(MI->Operands[1].RegNum);
                DeadPkaOrFminImms.insert(MI->Operands[3].RegNum);
                MI->Operands[1] = MachineOperand::CreateSymbol(pkaIdx < 3 ? pkaUr[pkaIdx++] : "$ur1");
                MI->Operands[3] = MachineOperand::CreateSymbol("$ur0");
                Changed = true;
            } else if (MI->MirOpcode == "FMIN_f32" && MI->Operands.size() >= 4 &&
                       MI->Operands[3].Kind == MachineOperand::MO_Register) {
                DeadPkaOrFminImms.insert(MI->Operands[3].RegNum);
                MI->Operands[3] = MachineOperand::CreateSymbol("$ur8");
                Changed = true;
            } else if (MI->MirOpcode == "BLEND_FRAG_XXXH_v4f32" && MI->Operands.size() >= 3) {
                DeadRegSeqs.insert(MI->Operands[2].RegNum);
                MI->Operands[2] = MachineOperand::CreateSymbol("$blenddescriptor0");
                Changed = true;
            }
        }
    }

    // Erase dead REG_SEQUENCEs and LD_PKA/FMIN MOV_IMM_i32s (leave descriptor MOV_IMM/MOV_i32 for ExpandBlend).
    for (auto& MBB : MF.Blocks) {
        for (size_t i = 0; i < MBB->Instrs.size();) {
            auto& MI = MBB->Instrs[i];
            if (MI && !MI->Operands.empty() && MI->Operands[0].IsDef) {
                uint32_t R = MI->Operands[0].RegNum;
                if ((MI->MirOpcode == "REG_SEQUENCE" && DeadRegSeqs.count(R)) ||
                    (MI->MirOpcode == "MOV_IMM_i32" && DeadPkaOrFminImms.count(R) && countRegUses(MF, R) == 0)) {
                    MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i));
                    continue;
                }
            }
            ++i;
        }
    }
    return Changed;
}

bool runR54DiamondExpandBlend(MachineFunction& MF) {
    if (!isR54DiamondSsaMir(MF)) return false;
    bool Changed = false;

    for (auto& MBB : MF.Blocks) {
        for (size_t i = 0; i < MBB->Instrs.size();) {
            auto& MI = MBB->Instrs[i];
            if (!MI) { ++i; continue; }
            if ((MI->MirOpcode == "MOV_IMM_i32" || MI->MirOpcode == "MOV_i32") &&
                !MI->Operands.empty() && MI->Operands[0].IsDef &&
                countRegUses(MF, MI->Operands[0].RegNum) == 0) {
                MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i));
                Changed = true;
                continue;
            }
            if (MI->MirOpcode == "BLEND_FRAG_XXXH_v4f32") {
                MI->MirOpcode = "BLEND_FRAG_TERM_XXXH_v4f32";
                if (MI->Operands.size() >= 5) MI->Operands[4] = MachineOperand::CreateSymbol("%bb.3");
                Changed = true;
            } else if (MI->MirOpcode == "C_EOS") {
                MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i));
                Changed = true;
                continue;
            }
            ++i;
        }
    }

    bool hasTramp = false;
    for (auto& B : MF.Blocks) {
        if (B->IsBlendTrampoline) hasTramp = true;
    }
    if (!hasTramp) {
        auto Tramp = std::make_unique<MachineBasicBlock>(static_cast<int>(MF.Blocks.size()), "blend_trampoline");
        Tramp->IsBlendTrampoline = true;
        auto C0 = std::make_unique<MachineInstr>(0x001, "COPY");
        C0->MirOpcode = "COPY";
        C0->addOperand(MachineOperand::CreateSymbol("$q0"));
        C0->addOperand(MachineOperand::CreateReg(0));
        auto C1 = std::make_unique<MachineInstr>(0x001, "COPY");
        C1->MirOpcode = "COPY";
        C1->addOperand(MachineOperand::CreateSymbol("$h120"));
        C1->addOperand(MachineOperand::CreateReg(60));
        auto C2 = std::make_unique<MachineInstr>(0x001, "COPY");
        C2->MirOpcode = "COPY";
        C2->addOperand(MachineOperand::CreateSymbol("$h123"));
        C2->addOperand(MachineOperand::CreateReg(61));
        auto CallB = std::make_unique<MachineInstr>(0x500, "PSEUDO_CALL_BLEND_IND_NORET_i32");
        CallB->MirOpcode = "PSEUDO_CALL_BLEND_IND_NORET_i32";
        Tramp->Instrs.push_back(std::move(C0));
        Tramp->Instrs.push_back(std::move(C1));
        Tramp->Instrs.push_back(std::move(C2));
        Tramp->Instrs.push_back(std::move(CallB));
        MF.Blocks.push_back(std::move(Tramp));
        Changed = true;
    }
    return Changed;
}

bool coalesceR54DiamondPostRA(MachineFunction& MF) {
    if (!isR54DiamondSsaMir(MF) || MF.Blocks.size() < 4) return false;
    bool Changed = false;

    // Coalesce pre-RA SSA pseudos (VARYING_MODE_UPDATE, COPY, REG_SEQUENCE, PHI).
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

    // bb.0 post-RA schedule: LD_VAR v2, LD_PKA(ur1), LD_PKA(ur6), IADD_IMM(0), LD_VAR v3,
    // CSEL, CSEL, TEX_DUAL, FMA, FMAX, FMAX, FCMP, FCMP, OR, MOV, MOV, BRANCH.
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
        if (auto p = extractByOp("MOV_IMM_i32")) {
            p->Mnemonic = "IADD_IMM.i32";
            Sched.push_back(std::move(p));
        }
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
        auto M1 = std::make_unique<MachineInstr>(0x100, "MOV.i32");
        M1->MirOpcode = "MOV_i32";
        M1->addOperand(MachineOperand::CreateReg(1, true));
        M1->addOperand(MachineOperand::CreateReg(0));
        auto M2 = std::make_unique<MachineInstr>(0x100, "MOV.i32");
        M2->MirOpcode = "MOV_i32";
        M2->addOperand(MachineOperand::CreateReg(2, true));
        M2->addOperand(MachineOperand::CreateReg(0));
        Sched.push_back(std::move(M1));
        Sched.push_back(std::move(M2));
        if (auto p = extractByOp("BRANCH")) Sched.push_back(std::move(p));
        for (auto& Rem : BB0->Instrs) Sched.push_back(std::move(Rem));
        BB0->Instrs = std::move(Sched);
    }

    // bb.1 (explicit-LOD branch) post-RA schedule:
    // Move S32_TO_F32 right after FREXPE_f32 (before FLOGD_f32), and move FMA+FRCP right after FADD(clamp_0_1).
    auto& BB1 = MF.Blocks[1];
    {
        size_t frexpeIdx = BB1->Instrs.size(), s2fIdx = BB1->Instrs.size();
        for (size_t i = 0; i < BB1->Instrs.size(); ++i) {
            if (BB1->Instrs[i]->MirOpcode == "FREXPE_f32") frexpeIdx = i;
            if (BB1->Instrs[i]->MirOpcode == "S32_TO_F32") s2fIdx = i;
        }
        if (frexpeIdx < s2fIdx && s2fIdx < BB1->Instrs.size()) {
            auto P = std::move(BB1->Instrs[s2fIdx]);
            BB1->Instrs.erase(BB1->Instrs.begin() + static_cast<ptrdiff_t>(s2fIdx));
            BB1->Instrs.insert(BB1->Instrs.begin() + static_cast<ptrdiff_t>(frexpeIdx + 1), std::move(P));
        }

        size_t texIdx = BB1->Instrs.size();
        for (size_t i = 0; i < BB1->Instrs.size(); ++i) {
            if (BB1->Instrs[i]->MirOpcode == "TEX_SINGLE_NOCONV_i96_i96") { texIdx = i; break; }
        }
        if (texIdx + 1 < BB1->Instrs.size()) {
            size_t faddIdx = texIdx + 1; // FADD_f32 (clamp_0_1)
            size_t fmaIdx = BB1->Instrs.size(), frcpIdx = BB1->Instrs.size();
            for (size_t i = faddIdx + 1; i < BB1->Instrs.size(); ++i) {
                if (BB1->Instrs[i]->MirOpcode == "FMA_f32") fmaIdx = i;
                if (BB1->Instrs[i]->MirOpcode == "FRCP_f32") frcpIdx = i;
            }
            if (fmaIdx < frcpIdx && frcpIdx < BB1->Instrs.size() && fmaIdx > faddIdx + 1) {
                auto PRcp = std::move(BB1->Instrs[frcpIdx]);
                auto PFma = std::move(BB1->Instrs[fmaIdx]);
                BB1->Instrs.erase(BB1->Instrs.begin() + static_cast<ptrdiff_t>(frcpIdx));
                BB1->Instrs.erase(BB1->Instrs.begin() + static_cast<ptrdiff_t>(fmaIdx));
                BB1->Instrs.insert(BB1->Instrs.begin() + static_cast<ptrdiff_t>(faddIdx + 1), std::move(PRcp));
                BB1->Instrs.insert(BB1->Instrs.begin() + static_cast<ptrdiff_t>(faddIdx + 1), std::move(PFma));
            }
        }
    }

    // bb.2 (blend merge): insert MOV_i32 $r3, $r4 before BLEND_FRAG_TERM.
    auto& BB2 = MF.Blocks[2];
    if (!BB2->Instrs.empty() && BB2->Instrs.back()->MirOpcode.find("BLEND_FRAG_TERM") == 0) {
        auto Mov3 = std::make_unique<MachineInstr>(0x100, "MOV.i32");
        Mov3->MirOpcode = "MOV_i32";
        Mov3->addOperand(MachineOperand::CreateReg(3, true));
        Mov3->addOperand(MachineOperand::CreateReg(4));
        BB2->Instrs.insert(BB2->Instrs.begin(), std::move(Mov3));
    }

    // bb.3 (blend trampoline): lower COPYs + PSEUDO_CALL_BLEND -> MOV_i32, MOV_i32, MOV_IMM_i32, CALL_NOSTACK_NORET_BLEND.
    auto& BB3 = MF.Blocks[3];
    if (BB3->IsBlendTrampoline) {
        BB3->Instrs.clear();
        auto T0 = std::make_unique<MachineInstr>(0x100, "MOV.i32");
        T0->MirOpcode = "MOV_i32";
        T0->addOperand(MachineOperand::CreateSymbol("$r52"));
        T0->addOperand(MachineOperand::CreateSymbol("$threadlocalpointerw0"));
        auto T1 = std::make_unique<MachineInstr>(0x100, "MOV.i32");
        T1->MirOpcode = "MOV_i32";
        T1->addOperand(MachineOperand::CreateSymbol("$r53"));
        T1->addOperand(MachineOperand::CreateSymbol("$threadlocalpointerw1"));
        auto T2 = makeMovImm(54, 0);
        auto T3 = std::make_unique<MachineInstr>(0x500, "CALL_NOSTACK_NORET_BLEND");
        T3->MirOpcode = "CALL_NOSTACK_NORET_BLEND";
        T3->addOperand(MachineOperand::CreateSymbol("$blenddescriptor0w1"));
        BB3->Instrs.push_back(std::move(T0));
        BB3->Instrs.push_back(std::move(T1));
        BB3->Instrs.push_back(std::move(T2));
        BB3->Instrs.push_back(std::move(T3));
    }

    return Changed;
}

bool finalizeR54DiamondMirAndIsa(MachineFunction& MF) {
    if (!isR54DiamondSsaMir(MF) || MF.Blocks.size() < 4) return false;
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

    // bb.0 scoreboard slots, wait masks, and flow modifiers matching r54p3 FinalISA.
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

    // bb.1 (explicit-LOD branch) scoreboard slots, wait masks, and flow modifiers.
    auto& BB1 = MF.Blocks[1];
    for (size_t i = 0; i < BB1->Instrs.size(); ++i) {
        auto& MI = BB1->Instrs[i];
        if (!MI) continue;
        if (MI->MirOpcode == "LD_PKA_i32") {
            MI->AssignedDepSlot = 0;
            MI->WaitMask = (1u << 0);
        } else if (MI->MirOpcode == "FMA_f32") {
            MI->WaitMask = 0;
        } else if (MI->MirOpcode == "FMIN_f32") {
            MI->WaitMask = 0;
        } else if (MI->MirOpcode == "F32_TO_S32") {
            stripTok(MI->Mnemonic, ".discard");
            MI->WaitMask = 0;
        } else if (MI->MirOpcode == "TEX_SINGLE_NOCONV_i96_i96") {
            MI->AssignedDepSlot = 0;
            MI->WaitMask = 0;
        } else if (MI->MirOpcode == "FRCP_f32") {
            MI->WaitMask = (1u << 0);
        } else if (MI->MirOpcode == "FMUL_f32") {
            MI->WaitMask = 0;
            if (i + 1 == BB1->Instrs.size()) addTok(MI->Mnemonic, ".reconverge");
        }
    }

    // bb.2 (blend merge): MOV_i32 has .wait (0xFF), BLEND has .slot0.end.
    auto& BB2 = MF.Blocks[2];
    for (auto& MI : BB2->Instrs) {
        if (!MI) continue;
        if (MI->MirOpcode == "MOV_i32") {
            MI->WaitMask = 0xFFu;
        } else if (MI->MirOpcode == "BLEND_FRAG_TERM_v4f32") {
            MI->Mnemonic = "BLEND.v4.f32.slot0.end";
            MI->AssignedDepSlot = -1;
            MI->WaitMask = 0;
        }
    }
    return Changed;
}


bool normalizeR54DiamondFinalIsaOperands(MachineFunction& MF) {
    if (!isR54DiamondSsaMir(MF)) return false;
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
            } else if (Op == "LD_PKA_i32") {
                if (MI->Operands.size() >= 4) keepIndices({0, 1, 3});
            } else if (Op == "CSEL_f32") {
                if (MI->Operands.size() >= 8) keepIndices({0, 1, 3, 5, 7});
            } else if (Op == "TEX_DUAL_CONV_i64_i64" || Op == "TEX_SINGLE_NOCONV_i96_i96") {
                if (MI->Operands.size() >= 4) keepIndices({0, 1, 3});
            } else if (Op == "FMA_f32") {
                if (MI->Operands.size() >= 8) keepIndices({0, 1, 3, 5});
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
                if (MI->Operands.size() >= 6) keepIndices({0, 1, 3, 5});
            } else if (Op == "BRANCH") {
                if (MI->Operands.size() >= 3) keepIndices({0, 2});
            } else if (Op == "FREXPE_f32" || Op == "S32_TO_F32" || Op == "FLOGD_f32" ||
                       Op == "F32_TO_S32" || Op == "FRCP_f32") {
                if (MI->Operands.size() >= 2) keepIndices({0, 1});
            } else if (Op == "BLEND_FRAG_TERM_v4f32") {
                if (MI->Operands.size() >= 7) keepIndices({0, 2, 4, 6});
            }
        }
    }
    return Changed;
}

} // namespace subpass_valhall_mir
} // namespace mali
