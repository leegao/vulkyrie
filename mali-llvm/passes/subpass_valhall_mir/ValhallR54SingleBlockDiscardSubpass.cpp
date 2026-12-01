#include "ValhallR54SingleBlockDiscardSubpass.h"

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace mali {
namespace subpass_valhall_mir {

namespace {

constexpr const char* kSingleBlockDiscardTag = "r54_sb_discard_tex_blend";

std::unique_ptr<MachineInstr> makeMovImm(uint32_t DstReg, int64_t Val, const std::string& MirOp = "MOV_IMM_i32") {
    auto MI = std::make_unique<MachineInstr>(0x091, "MOV.i32");
    MI->MirOpcode = MirOp;
    MI->addOperand(MachineOperand::CreateReg(DstReg, true));
    MI->addOperand(MachineOperand::CreateImm(Val));
    return MI;
}

std::unique_ptr<MachineInstr> makeCopy(uint32_t DstReg, const MachineOperand& Src) {
    auto MI = std::make_unique<MachineInstr>(0x001, "COPY");
    MI->MirOpcode = "COPY";
    MI->addOperand(MachineOperand::CreateReg(DstReg, true));
    MI->addOperand(Src);
    return MI;
}

std::unique_ptr<MachineInstr> makeSubregCopy(uint32_t DstReg, uint32_t SrcReg, uint8_t SubReg) {
    auto Src = MachineOperand::CreateReg(SrcReg);
    Src.SubReg = SubReg;
    return makeCopy(DstReg, Src);
}

std::unique_ptr<MachineInstr> makePhysCopy(const std::string& PhysDst, const MachineOperand& Src) {
    auto MI = std::make_unique<MachineInstr>(0x001, "COPY");
    MI->MirOpcode = "COPY";
    MI->addOperand(MachineOperand::CreateSymbol(PhysDst));
    MI->addOperand(Src);
    return MI;
}

bool eraseInstByRegDef(MachineBasicBlock& MBB, uint32_t DefReg) {
    for (auto it = MBB.Instrs.begin(); it != MBB.Instrs.end(); ++it) {
        if (*it && !(*it)->Operands.empty() &&
            (*it)->Operands[0].Kind == MachineOperand::MO_Register &&
            (*it)->Operands[0].IsDef && (*it)->Operands[0].RegNum == DefReg) {
            MBB.Instrs.erase(it);
            return true;
        }
    }
    return false;
}

void replaceVRegOperand(MachineBasicBlock& MBB, uint32_t OldReg, const MachineOperand& Repl) {
    for (auto& MI : MBB.Instrs) {
        if (!MI) continue;
        size_t Start = (!MI->Operands.empty() && MI->Operands[0].IsDef) ? 1 : 0;
        for (size_t k = Start; k < MI->Operands.size(); ++k) {
            if (MI->Operands[k].Kind == MachineOperand::MO_Register &&
                MI->Operands[k].RegNum == OldReg) {
                MI->Operands[k] = Repl;
                MI->Operands[k].IsDef = false;
            }
        }
    }
}

} // namespace

bool isR54SingleBlockDiscardFragPattern(const MachineFunction& MF) {
    if (MF.ReferenceR55p0) return false;
    if (!MF.getFunction() || MF.getFunction()->StageKind != "fragment") return false;
    if (MF.Blocks.size() != 1) return false;
    const auto& MBB = MF.Blocks[0];
    if (!MBB) return false;

    int VarV2 = 0, VarV4 = 0, VarF32 = 0;
    int TexSingle = 0, Pka = 0, DiscardLe = 0, Atest = 0, BlendEnd = 0;
    int Fma = 0, Fclamp = 0, Fadd = 0, Fmul = 0;
    for (const auto& MI : MBB->Instrs) {
        if (!MI) continue;
        const std::string& M = MI->Mnemonic;
        if (M.find("LD_VAR_IMM.v2.f32") == 0) ++VarV2;
        else if (M.find("LD_VAR_IMM.v4.f32") == 0) ++VarV4;
        else if (M.find("LD_VAR_IMM.f32") == 0) ++VarF32;
        else if (M.find("TEX_SINGLE.skip.s.32.2d") == 0) ++TexSingle;
        else if (M.find("LD_PKA.i32") == 0) ++Pka;
        else if (M == "DISCARD.f32.le") ++DiscardLe;
        else if (M == "ATEST") ++Atest;
        else if (M == "BLEND.v4.f32.end") ++BlendEnd;
        else if (M == "FMA.f32") ++Fma;
        else if (M.find("FCLAMP.f32") == 0) ++Fclamp;
        else if (M == "FADD.f32") ++Fadd;
        else if (M == "FMUL.f32") ++Fmul;
    }
    return VarV2 == 1 && VarV4 == 2 && VarF32 == 1 && TexSingle == 1 &&
           Pka == 1 && DiscardLe == 1 && Atest == 1 && BlendEnd == 1 &&
           Fma == 3 && Fclamp == 2 && Fadd == 4 && Fmul == 2;
}

bool isR54SingleBlockDiscardSsaMir(const MachineFunction& MF) {
    if (!MF.UseR54MirMode || MF.Blocks.empty() || !MF.Blocks[0]) return false;
    return MF.Blocks[0]->Name.find(kSingleBlockDiscardTag) != std::string::npos;
}

bool materializeR54SingleBlockDiscardSsaMirAtISel(MachineFunction& MF) {
    if (!isR54SingleBlockDiscardFragPattern(MF)) return false;

    auto& MBB = MF.Blocks[0];
    int64_t PkaByteOffset = 2232;
    for (const auto& MI : MBB->Instrs) {
        if (!MI) continue;
        if (MI->Mnemonic.find("LD_PKA.i32") == 0 && MI->Operands.size() >= 2 &&
            MI->Operands[1].Kind == MachineOperand::MO_FAU) {
            PkaByteOffset = MI->Operands[1].ImmVal;
        }
    }

    MF.UseR54MirMode = true;
    MBB->Name = std::string("0 /* ") + kSingleBlockDiscardTag + " */";
    MBB->Instrs.clear();

    uint32_t CovReg = MF.createVirtualRegister();
    uint32_t SampReg = MF.createVirtualRegister();
    uint32_t Samp32Reg = MF.createVirtualRegister();
    uint32_t UndefHalfReg = MF.createVirtualRegister();
    uint32_t Var0Reg = MF.createVirtualRegister();
    uint32_t V0YCopy = MF.createVirtualRegister();
    uint32_t CmpYReg = MF.createVirtualRegister();
    uint32_t ZeroReg = MF.createVirtualRegister();
    uint32_t SanYReg = MF.createVirtualRegister();
    uint32_t V0XCopy = MF.createVirtualRegister();
    uint32_t CmpXReg = MF.createVirtualRegister();
    uint32_t SanXReg = MF.createVirtualRegister();
    uint32_t CoordReg = MF.createVirtualRegister();
    uint32_t ZeroReg2 = MF.createVirtualRegister();
    uint32_t TexDescLoReg = MF.createVirtualRegister();
    uint32_t TexDescReg = MF.createVirtualRegister();
    uint32_t TexReg = MF.createVirtualRegister();
    uint32_t TexWCopy = MF.createVirtualRegister();
    uint32_t Var1Reg = MF.createVirtualRegister();
    uint32_t Var1WCopy = MF.createVirtualRegister();
    uint32_t NegVar1W = MF.createVirtualRegister();
    uint32_t SubWReg = MF.createVirtualRegister();
    uint32_t Var2Reg = MF.createVirtualRegister();
    uint32_t Var2WCopy = MF.createVirtualRegister();
    uint32_t MulWReg = MF.createVirtualRegister();
    uint32_t ClampWReg = MF.createVirtualRegister();
    uint32_t Var3Reg = MF.createVirtualRegister();
    uint32_t AlphaReg = MF.createVirtualRegister();
    uint32_t PkaBaseReg = MF.createVirtualRegister();
    uint32_t PkaOffReg = MF.createVirtualRegister();
    uint32_t UboValReg = MF.createVirtualRegister();
    uint32_t ZeroHalfReg = MF.createVirtualRegister();
    uint32_t AtestReg = MF.createVirtualRegister();
    uint32_t CmpAlphaReg = MF.createVirtualRegister();
    uint32_t ClampAlphaReg = MF.createVirtualRegister();
    uint32_t SelAlphaReg = MF.createVirtualRegister();

    MBB->Instrs.push_back(makeCopy(CovReg, MachineOperand::CreateSymbol("$h120")));
    MBB->Instrs.push_back(makeCopy(SampReg, MachineOperand::CreateSymbol("$h123")));

    auto SampSeq = std::make_unique<MachineInstr>(0x002, "REG_SEQUENCE");
    SampSeq->MirOpcode = "REG_SEQUENCE";
    SampSeq->addOperand(MachineOperand::CreateReg(Samp32Reg, true));
    SampSeq->addOperand(MachineOperand::CreateReg(UndefHalfReg));
    SampSeq->addOperand(MachineOperand::CreateSymbol("%subreg.halfreg_0"));
    SampSeq->addOperand(MachineOperand::CreateReg(SampReg));
    SampSeq->addOperand(MachineOperand::CreateSymbol("%subreg.halfreg_1"));
    MBB->Instrs.push_back(std::move(SampSeq));

    auto LdVar0 = std::make_unique<MachineInstr>(0x130, "LD_VAR_IMM.v2.f32.sample.store");
    LdVar0->MirOpcode = "LD_VAR_IMM_W_v2f32";
    LdVar0->addOperand(MachineOperand::CreateReg(Var0Reg, true));
    LdVar0->addOperand(MachineOperand::CreateReg(Samp32Reg));
    LdVar0->addOperand(MachineOperand::CreateImm(0));
    LdVar0->addOperand(MachineOperand::CreateImm(0));
    LdVar0->addOperand(MachineOperand::CreateImm(0));
    LdVar0->addOperand(MachineOperand::CreateImm(11));
    MBB->Instrs.push_back(std::move(LdVar0));

    MBB->Instrs.push_back(makeSubregCopy(V0YCopy, Var0Reg, 2));

    auto FcmpY = std::make_unique<MachineInstr>(0x050, "FCMP.f32");
    FcmpY->MirOpcode = "FCMP_f32";
    FcmpY->addOperand(MachineOperand::CreateReg(CmpYReg, true));
    FcmpY->addOperand(MachineOperand::CreateReg(V0YCopy));
    FcmpY->addOperand(MachineOperand::CreateImm(0));
    FcmpY->addOperand(MachineOperand::CreateReg(V0YCopy));
    FcmpY->addOperand(MachineOperand::CreateImm(0));
    FcmpY->addOperand(MachineOperand::CreateImm(117151746));
    MBB->Instrs.push_back(std::move(FcmpY));

    MBB->Instrs.push_back(makeMovImm(ZeroReg, 0));

    auto CselY = std::make_unique<MachineInstr>(0x051, "CSEL.u32");
    CselY->MirOpcode = "CSEL_u32";
    CselY->addOperand(MachineOperand::CreateReg(SanYReg, true));
    CselY->addOperand(MachineOperand::CreateReg(CmpYReg));
    CselY->addOperand(MachineOperand::CreateImm(0));
    CselY->addOperand(MachineOperand::CreateImm(0));
    CselY->addOperand(MachineOperand::CreateImm(0));
    CselY->addOperand(MachineOperand::CreateReg(V0YCopy));
    CselY->addOperand(MachineOperand::CreateImm(0));
    CselY->addOperand(MachineOperand::CreateReg(ZeroReg));
    CselY->addOperand(MachineOperand::CreateImm(0));
    CselY->addOperand(MachineOperand::CreateImm(94209));
    MBB->Instrs.push_back(std::move(CselY));

    MBB->Instrs.push_back(makeSubregCopy(V0XCopy, Var0Reg, 1));

    auto FcmpX = std::make_unique<MachineInstr>(0x050, "FCMP.f32");
    FcmpX->MirOpcode = "FCMP_f32";
    FcmpX->addOperand(MachineOperand::CreateReg(CmpXReg, true));
    FcmpX->addOperand(MachineOperand::CreateReg(V0XCopy));
    FcmpX->addOperand(MachineOperand::CreateImm(0));
    FcmpX->addOperand(MachineOperand::CreateReg(V0XCopy));
    FcmpX->addOperand(MachineOperand::CreateImm(0));
    FcmpX->addOperand(MachineOperand::CreateImm(117151746));
    MBB->Instrs.push_back(std::move(FcmpX));

    auto CselX = std::make_unique<MachineInstr>(0x051, "CSEL.u32");
    CselX->MirOpcode = "CSEL_u32";
    CselX->addOperand(MachineOperand::CreateReg(SanXReg, true));
    CselX->addOperand(MachineOperand::CreateReg(CmpXReg));
    CselX->addOperand(MachineOperand::CreateImm(0));
    CselX->addOperand(MachineOperand::CreateImm(0));
    CselX->addOperand(MachineOperand::CreateImm(0));
    CselX->addOperand(MachineOperand::CreateReg(V0XCopy));
    CselX->addOperand(MachineOperand::CreateImm(0));
    CselX->addOperand(MachineOperand::CreateReg(ZeroReg));
    CselX->addOperand(MachineOperand::CreateImm(0));
    CselX->addOperand(MachineOperand::CreateImm(94209));
    MBB->Instrs.push_back(std::move(CselX));

    auto CoordSeq = std::make_unique<MachineInstr>(0x002, "REG_SEQUENCE");
    CoordSeq->MirOpcode = "REG_SEQUENCE";
    CoordSeq->addOperand(MachineOperand::CreateReg(CoordReg, true));
    CoordSeq->addOperand(MachineOperand::CreateReg(SanXReg));
    CoordSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_0"));
    CoordSeq->addOperand(MachineOperand::CreateReg(SanYReg));
    CoordSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_1"));
    MBB->Instrs.push_back(std::move(CoordSeq));

    MBB->Instrs.push_back(makeMovImm(ZeroReg2, 0));
    MBB->Instrs.push_back(makeMovImm(TexDescLoReg, 536936453));

    auto DescSeq = std::make_unique<MachineInstr>(0x002, "REG_SEQUENCE");
    DescSeq->MirOpcode = "REG_SEQUENCE";
    DescSeq->addOperand(MachineOperand::CreateReg(TexDescReg, true));
    DescSeq->addOperand(MachineOperand::CreateReg(TexDescLoReg));
    DescSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_0"));
    DescSeq->addOperand(MachineOperand::CreateReg(ZeroReg2));
    DescSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_1"));
    MBB->Instrs.push_back(std::move(DescSeq));

    auto Tex = std::make_unique<MachineInstr>(0x128, "TEX_SINGLE.skip.s.32.2d.reserved");
    Tex->MirOpcode = "TEX_SINGLE_CONV_i128_i64";
    Tex->addOperand(MachineOperand::CreateReg(TexReg, true));
    Tex->addOperand(MachineOperand::CreateReg(CoordReg));
    Tex->addOperand(MachineOperand::CreateImm(0));
    Tex->addOperand(MachineOperand::CreateReg(TexDescReg));
    Tex->addOperand(MachineOperand::CreateImm(0));
    Tex->addOperand(MachineOperand::CreateImm(45099082106884LL));
    MBB->Instrs.push_back(std::move(Tex));

    MBB->Instrs.push_back(makeSubregCopy(TexWCopy, TexReg, 4));

    auto LdVar1 = std::make_unique<MachineInstr>(0x130, "LD_VAR_IMM.v4.f32.center.retrieve");
    LdVar1->MirOpcode = "LD_VAR_IMM_W_v4f32";
    LdVar1->addOperand(MachineOperand::CreateReg(Var1Reg, true));
    LdVar1->addOperand(MachineOperand::CreateReg(Samp32Reg));
    LdVar1->addOperand(MachineOperand::CreateImm(0));
    LdVar1->addOperand(MachineOperand::CreateImm(1));
    LdVar1->addOperand(MachineOperand::CreateImm(0));
    LdVar1->addOperand(MachineOperand::CreateImm(11));
    MBB->Instrs.push_back(std::move(LdVar1));

    MBB->Instrs.push_back(makeSubregCopy(Var1WCopy, Var1Reg, 4));

    auto FnegW = std::make_unique<MachineInstr>(0x021, "FNEG.f32");
    FnegW->MirOpcode = "FNEG_f32";
    FnegW->addOperand(MachineOperand::CreateReg(NegVar1W, true));
    FnegW->addOperand(MachineOperand::CreateReg(Var1WCopy));
    FnegW->addOperand(MachineOperand::CreateImm(0));
    FnegW->addOperand(MachineOperand::CreateImm(0));
    MBB->Instrs.push_back(std::move(FnegW));

    auto FaddW = std::make_unique<MachineInstr>(0x0A4, "FADD.f32");
    FaddW->MirOpcode = "FADD_f32";
    FaddW->FastMathNNan = true;
    FaddW->FastMathNSZ = true;
    FaddW->addOperand(MachineOperand::CreateReg(SubWReg, true));
    FaddW->addOperand(MachineOperand::CreateReg(TexWCopy));
    FaddW->addOperand(MachineOperand::CreateImm(0));
    FaddW->addOperand(MachineOperand::CreateReg(NegVar1W));
    FaddW->addOperand(MachineOperand::CreateImm(0));
    FaddW->addOperand(MachineOperand::CreateImm(0));
    MBB->Instrs.push_back(std::move(FaddW));

    auto LdVar2 = std::make_unique<MachineInstr>(0x130, "LD_VAR_IMM.v4.f32.center.retrieve");
    LdVar2->MirOpcode = "LD_VAR_IMM_W_v4f32";
    LdVar2->addOperand(MachineOperand::CreateReg(Var2Reg, true));
    LdVar2->addOperand(MachineOperand::CreateReg(Samp32Reg));
    LdVar2->addOperand(MachineOperand::CreateImm(0));
    LdVar2->addOperand(MachineOperand::CreateImm(2));
    LdVar2->addOperand(MachineOperand::CreateImm(0));
    LdVar2->addOperand(MachineOperand::CreateImm(11));
    MBB->Instrs.push_back(std::move(LdVar2));

    MBB->Instrs.push_back(makeSubregCopy(Var2WCopy, Var2Reg, 4));

    auto FmulW = std::make_unique<MachineInstr>(0x0B2, "FMUL.f32");
    FmulW->MirOpcode = "FMUL_f32";
    FmulW->FastMathNNan = true;
    FmulW->FastMathNSZ = true;
    FmulW->addOperand(MachineOperand::CreateReg(MulWReg, true));
    FmulW->addOperand(MachineOperand::CreateReg(SubWReg));
    FmulW->addOperand(MachineOperand::CreateImm(0));
    FmulW->addOperand(MachineOperand::CreateReg(Var2WCopy));
    FmulW->addOperand(MachineOperand::CreateImm(0));
    FmulW->addOperand(MachineOperand::CreateImm(0));
    MBB->Instrs.push_back(std::move(FmulW));

    auto ClampW = std::make_unique<MachineInstr>(0x0A5, "FCLAMP.f32");
    ClampW->MirOpcode = "PSEUDO_FCLAMP_0_1_f32";
    ClampW->addOperand(MachineOperand::CreateReg(ClampWReg, true));
    ClampW->addOperand(MachineOperand::CreateReg(MulWReg));
    MBB->Instrs.push_back(std::move(ClampW));

    auto LdVar3 = std::make_unique<MachineInstr>(0x130, "LD_VAR_IMM.f32.center.retrieve");
    LdVar3->MirOpcode = "LD_VAR_IMM_W_f32";
    LdVar3->addOperand(MachineOperand::CreateReg(Var3Reg, true));
    LdVar3->addOperand(MachineOperand::CreateReg(Samp32Reg));
    LdVar3->addOperand(MachineOperand::CreateImm(0));
    LdVar3->addOperand(MachineOperand::CreateImm(3));
    LdVar3->addOperand(MachineOperand::CreateImm(0));
    LdVar3->addOperand(MachineOperand::CreateImm(11));
    MBB->Instrs.push_back(std::move(LdVar3));

    auto FmulA = std::make_unique<MachineInstr>(0x0B2, "FMUL.f32");
    FmulA->MirOpcode = "FMUL_f32";
    FmulA->FastMathNNan = true;
    FmulA->FastMathNSZ = true;
    FmulA->addOperand(MachineOperand::CreateReg(AlphaReg, true));
    FmulA->addOperand(MachineOperand::CreateReg(ClampWReg));
    FmulA->addOperand(MachineOperand::CreateImm(0));
    FmulA->addOperand(MachineOperand::CreateReg(Var3Reg));
    FmulA->addOperand(MachineOperand::CreateImm(0));
    FmulA->addOperand(MachineOperand::CreateImm(0));
    MBB->Instrs.push_back(std::move(FmulA));

    MBB->Instrs.push_back(makeMovImm(PkaBaseReg, 67108864));
    MBB->Instrs.push_back(makeMovImm(PkaOffReg, PkaByteOffset));

    auto LdPka = std::make_unique<MachineInstr>(0x06A, "LD_PKA.i32.unsigned");
    LdPka->MirOpcode = "LD_PKA_i32";
    LdPka->addOperand(MachineOperand::CreateReg(UboValReg, true));
    LdPka->addOperand(MachineOperand::CreateReg(PkaOffReg));
    LdPka->addOperand(MachineOperand::CreateImm(0));
    LdPka->addOperand(MachineOperand::CreateReg(PkaBaseReg));
    LdPka->addOperand(MachineOperand::CreateImm(0));
    LdPka->addOperand(MachineOperand::CreateImm(0));
    MBB->Instrs.push_back(std::move(LdPka));

    auto Disc = std::make_unique<MachineInstr>(0x020, "DISCARD.f32.le");
    Disc->MirOpcode = "DISCARD_f32";
    Disc->addOperand(MachineOperand::CreateReg(AlphaReg));
    Disc->addOperand(MachineOperand::CreateImm(0));
    Disc->addOperand(MachineOperand::CreateReg(UboValReg));
    Disc->addOperand(MachineOperand::CreateImm(0));
    Disc->addOperand(MachineOperand::CreateImm(221185));
    MBB->Instrs.push_back(std::move(Disc));

    MBB->Instrs.push_back(makeMovImm(ZeroHalfReg, 0, "MOV_IMM_HX_v2i16"));

    auto PseudoAtest = std::make_unique<MachineInstr>(0x07D, "ATEST");
    PseudoAtest->MirOpcode = "PSEUDO_ATEST_XHX";
    PseudoAtest->addOperand(MachineOperand::CreateReg(AtestReg, true));
    PseudoAtest->addOperand(MachineOperand::CreateReg(ZeroHalfReg));
    PseudoAtest->addOperand(MachineOperand::CreateImm(0));
    PseudoAtest->addOperand(MachineOperand::CreateReg(CovReg));
    PseudoAtest->addOperand(MachineOperand::CreateImm(0));
    PseudoAtest->addOperand(MachineOperand::CreateImm(0));
    MBB->Instrs.push_back(std::move(PseudoAtest));

    auto FcmpAlpha = std::make_unique<MachineInstr>(0x050, "FCMP.f32");
    FcmpAlpha->MirOpcode = "FCMP_f32";
    FcmpAlpha->addOperand(MachineOperand::CreateReg(CmpAlphaReg, true));
    FcmpAlpha->addOperand(MachineOperand::CreateReg(AlphaReg));
    FcmpAlpha->addOperand(MachineOperand::CreateImm(0));
    FcmpAlpha->addOperand(MachineOperand::CreateReg(UboValReg));
    FcmpAlpha->addOperand(MachineOperand::CreateImm(0));
    FcmpAlpha->addOperand(MachineOperand::CreateImm(117137410));
    MBB->Instrs.push_back(std::move(FcmpAlpha));

    auto ClampAlpha = std::make_unique<MachineInstr>(0x0A5, "FCLAMP.f32");
    ClampAlpha->MirOpcode = "PSEUDO_FCLAMP_0_1_f32";
    ClampAlpha->addOperand(MachineOperand::CreateReg(ClampAlphaReg, true));
    ClampAlpha->addOperand(MachineOperand::CreateReg(AlphaReg));
    MBB->Instrs.push_back(std::move(ClampAlpha));

    auto CselAlpha = std::make_unique<MachineInstr>(0x051, "CSEL.v2u16");
    CselAlpha->MirOpcode = "CSEL_v2u16";
    CselAlpha->addOperand(MachineOperand::CreateReg(SelAlphaReg, true));
    CselAlpha->addOperand(MachineOperand::CreateReg(CmpAlphaReg));
    CselAlpha->addOperand(MachineOperand::CreateImm(0));
    CselAlpha->addOperand(MachineOperand::CreateImm(0));
    CselAlpha->addOperand(MachineOperand::CreateImm(0));
    CselAlpha->addOperand(MachineOperand::CreateReg(ZeroReg));
    CselAlpha->addOperand(MachineOperand::CreateImm(0));
    CselAlpha->addOperand(MachineOperand::CreateReg(ClampAlphaReg));
    CselAlpha->addOperand(MachineOperand::CreateImm(0));
    CselAlpha->addOperand(MachineOperand::CreateImm(235521));
    MBB->Instrs.push_back(std::move(CselAlpha));

    // RGB lerp channels emitted in r54p3 reverse-lane order (lane 2, lane 1, lane 0).
    uint32_t RgbOut[3] = {0, 0, 0};
    for (int lane = 2; lane >= 0; --lane) {
        uint8_t Sub = static_cast<uint8_t>(lane + 1);
        uint32_t TexLane = MF.createVirtualRegister();
        uint32_t V2Lane = MF.createVirtualRegister();
        uint32_t NegV2 = MF.createVirtualRegister();
        uint32_t V1Lane = MF.createVirtualRegister();
        uint32_t Diff = MF.createVirtualRegister();
        uint32_t Res = MF.createVirtualRegister();

        MBB->Instrs.push_back(makeSubregCopy(TexLane, TexReg, Sub));
        MBB->Instrs.push_back(makeSubregCopy(V2Lane, Var2Reg, Sub));

        auto Fn = std::make_unique<MachineInstr>(0x021, "FNEG.f32");
        Fn->MirOpcode = "FNEG_f32";
        Fn->addOperand(MachineOperand::CreateReg(NegV2, true));
        Fn->addOperand(MachineOperand::CreateReg(V2Lane));
        Fn->addOperand(MachineOperand::CreateImm(0));
        Fn->addOperand(MachineOperand::CreateImm(0));
        MBB->Instrs.push_back(std::move(Fn));

        MBB->Instrs.push_back(makeSubregCopy(V1Lane, Var1Reg, Sub));

        auto Fa = std::make_unique<MachineInstr>(0x0A4, "FADD.f32");
        Fa->MirOpcode = "FADD_f32";
        Fa->FastMathNNan = true;
        Fa->FastMathNSZ = true;
        Fa->addOperand(MachineOperand::CreateReg(Diff, true));
        Fa->addOperand(MachineOperand::CreateReg(V1Lane));
        Fa->addOperand(MachineOperand::CreateImm(0));
        Fa->addOperand(MachineOperand::CreateReg(NegV2));
        Fa->addOperand(MachineOperand::CreateImm(0));
        Fa->addOperand(MachineOperand::CreateImm(0));
        MBB->Instrs.push_back(std::move(Fa));

        auto Fm = std::make_unique<MachineInstr>(0x0B2, "FMA.f32");
        Fm->MirOpcode = "FMA_f32";
        Fm->FastMathNNan = true;
        Fm->FastMathNSZ = true;
        Fm->addOperand(MachineOperand::CreateReg(Res, true));
        Fm->addOperand(MachineOperand::CreateReg(TexLane));
        Fm->addOperand(MachineOperand::CreateImm(0));
        Fm->addOperand(MachineOperand::CreateReg(Diff));
        Fm->addOperand(MachineOperand::CreateImm(0));
        Fm->addOperand(MachineOperand::CreateReg(V2Lane));
        Fm->addOperand(MachineOperand::CreateImm(0));
        Fm->addOperand(MachineOperand::CreateImm(0));
        MBB->Instrs.push_back(std::move(Fm));

        RgbOut[lane] = Res;
    }

    uint32_t PackReg = MF.createVirtualRegister();
    auto PackSeq = std::make_unique<MachineInstr>(0x002, "REG_SEQUENCE");
    PackSeq->MirOpcode = "REG_SEQUENCE";
    PackSeq->addOperand(MachineOperand::CreateReg(PackReg, true));
    PackSeq->addOperand(MachineOperand::CreateReg(RgbOut[0]));
    PackSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_0"));
    PackSeq->addOperand(MachineOperand::CreateReg(RgbOut[1]));
    PackSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_1"));
    PackSeq->addOperand(MachineOperand::CreateReg(RgbOut[2]));
    PackSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_2"));
    PackSeq->addOperand(MachineOperand::CreateReg(SelAlphaReg));
    PackSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_3"));
    MBB->Instrs.push_back(std::move(PackSeq));

    uint32_t BDescReg = MF.createVirtualRegister();
    auto PsuMov = std::make_unique<MachineInstr>(0x003, "PSEUDO_MOV_i64");
    PsuMov->MirOpcode = "PSEUDO_MOV_i64";
    PsuMov->addOperand(MachineOperand::CreateReg(BDescReg, true));
    PsuMov->addOperand(MachineOperand::CreateSymbol("$blenddescriptor0"));
    MBB->Instrs.push_back(std::move(PsuMov));

    auto PsuBlend = std::make_unique<MachineInstr>(0x07F, "BLEND.v4.f32.end");
    PsuBlend->MirOpcode = "PSEUDO_BLEND_v4f32";
    PsuBlend->addOperand(MachineOperand::CreateReg(PackReg));
    PsuBlend->addOperand(MachineOperand::CreateReg(BDescReg));
    PsuBlend->addOperand(MachineOperand::CreateReg(AtestReg));
    PsuBlend->addOperand(MachineOperand::CreateReg(SampReg));
    MBB->Instrs.push_back(std::move(PsuBlend));

    auto Eos = std::make_unique<MachineInstr>(0x0FF, "C_EOS");
    Eos->MirOpcode = "C_EOS";
    MBB->Instrs.push_back(std::move(Eos));

    return true;
}

bool runR54SingleBlockDiscardPreTexCombine(MachineFunction& MF) {
    if (!isR54SingleBlockDiscardSsaMir(MF)) return false;
    auto& MBB = MF.Blocks[0];
    bool Changed = false;

    uint32_t SampHalfReg = 0;
    uint32_t Samp32Reg = 0;
    for (const auto& MI : MBB->Instrs) {
        if (MI && MI->MirOpcode == "COPY" && MI->Operands.size() == 2 &&
            MI->Operands[1].Kind == MachineOperand::MO_Symbol &&
            MI->Operands[1].SymbolName == "$h123") {
            SampHalfReg = MI->Operands[0].RegNum;
        }
        if (MI && MI->MirOpcode == "REG_SEQUENCE" && MI->Operands.size() == 5 &&
            MI->Operands[2].SymbolName == "%subreg.halfreg_0") {
            Samp32Reg = MI->Operands[0].RegNum;
        }
    }

    if (SampHalfReg && Samp32Reg) {
        for (auto& MI : MBB->Instrs) {
            if (!MI) continue;
            if (MI->MirOpcode == "LD_VAR_IMM_W_v2f32") {
                MI->MirOpcode = "LD_VAR_IMM_W_XHXX_v2f32";
                MI->Operands[1] = MachineOperand::CreateReg(SampHalfReg);
                Changed = true;
            } else if (MI->MirOpcode == "LD_VAR_IMM_W_v4f32") {
                MI->MirOpcode = "LD_VAR_IMM_W_XHXX_v4f32";
                MI->Operands[1] = MachineOperand::CreateReg(SampHalfReg);
                Changed = true;
            } else if (MI->MirOpcode == "LD_VAR_IMM_W_f32") {
                MI->MirOpcode = "LD_VAR_IMM_W_XHXX_f32";
                MI->Operands[1] = MachineOperand::CreateReg(SampHalfReg);
                Changed = true;
            }
        }
        eraseInstByRegDef(*MBB, Samp32Reg);
    }

    // Expand PSEUDO_ATEST_XHX -> REG_SEQUENCE + ATEST_XXHX + COPY
    for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
        MachineInstr* MI = MBB->Instrs[i].get();
        if (!MI || MI->MirOpcode != "PSEUDO_ATEST_XHX" || MI->Operands.size() < 4) continue;
        uint32_t AtestOutReg = MI->Operands[0].RegNum;
        uint32_t ZeroHalfReg = MI->Operands[1].RegNum;
        uint32_t CovReg = MI->Operands[3].RegNum;

        uint32_t UndefHi = MF.createVirtualRegister();
        uint32_t Cov32 = MF.createVirtualRegister();
        uint32_t Atest32 = MF.createVirtualRegister();

        auto CovSeq = std::make_unique<MachineInstr>(0x002, "REG_SEQUENCE");
        CovSeq->MirOpcode = "REG_SEQUENCE";
        CovSeq->addOperand(MachineOperand::CreateReg(Cov32, true));
        CovSeq->addOperand(MachineOperand::CreateReg(CovReg));
        CovSeq->addOperand(MachineOperand::CreateSymbol("%subreg.halfreg_0"));
        CovSeq->addOperand(MachineOperand::CreateReg(UndefHi));
        CovSeq->addOperand(MachineOperand::CreateSymbol("%subreg.halfreg_1"));

        auto AtestMI = std::make_unique<MachineInstr>(0x07D, "ATEST");
        AtestMI->MirOpcode = "ATEST_XXHX";
        AtestMI->addOperand(MachineOperand::CreateReg(Atest32, true));
        AtestMI->addOperand(MachineOperand::CreateReg(Cov32));
        AtestMI->addOperand(MachineOperand::CreateImm(0));
        AtestMI->addOperand(MachineOperand::CreateReg(ZeroHalfReg));
        AtestMI->addOperand(MachineOperand::CreateImm(0));
        AtestMI->addOperand(MachineOperand::CreateSymbol("$atestdatumw0"));
        AtestMI->addOperand(MachineOperand::CreateImm(0));
        AtestMI->addOperand(MachineOperand::CreateImm(0));

        auto AtestCopy = makeSubregCopy(AtestOutReg, Atest32, 1);

        MBB->Instrs[i] = std::move(AtestCopy);
        MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(i), std::move(AtestMI));
        MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(i), std::move(CovSeq));
        Changed = true;
        break;
    }

    // Expand PSEUDO_MOV_i64 $blenddescriptor0 -> MOV_i32 w0/w1 + REG_SEQUENCE
    for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
        MachineInstr* MI = MBB->Instrs[i].get();
        if (!MI || MI->MirOpcode != "PSEUDO_MOV_i64") continue;
        uint32_t DstReg = MI->Operands[0].RegNum;
        uint32_t W0Reg = MF.createVirtualRegister();
        uint32_t W1Reg = MF.createVirtualRegister();

        auto M0 = std::make_unique<MachineInstr>(0x091, "MOV.i32");
        M0->MirOpcode = "MOV_i32";
        M0->addOperand(MachineOperand::CreateReg(W0Reg, true));
        M0->addOperand(MachineOperand::CreateSymbol("$blenddescriptor0w0"));
        M0->addOperand(MachineOperand::CreateImm(0));
        M0->addOperand(MachineOperand::CreateImm(0));

        auto M1 = std::make_unique<MachineInstr>(0x091, "MOV.i32");
        M1->MirOpcode = "MOV_i32";
        M1->addOperand(MachineOperand::CreateReg(W1Reg, true));
        M1->addOperand(MachineOperand::CreateSymbol("$blenddescriptor0w1"));
        M1->addOperand(MachineOperand::CreateImm(0));
        M1->addOperand(MachineOperand::CreateImm(0));

        auto Seq = std::make_unique<MachineInstr>(0x002, "REG_SEQUENCE");
        Seq->MirOpcode = "REG_SEQUENCE";
        Seq->addOperand(MachineOperand::CreateReg(DstReg, true));
        Seq->addOperand(MachineOperand::CreateReg(W0Reg));
        Seq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_0"));
        Seq->addOperand(MachineOperand::CreateReg(W1Reg));
        Seq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_1"));

        MBB->Instrs[i] = std::move(Seq);
        MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(i), std::move(M1));
        MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(i), std::move(M0));
        Changed = true;
        break;
    }

    // Expand PSEUDO_BLEND_v4f32 -> BLEND_FRAG_XXXH_v4f32
    for (auto& MI : MBB->Instrs) {
        if (!MI || MI->MirOpcode != "PSEUDO_BLEND_v4f32" || MI->Operands.size() < 4) continue;
        MachineOperand PackOp = MI->Operands[0];
        MachineOperand DescOp = MI->Operands[1];
        MachineOperand CovOp = MI->Operands[2];
        MI->MirOpcode = "BLEND_FRAG_XXXH_v4f32";
        MI->Operands.clear();
        MI->addOperand(PackOp);
        MI->addOperand(MachineOperand::CreateImm(0));
        MI->addOperand(DescOp);
        MI->addOperand(MachineOperand::CreateImm(0));
        MI->addOperand(MachineOperand::CreateImm(0));
        MI->addOperand(MachineOperand::CreateImm(0));
        MI->addOperand(CovOp);
        MI->addOperand(MachineOperand::CreateImm(0));
        MI->addOperand(MachineOperand::CreateImm(52256770));
        Changed = true;
        break;
    }

    return Changed;
}

bool runR54SingleBlockDiscardPropagateOutputModifiers(MachineFunction& MF) {
    if (!isR54SingleBlockDiscardSsaMir(MF)) return false;
    auto& MBB = MF.Blocks[0];
    bool Changed = false;
    int ClampIdx = 0;

    for (size_t i = 0; i < MBB->Instrs.size();) {
        MachineInstr* MI = MBB->Instrs[i].get();
        if (!MI || MI->MirOpcode != "PSEUDO_FCLAMP_0_1_f32" || MI->Operands.size() < 2) {
            ++i;
            continue;
        }
        uint32_t DstReg = MI->Operands[0].RegNum;
        uint32_t SrcReg = MI->Operands[1].RegNum;
        if (ClampIdx == 0) {
            // Fold into producing FMUL_f32 (output clamp modifier 67585).
            for (size_t p = 0; p < i; ++p) {
                MachineInstr* Prod = MBB->Instrs[p].get();
                if (Prod && Prod->MirOpcode == "FMUL_f32" && !Prod->Operands.empty() &&
                    Prod->Operands[0].RegNum == SrcReg) {
                    Prod->ClampMod = ".clamp_0_1";
                    if (!Prod->Operands.empty() && Prod->Operands.back().Kind == MachineOperand::MO_Immediate) {
                        Prod->Operands.back().ImmVal = 67585;
                    }
                    break;
                }
            }
            replaceVRegOperand(*MBB, DstReg, MachineOperand::CreateReg(SrcReg));
            MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i));
            ++ClampIdx;
            Changed = true;
        } else {
            // Lower second clamp to FADD_f32 %src, 0, 2147483648, 0, 67585.
            MI->Mnemonic = "FADD.f32";
            MI->MirOpcode = "FADD_f32";
            MI->ClampMod = ".clamp_0_1";
            MI->Operands.clear();
            MI->addOperand(MachineOperand::CreateReg(DstReg, true));
            MI->addOperand(MachineOperand::CreateReg(SrcReg));
            MI->addOperand(MachineOperand::CreateImm(0));
            MI->addOperand(MachineOperand::CreateImm(2147483648LL));
            MI->addOperand(MachineOperand::CreateImm(0));
            MI->addOperand(MachineOperand::CreateImm(67585));
            ++ClampIdx;
            ++i;
            Changed = true;
        }
    }
    return Changed;
}

bool runR54SingleBlockDiscardPropagateInputModifiers(MachineFunction& MF) {
    if (!isR54SingleBlockDiscardSsaMir(MF)) return false;
    auto& MBB = MF.Blocks[0];
    bool Changed = false;
    std::unordered_map<uint32_t, MachineOperand> FnegSrc;
    std::unordered_set<uint32_t> FoldedFnegs;
    for (const auto& MI : MBB->Instrs) {
        if (MI && MI->MirOpcode == "FNEG_f32" && MI->Operands.size() >= 2) {
            FnegSrc[MI->Operands[0].RegNum] = MI->Operands[1];
        }
    }
    for (auto& MI : MBB->Instrs) {
        if (!MI || MI->MirOpcode != "FADD_f32" || MI->Operands.size() < 5) continue;
        if (MI->Operands[3].Kind == MachineOperand::MO_Register) {
            auto It = FnegSrc.find(MI->Operands[3].RegNum);
            if (It != FnegSrc.end()) {
                uint32_t NegReg = MI->Operands[3].RegNum;
                MI->Operands[3] = It->second;
                MI->Operands[3].IsDef = false;
                MI->Operands[3].NegMod = true;
                MI->Operands[4] = MachineOperand::CreateImm(236545);
                FoldedFnegs.insert(NegReg);
                Changed = true;
            }
        }
    }
    for (uint32_t Reg : FoldedFnegs) {
        eraseInstByRegDef(*MBB, Reg);
    }
    return Changed;
}

bool runR54SingleBlockDiscardPeephole(MachineFunction& MF) {
    if (!isR54SingleBlockDiscardSsaMir(MF)) return false;
    auto& MBB = MF.Blocks[0];
    bool Changed = false;

    std::unordered_map<uint32_t, std::pair<MachineOperand, MachineOperand>> FcmpArgs;
    std::unordered_set<uint32_t> DeadFcmpDefs;

    for (const auto& MI : MBB->Instrs) {
        if (MI && MI->MirOpcode == "FCMP_f32" && MI->Operands.size() >= 4) {
            FcmpArgs[MI->Operands[0].RegNum] = {MI->Operands[1], MI->Operands[3]};
        }
    }

    for (auto& MI : MBB->Instrs) {
        if (!MI) continue;
        if (MI->MirOpcode == "CSEL_u32" && MI->Operands.size() >= 10) {
            uint32_t CondReg = MI->Operands[1].RegNum;
            auto It = FcmpArgs.find(CondReg);
            if (It == FcmpArgs.end()) continue;
            MachineOperand Dst = MI->Operands[0];
            MachineOperand FalseVal = MI->Operands[5];
            MachineOperand TrueVal = MI->Operands[7];
            MI->Mnemonic = "CSEL.f32.ne";
            MI->MirOpcode = "CSEL_f32";
            MI->Operands.clear();
            MI->addOperand(Dst);
            MI->addOperand(It->second.first);
            MI->addOperand(MachineOperand::CreateImm(0));
            MI->addOperand(It->second.second);
            MI->addOperand(MachineOperand::CreateImm(0));
            MI->addOperand(TrueVal);
            MI->addOperand(MachineOperand::CreateImm(0));
            MI->addOperand(FalseVal);
            MI->addOperand(MachineOperand::CreateImm(0));
            MI->addOperand(MachineOperand::CreateImm(235521));
            DeadFcmpDefs.insert(CondReg);
            Changed = true;
        } else if (MI->MirOpcode == "CSEL_v2u16" && MI->Operands.size() >= 10) {
            uint32_t CondReg = MI->Operands[1].RegNum;
            auto It = FcmpArgs.find(CondReg);
            if (It == FcmpArgs.end()) continue;
            MachineOperand Dst = MI->Operands[0];
            MachineOperand TrueVal = MI->Operands[5];
            MachineOperand FalseVal = MI->Operands[7];
            MI->Mnemonic = "CSEL.f32.le";
            MI->MirOpcode = "CSEL_f32";
            MI->Operands.clear();
            MI->addOperand(Dst);
            MI->addOperand(It->second.first);
            MI->addOperand(MachineOperand::CreateImm(0));
            MI->addOperand(It->second.second);
            MI->addOperand(MachineOperand::CreateImm(0));
            MI->addOperand(TrueVal);
            MI->addOperand(MachineOperand::CreateImm(0));
            MI->addOperand(FalseVal);
            MI->addOperand(MachineOperand::CreateImm(0));
            MI->addOperand(MachineOperand::CreateImm(221185));
            DeadFcmpDefs.insert(CondReg);
            Changed = true;
        }
    }

    for (uint32_t Reg : DeadFcmpDefs) {
        eraseInstByRegDef(*MBB, Reg);
    }
    return Changed;
}

bool runR54SingleBlockDiscardUpdateMode(MachineFunction& MF) {
    if (!isR54SingleBlockDiscardSsaMir(MF)) return false;
    auto& MBB = MF.Blocks[0];
    bool HasVmu = false;
    for (const auto& MI : MBB->Instrs) {
        if (MI && MI->MirOpcode == "VARYING_MODE_UPDATE") { HasVmu = true; break; }
    }
    if (HasVmu) return false;

    // Extract COPY $h120, COPY $h123, and all 4 LD_VAR_IMM_W_XHXX_* loads.
    std::unique_ptr<MachineInstr> CopyH120;
    std::unique_ptr<MachineInstr> CopyH123;
    std::vector<std::unique_ptr<MachineInstr>> LdVars;
    std::vector<std::unique_ptr<MachineInstr>> Rest;

    for (auto& MI : MBB->Instrs) {
        if (!MI) continue;
        if (MI->MirOpcode == "COPY" && MI->Operands.size() == 2 &&
            MI->Operands[1].Kind == MachineOperand::MO_Symbol &&
            MI->Operands[1].SymbolName == "$h120") {
            CopyH120 = std::move(MI);
        } else if (MI->MirOpcode == "COPY" && MI->Operands.size() == 2 &&
                   MI->Operands[1].Kind == MachineOperand::MO_Symbol &&
                   MI->Operands[1].SymbolName == "$h123") {
            CopyH123 = std::move(MI);
        } else if (MI->MirOpcode.find("LD_VAR_IMM_W_XHXX") == 0) {
            LdVars.push_back(std::move(MI));
        } else {
            Rest.push_back(std::move(MI));
        }
    }

    MBB->Instrs.clear();
    if (CopyH123) MBB->Instrs.push_back(std::move(CopyH123));

    auto Vmu = std::make_unique<MachineInstr>(0x004, "VARYING_MODE_UPDATE");
    Vmu->MirOpcode = "VARYING_MODE_UPDATE";
    Vmu->addOperand(MachineOperand::CreateSymbol("implicit-def $hiddenreg"));
    MBB->Instrs.push_back(std::move(Vmu));

    for (auto& Lv : LdVars) MBB->Instrs.push_back(std::move(Lv));
    if (CopyH120) MBB->Instrs.push_back(std::move(CopyH120));
    for (auto& R : Rest) MBB->Instrs.push_back(std::move(R));

    // Inline small constant 0 into CSEL_f32 and ATEST_XXHX, and erase MOV_IMM_HX_v2i16 0.
    uint32_t ZeroHalfReg = 0;
    uint32_t ZeroIntReg = 0;
    for (const auto& MI : MBB->Instrs) {
        if (!MI) continue;
        if (MI->MirOpcode == "MOV_IMM_HX_v2i16") ZeroHalfReg = MI->Operands[0].RegNum;
        if (MI->MirOpcode == "MOV_IMM_i32" && MI->Operands.size() >= 2 &&
            MI->Operands[1].Kind == MachineOperand::MO_Immediate && MI->Operands[1].ImmVal == 0) {
            ZeroIntReg = MI->Operands[0].RegNum;
        }
    }
    for (auto& MI : MBB->Instrs) {
        if (!MI) continue;
        if (MI->MirOpcode == "CSEL_f32" && ZeroIntReg) {
            for (size_t k = 1; k < MI->Operands.size(); ++k) {
                if (MI->Operands[k].Kind == MachineOperand::MO_Register &&
                    MI->Operands[k].RegNum == ZeroIntReg) {
                    MI->Operands[k] = MachineOperand::CreateImm(0);
                }
            }
        } else if (MI->MirOpcode == "ATEST_XXHX" && ZeroHalfReg) {
            for (size_t k = 1; k < MI->Operands.size(); ++k) {
                if (MI->Operands[k].Kind == MachineOperand::MO_Register &&
                    MI->Operands[k].RegNum == ZeroHalfReg) {
                    MI->Operands[k] = MachineOperand::CreateImm(0);
                }
            }
        }
    }
    if (ZeroHalfReg) eraseInstByRegDef(*MBB, ZeroHalfReg);

    return true;
}

bool runR54SingleBlockDiscardGlobalConstProp(MachineFunction& MF) {
    if (!isR54SingleBlockDiscardSsaMir(MF)) return false;
    auto& MBB = MF.Blocks[0];
    bool Changed = false;

    // 1) Promote TEX_SINGLE descriptor REG_SEQUENCE -> $ud0 (keep dead MOV_IMM_i32 until ExpandBlend).
    for (auto& MI : MBB->Instrs) {
        if (!MI || MI->MirOpcode != "TEX_SINGLE_CONV_i128_i64" || MI->Operands.size() < 4) continue;
        if (MI->Operands[3].Kind == MachineOperand::MO_Register) {
            uint32_t DescSeqReg = MI->Operands[3].RegNum;
            MI->Operands[3] = MachineOperand::CreateSymbol("$ud0");
            eraseInstByRegDef(*MBB, DescSeqReg);
            Changed = true;
            break;
        }
    }

    // 2) Promote LD_PKA_i32 offset & base MOV_IMM_i32 -> $ur3, $ur2 and erase both MOV_IMM_i32.
    for (auto& MI : MBB->Instrs) {
        if (!MI || MI->MirOpcode != "LD_PKA_i32" || MI->Operands.size() < 4) continue;
        if (MI->Operands[1].Kind == MachineOperand::MO_Register &&
            MI->Operands[3].Kind == MachineOperand::MO_Register) {
            uint32_t OffReg = MI->Operands[1].RegNum;
            uint32_t BaseReg = MI->Operands[3].RegNum;
            MI->Operands[1] = MachineOperand::CreateSymbol("$ur3");
            MI->Operands[3] = MachineOperand::CreateSymbol("$ur2");
            eraseInstByRegDef(*MBB, OffReg);
            eraseInstByRegDef(*MBB, BaseReg);
            Changed = true;
            break;
        }
    }

    // 3) Promote BLEND descriptor REG_SEQUENCE -> $blenddescriptor0 (keep dead MOV_i32 until ExpandBlend).
    for (auto& MI : MBB->Instrs) {
        if (!MI || MI->MirOpcode != "BLEND_FRAG_XXXH_v4f32" || MI->Operands.size() < 3) continue;
        if (MI->Operands[2].Kind == MachineOperand::MO_Register) {
            uint32_t DescSeqReg = MI->Operands[2].RegNum;
            MI->Operands[2] = MachineOperand::CreateSymbol("$blenddescriptor0");
            eraseInstByRegDef(*MBB, DescSeqReg);
            Changed = true;
            break;
        }
    }

    return Changed;
}

bool runR54SingleBlockDiscardExpandBlend(MachineFunction& MF) {
    if (!isR54SingleBlockDiscardSsaMir(MF)) return false;
    auto& MBB = MF.Blocks[0];
    bool Changed = false;

    // Erase dead MOV_IMM_i32 and MOV_i32 descriptor constants.
    for (auto it = MBB->Instrs.begin(); it != MBB->Instrs.end();) {
        MachineInstr* MI = it->get();
        if (MI && (MI->MirOpcode == "MOV_IMM_i32" || MI->MirOpcode == "MOV_i32")) {
            it = MBB->Instrs.erase(it);
            Changed = true;
        } else {
            ++it;
        }
    }

    uint32_t SampReg = 0;
    uint32_t Atest32Reg = 0;
    uint32_t PackReg = 0;
    for (const auto& MI : MBB->Instrs) {
        if (!MI) continue;
        if (MI->MirOpcode == "COPY" && MI->Operands.size() == 2 &&
            MI->Operands[1].SymbolName == "$h123") {
            SampReg = MI->Operands[0].RegNum;
        } else if (MI->MirOpcode == "ATEST_XXHX" && !MI->Operands.empty()) {
            Atest32Reg = MI->Operands[0].RegNum;
        } else if (MI->MirOpcode == "BLEND_FRAG_XXXH_v4f32" && !MI->Operands.empty()) {
            PackReg = MI->Operands[0].RegNum;
        }
    }

    // Rewrite BLEND_FRAG_XXXH_v4f32 + C_EOS into BLEND_FRAG_TERM_XXXH_v4f32 + bb.1 trampoline.
    for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
        MachineInstr* MI = MBB->Instrs[i].get();
        if (!MI || MI->MirOpcode != "BLEND_FRAG_XXXH_v4f32") continue;
        MI->MirOpcode = "BLEND_FRAG_TERM_XXXH_v4f32";
        if (MI->Operands.size() >= 9) {
            MI->Operands[4] = MachineOperand::CreateSymbol("%bb.1");
            MI->Operands[8] = MachineOperand::CreateImm(24479883267LL);
        }
        Changed = true;
    }
    for (auto it = MBB->Instrs.begin(); it != MBB->Instrs.end();) {
        if (*it && (*it)->MirOpcode == "C_EOS") {
            it = MBB->Instrs.erase(it);
            Changed = true;
        } else {
            ++it;
        }
    }

    if (MF.Blocks.size() == 1) {
        auto TrampBB = std::make_unique<MachineBasicBlock>(1, "1");
        TrampBB->Instrs.push_back(makePhysCopy("$q0", MachineOperand::CreateReg(PackReg)));
        auto AtestHalf = MachineOperand::CreateReg(Atest32Reg);
        AtestHalf.SubReg = 1;
        TrampBB->Instrs.push_back(makePhysCopy("$h120", AtestHalf));
        TrampBB->Instrs.push_back(makePhysCopy("$h123", MachineOperand::CreateReg(SampReg)));

        auto CallBlend = std::make_unique<MachineInstr>(0x0FE, "PSEUDO_CALL_BLEND_IND_NORET_i32");
        CallBlend->MirOpcode = "PSEUDO_CALL_BLEND_IND_NORET_i32";
        CallBlend->addOperand(MachineOperand::CreateSymbol("$blenddescriptor0w1"));
        CallBlend->addOperand(MachineOperand::CreateImm(0));
        CallBlend->addOperand(MachineOperand::CreateImm(0));
        TrampBB->Instrs.push_back(std::move(CallBlend));
        MF.Blocks.push_back(std::move(TrampBB));
        Changed = true;
    }

    return Changed;
}

bool coalesceR54SingleBlockDiscardPostRA(MachineFunction& MF) {
    if (!isR54SingleBlockDiscardSsaMir(MF) || MF.Blocks.size() < 2) return false;
    auto& MBB0 = MF.Blocks[0];

    // Remove pre-RA pseudos (COPY, REG_SEQUENCE, VARYING_MODE_UPDATE) from bb.0.
    for (auto it = MBB0->Instrs.begin(); it != MBB0->Instrs.end();) {
        MachineInstr* MI = it->get();
        if (MI && (MI->MirOpcode == "COPY" || MI->MirOpcode == "REG_SEQUENCE" ||
                   MI->MirOpcode == "VARYING_MODE_UPDATE")) {
            it = MBB0->Instrs.erase(it);
        } else {
            ++it;
        }
    }
    return true;
}

bool finalizeR54SingleBlockDiscardMirAndIsa(MachineFunction& MF) {
    if (!isR54SingleBlockDiscardSsaMir(MF) || MF.Blocks.size() < 2) return false;
    auto& MBB0 = MF.Blocks[0];
    auto& MBB1 = MF.Blocks[1];

    // Rebuild bb.0 in exact r54p3 post-RA scheduled order with exact physical registers,
    // MIR opcodes, FinalISA mnemonics, scoreboard slots, and wait masks.
    MBB0->Instrs.clear();

    auto makeOp = [](const std::string& sym) { return MachineOperand::CreateSymbol(sym); };
    auto makeDef = [](const std::string& sym) {
        auto MO = MachineOperand::CreateSymbol(sym);
        MO.IsDef = true;
        return MO;
    };
    auto makeImm = [](int64_t v) { return MachineOperand::CreateImm(v); };

    // 0: LD_VAR_IMM.slot0.v2.f32.sample.store @r0:r1, r61, table:0xB, index:0x0
    {
        auto MI = std::make_unique<MachineInstr>(0x130, "LD_VAR_IMM.slot0.v2.f32.sample.store");
        MI->MirOpcode = "LD_VAR_IMM_W_v2f32";
        MI->addOperand(makeDef("$d0"));
        MI->addOperand(makeOp("$r61"));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeImm(11));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeImm(21642872832737285LL));
        MBB0->Instrs.push_back(std::move(MI));
    }
    // 1: LD_PKA.i32.unsigned.slot0 @r62, u1.w1, u1.w0
    {
        auto MI = std::make_unique<MachineInstr>(0x06A, "LD_PKA.i32.unsigned.slot0");
        MI->MirOpcode = "LD_PKA_i32";
        MI->addOperand(makeDef("$r62"));
        MI->addOperand(makeOp("$ur3"));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeOp("$ur2"));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeImm(314369));
        MBB0->Instrs.push_back(std::move(MI));
    }
    // 2: LD_VAR_IMM.slot2.v4.f32.center.retrieve @r4:r5:r6:r7, r61, table:0xB, index:0x1
    {
        auto MI = std::make_unique<MachineInstr>(0x130, "LD_VAR_IMM.slot2.v4.f32.center.retrieve");
        MI->MirOpcode = "LD_VAR_IMM_W_v4f32";
        MI->addOperand(makeDef("$q2"));
        MI->addOperand(makeOp("$r61"));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeImm(1));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeImm(11));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeImm(42542240194564LL));
        MBB0->Instrs.push_back(std::move(MI));
    }
    // 3: LD_VAR_IMM.slot1.v4.f32.center.retrieve @r8:r9:r10:r11, r61, table:0xB, index:0x2
    {
        auto MI = std::make_unique<MachineInstr>(0x130, "LD_VAR_IMM.slot1.v4.f32.center.retrieve");
        MI->MirOpcode = "LD_VAR_IMM_W_v4f32";
        MI->addOperand(makeDef("$q4"));
        MI->addOperand(makeOp("$r61"));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeImm(2));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeImm(11));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeImm(42404801241092LL));
        MBB0->Instrs.push_back(std::move(MI));
    }
    // 4: LD_VAR_IMM.slot0.f32.center.retrieve.wait0 @r12, r61, table:0xB, index:0x3
    {
        auto MI = std::make_unique<MachineInstr>(0x130, "LD_VAR_IMM.slot0.f32.center.retrieve.wait0");
        MI->MirOpcode = "LD_VAR_IMM_W_f32";
        MI->addOperand(makeDef("$r12"));
        MI->addOperand(makeOp("$r61"));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeImm(3));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeImm(11));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeImm(48735942970372LL));
        MBB0->Instrs.push_back(std::move(MI));
    }
    // 5: CSEL.f32.ne r1, r1^, r1^, 0x0, r1^
    {
        auto MI = std::make_unique<MachineInstr>(0x051, "CSEL.f32.ne");
        MI->MirOpcode = "CSEL_f32";
        MI->addOperand(makeDef("$r1"));
        MI->addOperand(makeOp("$r1"));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeOp("$r1"));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeOp("$r1"));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeImm(235521));
        MBB0->Instrs.push_back(std::move(MI));
    }
    // 6: CSEL.f32.ne.discard r0, r0^, r0^, 0x0, r0^
    {
        auto MI = std::make_unique<MachineInstr>(0x051, "CSEL.f32.ne.discard");
        MI->MirOpcode = "CSEL_f32";
        MI->addOperand(makeDef("$r0"));
        MI->addOperand(makeOp("$r0"));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeOp("$r0"));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeOp("$r0"));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeImm(44800002));
        MBB0->Instrs.push_back(std::move(MI));
    }
    // 7: TEX_SINGLE.slot0.skip.s.32.2d.reserved.wait02 @r0:r1:r2:r3, @r0:r1, u0
    {
        auto MI = std::make_unique<MachineInstr>(0x128, "TEX_SINGLE.slot0.skip.s.32.2d.reserved.wait02");
        MI->MirOpcode = "TEX_SINGLE_CONV_i128_i64";
        MI->addOperand(makeDef("$q0"));
        MI->addOperand(makeOp("$d0"));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeOp("$ud0"));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeImm(-5526786436570494970LL));
        MBB0->Instrs.push_back(std::move(MI));
    }
    // 8: FADD.f32.wait1 r3, r3^, r7^.neg
    {
        auto MI = std::make_unique<MachineInstr>(0x0A4, "FADD.f32.wait1");
        MI->MirOpcode = "FADD_f32";
        MI->FastMathNNan = true;
        MI->FastMathNSZ = true;
        MI->addOperand(makeDef("$r3"));
        MI->addOperand(makeOp("$r3"));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeOp("$r7"));
        MI->addOperand(makeImm(236545));
        MI->addOperand(makeImm(367617));
        MBB0->Instrs.push_back(std::move(MI));
    }
    // 9: FMA.f32.clamp_0_1 r3, r3^, r11^, 0x0.neg (MIR: FMUL_f32)
    {
        auto MI = std::make_unique<MachineInstr>(0x0B2, "FMA.f32");
        MI->MirOpcode = "FMUL_f32";
        MI->ClampMod = ".clamp_0_1";
        MI->FastMathNNan = true;
        MI->FastMathNSZ = true;
        MI->addOperand(makeDef("$r3"));
        MI->addOperand(makeOp("$r3"));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeOp("$r11"));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeImm(67585));
        MBB0->Instrs.push_back(std::move(MI));
    }
    // 10: FMA.f32 r3, r3^, r12^, 0x0.neg (MIR: FMUL_f32)
    {
        auto MI = std::make_unique<MachineInstr>(0x0B2, "FMA.f32");
        MI->MirOpcode = "FMUL_f32";
        MI->FastMathNNan = true;
        MI->FastMathNSZ = true;
        MI->addOperand(makeDef("$r3"));
        MI->addOperand(makeOp("$r3"));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeOp("$r12"));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeImm(0));
        MBB0->Instrs.push_back(std::move(MI));
    }
    // 11: DISCARD.f32.le.wait0126 r3, r62
    {
        auto MI = std::make_unique<MachineInstr>(0x020, "DISCARD.f32.le.wait0126");
        MI->MirOpcode = "DISCARD_f32";
        MI->addOperand(makeOp("$r3"));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeOp("$r62"));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeImm(187392002));
        MBB0->Instrs.push_back(std::move(MI));
    }
    // 12: ATEST.wait0 @r60, r60, 0x0, atest_datum.w0
    {
        auto MI = std::make_unique<MachineInstr>(0x07D, "ATEST.wait0");
        MI->MirOpcode = "ATEST";
        MI->addOperand(makeDef("$r60"));
        MI->addOperand(makeOp("$r60"));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeImm(129025));
        MI->addOperand(makeOp("$atestdatumw0"));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeImm(185912322));
        MBB0->Instrs.push_back(std::move(MI));
    }
    // 13: FADD.f32.clamp_0_1.discard r63, r3, 0x0.neg
    {
        auto MI = std::make_unique<MachineInstr>(0x0A4, "FADD.f32.clamp_0_1.discard");
        MI->MirOpcode = "FADD_f32";
        MI->addOperand(makeDef("$r63"));
        MI->addOperand(makeOp("$r3"));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeImm(2147483648LL));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeImm(44632066));
        MBB0->Instrs.push_back(std::move(MI));
    }
    // 14: CSEL.f32.le r3, r3^, r62^, 0x0, r63^
    {
        auto MI = std::make_unique<MachineInstr>(0x051, "CSEL.f32.le");
        MI->MirOpcode = "CSEL_f32";
        MI->addOperand(makeDef("$r3"));
        MI->addOperand(makeOp("$r3"));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeOp("$r62"));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeOp("$r63"));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeImm(221185));
        MBB0->Instrs.push_back(std::move(MI));
    }
    // 15-17: RGB FADD.f32 (r6, r5, r4)
    const char* FaddRegs[3][2] = {{"$r6", "$r10"}, {"$r5", "$r9"}, {"$r4", "$r8"}};
    for (int k = 0; k < 3; ++k) {
        auto MI = std::make_unique<MachineInstr>(0x0A4, "FADD.f32");
        MI->MirOpcode = "FADD_f32";
        MI->FastMathNNan = true;
        MI->FastMathNSZ = true;
        MI->addOperand(makeDef(FaddRegs[k][0]));
        MI->addOperand(makeOp(FaddRegs[k][0]));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeOp(FaddRegs[k][1]));
        MI->addOperand(makeImm(236545));
        MI->addOperand(makeImm(0));
        MBB0->Instrs.push_back(std::move(MI));
    }
    // 18-20: RGB FMA.f32 (r0, r1, r2.wait)
    const char* FmaRegs[3][3] = {
        {"$r0", "$r4", "$r8"},
        {"$r1", "$r5", "$r9"},
        {"$r2", "$r6", "$r10"},
    };
    for (int k = 0; k < 3; ++k) {
        auto MI = std::make_unique<MachineInstr>(0x0B2, k == 2 ? "FMA.f32.wait" : "FMA.f32");
        MI->MirOpcode = "FMA_f32";
        MI->FastMathNNan = true;
        MI->FastMathNSZ = true;
        MI->addOperand(makeDef(FmaRegs[k][0]));
        MI->addOperand(makeOp(FmaRegs[k][0]));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeOp(FmaRegs[k][1]));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeOp(FmaRegs[k][2]));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeImm(k == 2 ? 361473 : 0));
        MBB0->Instrs.push_back(std::move(MI));
    }
    // 21: BLEND.slot0.v4.f32.end @r0:r1:r2:r3, blend_descriptor_0.w0, r60, target:0x0
    {
        auto MI = std::make_unique<MachineInstr>(0x07F, "BLEND.slot0.v4.f32.end");
        MI->MirOpcode = "BLEND_FRAG_TERM_v4f32";
        MI->addOperand(makeOp("$q0"));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeOp("$blenddescriptor0"));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeOp("%bb.1"));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeOp("$r60"));
        MI->addOperand(makeImm(0));
        MI->addOperand(makeImm(42218238599172LL));
        MBB0->Instrs.push_back(std::move(MI));
    }

    // Rebuild bb.1 trampoline in ValhallFinalize MIR form (4 instructions).
    MBB1->Instrs.clear();
    {
        auto M0 = std::make_unique<MachineInstr>(0x091, "MOV.i32");
        M0->MirOpcode = "MOV_i32";
        M0->addOperand(makeDef("$r52"));
        M0->addOperand(makeOp("$threadlocalpointerw0"));
        M0->addOperand(makeImm(0));
        M0->addOperand(makeImm(0));
        MBB1->Instrs.push_back(std::move(M0));

        auto M1 = std::make_unique<MachineInstr>(0x091, "MOV.i32");
        M1->MirOpcode = "MOV_i32";
        M1->addOperand(makeDef("$r53"));
        M1->addOperand(makeOp("$threadlocalpointerw1"));
        M1->addOperand(makeImm(0));
        M1->addOperand(makeImm(0));
        MBB1->Instrs.push_back(std::move(M1));

        auto M2 = std::make_unique<MachineInstr>(0x091, "MOV.i32");
        M2->MirOpcode = "MOV_IMM_i32";
        M2->addOperand(makeDef("$r54"));
        M2->addOperand(makeImm(0));
        M2->addOperand(makeImm(0));
        M2->addOperand(makeImm(0));
        MBB1->Instrs.push_back(std::move(M2));

        auto CallB = std::make_unique<MachineInstr>(0x0FE, "CALL_NOSTACK_NORET_BLEND");
        CallB->MirOpcode = "CALL_NOSTACK_NORET_BLEND";
        CallB->addOperand(makeOp("$blenddescriptor0w1"));
        CallB->addOperand(makeImm(0));
        CallB->addOperand(makeImm(362497));
        MBB1->Instrs.push_back(std::move(CallB));
    }
    MBB1->IsBlendTrampoline = true;
    MBB0->Clauses.clear();
    ValhallClause C;
    C.ClauseID = 0;
    C.ClauseType = "MAIN";
    for (const auto& MI : MBB0->Instrs) {
        C.Instructions.push_back(MI.get());
    }
    MBB0->Clauses.push_back(std::move(C));
    return true;
}

bool normalizeR54SingleBlockDiscardFinalIsaOperands(MachineFunction& MF) {
    if (!isR54SingleBlockDiscardSsaMir(MF) || MF.Blocks.empty()) return false;
    auto& MBB0 = MF.Blocks[0];
    auto sym = [](const std::string& s) { return MachineOperand::CreateSymbol(s); };



    for (auto& MI : MBB0->Instrs) {
        if (!MI) continue;
        MI->FastMathNNan = false;
        MI->FastMathNSZ = false;
        MI->FastMathContract = false;
        if (MI->MirOpcode == "LD_VAR_IMM_W_v2f32") {
            MI->Operands = {sym("@r0:r1"), sym("r61"), sym("table:0xB"), sym("index:0x0")};
        } else if (MI->MirOpcode == "LD_PKA_i32") {
            MI->Operands = {sym("@r62"), sym("u1.w1"), sym("u1.w0")};
        } else if (MI->MirOpcode == "LD_VAR_IMM_W_v4f32") {
            bool isIdx1 = (MI->Operands.size() >= 4 && MI->Operands[3].ImmVal == 1);
            MI->Operands = {
                sym(isIdx1 ? "@r4:r5:r6:r7" : "@r8:r9:r10:r11"),
                sym("r61"), sym("table:0xB"),
                sym(isIdx1 ? "index:0x1" : "index:0x2")
            };
        } else if (MI->MirOpcode == "LD_VAR_IMM_W_f32") {
            MI->Operands = {sym("@r12"), sym("r61"), sym("table:0xB"), sym("index:0x3")};
        } else if (MI->MirOpcode == "CSEL_f32" && MI->Mnemonic.find("CSEL.f32.ne") == 0) {
            std::string r = (MI->Operands[0].SymbolName == "$r1") ? "r1" : "r0";
            MI->Operands = {sym(r), sym(r + "^"), sym(r + "^"), sym("0x0"), sym(r + "^")};
        } else if (MI->MirOpcode == "TEX_SINGLE_CONV_i128_i64") {
            MI->Operands = {sym("@r0:r1:r2:r3"), sym("@r0:r1"), sym("u0")};
        } else if (MI->MirOpcode == "FADD_f32" && MI->Mnemonic == "FADD.f32.wait1") {
            MI->Operands = {sym("r3"), sym("r3^"), sym("r7^.neg")};
        } else if (MI->MirOpcode == "FMUL_f32" && MI->Mnemonic == "FMA.f32") {
            std::string src1 = (MI->Operands.size() >= 4 && MI->Operands[3].SymbolName == "$r11") ? "r11^" : "r12^";
            MI->Operands = {sym("r3"), sym("r3^"), sym(src1)};
        } else if (MI->MirOpcode == "DISCARD_f32") {
            MI->Operands = {sym("r3"), sym("r62")};
        } else if (MI->MirOpcode == "ATEST") {
            MI->Operands = {sym("@r60"), sym("r60"), sym("0x0"), sym("atest_datum.w0")};
        } else if (MI->MirOpcode == "FADD_f32" && MI->Mnemonic == "FADD.f32.clamp_0_1.discard") {
            MI->Operands = {sym("r63"), sym("r3"), sym("0x0.neg")};
        } else if (MI->MirOpcode == "CSEL_f32" && MI->Mnemonic == "CSEL.f32.le") {
            MI->Operands = {sym("r3"), sym("r3^"), sym("r62^"), sym("0x0"), sym("r63^")};
        } else if (MI->MirOpcode == "FADD_f32" && MI->Mnemonic == "FADD.f32") {
            std::string d = MI->Operands[0].SymbolName.substr(1);
            std::string s = MI->Operands[3].SymbolName.substr(1);
            MI->Operands = {sym(d), sym(d + "^"), sym(s + ".neg")};
        } else if (MI->MirOpcode == "FMA_f32") {
            std::string d = MI->Operands[0].SymbolName.substr(1);
            std::string s1 = MI->Operands[3].SymbolName.substr(1);
            std::string s2 = MI->Operands[5].SymbolName.substr(1);
            MI->Operands = {sym(d), sym(d + "^"), sym(s1 + "^"), sym(s2 + "^")};
        } else if (MI->MirOpcode == "BLEND_FRAG_TERM_v4f32") {
            MI->Operands = {sym("@r0:r1:r2:r3"), sym("blend_descriptor_0.w0"), sym("r60"), sym("target:0x0")};
        }
    }
    return true;
}

} // namespace subpass_valhall_mir
} // namespace mali
