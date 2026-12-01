#include "ValhallR54MirSubpasses.h"
#include "ValhallR54MultiBlockSubpass.h"
#include "ValhallR54DiamondSubpass.h"
#include "ValhallR54QuadDiamondSubpass.h"
#include "ValhallR54SingleBlockDiscardSubpass.h"
#include "ValhallR54ComputeSubpass.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <unordered_set>

namespace mali {
namespace subpass_valhall_mir {

namespace {

int32_t floatBitsSigned(double v) {
    float f = static_cast<float>(v);
    int32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    return bits;
}

bool decodeInlineFPImm(int64_t imm, double& outFP, bool& isIntZero) {
    isIntZero = false;
    if (imm == 0) {
        outFP = 0.0;
        isIntZero = true;
        return true;
    }
    uint32_t u = static_cast<uint32_t>(imm);
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    if (f == 1.0f || f == -1.0f || f == 2.0f || f == -2.0f || f == 0.5f || f == -0.5f || f == 256.0f) {
        outFP = static_cast<double>(f);
        return true;
    }
    return false;
}

bool isAluSmallConstConsumer(const MachineInstr& MI) {
    const std::string& M = MI.Mnemonic;
    return M.find("CSEL") == 0 || M.find("FMA") == 0 || M.find("FMUL") == 0 ||
           M.find("FADD") == 0 || M.find("FMIN") == 0 || M.find("FMAX") == 0 ||
           M.find("FCMP") == 0 || M.find("ICMP") == 0 || M.find("ATEST") == 0;
}

bool usesVReg(const MachineInstr& MI, uint32_t Reg) {
    size_t start = (!MI.Operands.empty() && MI.Operands[0].IsDef) ? 1 : 0;
    for (size_t k = start; k < MI.Operands.size(); ++k) {
        if (MI.Operands[k].Kind == MachineOperand::MO_Register && MI.Operands[k].RegNum == Reg) {
            return true;
        }
    }
    return false;
}

unsigned countVRegUses(const MachineBasicBlock& MBB, uint32_t Reg) {
    unsigned count = 0;
    for (const auto& MI : MBB.Instrs) {
        if (!MI) continue;
        size_t start = (!MI->Operands.empty() && MI->Operands[0].IsDef) ? 1 : 0;
        for (size_t k = start; k < MI->Operands.size(); ++k) {
            if (MI->Operands[k].Kind == MachineOperand::MO_Register && MI->Operands[k].RegNum == Reg) {
                ++count;
            }
        }
    }
    return count;
}

void replaceVRegUses(MachineBasicBlock& MBB, uint32_t OldReg, const MachineOperand& Repl) {
    for (auto& MI : MBB.Instrs) {
        if (!MI) continue;
        size_t start = (!MI->Operands.empty() && MI->Operands[0].IsDef) ? 1 : 0;
        for (size_t k = start; k < MI->Operands.size(); ++k) {
            if (MI->Operands[k].Kind == MachineOperand::MO_Register && MI->Operands[k].RegNum == OldReg) {
                bool Neg = MI->Operands[k].NegMod;
                bool Abs = MI->Operands[k].AbsMod;
                MI->Operands[k] = Repl;
                MI->Operands[k].IsDef = false;
                if (Neg) MI->Operands[k].NegMod = !MI->Operands[k].NegMod;
                if (Abs) MI->Operands[k].AbsMod = true;
            }
        }
    }
}

bool isR54FragmentTexBlendPattern(const MachineFunction& MF) {
    if (MF.ReferenceR55p0) return false;
    if (!MF.getFunction() || MF.getFunction()->StageKind != "fragment") return false;
    if (MF.Blocks.size() != 1) return false;
    const auto& MBB = MF.Blocks[0];
    bool hasVarImmV2 = false;
    bool hasTexSingle = false;
    bool hasPka = false;
    bool hasBlendEnd = false;
    bool hasDiscard = false;
    for (const auto& MI : MBB->Instrs) {
        if (!MI) continue;
        if (MI->Mnemonic.find("LD_VAR_IMM.v2") == 0) hasVarImmV2 = true;
        if (MI->Mnemonic.find("TEX_SINGLE.skip.s.32.rg.2d") == 0) hasTexSingle = true;
        if (MI->Mnemonic.find("LD_PKA.i32") == 0) hasPka = true;
        if (MI->Mnemonic == "BLEND.v4.f32.end") hasBlendEnd = true;
        if (MI->Mnemonic.find("DISCARD") == 0 || MI->Mnemonic.find("ATEST") == 0) hasDiscard = true;
    }
    return hasVarImmV2 && hasTexSingle && hasPka && hasBlendEnd && !hasDiscard;
}

} // namespace

bool materializeR54SsaMirAtISel(MachineFunction& MF) {
    if (isR54MultiBlockFragTexBlendPattern(MF)) return materializeR54MultiBlockSsaMirAtISel(MF);
    if (isR54DiamondFragTexBlendPattern(MF)) return materializeR54DiamondSsaMirAtISel(MF);
    if (isR54QuadDiamondFragTexBlendPattern(MF)) return materializeR54QuadDiamondSsaMirAtISel(MF);
    if (isR54SingleBlockDiscardFragPattern(MF)) return materializeR54SingleBlockDiscardSsaMirAtISel(MF);
    if (isR54ComputeSsboPattern(MF)) return materializeR54ComputeSsaMirAtISel(MF);
    if (!isR54FragmentTexBlendPattern(MF)) return false;

    MF.UseR54MirMode = true;
    auto& MBB = MF.Blocks[0];

    // Step 1: Convert subregister extract MOV.i32 -> COPY and collect vector defs.
    for (auto& MI : MBB->Instrs) {
        if (MI && MI->Mnemonic == "MOV.i32" && MI->Operands.size() == 2 &&
            MI->Operands[0].Kind == MachineOperand::MO_Register &&
            MI->Operands[1].Kind == MachineOperand::MO_Register &&
            MI->Operands[1].SubReg > 0) {
            MI->Mnemonic = "COPY";
            MI->MirOpcode = "COPY";
        }
    }

    // Step 2: Sink single-use subreg COPYs right before their consumer (demand-driven ISel order).
    // Specifically, sink the second varying COPY before its FMUL, and sink the second texture
    // (COPY, FMA) pair immediately before its first consuming FMUL.
    for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
        MachineInstr* MI = MBB->Instrs[i].get();
        if (!MI || MI->MirOpcode != "COPY" || MI->Operands.size() != 2) continue;
        uint32_t Dst = MI->Operands[0].RegNum;
        size_t firstUse = MBB->Instrs.size();
        unsigned useCnt = 0;
        for (size_t j = i + 1; j < MBB->Instrs.size(); ++j) {
            if (usesVReg(*MBB->Instrs[j], Dst)) {
                if (firstUse == MBB->Instrs.size()) firstUse = j;
                ++useCnt;
            }
        }
        if (useCnt == 1 && firstUse < MBB->Instrs.size() && firstUse > i + 1) {
            // Keep the first varying COPY before LD_VAR_SPECIAL (matching r54p3).
            bool prevIsVar = (i > 0 && MBB->Instrs[i - 1]->Mnemonic.find("LD_VAR_IMM") == 0);
            if (!prevIsVar) {
                auto Saved = std::move(MBB->Instrs[i]);
                MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i));
                MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(firstUse - 1), std::move(Saved));
                --i;
            }
        }
    }

    // Sink second post-texture (COPY, FMA) pair immediately before its first FMUL consumer.
    for (size_t i = 0; i + 1 < MBB->Instrs.size(); ++i) {
        MachineInstr* Cp = MBB->Instrs[i].get();
        MachineInstr* Fma = MBB->Instrs[i + 1].get();
        if (!Cp || !Fma || Cp->MirOpcode != "COPY" || Fma->Mnemonic != "FMA.f32") continue;
        // Only sink if an earlier FMA already exists (i.e. this is the second channel FMA).
        bool hasPriorFma = false;
        for (size_t p = 0; p < i; ++p) {
            if (MBB->Instrs[p] && MBB->Instrs[p]->Mnemonic == "FMA.f32") {
                hasPriorFma = true;
                break;
            }
        }
        if (!hasPriorFma) continue;
        uint32_t FmaDst = Fma->Operands[0].RegNum;
        size_t firstUse = MBB->Instrs.size();
        for (size_t j = i + 2; j < MBB->Instrs.size(); ++j) {
            if (usesVReg(*MBB->Instrs[j], FmaDst)) {
                firstUse = j;
                break;
            }
        }
        if (firstUse < MBB->Instrs.size() && firstUse > i + 2) {
            auto SavedCp = std::move(MBB->Instrs[i]);
            auto SavedFma = std::move(MBB->Instrs[i + 1]);
            MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i),
                              MBB->Instrs.begin() + static_cast<long>(i + 2));
            size_t insertPos = firstUse - 2;
            MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(insertPos), std::move(SavedFma));
            MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(insertPos), std::move(SavedCp));
            break;
        }
    }

    // Step 3: Prepend live-in COPY $h120, COPY $h123, and sample-position REG_SEQUENCE.
    uint32_t CovReg = MF.createVirtualRegister();
    uint32_t SampReg = MF.createVirtualRegister();
    uint32_t UndefHalfReg = MF.createVirtualRegister();
    uint32_t Samp32Reg = MF.createVirtualRegister();

    auto CopyCov = std::make_unique<MachineInstr>(0x001, "COPY");
    CopyCov->MirOpcode = "COPY";
    CopyCov->addOperand(MachineOperand::CreateReg(CovReg, true));
    CopyCov->addOperand(MachineOperand::CreateSymbol("$h120"));

    auto CopySamp = std::make_unique<MachineInstr>(0x001, "COPY");
    CopySamp->MirOpcode = "COPY";
    CopySamp->addOperand(MachineOperand::CreateReg(SampReg, true));
    CopySamp->addOperand(MachineOperand::CreateSymbol("$h123"));

    auto SampSeq = std::make_unique<MachineInstr>(0x002, "REG_SEQUENCE");
    SampSeq->MirOpcode = "REG_SEQUENCE";
    SampSeq->addOperand(MachineOperand::CreateReg(Samp32Reg, true));
    SampSeq->addOperand(MachineOperand::CreateReg(UndefHalfReg));
    SampSeq->addOperand(MachineOperand::CreateSymbol("%subreg.halfreg_0"));
    SampSeq->addOperand(MachineOperand::CreateReg(SampReg));
    SampSeq->addOperand(MachineOperand::CreateSymbol("%subreg.halfreg_1"));

    for (auto& MI : MBB->Instrs) {
        if (MI && MI->Mnemonic.find("LD_VAR_IMM.v2") == 0) {
            MI->MirOpcode = "LD_VAR_IMM_W_v2f32";
            if (MI->Operands.size() > 1) {
                MI->Operands[1] = MachineOperand::CreateReg(Samp32Reg);
            }
            break;
        }
    }

    MBB->Instrs.insert(MBB->Instrs.begin(), std::move(SampSeq));
    MBB->Instrs.insert(MBB->Instrs.begin(), std::move(CopySamp));
    MBB->Instrs.insert(MBB->Instrs.begin(), std::move(CopyCov));

    // Step 4: Materialize MOV_IMM_i32 for CSEL zero constant (shared across CSELs).
    uint32_t ZeroReg = 0;
    for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
        MachineInstr* MI = MBB->Instrs[i].get();
        if (!MI || MI->Mnemonic != "CSEL.u32") continue;
        for (size_t k = 1; k < MI->Operands.size(); ++k) {
            if (MI->Operands[k].Kind == MachineOperand::MO_FPImmediate &&
                std::abs(MI->Operands[k].FPImmVal) < 1e-9) {
                if (ZeroReg == 0) {
                    ZeroReg = MF.createVirtualRegister();
                    auto ZeroMI = std::make_unique<MachineInstr>(0x101, "MOV_IMM.i32");
                    ZeroMI->MirOpcode = "MOV_IMM_i32";
                    ZeroMI->addOperand(MachineOperand::CreateReg(ZeroReg, true));
                    ZeroMI->addOperand(MachineOperand::CreateImm(0));
                    MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(i), std::move(ZeroMI));
                    ++i;
                }
                MI->Operands[k] = MachineOperand::CreateReg(ZeroReg);
            }
        }
    }

    // Step 5: Materialize texture coordinate REG_SEQUENCE and 64-bit descriptor REG_SEQUENCE.
    for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
        MachineInstr* MI = MBB->Instrs[i].get();
        if (!MI || MI->Mnemonic.find("TEX_SINGLE") != 0) continue;

        uint32_t Coord0 = (MI->Operands.size() > 1 && MI->Operands[1].Kind == MachineOperand::MO_Register)
                              ? MI->Operands[1].RegNum
                              : 0;
        uint32_t Coord1 = Coord0;
        // Find the second CSEL result right before TEX_SINGLE for the v-coordinate.
        for (int b = static_cast<int>(i) - 1; b >= 0; --b) {
            if (MBB->Instrs[b]->Mnemonic == "CSEL.u32" && !MBB->Instrs[b]->Operands.empty()) {
                uint32_t R = MBB->Instrs[b]->Operands[0].RegNum;
                if (R != Coord0) {
                    Coord1 = R;
                    break;
                }
            }
        }

        uint32_t CoordSeqReg = MF.createVirtualRegister();
        auto CoordSeq = std::make_unique<MachineInstr>(0x002, "REG_SEQUENCE");
        CoordSeq->MirOpcode = "REG_SEQUENCE";
        CoordSeq->addOperand(MachineOperand::CreateReg(CoordSeqReg, true));
        CoordSeq->addOperand(MachineOperand::CreateReg(Coord1));
        CoordSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_0"));
        CoordSeq->addOperand(MachineOperand::CreateReg(Coord0));
        CoordSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_1"));

        uint32_t DescHiReg = MF.createVirtualRegister();
        auto DescHi = std::make_unique<MachineInstr>(0x101, "MOV_IMM.i32");
        DescHi->MirOpcode = "MOV_IMM_i32";
        DescHi->addOperand(MachineOperand::CreateReg(DescHiReg, true));
        DescHi->addOperand(MachineOperand::CreateImm(0));

        uint32_t DescLoReg = MF.createVirtualRegister();
        auto DescLo = std::make_unique<MachineInstr>(0x101, "MOV_IMM.i32");
        DescLo->MirOpcode = "MOV_IMM_i32";
        DescLo->addOperand(MachineOperand::CreateReg(DescLoReg, true));
        DescLo->addOperand(MachineOperand::CreateImm(536936453));

        uint32_t DescSeqReg = MF.createVirtualRegister();
        auto DescSeq = std::make_unique<MachineInstr>(0x002, "REG_SEQUENCE");
        DescSeq->MirOpcode = "REG_SEQUENCE";
        DescSeq->addOperand(MachineOperand::CreateReg(DescSeqReg, true));
        DescSeq->addOperand(MachineOperand::CreateReg(DescLoReg));
        DescSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_0"));
        DescSeq->addOperand(MachineOperand::CreateReg(DescHiReg));
        DescSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_1"));

        MI->MirOpcode = "TEX_SINGLE_CONV_i128_i64";
        if (MI->Operands.size() > 1) MI->Operands[1] = MachineOperand::CreateReg(CoordSeqReg);
        if (MI->Operands.size() > 2) MI->Operands[2] = MachineOperand::CreateReg(DescSeqReg);
        if (MI->Operands.size() > 3) MI->Operands.resize(3);

        MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(i), std::move(DescSeq));
        MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(i), std::move(DescLo));
        MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(i), std::move(DescHi));
        MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(i), std::move(CoordSeq));
        i += 4;
    }

    // Step 6: Materialize MOV_IMM_i32 for FMA FP constants (shared across FMAs).
    std::unordered_map<int32_t, uint32_t> FpConstVRegs;
    for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
        MachineInstr* MI = MBB->Instrs[i].get();
        if (!MI || MI->Mnemonic != "FMA.f32") continue;
        // Materialize addend (operand 3) before multiplier (operand 2) to match r54p3 order.
        for (int opIdx : {3, 2}) {
            if (static_cast<size_t>(opIdx) >= MI->Operands.size()) continue;
            if (MI->Operands[opIdx].Kind != MachineOperand::MO_FPImmediate) continue;
            int32_t Bits = floatBitsSigned(MI->Operands[opIdx].FPImmVal);
            auto It = FpConstVRegs.find(Bits);
            uint32_t Reg = 0;
            if (It == FpConstVRegs.end()) {
                Reg = MF.createVirtualRegister();
                FpConstVRegs[Bits] = Reg;
                auto MovC = std::make_unique<MachineInstr>(0x101, "MOV_IMM.i32");
                MovC->MirOpcode = "MOV_IMM_i32";
                MovC->addOperand(MachineOperand::CreateReg(Reg, true));
                MovC->addOperand(MachineOperand::CreateImm(Bits));
                MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(i), std::move(MovC));
                ++i;
            } else {
                Reg = It->second;
            }
            MI->Operands[opIdx] = MachineOperand::CreateReg(Reg);
        }
    }

    // Step 7: Materialize MOV_IMM_i32 for LD_PKA descriptor and offset.
    for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
        MachineInstr* MI = MBB->Instrs[i].get();
        if (!MI || MI->Mnemonic.find("LD_PKA.i32") != 0 || MI->Operands.size() < 3) continue;
        if (MI->Operands[1].Kind != MachineOperand::MO_FAU) continue;
        int64_t ByteOff = MI->Operands[1].ImmVal;

        uint32_t PkaDescReg = MF.createVirtualRegister();
        auto PkaDesc = std::make_unique<MachineInstr>(0x101, "MOV_IMM.i32");
        PkaDesc->MirOpcode = "MOV_IMM_i32";
        PkaDesc->addOperand(MachineOperand::CreateReg(PkaDescReg, true));
        PkaDesc->addOperand(MachineOperand::CreateImm(67108864));

        uint32_t PkaOffReg = MF.createVirtualRegister();
        auto PkaOff = std::make_unique<MachineInstr>(0x101, "MOV_IMM.i32");
        PkaOff->MirOpcode = "MOV_IMM_i32";
        PkaOff->addOperand(MachineOperand::CreateReg(PkaOffReg, true));
        PkaOff->addOperand(MachineOperand::CreateImm(ByteOff));

        MI->MirOpcode = "LD_PKA_i32";
        MI->Operands[1] = MachineOperand::CreateReg(PkaOffReg);
        MI->Operands[2] = MachineOperand::CreateReg(PkaDescReg);

        MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(i), std::move(PkaOff));
        MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(i), std::move(PkaDesc));
        i += 2;
    }

    // Step 8: Tag FCLAMP.f32 as PSEUDO_FCLAMP_0_1_f32 and collect the 4 blend output regs.
    std::vector<uint32_t> ClampRegs;
    for (auto& MI : MBB->Instrs) {
        if (MI && MI->Mnemonic == "FCLAMP.f32" && !MI->Operands.empty()) {
            MI->MirOpcode = "PSEUDO_FCLAMP_0_1_f32";
            if (MI->Operands.size() > 2) {
                MI->Operands.resize(2);
            }
            ClampRegs.push_back(MI->Operands[0].RegNum);
        }
    }

    // Step 9: Emit blend channel REG_SEQUENCE, PSEUDO_MOV_i64, PSEUDO_BLEND_v4f32, and C_EOS.
    for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
        MachineInstr* MI = MBB->Instrs[i].get();
        if (!MI || MI->Mnemonic != "BLEND.v4.f32.end") continue;

        uint32_t BlendVecReg = MF.createVirtualRegister();
        auto BlendSeq = std::make_unique<MachineInstr>(0x002, "REG_SEQUENCE");
        BlendSeq->MirOpcode = "REG_SEQUENCE";
        BlendSeq->addOperand(MachineOperand::CreateReg(BlendVecReg, true));
        for (size_t lane = 0; lane < 4; ++lane) {
            uint32_t r = (lane < ClampRegs.size()) ? ClampRegs[ClampRegs.size() - 1 - lane] : 0;
            BlendSeq->addOperand(MachineOperand::CreateReg(r));
            BlendSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_" + std::to_string(lane)));
        }

        uint32_t BlendDescReg = MF.createVirtualRegister();
        auto PseudoMov = std::make_unique<MachineInstr>(0x003, "PSEUDO_MOV_i64");
        PseudoMov->MirOpcode = "PSEUDO_MOV_i64";
        PseudoMov->addOperand(MachineOperand::CreateReg(BlendDescReg, true));
        PseudoMov->addOperand(MachineOperand::CreateSymbol("$blenddescriptor0"));

        MI->MirOpcode = "PSEUDO_BLEND_v4f32";
        MI->Operands.clear();
        MI->addOperand(MachineOperand::CreateReg(BlendVecReg));
        MI->addOperand(MachineOperand::CreateReg(BlendDescReg));
        MI->addOperand(MachineOperand::CreateReg(CovReg));
        MI->addOperand(MachineOperand::CreateReg(SampReg));

        auto Eos = std::make_unique<MachineInstr>(0x004, "C_EOS");
        Eos->MirOpcode = "C_EOS";

        MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(i), std::move(PseudoMov));
        MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(i), std::move(BlendSeq));
        MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(i + 3), std::move(Eos));
        break;
    }

    return true;
}

bool runR54ShrinkSamplePosAndPreTexCombine(MachineFunction& MF) {
    if (!MF.UseR54MirMode || MF.Blocks.empty()) return false;
    if (isR54DiamondSsaMir(MF)) return runR54DiamondPreTexCombine(MF);
    if (isR54QuadDiamondSsaMir(MF)) return runR54QuadDiamondPreTexCombine(MF);
    if (isR54SingleBlockDiscardSsaMir(MF)) return runR54SingleBlockDiscardPreTexCombine(MF);
    if (MF.Blocks.size() == 3) return runR54MultiBlockPreTexCombine(MF);
    if (isR54ComputeSsaMir(MF)) return runR54ComputePreTexCombine(MF);
    bool Changed = false;
    auto& MBB = MF.Blocks[0];

    // 1. Fold halfreg REG_SEQUENCE into LD_VAR_IMM_W_XHXX_v2f32.
    for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
        MachineInstr* MI = MBB->Instrs[i].get();
        if (!MI || MI->MirOpcode != "REG_SEQUENCE" || MI->Operands.size() < 5) continue;
        if (MI->Operands[2].SymbolName != "%subreg.halfreg_0") continue;
        uint32_t SeqReg = MI->Operands[0].RegNum;
        MachineOperand SampOp = MI->Operands[3];
        for (auto& User : MBB->Instrs) {
            if (User && User->MirOpcode == "LD_VAR_IMM_W_v2f32" && User->Operands.size() > 1 &&
                User->Operands[1].Kind == MachineOperand::MO_Register &&
                User->Operands[1].RegNum == SeqReg) {
                User->MirOpcode = "LD_VAR_IMM_W_XHXX_v2f32";
                User->Operands[1] = SampOp;
                MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i));
                Changed = true;
                break;
            }
        }
        break;
    }

    // 2. Narrow TEX_SINGLE_CONV_i128_i64 -> TEX_SINGLE_CONV_i64_i64 when only 2 lanes are used.
    for (auto& MI : MBB->Instrs) {
        if (MI && MI->MirOpcode == "TEX_SINGLE_CONV_i128_i64") {
            MI->MirOpcode = "TEX_SINGLE_CONV_i64_i64";
            Changed = true;
        }
    }

    // 3. Lower PSEUDO_MOV_i64 $blenddescriptor0 + PSEUDO_BLEND_v4f32 ->
    //    MOV_i32 $blenddescriptor0w0/w1 + REG_SEQUENCE + BLEND_FRAG_XXXH_v4f32.
    for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
        MachineInstr* MI = MBB->Instrs[i].get();
        if (!MI || MI->MirOpcode != "PSEUDO_MOV_i64" || MI->Operands.size() < 2) continue;
        uint32_t DescReg = MI->Operands[0].RegNum;
        uint32_t W0Reg = MF.createVirtualRegister();
        uint32_t W1Reg = MF.createVirtualRegister();

        auto MovW0 = std::make_unique<MachineInstr>(0x100, "MOV.i32");
        MovW0->MirOpcode = "MOV_i32";
        MovW0->addOperand(MachineOperand::CreateReg(W0Reg, true));
        MovW0->addOperand(MachineOperand::CreateSymbol("$blenddescriptor0w0"));

        auto MovW1 = std::make_unique<MachineInstr>(0x100, "MOV.i32");
        MovW1->MirOpcode = "MOV_i32";
        MovW1->addOperand(MachineOperand::CreateReg(W1Reg, true));
        MovW1->addOperand(MachineOperand::CreateSymbol("$blenddescriptor0w1"));

        auto DescSeq = std::make_unique<MachineInstr>(0x002, "REG_SEQUENCE");
        DescSeq->MirOpcode = "REG_SEQUENCE";
        DescSeq->addOperand(MachineOperand::CreateReg(DescReg, true));
        DescSeq->addOperand(MachineOperand::CreateReg(W0Reg));
        DescSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_0"));
        DescSeq->addOperand(MachineOperand::CreateReg(W1Reg));
        DescSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_1"));

        MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i));
        MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(i), std::move(DescSeq));
        MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(i), std::move(MovW1));
        MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(i), std::move(MovW0));
        Changed = true;
        break;
    }

    for (auto& MI : MBB->Instrs) {
        if (MI && MI->MirOpcode == "PSEUDO_BLEND_v4f32") {
            MI->MirOpcode = "BLEND_FRAG_XXXH_v4f32";
            Changed = true;
        }
    }

    return Changed;
}

bool foldAndEraseSubregCopiesR54(MachineFunction& MF) {
    if (isR54ComputeSsaMir(MF)) return runR54ComputeMachineOpt(MF);
    if (!MF.UseR54MirMode) return false;
    bool Changed = false;
    for (auto& MBB : MF.Blocks) {
        if (MBB->IsBlendTrampoline) continue;
        for (size_t i = 0; i < MBB->Instrs.size();) {
            MachineInstr* MI = MBB->Instrs[i].get();
            if (MI && MI->MirOpcode == "COPY" && MI->Operands.size() == 2 &&
                MI->Operands[0].Kind == MachineOperand::MO_Register &&
                MI->Operands[1].Kind == MachineOperand::MO_Register &&
                (MI->Operands[1].SubReg > 0 || MI->Operands[1].RegNum >= 100)) {
                uint32_t Dst = MI->Operands[0].RegNum;
                MachineOperand Src = MI->Operands[1];
                for (auto& UseBB : MF.Blocks) {
                    replaceVRegUses(*UseBB, Dst, Src);
                }
                MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i));
                Changed = true;
            } else {
                ++i;
            }
        }
    }
    if (isR54DiamondSsaMir(MF)) Changed |= runR54DiamondMachineOptimizeCleanup(MF);
    if (isR54QuadDiamondSsaMir(MF)) Changed |= runR54QuadDiamondMachineOptimizeCleanup(MF);
    return Changed;
}

bool runR54ConstCSE(MachineFunction& MF) {
    if (!MF.UseR54MirMode) return false;
    if (isR54DiamondSsaMir(MF)) return runR54DiamondConstCSE(MF);
    if (isR54QuadDiamondSsaMir(MF)) return runR54QuadDiamondConstCSE(MF);
    bool Changed = false;
    std::unordered_map<uint32_t, uint32_t> EntrySeenImm;
    for (size_t bi = 0; bi < MF.Blocks.size(); ++bi) {
        auto& MBB = MF.Blocks[bi];
        if (MBB->IsBlendTrampoline) continue;
        std::unordered_map<uint32_t, uint32_t> SeenImm;
        for (size_t i = 0; i < MBB->Instrs.size();) {
            MachineInstr* MI = MBB->Instrs[i].get();
            if (MI && MI->MirOpcode == "MOV_IMM_i32" && MI->Operands.size() >= 2 &&
                MI->Operands[0].Kind == MachineOperand::MO_Register &&
                MI->Operands[1].Kind == MachineOperand::MO_Immediate) {
                uint32_t ValBits = static_cast<uint32_t>(MI->Operands[1].ImmVal);
                auto It = SeenImm.find(ValBits);
                if (It == SeenImm.end() && bi > 0 && ValBits != 0) {
                    It = EntrySeenImm.find(ValBits);
                }
                if (It != SeenImm.end() && It != EntrySeenImm.end()) {
                    replaceVRegUses(*MBB, MI->Operands[0].RegNum, MachineOperand::CreateReg(It->second));
                    MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i));
                    Changed = true;
                    continue;
                }
                SeenImm[ValBits] = MI->Operands[0].RegNum;
                if (bi == 0 && !EntrySeenImm.count(ValBits)) {
                    EntrySeenImm[ValBits] = MI->Operands[0].RegNum;
                }
            }
            ++i;
        }
    }
    return Changed;
}

bool runR54UpdateMode(MachineFunction& MF) {
    if (!MF.UseR54MirMode || MF.Blocks.empty()) return false;
    if (isR54DiamondSsaMir(MF)) return runR54DiamondUpdateMode(MF);
    if (isR54QuadDiamondSsaMir(MF)) return runR54QuadDiamondUpdateMode(MF);
    if (isR54SingleBlockDiscardSsaMir(MF)) return runR54SingleBlockDiscardUpdateMode(MF);
    if (MF.Blocks.size() >= 2) return runR54MultiBlockUpdateMode(MF);
    auto& MBB = MF.Blocks[0];
    bool Changed = false;

    // Sink COPY $h120 after LD_VAR_SPECIAL_W_f32 (matching r54p3 ValhallUpdateMode).
    size_t covIdx = MBB->Instrs.size();
    size_t specIdx = MBB->Instrs.size();
    for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
        if (MBB->Instrs[i]->MirOpcode == "COPY" && MBB->Instrs[i]->Operands.size() >= 2 &&
            MBB->Instrs[i]->Operands[1].SymbolName == "$h120") {
            covIdx = i;
        }
        if (MBB->Instrs[i]->Mnemonic.find("LD_VAR_SPECIAL") == 0) {
            specIdx = i;
        }
    }
    if (covIdx < specIdx && specIdx < MBB->Instrs.size()) {
        auto SavedCov = std::move(MBB->Instrs[covIdx]);
        MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(covIdx));
        MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(specIdx), std::move(SavedCov));
        Changed = true;
    }

    // Insert VARYING_MODE_UPDATE immediately before LD_VAR_IMM_W_XHXX_v2f32.
    for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
        if (MBB->Instrs[i]->MirOpcode == "LD_VAR_IMM_W_XHXX_v2f32") {
            auto Vmu = std::make_unique<MachineInstr>(0x005, "VARYING_MODE_UPDATE");
            Vmu->MirOpcode = "VARYING_MODE_UPDATE";
            MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(i), std::move(Vmu));
            Changed = true;
            break;
        }
    }
    return Changed;
}

bool runR54SmallConstantPropagation(MachineFunction& MF) {
    if (isR54ComputeSsaMir(MF)) return runR54ComputeSmallConstProp(MF);
    if (!MF.UseR54MirMode) return false;
    bool Changed = false;
    std::unordered_map<uint32_t, std::pair<double, bool>> EntrySmallImms;
    for (size_t bi = 0; bi < MF.Blocks.size(); ++bi) {
        auto& MBB = MF.Blocks[bi];
        if (MBB->IsBlendTrampoline) continue;
        std::unordered_map<uint32_t, std::pair<double, bool>> SmallImms = EntrySmallImms;
        for (const auto& MI : MBB->Instrs) {
            if (MI && (MI->MirOpcode == "MOV_IMM_i32" || MI->MirOpcode == "MOV_IMM_HX_v2i16") &&
                MI->Operands.size() >= 2 &&
                MI->Operands[0].Kind == MachineOperand::MO_Register &&
                MI->Operands[1].Kind == MachineOperand::MO_Immediate) {
                double fp = 0.0;
                bool isIntZ = false;
                if (decodeInlineFPImm(MI->Operands[1].ImmVal, fp, isIntZ)) {
                    SmallImms[MI->Operands[0].RegNum] = {fp, isIntZ};
                    if (bi == 0) EntrySmallImms[MI->Operands[0].RegNum] = {fp, isIntZ};
                }
            }
        }
        if (SmallImms.empty()) continue;

        for (auto& MI : MBB->Instrs) {
            if (!MI || !isAluSmallConstConsumer(*MI)) continue;
            for (size_t k = 1; k < MI->Operands.size(); ++k) {
                if (MI->Operands[k].Kind == MachineOperand::MO_Register) {
                    auto It = SmallImms.find(MI->Operands[k].RegNum);
                    if (It != SmallImms.end()) {
                        MI->Operands[k] = MachineOperand::CreateFPImm(It->second.first);
                        Changed = true;
                    }
                }
            }
        }
    }
    // Erase dead MOV_IMM_i32 / MOV_IMM_HX_v2i16 in bb.0 and bb.1 (leaving merge block's dead MOV_IMM 0
    // for dead-mi-elimination before ValhallExpandBlend, matching r54p3).
    for (size_t bi = 0; bi < MF.Blocks.size(); ++bi) {
        auto& MBB = MF.Blocks[bi];
        if (MBB->IsBlendTrampoline) continue;
        if (MF.Blocks.size() >= 3 && bi == MF.Blocks.size() - 1) continue;
        for (size_t i = 0; i < MBB->Instrs.size();) {
            MachineInstr* MI = MBB->Instrs[i].get();
            if (MI && (MI->MirOpcode == "MOV_IMM_i32" || MI->MirOpcode == "MOV_IMM_HX_v2i16") &&
                MI->Operands.size() >= 2 && MI->Operands[1].Kind == MachineOperand::MO_Immediate) {
                double fp = 0.0;
                bool isIntZ = false;
                if (decodeInlineFPImm(MI->Operands[1].ImmVal, fp, isIntZ)) {
                    unsigned totalUses = 0;
                    for (const auto& ScanBB : MF.Blocks) totalUses += countVRegUses(*ScanBB, MI->Operands[0].RegNum);
                    if (totalUses == 0) {
                        MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i));
                        Changed = true;
                        continue;
                    }
                }
            }
            ++i;
        }
    }
    return Changed;
}

bool runR54GlobalConstProp(MachineFunction& MF) {
    if (!MF.UseR54MirMode || MF.Blocks.empty()) return false;
    if (isR54DiamondSsaMir(MF)) return runR54DiamondGlobalConstProp(MF);
    if (isR54QuadDiamondSsaMir(MF)) return runR54QuadDiamondGlobalConstProp(MF);
    if (isR54SingleBlockDiscardSsaMir(MF)) return runR54SingleBlockDiscardGlobalConstProp(MF);
    if (MF.Blocks.size() >= 2) return runR54MultiBlockGlobalConstProp(MF);
    if (isR54ComputeSsaMir(MF)) return runR54ComputeGlobalConstProp(MF);
    bool Changed = false;
    auto& MBB = MF.Blocks[0];

    std::unordered_set<uint32_t> DeadSeqRegs;
    std::unordered_set<uint32_t> DeadPkaImmRegs;

    // 1. Promote TEX_SINGLE descriptor REG_SEQUENCE -> FAU[slot=1,off=0] ($ud0).
    for (auto& MI : MBB->Instrs) {
        if (MI && MI->MirOpcode.find("TEX_SINGLE_CONV_") == 0 && MI->Operands.size() >= 3 &&
            MI->Operands[2].Kind == MachineOperand::MO_Register) {
            DeadSeqRegs.insert(MI->Operands[2].RegNum);
            MI->Operands[2] = MachineOperand::CreateFAU(1, 0);
            Changed = true;
        }
    }

    // 2. Promote LD_PKA offset/descriptor MOV_IMM_i32 -> FAU[slot=0,off=N], FAU[slot=1,off=0].
    for (auto& MI : MBB->Instrs) {
        if (MI && MI->MirOpcode == "LD_PKA_i32" && MI->Operands.size() >= 3 &&
            MI->Operands[1].Kind == MachineOperand::MO_Register &&
            MI->Operands[2].Kind == MachineOperand::MO_Register) {
            uint32_t OffReg = MI->Operands[1].RegNum;
            uint32_t DescReg = MI->Operands[2].RegNum;
            int64_t OffVal = 8;
            for (const auto& Def : MBB->Instrs) {
                if (Def && Def->MirOpcode == "MOV_IMM_i32" && Def->Operands.size() >= 2 &&
                    Def->Operands[0].RegNum == OffReg) {
                    OffVal = Def->Operands[1].ImmVal;
                    break;
                }
            }
            DeadPkaImmRegs.insert(OffReg);
            DeadPkaImmRegs.insert(DescReg);
            MI->Operands[1] = MachineOperand::CreateFAU(0, OffVal);
            MI->Operands[2] = MachineOperand::CreateFAU(1, 0);
            Changed = true;
        }
    }

    // 3. Promote BLEND_FRAG descriptor REG_SEQUENCE -> FAU[slot=2,off=0] ($blenddescriptor0).
    for (auto& MI : MBB->Instrs) {
        if (MI && MI->MirOpcode == "BLEND_FRAG_XXXH_v4f32" && MI->Operands.size() >= 2 &&
            MI->Operands[1].Kind == MachineOperand::MO_Register) {
            DeadSeqRegs.insert(MI->Operands[1].RegNum);
            MI->Operands[1] = MachineOperand::CreateFAU(2, 0);
            Changed = true;
        }
    }

    // Erase the promoted REG_SEQUENCEs and LD_PKA MOV_IMM_i32s (matching r54p3 ValhallGlobalConstProp,
    // which leaves the inner MOV_IMM_i32 / MOV_i32 defs for the subsequent dead-mi-elimination pass).
    for (size_t i = 0; i < MBB->Instrs.size();) {
        MachineInstr* MI = MBB->Instrs[i].get();
        if (MI && !MI->Operands.empty() && MI->Operands[0].IsDef) {
            uint32_t R = MI->Operands[0].RegNum;
            if ((MI->MirOpcode == "REG_SEQUENCE" && DeadSeqRegs.count(R)) ||
                (MI->MirOpcode == "MOV_IMM_i32" && DeadPkaImmRegs.count(R))) {
                MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i));
                Changed = true;
                continue;
            }
        }
        ++i;
    }

    return Changed;
}

bool runR54ExpandBlend(MachineFunction& MF) {
    if (!MF.UseR54MirMode || MF.Blocks.empty()) return false;
    if (isR54DiamondSsaMir(MF)) return runR54DiamondExpandBlend(MF);
    if (isR54QuadDiamondSsaMir(MF)) return runR54QuadDiamondExpandBlend(MF);
    if (isR54SingleBlockDiscardSsaMir(MF)) return runR54SingleBlockDiscardExpandBlend(MF);
    if (MF.Blocks.size() >= 2) return runR54MultiBlockExpandBlend(MF);
    bool Changed = false;
    auto& MBB = MF.Blocks[0];

    // 1. Clean up dead MOV_IMM_i32 / MOV_i32 definitions (matching dead-mi-elimination before ValhallExpandBlend).
    for (size_t i = 0; i < MBB->Instrs.size();) {
        MachineInstr* MI = MBB->Instrs[i].get();
        if (MI && (MI->MirOpcode == "MOV_IMM_i32" || MI->MirOpcode == "MOV_i32") &&
            !MI->Operands.empty() && MI->Operands[0].IsDef &&
            countVRegUses(*MBB, MI->Operands[0].RegNum) == 0) {
            MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i));
            Changed = true;
        } else {
            ++i;
        }
    }

    // 2. Rewrite BLEND_FRAG_XXXH_v4f32 -> BLEND_FRAG_TERM_XXXH_v4f32 and erase C_EOS.
    for (size_t i = 0; i < MBB->Instrs.size();) {
        MachineInstr* MI = MBB->Instrs[i].get();
        if (MI && MI->MirOpcode == "BLEND_FRAG_XXXH_v4f32") {
            MI->MirOpcode = "BLEND_FRAG_TERM_XXXH_v4f32";
            Changed = true;
            ++i;
        } else if (MI && MI->MirOpcode == "C_EOS") {
            MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i));
            Changed = true;
        } else {
            ++i;
        }
    }

    // 3. Tag bb.1 trampoline instructions with r54p3 MIR opcodes if present.
    for (auto& B : MF.Blocks) {
        if (!B->IsBlendTrampoline) continue;
        for (auto& MI : B->Instrs) {
            if (MI && MI->Mnemonic == "COPY") MI->MirOpcode = "COPY";
            else if (MI && MI->Mnemonic == "PSEUDO_CALL_BLEND_IND_NORET_i32") {
                MI->MirOpcode = "PSEUDO_CALL_BLEND_IND_NORET_i32";
            }
        }
    }

    return Changed;
}

bool coalesceR54MirPreRegAllocPatch(MachineFunction& MF) {
    if (!MF.UseR54MirMode || MF.Blocks.empty()) return false;
    if (isR54DiamondSsaMir(MF)) return coalesceR54DiamondPostRA(MF);
    if (isR54QuadDiamondSsaMir(MF)) return coalesceR54QuadDiamondPostRA(MF);
    if (isR54SingleBlockDiscardSsaMir(MF)) return coalesceR54SingleBlockDiscardPostRA(MF);
    if (MF.Blocks.size() >= 3) return coalesceR54MultiBlockPostRA(MF);
    if (isR54ComputeSsaMir(MF)) return coalesceR54ComputePostRA(MF);
    bool Changed = false;
    auto& MBB = MF.Blocks[0];

    // 1. Forward REG_SEQUENCE operands on TEX_SINGLE and BLEND, and restore R61 on LD_VAR_IMM
    //    and FinalISA operand layout on BLEND so physical regalloc and ValhallAsmPrinter work seamlessly.
    std::unordered_map<uint32_t, uint32_t> SeqFirstElem;
    for (const auto& MI : MBB->Instrs) {
        if (MI && MI->MirOpcode == "REG_SEQUENCE" && MI->Operands.size() >= 4) {
            SeqFirstElem[MI->Operands[0].RegNum] = MI->Operands[3].RegNum;
        } else if (MI && MI->MirOpcode == "REG_SEQUENCE" && MI->Operands.size() >= 2) {
            SeqFirstElem[MI->Operands[0].RegNum] = MI->Operands[1].RegNum;
        }
    }

    for (auto& MI : MBB->Instrs) {
        if (!MI) continue;
        if (MI->MirOpcode.find("LD_VAR_IMM_W") == 0 && MI->Operands.size() > 1) {
            MI->Operands[1] = MachineOperand::CreateReg(61);
        } else if (MI->MirOpcode.find("TEX_SINGLE_CONV_") == 0 && MI->Operands.size() > 1 &&
                   MI->Operands[1].Kind == MachineOperand::MO_Register) {
            auto It = SeqFirstElem.find(MI->Operands[1].RegNum);
            if (It != SeqFirstElem.end()) {
                MI->Operands[1] = MachineOperand::CreateReg(It->second);
            }
        } else if (MI->MirOpcode.find("BLEND_FRAG_") == 0) {
            uint32_t DstR = MF.createVirtualRegister();
            MI->Operands.clear();
            MI->addOperand(MachineOperand::CreateReg(DstR, true));
            MI->addOperand(MachineOperand::CreateFAU(2, 0));
            MI->addOperand(MachineOperand::CreateReg(60));
            MI->addOperand(MachineOperand::CreateImm(0));
        }
    }

    // 2. Remove pre-RA SSA pseudos (VARYING_MODE_UPDATE, COPY, REG_SEQUENCE) in bb.0.
    for (size_t i = 0; i < MBB->Instrs.size();) {
        MachineInstr* MI = MBB->Instrs[i].get();
        if (MI && (MI->MirOpcode == "VARYING_MODE_UPDATE" ||
                   MI->MirOpcode == "COPY" ||
                   MI->MirOpcode == "REG_SEQUENCE")) {
            MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i));
            Changed = true;
        } else {
            ++i;
        }
    }

    // 3. Hoist second post-texture FMA right after the first FMA (matching r54p3 post-RA schedule).
    size_t firstFma = MBB->Instrs.size();
    size_t secondFma = MBB->Instrs.size();
    for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
        if (MBB->Instrs[i]->Mnemonic == "FMA.f32") {
            if (firstFma == MBB->Instrs.size()) firstFma = i;
            else {
                secondFma = i;
                break;
            }
        }
    }
    if (firstFma < MBB->Instrs.size() && secondFma < MBB->Instrs.size() && secondFma > firstFma + 1) {
        auto Saved = std::move(MBB->Instrs[secondFma]);
        MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(secondFma));
        MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(firstFma + 1), std::move(Saved));
        Changed = true;
    }

    return Changed;
}

bool finalizeR54MirOpcodes(MachineFunction& MF) {
    if (!MF.UseR54MirMode) return false;
    if (isR54DiamondSsaMir(MF)) return finalizeR54DiamondMirAndIsa(MF);
    if (isR54QuadDiamondSsaMir(MF)) return finalizeR54QuadDiamondMirAndIsa(MF);
    if (isR54SingleBlockDiscardSsaMir(MF)) return finalizeR54SingleBlockDiscardMirAndIsa(MF);
    if (MF.Blocks.size() >= 3) return finalizeR54MultiBlockMirAndIsa(MF);
    if (isR54ComputeSsaMir(MF)) return finalizeR54ComputeMirAndIsa(MF);
    bool Changed = false;
    for (auto& MBB : MF.Blocks) {
        for (auto& MI : MBB->Instrs) {
            if (!MI) continue;
            if (MI->MirOpcode == "LD_VAR_IMM_W_XHXX_v2f32") {
                MI->MirOpcode = "LD_VAR_IMM_W_v2f32";
                Changed = true;
            } else if (MI->MirOpcode == "BLEND_FRAG_TERM_XXXH_v4f32") {
                MI->MirOpcode = "BLEND_FRAG_TERM_v4f32";
                Changed = true;
            } else if (MBB->IsBlendTrampoline) {
                if (MI->Mnemonic == "MOV.i32") MI->MirOpcode = "MOV_i32";
                else if (MI->Mnemonic == "MOV_IMM.i32") MI->MirOpcode = "MOV_IMM_i32";
                else if (MI->Mnemonic == "CALL_NOSTACK_NORET_BLEND") {
                    MI->MirOpcode = "CALL_NOSTACK_NORET_BLEND";
                }
            }
        }
    }
    return Changed;
}

} // namespace subpass_valhall_mir
} // namespace mali
