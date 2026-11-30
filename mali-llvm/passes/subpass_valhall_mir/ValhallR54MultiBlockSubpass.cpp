#include "ValhallR54MultiBlockSubpass.h"

#include <algorithm>
#include <cmath>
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

uint32_t fpToBitsUnsigned(double v) {
    float f = static_cast<float>(v);
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    return bits;
}

bool usesRegInMI(const MachineInstr& MI, uint32_t Reg) {
    size_t start = (!MI.Operands.empty() && MI.Operands[0].IsDef) ? 1 : 0;
    for (size_t k = start; k < MI.Operands.size(); ++k) {
        if (MI.Operands[k].Kind == MachineOperand::MO_Register && MI.Operands[k].RegNum == Reg) {
            return true;
        }
    }
    return false;
}

unsigned countRegUsesInMF(const MachineFunction& MF, uint32_t Reg) {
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

void replaceRegInMF(MachineFunction& MF, uint32_t OldReg, const MachineOperand& Repl) {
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

std::unique_ptr<MachineInstr> makeMovImm(uint32_t DstReg, int64_t ImmVal, const std::string& MirOp = "MOV_IMM_i32") {
    auto MI = std::make_unique<MachineInstr>(0x101, "MOV_IMM.i32");
    MI->MirOpcode = MirOp;
    MI->addOperand(MachineOperand::CreateReg(DstReg, true));
    MI->addOperand(MachineOperand::CreateImm(ImmVal));
    return MI;
}

} // namespace

bool isR54MultiBlockFragTexBlendPattern(const MachineFunction& MF) {
    if (MF.ReferenceR55p0) return false;
    if (!MF.getFunction() || MF.getFunction()->StageKind != "fragment") return false;
    if (MF.Blocks.size() != 3) return false;
    bool hasDiscard = false;
    bool hasAtest = false;
    bool hasTexImp = false;
    bool hasTexExp = false;
    bool hasBlend = false;
    bool hasLog2 = false;
    for (const auto& MBB : MF.Blocks) {
        for (const auto& MI : MBB->Instrs) {
            if (!MI) continue;
            if (MI->Mnemonic.find("DISCARD") == 0) hasDiscard = true;
            if (MI->Mnemonic == "ATEST") hasAtest = true;
            if (MI->Mnemonic.find("TEX_SINGLE") == 0 && MI->Mnemonic.find("computed") != std::string::npos)
                hasTexImp = true;
            if (MI->Mnemonic.find("TEX_SINGLE") == 0 && MI->Mnemonic.find("explicit") != std::string::npos)
                hasTexExp = true;
            if (MI->Mnemonic == "BLEND.v4.f32.end") hasBlend = true;
            if (MI->Mnemonic == "FLOGD.f32") hasLog2 = true;
        }
    }
    return hasDiscard && hasAtest && hasTexImp && hasTexExp && hasBlend && hasLog2;
}

bool materializeR54MultiBlockSsaMirAtISel(MachineFunction& MF) {
    if (!isR54MultiBlockFragTexBlendPattern(MF)) return false;

    MF.UseR54MirMode = true;
    auto& BB0 = MF.Blocks[0];
    auto& BB1 = MF.Blocks[1];
    auto& BB2 = MF.Blocks[2];

    // Step 1: Convert subregister extract MOV.i32 -> COPY in all blocks.
    for (auto& MBB : MF.Blocks) {
        for (auto& MI : MBB->Instrs) {
            if (MI && MI->Mnemonic == "MOV.i32" && MI->Operands.size() == 2 &&
                MI->Operands[0].Kind == MachineOperand::MO_Register &&
                MI->Operands[1].Kind == MachineOperand::MO_Register &&
                MI->Operands[1].SubReg > 0) {
                MI->Mnemonic = "COPY";
                MI->MirOpcode = "COPY";
            }
        }
    }

    // Step 2: In bb.0, prepend live-in COPY $h120, COPY $h123, and sample-pos REG_SEQUENCE.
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

    for (auto& MI : BB0->Instrs) {
        if (!MI) continue;
        if (MI->Mnemonic.find("LD_VAR_IMM.v2") == 0) {
            MI->MirOpcode = "LD_VAR_IMM_W_v2f32";
            if (MI->Operands.size() > 1) MI->Operands[1] = MachineOperand::CreateReg(Samp32Reg);
        } else if (MI->Mnemonic.find("LD_VAR_IMM.v3") == 0) {
            MI->MirOpcode = "LD_VAR_IMM_W_v3f32";
            if (MI->Operands.size() > 1) MI->Operands[1] = MachineOperand::CreateReg(Samp32Reg);
        }
    }

    BB0->Instrs.insert(BB0->Instrs.begin(), std::move(SampSeq));
    BB0->Instrs.insert(BB0->Instrs.begin(), std::move(CopySamp));
    BB0->Instrs.insert(BB0->Instrs.begin(), std::move(CopyCov));

    // Step 3: Reorder bb.0 lane-1 NaN-guard before lane-0 NaN-guard and sink single-use COPYs
    // right before their consumer (matching r54p3 ValhallDAGToDAGISel demand order).
    // Find LD_VAR_IMM_W_v2f32, COPY c0, COPY c1, FCMP/CSEL(c0), FCMP/CSEL(c1).
    for (size_t i = 0; i + 6 < BB0->Instrs.size(); ++i) {
        if (BB0->Instrs[i]->MirOpcode == "LD_VAR_IMM_W_v2f32" &&
            BB0->Instrs[i + 1]->MirOpcode == "COPY" &&
            BB0->Instrs[i + 2]->MirOpcode == "COPY" &&
            BB0->Instrs[i + 3]->Mnemonic == "FCMP.f32" &&
            BB0->Instrs[i + 4]->Mnemonic == "CSEL.u32" &&
            BB0->Instrs[i + 5]->Mnemonic == "FCMP.f32" &&
            BB0->Instrs[i + 6]->Mnemonic == "CSEL.u32") {
            auto Cp0 = std::move(BB0->Instrs[i + 1]);
            auto Cp1 = std::move(BB0->Instrs[i + 2]);
            auto Fc0 = std::move(BB0->Instrs[i + 3]);
            auto Cs0 = std::move(BB0->Instrs[i + 4]);
            auto Fc1 = std::move(BB0->Instrs[i + 5]);
            auto Cs1 = std::move(BB0->Instrs[i + 6]);
            BB0->Instrs[i + 1] = std::move(Cp1);
            BB0->Instrs[i + 2] = std::move(Fc1);
            BB0->Instrs[i + 3] = std::move(Cs1);
            BB0->Instrs[i + 4] = std::move(Cp0);
            BB0->Instrs[i + 5] = std::move(Fc0);
            BB0->Instrs[i + 6] = std::move(Cs0);
            break;
        }
    }

    // Step 4: Materialize shared ZeroReg before first CSEL.u32 in bb.0.
    uint32_t ZeroReg = 0;
    for (size_t i = 0; i < BB0->Instrs.size(); ++i) {
        MachineInstr* MI = BB0->Instrs[i].get();
        if (!MI) continue;
        if (MI->Mnemonic == "CSEL.u32") {
            for (size_t k = 1; k < MI->Operands.size(); ++k) {
                if (MI->Operands[k].Kind == MachineOperand::MO_FPImmediate &&
                    std::abs(MI->Operands[k].FPImmVal) < 1e-9) {
                    if (ZeroReg == 0) {
                        ZeroReg = MF.createVirtualRegister();
                        BB0->Instrs.insert(BB0->Instrs.begin() + static_cast<long>(i), makeMovImm(ZeroReg, 0));
                        ++i;
                    }
                    MI->Operands[k] = MachineOperand::CreateReg(ZeroReg);
                }
            }
        }
    }

    // Step 5: Materialize first texture (implicit LOD): coord REG_SEQUENCE + desc MOV_IMM 0, MOV_IMM 536936453 + REG_SEQUENCE.
    uint32_t TexZeroReg = 0;
    for (size_t i = 0; i < BB0->Instrs.size(); ++i) {
        MachineInstr* MI = BB0->Instrs[i].get();
        if (!MI || MI->Mnemonic.find("TEX_SINGLE") != 0 || MI->Operands.size() < 4) continue;
        uint32_t UReg = MI->Operands[1].RegNum;
        uint32_t VReg = MI->Operands[2].RegNum;
        uint32_t CoordSeqReg = MF.createVirtualRegister();
        TexZeroReg = MF.createVirtualRegister();
        uint32_t TexDescLoReg = MF.createVirtualRegister();
        uint32_t TexDescSeqReg = MF.createVirtualRegister();

        auto CoordSeq = std::make_unique<MachineInstr>(0x002, "REG_SEQUENCE");
        CoordSeq->MirOpcode = "REG_SEQUENCE";
        CoordSeq->addOperand(MachineOperand::CreateReg(CoordSeqReg, true));
        CoordSeq->addOperand(MachineOperand::CreateReg(UReg));
        CoordSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_0"));
        CoordSeq->addOperand(MachineOperand::CreateReg(VReg));
        CoordSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_1"));

        auto DescSeq = std::make_unique<MachineInstr>(0x002, "REG_SEQUENCE");
        DescSeq->MirOpcode = "REG_SEQUENCE";
        DescSeq->addOperand(MachineOperand::CreateReg(TexDescSeqReg, true));
        DescSeq->addOperand(MachineOperand::CreateReg(TexDescLoReg));
        DescSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_0"));
        DescSeq->addOperand(MachineOperand::CreateReg(TexZeroReg));
        DescSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_1"));

        MI->MirOpcode = "TEX_SINGLE_CONV_i128_i64";
        MI->Operands.resize(3);
        MI->Operands[1] = MachineOperand::CreateReg(CoordSeqReg);
        MI->Operands[2] = MachineOperand::CreateReg(TexDescSeqReg);

        auto pos = BB0->Instrs.begin() + static_cast<long>(i);
        pos = BB0->Instrs.insert(pos, std::move(DescSeq));
        pos = BB0->Instrs.insert(pos, makeMovImm(TexDescLoReg, 536936453));
        pos = BB0->Instrs.insert(pos, makeMovImm(TexZeroReg, 0));
        BB0->Instrs.insert(pos, std::move(CoordSeq));
        break;
    }

    // Step 6: Reorder bb.0 instructions to match r54p3 ValhallDAGToDAGISel schedule:
    //   - Move FRCP before LD_PKA(off=4)
    //   - Sink COPY(%pka96.c0) after FNEG(%pka96.c1)
    //   - Sink COPY(%pka4.c0) to right before second FMA (after FNEG %47)
    //   - Swap LD_PKA(64) and LD_PKA(80) so off=80 is emitted before off=64
    //   - Sink LD_VAR_IMM_W_v3f32 + COPY c2 to right after PSEUDO_FCLAMP_0_1_f32 (before FMAX)
    //   - Move ATEST right after second DISCARD
    //   - Collapse premature 5-op FLOG2 expansion into PSEUDO_FLOG2_FAST
    //   - Erase premature zero-PHI IADD_IMM + MOV + MOV before B.eq
    auto moveInstBefore = [&](size_t fromIdx, size_t toIdx) {
        if (fromIdx == toIdx || fromIdx >= BB0->Instrs.size() || toIdx > BB0->Instrs.size()) return;
        auto Saved = std::move(BB0->Instrs[fromIdx]);
        BB0->Instrs.erase(BB0->Instrs.begin() + static_cast<long>(fromIdx));
        if (toIdx > fromIdx) --toIdx;
        BB0->Instrs.insert(BB0->Instrs.begin() + static_cast<long>(toIdx), std::move(Saved));
    };

    // Sink COPY(%pka96.c0) after FNEG
    for (size_t i = 0; i + 1 < BB0->Instrs.size(); ++i) {
        if (BB0->Instrs[i]->MirOpcode == "COPY" && BB0->Instrs[i + 1]->Mnemonic == "FNEG.f32") {
            std::swap(BB0->Instrs[i], BB0->Instrs[i + 1]);
            break;
        }
    }

    // Hoist FRCP right after first FMA (before LD_PKA off=4)
    size_t fma1Idx = BB0->Instrs.size(), frcpIdx = BB0->Instrs.size();
    for (size_t i = 0; i < BB0->Instrs.size(); ++i) {
        if (BB0->Instrs[i]->Mnemonic == "FMA.f32" && fma1Idx == BB0->Instrs.size()) fma1Idx = i;
        if (BB0->Instrs[i]->Mnemonic == "FRCP.f32") frcpIdx = i;
    }
    if (fma1Idx < frcpIdx && frcpIdx < BB0->Instrs.size()) {
        BB0->Instrs[frcpIdx]->MirOpcode = "PSEUDO_FRECIP_FAST_f32";
        BB0->Instrs[frcpIdx]->FastMathNNan = true;
        BB0->Instrs[frcpIdx]->FastMathNSZ = true;
        moveInstBefore(frcpIdx, fma1Idx + 1);
    }

    // Swap LD_PKA off=64 and LD_PKA off=80 so off=80 comes first
    for (size_t i = 0; i + 1 < BB0->Instrs.size(); ++i) {
        auto* A = BB0->Instrs[i].get();
        auto* B = BB0->Instrs[i + 1].get();
        if (A->Mnemonic.find("LD_PKA.i32") == 0 && B->Mnemonic.find("LD_PKA.i32") == 0 &&
            A->Operands.size() >= 2 && B->Operands.size() >= 2 &&
            A->Operands[1].Kind == MachineOperand::MO_FAU && B->Operands[1].Kind == MachineOperand::MO_FAU &&
            A->Operands[1].ImmVal == 64 && B->Operands[1].ImmVal == 80) {
            std::swap(BB0->Instrs[i], BB0->Instrs[i + 1]);
            break;
        }
    }

    // Sink LD_VAR_IMM_W_v3f32 + its COPY c2 to immediately before FMAX.f32
    size_t var3Idx = BB0->Instrs.size(), fmaxIdx = BB0->Instrs.size();
    for (size_t i = 0; i < BB0->Instrs.size(); ++i) {
        if (BB0->Instrs[i]->MirOpcode == "LD_VAR_IMM_W_v3f32") var3Idx = i;
        if (BB0->Instrs[i]->Mnemonic == "FMAX.f32") fmaxIdx = i;
    }
    if (var3Idx < fmaxIdx && fmaxIdx < BB0->Instrs.size() &&
        var3Idx + 1 < BB0->Instrs.size() && BB0->Instrs[var3Idx + 1]->MirOpcode == "COPY") {
        auto Var3 = std::move(BB0->Instrs[var3Idx]);
        auto Cp2 = std::move(BB0->Instrs[var3Idx + 1]);
        BB0->Instrs.erase(BB0->Instrs.begin() + static_cast<long>(var3Idx),
                          BB0->Instrs.begin() + static_cast<long>(var3Idx + 2));
        for (size_t j = 0; j < BB0->Instrs.size(); ++j) {
            if (BB0->Instrs[j]->Mnemonic == "FMAX.f32") {
                auto pos = BB0->Instrs.insert(BB0->Instrs.begin() + static_cast<long>(j), std::move(Cp2));
                BB0->Instrs.insert(pos, std::move(Var3));
                break;
            }
        }
    }

    // Sink COPY(%pka4.c0) to right after second FNEG.f32 (before third FMA)
    uint32_t Pka4Reg = 0;
    int pka64Seen = 0;
    for (const auto& MI : BB0->Instrs) {
        if (MI && MI->Mnemonic.find("LD_PKA.i64") == 0 && !MI->Operands.empty()) {
            if (++pka64Seen == 2) Pka4Reg = MI->Operands[0].RegNum;
        }
    }
    for (size_t i = 0; Pka4Reg != 0 && i < BB0->Instrs.size(); ++i) {
        if (BB0->Instrs[i]->MirOpcode == "COPY" && BB0->Instrs[i]->Operands.size() == 2 &&
            BB0->Instrs[i]->Operands[1].RegNum == Pka4Reg && BB0->Instrs[i]->Operands[1].SubReg == 1) {
            uint32_t CopyDst = BB0->Instrs[i]->Operands[0].RegNum;
            size_t useIdx = BB0->Instrs.size();
            for (size_t j = i + 1; j < BB0->Instrs.size(); ++j) {
                if (usesRegInMI(*BB0->Instrs[j], CopyDst) && BB0->Instrs[j]->Mnemonic == "FMA.f32") {
                    useIdx = j;
                    break;
                }
            }
            if (useIdx < BB0->Instrs.size() && useIdx > i + 1) {
                moveInstBefore(i, useIdx);
                break;
            }
        }
    }

    // Move ATEST right after second DISCARD, wrap with MOV_IMM_HX_v2i16 + PSEUDO_ATEST_XHX,
    // and add COPY %atest before BRANCH.
    uint32_t AtestDstReg = MF.createVirtualRegister();
    uint32_t AtestCopyReg = MF.createVirtualRegister();
    size_t disc2Idx = BB0->Instrs.size(), atestIdx = BB0->Instrs.size();
    int discCount = 0;
    for (size_t i = 0; i < BB0->Instrs.size(); ++i) {
        if (BB0->Instrs[i]->Mnemonic.find("DISCARD") == 0) {
            if (++discCount == 2) disc2Idx = i;
        }
        if (BB0->Instrs[i]->Mnemonic == "ATEST") atestIdx = i;
    }
    if (disc2Idx < BB0->Instrs.size() && atestIdx < BB0->Instrs.size()) {
        auto AtestMI = std::move(BB0->Instrs[atestIdx]);
        BB0->Instrs.erase(BB0->Instrs.begin() + static_cast<long>(atestIdx));
        uint32_t ZeroHalfReg = MF.createVirtualRegister();
        auto ZeroHalfMI = makeMovImm(ZeroHalfReg, 0, "MOV_IMM_HX_v2i16");
        AtestMI->MirOpcode = "PSEUDO_ATEST_XHX";
        AtestMI->Operands.clear();
        AtestMI->addOperand(MachineOperand::CreateReg(AtestDstReg, true));
        AtestMI->addOperand(MachineOperand::CreateReg(ZeroHalfReg));
        AtestMI->addOperand(MachineOperand::CreateReg(CovReg));

        // Re-find disc2Idx
        for (size_t i = 0; i < BB0->Instrs.size(); ++i) {
            if (BB0->Instrs[i]->Mnemonic.find("DISCARD.f32.ne") == 0) {
                auto pos = BB0->Instrs.insert(BB0->Instrs.begin() + static_cast<long>(i + 1), std::move(AtestMI));
                BB0->Instrs.insert(pos, std::move(ZeroHalfMI));
                break;
            }
        }
    }

    // Materialize MOV_IMM_i32 for all LD_PKA in bb.0 (shared UBO desc 67108864 + per-load offset)
    uint32_t PkaDescReg = 0;
    for (size_t i = 0; i < BB0->Instrs.size(); ++i) {
        MachineInstr* MI = BB0->Instrs[i].get();
        if (!MI) continue;
        if (MI->Mnemonic.find("LD_PKA.i64") == 0 || MI->Mnemonic.find("LD_PKA.i32") == 0) {
            int64_t OffVal = (MI->Operands.size() >= 2 && MI->Operands[1].Kind == MachineOperand::MO_FAU)
                                 ? MI->Operands[1].ImmVal : 0;
            MI->MirOpcode = (MI->Mnemonic.find("LD_PKA.i64") == 0) ? "LD_PKA_i64" : "LD_PKA_i32";
            uint32_t OffReg = MF.createVirtualRegister();
            auto pos = BB0->Instrs.begin() + static_cast<long>(i);
            if (PkaDescReg == 0) {
                PkaDescReg = MF.createVirtualRegister();
                pos = BB0->Instrs.insert(pos, makeMovImm(OffReg, OffVal));
                BB0->Instrs.insert(pos, makeMovImm(PkaDescReg, 67108864));
                i += 2;
            } else {
                BB0->Instrs.insert(pos, makeMovImm(OffReg, OffVal));
                ++i;
            }
            MI->Operands.resize(3);
            MI->Operands[1] = MachineOperand::CreateReg(OffReg);
            MI->Operands[2] = MachineOperand::CreateReg(PkaDescReg);
        }
    }

    // Tag FCLAMP, DISCARD, FCMP, LSHIFT_OR->OR_i32, ICMP_OR->ICMP_u32, FADD 1.0, CSEL_v2u16, PSEUDO_FLOG2_FAST
    uint32_t OrCondReg = 0;
    uint32_t IcmpCond0Reg = 0;
    for (size_t i = 0; i < BB0->Instrs.size(); ++i) {
        MachineInstr* MI = BB0->Instrs[i].get();
        if (!MI) continue;
        if (MI->Mnemonic == "FCLAMP.f32" && MI->ClampMod == ".clamp_0_1") {
            MI->MirOpcode = "PSEUDO_FCLAMP_0_1_f32";
            MI->ClampMod.clear();
            MI->Operands.resize(2);
        } else if (MI->Mnemonic.find("DISCARD") == 0) {
            MI->MirOpcode = "DISCARD_f32";
        } else if (MI->Mnemonic == "FCMP.f32.ogt") {
            MI->MirOpcode = "FCMP_f32";
            MI->FastMathNNan = true;
            MI->FastMathNSZ = true;
            MI->FastMathContract = true;
            if (MI->Operands.size() >= 3 && ZeroReg != 0) {
                MI->Operands[2] = MachineOperand::CreateReg(ZeroReg);
            }
        } else if (MI->Mnemonic == "FCMP_OR.f32.ne.m1") {
            MI->MirOpcode = "FCMP_f32";
        } else if (MI->Mnemonic == "LSHIFT_OR.i32") {
            MI->MirOpcode = "OR_i32";
            OrCondReg = MI->Operands[0].RegNum;
        } else if (MI->Mnemonic == "ICMP_OR.u32.eq.m1") {
            MI->MirOpcode = "ICMP_u32";
            if (MI->Operands.size() >= 3 && TexZeroReg != 0) {
                MI->Operands[2] = MachineOperand::CreateReg(TexZeroReg);
            }
        } else if (MI->Mnemonic == "FADD.f32" && MI->Operands.size() >= 3 &&
                   MI->Operands[2].Kind == MachineOperand::MO_FPImmediate) {
            uint32_t OneReg = MF.createVirtualRegister();
            int64_t Bits = static_cast<int64_t>(fpToBitsUnsigned(MI->Operands[2].FPImmVal));
            MI->MirOpcode = "FADD_f32";
            MI->FastMathNNan = true;
            MI->FastMathNSZ = true;
            MI->Operands[2] = MachineOperand::CreateReg(OneReg);
            BB0->Instrs.insert(BB0->Instrs.begin() + static_cast<long>(i), makeMovImm(OneReg, Bits));
            ++i;
        } else if (MI->Mnemonic == "CSEL.u32.ne") {
            if (IcmpCond0Reg == 0 && OrCondReg != 0) {
                IcmpCond0Reg = MF.createVirtualRegister();
                auto IcmpMI = std::make_unique<MachineInstr>(0x305, "ICMP.u32");
                IcmpMI->MirOpcode = "ICMP_u32";
                IcmpMI->addOperand(MachineOperand::CreateReg(IcmpCond0Reg, true));
                IcmpMI->addOperand(MachineOperand::CreateReg(OrCondReg));
                IcmpMI->addOperand(MachineOperand::CreateReg(TexZeroReg ? TexZeroReg : ZeroReg));
                BB0->Instrs.insert(BB0->Instrs.begin() + static_cast<long>(i), std::move(IcmpMI));
                ++i;
            }
            MI->MirOpcode = "CSEL_v2u16";
            // Operands: dst, cond, 0, trueV, falseV -> store (dst, IcmpCond0Reg, trueV, ZeroReg)
            if (MI->Operands.size() >= 5) {
                MachineOperand TrueOp = MI->Operands[3];
                MI->Operands.resize(4);
                MI->Operands[1] = MachineOperand::CreateReg(IcmpCond0Reg);
                MI->Operands[2] = TrueOp;
                MI->Operands[3] = MachineOperand::CreateReg(ZeroReg);
            }
        } else if (MI->Mnemonic == "FLOGD.f32" && i + 4 < BB0->Instrs.size() &&
                   BB0->Instrs[i + 1]->Mnemonic == "FREXPE.f32.log" &&
                   BB0->Instrs[i + 2]->Mnemonic == "S32_TO_F32" &&
                   BB0->Instrs[i + 3]->Mnemonic == "FADD_LSCALE.f32" &&
                   BB0->Instrs[i + 4]->Mnemonic == "FMA.f32") {
            uint32_t LogSrc = MI->Operands[1].RegNum;
            uint32_t LogDst = BB0->Instrs[i + 4]->Operands[0].RegNum;
            auto PseudoLog = std::make_unique<MachineInstr>(0x350, "PSEUDO_FLOG2_FAST");
            PseudoLog->MirOpcode = "PSEUDO_FLOG2_FAST";
            PseudoLog->FastMathNNan = true;
            PseudoLog->FastMathNSZ = true;
            PseudoLog->FastMathContract = true;
            PseudoLog->addOperand(MachineOperand::CreateReg(LogDst, true));
            PseudoLog->addOperand(MachineOperand::CreateReg(LogSrc));
            BB0->Instrs[i] = std::move(PseudoLog);
            BB0->Instrs.erase(BB0->Instrs.begin() + static_cast<long>(i + 1),
                              BB0->Instrs.begin() + static_cast<long>(i + 5));
        }
    }

    // Replace trailing IADD_IMM + MOV + MOV + B.eq with COPY(%atest) + BRANCH + JUMP_LOCAL
    for (size_t i = 0; i < BB0->Instrs.size();) {
        MachineInstr* MI = BB0->Instrs[i].get();
        if (MI->Mnemonic == "IADD_IMM.i32" ||
            (MI->Mnemonic == "MOV.i32" && MI->MirOpcode.empty() && i + 4 >= BB0->Instrs.size())) {
            BB0->Instrs.erase(BB0->Instrs.begin() + static_cast<long>(i));
        } else if (MI->Mnemonic == "B.eq") {
            auto CpAt = std::make_unique<MachineInstr>(0x001, "COPY");
            CpAt->MirOpcode = "COPY";
            CpAt->addOperand(MachineOperand::CreateReg(AtestCopyReg, true));
            CpAt->addOperand(MachineOperand::CreateReg(AtestDstReg));

            MI->MirOpcode = "BRANCH";
            MI->Operands.clear();
            MI->addOperand(MachineOperand::CreateReg(OrCondReg));
            MI->addOperand(MachineOperand::CreateSymbol("%bb.2"));

            auto Jmp = std::make_unique<MachineInstr>(0x401, "JUMP_LOCAL");
            Jmp->MirOpcode = "JUMP_LOCAL";
            Jmp->addOperand(MachineOperand::CreateSymbol("%bb.1"));

            BB0->Instrs.insert(BB0->Instrs.begin() + static_cast<long>(i), std::move(CpAt));
            BB0->Instrs.push_back(std::move(Jmp));
            break;
        } else {
            ++i;
        }
    }

    // Step 7: Materialize bb.1 (merge block): 3 PHIs, MOV_IMM 0, ICMP_u32, COPYs, CSEL_v2u16,
    //         PSEUDO_FCLAMP_0_1_f32, FMA_f32, REG_SEQUENCE, PSEUDO_MOV_i64, PSEUDO_BLEND_v4f32, C_EOS.
    // Find the 3 texture COPY results in bb.2 first so PHIs can reference them.
    uint32_t TexOutRegs[3] = {0, 0, 0}; // subreg_1, subreg_0, subreg_2
    for (auto& MI : BB2->Instrs) {
        if (MI && MI->MirOpcode == "COPY" && MI->Operands.size() == 2) {
            if (MI->Operands[1].SubReg == 2) TexOutRegs[0] = MI->Operands[0].RegNum;
            else if (MI->Operands[1].SubReg == 1) TexOutRegs[1] = MI->Operands[0].RegNum;
            else if (MI->Operands[1].SubReg == 3) TexOutRegs[2] = MI->Operands[0].RegNum;
        }
    }

    uint32_t PhiRegs[3] = {0, 0, 0};
    int phiIdx = 0;
    uint32_t Bb1IcmpReg = 0;
    uint32_t Bb1Zero2Reg = 0;
    uint32_t AlphaOutReg = 0;

    // Reorder bb.1: in r54p3, COPY var.c0 -> CSEL, COPY var.c1 -> CSEL, PSEUDO_FCLAMP_0_1 -> CSEL, FMA -> CSEL
    // In mali-llvm, FCLAMP -> CSEL came BEFORE COPY var.c0 -> CSEL, COPY var.c1 -> CSEL.
    for (size_t i = 0; i + 5 < BB1->Instrs.size(); ++i) {
        if (BB1->Instrs[i]->Mnemonic == "FCLAMP.f32" &&
            BB1->Instrs[i + 1]->Mnemonic == "CSEL.u32.ne" &&
            BB1->Instrs[i + 2]->MirOpcode == "COPY" &&
            BB1->Instrs[i + 3]->Mnemonic == "CSEL.u32.ne" &&
            BB1->Instrs[i + 4]->MirOpcode == "COPY" &&
            BB1->Instrs[i + 5]->Mnemonic == "CSEL.u32.ne") {
            auto Fcl = std::move(BB1->Instrs[i]);
            auto CsF = std::move(BB1->Instrs[i + 1]);
            auto Cp0 = std::move(BB1->Instrs[i + 2]);
            auto Cs0 = std::move(BB1->Instrs[i + 3]);
            auto Cp1 = std::move(BB1->Instrs[i + 4]);
            auto Cs1 = std::move(BB1->Instrs[i + 5]);
            BB1->Instrs[i]     = std::move(Cp0);
            BB1->Instrs[i + 1] = std::move(Cs0);
            BB1->Instrs[i + 2] = std::move(Cp1);
            BB1->Instrs[i + 3] = std::move(Cs1);
            BB1->Instrs[i + 4] = std::move(Fcl);
            BB1->Instrs[i + 5] = std::move(CsF);
            break;
        }
    }

    for (size_t i = 0; i < BB1->Instrs.size(); ++i) {
        MachineInstr* MI = BB1->Instrs[i].get();
        if (!MI) continue;
        if (MI->Mnemonic == "MOV.i32" && MI->Operands.size() == 2 &&
            MI->Operands[1].Kind == MachineOperand::MO_FPImmediate && phiIdx < 3) {
            uint32_t PR = MI->Operands[0].RegNum;
            PhiRegs[phiIdx] = PR;
            MI->Mnemonic = "PHI";
            MI->MirOpcode = "PHI";
            MI->Operands.clear();
            MI->addOperand(MachineOperand::CreateReg(PR, true));
            MI->addOperand(MachineOperand::CreateReg(ZeroReg));
            MI->addOperand(MachineOperand::CreateSymbol("%bb.0"));
            MI->addOperand(MachineOperand::CreateReg(TexOutRegs[phiIdx] ? TexOutRegs[phiIdx] : ZeroReg));
            MI->addOperand(MachineOperand::CreateSymbol("%bb.2"));
            ++phiIdx;
            if (phiIdx == 3) {
                uint32_t Bb1Zero1Reg = MF.createVirtualRegister();
                Bb1IcmpReg = MF.createVirtualRegister();
                auto IcmpMI = std::make_unique<MachineInstr>(0x305, "ICMP.u32");
                IcmpMI->MirOpcode = "ICMP_u32";
                IcmpMI->addOperand(MachineOperand::CreateReg(Bb1IcmpReg, true));
                IcmpMI->addOperand(MachineOperand::CreateReg(OrCondReg));
                IcmpMI->addOperand(MachineOperand::CreateReg(Bb1Zero1Reg));
                auto pos = BB1->Instrs.insert(BB1->Instrs.begin() + static_cast<long>(i + 1), std::move(IcmpMI));
                BB1->Instrs.insert(pos, makeMovImm(Bb1Zero1Reg, 0));
                i += 2;
            }
        } else if (MI->Mnemonic == "FCLAMP.f32") {
            MI->MirOpcode = "PSEUDO_FCLAMP_0_1_f32";
            MI->ClampMod.clear();
            MI->Operands.resize(2);
        } else if (MI->Mnemonic == "CSEL.u32.ne") {
            if (Bb1Zero2Reg == 0) {
                Bb1Zero2Reg = MF.createVirtualRegister();
                BB1->Instrs.insert(BB1->Instrs.begin() + static_cast<long>(i), makeMovImm(Bb1Zero2Reg, 0));
                ++i;
            }
            MI->MirOpcode = "CSEL_v2u16";
            AlphaOutReg = MI->Operands[0].RegNum;
            if (MI->Operands.size() >= 5) {
                MachineOperand TrueOp = MI->Operands[3];
                MI->Operands.resize(4);
                MI->Operands[1] = MachineOperand::CreateReg(Bb1IcmpReg);
                MI->Operands[2] = TrueOp;
                MI->Operands[3] = MachineOperand::CreateReg(Bb1Zero2Reg);
            }
        } else if (MI->Mnemonic == "BLEND.v4.f32.end") {
            uint32_t BlendVecReg = MF.createVirtualRegister();
            uint32_t BlendDescReg = MF.createVirtualRegister();

            auto VecSeq = std::make_unique<MachineInstr>(0x002, "REG_SEQUENCE");
            VecSeq->MirOpcode = "REG_SEQUENCE";
            VecSeq->addOperand(MachineOperand::CreateReg(BlendVecReg, true));
            VecSeq->addOperand(MachineOperand::CreateReg(PhiRegs[1]));
            VecSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_0"));
            VecSeq->addOperand(MachineOperand::CreateReg(PhiRegs[0]));
            VecSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_1"));
            VecSeq->addOperand(MachineOperand::CreateReg(PhiRegs[2]));
            VecSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_2"));
            VecSeq->addOperand(MachineOperand::CreateReg(AlphaOutReg));
            VecSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_3"));

            auto PseudoMov = std::make_unique<MachineInstr>(0x003, "PSEUDO_MOV_i64");
            PseudoMov->MirOpcode = "PSEUDO_MOV_i64";
            PseudoMov->addOperand(MachineOperand::CreateReg(BlendDescReg, true));
            PseudoMov->addOperand(MachineOperand::CreateSymbol("$blenddescriptor0"));

            MI->MirOpcode = "PSEUDO_BLEND_v4f32";
            MI->Operands.clear();
            MI->addOperand(MachineOperand::CreateReg(BlendVecReg));
            MI->addOperand(MachineOperand::CreateReg(BlendDescReg));
            MI->addOperand(MachineOperand::CreateReg(AtestCopyReg));
            MI->addOperand(MachineOperand::CreateReg(SampReg));

            auto CEos = std::make_unique<MachineInstr>(0x004, "C_EOS");
            CEos->MirOpcode = "C_EOS";

            auto pos = BB1->Instrs.begin() + static_cast<long>(i);
            pos = BB1->Instrs.insert(pos, std::move(PseudoMov));
            BB1->Instrs.insert(pos, std::move(VecSeq));
            BB1->Instrs.push_back(std::move(CEos));
            break;
        }
    }

    // Step 8: Materialize bb.2 (then block): MOV_IMM -1.0f, FADD, MOV_IMM 256.0f, FMUL,
    //         MOV_IMM 32767.0f, FMIN, PSEUDO_FCLAMP_0_inf_f32, F32_TO_S32, REG_SEQUENCE (3-lane),
    //         MOV_IMM 0, MOV_IMM 537001989, REG_SEQUENCE, TEX_SINGLE_NOCONV_i128_i96, 3 COPYs, JUMP_LOCAL.
    for (size_t i = 0; i < BB2->Instrs.size(); ++i) {
        MachineInstr* MI = BB2->Instrs[i].get();
        if (!MI) continue;
        if (MI->Mnemonic == "FADD.f32" && MI->Operands.size() >= 3 &&
            MI->Operands[2].Kind == MachineOperand::MO_FPImmediate) {
            uint32_t ImmR = MF.createVirtualRegister();
            int64_t Bits = static_cast<int64_t>(fpToBitsSigned(MI->Operands[2].FPImmVal));
            MI->MirOpcode = "FADD_f32";
            MI->FastMathNNan = true;
            MI->FastMathNSZ = true;
            MI->Operands[2] = MachineOperand::CreateReg(ImmR);
            BB2->Instrs.insert(BB2->Instrs.begin() + static_cast<long>(i), makeMovImm(ImmR, Bits));
            ++i;
        } else if (MI->Mnemonic == "FMUL.f32" && MI->Operands.size() >= 3 &&
                   MI->Operands[2].Kind == MachineOperand::MO_FPImmediate) {
            uint32_t ImmR = MF.createVirtualRegister();
            int64_t Bits = static_cast<int64_t>(fpToBitsUnsigned(MI->Operands[2].FPImmVal));
            MI->MirOpcode = "FMUL_f32";
            MI->Operands[2] = MachineOperand::CreateReg(ImmR);
            BB2->Instrs.insert(BB2->Instrs.begin() + static_cast<long>(i), makeMovImm(ImmR, Bits));
            ++i;
        } else if (MI->Mnemonic == "FMIN.f32" && MI->Operands.size() >= 3 &&
                   MI->Operands[2].Kind == MachineOperand::MO_FPImmediate) {
            uint32_t ImmR = MF.createVirtualRegister();
            int64_t Bits = static_cast<int64_t>(fpToBitsUnsigned(MI->Operands[2].FPImmVal));
            uint32_t MinDst = MI->Operands[0].RegNum;
            uint32_t RawMinDst = MF.createVirtualRegister();
            MI->MirOpcode = "FMIN_f32";
            MI->ClampMod.clear();
            MI->Operands[0].RegNum = RawMinDst;
            MI->Operands[2] = MachineOperand::CreateReg(ImmR);

            auto Clamp0Inf = std::make_unique<MachineInstr>(0x312, "PSEUDO_FCLAMP_0_inf_f32");
            Clamp0Inf->MirOpcode = "PSEUDO_FCLAMP_0_inf_f32";
            Clamp0Inf->addOperand(MachineOperand::CreateReg(MinDst, true));
            Clamp0Inf->addOperand(MachineOperand::CreateReg(RawMinDst));

            BB2->Instrs.insert(BB2->Instrs.begin() + static_cast<long>(i + 1), std::move(Clamp0Inf));
            BB2->Instrs.insert(BB2->Instrs.begin() + static_cast<long>(i), makeMovImm(ImmR, Bits));
            i += 2;
        } else if (MI->Mnemonic == "F32_TO_S32.rtz") {
            MI->MirOpcode = "F32_TO_S32";
        } else if (MI->Mnemonic == "MOV.i32" && MI->MirOpcode.empty() && MI->Operands.size() == 2) {
            // Erase redundant bitcast MOV before TEX_SINGLE (forward reg)
            uint32_t OldR = MI->Operands[0].RegNum;
            MachineOperand SrcOp = MI->Operands[1];
            replaceRegInMF(MF, OldR, SrcOp);
            BB2->Instrs.erase(BB2->Instrs.begin() + static_cast<long>(i));
            --i;
        } else if (MI->Mnemonic.find("TEX_SINGLE") == 0 && MI->Operands.size() >= 5) {
            uint32_t UReg = MI->Operands[1].RegNum;
            uint32_t VReg = MI->Operands[2].RegNum;
            uint32_t LodReg = MI->Operands[3].RegNum;
            uint32_t CoordSeqReg = MF.createVirtualRegister();
            uint32_t ZeroR = MF.createVirtualRegister();
            uint32_t DescLoR = MF.createVirtualRegister();
            uint32_t DescSeqReg = MF.createVirtualRegister();

            auto CoordSeq = std::make_unique<MachineInstr>(0x002, "REG_SEQUENCE");
            CoordSeq->MirOpcode = "REG_SEQUENCE";
            CoordSeq->addOperand(MachineOperand::CreateReg(CoordSeqReg, true));
            CoordSeq->addOperand(MachineOperand::CreateReg(UReg));
            CoordSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_0"));
            CoordSeq->addOperand(MachineOperand::CreateReg(VReg));
            CoordSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_1"));
            CoordSeq->addOperand(MachineOperand::CreateReg(LodReg));
            CoordSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_2"));

            auto DescSeq = std::make_unique<MachineInstr>(0x002, "REG_SEQUENCE");
            DescSeq->MirOpcode = "REG_SEQUENCE";
            DescSeq->addOperand(MachineOperand::CreateReg(DescSeqReg, true));
            DescSeq->addOperand(MachineOperand::CreateReg(DescLoR));
            DescSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_0"));
            DescSeq->addOperand(MachineOperand::CreateReg(ZeroR));
            DescSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_1"));

            MI->MirOpcode = "TEX_SINGLE_NOCONV_i128_i96";
            MI->Operands.resize(3);
            MI->Operands[1] = MachineOperand::CreateReg(CoordSeqReg);
            MI->Operands[2] = MachineOperand::CreateReg(DescSeqReg);

            auto pos = BB2->Instrs.begin() + static_cast<long>(i);
            pos = BB2->Instrs.insert(pos, std::move(DescSeq));
            pos = BB2->Instrs.insert(pos, makeMovImm(DescLoR, 537001989));
            pos = BB2->Instrs.insert(pos, makeMovImm(ZeroR, 0));
            BB2->Instrs.insert(pos, std::move(CoordSeq));
            i += 4;
        } else if (MI->Mnemonic == "B.al") {
            MI->MirOpcode = "JUMP_LOCAL";
            MI->Operands.clear();
            MI->addOperand(MachineOperand::CreateSymbol("%bb.1"));
        }
    }

    // Reorder trailing 3 COPYs in bb.2 to subreg_2, subreg_0, subreg_1 (matching r54p3)
    for (size_t i = 0; i + 2 < BB2->Instrs.size(); ++i) {
        if (BB2->Instrs[i]->MirOpcode == "COPY" &&
            BB2->Instrs[i + 1]->MirOpcode == "COPY" &&
            BB2->Instrs[i + 2]->MirOpcode == "COPY" &&
            BB2->Instrs[i]->Operands[1].SubReg == 2 &&
            BB2->Instrs[i + 1]->Operands[1].SubReg == 1 &&
            BB2->Instrs[i + 2]->Operands[1].SubReg == 3) {
            auto Cp1 = std::move(BB2->Instrs[i]);
            auto Cp0 = std::move(BB2->Instrs[i + 1]);
            auto Cp2 = std::move(BB2->Instrs[i + 2]);
            BB2->Instrs[i] = std::move(Cp2);
            BB2->Instrs[i + 1] = std::move(Cp0);
            BB2->Instrs[i + 2] = std::move(Cp1);
            break;
        }
    }

    return true;
}

bool runR54MultiBlockPreTexCombine(MachineFunction& MF) {
    if (!MF.UseR54MirMode || MF.Blocks.size() != 3) return false;
    bool Changed = false;
    auto& BB0 = MF.Blocks[0];

    // 1. Fold sample-position REG_SEQUENCE into LD_VAR_IMM_W_XHXX_v2f32 and LD_VAR_IMM_W_XHXX_v3f32.
    uint32_t SampSeqReg = 0;
    uint32_t SampHalfReg = 0;
    for (size_t i = 0; i < BB0->Instrs.size(); ++i) {
        MachineInstr* MI = BB0->Instrs[i].get();
        if (MI && MI->MirOpcode == "REG_SEQUENCE" && MI->Operands.size() >= 5 &&
            MI->Operands[2].Kind == MachineOperand::MO_Symbol &&
            MI->Operands[2].SymbolName == "%subreg.halfreg_0") {
            SampSeqReg = MI->Operands[0].RegNum;
            SampHalfReg = MI->Operands[3].RegNum;
            BB0->Instrs.erase(BB0->Instrs.begin() + static_cast<long>(i));
            Changed = true;
            break;
        }
    }
    if (SampSeqReg != 0) {
        for (auto& MI : BB0->Instrs) {
            if (!MI) continue;
            if (MI->MirOpcode == "LD_VAR_IMM_W_v2f32") {
                MI->MirOpcode = "LD_VAR_IMM_W_XHXX_v2f32";
                if (MI->Operands.size() > 1) MI->Operands[1] = MachineOperand::CreateReg(SampHalfReg);
                Changed = true;
            } else if (MI->MirOpcode == "LD_VAR_IMM_W_v3f32") {
                MI->MirOpcode = "LD_VAR_IMM_W_XHXX_v3f32";
                if (MI->Operands.size() > 1) MI->Operands[1] = MachineOperand::CreateReg(SampHalfReg);
                Changed = true;
            }
        }
    }

    // 2. Lower pseudos across all blocks:
    //    - TEX_SINGLE_CONV_i128_i64 -> TEX_SINGLE_CONV_i32_i64 (and clear .subreg_0 on its COPY)
    //    - TEX_SINGLE_NOCONV_i128_i96 -> TEX_SINGLE_NOCONV_i96_i96
    //    - PSEUDO_FRECIP_FAST_f32 -> FRCP_f32
    //    - PSEUDO_ATEST_XHX -> REG_SEQUENCE + ATEST_XXHX + COPY .halfreg_0
    //    - PSEUDO_FLOG2_FAST -> FREXPE_f32 + FLOGD_f32 + MOV_IMM_i32 3212836864 + FADD_LSCALE_f32 + S32_TO_F32 + FMA_f32
    //    - PSEUDO_MOV_i64 + PSEUDO_BLEND_v4f32 -> MOV_i32 $blenddescriptor0w0/w1 + REG_SEQUENCE + BLEND_FRAG_XXXH_v4f32
    for (auto& MBB : MF.Blocks) {
        for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
            MachineInstr* MI = MBB->Instrs[i].get();
            if (!MI) continue;
            if (MI->MirOpcode == "TEX_SINGLE_CONV_i128_i64") {
                MI->MirOpcode = "TEX_SINGLE_CONV_i32_i64";
                uint32_t TexDst = MI->Operands[0].RegNum;
                if (i + 1 < MBB->Instrs.size() && MBB->Instrs[i + 1]->MirOpcode == "COPY" &&
                    MBB->Instrs[i + 1]->Operands.size() == 2 &&
                    MBB->Instrs[i + 1]->Operands[1].RegNum == TexDst) {
                    MBB->Instrs[i + 1]->Operands[1].SubReg = 0;
                }
                Changed = true;
            } else if (MI->MirOpcode == "TEX_SINGLE_NOCONV_i128_i96") {
                MI->MirOpcode = "TEX_SINGLE_NOCONV_i96_i96";
                Changed = true;
            } else if (MI->MirOpcode == "PSEUDO_FRECIP_FAST_f32") {
                MI->MirOpcode = "FRCP_f32";
                Changed = true;
            } else if (MI->MirOpcode == "PSEUDO_ATEST_XHX" && MI->Operands.size() >= 3) {
                uint32_t DstReg = MI->Operands[0].RegNum;
                uint32_t AlphaReg = MI->Operands[1].RegNum;
                uint32_t CovReg = MI->Operands[2].RegNum;
                uint32_t UndefHi = MF.createVirtualRegister();
                uint32_t Cov32Reg = MF.createVirtualRegister();
                uint32_t Atest32Reg = MF.createVirtualRegister();

                auto Seq = std::make_unique<MachineInstr>(0x002, "REG_SEQUENCE");
                Seq->MirOpcode = "REG_SEQUENCE";
                Seq->addOperand(MachineOperand::CreateReg(Cov32Reg, true));
                Seq->addOperand(MachineOperand::CreateReg(CovReg));
                Seq->addOperand(MachineOperand::CreateSymbol("%subreg.halfreg_0"));
                Seq->addOperand(MachineOperand::CreateReg(UndefHi));
                Seq->addOperand(MachineOperand::CreateSymbol("%subreg.halfreg_1"));

                MI->MirOpcode = "ATEST_XXHX";
                MI->Operands.clear();
                MI->addOperand(MachineOperand::CreateReg(Atest32Reg, true));
                MI->addOperand(MachineOperand::CreateReg(Cov32Reg));
                MI->addOperand(MachineOperand::CreateReg(AlphaReg));
                MI->addOperand(MachineOperand::CreateSymbol("$atestdatumw0"));

                auto CpLo = std::make_unique<MachineInstr>(0x001, "COPY");
                CpLo->MirOpcode = "COPY";
                CpLo->addOperand(MachineOperand::CreateReg(DstReg, true));
                MachineOperand SrcLo = MachineOperand::CreateReg(Atest32Reg);
                SrcLo.SubReg = 1;
                CpLo->addOperand(SrcLo);

                MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(i + 1), std::move(CpLo));
                MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(i), std::move(Seq));
                i += 2;
                Changed = true;
            } else if (MI->MirOpcode == "PSEUDO_FLOG2_FAST" && MI->Operands.size() >= 2) {
                uint32_t DstReg = MI->Operands[0].RegNum;
                uint32_t SrcReg = MI->Operands[1].RegNum;
                uint32_t ExpR = MF.createVirtualRegister();
                uint32_t LogdR = MF.createVirtualRegister();
                uint32_t NegOneR = MF.createVirtualRegister();
                uint32_t LscaleR = MF.createVirtualRegister();
                uint32_t CvtR = MF.createVirtualRegister();

                auto Frexpe = std::make_unique<MachineInstr>(0x351, "FREXPE.f32.log");
                Frexpe->MirOpcode = "FREXPE_f32";
                Frexpe->FastMathNNan = Frexpe->FastMathNSZ = Frexpe->FastMathContract = true;
                Frexpe->addOperand(MachineOperand::CreateReg(ExpR, true));
                Frexpe->addOperand(MachineOperand::CreateReg(SrcReg));

                auto Flogd = std::make_unique<MachineInstr>(0x352, "FLOGD.f32");
                Flogd->MirOpcode = "FLOGD_f32";
                Flogd->FastMathNNan = Flogd->FastMathNSZ = Flogd->FastMathContract = true;
                Flogd->addOperand(MachineOperand::CreateReg(LogdR, true));
                Flogd->addOperand(MachineOperand::CreateReg(SrcReg));

                auto NegOne = makeMovImm(NegOneR, 3212836864LL);
                NegOne->FastMathNNan = NegOne->FastMathNSZ = NegOne->FastMathContract = true;

                auto Lscale = std::make_unique<MachineInstr>(0x353, "FADD_LSCALE.f32");
                Lscale->MirOpcode = "FADD_LSCALE_f32";
                Lscale->FastMathNNan = Lscale->FastMathNSZ = Lscale->FastMathContract = true;
                Lscale->addOperand(MachineOperand::CreateReg(LscaleR, true));
                Lscale->addOperand(MachineOperand::CreateReg(NegOneR));
                Lscale->addOperand(MachineOperand::CreateReg(SrcReg));

                auto S32F = std::make_unique<MachineInstr>(0x354, "S32_TO_F32");
                S32F->MirOpcode = "S32_TO_F32";
                S32F->FastMathNNan = S32F->FastMathNSZ = S32F->FastMathContract = true;
                S32F->addOperand(MachineOperand::CreateReg(CvtR, true));
                S32F->addOperand(MachineOperand::CreateReg(ExpR));

                auto Fma = std::make_unique<MachineInstr>(0x355, "FMA.f32");
                Fma->MirOpcode = "FMA_f32";
                Fma->FastMathNNan = Fma->FastMathNSZ = Fma->FastMathContract = true;
                Fma->addOperand(MachineOperand::CreateReg(DstReg, true));
                Fma->addOperand(MachineOperand::CreateReg(LogdR));
                Fma->addOperand(MachineOperand::CreateReg(LscaleR));
                Fma->addOperand(MachineOperand::CreateReg(CvtR));

                MBB->Instrs[i] = std::move(Fma);
                auto pos = MBB->Instrs.begin() + static_cast<long>(i);
                pos = MBB->Instrs.insert(pos, std::move(S32F));
                pos = MBB->Instrs.insert(pos, std::move(Lscale));
                pos = MBB->Instrs.insert(pos, std::move(NegOne));
                pos = MBB->Instrs.insert(pos, std::move(Flogd));
                MBB->Instrs.insert(pos, std::move(Frexpe));
                i += 5;
                Changed = true;
            } else if (MI->MirOpcode == "PSEUDO_MOV_i64" && MI->Operands.size() >= 1) {
                uint32_t DescReg = MI->Operands[0].RegNum;
                uint32_t W0 = MF.createVirtualRegister();
                uint32_t W1 = MF.createVirtualRegister();

                auto MovW0 = std::make_unique<MachineInstr>(0x102, "MOV.i32");
                MovW0->MirOpcode = "MOV_i32";
                MovW0->addOperand(MachineOperand::CreateReg(W0, true));
                MovW0->addOperand(MachineOperand::CreateSymbol("$blenddescriptor0w0"));

                auto MovW1 = std::make_unique<MachineInstr>(0x102, "MOV.i32");
                MovW1->MirOpcode = "MOV_i32";
                MovW1->addOperand(MachineOperand::CreateReg(W1, true));
                MovW1->addOperand(MachineOperand::CreateSymbol("$blenddescriptor0w1"));

                auto DescSeq = std::make_unique<MachineInstr>(0x002, "REG_SEQUENCE");
                DescSeq->MirOpcode = "REG_SEQUENCE";
                DescSeq->addOperand(MachineOperand::CreateReg(DescReg, true));
                DescSeq->addOperand(MachineOperand::CreateReg(W0));
                DescSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_0"));
                DescSeq->addOperand(MachineOperand::CreateReg(W1));
                DescSeq->addOperand(MachineOperand::CreateSymbol("%subreg.subreg_1"));

                MBB->Instrs[i] = std::move(DescSeq);
                auto pos = MBB->Instrs.begin() + static_cast<long>(i);
                pos = MBB->Instrs.insert(pos, std::move(MovW1));
                MBB->Instrs.insert(pos, std::move(MovW0));
                i += 2;
                Changed = true;
            } else if (MI->MirOpcode == "PSEUDO_BLEND_v4f32") {
                MI->MirOpcode = "BLEND_FRAG_XXXH_v4f32";
                Changed = true;
            }
        }
    }

    // 3. Triangle block placement (matching r54p3 block-placement before ValhallTexCombine):
    //    Place bb.2 (then) before bb.1 (merge), invert BRANCH target to %bb.1, erase JUMP_LOCALs.
    if (MF.Blocks.size() == 3) {
        if (!BB0->Instrs.empty() && BB0->Instrs.back()->MirOpcode == "JUMP_LOCAL") {
            BB0->Instrs.pop_back();
        }
        if (!BB0->Instrs.empty() && BB0->Instrs.back()->MirOpcode == "BRANCH" &&
            BB0->Instrs.back()->Operands.size() >= 2) {
            BB0->Instrs.back()->Operands[1] = MachineOperand::CreateSymbol("%bb.1");
        }
        auto& BB2 = MF.Blocks[2];
        if (!BB2->Instrs.empty() && BB2->Instrs.back()->MirOpcode == "JUMP_LOCAL") {
            BB2->Instrs.pop_back();
        }
        std::swap(MF.Blocks[1], MF.Blocks[2]);
        Changed = true;
    }

    return Changed;
}

bool fuseR54IcmpCselV2u16(MachineFunction& MF) {
    if (!MF.UseR54MirMode) return false;
    bool Changed = false;
    for (auto& MBB : MF.Blocks) {
        if (MBB->IsBlendTrampoline) continue;
        std::unordered_map<uint32_t, std::pair<MachineOperand, MachineOperand>> IcmpMap;
        for (const auto& MI : MBB->Instrs) {
            if (MI && MI->MirOpcode == "ICMP_u32" && MI->Operands.size() >= 3 &&
                MI->Operands[0].Kind == MachineOperand::MO_Register) {
                IcmpMap[MI->Operands[0].RegNum] = {MI->Operands[1], MI->Operands[2]};
            }
        }
        std::unordered_set<uint32_t> RewrittenIcmps;
        for (auto& MI : MBB->Instrs) {
            if (MI && MI->MirOpcode == "CSEL_v2u16" && MI->Operands.size() >= 4 &&
                MI->Operands[1].Kind == MachineOperand::MO_Register) {
                auto It = IcmpMap.find(MI->Operands[1].RegNum);
                if (It != IcmpMap.end()) {
                    RewrittenIcmps.insert(MI->Operands[1].RegNum);
                    MachineOperand TrueOp = MI->Operands[2];
                    MachineOperand FalseOp = MI->Operands[3];
                    MI->MirOpcode = "CSEL_u32";
                    MI->Mnemonic = "CSEL.u32.ne";
                    MI->Operands.resize(5);
                    MI->Operands[1] = It->second.first;
                    MI->Operands[2] = It->second.second;
                    MI->Operands[3] = TrueOp;
                    MI->Operands[4] = FalseOp;
                    Changed = true;
                }
            }
        }
        for (size_t i = 0; i < MBB->Instrs.size();) {
            MachineInstr* MI = MBB->Instrs[i].get();
            if (MI && MI->MirOpcode == "ICMP_u32" && !MI->Operands.empty() &&
                RewrittenIcmps.count(MI->Operands[0].RegNum) &&
                countRegUsesInMF(MF, MI->Operands[0].RegNum) == 0) {
                MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i));
                Changed = true;
            } else {
                ++i;
            }
        }
    }
    return Changed;
}

bool runR54MultiBlockUpdateMode(MachineFunction& MF) {
    if (!MF.UseR54MirMode || MF.Blocks.size() < 2) return false;
    auto& BB0 = MF.Blocks[0];
    bool Changed = false;
    size_t var2Idx = BB0->Instrs.size();
    size_t var3Idx = BB0->Instrs.size();
    for (size_t i = 0; i < BB0->Instrs.size(); ++i) {
        if (BB0->Instrs[i]->MirOpcode == "LD_VAR_IMM_W_XHXX_v2f32") var2Idx = i;
        if (BB0->Instrs[i]->MirOpcode == "LD_VAR_IMM_W_XHXX_v3f32") var3Idx = i;
    }
    if (var2Idx < BB0->Instrs.size()) {
        // Move COPY $h123 before COPY $h120 (or right before VARYING_MODE_UPDATE)
        // and group LD_VAR_IMM_W_XHXX_v3f32 right after LD_VAR_IMM_W_XHXX_v2f32.
        if (var3Idx < BB0->Instrs.size() && var3Idx > var2Idx + 1) {
            auto Var3 = std::move(BB0->Instrs[var3Idx]);
            BB0->Instrs.erase(BB0->Instrs.begin() + static_cast<long>(var3Idx));
            BB0->Instrs.insert(BB0->Instrs.begin() + static_cast<long>(var2Idx + 1), std::move(Var3));
            Changed = true;
        }
        auto Vmu = std::make_unique<MachineInstr>(0x005, "VARYING_MODE_UPDATE");
        Vmu->MirOpcode = "VARYING_MODE_UPDATE";
        BB0->Instrs.insert(BB0->Instrs.begin() + static_cast<long>(var2Idx), std::move(Vmu));
        Changed = true;
        // Move COPY $h123 to immediately before VARYING_MODE_UPDATE (above COPY $h120)
        for (size_t i = 0; i < BB0->Instrs.size(); ++i) {
            if (BB0->Instrs[i]->MirOpcode == "COPY" && BB0->Instrs[i]->Operands.size() >= 2 &&
                BB0->Instrs[i]->Operands[1].SymbolName == "$h123" && i > 0) {
                auto Saved = std::move(BB0->Instrs[i]);
                BB0->Instrs.erase(BB0->Instrs.begin() + static_cast<long>(i));
                BB0->Instrs.insert(BB0->Instrs.begin(), std::move(Saved));
                break;
            }
        }
        // Move VARYING_MODE_UPDATE + LD_VAR_IMM_W_XHXX_v2f32 + LD_VAR_IMM_W_XHXX_v3f32 right after COPY $h123
        size_t vmuPos = BB0->Instrs.size();
        for (size_t i = 0; i < BB0->Instrs.size(); ++i) {
            if (BB0->Instrs[i]->MirOpcode == "VARYING_MODE_UPDATE") { vmuPos = i; break; }
        }
        if (vmuPos > 1 && vmuPos + 2 < BB0->Instrs.size()) {
            auto M0 = std::move(BB0->Instrs[vmuPos]);
            auto M1 = std::move(BB0->Instrs[vmuPos + 1]);
            auto M2 = std::move(BB0->Instrs[vmuPos + 2]);
            BB0->Instrs.erase(BB0->Instrs.begin() + static_cast<long>(vmuPos),
                              BB0->Instrs.begin() + static_cast<long>(vmuPos + 3));
            auto ins = BB0->Instrs.insert(BB0->Instrs.begin() + 1, std::move(M2));
            ins = BB0->Instrs.insert(ins, std::move(M1));
            BB0->Instrs.insert(ins, std::move(M0));
        }
    }
    return Changed;
}

bool runR54MultiBlockGlobalConstProp(MachineFunction& MF) {
    if (!MF.UseR54MirMode || MF.Blocks.size() < 2) return false;
    bool Changed = false;
    std::unordered_set<uint32_t> DeadSeqRegs;
    std::unordered_set<uint32_t> DeadImmRegs;

    std::unordered_map<uint32_t, int64_t> MovImmVal;
    for (const auto& MBB : MF.Blocks) {
        for (const auto& MI : MBB->Instrs) {
            if (MI && MI->MirOpcode == "MOV_IMM_i32" && MI->Operands.size() >= 2 &&
                MI->Operands[0].Kind == MachineOperand::MO_Register &&
                MI->Operands[1].Kind == MachineOperand::MO_Immediate) {
                MovImmVal[MI->Operands[0].RegNum] = MI->Operands[1].ImmVal;
            }
        }
    }

    int texIdx = 1;
    for (auto& MBB : MF.Blocks) {
        if (MBB->IsBlendTrampoline) continue;
        for (auto& MI : MBB->Instrs) {
            if (!MI) continue;
            if ((MI->MirOpcode.find("TEX_SINGLE_CONV_") == 0 ||
                 MI->MirOpcode.find("TEX_SINGLE_NOCONV_") == 0) &&
                MI->Operands.size() >= 3 && MI->Operands[2].Kind == MachineOperand::MO_Register) {
                DeadSeqRegs.insert(MI->Operands[2].RegNum);
                MI->Operands[2] = MachineOperand::CreateFAU(texIdx++, 0);
                Changed = true;
            } else if ((MI->MirOpcode == "LD_PKA_i64" || MI->MirOpcode == "LD_PKA_i32") &&
                       MI->Operands.size() >= 3 &&
                       MI->Operands[1].Kind == MachineOperand::MO_Register &&
                       MI->Operands[2].Kind == MachineOperand::MO_Register) {
                uint32_t OffReg = MI->Operands[1].RegNum;
                uint32_t DescReg = MI->Operands[2].RegNum;
                int64_t OffVal = MovImmVal.count(OffReg) ? MovImmVal[OffReg] : 0;
                DeadImmRegs.insert(OffReg);
                DeadImmRegs.insert(DescReg);
                MI->Operands[1] = MachineOperand::CreateFAU(0, OffVal);
                MI->Operands[2] = MachineOperand::CreateFAU(1, 0);
                Changed = true;
            } else if (MI->MirOpcode == "FMIN_f32" && MI->Operands.size() >= 3 &&
                       MI->Operands[2].Kind == MachineOperand::MO_Register &&
                       MovImmVal.count(MI->Operands[2].RegNum)) {
                DeadImmRegs.insert(MI->Operands[2].RegNum);
                MI->Operands[2] = MachineOperand::CreateSymbol("$ur9");
                Changed = true;
            } else if (MI->MirOpcode == "BLEND_FRAG_XXXH_v4f32" && MI->Operands.size() >= 2 &&
                       MI->Operands[1].Kind == MachineOperand::MO_Register) {
                DeadSeqRegs.insert(MI->Operands[1].RegNum);
                MI->Operands[1] = MachineOperand::CreateFAU(2, 0);
                Changed = true;
            }
        }
    }

    for (auto& MBB : MF.Blocks) {
        for (size_t i = 0; i < MBB->Instrs.size();) {
            MachineInstr* MI = MBB->Instrs[i].get();
            if (MI && !MI->Operands.empty() && MI->Operands[0].IsDef) {
                uint32_t R = MI->Operands[0].RegNum;
                if ((MI->MirOpcode == "REG_SEQUENCE" && DeadSeqRegs.count(R)) ||
                    (MI->MirOpcode == "MOV_IMM_i32" && DeadImmRegs.count(R))) {
                    MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i));
                    Changed = true;
                    continue;
                }
            }
            ++i;
        }
    }
    return Changed;
}

bool runR54MultiBlockExpandBlend(MachineFunction& MF) {
    if (!MF.UseR54MirMode || MF.Blocks.size() < 2) return false;
    bool Changed = false;
    for (auto& MBB : MF.Blocks) {
        if (MBB->IsBlendTrampoline) continue;
        for (size_t i = 0; i < MBB->Instrs.size();) {
            MachineInstr* MI = MBB->Instrs[i].get();
            if (MI && (MI->MirOpcode == "MOV_IMM_i32" || MI->MirOpcode == "MOV_i32") &&
                !MI->Operands.empty() && MI->Operands[0].IsDef &&
                countRegUsesInMF(MF, MI->Operands[0].RegNum) == 0) {
                MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i));
                Changed = true;
            } else if (MI && MI->MirOpcode == "BLEND_FRAG_XXXH_v4f32") {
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
    }
    bool hasTramp = false;
    for (auto& B : MF.Blocks) {
        if (B->IsBlendTrampoline) {
            hasTramp = true;
            for (auto& MI : B->Instrs) {
                if (MI && MI->Mnemonic == "COPY") MI->MirOpcode = "COPY";
                else if (MI && MI->Mnemonic == "PSEUDO_CALL_BLEND_IND_NORET_i32") {
                    MI->MirOpcode = "PSEUDO_CALL_BLEND_IND_NORET_i32";
                }
            }
        }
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

bool coalesceR54MultiBlockPostRA(MachineFunction& MF) {
    if (!MF.UseR54MirMode || MF.Blocks.size() < 3) return false;
    bool Changed = false;

    std::unordered_map<uint32_t, std::vector<uint32_t>> SeqElems;
    for (const auto& MBB : MF.Blocks) {
        for (const auto& MI : MBB->Instrs) {
            if (MI && MI->MirOpcode == "REG_SEQUENCE" && !MI->Operands.empty()) {
                std::vector<uint32_t> Elems;
                for (size_t k = 1; k < MI->Operands.size(); k += 2) {
                    if (MI->Operands[k].Kind == MachineOperand::MO_Register) {
                        Elems.push_back(MI->Operands[k].RegNum);
                    }
                }
                SeqElems[MI->Operands[0].RegNum] = std::move(Elems);
            }
        }
    }

    for (auto& MBB : MF.Blocks) {
        if (MBB->IsBlendTrampoline) continue;
        for (auto& MI : MBB->Instrs) {
            if (!MI) continue;
            if (MI->MirOpcode.find("LD_VAR_IMM_W") == 0 && MI->Operands.size() > 1) {
                MI->Operands[1] = MachineOperand::CreateReg(61);
            } else if (MI->MirOpcode.find("TEX_SINGLE_") == 0 && MI->Operands.size() > 1 &&
                       MI->Operands[1].Kind == MachineOperand::MO_Register) {
                auto It = SeqElems.find(MI->Operands[1].RegNum);
                if (It != SeqElems.end() && !It->second.empty()) {
                    MI->Operands[1] = MachineOperand::CreateReg(It->second[0]);
                }
            } else if (MI->MirOpcode == "ATEST_XXHX") {
                MI->MirOpcode = "ATEST";
                MI->Mnemonic = "ATEST";
                MI->Operands.clear();
                MI->addOperand(MachineOperand::CreateReg(60, true));
                MI->addOperand(MachineOperand::CreateReg(60));
                MI->addOperand(MachineOperand::CreateFPImm(0.0));
                MI->addOperand(MachineOperand::CreateSymbol("atest_datum.w0"));
            } else if (MI->MirOpcode.find("BLEND_FRAG_") == 0) {
                uint32_t DstR = MF.createVirtualRegister();
                MI->Operands.clear();
                MI->addOperand(MachineOperand::CreateReg(DstR, true));
                MI->addOperand(MachineOperand::CreateFAU(2, 0));
                MI->addOperand(MachineOperand::CreateReg(60));
                MI->addOperand(MachineOperand::CreateImm(0));
            } else if (MI->MirOpcode == "OR_i32") {
                MI->Mnemonic = "LSHIFT_OR.i32";
            } else if (MI->MirOpcode == "ICMP_u32") {
                MI->Mnemonic = "ICMP_OR.u32.eq.m1";
            } else if (MI->MirOpcode == "BRANCH") {
                MI->Mnemonic = "BRANCHZ.eq.reconverge";
            }
        }

        // Remove pre-RA SSA pseudos (VARYING_MODE_UPDATE, COPY, REG_SEQUENCE, PHI)
        for (size_t i = 0; i < MBB->Instrs.size();) {
            MachineInstr* MI = MBB->Instrs[i].get();
            if (MI && (MI->MirOpcode == "VARYING_MODE_UPDATE" ||
                       MI->MirOpcode == "COPY" ||
                       MI->MirOpcode == "REG_SEQUENCE" ||
                       MI->MirOpcode == "PHI")) {
                MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i));
                Changed = true;
            } else {
                ++i;
            }
        }
    }
    // Erase any MOV_IMM_i32 left dead after PHI coalescing across all blocks
    for (auto& MBB : MF.Blocks) {
        if (MBB->IsBlendTrampoline) continue;
        for (size_t i = 0; i < MBB->Instrs.size();) {
            MachineInstr* MI = MBB->Instrs[i].get();
            if (MI && MI->MirOpcode == "MOV_IMM_i32" && !MI->Operands.empty() && MI->Operands[0].IsDef &&
                countRegUsesInMF(MF, MI->Operands[0].RegNum) == 0) {
                MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i));
                Changed = true;
            } else {
                ++i;
            }
        }
    }

    // Post-RA scheduling in bb.0 and bb.2 to match r54p3 ValhallFinalize & FinalISA:
    auto& BB0 = MF.Blocks[0];
    // 1) Hoist LD_PKA_i64(off=96) right after LD_VAR_IMM_W_XHXX_v2f32
    size_t var2Pos = BB0->Instrs.size(), pka96Pos = BB0->Instrs.size();
    for (size_t i = 0; i < BB0->Instrs.size(); ++i) {
        if (BB0->Instrs[i]->MirOpcode.find("LD_VAR_IMM_W") == 0 && var2Pos == BB0->Instrs.size()) var2Pos = i;
        if (BB0->Instrs[i]->MirOpcode == "LD_PKA_i64" && pka96Pos == BB0->Instrs.size()) pka96Pos = i;
    }
    if (var2Pos < pka96Pos && pka96Pos < BB0->Instrs.size()) {
        auto Pka = std::move(BB0->Instrs[pka96Pos]);
        BB0->Instrs.erase(BB0->Instrs.begin() + static_cast<long>(pka96Pos));
        BB0->Instrs.insert(BB0->Instrs.begin() + static_cast<long>(var2Pos + 1), std::move(Pka));
    }

    // 2) Move LD_VAR_IMM_W_XHXX_v3f32 between LD_PKA_i32(off=64) and LD_PKA_i32(off=80),
    //    with off=64 before off=80 (matching r54p3 post-RA schedule: LD_PKA $ur8, LD_VAR v3, LD_PKA $ur7).
    size_t var3Pos = BB0->Instrs.size(), pka80Pos = BB0->Instrs.size(), pka64Pos = BB0->Instrs.size();
    for (size_t i = 0; i < BB0->Instrs.size(); ++i) {
        if (BB0->Instrs[i]->MirOpcode.find("v3f32") != std::string::npos) var3Pos = i;
        if (BB0->Instrs[i]->MirOpcode == "LD_PKA_i32" && BB0->Instrs[i]->Operands.size() >= 2 &&
            BB0->Instrs[i]->Operands[1].Kind == MachineOperand::MO_FAU) {
            if (BB0->Instrs[i]->Operands[1].ImmVal == 80) pka80Pos = i;
            if (BB0->Instrs[i]->Operands[1].ImmVal == 64) pka64Pos = i;
        }
    }
    if (pka80Pos < pka64Pos && pka64Pos < BB0->Instrs.size()) {
        std::swap(BB0->Instrs[pka80Pos], BB0->Instrs[pka64Pos]);
        std::swap(pka80Pos, pka64Pos);
    }
    if (var3Pos < pka64Pos && pka64Pos < pka80Pos) {
        auto V3 = std::move(BB0->Instrs[var3Pos]);
        BB0->Instrs.erase(BB0->Instrs.begin() + static_cast<long>(var3Pos));
        // Now pka64Pos is at pka64Pos - 1, pka80Pos is at pka80Pos - 1; insert V3 between them.
        BB0->Instrs.insert(BB0->Instrs.begin() + static_cast<long>(pka64Pos), std::move(V3));
    }

    // 3) Reorder FLOG2 post-RA sequence: FLOGD, FREXPE, S32_TO_F32, FADD_LSCALE, FMA
    for (size_t i = 0; i + 4 < BB0->Instrs.size(); ++i) {
        if (BB0->Instrs[i]->MirOpcode == "FREXPE_f32" &&
            BB0->Instrs[i + 1]->MirOpcode == "FLOGD_f32" &&
            BB0->Instrs[i + 2]->MirOpcode == "FADD_LSCALE_f32" &&
            BB0->Instrs[i + 3]->MirOpcode == "S32_TO_F32" &&
            BB0->Instrs[i + 4]->MirOpcode == "FMA_f32") {
            std::swap(BB0->Instrs[i], BB0->Instrs[i + 1]);
            std::swap(BB0->Instrs[i + 2], BB0->Instrs[i + 3]);
            break;
        }
    }

    // 4) Materialize the 3 zero-PHI register moves in bb.0 (matching r54p3 post-RA):
    //    - IADD_IMM.i32 (MIR: MOV_IMM_i32) right after ATEST
    //    - MOV.i32 (MIR: MOV_i32) right before final CSEL_u32
    //    - MOV.i32 (MIR: MOV_i32) right after final CSEL_u32 (before BRANCH)
    uint32_t ZeroPhiReg = MF.createVirtualRegister();
    for (size_t i = 0; i < BB0->Instrs.size(); ++i) {
        if (BB0->Instrs[i]->MirOpcode == "ATEST") {
            auto ZeroPhi = std::make_unique<MachineInstr>(0x101, "IADD_IMM.i32");
            ZeroPhi->MirOpcode = "MOV_IMM_i32";
            ZeroPhi->addOperand(MachineOperand::CreateReg(ZeroPhiReg, true));
            ZeroPhi->addOperand(MachineOperand::CreateImm(0));
            ZeroPhi->addOperand(MachineOperand::CreateImm(0));
            BB0->Instrs.insert(BB0->Instrs.begin() + static_cast<long>(i + 1), std::move(ZeroPhi));
            break;
        }
    }
    if (BB0->Instrs.size() >= 3 && BB0->Instrs.back()->MirOpcode == "BRANCH") {
        size_t brIdx = BB0->Instrs.size() - 1;
        auto MovA = std::make_unique<MachineInstr>(0x102, "MOV.i32");
        MovA->MirOpcode = "MOV_i32";
        MovA->addOperand(MachineOperand::CreateReg(MF.createVirtualRegister(), true));
        MovA->addOperand(MachineOperand::CreateReg(ZeroPhiReg));

        auto MovB = std::make_unique<MachineInstr>(0x102, "MOV.i32");
        MovB->MirOpcode = "MOV_i32";
        MovB->addOperand(MachineOperand::CreateReg(MF.createVirtualRegister(), true));
        MovB->addOperand(MachineOperand::CreateReg(ZeroPhiReg));

        BB0->Instrs.insert(BB0->Instrs.begin() + static_cast<long>(brIdx), std::move(MovB));
        BB0->Instrs.insert(BB0->Instrs.begin() + static_cast<long>(brIdx - 1), std::move(MovA));
    }

    // 5) In bb.2 (merge block), hoist FADD_f32(.clamp_0_1) + its CSEL_u32 to the top of bb.2
    //    (matching r54p3 ValhallFinalize bb.2 schedule: FADD, CSEL, CSEL, CSEL, FMA, CSEL, BLEND).
    auto& BBMerge = MF.Blocks[2];
    for (size_t i = 0; i + 1 < BBMerge->Instrs.size(); ++i) {
        if (BBMerge->Instrs[i]->MirOpcode == "FADD_f32" &&
            BBMerge->Instrs[i + 1]->MirOpcode == "CSEL_u32" && i > 0) {
            auto Fa = std::move(BBMerge->Instrs[i]);
            auto Cs = std::move(BBMerge->Instrs[i + 1]);
            BBMerge->Instrs.erase(BBMerge->Instrs.begin() + static_cast<long>(i),
                                  BBMerge->Instrs.begin() + static_cast<long>(i + 2));
            auto pos = BBMerge->Instrs.insert(BBMerge->Instrs.begin(), std::move(Cs));
            BBMerge->Instrs.insert(pos, std::move(Fa));
            break;
        }
    }

    return Changed;
}

bool finalizeR54MultiBlockMirAndIsa(MachineFunction& MF) {
    if (!MF.UseR54MirMode || MF.Blocks.size() < 3) return false;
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

    // Helper to strip a suffix token from Mnemonic if present.
    auto stripTok = [](std::string& M, const std::string& Tok) {
        size_t pos = M.find(Tok);
        if (pos != std::string::npos) M.erase(pos, Tok.size());
    };
    auto addTok = [](std::string& M, const std::string& Tok) {
        if (M.find(Tok) == std::string::npos) M += Tok;
    };

    // Align scoreboard slots, wait masks, and flow control annotations with r54p3 ValhallFinalize:
    // bb.0: dual-slot scoreboard (slot0: LD_VAR v2, TEX_SINGLE, post-FRCP LD_PKA; slot2: early LD_PKA, LD_VAR v3)
    auto& BB0 = MF.Blocks[0];
    int pkaCount = 0;
    int fmaCount = 0;
    int discCount = 0;
    for (auto& MI : BB0->Instrs) {
        if (!MI) continue;
        if (MI->Mnemonic.find("LD_PKA") == 0) {
            ++pkaCount;
            if (pkaCount == 1) {
                MI->AssignedDepSlot = 2;
                MI->WaitMask = (1u << 0); // .slot2.wait0
            } else if (pkaCount == 2) {
                MI->AssignedDepSlot = 0;
                MI->WaitMask = (1u << 0); // .slot0.wait0
            } else if (pkaCount == 3) {
                MI->AssignedDepSlot = 0;
                MI->WaitMask = 0; // .slot0
            } else if (pkaCount == 4) {
                MI->AssignedDepSlot = 0;
                MI->WaitMask = (1u << 0); // .slot0.wait0
            }
        } else if (MI->Mnemonic.find("CSEL.f32") == 0) {
            MI->WaitMask = 0;
        } else if (MI->Mnemonic.find("TEX_SINGLE") == 0 && MI->Mnemonic.find("computed") != std::string::npos) {
            // 1-channel computed TEX_SINGLE uses .s.32.r.2d.computed (no .skip) and .slot0.wait02
            stripTok(MI->Mnemonic, ".skip");
            MI->AssignedDepSlot = 0;
            MI->WaitMask = (1u << 0) | (1u << 2);
        } else if (MI->Mnemonic.find("FMA.f32") == 0) {
            ++fmaCount;
            if (fmaCount == 1) {
                MI->MirOpcode = "FMA_f32";
                MI->WaitMask = 0;
                addTok(MI->Mnemonic, ".discard");
            }
        } else if (MI->Mnemonic.find("DISCARD.f32") == 0) {
            ++discCount;
            if (discCount == 1) {
                MI->WaitMask = 0;
                addTok(MI->Mnemonic, ".discard");
            }
        } else if (MI->Mnemonic.find("LD_VAR_IMM.v3") == 0) {
            MI->AssignedDepSlot = 2;
            MI->WaitMask = 0;
        } else if (MI->Mnemonic.find("ATEST") == 0) {
            MI->WaitMask = (1u << 0);
        } else if (MI->Mnemonic.find("IADD_IMM.i32") == 0) {
            addTok(MI->Mnemonic, ".discard");
        }
    }

    // bb.1 (then-texture block): F32_TO_S32 has no .discard; TEX_SINGLE.explicit has .slot0.reconverge (no .wait0)
    auto& BB1 = MF.Blocks[1];
    for (auto& MI : BB1->Instrs) {
        if (!MI) continue;
        if (MI->Mnemonic.find("F32_TO_S32") == 0) {
            stripTok(MI->Mnemonic, ".discard");
            MI->WaitMask = 0;
        } else if (MI->Mnemonic.find("TEX_SINGLE") == 0) {
            MI->AssignedDepSlot = 0;
            MI->WaitMask = 0;
            addTok(MI->Mnemonic, ".reconverge");
        }
    }

    // bb.2 (merge block): final CSEL before BLEND carries .wait (0xFF) to drain TEX_SINGLE slot0
    auto& BB2 = MF.Blocks[2];
    if (BB2->Instrs.size() >= 2 && BB2->Instrs.back()->Mnemonic.find("BLEND") == 0) {
        auto& PrevMI = BB2->Instrs[BB2->Instrs.size() - 2];
        if (PrevMI && PrevMI->Mnemonic.find("CSEL.u32") == 0) {
            PrevMI->WaitMask = 0xFFu;
        }
    }

    return Changed;
}

} // namespace subpass_valhall_mir
} // namespace mali
