#include "subpass_valhall_pre_ra/ValhallPreRAHelpers.h"
#include "mali/MaliPassFramework.h"
#include "mali/MaliMetadata.h"
#include "mali/StaticPassManager.h"
#include "valhall/ValhallTargetMachine.h"
#include "valhall/ValhallMachinePasses.h"
#include "mali/MaliIntrinsics.h"
#include "subpass_valhall_mir/ValhallMirParitySubpasses.h"
#include "subpass_valhall_mir/ValhallR54MirSubpasses.h"
#include "subpass_valhall_mir/ValhallR54MultiBlockSubpass.h"
#include "subpass_valhall_mir/ValhallR54DiamondSubpass.h"
#include "subpass_valhall_mir/ValhallR54QuadDiamondSubpass.h"
#include "subpass_valhall_mir/ValhallR54SingleBlockDiscardSubpass.h"
#include "subpass_valhall_mir/ValhallR54ComputeSubpass.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace mali {
namespace Valhall {

bool ValhallGlobalOutputModifiers::runOnMachineFunction(MachineFunction& MF) {
    if (mali::subpass_valhall_mir::isR54SingleBlockDiscardSsaMir(MF))
        return mali::subpass_valhall_mir::runR54SingleBlockDiscardPropagateOutputModifiers(MF);
    if (mali::subpass_valhall_mir::isR54ComputeSsaMir(MF))
        return mali::subpass_valhall_mir::runR54ComputePropagateOutputModifiers(MF);
    bool Changed = false;
    for (auto& MBB : MF.Blocks) {
        for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
            MachineInstr* MI = MBB->Instrs[i].get();
            bool IsPseudoClamp01 = (MI->MirOpcode == "PSEUDO_FCLAMP_0_1_f32" && MI->Operands.size() >= 2);
            bool IsPseudoClamp0Inf = (MI->MirOpcode == "PSEUDO_FCLAMP_0_inf_f32" && MI->Operands.size() >= 2);
            bool IsImmClamp = (MI->Mnemonic == "FCLAMP.f32" && MI->Operands.size() >= 4 &&
                               MI->Operands[2].Kind == MachineOperand::MO_FPImmediate &&
                               MI->Operands[3].Kind == MachineOperand::MO_FPImmediate);
            if (IsPseudoClamp01 || IsPseudoClamp0Inf || IsImmClamp) {
                std::string TargetClamp;
                if (IsPseudoClamp01) {
                    TargetClamp = ".clamp_0_1";
                } else if (IsPseudoClamp0Inf) {
                    TargetClamp = ".clamp_0_inf";
                } else if (std::abs(MI->Operands[2].FPImmVal - 0.0) < 1e-9 &&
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
                             Prod->Mnemonic.find("FMIN") == 0 || Prod->Mnemonic.find("V2F") == 0)) {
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
                        if (!MI->MirOpcode.empty()) MI->MirOpcode = "FADD_f32";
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
    if (mali::subpass_valhall_mir::isR54ComputeSsaMir(MF))
        return mali::subpass_valhall_mir::runR54ComputePropagateInputModifiers(MF);
    if (mali::subpass_valhall_mir::isR54DiamondSsaMir(MF))
        return mali::subpass_valhall_mir::runR54DiamondPropagateInputModifiers(MF);
    if (mali::subpass_valhall_mir::isR54QuadDiamondSsaMir(MF))
        return mali::subpass_valhall_mir::runR54QuadDiamondPropagateInputModifiers(MF);
    if (mali::subpass_valhall_mir::isR54SingleBlockDiscardSsaMir(MF))
        return mali::subpass_valhall_mir::runR54SingleBlockDiscardPropagateInputModifiers(MF);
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
    if (mali::subpass_valhall_mir::isR54ComputeSsaMir(MF))
        return mali::subpass_valhall_mir::runR54ComputePeephole(MF);
    bool Changed = mali::subpass_valhall_mir::fuseFcmpCselPeephole(MF);
    Changed |= mali::subpass_valhall_mir::fuseR54IcmpCselV2u16(MF);
    Changed |= mali::subpass_valhall_mir::runR54DiamondPeephole(MF);
    Changed |= mali::subpass_valhall_mir::runR54QuadDiamondPeephole(MF);
    Changed |= mali::subpass_valhall_mir::runR54SingleBlockDiscardPeephole(MF);

    // Fold boolean NOT of integer compare: ICMP_OR.u32.eq.m1 (ICMP_OR.<ty>.<cc>.m1 a, b, 0), 0, 0 -> ICMP_OR.<ty>.<inv_cc>.m1
    if (!MF.ReferenceR55p0 && !MF.UseR54MirMode) {
        auto invertIcmpMnem = [](const std::string& M) -> std::string {
            auto rep = [&](const char* A, const char* B) -> std::string {
                size_t p = M.find(A);
                if (p != std::string::npos) { std::string R = M; R.replace(p, std::strlen(A), B); return R; }
                return "";
            };
            if (auto r = rep(".eq.m1", ".ne.m1"); !r.empty()) return r;
            if (auto r = rep(".ne.m1", ".eq.m1"); !r.empty()) return r;
            if (auto r = rep(".lt.m1", ".ge.m1"); !r.empty()) return r;
            if (auto r = rep(".ge.m1", ".lt.m1"); !r.empty()) return r;
            if (auto r = rep(".gt.m1", ".le.m1"); !r.empty()) return r;
            if (auto r = rep(".le.m1", ".gt.m1"); !r.empty()) return r;
            return "";
        };
        for (auto& MBB : MF.Blocks) {
            std::unordered_map<uint32_t, unsigned> UseCnt;
            for (const auto& MI : MBB->Instrs) {
                if (!MI) continue;
                size_t s = (!MI->Operands.empty() && MI->Operands[0].IsDef) ? 1 : 0;
                for (size_t k = s; k < MI->Operands.size(); ++k) {
                    if (MI->Operands[k].Kind == MachineOperand::MO_Register) ++UseCnt[MI->Operands[k].RegNum];
                }
            }
            for (size_t i = 0; i + 1 < MBB->Instrs.size(); ++i) {
                auto& Cmp = MBB->Instrs[i];
                auto& Not = MBB->Instrs[i + 1];
                if (!Cmp || !Not || Cmp->Operands.size() < 4 || Not->Operands.size() < 4) continue;
                if (Cmp->Mnemonic.find("ICMP_OR.") == 0 && Not->Mnemonic == "ICMP_OR.u32.eq.m1" &&
                    Cmp->Operands[0].Kind == MachineOperand::MO_Register && Cmp->Operands[0].IsDef &&
                    Not->Operands[0].Kind == MachineOperand::MO_Register && Not->Operands[0].IsDef &&
                    Not->Operands[1].Kind == MachineOperand::MO_Register &&
                    Not->Operands[1].RegNum == Cmp->Operands[0].RegNum &&
                    Not->Operands[2].Kind == MachineOperand::MO_Immediate && Not->Operands[2].ImmVal == 0 &&
                    Not->Operands[3].Kind == MachineOperand::MO_Immediate && Not->Operands[3].ImmVal == 0 &&
                    UseCnt[Cmp->Operands[0].RegNum] == 1) {
                    std::string Inv = invertIcmpMnem(Cmp->Mnemonic);
                    if (!Inv.empty()) {
                        Cmp->Mnemonic = Inv;
                        Cmp->Operands[0].RegNum = Not->Operands[0].RegNum;
                        MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i + 1));
                        Changed = true;
                    }
                }
            }
        }
    }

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
    if (MF.UseR54MirMode) return mali::subpass_valhall_mir::runR54UpdateMode(MF);
    for (auto& MBB : MF.Blocks) {
        for (auto& MI : MBB->Instrs) {
            if (MF.ReferenceR55p0 && MI->Mnemonic.find("TEX_") == 0 && MI->Mnemonic.find(".reserved") == std::string::npos) MI->UpdateModeMod = ".retrieve";
        }
    }
    return false;
}

bool ValhallSmallConstantPropagation::runOnMachineFunction(MachineFunction& MF) {
    return mali::subpass_valhall_mir::runR54SmallConstantPropagation(MF);
}
Pass* createValhallSmallConstantPropagationPass() { return new ValhallSmallConstantPropagation(); }

bool ValhallGlobalConstProp::runOnMachineFunction(MachineFunction& MF) {
    return mali::subpass_valhall_mir::runR54GlobalConstProp(MF);
}

bool ValhallHoistLargeRegSequence::runOnMachineFunction(MachineFunction& MF) { (void)MF; return false; }
Pass* createValhallHoistLargeRegSequence() { return new ValhallHoistLargeRegSequence(); }

bool ValhallProcessImplicitDefs::runOnMachineFunction(MachineFunction& MF) { (void)MF; return false; }


} // namespace Valhall
} // namespace mali
