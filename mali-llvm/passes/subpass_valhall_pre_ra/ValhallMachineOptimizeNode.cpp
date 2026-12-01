#include "subpass_valhall_pre_ra/ValhallPreRAHelpers.h"
#include "mali/MaliPassFramework.h"
#include "mali/MaliMetadata.h"
#include "mali/StaticPassManager.h"
#include "valhall/ValhallTargetMachine.h"
#include "valhall/ValhallMachinePasses.h"
#include "mali/MaliIntrinsics.h"
#include "subpass_valhall_mir/ValhallMirParitySubpasses.h"
#include "subpass_valhall_mir/ValhallR54MirSubpasses.h"
#include "subpass_valhall_mir/ValhallR54DiamondSubpass.h"
#include "subpass_valhall_mir/ValhallR54QuadDiamondSubpass.h"
#include "subpass_valhall_mir/ValhallR54ComputeSubpass.h"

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


bool ValhallMachineOptimizeNode::runOnMachineFunction(MachineFunction& MF) {
    if (mali::subpass_valhall_mir::isR54ComputeSsaMir(MF))
        return mali::subpass_valhall_mir::runR54ComputeMachineOpt(MF);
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
    std::unordered_set<uint32_t> UncondIselImmRegs;
    for (auto& MBB : MF.Blocks) {
        for (auto& MI : MBB->Instrs) {
            if (!MF.UseR54MirMode && MI->Comment == "gen_reg_seq" && MI->Operands.size() >= 2 &&
                MI->Operands[0].Kind == MachineOperand::MO_Register &&
                MI->Operands[1].Kind == MachineOperand::MO_Register &&
                MI->Operands[0].RegNum >= 100 && DefCount[MI->Operands[0].RegNum] == 1) {
                GlobalCopyMap[MI->Operands[0].RegNum] = MI->Operands[1];
                continue;
            }
            if (MI->Mnemonic == "MOV.i32" && MI->Operands.size() == 2 &&
                MI->Operands[0].Kind == MachineOperand::MO_Register &&
                MI->Operands[0].RegNum >= 100 && DefCount[MI->Operands[0].RegNum] == 1) {
                const auto& Rhs = MI->Operands[1];
                if (Rhs.Kind == MachineOperand::MO_Register && Rhs.RegNum >= 100 &&
                    DefCount[Rhs.RegNum] <= 1 && Rhs.RegNum != MI->Operands[0].RegNum) {
                    GlobalCopyMap[MI->Operands[0].RegNum] = Rhs;
                } else if ((!MF.UseR54MirMode && MI->MirOpcode == "MOV_IMM_i32") || isPropagatableInlineImm(Rhs)) {
                    GlobalCopyMap[MI->Operands[0].RegNum] = Rhs;
                    if (MI->Comment == "isel_imm") UncondIselImmRegs.insert(MI->Operands[0].RegNum);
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
                        } else if (UncondIselImmRegs.count(GIt->first) || acceptsInlineImmOperand(MI->Mnemonic)) {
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
    Changed |= mali::subpass_valhall_mir::foldAndEraseSubregCopiesR54(MF);
    Changed |= mali::subpass_valhall_mir::eraseDeadSubregCopies(MF);
    // Erase dead materialized MOV_IMM_i32 and REG_SEQUENCE pseudos after propagation
    if (!MF.UseR54MirMode) {
        std::unordered_set<uint32_t> UsedRegs;
        for (const auto& MBB : MF.Blocks) {
            for (const auto& MI : MBB->Instrs) {
                for (size_t k = 1; k < MI->Operands.size(); ++k) {
                    if (MI->Operands[k].Kind == MachineOperand::MO_Register) {
                        UsedRegs.insert(MI->Operands[k].RegNum);
                    }
                }
            }
        }
        for (auto& MBB : MF.Blocks) {
            auto& Ins = MBB->Instrs;
            size_t before = Ins.size();
            Ins.erase(std::remove_if(Ins.begin(), Ins.end(), [&](const std::unique_ptr<MachineInstr>& MI) {
                if (!MI || MI->Operands.empty() || MI->Operands[0].Kind != MachineOperand::MO_Register) return false;
                if (MI->MirOpcode == "MOV_IMM_i32" || MI->MirOpcode == "REG_SEQUENCE") {
                    return MI->Comment == "gen_reg_seq" || !UsedRegs.count(MI->Operands[0].RegNum);
                }
                return false;
            }), Ins.end());
            if (Ins.size() != before) Changed = true;
        }
    }
    return Changed;
}

// ----------------------------------------------------------------------------
// 10. 0x01e48340 (r55p0: 0x003b9f80): ValhallAllocateFAU
//   - Packs uniform loads into 64-bit FAU slots (u0..u63)
//   - Propagates FAU operands into consuming ALU instructions (at most 1 FAU per MI)
// ----------------------------------------------------------------------------
bool ValhallAllocateFAU::runOnMachineFunction(MachineFunction& MF) {
    if (mali::subpass_valhall_mir::isR54DiamondSsaMir(MF)) {
        return mali::subpass_valhall_mir::runR54DiamondAllocateFAUSink(MF);
    }
    if (mali::subpass_valhall_mir::isR54QuadDiamondSsaMir(MF)) {
        return mali::subpass_valhall_mir::runR54QuadDiamondAllocateFAUSink(MF);
    }
    if (mali::subpass_valhall_mir::runR54ComputeAllocateFAU(MF)) return true;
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
    if (mali::subpass_valhall_mir::runR54ConstCSE(MF)) return true;
    if (MF.UseR54MirMode) return false;
    bool Changed = false;
    for (auto& MBB : MF.Blocks) {
        std::unordered_map<uint64_t, uint32_t> ConstKeyToReg;
        std::unordered_map<uint32_t, uint32_t> ReplReg;
        std::vector<std::unique_ptr<MachineInstr>> Kept;
        Kept.reserve(MBB->Instrs.size());
        for (auto& MI : MBB->Instrs) {
            for (size_t k = 1; k < MI->Operands.size(); ++k) {
                if (MI->Operands[k].Kind == MachineOperand::MO_Register) {
                    auto rIt = ReplReg.find(MI->Operands[k].RegNum);
                    if (rIt != ReplReg.end()) {
                        MI->Operands[k].RegNum = rIt->second;
                        Changed = true;
                    }
                }
            }
            if (MI->MirOpcode == "MOV_IMM_i32" && MI->Operands.size() == 2 &&
                MI->Operands[0].Kind == MachineOperand::MO_Register && MI->Operands[0].RegNum >= 100 &&
                (MI->Operands[1].Kind == MachineOperand::MO_Immediate || MI->Operands[1].Kind == MachineOperand::MO_FPImmediate)) {
                uint64_t Key = 0;
                if (MI->Operands[1].Kind == MachineOperand::MO_Immediate) {
                    Key = (1ULL << 62) | static_cast<uint32_t>(MI->Operands[1].ImmVal);
                } else {
                    float fv = static_cast<float>(MI->Operands[1].FPImmVal);
                    uint32_t bits = 0;
                    std::memcpy(&bits, &fv, sizeof(bits));
                    Key = (2ULL << 62) | bits;
                }
                auto cIt = ConstKeyToReg.find(Key);
                if (cIt != ConstKeyToReg.end()) {
                    ReplReg[MI->Operands[0].RegNum] = cIt->second;
                    Changed = true;
                    continue;
                }
                ConstKeyToReg[Key] = MI->Operands[0].RegNum;
            }
            Kept.push_back(std::move(MI));
        }
        MBB->Instrs = std::move(Kept);
    }
    return Changed;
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
    if (MF.UseR54MirMode) return false;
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
            // In fragment blocks with DISCARDs, keep post-FRCP LD_PKA (used by DISCARD) after FRCP,
            // and keep a secondary LD_VAR_IMM whose non-MOV uses are all after the first DISCARD ordered after that DISCARD.
            if (MF.getFunction() && MF.getFunction()->StageKind == "fragment") {
                size_t firstDisc = N;
                for (size_t d = 0; d < N; ++d) {
                    if (MBB->Instrs[d] && MBB->Instrs[d]->Mnemonic.find("DISCARD") == 0) { firstDisc = d; break; }
                }
                if (firstDisc < N && MI->Mnemonic.find("LD_PKA") == 0) {
                    for (size_t prev = 0; prev < i; ++prev) {
                        if (MBB->Instrs[prev] && MBB->Instrs[prev]->Mnemonic.find("FRCP") == 0) {
                            addEdge(prev, i);
                            break;
                        }
                    }
                }
                if (firstDisc < N && i < firstDisc && MI->Mnemonic.find("LD_VAR_IMM") == 0 && i > 0 &&
                    !MI->Operands.empty() && MI->Operands[0].Kind == MachineOperand::MO_Register) {
                    uint32_t vReg = MI->Operands[0].RegNum;
                    bool usedBeforeDisc = false;
                    for (size_t u = i + 1; u <= firstDisc; ++u) {
                        MachineInstr* U = MBB->Instrs[u].get();
                        if (!U || U->Mnemonic == "MOV.i32") continue;
                        size_t uStart = isStoreLike(U) ? 0 : 1;
                        for (size_t k = uStart; k < U->Operands.size(); ++k) {
                            if (U->Operands[k].Kind == MachineOperand::MO_Register && U->Operands[k].RegNum == vReg) {
                                usedBeforeDisc = true;
                                break;
                            }
                        }
                        if (usedBeforeDisc) break;
                    }
                    if (!usedBeforeDisc) {
                        addEdge(firstDisc, i);
                    }
                }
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


} // namespace Valhall
} // namespace mali
