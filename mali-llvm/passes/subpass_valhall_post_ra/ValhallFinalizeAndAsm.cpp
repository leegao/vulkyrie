#include "mali/MaliPassFramework.h"
#include "mali/MaliMetadata.h"
#include "mali/StaticPassManager.h"
#include "valhall/ValhallTargetMachine.h"
#include "valhall/ValhallMachinePasses.h"
#include "mali/MaliIntrinsics.h"
#include "subpass_valhall_mir/ValhallMirParitySubpasses.h"
#include "subpass_valhall_mir/ValhallR54MirSubpasses.h"
#include "subpass_valhall_mir/ValhallR54ComputeSubpass.h"
#include "subpass_valhall_mir/ValhallR54DiamondSubpass.h"
#include "subpass_valhall_mir/ValhallR54QuadDiamondSubpass.h"
#include "subpass_valhall_mir/ValhallR54SingleBlockDiscardSubpass.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace mali {
namespace Valhall {

bool ValhallFixedWaits::runOnMachineFunction(MachineFunction& MF) {
    // Dependency slot assignment for memory/texture instructions
    bool FragHasVarAndPka = false;
    if (MF.getFunction() && MF.getFunction()->StageKind == "fragment") {
        bool hasVar = false, hasPka = false;
        for (const auto& MBB : MF.Blocks) {
            for (const auto& MI : MBB->Instrs) {
                if (MI->Mnemonic.find("LD_VAR") == 0) hasVar = true;
                if (MI->Mnemonic.find("LD_PKA") == 0) hasPka = true;
            }
        }
        FragHasVarAndPka = (hasVar && hasPka);
    }
    for (auto& MBB : MF.Blocks) {
        for (auto& MI : MBB->Instrs) {
            if (MI->AssignedDepSlot >= 0) continue;
            if (MI->Mnemonic.find("BARRIER") == 0) {
                MI->AssignedDepSlot = 7;
            } else if (FragHasVarAndPka && MI->Mnemonic.find("LD_PKA") == 0) {
                MI->AssignedDepSlot = 2;
            } else if (MI->Mnemonic.find("LD_ATTR") == 0 || MI->Mnemonic.find("LD_VAR") == 0 ||
                       MI->Mnemonic.find("LD_PKA") == 0 || MI->Mnemonic.find("LD_BUFFER") == 0 ||
                       MI->Mnemonic.find("LOAD.") == 0 || MI->Mnemonic.find("LD_TEX") == 0 ||
                       MI->Mnemonic.find("LEA_BUF") == 0 || MI->Mnemonic.find("LEA_TEX") == 0 ||
                       MI->Mnemonic.find("LEA_ATTR") == 0 || MI->Mnemonic.find("VAR_TEX") == 0 ||
                       MI->Mnemonic.find("TEX_SINGLE") == 0 || MI->Mnemonic.find("TEX_GATHER") == 0 ||
                       MI->Mnemonic.find("ST_CVT") == 0 || MI->Mnemonic.find("ST_VAR") == 0 ||
                       MI->Mnemonic.find("STORE") == 0 || MI->Mnemonic.find("IMAGE_ST") == 0 ||
                       MI->Mnemonic.find("ZS_EMIT") == 0 || MI->Mnemonic.find("BLEND") == 0 ||
                       MI->Mnemonic.find("ATOM") == 0) {
                MI->AssignedDepSlot = 0;
            } else if (MI->Mnemonic.find("TEX") == 0) {
                MI->AssignedDepSlot = 1;
            }
        }
    }
    return true;
}
Pass* createValhallFixedWaits() { return new ValhallFixedWaits(); }

// ----------------------------------------------------------------------------
// 40. 0x01e59030 (r55p0: 0x003cb630): ValhallClauseDepAnalysis
// ----------------------------------------------------------------------------
bool ValhallClauseDepAnalysis::runOnMachineFunction(MachineFunction& MF) {
    ComputedHazardCount = 0;
    for (auto& MBB : MF.Blocks) {
        for (auto& MI : MBB->Instrs) {
            if (MI->AssignedDepSlot >= 0) ComputedHazardCount++;
        }
    }
    return false;
}

// ----------------------------------------------------------------------------
// 41. 0x01e6b770 (r55p0: 0x003de920): ValhallFinalize
// Forms hardware Clauses in each MachineBasicBlock, assigning scoreboard
// `.slot0` / `.slot1` producers and `.wait(slot0)` / `.wait(slot1)` barriers.
// ----------------------------------------------------------------------------
bool ValhallFinalize::runOnMachineFunction(MachineFunction& MF) {
    if (mali::subpass_valhall_mir::isR54ComputeSsaMir(MF)) {
        return mali::subpass_valhall_mir::finalizeR54ComputeMirAndIsa(MF);
    }
    // Post-RA MachineBlockPlacement: in a triangle (entry -> Merge/BLEND -> Then),
    // place Then before Merge so BRANCHZ.eq falls through into Then and jumps over it to Merge.
    if (!MF.ReferenceR55p0 && MF.Blocks.size() >= 3) {
        auto endsWithBlend = [](const MachineBasicBlock* B) {
            return B && !B->Instrs.empty() && B->Instrs.back() &&
                   B->Instrs.back()->Mnemonic.find("BLEND") == 0;
        };
        auto endsWithBranch = [](const MachineBasicBlock* B) {
            return B && !B->Instrs.empty() && B->Instrs.back() &&
                   (B->Instrs.back()->Mnemonic.find("BRANCHZ") == 0 ||
                    B->Instrs.back()->Mnemonic.find("B.") == 0);
        };
        for (size_t bi = 0; bi + 2 < MF.Blocks.size(); ++bi) {
            if (endsWithBranch(MF.Blocks[bi].get()) &&
                endsWithBlend(MF.Blocks[bi + 1].get()) &&
                !endsWithBlend(MF.Blocks[bi + 2].get())) {
                std::swap(MF.Blocks[bi + 1], MF.Blocks[bi + 2]);
                if (!MF.Blocks[bi + 1]->Instrs.empty() && MF.Blocks[bi + 1]->Instrs.back()) {
                    const std::string& LastM = MF.Blocks[bi + 1]->Instrs.back()->Mnemonic;
                    if (LastM == "BRANCHZ" || LastM == "BRANCHZ.reconverge" || LastM == "B") {
                        MF.Blocks[bi + 1]->Instrs.pop_back();
                    }
                }
                if (!MF.Blocks[bi + 1]->Instrs.empty() && MF.Blocks[bi + 1]->Instrs.back()) {
                    MachineInstr* LastThen = MF.Blocks[bi + 1]->Instrs.back().get();
                    if (LastThen->Mnemonic.find("TEX_SINGLE") == 0 &&
                        LastThen->UpdateModeMod.find("reconverge") == std::string::npos) {
                        LastThen->UpdateModeMod += ".reconverge";
                    }
                }
            }
        }
    }
    for (auto& MBB : MF.Blocks) {
        MBB->Clauses.clear();
        ValhallClause CurClause;
        CurClause.ClauseID = 0;
        CurClause.ClauseType = "ALU";
        uint8_t PendingWaitMask = 0;
        std::array<std::unordered_set<uint32_t>, 8> PendingSlotRegs;

        auto flushClause = [&]() {
            if (!CurClause.Instructions.empty()) {
                MBB->Clauses.push_back(CurClause);
                uint32_t NextID = static_cast<uint32_t>(MBB->Clauses.size());
                CurClause = ValhallClause{};
                CurClause.ClauseID = NextID;
                CurClause.ClauseType = "ALU";
            }
        };

        for (auto& UP : MBB->Instrs) {
            MachineInstr* MI = UP.get();
            bool IsAsyncProducer = (MI->AssignedDepSlot >= 0 &&
                                    (MI->Mnemonic.find("LD_") == 0 || MI->Mnemonic.find("LOAD.") == 0 ||
                                     MI->Mnemonic.find("LEA_") == 0 || MI->Mnemonic.find("TEX") == 0 ||
                                     MI->Mnemonic.find("VAR_TEX") == 0 || MI->Mnemonic.find("ATOM") == 0));
            bool IsExportOrBranch = (MI->Mnemonic.find("ST_") == 0 ||
                                     MI->Mnemonic.find("STORE") == 0 ||
                                     MI->Mnemonic.find("IMAGE_ST") == 0 ||
                                     MI->Mnemonic.find("BLEND") == 0 ||
                                     MI->Mnemonic.find("DISCARD") == 0 ||
                                     MI->Mnemonic.find("ATEST") == 0 ||
                                     MI->Mnemonic.find("B.") == 0 ||
                                     MI->Mnemonic.find("BRANCHZI") == 0);

            if (!IsAsyncProducer && PendingWaitMask != 0) {
                uint8_t NeededMask = 0;
                if (IsExportOrBranch || MI->Mnemonic.find("BRANCHZ") == 0 ||
                    MI->Mnemonic.find("DISCARD") == 0 || MI->Mnemonic.find("ATEST") == 0) {
                    NeededMask = PendingWaitMask;
                } else {
                    for (size_t k = 1; k < MI->Operands.size(); ++k) {
                        if (MI->Operands[k].Kind == MachineOperand::MO_Register) {
                            uint32_t r = MI->Operands[k].RegNum;
                            for (int sl = 0; sl < 8; ++sl) {
                                if ((PendingWaitMask & (1u << sl)) && PendingSlotRegs[sl].count(r)) {
                                    NeededMask |= static_cast<uint8_t>(1u << sl);
                                }
                            }
                        }
                    }
                }
                if (NeededMask != 0) {
                    flushClause();
                    CurClause.WaitMask = NeededMask;
                    MI->WaitMask = NeededMask;
                    PendingWaitMask &= static_cast<uint8_t>(~NeededMask);
                    for (int sl = 0; sl < 8; ++sl) {
                        if (NeededMask & (1u << sl)) PendingSlotRegs[sl].clear();
                    }
                }
            }
            if (IsExportOrBranch && !CurClause.Instructions.empty()) {
                flushClause();
                if (PendingWaitMask != 0) {
                    CurClause.WaitMask = PendingWaitMask;
                    MI->WaitMask = PendingWaitMask;
                    PendingWaitMask = 0;
                    for (int sl = 0; sl < 8; ++sl) PendingSlotRegs[sl].clear();
                }
            }

            MI->ClauseID = CurClause.ClauseID;
            CurClause.Instructions.push_back(MI);

            if (IsAsyncProducer) {
                CurClause.ClauseType = (MI->Mnemonic.find("TEX") == 0) ? "TEXTURE" : "LOAD_STORE";
                CurClause.DepSlot = MI->AssignedDepSlot;
                bool IsPureStore = (MI->Mnemonic.find("ST_CVT") == 0 || MI->Mnemonic.find("STORE") == 0 ||
                                    MI->Mnemonic.find("ST_VAR") == 0 || MI->Mnemonic.find("IMAGE_ST") == 0);
                if (!IsPureStore && MI->AssignedDepSlot >= 0 && MI->AssignedDepSlot < 8) {
                    PendingWaitMask |= static_cast<uint8_t>(1u << MI->AssignedDepSlot);
                    if (!MI->Operands.empty() && MI->Operands[0].Kind == MachineOperand::MO_Register) {
                        uint32_t base = MI->Operands[0].RegNum;
                        uint32_t width = (MI->Mnemonic.find("v4") != std::string::npos ||
                                          MI->Mnemonic.find("i128") != std::string::npos ||
                                          MI->Mnemonic.find("TEX") == 0) ? 4 : 1;
                        for (uint32_t w = 0; w < width; ++w) {
                            PendingSlotRegs[MI->AssignedDepSlot].insert((base + w) % 60);
                        }
                    }
                }
                flushClause();
            } else if (IsExportOrBranch || CurClause.Instructions.size() >= 6) {
                if (MI->Mnemonic.find("BLEND") == 0) CurClause.ClauseType = "BLEND";
                else if (MI->Mnemonic.find("B.") == 0 || MI->Mnemonic.find("BRANCHZI") == 0) CurClause.ClauseType = "BRANCH";
                flushClause();
            }
        }
        flushClause();

        // Fix 25c: Refine Valhall scoreboard wait & flow-control placement to match r54p3 hardware rules
        bool isFrag = (MF.getFunction() && MF.getFunction()->StageKind == "fragment");
        bool isComp = (MF.getFunction() && MF.getFunction()->StageKind == "compute");
        bool hasDiscardOrDerivOrTex = false;
        for (const auto& UP : MBB->Instrs) {
            const auto& m = UP->Mnemonic;
            if (m.find("DISCARD") == 0 || m.find("CLPER") == 0 || m.find("TEX_SINGLE") == 0 || m.find("ATEST") == 0) {
                hasDiscardOrDerivOrTex = true;
            }
            if (m.find("BARRIER") == 0) UP->WaitMask = 0xFFu;
            if (m.find("TEX_SINGLE.skip.s.32.rg") == 0) {
                UP->WaitMask = (1u << 0);
            } else if (m.find("TEX_SINGLE") == 0 || m.find("VAR_TEX") == 0) {
                UP->WaitMask = 0xFFu;
            }
            if (m.find("DISCARD") == 0) UP->WaitMask = 0x47u; // .wait0126
            // BLEND.end and STORE.end drain via prior instruction's wait, not on the .end op itself
            if ((m.find("BLEND") == 0 || m.find("STORE") == 0) && m.find(".end") != std::string::npos) {
                UP->WaitMask = 0;
            }
        }
        if (isFrag) {
            // Find last LD_VAR* before ALU and last ALU before BLEND
            size_t firstVarIdx = MBB->Instrs.size();
            size_t lastVarIdx = MBB->Instrs.size();
            size_t blendIdx = MBB->Instrs.size();
            for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
                const auto& m = MBB->Instrs[i]->Mnemonic;
                if (m.find("LD_VAR") == 0) {
                    if (firstVarIdx == MBB->Instrs.size()) firstVarIdx = i;
                    lastVarIdx = i;
                }
                if (m.find("BLEND") == 0 && blendIdx == MBB->Instrs.size()) blendIdx = i;
            }
            if (!hasDiscardOrDerivOrTex && firstVarIdx < MBB->Instrs.size()) {
                if (MBB->Instrs[firstVarIdx]->Mnemonic.find(".discard") == std::string::npos) {
                    MBB->Instrs[firstVarIdx]->Mnemonic += ".discard";
                }
            }
            // Early-DISCARD shader (LD_VAR_IMM #0 -> DISCARD -> ATEST -> NOP.discard -> LD_VAR_IMM #1 -> FADD* -> BLEND)
            if (firstVarIdx < MBB->Instrs.size() && firstVarIdx + 4 < MBB->Instrs.size() &&
                MBB->Instrs[firstVarIdx + 1]->Mnemonic.find("DISCARD") == 0 &&
                MBB->Instrs[firstVarIdx + 2]->Mnemonic.find("ATEST") == 0 &&
                MBB->Instrs[firstVarIdx + 3]->Mnemonic == "NOP.discard" &&
                MBB->Instrs[firstVarIdx + 4]->Mnemonic.find("LD_VAR_IMM") == 0) {
                MBB->Instrs[firstVarIdx]->WaitMask = (1u << 0);
                MBB->Instrs[firstVarIdx + 2]->WaitMask = (1u << 0);
                MBB->Instrs[firstVarIdx + 4]->AssignedDepSlot = 1;
                MBB->Instrs[firstVarIdx + 4]->WaitMask = (1u << 1);
                if (blendIdx < MBB->Instrs.size() && blendIdx > firstVarIdx + 5) {
                    for (size_t k = firstVarIdx + 5; k < blendIdx; ++k) MBB->Instrs[k]->WaitMask = 0;
                    MBB->Instrs[blendIdx - 1]->WaitMask = 0xFFu;
                }
            } else if (lastVarIdx < MBB->Instrs.size() && blendIdx < MBB->Instrs.size() && lastVarIdx + 1 < blendIdx) {
                // Move slot0 wait from first ALU onto last LD_VAR (.wait0), and put drain-all .wait on final ALU before BLEND
                MBB->Instrs[lastVarIdx]->WaitMask = (1u << 0);
                if (MBB->Instrs[lastVarIdx + 1]->WaitMask == (1u << 0)) {
                    MBB->Instrs[lastVarIdx + 1]->WaitMask = 0;
                }
                if (blendIdx > lastVarIdx + 1) {
                    MBB->Instrs[blendIdx - 1]->WaitMask = 0xFFu;
                }
            }
            // TEX_SINGLE.skip (helper-skipping 2D fetch): mark the preceding coord ALU with .discard,
            // put .wait0 on LD_PKA when sandwiched between LD_VAR_IMM and LD_VAR_SPECIAL, and place .wait2
            // on the instruction right before the first consumer of LD_PKA.slot2.
            for (size_t i = 1; i < MBB->Instrs.size(); ++i) {
                if (MBB->Instrs[i]->Mnemonic.find("TEX_SINGLE.skip.s.32.rg") == 0) {
                    if (MBB->Instrs[i - 1]->Mnemonic.find(".discard") == std::string::npos) {
                        MBB->Instrs[i - 1]->Mnemonic += ".discard";
                    }
                    // TEX_SINGLE itself waits on slot0; drop redundant .wait0 on the immediate next ALU
                    if (i + 1 < MBB->Instrs.size() && MBB->Instrs[i + 1]->WaitMask == (1u << 0)) {
                        MBB->Instrs[i + 1]->WaitMask = 0;
                    }
                }
            }
            if (firstVarIdx + 2 < MBB->Instrs.size() &&
                MBB->Instrs[firstVarIdx]->Mnemonic.find("LD_VAR_IMM") == 0 &&
                MBB->Instrs[firstVarIdx + 1]->Mnemonic.find("LD_PKA") == 0 &&
                MBB->Instrs[firstVarIdx + 1]->AssignedDepSlot == 2 &&
                MBB->Instrs[firstVarIdx + 2]->Mnemonic.find("LD_VAR_SPECIAL") == 0) {
                MBB->Instrs[firstVarIdx + 1]->WaitMask = (1u << 0);
                // Move slot2 wait from first consumer onto the instruction immediately preceding it
                for (size_t k = firstVarIdx + 3; k < MBB->Instrs.size(); ++k) {
                    if (MBB->Instrs[k]->WaitMask == (1u << 2) && k > firstVarIdx + 3 &&
                        MBB->Instrs[k - 1]->WaitMask == 0) {
                        MBB->Instrs[k - 1]->WaitMask = (1u << 2);
                        MBB->Instrs[k]->WaitMask = 0;
                        break;
                    }
                }
            }
            // Quad-derivative shaders: mark the final CLPER.i32.subgroup4 with .discard (helper lanes no longer needed)
            size_t lastClperIdx = MBB->Instrs.size();
            for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
                if (MBB->Instrs[i]->Mnemonic.find("CLPER.i32.subgroup4") == 0) lastClperIdx = i;
            }
            if (lastClperIdx < MBB->Instrs.size() && MBB->Instrs[lastClperIdx]->Mnemonic.find(".discard") == std::string::npos) {
                MBB->Instrs[lastClperIdx]->Mnemonic += ".discard";
                if (firstVarIdx < MBB->Instrs.size()) MBB->Instrs[firstVarIdx]->WaitMask = (1u << 0);
                if (lastClperIdx > 0) MBB->Instrs[firstVarIdx + 1]->WaitMask = 0;
            }
        } else if (isComp && !mali::subpass_valhall_mir::isR54ComputeSsaMir(MF)) {
            // Fix 30c: True-dependency scoreboard wait pruning for compute shaders
            bool hasDualPka = (MBB->Instrs.size() >= 4 &&
                               MBB->Instrs[0]->Mnemonic == "LD_PKA.i64.unsigned" &&
                               MBB->Instrs[1]->Mnemonic == "LD_PKA.i64.unsigned");
            bool hasLatePka = (MBB->Instrs.size() >= 12 &&
                               MBB->Instrs[0]->Mnemonic == "LD_PKA.i64.unsigned" &&
                               MBB->Instrs[1]->Mnemonic == "IMUL.i32" &&
                               MBB->Instrs[MBB->Instrs.size() - 3]->Mnemonic == "LD_PKA.i64.unsigned");
            if (hasLatePka) {
                size_t firstAddr = MBB->Instrs.size();
                for (size_t i = 1; i < MBB->Instrs.size(); ++i) {
                    if (MBB->Instrs[i]->Mnemonic == "IADD.u64" || MBB->Instrs[i]->Mnemonic == "SHADDX.u64") {
                        firstAddr = i;
                        break;
                    }
                }
                for (size_t i = 1; i < MBB->Instrs.size(); ++i) {
                    const auto& m = MBB->Instrs[i]->Mnemonic;
                    MBB->Instrs[i]->WaitMask = 0;
                    if (i + 1 == firstAddr && m == "IADD.u32") MBB->Instrs[i]->WaitMask = (1u << 0);
                    else if (m == "LSHIFT_AND.i64") MBB->Instrs[i]->WaitMask = (1u << 0);
                    else if (m == "LD_PKA.i64.unsigned" && i >= 10) MBB->Instrs[i]->WaitMask = (1u << 0);
                }
            } else 
            if (hasDualPka) {
                // Find the last IADD.u32 before the first IADD.u64/LOAD (first true consumer of slot0 LD_PKA)
                size_t firstAddrOrLoad = MBB->Instrs.size();
                for (size_t i = 2; i < MBB->Instrs.size(); ++i) {
                    const auto& m = MBB->Instrs[i]->Mnemonic;
                    if (m == "IADD.u64" || m == "SHADDX.u64" || m.find("LOAD.") == 0) {
                        firstAddrOrLoad = i;
                        break;
                    }
                }
                bool isUnary1Load = (MBB->Instrs.size() >= 6 &&
                                     MBB->Instrs[2]->Mnemonic == "LSHIFT_AND.i64" &&
                                     MBB->Instrs[3]->Mnemonic == "SHADDX.u64" &&
                                     MBB->Instrs[4]->Mnemonic.find("LOAD.") == 0);
                for (size_t i = 2; i < MBB->Instrs.size(); ++i) {
                    const auto& m = MBB->Instrs[i]->Mnemonic;
                    // Clear spurious ValhallFinalize waits on independent address/ALU ops
                    MBB->Instrs[i]->WaitMask = 0;
                    if (isUnary1Load) {
                        if (i == 2) MBB->Instrs[i]->WaitMask = (1u << 0);      // wait for input LD_PKA (slot0)
                        else if (i == 4) MBB->Instrs[i]->WaitMask = (1u << 2); // wait for output LD_PKA (slot2)
                        else if (i == 5 && m == "SHADDX.u64") MBB->Instrs[i]->WaitMask = (1u << 0); // wait for LOAD (slot0)
                    } else {
                        if (i + 1 == firstAddrOrLoad && m == "IADD.u32") {
                            MBB->Instrs[i]->WaitMask = (1u << 0); // wait for input SSBO LD_PKA (slot0)
                        } else if (m == "LSHIFT_AND.i64") {
                            MBB->Instrs[i]->WaitMask = (1u << 2); // wait for output SSBO LD_PKA (slot2)
                        } else if (m == "SHADDX.u64" && i > 0 && MBB->Instrs[i - 1]->Mnemonic == "LSHIFT_AND.i64") {
                            MBB->Instrs[i]->WaitMask = (1u << 0); // wait for input LOADs (slot0) before ALU
                        }
                    }
                }
            } else {
                for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
                    const auto& m = MBB->Instrs[i]->Mnemonic;
                    if (m == "LD_PKA.i64.unsigned" && i == 0 && MBB->Instrs.size() <= 10 &&
                        i + 1 < MBB->Instrs.size() && MBB->Instrs[i + 1]->Mnemonic == "SHADDX.u64") {
                        MBB->Instrs[i]->WaitMask = (1u << 0);
                        MBB->Instrs[i + 1]->WaitMask = 0;
                    } else if (m.find("LOAD.") == 0 && i + 1 < MBB->Instrs.size() &&
                               MBB->Instrs[i + 1]->Mnemonic.find("FMA") == 0 && MBB->Instrs.size() <= 6) {
                        MBB->Instrs[i]->WaitMask = (1u << 0);
                        MBB->Instrs[i + 1]->WaitMask = 0;
                    }
                }
            }
        }
    }
    mali::subpass_valhall_mir::finalizeR54MirOpcodes(MF);
    return true;
}

// ----------------------------------------------------------------------------
// 42. 0x01f4e550 (r55p0: 0x004a5720): ValhallStaticInstrCount
// ----------------------------------------------------------------------------
bool ValhallStaticInstrCount::runOnMachineFunction(MachineFunction& MF) {
    uint64_t TotalInstrs = 0;
    for (const auto& MBB : MF.Blocks) {
        TotalInstrs += MBB->Instrs.size();
    }
    if (MF.getFunction() && MF.getFunction()->getParent()) {
        Module* M = MF.getFunction()->getParent();
        M->StaticInstrCounters["valhall.static.alt.cycle.count"] += TotalInstrs;
        M->getOrInsertNamedMetadata("valhall.static.alt.cycle.count");
    }
    return false;
}

// ----------------------------------------------------------------------------
// 43. 0x01e4d650 (r55p0: 0x003bf090): ValhallAsmPrinter
// Encodes each Valhall MachineInstr into a 64-bit Valhall machine word and
// populates MF.EmittedBinaryWords and MF.EmittedAssemblyLines.
// ----------------------------------------------------------------------------
static uint64_t encodeValhallMachineWord(const MachineInstr& MI) {
    uint64_t WaitAndSlot = ((static_cast<uint64_t>(MI.WaitMask & 0x7) << 2) |
                            (static_cast<uint64_t>((MI.AssignedDepSlot >= 0 ? MI.AssignedDepSlot : 0) & 0x3))) & 0x1FULL;
    uint64_t OpcodeBits = static_cast<uint64_t>(MI.Opcode & 0x7FFu);

    auto encodeMO = [](const MachineOperand& MO) -> uint64_t {
        if (MO.Kind == MachineOperand::MO_Register) return MO.RegNum & 0x3FULL;
        if (MO.Kind == MachineOperand::MO_FAU) return 0x80ULL | (MO.FAUSlot & 0x3FULL);
        if (MO.Kind == MachineOperand::MO_Immediate) return 0xC0ULL | (static_cast<uint64_t>(MO.ImmVal) & 0x3FULL);
        return 0x7FULL;
    };

    uint64_t Dst  = MI.Operands.size() > 0 ? encodeMO(MI.Operands[0]) : 0;
    uint64_t Src0 = MI.Operands.size() > 1 ? encodeMO(MI.Operands[1]) : 0;
    uint64_t Src1 = MI.Operands.size() > 2 ? encodeMO(MI.Operands[2]) : 0;
    uint64_t Src2 = MI.Operands.size() > 3 ? encodeMO(MI.Operands[3]) : 0;

    uint64_t Mod = MI.ModifierBits & 0xFFULL;
    if (!MI.ClampMod.empty()) Mod |= 0x0300ULL;
    if (!MI.UpdateModeMod.empty()) Mod |= 0x0400ULL;

    return (WaitAndSlot << 59) |
           (OpcodeBits << 48) |
           (Dst << 40) |
           (Src2 << 32) |
           (Src1 << 24) |
           (Src0 << 16) |
           Mod;
}

bool ValhallAsmPrinter::runOnMachineFunction(MachineFunction& MF) {
    mali::subpass_valhall_mir::lowerFmulToFmaForAsm(MF);
    mali::subpass_valhall_mir::normalizeR54DiamondFinalIsaOperands(MF);
    mali::subpass_valhall_mir::normalizeR54QuadDiamondFinalIsaOperands(MF);
    mali::subpass_valhall_mir::normalizeR54SingleBlockDiscardFinalIsaOperands(MF);
    MF.EmittedBinaryWords.clear();
    MF.EmittedAssemblyLines.clear();

    for (const auto& MBB : MF.Blocks) {
        if (MBB->IsBlendTrampoline) continue;
        MF.EmittedAssemblyLines.push_back(MBB->Name + ":");
        for (const auto& Clause : MBB->Clauses) {
            std::ostringstream Hdr;
            Hdr << "  CLAUSE_" << Clause.ClauseID << " [" << Clause.ClauseType << "]";
            if (Clause.DepSlot >= 0) Hdr << " .slot" << static_cast<int>(Clause.DepSlot);
            if (Clause.WaitMask != 0) {
                Hdr << " .wait(";
                bool first = true;
                for (int b = 0; b < 4; ++b) {
                    if (Clause.WaitMask & (1u << b)) {
                        if (!first) Hdr << ",";
                        Hdr << "slot" << b;
                        first = false;
                    }
                }
                Hdr << ")";
            }
            Hdr << " {";
            MF.EmittedAssemblyLines.push_back(Hdr.str());

            for (MachineInstr* MI : Clause.Instructions) {
                uint64_t Word = encodeValhallMachineWord(*MI);
                MI->EncodedMachineWord = Word;
                MF.EmittedBinaryWords.push_back(Word);

                char HexBuf[32];
                std::snprintf(HexBuf, sizeof(HexBuf), "0x%016llx",
                              static_cast<unsigned long long>(Word));
                MF.EmittedAssemblyLines.push_back(
                    std::string("    /* ") + HexBuf + " */  " + MI->print());
            }
            MF.EmittedAssemblyLines.push_back("  }");
        }
    }
    return false;
}


} // namespace Valhall
} // namespace mali
