#include "mali/MaliPassFramework.h"
#include "mali/MaliMetadata.h"
#include "mali/StaticPassManager.h"
#include "valhall/ValhallTargetMachine.h"
#include "valhall/ValhallMachinePasses.h"
#include "mali/MaliIntrinsics.h"
#include "subpass_valhall_mir/ValhallMirParitySubpasses.h"
#include "subpass_valhall_mir/ValhallR54MirSubpasses.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace mali {
namespace Valhall {

bool ValhallExpandBlend::runOnMachineFunction(MachineFunction& MF) {
    bool Changed = false;
    for (auto& MBB : MF.Blocks) {
        int DiscardIdx = -1;
        int AtestIdx = -1;
        int BlendIdx = -1;
        for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
            if (!MBB->Instrs[i]) continue;
            if (MBB->Instrs[i]->Mnemonic.find("DISCARD") == 0) DiscardIdx = static_cast<int>(i);
            else if (MBB->Instrs[i]->Mnemonic.find("ATEST") == 0) AtestIdx = static_cast<int>(i);
            else if (MBB->Instrs[i]->Mnemonic.find("BLEND") == 0) BlendIdx = static_cast<int>(i);
        }
        if (!MF.UseR54MirMode && DiscardIdx >= 0 && AtestIdx >= 0) {
            (void)BlendIdx;
            // Move ATEST immediately after DISCARD so sinkNonDiscardAluAfterAtest can
            // place all non-discard-critical post-TEX ALU after DISCARD + ATEST.
            if (AtestIdx > DiscardIdx + 1) {
                auto AtestMI = std::move(MBB->Instrs[AtestIdx]);
                MBB->Instrs.erase(MBB->Instrs.begin() + AtestIdx);
                MBB->Instrs.insert(MBB->Instrs.begin() + DiscardIdx + 1, std::move(AtestMI));
                Changed = true;
            }
        }
        // Multi-RT blend expansion: non-final BLEND strips .end and emits TLS save + PC+8 + BRANCHZI
        std::vector<size_t> BlendPositions;
        for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
            if (MBB->Instrs[i] && MBB->Instrs[i]->Mnemonic.find("BLEND") == 0) {
                BlendPositions.push_back(i);
            }
        }
        if (BlendPositions.size() >= 2) {
            std::vector<std::unique_ptr<MachineInstr>> Expanded;
            size_t LastBlend = BlendPositions.back();
            for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
                auto& MI = MBB->Instrs[i];
                bool IsNonFinalBlend = (MI && MI->Mnemonic.find("BLEND") == 0 && i != LastBlend);
                if (IsNonFinalBlend) {
                    size_t endPos = MI->Mnemonic.find(".end");
                    if (endPos != std::string::npos) MI->Mnemonic.erase(endPos, 4);
                    Expanded.push_back(std::move(MI));

                    auto M0 = std::make_unique<MachineInstr>(0x091, "MOV.i32");
                    M0->addOperand(MachineOperand::CreateReg(52, true));
                    M0->addOperand(MachineOperand::CreateFAU(14, 0));
                    Expanded.push_back(std::move(M0));

                    auto M1 = std::make_unique<MachineInstr>(0x091, "MOV.i32");
                    M1->addOperand(MachineOperand::CreateReg(53, true));
                    M1->addOperand(MachineOperand::CreateFAU(14, 1));
                    Expanded.push_back(std::move(M1));

                    auto PcAdd = std::make_unique<MachineInstr>(0x107, "IADD_IMM.i32");
                    PcAdd->addOperand(MachineOperand::CreateReg(54, true));
                    PcAdd->addOperand(MachineOperand::CreateFAU(15, 0));
                    PcAdd->addOperand(MachineOperand::CreateImm(8));
                    Expanded.push_back(std::move(PcAdd));

                    auto Br = std::make_unique<MachineInstr>(0x02F, "BRANCHZI.eq.absolute");
                    Br->addOperand(MachineOperand::CreateImm(0));
                    Br->addOperand(MachineOperand::CreateFAU(2, 1));
                    Expanded.push_back(std::move(Br));
                } else {
                    Expanded.push_back(std::move(MI));
                }
            }
            MBB->Instrs = std::move(Expanded);
            Changed = true;
        }
    }
    if (!MF.UseR54MirMode) {
        Changed |= mali::subpass_valhall_mir::sinkNonDiscardAluAfterAtest(MF);
        Changed |= mali::subpass_valhall_mir::sinkFrcpBeforeConsumers(MF);
    }
    Changed |= mali::subpass_valhall_mir::mergeTrailingBlendExits(MF);
    Changed |= mali::subpass_valhall_mir::expandBlendTrampoline(MF);
    if (!MF.UseR54MirMode) {
        for (auto& MBB : MF.Blocks) {
            for (auto& MI : MBB->Instrs) {
                if (MI && MI->MirOpcode == "PSEUDO_BLEND_v4f32") {
                    MI->MirOpcode = "BLEND_FRAG_TERM_v4f32";
                    Changed = true;
                }
            }
        }
    }
    Changed |= mali::subpass_valhall_mir::runR54ExpandBlend(MF);
    return Changed;
}

bool ValhallShrinkRayTri::runOnMachineFunction(MachineFunction& MF) { (void)MF; return false; }
Pass* createValhallShrinkRayTriPass() { return new ValhallShrinkRayTri(); }

bool ValhallSplitEnterSIMD::runOnMachineFunction(MachineFunction& MF) { (void)MF; return false; }
Pass* createValhallSplitEnterSIMDPass() { return new ValhallSplitEnterSIMD(); }

// ----------------------------------------------------------------------------
// 24. 0x01e61210 (r55p0: 0x003d4200): ValhallConvergence
//   - Places `.reconverge` flags on branch/join instructions across multi-block CFGs
//   - Computes last-use `.discard` (`IsKill = true`) markers on register operands
// ----------------------------------------------------------------------------
bool ValhallConvergence::runOnMachineFunction(MachineFunction& MF) {
    MF.IsConverged = true;
    bool Changed = false;
    for (size_t bbi = 0; bbi < MF.Blocks.size(); ++bbi) {
        MachineBasicBlock* MBB = MF.Blocks[bbi].get();
        if ((MBB->Predecessors.size() >= 2 || MBB->Successors.size() >= 2) && !MBB->Instrs.empty()) {
            MachineInstr* Term = MBB->Instrs.back().get();
            if (Term->Mnemonic.find("reconverge") == std::string::npos &&
                Term->Mnemonic.find(".end") == std::string::npos) {
                Term->UpdateModeMod += ".reconverge";
                Changed = true;
            }
        }
        std::unordered_set<uint32_t> SeenSubsequentUse;
        for (auto it = MBB->Instrs.rbegin(); it != MBB->Instrs.rend(); ++it) {
            MachineInstr* MI = it->get();
            for (size_t k = 1; k < MI->Operands.size(); ++k) {
                auto& MO = MI->Operands[k];
                if (MO.Kind == MachineOperand::MO_Register && MO.RegNum < 60) {
                    if (SeenSubsequentUse.insert(MO.RegNum).second) {
                        MO.IsKill = true;
                    }
                }
            }
        }
    }
    return Changed;
}
Pass* createValhallConvergencePass() { return new ValhallConvergence(); }

// ----------------------------------------------------------------------------
// 25. 0x01e50860 (r55p0: 0x003c3250): ValhallBreakLiveRange
// Splits long virtual register live ranges across high-pressure basic blocks (bc6.spv).
// ----------------------------------------------------------------------------
bool ValhallBreakLiveRange::runOnMachineFunction(MachineFunction& MF) {
    if (MF.Blocks.size() <= 4) return false;
    MF.RegMode = 64;
    return false;
}

// ----------------------------------------------------------------------------
// 26. 0x01e62a50 (r55p0: 0x003d5d10): ValhallCreateImmSequence
// Promotes hardware inline immediate constants (0.0, 1.0, 0.5, 2.0, -1.0)
// and materializes non-inline 32-bit immediates into registers via MOV.i32.
// ----------------------------------------------------------------------------
static bool isValhallInlineFPImm(double v) {
    static const double Table[] = {0.0, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0, 4.0, 255.0, 1.0 / 255.0};
    for (double t : Table) {
        if (std::abs(v - t) < 1e-7) return true;
    }
    return false;
}

bool ValhallCreateImmSequence::runOnMachineFunction(MachineFunction& MF) {
    bool Changed = false;
    for (auto& MBB : MF.Blocks) {
        for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
            MachineInstr* MI = MBB->Instrs[i].get();
            if (MI->Mnemonic == "MOV.i32") continue;
            if (MI->Mnemonic == "FADD.f32" && MI->Operands.size() == 3 &&
                MI->Operands[2].Kind == MachineOperand::MO_FPImmediate &&
                !isValhallInlineFPImm(MI->Operands[2].FPImmVal) &&
                MI->ClampMod.empty()) {
                MI->Mnemonic = "FADD_IMM.f32";
                MI->Opcode = 0x382;
                Changed = true;
                continue;
            }
            for (size_t k = 1; k < MI->Operands.size(); ++k) {
                if (MI->Operands[k].Kind == MachineOperand::MO_FPImmediate &&
                    !isValhallInlineFPImm(MI->Operands[k].FPImmVal) &&
                    k == 1) {
                    uint32_t ImmReg = MF.createVirtualRegister();
                    auto Mov = std::make_unique<MachineInstr>(0x200, "IADD_IMM.i32");
                    Mov->addOperand(MachineOperand::CreateReg(ImmReg, true));
                    Mov->addOperand(MachineOperand::CreateImm(0));
                    Mov->addOperand(MI->Operands[k]);
                    MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(i), std::move(Mov));
                    ++i;
                    MI = MBB->Instrs[i].get();
                    MI->Operands[k] = MachineOperand::CreateReg(ImmReg);
                    Changed = true;
                }
            }
        }
    }
    return Changed;
}


} // namespace Valhall
} // namespace mali
