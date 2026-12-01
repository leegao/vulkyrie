#include "mali/MaliPassFramework.h"
#include "mali/MaliMetadata.h"
#include "mali/StaticPassManager.h"
#include "valhall/ValhallTargetMachine.h"
#include "valhall/ValhallMachinePasses.h"
#include "mali/MaliIntrinsics.h"
#include "subpass_valhall_mir/ValhallMirParitySubpasses.h"
#include "subpass_valhall_mir/ValhallR54MirSubpasses.h"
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

bool ValhallPilotOffset::runOnMachineFunction(MachineFunction& MF) {
    (void)MF;
    return false;
}
Pass* createValhallPilotOffset() { return new ValhallPilotOffset(); }

bool ValhallQuadDivergentTex::runOnMachineFunction(MachineFunction& MF) {
    (void)MF;
    return false;
}

bool ValhallTruncateImmediates::runOnMachineFunction(MachineFunction& MF) {
    (void)MF;
    return false;
}

bool ValhallShrinkSamplePos::runOnMachineFunction(MachineFunction& MF) {
    return mali::subpass_valhall_mir::runR54ShrinkSamplePosAndPreTexCombine(MF);
}
Pass* createValhallShrinkSamplePos() { return new ValhallShrinkSamplePos(); }

// ----------------------------------------------------------------------------
// 8. 0x01fa37d0 (r55p0: 0x004ec120): ValhallTexCombine
// Combines adjacent TEX_SINGLE instructions sharing UV coordinates into TEX_DUAL.
// ----------------------------------------------------------------------------
bool ValhallTexCombine::runOnMachineFunction(MachineFunction& MF) {
    if (mali::subpass_valhall_mir::isR54ComputeSsaMir(MF))
        return mali::subpass_valhall_mir::runR54ComputePreTexCombine(MF);
    bool Changed = false;
    if (!MF.ReferenceR55p0 && !MF.UseR54MirMode) {
        for (auto& MBB : MF.Blocks) {
            for (auto& MI : MBB->Instrs) {
                if (MI && MI->MirOpcode == "PSEUDO_FRECIP_FAST_f32") {
                    MI->MirOpcode = "FRCP_f32";
                    Changed = true;
                }
            }
        }
    }
    for (auto& MBB : MF.Blocks) {
        for (size_t i = 0; i + 1 < MBB->Instrs.size(); ++i) {
            auto& A = MBB->Instrs[i];
            if (A->Mnemonic.find("TEX_SINGLE") != 0 || A->Operands.size() < 2) continue;
            size_t j = i + 1;
            while (j < MBB->Instrs.size() && MBB->Instrs[j]->Mnemonic == "MOV.i32" &&
                   MBB->Instrs[j]->Operands.size() == 2 && MBB->Instrs[j]->Operands[1].SubReg > 0) {
                ++j;
            }
            if (j < MBB->Instrs.size()) {
                auto& B = MBB->Instrs[j];
                if (B->Mnemonic.find("TEX_SINGLE") == 0 && B->Operands.size() >= 2 &&
                    A->Operands[1].isIdenticalTo(B->Operands[1])) {
                    if (A->Mnemonic.find(".r.2d.computed") != std::string::npos &&
                        B->Mnemonic.find(".r.2d.computed") != std::string::npos) {
                        A->Mnemonic = "TEX_DUAL.s.32.32.r.2d.computed";
                    } else {
                        A->Mnemonic = "TEX_DUAL.2d.v4.f32";
                    }
                    A->Opcode = 0x68C;
                    MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(j));
                    Changed = true;
                }
            }
        }
        {
            // Only fuse LD_VAR_IMM + TEX_SINGLE/TEX_GATHER4 into VAR_TEX_* when the
            // texture instruction directly consumes LD_VAR_IMM's destination vreg
            // with no intervening UV transform (CSEL NaN-guard, FMUL, etc.) and no
            // other uses of that vreg in the block.
            for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
                const std::string& M = MBB->Instrs[i]->Mnemonic;
                if ((M.find("LD_VAR_IMM.v2") != 0 && M.find("LD_VAR_IMM.v4") != 0) ||
                    MBB->Instrs[i]->Operands.empty() ||
                    MBB->Instrs[i]->Operands[0].Kind != MachineOperand::MO_Register) {
                    continue;
                }
                uint32_t VarReg = MBB->Instrs[i]->Operands[0].RegNum;
                int TexIdx = -1;
                int UseCount = 0;
                bool Blocked = false;
                for (size_t j = i + 1; j < MBB->Instrs.size(); ++j) {
                    const auto& Candidate = MBB->Instrs[j];
                    const std::string& CM = Candidate->Mnemonic;
                    bool UsesVarReg = false;
                    for (size_t opIdx = 1; opIdx < Candidate->Operands.size(); ++opIdx) {
                        const auto& Op = Candidate->Operands[opIdx];
                        if (Op.Kind == MachineOperand::MO_Register && Op.RegNum == VarReg) {
                            UsesVarReg = true;
                            break;
                        }
                    }
                    if (UsesVarReg) {
                        UseCount++;
                        if (TexIdx < 0 && !Blocked &&
                            (CM.find("TEX_SINGLE") == 0 || CM.find("TEX_GATHER4") == 0)) {
                            TexIdx = static_cast<int>(j);
                        }
                    } else if (TexIdx < 0 &&
                               (CM.find("CSEL") == 0 || CM.find("FCMP") == 0 ||
                                CM.find("DISCARD") == 0 || CM.find("BRANCH") == 0 ||
                                CM.find("LD_VAR_SPECIAL") == 0)) {
                        Blocked = true;
                    }
                }
                if (TexIdx > static_cast<int>(i) && UseCount == 1 && !Blocked) {
                    bool IsGather = (MBB->Instrs[TexIdx]->Mnemonic.find("TEX_GATHER4") == 0);
                    MBB->Instrs[TexIdx]->Mnemonic = IsGather
                        ? "VAR_TEX_GATHER.skip.sample_store.s.32.2d.gather4_g"
                        : "VAR_TEX_SINGLE.skip.sample_store.s.32.2d.computed";
                    MBB->Instrs[TexIdx]->Opcode = IsGather ? 0x68B : 0x689;
                    MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i));
                    Changed = true;
                    break;
                }
            }
        }
    }
    return Changed;
}


} // namespace Valhall
} // namespace mali
