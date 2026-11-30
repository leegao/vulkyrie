#include "mali/MaliPassFramework.h"
#include "mali/MaliMetadata.h"
#include "mali/StaticPassManager.h"
#include "mali/MaliLegacyPasses.h"
#include "mali/MaliIntrinsics.h"
#include "valhall/ValhallTargetMachine.h"

#include <algorithm>
#include <cmath>

namespace mali {
namespace Mali {

bool MaliRemoveKillFlag::runOnMachineFunction(MachineFunction& MF) {
    bool Changed = false;
    for (auto& MBB : MF.Blocks) {
        for (auto& MI : MBB->Instrs) {
            for (auto& MO : MI->Operands) {
                if (MO.IsKill) {
                    MO.IsKill = false;
                    Changed = true;
                }
            }
        }
    }
    return Changed;
}
Pass* createMaliRemoveKillFlagPass() { return new MaliRemoveKillFlag(); }

// ----------------------------------------------------------------------------
// 14. 0x02424f80: MaliPreRegAlloc (0x02425020)
// ----------------------------------------------------------------------------
bool MaliPreRegAlloc::runOnMachineFunction(MachineFunction& MF) {
    bool Changed = false;
    for (auto& MBB : MF.Blocks) {
        for (auto& MI : MBB->Instrs) {
            if (MI->Mnemonic.find("LD_") == 0 || MI->Mnemonic.find("ST_") == 0 ||
                MI->Mnemonic.find("TEX") == 0 || MI->Mnemonic.find("BLEND") == 0 ||
                MI->Mnemonic.find("STORE") == 0) {
                MI->IsMessagePassing = true;
                Changed = true;
            }
        }
    }
    return Changed;
}
Pass* createMaliPreRegAlloc() { return new MaliPreRegAlloc(); }

// ----------------------------------------------------------------------------
// 15. 0x027f4580: MaliFIElimination (0x027f4c30, sz=528)
// ----------------------------------------------------------------------------
bool MaliFIElimination::runOnMachineFunction(MachineFunction& MF) {
    bool Changed = false;
    for (auto& MBB : MF.Blocks) {
        for (auto& MI : MBB->Instrs) {
            for (auto& MO : MI->Operands) {
                if (MO.Kind == MachineOperand::MO_FrameIndex) {
                    MO = MachineOperand::CreateImm(MO.ImmVal * 16);
                    Changed = true;
                }
            }
        }
    }
    return Changed;
}
Pass* createMaliFIElimination() { return new MaliFIElimination(); }

} // namespace Mali

// ----------------------------------------------------------------------------
// 16. 0x027e46d0: llvm::MaliVRegLiveOverLoops (0x027e3c80, sz=2,364)
// ----------------------------------------------------------------------------
char MaliVRegLiveOverLoops::ID = 0;
bool MaliVRegLiveOverLoops::runOnMachineFunction(MachineFunction& MF) {
    (void)MF;
    return false;
}

Pass* createMaliVRegLiveOverLoops() { return new MaliVRegLiveOverLoops(); }

} // namespace mali
