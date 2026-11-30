#include "mali/MaliPassFramework.h"
#include "mali/MaliMetadata.h"
#include "mali/StaticPassManager.h"
#include "valhall/ValhallTargetMachine.h"
#include "valhall/ValhallMachinePasses.h"
#include "mali/MaliIntrinsics.h"
#include "subpass_valhall_mir/ValhallMirParitySubpasses.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace mali {
namespace Valhall {

bool ValhallTexLoweringLegacy::runOnFunction(Function& F) {
    bool Changed = false;
    for (auto& BB : F.Blocks) {
        for (auto& I : BB->InstList) {
            if (I->IntrinsicName.find("llvm.mali.tex") == 0 ||
                I->IntrinsicName.find("llvm.mali.image") == 0) {
                I->setMetadataTag("valhall.tex.desc", "table0.sampler0");
                I->setMetadataTag("valhall.tex.coord_pack",
                                  (I->IntrinsicName.find("fetch") != std::string::npos) ? "v2i32" : "v2f32");
                Changed = true;
            }
        }
    }
    return Changed;
}
Pass* createValhallTexLoweringLegacy() { return new ValhallTexLoweringLegacy(); }

// ----------------------------------------------------------------------------
// 2. 0x01f39f50 (r55p0: 0x00499ef0): ValhallPreISelLegacy
//   - Canonicalizes commutative operands (placing constants/FAU on RHS)
//   - Detects shifted-logic patterns:
//       and(shl(x, c), y)  -> "valhall.shifted_logic=LSHIFT_AND"
//       and(lshr(x, c), y) -> "valhall.shifted_logic=RSHIFT_AND"
//       or(lshr(x, c), y)  -> "valhall.shifted_logic=RSHIFT_OR"
//       xor(lshr(x, c), y) -> "valhall.shifted_logic=RSHIFT_XOR"
// ----------------------------------------------------------------------------
bool ValhallPreISelLegacy::runOnFunction(Function& F) {
    bool Changed = false;
    for (auto& BB : F.Blocks) {
        for (auto& I : BB->InstList) {
            if ((I->OpcodeName == "fadd" || I->OpcodeName == "fmul" ||
                 I->OpcodeName == "add"  || I->OpcodeName == "mul"  ||
                 I->OpcodeName == "and"  || I->OpcodeName == "or"   ||
                 I->OpcodeName == "xor") && I->getNumOperands() == 2) {
                if (I->getOperand(0)->IsConstant && !I->getOperand(1)->IsConstant) {
                    Value* A = I->getOperand(0);
                    Value* B = I->getOperand(1);
                    I->setOperand(0, B);
                    I->setOperand(1, A);
                    Changed = true;
                }
            }
            if ((I->OpcodeName == "and" || I->OpcodeName == "or" || I->OpcodeName == "xor") &&
                I->getNumOperands() == 2) {
                if (auto* ShiftI = dynamic_cast<Instruction*>(I->getOperand(0))) {
                    if (ShiftI->OpcodeName == "shl") {
                        std::string Mnem = (I->OpcodeName == "and") ? "LSHIFT_AND.i32"
                                           : (I->OpcodeName == "or") ? "LSHIFT_OR.i32"
                                                                     : "LSHIFT_XOR.i32";
                        I->setMetadataTag("valhall.shifted_logic", Mnem);
                        if (ShiftI->users().size() <= 1) {
                            ShiftI->setMetadataTag("valhall.fused_into_shifted_logic", "1");
                        }
                        Changed = true;
                    } else if (ShiftI->OpcodeName == "lshr" || ShiftI->OpcodeName == "ashr") {
                        std::string Mnem = (I->OpcodeName == "and") ? "RSHIFT_AND.i32"
                                           : (I->OpcodeName == "or") ? "RSHIFT_OR.i32"
                                                                     : "RSHIFT_XOR.i32";
                        I->setMetadataTag("valhall.shifted_logic", Mnem);
                        if (ShiftI->users().size() <= 1) {
                            ShiftI->setMetadataTag("valhall.fused_into_shifted_logic", "1");
                        }
                        Changed = true;
                    }
                }
            }
        }
    }
    return Changed;
}
Pass* createValhallPreISelLegacy() { return new ValhallPreISelLegacy(); }

// Helper to map an LLVM IR Value* to a MachineOperand (VReg, Immediate, or FAU)


} // namespace Valhall
} // namespace mali
