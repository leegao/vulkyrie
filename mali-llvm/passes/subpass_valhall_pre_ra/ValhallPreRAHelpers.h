#pragma once

#include <cmath>
#include <string>

#include "valhall/ValhallMIR.h"

namespace mali {
namespace Valhall {

/// Returns true if `MO` is a small constant representable as an inline Valhall
/// FAU/immediate source operand without requiring a separate `MOV_IMM`.
inline bool isPropagatableInlineImm(const MachineOperand& MO) {
    if (MO.Kind == MachineOperand::MO_FPImmediate) {
        double v = MO.FPImmVal;
        return v == 0.0 || v == 1.0 || v == -1.0 || v == 2.0 || v == -2.0 || v == 0.5 || v == -0.5;
    }
    if (MO.Kind == MachineOperand::MO_Immediate) {
        return MO.ImmVal == 0 || MO.ImmVal == 1 || MO.ImmVal == -1;
    }
    return false;
}

/// Returns true if the Valhall instruction mnemonic accepts inline immediate
/// source operands directly.
inline bool acceptsInlineImmOperand(const std::string& Mnem) {
    return Mnem.find("FMA") == 0 || Mnem.find("FADD") == 0 || Mnem.find("FMUL") == 0 ||
           Mnem.find("FMIN") == 0 || Mnem.find("FMAX") == 0 || Mnem.find("FCMP") == 0 ||
           Mnem.find("CSEL") == 0 || Mnem.find("IADD") == 0 || Mnem.find("IMUL") == 0 ||
           Mnem.find("ICMP") == 0 || Mnem.find("LSHIFT") == 0 || Mnem.find("RSHIFT") == 0;
}

} // namespace Valhall
} // namespace mali
