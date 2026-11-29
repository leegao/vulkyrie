#pragma once

// ValhallMIR.h — Valhall Machine IR (MIR), Clauses, Scoreboard Slots, and Modifiers.
//
// Upstream LLVM does not ship a Mali Valhall backend target or Valhall MIR;
// keeping these types in `namespace mali` avoids any collision with LLVM CodeGen headers.

#include "mali/MaliIR.h"

namespace mali {

/// Operand of a Valhall MachineInstr (virtual/physical register, immediate, FAU slot, or frame index).
class MachineOperand {
public:
    enum MachineOperandType {
        MO_Register,
        MO_Immediate,
        MO_FPImmediate,
        MO_FAU,
        MO_FrameIndex,
        MO_Metadata
    };

    MachineOperandType Kind = MO_Register;
    uint32_t RegNum = 0;      // >= 100 = Virtual Reg (%vreg), < 64 = Physical Reg (R0..R63)
    uint32_t SubReg = 0;      // 0 = whole, 1..4 = lane .x/.y/.z/.w or .h0/.h1
    int64_t ImmVal = 0;
    double FPImmVal = 0.0;
    uint32_t FAUSlot = 0;
    bool IsDef = false;
    bool IsKill = false;
    bool IsImplicit = false;
    bool NegMod = false;      // Valhall .neg input modifier
    bool AbsMod = false;      // Valhall .abs input modifier
    bool WidenMod = false;    // Valhall .h0/.h1 widen modifier
    std::string SwizzleStr;   // e.g. ".xyzw", ".xxxx"

    static MachineOperand CreateReg(uint32_t R, bool Def = false, bool Imp = false, uint32_t Sub = 0) {
        MachineOperand MO;
        MO.Kind = MO_Register;
        MO.RegNum = R;
        MO.IsDef = Def;
        MO.IsImplicit = Imp;
        MO.SubReg = Sub;
        return MO;
    }
    static MachineOperand CreateImm(int64_t V) {
        MachineOperand MO;
        MO.Kind = MO_Immediate;
        MO.ImmVal = V;
        return MO;
    }
    static MachineOperand CreateFPImm(double V) {
        MachineOperand MO;
        MO.Kind = MO_FPImmediate;
        MO.FPImmVal = V;
        return MO;
    }
    static MachineOperand CreateFAU(uint32_t Slot, int64_t Offset = 0) {
        MachineOperand MO;
        MO.Kind = MO_FAU;
        MO.FAUSlot = Slot;
        MO.ImmVal = Offset;
        return MO;
    }
    static MachineOperand CreateFI(int64_t FrameIdx) {
        MachineOperand MO;
        MO.Kind = MO_FrameIndex;
        MO.ImmVal = FrameIdx;
        return MO;
    }

    bool isIdenticalTo(const MachineOperand& Other) const {
        return Kind == Other.Kind && RegNum == Other.RegNum && SubReg == Other.SubReg &&
               ImmVal == Other.ImmVal && std::abs(FPImmVal - Other.FPImmVal) < 1e-9 &&
               FAUSlot == Other.FAUSlot && NegMod == Other.NegMod && AbsMod == Other.AbsMod;
    }

    std::string print() const {
        std::ostringstream oss;
        if (NegMod) oss << "-";
        if (AbsMod) oss << "|";
        switch (Kind) {
            case MO_Register:
                if (RegNum >= 100) oss << "%vreg" << (RegNum - 100);
                else oss << "R" << RegNum;
                if (SubReg > 0) oss << ".c" << (SubReg - 1);
                if (!SwizzleStr.empty()) oss << SwizzleStr;
                if (WidenMod) oss << ".widen";
                break;
            case MO_Immediate:
                oss << "#" << ImmVal;
                break;
            case MO_FPImmediate:
                oss << "#" << std::fixed << std::setprecision(4) << FPImmVal;
                break;
            case MO_FAU:
                oss << "FAU[slot=" << FAUSlot << ",off=" << ImmVal << "]";
                break;
            case MO_FrameIndex:
                oss << "FI[" << ImmVal << "]";
                break;
            case MO_Metadata:
                oss << "!md";
                break;
        }
        if (AbsMod) oss << "|";
        if (IsKill) oss << "<kill>";
        return oss.str();
    }
};

/// Single Valhall machine instruction with clause, dependency slot, wait mask, and 64-bit encoding.
class MachineInstr {
public:
    uint32_t Opcode = 0;
    std::string Mnemonic;
    std::string Comment;
    std::vector<MachineOperand> Operands;
    uint64_t ModifierBits = 0;
    std::string ClampMod;      // "", ".clamp_0_1", ".clamp_m1_1", ".clamp_0_inf"
    std::string UpdateModeMod; // "", ".store", ".retrieve", ".Helper"
    int8_t AssignedDepSlot = -1;
    uint8_t WaitMask = 0;
    uint32_t ClauseID = 0;
    uint64_t EncodedMachineWord = 0;
    bool ForceModifier = false;
    bool IsMessagePassing = false;
    bool FastMathNNan = false;
    bool FastMathNSZ = false;
    bool FastMathContract = false;
    PassAttribution Attr;

    explicit MachineInstr(uint32_t Op = 0, std::string M = "NOP")
        : Opcode(Op), Mnemonic(std::move(M)) {}
    unsigned getNumExplicitOperands() const { return static_cast<unsigned>(Operands.size()); }
    void addOperand(const MachineOperand& MO) { Operands.push_back(MO); }

    std::string print(bool IncludeAttr = false, bool IncludeFMF = false) const {
        std::ostringstream oss;
        if (IncludeFMF) {
            if (FastMathNNan) oss << "nnan ";
            if (FastMathNSZ) oss << "nsz ";
            if (FastMathContract) oss << "contract ";
        }
        oss << Mnemonic << ClampMod << UpdateModeMod;
        if (ForceModifier) oss << ".force";
        if (AssignedDepSlot >= 0) oss << ".slot" << static_cast<int>(AssignedDepSlot);
        if (WaitMask != 0) {
            if (WaitMask == 0xFFu) {
                oss << ".wait";
            } else {
                oss << ".wait";
                for (int b = 0; b < 8; ++b) {
                    if (WaitMask & (1u << b)) oss << b;
                }
            }
        }
        for (size_t i = 0; i < Operands.size(); ++i) {
            oss << (i == 0 ? " " : ", ") << Operands[i].print();
        }
        if (IncludeAttr) {
            oss << Attr.formatComment();
        }
        return oss.str();
    }
};

/// Scheduled Valhall clause grouping one or more machine instructions.
struct ValhallClause {
    uint32_t ClauseID = 0;
    std::string ClauseType; // "ALU", "LOAD_STORE", "TEXTURE", "VARYING", "BLEND", "BRANCH"
    uint8_t WaitMask = 0;
    int8_t DepSlot = -1;
    std::vector<MachineInstr*> Instructions;
};

/// Machine basic block containing Valhall instructions, scheduled clauses, and liveness info.
class MachineBasicBlock {
public:
    int Number = 0;
    std::string Name;
    std::vector<std::unique_ptr<MachineInstr>> Instrs;
    std::vector<ValhallClause> Clauses;
    std::vector<MachineBasicBlock*> Successors;
    std::vector<MachineBasicBlock*> Predecessors;
    std::vector<uint32_t> LiveIns;
    bool IsBlendTrampoline = false;

    explicit MachineBasicBlock(int Num = 0, std::string N = "bb")
        : Number(Num), Name(std::move(N)) {}
};

/// Per-function Valhall MIR container, register/FAU allocation state, and emitted binary words.
class MachineFunction {
    Function* IRFunc = nullptr;

public:
    std::vector<std::unique_ptr<MachineBasicBlock>> Blocks;
    uint32_t NextVReg = 100;
    uint32_t NumVirtualRegs = 0;
    uint32_t NumPhysicalRegsUsed = 0;
    uint8_t RegMode = 32; // 32 (full occupancy) or 64 (half occupancy)
    uint32_t AllocatedFAUSlots = 0;
    uint32_t StackSize = 0;
    bool NeedsStackPointer = false;
    bool ShouldSkip = false;
    bool IsConverged = false;
    bool ReferenceR55p0 = true;
    bool DenormFTZ32 = false;
    bool EmitBisect = false;
    PassDebugOptions* DebugOpts = nullptr;
    bool HasControlBarrier = false;
    bool HasSubgroupOps = false;
    uint32_t SpirvVersion = 0x00010500u;
    uint32_t SpirvByteSize = 0;
    uint32_t SpirvHash = 0;
    uint32_t OutputVertices = 0;
    uint32_t InputPrimMode = 0;
    std::vector<uint64_t> EmittedBinaryWords;
    std::vector<std::string> EmittedAssemblyLines;

    explicit MachineFunction(Function* F = nullptr) : IRFunc(F) {}
    Function* getFunction() const { return IRFunc; }

    uint32_t createVirtualRegister() {
        NumVirtualRegs++;
        return NextVReg++;
    }

    std::string printMIR(bool IncludeAttr = false) const {
        std::ostringstream oss;
        std::string FnName = IRFunc ? IRFunc->getName().str() : "__start";
        oss << "# Machine code for function " << FnName << ":\n";
        for (const auto& MBB : Blocks) {
            oss << "bb." << MBB->Number << " (" << MBB->Name << "):\n";
            for (const auto& MI : MBB->Instrs) {
                oss << "  " << MI->print(IncludeAttr, /*IncludeFMF=*/true) << "\n";
            }
        }
        return oss.str();
    }

    MachineBasicBlock* CreateMachineBasicBlock(const std::string& N = "mbb") {
        auto MBB = std::make_unique<MachineBasicBlock>(static_cast<int>(Blocks.size()), N);
        MachineBasicBlock* Ptr = MBB.get();
        Blocks.push_back(std::move(MBB));
        return Ptr;
    }
};

inline Function::Function(std::string N, Module* M, bool Decl)
    : Value(std::move(N)), Parent(M), Declaration(Decl) {
    if (!Declaration) {
        MF = std::make_unique<MachineFunction>(this);
    }
}

inline Function::~Function() {
    for (auto& BB : Blocks) {
        if (BB) {
            for (auto& I : BB->InstList) {
                if (I) I->Operands.clear();
            }
        }
    }
}

inline MachineFunction& Function::getMachineFunction() {
    if (!MF) MF = std::make_unique<MachineFunction>(this);
    MF->ReferenceR55p0 = ReferenceR55p0;
    MF->DenormFTZ32 = DenormFTZ32;
    MF->SpirvVersion = SpirvVersion;
    return *MF;
}

} // namespace mali
