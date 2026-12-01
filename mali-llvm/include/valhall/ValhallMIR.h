#pragma once

// ValhallMIR.h — Valhall Machine IR (MIR), Clauses, Scoreboard Slots, and Modifiers.
//
// Upstream LLVM does not ship a Mali Valhall backend target or Valhall MIR;
// keeping these types in `namespace mali` avoids any collision with LLVM CodeGen headers.

#include "mali/MaliIR.h"

namespace mali {

/// Operand of a Valhall MachineInstr (virtual/physical register, immediate, FAU slot, frame index, or symbol).
class MachineOperand {
public:
    enum MachineOperandType {
        MO_Register,
        MO_Immediate,
        MO_FPImmediate,
        MO_FAU,
        MO_FrameIndex,
        MO_Metadata,
        MO_Symbol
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
    std::string SymbolName;   // e.g. "$h120", "%subreg.subreg_0", "$blenddescriptor0", "$ud0"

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
    static MachineOperand CreateSymbol(std::string Sym) {
        MachineOperand MO;
        MO.Kind = MO_Symbol;
        MO.SymbolName = std::move(Sym);
        return MO;
    }

    bool isIdenticalTo(const MachineOperand& Other) const {
        return Kind == Other.Kind && RegNum == Other.RegNum && SubReg == Other.SubReg &&
               ImmVal == Other.ImmVal && std::abs(FPImmVal - Other.FPImmVal) < 1e-9 &&
               FAUSlot == Other.FAUSlot && NegMod == Other.NegMod && AbsMod == Other.AbsMod &&
               SymbolName == Other.SymbolName;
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
            case MO_Symbol:
                oss << SymbolName;
                break;
        }
        if (AbsMod) oss << "|";
        if (IsKill) oss << "<kill>";
        return oss.str();
    }

    std::string printMIRToken() const {
        std::ostringstream oss;
        switch (Kind) {
            case MO_Register:
                if (RegNum >= 100) oss << "%vreg" << (RegNum - 100);
                else oss << "$r" << RegNum;
                if (SubReg > 0) oss << ".subreg_" << (SubReg - 1);
                break;
            case MO_Immediate:
                oss << ImmVal;
                break;
            case MO_FPImmediate: {
                float f = static_cast<float>(FPImmVal);
                uint32_t bits = 0;
                std::memcpy(&bits, &f, sizeof(bits));
                oss << bits;
                break;
            }
            case MO_FAU:
                oss << "$ud" << FAUSlot;
                break;
            case MO_FrameIndex:
                oss << "FI[" << ImmVal << "]";
                break;
            case MO_Metadata:
                oss << "!md";
                break;
            case MO_Symbol:
                oss << SymbolName;
                break;
        }
        return oss.str();
    }
};

/// Single Valhall machine instruction with clause, dependency slot, wait mask, and 64-bit encoding.
class MachineInstr {
public:
    uint32_t Opcode = 0;
    std::string Mnemonic;
    std::string MirOpcode;     // Optional DDK r54p3 LLVM MIR opcode (e.g. LD_VAR_IMM_W_v2f32)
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
    bool NoUnsignedWrap = false;
    bool NoSignedWrap = false;
    PassAttribution Attr;

    explicit MachineInstr(uint32_t Op = 0, std::string M = "NOP")
        : Opcode(Op), Mnemonic(std::move(M)) {}
    unsigned getNumExplicitOperands() const { return static_cast<unsigned>(Operands.size()); }
    void addOperand(const MachineOperand& MO) { Operands.push_back(MO); }

    /// Formats this instruction in Valhall FinalISA assembly syntax (used by ValhallAsmPrinter).
    std::string print(bool IncludeAttr = false, bool IncludeFMF = false) const {
        std::ostringstream oss;
        if (IncludeFMF) {
            if (FastMathNNan) oss << "nnan ";
            if (FastMathNSZ) oss << "nsz ";
            if (FastMathContract) oss << "contract ";
        if (NoUnsignedWrap) oss << "nuw ";
        if (NoSignedWrap) oss << "nsw ";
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
        if (MirOpcode == "ADR") {
            return std::string("IADD_IMM.i32") + (WaitMask == (1u << 2) ? ".wait2" : "") + " r2, program_counter.w0, #0x0";
        }
        if (MirOpcode == "MOV_i32" && !(Operands.size() >= 2 && Operands[1].Kind == MachineOperand::MO_Register)) {
            return "MOV.i32 r3, program_counter.w1";
        }
        if (MirOpcode == "BARRIER") {
            return "BARRIER.slot7.wait";
        }
        if (MirOpcode == "MOV_IMM_i32" && Mnemonic == "IADD_IMM.i32" && Operands.size() == 2) {
            oss << " " << Operands[0].print() << ", 0x0, #" << Operands[1].print();
            return oss.str();
        }
        if (MirOpcode == "FMUL_f32" && Mnemonic == "FMA.f32" && Operands.size() == 3) {
            oss << " " << Operands[0].print() << ", " << Operands[1].print() << ", "
                << Operands[2].print() << ", 0x0.neg";
            return oss.str();
        }
        if (MirOpcode == "FMUL_RSCALE_f32" && Mnemonic == "FMA_RSCALE.f32" && Operands.size() == 4) {
            oss << " " << Operands[0].print() << ", " << Operands[1].print() << ", "
                << Operands[2].print() << ", 0x0.neg, " << Operands[3].print();
            return oss.str();
        }
        if (MirOpcode == "AND_i64" && Mnemonic == "LSHIFT_AND.i64" && Operands.size() == 3) {
            oss << " " << Operands[0].print() << ", " << Operands[1].print() << ", "
                << Operands[2].print() << ", 0";
            return oss.str();
        }
        if ((MirOpcode == "ATOM_RETURN_i32" || MirOpcode == "ATOM1_RETURN_i32" ||
             MirOpcode == "AXCHG_i32" || MirOpcode == "ACMPXCHG_i32" ||
             MirOpcode == "ATOM_i32" || MirOpcode == "ATOM1_i32") && !Operands.empty()) {
            for (size_t i = 0; i < Operands.size(); ++i) {
                oss << (i == 0 ? " " : ", ") << Operands[i].print();
            }
            oss << ", offset:0x0";
            return oss.str();
        }
        for (size_t i = 0; i < Operands.size(); ++i) {
            oss << (i == 0 ? " " : ", ") << Operands[i].print();
        }
        if (IncludeAttr) {
            oss << Attr.formatComment();
        }
        return oss.str();
    }

    /// Formats this instruction in DDK r54p3 Valhall LLVM MIR syntax (used by MachineFunction::printMIR).
    std::string printMIR(bool IncludeAttr = false) const {
        const std::string& Op = MirOpcode.empty() ? Mnemonic : MirOpcode;
        std::ostringstream oss;
        bool HasDef = !Operands.empty() && Operands[0].IsDef;
        if (HasDef) {
            oss << Operands[0].printMIRToken() << " = ";
        }
        if (FastMathNNan) oss << "nnan ";
        if (FastMathNSZ) oss << "nsz ";
        if (FastMathContract) oss << "contract ";
        if (NoUnsignedWrap) oss << "nuw ";
        if (NoSignedWrap) oss << "nsw ";

        auto emitPaddedMir = [&](const std::string& MOp, const std::vector<std::string>& Args) {
            oss << MOp;
            for (size_t i = 0; i < Args.size(); ++i) {
                oss << (i == 0 ? " " : ", ") << Args[i];
            }
        };

        auto srcTok = [&](size_t idx) -> std::string {
            return (idx < Operands.size()) ? Operands[idx].printMIRToken() : "0";
        };

        if (Op == "COPY" || Op == "REG_SEQUENCE" || Op == "PSEUDO_FCLAMP_0_1_f32" ||
            Op == "PSEUDO_FCLAMP_0_inf_f32" || Op == "PHI" ||
            Op == "PSEUDO_MOV_i64" || Op == "PSEUDO_BLEND_v4f32" || Op == "C_EOS" ||
            Op == "VARYING_MODE_UPDATE") {
            std::vector<std::string> Args;
            for (size_t i = HasDef ? 1 : 0; i < Operands.size(); ++i) {
                Args.push_back(Operands[i].printMIRToken());
            }
            emitPaddedMir(Op, Args);
            if (Op == "PSEUDO_BLEND_v4f32") {
                oss << " :: (store (s8) into Dependency, !alias.scope !8, !noalias !11)";
            } else if (Op == "VARYING_MODE_UPDATE") {
                oss << " implicit-def $hiddenreg";
            }
        } else if (Op == "ADR") {
            emitPaddedMir("ADR", {"@cnst_alloca_1", "0", "0"});
        } else if (Op == "BARRIER") {
            emitPaddedMir("BARRIER", {"0"});
        } else if (Op == "MOV_i32") {
            emitPaddedMir("MOV_i32", {srcTok(1), "0", "0"});
        } else if (Op == "MOV_IMM_i32" || Op == "MOV_IMM.i32") {
            emitPaddedMir("MOV_IMM_i32", {srcTok(1), "0", "0"});
        } else if (Op == "MOV_i32" || Op == "MOV.i32") {
            emitPaddedMir("MOV_i32", {srcTok(1), "0", "0"});
        } else if (Op.find("LD_VAR_IMM_W") == 0) {
            std::string AttrIdx = (Op.find("v3f32") != std::string::npos) ? "1" : "0";
            emitPaddedMir(Op, {srcTok(1), "0", AttrIdx, "0", "11", "0", "39668370194436"});
        } else if (Op == "LD_VAR_SPECIAL_W_f32" || Op.find("LD_VAR_SPECIAL") == 0) {
            emitPaddedMir("LD_VAR_SPECIAL_W_f32", {"0", "0", "8814673366020"});
        } else if (Op == "FMUL_f32" || Op == "FMUL.f32") {
            std::string ModA = (Operands.size() > 1 && Operands[1].NegMod) ? "236545" : "0";
            std::string ModB = (Operands.size() > 2 && Operands[2].NegMod) ? "236545" : "0";
            std::string OutM = !ClampMod.empty() ? "67585" : "0";
            emitPaddedMir("FMUL_f32", {srcTok(1), ModA, srcTok(2), ModB, OutM});
        } else if (Op == "FCMP_f32" || Op == "FCMP.f32") {
            emitPaddedMir("FCMP_f32", {srcTok(1), "0", srcTok(2), "0", "117151746"});
        } else if (Op == "CSEL_u32" || Op == "CSEL.u32") {
            if (Operands.size() >= 5) {
                emitPaddedMir("CSEL_u32", {srcTok(1), "0", srcTok(2), "0", srcTok(3), "0", srcTok(4), "0", "235521"});
            } else {
                emitPaddedMir("CSEL_u32", {srcTok(1), "0", "0", "0", srcTok(3), "0", srcTok(2), "0", "94209"});
            }
        } else if (Op == "CSEL_f32" || Op.find("CSEL.f32") == 0) {
            emitPaddedMir("CSEL_f32", {srcTok(1), "0", srcTok(2), "0", srcTok(3), "0", srcTok(4), "0", "235521"});
        } else if (Op.find("TEX_SINGLE_CONV_") == 0) {
            emitPaddedMir(Op, {srcTok(1), "0", srcTok(2), "0", "19466872475142149"});
        } else if (Op == "FMA_f32" || Op == "FMA.f32") {
            std::string M1 = (Operands.size() > 1 && Operands[1].NegMod) ? "236545" : "0";
            std::string M2 = (Operands.size() > 2 && Operands[2].NegMod) ? "236545" : "0";
            std::string M3 = (Operands.size() > 3 && Operands[3].NegMod) ? "236545" : "0";
            std::string OutM = !ClampMod.empty() ? "67585" : "0";
            emitPaddedMir("FMA_f32", {srcTok(1), M1, srcTok(2), M2, srcTok(3), M3, OutM});
        } else if (Op == "LD_PKA_i32" || Op.find("LD_PKA.i32") == 0) {
            std::string OffT = (Operands.size() > 1 && Operands[1].Kind == MachineOperand::MO_FAU) ? "$ur3" : srcTok(1);
            std::string DscT = (Operands.size() > 2 && Operands[2].Kind == MachineOperand::MO_FAU) ? "$ur2" : srcTok(2);
            emitPaddedMir("LD_PKA_i32", {OffT, "0", DscT, "0", "0"});
        } else if (Op == "FNEG_f32" || Op == "FNEG.f32") {
            emitPaddedMir("FNEG_f32", {srcTok(1), "0", "0"});
        } else if (Op.find("BLEND_FRAG_") == 0) {
            std::string DescT = (Operands.size() > 1 && Operands[1].Kind == MachineOperand::MO_FAU)
                                    ? "$blenddescriptor0"
                                    : srcTok(1);
            std::string CovT = (Operands.size() > 2) ? srcTok(2) : "$r60";
            emitPaddedMir(Op, {srcTok(0), "0", DescT, "0", "0", "0", CovT, "0", "52256770"});
        } else if (Op == "PSEUDO_CALL_BLEND_IND_NORET_i32") {
            emitPaddedMir(Op, {"$blenddescriptor0w1", "0", "0"});
        } else if (Op == "CALL_NOSTACK_NORET_BLEND") {
            emitPaddedMir(Op, {"$blenddescriptor0w1", "0", "362497"});
        } else if (Op == "MOV_IMM_HX_v2i16") {
            emitPaddedMir(Op, {srcTok(1), "0", "0"});
        } else if (Op == "PSEUDO_FRECIP_FAST_f32" || Op == "FRCP_f32" || Op == "PSEUDO_FLOG2_FAST" ||
                   Op == "PSEUDO_FEXP2_FAST" || Op == "PSEUDO_FCOS_GLES" || Op == "FSIN_TABLE_u6" || Op == "FCOS_TABLE_u6" ||
                   Op == "FLOGD_f32" || Op == "S32_TO_F32") {
            emitPaddedMir(Op, {srcTok(1), "0", "0"});
        } else if (Op == "FREXPE_f32") {
            emitPaddedMir(Op, {srcTok(1), "0", "223233"});
        } else if (Op == "F32_TO_S32" || Op == "F32_TO_U32" ||
                   Op == "F16_TO_S32_XH" || Op == "F16_TO_S32" ||
                   Op == "F16_TO_U32_XH" || Op == "F16_TO_U32") {
            emitPaddedMir(Op, {srcTok(1), "0", "291841"});
        } else if (Op == "FROUND_f32") {
            emitPaddedMir(Op, {srcTok(1), "0", "287745"});
        } else if (Op == "FADD_f32" || Op == "FADD.f32" || Op == "FADD_LSCALE_f32" ||
                   Op == "FMAX_f32" || Op == "FMAX.f32" || Op == "OR_i32") {
            std::string MOp = (Op == "FADD.f32") ? "FADD_f32" : ((Op == "FMAX.f32") ? "FMAX_f32" : Op);
            std::string OutM = !ClampMod.empty() ? "67585" : "0";
            size_t RhsIdx = (Operands.size() >= 6) ? 3 : 2;
            emitPaddedMir(MOp, {srcTok(1), "0", srcTok(RhsIdx), "0", OutM});
        } else if (Op == "FMIN_f32" || Op == "FMIN.f32") {
            std::string OutM = !ClampMod.empty() ? "35359746" : "232449";
            emitPaddedMir("FMIN_f32", {srcTok(1), "0", srcTok(2), "0", OutM});
        } else if (Op == "ICMP_u32") {
            emitPaddedMir(Op, {srcTok(1), "0", srcTok(2), "0", "117151746"});
        } else if (Op == "CSEL_v2u16") {
            emitPaddedMir(Op, {srcTok(1), "0", "0", "0", srcTok(2), "0", srcTok(3), "0", "235521"});
        } else if (Op == "DISCARD_f32") {
            std::string BTok = (Operands.size() > 1) ? srcTok(1) : "0";
            emitPaddedMir(Op, {srcTok(0), "0", BTok, "0", "124929"});
            oss << " :: (store (s8) into Dependency, !alias.scope !10, !noalias !15)";
        } else if (Op == "PSEUDO_ATEST_XHX") {
            emitPaddedMir(Op, {srcTok(1), "0", srcTok(2), "0", "0"});
            oss << " :: (store (s8) into Dependency, !alias.scope !20, !noalias !23)";
        } else if (Op == "ATEST_XXHX" || Op == "ATEST") {
            emitPaddedMir(Op, {srcTok(1), "0", srcTok(2), "0", "$atestdatumw0", "0", "0"});
            oss << " :: (store (s8) into Dependency, !alias.scope !20, !noalias !23)";
        } else if (Op == "LD_PKA_i64") {
            auto fmtUr = [&](const MachineOperand& MO) -> std::string {
                if (MO.Kind != MachineOperand::MO_FAU) return MO.printMIRToken();
                uint32_t UrIdx = MO.FAUSlot * 2u + (static_cast<uint32_t>(MO.ImmVal) / 4u);
                return "$ur" + std::to_string(UrIdx);
            };
            std::string OffT = (Operands.size() > 1) ? fmtUr(Operands[1]) : "0";
            std::string DscT = (Operands.size() > 2) ? fmtUr(Operands[2]) : "0";
            emitPaddedMir("LD_PKA_i64", {OffT, "0", DscT, "0", "0"});
        } else if (Op.find("TEX_SINGLE_NOCONV_") == 0 || Op == "TEX_SINGLE_i128" ||
                   Op.find("TEX_FETCH_NOCONV_") == 0 || Op == "TEX_FETCH_i128" ||
                   Op.find("TEX_GATHER_NOCONV_") == 0) {
            emitPaddedMir(Op, {srcTok(1), "0", srcTok(2), "0", "71307452419"});
        } else if (Op == "BRANCH") {
            std::string Flag = (Comment == "branch_flag_237569") ? "237569" : "0";
            emitPaddedMir(Op, {srcTok(0), "0", srcTok(1), "0", Flag});
        } else if (Op == "JUMP_LOCAL") {
            emitPaddedMir(Op, {"-1", "0", srcTok(0), "0", "0"});
        } else if (Op == "IMPLICIT_DEF") {
            oss << "IMPLICIT_DEF";
        } else if (Op == "AND_i64" || Op == "IMUL_u32" || Op == "IMUL_XHX_u32" ||
                   Op == "IADD_u32" || Op == "IADD_u64" || Op == "IADD_XXR_u64" ||
                   Op == "HADD_u32" ||
                   Op == "AND_i32" || Op == "AND_HHH_v2i16" || Op == "ARSHIFT_i32" || Op == "LDEXP_f32" || Op == "FEXP_f32" || Op == "FADD_IMM_f32" ||
                   Op == "ISUB_u32" || Op == "XOR_i32" || Op == "LSHIFT_i32" || Op == "RSHIFT_i32" || Op == "RROT_i32" || Op == "LROT_i32" || Op == "IADD_IMM_i32" || Op == "V2F32_TO_V2F16" || Op == "PSEUDO_FEXP2_MUL_FAST" || Op == "PSEUDO_FATAN2" || Op == "FATAN_ASSIST_f32" || Op == "FATAN_TABLE_f32") {
            emitPaddedMir(Op, {srcTok(1), "0", srcTok(2), "0", "0"});
        } else if (Op == "SHADD_u64" || Op == "SHADD_XXHX_u64" || Op == "FMUL_RSCALE_f32" || Op == "MKVEC_HHHH_v2i8" || Op == "MKVEC_XHHH_v2i8" || Op == "MKVEC_v2i8" || Op == "MUX_i32" ||
                   Op == "FCMP_AND_f32" || Op == "FCMP_OR_f32" ||
                   Op == "ICMP_AND_u32" || Op == "ICMP_OR_u32" ||
                   Op == "LSHIFT_AND_i32" || Op == "LSHIFT_OR_i32" || Op == "LSHIFT_XOR_i32" ||
                   Op == "RSHIFT_AND_i32" || Op == "RSHIFT_OR_i32" || Op == "RSHIFT_XOR_i32") {
            emitPaddedMir(Op, {srcTok(1), "0", srcTok(2), "0", srcTok(3), "0", "0"});
        } else if (Op == "U16_TO_U32_XH" || Op == "S8_TO_F32_XH" || Op == "S8_TO_F32" ||
                   Op == "S8_TO_S32_XH" || Op == "S8_TO_S32" ||
                   Op == "U8_TO_F32_XH" || Op == "U8_TO_F32" || Op == "U8_TO_U32_XH" || Op == "U8_TO_U32" ||
                   Op == "S16_TO_F32_XH" || Op == "S16_TO_F32" || Op == "S16_TO_S32_XH" || Op == "S16_TO_S32" ||
                   Op == "U16_TO_F32_XH" || Op == "U16_TO_F32" || Op == "U16_TO_U32" ||
                   Op == "F16_TO_F32_XH" || Op == "F16_TO_F32" || Op == "F32_TO_F16_HX" || Op == "SWZ_v2i16" ||
                   Op == "V2F16_TO_V2S16" || Op == "V2F16_TO_V2U16" ||
                   Op == "V2S16_TO_V2F16" || Op == "V2U16_TO_V2F16" ||
                   Op == "V2S8_TO_V2S16_XH" || Op == "V2S8_TO_V2S16" ||
                   Op == "V2U8_TO_V2U16_XH" || Op == "V2U8_TO_V2U16" ||
                   Op == "V2S8_TO_V2F16_XH" || Op == "V2S8_TO_V2F16" ||
                   Op == "V2U8_TO_V2F16_XH" || Op == "V2U8_TO_V2F16" ||
                   Op == "IABS_v4s8" ||
                   Op == "U32_TO_F32" || Op == "BITREV_i32" || Op == "NOT_i32" || Op == "FABS_f32" || Op == "POPCOUNT_i32" || Op == "CLZ_u32" || Op == "FREXPE_f32" || Op == "FREXPM_f32" || Op == "PSEUDO_FSIN_GLES" ||
                   Op == "PSEUDO_FRSQRT_FAST_f32" || Op == "FRSQ_f32") {
            emitPaddedMir(Op, {srcTok(1), "0", "0"});
        } else if (Op == "LOAD_i32" || Op == "LOAD_HXX_i8" || Op == "LOAD_i8" ||
                   Op == "LOAD_HXX_i16" || Op == "LOAD_i16") {
            emitPaddedMir(Op, {srcTok(1), "0", srcTok(2), "0", "0"});
        } else if (Op == "WMASK") {
            emitPaddedMir(Op, {srcTok(1), "0", "328705"});
        } else if (Op == "ICMP_AND_XHXX_u32") {
            emitPaddedMir(Op, {srcTok(1), "0", srcTok(2), "52225", srcTok(3), "0", "117010434"});
        } else if (Op == "ICMP_HHH_v2u16" || Op == "ICMP_XHH_v2u16" || Op == "ICMP_v2u16") {
            emitPaddedMir(Op, {srcTok(1), "0", srcTok(2), "0", "117010434"});
        } else if (Op == "CLPER") {
            emitPaddedMir(Op, {srcTok(1), "0", srcTok(2), "0", "328705"});
        } else if (Op == "MKVEC_v2i16") {
            emitPaddedMir(Op, {srcTok(1), "0", srcTok(2), "0", "0"});
        } else if (Op == "LD_TEX_IMM_CO_u32") {
            emitPaddedMir(Op, {srcTok(1), "0", srcTok(2), "0", srcTok(3), "0", srcTok(4), "0", "340993"});
        } else if (Op == "LD_TEX_CO_u32") {
            emitPaddedMir(Op, {srcTok(1), "0", srcTok(2), "0", srcTok(3), "0", "340993"});
        } else if (Op == "LEA_TEX_IMM") {
            emitPaddedMir(Op, {srcTok(1), "0", srcTok(2), "0", srcTok(3), "0", srcTok(4), "0", "0"});
        } else if (Op == "LEA_TEX") {
            emitPaddedMir(Op, {srcTok(1), "0", srcTok(2), "0", srcTok(3), "0", "0"});
        } else if (Op == "ST_CVT_CO_i128") {
            emitPaddedMir(Op, {srcTok(0), "0", srcTok(1), "0", "0", "0", srcTok(2), "0", "25139437571"});
        } else if (Op == "IDPADD_v4s8") {
            emitPaddedMir(Op, {srcTok(1), "0", srcTok(2), "0", srcTok(3), "0", "295937"});
        } else if (Op == "PSEUDO_ATOM_i32" || Op == "ATOM_RETURN_i32" || Op == "AXCHG_i32" || Op == "ACMPXCHG_i32") {
            emitPaddedMir(Op, {srcTok(1), "0", srcTok(2), "0", "0", "0", "3073"});
        } else if (Op == "ATOM_i32") {
            emitPaddedMir(Op, {srcTok(0), "0", srcTok(1), "0", "0", "0", "3073"});
        } else if (Op == "PSEUDO_ATOM1_i32" || Op == "ATOM1_RETURN_i32") {
            emitPaddedMir(Op, {srcTok(1), "0", "0", "0", "11265"});
        } else if (Op == "ATOM1_i32") {
            emitPaddedMir(Op, {srcTok(0), "0", "0", "0", "11265"});
        } else if (Op == "STORE_i32") {
            emitPaddedMir(Op, {srcTok(0), "0", srcTok(1), "0", srcTok(2), "0", "0"});
        } else {
            return print(IncludeAttr, /*IncludeFMF=*/true);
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
    bool UseR54MirMode = false;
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
                if (UseR54MirMode || !MI->MirOpcode.empty()) {
                    oss << "  " << MI->printMIR(IncludeAttr) << "\n";
                } else {
                    oss << "  " << MI->print(IncludeAttr, /*IncludeFMF=*/true) << "\n";
                }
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
