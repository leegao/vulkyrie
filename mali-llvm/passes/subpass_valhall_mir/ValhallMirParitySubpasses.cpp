#include "ValhallMirParitySubpasses.h"

#include <unordered_map>
#include <unordered_set>

namespace mali {
namespace subpass_valhall_mir {

namespace {

bool isFpInputModConsumer(const std::string& Mnem) {
    return Mnem.find("FMUL") == 0 || Mnem.find("FMA") == 0 ||
           Mnem.find("FADD") == 0 || Mnem.find("FCMP") == 0 ||
           Mnem.find("FMIN") == 0 || Mnem.find("FMAX") == 0;
}

bool usesReg(const MachineInstr& MI, uint32_t Reg) {
    for (size_t k = 0; k < MI.Operands.size(); ++k) {
        if (MI.Operands[k].Kind == MachineOperand::MO_Register &&
            !MI.Operands[k].IsDef &&
            MI.Operands[k].RegNum == Reg) {
            return true;
        }
    }
    return false;
}

bool touchesReg(const MachineInstr& MI, uint32_t Reg) {
    for (size_t k = 0; k < MI.Operands.size(); ++k) {
        if (MI.Operands[k].Kind == MachineOperand::MO_Register &&
            MI.Operands[k].RegNum == Reg) {
            return true;
        }
    }
    return false;
}

} // namespace

bool interleaveIndependentMulSelectPairs(MachineFunction& MF) {
    bool Changed = false;
    for (auto& MBB : MF.Blocks) {
        if (MBB->IsBlendTrampoline || MBB->Instrs.size() < 6) continue;
        for (size_t i = 0; i + 5 < MBB->Instrs.size(); ++i) {
            MachineInstr* M0 = MBB->Instrs[i].get();
            MachineInstr* M1 = MBB->Instrs[i + 1].get();
            MachineInstr* Cmp0 = MBB->Instrs[i + 2].get();
            MachineInstr* Sel0 = MBB->Instrs[i + 3].get();
            MachineInstr* Cmp1 = MBB->Instrs[i + 4].get();
            MachineInstr* Sel1 = MBB->Instrs[i + 5].get();
            if (!M0 || !M1 || !Cmp0 || !Sel0 || !Cmp1 || !Sel1) continue;
            if (M0->Mnemonic != "FMUL.f32" || M1->Mnemonic != "FMUL.f32" ||
                Cmp0->Mnemonic != "FCMP.f32" || Sel0->Mnemonic != "CSEL.u32" ||
                Cmp1->Mnemonic != "FCMP.f32" || Sel1->Mnemonic != "CSEL.u32") {
                continue;
            }
            if (M0->Operands.empty() || M1->Operands.empty() ||
                Cmp0->Operands.empty() || Sel0->Operands.empty()) {
                continue;
            }
            uint32_t R0 = M0->Operands[0].RegNum;
            uint32_t R1 = M1->Operands[0].RegNum;
            uint32_t RCmp0 = Cmp0->Operands[0].RegNum;
            uint32_t RSel0 = Sel0->Operands[0].RegNum;
            if (!usesReg(*Cmp0, R0) || !usesReg(*Sel0, RCmp0) ||
                !usesReg(*Cmp1, R1)) {
                continue;
            }
            // Verify M1 is independent of (R0, RCmp0, RSel0) and (Cmp0, Sel0) do not use R1.
            if (usesReg(*M1, R0) || usesReg(*M1, RCmp0) || usesReg(*M1, RSel0) ||
                usesReg(*Cmp0, R1) || usesReg(*Sel0, R1)) {
                continue;
            }
            auto SavedM1 = std::move(MBB->Instrs[i + 1]);
            MBB->Instrs[i + 1] = std::move(MBB->Instrs[i + 2]);
            MBB->Instrs[i + 2] = std::move(MBB->Instrs[i + 3]);
            MBB->Instrs[i + 3] = std::move(SavedM1);
            Changed = true;
            i += 5;
        }
    }
    return Changed;
}

bool eraseDeadSubregCopies(MachineFunction& MF) {
    bool Changed = false;
    for (auto& MBB : MF.Blocks) {
        if (MBB->IsBlendTrampoline) continue;
        std::unordered_set<uint32_t> UsedRegs;
        for (const auto& MI : MBB->Instrs) {
            if (!MI) continue;
            size_t startK = (!MI->Operands.empty() && MI->Operands[0].IsDef) ? 1 : 0;
            for (size_t k = startK; k < MI->Operands.size(); ++k) {
                if (MI->Operands[k].Kind == MachineOperand::MO_Register) {
                    UsedRegs.insert(MI->Operands[k].RegNum);
                }
            }
        }
        for (auto It = MBB->Instrs.begin(); It != MBB->Instrs.end();) {
            MachineInstr* MI = It->get();
            if (MI && MI->Mnemonic == "MOV.i32" && MI->Operands.size() == 2 &&
                MI->Operands[0].Kind == MachineOperand::MO_Register &&
                MI->Operands[1].Kind == MachineOperand::MO_Register &&
                MI->Operands[1].SubReg != 0xFFFFFFFFu &&
                !UsedRegs.count(MI->Operands[0].RegNum)) {
                It = MBB->Instrs.erase(It);
                Changed = true;
            } else {
                ++It;
            }
        }
    }
    return Changed;
}

bool hoistIndependentFragmentLdPkaPostRA(MachineFunction& MF) {
    if (!MF.getFunction() || MF.getFunction()->StageKind != "fragment") {
        return false;
    }
    bool Changed = false;
    for (auto& MBB : MF.Blocks) {
        if (MBB->IsBlendTrampoline) continue;
        size_t FirstVarImm = MBB->Instrs.size();
        for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
            if (MBB->Instrs[i] && MBB->Instrs[i]->Mnemonic.find("LD_VAR_IMM") == 0) {
                FirstVarImm = i;
                break;
            }
        }
        if (FirstVarImm == MBB->Instrs.size()) continue;
        size_t HoistLimit = MBB->Instrs.size();
        bool HasDiscard = false;
        for (size_t i = FirstVarImm + 1; i < MBB->Instrs.size(); ++i) {
            if (MBB->Instrs[i] && MBB->Instrs[i]->Mnemonic.find("DISCARD") == 0) {
                HasDiscard = true;
                HoistLimit = i;
                break;
            }
        }
        if (HasDiscard) {
            for (size_t i = FirstVarImm + 1; i < HoistLimit; ++i) {
                if (MBB->Instrs[i] && MBB->Instrs[i]->Mnemonic.find("FRCP") == 0) {
                    HoistLimit = i;
                    break;
                }
            }
        }
        size_t InsertPos = FirstVarImm + 1;
        for (int Pass = 0; Pass < 2; ++Pass) {
        for (size_t i = InsertPos; i < HoistLimit; ++i) {
            MachineInstr* MI = MBB->Instrs[i].get();
            if (!MI || MI->Operands.empty() || MI->Operands[0].Kind != MachineOperand::MO_Register) {
                continue;
            }
            bool IsPka = (MI->Mnemonic.find("LD_PKA") == 0);
            bool IsVarImm = (MI->Mnemonic.find("LD_VAR_IMM") == 0);
            if (Pass == 0 && !IsPka) continue;
            if (Pass == 1 && (!IsVarImm || HoistLimit < MBB->Instrs.size())) continue;
            bool Indep = true;
            for (size_t k = 1; k < MI->Operands.size(); ++k) {
                if (MI->Operands[k].Kind == MachineOperand::MO_Register) {
                    if (IsVarImm && MI->Operands[k].RegNum == 61) continue;
                    Indep = false;
                    break;
                }
            }
            if (!Indep || i <= InsertPos) continue;
            uint32_t DstReg = MI->Operands[0].RegNum;
            uint32_t RegWidth = 1;
            if (MI->Mnemonic.find(".v4.") != std::string::npos) RegWidth = 4;
            else if (MI->Mnemonic.find(".v2.") != std::string::npos) RegWidth = 2;
            bool HasHazard = false;
            for (size_t j = InsertPos; j < i && !HasHazard; ++j) {
                if (!MBB->Instrs[j]) continue;
                for (uint32_t r = 0; r < RegWidth; ++r) {
                    if (touchesReg(*MBB->Instrs[j], DstReg + r)) {
                        HasHazard = true;
                        break;
                    }
                }
            }
            if (HasHazard) continue;
            auto Moved = std::move(MBB->Instrs[i]);
            MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i));
            MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(InsertPos), std::move(Moved));
            ++InsertPos;
            Changed = true;
        }
        }
        // Sink any pre-DISCARD LD_PKA whose first use is DISCARD (not FMA/ALU before FRCP) to right before DISCARD,
        // and sink any secondary LD_VAR_IMM whose first use is AFTER DISCARD to right after DISCARD (matching r54p3).
        size_t DiscPos = MBB->Instrs.size();
        for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
            if (MBB->Instrs[i] && MBB->Instrs[i]->Mnemonic.find("DISCARD") == 0) { DiscPos = i; break; }
        }
        if (DiscPos < MBB->Instrs.size()) {
            // (a) Sink secondary LD_VAR_IMM used only after DiscPos to after DiscPos (after first post-discard LD_PKA if any).
            for (size_t i = FirstVarImm + 1; i < DiscPos; ++i) {
                MachineInstr* MI = MBB->Instrs[i].get();
                if (!MI || MI->Mnemonic.find("LD_VAR_IMM") != 0 || MI->Operands.empty() ||
                    MI->Operands[0].Kind != MachineOperand::MO_Register) continue;
                uint32_t BaseR = MI->Operands[0].RegNum;
                uint32_t Width = (MI->Mnemonic.find(".v4.") != std::string::npos) ? 4
                               : (MI->Mnemonic.find(".v3.") != std::string::npos) ? 3
                               : (MI->Mnemonic.find(".v2.") != std::string::npos) ? 2 : 1;
                bool UsedBeforeOrAtDisc = false;
                for (size_t j = i + 1; j <= DiscPos && !UsedBeforeOrAtDisc; ++j) {
                    for (uint32_t r = 0; r < Width; ++r) {
                        if (MBB->Instrs[j] && touchesReg(*MBB->Instrs[j], BaseR + r)) {
                            UsedBeforeOrAtDisc = true;
                            break;
                        }
                    }
                }
                if (!UsedBeforeOrAtDisc) {
                    auto Moved = std::move(MBB->Instrs[i]);
                    MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i));
                    --DiscPos;
                    size_t dstPos = DiscPos + 1;
                    if (dstPos < MBB->Instrs.size() && MBB->Instrs[dstPos] &&
                        MBB->Instrs[dstPos]->Mnemonic.find("LD_PKA") == 0) {
                        ++dstPos;
                    }
                    MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(dstPos), std::move(Moved));
                    Changed = true;
                    break;
                }
            }
            // (b) Sink any LD_PKA before TEX_SINGLE whose first use is at DiscPos to right before DiscPos.
            size_t TexPos = MBB->Instrs.size();
            for (size_t i = 0; i < DiscPos; ++i) {
                if (MBB->Instrs[i] && MBB->Instrs[i]->Mnemonic.find("TEX_") == 0) { TexPos = i; break; }
            }
            if (TexPos < DiscPos) {
                for (size_t i = FirstVarImm + 1; i < TexPos; ++i) {
                    MachineInstr* MI = MBB->Instrs[i].get();
                    if (!MI || MI->Mnemonic.find("LD_PKA") != 0 || MI->Operands.empty() ||
                        MI->Operands[0].Kind != MachineOperand::MO_Register) continue;
                    uint32_t BaseR = MI->Operands[0].RegNum;
                    uint32_t Width = (MI->Mnemonic.find(".i64") != std::string::npos) ? 2 : 1;
                    bool UsedBeforeDisc = false;
                    for (size_t j = i + 1; j < DiscPos && !UsedBeforeDisc; ++j) {
                        for (uint32_t r = 0; r < Width; ++r) {
                            if (MBB->Instrs[j] && touchesReg(*MBB->Instrs[j], BaseR + r)) {
                                UsedBeforeDisc = true;
                                break;
                            }
                        }
                    }
                    if (!UsedBeforeDisc) {
                        auto Moved = std::move(MBB->Instrs[i]);
                        MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i));
                        --DiscPos;
                        --TexPos;
                        MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(DiscPos), std::move(Moved));
                        Changed = true;
                        break;
                    }
                }
            }
        }
    }
    return Changed;
}

bool foldFnegInputModifiers(MachineFunction& MF) {
    bool Changed = false;
    for (auto& MBB : MF.Blocks) {
        std::unordered_map<uint32_t, MachineOperand> FnegSrcMap;
        std::unordered_set<uint32_t> FnegRegs;
        for (const auto& MI : MBB->Instrs) {
            if (MI && MI->Mnemonic == "FNEG.f32" && MI->Operands.size() == 2 &&
                MI->Operands[0].Kind == MachineOperand::MO_Register &&
                (MI->Operands[1].Kind == MachineOperand::MO_Register ||
                 MI->Operands[1].Kind == MachineOperand::MO_FAU)) {
                MachineOperand NegOp = MI->Operands[1];
                NegOp.NegMod = !NegOp.NegMod;
                FnegSrcMap[MI->Operands[0].RegNum] = NegOp;
                FnegRegs.insert(MI->Operands[0].RegNum);
            }
        }
        if (FnegSrcMap.empty()) continue;

        for (auto& MI : MBB->Instrs) {
            if (!MI || !isFpInputModConsumer(MI->Mnemonic)) continue;
            bool InstHasFAU = false;
            for (size_t k = 1; k < MI->Operands.size(); ++k) {
                if (MI->Operands[k].Kind == MachineOperand::MO_FAU) InstHasFAU = true;
            }
            for (size_t k = 1; k < MI->Operands.size(); ++k) {
                if (MI->Operands[k].Kind == MachineOperand::MO_Register &&
                    FnegSrcMap.count(MI->Operands[k].RegNum)) {
                    MachineOperand Repl = FnegSrcMap[MI->Operands[k].RegNum];
                    if (Repl.Kind == MachineOperand::MO_FAU && InstHasFAU) continue;
                    if (MI->Operands[k].NegMod) Repl.NegMod = !Repl.NegMod;
                    if (MI->Operands[k].AbsMod) Repl.AbsMod = true;
                    MI->Operands[k] = Repl;
                    MI->ModifierBits |= (1ULL << k);
                    if (Repl.Kind == MachineOperand::MO_FAU) InstHasFAU = true;
                    Changed = true;
                }
            }
        }

        // Erase any FNEG.f32 whose destination register has no remaining uses.
        std::unordered_set<uint32_t> UsedRegs;
        for (const auto& MI : MBB->Instrs) {
            if (!MI) continue;
            size_t startK = (!MI->Operands.empty() && MI->Operands[0].IsDef) ? 1 : 0;
            for (size_t k = startK; k < MI->Operands.size(); ++k) {
                if (MI->Operands[k].Kind == MachineOperand::MO_Register) {
                    UsedRegs.insert(MI->Operands[k].RegNum);
                }
            }
        }
        for (auto It = MBB->Instrs.begin(); It != MBB->Instrs.end();) {
            MachineInstr* MI = It->get();
            if (MI && MI->Mnemonic == "FNEG.f32" && !MI->Operands.empty() &&
                MI->Operands[0].Kind == MachineOperand::MO_Register &&
                FnegRegs.count(MI->Operands[0].RegNum) &&
                !UsedRegs.count(MI->Operands[0].RegNum)) {
                It = MBB->Instrs.erase(It);
                Changed = true;
            } else {
                ++It;
            }
        }
    }
    return Changed;
}

bool fuseFcmpCselPeephole(MachineFunction& MF) {
    bool Changed = false;
    for (auto& MBB : MF.Blocks) {
        std::unordered_map<uint32_t, MachineInstr*> FcmpDefs;
        for (const auto& MI : MBB->Instrs) {
            if (MI && MI->Mnemonic == "FCMP.f32" && MI->Operands.size() == 3 &&
                MI->Operands[0].Kind == MachineOperand::MO_Register) {
                FcmpDefs[MI->Operands[0].RegNum] = MI.get();
            }
        }
        if (FcmpDefs.empty()) continue;

        std::unordered_set<MachineInstr*> DeadFcmps;
        for (auto& MI : MBB->Instrs) {
            if (!MI || MI->Mnemonic != "CSEL.u32" || MI->Operands.size() != 4 ||
                MI->Operands[1].Kind != MachineOperand::MO_Register) {
                continue;
            }
            auto It = FcmpDefs.find(MI->Operands[1].RegNum);
            if (It == FcmpDefs.end()) continue;
            MachineInstr* Cmp = It->second;
            MachineOperand DstOp = MI->Operands[0];
            MachineOperand TrueOp = MI->Operands[2];
            MachineOperand FalseOp = MI->Operands[3];
            MI->Mnemonic = "CSEL.f32.ne";
            MI->Opcode = 0x2B8;
            MI->Operands.clear();
            MI->Operands.push_back(DstOp);
            MI->Operands.push_back(Cmp->Operands[1]);
            MI->Operands.push_back(Cmp->Operands[2]);
            MI->Operands.push_back(TrueOp);
            MI->Operands.push_back(FalseOp);
            DeadFcmps.insert(Cmp);
            Changed = true;
        }

        if (!DeadFcmps.empty()) {
            for (auto It = MBB->Instrs.begin(); It != MBB->Instrs.end();) {
                if (DeadFcmps.count(It->get())) {
                    It = MBB->Instrs.erase(It);
                } else {
                    ++It;
                }
            }
        }
    }
    return Changed;
}

bool sinkNonDiscardAluAfterAtest(MachineFunction& MF) {
    if (!MF.getFunction() || MF.getFunction()->StageKind != "fragment") {
        return false;
    }
    bool Changed = false;
    for (auto& MBB : MF.Blocks) {
        if (MBB->IsBlendTrampoline) continue;
        size_t DiscardIdx = MBB->Instrs.size();
        size_t AtestIdx = MBB->Instrs.size();
        for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
            if (!MBB->Instrs[i]) continue;
            if (DiscardIdx == MBB->Instrs.size() && MBB->Instrs[i]->Mnemonic.find("DISCARD") == 0) {
                DiscardIdx = i;
            } else if (DiscardIdx < MBB->Instrs.size() && AtestIdx == MBB->Instrs.size() &&
                       MBB->Instrs[i]->Mnemonic == "ATEST") {
                AtestIdx = i;
            }
        }
        if (DiscardIdx >= MBB->Instrs.size() || AtestIdx >= MBB->Instrs.size() || AtestIdx <= DiscardIdx) {
            continue;
        }
        std::unordered_map<uint32_t, size_t> DefIdx;
        for (size_t i = 0; i < AtestIdx; ++i) {
            MachineInstr* MI = MBB->Instrs[i].get();
            if (!MI || MI->Operands.empty() || MI->Operands[0].Kind != MachineOperand::MO_Register) continue;
            bool HasNoDef = (MI->Mnemonic.find("DISCARD") == 0 || MI->Mnemonic.find("BLEND") == 0 ||
                             MI->Mnemonic.find("STORE") == 0 || MI->Mnemonic.find("ST_") == 0);
            if (!HasNoDef && MI->Operands[0].IsDef) {
                DefIdx[MI->Operands[0].RegNum] = i;
            }
        }
        size_t LastTexIdx = 0;
        bool HasTex = false;
        for (size_t i = 0; i < AtestIdx; ++i) {
            if (MBB->Instrs[i] && (MBB->Instrs[i]->Mnemonic.find("TEX_") == 0 || MBB->Instrs[i]->Mnemonic.find("VAR_TEX") == 0)) {
                LastTexIdx = i;
                HasTex = true;
            }
        }
        std::unordered_set<size_t> KeepBefore;
        std::vector<size_t> Worklist;
        for (size_t i = 0; i <= AtestIdx; ++i) {
            MachineInstr* MI = MBB->Instrs[i].get();
            if (!MI) continue;
            const std::string& M = MI->Mnemonic;
            bool IsSinkableAlu = (M.find("FADD") == 0 || M.find("CSEL") == 0 || M.find("FMA") == 0 || M.find("FMUL") == 0);
            if ((HasTex && i <= LastTexIdx) || !IsSinkableAlu) {
                if (KeepBefore.insert(i).second) Worklist.push_back(i);
            }
        }
        while (!Worklist.empty()) {
            size_t Cur = Worklist.back();
            Worklist.pop_back();
            MachineInstr* MI = MBB->Instrs[Cur].get();
            if (!MI) continue;
            bool HasNoDef = (MI->Mnemonic.find("DISCARD") == 0 || MI->Mnemonic.find("BLEND") == 0 ||
                             MI->Mnemonic.find("STORE") == 0 || MI->Mnemonic.find("ST_") == 0);
            size_t StartOp = (!HasNoDef && !MI->Operands.empty() && MI->Operands[0].IsDef) ? 1 : 0;
            for (size_t k = StartOp; k < MI->Operands.size(); ++k) {
                if (MI->Operands[k].Kind == MachineOperand::MO_Register) {
                    auto It = DefIdx.find(MI->Operands[k].RegNum);
                    if (It != DefIdx.end() && KeepBefore.insert(It->second).second) {
                        Worklist.push_back(It->second);
                    }
                }
            }
        }
        bool AnyToSink = false;
        for (size_t i = 0; i < AtestIdx; ++i) {
            if (!KeepBefore.count(i)) { AnyToSink = true; break; }
        }
        if (AnyToSink) {
            std::vector<std::unique_ptr<MachineInstr>> Sunk;
            std::vector<std::unique_ptr<MachineInstr>> Rebuilt;
            Rebuilt.reserve(MBB->Instrs.size());
            for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
                if (i < AtestIdx && !KeepBefore.count(i)) {
                    Sunk.push_back(std::move(MBB->Instrs[i]));
                } else {
                    Rebuilt.push_back(std::move(MBB->Instrs[i]));
                    if (i == AtestIdx) {
                        for (auto& S : Sunk) {
                            if (S && (!S->ClampMod.empty() || S->Mnemonic.find("CSEL") == 0)) {
                                Rebuilt.push_back(std::move(S));
                            }
                        }
                        for (auto& S : Sunk) {
                            if (S) Rebuilt.push_back(std::move(S));
                        }
                        Sunk.clear();
                    }
                }
            }
            MBB->Instrs = std::move(Rebuilt);
            Changed = true;
        }
        // Place post-ATEST alpha clamp/CSEL ahead of independent RGB FADD/FMA (matching r54p3).
        size_t NewAtest = MBB->Instrs.size();
        size_t NewBlend = MBB->Instrs.size();
        for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
            if (!MBB->Instrs[i]) continue;
            if (NewAtest == MBB->Instrs.size() && MBB->Instrs[i]->Mnemonic == "ATEST") NewAtest = i;
            else if (NewAtest < MBB->Instrs.size() && MBB->Instrs[i]->Mnemonic.find("BLEND") == 0) { NewBlend = i; break; }
        }
        if (NewBlend < MBB->Instrs.size() && NewAtest + 2 < NewBlend) {
            bool HasAlphaPost = false;
            bool HasColorPost = false;
            for (size_t i = NewAtest + 1; i < NewBlend; ++i) {
                MachineInstr* MI = MBB->Instrs[i].get();
                if (MI && (!MI->ClampMod.empty() || MI->Mnemonic.find("CSEL") == 0)) {
                    HasAlphaPost = true;
                } else {
                    HasColorPost = true;
                }
            }
            if (HasAlphaPost && HasColorPost) {
                std::vector<std::unique_ptr<MachineInstr>> AlphaPost;
                std::vector<std::unique_ptr<MachineInstr>> ColorPost;
                for (size_t i = NewAtest + 1; i < NewBlend; ++i) {
                    MachineInstr* MI = MBB->Instrs[i].get();
                    if (MI && (!MI->ClampMod.empty() || MI->Mnemonic.find("CSEL") == 0)) {
                        AlphaPost.push_back(std::move(MBB->Instrs[i]));
                    } else {
                        ColorPost.push_back(std::move(MBB->Instrs[i]));
                    }
                }
                size_t pos = NewAtest + 1;
                for (auto& A : AlphaPost) MBB->Instrs[pos++] = std::move(A);
                for (auto& C : ColorPost) MBB->Instrs[pos++] = std::move(C);
                Changed = true;
            }
        }
    }
    return Changed;
}

bool expandBlendTrampoline(MachineFunction& MF) {
    if (MF.ReferenceR55p0 || MF.Blocks.size() != 1) return false;
    MachineBasicBlock* EntryMBB = MF.Blocks[0].get();
    bool HasTermBlend = false;
    for (const auto& MI : EntryMBB->Instrs) {
        if (MI && MI->Mnemonic.find("BLEND.v4.f32.end") == 0) {
            HasTermBlend = true;
            break;
        }
    }
    if (!HasTermBlend) return false;

    auto Trampoline = std::make_unique<MachineBasicBlock>(1, "bb.1");
    Trampoline->IsBlendTrampoline = true;

    auto Cp0 = std::make_unique<MachineInstr>(0x122, "COPY");
    Cp0->addOperand(MachineOperand::CreateReg(0, true));
    Cp0->addOperand(MachineOperand::CreateReg(0));
    Trampoline->Instrs.push_back(std::move(Cp0));

    auto Cp1 = std::make_unique<MachineInstr>(0x122, "COPY");
    Cp1->addOperand(MachineOperand::CreateReg(60, true));
    Cp1->addOperand(MachineOperand::CreateReg(60));
    Trampoline->Instrs.push_back(std::move(Cp1));

    auto Cp2 = std::make_unique<MachineInstr>(0x122, "COPY");
    Cp2->addOperand(MachineOperand::CreateReg(61, true));
    Cp2->addOperand(MachineOperand::CreateReg(61));
    Trampoline->Instrs.push_back(std::move(Cp2));

    auto CallBlend = std::make_unique<MachineInstr>(0x7F1, "PSEUDO_CALL_BLEND_IND_NORET_i32");
    CallBlend->addOperand(MachineOperand::CreateFAU(2, 4));
    Trampoline->Instrs.push_back(std::move(CallBlend));

    MachineBasicBlock* TrampPtr = Trampoline.get();
    EntryMBB->Successors.push_back(TrampPtr);
    TrampPtr->Predecessors.push_back(EntryMBB);
    MF.Blocks.push_back(std::move(Trampoline));
    return true;
}

bool lowerBlendTrampolinePostRA(MachineFunction& MF) {
    bool Changed = false;
    for (auto& MBB : MF.Blocks) {
        if (!MBB->IsBlendTrampoline) continue;
        MBB->Instrs.clear();

        auto Mov0 = std::make_unique<MachineInstr>(0x122, "MOV.i32");
        Mov0->addOperand(MachineOperand::CreateReg(52, true));
        Mov0->addOperand(MachineOperand::CreateFAU(3, 0));
        MBB->Instrs.push_back(std::move(Mov0));

        auto Mov1 = std::make_unique<MachineInstr>(0x122, "MOV.i32");
        Mov1->addOperand(MachineOperand::CreateReg(53, true));
        Mov1->addOperand(MachineOperand::CreateFAU(3, 4));
        MBB->Instrs.push_back(std::move(Mov1));

        auto MovImm = std::make_unique<MachineInstr>(0x122, "MOV_IMM.i32");
        MovImm->addOperand(MachineOperand::CreateReg(54, true));
        MovImm->addOperand(MachineOperand::CreateImm(0));
        MBB->Instrs.push_back(std::move(MovImm));

        auto CallBlend = std::make_unique<MachineInstr>(0x7F1, "CALL_NOSTACK_NORET_BLEND");
        CallBlend->addOperand(MachineOperand::CreateFAU(2, 4));
        MBB->Instrs.push_back(std::move(CallBlend));

        Changed = true;
    }
    return Changed;
}

bool lowerFmulToFmaForAsm(MachineFunction& MF) {
    bool Changed = false;
    for (auto& MBB : MF.Blocks) {
        if (MBB->IsBlendTrampoline) continue;
        for (auto& MI : MBB->Instrs) {
            if (!MI) continue;
            if (MI->Mnemonic == "FMUL.f32" && MI->Operands.size() == 3) {
                MI->Mnemonic = "FMA.f32";
                MI->Opcode = 0x3A2;
                MachineOperand NegZero = MachineOperand::CreateFPImm(0.0);
                NegZero.NegMod = true;
                MI->Operands.push_back(NegZero);
                Changed = true;
            } else if (MI->Mnemonic == "FNEG.f32" && MI->Operands.size() == 2) {
                MI->Mnemonic = "FADD.f32";
                MI->Opcode = 0x380;
                MI->Operands[1].NegMod = !MI->Operands[1].NegMod;
                MachineOperand NegZero = MachineOperand::CreateFPImm(0.0);
                NegZero.NegMod = true;
                MI->Operands.push_back(NegZero);
                Changed = true;
            }
        }
    }
    return Changed;
}

bool mergeTrailingBlendExits(MachineFunction& MF) {
    if (!MF.getFunction() || MF.getFunction()->StageKind != "fragment") {
        return false;
    }
    if (MF.Blocks.size() < 3) return false;
    MachineBasicBlock* SecondLast = MF.Blocks[MF.Blocks.size() - 2].get();
    MachineBasicBlock* Last = MF.Blocks[MF.Blocks.size() - 1].get();
    if (!SecondLast || !Last || SecondLast->IsBlendTrampoline || Last->IsBlendTrampoline) {
        return false;
    }
    if (SecondLast->Instrs.empty() || Last->Instrs.empty()) return false;
    MachineInstr* B1 = SecondLast->Instrs.back().get();
    MachineInstr* B2 = Last->Instrs.back().get();
    if (!B1 || !B2) return false;
    if (B1->Mnemonic.find("BLEND") != 0 || B2->Mnemonic.find("BLEND") != 0) {
        return false;
    }
    auto Br = std::make_unique<MachineInstr>(0x01F, "BRANCHZ.reconverge");
    Br->addOperand(MachineOperand::CreateImm(-1));
    Br->addOperand(MachineOperand::CreateImm(1));
    SecondLast->Instrs.back() = std::move(Br);
    return true;
}

bool sinkFrcpBeforeConsumers(MachineFunction& MF) {
    bool Changed = false;
    for (auto& MBB : MF.Blocks) {
        if (MBB->IsBlendTrampoline || MBB->Instrs.size() < 4) continue;
        for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
            MachineInstr* Rcp = MBB->Instrs[i].get();
            if (!Rcp || Rcp->Mnemonic != "FRCP.f32" || Rcp->Operands.size() < 2 ||
                Rcp->Operands[0].Kind != MachineOperand::MO_Register) {
                continue;
            }
            uint32_t RcpDst = Rcp->Operands[0].RegNum;
            size_t FirstUse = MBB->Instrs.size();
            for (size_t j = i + 1; j < MBB->Instrs.size(); ++j) {
                if (MBB->Instrs[j] && usesReg(*MBB->Instrs[j], RcpDst)) {
                    FirstUse = j;
                    break;
                }
            }
            if (FirstUse == MBB->Instrs.size() || FirstUse <= i + 1) continue;

            // Check if Rcp's immediate predecessor is its single-use FMA producer.
            bool MoveProdToo = false;
            if (i > 0 && Rcp->Operands[1].Kind == MachineOperand::MO_Register) {
                MachineInstr* Prod = MBB->Instrs[i - 1].get();
                uint32_t ProdReg = Rcp->Operands[1].RegNum;
                if (Prod && Prod->Mnemonic == "FMA.f32" && !Prod->Operands.empty() &&
                    Prod->Operands[0].Kind == MachineOperand::MO_Register &&
                    Prod->Operands[0].RegNum == ProdReg) {
                    int ProdUses = 0;
                    for (size_t j = i; j < MBB->Instrs.size(); ++j) {
                        if (MBB->Instrs[j] && usesReg(*MBB->Instrs[j], ProdReg)) ++ProdUses;
                    }
                    bool Safe = (ProdUses == 1);
                    for (size_t j = i + 1; j < FirstUse && Safe; ++j) {
                        MachineInstr* Mid = MBB->Instrs[j].get();
                        if (!Mid || Mid->Operands.empty()) continue;
                        if (Mid->Operands[0].Kind == MachineOperand::MO_Register &&
                            usesReg(*Prod, Mid->Operands[0].RegNum)) {
                            Safe = false;
                        }
                    }
                    MoveProdToo = Safe;
                }
            }

            if (MoveProdToo) {
                auto ProdPtr = std::move(MBB->Instrs[i - 1]);
                auto RcpPtr = std::move(MBB->Instrs[i]);
                MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i));
                MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i - 1));
                size_t InsIdx = FirstUse - 2;
                MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(InsIdx), std::move(RcpPtr));
                MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(InsIdx), std::move(ProdPtr));
                Changed = true;
                i = InsIdx + 1;
            } else {
                auto RcpPtr = std::move(MBB->Instrs[i]);
                MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i));
                size_t InsIdx = FirstUse - 1;
                MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(InsIdx), std::move(RcpPtr));
                Changed = true;
                i = InsIdx;
            }
        }
    }
    return Changed;
}

bool fixVertexEndPlacement(MachineFunction& MF) {
    if (!MF.getFunction() || MF.getFunction()->StageKind != "vertex" || MF.Blocks.empty()) {
        return false;
    }
    bool Changed = false;
    MachineBasicBlock* LastBB = MF.Blocks.back().get();
    if (!LastBB || LastBB->Instrs.size() < 2) return false;
    size_t LastIdx = LastBB->Instrs.size() - 1;
    for (size_t i = 0; i < LastIdx; ++i) {
        MachineInstr* MI = LastBB->Instrs[i].get();
        if (!MI) continue;
        size_t Pos = MI->Mnemonic.find(".end");
        if (Pos != std::string::npos) {
            MI->Mnemonic.erase(Pos, 4);
            if (LastBB->Instrs[LastIdx]->Mnemonic.find(".end") == std::string::npos) {
                LastBB->Instrs[LastIdx]->Mnemonic += ".end";
            }
            Changed = true;
        }
    }
    return Changed;
}

bool pruneEmptyAndDuplicateBranches(MachineFunction& MF) {
    bool AnyChanged = false;
    bool Changed = true;
    while (Changed) {
        Changed = false;
        for (size_t bbi = 0; bbi + 1 < MF.Blocks.size(); ++bbi) {
            auto& B0 = MF.Blocks[bbi];
            if (!B0 || B0->Instrs.empty() || B0->IsBlendTrampoline) continue;
            MachineInstr* T0 = B0->Instrs.back().get();
            if (!T0 || T0->Mnemonic.find("BRANCHZ.eq") != 0) continue;

            // Find the next non-empty block after B0.
            size_t NextIdx = bbi + 1;
            while (NextIdx < MF.Blocks.size() && MF.Blocks[NextIdx] &&
                   MF.Blocks[NextIdx]->Instrs.empty()) {
                ++NextIdx;
            }
            // If the immediate fallthrough block B0+1 is empty, T0 jumps over 0 instructions.
            if (NextIdx > bbi + 1) {
                B0->Instrs.pop_back();
                Changed = true;
                AnyChanged = true;
                continue;
            }
            if (NextIdx >= MF.Blocks.size() || !MF.Blocks[NextIdx]) continue;
            auto& B1 = MF.Blocks[NextIdx];
            MachineInstr* T1 = B1->Instrs.back().get();
            if (T1 && T1->Mnemonic == T0->Mnemonic &&
                !T0->Operands.empty() && !T1->Operands.empty() &&
                T0->Operands[0].Kind == MachineOperand::MO_Register &&
                T1->Operands[0].Kind == MachineOperand::MO_Register &&
                T0->Operands[0].RegNum == T1->Operands[0].RegNum) {
                uint32_t CondReg = T0->Operands[0].RegNum;
                bool RedefCond = false;
                for (size_t k = 0; k + 1 < B1->Instrs.size(); ++k) {
                    auto& MI = B1->Instrs[k];
                    if (MI && !MI->Operands.empty() &&
                        MI->Operands[0].Kind == MachineOperand::MO_Register &&
                        MI->Operands[0].RegNum == CondReg) {
                        RedefCond = true;
                        break;
                    }
                }
                if (!RedefCond) {
                    B0->Instrs.pop_back();
                    Changed = true;
                    AnyChanged = true;
                }
            }
        }
    }
    return AnyChanged;
}

} // namespace subpass_valhall_mir
} // namespace mali
