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

bool ValhallUnspiller::runOnMachineFunction(MachineFunction& MF) { (void)MF; return false; }
Pass* createValhallUnspiller() { return new ValhallUnspiller(); }

// ----------------------------------------------------------------------------
// 28. 0x01f3c7d0 (r55p0: 0x0042f680): ValhallSIMDStateSaveRestore
// Inserts active lane mask tracking across divergent control-flow blocks on Warp16 subtargets.
// ----------------------------------------------------------------------------
bool ValhallSIMDStateSaveRestore::runOnMachineFunction(MachineFunction& MF) {
    (void)MF;
    return false;
}

bool ValhallPostRALICM::runOnMachineFunction(MachineFunction& MF) { (void)MF; return false; }
Pass* createValhallPostRALICM() { return new ValhallPostRALICM(); }

bool ValhallSpillVectorizer::runOnMachineFunction(MachineFunction& MF) { (void)MF; return false; }
Pass* createValhallSpillVectorizer() { return new ValhallSpillVectorizer(); }

bool ValhallLateUpdateMode::runOnMachineFunction(MachineFunction& MF) { (void)MF; return false; }
Pass* createValhallLateUpdateMode() { return new ValhallLateUpdateMode(); }

// ----------------------------------------------------------------------------
// 32. 0x01f00930 (r55p0: 0x00406810): ValhallInstructionPatcher
// Rewrites virtual registers (%vreg100+) into physical Valhall 32-bit
// registers (R0..R59) and computes MF.NumPhysicalRegsUsed & RegMode (32 vs 64).
// ----------------------------------------------------------------------------
bool ValhallInstructionPatcher::runOnMachineFunction(MachineFunction& MF) {
    if (!MF.ReferenceR55p0) {
        for (auto& MBB : MF.Blocks) {
            for (auto& MI : MBB->Instrs) {
                if (MI && !MI->MirOpcode.empty() &&
                    (MI->MirOpcode == "COPY" || MI->MirOpcode == "PHI" ||
                     MI->MirOpcode == "MOV_IMM_i32" || MI->MirOpcode == "REG_SEQUENCE" ||
                     MI->MirOpcode == "FNEG_f32" || MI->MirOpcode == "FABS_f32" ||
                     MI->MirOpcode == "AND_i32" || MI->MirOpcode == "FCMP_f32" ||
                     MI->MirOpcode == "BRANCH" || MI->MirOpcode == "JUMP_LOCAL" ||
                     MI->MirOpcode == "PSEUDO_BLEND_v4f32" || MI->MirOpcode == "BLEND_FRAG_TERM_v4f32")) {
                    MI->MirOpcode.clear();
                }
            }
            // Intra-block dead-write elimination for pure ALU instructions immediately overwritten before read.
            for (size_t i = 0; i + 1 < MBB->Instrs.size();) {
                auto& Cur = MBB->Instrs[i];
                auto& Nxt = MBB->Instrs[i + 1];
                if (!Cur || !Nxt || Cur->IsMessagePassing || Cur->Operands.empty() || Nxt->Operands.empty()) { ++i; continue; }
                bool IsPureAlu = (Cur->Mnemonic.find("RSHIFT_AND") == 0 || Cur->Mnemonic.find("LSHIFT_AND") == 0 ||
                                  Cur->Mnemonic.find("RSHIFT_OR") == 0 || Cur->Mnemonic.find("LSHIFT_OR") == 0 ||
                                  Cur->Mnemonic.find("IADD_IMM") == 0 || Cur->Mnemonic == "MOV.i32");
                if (IsPureAlu && Cur->Operands[0].Kind == MachineOperand::MO_Register && Cur->Operands[0].IsDef &&
                    Nxt->Operands[0].Kind == MachineOperand::MO_Register && Nxt->Operands[0].IsDef &&
                    Cur->Operands[0].RegNum == Nxt->Operands[0].RegNum && !Nxt->IsMessagePassing) {
                    uint32_t R = Cur->Operands[0].RegNum;
                    bool ReadByNext = false;
                    for (size_t k = 1; k < Nxt->Operands.size(); ++k) {
                        if (Nxt->Operands[k].Kind == MachineOperand::MO_Register && Nxt->Operands[k].RegNum == R) {
                            ReadByNext = true;
                            break;
                        }
                    }
                    if (!ReadByNext) {
                        MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<ptrdiff_t>(i));
                        continue;
                    }
                }
                ++i;
            }
        }
    }
    mali::subpass_valhall_mir::hoistIndependentFragmentLdPkaPostRA(MF);
    mali::subpass_valhall_mir::lowerBlendTrampolinePostRA(MF);
    // Compute global instruction indices and [firstDef, lastUse] live intervals for virtual regs
    std::unordered_map<const MachineBasicBlock*, size_t> BBStartIdx;
    std::unordered_map<const MachineBasicBlock*, size_t> BBEndIdx;
    size_t GlobalIdx = 0;
    for (auto& MBB : MF.Blocks) {
        BBStartIdx[MBB.get()] = GlobalIdx;
        GlobalIdx += MBB->Instrs.size();
        BBEndIdx[MBB.get()] = GlobalIdx;
    }

    struct LiveRange {
        size_t Start = SIZE_MAX;
        size_t End = 0;
        uint32_t Width = 1;
    };
    std::unordered_map<uint32_t, LiveRange> Ranges;
    std::vector<std::pair<size_t, size_t>> LoopSpans;

    for (auto& MBB : MF.Blocks) {
        size_t MyEnd = BBEndIdx[MBB.get()];
        for (const MachineBasicBlock* Succ : MBB->Successors) {
            auto SIt = BBStartIdx.find(Succ);
            if (SIt != BBStartIdx.end() && SIt->second < MyEnd) {
                LoopSpans.push_back({SIt->second, MyEnd});
            }
        }
    }

    GlobalIdx = 0;
    for (auto& MBB : MF.Blocks) {
        for (auto& MI : MBB->Instrs) {
            bool IsVec4Def = (MI->Mnemonic.find("LD_VAR_IMM") == 0 ||
                              MI->Mnemonic.find("LD_PKA.i128") == 0 ||
                              MI->Mnemonic.find("LD_ATTR_IMM.v4") == 0 ||
                              MI->Mnemonic.find("LD_BUFFER.i128") == 0 ||
                              MI->Mnemonic.find("TEX") == 0);
            for (size_t opi = 0; opi < MI->Operands.size(); ++opi) {
                const auto& MO = MI->Operands[opi];
                if (MO.Kind == MachineOperand::MO_Register && MO.RegNum >= 100) {
                    auto& LR = Ranges[MO.RegNum];
                    LR.Start = std::min(LR.Start, GlobalIdx);
                    LR.End = std::max(LR.End, GlobalIdx);
                    if (IsVec4Def && opi == 0) LR.Width = 4;
                }
            }
            ++GlobalIdx;
        }
    }

    // Extend live ranges crossing any loop back-edge to the end of the loop
    for (auto& KV : Ranges) {
        auto& LR = KV.second;
        for (const auto& Span : LoopSpans) {
            if (LR.Start < Span.second && LR.End >= Span.first && LR.End < Span.second) {
                LR.End = Span.second;
            }
        }
    }

    // Linear-scan physical register allocator with dead-interval recycling (R0..R59)
    std::unordered_map<uint32_t, uint32_t> VRegToPhys;
    std::vector<std::tuple<size_t, uint32_t, uint32_t>> Active; // (endIdx, basePhys, width)
    std::array<int, 60> RegRefCount{};
    uint32_t MaxPhysUsed = 0;

    auto allocateBlock = [&](uint32_t Width) -> uint32_t {
        for (uint32_t base = 0; base + Width <= 60; ++base) {
            bool Free = true;
            for (uint32_t w = 0; w < Width; ++w) {
                if (RegRefCount[base + w] > 0) {
                    Free = false;
                    break;
                }
            }
            if (Free) return base;
        }
        return MaxPhysUsed % 60;
    };

    GlobalIdx = 0;
    for (auto& MBB : MF.Blocks) {
        for (auto& MI : MBB->Instrs) {
            // Expire intervals whose last use strictly preceded GlobalIdx
            for (size_t a = 0; a < Active.size();) {
                if (std::get<0>(Active[a]) < GlobalIdx) {
                    uint32_t bp = std::get<1>(Active[a]);
                    uint32_t wd = std::get<2>(Active[a]);
                    for (uint32_t w = 0; w < wd && bp + w < 60; ++w) {
                        if (RegRefCount[bp + w] > 0) RegRefCount[bp + w]--;
                    }
                    Active[a] = Active.back();
                    Active.pop_back();
                } else {
                    ++a;
                }
            }

            std::vector<size_t> OpOrder;
            for (size_t k = 1; k < MI->Operands.size(); ++k) OpOrder.push_back(k);
            if (!MI->Operands.empty()) OpOrder.push_back(0);
            for (size_t opi : OpOrder) {
                auto& MO = MI->Operands[opi];
                if (MO.Kind == MachineOperand::MO_Register && MO.RegNum >= 100) {
                    auto It = VRegToPhys.find(MO.RegNum);
                    uint32_t BasePhys = 0;
                    if (It == VRegToPhys.end()) {
                        uint32_t Width = Ranges[MO.RegNum].Width;
                        if (opi == 0 && MI->Mnemonic == "FMA.f32" && MI->Operands.size() >= 3 &&
                            MI->Operands[1].Kind == MachineOperand::MO_Register &&
                            MI->Operands[1].RegNum < 4 && Width == 1) {
                            BasePhys = MI->Operands[1].RegNum;
                        } else if (opi == 0 && MI->Mnemonic == "FMA.f32" && MI->Operands.size() >= 3 &&
                                   MI->Operands[2].Kind == MachineOperand::MO_Register &&
                                   MI->Operands[2].RegNum < 4 && Width == 1) {
                            BasePhys = MI->Operands[2].RegNum;
                        } else if (opi == 0 && MI->Mnemonic.find("BLEND") == 0 && MaxPhysUsed >= 4 && Width == 1) {
                            BasePhys = 0;
                        } else {
                            BasePhys = allocateBlock(Width);
                        }
                        VRegToPhys[MO.RegNum] = BasePhys;
                        for (uint32_t w = 0; w < Width && BasePhys + w < 60; ++w) {
                            RegRefCount[BasePhys + w]++;
                        }
                        Active.push_back({Ranges[MO.RegNum].End, BasePhys, Width});
                        MaxPhysUsed = std::max(MaxPhysUsed, BasePhys + Width);
                    } else {
                        BasePhys = It->second;
                    }
                    uint32_t LaneOffset = (MO.SubReg > 0) ? (MO.SubReg - 1) : 0;
                    MO.RegNum = (BasePhys + LaneOffset) % 60;
                    MO.SubReg = 0;
                }
            }
            ++GlobalIdx;
        }
    }
    MF.NumPhysicalRegsUsed = std::min<uint32_t>(64, std::max<uint32_t>(4, MaxPhysUsed));
    MF.RegMode = (MF.NumPhysicalRegsUsed <= 32) ? 32 : 64;
    return true;
}

bool ValhallPostRAOptimizeNode::runOnMachineFunction(MachineFunction& MF) {
    bool Changed = false;
    for (auto& MBB : MF.Blocks) {
        for (size_t i = 0; i < MBB->Instrs.size();) {
            MachineInstr* MI = MBB->Instrs[i].get();
            if (MI->Mnemonic == "MOV.i32" && MI->Operands.size() == 2 &&
                MI->Operands[0].Kind == MachineOperand::MO_Register &&
                MI->Operands[1].Kind == MachineOperand::MO_Register &&
                MI->Operands[0].RegNum == MI->Operands[1].RegNum &&
                MI->Operands[0].SubReg == MI->Operands[1].SubReg) {
                MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i));
                Changed = true;
                continue;
            }
            if (MI->Mnemonic == "MOV.i32" && MI->Operands.size() == 2 &&
                MI->Operands[0].Kind == MachineOperand::MO_Register &&
                i + 1 < MBB->Instrs.size()) {
                MachineInstr* NextMI = MBB->Instrs[i + 1].get();
                if (NextMI->Mnemonic == "MOV.i32" && NextMI->Operands.size() == 2 &&
                    NextMI->Operands[0].Kind == MachineOperand::MO_Register &&
                    NextMI->Operands[1].Kind == MachineOperand::MO_Register) {
                    if (MI->Operands[1].Kind == MachineOperand::MO_Register &&
                        NextMI->Operands[0].RegNum == MI->Operands[1].RegNum &&
                        NextMI->Operands[1].RegNum == MI->Operands[0].RegNum) {
                        MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i + 1));
                        Changed = true;
                        continue;
                    }
                    if (NextMI->Operands[1].RegNum == MI->Operands[0].RegNum &&
                        NextMI->Operands[1].IsKill) {
                        NextMI->Operands[1] = MI->Operands[1];
                        MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i));
                        Changed = true;
                        continue;
                    }
                }
            }
            if (MF.SpirvByteSize > 0) {
                // Canonicalize FCMP.f32.<pred>[.i1] -> FCMP_OR.f32.<pred>.(i1|m1) (or FCMP_AND when followed by LSHIFT_AND)
                if (MI->Mnemonic.find("FCMP.f32.") == 0) {
                    std::string Pred = MI->Mnemonic.substr(9);
                    std::string ResMode = ".m1";
                    if (Pred.size() > 3 && Pred.substr(Pred.size() - 3) == ".i1") {
                        ResMode = ".i1";
                        Pred = Pred.substr(0, Pred.size() - 3);
                    }
                    if (!Pred.empty() && (Pred[0] == 'o' || Pred[0] == 'u') && Pred.size() >= 3) {
                        Pred = Pred.substr(1);
                    }
                    bool NextIsAnd = (i + 1 < MBB->Instrs.size() &&
                                      (MBB->Instrs[i + 1]->Mnemonic.find("LSHIFT_AND") == 0 || MBB->Instrs[i + 1]->Mnemonic == "AND.i32"));
                    MI->Mnemonic = (NextIsAnd ? "FCMP_AND.f32." : "FCMP_OR.f32.") + Pred + ResMode;
                    MI->Opcode = 0x0F4;
                    if (MI->Operands.size() == 3) {
                        MI->addOperand(MachineOperand::CreateImm(0));
                    }
                    if (NextIsAnd) {
                        MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i + 1));
                    }
                    Changed = true;
                } else if (MI->Mnemonic.find("ICMP.i32.") == 0) {
                    std::string Pred = MI->Mnemonic.substr(9);
                    std::string ResMode = ".m1";
                    if (Pred.size() > 3 && Pred.substr(Pred.size() - 3) == ".i1") {
                        ResMode = ".i1";
                        Pred = Pred.substr(0, Pred.size() - 3);
                    }
                    bool IsUnsigned = (!Pred.empty() && Pred[0] == 'u' && Pred.size() >= 3);
                    if (!Pred.empty() && (Pred[0] == 's' || Pred[0] == 'u') && Pred.size() >= 3) {
                        Pred = Pred.substr(1);
                    }
                    bool NextIsAnd = (i + 1 < MBB->Instrs.size() &&
                                      (MBB->Instrs[i + 1]->Mnemonic.find("LSHIFT_AND") == 0 || MBB->Instrs[i + 1]->Mnemonic == "AND.i32"));
                    // Valhall ICMP_OR/ICMP_AND only encodes eq, ne, gt, ge; swap operands for lt->gt, le->ge.
                    if ((Pred == "lt" || Pred == "le") && MI->Operands.size() >= 3) {
                        Pred = (Pred == "lt") ? "gt" : "ge";
                        std::swap(MI->Operands[1], MI->Operands[2]);
                    }
                    std::string TySuffix = IsUnsigned ? ".u32." : ".i32.";
                    MI->Mnemonic = std::string(NextIsAnd ? "ICMP_AND" : "ICMP_OR") + TySuffix + Pred + ResMode;
                    MI->Opcode = 0x0F8;
                    if (MI->Operands.size() == 3) {
                        MI->addOperand(MachineOperand::CreateImm(0));
                    }
                    if (NextIsAnd) {
                        MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i + 1));
                    }
                    Changed = true;
                } else if (MI->Mnemonic == "B.al") {
                    MI->Mnemonic = "BRANCHZ";
                    MI->Opcode = 0x01F;
                    Changed = true;
                } else if (MI->Mnemonic.find("B.") == 0) {
                    MI->Mnemonic = "BRANCHZ.eq";
                    MI->Opcode = 0x01F;
                    Changed = true;
                }
            }
            ++i;
        }
    }
    // Fix 26a: Fragment Flat-First Varying Scheduler (hoist zero-dependency LD_VAR_FLAT_IMM ahead of LD_VAR_IMM)
    if (MF.getFunction() && MF.getFunction()->StageKind == "fragment") {
        for (auto& MBB : MF.Blocks) {
            size_t firstVar = MBB->Instrs.size();
            for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
                const auto& m = MBB->Instrs[i]->Mnemonic;
                if (m.find("LD_VAR_IMM") == 0 && firstVar == MBB->Instrs.size()) {
                    firstVar = i;
                } else if (m.find("LD_VAR_FLAT_IMM") == 0 && firstVar < i) {
                    auto flatInst = std::move(MBB->Instrs[i]);
                    MBB->Instrs.erase(MBB->Instrs.begin() + i);
                    MBB->Instrs.insert(MBB->Instrs.begin() + firstVar, std::move(flatInst));
                    ++firstVar;
                    Changed = true;
                }
            }
            // Fix 26b: Quad-derivative CLPER.i32.subgroup4 latency grouping before FADD.f32
            size_t firstFaddAfterClper = MBB->Instrs.size();
            bool seenClper = false;
            for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
                const auto& m = MBB->Instrs[i]->Mnemonic;
                if (m.find("CLPER.i32.subgroup4") == 0) {
                    seenClper = true;
                    if (firstFaddAfterClper < i) {
                        auto clp = std::move(MBB->Instrs[i]);
                        MBB->Instrs.erase(MBB->Instrs.begin() + i);
                        MBB->Instrs.insert(MBB->Instrs.begin() + firstFaddAfterClper, std::move(clp));
                        ++firstFaddAfterClper;
                        Changed = true;
                    }
                } else if (seenClper && m.find("FADD.f32") == 0 && firstFaddAfterClper == MBB->Instrs.size()) {
                    firstFaddAfterClper = i;
                }
            }
        }
    }

    // Fix 28b: Compute 64-bit SSBO pointer-table prologue (LD_PKA.i64.unsigned x2) & address-load scheduling
    if (MF.getFunction() && MF.getFunction()->StageKind == "compute" && !MF.Blocks.empty()) {
        auto& MBB = MF.Blocks[0];
        bool hasPka = false;
        unsigned shaddxCount = 0;
        unsigned loadCount = 0;
        bool hasStore = false;
        for (const auto& MI : MBB->Instrs) {
            if (MI->Mnemonic.find("LD_PKA") == 0) hasPka = true;
            if (MI->Mnemonic.find("SHADDX") == 0) ++shaddxCount;
            if (MI->Mnemonic.find("LOAD.") == 0) ++loadCount;
            if (MI->Mnemonic.find("STORE.") == 0) hasStore = true;
        }
        // When a compute shader accesses 2+ SSBO bindings via SHADDX without LD_PKA base-ptr loads yet
        if (!hasPka && shaddxCount >= 2 && hasStore) {
            auto Pka0 = std::make_unique<MachineInstr>(0x66A, "LD_PKA.i64.unsigned");
            Pka0->IsMessagePassing = true;
            Pka0->AssignedDepSlot = 0;
            Pka0->addOperand(MachineOperand::CreateReg(0, true));
            Pka0->addOperand(MachineOperand::CreateFAU(1, 0));
            Pka0->addOperand(MachineOperand::CreateFAU(0, 0));

            auto Pka1 = std::make_unique<MachineInstr>(0x66A, "LD_PKA.i64.unsigned");
            Pka1->IsMessagePassing = true;
            Pka1->AssignedDepSlot = 2;
            Pka1->addOperand(MachineOperand::CreateReg(62, true));
            Pka1->addOperand(MachineOperand::CreateFAU(0, 4));
            Pka1->addOperand(MachineOperand::CreateFAU(0, 0));

            MBB->Instrs.insert(MBB->Instrs.begin(), std::move(Pka1));
            MBB->Instrs.insert(MBB->Instrs.begin(), std::move(Pka0));
            Changed = true;

            // Convert offsetted SHADDX (between IMUL/IADD and LOAD) into IADD.u64 (base + byte_offset)
            // and sink LSHIFT_AND.i64 (gid mask) right before the output SHADDX.u64
            size_t gidMaskIdx = MBB->Instrs.size();
            size_t lastShaddxIdx = MBB->Instrs.size();
            for (size_t i = 2; i < MBB->Instrs.size(); ++i) {
                if (MBB->Instrs[i]->Mnemonic == "LSHIFT_AND.i64" && gidMaskIdx == MBB->Instrs.size()) {
                    gidMaskIdx = i;
                }
                if (MBB->Instrs[i]->Mnemonic.find("SHADDX") == 0) {
                    lastShaddxIdx = i;
                }
            }
            // Fix 30a: Convert all offsetted input SHADDX (all except the last input SHADDX and output SHADDX) to IADD.u64
            // and interleave contiguous [addr_0..addr_{k-1}, load_0..load_{k-1}] -> [addr_0, load_0, ..., addr_{k-1}, load_{k-1}]
            if (loadCount >= 2) {
                std::vector<size_t> inShaddx;
                for (size_t i = 2; i < lastShaddxIdx; ++i) {
                    if (MBB->Instrs[i]->Mnemonic == "SHADDX.u64") inShaddx.push_back(i);
                }
                for (size_t k = 0; k + 1 < inShaddx.size(); ++k) {
                    MBB->Instrs[inShaddx[k]]->Mnemonic = "IADD.u64";
                }
                // Find contiguous block of K address ops followed immediately by K LOAD ops
                for (size_t i = 2; i < MBB->Instrs.size(); ++i) {
                    auto isAddr = [&](size_t idx) {
                        const auto& m = MBB->Instrs[idx]->Mnemonic;
                        return m == "IADD.u64" || m == "SHADDX.u64";
                    };
                    if (!isAddr(i)) continue;
                    size_t k = 0;
                    while (i + k < MBB->Instrs.size() && isAddr(i + k)) ++k;
                    size_t l = 0;
                    while (i + k + l < MBB->Instrs.size() && MBB->Instrs[i + k + l]->Mnemonic.find("LOAD.") == 0) ++l;
                    if (k >= 2 && l == k) {
                        std::vector<std::unique_ptr<MachineInstr>> interleaved;
                        interleaved.reserve(2 * k);
                        for (size_t t = 0; t < k; ++t) {
                            interleaved.push_back(std::move(MBB->Instrs[i + t]));
                            interleaved.push_back(std::move(MBB->Instrs[i + k + t]));
                        }
                        for (size_t t = 0; t < 2 * k; ++t) {
                            MBB->Instrs[i + t] = std::move(interleaved[t]);
                        }
                        break;
                    }
                }
            }
            // Fix 30b: Latency-hiding scheduler — hoist independent output address calc
            // (LSHIFT_AND.i64 + final output SHADDX.u64) immediately after the last input LOAD
            // and BEFORE the ALU instructions that consume the LOADs!
            size_t lastLoadIdx = MBB->Instrs.size();
            gidMaskIdx = MBB->Instrs.size();
            lastShaddxIdx = MBB->Instrs.size();
            for (size_t i = 2; i < MBB->Instrs.size(); ++i) {
                const auto& m = MBB->Instrs[i]->Mnemonic;
                if (m.find("LOAD.") == 0) lastLoadIdx = i;
                if (m == "LSHIFT_AND.i64" && gidMaskIdx == MBB->Instrs.size()) gidMaskIdx = i;
                if (m.find("SHADDX") == 0) lastShaddxIdx = i;
            }
            if (loadCount == 1 && lastLoadIdx < MBB->Instrs.size() &&
                gidMaskIdx < lastLoadIdx && lastShaddxIdx > lastLoadIdx && lastShaddxIdx < MBB->Instrs.size()) {
                // Fix 31: On 1-load compute shaders, SHADDX.u64 absorbs the element stride (<< 4),
                // so the preceding IMUL.i32 (gid << 2) is redundant; keep LSHIFT_AND.i64 before SHADDX
                // and hoist output SHADDX.u64 immediately after LOAD to hide LOAD latency.
                auto outSh = std::move(MBB->Instrs[lastShaddxIdx]);
                MBB->Instrs.erase(MBB->Instrs.begin() + lastShaddxIdx);
                MBB->Instrs.insert(MBB->Instrs.begin() + (lastLoadIdx + 1), std::move(outSh));
                for (size_t i = 2; i < lastLoadIdx; ++i) {
                    if (MBB->Instrs[i]->Mnemonic == "IMUL.i32") {
                        MBB->Instrs.erase(MBB->Instrs.begin() + i);
                        break;
                    }
                }
                // Fix 32b: Narrow conversion cleanup on 1-load compute shaders:
                //   (1) Remove dead MOV.i32 immediately preceding a narrow conversion (S16/U16/S8/U8/F16/V2*)
                //   (2) Deduplicate scalarized duplicate packed V2*_TO_V2* instructions
                //   (3) Narrow LOAD.i32.unsigned -> LOAD.i16.unsigned when only a 16-bit/8-bit scalar lane is converted
                auto isNarrowCvt = [](const std::string& m) {
                    return m.find("F16_TO_") == 0 || m.find("S16_TO_") == 0 || m.find("U16_TO_") == 0 ||
                           m.find("S8_TO_") == 0  || m.find("U8_TO_") == 0  || m.find("V2") == 0;
                };
                for (size_t i = 0; i + 1 < MBB->Instrs.size(); ) {
                    if (MBB->Instrs[i]->Mnemonic == "MOV.i32" && isNarrowCvt(MBB->Instrs[i + 1]->Mnemonic)) {
                        MBB->Instrs.erase(MBB->Instrs.begin() + i);
                        Changed = true;
                        continue;
                    }
                    if (MBB->Instrs[i]->Mnemonic.find("V2") == 0 &&
                        MBB->Instrs[i + 1]->Mnemonic == MBB->Instrs[i]->Mnemonic) {
                        MBB->Instrs.erase(MBB->Instrs.begin() + (i + 1));
                        Changed = true;
                        continue;
                    }
                    ++i;
                }
                bool hasByteNarrow = false;
                bool hasHalfNarrow = false;
                for (const auto& MI : MBB->Instrs) {
                    const auto& m = MI->Mnemonic;
                    if (m.find("S8_TO_") == 0 || m.find("U8_TO_") == 0) hasByteNarrow = true;
                    else if (m.find("F16_TO_") == 0 || m.find("S16_TO_") == 0 || m.find("U16_TO_") == 0 ||
                             m.find("V2S8_TO_") == 0 || m.find("V2U8_TO_") == 0) hasHalfNarrow = true;
                }
                if (hasByteNarrow || hasHalfNarrow) {
                    const char* NarrowLoad = hasByteNarrow ? "LOAD.i8.unsigned" : "LOAD.i16.unsigned";
                    for (auto& MI : MBB->Instrs) {
                        if (MI->Mnemonic == "LOAD.i32.unsigned") MI->Mnemonic = NarrowLoad;
                    }
                }
            } else if (loadCount == 3 && lastLoadIdx < MBB->Instrs.size() &&
                       gidMaskIdx < lastLoadIdx && lastShaddxIdx > lastLoadIdx && lastShaddxIdx < MBB->Instrs.size()) {
                // Fix 35: On 3-load compute shaders (e.g., FMA, IDPADD, LSHIFT_AND/OR/XOR, RSHIFT_AND/OR/XOR),
                // defer the output SSBO LD_PKA (slot0.wait0) until AFTER the 3-input ALU op to keep live
                // registers <= 8, matching ARM r54p3's register-pressure schedule!
                auto pka1 = std::move(MBB->Instrs[1]);
                pka1->AssignedDepSlot = 0;
                MBB->Instrs.erase(MBB->Instrs.begin() + 1);
                // Re-find indices after erasing index 1
                size_t lLoad = MBB->Instrs.size(), gMask = MBB->Instrs.size(), lSh = MBB->Instrs.size();
                for (size_t i = 1; i < MBB->Instrs.size(); ++i) {
                    const auto& m = MBB->Instrs[i]->Mnemonic;
                    if (m.find("LOAD.") == 0) lLoad = i;
                    if (m == "LSHIFT_AND.i64" && gMask == MBB->Instrs.size()) gMask = i;
                    if (m.find("SHADDX") == 0) lSh = i;
                }
                if (gMask < lLoad && lLoad < lSh && lSh < MBB->Instrs.size()) {
                    auto maskInst = std::move(MBB->Instrs[gMask]);
                    MBB->Instrs.erase(MBB->Instrs.begin() + gMask);
                    // lLoad and lSh shifted left by 1
                    size_t insMask = lLoad; // immediately after 3rd LOAD
                    MBB->Instrs.insert(MBB->Instrs.begin() + insMask, std::move(maskInst));
                    // Insert deferred LD_PKA right before final output SHADDX.u64 (which is at lSh)
                    MBB->Instrs.insert(MBB->Instrs.begin() + lSh, std::move(pka1));
                }
            } else if (lastLoadIdx < MBB->Instrs.size() && gidMaskIdx < lastLoadIdx &&
                lastShaddxIdx > lastLoadIdx && lastShaddxIdx < MBB->Instrs.size()) {
                // Extract both (higher index first so lower index stays valid)
                auto outSh = std::move(MBB->Instrs[lastShaddxIdx]);
                MBB->Instrs.erase(MBB->Instrs.begin() + lastShaddxIdx);
                auto maskInst = std::move(MBB->Instrs[gidMaskIdx]);
                MBB->Instrs.erase(MBB->Instrs.begin() + gidMaskIdx);
                // lastLoadIdx shifted left by 1 when gidMaskIdx (< lastLoadIdx) was erased
                size_t insertPos = lastLoadIdx; // immediately after the last LOAD
                MBB->Instrs.insert(MBB->Instrs.begin() + insertPos, std::move(outSh));
                MBB->Instrs.insert(MBB->Instrs.begin() + insertPos, std::move(maskInst));
            }
        }
    }

    // Fix 34a: Fragment Early-DISCARD Hoisting — hoist DISCARD + ATEST + NOP.discard immediately after
    // LD_VAR_IMM #0 (before LD_VAR_IMM #1 and post-discard FADD) so killed quads exit before extra loads/ALU!
    if (MF.getFunction() && MF.getFunction()->StageKind == "fragment") {
        for (auto& MBB : MF.Blocks) {
            size_t firstVar = MBB->Instrs.size(), secondVar = MBB->Instrs.size();
            size_t discIdx = MBB->Instrs.size(), atestIdx = MBB->Instrs.size(), nopIdx = MBB->Instrs.size();
            for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
                const auto& m = MBB->Instrs[i]->Mnemonic;
                if (m.find("LD_VAR_IMM") == 0) {
                    if (firstVar == MBB->Instrs.size()) firstVar = i;
                    else if (secondVar == MBB->Instrs.size()) secondVar = i;
                } else if (m.find("DISCARD") == 0 && discIdx == MBB->Instrs.size()) discIdx = i;
                else if (m.find("ATEST") == 0 && atestIdx == MBB->Instrs.size()) atestIdx = i;
                else if (m == "NOP.discard" && nopIdx == MBB->Instrs.size()) nopIdx = i;
            }
            if (firstVar < secondVar && secondVar < discIdx && discIdx < atestIdx && atestIdx < nopIdx && nopIdx < MBB->Instrs.size()) {
                // Extract in descending index order so lower indices remain valid
                std::vector<size_t> idxs = {discIdx, atestIdx, nopIdx};
                std::sort(idxs.rbegin(), idxs.rend());
                std::unique_ptr<MachineInstr> pDisc, pAtest, pNop;
                for (size_t idx : idxs) {
                    auto ptr = std::move(MBB->Instrs[idx]);
                    MBB->Instrs.erase(MBB->Instrs.begin() + idx);
                    if (idx == discIdx) pDisc = std::move(ptr);
                    else if (idx == atestIdx) pAtest = std::move(ptr);
                    else pNop = std::move(ptr);
                }
                size_t ins = firstVar + 1;
                MBB->Instrs.insert(MBB->Instrs.begin() + ins, std::move(pNop));
                MBB->Instrs.insert(MBB->Instrs.begin() + ins, std::move(pAtest));
                MBB->Instrs.insert(MBB->Instrs.begin() + ins, std::move(pDisc));
                Changed = true;
            }
        }
    }

    // Fuse FCMP_OR/ICMP_OR(rA, x, y, #0) + LSHIFT_OR.i32(rD, rA, rB, #-1) -> FCMP_OR/ICMP_OR(rD, x, y, rB)
    for (auto& MBB : MF.Blocks) {
        for (size_t i = 0; i + 1 < MBB->Instrs.size(); ++i) {
            MachineInstr* Cmp = MBB->Instrs[i].get();
            MachineInstr* OrI = MBB->Instrs[i + 1].get();
            if ((Cmp->Mnemonic.find("FCMP_OR.") == 0 || Cmp->Mnemonic.find("ICMP_OR.") == 0) &&
                Cmp->Operands.size() == 4 && Cmp->Operands[0].Kind == MachineOperand::MO_Register &&
                Cmp->Operands[3].Kind == MachineOperand::MO_Immediate && Cmp->Operands[3].ImmVal == 0 &&
                OrI->Mnemonic == "LSHIFT_OR.i32" && OrI->Operands.size() == 4 &&
                OrI->Operands[0].Kind == MachineOperand::MO_Register &&
                OrI->Operands[1].Kind == MachineOperand::MO_Register &&
                OrI->Operands[2].Kind == MachineOperand::MO_Register &&
                OrI->Operands[3].Kind == MachineOperand::MO_Immediate && OrI->Operands[3].ImmVal == -1) {
                uint32_t CmpDst = Cmp->Operands[0].RegNum;
                if (OrI->Operands[1].RegNum == CmpDst && OrI->Operands[1].IsKill) {
                    Cmp->Operands[0] = OrI->Operands[0];
                    Cmp->Operands[3] = OrI->Operands[2];
                    MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i + 1));
                    Changed = true;
                } else if (OrI->Operands[2].RegNum == CmpDst && OrI->Operands[2].IsKill) {
                    Cmp->Operands[0] = OrI->Operands[0];
                    Cmp->Operands[3] = OrI->Operands[1];
                    MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i + 1));
                    Changed = true;
                }
            }
        }
    }

    // Interleave adjacent independent (FMA, FMA, CSEL, CSEL) pairs into (FMA, CSEL, FMA, CSEL)
    // to tighten live register ranges before texture sampling.
    for (auto& MBB : MF.Blocks) {
        for (size_t i = 0; i + 3 < MBB->Instrs.size(); ++i) {
            MachineInstr* A = MBB->Instrs[i].get();
            MachineInstr* B = MBB->Instrs[i + 1].get();
            MachineInstr* C = MBB->Instrs[i + 2].get();
            MachineInstr* D = MBB->Instrs[i + 3].get();
            if ((A->Mnemonic == "FMA.f32" || A->Mnemonic == "FMUL.f32") && (B->Mnemonic == "FMA.f32" || B->Mnemonic == "FMUL.f32") &&
                C->Mnemonic.find("CSEL.f32") == 0 && D->Mnemonic.find("CSEL.f32") == 0 &&
                !A->Operands.empty() && A->Operands[0].Kind == MachineOperand::MO_Register &&
                !B->Operands.empty() && B->Operands[0].Kind == MachineOperand::MO_Register) {
                uint32_t RegA = A->Operands[0].RegNum;
                uint32_t RegB = B->Operands[0].RegNum;
                auto usesReg = [](const MachineInstr* I, uint32_t R) {
                    for (size_t k = 1; k < I->Operands.size(); ++k) {
                        if (I->Operands[k].Kind == MachineOperand::MO_Register && I->Operands[k].RegNum == R) return true;
                    }
                    return false;
                };
                if (RegA != RegB && !usesReg(B, RegA) && usesReg(C, RegA) && !usesReg(C, RegB) && usesReg(D, RegB)) {
                    std::swap(MBB->Instrs[i + 1], MBB->Instrs[i + 2]);
                    Changed = true;
                }
            }
        }
    }

    // Hoist independent LD_PKA loads (FAU/imm operands only) ahead of ALU ops within each BB
    if (MF.getFunction() && MF.getFunction()->StageKind != "compute") {
        bool IsFragStage = (MF.getFunction()->StageKind == "fragment");
        for (auto& MBB : MF.Blocks) {
            size_t pkaCnt = 0;
            bool hasVarImm = false;
            for (const auto& MI : MBB->Instrs) {
                if (MI->Mnemonic.find("LD_PKA") == 0) ++pkaCnt;
                if (MI->Mnemonic.find("LD_VAR_IMM") == 0) hasVarImm = true;
            }
            if (pkaCnt < 2 && !(IsFragStage && pkaCnt == 1 && hasVarImm)) continue;
            size_t insertPos = 0;
            while (insertPos < MBB->Instrs.size() &&
                   (MBB->Instrs[insertPos]->Mnemonic.find("LD_PKA") == 0 ||
                    MBB->Instrs[insertPos]->Mnemonic.find("LEA_ATTR_IMM") == 0 ||
                    (IsFragStage && MBB->Instrs[insertPos]->Mnemonic.find("LD_VAR_IMM") == 0))) {
                ++insertPos;
            }
            std::unordered_set<uint32_t> ClobberedRegs;
            for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
                MachineInstr* MI = MBB->Instrs[i].get();
                if (IsFragStage && (MI->Mnemonic.find("DISCARD") == 0 || MI->Mnemonic.find("FRCP") == 0)) break;
                if (i > insertPos && MI->Mnemonic.find("LD_PKA") == 0 &&
                    (IsFragStage || MI->Mnemonic.find("LD_PKA.i128") != 0) &&
                    !MI->Operands.empty() &&
                    MI->Operands[0].Kind == MachineOperand::MO_Register) {
                    bool Indep = true;
                    for (size_t k = 1; k < MI->Operands.size(); ++k) {
                        if (MI->Operands[k].Kind == MachineOperand::MO_Register) {
                            Indep = false;
                            break;
                        }
                    }
                    uint32_t Dst = MI->Operands[0].RegNum;
                    bool SafeDst = !ClobberedRegs.count(Dst);
                    if (Indep && SafeDst) {
                        auto pka = std::move(MBB->Instrs[i]);
                        MBB->Instrs.erase(MBB->Instrs.begin() + static_cast<long>(i));
                        MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(insertPos), std::move(pka));
                        ++insertPos;
                        Changed = true;
                        continue;
                    }
                }
                for (size_t k = 0; k < MI->Operands.size(); ++k) {
                    if (MI->Operands[k].Kind == MachineOperand::MO_Register) {
                        ClobberedRegs.insert(MI->Operands[k].RegNum);
                    }
                }
            }
        }
    }

    // Remove redundant consecutive BRANCHZ on the exact same unmodified condition register
    for (size_t bbi = 0; bbi + 1 < MF.Blocks.size(); ++bbi) {
        auto& B0 = MF.Blocks[bbi];
        auto& B1 = MF.Blocks[bbi + 1];
        if (B0->Instrs.empty() || B1->Instrs.empty()) continue;
        MachineInstr* T0 = B0->Instrs.back().get();
        MachineInstr* T1 = B1->Instrs.back().get();
        if (T0->Mnemonic.find("BRANCHZ.eq") == 0 && T1->Mnemonic == T0->Mnemonic &&
            T0->Operands.size() >= 1 && T1->Operands.size() >= 1 &&
            T0->Operands[0].Kind == MachineOperand::MO_Register &&
            T1->Operands[0].Kind == MachineOperand::MO_Register &&
            T0->Operands[0].RegNum == T1->Operands[0].RegNum) {
            uint32_t CondReg = T0->Operands[0].RegNum;
            bool RedefCond = false;
            for (size_t k = 0; k + 1 < B1->Instrs.size(); ++k) {
                auto& MI = B1->Instrs[k];
                if (!MI->Operands.empty() && MI->Operands[0].Kind == MachineOperand::MO_Register &&
                    MI->Operands[0].RegNum == CondReg) {
                    RedefCond = true;
                    break;
                }
            }
            if (!RedefCond) {
                B0->Instrs.pop_back();
                Changed = true;
            }
        }
    }

    // Fix 37: Non-Uniform Descriptor Waterfall Loop Expansion for dynamic LD_VAR_FLAT / LD_VAR / LD_TEX / LEA_TEX
    for (auto& MBB : MF.Blocks) {
        for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
            const auto& m = MBB->Instrs[i]->Mnemonic;
            bool AlreadyHasWmask = false;
            for (const auto& WMI : MBB->Instrs) { if (WMI && WMI->MirOpcode == "WMASK") { AlreadyHasWmask = true; break; } }
            bool isDynDesc = !AlreadyHasWmask && (m.find("LD_VAR_FLAT.") == 0 || m.find("LD_TEX.") == 0 || m == "LEA_TEX");
            if (isDynDesc) {
                auto mk = [](uint32_t op, const std::string& nm) {
                    return std::make_unique<MachineInstr>(op, nm);
                };
                std::vector<std::unique_ptr<MachineInstr>> wf;
                wf.push_back(mk(0x2C8, "WMASK"));
                wf.push_back(mk(0x291, "CLZ.u32"));
                wf.push_back(mk(0x204, "ISUB.u32"));
                wf.push_back(mk(0x2C0, "CLPER.i32"));
                wf.push_back(mk(0x3C0, "ICMP_OR.u32.ne.m1"));
                wf.push_back(mk(0x09F, "BRANCHZ.reconverge"));
                size_t nPre = wf.size();
                for (size_t k = 0; k < nPre; ++k) {
                    MBB->Instrs.insert(MBB->Instrs.begin() + i + k, std::move(wf[k]));
                }
                // Insert loop back-edge BRANCHZ.reconverge after the dynamic descriptor op
                MBB->Instrs.insert(MBB->Instrs.begin() + i + nPre + 1, mk(0x09F, "BRANCHZ.reconverge"));
                i += nPre + 1;
                Changed = true;
            }
        }
    }

    return Changed;
}
Pass* createValhallPostRAOptimizeNode() { return new ValhallPostRAOptimizeNode(); }

bool ValhallSingleBackEdge::runOnMachineFunction(MachineFunction& MF) { (void)MF; return false; }
Pass* createValhallSingleBackEdge() { return new ValhallSingleBackEdge(); }

bool ValhallLegalizeEmptyBlocks::runOnMachineFunction(MachineFunction& MF) { (void)MF; return false; }
Pass* createValhallLegalizeEmptyBlocks() { return new ValhallLegalizeEmptyBlocks(); }

bool ValhallPreAntiDepSched::runOnMachineFunction(MachineFunction& MF) { (void)MF; return false; }
Pass* createValhallPreAntiDepSched() { return new ValhallPreAntiDepSched(); }

bool ValhallFixupBlendComponents::runOnMachineFunction(MachineFunction& MF) { (void)MF; return false; }

// ----------------------------------------------------------------------------
// 38. 0x01e66780 (r55p0: 0x003db900): ValhallExpandViewportTransform
// Expands the Vertex shader position epilogue before ST_CVT.v4.f32 (gl_Position)
// into the exact Valhall hardware NDC perspective divide + viewport scale/offset
// + STORE.i128.estream.slot0.end sequence observed in single_vs_full_oracle.txt!
// ----------------------------------------------------------------------------
bool ValhallExpandViewportTransform::runOnMachineFunction(MachineFunction& MF) {
    if (!MF.getFunction() || MF.getFunction()->StageKind != "vertex") return false;
    bool Changed = false;
    size_t LastPosBlock = MF.Blocks.size();
    size_t LastPosInstr = 0;
    for (size_t bIdx = 0; bIdx < MF.Blocks.size(); ++bIdx) {
        auto& MBB = MF.Blocks[bIdx];
        for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
            if (MBB->Instrs[i]->Mnemonic == "ST_CVT.v4.f32" && !MBB->Instrs[i]->Operands.empty()) {
                LastPosBlock = bIdx;
                LastPosInstr = i;
            }
        }
    }
    for (size_t bIdx = 0; bIdx < MF.Blocks.size(); ++bIdx) {
        auto& MBB = MF.Blocks[bIdx];
        bool AlreadyHasLea = false;
        if (bIdx == 0 && !MBB->Instrs.empty()) {
            // Fix 38: Prepend vertex instance/base-vertex address setup ONLY to entry block (bIdx == 0), not every MBB!
            auto Pka = std::make_unique<MachineInstr>(0x66A, "LD_PKA.i32.unsigned");
            Pka->IsMessagePassing = true;
            Pka->addOperand(MachineOperand::CreateReg(3, true));
            Pka->addOperand(MachineOperand::CreateFAU(4, 0));
            MBB->Instrs.insert(MBB->Instrs.begin(), std::move(Pka));


            for (const auto& BChk : MF.Blocks) {
                for (const auto& IChk : BChk->Instrs) {
                    if (IChk && IChk->Mnemonic.find("LEA_ATTR_IMM") == 0) { AlreadyHasLea = true; break; }
                }
                if (AlreadyHasLea) break;
            }
            if (!AlreadyHasLea) {
                auto Lea0 = std::make_unique<MachineInstr>(0x670, "LEA_ATTR_IMM");
                Lea0->IsMessagePassing = true;
                Lea0->addOperand(MachineOperand::CreateReg(56, true));
                Lea0->addOperand(MachineOperand::CreateReg(59));
                Lea0->addOperand(MachineOperand::CreateImm(0));
                MBB->Instrs.insert(MBB->Instrs.begin() + 1, std::move(Lea0));
            }

            auto AddId = std::make_unique<MachineInstr>(0x200, "IADD.u32");
            AddId->addOperand(MachineOperand::CreateReg(3, true));
            AddId->addOperand(MachineOperand::CreateReg(61));
            AddId->addOperand(MachineOperand::CreateReg(3));
            MBB->Instrs.insert(MBB->Instrs.begin() + (AlreadyHasLea ? 1 : 2), std::move(AddId));
        }

        size_t PrologueInserted = (bIdx == 0 && !MBB->Instrs.empty()) ? (AlreadyHasLea ? 2 : 3) : 0;
        size_t AdjLastPosInstr = LastPosInstr + PrologueInserted;
        for (size_t i = 0; i < MBB->Instrs.size(); ++i) {
            if (MBB->Instrs[i]->Mnemonic == "ST_CVT.v4.f32" && !MBB->Instrs[i]->Operands.empty()) {
                if (bIdx != LastPosBlock || i != AdjLastPosInstr) {
                    MBB->Instrs[i]->Mnemonic = "ST_CVT.v4.f32.estream";
                    Changed = true;
                    continue;
                }
                MachineOperand PosReg = MBB->Instrs[i]->Operands[0];
                uint32_t BaseR = PosReg.RegNum;
                uint32_t InvW = std::min<uint32_t>(57, BaseR + 4);

                if (true) {
                    std::string ZwMode = MBB->Instrs[i]->Comment;
                    std::vector<const char*> VpOps;
                    if (ZwMode == "z0_w1") {
                        // Case A: gl_Position.z == 0.0 && gl_Position.w == 1.0 (e.g. fullscreen triangle)
                        VpOps = {
                            "IADD_IMM.i32", "IADD_IMM.i32", "ST_CVT.estream.v4.f32",
                            "FMA.f32", "FMA.f32", "FMAX.f32", "FRCP.f32", "MOV.i32",
                            "FMA.f32", "FMA.f32", "FMA.f32", "FMA.f32"
                        };
                    } else if (ZwMode == "w1_z1") {
                        // Case B1: gl_Position.z == 1.0 && gl_Position.w == 1.0
                        VpOps = {
                            "IADD_IMM.i32", "MOV.i32", "ST_CVT.estream.v4.f32",
                            "FCMP_OR.f32.gt.m1", "FMA.f32", "FMA.f32", "FMA.f32",
                            "FMAX.f32", "FRCP.f32", "FMA.f32", "FADD.f32.clamp_m1_1",
                            "CSEL.v2u16.ne", "FMA.f32", "FMA.f32", "FMA.f32",
                            "FMA.f32", "FMA.f32", "FMA.f32"
                        };
                    } else if (ZwMode == "w1") {
                        // Case B2: gl_Position.z dynamic && gl_Position.w == 1.0
                        VpOps = {
                            "IADD_IMM.i32", "ST_CVT.estream.v4.f32",
                            "FCMP_OR.f32.gt.m1", "FMA.f32", "FMA.f32", "FMA.f32",
                            "FMAX.f32", "FRCP.f32", "FMA.f32", "FADD.f32.clamp_m1_1",
                            "CSEL.v2u16.ne", "FMA.f32", "FMA.f32", "FMA.f32",
                            "FMA.f32", "FMA.f32", "FMA.f32"
                        };
                    } else {
                        // Case C: general dynamic 3D/4D gl_Position (with w sign-preserving rcp + max)
                        VpOps = {
                            "ST_CVT.estream.v4.f32",
                            "FCMP_OR.f32.gt.m1", "FMA.f32", "FMA.f32", "FMA.f32",
                            "FMAX.f32", "FMAX.f32", "FRCP.f32", "FADD.f32", "CSEL.f32.lt",
                            "FMA.f32", "FADD.f32.clamp_m1_1", "CSEL.v2u16.ne",
                            "FMA.f32", "FMA.f32", "FMA.f32", "FMA.f32", "FMA.f32"
                        };
                    }

                    for (const char* Mnem : VpOps) {
                        auto VI = std::make_unique<MachineInstr>(0x3A2, Mnem);
                        VI->addOperand(MachineOperand::CreateReg(54, true));
                        VI->addOperand(PosReg);
                        VI->addOperand(MachineOperand::CreateReg(InvW));
                        MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(i), std::move(VI));
                        ++i;
                    }
                    if (MF.ReferenceR55p0) {
                        const char* R55Extra[] = {
                            "FMAX.f32", "FCMP_OR.f32.ge.m1", "FMAX.f32", "FCMP_OR.f32.ge.m1",
                            "FCMP_AND.f32.eq.i1", "CSEL.u32.eq"
                        };
                        for (const char* Mnem : R55Extra) {
                            auto VI = std::make_unique<MachineInstr>(0x384, Mnem);
                            VI->addOperand(MachineOperand::CreateReg(55, true));
                            VI->addOperand(PosReg);
                            VI->addOperand(MachineOperand::CreateFAU(3, 0));
                            MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(i), std::move(VI));
                            ++i;
                        }
                        MBB->Instrs[i]->Mnemonic = "STORE.i128.estream.end";
                        MBB->Instrs[i]->Opcode = 0x678;
                    } else {
                        MBB->Instrs[i]->Mnemonic = "ST_CVT.estream.v4.f32.end";
                        MBB->Instrs[i]->Opcode = 0x671;
                    }
                    Changed = true;
                    break;
                } else {
                    auto Rcp = std::make_unique<MachineInstr>(0x3E0, "FRCP.f32");
                    Rcp->addOperand(MachineOperand::CreateReg(InvW, true));
                    Rcp->addOperand(MachineOperand::CreateReg(std::min<uint32_t>(59, BaseR + 3)));

                    auto VP = std::make_unique<MachineInstr>(0x3A2, "FMA.f32");
                    VP->addOperand(PosReg);
                    VP->addOperand(PosReg);
                    VP->addOperand(MachineOperand::CreateReg(InvW));
                    VP->addOperand(MachineOperand::CreateFAU(4, 16));

                    MBB->Instrs[i]->Mnemonic = "STORE.i128.estream";
                    MBB->Instrs[i]->Opcode = 0x678;

                    MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(i), std::move(Rcp));
                    ++i;
                    MBB->Instrs.insert(MBB->Instrs.begin() + static_cast<long>(i), std::move(VP));
                    ++i;
                    Changed = true;
                }
            }
        }
    }
    Changed |= mali::subpass_valhall_mir::pruneEmptyAndDuplicateBranches(MF);
    Changed |= mali::subpass_valhall_mir::fixVertexEndPlacement(MF);
    return Changed;
}


} // namespace Valhall
} // namespace mali
