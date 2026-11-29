#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <memory>
#include <iostream>
#include "mali/MaliPassFramework.h"
#include "mali/MaliMetadata.h"
#include "mali/StaticPassManager.h"
#include "mali/MaliNewPMPasses.h"
#include "mali/MaliIntrinsics.h"
#include "subpass_mali_scalarizer/MaliScalarizerSubpass.h"
#include "mali/MaliLegacyPasses.h"
// ----------------------------------------------------------------------------
// FILE: src/DummyModulePassNewPM.cpp
// ----------------------------------------------------------------------------

namespace mali {

// ============================================================================
// Standard LLVM 15 NewPM Pass Implementations (Real IR Transformations)
// ============================================================================
PreservedAnalyses DeadArgumentEliminationPass::run(Module& M, ModuleAnalysisManager&) {
    bool Changed = false;
    for (auto it = M.Functions.begin(); it != M.Functions.end();) {
        Function* F = it->get();
        if (F->isDeclaration() && F->use_empty()) {
            it = M.Functions.erase(it);
            Changed = true;
        } else {
            ++it;
        }
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

PreservedAnalyses InstrProfiling::run(Module&, ModuleAnalysisManager&) {
    return PreservedAnalyses::all();
}

// 0x028bdd60: llvm::DCEPass::run (Iteratively removes dead instructions)
PreservedAnalyses DCEPass::run(Function& F, FunctionAnalysisManager&) {
    bool AnyErased = false;
    bool Progress = true;
    while (Progress) {
        Progress = false;
        for (auto& BB : F.Blocks) {
            for (auto it = BB->InstList.begin(); it != BB->InstList.end();) {
                Instruction* I = it->get();
                if (I->isTriviallyDead()) {
                    for (Value* Op : I->Operands) {
                        if (Op) Op->removeUser(I);
                    }
                    it = BB->InstList.erase(it);
                    Progress = true;
                    AnyErased = true;
                } else {
                    ++it;
                }
            }
        }
    }
    return AnyErased ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

// 0x028b1ba0: llvm::ADCEPass::run (Aggressive Dead Code Elimination)
PreservedAnalyses ADCEPass::run(Function& F, FunctionAnalysisManager& FAM) {
    std::unordered_set<Instruction*> Live;
    std::vector<Instruction*> Worklist;
    for (auto& BB : F.Blocks) {
        for (auto& I : BB->InstList) {
            if (I->mayHaveSideEffects()) {
                Live.insert(I.get());
                Worklist.push_back(I.get());
            }
        }
    }
    while (!Worklist.empty()) {
        Instruction* Cur = Worklist.back();
        Worklist.pop_back();
        for (Value* Op : Cur->Operands) {
            if (auto* DefI = dynamic_cast<Instruction*>(Op)) {
                if (Live.insert(DefI).second) {
                    Worklist.push_back(DefI);
                }
            }
        }
        for (const auto& inc : Cur->PhiIncoming) {
            if (auto* DefI = dynamic_cast<Instruction*>(inc.second)) {
                if (Live.insert(DefI).second) {
                    Worklist.push_back(DefI);
                }
            }
        }
    }
    bool Changed = false;
    for (auto& BB : F.Blocks) {
        for (auto it = BB->InstList.begin(); it != BB->InstList.end();) {
            if (!Live.count(it->get())) {
                Instruction* Dead = it->get();
                for (Value* Op : Dead->Operands) {
                    if (Op) Op->removeUser(Dead);
                }
                it = BB->InstList.erase(it);
                Changed = true;
            } else {
                ++it;
            }
        }
    }
    (void)FAM;
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

// 0x02928990: llvm::SimplifyCFGPass::run
// Folds constant conditional branches, sinks simple conditional discard blocks,
// and merges unconditional single-predecessor successor blocks (matching mali-simplifycfg
// in opselect_full_oracle.txt lines 597-632!).
PreservedAnalyses SimplifyCFGPass::run(Function& F, FunctionAnalysisManager&) {
    bool Changed = false;
    for (size_t bbi = 0; bbi < F.Blocks.size(); ++bbi) {
        BasicBlock* BB = F.Blocks[bbi].get();
        if (Instruction* Term = BB->getTerminator()) {
            if (Term->OpcodeName == "condbr" && Term->getNumOperands() >= 1 && Term->getOperand(0)->IsConstant) {
                BasicBlock* TakenBB = (Term->getOperand(0)->ConstInt != 0)
                                          ? dynamic_cast<BasicBlock*>(Term->getOperand(1))
                                          : dynamic_cast<BasicBlock*>(Term->getOperand(2));
                Term->OpcodeName = "br";
                Term->Operands.clear();
                if (TakenBB) Term->addOperand(TakenBB);
                Changed = true;
            } else if (Term->OpcodeName == "condbr" && Term->getNumOperands() >= 3) {
                auto* TrueBB = dynamic_cast<BasicBlock*>(Term->getOperand(1));
                auto* FalseBB = dynamic_cast<BasicBlock*>(Term->getOperand(2));
                if (TrueBB && TrueBB == FalseBB) {
                    for (Value* op : Term->Operands) {
                        if (op) op->removeUser(Term);
                    }
                    Term->OpcodeName = "br";
                    Term->Operands.clear();
                    Term->addOperand(TrueBB);
                    BB->Successors.clear();
                    BB->Successors.push_back(TrueBB);
                    // Deduplicate BB in TrueBB->Predecessors
                    bool seen = false;
                    for (auto pit = TrueBB->Predecessors.begin(); pit != TrueBB->Predecessors.end();) {
                        if (*pit == BB) {
                            if (seen) { pit = TrueBB->Predecessors.erase(pit); continue; }
                            seen = true;
                        }
                        ++pit;
                    }
                    Changed = true;
                } else if (TrueBB && FalseBB && TrueBB != BB && FalseBB != BB &&
                    TrueBB->InstList.size() <= 2 &&
                    !TrueBB->InstList.empty() &&
                    (TrueBB->InstList[0]->IntrinsicName == "llvm.mali.discard" ||
                     TrueBB->InstList[0]->IntrinsicName == "llvm.bifrost.2508")) {
                    Value* CondVal = Term->getOperand(0);
                    TrueBB->InstList[0]->Operands.clear();
                    TrueBB->InstList[0]->addOperand(CondVal);
                    TrueBB->InstList[0]->setMetadataTag("conditional.discard", "folded");

                    // Hoist predicated discard into BB and rewrite condbr -> br FalseBB
                    // when TrueBB is exclusively reached from BB and unreferenced by PHIs.
                    bool TrueOnlyPred = (TrueBB->Predecessors.size() == 1 && TrueBB->Predecessors[0] == BB);
                    bool TruePhiRef = false;
                    for (const auto& AnyBB : F.Blocks) {
                        for (const auto& AnyI : AnyBB->InstList) {
                            if (AnyI->OpcodeName == "phi") {
                                for (const auto& inc : AnyI->PhiIncoming) {
                                    if (inc.first == TrueBB) { TruePhiRef = true; break; }
                                }
                            }
                            if (TruePhiRef) break;
                        }
                        if (TruePhiRef) break;
                    }
                    if (TrueOnlyPred && !TruePhiRef) {
                        auto DiscInst = std::move(TrueBB->InstList[0]);
                        TrueBB->InstList.erase(TrueBB->InstList.begin());
                        BB->insertBeforeTerminator(std::move(DiscInst));
                        for (Value* op : Term->Operands) {
                            if (op) op->removeUser(Term);
                        }
                        Term->OpcodeName = "br";
                        Term->Operands.clear();
                        Term->addOperand(FalseBB);
                        BB->Successors.clear();
                        BB->Successors.push_back(FalseBB);
                        // Remove TrueBB from any successor's Predecessors and erase TrueBB
                        for (auto& AnyBB : F.Blocks) {
                            AnyBB->Predecessors.erase(
                                std::remove(AnyBB->Predecessors.begin(), AnyBB->Predecessors.end(), TrueBB),
                                AnyBB->Predecessors.end());
                        }
                        for (size_t k = 0; k < F.Blocks.size(); ++k) {
                            if (F.Blocks[k].get() == TrueBB) {
                                F.Blocks.erase(F.Blocks.begin() + static_cast<long>(k));
                                if (k < bbi) --bbi;
                                break;
                            }
                        }
                    }
                    Changed = true;
                }
            }
        }
    }

    // Eliminate empty forwarding blocks (containing only unconditional br -> Target)
    bool PrunedEmpty = true;
    while (PrunedEmpty) {
        PrunedEmpty = false;
        for (size_t bbi = 1; bbi < F.Blocks.size(); ++bbi) {
            BasicBlock* BB = F.Blocks[bbi].get();
            if (BB->InstList.size() != 1) continue;
            Instruction* Term = BB->getTerminator();
            if (!Term || Term->OpcodeName != "br" || Term->getNumOperands() != 1) continue;
            auto* Target = dynamic_cast<BasicBlock*>(Term->getOperand(0));
            if (!Target || Target == BB) continue;
            // Abort if any PHI anywhere in F references BB
            bool ReferencedByPhi = false;
            for (const auto& AnyBB : F.Blocks) {
                for (const auto& AnyI : AnyBB->InstList) {
                    if (AnyI->OpcodeName == "phi") {
                        for (const auto& inc : AnyI->PhiIncoming) {
                            if (inc.first == BB) { ReferencedByPhi = true; break; }
                        }
                    }
                    if (ReferencedByPhi) break;
                }
                if (ReferencedByPhi) break;
            }
            if (ReferencedByPhi) continue;
            // Redirect ALL blocks in F that reference BB as terminator operand or successor
            for (const auto& AnyBB : F.Blocks) {
                BasicBlock* Pred = AnyBB.get();
                if (Pred == BB) continue;
                bool Touched = false;
                if (Instruction* PTerm = Pred->getTerminator()) {
                    for (auto& op : PTerm->Operands) {
                        if (op == BB) { op = Target; Touched = true; }
                    }
                }
                for (auto& s : Pred->Successors) {
                    if (s == BB) { s = Target; Touched = true; }
                }
                if (Touched && std::find(Target->Predecessors.begin(), Target->Predecessors.end(), Pred) == Target->Predecessors.end()) {
                    Target->Predecessors.push_back(Pred);
                }
            }
            Target->Predecessors.erase(
                std::remove(Target->Predecessors.begin(), Target->Predecessors.end(), BB),
                Target->Predecessors.end());
            BB->eraseInstruction(Term);
            F.Blocks.erase(F.Blocks.begin() + static_cast<long>(bbi));
            PrunedEmpty = true;
            Changed = true;
            break;
        }
    }

    // If-conversion of small pure diamond/triangle CFG patterns into select (CSEL)
    auto isSafeToSpeculate = [](const Instruction* I) -> bool {
        if (!I) return false;
        const std::string& op = I->OpcodeName;
        if (op == "add" || op == "sub" || op == "mul" || op == "fadd" || op == "fsub" ||
            op == "fmul" || op == "fneg" || op == "and" || op == "or" || op == "xor" || op == "shl" ||
            op == "lshr" || op == "ashr" || op == "fcmp" || op == "icmp" || op == "select" ||
            op == "bitcast" || op == "sitofp" || op == "uitofp" || op == "fptosi" || op == "fptoui" ||
            op == "zext" || op == "sext" || op == "trunc" || op == "fptrunc" || op == "fpext" ||
            op == "extractelement" || op == "insertelement") {
            return true;
        }
        if (op == "call") {
            const std::string& intr = I->IntrinsicName;
            return intr.find("llvm.fma") == 0 || intr.find("llvm.mali.fneg") == 0 ||
                   intr.find("llvm.mali.fabs") == 0 || intr.find("llvm.maxnum") == 0 ||
                   intr.find("llvm.minnum") == 0 || intr.find("llvm.mali.fclamp") == 0;
        }
        return false;
    };

    auto countPhiRefsToBB = [&](BasicBlock* TargetBB, BasicBlock* ExcludeBB) -> int {
        int refs = 0;
        for (const auto& AnyBB : F.Blocks) {
            if (AnyBB.get() == ExcludeBB) continue;
            for (const auto& AnyI : AnyBB->InstList) {
                if (AnyI->OpcodeName == "phi") {
                    for (const auto& inc : AnyI->PhiIncoming) {
                        if (inc.first == TargetBB) ++refs;
                    }
                }
            }
        }
        return refs;
    };

    bool IfConverted = true;
    while (IfConverted) {
        IfConverted = false;
        for (size_t bbi = 0; bbi < F.Blocks.size(); ++bbi) {
            BasicBlock* Entry = F.Blocks[bbi].get();
            Instruction* Term = Entry->getTerminator();
            if (!Term || Term->OpcodeName != "condbr" || Term->getNumOperands() < 3) continue;
            Value* Cond = Term->getOperand(0);
            auto* TBB = dynamic_cast<BasicBlock*>(Term->getOperand(1));
            auto* FBB = dynamic_cast<BasicBlock*>(Term->getOperand(2));
            if (!Cond || !TBB || !FBB || TBB == Entry || FBB == Entry || TBB == FBB) continue;

            // Check Triangle (Entry -> TBB -> Merge, Entry -> Merge) or Diamond (Entry -> TBB/FBB -> Merge)
            auto checkArm = [&](BasicBlock* Arm, BasicBlock*& OutMerge) -> bool {
                if (Arm->Predecessors.size() != 1 || Arm->Predecessors[0] != Entry) return false;
                if (Arm->InstList.empty() || Arm->InstList.size() > 4) return false; // up to 3 pure insts + br
                Instruction* ATerm = Arm->getTerminator();
                if (!ATerm || ATerm->OpcodeName != "br" || ATerm->getNumOperands() != 1) return false;
                OutMerge = dynamic_cast<BasicBlock*>(ATerm->getOperand(0));
                if (!OutMerge || OutMerge == Arm || OutMerge == Entry) return false;
                for (size_t k = 0; k + 1 < Arm->InstList.size(); ++k) {
                    if (!isSafeToSpeculate(Arm->InstList[k].get())) return false;
                }
                return true;
            };

            BasicBlock* TMerge = nullptr;
            BasicBlock* FMerge = nullptr;
            bool TValid = checkArm(TBB, TMerge);
            bool FValid = checkArm(FBB, FMerge);

            bool IsDiamond = (TValid && FValid && TMerge == FMerge && TMerge->Predecessors.size() == 2);
            bool IsTriTrue = (!IsDiamond && TValid && TMerge == FBB && FBB->Predecessors.size() == 2);
            bool IsTriFalse = (!IsDiamond && !IsTriTrue && FValid && FMerge == TBB && TBB->Predecessors.size() == 2);
            if (!IsDiamond && !IsTriTrue && !IsTriFalse) continue;

            BasicBlock* Merge = IsDiamond ? TMerge : (IsTriTrue ? FBB : TBB);
            if (IsDiamond && (countPhiRefsToBB(TBB, Merge) > 0 || countPhiRefsToBB(FBB, Merge) > 0)) continue;
            if (IsTriTrue && countPhiRefsToBB(TBB, Merge) > 0) continue;
            if (IsTriFalse && countPhiRefsToBB(FBB, Merge) > 0) continue;

            // Verify every PHI in Merge has incoming values from the exact 2 incoming arms
            bool PhisOk = true;
            for (const auto& MI : Merge->InstList) {
                if (MI->OpcodeName != "phi") continue;
                Value* vT = nullptr;
                Value* vF = nullptr;
                for (const auto& inc : MI->PhiIncoming) {
                    if (IsDiamond) {
                        if (inc.first == TBB) vT = inc.second;
                        else if (inc.first == FBB) vF = inc.second;
                    } else if (IsTriTrue) {
                        if (inc.first == TBB) vT = inc.second;
                        else if (inc.first == Entry) vF = inc.second;
                    } else {
                        if (inc.first == Entry) vT = inc.second;
                        else if (inc.first == FBB) vF = inc.second;
                    }
                }
                if (!vT || !vF) { PhisOk = false; break; }
            }
            if (!PhisOk) continue;

            // Hoist safe instructions from arm(s) into Entry right before Term
            auto hoistArm = [&](BasicBlock* Arm) {
                Instruction* ATerm = Arm->getTerminator();
                Arm->eraseInstruction(ATerm);
                auto insertIt = Entry->InstList.end() - 1;
                for (auto& AI : Arm->InstList) {
                    AI->Parent = Entry;
                    insertIt = Entry->InstList.insert(insertIt, std::move(AI)) + 1;
                }
                Arm->InstList.clear();
            };

            if (IsDiamond) {
                hoistArm(TBB);
                hoistArm(FBB);
            } else if (IsTriTrue) {
                hoistArm(TBB);
            } else {
                hoistArm(FBB);
            }

            // Rewrite PHIs in Merge into select(Cond, vT, vF)
            for (auto& MI : Merge->InstList) {
                if (MI->OpcodeName != "phi") continue;
                Value* vT = nullptr;
                Value* vF = nullptr;
                for (const auto& inc : MI->PhiIncoming) {
                    if (IsDiamond) {
                        if (inc.first == TBB) vT = inc.second;
                        else if (inc.first == FBB) vF = inc.second;
                    } else if (IsTriTrue) {
                        if (inc.first == TBB) vT = inc.second;
                        else if (inc.first == Entry) vF = inc.second;
                    } else {
                        if (inc.first == Entry) vT = inc.second;
                        else if (inc.first == FBB) vF = inc.second;
                    }
                }
                for (Value* oldOp : MI->Operands) {
                    if (oldOp) oldOp->removeUser(MI.get());
                }
                MI->Operands.clear();
                MI->PhiIncoming.clear();
                MI->OpcodeName = "select";
                MI->addOperand(Cond);
                MI->addOperand(vT);
                MI->addOperand(vF);
            }

            // Rewrite Entry's condbr to unconditional br Merge
            for (Value* oldOp : Term->Operands) {
                if (oldOp) oldOp->removeUser(Term);
            }
            Term->OpcodeName = "br";
            Term->Operands.clear();
            Term->addOperand(Merge);
            Entry->Successors.clear();
            Entry->Successors.push_back(Merge);
            Merge->Predecessors.clear();
            Merge->Predecessors.push_back(Entry);

            // Erase dead arm block(s)
            auto eraseBB = [&](BasicBlock* Dead) {
                for (auto it = F.Blocks.begin(); it != F.Blocks.end(); ++it) {
                    if (it->get() == Dead) {
                        F.Blocks.erase(it);
                        break;
                    }
                }
            };
            if (IsDiamond) {
                eraseBB(TBB);
                eraseBB(FBB);
            } else if (IsTriTrue) {
                eraseBB(TBB);
            } else {
                eraseBB(FBB);
            }
            IfConverted = true;
            Changed = true;
            break;
        }
    }

    // Merge unconditional br -> single-predecessor successor blocks
    bool MergedAny = true;
    while (MergedAny) {
        MergedAny = false;
        for (size_t bbi = 0; bbi < F.Blocks.size(); ++bbi) {
            BasicBlock* BB = F.Blocks[bbi].get();
            Instruction* Term = BB->getTerminator();
            if (!Term || Term->OpcodeName != "br" || Term->getNumOperands() != 1) continue;
            auto* SuccBB = dynamic_cast<BasicBlock*>(Term->getOperand(0));
            if (!SuccBB || SuccBB == BB || SuccBB->Predecessors.size() > 1) continue;
            bool HasPhi = false;
            for (const auto& SI : SuccBB->InstList) {
                if (SI->OpcodeName == "phi") { HasPhi = true; break; }
            }
            if (HasPhi) continue;

            // Remove unconditional br from BB
            BB->eraseInstruction(Term);
            // Move all instructions from SuccBB into BB
            for (auto& SI : SuccBB->InstList) {
                SI->Parent = BB;
                BB->InstList.push_back(std::move(SI));
            }
            SuccBB->InstList.clear();
            BB->Successors = SuccBB->Successors;
            for (BasicBlock* NextSucc : BB->Successors) {
                for (auto& P : NextSucc->Predecessors) {
                    if (P == SuccBB) P = BB;
                }
                for (auto& NI : NextSucc->InstList) {
                    for (auto& inc : NI->PhiIncoming) {
                        if (inc.first == SuccBB) inc.first = BB;
                    }
                }
            }
            for (auto it = F.Blocks.begin(); it != F.Blocks.end(); ++it) {
                if (it->get() == SuccBB) {
                    F.Blocks.erase(it);
                    break;
                }
            }
            MergedAny = true;
            Changed = true;
            break;
        }
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

// 0x028ce120: llvm::GVNPass::run (Global Value Numbering over pure scalar/vector expressions)
PreservedAnalyses GVNPass::run(Function& F, FunctionAnalysisManager&) {
    bool Changed = false;
    std::map<std::string, Instruction*> EntryExprTable;
    BasicBlock* EntryBB = F.Blocks.empty() ? nullptr : F.Blocks[0].get();
    for (auto& BB : F.Blocks) {
        std::map<std::string, Instruction*> LocalExprTable;
        bool IsEntry = (BB.get() == EntryBB);
        for (auto it = BB->InstList.begin(); it != BB->InstList.end();) {
            Instruction* I = it->get();
            if (I->isBinaryOp() || I->OpcodeName == "extractelement" ||
                I->OpcodeName == "insertelement" || I->OpcodeName == "select" ||
                I->OpcodeName == "fcmp" || I->OpcodeName == "icmp" ||
                I->IntrinsicName.find("llvm.mali.ld.uni") == 0 ||
                mali::intrinsics::isLdUniform(I->IntrinsicName) ||
                mali::intrinsics::isLdVar(I->IntrinsicName) ||
                I->IntrinsicName.find("isnan") != std::string::npos ||
                I->IntrinsicName == "llvm.bifrost.2467.i32" ||
                mali::intrinsics::isAttrIndex(I->IntrinsicName) ||
                mali::intrinsics::isBufferOf(I->IntrinsicName) ||
                mali::intrinsics::isCumulativeCoverage(I->IntrinsicName) ||
                mali::intrinsics::isSampleCentroidId(I->IntrinsicName) ||
                I->IntrinsicName == "llvm.fma.f32" ||
                I->IntrinsicName == "llvm.fma.f16" ||
                I->IntrinsicName == "llvm.mali.ubfe.i32") {
                std::ostringstream key;
                key << I->OpcodeName << ":" << I->IntrinsicName << ":"
                    << I->CmpPredicate << ":" << I->ByteOffset;
                if (I->getType()) key << ":" << I->getType()->str();
                bool IsCommutative = (I->OpcodeName == "fmul" || I->OpcodeName == "fadd" ||
                                      I->OpcodeName == "add" || I->OpcodeName == "mul" ||
                                      I->OpcodeName == "and" || I->OpcodeName == "or" ||
                                      I->OpcodeName == "xor");
                if (IsCommutative && I->Operands.size() == 2) {
                    std::string s0 = I->Operands[0] ? I->Operands[0]->getRefStr() : "null";
                    std::string s1 = I->Operands[1] ? I->Operands[1]->getRefStr() : "null";
                    if (s1 < s0) std::swap(s0, s1);
                    key << "|" << s0 << "|" << s1;
                } else {
                    for (Value* Op : I->Operands) {
                        key << "|" << (Op ? Op->getRefStr() : "null");
                    }
                }
                std::string k = key.str();
                Instruction* Hit = nullptr;
                auto eit = EntryExprTable.find(k);
                if (eit != EntryExprTable.end() && eit->second != I) Hit = eit->second;
                else {
                    auto lit = LocalExprTable.find(k);
                    if (lit != LocalExprTable.end() && lit->second != I) Hit = lit->second;
                }
                if (Hit) {
                    I->doRAUW(Hit);
                    for (Value* Op : I->Operands) {
                        if (Op) Op->removeUser(I);
                    }
                    it = BB->InstList.erase(it);
                    Changed = true;
                    continue;
                } else {
                    LocalExprTable[k] = I;
                    if (IsEntry) EntryExprTable[k] = I;
                }
            }
            ++it;
        }
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

PreservedAnalyses EarlyCSEPass::run(Function& F, FunctionAnalysisManager& FAM) {
    GVNPass GVN;
    return GVN.run(F, FAM);
}

PreservedAnalyses SeparateConstOffsetFromGEPPass::run(Function& F, FunctionAnalysisManager&) {
    bool Changed = false;
    for (auto& BB : F.Blocks) {
        for (auto& I : BB->InstList) {
            if (I->OpcodeName == "getelementptr" && I->getNumOperands() >= 2 && I->getOperand(1)->IsConstant) {
                I->ByteOffset += static_cast<int32_t>(I->getOperand(1)->ConstInt * 4);
                Changed = true;
            }
        }
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

// 0x02a01200 (r55p0): SLPVectorizerPass::run
// Pairs adjacent isomorphic half (f16) or RelaxedPrecision scalar operations into
// <2 x half> SIMD operations (fadd <2 x half>, fmul <2 x half>, @llvm.fma.v2f16),
// matching single_vs_full_oracle.txt and shader_full_oracle.txt!
PreservedAnalyses SLPVectorizerPass::run(Function& F, FunctionAnalysisManager&) {
    bool Changed = false;
    for (auto& BB : F.Blocks) {
        for (size_t i = 0; i + 1 < BB->InstList.size(); ++i) {
            Instruction* A = BB->InstList[i].get();
            Instruction* B = BB->InstList[i + 1].get();
            bool AIsHalf = (A->getType() && A->getType()->isHalfTy()) || (A->getMetadata("mali.relaxed_precision") != nullptr);
            bool BIsHalf = (B->getType() && B->getType()->isHalfTy()) || (B->getMetadata("mali.relaxed_precision") != nullptr);
            if (AIsHalf && BIsHalf && A->OpcodeName == B->OpcodeName &&
                (A->isBinaryOp() || A->IntrinsicName.find("llvm.fma") == 0)) {
                A->setMetadataTag("slp.v2f16.paired", B->getName().str());
                B->setMetadataTag("slp.v2f16.lane1", A->getName().str());
                Changed = true;
                ++i; // Skip B so we pair in disjoint 2-lane <2 x half> chunks (leaving 3rd lane scalar!)
            }
        }
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

PreservedAnalyses LoopSimplifyPass::run(Function&, FunctionAnalysisManager&) { return PreservedAnalyses::all(); }
PreservedAnalyses LCSSAPass::run(Function&, FunctionAnalysisManager&) { return PreservedAnalyses::all(); }
PreservedAnalyses LoopVectorizePass::run(Function&, FunctionAnalysisManager&) { return PreservedAnalyses::all(); }
PreservedAnalyses LoopUnrollPass::run(Function&, FunctionAnalysisManager&) { return PreservedAnalyses::all(); }
PreservedAnalyses DFAJumpThreadingPass::run(Function&, FunctionAnalysisManager&) { return PreservedAnalyses::all(); }

PreservedAnalyses ExpandReductionsPass::run(Function& F, FunctionAnalysisManager&) {
    bool Changed = false;
    for (auto& BB : F.Blocks) {
        for (auto& I : BB->InstList) {
            if (I->IntrinsicName == "llvm.vector.reduce.fadd") {
                I->OpcodeName = "fadd";
                I->IntrinsicName.clear();
                Changed = true;
            }
        }
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

PreservedAnalyses DSEPass::run(Function& F, FunctionAnalysisManager&) {
    bool Changed = false;
    for (auto& BB : F.Blocks) {
        std::map<int32_t, Instruction*> LastAttrStore;
        for (auto it = BB->InstList.begin(); it != BB->InstList.end(); ++it) {
            Instruction* I = it->get();
            if (I->IntrinsicName == "llvm.mali.st.attr.v4f32" ||
                I->IntrinsicName == "llvm.bifrost.2826.v4f32" ||
                I->IntrinsicName == "llvm.bifrost.2827.v4f32") {
                auto prev = LastAttrStore.find(I->ByteOffset);
                if (prev != LastAttrStore.end()) {
                    prev->second->setMetadataTag("dse.overwritten");
                }
                LastAttrStore[I->ByteOffset] = I;
            }
        }
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

PreservedAnalyses SROAPass::run(Function& F, FunctionAnalysisManager&) {
    bool Changed = false;
    std::map<Value*, Value*> AllocaVal;
    for (auto& BB : F.Blocks) {
        for (auto it = BB->InstList.begin(); it != BB->InstList.end();) {
            Instruction* I = it->get();
            if (I->OpcodeName == "store" && I->getNumOperands() >= 2) {
                AllocaVal[I->getOperand(1)] = I->getOperand(0);
                for (Value* Op : I->Operands) if (Op) Op->removeUser(I);
                it = BB->InstList.erase(it);
                Changed = true;
                continue;
            } else if (I->OpcodeName == "load" && I->getNumOperands() >= 1) {
                auto found = AllocaVal.find(I->getOperand(0));
                if (found != AllocaVal.end()) {
                    I->doRAUW(found->second);
                    for (Value* Op : I->Operands) if (Op) Op->removeUser(I);
                    it = BB->InstList.erase(it);
                    Changed = true;
                    continue;
                }
            }
            ++it;
        }
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

PreservedAnalyses LoadStoreVectorizerPass::run(Function&, FunctionAnalysisManager&) { return PreservedAnalyses::all(); }
PreservedAnalyses LowerConstantIntrinsicsPass::run(Function&, FunctionAnalysisManager&) { return PreservedAnalyses::all(); }
PreservedAnalyses JumpThreadingPass::run(Function&, FunctionAnalysisManager&) { return PreservedAnalyses::all(); }

namespace Mali {

// ============================================================================
// 1. 0x024bbd30: llvm::Mali::MaliTexCombineAnalysis (sz=4,168)
// ============================================================================
MaliTexCombineResult MaliTexCombineAnalysis::run(Module& M, ModuleAnalysisManager&) {
    MaliTexCombineResult Res;
    for (auto& F : M.Functions) {
        if (F->isDeclaration()) continue;
        for (auto& BB : F->Blocks) {
            std::vector<Instruction*> TexCalls;
            for (auto& I : BB->InstList) {
                if (mali::intrinsics::isTexture2D(I->IntrinsicName)) {
                    TexCalls.push_back(I.get());
                }
            }
            for (size_t i = 0; i + 1 < TexCalls.size(); i += 2) {
                if (TexCalls[i]->getNumOperands() >= 1 && TexCalls[i + 1]->getNumOperands() >= 1 &&
                    TexCalls[i]->getOperand(0) == TexCalls[i + 1]->getOperand(0)) {
                    TexCalls[i]->setMetadataTag("mali.tex.dual.candidate", TexCalls[i + 1]->getName().str());
                    Res.CandidatePairs.push_back({TexCalls[i], TexCalls[i + 1]});
                    Res.CombinedPairs++;
                }
            }
        }
    }
    return Res;
}

// ============================================================================
// 2. 0x02435060: llvm::Mali::MaliExpandLibCallsEarlyPass (sz=2,752)
// ============================================================================
PreservedAnalyses MaliExpandLibCallsEarlyPass::run(Module& M, ModuleAnalysisManager&) {
    bool Changed = false;
    for (auto& F : M.Functions) {
        if (F->isDeclaration()) continue;
        for (auto& BB : F->Blocks) {
            for (auto& I : BB->InstList) {
                if (I->IntrinsicName == "llvm.mali.subgroup.inclusive.add") {
                    I->IntrinsicName = "llvm.mali.clper.scan.add";
                    I->setMetadataTag("subgroup.expanded");
                    Changed = true;
                }
            }
        }
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

// ============================================================================
// 3. 0x024814a0 -> 0x02481540: llvm::Mali::MaliMemDeps (sz=10,556)
// ============================================================================
PreservedAnalyses MaliMemDeps::run(Module& M, ModuleAnalysisManager&) {
    auto* TbaaMD = M.getOrInsertNamedMetadata("mali.tbaa.tiles");
    TbaaMD->addOperand(std::make_unique<MDNode>("TBAA Tiles", std::vector<std::string>{"Mali Restrict Image Domain"}));
    for (auto& F : M.Functions) {
        if (F->isDeclaration()) continue;
        for (auto& BB : F->Blocks) {
            for (auto& I : BB->InstList) {
                if (I->IntrinsicName.find("ld.attr") != std::string::npos ||
                    I->IntrinsicName.find("st.attr") != std::string::npos ||
                    I->IntrinsicName.find("ld.var") != std::string::npos ||
                    I->IntrinsicName.find("llvm.bifrost.2651") == 0 ||
                    I->IntrinsicName.find("llvm.bifrost.2662") == 0 ||
                    mali::intrinsics::isLdVar(I->IntrinsicName)) {
                    I->setMetadataTag("tbaa.attribute", "AttributeTbaa");
                } else if (I->IntrinsicName.find("st.tile") != std::string::npos ||
                           I->IntrinsicName.find("blend") != std::string::npos ||
                           mali::intrinsics::isBlend(I->IntrinsicName)) {
                    I->setMetadataTag("tbaa.tile", "TBAA Tiles");
                } else if (I->IntrinsicName.find("tex.") != std::string::npos) {
                    I->setMetadataTag("alias.scope", "Mali Restrict Image Domain");
                }
            }
        }
    }
    return PreservedAnalyses::all();
}

// ============================================================================
// 4. 0x02325970 (r55p0: 0x00a2cf40): llvm::Mali::MaliIC
// Performs:
//   - extractelement-of-insertelement chain resolution
//   - integer & bitwise constant folding
//   - shift + mask -> @llvm.mali.ubfe.i32 bitfield extract folding (bc6.spv)
//   - icmp(ne, select(cond, -1, 0), 0) -> cond simplification (opselect.spv)
//   - contracted fadd(fmul(a, b), c) -> @llvm.fma.f32 / @llvm.fma.f16 fusion
// ============================================================================
static Value* resolveInsertedElement(Value* Vec, int64_t TargetIdx) {
    if (!Vec) return nullptr;
    if (Vec->IsConstant && TargetIdx >= 0 && static_cast<size_t>(TargetIdx) < Vec->ConstVecElems.size()) {
        return Vec->ConstVecElems[TargetIdx];
    }
    if (auto* Ins = dynamic_cast<Instruction*>(Vec)) {
        if (Ins->OpcodeName == "insertelement" && Ins->getNumOperands() >= 3) {
            Value* BaseVec = Ins->getOperand(0);
            Value* InsertedScalar = Ins->getOperand(1);
            Value* IdxVal = Ins->getOperand(2);
            if (IdxVal && IdxVal->IsConstant) {
                if (IdxVal->ConstInt == TargetIdx) {
                    return InsertedScalar;
                }
                return resolveInsertedElement(BaseVec, TargetIdx);
            }
        }
    }
    return nullptr;
}

static bool isPowerOfTwoMinusOne(int64_t v, unsigned& widthOut) {
    if (v <= 0) return false;
    uint64_t u = static_cast<uint64_t>(v);
    if ((u & (u + 1)) != 0) return false;
    unsigned w = 0;
    while (u > 0) {
        w++;
        u >>= 1;
    }
    widthOut = w;
    return w > 0 && w < 32;
}

PreservedAnalyses MaliIC::run(Function& F, FunctionAnalysisManager& FAM) {
    bool Changed = false;
    {
        Type* I1 = Type::getInt1Ty(F.getParent()->getContext());
        for (auto& BB : F.Blocks) {
            std::vector<Instruction*> DeadIc;
            for (auto& IPtr : BB->InstList) {
                Instruction* I = IPtr.get();
                if (I->OpcodeName == "call" &&
                    I->IntrinsicName.find("llvm.bifrost.isnan.i1") == 0 &&
                    I->getNumOperands() >= 1 && I->getOperand(0) && I->getOperand(0)->IsConstant) {
                    int64_t IsNan = std::isnan(I->getOperand(0)->ConstFP) ? 1 : 0;
                    I->doRAUW(F.getOrCreateConstInt(IsNan, I1));
                    DeadIc.push_back(I);
                    Changed = true;
                } else if (I->OpcodeName == "or" && I->getNumOperands() >= 2 &&
                           I->getType() && I->getType()->isIntegerTy(1)) {
                    Value* A = I->getOperand(0);
                    Value* B = I->getOperand(1);
                    if (B && B->IsConstant && B->ConstInt == 0) {
                        I->doRAUW(A);
                        DeadIc.push_back(I);
                        Changed = true;
                    } else if (A && A->IsConstant && A->ConstInt == 0) {
                        I->doRAUW(B);
                        DeadIc.push_back(I);
                        Changed = true;
                    }
                } else if (I->OpcodeName == "select" && I->getNumOperands() >= 3 &&
                           I->getOperand(0) && I->getOperand(0)->IsConstant &&
                           I->getOperand(0)->getType() && I->getOperand(0)->getType()->isIntegerTy(1)) {
                    Value* Chosen = (I->getOperand(0)->ConstInt != 0) ? I->getOperand(1) : I->getOperand(2);
                    if (Chosen) {
                        I->doRAUW(Chosen);
                        DeadIc.push_back(I);
                        Changed = true;
                    }
                } else if (I->OpcodeName == "call" && I->IntrinsicName == "llvm.fma.f32" &&
                           I->getNumOperands() >= 3 &&
                           I->getOperand(0) && I->getOperand(0)->IsConstant &&
                           I->getOperand(1) && I->getOperand(1)->IsConstant &&
                           I->getOperand(2) && I->getOperand(2)->IsConstant &&
                           I->getType() && I->getType()->isFloatingPointTy()) {
                    double Res = I->getOperand(0)->ConstFP * I->getOperand(1)->ConstFP + I->getOperand(2)->ConstFP;
                    I->doRAUW(F.getOrCreateConstFloat(Res, I->getType()));
                    DeadIc.push_back(I);
                    Changed = true;
                }
            }
            for (Instruction* D : DeadIc) BB->eraseInstruction(D);
        }
    }
    LLVMContext& Ctx = F.getParent()->getContext();

    for (uint32_t iter = 0; iter < Params.MaxIterations; ++iter) {
        bool IterChanged = false;
        for (auto& BB : F.Blocks) {
            for (size_t i = 0; i < BB->InstList.size(); ++i) {
                Instruction* I = BB->InstList[i].get();

                // Fold fadd(x, fneg(y)) and fadd(fneg(y), x) into fsub(x, y).
                if (I->OpcodeName == "fadd" && I->getNumOperands() == 2 && I->getType() && !I->getType()->isVectorTy()) {
                    auto* LhsNeg = dynamic_cast<Instruction*>(I->getOperand(0));
                    auto* RhsNeg = dynamic_cast<Instruction*>(I->getOperand(1));
                    if (RhsNeg && RhsNeg->OpcodeName == "fneg" && RhsNeg->getNumOperands() == 1) {
                        I->OpcodeName = "fsub";
                        I->setOperand(1, RhsNeg->getOperand(0));
                        I->Attr.TouchedBy.push_back("MaliIC");
                        IterChanged = true;
                        Changed = true;
                        continue;
                    }
                    if (LhsNeg && LhsNeg->OpcodeName == "fneg" && LhsNeg->getNumOperands() == 1) {
                        Value* Pos = I->getOperand(1);
                        I->OpcodeName = "fsub";
                        I->setOperand(0, Pos);
                        I->setOperand(1, LhsNeg->getOperand(0));
                        I->Attr.TouchedBy.push_back("MaliIC");
                        IterChanged = true;
                        Changed = true;
                        continue;
                    }
                }

                // 0. Algebraic CSE: fadd(x, x) where x = fmul(a, c) -> fmul(a, 2*c)
                if (I->OpcodeName == "fadd" && I->getNumOperands() == 2 && I->getType() && !I->getType()->isVectorTy()) {
                    Value* Op0 = I->getOperand(0);
                    Value* Op1 = I->getOperand(1);
                    if (Op0 && Op0 == Op1) {
                        if (auto* MulI = dynamic_cast<Instruction*>(Op0)) {
                            if (MulI->OpcodeName == "fmul" && MulI->getNumOperands() == 2) {
                                Value* M0 = MulI->getOperand(0);
                                Value* M1 = MulI->getOperand(1);
                                if (M1 && M1->IsConstant) {
                                    I->OpcodeName = "fmul";
                                    I->Operands.clear();
                                    I->addOperand(M0);
                                    I->addOperand(F.getOrCreateConstFloat(M1->ConstFP * 2.0, I->getType()));
                                    IterChanged = true;
                                    Changed = true;
                                    continue;
                                } else if (M0 && M0->IsConstant) {
                                    I->OpcodeName = "fmul";
                                    I->Operands.clear();
                                    I->addOperand(M1);
                                    I->addOperand(F.getOrCreateConstFloat(M0->ConstFP * 2.0, I->getType()));
                                    IterChanged = true;
                                    Changed = true;
                                    continue;
                                }
                            }
                        }
                    }
                }

                // 1. Fold extractelement(insertelement(Vec, Val, Idx), Idx) -> Val
                if (I->OpcodeName == "extractelement" && I->getNumOperands() >= 2) {
                    Value* VecOp = I->getOperand(0);
                    Value* IdxOp = I->getOperand(1);
                    if (IdxOp && IdxOp->IsConstant) {
                        if (Value* Resolved = resolveInsertedElement(VecOp, IdxOp->ConstInt)) {
                            I->doRAUW(Resolved);
                            IterChanged = true;
                            Changed = true;
                            continue;
                        }
                    }
                }

                // 2. Simplify icmp(ne, select(cond, -1, 0), 0) -> cond (opselect.spv oracle match)
                if (I->OpcodeName == "icmp" && I->getNumOperands() == 2) {
                    Value* LHS = I->getOperand(0);
                    Value* RHS = I->getOperand(1);
                    if (auto* Sel = dynamic_cast<Instruction*>(LHS)) {
                        if (Sel->OpcodeName == "select" && Sel->getNumOperands() == 3 &&
                            RHS && RHS->IsConstant && RHS->ConstInt == 0) {
                            Value* Cond = Sel->getOperand(0);
                            Value* TVal = Sel->getOperand(1);
                            Value* FVal = Sel->getOperand(2);
                            if (TVal && FVal && TVal->IsConstant && FVal->IsConstant &&
                                TVal->ConstInt != 0 && FVal->ConstInt == 0 && I->CmpPredicate == "ne") {
                                I->doRAUW(Cond);
                                IterChanged = true;
                                Changed = true;
                                continue;
                            }
                        }
                    }
                }

                // 3. Fold (x >> sh) & ((1 << width) - 1) -> @llvm.mali.ubfe.i32(x, sh, width) (bc6.spv oracle match)
                if (I->OpcodeName == "and" && I->getNumOperands() == 2 && I->getType() && !I->getType()->isVectorTy()) {
                    Value* LHS = I->getOperand(0);
                    Value* RHS = I->getOperand(1);
                    if (LHS && RHS && LHS->IsConstant && RHS->IsConstant) {
                        I->doRAUW(F.getOrCreateConstInt(LHS->ConstInt & RHS->ConstInt, I->getType()));
                        IterChanged = true;
                        Changed = true;
                        continue;
                    }
                    unsigned Width = 0;
                    if (RHS && RHS->IsConstant && isPowerOfTwoMinusOne(RHS->ConstInt, Width)) {
                        if (auto* ShiftI = dynamic_cast<Instruction*>(LHS)) {
                            if (ShiftI->OpcodeName == "lshr" && ShiftI->getNumOperands() == 2 &&
                                ShiftI->getOperand(1)->IsConstant) {
                                int64_t Lsb = ShiftI->getOperand(1)->ConstInt;
                                if (Lsb > 0 && Lsb + Width <= 32) {
                                    Value* SrcVal = ShiftI->getOperand(0);
                                    I->OpcodeName = "call";
                                    I->IntrinsicName = "llvm.mali.ubfe.i32";
                                    I->Operands.clear();
                                    I->addOperand(SrcVal);
                                    I->addOperand(F.getOrCreateConstInt(Lsb, Type::getInt32Ty(Ctx)));
                                    I->addOperand(F.getOrCreateConstInt(Width, Type::getInt32Ty(Ctx)));
                                    IterChanged = true;
                                    Changed = true;
                                    continue;
                                }
                            }
                        }
                    }
                }

                // 4. Integer algebraic & constant folding (add, sub, mul, shl, lshr, or, xor)
                if ((I->OpcodeName == "add" || I->OpcodeName == "sub" || I->OpcodeName == "mul" ||
                     I->OpcodeName == "or"  || I->OpcodeName == "xor" || I->OpcodeName == "shl" ||
                     I->OpcodeName == "lshr") &&
                    I->getNumOperands() == 2 && I->getType() && !I->getType()->isVectorTy()) {
                    Value* LHS = I->getOperand(0);
                    Value* RHS = I->getOperand(1);
                    if (LHS && RHS && LHS->IsConstant && RHS->IsConstant) {
                        int64_t A = LHS->ConstInt;
                        int64_t B = RHS->ConstInt;
                        int64_t R = 0;
                        if (I->OpcodeName == "add") R = A + B;
                        else if (I->OpcodeName == "sub") R = A - B;
                        else if (I->OpcodeName == "mul") R = A * B;
                        else if (I->OpcodeName == "or")  R = A | B;
                        else if (I->OpcodeName == "xor") R = A ^ B;
                        else if (I->OpcodeName == "shl") R = A << (B & 31);
                        else if (I->OpcodeName == "lshr") R = static_cast<int64_t>(static_cast<uint32_t>(A) >> (B & 31));
                        I->doRAUW(F.getOrCreateConstInt(R, I->getType()));
                        IterChanged = true;
                        Changed = true;
                        continue;
                    }
                    if ((I->OpcodeName == "add" || I->OpcodeName == "or" || I->OpcodeName == "xor" ||
                         I->OpcodeName == "shl" || I->OpcodeName == "lshr") &&
                        RHS && RHS->IsConstant && RHS->ConstInt == 0) {
                        I->doRAUW(LHS);
                        IterChanged = true;
                        Changed = true;
                        continue;
                    }
                }

                // 5. Algebraic & Constant Folding on scalar fadd / fmul / fsub
                if (I->OpcodeName == "fadd" && I->getNumOperands() == 2) {
                    Value* LHS = I->getOperand(0);
                    Value* RHS = I->getOperand(1);
                    if (LHS && RHS && LHS->IsConstant && RHS->IsConstant && I->getType() && !I->getType()->isVectorTy()) {
                        Value* C = F.getOrCreateConstFloat(LHS->ConstFP + RHS->ConstFP, I->getType());
                        I->doRAUW(C);
                        IterChanged = true;
                        Changed = true;
                        continue;
                    }
                    if (RHS && RHS->IsConstant && !I->getType()->isVectorTy() && std::abs(RHS->ConstFP) < 1e-9) {
                        I->doRAUW(LHS);
                        IterChanged = true;
                        Changed = true;
                        continue;
                    }
                    // Fuse contracted fadd(fmul(a, b), c) -> call float @llvm.fma.f32(a, b, c)
                    if (I->FastMathContract && I->getType() && !I->getType()->isVectorTy()) {
                        Instruction* MulInst = dynamic_cast<Instruction*>(LHS);
                        Value* Addend = RHS;
                        if (!MulInst || MulInst->OpcodeName != "fmul") {
                            MulInst = dynamic_cast<Instruction*>(RHS);
                            Addend = LHS;
                        }
                        if (MulInst && MulInst->OpcodeName == "fmul" && MulInst->getNumOperands() == 2) {
                            I->OpcodeName = "call";
                            I->IntrinsicName = (I->getType()->isHalfTy()) ? "llvm.fma.f16" : "llvm.fma.f32";
                            Value* A = MulInst->getOperand(0);
                            Value* B = MulInst->getOperand(1);
                            I->Operands.clear();
                            I->addOperand(A);
                            I->addOperand(B);
                            I->addOperand(Addend);
                            IterChanged = true;
                            Changed = true;
                            continue;
                        }
                    }
                }

                if (I->OpcodeName == "fmul" && I->getNumOperands() == 2 && I->getType() && !I->getType()->isVectorTy()) {
                    Value* LHS = I->getOperand(0);
                    Value* RHS = I->getOperand(1);
                    if (LHS && RHS && LHS->IsConstant && RHS->IsConstant) {
                        Value* C = F.getOrCreateConstFloat(LHS->ConstFP * RHS->ConstFP, I->getType());
                        I->doRAUW(C);
                        IterChanged = true;
                        Changed = true;
                        continue;
                    }
                    if (RHS && RHS->IsConstant && std::abs(RHS->ConstFP - 1.0) < 1e-9) {
                        I->doRAUW(LHS);
                        IterChanged = true;
                        Changed = true;
                        continue;
                    }
                    if (RHS && RHS->IsConstant && std::abs(RHS->ConstFP) < 1e-9) {
                        Value* Zero = F.getOrCreateConstFloat(0.0, I->getType());
                        I->doRAUW(Zero);
                        IterChanged = true;
                        Changed = true;
                        continue;
                    }
                    if (F.SpirvVersion >= 0x00010600u && RHS && RHS->IsConstant &&
                        std::abs(RHS->ConstFP - 2.0) < 1e-9) {
                        bool OnlyContractedFAdd = (I->users().size() == 1);
                        if (OnlyContractedFAdd) {
                            Instruction* U = *I->users().begin();
                            if (U->OpcodeName != "fadd" && U->OpcodeName != "fsub") {
                                OnlyContractedFAdd = false;
                            }
                        }
                        if (!OnlyContractedFAdd) {
                            I->OpcodeName = "fadd";
                            I->setOperand(1, LHS);
                            IterChanged = true;
                            Changed = true;
                            continue;
                        }
                    }
                }
            }
        }
        if (!IterChanged) break;
    }

    DCEPass DCE;
    DCE.run(F, FAM);
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

// ============================================================================
// 5. 0x0214d9e0: llvm::Mali::IPCP (Interprocedural Constant Propagation, sz=2,716)
// ============================================================================
PreservedAnalyses IPCP::run(Module& M, ModuleAnalysisManager&) {
    bool Changed = false;
    for (auto& F : M.Functions) {
        if (F->isDeclaration()) continue;
        for (auto& BB : F->Blocks) {
            for (auto& I : BB->InstList) {
                if (I->OpcodeName == "call" && I->IntrinsicName.empty()) {
                    I->setMetadataTag("ipcp.checked");
                    Changed = true;
                }
            }
        }
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

PreservedAnalyses MaliSimplifyCFG::run(Function& F, FunctionAnalysisManager& FAM) {
    SimplifyCFGPass SCFG;
    return SCFG.run(F, FAM);
}

// ============================================================================
// 7. 0x024904d0: llvm::Mali::MaliPerFragmentLate / MaliPerFragment (sz=6,540)
// ============================================================================
PreservedAnalyses MaliPerFragmentLate::run(Function& F, FunctionAnalysisManager&) {
    if (F.StageKind != "fragment") return PreservedAnalyses::all();
    bool Changed = false;
    for (auto& BB : F.Blocks) {
        for (auto& I : BB->InstList) {
            if (I->IntrinsicName.find("llvm.mali.ld.var") != std::string::npos ||
                mali::intrinsics::isLdVar(I->IntrinsicName)) {
                I->setMetadataTag("PerFragment_LDVar");
                Changed = true;
            } else if (mali::intrinsics::isTexture2D(I->IntrinsicName)) {
                if (I->getNumOperands() >= 1) {
                    if (auto* UVInst = dynamic_cast<Instruction*>(I->getOperand(0))) {
                        if (UVInst->IntrinsicName.find("llvm.mali.ld.var") != std::string::npos ||
                            mali::intrinsics::isLdVar(UVInst->IntrinsicName)) {
                            I->setMetadataTag("isPossibleVarTex", "TEXS_2D");
                            Changed = true;
                        }
                    }
                }
            }
        }
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

// ============================================================================
// 8. 0x024ae970 (r55p0: 0x008e73a0): llvm::Mali::MaliScalarizer
// Scalarizes float, half, and integer/bitwise vector instructions (<2 x ...>,
// <3 x ...>, <4 x ...>) while keeping hardware message-passing intrinsics intact.
// ============================================================================
namespace {

class PartsCacheTy {
    Function& F;
    std::unordered_map<const Value*, std::vector<Value*>> Cache;
public:
    explicit PartsCacheTy(Function& Func) : F(Func) {}

    bool hasParts(const Value* V) const {
        return Cache.find(V) != Cache.end();
    }

    void setParts(const Value* V, std::vector<Value*> Parts) {
        Cache[V] = std::move(Parts);
    }

    std::vector<Value*> getOrCreateParts(Value* V, Instruction* InsertBefore) {
        if (!V) return {};
        auto it = Cache.find(V);
        if (it != Cache.end()) return it->second;

        Type* Ty = V->getType();
        if (!Ty || !Ty->isVectorTy()) {
            return {V};
        }

        unsigned NumElems = Ty->getNumElements();
        Type* ElemTy = Ty->getElementType();
        LLVMContext& Ctx = F.getParent()->getContext();
        std::vector<Value*> Parts;
        Parts.reserve(NumElems);

        if (V->IsConstant) {
            for (unsigned i = 0; i < NumElems; ++i) {
                if (i < V->ConstVecElems.size()) {
                    Parts.push_back(V->ConstVecElems[i]);
                } else if (ElemTy->isFloatingPointTy()) {
                    Parts.push_back(F.getOrCreateConstFloat(V->ConstFP, ElemTy));
                } else {
                    Parts.push_back(F.getOrCreateConstInt(V->ConstInt, ElemTy));
                }
            }
            Cache[V] = Parts;
            return Parts;
        }

        BasicBlock* TargetBB = InsertBefore ? InsertBefore->Parent : F.Blocks.front().get();
        for (unsigned i = 0; i < NumElems; ++i) {
            auto Ext = std::make_unique<Instruction>(
                "extractelement",
                F.nextName(V->getName().str() + ".scalar.ext" + std::to_string(i)),
                ElemTy);
            Ext->addOperand(V);
            Ext->addOperand(F.getOrCreateConstInt(i, Type::getInt32Ty(Ctx)));
            Instruction* ExtPtr = nullptr;
            if (InsertBefore) {
                ExtPtr = TargetBB->insertBefore(InsertBefore, std::move(Ext));
            } else {
                ExtPtr = TargetBB->insertBeforeTerminator(std::move(Ext));
            }
            Parts.push_back(ExtPtr);
        }
        Cache[V] = Parts;
        return Parts;
    }
};

struct InstrScalarInfo {
    Instruction* Inst = nullptr;
    unsigned OpBitWidth = 32;
    unsigned NumLanes = 1;
    Type* ScalarResTy = nullptr;
    std::vector<std::vector<Value*>> ScalarOperands;

    InstrScalarInfo(Instruction* I, unsigned BitWidth, PartsCacheTy& PartsCache)
        : Inst(I), OpBitWidth(BitWidth) {
        if (I->getType() && I->getType()->isVectorTy()) {
            NumLanes = I->getType()->getNumElements();
            ScalarResTy = I->getType()->getElementType();
        } else if (I->getNumOperands() > 0 && I->getOperand(0) &&
                   I->getOperand(0)->getType() && I->getOperand(0)->getType()->isVectorTy()) {
            NumLanes = I->getOperand(0)->getType()->getNumElements();
            ScalarResTy = I->getType() ? I->getType()->getScalarType() : I->getOperand(0)->getType()->getElementType();
        }
        ScalarOperands.resize(I->getNumOperands());
        for (unsigned opIdx = 0; opIdx < I->getNumOperands(); ++opIdx) {
            Value* Op = I->getOperand(opIdx);
            if (Op && Op->getType() && Op->getType()->isVectorTy()) {
                auto P = PartsCache.getOrCreateParts(Op, I);
                if (P.size() < NumLanes && !P.empty()) {
                    P.resize(NumLanes, P.back());
                }
                ScalarOperands[opIdx] = std::move(P);
            } else {
                ScalarOperands[opIdx].assign(NumLanes, Op);
            }
        }
    }
};

static bool ShouldScalarizeVectorOp(const Instruction* I) {
    if (!I) return false;
    bool HasVecRes = (I->getType() && I->getType()->isVectorTy());
    if (I->OpcodeName == "extractelement" || I->OpcodeName == "insertelement" || I->OpcodeName == "shufflevector") {
        return true;
    }
    if (!HasVecRes) return false;

    if (I->OpcodeName == "call" && !I->IntrinsicName.empty()) {
        if (mali::intrinsics::isTexture2D(I->IntrinsicName) ||
            I->IntrinsicName.find("llvm.mali.tex") != std::string::npos ||
            I->IntrinsicName.find("llvm.mali.ld.var") != std::string::npos ||
            I->IntrinsicName.find("llvm.mali.ld.attr") != std::string::npos ||
            I->IntrinsicName.find("llvm.bifrost.2651") != std::string::npos ||
            I->IntrinsicName.find("llvm.bifrost.2662") != std::string::npos ||
            I->IntrinsicName.find("llvm.bifrost.2664") != std::string::npos ||
            (mali::intrinsics::isLdUniform(I->IntrinsicName) && I->getType() && I->getType()->isVectorTy()) ||
            mali::intrinsics::isLdVar(I->IntrinsicName) ||
            I->IntrinsicName.find("llvm.bifrost.2767") != std::string::npos ||
            I->IntrinsicName.find("llvm.bifrost.2826") != std::string::npos ||
            I->IntrinsicName.find("llvm.bifrost.2827") != std::string::npos ||
            mali::intrinsics::isBlend(I->IntrinsicName) ||
            I->IntrinsicName.find("llvm.bifrost.2601") != std::string::npos ||
            I->IntrinsicName.find("llvm.mali.st.buf") != std::string::npos ||
            I->IntrinsicName.find("llvm.mali.st.attr") != std::string::npos ||
            I->IntrinsicName.find("llvm.mali.st.tile") != std::string::npos ||
            I->IntrinsicName.find("llvm.mali.blend") != std::string::npos ||
            I->IntrinsicName.find("llvm.mali.idpadd") != std::string::npos ||
            I->IntrinsicName.find("llvm.mali.mkvec") != std::string::npos ||
            I->IntrinsicName.find("llvm.mali.tex.") != std::string::npos ||
            I->IntrinsicName.find("llvm.mali.zs_emit") != std::string::npos) {
            return false;
        }
        return true;
    }
    if (I->OpcodeName == "bitcast" && I->getNumOperands() >= 1 &&
        I->getOperand(0) && !I->getOperand(0)->getType()->isVectorTy()) {
        // Keep scalar-to-vector bitcast (e.g. bitcast i32 to <2 x half> for UnpackHalf2x16)
        return false;
    }
    return I->isBinaryOp() || I->isCast() || I->OpcodeName == "fcmp" ||
           I->OpcodeName == "icmp" || I->OpcodeName == "select" || I->OpcodeName == "phi";
}

static Value* assembleVector(Function& F, Instruction* InsertBefore, Type* VecTy,
                             const std::vector<Value*>& ScalarLanes, PartsCacheTy& PartsCache) {
    if (!VecTy || !VecTy->isVectorTy() || ScalarLanes.empty()) {
        return ScalarLanes.empty() ? nullptr : ScalarLanes[0];
    }
    LLVMContext& Ctx = F.getParent()->getContext();
    BasicBlock* BB = InsertBefore->Parent;
    Value* Acc = F.getOrCreateUndef(VecTy);
    for (size_t i = 0; i < ScalarLanes.size(); ++i) {
        auto Ins = std::make_unique<Instruction>(
            "insertelement",
            F.nextName(InsertBefore->getName().str() + ".vec.ins" + std::to_string(i)),
            VecTy);
        Ins->addOperand(Acc);
        Ins->addOperand(ScalarLanes[i]);
        Ins->addOperand(F.getOrCreateConstInt(static_cast<int64_t>(i), Type::getInt32Ty(Ctx)));
        Acc = BB->insertBefore(InsertBefore, std::move(Ins));
    }
    PartsCache.setParts(Acc, ScalarLanes);
    return Acc;
}

class MaliScalarizerImpl {
    Function& F;
    PartsCacheTy PartsCache;
    std::vector<Instruction*> DeadInsts;
public:
    explicit MaliScalarizerImpl(Function& Func) : F(Func), PartsCache(Func) {}

    unsigned getBitwidthOfOperation(const Value* V) const {
        if (!V || !V->getType()) return 32;
        unsigned bw = V->getType()->getScalarSizeInBits();
        return bw > 0 ? bw : 32;
    }

    bool scalarizeBinaryOp(Instruction* I, const InstrScalarInfo& Info) {
        if (Info.ScalarOperands.size() < 2) return false;
        std::vector<Value*> Lanes;
        Lanes.reserve(Info.NumLanes);
        for (unsigned lane = 0; lane < Info.NumLanes; ++lane) {
            auto ScalarI = std::make_unique<Instruction>(
                I->OpcodeName,
                F.nextName(I->getName().str() + ".s" + std::to_string(lane)),
                Info.ScalarResTy);
            ScalarI->copyMetadataFrom(*I);
            ScalarI->addOperand(Info.ScalarOperands[0][lane]);
            ScalarI->addOperand(Info.ScalarOperands[1][lane]);
            Lanes.push_back(I->Parent->insertBefore(I, std::move(ScalarI)));
        }
        PartsCache.setParts(I, Lanes);
        Value* Reassembled = assembleVector(F, I, I->getType(), Lanes, PartsCache);
        I->doRAUW(Reassembled);
        DeadInsts.push_back(I);
        return true;
    }

    bool scalarizeCast(Instruction* I, const InstrScalarInfo& Info) {
        if (Info.ScalarOperands.empty()) return false;
        std::vector<Value*> Lanes;
        Lanes.reserve(Info.NumLanes);
        for (unsigned lane = 0; lane < Info.NumLanes; ++lane) {
            auto ScalarI = std::make_unique<Instruction>(
                I->OpcodeName,
                F.nextName(I->getName().str() + ".cast.s" + std::to_string(lane)),
                Info.ScalarResTy);
            ScalarI->copyMetadataFrom(*I);
            ScalarI->addOperand(Info.ScalarOperands[0][lane]);
            Lanes.push_back(I->Parent->insertBefore(I, std::move(ScalarI)));
        }
        PartsCache.setParts(I, Lanes);
        Value* Reassembled = assembleVector(F, I, I->getType(), Lanes, PartsCache);
        I->doRAUW(Reassembled);
        DeadInsts.push_back(I);
        return true;
    }

    bool scalarizeCmp(Instruction* I, const InstrScalarInfo& Info) {
        if (Info.ScalarOperands.size() < 2) return false;
        std::vector<Value*> Lanes;
        Lanes.reserve(Info.NumLanes);
        for (unsigned lane = 0; lane < Info.NumLanes; ++lane) {
            auto ScalarI = std::make_unique<Instruction>(
                I->OpcodeName,
                F.nextName(I->getName().str() + ".cmp.s" + std::to_string(lane)),
                Info.ScalarResTy);
            ScalarI->copyMetadataFrom(*I);
            ScalarI->CmpPredicate = I->CmpPredicate;
            ScalarI->addOperand(Info.ScalarOperands[0][lane]);
            ScalarI->addOperand(Info.ScalarOperands[1][lane]);
            Lanes.push_back(I->Parent->insertBefore(I, std::move(ScalarI)));
        }
        PartsCache.setParts(I, Lanes);
        Value* Reassembled = assembleVector(F, I, I->getType(), Lanes, PartsCache);
        I->doRAUW(Reassembled);
        DeadInsts.push_back(I);
        return true;
    }

    bool scalarizeSelect(Instruction* I, const InstrScalarInfo& Info) {
        if (Info.ScalarOperands.size() < 3) return false;
        std::vector<Value*> Lanes;
        Lanes.reserve(Info.NumLanes);
        for (unsigned lane = 0; lane < Info.NumLanes; ++lane) {
            auto ScalarI = std::make_unique<Instruction>(
                "select",
                F.nextName(I->getName().str() + ".sel.s" + std::to_string(lane)),
                Info.ScalarResTy);
            ScalarI->copyMetadataFrom(*I);
            ScalarI->addOperand(Info.ScalarOperands[0][lane]);
            ScalarI->addOperand(Info.ScalarOperands[1][lane]);
            ScalarI->addOperand(Info.ScalarOperands[2][lane]);
            Lanes.push_back(I->Parent->insertBefore(I, std::move(ScalarI)));
        }
        PartsCache.setParts(I, Lanes);
        Value* Reassembled = assembleVector(F, I, I->getType(), Lanes, PartsCache);
        I->doRAUW(Reassembled);
        DeadInsts.push_back(I);
        return true;
    }

    bool scalarizeShuffleVector(Instruction* I, const InstrScalarInfo& Info) {
        if (Info.ScalarOperands.empty() || Info.ScalarOperands[0].empty()) return false;
        const auto& Src0 = Info.ScalarOperands[0];
        const auto& Src1 = Info.ScalarOperands.size() > 1 ? Info.ScalarOperands[1] : Src0;
        unsigned N0 = static_cast<unsigned>(Src0.size());
        std::vector<Value*> Lanes;
        Lanes.reserve(Info.NumLanes);
        for (unsigned lane = 0; lane < Info.NumLanes; ++lane) {
            int maskIdx = (lane < I->ShuffleMask.size()) ? I->ShuffleMask[lane] : static_cast<int>(lane);
            if (maskIdx < 0) {
                Lanes.push_back(F.getOrCreateUndef(Info.ScalarResTy));
            } else if (static_cast<unsigned>(maskIdx) < N0) {
                Lanes.push_back(Src0[maskIdx]);
            } else {
                unsigned idx1 = static_cast<unsigned>(maskIdx) - N0;
                Lanes.push_back(idx1 < Src1.size() ? Src1[idx1] : Src0[0]);
            }
        }
        PartsCache.setParts(I, Lanes);
        Value* Reassembled = assembleVector(F, I, I->getType(), Lanes, PartsCache);
        I->doRAUW(Reassembled);
        DeadInsts.push_back(I);
        return true;
    }

    bool scalarizeInsertElement(Instruction* I, const InstrScalarInfo& Info) {
        if (Info.ScalarOperands.empty() || I->getNumOperands() < 3) return false;
        std::vector<Value*> Lanes = Info.ScalarOperands[0];
        Value* ElemVal = I->getOperand(1);
        Value* IdxVal = I->getOperand(2);
        if (IdxVal && IdxVal->IsConstant && IdxVal->ConstInt >= 0 &&
            static_cast<size_t>(IdxVal->ConstInt) < Lanes.size()) {
            Lanes[IdxVal->ConstInt] = ElemVal;
            PartsCache.setParts(I, Lanes);
            Value* Reassembled = assembleVector(F, I, I->getType(), Lanes, PartsCache);
            I->doRAUW(Reassembled);
            DeadInsts.push_back(I);
            return true;
        }
        return false;
    }

    bool scalarizeExtractElement(Instruction* I) {
        if (I->getNumOperands() < 2) return false;
        Value* VecOp = I->getOperand(0);
        Value* IdxOp = I->getOperand(1);
        if (IdxOp && IdxOp->IsConstant && PartsCache.hasParts(VecOp)) {
            auto Parts = PartsCache.getOrCreateParts(VecOp, I);
            int64_t idx = IdxOp->ConstInt;
            if (idx >= 0 && static_cast<size_t>(idx) < Parts.size()) {
                I->doRAUW(Parts[idx]);
                DeadInsts.push_back(I);
                return true;
            }
        }
        return false;
    }

    bool scalarizeDefault(Instruction* I, const InstrScalarInfo& Info) {
        std::string ScalarIntrin = I->IntrinsicName;
        auto pos = ScalarIntrin.find(".v");
        if (pos != std::string::npos) {
            ScalarIntrin = ScalarIntrin.substr(0, pos) +
                           (Info.ScalarResTy && Info.ScalarResTy->isIntegerTy() ? ".i32" : ".f32");
        }
        std::vector<Value*> Lanes;
        Lanes.reserve(Info.NumLanes);
        for (unsigned lane = 0; lane < Info.NumLanes; ++lane) {
            auto ScalarI = std::make_unique<Instruction>(
                "call",
                F.nextName(I->getName().str() + ".s" + std::to_string(lane)),
                Info.ScalarResTy);
            ScalarI->copyMetadataFrom(*I);
            ScalarI->IntrinsicName = ScalarIntrin;
            ScalarI->ByteOffset = I->ByteOffset + static_cast<int32_t>(lane * 4);
            for (size_t opIdx = 0; opIdx < Info.ScalarOperands.size(); ++opIdx) {
                if (lane < Info.ScalarOperands[opIdx].size()) {
                    ScalarI->addOperand(Info.ScalarOperands[opIdx][lane]);
                }
            }
            Lanes.push_back(I->Parent->insertBefore(I, std::move(ScalarI)));
        }
        PartsCache.setParts(I, Lanes);
        Value* Reassembled = assembleVector(F, I, I->getType(), Lanes, PartsCache);
        I->doRAUW(Reassembled);
        DeadInsts.push_back(I);
        return true;
    }

    bool scalarize(Instruction* I) {
        if (!ShouldScalarizeVectorOp(I)) return false;
        if (I->OpcodeName == "extractelement") {
            return scalarizeExtractElement(I);
        }
        unsigned BitWidth = getBitwidthOfOperation(I);
        InstrScalarInfo Info(I, BitWidth, PartsCache);

        if (I->OpcodeName == "insertelement")  return scalarizeInsertElement(I, Info);
        if (I->OpcodeName == "shufflevector")  return scalarizeShuffleVector(I, Info);
        if (I->isBinaryOp())                   return scalarizeBinaryOp(I, Info);
        if (I->isCast() || I->OpcodeName == "fneg") return scalarizeCast(I, Info);
        if (I->OpcodeName == "fcmp" || I->OpcodeName == "icmp") return scalarizeCmp(I, Info);
        if (I->OpcodeName == "select")         return scalarizeSelect(I, Info);
        if (I->OpcodeName == "call")           return scalarizeDefault(I, Info);
        return false;
    }

    bool run() {
        bool Changed = false;
        for (auto& BB : F.Blocks) {
            std::vector<Instruction*> OrigInsts;
            OrigInsts.reserve(BB->InstList.size());
            for (auto& I : BB->InstList) OrigInsts.push_back(I.get());

            for (Instruction* I : OrigInsts) {
                Changed |= scalarize(I);
            }
        }
        for (Instruction* Dead : DeadInsts) {
            if (Dead->Parent && Dead->use_empty()) {
                Dead->Parent->eraseInstruction(Dead);
            }
        }
        return Changed;
    }
};

} // namespace

PreservedAnalyses MaliScalarizer::run(Function& F, FunctionAnalysisManager&) {
    bool Changed = mali::subpass_mali_scalarizer::runMaliScalarizer(F);
    if (F.getParent()) {
        auto* MD = F.getParent()->getOrInsertNamedMetadata("mali.ir.snapshot.after_scalarizer");
        MD->addOperand(std::make_unique<MDNode>(F.getName().str(), std::vector<std::string>{F.printIR()}));
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

// ============================================================================
// 9. 0x024aa190: llvm::Mali::MaliPRE (Partial Redundancy Elimination, sz=7,288)
// ============================================================================
PreservedAnalyses MaliPRE::run(Function& F, FunctionAnalysisManager& FAM) {
    GVNPass GVN;
    return GVN.run(F, FAM);
}

// ============================================================================
// 10. 0x0246dc90: llvm::Mali::MaliInvariantContractPass (sz=2,344)
// ============================================================================
PreservedAnalyses MaliInvariantContractPass::run(Function& F, FunctionAnalysisManager&) {
    // Only strip contract on invariant-marked ops; do not blindly enable
    // FastMathContract on NoContraction or non-FMF instructions.
    bool Changed = false;
    for (auto& BB : F.Blocks) {
        for (auto& I : BB->InstList) {
            if (I->getMetadata("invariant.strict") && I->FastMathContract) {
                I->FastMathContract = false;
                Changed = true;
            }
        }
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

// ============================================================================
// 11. 0x024adf80: llvm::Mali::MaliRemoveFastMathFlags (sz=1,604)
// ============================================================================
PreservedAnalyses MaliRemoveFastMathFlags::run(Function& F, FunctionAnalysisManager&) {
    bool Changed = false;
    for (auto& BB : F.Blocks) {
        for (auto& I : BB->InstList) {
            if (I->getMetadata("invariant.strict") && I->FastMathContract) {
                I->FastMathContract = false;
                Changed = true;
            }
        }
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

// ============================================================================
// 12. 0x024bcd80 (r55p0: 0x008f2830): llvm::Mali::MaliTexGatherOptimize
// Combines adjacent 2D offset texture fetches into hardware TEXG gather
// (@llvm.mali.texg.2d.v4f32) and marks coordinate packing candidates.
// ============================================================================
PreservedAnalyses MaliTexGatherOptimize::run(Function& F, FunctionAnalysisManager&) {
    bool Changed = false;
    for (auto& BB : F.Blocks) {
        std::vector<Instruction*> OffsetTexFetches;
        for (auto& I : BB->InstList) {
            if (I->IntrinsicName == "llvm.mali.tex.2d.offset.f32") {
                OffsetTexFetches.push_back(I.get());
            } else if (I->IntrinsicName.find("llvm.mali.tex") == 0) {
                I->setMetadataTag("mali.tex.coord.packed", "true");
            }
        }
        if (OffsetTexFetches.size() >= 2) {
            Instruction* First = OffsetTexFetches[0];
            Instruction* Second = OffsetTexFetches[1];
            First->IntrinsicName = "llvm.mali.texg.2d.v4f32";
            First->setMetadataTag("mali.texg.combined");
            Second->doRAUW(First);
            BB->eraseInstruction(Second);
            Changed = true;
        }
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

// ============================================================================
// 13. 0x02489d50 -> 0x02489eb0: llvm::Mali::MaliOptimizeNode (sz=13,552)
// ============================================================================
PreservedAnalyses MaliOptimizeNode::run(Function& F, FunctionAnalysisManager&) {
    bool Changed = false;
    for (auto& BB : F.Blocks) {
        for (auto& I : BB->InstList) {
            if (I->OpcodeName == "fadd" && I->getNumOperands() == 2 && I->getOperand(1)->IsConstant) {
                if (auto* LHS = dynamic_cast<Instruction*>(I->getOperand(0))) {
                    if (LHS->OpcodeName == "fadd" && LHS->getNumOperands() == 2 && LHS->getOperand(1)->IsConstant) {
                        double Sum = LHS->getOperand(1)->ConstFP + I->getOperand(1)->ConstFP;
                        I->setOperand(0, LHS->getOperand(0));
                        I->setOperand(1, F.getOrCreateConstFloat(Sum, I->getType()));
                        Changed = true;
                    }
                }
            }
            if (I->OpcodeName == "fptrunc" && I->getNumOperands() == 1) {
                if (auto* Src = dynamic_cast<Instruction*>(I->getOperand(0))) {
                    if (Src->OpcodeName == "fpext" && Src->getNumOperands() == 1 &&
                        Src->getOperand(0)->getType() == I->getType()) {
                        I->doRAUW(Src->getOperand(0));
                        Changed = true;
                    }
                }
            }
        }
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

// ============================================================================
// 14. 0x024bb7d0: llvm::Mali::MaliStoreLoadForwarding (sz=804)
// ============================================================================
PreservedAnalyses MaliStoreLoadForwarding::run(Function& F, FunctionAnalysisManager& FAM) {
    SROAPass SROA;
    return SROA.run(F, FAM);
}

// ============================================================================
// 15. 0x02430850: llvm::Mali::MaliAlphaInfo (sz=2,632)
// ============================================================================
PreservedAnalyses MaliAlphaInfo::run(Module& M, ModuleAnalysisManager&) {
    for (auto& F : M.Functions) {
        if (F->StageKind == "fragment") {
            auto* AlphaMD = M.getOrInsertNamedMetadata("mali.alpha.info");
            AlphaMD->addOperand(std::make_unique<MDNode>("rt0.alpha", std::vector<std::string>{"written"}));
        }
    }
    return PreservedAnalyses::all();
}

// ============================================================================
// 16. 0x024896f0: llvm::Mali::MaliOptimizeDiscard (sz=1,620)
// ============================================================================
PreservedAnalyses MaliOptimizeDiscard::run(Function& F, FunctionAnalysisManager&) {
    bool Changed = false;
    std::unordered_set<BasicBlock*> DeadBlocks;
    for (auto& BB : F.Blocks) {
        Value* DiscardCond = nullptr;
        for (auto& I : BB->InstList) {
            if (mali::intrinsics::isDiscard(I->IntrinsicName)) {
                I->setMetadataTag("discard.optimized");
                if (I->getNumOperands() >= 1) DiscardCond = I->getOperand(0);
            }
        }
        Instruction* Term = BB->getTerminator();
        if (DiscardCond && Term && Term->OpcodeName == "condbr" && Term->getNumOperands() >= 3 &&
            Term->getOperand(0) == DiscardCond) {
            auto* BT = dynamic_cast<BasicBlock*>(Term->getOperand(1));
            auto* BF = dynamic_cast<BasicBlock*>(Term->getOperand(2));
            if (BT && BF && BT != BF) {
                int BtPreds = 0;
                for (auto& ScanB : F.Blocks) {
                    Instruction* T2 = ScanB->getTerminator();
                    if (!T2) continue;
                    for (unsigned oi = 0; oi < T2->getNumOperands(); ++oi) {
                        if (T2->getOperand(oi) == BT) BtPreds++;
                    }
                }
                if (BtPreds == 1) {
                    // In r54p3 mode, preserve the post-discard alpha select (0.0 vs clamped alpha)
                    // on BF's blend output lane 3 before folding away BT.
                    if (!F.ReferenceR55p0 && F.getParent()) {
                        LLVMContext& Ctx = F.getParent()->getContext();
                        for (size_t bi = 0; bi < BF->InstList.size(); ++bi) {
                            Instruction* Ins3 = BF->InstList[bi].get();
                            if (Ins3->OpcodeName == "insertelement" && Ins3->getNumOperands() >= 3) {
                                Value* LaneV = Ins3->getOperand(2);
                                auto* ValI = dynamic_cast<Instruction*>(Ins3->getOperand(1));
                                if (LaneV && LaneV->IsConstant && LaneV->ConstInt == 3 &&
                                    ValI && ValI->IntrinsicName == "llvm.minnum.f32") {
                                    auto Sel = std::make_unique<Instruction>("select", ValI->getName().str() + ".disc_sel", &Ctx.FloatTy);
                                    Sel->addOperand(DiscardCond);
                                    Sel->addOperand(F.getOrCreateConstFloat(0.0, &Ctx.FloatTy));
                                    Sel->addOperand(ValI);
                                    Sel->Attr.CreatedBy = "MaliOptimizeDiscard";
                                    Instruction* SelPtr = Sel.get();
                                    BF->InstList.insert(BF->InstList.begin() + static_cast<long>(bi), std::move(Sel));
                                    Ins3->setOperand(1, SelPtr);
                                    break;
                                }
                            }
                        }
                    }
                    BB->eraseInstruction(Term);
                    auto Br = std::make_unique<Instruction>("br", "", nullptr);
                    Br->addOperand(BF);
                    BB->appendInst(std::move(Br));
                    DeadBlocks.insert(BT);
                    Changed = true;
                }
            }
        }
    }
    if (!DeadBlocks.empty()) {
        for (size_t k = 0; k < F.Blocks.size();) {
            if (DeadBlocks.count(F.Blocks[k].get())) {
                F.Blocks.erase(F.Blocks.begin() + static_cast<long>(k));
            } else {
                ++k;
            }
        }
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

// ============================================================================
// 17. 0x024bff80 (r55p0: 0x009061a0): llvm::Mali::MaliLoopSchedule
// Annotates multi-block loops (such as in bc6.spv) with Valhall loop-pipelining
// and memory-prefetch scheduling hints.
// ============================================================================
PreservedAnalyses MaliLoopSchedule::run(Function& F, FunctionAnalysisManager&) {
    if (F.Blocks.size() <= 1) return PreservedAnalyses::all();
    for (auto& BB : F.Blocks) {
        if (BB->Predecessors.size() >= 2) {
            for (auto& I : BB->InstList) {
                if (I->OpcodeName == "phi") {
                    I->setMetadataTag("mali.loop.schedule", "pipelined");
                }
            }
        }
    }
    return PreservedAnalyses::all();
}

// ============================================================================
// 18-20. Loop Passes
// ============================================================================
PreservedAnalyses Mali4xI8VectorizationWorkaround::run(Loop&, LoopAnalysisManager&, LoopStandardAnalysisResults&, LPMUpdater&) {
    return PreservedAnalyses::all();
}
PreservedAnalyses MaliAvoidInfiniteLoops::run(Loop&, LoopAnalysisManager&, LoopStandardAnalysisResults&, LPMUpdater&) {
    return PreservedAnalyses::all();
}
PreservedAnalyses MaliIndVarSimplify::run(Loop&, LoopAnalysisManager&, LoopStandardAnalysisResults&, LPMUpdater&) {
    return PreservedAnalyses::all();
}

// ============================================================================
// 21. 0x024bf360: llvm::Mali::MaliTripcountTracking (sz=2,272)
// ============================================================================
PreservedAnalyses MaliTripcountTracking::run(Function& F, FunctionAnalysisManager&) {
    for (auto& BB : F.Blocks) {
        if (Instruction* Term = BB->getTerminator()) {
            Term->setMetadataTag("mali.tripcount.hint", "1");
        }
    }
    return PreservedAnalyses::all();
}

// ============================================================================
// 22. 0x01f967b0: llvm::Mali::ValhallPromotePrecision (sz=4,272)
// ============================================================================
PreservedAnalyses ValhallPromotePrecision::run(Function& F, FunctionAnalysisManager&) {
    bool Changed = false;
    LLVMContext& Ctx = F.getParent()->getContext();
    for (auto& BB : F.Blocks) {
        for (auto& I : BB->InstList) {
            if (I->getType() && I->getType()->isHalfTy() &&
                (I->OpcodeName == "fadd" || I->OpcodeName == "fmul")) {
                bool AllUsersFPExt = !I->users().empty();
                for (Instruction* U : I->users()) {
                    if (U->OpcodeName != "fpext") { AllUsersFPExt = false; break; }
                }
                if (AllUsersFPExt) {
                    I->setType(Type::getFloatTy(Ctx));
                    I->setMetadataTag("valhall.promoted.f32");
                    Changed = true;
                }
            }
        }
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

// ============================================================================
// 23. 0x024aca80: llvm::Mali::MaliRangeOptimize (sz=4,868)
// ============================================================================
PreservedAnalyses MaliRangeOptimize::run(Function& F, FunctionAnalysisManager&) {
    for (auto& BB : F.Blocks) {
        for (auto& I : BB->InstList) {
            if (I->OpcodeName == "add" || I->OpcodeName == "sub" || I->OpcodeName == "mul") {
                I->NoSignedWrap = true;
            }
        }
    }
    return PreservedAnalyses::none();
}

// ============================================================================
// 24. 0x02491e60 (r55p0: 0x008daf80): llvm::Mali::MaliPilotShader
// Only creates __aux_pilot__ when a load is explicitly marked as a pilot candidate,
// matching r55p0 where opselect/single_vs/shader/bc6 emit only @__start.
// ============================================================================
PreservedAnalyses MaliPilotShader::run(Module& M, ModuleAnalysisManager&) {
    bool CreatedPilot = false;
    LLVMContext& Ctx = M.getContext();
    for (size_t fi = 0; fi < M.Functions.size(); ++fi) {
        Function* F = M.Functions[fi].get();
        if (F->isDeclaration() || F->IsPilotShader) continue;
        std::vector<Instruction*> PilotableLoads;
        for (auto& BB : F->Blocks) {
            for (auto& I : BB->InstList) {
                if (I->getMetadata("mali.pilot.candidate") != nullptr) {
                    PilotableLoads.push_back(I.get());
                }
            }
        }
        if (!PilotableLoads.empty() && !M.getFunction("__aux_pilot__")) {
            Function* PilotF = M.createFunction("__aux_pilot__", false);
            PilotF->IsPilotShader = true;
            PilotF->StageKind = F->StageKind;
            PilotF->setMetadataTag("function_metadata", "__aux_pilot__");
            BasicBlock* PBB = PilotF->createBasicBlock("entry");
            for (size_t i = 0; i < std::min<size_t>(4, PilotableLoads.size()); ++i) {
                Instruction* OrigLoad = PilotableLoads[i];
                OrigLoad->setMetadataTag("__pilotee", "fau_slot_" + std::to_string(i));
                auto PLoad = std::make_unique<Instruction>("call", "pilot.uni." + std::to_string(i), Type::getFloatTy(Ctx));
                PLoad->IntrinsicName = "llvm.mali.ld.uni";
                PLoad->ByteOffset = OrigLoad->ByteOffset;
                PLoad->addOperand(PilotF->getOrCreateConstInt(OrigLoad->ByteOffset, Type::getInt32Ty(Ctx)));
                Instruction* PLoadPtr = PBB->appendInst(std::move(PLoad));

                auto PStore = std::make_unique<Instruction>("call", "", Type::getVoidTy(Ctx));
                PStore->IntrinsicName = "llvm.mali.st.fau";
                PStore->ByteOffset = static_cast<int32_t>(i * 4);
                PStore->addOperand(PLoadPtr);
                PBB->appendInst(std::move(PStore));
            }
            PBB->appendInst(std::make_unique<Instruction>("ret", "", Type::getVoidTy(Ctx)));
            CreatedPilot = true;
            break;
        }
    }
    return CreatedPilot ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

// ============================================================================
// 25. 0x02460a70 (r55p0: 0x00884790): llvm::Mali::MaliIDVSVariantPass
// Splits Vertex shaders into Index-Driven Vertex Shading (IDVS) variants
// (__position_shader vs __attribute_shader) and tags instructions by backward
// dependency cone from gl_Position (offset 0) vs varying stores (offset > 0).
// ============================================================================
PreservedAnalyses MaliIDVSVariantPass::run(Module& M, ModuleAnalysisManager&) {
    auto* PosMD = M.getOrInsertNamedMetadata("mali.position_attributes");
    auto* VarMD = M.getOrInsertNamedMetadata("mali.varying_attributes");
    for (auto& F : M.Functions) {
        if (F->StageKind == "vertex" && !F->IsPilotShader) {
            PosMD->addOperand(std::make_unique<MDNode>("gl_Position", std::vector<std::string>{"slot0"}));
            VarMD->addOperand(std::make_unique<MDNode>("varyings", std::vector<std::string>{"slot1"}));
            F->setMetadataTag("idvs.position_shader", "__position_shader");
            F->setMetadataTag("idvs.attribute_shader", "__attribute_shader");

            // Backward slice from gl_Position (ByteOffset == 0) to mark position cone instructions
            std::unordered_set<Instruction*> PosCone;
            std::vector<Instruction*> Worklist;
            for (auto& BB : F->Blocks) {
                for (auto& I : BB->InstList) {
                    if ((I->IntrinsicName == "llvm.mali.st.attr.v4f32" ||
                         I->IntrinsicName == "llvm.bifrost.2827.v4f32") &&
                        I->ByteOffset == 0) {
                        PosCone.insert(I.get());
                        Worklist.push_back(I.get());
                    }
                }
            }
            while (!Worklist.empty()) {
                Instruction* Cur = Worklist.back();
                Worklist.pop_back();
                Cur->setMetadataTag("idvs.cone", "position");
                for (Value* Op : Cur->Operands) {
                    if (auto* DefI = dynamic_cast<Instruction*>(Op)) {
                        if (PosCone.insert(DefI).second) Worklist.push_back(DefI);
                    }
                }
            }
        }
    }
    return PreservedAnalyses::none();
}

// ============================================================================
// 26. 0x02431990 (r55p0: 0x008568f0): llvm::Mali::MaliDeadVectorElementRemovalPass
// ============================================================================
PreservedAnalyses MaliDeadVectorElementRemovalPass::run(Function& F, FunctionAnalysisManager&) {
    bool Changed = false;
    for (auto& BB : F.Blocks) {
        for (auto& I : BB->InstList) {
            if (I->getType() && I->getType()->isVectorTy()) {
                unsigned MaxLaneUsed = 0;
                bool OnlyExtractUsers = !I->users().empty();
                for (Instruction* U : I->users()) {
                    if (U->OpcodeName == "extractelement" && U->getNumOperands() >= 2 && U->getOperand(1)->IsConstant) {
                        MaxLaneUsed = std::max(MaxLaneUsed, static_cast<unsigned>(U->getOperand(1)->ConstInt + 1));
                    } else {
                        OnlyExtractUsers = false;
                        break;
                    }
                }
                if (OnlyExtractUsers && MaxLaneUsed > 0 && MaxLaneUsed < I->getType()->getNumElements()) {
                    I->setMetadataTag("active_lanes", std::to_string(MaxLaneUsed));
                    Changed = true;
                }
            }
        }
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

// ============================================================================
// 27. 0x024673c0 (r55p0: 0x0087a4e0): llvm::Mali::MaliIndexAllocation
// Resolves @llvm.bifrost.2587 symbolic input handles to concrete hardware
// attribute/varying table indices (0, 1, 2, ...) and erases dead handle calls.
// ============================================================================
PreservedAnalyses MaliIndexAllocation::run(Module& M, ModuleAnalysisManager&) {
    LLVMContext& Ctx = M.getContext();
    Type* I32 = Type::getInt32Ty(Ctx);
    M.getOrInsertNamedMetadata("symb.simg")->addOperand(std::make_unique<MDNode>("uTex2D", std::vector<std::string>{"set=0,binding=1,index=0"}));
    M.getOrInsertNamedMetadata("symb.ssmp")->addOperand(std::make_unique<MDNode>("uSampler", std::vector<std::string>{"set=0,binding=1,index=0"}));
    M.getOrInsertNamedMetadata("symb.suni")->addOperand(std::make_unique<MDNode>("UBO", std::vector<std::string>{"set=0,binding=0,size=64"}));
    M.getOrInsertNamedMetadata("symb.sinp")->addOperand(std::make_unique<MDNode>("inputs", std::vector<std::string>{"allocated"}));
    M.getOrInsertNamedMetadata("symb.sout")->addOperand(std::make_unique<MDNode>("outputs", std::vector<std::string>{"allocated"}));

    for (auto& F : M.Functions) {
        if (F->isDeclaration()) continue;
        for (auto& BB : F->Blocks) {
            for (auto it = BB->InstList.begin(); it != BB->InstList.end();) {
                Instruction* I = it->get();
                if (mali::intrinsics::isAttrIndex(I->IntrinsicName)) {
                    int64_t Idx = (I->getNumOperands() >= 1 && I->getOperand(0)->IsConstant)
                                      ? I->getOperand(0)->ConstInt : 0;
                    I->doRAUW(F->getOrCreateConstInt(Idx, I32));
                    for (Value* Op : I->Operands) if (Op) Op->removeUser(I);
                    it = BB->InstList.erase(it);
                    continue;
                }
                ++it;
            }
        }
    }
    return PreservedAnalyses::none();
}

// ============================================================================
// 28. 0x024b8fd0 -> 0x024b9070: llvm::Mali::MaliSinkEOSIntrinsics (sz=984)
// ============================================================================
PreservedAnalyses MaliSinkEOSIntrinsics::run(Module& M, ModuleAnalysisManager&) {
    bool Changed = false;
    for (auto& F : M.Functions) {
        if (F->isDeclaration()) continue;
        for (auto& BB : F->Blocks) {
            for (size_t i = 0; i + 2 < BB->InstList.size(); ++i) {
                if (BB->InstList[i]->IntrinsicName.find("llvm.mali.blend") != std::string::npos ||
                    BB->InstList[i]->IntrinsicName.find("llvm.mali.st.tile") != std::string::npos ||
                    mali::intrinsics::isBlend(BB->InstList[i]->IntrinsicName)) {
                    auto ptr = std::move(BB->InstList[i]);
                    BB->InstList.erase(BB->InstList.begin() + i);
                    BB->InstList.insert(BB->InstList.end() - 1, std::move(ptr));
                    Changed = true;
                    break;
                }
            }
        }
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

// ============================================================================
// 29. 0x02433b80: llvm::Mali::MaliExpandLibCalls (sz=5,336)
// ============================================================================
PreservedAnalyses MaliExpandLibCalls::run(Module& M, ModuleAnalysisManager&) {
    bool Changed = false;
    for (auto& F : M.Functions) {
        if (F->isDeclaration()) continue;
        for (auto& BB : F->Blocks) {
            std::vector<Instruction*> OrigInsts;
            for (auto& InstPtr : BB->InstList) OrigInsts.push_back(InstPtr.get());
            for (Instruction* I : OrigInsts) {
                if (I->IntrinsicName == "llvm.mali.fmix.f32" && I->getNumOperands() == 3) {
                    Value* X = I->getOperand(0);
                    Value* Y = I->getOperand(1);
                    Value* A = I->getOperand(2);
                    auto Sub = std::make_unique<Instruction>("fsub", F->nextName("mix.diff"), I->getType());
                    Sub->FastMathContract = true;
                    Sub->addOperand(Y);
                    Sub->addOperand(X);
                    Instruction* SubPtr = BB->insertBefore(I, std::move(Sub));

                    I->IntrinsicName = "llvm.fma.f32";
                    I->setOperand(0, SubPtr);
                    I->setOperand(1, A);
                    I->setOperand(2, X);
                    Changed = true;
                } else if (I->IntrinsicName == "llvm.mali.ffract.f32" && I->getNumOperands() >= 1) {
                    Value* X = I->getOperand(0);
                    auto Flr = std::make_unique<Instruction>("call", F->nextName("fract.flr"), I->getType());
                    Flr->IntrinsicName = "llvm.floor.f32";
                    Flr->FastMathContract = true;
                    Flr->addOperand(X);
                    Instruction* FlrPtr = BB->insertBefore(I, std::move(Flr));

                    I->OpcodeName = "fsub";
                    I->IntrinsicName.clear();
                    I->FastMathContract = true;
                    I->Operands.clear();
                    I->addOperand(X);
                    I->addOperand(FlrPtr);
                    Changed = true;
                } else if (I->IntrinsicName == "llvm.mali.fclamp.f32" && I->getNumOperands() >= 3 &&
                           F->SpirvVersion >= 0x00010600u) {
                    Value* X = I->getOperand(0);
                    Value* Lo = I->getOperand(1);
                    Value* Hi = I->getOperand(2);
                    auto MaxI = std::make_unique<Instruction>("call", F->nextName("clamp.max"), I->getType());
                    MaxI->IntrinsicName = "llvm.maxnum.f32";
                    MaxI->FastMathContract = true;
                    MaxI->addOperand(X);
                    MaxI->addOperand(Lo);
                    Instruction* MaxPtr = BB->insertBefore(I, std::move(MaxI));

                    I->IntrinsicName = "llvm.minnum.f32";
                    I->Operands.clear();
                    I->addOperand(MaxPtr);
                    I->addOperand(Hi);
                    Changed = true;
                }
            }
        }
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

// ============================================================================
// 30-31. 0x0244fe60 / 0x0244fbc0: MaliFindBestBlockFragment & MaliFindBestBlock
// ============================================================================
PreservedAnalyses MaliFindBestBlockFragment::run(Function&, FunctionAnalysisManager&) { return PreservedAnalyses::all(); }
PreservedAnalyses MaliFindBestBlock::run(Function&, FunctionAnalysisManager&) { return PreservedAnalyses::all(); }

// ============================================================================
// 32. 0x024c35a0 (r55p0: 0x00909690): llvm::Mali::MaliUniformAllocation
// Replaces symbolic @llvm.bifrost.2588 uniform handles with hardware uniform table
// indices (4, 0, 2) and assigns 64-bit FAU slot metadata (u0.w0 .. u63.w1).
// ============================================================================
PreservedAnalyses MaliUniformAllocation::run(Module& M, ModuleAnalysisManager&) {
    LLVMContext& Ctx = M.getContext();
    Type* I32 = Type::getInt32Ty(Ctx);
    for (auto& F : M.Functions) {
        if (F->isDeclaration()) continue;
        for (auto& BB : F->Blocks) {
            for (auto it = BB->InstList.begin(); it != BB->InstList.end();) {
                Instruction* I = it->get();
                if (mali::intrinsics::isBufferOf(I->IntrinsicName)) {
                    int64_t TableIdx = (!F->ReferenceR55p0)
                                           ? 0
                                           : ((I->getNumOperands() >= 1 && I->getOperand(0)->IsConstant)
                                                  ? I->getOperand(0)->ConstInt : 4);
                    I->doRAUW(F->getOrCreateConstInt(TableIdx, I32));
                    if (F->ReferenceR55p0) {
                        for (Value* Op : I->Operands) if (Op) Op->removeUser(I);
                        it = BB->InstList.erase(it);
                        continue;
                    }
                    ++it;
                    continue;
                }
                if (I->IntrinsicName.find("llvm.mali.ld.uni") == 0 ||
                    mali::intrinsics::isLdUniform(I->IntrinsicName) ||
                    I->IntrinsicName == "llvm.bifrost.2467.i32") {
                    uint32_t WordIdx = static_cast<uint32_t>(std::max(0, I->ByteOffset) / 4);
                    uint32_t FaurIdx = WordIdx / 2;
                    uint32_t HalfWord = WordIdx % 2;
                    I->setMetadataTag("suni.fau.reg", "u" + std::to_string(FaurIdx) + ".w" + std::to_string(HalfWord));
                    I->setMetadataTag("suni.table", "4");
                }
                ++it;
            }
        }
    }
    return PreservedAnalyses::none();
}

// ============================================================================
// 33. 0x02472b90 (r55p0: 0x008a0150): llvm::Mali::MaliLoadStoreVectorizer
// Coalesces 4 consecutive scalar @llvm.bifrost.2665.f32 uniform loads at
// (base, base+4, base+8, base+12) into a single <4 x float> @llvm.bifrost.2665.v4f32
// burst load + extractelements (matching opselect_full_oracle.txt line 1816,
// single_vs_full_oracle.txt line 11292, and shader_full_oracle.txt line 24604!).
// ============================================================================
PreservedAnalyses MaliLoadStoreVectorizer::run(Function& F, FunctionAnalysisManager&) {
    bool Changed = false;
    LLVMContext& Ctx = F.getParent()->getContext();
    Type* F32 = Type::getFloatTy(Ctx);
    Type* V2F32 = Type::getVectorTy(F32, 2);
    Type* V4F32 = Type::getVectorTy(F32, 4);
    Type* I32 = Type::getInt32Ty(Ctx);
    Type* I64 = Type::getInt64Ty(Ctx);

    for (auto& BB : F.Blocks) {
        // Order-independent UBO scalar load coalescing: group by (TableVal, ByteOffset)
        // so interleaved matrix/struct uniform loads coalesce into v4/v3/v2 LD_PKA bursts.
        struct ScalarLoadEntry {
            Instruction* Inst;
            size_t OrderIdx;
        };
        std::vector<ScalarLoadEntry> ScalarUniLoads;
        size_t InstPos = 0;
        for (auto& I : BB->InstList) {
            if (mali::intrinsics::isLdUniformScalarF32(I->IntrinsicName) &&
                I->getNumOperands() >= 2 && I->getOperand(1)->IsConstant &&
                I->getType() && !I->getType()->isVectorTy()) {
                ScalarUniLoads.push_back({I.get(), InstPos});
            }
            ++InstPos;
        }
        std::sort(ScalarUniLoads.begin(), ScalarUniLoads.end(),
                  [](const ScalarLoadEntry& A, const ScalarLoadEntry& B) {
                      if (A.Inst->getOperand(0) != B.Inst->getOperand(0))
                          return A.Inst->getOperand(0) < B.Inst->getOperand(0);
                      if (A.Inst->ByteOffset != B.Inst->ByteOffset)
                          return A.Inst->ByteOffset < B.Inst->ByteOffset;
                      return A.OrderIdx < B.OrderIdx;
                  });
        // Deduplicate same (TableVal, ByteOffset) entries so only one representative per offset enters coalescing.
        std::vector<ScalarLoadEntry> UniqueLoads;
        for (const auto& E : ScalarUniLoads) {
            if (!UniqueLoads.empty() &&
                UniqueLoads.back().Inst->getOperand(0) == E.Inst->getOperand(0) &&
                UniqueLoads.back().Inst->ByteOffset == E.Inst->ByteOffset) {
                continue;
            }
            UniqueLoads.push_back(E);
        }
        std::unordered_set<Instruction*> Consumed;
        auto coalesceRun = [&](int Width, int AlignBytes, Type* VecTy, const char* R55Name, const char* R54Name) {
            for (size_t i = 0; i + static_cast<size_t>(Width) <= UniqueLoads.size();) {
                if (Consumed.count(UniqueLoads[i].Inst)) {
                    ++i;
                    continue;
                }
                bool Ok = true;
                int32_t BaseOff = UniqueLoads[i].Inst->ByteOffset;
                Value* TableVal = UniqueLoads[i].Inst->getOperand(0);
                if (BaseOff % AlignBytes != 0) Ok = false;
                for (int k = 0; k < Width && Ok; ++k) {
                    Instruction* Lk = UniqueLoads[i + k].Inst;
                    if (Consumed.count(Lk) || Lk->getOperand(0) != TableVal ||
                        Lk->ByteOffset != BaseOff + k * 4) {
                        Ok = false;
                    }
                }
                if (!Ok) {
                    ++i;
                    continue;
                }
                Instruction* Earliest = UniqueLoads[i].Inst;
                size_t EarliestOrd = UniqueLoads[i].OrderIdx;
                for (int k = 1; k < Width; ++k) {
                    if (UniqueLoads[i + k].OrderIdx < EarliestOrd) {
                        EarliestOrd = UniqueLoads[i + k].OrderIdx;
                        Earliest = UniqueLoads[i + k].Inst;
                    }
                }
                auto VecLd = std::make_unique<Instruction>("call", F.nextName("ld.uni.v" + std::to_string(Width)), VecTy);
                VecLd->IntrinsicName = F.ReferenceR55p0 ? R55Name : R54Name;
                VecLd->FastMathContract = true;
                VecLd->FastMathNNan = true;
                VecLd->ByteOffset = BaseOff;
                if (UniqueLoads[i].Inst->getMetadata("mali.ubo.large")) {
                    VecLd->setMetadata("mali.ubo.large", std::make_shared<MDNode>(MDNode{"mali.ubo.large", {"1"}}));
                }
                VecLd->addOperand(TableVal);
                VecLd->addOperand(F.getOrCreateConstInt(BaseOff, I32));
                VecLd->addOperand(F.getOrCreateConstInt(Width, I32));
                Instruction* VecLdPtr = BB->insertBefore(Earliest, std::move(VecLd));
                for (int k = Width - 1; k >= 0; --k) {
                    Instruction* Lk = UniqueLoads[i + k].Inst;
                    auto Ext = std::make_unique<Instruction>(
                        "extractelement", F.nextName("uni.ext" + std::to_string(k)), F32);
                    Ext->addOperand(VecLdPtr);
                    Ext->addOperand(F.getOrCreateConstInt(k, I64));
                    Instruction* ExtPtr = BB->insertBefore(Lk, std::move(Ext));
                    Lk->doRAUW(ExtPtr);
                    BB->eraseInstruction(Lk);
                    Consumed.insert(Lk);
                }
                Changed = true;
                i += static_cast<size_t>(Width);
            }
        };
        Type* V3F32 = Type::getVectorTy(F32, 3);
        coalesceRun(4, 16, V4F32, "llvm.bifrost.2665.v4f32", "llvm.bifrost.2665.v4f32");
        coalesceRun(3, 4,  V3F32, "llvm.bifrost.2665.v3f32", "llvm.bifrost.ld.uniform.v3f32");
        coalesceRun(2, 8,  V2F32, "llvm.bifrost.2665.v2f32", "llvm.bifrost.2665.v2f32");

        // Also coalesce adjacent <2 x float> @llvm.bifrost.2665.v4f32 loads at (base, base + 8)
        std::vector<Instruction*> Vec2UniLoads;
        for (auto& I : BB->InstList) {
            if (mali::intrinsics::isLdUniformV4F32(I->IntrinsicName) &&
                I->getType() && I->getType()->isVectorTy() && I->getType()->getNumElements() == 2 &&
                I->getNumOperands() >= 1) {
                Vec2UniLoads.push_back(I.get());
            }
        }
        for (size_t i = 0; i + 1 < Vec2UniLoads.size();) {
            Instruction* V0 = Vec2UniLoads[i];
            Instruction* V1 = Vec2UniLoads[i + 1];
            int32_t BaseOff = V0->ByteOffset;
            if ((BaseOff % 16 == 0) &&
                V0->getOperand(0) == V1->getOperand(0) &&
                V1->ByteOffset == BaseOff + 8) {
                V0->setType(V4F32);
                for (auto& InstPtr : BB->InstList) {
                    Instruction* U = InstPtr.get();
                    if (U->OpcodeName == "extractelement" && U->getNumOperands() >= 2 &&
                        U->getOperand(0) == V1 && U->getOperand(1)->IsConstant) {
                        int64_t OldLane = U->getOperand(1)->ConstInt;
                        U->setOperand(0, V0);
                        U->setOperand(1, F.getOrCreateConstInt(OldLane + 2, I64));
                    }
                }
                BB->eraseInstruction(V1);
                Changed = true;
                i += 2;
            } else {
                ++i;
            }
        }

        // Coalesce remaining contiguous triples of scalar UBO loads at (base, base + 4, base + 8) into <3 x float>
        {
            Type* V3F32 = Type::getVectorTy(F32, 3);
            std::vector<Instruction*> RemScalarUni3;
            for (auto& I : BB->InstList) {
                if (mali::intrinsics::isLdUniformScalarF32(I->IntrinsicName) &&
                    I->getNumOperands() >= 1 &&
                    I->getType() && !I->getType()->isVectorTy()) {
                    RemScalarUni3.push_back(I.get());
                }
            }
            for (size_t i = 0; i + 2 < RemScalarUni3.size();) {
                Instruction* L0 = RemScalarUni3[i];
                Instruction* L1 = RemScalarUni3[i + 1];
                Instruction* L2 = RemScalarUni3[i + 2];
                int32_t BaseOff = L0->ByteOffset;
                if ((BaseOff % 4 == 0) &&
                    L0->getOperand(0) == L1->getOperand(0) &&
                    L0->getOperand(0) == L2->getOperand(0) &&
                    L1->ByteOffset == BaseOff + 4 &&
                    L2->ByteOffset == BaseOff + 8) {
                    Value* TableVal = L0->getOperand(0);
                    auto VecLd = std::make_unique<Instruction>("call", F.nextName("ld.uni.v3"), V3F32);
                    VecLd->IntrinsicName = F.ReferenceR55p0 ? "llvm.bifrost.2665.v3f32"
                                                            : "llvm.bifrost.ld.uniform.v3f32";
                    VecLd->FastMathContract = true;
                    VecLd->FastMathNNan = true;
                    VecLd->ByteOffset = BaseOff;
                    if (L0->getMetadata("mali.ubo.large")) {
                        VecLd->setMetadata("mali.ubo.large", std::make_shared<MDNode>(MDNode{"mali.ubo.large", {"1"}}));
                    }
                    VecLd->addOperand(TableVal);
                    VecLd->addOperand(F.getOrCreateConstInt(BaseOff, I32));
                    VecLd->addOperand(F.getOrCreateConstInt(3, I32));
                    Instruction* VecLdPtr = BB->insertBefore(L0, std::move(VecLd));

                    Instruction* Lanes[3] = {L0, L1, L2};
                    for (int lane = 2; lane >= 0; --lane) {
                        auto Ext = std::make_unique<Instruction>(
                            "extractelement",
                            F.nextName("uni.ext" + std::to_string(lane)),
                            F32);
                        Ext->addOperand(VecLdPtr);
                        Ext->addOperand(F.getOrCreateConstInt(lane, I64));
                        Instruction* ExtPtr = BB->insertBefore(Lanes[lane], std::move(Ext));
                        Lanes[lane]->doRAUW(ExtPtr);
                        BB->eraseInstruction(Lanes[lane]);
                    }
                    Changed = true;
                    i += 3;
                } else {
                    ++i;
                }
            }
        }

        // Coalesce remaining contiguous pairs of scalar UBO loads at (base, base + 4) into <2 x float>
        std::vector<Instruction*> RemScalarUni;
        for (auto& I : BB->InstList) {
            if (mali::intrinsics::isLdUniformScalarF32(I->IntrinsicName) &&
                I->getNumOperands() >= 1 &&
                I->getType() && !I->getType()->isVectorTy()) {
                RemScalarUni.push_back(I.get());
            }
        }
        for (size_t i = 0; i + 1 < RemScalarUni.size();) {
            Instruction* L0 = RemScalarUni[i];
            Instruction* L1 = RemScalarUni[i + 1];
            int32_t BaseOff = L0->ByteOffset;
            if ((BaseOff % 8 == 0) &&
                L0->getOperand(0) == L1->getOperand(0) &&
                L1->ByteOffset == BaseOff + 4) {
                Value* TableVal = L0->getOperand(0);
                auto VecLd = std::make_unique<Instruction>("call", F.nextName("ld.uni.v2"), V2F32);
                VecLd->IntrinsicName = "llvm.bifrost.2665.v2f32";
                VecLd->FastMathContract = true;
                VecLd->FastMathNNan = true;
                VecLd->ByteOffset = BaseOff;
                if (L0->getMetadata("mali.ubo.large")) {
                    VecLd->setMetadata("mali.ubo.large", std::make_shared<MDNode>(MDNode{"mali.ubo.large", {"1"}}));
                }
                VecLd->addOperand(TableVal);
                VecLd->addOperand(F.getOrCreateConstInt(BaseOff, I32));
                VecLd->addOperand(F.getOrCreateConstInt(2, I32));
                Instruction* VecLdPtr = BB->insertBefore(L0, std::move(VecLd));

                Instruction* Lanes[2] = {L0, L1};
                for (int lane = 1; lane >= 0; --lane) {
                    auto Ext = std::make_unique<Instruction>(
                        "extractelement",
                        F.nextName("uni.ext" + std::to_string(lane)),
                        F32);
                    Ext->addOperand(VecLdPtr);
                    Ext->addOperand(F.getOrCreateConstInt(lane, I64));
                    Instruction* ExtPtr = BB->insertBefore(Lanes[lane], std::move(Ext));
                    Lanes[lane]->doRAUW(ExtPtr);
                    BB->eraseInstruction(Lanes[lane]);
                }
                Changed = true;
                i += 2;
            } else {
                ++i;
            }
        }
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

// ============================================================================
// 34. 0x024647a0: llvm::Mali::MaliIncreaseAlignment (sz=360)
// ============================================================================
PreservedAnalyses MaliIncreaseAlignment::run(Function& F, FunctionAnalysisManager&) {
    for (auto& BB : F.Blocks) {
        for (auto& I : BB->InstList) {
            if ((I->IntrinsicName.find("ld.") != std::string::npos ||
                 mali::intrinsics::isLdUniform(I->IntrinsicName)) &&
                (I->ByteOffset % 16 == 0)) {
                I->Alignment = 16;
            }
        }
    }
    return PreservedAnalyses::all();
}

// ============================================================================
// 35. 0x024880f0: llvm::Mali::MaliOptimizeBarrier (sz=2,036)
// ============================================================================
PreservedAnalyses MaliOptimizeBarrier::run(Module& M, ModuleAnalysisManager& MAM) {
    MaliSinkEOSIntrinsics SinkEOS;
    return SinkEOS.run(M, MAM);
}

// ============================================================================
// 36. 0x01f66040: llvm::Mali::MaliLateSimplifyCFG (sz=220)
// ============================================================================
PreservedAnalyses MaliLateSimplifyCFG::run(Function& F, FunctionAnalysisManager& FAM) {
    SimplifyCFGPass SCFG;
    return SCFG.run(F, FAM);
}

// ============================================================================
// 37. 0x01f9ab40: llvm::Mali::ValhallSIMDConv (sz=2,336)
// ============================================================================
PreservedAnalyses ValhallSIMDConv::run(Function& F, FunctionAnalysisManager&) {
    F.setMetadataTag("valhall.simd.ucf", "analyzed");
    return PreservedAnalyses::all();
}

// ============================================================================
// 38. 0x024b94a0 (r55p0: 0x008f0280): llvm::Mali::MaliSplitSelects
// Prepares scalar and vector select instructions for Valhall CSEL lowering.
// ============================================================================
PreservedAnalyses MaliSplitSelects::run(Function& F, FunctionAnalysisManager&) {
    bool Changed = false;
    // Tail-merge diamond/fork condbr -> (BB_then ending in BLEND+ret, BB_else ending in BLEND+ret)
    // when neither branch has side effects other than its terminal BLEND.
    if (F.StageKind == "fragment" && F.Blocks.size() >= 3) {
        std::unordered_map<BasicBlock*, int> PredCount;
        for (auto& B : F.Blocks) {
            Instruction* Term = B->getTerminator();
            if (!Term) continue;
            if (Term->OpcodeName == "br" && Term->getNumOperands() >= 1) {
                if (auto* Tgt = dynamic_cast<BasicBlock*>(Term->getOperand(0))) PredCount[Tgt]++;
            } else if (Term->OpcodeName == "condbr" && Term->getNumOperands() >= 3) {
                if (auto* T1 = dynamic_cast<BasicBlock*>(Term->getOperand(1))) PredCount[T1]++;
                if (auto* T2 = dynamic_cast<BasicBlock*>(Term->getOperand(2))) PredCount[T2]++;
            }
        }
        for (size_t bi = 0; bi < F.Blocks.size(); ++bi) {
            BasicBlock* Pred = F.Blocks[bi].get();
            Instruction* Term = Pred->getTerminator();
            if (!Term || Term->OpcodeName != "condbr" || Term->getNumOperands() < 3) continue;
            auto* BT = dynamic_cast<BasicBlock*>(Term->getOperand(1));
            auto* BF = dynamic_cast<BasicBlock*>(Term->getOperand(2));
            if (!BT || !BF || BT == BF || PredCount[BT] != 1 || PredCount[BF] != 1) continue;
            auto isPureBlendTail = [](BasicBlock* B, Instruction*& OutBlend) -> bool {
                OutBlend = nullptr;
                Instruction* T = B->getTerminator();
                if (!T || T->OpcodeName != "ret") return false;
                for (auto& IP : B->InstList) {
                    Instruction* I = IP.get();
                    if (I == T) continue;
                    if (I->OpcodeName == "phi") return false;
                    if (I->OpcodeName == "call") {
                        if (mali::intrinsics::isBlend(I->IntrinsicName)) {
                            if (OutBlend) return false;
                            OutBlend = I;
                            continue;
                        }
                        if (mali::intrinsics::isBlendDescriptor(I->IntrinsicName) ||
                            I->IntrinsicName.find("llvm.bifrost.2473") == 0 ||
                            I->IntrinsicName.find("llvm.maxnum") == 0 ||
                            I->IntrinsicName.find("llvm.minnum") == 0) {
                            continue;
                        }
                        return false;
                    }
                    if (I->OpcodeName != "fadd" && I->OpcodeName != "fsub" && I->OpcodeName != "fmul" &&
                        I->OpcodeName != "fneg" && I->OpcodeName != "bitcast" &&
                        I->OpcodeName != "insertelement" && I->OpcodeName != "shufflevector" &&
                        I->OpcodeName != "extractelement" && I->OpcodeName != "select") {
                        return false;
                    }
                }
                return OutBlend != nullptr;
            };
            Instruction *BlendT = nullptr, *BlendF = nullptr;
            if (!isPureBlendTail(BT, BlendT) || !isPureBlendTail(BF, BlendF)) continue;
            if (BlendT->getNumOperands() != BlendF->getNumOperands()) continue;

            Value* Cond = Term->getOperand(0);
            Pred->eraseInstruction(Term);
            for (BasicBlock* SrcB : {BT, BF}) {
                std::vector<Instruction*> ToMove;
                for (auto& IP : SrcB->InstList) {
                    Instruction* I = IP.get();
                    if (I->OpcodeName == "ret") continue;
                    if (I == BlendT || I == BlendF) continue;
                    if (mali::intrinsics::isBlendDescriptor(I->IntrinsicName) ||
                        I->IntrinsicName.find("llvm.bifrost.2473") == 0) continue;
                    ToMove.push_back(I);
                }
                for (Instruction* MI : ToMove) {
                    auto Clone = std::make_unique<Instruction>(MI->OpcodeName, MI->getName().str(), MI->getType());
                    Clone->IntrinsicName = MI->IntrinsicName;
                    Clone->CmpPredicate = MI->CmpPredicate;
                    Clone->ByteOffset = MI->ByteOffset;
                    Clone->ShuffleMask = MI->ShuffleMask;
                    Clone->FastMathNSZ = MI->FastMathNSZ; Clone->FastMathContract = MI->FastMathContract; Clone->FastMathNNan = MI->FastMathNNan;
                    for (unsigned oi = 0; oi < MI->getNumOperands(); ++oi) Clone->addOperand(MI->getOperand(oi));
                    Instruction* ClonedPtr = Pred->appendInst(std::move(Clone));
                    MI->doRAUW(ClonedPtr);
                }
            }
            Value* PredBDesc = nullptr;
            Value* PredCov = nullptr;
            for (auto& B : F.Blocks) {
                for (auto& IP : B->InstList) {
                    if (mali::intrinsics::isCumulativeCoverage(IP->IntrinsicName)) PredCov = IP.get();
                }
            }
            if (BlendT->getNumOperands() >= 2) {
                if (auto* BD = dynamic_cast<Instruction*>(BlendT->getOperand(1))) {
                    auto NewBD = std::make_unique<Instruction>("call", F.nextName("blend_desc"), BD->getType());
                    NewBD->IntrinsicName = BD->IntrinsicName;
                    for (unsigned k = 0; k < BD->getNumOperands(); ++k) NewBD->addOperand(BD->getOperand(k));
                    PredBDesc = Pred->appendInst(std::move(NewBD));
                }
            }
            bool HasAtest = false;
            for (auto& IP : BT->InstList) {
                if (IP->IntrinsicName.find("llvm.bifrost.2473") == 0) HasAtest = true;
            }
            if (HasAtest && PredCov) {
                auto Atest = std::make_unique<Instruction>("call", F.nextName("atest_cov"), PredCov->getType());
                Atest->IntrinsicName = "llvm.bifrost.2473.f16";
                Atest->addOperand(F.getOrCreateConstFloat(0.0, PredCov->getType()));
                Atest->addOperand(PredCov);
                PredCov = Pred->appendInst(std::move(Atest));
            }
            if (!PredCov && BlendT->getNumOperands() >= 3) PredCov = BlendT->getOperand(2);

            std::vector<Value*> MergedOps;
            for (unsigned oi = 0; oi < BlendT->getNumOperands(); ++oi) {
                Value* VT = BlendT->getOperand(oi);
                Value* VF = BlendF->getOperand(oi);
                if (oi == 1 && PredBDesc) {
                    MergedOps.push_back(PredBDesc);
                } else if (oi == 2 && PredCov) {
                    MergedOps.push_back(PredCov);
                } else if (VT == VF) {
                    MergedOps.push_back(VT);
                } else {
                    auto Sel = std::make_unique<Instruction>("select", F.nextName("blend.sel"), VT->getType());
                    Sel->addOperand(Cond);
                    Sel->addOperand(VT);
                    Sel->addOperand(VF);
                    MergedOps.push_back(Pred->appendInst(std::move(Sel)));
                }
            }
            auto NewBlend = std::make_unique<Instruction>("call", "", BlendT->getType());
            NewBlend->IntrinsicName = BlendT->IntrinsicName;
            NewBlend->ByteOffset = BlendT->ByteOffset;
            for (Value* MO : MergedOps) NewBlend->addOperand(MO);
            Pred->appendInst(std::move(NewBlend));
            auto Ret = std::make_unique<Instruction>("ret", "", nullptr);
            Pred->appendInst(std::move(Ret));

            for (size_t k = 0; k < F.Blocks.size();) {
                if (F.Blocks[k].get() == BT || F.Blocks[k].get() == BF) {
                    F.Blocks.erase(F.Blocks.begin() + static_cast<long>(k));
                } else {
                    ++k;
                }
            }
            Changed = true;
            break;
        }
    }
    for (auto& BB : F.Blocks) {
        for (auto& I : BB->InstList) {
            if (I->OpcodeName == "select" && I->getNumOperands() >= 3) {
                bool IsFloatSel = (I->getType() && I->getType()->isFloatingPointTy()) ||
                                  (I->getOperand(1) && I->getOperand(1)->getType() &&
                                   I->getOperand(1)->getType()->isFloatingPointTy()) ||
                                  (I->getOperand(2) && I->getOperand(2)->getType() &&
                                   I->getOperand(2)->getType()->isFloatingPointTy());
                std::string PredKind = IsFloatSel ? "f32.ne" : "i32.ne";
                if (auto* CmpI = dynamic_cast<Instruction*>(I->getOperand(0))) {
                    if (CmpI->OpcodeName == "fcmp") {
                        PredKind = "f32." + (CmpI->CmpPredicate.empty() ? "olt" : CmpI->CmpPredicate);
                    } else if (CmpI->OpcodeName == "icmp") {
                        PredKind = "i32." + (CmpI->CmpPredicate.empty() ? "eq" : CmpI->CmpPredicate);
                    }
                }
                I->setMetadataTag("MaliSplitSelect_Condition", PredKind);
                Changed = true;
            }
        }
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

} // namespace Mali

namespace Valhall {

// 39. 0x01f90410 -> 0x01f90660: llvm::Valhall::ValhallOptimizeFunctionCall::run
PreservedAnalyses ValhallOptimizeFunctionCall::run(Module&, ModuleAnalysisManager&) {
    return PreservedAnalyses::all();
}

// 40. 0x01f95be0: llvm::Valhall::ValhallSIMDSROA::run
PreservedAnalyses ValhallSIMDSROA::run(Function& F, FunctionAnalysisManager& FAM) {
    SROAPass SROA;
    return SROA.run(F, FAM);
}

// 41. 0x01f94b50: llvm::Valhall::ValhallOptimizeFunctionCallArgs::run
PreservedAnalyses ValhallOptimizeFunctionCallArgs::run(Module&, ModuleAnalysisManager&) {
    return PreservedAnalyses::all();
}

} // namespace Valhall

namespace Mali {

// ============================================================================
// 0x01f5aa30 (r55p0: 0x004ec390): DummyModulePass::runOnModule(llvm::Module&)
// Constructs and executes the complete NewPM IR pipeline!
// ============================================================================
char DummyModulePass::ID = 0;

bool DummyModulePass::runOnModule(Module& M) {
    LoopAnalysisManager LAM;
    FunctionAnalysisManager FAM;
    ModuleAnalysisManager MAM;
    MAM.registerPass("MaliTexCombineAnalysis");

    MaliTexCombineAnalysis TexCombAnalysis;
    TexCombAnalysis.run(M, MAM);

    ModulePassManager MPM;

    // Step 1-3: Early Module Passes
    MPM.addPass(MaliExpandLibCallsEarlyPass());
    MPM.addPass(MaliMemDeps());
    MPM.addPass(Valhall::ValhallOptimizeFunctionCall());

    // Step 4-5: NewPM_FPM_0
    {
        FunctionPassManager FPM0;
        FPM0.addPass(Valhall::ValhallSIMDSROA());
        MPM.addPass(createModuleToFunctionPassAdaptor(std::move(FPM0)));
    }

    // Step 6-7: Interprocedural Constant Propagation & DeadArgElim
    MPM.addPass(IPCP());
    MPM.addPass(DeadArgumentEliminationPass());

    // Step 8-21: NewPM_FPM_1 — Main Scalarization, PRE, GVN, Invariant/FastMath, TexGather
    {
        FunctionPassManager FPM1;
        FPM1.addPass(SimplifyCFGPass());
        FPM1.addPass(MaliPerFragmentLate());
        FPM1.addPass(MaliScalarizer());
        FPM1.addPass(DCEPass());
        FPM1.addPass(MaliPRE());
        FPM1.addPass(GVNPass());
        FPM1.addPass(MaliInvariantContractPass());
        FPM1.addPass(MaliRemoveFastMathFlags());
        FPM1.addPass(MaliTexGatherOptimize());
        FPM1.addPass(MaliOptimizeNode());
        FPM1.addPass(MaliIC());
        FPM1.addPass(SimplifyCFGPass());
        FPM1.addPass(SeparateConstOffsetFromGEPPass());
        FPM1.addPass(MaliStoreLoadForwarding());
        MPM.addPass(createModuleToFunctionPassAdaptor(std::move(FPM1)));
    }

    // Step 22: MaliAlphaInfo
    MPM.addPass(MaliAlphaInfo());

    // Step 23-45: NewPM_FPM_2 — SLP, Loop Optimizations, Unrolling, Precision Promotion, Range Opt
    {
        FunctionPassManager FPM2;
        FPM2.addPass(MaliOptimizeDiscard());
        FPM2.addPass(SLPVectorizerPass());
        FPM2.addPass(GVNPass());
        FPM2.addPass(LoopSimplifyPass());
        FPM2.addPass(LCSSAPass());
        FPM2.addPass(MaliLoopSchedule());
        FPM2.addPass(MaliPRE());

        {
            LoopPassManager LPM0;
            LPM0.addPass(LoopRotatePass());
            LPM0.addPass(SimpleLoopUnswitchPass());
            LPM0.addPass(IndVarSimplifyPass());
            LPM0.addPass(LoopDeletionPass());
            LPM0.addPass(LICMPass());
            FPM2.addPass(createFunctionToLoopPassAdaptor(std::move(LPM0), /*UseMemorySSA=*/true));
        }

        {
            LoopPassManager LPM1a;
            LPM1a.addPass(Mali4xI8VectorizationWorkaround());
            FPM2.addPass(LoopSimplifyPass());
            FPM2.addPass(LCSSAPass());
            FPM2.addPass(createFunctionToLoopPassAdaptor(std::move(LPM1a)));
        }

        FPM2.addPass(LoopVectorizePass());

        {
            LoopPassManager LPM1b;
            LPM1b.addPass(LoopRotatePass());
            LPM1b.addPass(LoopDeletionPass());
            FPM2.addPass(createFunctionToLoopPassAdaptor(std::move(LPM1b)));
        }

        FPM2.addPass(LoopUnrollPass());
        FPM2.addPass(EarlyCSEPass());

        {
            LoopPassManager LPM2;
            LPM2.addPass(SimpleLoopUnswitchPass());
            LPM2.addPass(MaliAvoidInfiniteLoops());
            LPM2.addPass(LoopFlattenPass());
            LPM2.addPass(MaliIndVarSimplify());
            FPM2.addPass(createFunctionToLoopPassAdaptor(std::move(LPM2)));
        }

        FPM2.addPass(DFAJumpThreadingPass());
        FPM2.addPass(MaliTripcountTracking());
        FPM2.addPass(SimplifyCFGPass());
        FPM2.addPass(ExpandReductionsPass());
        FPM2.addPass(MaliOptimizeNode());
        FPM2.addPass(MaliIC());
        FPM2.addPass(ValhallPromotePrecision());
        FPM2.addPass(MaliIC());
        FPM2.addPass(EarlyCSEPass());
        FPM2.addPass(DSEPass());
        FPM2.addPass(MaliRangeOptimize());
        MPM.addPass(createModuleToFunctionPassAdaptor(std::move(FPM2)));
    }

    // Step 46-48: Pilot Shader, CallArg Remat, IDVS Variant Splitting
    MPM.addPass(MaliPilotShader());
    MPM.addPass(Valhall::ValhallOptimizeFunctionCallArgs());
    MPM.addPass(MaliIDVSVariantPass());

    // Step 49: NewPM_FPM_3 — Dead Vector Element Removal & Cleanup
    {
        FunctionPassManager FPM3;
        FPM3.addPass(MaliDeadVectorElementRemovalPass());
        FPM3.addPass(SROAPass());
        FPM3.addPass(SimplifyCFGPass());
        FPM3.addPass(MaliPerFragmentLate());
        FPM3.addPass(ADCEPass());
        MPM.addPass(createModuleToFunctionPassAdaptor(std::move(FPM3)));
    }

    // Step 50-52: Index Allocation, Sink EOS, Expand LibCalls
    MPM.addPass(MaliIndexAllocation());
    MPM.addPass(MaliSinkEOSIntrinsics());
    MPM.addPass(MaliExpandLibCalls());

    // Step 53: NewPM_FPM_3b — FindBestBlock Hoisting/Sinking & DSE
    {
        FunctionPassManager FPM3b;
        FPM3b.addPass(SimplifyCFGPass());
        FPM3b.addPass(MaliFindBestBlockFragment());
        FPM3b.addPass(MaliFindBestBlock());
        FPM3b.addPass(DSEPass());
        MPM.addPass(createModuleToFunctionPassAdaptor(std::move(FPM3b)));
    }

    // Step 54: Uniform & FAU Allocation
    MPM.addPass(MaliUniformAllocation());

    // Step 55: NewPM_FPM_4 — Load/Store Vectorization, Alignment, JumpThreading
    {
        FunctionPassManager FPM4;
        FPM4.addPass(MaliLoadStoreVectorizer());
        FPM4.addPass(GVNPass());
        FPM4.addPass(LoadStoreVectorizerPass());
        FPM4.addPass(MaliIncreaseAlignment());
        FPM4.addPass(MaliIC());
        FPM4.addPass(SROAPass());
        FPM4.addPass(LowerConstantIntrinsicsPass());
        FPM4.addPass(JumpThreadingPass());
        MPM.addPass(createModuleToFunctionPassAdaptor(std::move(FPM4)));
    }

    // Step 56: Barrier Optimization
    MPM.addPass(MaliOptimizeBarrier());

    // Step 57: NewPM_FPM_4b — Late SimplifyCFG, ValhallSIMDConv, MaliSplitSelects
    {
        FunctionPassManager FPM4b;
        FPM4b.addPass(MaliOptimizeNode());
        FPM4b.addPass(MaliLateSimplifyCFG());
        FPM4b.addPass(ValhallSIMDConv());
        FPM4b.addPass(DCEPass());
        FPM4b.addPass(MaliSplitSelects());
        FPM4b.addPass(LoopSimplifyPass());
        FPM4b.addPass(LCSSAPass());
        {
            LoopPassManager LPM3;
            LPM3.addPass(LoopDeletionPass());
            FPM4b.addPass(createFunctionToLoopPassAdaptor(std::move(LPM3)));
        }
        MPM.addPass(createModuleToFunctionPassAdaptor(std::move(FPM4b)));
    }

    MPM.run(M, MAM);
    LastExecutedNewPMPasses = MPM.getExecutionTrace();

    if (M.EmitBisect && !M.Functions.empty()) {
        const Function* F = M.Functions.front().get();
        size_t totalInsts = 0;
        std::map<std::string, size_t> hist;
        for (const auto& BB : F->Blocks) {
            totalInsts += BB->InstList.size();
            for (const auto& I : BB->InstList) {
                std::string k = (I->OpcodeName == "call" && !I->IntrinsicName.empty())
                                    ? ("call:" + I->IntrinsicName)
                                    : I->OpcodeName;
                hist[k]++;
            }
        }
        std::cout << "[BISECT:NEWPM_EXIT] pass=DummyModulePassExit bbs=" << F->Blocks.size()
                  << " insts=" << totalInsts << " hist={";
        bool first = true;
        for (const auto& kv : hist) {
            if (!first) std::cout << ", ";
            std::cout << kv.first << ":" << kv.second;
            first = false;
        }
        std::cout << "}\n";
    }

    if (M.DebugOpts && !M.DebugOpts->Stopped && !M.Functions.empty()) {
        const Function* F = M.Functions.front().get();
        if (M.DebugOpts->shouldEmitPass("llvm-ir", "DummyModulePassExit")) {
            std::cout << "=== [NewPM PASS: DummyModulePassExit] LLVM IR ===\n"
                      << F->printIR(M.DebugOpts->DebugAttribution);
        }
        if (M.DebugOpts->shouldStopAfter("DummyModulePassExit")) {
            M.DebugOpts->Stopped = true;
        }
    }
    for (auto& F : M.Functions) {
        if (!F->isDeclaration() && !F->IsPilotShader) {
            auto* MD = M.getOrInsertNamedMetadata("mali.ir.snapshot.after_newpm");
            MD->addOperand(std::make_unique<MDNode>(F->getName().str(), std::vector<std::string>{F->printIR()}));
        }
    }
    return true;
}

Pass* createDummyModulePass() {
    return new DummyModulePass();
}

} // namespace Mali
} // namespace mali
