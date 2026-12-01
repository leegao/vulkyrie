#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "mali/MaliIntrinsics.h"
#include "mali/MaliLegacyPasses.h"
#include "mali/MaliMetadata.h"
#include "mali/MaliNewPMPasses.h"
#include "mali/MaliPassFramework.h"
#include "mali/StaticPassManager.h"
#include "subpass_mali_scalarizer/MaliScalarizerSubpass.h"

namespace mali {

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
                    mali::intrinsics::isDiscard(TrueBB->InstList[0]->IntrinsicName)) {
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
            // Check PHI references to BB. If BB has a single predecessor Pred that is not
            // already an incoming block on any PHI referencing BB, we can safely fold BB and
            // retarget those PHI incoming edges from BB -> Pred (standard SimplifyCFG).
            bool ReferencedByPhi = false;
            bool CanRetargetPhi = (BB->Predecessors.size() == 1 && BB->Predecessors[0] != BB &&
                                   BB->Predecessors[0] != Target);
            BasicBlock* SinglePred = CanRetargetPhi ? BB->Predecessors[0] : nullptr;
            for (const auto& AnyBB : F.Blocks) {
                for (const auto& AnyI : AnyBB->InstList) {
                    if (AnyI->OpcodeName == "phi") {
                        bool HasBB = false;
                        bool HasPred = false;
                        for (const auto& inc : AnyI->PhiIncoming) {
                            if (inc.first == BB) HasBB = true;
                            if (SinglePred && inc.first == SinglePred) HasPred = true;
                        }
                        if (HasBB) {
                            ReferencedByPhi = true;
                            if (!CanRetargetPhi || AnyBB.get() != Target || HasPred) {
                                CanRetargetPhi = false;
                            }
                        }
                    }
                }
            }
            if (ReferencedByPhi && !CanRetargetPhi) continue;
            if (ReferencedByPhi && CanRetargetPhi) {
                for (auto& AnyI : Target->InstList) {
                    if (AnyI->OpcodeName == "phi") {
                        for (auto& inc : AnyI->PhiIncoming) {
                            if (inc.first == BB) inc.first = SinglePred;
                        }
                    }
                }
            }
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
    // Match r54p3 CFG block ordering: in a triangle (Header -> Then -> Merge, Header -> Merge)
    // where Merge is an exit block (ret) and Then is a single-predecessor side block ending in br Merge,
    // place Merge before Then in the function block list.
    if (!F.ReferenceR55p0 && F.Blocks.size() >= 3) {
        for (size_t hi = 0; hi < F.Blocks.size(); ++hi) {
            BasicBlock* Hdr = F.Blocks[hi].get();
            Instruction* HT = Hdr->getTerminator();
            if (!HT || HT->OpcodeName != "condbr" || HT->getNumOperands() < 3) continue;
            auto* TrueBB = dynamic_cast<BasicBlock*>(HT->getOperand(1));
            auto* FalseBB = dynamic_cast<BasicBlock*>(HT->getOperand(2));
            if (!TrueBB || !FalseBB || TrueBB == FalseBB) continue;
            Instruction* TT = TrueBB->getTerminator();
            Instruction* FT = FalseBB->getTerminator();
            if (!TT || !FT) continue;
            if (TT->OpcodeName == "br" && TT->getNumOperands() == 1 && TT->getOperand(0) == FalseBB &&
                FT->OpcodeName == "ret") {
                size_t ti = F.Blocks.size(), fi = F.Blocks.size();
                for (size_t k = 0; k < F.Blocks.size(); ++k) {
                    if (F.Blocks[k].get() == TrueBB) ti = k;
                    if (F.Blocks[k].get() == FalseBB) fi = k;
                }
                if (ti < fi && fi < F.Blocks.size()) {
                    auto MergePtr = std::move(F.Blocks[fi]);
                    F.Blocks.erase(F.Blocks.begin() + static_cast<long>(fi));
                    F.Blocks.insert(F.Blocks.begin() + static_cast<long>(ti), std::move(MergePtr));
                    Changed = true;
                    break;
                }
            }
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
        auto isKnownNonNegativeFloat = [](Value* V, auto& self, int Depth) -> bool {
            if (!V || Depth > 6) return false;
            if (V->IsConstant && V->getType() && V->getType()->isFloatingPointTy()) {
                return !std::isnan(V->ConstFP) && V->ConstFP >= 0.0;
            }
            auto* Inst = dynamic_cast<Instruction*>(V);
            if (!Inst) return false;
            if (Inst->OpcodeName == "call" && Inst->IntrinsicName.find("llvm.maxnum") == 0 &&
                Inst->getNumOperands() >= 2) {
                return self(Inst->getOperand(0), self, Depth + 1) ||
                       self(Inst->getOperand(1), self, Depth + 1);
            }
            if (Inst->OpcodeName == "call" && Inst->IntrinsicName.find("llvm.minnum") == 0 &&
                Inst->getNumOperands() >= 2) {
                return self(Inst->getOperand(0), self, Depth + 1) &&
                       self(Inst->getOperand(1), self, Depth + 1);
            }
            return false;
        };
        for (auto it = BB->InstList.begin(); it != BB->InstList.end();) {
            Instruction* I = it->get();
            // Trivial PHI elimination: phi [v, bb1], [v, bb2], ... -> v
            if (I->OpcodeName == "phi" && !I->PhiIncoming.empty()) {
                Value* CommonVal = nullptr;
                bool AllSame = true;
                for (const auto& inc : I->PhiIncoming) {
                    Value* V = inc.second;
                    if (!V || V == I) continue;
                    if (!CommonVal) CommonVal = V;
                    else if (CommonVal != V) { AllSame = false; break; }
                }
                if (AllSame && CommonVal) {
                    I->doRAUW(CommonVal);
                    for (Value* Op : I->Operands) if (Op) Op->removeUser(I);
                    it = BB->InstList.erase(it);
                    Changed = true;
                    continue;
                }
            }
            // SimplifyInstruction-equivalent folds in GVNPass:
            //   0) bitcast T (bitcast U X to T) to U -> X
            if (I->OpcodeName == "bitcast" && I->getNumOperands() == 1) {
                if (auto* Inner = dynamic_cast<Instruction*>(I->getOperand(0))) {
                    if (Inner->OpcodeName == "bitcast" && Inner->getNumOperands() == 1 &&
                        Inner->getOperand(0) && I->getType() && Inner->getOperand(0)->getType() &&
                        I->getType()->str() == Inner->getOperand(0)->getType()->str()) {
                        Value* Orig = Inner->getOperand(0);
                        I->doRAUW(Orig);
                        I->setOperand(0, nullptr);
                        it = BB->InstList.erase(it);
                        Changed = true;
                        continue;
                    }
                }
            }
            //   0b) mul(1, x) / mul(x, 1) -> x and add(0, x) / add(x, 0) -> x
            if ((I->OpcodeName == "mul" || I->OpcodeName == "add") && I->getNumOperands() == 2 &&
                I->getOperand(0) && I->getOperand(1)) {
                int64_t Identity = (I->OpcodeName == "mul") ? 1 : 0;
                Value* Repl = nullptr;
                if (I->getOperand(0)->IsConstant && I->getOperand(0)->ConstInt == Identity)
                    Repl = I->getOperand(1);
                else if (I->getOperand(1)->IsConstant && I->getOperand(1)->ConstInt == Identity)
                    Repl = I->getOperand(0);
                if (Repl) {
                    I->doRAUW(Repl);
                    I->setOperand(0, nullptr);
                    I->setOperand(1, nullptr);
                    it = BB->InstList.erase(it);
                    Changed = true;
                    continue;
                }
            }
            //   1) isnan(const_fp) -> const i1 (false for finite constants)
            if (I->OpcodeName == "call" && I->IntrinsicName.find("isnan") != std::string::npos &&
                I->getNumOperands() == 1 && I->getOperand(0) && I->getOperand(0)->IsConstant &&
                I->getOperand(0)->getType() && I->getOperand(0)->getType()->isFloatingPointTy() &&
                I->getType() && I->getType()->isIntegerTy(1)) {
                Value* ResC = F.getOrCreateConstInt(std::isnan(I->getOperand(0)->ConstFP) ? 1 : 0, I->getType());
                I->replaceAllUsesWith(ResC);
                for (Value* Op : I->Operands) if (Op) Op->removeUser(I);
                it = BB->InstList.erase(it);
                Changed = true;
                continue;
            }
            //   2) fcmp olt x, 0.0 -> false when x is proven >= 0.0 (via maxnum/minnum clamp chain)
            if (I->OpcodeName == "fcmp" && I->CmpPredicate == "olt" && I->getNumOperands() == 2 &&
                I->getOperand(1) && I->getOperand(1)->IsConstant &&
                I->getOperand(1)->getType() && I->getOperand(1)->getType()->isFloatingPointTy() &&
                I->getOperand(1)->ConstFP <= 0.0 &&
                isKnownNonNegativeFloat(I->getOperand(0), isKnownNonNegativeFloat, 0)) {
                Value* FalseC = F.getOrCreateConstInt(0, I->getType());
                I->replaceAllUsesWith(FalseC);
                for (Value* Op : I->Operands) if (Op) Op->removeUser(I);
                it = BB->InstList.erase(it);
                Changed = true;
                continue;
            }
            //   3) or i1 x, false -> x  and  or i1 false, x -> x
            if (I->OpcodeName == "or" && I->getNumOperands() == 2 &&
                I->getType() && I->getType()->isIntegerTy(1)) {
                Value* A = I->getOperand(0);
                Value* B = I->getOperand(1);
                if (A && A->IsConstant && A->ConstInt == 0) {
                    I->replaceAllUsesWith(B);
                    for (Value* Op : I->Operands) if (Op) Op->removeUser(I);
                    it = BB->InstList.erase(it);
                    Changed = true;
                    continue;
                }
                if (B && B->IsConstant && B->ConstInt == 0) {
                    I->replaceAllUsesWith(A);
                    for (Value* Op : I->Operands) if (Op) Op->removeUser(I);
                    it = BB->InstList.erase(it);
                    Changed = true;
                    continue;
                }
            }
            if (I->isBinaryOp() || I->OpcodeName == "bitcast" || I->OpcodeName == "extractelement" ||
                (!F.ReferenceR55p0 && F.StageKind == "compute" && I->OpcodeName == "zext") ||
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
            auto isAllocaPtr = [](Value* Ptr) -> bool {
                if (!Ptr) return false;
                if (Ptr->getType() && Ptr->getType()->isPointerTy() && Ptr->getType()->getPointerAddressSpace() != 0)
                    return false;
                auto* PI = dynamic_cast<Instruction*>(Ptr);
                return PI && PI->OpcodeName == "alloca";
            };
            if (I->OpcodeName == "store" && I->getNumOperands() >= 2 && isAllocaPtr(I->getOperand(1))) {
                AllocaVal[I->getOperand(1)] = I->getOperand(0);
                for (Value* Op : I->Operands) if (Op) Op->removeUser(I);
                it = BB->InstList.erase(it);
                Changed = true;
                continue;
            } else if (I->OpcodeName == "load" && I->getNumOperands() >= 1 && isAllocaPtr(I->getOperand(0))) {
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


} // namespace mali
