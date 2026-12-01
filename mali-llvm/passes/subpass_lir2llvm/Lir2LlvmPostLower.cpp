#include "Lir2LlvmPostLower.h"

#include "mali/MaliIntrinsics.h"

#include <algorithm>
#include <unordered_set>
#include <vector>

namespace mali {
namespace subpass_lir2llvm {

Value* getOrCreateZeroInitializer(Function* F, Type* VecTy) {
    auto V = std::make_unique<Value>("", VecTy);
    V->IsConstant = true;
    Type* ElemTy = VecTy && VecTy->isVectorTy() ? VecTy->getElementType() : VecTy;
    unsigned N = VecTy && VecTy->isVectorTy() ? VecTy->getNumElements() : 1u;
    for (unsigned i = 0; i < N; ++i) {
        if (ElemTy && ElemTy->isFloatingPointTy()) {
            V->ConstVecElems.push_back(F->getOrCreateConstFloat(0.0, ElemTy));
        } else {
            V->ConstVecElems.push_back(F->getOrCreateConstInt(0, ElemTy));
        }
    }
    Value* Ptr = V.get();
    F->OwnedValues.push_back(std::move(V));
    return Ptr;
}

namespace {

void eraseDeadVectorExtracts(Function* F) {
    if (!F) return;
    for (auto& BB : F->Blocks) {
        for (size_t i = 0; i < BB->InstList.size();) {
            Instruction* I = BB->InstList[i].get();
            if (I->OpcodeName == "extractelement" && I->users().empty()) {
                BB->eraseInstruction(I);
            } else {
                ++i;
            }
        }
    }
}

void moveInstBefore(BasicBlock* BB, Instruction* Inst, Instruction* Target) {
    if (!BB || !Inst || !Target || Inst == Target) return;
    size_t SrcIdx = BB->InstList.size();
    for (size_t i = 0; i < BB->InstList.size(); ++i) {
        if (BB->InstList[i].get() == Inst) {
            SrcIdx = i;
            break;
        }
    }
    if (SrcIdx == BB->InstList.size()) return;
    auto Ptr = std::move(BB->InstList[SrcIdx]);
    BB->InstList.erase(BB->InstList.begin() + static_cast<ptrdiff_t>(SrcIdx));
    BB->insertBefore(Target, std::move(Ptr));
}

void sinkEntrySecondaryLdVarToFirstUse(Function* F, size_t LirBlockOffset) {
    if (!F || F->Blocks.size() <= LirBlockOffset) return;
    BasicBlock* EntryBB = F->Blocks[LirBlockOffset].get();
    for (const auto& Inst : EntryBB->InstList) {
        if (Inst->OpcodeName == "call" && intrinsics::isDiscard(Inst->IntrinsicName)) {
            return;
        }
    }

    std::vector<Instruction*> Candidates;
    for (size_t idx = 6; idx < EntryBB->InstList.size(); ++idx) {
        Instruction* I = EntryBB->InstList[idx].get();
        if (I->OpcodeName == "call" && intrinsics::isLdVar(I->IntrinsicName)) {
            Candidates.push_back(I);
        }
    }

    for (Instruction* LdVar : Candidates) {
        size_t LdIdx = EntryBB->InstList.size();
        for (size_t i = 0; i < EntryBB->InstList.size(); ++i) {
            if (EntryBB->InstList[i].get() == LdVar) {
                LdIdx = i;
                break;
            }
        }
        if (LdIdx == EntryBB->InstList.size()) continue;

        std::vector<Instruction*> ExtInEntry;
        std::unordered_set<Instruction*> GroupSet;
        GroupSet.insert(LdVar);
        for (Instruction* U : LdVar->users()) {
            if (U->Parent == EntryBB && U->OpcodeName == "extractelement") {
                ExtInEntry.push_back(U);
                GroupSet.insert(U);
            }
        }

        size_t EarliestUserIdx = EntryBB->InstList.size();
        for (size_t i = LdIdx + 1; i < EntryBB->InstList.size(); ++i) {
            Instruction* Cand = EntryBB->InstList[i].get();
            if (GroupSet.count(Cand)) continue;
            bool UsesGroup = false;
            for (Value* Op : Cand->Operands) {
                if (auto* OpI = dynamic_cast<Instruction*>(Op)) {
                    if (GroupSet.count(OpI)) {
                        UsesGroup = true;
                        break;
                    }
                }
            }
            if (UsesGroup) {
                EarliestUserIdx = i;
                break;
            }
        }
        if (EarliestUserIdx == EntryBB->InstList.size()) continue;

        bool HasInterveningOp = false;
        for (size_t i = LdIdx + 1; i < EarliestUserIdx; ++i) {
            Instruction* Mid = EntryBB->InstList[i].get();
            if (!GroupSet.count(Mid)) {
                HasInterveningOp = true;
                break;
            }
        }
        if (!HasInterveningOp) continue;

        Instruction* FirstUser = EntryBB->InstList[EarliestUserIdx].get();
        std::vector<Instruction*> ToMove;
        if (LdVar->getNumOperands() >= 3) {
            if (auto* AttrI = dynamic_cast<Instruction*>(LdVar->getOperand(2))) {
                if (AttrI->Parent == EntryBB && AttrI->users().size() == 1) {
                    ToMove.push_back(AttrI);
                }
            }
        }
        if (LdVar->getNumOperands() >= 2) {
            if (auto* BaryI = dynamic_cast<Instruction*>(LdVar->getOperand(1))) {
                if (BaryI->Parent == EntryBB && BaryI->users().size() == 1) {
                    ToMove.push_back(BaryI);
                }
            }
        }
        ToMove.push_back(LdVar);
        for (Instruction* ExtI : ExtInEntry) {
            ToMove.push_back(ExtI);
        }
        for (Instruction* Mv : ToMove) {
            moveInstBefore(EntryBB, Mv, FirstUser);
        }
    }
}

void sinkCrossBlockExtractsAndRecip(Function* F, size_t LirBlockOffset) {
    if (!F) return;
    for (size_t bidx = LirBlockOffset + 1; bidx < F->Blocks.size(); ++bidx) {
        BasicBlock* BB = F->Blocks[bidx].get();
        std::vector<std::pair<Instruction*, Instruction*>> Moves;
        for (size_t i = 0; i < BB->InstList.size(); ++i) {
            Instruction* I = BB->InstList[i].get();
            bool IsCandidate = false;
            if (I->OpcodeName == "extractelement" && I->getNumOperands() >= 1) {
                if (auto* SrcI = dynamic_cast<Instruction*>(I->getOperand(0))) {
                    if (SrcI->Parent != BB) {
                        IsCandidate = true;
                    }
                }
            } else if (I->OpcodeName == "call" &&
                       I->IntrinsicName.find("recip.fast") != std::string::npos) {
                IsCandidate = true;
            }
            if (!IsCandidate) continue;

            Instruction* FirstUser = nullptr;
            for (size_t j = i + 1; j < BB->InstList.size(); ++j) {
                Instruction* Cand = BB->InstList[j].get();
                for (Value* Op : Cand->Operands) {
                    if (Op == I) {
                        FirstUser = Cand;
                        break;
                    }
                }
                if (FirstUser) break;
            }
            if (FirstUser && FirstUser->OpcodeName != "phi") {
                Moves.push_back({I, FirstUser});
            }
        }
        for (const auto& M : Moves) {
            moveInstBefore(BB, M.first, M.second);
        }
    }
}

struct BlendReturnSite {
    BasicBlock* BB = nullptr;
    Instruction* BDesc = nullptr;
    Instruction* Blend = nullptr;
    Instruction* Ret = nullptr;
    Value* VecVal = nullptr;
    Value* CovVal = nullptr;
};

void unifyFragmentBlendReturns(Function* F, size_t LirBlockOffset) {
    if (!F || F->Blocks.size() <= LirBlockOffset + 1) return;

    std::vector<BlendReturnSite> Sites;
    for (size_t bi = LirBlockOffset; bi < F->Blocks.size(); ++bi) {
        BasicBlock* BB = F->Blocks[bi].get();
        if (BB->InstList.size() < 3) continue;
        size_t N = BB->InstList.size();
        Instruction* Ret = BB->InstList[N - 1].get();
        Instruction* Blend = BB->InstList[N - 2].get();
        Instruction* BDesc = BB->InstList[N - 3].get();
        if (Ret->OpcodeName != "ret" || !Ret->Operands.empty()) continue;
        if (Blend->OpcodeName != "call" || !intrinsics::isBlend(Blend->IntrinsicName) ||
            Blend->getNumOperands() < 3) {
            continue;
        }
        if (BDesc->OpcodeName != "call" ||
            BDesc->IntrinsicName.find("get.internal.blend.descriptor") == std::string::npos ||
            Blend->getOperand(1) != BDesc) {
            continue;
        }
        Value* VecVal = Blend->getOperand(0);
        if (!VecVal || !VecVal->getType() || !VecVal->getType()->isVectorTy()) continue;
        Sites.push_back({BB, BDesc, Blend, Ret, VecVal, Blend->getOperand(2)});
    }
    if (Sites.size() < 2) return;

    const std::string& FirstBlendName = Sites[0].Blend->IntrinsicName;
    int FirstByteOffset = Sites[0].Blend->ByteOffset;
    Value* FirstCov = Sites[0].CovVal;
    Type* VecTy = Sites[0].VecVal->getType();
    for (size_t i = 1; i < Sites.size(); ++i) {
        if (Sites[i].Blend->IntrinsicName != FirstBlendName ||
            Sites[i].Blend->ByteOffset != FirstByteOffset ||
            Sites[i].CovVal != FirstCov ||
            Sites[i].VecVal->getType() != VecTy) {
            return;
        }
    }

    // Detect if a single conditional header branches directly to two return sites (diamond).
    BasicBlock* DiamondTrue = nullptr;
    BasicBlock* DiamondFalse = nullptr;
    if (Sites.size() == 2) {
        for (size_t bi = LirBlockOffset; bi < F->Blocks.size(); ++bi) {
            BasicBlock* Hdr = F->Blocks[bi].get();
            if (Hdr->InstList.empty()) continue;
            Instruction* Term = Hdr->InstList.back().get();
            if (Term->OpcodeName != "condbr" || Term->getNumOperands() < 3) continue;
            auto* TBB = dynamic_cast<BasicBlock*>(Term->getOperand(1));
            auto* FBB = dynamic_cast<BasicBlock*>(Term->getOperand(2));
            if ((TBB == Sites[0].BB && FBB == Sites[1].BB) ||
                (TBB == Sites[1].BB && FBB == Sites[0].BB)) {
                DiamondTrue = TBB;
                DiamondFalse = FBB;
                break;
            }
        }
    }

    if (DiamondFalse && Sites[0].BB != DiamondFalse) {
        std::swap(Sites[0], Sites[1]);
    }

    LLVMContext& LC = F->getParent()->getContext();
    Type* VoidT = Type::getVoidTy(LC);
    Type* I32 = Type::getInt32Ty(LC);
    Type* I64 = Type::getInt64Ty(LC);
    BasicBlock* ExitBB = F->createBasicBlock("blend_exit");

    auto Phi = std::make_unique<Instruction>("phi", "blend.phi", VecTy);
    for (const auto& S : Sites) {
        Phi->addOperand(S.VecVal);
        Phi->PhiIncoming.push_back({S.BB, S.VecVal});
    }
    Value* PhiVal = ExitBB->appendInst(std::move(Phi));

    auto NewBDesc = std::make_unique<Instruction>("call", "blend_desc", I64);
    NewBDesc->IntrinsicName = Sites[0].BDesc->IntrinsicName;
    NewBDesc->addOperand(F->getOrCreateConstInt(0, I32));
    Value* NewBDescVal = ExitBB->appendInst(std::move(NewBDesc));

    auto NewBlend = std::make_unique<Instruction>("call", "", VoidT);
    NewBlend->IntrinsicName = FirstBlendName;
    NewBlend->ByteOffset = FirstByteOffset;
    NewBlend->addOperand(PhiVal);
    NewBlend->addOperand(NewBDescVal);
    NewBlend->addOperand(FirstCov);
    ExitBB->appendInst(std::move(NewBlend));

    auto NewRet = std::make_unique<Instruction>("ret", "", VoidT);
    ExitBB->appendInst(std::move(NewRet));

    for (const auto& S : Sites) {
        S.BB->eraseInstruction(S.Ret);
        S.BB->eraseInstruction(S.Blend);
        S.BB->eraseInstruction(S.BDesc);
        auto Br = std::make_unique<Instruction>("br", "", VoidT);
        Br->addOperand(ExitBB);
        S.BB->appendInst(std::move(Br));
        S.BB->Successors.push_back(ExitBB);
        ExitBB->Predecessors.push_back(S.BB);
    }

    // Match r54p3 diamond layout: place false branch, then exit block, then true branch.
    if (DiamondTrue && DiamondFalse) {
        auto extractBlock = [&](BasicBlock* Target) -> std::unique_ptr<BasicBlock> {
            for (auto it = F->Blocks.begin(); it != F->Blocks.end(); ++it) {
                if (it->get() == Target) {
                    auto Ptr = std::move(*it);
                    F->Blocks.erase(it);
                    return Ptr;
                }
            }
            return nullptr;
        };
        auto FalsePtr = extractBlock(DiamondFalse);
        auto ExitPtr = extractBlock(ExitBB);
        auto TruePtr = extractBlock(DiamondTrue);
        if (FalsePtr) F->Blocks.push_back(std::move(FalsePtr));
        if (ExitPtr) F->Blocks.push_back(std::move(ExitPtr));
        if (TruePtr) F->Blocks.push_back(std::move(TruePtr));
    }
}

} // namespace

void runR54FragmentPostLowerCleanup(
    Function* F,
    const cmpbe::cmpbe_shader_context* Ctx,
    size_t LirBlockOffset,
    bool HasDiscardInShader) {
    if (!F || !Ctx || Ctx->reference_r55p0 || Ctx->stage != cmpbe::ShaderStage::Fragment) {
        return;
    }
    eraseDeadVectorExtracts(F);
    if (!HasDiscardInShader) {
        sinkEntrySecondaryLdVarToFirstUse(F, LirBlockOffset);
        sinkCrossBlockExtractsAndRecip(F, LirBlockOffset);
        unifyFragmentBlendReturns(F, LirBlockOffset);
    }
}

} // namespace subpass_lir2llvm
} // namespace mali
