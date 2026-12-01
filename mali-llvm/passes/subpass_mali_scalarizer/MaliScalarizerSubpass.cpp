#include "MaliScalarizerSubpass.h"
#include "mali/MaliIntrinsics.h"

#include <unordered_map>
#include <vector>

namespace mali {
namespace subpass_mali_scalarizer {

namespace {

/// Tracks scalar lane values for each vector SSA value during scalarization.
class PartsCacheTy {
    Function& F;
    std::unordered_map<Value*, std::vector<Value*>> Cache;

public:
    explicit PartsCacheTy(Function& Func) : F(Func) {}

    bool hasParts(Value* V) const {
        return Cache.find(V) != Cache.end();
    }

    void setParts(Value* V, const std::vector<Value*>& Parts) {
        Cache[V] = Parts;
    }

    std::vector<Value*> getOrCreateParts(Value* V, Instruction* InsertBefore) {
        if (!V) return {};
        auto It = Cache.find(V);
        if (It != Cache.end()) return It->second;

        // Unwrap `<1 x T> insertelement undef, %scalar, 0` without erasing the
        // insertelement itself (DCEPass removes it immediately after MaliScalarizer).
        if (auto* InsI = dynamic_cast<Instruction*>(V)) {
            if (InsI->OpcodeName == "insertelement" &&
                InsI->getType() && !InsI->getType()->isVectorTy() &&
                InsI->getNumOperands() >= 2) {
                return {InsI->getOperand(1)};
            }
        }

        Type* Ty = V->getType();
        if (!Ty || !Ty->isVectorTy()) {
            return {V};
        }

        unsigned NumElems = Ty->getNumElements();
        Type* ElemTy = Ty->getElementType();
        LLVMContext& Ctx = F.getParent()->getContext();
        std::vector<Value*> Parts;
        Parts.reserve(NumElems);

        if (V->IsUndef) {
            for (unsigned i = 0; i < NumElems; ++i) {
                Parts.push_back(F.getOrCreateUndef(ElemTy));
            }
            Cache[V] = Parts;
            return Parts;
        }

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

        // Insert extracts immediately after the defining instruction in its parent
        // block, matching r54p3's MaliScalarizer placement right after ld.var.
        Instruction* DefInst = dynamic_cast<Instruction*>(V);
        BasicBlock* TargetBB = InsertBefore ? InsertBefore->Parent : F.Blocks.front().get();
        Instruction* PlaceBefore = InsertBefore;
        if (DefInst && DefInst->Parent && DefInst->OpcodeName != "phi") {
            TargetBB = DefInst->Parent;
            PlaceBefore = nullptr;
            for (size_t k = 0; k + 1 < TargetBB->InstList.size(); ++k) {
                if (TargetBB->InstList[k].get() == DefInst) {
                    PlaceBefore = TargetBB->InstList[k + 1].get();
                    break;
                }
            }
        }

        for (unsigned i = 0; i < NumElems; ++i) {
            auto Ext = std::make_unique<Instruction>(
                "extractelement",
                F.nextName(V->getName().str() + ".scalar.ext" + std::to_string(i)),
                ElemTy);
            Ext->addOperand(V);
            Ext->addOperand(F.getOrCreateConstInt(i, Type::getInt32Ty(Ctx)));
            Instruction* ExtPtr = PlaceBefore
                                      ? TargetBB->insertBefore(PlaceBefore, std::move(Ext))
                                      : TargetBB->insertBeforeTerminator(std::move(Ext));
            Parts.push_back(ExtPtr);
        }
        Cache[V] = Parts;
        return Parts;
    }
};

struct InstrScalarInfo {
    Instruction* Inst = nullptr;
    unsigned NumLanes = 1;
    Type* ScalarResTy = nullptr;
    std::vector<std::vector<Value*>> ScalarOperands;

    InstrScalarInfo(Instruction* I, PartsCacheTy& PartsCache) : Inst(I) {
        if (I->getType() && I->getType()->isVectorTy()) {
            NumLanes = I->getType()->getNumElements();
            ScalarResTy = I->getType()->getElementType();
        } else if (I->getNumOperands() > 0 && I->getOperand(0) &&
                   I->getOperand(0)->getType() && I->getOperand(0)->getType()->isVectorTy()) {
            NumLanes = I->getOperand(0)->getType()->getNumElements();
            ScalarResTy = I->getType() ? I->getType()->getScalarType()
                                       : I->getOperand(0)->getType()->getElementType();
        }
        ScalarOperands.resize(I->getNumOperands());
        for (unsigned opIdx = 0; opIdx < I->getNumOperands(); ++opIdx) {
            Value* Op = I->getOperand(opIdx);
            if (Op && Op->getType() &&
                (Op->getType()->isVectorTy() ||
                 (dynamic_cast<Instruction*>(Op) &&
                  static_cast<Instruction*>(Op)->OpcodeName == "insertelement"))) {
                auto P = PartsCache.getOrCreateParts(Op, I);
                if (I->OpcodeName != "shufflevector" && P.size() < NumLanes && !P.empty()) {
                    P.resize(NumLanes, P.back());
                }
                ScalarOperands[opIdx] = std::move(P);
            } else {
                ScalarOperands[opIdx].assign(NumLanes, Op);
            }
        }
    }
};

bool needsVectorReassembly(const Instruction* I) {
    for (const Instruction* U : I->users()) {
        if (!U) continue;
        if (U->OpcodeName == "extractelement") continue;
        if (shouldScalarizeVectorOp(U)) continue;
        return true;
    }
    return false;
}

Value* assembleVector(
    Function& F,
    Instruction* InsertBefore,
    Type* VecTy,
    const std::vector<Value*>& Lanes,
    PartsCacheTy& PartsCache) {
    LLVMContext& Ctx = F.getParent()->getContext();
    Value* Cur = F.getOrCreateUndef(VecTy);
    for (unsigned lane = 0; lane < Lanes.size(); ++lane) {
        auto Ins = std::make_unique<Instruction>(
            "insertelement",
            F.nextName(InsertBefore->getName().str() + ".vec.ins" + std::to_string(lane)),
            VecTy);
        Ins->addOperand(Cur);
        Ins->addOperand(Lanes[lane]);
        Ins->addOperand(F.getOrCreateConstInt(lane, Type::getInt32Ty(Ctx)));
        Cur = InsertBefore->Parent->insertBefore(InsertBefore, std::move(Ins));
    }
    PartsCache.setParts(Cur, Lanes);
    return Cur;
}

std::string scalarizeIntrinsicName(const Instruction* I, Type* ScalarResTy) {
    const std::string& Name = I->IntrinsicName;
    if (Name.find("llvm.bifrost.isnan.") == 0) {
        return "llvm.bifrost.isnan.i1.f32";
    }
    auto Pos = Name.find(".v");
    if (Pos != std::string::npos) {
        std::string Suffix = (ScalarResTy && ScalarResTy->isIntegerTy(1))  ? ".i1"
                             : (ScalarResTy && ScalarResTy->isIntegerTy()) ? ".i32"
                             : (ScalarResTy && ScalarResTy->isHalfTy())    ? ".f16"
                                                                           : ".f32";
        return Name.substr(0, Pos) + Suffix;
    }
    return Name;
}

class MaliScalarizerImpl {
    Function& F;
    PartsCacheTy PartsCache;
    std::vector<Instruction*> DeadInsts;
    struct DeferredScalarPhi {
        Instruction* OrigPhi = nullptr;
        std::vector<Instruction*> ScalarPhis;
    };
    std::vector<DeferredScalarPhi> DeferredPhis;

    void finishScalarized(Instruction* I, const std::vector<Value*>& Lanes) {
        PartsCache.setParts(I, Lanes);
        if (needsVectorReassembly(I)) {
            Value* Reassembled = assembleVector(F, I, I->getType(), Lanes, PartsCache);
            I->doRAUW(Reassembled);
        }
        DeadInsts.push_back(I);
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
        finishScalarized(I, Lanes);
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
        finishScalarized(I, Lanes);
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
        finishScalarized(I, Lanes);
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
            // Match LLVM/r54p3 Scalarizer: do not copy fast-math flags onto scalarized selects.
            ScalarI->addOperand(Info.ScalarOperands[0][lane]);
            ScalarI->addOperand(Info.ScalarOperands[1][lane]);
            ScalarI->addOperand(Info.ScalarOperands[2][lane]);
            Lanes.push_back(I->Parent->insertBefore(I, std::move(ScalarI)));
        }
        finishScalarized(I, Lanes);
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
            int MaskIdx = (lane < I->ShuffleMask.size()) ? I->ShuffleMask[lane] : static_cast<int>(lane);
            if (MaskIdx < 0) {
                Lanes.push_back(F.getOrCreateUndef(Info.ScalarResTy));
            } else if (static_cast<unsigned>(MaskIdx) < N0) {
                Lanes.push_back(Src0[MaskIdx]);
            } else {
                unsigned Idx1 = static_cast<unsigned>(MaskIdx) - N0;
                Lanes.push_back(Idx1 < Src1.size() ? Src1[Idx1] : Src0[0]);
            }
        }
        finishScalarized(I, Lanes);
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
            finishScalarized(I, Lanes);
            return true;
        }
        return false;
    }

    bool scalarizeExtractElement(Instruction* I) {
        if (I->getNumOperands() < 2) return false;
        Value* VecOp = I->getOperand(0);
        Value* IdxOp = I->getOperand(1);
        if (auto* VecInst = dynamic_cast<Instruction*>(VecOp)) {
            if (!shouldScalarizeVectorOp(VecInst)) return false;
        }
        if (IdxOp && IdxOp->IsConstant && PartsCache.hasParts(VecOp)) {
            auto Parts = PartsCache.getOrCreateParts(VecOp, I);
            int64_t Idx = IdxOp->ConstInt;
            if (Idx >= 0 && static_cast<size_t>(Idx) < Parts.size()) {
                I->doRAUW(Parts[Idx]);
                DeadInsts.push_back(I);
                return true;
            }
        }
        return false;
    }

    bool scalarizeDefault(Instruction* I, const InstrScalarInfo& Info) {
        std::string ScalarIntrin = scalarizeIntrinsicName(I, Info.ScalarResTy);
        bool IsPureMathIntrinsic = (I->IntrinsicName.find("isnan") != std::string::npos);
        std::vector<Value*> Lanes;
        Lanes.reserve(Info.NumLanes);
        for (unsigned lane = 0; lane < Info.NumLanes; ++lane) {
            auto ScalarI = std::make_unique<Instruction>(
                "call",
                F.nextName(I->getName().str() + ".s" + std::to_string(lane)),
                Info.ScalarResTy);
            ScalarI->copyMetadataFrom(*I);
            ScalarI->IntrinsicName = ScalarIntrin;
            ScalarI->ByteOffset = IsPureMathIntrinsic ? 0 : (I->ByteOffset + static_cast<int32_t>(lane * 4));
            for (size_t opIdx = 0; opIdx < Info.ScalarOperands.size(); ++opIdx) {
                if (lane < Info.ScalarOperands[opIdx].size()) {
                    ScalarI->addOperand(Info.ScalarOperands[opIdx][lane]);
                }
            }
            Lanes.push_back(I->Parent->insertBefore(I, std::move(ScalarI)));
        }
        finishScalarized(I, Lanes);
        return true;
    }

    bool scalarizePhi(Instruction* I) {
        if (!I || !I->getType() || !I->getType()->isVectorTy()) return false;
        unsigned NumLanes = I->getType()->getNumElements();
        Type* ScalarTy = I->getType()->getElementType();
        std::vector<Value*> Lanes;
        std::vector<Instruction*> ScalarPhis;
        Lanes.reserve(NumLanes);
        ScalarPhis.reserve(NumLanes);
        for (unsigned lane = 0; lane < NumLanes; ++lane) {
            auto SPhi = std::make_unique<Instruction>(
                "phi",
                F.nextName(I->getName().str() + ".s" + std::to_string(lane)),
                ScalarTy);
            Instruction* Ptr = I->Parent->insertBefore(I, std::move(SPhi));
            Lanes.push_back(Ptr);
            ScalarPhis.push_back(Ptr);
        }
        DeferredPhis.push_back({I, std::move(ScalarPhis)});
        finishScalarized(I, Lanes);
        return true;
    }

    bool scalarize(Instruction* I) {
        if (!shouldScalarizeVectorOp(I)) return false;
        if (I->OpcodeName == "phi") {
            return scalarizePhi(I);
        }
        if (I->OpcodeName == "extractelement") {
            return scalarizeExtractElement(I);
        }
        InstrScalarInfo Info(I, PartsCache);
        if (I->OpcodeName == "insertelement")        return scalarizeInsertElement(I, Info);
        if (I->OpcodeName == "shufflevector")        return scalarizeShuffleVector(I, Info);
        if (I->isBinaryOp())                         return scalarizeBinaryOp(I, Info);
        if (I->isCast() || I->OpcodeName == "fneg")  return scalarizeCast(I, Info);
        if (I->OpcodeName == "fcmp" || I->OpcodeName == "icmp") return scalarizeCmp(I, Info);
        if (I->OpcodeName == "select")               return scalarizeSelect(I, Info);
        if (I->OpcodeName == "call")                 return scalarizeDefault(I, Info);
        return false;
    }

public:
    explicit MaliScalarizerImpl(Function& Func) : F(Func), PartsCache(Func) {}

    bool run() {
        bool Changed = false;
        for (auto& BB : F.Blocks) {
            std::vector<Instruction*> OrigInsts;
            OrigInsts.reserve(BB->InstList.size());
            for (auto& I : BB->InstList) OrigInsts.push_back(I.get());

            for (Instruction* I : OrigInsts) {
                // Lower <2 x i8> -> <2 x half> sitofp/uitofp to @llvm.bifrost.{s,u}itofp.te.v2f16.v2i8
                // matching r54p3's MaliScalarizer on Valhall.
                if (!F.ReferenceR55p0 && (I->OpcodeName == "sitofp" || I->OpcodeName == "uitofp") &&
                    I->getNumOperands() == 1 && I->getOperand(0) && I->getOperand(0)->getType() &&
                    I->getType() && I->getType()->isVectorTy() && I->getType()->getNumElements() == 2 &&
                    I->getType()->getElementType() && I->getType()->getElementType()->isHalfTy() &&
                    I->getOperand(0)->getType()->isVectorTy() && I->getOperand(0)->getType()->getNumElements() == 2 &&
                    I->getOperand(0)->getType()->getElementType() && I->getOperand(0)->getType()->getElementType()->isIntegerTy(8)) {
                    auto CallI = std::make_unique<Instruction>("call", I->getName().str(), I->getType());
                    CallI->IntrinsicName = (I->OpcodeName == "sitofp")
                                               ? "llvm.bifrost.sitofp.te.v2f16.v2i8"
                                               : "llvm.bifrost.uitofp.te.v2f16.v2i8";
                    CallI->addOperand(I->getOperand(0));
                    Instruction* CallPtr = I->Parent->insertBefore(I, std::move(CallI));
                    I->doRAUW(CallPtr);
                    DeadInsts.push_back(I);
                    Changed = true;
                    continue;
                }
                Changed |= scalarize(I);
            }
        }
        // Populate deferred scalar PHI incoming values now that all blocks are scalarized.
        for (auto& DP : DeferredPhis) {
            for (const auto& Inc : DP.OrigPhi->PhiIncoming) {
                BasicBlock* PredBB = Inc.first;
                Value* IncVal = Inc.second;
                Instruction* InsertPt = (PredBB && !PredBB->InstList.empty())
                                            ? PredBB->InstList.back().get()
                                            : nullptr;
                auto Parts = PartsCache.getOrCreateParts(IncVal, InsertPt);
                for (unsigned lane = 0; lane < DP.ScalarPhis.size(); ++lane) {
                    Value* LaneVal = (lane < Parts.size())
                                         ? Parts[lane]
                                         : F.getOrCreateUndef(DP.ScalarPhis[lane]->getType());
                    DP.ScalarPhis[lane]->addOperand(LaneVal);
                    DP.ScalarPhis[lane]->PhiIncoming.push_back({PredBB, LaneVal});
                }
            }
        }
        // Erase dead scalarized instructions in reverse order so earlier
        // instructions whose only users were later scalarized instructions
        // have empty user lists when erased.
        bool ErasedAny = true;
        while (ErasedAny) {
            ErasedAny = false;
            for (auto It = DeadInsts.rbegin(); It != DeadInsts.rend(); ++It) {
                Instruction* Dead = *It;
                if (Dead && Dead->Parent && Dead->use_empty()) {
                    Dead->Parent->eraseInstruction(Dead);
                    *It = nullptr;
                    ErasedAny = true;
                }
            }
        }
        return Changed;
    }
};

} // namespace

bool shouldScalarizeVectorOp(const Instruction* I) {
    if (!I) return false;
    bool HasVecRes = (I->getType() && I->getType()->isVectorTy());
    if (I->getType() && I->getType()->isVectorTy() && I->getType()->getElementType()) {
        Type* ET = I->getType()->getElementType();
        unsigned NE = I->getType()->getNumElements();
        bool IsPacked32 = ((NE == 1 && ET->isHalfTy()) ||
                           (NE == 2 && (ET->isIntegerTy(16) || ET->isHalfTy() || ET->isIntegerTy(8))) ||
                           (NE == 4 && ET->isIntegerTy(8)));
        if (IsPacked32) {
            if (I->OpcodeName == "shufflevector" || I->OpcodeName == "insertelement") return false;
            if (I->OpcodeName == "sext" || I->OpcodeName == "zext" ||
                I->OpcodeName == "sitofp" || I->OpcodeName == "uitofp") return false;
            if (I->OpcodeName == "call" &&
                (I->IntrinsicName.find("llvm.bifrost.fptosi.tz.v2i16") == 0 ||
                 I->IntrinsicName.find("llvm.bifrost.fptoui.tz.v2i16") == 0 ||
                 I->IntrinsicName.find("llvm.bifrost.sitofp.te.v2f16") == 0 ||
                 I->IntrinsicName.find("llvm.bifrost.uitofp.te.v2f16") == 0 ||
                 I->IntrinsicName.find("llvm.abs.v4i8") == 0)) return false;
        }
    }
    if (I->OpcodeName == "extractelement" || I->OpcodeName == "insertelement" || I->OpcodeName == "shufflevector") {
        if (I->OpcodeName == "insertelement" && !HasVecRes) {
            return false;
        }
        return true;
    }
    if (!HasVecRes) return false;
    if (I->OpcodeName == "phi") return HasVecRes;
    if (I->OpcodeName == "call" && !I->IntrinsicName.empty()) {
        if (intrinsics::isTexture2D(I->IntrinsicName) ||
            I->IntrinsicName.find("llvm.mali.tex") != std::string::npos ||
            I->IntrinsicName.find("llvm.mali.ld.var") != std::string::npos ||
            I->IntrinsicName.find("llvm.bifrost.ld.uattr.tex") != std::string::npos ||
            I->IntrinsicName.find("llvm.bifrost.lea.attr") != std::string::npos ||
            I->IntrinsicName.find("llvm.bifrost.st.cvt") != std::string::npos ||
            I->IntrinsicName.find("llvm.bifrost.ld.attr") != std::string::npos ||
            I->IntrinsicName.find("llvm.bifrost.get.vertex.index") != std::string::npos ||
            I->IntrinsicName.find("llvm.bifrost.get.instance.index") != std::string::npos ||
            I->IntrinsicName.find("llvm.bifrost.get.internal.vertex.id") != std::string::npos ||
            I->IntrinsicName.find("llvm.bifrost.st.ucvt") != std::string::npos ||
            I->IntrinsicName.find("llvm.mali.ld.attr") != std::string::npos ||
            I->IntrinsicName.find("llvm.bifrost.2651") != std::string::npos ||
            I->IntrinsicName.find("llvm.bifrost.2662") != std::string::npos ||
            I->IntrinsicName.find("llvm.bifrost.2664") != std::string::npos ||
            (intrinsics::isLdUniform(I->IntrinsicName) && I->getType() && I->getType()->isVectorTy()) ||
            intrinsics::isLdVar(I->IntrinsicName) ||
            I->IntrinsicName.find("llvm.bifrost.2767") != std::string::npos ||
            I->IntrinsicName.find("llvm.bifrost.2826") != std::string::npos ||
            I->IntrinsicName.find("llvm.bifrost.2827") != std::string::npos ||
            intrinsics::isBlend(I->IntrinsicName) ||
            I->IntrinsicName.find("llvm.bifrost.2601") != std::string::npos ||
            I->IntrinsicName.find("llvm.mali.st.buf") != std::string::npos ||
            I->IntrinsicName.find("llvm.mali.st.attr") != std::string::npos ||
            I->IntrinsicName.find("llvm.mali.st.tile") != std::string::npos ||
            I->IntrinsicName.find("llvm.mali.blend") != std::string::npos ||
            I->IntrinsicName.find("llvm.mali.idpadd") != std::string::npos ||
            I->IntrinsicName.find("llvm.mali.mkvec") != std::string::npos ||
            I->IntrinsicName.find("llvm.mali.zs_emit") != std::string::npos) {
            return false;
        }
        return true;
    }
    if (I->OpcodeName == "bitcast" && I->getNumOperands() >= 1 &&
        I->getOperand(0) && !I->getOperand(0)->getType()->isVectorTy()) {
        return false;
    }
    return I->isBinaryOp() || I->isCast() || I->OpcodeName == "fneg" ||
           I->OpcodeName == "fcmp" || I->OpcodeName == "icmp" || I->OpcodeName == "select";
}

bool runMaliScalarizer(Function& F) {
    MaliScalarizerImpl Impl(F);
    return Impl.run();
}

} // namespace subpass_mali_scalarizer
} // namespace mali
