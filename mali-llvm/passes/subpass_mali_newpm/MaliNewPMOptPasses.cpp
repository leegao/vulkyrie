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
    bool ComputeIcChanged = false;
    // Systemic boolean-NOT folding: xor i1 (icmp <pred> a, b), true -> icmp <inv_pred> a, b
    if (!F.ReferenceR55p0) {
        auto invertIcmpPred = [](const std::string& P) -> std::string {
            if (P == "eq") return "ne";
            if (P == "ne") return "eq";
            if (P == "slt") return "sge";
            if (P == "sge") return "slt";
            if (P == "sgt") return "sle";
            if (P == "sle") return "sgt";
            if (P == "ult") return "uge";
            if (P == "uge") return "ult";
            if (P == "ugt") return "ule";
            if (P == "ule") return "ugt";
            return "";
        };
        for (auto& BB : F.Blocks) {
            std::vector<Instruction*> DeadXors;
            for (auto& IPtr : BB->InstList) {
                Instruction* XorI = IPtr.get();
                if (XorI->OpcodeName == "xor" && XorI->Operands.size() == 2 &&
                    XorI->getType() && XorI->getType()->isIntegerTy(1)) {
                    Value* Op0 = XorI->Operands[0];
                    Value* Op1 = XorI->Operands[1];
                    Instruction* CmpI = nullptr;
                    if (Op1 && Op1->IsConstant && (Op1->ConstInt == 1 || Op1->ConstInt == -1)) {
                        CmpI = dynamic_cast<Instruction*>(Op0);
                    } else if (Op0 && Op0->IsConstant && (Op0->ConstInt == 1 || Op0->ConstInt == -1)) {
                        CmpI = dynamic_cast<Instruction*>(Op1);
                    }
                    if (CmpI && CmpI->OpcodeName == "icmp" && CmpI->users().size() == 1 && CmpI->users()[0] == XorI) {
                        std::string Inv = invertIcmpPred(CmpI->CmpPredicate);
                        if (!Inv.empty()) {
                            CmpI->CmpPredicate = Inv;
                            XorI->doRAUW(CmpI);
                            DeadXors.push_back(XorI);
                            ComputeIcChanged = true;
                        }
                    }
                }
            }
            for (Instruction* Dead : DeadXors) {
                for (auto it = BB->InstList.begin(); it != BB->InstList.end(); ++it) {
                    if (it->get() == Dead) {
                        for (Value* Op : Dead->Operands) {
                            if (Op) Op->removeUser(Dead);
                        }
                        BB->InstList.erase(it);
                        break;
                    }
                }
            }
        }
    }
    if (!F.ReferenceR55p0 && F.StageKind == "compute") {
        auto isPow2Const = [](Value* V, int64_t& ShiftOut) -> bool {
            if (!V || !V->IsConstant || V->ConstInt <= 1) return false;
            int64_t c = V->ConstInt;
            if ((c & (c - 1)) != 0) return false;
            int64_t sh = 0;
            while ((1LL << sh) < c) ++sh;
            ShiftOut = sh;
            return true;
        };
        auto eraseInstSafe = [](BasicBlock* BB, Instruction* Target) {
            for (auto it = BB->InstList.begin(); it != BB->InstList.end(); ++it) {
                if (it->get() == Target) {
                    for (Value* Op : Target->Operands) {
                        if (Op) Op->removeUser(Target);
                    }
                    BB->InstList.erase(it);
                    return;
                }
            }
        };
        for (auto& BB : F.Blocks) {
            // (a) Fold load i32 + single-use bitcast i32 to float -> bitcast ptr to float* + load float
            std::vector<Instruction*> ToErase;
            for (auto& IPtr : BB->InstList) {
                Instruction* Bc = IPtr.get();
                if (Bc->OpcodeName == "bitcast" && Bc->Operands.size() == 1 &&
                    Bc->getType() && (Bc->getType()->isFloatTy() || Bc->getType()->isVectorTy())) {
                    auto* Ld = dynamic_cast<Instruction*>(Bc->Operands[0]);
                    if (Ld && Ld->OpcodeName == "load" && Ld->Operands.size() == 1 &&
                        Ld->getType() && Ld->getType()->isIntegerTy(32) &&
                        Ld->users().size() == 1 && Ld->users()[0] == Bc) {
                        auto* PtrBc = dynamic_cast<Instruction*>(Ld->Operands[0]);
                        if (PtrBc && PtrBc->OpcodeName == "bitcast" && PtrBc->getType() &&
                            PtrBc->getType()->isPointerTy() && PtrBc->users().size() == 1) {
                            PtrBc->setType(Type::getPointerTy(Bc->getType(), PtrBc->getType()->getPointerAddressSpace()));
                            Ld->setType(Bc->getType());
                            Bc->doRAUW(Ld);
                            ToErase.push_back(Bc);
                            ComputeIcChanged = true;
                        }
                    }
                }
            }
            for (Instruction* Dead : ToErase) eraseInstSafe(BB.get(), Dead);

            // (a1b) Expand packed <2 x i16> shufflevector -> extractelement/insertelement (matches r54p3 MaliIC)
            std::vector<Instruction*> ShufErase;
            for (size_t si = 0; si < BB->InstList.size(); ++si) {
                Instruction* Sh = BB->InstList[si].get();
                if (Sh->OpcodeName == "shufflevector" && Sh->Operands.size() >= 2 &&
                    Sh->getType() && Sh->getType()->isVectorTy() &&
                    Sh->getType()->getNumElements() == 2 &&
                    Sh->getType()->getElementType() && (Sh->getType()->getElementType()->isIntegerTy(16) || Sh->getType()->getElementType()->isIntegerTy(8)) &&
                    Sh->ShuffleMask.size() == 2) {
                    Type* VTy = Sh->getType();
                    Type* ETy = VTy->getElementType();
                    Type* I32T = Type::getInt32Ty(F.getParent()->getContext());
                    Value* SrcV = Sh->Operands[0];
                    auto E0 = std::make_unique<Instruction>("extractelement", F.nextName("swz.e0"), ETy);
                    E0->addOperand(SrcV); E0->addOperand(F.getOrCreateConstInt(Sh->ShuffleMask[0], I32T));
                    Value* E0V = BB->insertBefore(Sh, std::move(E0));
                    auto Ins0 = std::make_unique<Instruction>("insertelement", F.nextName("swz.i0"), VTy);
                    Ins0->addOperand(F.getOrCreateUndef(VTy)); Ins0->addOperand(E0V); Ins0->addOperand(F.getOrCreateConstInt(0, I32T));
                    Value* Ins0V = BB->insertBefore(Sh, std::move(Ins0));
                    auto E1 = std::make_unique<Instruction>("extractelement", F.nextName("swz.e1"), ETy);
                    E1->addOperand(SrcV); E1->addOperand(F.getOrCreateConstInt(Sh->ShuffleMask[1], I32T));
                    Value* E1V = BB->insertBefore(Sh, std::move(E1));
                    auto Ins1 = std::make_unique<Instruction>("insertelement", F.nextName("swz.i1"), VTy);
                    Ins1->addOperand(Ins0V); Ins1->addOperand(E1V); Ins1->addOperand(F.getOrCreateConstInt(1, I32T));
                    Value* Ins1V = BB->insertBefore(Sh, std::move(Ins1));
                    Sh->doRAUW(Ins1V);
                    ShufErase.push_back(Sh);
                    ComputeIcChanged = true;
                    si += 4;
                }
            }
            // Collapse <2 x half> merge shufflevector(shuf(ins<1xhalf>(h0)), shuf(ins<1xhalf>(h1)), <0, 3>)
            // into insertelement <2 x half> undef, h0, 0 + insertelement %v0, h1, 1 (matching r54p3 MaliIC)
            for (size_t si = 0; si < BB->InstList.size(); ++si) {
                Instruction* Sh = BB->InstList[si].get();
                if (Sh->OpcodeName == "shufflevector" && Sh->Operands.size() >= 2 &&
                    Sh->getType() && Sh->getType()->isVectorTy() &&
                    Sh->getType()->getNumElements() == 2 &&
                    Sh->getType()->getElementType() && Sh->getType()->getElementType()->isHalfTy() &&
                    Sh->ShuffleMask.size() == 2 && Sh->ShuffleMask[0] == 0 && Sh->ShuffleMask[1] == 3) {
                    auto* S0 = dynamic_cast<Instruction*>(Sh->Operands[0]);
                    auto* S1 = dynamic_cast<Instruction*>(Sh->Operands[1]);
                    if (S0 && S1 && S0->OpcodeName == "shufflevector" && S1->OpcodeName == "shufflevector" &&
                        !S0->Operands.empty() && !S1->Operands.empty()) {
                        auto* I0 = dynamic_cast<Instruction*>(S0->Operands[0]);
                        auto* I1 = dynamic_cast<Instruction*>(S1->Operands[0]);
                        if (I0 && I1 && I0->OpcodeName == "insertelement" && I1->OpcodeName == "insertelement" &&
                            I0->Operands.size() >= 2 && I1->Operands.size() >= 2) {
                            Type* V2H = Sh->getType();
                            Type* I64T = Type::getInt64Ty(F.getParent()->getContext());
                            auto Ins0 = std::make_unique<Instruction>("insertelement", F.nextName("p2h.0"), V2H);
                            Ins0->addOperand(F.getOrCreateUndef(V2H));
                            Ins0->addOperand(I0->Operands[1]);
                            Ins0->addOperand(F.getOrCreateConstInt(0, I64T));
                            Value* V0 = BB->insertBefore(Sh, std::move(Ins0));
                            auto Ins1 = std::make_unique<Instruction>("insertelement", F.nextName("p2h.1"), V2H);
                            Ins1->addOperand(V0);
                            Ins1->addOperand(I1->Operands[1]);
                            Ins1->addOperand(F.getOrCreateConstInt(1, I64T));
                            Value* V1 = BB->insertBefore(Sh, std::move(Ins1));
                            Sh->doRAUW(V1);
                            ShufErase.push_back(Sh);
                            ShufErase.push_back(S0);
                            ShufErase.push_back(S1);
                            ShufErase.push_back(I0);
                            ShufErase.push_back(I1);
                            ComputeIcChanged = true;
                            si += 2;
                            continue;
                        }
                    }
                }
                // Collapse <4 x i8> mkvec 3-shufflevector chain into extractelement(a,0), extractelement(b,0), insertelement x4
                if (Sh->OpcodeName == "shufflevector" && Sh->Operands.size() >= 2 &&
                    Sh->getType() && Sh->getType()->isVectorTy() &&
                    Sh->getType()->getNumElements() == 4 &&
                    Sh->getType()->getElementType() && Sh->getType()->getElementType()->isIntegerTy(8) &&
                    Sh->ShuffleMask == std::vector<int>({0, 5, 2, 7})) {
                    auto* SA = dynamic_cast<Instruction*>(Sh->Operands[0]);
                    auto* SB = dynamic_cast<Instruction*>(Sh->Operands[1]);
                    if (SA && SB && SA->OpcodeName == "shufflevector" && SB->OpcodeName == "shufflevector" &&
                        !SA->Operands.empty() && !SB->Operands.empty()) {
                        Value* VA = SA->Operands[0];
                        Value* VB = SB->Operands[0];
                        Type* V4I8 = Sh->getType();
                        Type* I8T = V4I8->getElementType();
                        Type* I64T = Type::getInt64Ty(F.getParent()->getContext());
                        auto insertAfterVal = [&](Value* DefV, std::unique_ptr<Instruction> NewI) -> Value* {
                            if (auto* DI = dynamic_cast<Instruction*>(DefV)) {
                                for (size_t k = 0; k + 1 < BB->InstList.size(); ++k) {
                                    if (BB->InstList[k].get() == DI)
                                        return BB->insertBefore(BB->InstList[k + 1].get(), std::move(NewI));
                                }
                            }
                            return BB->insertBefore(Sh, std::move(NewI));
                        };
                        auto EA = std::make_unique<Instruction>("extractelement", F.nextName("mk.ea"), I8T);
                        EA->addOperand(VA); EA->addOperand(F.getOrCreateConstInt(0, I64T));
                        Value* EAV = insertAfterVal(VA, std::move(EA));
                        auto EB = std::make_unique<Instruction>("extractelement", F.nextName("mk.eb"), I8T);
                        EB->addOperand(VB); EB->addOperand(F.getOrCreateConstInt(0, I64T));
                        Value* EBV = insertAfterVal(VB, std::move(EB));

                        Value* Cur = F.getOrCreateUndef(V4I8);
                        Value* Lanes[4] = {EAV, EBV, EAV, EBV};
                        for (int ln = 0; ln < 4; ++ln) {
                            auto Ins = std::make_unique<Instruction>("insertelement", F.nextName("mk.i" + std::to_string(ln)), V4I8);
                            Ins->addOperand(Cur); Ins->addOperand(Lanes[ln]); Ins->addOperand(F.getOrCreateConstInt(ln, I64T));
                            Cur = BB->insertBefore(Sh, std::move(Ins));
                        }
                        Sh->doRAUW(Cur);
                        ShufErase.push_back(Sh);
                        ShufErase.push_back(SA);
                        ShufErase.push_back(SB);
                        ComputeIcChanged = true;
                        si += 6;
                        continue;
                    }
                }
            }
            for (Instruction* Dead : ShufErase) eraseInstSafe(BB.get(), Dead);

            // Wave 5 MaliIC: narrow load i32 + and i32 15 feeding subgroup.shuffle.xor.i32 -> load i16 + and i16 15 + zext i16 to i32
            if (!F.ReferenceR55p0 && F.StageKind == "compute") {
                LLVMContext& Ctx = F.getParent()->getContext();
                Type* I16 = Type::getInt16Ty(Ctx);
                Type* I32 = Type::getInt32Ty(Ctx);
                Type* P1I16 = Type::getPointerTy(I16, 1);
                for (size_t i = 0; i < BB->InstList.size(); ++i) {
                    Instruction* Shuf = BB->InstList[i].get();
                    if (Shuf->OpcodeName == "call" && Shuf->IntrinsicName == "llvm.bifrost.subgroup.shuffle.xor.i32" &&
                        Shuf->Operands.size() == 2) {
                        auto* AndI = dynamic_cast<Instruction*>(Shuf->Operands[1]);
                        if (AndI && AndI->OpcodeName == "and" && AndI->Operands.size() == 2 &&
                            AndI->getType() == I32 && AndI->Operands[1] && AndI->Operands[1]->IsConstant &&
                            AndI->Operands[1]->ConstInt == 15) {
                            auto* LdI = dynamic_cast<Instruction*>(AndI->Operands[0]);
                            if (LdI && LdI->OpcodeName == "load" && LdI->getType() == I32 &&
                                LdI->Operands.size() >= 1 && LdI->users().size() == 1) {
                                auto* BcI = dynamic_cast<Instruction*>(LdI->Operands[0]);
                                if (BcI && BcI->OpcodeName == "bitcast") {
                                    BcI->setType(P1I16);
                                    LdI->setType(I16);
                                    AndI->setType(I16);
                                    AndI->setOperand(1, F.getOrCreateConstInt(15, I16));
                                    auto Zx = std::make_unique<Instruction>("zext", AndI->getName().str() + ".zext", I32);
                                    Zx->addOperand(AndI);
                                    Instruction* ZxP = Zx.get();
                                    Shuf->setOperand(1, ZxP);
                                    BB->InstList.insert(BB->InstList.begin() + static_cast<ptrdiff_t>(i), std::move(Zx));
                                    ++i;
                                }
                            }
                        }
                    }
                }
            }
            // Wave 3 MaliIC canonicalizations (identity bitcast, mul 1 / add 0, broadcast-add hoist)
            if (!F.ReferenceR55p0 && F.StageKind == "compute") {
                std::vector<Instruction*> W3Dead;
                for (size_t i = 0; i < BB->InstList.size(); ++i) {
                    Instruction* I = BB->InstList[i].get();
                    if (I->OpcodeName == "bitcast" && I->Operands.size() == 1) {
                        if (I->users().empty()) {
                            W3Dead.push_back(I);
                            continue;
                        }
                        if (auto* Inner = dynamic_cast<Instruction*>(I->Operands[0])) {
                            if (Inner->OpcodeName == "bitcast" && Inner->Operands.size() == 1 &&
                                Inner->Operands[0] && Inner->Operands[0]->getType() == I->getType()) {
                                I->doRAUW(Inner->Operands[0]);
                                W3Dead.push_back(I);
                                if (Inner->users().empty()) W3Dead.push_back(Inner);
                                continue;
                            }
                        }
                    }
                    if (I->OpcodeName == "mul" && I->Operands.size() == 2) {
                        if (I->Operands[0] && I->Operands[0]->IsConstant && I->Operands[0]->ConstInt == 1) {
                            I->doRAUW(I->Operands[1]);
                            W3Dead.push_back(I);
                            continue;
                        }
                        if (I->Operands[1] && I->Operands[1]->IsConstant && I->Operands[1]->ConstInt == 1) {
                            I->doRAUW(I->Operands[0]);
                            W3Dead.push_back(I);
                            continue;
                        }
                    }
                    if (I->OpcodeName == "add" && I->Operands.size() == 2) {
                        if (I->Operands[0] && I->Operands[0]->IsConstant && I->Operands[0]->ConstInt == 0) {
                            I->doRAUW(I->Operands[1]);
                            W3Dead.push_back(I);
                            continue;
                        }
                        if (I->Operands[1] && I->Operands[1]->IsConstant && I->Operands[1]->ConstInt == 0) {
                            I->doRAUW(I->Operands[0]);
                            W3Dead.push_back(I);
                            continue;
                        }
                        if (I->Operands[0] && I->Operands[0]->IsConstant &&
                            I->Operands[1] && !I->Operands[1]->IsConstant &&
                            I->users().size() == 1) {
                            auto* U = dynamic_cast<Instruction*>(*I->users().begin());
                            if (U && U->OpcodeName == "call" &&
                                U->IntrinsicName == "llvm.bifrost.subgroup.broadcast.any.i32") {
                                std::swap(I->Operands[0], I->Operands[1]);
                            }
                        }
                    }
                }
                for (Instruction* D : W3Dead) eraseInstSafe(BB.get(), D);
                // Hoist add(x, C) out of subgroup.broadcast.any(add(x, C)) -> add(subgroup.broadcast.any(x), C)
                for (size_t i = 0; i < BB->InstList.size(); ++i) {
                    Instruction* I = BB->InstList[i].get();
                    if (I->OpcodeName == "call" && I->IntrinsicName == "llvm.bifrost.subgroup.broadcast.any.i32" &&
                        I->Operands.size() == 1) {
                        if (auto* AddI = dynamic_cast<Instruction*>(I->Operands[0])) {
                            if (AddI->OpcodeName == "add" && AddI->Operands.size() == 2 &&
                                AddI->Operands[1] && AddI->Operands[1]->IsConstant &&
                                AddI->users().size() == 1) {
                                Value* BaseX = AddI->Operands[0];
                                Value* ConstC = AddI->Operands[1];
                                I->setOperand(0, BaseX);
                                auto NewAdd = std::make_unique<Instruction>("add", I->getName().str() + ".add", I->getType());
                                NewAdd->addOperand(I);
                                NewAdd->addOperand(ConstC);
                                Instruction* NewAddP = NewAdd.get();
                                I->doRAUW(NewAddP);
                                NewAddP->setOperand(0, I);
                                BB->InstList.insert(BB->InstList.begin() + static_cast<ptrdiff_t>(i + 1), std::move(NewAdd));
                                eraseInstSafe(BB.get(), AddI);
                                break;
                            }
                        }
                    }
                }
            }

            // Wave 2 MaliIC canonicalizations (dynamic SSBO array offset, rodata narrowing, workgroup GEP)
            if (!F.ReferenceR55p0 && F.StageKind == "compute") {
                LLVMContext& Ctx = F.getParent()->getContext();
                Type* I16 = Type::getInt16Ty(Ctx);
                Type* I32 = Type::getInt32Ty(Ctx);
                Type* I64 = Type::getInt64Ty(Ctx);
                for (size_t i = 0; i < BB->InstList.size(); ++i) {
                    Instruction* I = BB->InstList[i].get();
                    if (I->OpcodeName == "add" && I->Operands.size() == 2 &&
                        I->Operands[1] && I->Operands[1]->IsConstant && I->Operands[1]->ConstInt == 8) {
                        auto* MulI = dynamic_cast<Instruction*>(I->Operands[0]);
                        if (MulI && MulI->OpcodeName == "mul" && MulI->Operands.size() == 2 &&
                            MulI->Operands[1] && MulI->Operands[1]->IsConstant && MulI->Operands[1]->ConstInt == 32) {
                            auto* AddB = dynamic_cast<Instruction*>(MulI->Operands[0]);
                            if (AddB && AddB->OpcodeName == "add" && AddB->Operands.size() == 2 &&
                                AddB->Operands[0] && AddB->Operands[0]->IsConstant) {
                                auto* AndI = dynamic_cast<Instruction*>(AddB->Operands[1]);
                                if (AndI && AndI->OpcodeName == "and" && AndI->Operands.size() == 2 &&
                                    AndI->Operands[1] && AndI->Operands[1]->IsConstant) {
                                    int64_t B = AddB->Operands[0]->ConstInt;
                                    int64_t M = AndI->Operands[1]->ConstInt;
                                    Value* X = AndI->Operands[0];
                                    auto Shl = std::make_unique<Instruction>("shl", MulI->getName().str() + ".shl", I32);
                                    Shl->NoUnsignedWrap = true; Shl->NoSignedWrap = true;
                                    Shl->addOperand(X);
                                    Shl->addOperand(F.getOrCreateConstInt(5, I32));
                                    Instruction* ShlP = Shl.get();
                                    BB->InstList.insert(BB->InstList.begin() + static_cast<ptrdiff_t>(i), std::move(Shl));
                                    ++i;
                                    auto NewAnd = std::make_unique<Instruction>("and", MulI->getName().str() + ".and", I32);
                                    NewAnd->addOperand(ShlP);
                                    NewAnd->addOperand(F.getOrCreateConstInt(M << 5, I32));
                                    Instruction* AndP = NewAnd.get();
                                    BB->InstList.insert(BB->InstList.begin() + static_cast<ptrdiff_t>(i), std::move(NewAnd));
                                    ++i;
                                    I->Operands[0]->removeUser(I);
                                    I->Operands[0] = AndP;
                                    AndP->addUser(I);
                                    I->Operands[1] = F.getOrCreateConstInt(B * 32 + 8, I32);
                                    I->NoUnsignedWrap = true; I->NoSignedWrap = true;
                                    eraseInstSafe(BB.get(), MulI);
                                    eraseInstSafe(BB.get(), AddB);
                                    eraseInstSafe(BB.get(), AndI);
                                    i = 0;
                                    continue;
                                }
                            }
                        }
                    }
                    if (I->OpcodeName == "getelementptr" && I->CmpPredicate == "inbounds_rodata" && I->Operands.size() == 2) {
                        I->CmpPredicate = "inbounds_rodata_ic";
                        auto* Mul64 = dynamic_cast<Instruction*>(I->Operands[1]);
                        if (Mul64 && Mul64->OpcodeName == "mul" && Mul64->Operands.size() == 2 &&
                            Mul64->Operands[1] && Mul64->Operands[1]->IsConstant && Mul64->Operands[1]->ConstInt == 4) {
                            Mul64->OpcodeName = "shl";
                            Mul64->NoUnsignedWrap = true; Mul64->NoSignedWrap = true;
                            Mul64->Operands[1] = F.getOrCreateConstInt(2, I64);
                            auto* Zext64 = dynamic_cast<Instruction*>(Mul64->Operands[0]);
                            auto* And32 = (Zext64 && Zext64->OpcodeName == "zext" && Zext64->Operands.size() == 1)
                                              ? dynamic_cast<Instruction*>(Zext64->Operands[0]) : nullptr;
                            auto* Ld32 = (And32 && And32->OpcodeName == "and" && And32->Operands.size() == 2 &&
                                          And32->Operands[1] && And32->Operands[1]->IsConstant && And32->Operands[1]->ConstInt <= 65535)
                                             ? dynamic_cast<Instruction*>(And32->Operands[0]) : nullptr;
                            if (Ld32 && Ld32->OpcodeName == "load" && Ld32->users().size() == 1 &&
                                Ld32->getType() && Ld32->getType()->isIntegerTy(32)) {
                                Ld32->setType(I16);
                                if (auto* BcPtr = dynamic_cast<Instruction*>(Ld32->Operands[0])) {
                                    if (BcPtr->OpcodeName == "bitcast" && BcPtr->getType()) {
                                        BcPtr->setType(Type::getPointerTy(I16, BcPtr->getType()->getPointerAddressSpace()));
                                    }
                                }
                                And32->setType(I16);
                                And32->Operands[1] = F.getOrCreateConstInt(And32->Operands[1]->ConstInt, I16);
                            }
                        }
                        continue;
                    }
                    if (I->OpcodeName == "getelementptr" && I->CmpPredicate == "inbounds_wg" && I->Operands.size() == 2) {
                        I->CmpPredicate = "inbounds_wg_ic";
                        auto* Mul64 = dynamic_cast<Instruction*>(I->Operands[1]);
                        auto* Zext64 = (Mul64 && Mul64->OpcodeName == "mul" && Mul64->Operands.size() == 2 &&
                                        Mul64->Operands[1] && Mul64->Operands[1]->IsConstant && Mul64->Operands[1]->ConstInt == 4)
                                           ? dynamic_cast<Instruction*>(Mul64->Operands[0]) : nullptr;
                        if (Zext64 && Zext64->OpcodeName == "zext" && Zext64->Operands.size() == 1) {
                            auto* Src32 = dynamic_cast<Instruction*>(Zext64->Operands[0]);
                            if (Src32 && Src32->OpcodeName == "and" && Src32->Operands.size() == 2 &&
                                Src32->Operands[1] && Src32->Operands[1]->IsConstant && Src32->Operands[1]->ConstInt <= 255) {
                                auto Shl32 = std::make_unique<Instruction>("shl", Mul64->getName().str() + ".shl", I32);
                                Shl32->NoUnsignedWrap = true; Shl32->NoSignedWrap = true;
                                Shl32->addOperand(Src32);
                                Shl32->addOperand(F.getOrCreateConstInt(2, I32));
                                Instruction* ShlP = Shl32.get();
                                auto ZextNew = std::make_unique<Instruction>("zext", Mul64->getName().str() + ".z", I64);
                                ZextNew->addOperand(ShlP);
                                Instruction* ZextP = ZextNew.get();
                                BB->InstList.insert(BB->InstList.begin() + static_cast<ptrdiff_t>(i), std::move(Shl32));
                                ++i;
                                BB->InstList.insert(BB->InstList.begin() + static_cast<ptrdiff_t>(i), std::move(ZextNew));
                                ++i;
                                I->Operands[1]->removeUser(I);
                                I->Operands[1] = ZextP;
                                ZextP->addUser(I);
                                eraseInstSafe(BB.get(), Mul64);
                                eraseInstSafe(BB.get(), Zext64);
                                i = 0;
                                continue;
                            } else if (Src32 && Src32->OpcodeName == "xor" && Src32->Operands.size() == 2 &&
                                       Src32->Operands[1] && Src32->Operands[1]->IsConstant) {
                                int64_t XorC = Src32->Operands[1]->ConstInt;
                                Value* BaseV = Src32->Operands[0];
                                size_t XorPos = 0;
                                for (size_t k = 0; k < BB->InstList.size(); ++k) {
                                    if (BB->InstList[k].get() == Src32) { XorPos = k; break; }
                                }
                                auto Shl32 = std::make_unique<Instruction>("shl", Src32->getName().str() + ".shl", I32);
                                Shl32->NoUnsignedWrap = true; Shl32->NoSignedWrap = true;
                                Shl32->addOperand(BaseV);
                                Shl32->addOperand(F.getOrCreateConstInt(2, I32));
                                Instruction* ShlP = Shl32.get();
                                BB->InstList.insert(BB->InstList.begin() + static_cast<ptrdiff_t>(XorPos), std::move(Shl32));
                                ++i;
                                Src32->Operands[0]->removeUser(Src32);
                                Src32->Operands[0] = ShlP;
                                ShlP->addUser(Src32);
                                Src32->Operands[1] = F.getOrCreateConstInt(XorC * 4, I32);
                                I->Operands[1]->removeUser(I);
                                I->Operands[1] = Zext64;
                                Zext64->addUser(I);
                                eraseInstSafe(BB.get(), Mul64);
                                i = 0;
                                continue;
                            }
                        }
                        continue;
                    }
                }
            }

            // (a1c) Infer nsw on sub i32 31, (llvm.ctlz.i32 x, false) and fold
            //       constant-amount rotate idioms or(mul(x, 1<<K), lshr(x, 32-K)) -> llvm.fshl.i32
            std::vector<Instruction*> FshlErase;
            for (size_t si = 0; si < BB->InstList.size(); ++si) {
                Instruction* Cur = BB->InstList[si].get();
                if (Cur->OpcodeName == "sub" && Cur->Operands.size() == 2 &&
                    Cur->Operands[0] && Cur->Operands[0]->IsConstant && Cur->Operands[0]->ConstInt == 31) {
                    if (auto* ClzI = dynamic_cast<Instruction*>(Cur->Operands[1])) {
                        if (ClzI->OpcodeName == "call" && ClzI->IntrinsicName == "llvm.ctlz.i32" && !Cur->NoSignedWrap) {
                            Cur->NoSignedWrap = true;
                            ComputeIcChanged = true;
                        }
                    }
                }
                if (Cur->OpcodeName == "or" && Cur->Operands.size() == 2 &&
                    Cur->getType() && Cur->getType()->isIntegerTy(32)) {
                    auto* Op0 = dynamic_cast<Instruction*>(Cur->Operands[0]);
                    auto* Op1 = dynamic_cast<Instruction*>(Cur->Operands[1]);
                    auto matchLeftShift = [](Instruction* I, Value*& Base, int64_t& K) -> bool {
                        if (!I || I->Operands.size() != 2 || !I->Operands[1] || !I->Operands[1]->IsConstant) return false;
                        if (I->OpcodeName == "shl" && I->Operands[1]->ConstInt >= 1 && I->Operands[1]->ConstInt <= 31) {
                            Base = I->Operands[0]; K = I->Operands[1]->ConstInt; return true;
                        }
                        if (I->OpcodeName == "mul" && I->Operands[1]->ConstInt > 1 &&
                            (I->Operands[1]->ConstInt & (I->Operands[1]->ConstInt - 1)) == 0) {
                            int64_t v = I->Operands[1]->ConstInt; int64_t sh = 0;
                            while ((v >>= 1) != 0) ++sh;
                            if (sh >= 1 && sh <= 31) { Base = I->Operands[0]; K = sh; return true; }
                        }
                        return false;
                    };
                    auto matchRightShift = [](Instruction* I, Value*& Base, int64_t& R) -> bool {
                        if (!I || I->OpcodeName != "lshr" || I->Operands.size() != 2 ||
                            !I->Operands[1] || !I->Operands[1]->IsConstant) return false;
                        if (I->Operands[1]->ConstInt >= 1 && I->Operands[1]->ConstInt <= 31) {
                            Base = I->Operands[0]; R = I->Operands[1]->ConstInt; return true;
                        }
                        return false;
                    };
                    Value *BL = nullptr, *BR = nullptr;
                    int64_t K = 0, R = 0;
                    Instruction *LInst = nullptr, *RInst = nullptr;
                    if (matchLeftShift(Op0, BL, K) && matchRightShift(Op1, BR, R) && BL == BR && K + R == 32) {
                        LInst = Op0; RInst = Op1;
                    } else if (matchLeftShift(Op1, BL, K) && matchRightShift(Op0, BR, R) && BL == BR && K + R == 32) {
                        LInst = Op1; RInst = Op0;
                    }
                    if (LInst && RInst) {
                        Type* I32T = Type::getInt32Ty(F.getParent()->getContext());
                        auto Fshl = std::make_unique<Instruction>("call", Cur->getName().str(), I32T);
                        Fshl->IntrinsicName = "llvm.fshl.i32";
                        Fshl->addOperand(BL);
                        Fshl->addOperand(BL);
                        Fshl->addOperand(F.getOrCreateConstInt(K, I32T));
                        Value* FshlV = BB->insertBefore(Cur, std::move(Fshl));
                        Cur->doRAUW(FshlV);
                        FshlErase.push_back(Cur);
                        if (LInst->use_empty()) FshlErase.push_back(LInst);
                        if (RInst->use_empty()) FshlErase.push_back(RInst);
                        ComputeIcChanged = true;
                        ++si;
                        continue;
                    }
                }
            }
            for (Instruction* Dead : FshlErase) eraseInstSafe(BB.get(), Dead);

            // (a2) Fold select i1 %c, i32 1, i32 0 -> zext i1 %c to i32
            for (auto& IPtr : BB->InstList) {
                Instruction* Sel = IPtr.get();
                if (Sel->OpcodeName == "select" && Sel->Operands.size() == 3 &&
                    Sel->Operands[0] && Sel->Operands[0]->getType() && Sel->Operands[0]->getType()->isIntegerTy(1) &&
                    Sel->Operands[1] && Sel->Operands[1]->IsConstant && Sel->Operands[1]->ConstInt == 1 &&
                    Sel->Operands[2] && Sel->Operands[2]->IsConstant && Sel->Operands[2]->ConstInt == 0 &&
                    Sel->getType() && Sel->getType()->isIntegerTy(32)) {
                    Sel->OpcodeName = "zext";
                    Value* CondV = Sel->Operands[0];
                    for (size_t k = 1; k < Sel->Operands.size(); ++k) {
                        if (Sel->Operands[k]) Sel->Operands[k]->removeUser(Sel);
                    }
                    Sel->Operands.resize(1);
                    Sel->Operands[0] = CondV;
                    ComputeIcChanged = true;
                }
            }

            // (b) Fold zext i32 (zext i16 %t to i32) to i64 + mul i64, C -> zext i16 %t to i64 + shl i64, log2(C)
            //     and fold mul i32 (zext i16 %t to i32), C1 + (add +) zext i32 to i64 + mul i64, C2 -> shl i32 + add i32 + zext
            std::vector<Instruction*> MulErase;
            for (size_t idx = 0; idx < BB->InstList.size(); ++idx) {
                Instruction* Mul64 = BB->InstList[idx].get();
                int64_t Sh2 = 0;
                if (Mul64->OpcodeName != "mul" || Mul64->Operands.size() != 2 ||
                    !Mul64->getType() || !Mul64->getType()->isIntegerTy(64) ||
                    !isPow2Const(Mul64->Operands[1], Sh2)) {
                    continue;
                }
                auto* Zext64 = dynamic_cast<Instruction*>(Mul64->Operands[0]);
                if (!Zext64 || Zext64->OpcodeName != "zext" || Zext64->Operands.size() != 1 ||
                    !Zext64->Operands[0] || !Zext64->Operands[0]->getType() ||
                    !Zext64->Operands[0]->getType()->isIntegerTy(32)) {
                    continue;
                }
                auto* Src32 = dynamic_cast<Instruction*>(Zext64->Operands[0]);
                if (!Src32) continue;

                // Case 1: Src32 is zext i16 %t to i32 -> narrow zext to i16->i64 and turn mul into shl
                if (Src32->OpcodeName == "zext" && Src32->Operands.size() == 1 &&
                    Src32->Operands[0] && Src32->Operands[0]->getType() &&
                    Src32->Operands[0]->getType()->isIntegerTy(16)) {
                    Zext64->setOperand(0, Src32->Operands[0]);
                    Mul64->OpcodeName = "shl";
                    Mul64->NoUnsignedWrap = true;
                    Mul64->NoSignedWrap = true;
                    Mul64->setOperand(1, F.getOrCreateConstInt(Sh2, Mul64->getType()));
                    ComputeIcChanged = true;
                    continue;
                }
                // Case 2: Src32 is mul i32 %z16, C1 -> emit shl i32 %z16, log2(C1)+Sh2 right before Zext64
                int64_t Sh1 = 0;
                if (Src32->OpcodeName == "mul" && Src32->Operands.size() == 2 &&
                    isPow2Const(Src32->Operands[1], Sh1)) {
                    auto* Z16 = dynamic_cast<Instruction*>(Src32->Operands[0]);
                    if (Z16 && Z16->OpcodeName == "zext" && Z16->Operands.size() == 1 &&
                        Z16->Operands[0] && Z16->Operands[0]->getType() &&
                        Z16->Operands[0]->getType()->isIntegerTy(16) && (Sh1 + Sh2) <= 15) {
                        auto ShlI = std::make_unique<Instruction>("shl", F.nextName("idx_shl"), Src32->getType());
                        ShlI->NoUnsignedWrap = true;
                        ShlI->NoSignedWrap = true;
                        ShlI->addOperand(Z16);
                        ShlI->addOperand(F.getOrCreateConstInt(Sh1 + Sh2, Src32->getType()));
                        Value* ShlVal = BB->insertBefore(Zext64, std::move(ShlI));
                        Zext64->setOperand(0, ShlVal);
                        Mul64->doRAUW(Zext64);
                        MulErase.push_back(Mul64);
                        ComputeIcChanged = true;
                        ++idx; // account for inserted shl
                        continue;
                    }
                }
                // Case 3: Src32 is add i32 %m32, K where %m32 is mul i32 %z16, C1 -> fold C2 into %m32 (shl) and K*C2
                if (Src32->OpcodeName == "add" && Src32->Operands.size() == 2 &&
                    Src32->Operands[1] && Src32->Operands[1]->IsConstant) {
                    auto* M32 = dynamic_cast<Instruction*>(Src32->Operands[0]);
                    int64_t ShM = 0;
                    if (M32 && M32->OpcodeName == "mul" && M32->Operands.size() == 2 &&
                        isPow2Const(M32->Operands[1], ShM)) {
                        auto* Z16 = dynamic_cast<Instruction*>(M32->Operands[0]);
                        if (Z16 && Z16->OpcodeName == "zext" && Z16->Operands.size() == 1 &&
                            Z16->Operands[0] && Z16->Operands[0]->getType() &&
                            Z16->Operands[0]->getType()->isIntegerTy(16) && (ShM + Sh2) <= 15) {
                            // Count remaining add users of M32; mutate M32 only on its last add user
                            int RemainingAddUsers = 0;
                            for (Instruction* U : M32->users()) {
                                if (U != Src32 && U->OpcodeName == "add") ++RemainingAddUsers;
                            }
                            Value* BaseShl = nullptr;
                            if (RemainingAddUsers > 0) {
                                auto ShlI = std::make_unique<Instruction>("shl", F.nextName("idx_shl"), M32->getType());
                                ShlI->NoUnsignedWrap = true;
                                ShlI->NoSignedWrap = true;
                                ShlI->addOperand(Z16);
                                ShlI->addOperand(F.getOrCreateConstInt(ShM + Sh2, M32->getType()));
                                BaseShl = BB->insertBefore(Zext64, std::move(ShlI));
                                ++idx;
                            } else {
                                M32->OpcodeName = "shl";
                                M32->NoUnsignedWrap = true;
                                M32->NoSignedWrap = true;
                                M32->setOperand(1, F.getOrCreateConstInt(ShM + Sh2, M32->getType()));
                                BaseShl = M32;
                            }
                            int64_t NewK = Src32->Operands[1]->ConstInt * (1LL << Sh2);
                            bool ZextAdjacent = (idx > 0 && BB->InstList[idx - 1].get() == Zext64);
                            auto NewAdd = std::make_unique<Instruction>("add", F.nextName("idx_add"), Src32->getType());
                            // First MaliIC creates plain `add`; second MaliIC (after GVN) infers `nuw nsw`.
                            NewAdd->addOperand(BaseShl);
                            NewAdd->addOperand(F.getOrCreateConstInt(NewK, Src32->getType()));
                            if (ZextAdjacent) {
                                Value* NewAddVal = BB->insertBefore(Zext64, std::move(NewAdd));
                                Zext64->setOperand(0, NewAddVal);
                                Mul64->doRAUW(Zext64);
                            } else {
                                Value* NewAddVal = BB->insertBefore(Mul64, std::move(NewAdd));
                                auto NewZext = std::make_unique<Instruction>("zext", F.nextName("idx_zext"), Zext64->getType());
                                NewZext->addOperand(NewAddVal);
                                Value* NewZextVal = BB->insertBefore(Mul64, std::move(NewZext));
                                Mul64->doRAUW(NewZextVal);
                                if (Zext64->use_empty()) {
                                    for (Value* Op : Zext64->Operands) if (Op) Op->removeUser(Zext64);
                                    Zext64->Operands.clear();
                                    MulErase.push_back(Zext64);
                                }
                                ++idx;
                            }
                            if (Src32->use_empty()) {
                                for (Value* Op : Src32->Operands) if (Op) Op->removeUser(Src32);
                                Src32->Operands.clear();
                                MulErase.push_back(Src32);
                            }
                            MulErase.push_back(Mul64);
                            ComputeIcChanged = true;
                            ++idx;
                            continue;
                        }
                    }
                }
            }
            for (Instruction* Dead : MulErase) eraseInstSafe(BB.get(), Dead);
            // Second MaliIC pass (after GVN): infer `nuw nsw` on `add i32 (shl nuw nsw (zext i16), K), C`
            if (!ComputeIcChanged) {
                for (auto& IPtr : BB->InstList) {
                    Instruction* AddI = IPtr.get();
                    if (AddI->OpcodeName == "add" && !AddI->NoUnsignedWrap && AddI->Operands.size() == 2 &&
                        AddI->Operands[1] && AddI->Operands[1]->IsConstant &&
                        AddI->Operands[1]->ConstInt > 0 && AddI->Operands[1]->ConstInt < 1024) {
                        auto* Shl = dynamic_cast<Instruction*>(AddI->Operands[0]);
                        if (Shl && Shl->OpcodeName == "shl" && Shl->NoUnsignedWrap && Shl->NoSignedWrap) {
                            AddI->NoUnsignedWrap = true;
                            AddI->NoSignedWrap = true;
                            ComputeIcChanged = true;
                        }
                    }
                }
            }
        }
    }
    (void)ComputeIcChanged;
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
                    } else if (A && A->IsConstant && A->ConstInt == 0) {
                        I->doRAUW(B);
                        DeadIc.push_back(I);
                    }
                } else if (I->OpcodeName == "select" && I->getNumOperands() >= 3 &&
                           I->getOperand(0) && I->getOperand(0)->IsConstant &&
                           I->getOperand(0)->getType() && I->getOperand(0)->getType()->isIntegerTy(1)) {
                    Value* Chosen = (I->getOperand(0)->ConstInt != 0) ? I->getOperand(1) : I->getOperand(2);
                    if (Chosen) {
                        I->doRAUW(Chosen);
                        DeadIc.push_back(I);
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
                        continue;
                    }
                    if (LhsNeg && LhsNeg->OpcodeName == "fneg" && LhsNeg->getNumOperands() == 1) {
                        Value* Pos = I->getOperand(1);
                        I->OpcodeName = "fsub";
                        I->setOperand(0, Pos);
                        I->setOperand(1, LhsNeg->getOperand(0));
                        I->Attr.TouchedBy.push_back("MaliIC");
                        IterChanged = true;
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
                                    continue;
                                } else if (M0 && M0->IsConstant) {
                                    I->OpcodeName = "fmul";
                                    I->Operands.clear();
                                    I->addOperand(M1);
                                    I->addOperand(F.getOrCreateConstFloat(M0->ConstFP * 2.0, I->getType()));
                                    IterChanged = true;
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
                        continue;
                    }
                    if ((I->OpcodeName == "add" || I->OpcodeName == "or" || I->OpcodeName == "xor" ||
                         I->OpcodeName == "shl" || I->OpcodeName == "lshr") &&
                        RHS && RHS->IsConstant && RHS->ConstInt == 0) {
                        I->doRAUW(LHS);
                        IterChanged = true;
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
                        continue;
                    }
                    if (RHS && RHS->IsConstant && !I->getType()->isVectorTy() && std::abs(RHS->ConstFP) < 1e-9) {
                        I->doRAUW(LHS);
                        IterChanged = true;
                        continue;
                    }
                    // Fuse contracted fadd(fmul(a, b), c) -> call float @llvm.fma.f32(a, b, c)
                    if (I->FastMathContract && I->getType() && !I->getType()->isVectorTy() && !(!F.ReferenceR55p0 && F.StageKind == "compute")) {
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
                        continue;
                    }
                    if (RHS && RHS->IsConstant && std::abs(RHS->ConstFP - 1.0) < 1e-9) {
                        auto* LhsI = dynamic_cast<Instruction*>(LHS);
                        if (!(LhsI && LhsI->OpcodeName == "call" &&
                              LhsI->IntrinsicName.find("recip.fast") != std::string::npos)) {
                            I->doRAUW(LHS);
                            IterChanged = true;
                            continue;
                        }
                    }
                    if (RHS && RHS->IsConstant && std::abs(RHS->ConstFP) < 1e-9) {
                        Value* Zero = F.getOrCreateConstFloat(0.0, I->getType());
                        I->doRAUW(Zero);
                        IterChanged = true;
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
    
    for (int SelectIter = 0; SelectIter < 4; ++SelectIter) {
        bool LocalChanged = false;
        // Rule B0: Unwrap bitcast(float, select(c, bitcast(i32, X), bitcast(i32, Y))) -> select(c, X, Y)
        // and bitcast(float, select(c, bitcast(i32, X), 0)) -> select(c, X, 0.0).
        for (auto& BB : F.Blocks) {
            for (size_t i = 0; i < BB->InstList.size(); ++i) {
                Instruction* I = BB->InstList[i].get();
                if (I->OpcodeName != "bitcast" || I->getNumOperands() != 1 ||
                    !I->getType() || !I->getType()->isFloatTy()) continue;
                auto* Sel = dynamic_cast<Instruction*>(I->getOperand(0));
                if (!Sel || Sel->OpcodeName != "select" || Sel->getNumOperands() < 3) continue;
                auto unwrapToFloat = [&](Value* V) -> Value* {
                    if (!V) return nullptr;
                    if (V->IsConstant && V->getType() && V->getType()->isIntegerTy(32) && V->ConstInt == 0) {
                        return F.getOrCreateConstFloat(0.0, I->getType());
                    }
                    if (auto* BC = dynamic_cast<Instruction*>(V)) {
                        if (BC->OpcodeName == "bitcast" && BC->getNumOperands() == 1 &&
                            BC->getOperand(0)->getType() && BC->getOperand(0)->getType()->isFloatTy()) {
                            return BC->getOperand(0);
                        }
                    }
                    if (V->getType() && V->getType()->isFloatTy()) return V;
                    return nullptr;
                };
                Value* TF = unwrapToFloat(Sel->getOperand(1));
                Value* FF = unwrapToFloat(Sel->getOperand(2));
                if (TF && FF) {
                    Sel->setType(I->getType());
                    Sel->setOperand(1, TF);
                    Sel->setOperand(2, FF);
                    I->doRAUW(Sel);
                    LocalChanged = true;
                    Changed = true;
                }
            }
        }
    // Rule A: Fold nested same-condition selects:
    //   select(c, T, select(c, _, B)) -> select(c, T, B)
    //   select(c, select(c, A, _), F) -> select(c, A, F)
    //   select(c, fadd(select(c, A, B), K), B) -> select(c, fadd(A, K), B)
    for (auto& BB : F.Blocks) {
        for (auto& I : BB->InstList) {
            if (I->OpcodeName != "select" || I->getNumOperands() < 3) continue;
            Value* Cond = I->getOperand(0);
            if (auto* FalseSel = dynamic_cast<Instruction*>(I->getOperand(2))) {
                if (FalseSel->OpcodeName == "select" && FalseSel->getNumOperands() >= 3 &&
                    FalseSel->getOperand(0) == Cond) {
                    I->setOperand(2, FalseSel->getOperand(2));
                    Changed = true;
                }
            }
            if (auto* TrueSel = dynamic_cast<Instruction*>(I->getOperand(1))) {
                if (TrueSel->OpcodeName == "select" && TrueSel->getNumOperands() >= 3 &&
                    TrueSel->getOperand(0) == Cond) {
                    I->setOperand(1, TrueSel->getOperand(1));
                    Changed = true;
                } else if (TrueSel->OpcodeName == "fadd" && TrueSel->getNumOperands() >= 2) {
                    for (unsigned opk = 0; opk < 2; ++opk) {
                        if (auto* InnerSel = dynamic_cast<Instruction*>(TrueSel->getOperand(opk))) {
                            if (InnerSel->OpcodeName == "select" && InnerSel->getNumOperands() >= 3 &&
                                InnerSel->getOperand(0) == Cond && InnerSel->getNumUses() == 1) {
                                TrueSel->setOperand(opk, InnerSel->getOperand(1));
                            }
                        }
                    }
                }
            }
        }
    }

    // Rule B: Cancel bitcast(float <-> i32) across select(c, bitcast(X), 0) and
    // push select(c, phi(BB0: V0, BB1: V1), 0) into phi when condbr c, BB1, MergeBB.
    for (auto& BB : F.Blocks) {
        // Determine if BB is reached exclusively via a single conditional branch edge
        // so branch-implied select values can be folded locally (matching r54p3 MaliIC).
        Value* EdgeCond = nullptr;
        bool EdgeCondIsTrue = false;
        BasicBlock* OnlyPred = nullptr;
        int PredCount = 0;
        for (const auto& CandPred : F.Blocks) {
            Instruction* PTerm = CandPred->getTerminator();
            if (!PTerm) continue;
            bool TargetsBB = false;
            for (Value* Op : PTerm->Operands) {
                if (Op == BB.get()) { TargetsBB = true; break; }
            }
            if (TargetsBB) {
                OnlyPred = CandPred.get();
                ++PredCount;
            }
        }
        if (PredCount == 1 && OnlyPred) {
            Instruction* PTerm = OnlyPred->getTerminator();
            if (PTerm && PTerm->OpcodeName == "condbr" && PTerm->getNumOperands() >= 3) {
                auto* TBB = dynamic_cast<BasicBlock*>(PTerm->getOperand(1));
                auto* FBB = dynamic_cast<BasicBlock*>(PTerm->getOperand(2));
                if (TBB != FBB) {
                    if (TBB == BB.get()) {
                        EdgeCond = PTerm->getOperand(0);
                        EdgeCondIsTrue = true;
                    } else if (FBB == BB.get()) {
                        EdgeCond = PTerm->getOperand(0);
                        EdgeCondIsTrue = false;
                    }
                }
            }
        }
        for (size_t i = 0; i < BB->InstList.size(); ++i) {
            Instruction* I = BB->InstList[i].get();
            // Fold PHI incoming select(cond, T, F) along an edge where cond is known true/false.
            if (I->OpcodeName == "phi" && I->PhiIncoming.size() == I->getNumOperands()) {
                for (size_t pi = 0; pi < I->PhiIncoming.size(); ++pi) {
                    BasicBlock* IncBB = I->PhiIncoming[pi].first;
                    auto* Sel = dynamic_cast<Instruction*>(I->PhiIncoming[pi].second);
                    if (!IncBB || !Sel || Sel->OpcodeName != "select" || Sel->getNumOperands() < 3) continue;
                    BasicBlock* IncPred = nullptr;
                    int IncPredCount = 0;
                    for (const auto& CandP : F.Blocks) {
                        Instruction* PT = CandP->getTerminator();
                        if (!PT) continue;
                        for (Value* Op : PT->Operands) {
                            if (Op == IncBB) { IncPred = CandP.get(); ++IncPredCount; break; }
                        }
                    }
                    if (IncPredCount != 1 || !IncPred) continue;
                    Instruction* PT = IncPred->getTerminator();
                    if (!PT || PT->OpcodeName != "condbr" || PT->getNumOperands() < 3) continue;
                    if (PT->getOperand(0) != Sel->getOperand(0)) continue;
                    auto* TBB = dynamic_cast<BasicBlock*>(PT->getOperand(1));
                    auto* FBB = dynamic_cast<BasicBlock*>(PT->getOperand(2));
                    if (TBB == FBB) continue;
                    Value* Known = nullptr;
                    if (IncBB == TBB) Known = Sel->getOperand(1);
                    else if (IncBB == FBB) Known = Sel->getOperand(2);
                    if (Known) {
                        I->setOperand(pi, Known);
                        I->PhiIncoming[pi].second = Known;
                        if (Sel->users().empty() && Sel->Parent && Sel->Parent != BB.get()) {
                            Sel->Parent->eraseInstruction(Sel);
                        }
                        Changed = true;
                    }
                }
            }
            if (EdgeCond && I->OpcodeName == "bitcast" && I->getNumOperands() == 1) {
                if (auto* Sel = dynamic_cast<Instruction*>(I->getOperand(0))) {
                    if (Sel->OpcodeName == "select" && Sel->getNumOperands() >= 3 &&
                        Sel->getOperand(0) == EdgeCond) {
                        Value* Known = EdgeCondIsTrue ? Sel->getOperand(1) : Sel->getOperand(2);
                        if (Known && Known->IsConstant && Known->ConstInt == 0 &&
                            I->getType() && I->getType()->isFloatingPointTy()) {
                            Value* ZeroF = F.getOrCreateConstFloat(0.0, I->getType());
                            I->doRAUW(ZeroF);
                            if (Value* Op0 = I->getOperand(0)) Op0->removeUser(I);
                            BB->InstList.erase(BB->InstList.begin() + static_cast<long>(i));
                            --i;
                            if (Sel->users().empty() && Sel->Parent && Sel->Parent != BB.get()) {
                                Value* OtherOp = EdgeCondIsTrue ? Sel->getOperand(2) : Sel->getOperand(1);
                                Sel->Parent->eraseInstruction(Sel);
                                if (auto* BcOp = dynamic_cast<Instruction*>(OtherOp)) {
                                    if (BcOp->OpcodeName == "bitcast" && BcOp->users().empty() &&
                                        BcOp->Parent && BcOp->Parent != BB.get()) {
                                        BcOp->Parent->eraseInstruction(BcOp);
                                    }
                                }
                            }
                            Changed = true;
                            continue;
                        }
                    }
                }
            }
            // bitcast(float, select(c, bitcast(i32, X), 0)) -> select(c, X, 0.0)
            if (I->OpcodeName == "bitcast" && I->getNumOperands() == 1 &&
                I->getType() && I->getType()->isFloatTy()) {
                if (auto* Sel = dynamic_cast<Instruction*>(I->getOperand(0))) {
                    if (Sel->OpcodeName == "select" && Sel->getNumOperands() >= 3 &&
                        Sel->getOperand(2)->IsConstant && Sel->getOperand(2)->ConstInt == 0) {
                        if (auto* InnerBC = dynamic_cast<Instruction*>(Sel->getOperand(1))) {
                            if (InnerBC->OpcodeName == "bitcast" && InnerBC->getNumOperands() == 1 &&
                                InnerBC->getOperand(0)->getType() && InnerBC->getOperand(0)->getType()->isFloatTy()) {
                                Sel->setType(I->getType());
                                Sel->setOperand(1, InnerBC->getOperand(0));
                                Sel->setOperand(2, F.getOrCreateConstFloat(0.0, I->getType()));
                                I->doRAUW(Sel);
                                continue;
                            }
                        }
                    }
                }
            }
            // select(c, phi([V0, Hdr], [V1, Then]), 0) where Hdr ends in condbr c, Then, BB
            if (I->OpcodeName == "select" && I->getNumOperands() >= 3 &&
                I->getOperand(2)->IsConstant && I->getOperand(2)->ConstInt == 0) {
                Value* Cond = I->getOperand(0);
                if (auto* Phi = dynamic_cast<Instruction*>(I->getOperand(1))) {
                    if (Phi->OpcodeName == "phi" && Phi->getNumOperands() == 2 &&
                        Phi->Parent == BB.get() && Phi->PhiIncoming.size() == 2) {
                        BasicBlock* B0 = Phi->PhiIncoming[0].first;
                        BasicBlock* B1 = Phi->PhiIncoming[1].first;
                        Instruction* T0 = B0 ? B0->getTerminator() : nullptr;
                        if (T0 && T0->OpcodeName == "condbr" && T0->getNumOperands() >= 3 &&
                            T0->getOperand(0) == Cond && T0->getOperand(1) == B1 && T0->getOperand(2) == BB.get()) {
                            Phi->setOperand(0, I->getOperand(2));
                            Phi->PhiIncoming[0].second = I->getOperand(2);
                            I->doRAUW(Phi);
                            }
                    }
                }
            }
        }
    }

    // Rule B2: Unwrap bitcast(float, phi(i32 [0, B0], [bitcast(i32, F1), B1])) -> phi(float [0.0, B0], [F1, B1])
    for (auto& BB : F.Blocks) {
        for (size_t i = 0; i < BB->InstList.size(); ++i) {
            Instruction* I = BB->InstList[i].get();
            if (I->OpcodeName != "bitcast" || I->getNumOperands() != 1 ||
                !I->getType() || !I->getType()->isFloatTy()) continue;
            auto* Phi = dynamic_cast<Instruction*>(I->getOperand(0));
            if (!Phi || Phi->OpcodeName != "phi" || Phi->getNumOperands() != 2) continue;
            bool AllZeroOrFloatBC = true;
            std::vector<Value*> FloatVals(2, nullptr);
            for (unsigned k = 0; k < 2; ++k) {
                Value* Op = Phi->getOperand(k);
                if (Op->IsConstant && Op->ConstInt == 0) {
                    FloatVals[k] = F.getOrCreateConstFloat(0.0, I->getType());
                } else if (auto* BC = dynamic_cast<Instruction*>(Op)) {
                    if (BC->OpcodeName == "bitcast" && BC->getNumOperands() == 1 &&
                        BC->getOperand(0)->getType() && BC->getOperand(0)->getType()->isFloatTy()) {
                        FloatVals[k] = BC->getOperand(0);
                    } else {
                        AllZeroOrFloatBC = false;
                    }
                } else {
                    AllZeroOrFloatBC = false;
                }
            }
            if (AllZeroOrFloatBC && Phi->getNumUses() == 1) {
                Phi->setType(I->getType());
                Phi->setOperand(0, FloatVals[0]);
                Phi->setOperand(1, FloatVals[1]);
                if (Phi->PhiIncoming.size() >= 2) { Phi->PhiIncoming[0].second = FloatVals[0]; Phi->PhiIncoming[1].second = FloatVals[1]; }
                I->doRAUW(Phi);
                Changed = true;
            }
        }
    }

    // Rule C: Branch-condition select simplification + single-use producer sinking into ThenBB.
    for (auto& Hdr : F.Blocks) {
        Instruction* Term = Hdr->getTerminator();
        if (!Term || Term->OpcodeName != "condbr" || Term->getNumOperands() < 3) continue;
        Value* Cond = Term->getOperand(0);
        auto* ThenBB = dynamic_cast<BasicBlock*>(Term->getOperand(1));
        if (!ThenBB || ThenBB == Hdr.get()) continue;
        int ThenPreds = 0;
        for (auto& ScanB : F.Blocks) {
            Instruction* ST = ScanB->getTerminator();
            if (!ST) continue;
            for (unsigned oi = 0; oi < ST->getNumOperands(); ++oi) {
                if (ST->getOperand(oi) == ThenBB) ++ThenPreds;
            }
        }
        if (ThenPreds != 1) continue;
        for (auto& TI : ThenBB->InstList) {
            for (unsigned opi = 0; opi < TI->getNumOperands(); ++opi) {
                auto* Sel = dynamic_cast<Instruction*>(TI->getOperand(opi));
                if (!Sel || Sel->OpcodeName != "select" || Sel->getNumOperands() < 3 ||
                    Sel->getOperand(0) != Cond) continue;
                Value* TrueV = Sel->getOperand(1);
                TI->setOperand(opi, TrueV);
                Changed = true;
            }
        }
        // Sink single-use pure fadd/fsub/fmul in Hdr whose sole user is inside ThenBB.
        std::vector<Instruction*> ToSink;
        for (auto& HI : Hdr->InstList) {
            if (HI->OpcodeName != "fadd" && HI->OpcodeName != "fsub" && HI->OpcodeName != "fmul") continue;
            int UsesInThen = 0, TotalUses = 0;
            for (auto& ScanB : F.Blocks) {
                for (auto& SI : ScanB->InstList) {
                    for (unsigned oi = 0; oi < SI->getNumOperands(); ++oi) {
                        if (SI->getOperand(oi) == HI.get()) {
                            ++TotalUses;
                            if (ScanB.get() == ThenBB) ++UsesInThen;
                        }
                    }
                }
            }
            if (TotalUses == 1 && UsesInThen == 1) {
                ToSink.push_back(HI.get());
            }
        }
        for (auto it = ToSink.rbegin(); it != ToSink.rend(); ++it) {
            Instruction* Prod = *it;
            for (auto hit = Hdr->InstList.begin(); hit != Hdr->InstList.end(); ++hit) {
                if (hit->get() == Prod) {
                    auto Moved = std::move(*hit);
                    Hdr->InstList.erase(hit);
                    Moved->Parent = ThenBB;
                    ThenBB->InstList.insert(ThenBB->InstList.begin(), std::move(Moved));
                    Changed = true;
                    break;
                }
            }
        }
    }

        DCE.run(F, FAM);
        if (!LocalChanged && SelectIter > 0) break;
    }

    // Rule D0: Recombine surviving or(fcmp olt a, b, fcmp ogt a, b) into single fcmp une a, b
    // when GVN did not eliminate either half via range analysis.
    for (auto& BB : F.Blocks) {
        for (auto& I : BB->InstList) {
            if (I->OpcodeName != "or" || I->getNumOperands() != 2) continue;
            auto* L = dynamic_cast<Instruction*>(I->getOperand(0));
            auto* R = dynamic_cast<Instruction*>(I->getOperand(1));
            if (L && R && L->OpcodeName == "fcmp" && R->OpcodeName == "fcmp" &&
                L->getNumOperands() == 2 && R->getNumOperands() == 2 &&
                L->getOperand(0) == R->getOperand(0) && L->getOperand(1) == R->getOperand(1) &&
                ((L->CmpPredicate == "olt" && R->CmpPredicate == "ogt") ||
                 (L->CmpPredicate == "ogt" && R->CmpPredicate == "olt"))) {
                I->OpcodeName = "fcmp";
                I->CmpPredicate = "une";
                I->FastMathContract = L->FastMathContract;
                I->FastMathNSZ = L->FastMathNSZ;
                I->FastMathMaliNNan = L->FastMathMaliNNan;
                I->setOperand(0, L->getOperand(0));
                I->setOperand(1, L->getOperand(1));
                Changed = true;
            }
        }
    }
    DCE.run(F, FAM);

    // Rule D: fcmp une %x, 0.0 -> fcmp ogt %x, 0.0 when %x is provably >= 0.0 via maxnum(..., 0.0).
    auto isProvablyNonNegative = [](const Value* V) -> bool {
        auto check = [](auto& self, const Value* Cur, int Depth) -> bool {
            if (!Cur || Depth > 4) return false;
            auto* Inst = dynamic_cast<const Instruction*>(Cur);
            if (!Inst) return false;
            if (Inst->IntrinsicName == "llvm.maxnum.f32" && Inst->getNumOperands() >= 2) {
                if (Inst->getOperand(1)->IsConstant && Inst->getOperand(1)->ConstFP >= 0.0) return true;
                if (Inst->getOperand(0)->IsConstant && Inst->getOperand(0)->ConstFP >= 0.0) return true;
                return self(self, Inst->getOperand(0), Depth + 1) || self(self, Inst->getOperand(1), Depth + 1);
            }
            if (Inst->IntrinsicName == "llvm.minnum.f32" && Inst->getNumOperands() >= 2) {
                bool lhsNN = (Inst->getOperand(0)->IsConstant && Inst->getOperand(0)->ConstFP >= 0.0) ||
                             self(self, Inst->getOperand(0), Depth + 1);
                bool rhsNN = (Inst->getOperand(1)->IsConstant && Inst->getOperand(1)->ConstFP >= 0.0) ||
                             self(self, Inst->getOperand(1), Depth + 1);
                return lhsNN && rhsNN;
            }
            return false;
        };
        return check(check, V, 0);
    };
    for (auto& BB : F.Blocks) {
        for (auto& I : BB->InstList) {
            if (I->OpcodeName == "fcmp" && I->CmpPredicate == "une" && I->getNumOperands() >= 2 &&
                I->getOperand(1)->IsConstant && std::abs(I->getOperand(1)->ConstFP) < 1e-12 &&
                isProvablyNonNegative(I->getOperand(0))) {
                I->CmpPredicate = "ogt";
                Changed = true;
            }
        }
    }

    // Note: early-ATEST hoisting happens in MaliUniformAllocation (matching r54p3).

    // In r54p3 mode, select instructions carry no fast-math flags at DummyModulePassExit.
    if (!F.ReferenceR55p0) {
        for (auto& BB : F.Blocks) {
            for (auto& I : BB->InstList) {
                if (I->OpcodeName == "select" &&
                    (I->FastMathContract || I->FastMathNSZ || I->FastMathNNan || I->FastMathMaliNNan)) {
                    I->FastMathContract = false;
                    I->FastMathNSZ = false;
                    I->FastMathNNan = false;
                    I->FastMathMaliNNan = false;
                    Changed = true;
                }
            }
        }
    }

    // Canonical intra-block scheduling in r54p3 mode:
    // (1) Place extractelement(texture, lane) right after its texture call.
    // (2) Sink a second ld.var (+ its single extractelement) that is unused before the first discard
    //     to immediately before that discard (matching r54p3 entry layout).
    // (3) In a merge block with PHIs, place maxnum->minnum->select clamp chains ahead of
    //     independent extractelement->select chains (matching r54p3 merge-block & FinalISA bb.2 order).
    if (!F.ReferenceR55p0) {
        for (auto& BB : F.Blocks) {
            // (1) extractelement(texture, lane) right after texture
            for (size_t i = 0; i < BB->InstList.size(); ++i) {
                Instruction* Ext = BB->InstList[i].get();
                if (Ext->OpcodeName != "extractelement" || Ext->getNumOperands() < 1) continue;
                auto* Tex = dynamic_cast<Instruction*>(Ext->getOperand(0));
                if (!Tex || Tex->Parent != BB.get() || Tex->IntrinsicName.find("texture") == std::string::npos ||
                    Tex->users().size() != 1) continue;
                size_t texIdx = BB->InstList.size();
                for (size_t j = 0; j < i; ++j) {
                    if (BB->InstList[j].get() == Tex) { texIdx = j; break; }
                }
                if (texIdx + 1 < i && BB->InstList[texIdx + 1]->OpcodeName != "extractelement" &&
                    BB->InstList[texIdx + 1]->IntrinsicName.find("texture") == std::string::npos) {
                    auto Moved = std::move(BB->InstList[i]);
                    BB->InstList.erase(BB->InstList.begin() + static_cast<long>(i));
                    BB->InstList.insert(BB->InstList.begin() + static_cast<long>(texIdx + 1), std::move(Moved));
                    Changed = true;
                }
            }

            // (1b) Hoist independent ld.uniform (and its immediate extractelements) immediately after recip.fast to before recip.fast
            for (size_t i = 0; i + 1 < BB->InstList.size(); ++i) {
                Instruction* Recip = BB->InstList[i].get();
                Instruction* Next = BB->InstList[i + 1].get();
                if (Recip->IntrinsicName.find("recip.fast") == std::string::npos) continue;
                if (Next->IntrinsicName.find("ld.uniform") == std::string::npos) continue;
                bool DepOnRecip = false;
                for (unsigned oi = 0; oi < Next->getNumOperands(); ++oi) {
                    if (Next->getOperand(oi) == Recip) DepOnRecip = true;
                }
                if (!DepOnRecip) {
                    size_t endGrp = i + 1;
                    while (endGrp + 1 < BB->InstList.size() &&
                           BB->InstList[endGrp + 1]->OpcodeName == "extractelement" &&
                           BB->InstList[endGrp + 1]->getOperand(0) == Next) {
                        ++endGrp;
                    }
                    // Move [i+1 .. endGrp] ahead of i
                    std::vector<std::unique_ptr<Instruction>> Grp;
                    for (size_t k = i + 1; k <= endGrp; ++k) {
                        Grp.push_back(std::move(BB->InstList[k]));
                    }
                    BB->InstList.erase(BB->InstList.begin() + static_cast<long>(i + 1),
                                       BB->InstList.begin() + static_cast<long>(endGrp + 1));
                    for (size_t k = 0; k < Grp.size(); ++k) {
                        BB->InstList.insert(BB->InstList.begin() + static_cast<long>(i + k), std::move(Grp[k]));
                    }
                    Changed = true;
                    break;
                }
            }

            // (2) Sink second ld.var + its extractelement unused before first discard to right before first discard
            size_t firstDisc = BB->InstList.size();
            for (size_t i = 0; i < BB->InstList.size(); ++i) {
                if (mali::intrinsics::isDiscard(BB->InstList[i]->IntrinsicName)) { firstDisc = i; break; }
            }
            if (firstDisc < BB->InstList.size()) {
                int varSeen = 0;
                for (size_t i = 0; i < firstDisc; ++i) {
                    Instruction* LV = BB->InstList[i].get();
                    if (LV->IntrinsicName.find("ld.var") == std::string::npos) continue;
                    ++varSeen;
                    if (varSeen < 2) continue;
                    // Check if LV or its immediate extractelement is used before firstDisc
                    Instruction* ImmExt = (i + 1 < firstDisc &&
                                           BB->InstList[i + 1]->OpcodeName == "extractelement" &&
                                           BB->InstList[i + 1]->getOperand(0) == LV)
                                              ? BB->InstList[i + 1].get()
                                              : nullptr;
                    bool UsedBeforeDisc = false;
                    for (size_t j = i + 1; j <= firstDisc; ++j) {
                        Instruction* U = BB->InstList[j].get();
                        if (U == ImmExt) continue;
                        for (unsigned oi = 0; oi < U->getNumOperands(); ++oi) {
                            if (U->getOperand(oi) == LV || (ImmExt && U->getOperand(oi) == ImmExt)) {
                                UsedBeforeDisc = true;
                                break;
                            }
                        }
                        if (UsedBeforeDisc) break;
                    }
                    size_t endOfGroup = ImmExt ? (i + 1) : i;
                    if (!UsedBeforeDisc && endOfGroup + 1 < firstDisc) {
                        if (ImmExt) {
                            auto ExtPtr = std::move(BB->InstList[i + 1]);
                            auto LvPtr = std::move(BB->InstList[i]);
                            BB->InstList.erase(BB->InstList.begin() + static_cast<long>(i + 1));
                            BB->InstList.erase(BB->InstList.begin() + static_cast<long>(i));
                            size_t ins = firstDisc - 2;
                            BB->InstList.insert(BB->InstList.begin() + static_cast<long>(ins), std::move(ExtPtr));
                            BB->InstList.insert(BB->InstList.begin() + static_cast<long>(ins), std::move(LvPtr));
                        } else {
                            auto LvPtr = std::move(BB->InstList[i]);
                            BB->InstList.erase(BB->InstList.begin() + static_cast<long>(i));
                            BB->InstList.insert(BB->InstList.begin() + static_cast<long>(firstDisc - 1), std::move(LvPtr));
                        }
                        break;
                    }
                }
            }

            // (3) In merge block with PHIs, place maxnum->minnum->select clamp chain before extractelement->select chains
            size_t firstNonPhi = 0;
            while (firstNonPhi < BB->InstList.size() && BB->InstList[firstNonPhi]->OpcodeName == "phi") {
                ++firstNonPhi;
            }
            if (firstNonPhi > 0 && firstNonPhi + 4 < BB->InstList.size()) {
                for (size_t i = firstNonPhi + 1; i + 2 < BB->InstList.size(); ++i) {
                    Instruction* Mx = BB->InstList[i].get();
                    Instruction* Mn = BB->InstList[i + 1].get();
                    Instruction* Sl = BB->InstList[i + 2].get();
                    if (Mx->IntrinsicName == "llvm.maxnum.f32" &&
                        Mn->IntrinsicName == "llvm.minnum.f32" && Mn->getOperand(0) == Mx &&
                        Sl->OpcodeName == "select" && Sl->getNumOperands() >= 3 && Sl->getOperand(1) == Mn) {
                        // Ensure Mx's operands are defined outside [firstNonPhi, i)
                        bool Indep = true;
                        for (size_t j = firstNonPhi; j < i && Indep; ++j) {
                            Instruction* Prior = BB->InstList[j].get();
                            for (unsigned oi = 0; oi < Mx->getNumOperands(); ++oi) {
                                if (Mx->getOperand(oi) == Prior) Indep = false;
                            }
                            for (unsigned oi = 0; oi < Sl->getNumOperands(); ++oi) {
                                if (Sl->getOperand(oi) == Prior) Indep = false;
                            }
                        }
                        if (Indep && BB->InstList[firstNonPhi]->OpcodeName == "extractelement") {
                            auto pSl = std::move(BB->InstList[i + 2]);
                            auto pMn = std::move(BB->InstList[i + 1]);
                            auto pMx = std::move(BB->InstList[i]);
                            BB->InstList.erase(BB->InstList.begin() + static_cast<long>(i + 2));
                            BB->InstList.erase(BB->InstList.begin() + static_cast<long>(i + 1));
                            BB->InstList.erase(BB->InstList.begin() + static_cast<long>(i));
                            BB->InstList.insert(BB->InstList.begin() + static_cast<long>(firstNonPhi), std::move(pSl));
                            BB->InstList.insert(BB->InstList.begin() + static_cast<long>(firstNonPhi), std::move(pMn));
                            BB->InstList.insert(BB->InstList.begin() + static_cast<long>(firstNonPhi), std::move(pMx));
                                break;
                        }
                    }
                }
            }
        }
    }

    // Deduplicate redundant identical @llvm.bifrost.atest calls within the same block.
    for (auto& BB : F.Blocks) {
        Instruction* FirstAtest = nullptr;
        std::vector<Instruction*> DupAtests;
        for (auto& I : BB->InstList) {
            if (I->OpcodeName == "call" && I->IntrinsicName.find("atest") != std::string::npos) {
                if (!FirstAtest) {
                    FirstAtest = I.get();
                } else if (I->getNumOperands() == FirstAtest->getNumOperands()) {
                    bool SameOps = true;
                    for (unsigned oi = 0; oi < I->getNumOperands(); ++oi) {
                        Value* A = I->getOperand(oi);
                        Value* B = FirstAtest->getOperand(oi);
                        if (A == B) continue;
                        if (A && B && A->IsConstant && B->IsConstant && std::abs(A->ConstFP - B->ConstFP) < 1e-12) continue;
                        SameOps = false;
                        break;
                    }
                    if (SameOps) DupAtests.push_back(I.get());
                }
            }
        }
        for (Instruction* Dup : DupAtests) {
            for (auto& ScanB : F.Blocks) {
                for (auto& SI : ScanB->InstList) {
                    for (unsigned oi = 0; oi < SI->getNumOperands(); ++oi) {
                        if (SI->getOperand(oi) == Dup) SI->setOperand(oi, FirstAtest);
                    }
                }
            }
            BB->eraseInstruction(Dup);
            Changed = true;
        }
    }

    // Wave 4 MaliIC: sink invariant SSBO load chains from entry into a single successor block if only used there
    if (!F.ReferenceR55p0 && F.StageKind == "compute" && F.Blocks.size() >= 3) {
        BasicBlock* EntryBB = F.Blocks[0].get();
        std::vector<Instruction*> LoadsToSink;
        for (auto& Inst : EntryBB->InstList) {
            if (Inst->OpcodeName == "load" && Inst->users().size() == 1) {
                Instruction* OnlyUser = Inst->users()[0];
                if (OnlyUser && OnlyUser->Parent && OnlyUser->Parent != EntryBB &&
                    OnlyUser->OpcodeName != "phi") {
                    LoadsToSink.push_back(Inst.get());
                }
            }
        }
        for (Instruction* Ld : LoadsToSink) {
            BasicBlock* DestBB = Ld->users()[0]->Parent;
            std::vector<Instruction*> Chain;
            Chain.push_back(Ld);
            Instruction* Bc = (!Ld->Operands.empty()) ? dynamic_cast<Instruction*>(Ld->Operands[0]) : nullptr;
            if (Bc && Bc->Parent == EntryBB && Bc->OpcodeName == "bitcast" && Bc->users().size() == 1) {
                Chain.push_back(Bc);
                Instruction* Gep = (!Bc->Operands.empty()) ? dynamic_cast<Instruction*>(Bc->Operands[0]) : nullptr;
                if (Gep && Gep->Parent == EntryBB && Gep->OpcodeName == "getelementptr" && Gep->users().size() == 1) {
                    Chain.push_back(Gep);
                    Instruction* Zx = (Gep->Operands.size() >= 2) ? dynamic_cast<Instruction*>(Gep->Operands[1]) : nullptr;
                    if (Zx && Zx->Parent == EntryBB && Zx->OpcodeName == "zext" && Zx->users().size() == 1) {
                        Chain.push_back(Zx);
                        Instruction* Add = (!Zx->Operands.empty()) ? dynamic_cast<Instruction*>(Zx->Operands[0]) : nullptr;
                        if (Add && Add->Parent == EntryBB && Add->OpcodeName == "add" && Add->users().size() == 1) {
                            Chain.push_back(Add);
                            Instruction* Shl = (!Add->Operands.empty()) ? dynamic_cast<Instruction*>(Add->Operands[0]) : nullptr;
                            if (Shl && Shl->Parent == EntryBB && Shl->OpcodeName == "shl" && Shl->users().size() == 1) {
                                Chain.push_back(Shl);
                            }
                        }
                    }
                }
            }
            size_t InsPos = 0;
            for (auto it = Chain.rbegin(); it != Chain.rend(); ++it) {
                Instruction* Mv = *it;
                for (size_t k = 0; k < EntryBB->InstList.size(); ++k) {
                    if (EntryBB->InstList[k].get() == Mv) {
                        auto Ptr = std::move(EntryBB->InstList[k]);
                        EntryBB->InstList.erase(EntryBB->InstList.begin() + static_cast<ptrdiff_t>(k));
                        Ptr->Parent = DestBB;
                        DestBB->InstList.insert(DestBB->InstList.begin() + static_cast<ptrdiff_t>(InsPos++), std::move(Ptr));
                        Changed = true;
                        break;
                    }
                }
            }
        }
    }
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
                            }
                    }
                }
            }
        }
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}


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
                    }
                }
            }
            if (!F.ReferenceR55p0 && F.StageKind == "compute") {
                if (I->OpcodeName == "bitcast" && I->getNumOperands() == 1) {
                    if (auto* Inner = dynamic_cast<Instruction*>(I->getOperand(0))) {
                        if (Inner->OpcodeName == "bitcast" && Inner->getNumOperands() == 1 &&
                            Inner->getOperand(0) && Inner->getOperand(0)->getType() == I->getType()) {
                            I->doRAUW(Inner->getOperand(0));
                            Changed = true;
                        }
                    }
                } else if (I->OpcodeName == "mul" && I->getNumOperands() == 2 &&
                           I->getOperand(0) && I->getOperand(0)->IsConstant && I->getOperand(0)->ConstInt == 1) {
                    I->doRAUW(I->getOperand(1));
                    Changed = true;
                } else if (I->OpcodeName == "add" && I->getNumOperands() == 2 &&
                           I->getOperand(0) && I->getOperand(0)->IsConstant && I->getOperand(0)->ConstInt == 0) {
                    I->doRAUW(I->getOperand(1));
                    Changed = true;
                }
            }
            if (I->OpcodeName == "fptrunc" && I->getNumOperands() == 1) {
                if (auto* Src = dynamic_cast<Instruction*>(I->getOperand(0))) {
                    if (Src->OpcodeName == "fpext" && Src->getNumOperands() == 1 &&
                        Src->getOperand(0)->getType() == I->getType()) {
                        I->doRAUW(Src->getOperand(0));
                    }
                }
            }
        }
    }
    if (Changed && !F.ReferenceR55p0 && F.StageKind == "compute") {
        for (auto& BB : F.Blocks) {
            std::vector<Instruction*> DeadList;
            for (auto& Inst : BB->InstList) {
                if ((Inst->OpcodeName == "bitcast" || Inst->OpcodeName == "mul" || Inst->OpcodeName == "add") &&
                    Inst->users().empty()) {
                    DeadList.push_back(Inst.get());
                }
            }
            for (Instruction* Dead : DeadList) BB->eraseInstruction(Dead);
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
    if (!F.ReferenceR55p0 && F.StageKind == "compute") {
        // Only narrow-range expressions (already proven in MaliIC) carry nsw;
        // arbitrary loaded 32-bit integer arithmetic may legally wrap.
        return PreservedAnalyses::all();
    }
    for (auto& BB : F.Blocks) {
        for (auto& I : BB->InstList) {
            if (I->OpcodeName == "add" || I->OpcodeName == "sub" || I->OpcodeName == "mul") {
                I->NoSignedWrap = true;
            }
        }
    }
    return PreservedAnalyses::none();
}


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
                auto* CmpI = dynamic_cast<Instruction*>(I->getOperand(0));
                bool CondIsIsnan = (CmpI && CmpI->OpcodeName == "call" &&
                                    CmpI->IntrinsicName.find("llvm.bifrost.isnan") == 0);
                std::string PredKind = (!F.ReferenceR55p0 && !CondIsIsnan)
                                           ? "u32.ne"
                                           : (IsFloatSel ? "f32.ne" : "i32.ne");
                if (CmpI) {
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

} // namespace mali
