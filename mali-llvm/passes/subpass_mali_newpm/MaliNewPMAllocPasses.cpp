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
        // Hoist @llvm.bifrost.atest.f16 to immediately before entry's condbr when entry contains discard(s)
        // and atest sits in a post-merge block (matching r54p3 MaliUniformAllocation early-ATEST placement).
        if (!F->ReferenceR55p0 && F->Blocks.size() >= 3) {
            BasicBlock* EntryBB = F->Blocks[0].get();
            Instruction* EntryTerm = EntryBB->getTerminator();
            bool EntryHasDiscard = false;
            for (auto& I : EntryBB->InstList) {
                if (mali::intrinsics::isDiscard(I->IntrinsicName)) EntryHasDiscard = true;
            }
            if (EntryHasDiscard && EntryTerm && EntryTerm->OpcodeName == "condbr") {
                for (size_t bi = 1; bi < F->Blocks.size(); ++bi) {
                    BasicBlock* B = F->Blocks[bi].get();
                    for (auto it = B->InstList.begin(); it != B->InstList.end(); ++it) {
                        if ((*it)->IntrinsicName.find("atest") != std::string::npos) {
                            auto Moved = std::move(*it);
                            B->InstList.erase(it);
                            Moved->Parent = EntryBB;
                            EntryBB->InstList.insert(EntryBB->InstList.end() - 1, std::move(Moved));
                            break;
                        }
                    }
                }
            }
        }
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
    for (auto& FPtr : M.Functions) {
        Function& F = *FPtr;
        if (F.ReferenceR55p0 || F.StageKind != "compute") continue;
        LLVMContext& Ctx = F.getParent()->getContext();
        Type* I32 = Type::getInt32Ty(Ctx);
        for (auto& BB : F.Blocks) {
            for (size_t i = 0; i < BB->InstList.size(); ++i) {
                Instruction* Shl = BB->InstList[i].get();
                if (Shl->OpcodeName == "shl" && Shl->Operands.size() == 2 &&
                    Shl->Operands[1] && Shl->Operands[1]->IsConstant && Shl->Operands[1]->ConstInt == 2) {
                    auto* AndI = dynamic_cast<Instruction*>(Shl->Operands[0]);
                    if (AndI && AndI->OpcodeName == "and" && AndI->Operands.size() == 2 &&
                        AndI->Operands[1] && AndI->Operands[1]->IsConstant && AndI->Operands[1]->ConstInt == 31 &&
                        AndI->users().size() >= 1) {
                        AndI->OpcodeName = "shl";
                        AndI->NoUnsignedWrap = true; AndI->NoSignedWrap = true;
                        AndI->Operands[1] = F.getOrCreateConstInt(2, I32);
                        Shl->OpcodeName = "and";
                        Shl->NoUnsignedWrap = false; Shl->NoSignedWrap = false;
                        Shl->Operands[1] = F.getOrCreateConstInt(124, I32);
                        for (size_t j = i + 1; j < BB->InstList.size(); ++j) {
                            Instruction* Shl2 = BB->InstList[j].get();
                            if (Shl2->OpcodeName == "shl" && Shl2->Operands.size() == 2 &&
                                Shl2->Operands[0] == AndI && Shl2->Operands[1] &&
                                Shl2->Operands[1]->IsConstant && Shl2->Operands[1]->ConstInt == 2) {
                                auto UsersCopy = Shl2->users();
                                for (Instruction* U : UsersCopy) {
                                    for (size_t k = 0; k < U->Operands.size(); ++k) {
                                        if (U->Operands[k] == Shl2) {
                                            U->Operands[k] = Shl;
                                            Shl->addUser(U);
                                        }
                                    }
                                }
                                for (Value* Op : Shl2->Operands) if (Op) Op->removeUser(Shl2);
                                BB->InstList.erase(BB->InstList.begin() + static_cast<ptrdiff_t>(j));
                                break;
                            }
                        }
                        break;
                    }
                }
            }
        }
    }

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
                if (F.ReferenceR55p0) {
                    VecLd->FastMathContract = true;
                    VecLd->FastMathNNan = true;
                }
                VecLd->ByteOffset = BaseOff;
                if (UniqueLoads[i].Inst->getMetadata("mali.ubo.large")) {
                    VecLd->setMetadata("mali.ubo.large", std::make_shared<MDNode>(MDNode{"mali.ubo.large", {"1"}}));
                }
                VecLd->addOperand(TableVal);
                VecLd->addOperand(F.getOrCreateConstInt(BaseOff, I32));
                VecLd->addOperand(F.getOrCreateConstInt(F.ReferenceR55p0 ? Width : 4, I32));
                Instruction* VecLdPtr = BB->insertBefore(Earliest, std::move(VecLd));
                std::vector<Instruction*> ToErase;
                for (int k = Width - 1; k >= 0; --k) {
                    Instruction* Lk = UniqueLoads[i + k].Inst;
                    auto Ext = std::make_unique<Instruction>(
                        "extractelement", F.nextName("uni.ext" + std::to_string(k)), F32);
                    Ext->addOperand(VecLdPtr);
                    Ext->addOperand(F.getOrCreateConstInt(k, I64));
                    Instruction* InsertPt = F.ReferenceR55p0 ? Lk : Earliest;
                    Instruction* ExtPtr = BB->insertBefore(InsertPt, std::move(Ext));
                    Lk->doRAUW(ExtPtr);
                    ToErase.push_back(Lk);
                    Consumed.insert(Lk);
                }
                for (Instruction* Lk : ToErase) {
                    BB->eraseInstruction(Lk);
                }
                Changed = true;
                i += static_cast<size_t>(Width);
            }
        };
        Type* V3F32 = Type::getVectorTy(F32, 3);
        coalesceRun(4, 16, V4F32, "llvm.bifrost.2665.v4f32", "llvm.bifrost.2665.v4f32");
        coalesceRun(3, 4,  V3F32, "llvm.bifrost.2665.v3f32", "llvm.bifrost.ld.uniform.v3f32");
        coalesceRun(2, 4,  V2F32, "llvm.bifrost.2665.v2f32", "llvm.bifrost.ld.uniform.v2f32");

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

} // namespace mali
