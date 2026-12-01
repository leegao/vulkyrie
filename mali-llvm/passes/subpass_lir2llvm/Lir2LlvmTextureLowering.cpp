#include "Lir2LlvmTextureLowering.h"
#include "mali/MaliIntrinsics.h"

#include <algorithm>
#include <cstdint>

namespace mali {
namespace subpass_lir2llvm {

namespace {

/// Encodes the default r54p3 2D implicit-LOD `texture.conv` descriptor flags word.
/// Bit layout matches libGLES_mali.so r54p3 `lir2llvm` emission for 2D RGBA32F
/// normalized-coordinate implicit-LOD sampling (0x04787000 = 75002112).
constexpr int64_t kDefaultTex2DConvFlags = 75002112;
constexpr int64_t kDefaultTex2DExplicitLodFlags = 71856384;

bool isNodeConstZero(const cmpbe::cmpbe_node* N) {
    if (!N) return false;
    if (N->op == cmpbe::cmpbe_op::CONST_FLOAT && !N->const_floats.empty()) {
        return N->const_floats[0] == 0.0;
    }
    if (N->op == cmpbe::cmpbe_op::CONST_INT && !N->const_ints.empty()) {
        return N->const_ints[0] == 0;
    }
    return false;
}

void attachTextureMetadata(
    Instruction* I,
    const cmpbe::cmpbe_shader_context* Ctx,
    const cmpbe::cmpbe_node& Node) {
    if (!Node.sub_pred.empty()) {
        I->setMetadataTag("valhall.tex_mode", Node.sub_pred);
    }
    if (Node.sampler_node != 0) {
        I->setMetadataTag("mali.bindless.sampler", "1");
    }
    if (Node.bias_node != 0) {
        const cmpbe::cmpbe_node* BNode = Ctx->lir.findNode(Node.bias_node);
        bool IsWideBias = (BNode && BNode->byte_offset >= 1024);
        I->setMetadataTag("mali.tex.bias", IsWideBias ? "clamp_pos" : "clamp_signed");
    } else if (Node.lod_node != 0) {
        const cmpbe::cmpbe_node* LNode = Ctx->lir.findNode(Node.lod_node);
        if (LNode && !isNodeConstZero(LNode)) {
            I->setMetadataTag("mali.tex.bias", "clamp_pos");
        } else {
            I->setMetadataTag("mali.tex.lod", "explicit");
        }
    } else if (Node.is_explicit_lod) {
        I->setMetadataTag("mali.tex.lod", "explicit");
    }
}

} // namespace

Instruction* lowerTextureSample(
    Function* F,
    BasicBlock* BB,
    const cmpbe::cmpbe_shader_context* Ctx,
    const cmpbe::cmpbe_node& Node,
    const std::vector<Value*>& Args) {
    LLVMContext& LC = F->getParent()->getContext();
    Type* F32 = Type::getFloatTy(LC);
    Type* I32 = Type::getInt32Ty(LC);
    Type* I64 = Type::getInt64Ty(LC);
    Type* V4F32 = Type::getVectorTy(F32, 4);

    bool UseR54ConvForm =
        !Ctx->reference_r55p0 &&
        Node.op == cmpbe::cmpbe_op::TEX_2D &&
        Node.sub_pred.empty() &&
        Node.bias_node == 0 &&
        Node.lod_node == 0 &&
        !Node.is_explicit_lod &&
        Node.sampler_node == 0 &&
        !Args.empty() && Args[0] && Args[0]->getType() &&
        Args[0]->getType()->isVectorTy() &&
        Args[0]->getType()->getNumElements() == 2;

    if (UseR54ConvForm) {
        Value* CoordVec = Args[0];

        bool HasCoord4Widen = false;
        for (const auto& Existing : BB->InstList) {
            if (Existing->OpcodeName == "shufflevector" &&
                !Existing->Operands.empty() && Existing->Operands[0] == CoordVec &&
                Existing->ShuffleMask == std::vector<int>{0, 1, 0, 0}) {
                HasCoord4Widen = true;
                break;
            }
        }
        if (!HasCoord4Widen) {
            auto Widen = std::make_unique<Instruction>("shufflevector", Node.name + ".coord4", V4F32);
            Widen->addOperand(CoordVec);
            Widen->addOperand(F->getOrCreateUndef(CoordVec->getType()));
            Widen->ShuffleMask = {0, 1, 0, 0};
            BB->appendInst(std::move(Widen));
        }

        auto ExtU = std::make_unique<Instruction>("extractelement", Node.name + ".u", F32);
        ExtU->addOperand(CoordVec);
        ExtU->addOperand(F->getOrCreateConstInt(0, I32));
        Value* UVal = BB->appendInst(std::move(ExtU));

        auto ExtV = std::make_unique<Instruction>("extractelement", Node.name + ".v", F32);
        ExtV->addOperand(CoordVec);
        ExtV->addOperand(F->getOrCreateConstInt(1, I32));
        Value* VVal = BB->appendInst(std::move(ExtV));

        int64_t TexIdx = 5;
        int64_t SmpIdx = 1;
        if (const cmpbe::cmpbe_symbol* Sym = Ctx->lir.findSymbol(Node.sym_id)) {
            if (Sym->binding > 0) {
                SmpIdx = static_cast<int64_t>(Sym->binding);
            }
        }

        auto Tex = std::make_unique<Instruction>("call", Node.name, V4F32);
        Tex->IntrinsicName = intrinsics::textureConv2D(false);
        Tex->addOperand(UVal);
        Tex->addOperand(VVal);
        Tex->addOperand(F->getOrCreateConstInt(kDefaultTex2DConvFlags, I64));
        Tex->addOperand(F->getOrCreateConstInt(TexIdx, I32));
        Tex->addOperand(F->getOrCreateConstInt(SmpIdx, I32));
        attachTextureMetadata(Tex.get(), Ctx, Node);
        return BB->appendInst(std::move(Tex));
    }

    bool UseR54ExplicitLodForm =
        !Ctx->reference_r55p0 &&
        Node.op == cmpbe::cmpbe_op::TEX_2D &&
        Node.sub_pred.empty() &&
        Node.bias_node == 0 &&
        (Node.lod_node != 0 || Node.is_explicit_lod) &&
        Node.sampler_node == 0 &&
        Args.size() >= 2 && Args[0] && Args[0]->getType() &&
        Args[0]->getType()->isVectorTy() &&
        Args[0]->getType()->getNumElements() == 2 &&
        Args[1] != nullptr;

    auto extractConstructScalars = [](Value* CoordVec, Value*& UOut, Value*& VOut) -> bool {
        auto* Merge = dynamic_cast<Instruction*>(CoordVec);
        if (!Merge || Merge->OpcodeName != "shufflevector" || Merge->Operands.size() < 2) return false;
        auto* S0 = dynamic_cast<Instruction*>(Merge->Operands[0]);
        auto* S1 = dynamic_cast<Instruction*>(Merge->Operands[1]);
        if (!S0 || !S1 || S0->OpcodeName != "shufflevector" || S1->OpcodeName != "shufflevector") return false;
        auto* V0 = dynamic_cast<Instruction*>(S0->Operands[0]);
        auto* V1 = dynamic_cast<Instruction*>(S1->Operands[0]);
        if (!V0 || !V1 || V0->OpcodeName != "insertelement" || V1->OpcodeName != "insertelement") return false;
        if (V0->Operands.size() < 2 || V1->Operands.size() < 2) return false;
        UOut = V0->Operands[1];
        VOut = V1->Operands[1];
        return true;
    };

    if (!Ctx->reference_r55p0 && Ctx->stage == cmpbe::ShaderStage::Compute &&
        (Node.op == cmpbe::cmpbe_op::TEX_FETCH || Node.op == cmpbe::cmpbe_op::TEX_GATHER) &&
        !Args.empty() && Args[0] && Args[0]->getType() &&
        Args[0]->getType()->isVectorTy() && Args[0]->getType()->getNumElements() == 2) {
        Value* CoordVec = Args[0];
        bool IsFetch = (Node.op == cmpbe::cmpbe_op::TEX_FETCH);
        Type* CoordElemTy = IsFetch ? I32 : F32;
        Type* V4CoordTy = Type::getVectorTy(CoordElemTy, 4);
        auto Widen = std::make_unique<Instruction>("shufflevector", Node.name + ".coord4", V4CoordTy);
        Widen->addOperand(CoordVec);
        Widen->addOperand(F->getOrCreateUndef(CoordVec->getType()));
        Widen->ShuffleMask = {0, 1, 0, 0};
        BB->appendInst(std::move(Widen));

        Value* UVal = nullptr;
        Value* VVal = nullptr;
        if (!extractConstructScalars(CoordVec, UVal, VVal)) {
            auto ExtU = std::make_unique<Instruction>("extractelement", Node.name + ".u", CoordElemTy);
            ExtU->addOperand(CoordVec);
            ExtU->addOperand(F->getOrCreateConstInt(0, I32));
            UVal = BB->appendInst(std::move(ExtU));
            auto ExtV = std::make_unique<Instruction>("extractelement", Node.name + ".v", CoordElemTy);
            ExtV->addOperand(CoordVec);
            ExtV->addOperand(F->getOrCreateConstInt(1, I32));
            VVal = BB->appendInst(std::move(ExtV));
        }

        int64_t TexIdx = 5;
        int64_t SmpIdx = 2;
        auto Tex = std::make_unique<Instruction>("call", Node.name, V4F32);
        Tex->IntrinsicName = IsFetch ? "llvm.bifrost.texture.v4f32.i32" : "llvm.bifrost.texture.v4f32.f32";
        Tex->addOperand(UVal);
        Tex->addOperand(VVal);
        Tex->addOperand(F->getOrCreateConstInt(IsFetch ? 68706560LL : 71852288LL, I64));
        Tex->addOperand(F->getOrCreateConstInt(TexIdx, I32));
        Tex->addOperand(F->getOrCreateConstInt(SmpIdx, I32));
        if (IsFetch) {
            Tex->addOperand(F->getOrCreateConstInt(0, I32));
        } else {
            Tex->addOperand(F->getOrCreateConstFloat(0.0, F32));
        }
        attachTextureMetadata(Tex.get(), Ctx, Node);
        return BB->appendInst(std::move(Tex));
    }

    if (UseR54ExplicitLodForm) {
        Value* CoordVec = Args[0];
        Value* LodVal = Args[1];
        bool IsZeroLod = (LodVal && LodVal->IsConstant && std::abs(LodVal->ConstFP) < 1e-7);

        Value* LodBits = nullptr;
        if (!IsZeroLod) {
            auto MulLod = std::make_unique<Instruction>("fmul", Node.name + ".lod_scale", F32);
        MulLod->addOperand(LodVal);
        MulLod->addOperand(F->getOrCreateConstFloat(256.0, F32));
        Value* ScaledLod = BB->appendInst(std::move(MulLod));

        auto MaxLod = std::make_unique<Instruction>("call", Node.name + ".lod_max", F32);
        MaxLod->IntrinsicName = "llvm.maxnum.f32";
        MaxLod->addOperand(ScaledLod);
        MaxLod->addOperand(F->getOrCreateConstFloat(0.0, F32));
        Value* ClampedLo = BB->appendInst(std::move(MaxLod));

        auto MinLod = std::make_unique<Instruction>("call", Node.name + ".lod_min", F32);
        MinLod->IntrinsicName = "llvm.minnum.f32";
        MinLod->addOperand(ClampedLo);
        MinLod->addOperand(F->getOrCreateConstFloat(32767.0, F32));
        Value* ClampedLod = BB->appendInst(std::move(MinLod));

        auto Fptosi = std::make_unique<Instruction>("call", Node.name + ".lod_i32", I32);
        Fptosi->IntrinsicName = "llvm.bifrost.fptosi.tz.i32.f32";
        Fptosi->addOperand(ClampedLod);
        Value* LodI32 = BB->appendInst(std::move(Fptosi));

            auto CastLod = std::make_unique<Instruction>("bitcast", Node.name + ".lod_f32", F32);
            CastLod->addOperand(LodI32);
            LodBits = BB->appendInst(std::move(CastLod));
        }

        Value* UVal = nullptr;
        Value* VVal = nullptr;
        bool IsComputeZeroLod = (IsZeroLod && Ctx->stage == cmpbe::ShaderStage::Compute);
        if (IsComputeZeroLod) {
            auto Widen = std::make_unique<Instruction>("shufflevector", Node.name + ".coord4", V4F32);
            Widen->addOperand(CoordVec);
            Widen->addOperand(F->getOrCreateUndef(CoordVec->getType()));
            Widen->ShuffleMask = {0, 1, 0, 0};
            BB->appendInst(std::move(Widen));
        }
        if (!IsComputeZeroLod || !extractConstructScalars(CoordVec, UVal, VVal)) {
            auto ExtU = std::make_unique<Instruction>("extractelement", Node.name + ".u", F32);
            ExtU->addOperand(CoordVec);
            ExtU->addOperand(F->getOrCreateConstInt(0, I32));
            UVal = BB->appendInst(std::move(ExtU));

            auto ExtV = std::make_unique<Instruction>("extractelement", Node.name + ".v", F32);
            ExtV->addOperand(CoordVec);
            ExtV->addOperand(F->getOrCreateConstInt(1, I32));
            VVal = BB->appendInst(std::move(ExtV));
        }

        int64_t TexIdx = 5;
        int64_t SmpIdx = 1;
        if (const cmpbe::cmpbe_symbol* Sym = Ctx->lir.findSymbol(Node.sym_id)) {
            if (Sym->binding > 0) SmpIdx = static_cast<int64_t>(Sym->binding);
        }

        auto Tex = std::make_unique<Instruction>("call", Node.name, V4F32);
        Tex->IntrinsicName = "llvm.bifrost.texture.v4f32.f32";
        Tex->addOperand(UVal);
        Tex->addOperand(VVal);
        Tex->addOperand(F->getOrCreateConstInt(IsComputeZeroLod ? 73953536LL : kDefaultTex2DExplicitLodFlags, I64));
        Tex->addOperand(F->getOrCreateConstInt(TexIdx, I32));
        Tex->addOperand(F->getOrCreateConstInt(SmpIdx, I32));
        if (LodBits) {
            Tex->addOperand(LodBits);
        } else {
            Tex->setMetadataTag("mali.tex.lod_zero", "1");
        }
        attachTextureMetadata(Tex.get(), Ctx, Node);
        return BB->appendInst(std::move(Tex));
    }

    auto I = std::make_unique<Instruction>("call", Node.name, V4F32);
    I->IntrinsicName = (Node.op == cmpbe::cmpbe_op::TEX_FETCH) ? "llvm.mali.tex.fetch.v4f32"
                                                               : "llvm.mali.tex.2d.v4f32";
    for (Value* A : Args) {
        I->addOperand(A);
    }
    attachTextureMetadata(I.get(), Ctx, Node);
    return BB->appendInst(std::move(I));
}

void sinkSingleUseExtracts(Function* F) {
    if (!F) return;
    for (auto& BB : F->Blocks) {
        bool Moved = true;
        int Guard = 0;
        while (Moved && Guard++ < 64) {
            Moved = false;
            for (size_t i = 0; i < BB->InstList.size(); ++i) {
                Instruction* Ext = BB->InstList[i].get();
                if (Ext->OpcodeName != "extractelement" || Ext->users().size() != 1) {
                    continue;
                }
                if (Ext->getNumOperands() >= 1) {
                    if (auto* SrcI = dynamic_cast<Instruction*>(Ext->getOperand(0))) {
                        if (intrinsics::isLdVar(SrcI->IntrinsicName)) {
                            continue;
                        }
                        if (intrinsics::isTexture2D(SrcI->IntrinsicName) &&
                            Ext->users()[0] && Ext->users()[0]->OpcodeName != "bitcast") {
                            bool HasLdUniformBetween = false;
                            for (size_t k = i + 1; k < BB->InstList.size() && BB->InstList[k].get() != Ext->users()[0]; ++k) {
                                if (intrinsics::isLdUniform(BB->InstList[k]->IntrinsicName) ||
                                    intrinsics::isLdVar(BB->InstList[k]->IntrinsicName)) {
                                    HasLdUniformBetween = true;
                                    break;
                                }
                            }
                            if (HasLdUniformBetween) continue;
                        }
                    }
                }
                Instruction* User = Ext->users()[0];
                if (!User || User->Parent != BB.get() || User->OpcodeName == "phi") {
                    continue;
                }
                // Keep texture coordinate extracts paired together before texture.conv.
                if (intrinsics::isTexture2D(User->IntrinsicName)) {
                    continue;
                }
                size_t UserIdx = BB->InstList.size();
                for (size_t j = i + 1; j < BB->InstList.size(); ++j) {
                    if (BB->InstList[j].get() == User) {
                        UserIdx = j;
                        break;
                    }
                }
                if (UserIdx < BB->InstList.size() && UserIdx > i + 1) {
                    auto Ptr = std::move(BB->InstList[i]);
                    BB->InstList.erase(BB->InstList.begin() + static_cast<ptrdiff_t>(i));
                    BB->InstList.insert(BB->InstList.begin() + static_cast<ptrdiff_t>(UserIdx - 1),
                                        std::move(Ptr));
                    Moved = true;
                    break;
                }
            }
        }
    }
}

} // namespace subpass_lir2llvm
} // namespace mali
