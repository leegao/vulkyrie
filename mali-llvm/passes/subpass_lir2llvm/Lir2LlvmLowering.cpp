#include "subpass_cmpbe_lir/CmpbeLirPassesInternal.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <map>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

#include "cmpbe/CmpbeLIRPasses.h"
#include "mali/MaliIntrinsics.h"
#include "mali/MaliLegacyPasses.h"
#include "mali/MaliMetadata.h"
#include "mali/MaliNewPMPasses.h"
#include "mali/MaliPassFramework.h"
#include "mali/StaticPassManager.h"
#include "subpass_lir2llvm/Lir2LlvmTextureLowering.h"
#include "valhall/ValhallMachinePasses.h"
#include "valhall/ValhallStaticPipelines.h"
#include "valhall/ValhallTargetMachine.h"

namespace cmpbe {

// ============================================================================
// 0x01c84280 (r55p0: 0x001939f0): lir2llvm
// Lowers multi-block CMPBE LIR into LLVM IR with full support for scalar/vector
// float/half/int/bool types, bitwise/bitfield ops, UBO/SSBO buffers, .rodata
// constant tables, images, and control flow (br, condbr, phi, discard, ret).
// ============================================================================
static mali::Type* resolveLLVMNodeType(mali::LLVMContext& Ctx, const cmpbe_node& N) {
    using namespace mali;
    if (N.sub_pred == "unpack_half2x16") {
        return Type::getVectorTy(Type::getHalfTy(Ctx), 2);
    }
    Type* ScalarTy = nullptr;
    if (N.bit_width == 1) {
        ScalarTy = Type::getInt1Ty(Ctx);
    } else if (N.is_float) {
        ScalarTy = (N.bit_width == 16 || N.relaxed_precision) ? Type::getHalfTy(Ctx) : Type::getFloatTy(Ctx);
    } else {
        ScalarTy = Type::getIntNTy(Ctx, N.bit_width ? N.bit_width : 32);
    }
    if (N.num_components > 1) {
        return Type::getVectorTy(ScalarTy, N.num_components);
    }
    return ScalarTy;
}

static void populateLLVMModuleFromLIR(const cmpbe_shader_context* ctx, mali::Module& M) {
    using namespace mali;
    LLVMContext& Ctx = M.getContext();
    Type* F32 = Type::getFloatTy(Ctx);
    Type* F16 = Type::getHalfTy(Ctx);
    Type* I32 = Type::getInt32Ty(Ctx);
    Type* I16 = Type::getInt16Ty(Ctx);
    Type* I64 = Type::getInt64Ty(Ctx);
    Type* I1  = Type::getInt1Ty(Ctx);
    Type* V4F32 = Type::getVectorTy(F32, 4);
    Type* VoidT = Type::getVoidTy(Ctx);

    M.getOrInsertNamedMetadata("module_metadata");
    M.getOrInsertNamedMetadata("symb.suni");
    M.getOrInsertNamedMetadata("symb.sinp");
    M.getOrInsertNamedMetadata("symb.sout");

    // Emit promoted .rodata lookup tables (addrspace(2)) into Module::Globals (matches bc6.spv @cnst_alloca_*)
    for (const auto& Tab : ctx->lir.rodata_tables) {
        uint32_t ByteSz = static_cast<uint32_t>(Tab.init_values.size() * std::max(1u, Tab.elem_bit_width / 8));
        M.Globals.push_back(std::make_unique<GlobalVariable>(Tab.name, /*AddressSpace=*/2, ByteSz, 1));
    }

    Function* F = M.createFunction("__start", /*IsDecl=*/false);
    F->StageKind = (ctx->stage == ShaderStage::Vertex)      ? "vertex"
                   : (ctx->stage == ShaderStage::TessControl) ? "tessellation_control"
                   : (ctx->stage == ShaderStage::TessEval)    ? "tessellation_evaluation"
                   : (ctx->stage == ShaderStage::Geometry)    ? "geometry"
                   : (ctx->stage == ShaderStage::Compute)     ? "compute"
                   : "fragment";
    F->ReferenceR55p0 = ctx->reference_r55p0;
    F->DenormFTZ32 = ctx->denorm_ftz_32;
    F->HasControlBarrier = ctx->has_control_barrier;
    F->HasSubgroupOps = ctx->has_subgroup_ops;
    F->SpirvVersion = ctx->spirv_version;
    F->SpirvByteSize = static_cast<uint32_t>(ctx->spirv_words.size() * 4);
    {
        uint32_t h = 2166136261u;
        for (uint32_t w : ctx->spirv_words) {
            h ^= w;
            h *= 16777619u;
        }
        F->SpirvHash = h;
    }
    F->OutputVertices = ctx->output_vertices;
    F->InputPrimMode = ctx->input_prim_mode;
    F->EmitBisect = ctx->emit_bisect;
    M.EmitBisect = ctx->emit_bisect;
    F->setMetadataTag("function_metadata");

    bool HasDiscardInShader = false;
    for (const auto& CheckBB : ctx->lir.blocks) {
        for (const auto& CheckN : CheckBB.nodes) {
            if (!CheckN.erased && CheckN.op == cmpbe_op::DISCARD) {
                HasDiscardInShader = true;
                break;
            }
        }
    }

    // Create all BasicBlocks upfront so multi-block branches and PHIs can reference them
    const bool EmitR54PrologueBB = !ctx->reference_r55p0 && !ctx->lir.blocks.empty();
    BasicBlock* PrologueBB = nullptr;
    if (EmitR54PrologueBB) {
        PrologueBB = F->createBasicBlock("0");
    }
    std::unordered_map<uint32_t, BasicBlock*> LabelToBB;
    for (const auto& LBB : ctx->lir.blocks) {
        BasicBlock* BB = F->createBasicBlock(EmitR54PrologueBB && LBB.name == "entry" ? "1" : LBB.name);
        LabelToBB[LBB.label_id] = BB;
    }
    if (F->Blocks.empty()) {
        F->createBasicBlock("entry");
    }
    const size_t LirBlockOffset = EmitR54PrologueBB ? 1 : 0;
    if (PrologueBB && F->Blocks.size() > LirBlockOffset) {
        BasicBlock* FirstBodyBB = F->Blocks[LirBlockOffset].get();
        auto BrI = std::make_unique<Instruction>("br", "", VoidT);
        BrI->addOperand(FirstBodyBB);
        PrologueBB->appendInst(std::move(BrI));
        PrologueBB->Successors.push_back(FirstBodyBB);
        FirstBodyBB->Predecessors.push_back(PrologueBB);
    }

    std::unordered_map<uint32_t, Value*> NodeToVal;
    auto getValOrDefault = [&](uint32_t nodeId, Type* ExpectedTy = nullptr) -> Value* {
        auto it = NodeToVal.find(nodeId);
        if (it != NodeToVal.end() && it->second != nullptr) return it->second;
        Type* T = ExpectedTy ? ExpectedTy : F32;
        if (T->isFloatingPointTy()) return F->getOrCreateConstFloat(0.0, T);
        if (T->isVectorTy()) {
            auto V = std::make_unique<Value>("zero_vec", T);
            V->IsConstant = true;
            for (unsigned k = 0; k < T->getNumElements(); ++k) {
                if (T->getElementType()->isFloatingPointTy())
                    V->ConstVecElems.push_back(F->getOrCreateConstFloat(0.0, T->getElementType()));
                else
                    V->ConstVecElems.push_back(F->getOrCreateConstInt(0, T->getElementType()));
            }
            Value* Ptr = V.get();
            F->OwnedValues.push_back(std::move(V));
            return Ptr;
        }
        return F->getOrCreateConstInt(0, T);
    };

    Value* FragCoverageInit = nullptr;
    Value* FragBarycentric = nullptr;
    std::unordered_map<uint32_t, Value*> SymHandleVal;
    struct DeferredLLVMPhi {
        Instruction* PhiInst;
        uint32_t NodeId;
        Type* ResTy;
        std::vector<uint32_t> Args;
        std::vector<std::pair<uint32_t, uint32_t>> Incomings;
        BasicBlock* ParentBB;
    };
    std::vector<DeferredLLVMPhi> DeferredPhis;

    for (size_t bbi = 0; bbi < ctx->lir.blocks.size(); ++bbi) {
        const auto& LBB = ctx->lir.blocks[bbi];
        BasicBlock* BB = F->Blocks[bbi + LirBlockOffset].get();

        std::unordered_map<uint32_t, Instruction*> RtBlendInBB;
        std::unordered_map<uint32_t, std::array<Value*, 4>> RtBlendLanesInBB;
        std::unordered_map<uint32_t, Instruction*> OutAttrInBB;
        std::unordered_set<uint32_t> NoPerspVecDeferNodes;
        std::unordered_map<uint32_t, uint32_t> LirNodeUseCount;
        for (const auto& ScanBB : ctx->lir.blocks) {
            for (const auto& ScanN : ScanBB.nodes) {
                if (ScanN.erased) continue;
                for (uint32_t a : ScanN.args) LirNodeUseCount[a]++;
            }
        }
        if (!ctx->reference_r55p0) {
            for (const auto& ScanBB : ctx->lir.blocks) {
                for (const auto& ScanN : ScanBB.nodes) {
                    if (!ScanN.erased && ScanN.op == cmpbe_op::VECTOR_COMBINE && ScanN.args.size() == 2) {
                        const cmpbe_node* A0 = ctx->lir.findNode(ScanN.args[0]);
                        const cmpbe_node* A1 = ctx->lir.findNode(ScanN.args[1]);
                        if (A0 && A1 &&
                            A0->op == cmpbe_op::LD_VAR_INTERP && A1->op == cmpbe_op::LD_VAR_INTERP &&
                            A0->num_components == 1 && A1->num_components == 1 &&
                            A0->sym_id == A1->sym_id &&
                            (A0->byte_offset / 16) == (A1->byte_offset / 16) &&
                            LirNodeUseCount[A0->id] == 1 && LirNodeUseCount[A1->id] == 1) {
                            const cmpbe_symbol* Sym = ctx->lir.findSymbol(A0->sym_id);
                            if (Sym && Sym->no_perspective) {
                                NoPerspVecDeferNodes.insert(A0->id);
                                NoPerspVecDeferNodes.insert(A1->id);
                            }
                        }
                    }
                }
            }
        }
        std::unordered_map<uint64_t, Value*> InAttrInBB;
        std::unordered_map<std::string, Value*> InVarInBB;
        std::unordered_map<uint64_t, Instruction*> InUni128InBB;
        for (const auto& N : LBB.nodes) {
            if (N.erased) continue;
            Type* ResTy = resolveLLVMNodeType(Ctx, N);

            switch (N.op) {
            case cmpbe_op::CONST_FLOAT: {
                double Val = N.const_floats.empty() ? 0.0 : N.const_floats[0];
                NodeToVal[N.id] = F->getOrCreateConstFloat(Val, ResTy->isFloatingPointTy() ? ResTy : F32);
                break;
            }
            case cmpbe_op::CONST_INT: {
                int64_t Val = N.const_ints.empty() ? 0 : N.const_ints[0];
                NodeToVal[N.id] = F->getOrCreateConstInt(Val, ResTy->isIntegerTy() ? ResTy : I32);
                break;
            }
            case cmpbe_op::CONST_VEC:
            case cmpbe_op::VECTOR_COMBINE: {
                if (!ctx->reference_r55p0 && N.args.size() == 2 &&
                    NoPerspVecDeferNodes.count(N.args[0]) && NoPerspVecDeferNodes.count(N.args[1])) {
                    const cmpbe_node* A0 = ctx->lir.findNode(N.args[0]);
                    const cmpbe_node* A1 = ctx->lir.findNode(N.args[1]);
                    std::string VarKey = std::to_string(A0->sym_id) + ":" + std::to_string(A0->byte_offset / 16u) + ":" + A0->sub_pred;
                    Value* BaseVarVec = InVarInBB.count(VarKey) ? InVarInBB[VarKey] : getValOrDefault(N.args[0]);
                    std::string WKey = "__nopersp_w__";
                    Value* WVal = nullptr;
                    auto WIt = InVarInBB.find(WKey);
                    if (WIt != InVarInBB.end()) {
                        WVal = WIt->second;
                    } else {
                        auto SysW = std::make_unique<Instruction>("call", "frag_w", F32);
                        SysW->IntrinsicName = "llvm.bifrost.ld.var.sys.center.f32";
                        SysW->addOperand(F->getOrCreateConstInt(65536, I64));
                        WVal = BB->appendInst(std::move(SysW));
                        InVarInBB[WKey] = WVal;
                    }
                    Type* V1F32 = Type::getFixedVectorTy(F32, 1);
                    Type* V2F32 = Type::getVectorTy(F32, 2);
                    auto InsW = std::make_unique<Instruction>("insertelement", N.name + ".w.ins", V1F32);
                    InsW->addOperand(F->getOrCreateUndef(V1F32));
                    InsW->addOperand(WVal);
                    InsW->addOperand(F->getOrCreateConstInt(0, I32));
                    Value* W1 = BB->appendInst(std::move(InsW));

                    auto ShufW = std::make_unique<Instruction>("shufflevector", N.name + ".w.splat", V2F32);
                    ShufW->addOperand(W1);
                    ShufW->addOperand(F->getOrCreateUndef(V1F32));
                    ShufW->ShuffleMask = {0, 0};
                    Value* WSplat = BB->appendInst(std::move(ShufW));

                    auto ShufVar = std::make_unique<Instruction>("shufflevector", N.name + ".var.v2", V2F32);
                    ShufVar->addOperand(BaseVarVec);
                    ShufVar->addOperand(F->getOrCreateUndef(V4F32));
                    ShufVar->ShuffleMask = {
                        static_cast<int>((static_cast<uint32_t>(std::max(0, A0->byte_offset)) % 16u) / 4u),
                        static_cast<int>((static_cast<uint32_t>(std::max(0, A1->byte_offset)) % 16u) / 4u)
                    };
                    Value* VarV2 = BB->appendInst(std::move(ShufVar));

                    auto MulV2 = std::make_unique<Instruction>("fmul", N.name, V2F32);
                    MulV2->addOperand(VarV2);
                    MulV2->addOperand(WSplat);
                    NodeToVal[N.id] = BB->appendInst(std::move(MulV2));
                    break;
                }
                if (!N.args.empty()) {
                    // Emit r55p0 lir2llvm canonical vector construction (insertelement + shufflevector tree)
                    Value* Acc = F->getOrCreateUndef(ResTy);
                    for (size_t k = 0; k < N.args.size(); ++k) {
                        auto Ins = std::make_unique<Instruction>(
                            "insertelement",
                            N.name + ".ins" + std::to_string(k),
                            ResTy);
                        Ins->addOperand(Acc);
                        Ins->addOperand(getValOrDefault(N.args[k], ResTy->getElementType()));
                        Ins->addOperand(F->getOrCreateConstInt(static_cast<int64_t>(k), I32));
                        Acc = BB->appendInst(std::move(Ins));
                    }
                    NodeToVal[N.id] = Acc;
                } else {
                    auto V = std::make_unique<Value>(N.name, ResTy);
                    V->IsConstant = true;
                    unsigned NumE = ResTy->getNumElements();
                    for (unsigned k = 0; k < NumE; ++k) {
                        if (ResTy->getElementType()->isFloatingPointTy()) {
                            double ElemF = (k < N.const_floats.size()) ? N.const_floats[k] : 1.0;
                            V->ConstVecElems.push_back(F->getOrCreateConstFloat(ElemF, ResTy->getElementType()));
                        } else {
                            int64_t ElemI = (k < N.const_ints.size()) ? N.const_ints[k] : 0;
                            V->ConstVecElems.push_back(F->getOrCreateConstInt(ElemI, ResTy->getElementType()));
                        }
                    }
                    Value* Ptr = V.get();
                    F->OwnedValues.push_back(std::move(V));
                    NodeToVal[N.id] = Ptr;
                }
                break;
            }
            case cmpbe_op::LD_ATTR: {
                uint64_t AttrKey = (static_cast<uint64_t>(N.sym_id) << 32) | (N.byte_offset / 16u);
                if (ResTy->getScalarType()->isFloatingPointTy()) {
                    auto AttrIt = InAttrInBB.find(AttrKey);
                    if (AttrIt != InAttrInBB.end()) {
                        NodeToVal[N.id] = AttrIt->second;
                        break;
                    }
                }
                if (!SymHandleVal.count(N.sym_id)) {
                    auto SH = std::make_unique<Instruction>("call", "sym_inp_" + std::to_string(N.sym_id), I32);
                    SH->IntrinsicName = mali::intrinsics::getAttributeIndex(ctx->reference_r55p0);
                    SH->addOperand(F->getOrCreateConstInt(static_cast<int64_t>(SymHandleVal.size()), I32));
                    SymHandleVal[N.sym_id] = BB->appendInst(std::move(SH));
                }
                auto I = std::make_unique<Instruction>("call", N.name, ResTy);
                I->IntrinsicName = ResTy->getScalarType()->isFloatingPointTy()
                                       ? "llvm.bifrost.2651.v4f32"
                                       : (ResTy->isVectorTy() ? "llvm.bifrost.2662.v4i32" : "llvm.bifrost.2662.i32");
                I->ByteOffset = N.byte_offset;
                I->addOperand(SymHandleVal[N.sym_id]);
                Value* LoadedVal = BB->appendInst(std::move(I));
                NodeToVal[N.id] = LoadedVal;
                if (ResTy->getScalarType()->isFloatingPointTy()) {
                    InAttrInBB[AttrKey] = LoadedVal;
                }
                break;
            }
            case cmpbe_op::LD_VAR_INTERP: {
                const cmpbe_symbol* VarSym = ctx->lir.findSymbol(N.sym_id);
                bool IsNoPersp = (!ctx->reference_r55p0 && VarSym && VarSym->no_perspective);
                std::string VarKey;
                Value* BaseVarVal = nullptr;
                if (N.args.empty()) {
                    VarKey = std::to_string(N.sym_id) + ":" + std::to_string(N.byte_offset / 16u) + ":" + N.sub_pred;
                    auto VarIt = InVarInBB.find(VarKey);
                    if (VarIt != InVarInBB.end()) {
                        BaseVarVal = VarIt->second;
                    }
                }
                if (!BaseVarVal) {
                    if (!SymHandleVal.count(N.sym_id)) {
                        auto SH = std::make_unique<Instruction>("call", "sym_inp_" + std::to_string(N.sym_id), I32);
                        SH->IntrinsicName = mali::intrinsics::getAttributeIndex(ctx->reference_r55p0);
                        SH->addOperand(F->getOrCreateConstInt(0, I32));
                        BasicBlock* EntryBB = F->Blocks[LirBlockOffset].get();
                        if (!ctx->reference_r55p0 && !EntryBB->InstList.empty()) {
                            Instruction* InsertBefore = nullptr;
                            for (const auto& EI : EntryBB->InstList) {
                                if (!mali::intrinsics::isAttrIndex(EI->IntrinsicName) &&
                                    !mali::intrinsics::isBufferOf(EI->IntrinsicName)) {
                                    InsertBefore = EI.get();
                                    break;
                                }
                            }
                            SymHandleVal[N.sym_id] = InsertBefore
                                ? EntryBB->insertBefore(InsertBefore, std::move(SH))
                                : EntryBB->appendInst(std::move(SH));
                        } else {
                            SymHandleVal[N.sym_id] = BB->appendInst(std::move(SH));
                        }
                    }
                    if (!FragCoverageInit) {
                        auto Cov = std::make_unique<Instruction>("call", "cov_init", I16);
                        Cov->IntrinsicName = mali::intrinsics::getCumulativeCoverage(ctx->reference_r55p0);
                        FragCoverageInit = BB->appendInst(std::move(Cov));
                    }
                    if (!FragBarycentric) {
                        auto Bary = std::make_unique<Instruction>("call", "bary_ij", I32);
                        Bary->IntrinsicName = mali::intrinsics::getSampleCentroidId(ctx->reference_r55p0);
                        FragBarycentric = BB->appendInst(std::move(Bary));
                    }
                    Type* LoadTy = (!ctx->reference_r55p0 && N.num_components == 1) ? V4F32 : ResTy;
                    auto I = std::make_unique<Instruction>("call", N.name, LoadTy);
                    I->IntrinsicName = mali::intrinsics::ldVar("v4f32", ctx->reference_r55p0);
                    if (!N.sub_pred.empty()) I->setMetadataTag("valhall.var_mode", N.sub_pred);
                    if (IsNoPersp) I->setMetadataTag("valhall.noperspective", "1");
                    if (ctx->reference_r55p0) {
                        I->FastMathContract = true;
                        I->FastMathNNan = true;
                    }
                    I->ByteOffset = (N.byte_offset / 16) * 16;
                    I->addOperand(F->getOrCreateConstInt(2, I64));
                    I->addOperand(FragBarycentric);
                    I->addOperand(SymHandleVal[N.sym_id]);
                    for (uint32_t A : N.args) I->addOperand(getValOrDefault(A, I32));
                    BaseVarVal = BB->appendInst(std::move(I));
                    if (!VarKey.empty()) {
                        InVarInBB[VarKey] = BaseVarVal;
                    }
                }

                if (NoPerspVecDeferNodes.count(N.id)) {
                    NodeToVal[N.id] = BaseVarVal;
                    break;
                }
                Value* OutVarVal = BaseVarVal;
                if (!ctx->reference_r55p0 && N.num_components == 1 &&
                    BaseVarVal->getType() && BaseVarVal->getType()->isVectorTy()) {
                    int64_t Lane = (static_cast<uint32_t>(std::max(0, N.byte_offset)) % 16u) / 4u;
                    auto Ext = std::make_unique<Instruction>("extractelement", N.name + ".lane" + std::to_string(Lane), ResTy);
                    Ext->addOperand(BaseVarVal);
                    Ext->addOperand(F->getOrCreateConstInt(Lane, I32));
                    OutVarVal = BB->appendInst(std::move(Ext));
                }

                if (IsNoPersp && OutVarVal->getType() && !OutVarVal->getType()->isVectorTy()) {
                    // Load gl_FragCoord.w via LD_VAR_SPECIAL (index 2 / 65536) and multiply
                    // to undo perspective 1/w interpolation for NoPerspective varyings.
                    std::string WKey = "__nopersp_w__";
                    Value* WVal = nullptr;
                    auto WIt = InVarInBB.find(WKey);
                    if (WIt != InVarInBB.end()) {
                        WVal = WIt->second;
                    } else {
                        auto SysW = std::make_unique<Instruction>("call", "frag_w", F32);
                        SysW->IntrinsicName = "llvm.bifrost.ld.var.sys.center.f32";
                        SysW->addOperand(F->getOrCreateConstInt(65536, I64));
                        WVal = BB->appendInst(std::move(SysW));
                        InVarInBB[WKey] = WVal;
                    }
                    auto MulW = std::make_unique<Instruction>("fmul", N.name + ".nopersp", ResTy);
                    MulW->addOperand(OutVarVal);
                    MulW->addOperand(WVal);
                    OutVarVal = BB->appendInst(std::move(MulW));
                }
                NodeToVal[N.id] = OutVarVal;
                break;
            }
            case cmpbe_op::LD_UNIFORM: {
                uint64_t UniKey = (static_cast<uint64_t>(N.sym_id) << 32) | (N.byte_offset / 16u);
                if (N.byte_offset >= 512 && N.args.empty()) {
                    auto UIt = InUni128InBB.find(UniKey);
                    if (UIt != InUni128InBB.end()) {
                        UIt->second->IntrinsicName = mali::intrinsics::ldUniform("v4f32", ctx->reference_r55p0);
                        NodeToVal[N.id] = UIt->second;
                        break;
                    }
                }
                if (!SymHandleVal.count(N.sym_id)) {
                    auto SH = std::make_unique<Instruction>("call", "sym_uni_" + std::to_string(N.sym_id), I32);
                    SH->IntrinsicName = mali::intrinsics::getBufferOf(ctx->reference_r55p0);
                    int64_t TblId = (ctx->spirv_version >= 0x00010600u)
                                        ? static_cast<int64_t>(4 + SymHandleVal.size())
                                        : 4;
                    SH->addOperand(F->getOrCreateConstInt(TblId, I32));
                    SH->addOperand(F->getOrCreateConstInt(1, I32));
                    BasicBlock* EntryBB = F->Blocks[LirBlockOffset].get();
                    if (!ctx->reference_r55p0 && !EntryBB->InstList.empty()) {
                        Instruction* InsertBefore = nullptr;
                        for (const auto& EI : EntryBB->InstList) {
                            if (!mali::intrinsics::isAttrIndex(EI->IntrinsicName) &&
                                !mali::intrinsics::isBufferOf(EI->IntrinsicName)) {
                                InsertBefore = EI.get();
                                break;
                            }
                        }
                        SymHandleVal[N.sym_id] = InsertBefore
                            ? EntryBB->insertBefore(InsertBefore, std::move(SH))
                            : EntryBB->appendInst(std::move(SH));
                    } else {
                        SymHandleVal[N.sym_id] = BB->appendInst(std::move(SH));
                    }
                }
                auto I = std::make_unique<Instruction>("call", N.name, ResTy);
                I->IntrinsicName = mali::intrinsics::ldUniform(
                    ResTy->isVectorTy() ? "v4f32" : (ResTy->isIntegerTy() ? "i32" : "f32"),
                    ctx->reference_r55p0);
                const cmpbe_symbol* UniSym = ctx->lir.findSymbol(N.sym_id);
                if (!ctx->reference_r55p0 && UniSym && UniSym->array_length > 32) {
                    I->setMetadataTag("mali.ubo.large", std::to_string(UniSym->array_length));
                }
                if (ctx->reference_r55p0) {
                    I->FastMathContract = ResTy->getScalarType()->isFloatingPointTy();
                    I->FastMathNNan = ResTy->getScalarType()->isFloatingPointTy();
                }
                I->ByteOffset = N.byte_offset;
                I->addOperand(SymHandleVal[N.sym_id]);
                if (!N.args.empty()) {
                    I->addOperand(getValOrDefault(N.args[0], I32));
                } else {
                    I->addOperand(F->getOrCreateConstInt(N.byte_offset, I32));
                }
                I->addOperand(F->getOrCreateConstInt(4, I32));
                Instruction* UniInst = BB->appendInst(std::move(I));
                NodeToVal[N.id] = UniInst;
                if (N.byte_offset >= 512 && N.args.empty()) {
                    InUni128InBB[UniKey] = UniInst;
                }
                break;
            }
            case cmpbe_op::LEA_BUF: {
                Type* PtrTy = Type::getPointerTy(Type::getInt8Ty(Ctx), /*AddrSpace=*/1);
                auto I = std::make_unique<Instruction>("call", N.name, PtrTy);
                I->IntrinsicName = "llvm.bifrost.2695.p1i8"; // lea.buf
                if (!N.sub_pred.empty()) I->setMetadataTag("valhall.buf_mode", N.sub_pred);
                I->ByteOffset = N.byte_offset;
                for (uint32_t A : N.args) I->addOperand(getValOrDefault(A, I32));
                NodeToVal[N.id] = BB->appendInst(std::move(I));
                break;
            }
            case cmpbe_op::LD_BUFFER: {
                auto I = std::make_unique<Instruction>("call", N.name, ResTy);
                I->IntrinsicName = ResTy->isVectorTy() ? "llvm.bifrost.2664.v4i32" : "llvm.bifrost.2467.i32";
                I->ByteOffset = N.byte_offset;
                for (uint32_t A : N.args) I->addOperand(getValOrDefault(A, I32));
                NodeToVal[N.id] = BB->appendInst(std::move(I));
                break;
            }
            case cmpbe_op::RODATA_LOAD: {
                auto I = std::make_unique<Instruction>("call", N.name, ResTy);
                I->IntrinsicName = "llvm.mali.ld.rodata.i32";
                I->ByteOffset = N.byte_offset;
                if (N.args.size() >= 2) I->addOperand(getValOrDefault(N.args[1], I32));
                NodeToVal[N.id] = BB->appendInst(std::move(I));
                break;
            }
            case cmpbe_op::ST_BUFFER:
            case cmpbe_op::IMAGE_WRITE: {
                auto I = std::make_unique<Instruction>("call", "", VoidT);
                I->IntrinsicName = (N.op == cmpbe_op::IMAGE_WRITE) ? "llvm.bifrost.2767.v4f16.p106v4f16"
                                                                   : "llvm.mali.st.buf.v4i32";
                if (!N.sub_pred.empty()) I->setMetadataTag("valhall.img_mode", N.sub_pred);
                I->ByteOffset = N.byte_offset;
                for (uint32_t A : N.args) I->addOperand(getValOrDefault(A));
                BB->appendInst(std::move(I));
                break;
            }
            case cmpbe_op::TEX_2D:
            case cmpbe_op::TEX_FETCH: {
                std::vector<Value*> TexArgs;
                TexArgs.reserve(N.args.size());
                for (uint32_t A : N.args) TexArgs.push_back(getValOrDefault(A));
                NodeToVal[N.id] = mali::subpass_lir2llvm::lowerTextureSample(F, BB, ctx, N, TexArgs);
                break;
            }
            case cmpbe_op::TEX_GATHER: {
                auto I = std::make_unique<Instruction>("call", N.name, V4F32);
                I->IntrinsicName = "llvm.mali.texg.2d.v4f32";
                if (!N.args.empty()) I->addOperand(getValOrDefault(N.args[0]));
                NodeToVal[N.id] = BB->appendInst(std::move(I));
                break;
            }
            case cmpbe_op::IMAGE_QUERY_SIZE: {
                auto I = std::make_unique<Instruction>("call", N.name, ResTy);
                I->IntrinsicName = "llvm.mali.image.query.size";
                NodeToVal[N.id] = BB->appendInst(std::move(I));
                break;
            }
            case cmpbe_op::FADD:
            case cmpbe_op::FSUB:
            case cmpbe_op::FMUL:
            case cmpbe_op::FDIV: {
                if (N.op == cmpbe_op::FDIV && !ctx->reference_r55p0 &&
                    ResTy && ResTy->isFloatTy() && N.args.size() >= 2) {
                    Value* NumV = getValOrDefault(N.args[0], ResTy);
                    if (NumV && NumV->IsConstant && std::abs(NumV->ConstFP - 1.0) < 1e-7) {
                        auto I = std::make_unique<Instruction>("call", N.name, ResTy);
                        I->IntrinsicName = "llvm.bifrost.recip.fast.f32";
                        I->FastMathNSZ = true;
                        I->FastMathMaliNNan = true;
                        if (N.relaxed_precision) I->setMetadataTag("mali.relaxed_precision", "half");
                        I->addOperand(getValOrDefault(N.args[1], ResTy));
                        NodeToVal[N.id] = BB->appendInst(std::move(I));
                        break;
                    }
                }
                const char* OpStr = (N.op == cmpbe_op::FADD) ? "fadd"
                                    : (N.op == cmpbe_op::FSUB) ? "fsub"
                                    : (N.op == cmpbe_op::FMUL) ? "fmul" : "fdiv";
                auto I = std::make_unique<Instruction>(OpStr, N.name, ResTy);
                if (!ctx->reference_r55p0) {
                    I->FastMathNSZ = true;
                    I->FastMathContract = !N.no_contraction;
                    I->FastMathMaliNNan = true;
                } else {
                    I->FastMathContract = true;
                    I->FastMathNNan = true;
                }
                if (N.relaxed_precision) I->setMetadataTag("mali.relaxed_precision", "half");
                if (N.args.size() >= 2) {
                    I->addOperand(getValOrDefault(N.args[0], ResTy));
                    I->addOperand(getValOrDefault(N.args[1], ResTy));
                }
                NodeToVal[N.id] = BB->appendInst(std::move(I));
                break;
            }
            case cmpbe_op::IADD:
            case cmpbe_op::ISUB:
            case cmpbe_op::IMUL:
            case cmpbe_op::UDIV:
            case cmpbe_op::SDIV:
            case cmpbe_op::UMOD:
            case cmpbe_op::SREM:
            case cmpbe_op::AND:
            case cmpbe_op::OR:
            case cmpbe_op::XOR:
            case cmpbe_op::SHL:
            case cmpbe_op::LSHR:
            case cmpbe_op::ASHR: {
                const char* OpStr = "add";
                if (N.op == cmpbe_op::ISUB) OpStr = "sub";
                else if (N.op == cmpbe_op::IMUL) OpStr = "mul";
                else if (N.op == cmpbe_op::UDIV) OpStr = "udiv";
                else if (N.op == cmpbe_op::SDIV) OpStr = "sdiv";
                else if (N.op == cmpbe_op::UMOD) OpStr = "urem";
                else if (N.op == cmpbe_op::SREM) OpStr = "srem";
                else if (N.op == cmpbe_op::AND)  OpStr = "and";
                else if (N.op == cmpbe_op::OR)   OpStr = "or";
                else if (N.op == cmpbe_op::XOR)  OpStr = "xor";
                else if (N.op == cmpbe_op::SHL)  OpStr = "shl";
                else if (N.op == cmpbe_op::LSHR) OpStr = "lshr";
                else if (N.op == cmpbe_op::ASHR) OpStr = "ashr";
                auto I = std::make_unique<Instruction>(OpStr, N.name, ResTy);
                if (N.args.size() >= 2) {
                    I->addOperand(getValOrDefault(N.args[0], ResTy));
                    I->addOperand(getValOrDefault(N.args[1], ResTy));
                }
                NodeToVal[N.id] = BB->appendInst(std::move(I));
                break;
            }
            case cmpbe_op::FNEG:
            case cmpbe_op::FABS:
            case cmpbe_op::FFLOOR:
            case cmpbe_op::FCEIL:
            case cmpbe_op::FFRACT:
            case cmpbe_op::FSQRT:
            case cmpbe_op::FRSQ:
            case cmpbe_op::FEXP2:
            case cmpbe_op::FLOG2:
            case cmpbe_op::FSIN:
            case cmpbe_op::FCOS: {
                if (N.op == cmpbe_op::FNEG && !ctx->reference_r55p0 && !N.args.empty()) {
                    auto I = std::make_unique<Instruction>("fneg", N.name, ResTy);
                    I->FastMathNSZ = true;
                    I->FastMathContract = !N.no_contraction;
                    I->FastMathMaliNNan = true;
                    I->addOperand(getValOrDefault(N.args[0], ResTy));
                    NodeToVal[N.id] = BB->appendInst(std::move(I));
                    break;
                }
                const char* Intr = "llvm.mali.fabs.f32";
                if (N.op == cmpbe_op::FNEG)   Intr = "llvm.mali.fneg.f32";
                else if (N.op == cmpbe_op::FFLOOR) Intr = "llvm.floor.f32";
                else if (N.op == cmpbe_op::FCEIL)  Intr = "llvm.ceil.f32";
                else if (N.op == cmpbe_op::FFRACT) Intr = "llvm.mali.ffract.f32";
                else if (N.op == cmpbe_op::FSQRT)  Intr = "llvm.sqrt.f32";
                else if (N.op == cmpbe_op::FRSQ)   Intr = "llvm.mali.frsq.f32";
                else if (N.op == cmpbe_op::FEXP2)  Intr = "llvm.exp2.f32";
                else if (N.op == cmpbe_op::FLOG2)  Intr = (!ctx->reference_r55p0 && ResTy && ResTy->isFloatTy())
                                                               ? "llvm.bifrost.log2.fast.f32" : "llvm.log2.f32";
                else if (N.op == cmpbe_op::FSIN)   Intr = "llvm.sin.f32";
                else if (N.op == cmpbe_op::FCOS)   Intr = "llvm.cos.f32";
                auto I = std::make_unique<Instruction>("call", N.name, ResTy);
                I->IntrinsicName = Intr;
                if (N.op == cmpbe_op::FLOG2 && !ctx->reference_r55p0 && ResTy && ResTy->isFloatTy()) {
                    I->FastMathNSZ = true;
                    I->FastMathContract = !N.no_contraction;
                    I->FastMathMaliNNan = true;
                }
                if (!N.args.empty()) I->addOperand(getValOrDefault(N.args[0], ResTy));
                NodeToVal[N.id] = BB->appendInst(std::move(I));
                break;
            }
            case cmpbe_op::INEG:
            case cmpbe_op::NOT: {
                auto I = std::make_unique<Instruction>((N.op == cmpbe_op::INEG) ? "sub" : "xor", N.name, ResTy);
                if (N.op == cmpbe_op::INEG) {
                    I->addOperand(F->getOrCreateConstInt(0, ResTy));
                    if (!N.args.empty()) I->addOperand(getValOrDefault(N.args[0], ResTy));
                } else {
                    if (!N.args.empty()) I->addOperand(getValOrDefault(N.args[0], ResTy));
                    I->addOperand(F->getOrCreateConstInt(-1, ResTy));
                }
                NodeToVal[N.id] = BB->appendInst(std::move(I));
                break;
            }
            case cmpbe_op::BFINS:
            case cmpbe_op::UBFE:
            case cmpbe_op::SBFE:
            case cmpbe_op::BITREV:
            case cmpbe_op::BITCOUNT:
            case cmpbe_op::FIND_UMSB:
            case cmpbe_op::DPDX:
            case cmpbe_op::DPDY:
            case cmpbe_op::ATOMIC_RMW:
            case cmpbe_op::CONTROL_BARRIER:
            case cmpbe_op::SUBGROUP_ADD:
            case cmpbe_op::IABS:
            case cmpbe_op::FREXP:
            case cmpbe_op::LDEXP_OP:
            case cmpbe_op::ATAN_OP:
            case cmpbe_op::PACK_HALF2X16:
            case cmpbe_op::UNPACK_HALF2X16:
            case cmpbe_op::SUBGROUP_BALLOT:
            case cmpbe_op::SUBGROUP_SHUFFLE:
            case cmpbe_op::IDPADD:
            case cmpbe_op::MKVEC:
            case cmpbe_op::ZS_EMIT: {
                std::string Intr = "llvm.mali.ubfe.i32";
                if (N.op == cmpbe_op::BFINS)               Intr = "llvm.mali.bfins.i32";
                else if (N.op == cmpbe_op::SBFE)           Intr = "llvm.mali.sbfe.i32";
                else if (N.op == cmpbe_op::BITREV)         Intr = "llvm.bitreverse.i32";
                else if (N.op == cmpbe_op::BITCOUNT)       Intr = "llvm.ctpop.i32";
                else if (N.op == cmpbe_op::FIND_UMSB)      Intr = "llvm.mali.findumsb.i32";
                else if (N.op == cmpbe_op::DPDX)           Intr = "llvm.mali.dpdx.f32";
                else if (N.op == cmpbe_op::DPDY)           Intr = "llvm.mali.dpdy.f32";
                else if (N.op == cmpbe_op::ATOMIC_RMW)     Intr = "llvm.mali.atomic." + (N.sub_pred.empty() ? std::string("aadd") : N.sub_pred);
                else if (N.op == cmpbe_op::CONTROL_BARRIER) Intr = "llvm.mali.barrier";
                else if (N.op == cmpbe_op::SUBGROUP_ADD)   Intr = "llvm.mali.subgroup.add.i32";
                else if (N.op == cmpbe_op::IABS)           Intr = "llvm.mali.iabs.i32";
                else if (N.op == cmpbe_op::FREXP)          Intr = "llvm.mali.frexp.f32";
                else if (N.op == cmpbe_op::LDEXP_OP)       Intr = "llvm.mali.ldexp.f32";
                else if (N.op == cmpbe_op::ATAN_OP)        Intr = "llvm.mali.atan.f32";
                else if (N.op == cmpbe_op::PACK_HALF2X16)  Intr = "llvm.mali.pack.half2x16";
                else if (N.op == cmpbe_op::UNPACK_HALF2X16) Intr = "llvm.mali.unpack.half2x16";
                else if (N.op == cmpbe_op::SUBGROUP_BALLOT) Intr = "llvm.mali.ballot.i32";
                else if (N.op == cmpbe_op::SUBGROUP_SHUFFLE) Intr = "llvm.mali.shuffle.i32";
                else if (N.op == cmpbe_op::IDPADD) Intr = "llvm.mali.idpadd.i32";
                else if (N.op == cmpbe_op::MKVEC)  Intr = "llvm.mali.mkvec.i32";
                else if (N.op == cmpbe_op::ZS_EMIT) Intr = "llvm.mali.zs_emit.f32";
                Type* CallTy = (N.op == cmpbe_op::MKVEC || N.op == cmpbe_op::IDPADD) ? I32 : ResTy;
                auto I = std::make_unique<Instruction>("call", N.name, CallTy);
                I->IntrinsicName = Intr;
                if (!N.sub_pred.empty()) I->setMetadataTag("valhall.sub_pred", N.sub_pred);
                for (uint32_t A : N.args) I->addOperand(getValOrDefault(A, CallTy));
                NodeToVal[N.id] = BB->appendInst(std::move(I));
                break;
            }
            case cmpbe_op::FMIN:
            case cmpbe_op::FMAX:
            case cmpbe_op::UMIN:
            case cmpbe_op::SMin:
            case cmpbe_op::UMAX:
            case cmpbe_op::SMax:
            case cmpbe_op::DOT: {
                const char* Intr = "llvm.minnum.f32";
                if (N.op == cmpbe_op::FMAX)      Intr = "llvm.maxnum.f32";
                else if (N.op == cmpbe_op::UMIN) Intr = "llvm.umin.i32";
                else if (N.op == cmpbe_op::SMin) Intr = "llvm.smin.i32";
                else if (N.op == cmpbe_op::UMAX) Intr = "llvm.umax.i32";
                else if (N.op == cmpbe_op::SMax) Intr = "llvm.smax.i32";
                else if (N.op == cmpbe_op::DOT)  Intr = "llvm.mali.fdot.f32";
                auto I = std::make_unique<Instruction>("call", N.name, ResTy);
                I->IntrinsicName = Intr;
                for (uint32_t A : N.args) I->addOperand(getValOrDefault(A, ResTy));
                NodeToVal[N.id] = BB->appendInst(std::move(I));
                break;
            }
            case cmpbe_op::FCLAMP:
            case cmpbe_op::UCLAMP:
            case cmpbe_op::SCLAMP:
            case cmpbe_op::FMIX:
            case cmpbe_op::FMA: {
                if (N.op == cmpbe_op::FCLAMP && !ctx->reference_r55p0 && N.args.size() >= 3) {
                    // Match DDK r54p3 lir2llvm: lower clamp(x, lo, hi) -> minnum(maxnum(x, lo), hi).
                    std::string Suffix = ResTy->isVectorTy() ? ".v4f32" : ".f32";
                    auto MaxI = std::make_unique<Instruction>("call", N.name + ".max", ResTy);
                    MaxI->IntrinsicName = "llvm.maxnum" + Suffix;
                    if (ctx->reference_r55p0) {
                        MaxI->FastMathContract = true;
                        MaxI->FastMathNNan = true;
                    }
                    MaxI->addOperand(getValOrDefault(N.args[0], ResTy));
                    MaxI->addOperand(getValOrDefault(N.args[1], ResTy));
                    Instruction* MaxPtr = BB->appendInst(std::move(MaxI));

                    auto MinI = std::make_unique<Instruction>("call", N.name, ResTy);
                    MinI->IntrinsicName = "llvm.minnum" + Suffix;
                    if (ctx->reference_r55p0) {
                        MinI->FastMathContract = true;
                        MinI->FastMathNNan = true;
                    }
                    MinI->addOperand(MaxPtr);
                    MinI->addOperand(getValOrDefault(N.args[2], ResTy));
                    NodeToVal[N.id] = BB->appendInst(std::move(MinI));
                    break;
                }
                std::string Intr = "llvm.mali.fclamp.v4f32";
                if (N.op == cmpbe_op::FCLAMP) Intr = ResTy->isVectorTy() ? "llvm.mali.fclamp.v4f32" : "llvm.mali.fclamp.f32";
                else if (N.op == cmpbe_op::UCLAMP) Intr = "llvm.mali.uclamp.i32";
                else if (N.op == cmpbe_op::SCLAMP) Intr = "llvm.mali.sclamp.i32";
                else if (N.op == cmpbe_op::FMIX)   Intr = "llvm.mali.fmix.f32";
                else if (N.op == cmpbe_op::FMA)    Intr = "llvm.fma.f32";
                auto I = std::make_unique<Instruction>("call", N.name, ResTy);
                I->IntrinsicName = Intr;
                if (!ctx->reference_r55p0) {
                    I->FastMathNSZ = true;
                    I->FastMathContract = !N.no_contraction;
                    I->FastMathMaliNNan = true;
                } else {
                    I->FastMathContract = true;
                    I->FastMathNNan = true;
                }
                for (uint32_t A : N.args) I->addOperand(getValOrDefault(A, ResTy));
                NodeToVal[N.id] = BB->appendInst(std::move(I));
                break;
            }
            case cmpbe_op::CAST_F2S:
            case cmpbe_op::CAST_F2U:
            case cmpbe_op::CAST_S2F:
            case cmpbe_op::CAST_U2F:
            case cmpbe_op::CAST_F2F:
            case cmpbe_op::CAST_I2I:
            case cmpbe_op::BITCAST: {
                const char* OpStr = "bitcast";
                if (N.sub_pred == "unpack_half2x16") OpStr = "bitcast";
                else if (N.op == cmpbe_op::CAST_F2S) OpStr = "fptosi";
                else if (N.op == cmpbe_op::CAST_F2U) OpStr = "fptoui";
                else if (N.op == cmpbe_op::CAST_S2F) OpStr = "sitofp";
                else if (N.op == cmpbe_op::CAST_U2F) OpStr = "uitofp";
                else if (N.op == cmpbe_op::CAST_F2F) OpStr = (N.bit_width == 16) ? "fptrunc" : "fpext";
                else if (N.op == cmpbe_op::CAST_I2I) OpStr = (N.bit_width < 32) ? "trunc" : (N.is_signed ? "sext" : "zext");
                auto I = std::make_unique<Instruction>(OpStr, N.name, ResTy);
                if (!N.sub_pred.empty() && N.sub_pred.find("_TO_") != std::string::npos) {
                    I->setMetadataTag("valhall.cvt", N.sub_pred);
                }
                if (!N.args.empty()) I->addOperand(getValOrDefault(N.args[0]));
                NodeToVal[N.id] = BB->appendInst(std::move(I));
                break;
            }
            case cmpbe_op::FCMP:
            case cmpbe_op::ICMP: {
                auto I = std::make_unique<Instruction>((N.op == cmpbe_op::FCMP) ? "fcmp" : "icmp", N.name, ResTy);
                I->CmpPredicate = N.sub_pred.empty() ? "olt" : N.sub_pred;
                if (N.op == cmpbe_op::FCMP) {
                    I->FastMathContract = true;
                    if (!F->ReferenceR55p0) {
                        I->FastMathNSZ = true;
                        I->FastMathMaliNNan = true;
                    } else {
                        I->FastMathNNan = true;
                    }
                }
                if (N.args.size() >= 2) {
                    I->addOperand(getValOrDefault(N.args[0]));
                    I->addOperand(getValOrDefault(N.args[1]));
                }
                NodeToVal[N.id] = BB->appendInst(std::move(I));
                break;
            }
            case cmpbe_op::LOGICAL_OP: {
                Value* Arg0 = !N.args.empty() ? getValOrDefault(N.args[0]) : nullptr;
                Type* BoolTy = I1;
                std::string Intr = "llvm.mali." + N.sub_pred;
                if (!ctx->reference_r55p0 && Arg0 && Arg0->getType()) {
                    if (Arg0->getType()->isVectorTy()) {
                        unsigned NElems = Arg0->getType()->getNumElements();
                        BoolTy = Type::getVectorTy(I1, NElems);
                        if (N.sub_pred == "isnan") {
                            Intr = "llvm.bifrost.isnan.v" + std::to_string(NElems) + "i1.v" + std::to_string(NElems) + "f32";
                        }
                    } else if (N.sub_pred == "isnan") {
                        Intr = "llvm.bifrost.isnan.i1.f32";
                    }
                }
                auto I = std::make_unique<Instruction>("call", N.name, BoolTy);
                I->IntrinsicName = Intr;
                if (Arg0) I->addOperand(Arg0);
                NodeToVal[N.id] = BB->appendInst(std::move(I));
                break;
            }
            case cmpbe_op::SELECT: {
                auto I = std::make_unique<Instruction>("select", N.name, ResTy);
                if (!ctx->reference_r55p0 && ResTy->getScalarType()->isFloatingPointTy()) {
                    I->FastMathNSZ = true;
                    I->FastMathContract = !N.no_contraction;
                    I->FastMathMaliNNan = true;
                }
                if (N.args.size() >= 3) {
                    Value* CondV = getValOrDefault(N.args[0]);
                    if (!CondV->getType() || !CondV->getType()->isVectorTy()) {
                        CondV = getValOrDefault(N.args[0], I1);
                    }
                    I->addOperand(CondV);
                    I->addOperand(getValOrDefault(N.args[1], ResTy));
                    I->addOperand(getValOrDefault(N.args[2], ResTy));
                }
                NodeToVal[N.id] = BB->appendInst(std::move(I));
                break;
            }
            case cmpbe_op::PHI: {
                auto I = std::make_unique<Instruction>("phi", N.name, ResTy);
                Instruction* PhiPtr = BB->appendInst(std::move(I));
                NodeToVal[N.id] = PhiPtr;
                DeferredPhis.push_back({PhiPtr, N.id, ResTy, N.args, N.phi_incomings, BB});
                break;
            }
            case cmpbe_op::SWIZZLE: {
                if (N.num_components == 1 && !N.args.empty()) {
                    // Single-lane extractelement
                    auto I = std::make_unique<Instruction>("extractelement", N.name, ResTy);
                    I->addOperand(getValOrDefault(N.args[0]));
                    int lane = N.swizzle.empty() ? 0 : N.swizzle[0];
                    if (N.args.size() >= 2) {
                        I->addOperand(getValOrDefault(N.args[1], I32));
                    } else {
                        I->addOperand(F->getOrCreateConstInt(lane, I32));
                    }
                    NodeToVal[N.id] = BB->appendInst(std::move(I));
                } else {
                    auto I = std::make_unique<Instruction>("shufflevector", N.name, ResTy);
                    if (!N.args.empty()) {
                        Value* V0 = getValOrDefault(N.args[0]);
                        Value* V1 = (N.args.size() >= 2) ? getValOrDefault(N.args[1]) : V0;
                        I->addOperand(V0);
                        I->addOperand(V1);
                    }
                    I->ShuffleMask = N.swizzle;
                    NodeToVal[N.id] = BB->appendInst(std::move(I));
                }
                break;
            }
            case cmpbe_op::INSERT_ELEMENT: {
                auto I = std::make_unique<Instruction>("insertelement", N.name, ResTy);
                if (N.args.size() >= 2) {
                    I->addOperand(getValOrDefault(N.args[0], ResTy));
                    I->addOperand(getValOrDefault(N.args[1], ResTy->getElementType()));
                    if (N.args.size() >= 3) {
                        I->addOperand(getValOrDefault(N.args[2], I32));
                    } else {
                        int lane = N.swizzle.empty() ? 0 : N.swizzle[0];
                        I->addOperand(F->getOrCreateConstInt(lane, I32));
                    }
                }
                NodeToVal[N.id] = BB->appendInst(std::move(I));
                break;
            }
            case cmpbe_op::DISCARD: {
                auto I = std::make_unique<Instruction>("call", "", VoidT);
                I->IntrinsicName = mali::intrinsics::discard(F->ReferenceR55p0);
                if (!N.args.empty()) I->addOperand(getValOrDefault(N.args[0], I1));
                else I->addOperand(F->getOrCreateConstInt(1, I1));
                BB->appendInst(std::move(I));
                break;
            }
            case cmpbe_op::ST_ATTR: {
                if (N.byte_offset > 0 && ctx->stage == ShaderStage::Vertex) {
                    uint32_t OutSlot = N.byte_offset / 16u;
                    auto OutIt = OutAttrInBB.find(OutSlot);
                    if (OutIt != OutAttrInBB.end()) {
                        if (!N.args.empty()) {
                            OutIt->second->addOperand(getValOrDefault(N.args[0]));
                        }
                        break;
                    }
                }
                auto I = std::make_unique<Instruction>("call", "", VoidT);
                I->IntrinsicName = (N.byte_offset == 0) ? "llvm.bifrost.2827.v4f32" : "llvm.bifrost.2826.v4f32";
                if (!N.sub_pred.empty()) I->setMetadataTag("valhall.st_mode", N.sub_pred);
                I->ByteOffset = N.byte_offset;
                if (!N.args.empty()) {
                    I->addOperand(getValOrDefault(N.args[0]));
                    if (N.byte_offset == 0 && ctx->stage == ShaderStage::Vertex) {
                        const cmpbe_node* PosVec = ctx->lir.findNode(N.args[0]);
                        std::string ZwMode = "dynamic";
                        if (PosVec && PosVec->args.size() >= 4) {
                            const cmpbe_node* ZN = ctx->lir.findNode(PosVec->args[2]);
                            const cmpbe_node* WN = ctx->lir.findNode(PosVec->args[3]);
                            bool ZZero = (ZN && ZN->op == cmpbe_op::CONST_FLOAT && !ZN->const_floats.empty() &&
                                          std::abs(ZN->const_floats[0]) < 1e-9);
                            bool ZOne = (ZN && ZN->op == cmpbe_op::CONST_FLOAT && !ZN->const_floats.empty() &&
                                         std::abs(ZN->const_floats[0] - 1.0) < 1e-9);
                            bool WOne = (WN && WN->op == cmpbe_op::CONST_FLOAT && !WN->const_floats.empty() &&
                                         std::abs(WN->const_floats[0] - 1.0) < 1e-9);
                            if (ZZero && WOne) ZwMode = "z0_w1";
                            else if (ZOne && WOne) ZwMode = "w1_z1";
                            else if (WOne) ZwMode = "w1";
                        }
                        I->setMetadataTag("mali.pos.zw", ZwMode);
                    }
                }
                Instruction* EmittedSt = BB->appendInst(std::move(I));
                if (N.byte_offset > 0 && ctx->stage == ShaderStage::Vertex) {
                    OutAttrInBB[N.byte_offset / 16u] = EmittedSt;
                }
                break;
            }
            case cmpbe_op::ST_TILE: {
                uint32_t RtIdx = N.byte_offset / 16u;
                uint32_t LaneIdx = (N.byte_offset % 16u) / 4u;
                auto RtIt = RtBlendInBB.find(RtIdx);
                if (RtIt != RtBlendInBB.end()) {
                    Instruction* ExistingBlend = RtIt->second;
                    if (!N.args.empty()) {
                        Value* LaneVal = getValOrDefault(N.args[0], F32);
                        if (!ctx->reference_r55p0 && LaneIdx < 4) {
                            RtBlendLanesInBB[RtIdx][LaneIdx] = LaneVal;
                            auto& Lanes = RtBlendLanesInBB[RtIdx];
                            if (Lanes[0] && Lanes[1] && Lanes[2] && Lanes[3]) {
                                Type* V1F32 = Type::getFixedVectorTy(F32, 1);
                                Value* Parts[4] = {nullptr, nullptr, nullptr, nullptr};
                                for (int k = 0; k < 4; ++k) {
                                    auto Ins1 = std::make_unique<Instruction>("insertelement", "blend.ins." + std::to_string(k), V1F32);
                                    Ins1->addOperand(F->getOrCreateUndef(V1F32));
                                    Ins1->addOperand(Lanes[k]);
                                    Ins1->addOperand(F->getOrCreateConstInt(0, I32));
                                    Value* V1P = BB->insertBefore(ExistingBlend, std::move(Ins1));

                                    auto Shuf4 = std::make_unique<Instruction>("shufflevector", "blend.widen." + std::to_string(k), V4F32);
                                    Shuf4->addOperand(V1P);
                                    Shuf4->addOperand(F->getOrCreateUndef(V1F32));
                                    Shuf4->ShuffleMask = {
                                        (k == 0) ? 0 : -1,
                                        (k == 1) ? 0 : -1,
                                        (k == 2) ? 0 : -1,
                                        (k == 3) ? 0 : -1
                                    };
                                    Parts[k] = BB->insertBefore(ExistingBlend, std::move(Shuf4));
                                }
                                auto M01 = std::make_unique<Instruction>("shufflevector", "blend.m01", V4F32);
                                M01->addOperand(Parts[0]);
                                M01->addOperand(Parts[1]);
                                M01->ShuffleMask = {0, 5, -1, -1};
                                Value* P01 = BB->insertBefore(ExistingBlend, std::move(M01));

                                auto M012 = std::make_unique<Instruction>("shufflevector", "blend.m012", V4F32);
                                M012->addOperand(P01);
                                M012->addOperand(Parts[2]);
                                M012->ShuffleMask = {0, 1, 6, -1};
                                Value* P012 = BB->insertBefore(ExistingBlend, std::move(M012));

                                auto M0123 = std::make_unique<Instruction>("shufflevector", "blend.vec", V4F32);
                                M0123->addOperand(P012);
                                M0123->addOperand(Parts[3]);
                                M0123->ShuffleMask = {0, 1, 2, 7};
                                Value* Packed = BB->insertBefore(ExistingBlend, std::move(M0123));
                                ExistingBlend->setOperand(0, Packed);
                                if (ExistingBlend->getNumOperands() >= 2) {
                                    if (auto* BDescInst = dynamic_cast<Instruction*>(ExistingBlend->getOperand(1))) {
                                        auto NewBD = std::make_unique<Instruction>("call", "blend_desc", I64);
                                        NewBD->IntrinsicName = mali::intrinsics::getInternalBlendDescriptor(ctx->reference_r55p0);
                                        NewBD->addOperand(F->getOrCreateConstInt(0, I32));
                                        Value* NewBDVal = BB->insertBefore(ExistingBlend, std::move(NewBD));
                                        ExistingBlend->setOperand(1, NewBDVal);
                                        BB->eraseInstruction(BDescInst);
                                    }
                                }
                            }
                        } else {
                            ExistingBlend->addOperand(LaneVal);
                        }
                    }
                    ExistingBlend->removeMetadata("mali.scalar.blend");
                    break;
                }
                if (!FragCoverageInit) {
                    auto Cov = std::make_unique<Instruction>("call", "cov_init", I16);
                    Cov->IntrinsicName = mali::intrinsics::getCumulativeCoverage(ctx->reference_r55p0);
                    FragCoverageInit = BB->appendInst(std::move(Cov));
                }
                bool EmitAtest = HasDiscardInShader || ctx->has_frag_depth_out || ctx->has_sample_mask_out || (ctx->reference_r55p0 && ctx->spirv_version < 0x00010600u);
                Value* CoverageAfterAtest = FragCoverageInit;
                if (EmitAtest) {
                    auto Atest = std::make_unique<Instruction>("call", "atest_cov", I16);
                    Atest->IntrinsicName = mali::intrinsics::atest(F->ReferenceR55p0);
                    Atest->addOperand(F->getOrCreateConstFloat(0.0, F16));
                    Atest->addOperand(FragCoverageInit);
                    CoverageAfterAtest = BB->appendInst(std::move(Atest));
                }

                auto BDesc = std::make_unique<Instruction>("call", "blend_desc", I64);
                BDesc->IntrinsicName = mali::intrinsics::getInternalBlendDescriptor(ctx->reference_r55p0);
                BDesc->addOperand(F->getOrCreateConstInt(0, I32));
                Value* BDescVal = BB->appendInst(std::move(BDesc));

                const cmpbe_node* BlendSrcNode = !N.args.empty() ? ctx->lir.findNode(N.args[0]) : nullptr;
                bool IsConstZeroBlend = isNodeConstZero(BlendSrcNode) ||
                                        (BlendSrcNode && BlendSrcNode->op == cmpbe_op::CONST_VEC && !BlendSrcNode->const_floats.empty());
                bool IsScalarBlend = (BlendSrcNode && BlendSrcNode->num_components == 1);

                auto I = std::make_unique<Instruction>("call", "", VoidT);
                I->IntrinsicName = (IsConstZeroBlend && ctx->reference_r55p0 && ctx->spirv_version >= 0x00010600u)
                                       ? mali::intrinsics::blend("v4f16", ctx->reference_r55p0)
                                       : mali::intrinsics::blend("v4f32", ctx->reference_r55p0);
                if (IsConstZeroBlend && ctx->spirv_version >= 0x00010600u) {
                    I->setMetadataTag("mali.zero.blend", ctx->reference_r55p0 ? "f16" : "f32");
                }
                if (IsScalarBlend) {
                    I->setMetadataTag("mali.scalar.blend", "f32");
                }
                if (!IsConstZeroBlend && BlendSrcNode && BlendSrcNode->op == cmpbe_op::VECTOR_COMBINE &&
                    ctx->spirv_version >= 0x00010600u) {
                    std::vector<double> SeenConsts;
                    int NumNewC = 0, NumDupC = 0;
                    for (uint32_t LaneArg : BlendSrcNode->args) {
                        const cmpbe_node* LN = ctx->lir.findNode(LaneArg);
                        if (LN && LN->op == cmpbe_op::CONST_FLOAT && !LN->const_floats.empty()) {
                            double cv = LN->const_floats[0];
                            bool dup = false;
                            for (double prev : SeenConsts) {
                                if (std::abs(prev - cv) < 1e-9) { dup = true; break; }
                            }
                            if (dup) ++NumDupC;
                            else { ++NumNewC; SeenConsts.push_back(cv); }
                        }
                    }
                    if (NumNewC + NumDupC > 0) {
                        I->setMetadataTag("mali.const.lanes", std::to_string(NumNewC) + ":" + std::to_string(NumDupC));
                    }
                }
                I->ByteOffset = N.byte_offset;
                if (!N.args.empty()) {
                    Value* FirstV = getValOrDefault(N.args[0]);
                    I->addOperand(FirstV);
                    if (!ctx->reference_r55p0 && IsScalarBlend && LaneIdx < 4) {
                        RtBlendLanesInBB[RtIdx] = {nullptr, nullptr, nullptr, nullptr};
                        RtBlendLanesInBB[RtIdx][LaneIdx] = FirstV;
                    }
                }
                I->addOperand(BDescVal);
                I->addOperand(CoverageAfterAtest);
                RtBlendInBB[RtIdx] = BB->appendInst(std::move(I));
                break;
            }
            case cmpbe_op::BR: {
                auto I = std::make_unique<Instruction>("br", "", VoidT);
                if (LabelToBB.count(N.target_bb)) {
                    BasicBlock* Dest = LabelToBB[N.target_bb];
                    I->addOperand(Dest);
                    BB->Successors.push_back(Dest);
                    Dest->Predecessors.push_back(BB);
                }
                BB->appendInst(std::move(I));
                break;
            }
            case cmpbe_op::CONDBR:
            case cmpbe_op::SWITCH: {
                auto I = std::make_unique<Instruction>("condbr", "", VoidT);
                if (!N.args.empty()) I->addOperand(getValOrDefault(N.args[0], I1));
                if (LabelToBB.count(N.target_bb)) {
                    BasicBlock* TDest = LabelToBB[N.target_bb];
                    I->addOperand(TDest);
                    BB->Successors.push_back(TDest);
                    TDest->Predecessors.push_back(BB);
                }
                if (LabelToBB.count(N.false_bb)) {
                    BasicBlock* FDest = LabelToBB[N.false_bb];
                    I->addOperand(FDest);
                    BB->Successors.push_back(FDest);
                    FDest->Predecessors.push_back(BB);
                }
                if (N.merge_bb != 0) {
                    I->setMetadataTag("reconverge.bb", std::to_string(N.merge_bb));
                }
                BB->appendInst(std::move(I));
                break;
            }
            case cmpbe_op::RET: {
                auto I = std::make_unique<Instruction>("ret", "", VoidT);
                BB->appendInst(std::move(I));
                break;
            }
            default:
                break;
            }
        }
    }

    // Populate deferred PHI operands now that all blocks' NodeToVal entries exist
    if (!ctx->reference_r55p0) {
        mali::subpass_lir2llvm::sinkSingleUseExtracts(F);
    }

    for (const auto& DP : DeferredPhis) {
        for (uint32_t A : DP.Args) {
            DP.PhiInst->addOperand(getValOrDefault(A, DP.ResTy));
        }
        for (const auto& inc : DP.Incomings) {
            BasicBlock* PredBB = LabelToBB.count(inc.first) ? LabelToBB[inc.first] : DP.ParentBB;
            DP.PhiInst->PhiIncoming.push_back({PredBB, getValOrDefault(inc.second, DP.ResTy)});
        }
    }
}

std::string printModuleGlobalsAndFunctionIR(const mali::Module& M) {
    std::ostringstream oss;
    for (const auto& G : M.Globals) {
        oss << "@" << G->getName().str() << " = internal unnamed_addr addrspace("
            << G->AddressSpace << ") constant [" << G->SizeInBytes << " x i8] <rodata>, align "
            << G->Alignment << "\n";
    }
    for (const auto& Fn : M.Functions) {
        oss << Fn->printIR();
    }
    return oss.str();
}

int lir2llvm(cmpbep_pass_manager_context* pm_ctx) {
    cmpbe_shader_context* ctx = pm_ctx->shader_ctx;
    ctx->llvm_ctx = std::make_unique<mali::LLVMContext>();
    ctx->llvm_module = std::make_unique<mali::Module>(ctx->shader_name, *ctx->llvm_ctx);

    populateLLVMModuleFromLIR(ctx, *ctx->llvm_module);

    if (!ctx->llvm_module->Functions.empty()) {
        auto* F = ctx->llvm_module->Functions.front().get();
        ctx->llvm_module->DebugOpts = &ctx->debug_opts;
        F->DebugOpts = &ctx->debug_opts;
        F->getMachineFunction().DebugOpts = &ctx->debug_opts;
        if (ctx->debug_opts.DebugAttribution) {
            for (auto& BB : F->Blocks) {
                for (auto& I : BB->InstList) {
                    I->Attr.recordCreation(ctx->debug_opts.NextIrAttrId++, 'I', "lir2llvm");
                }
            }
        }
        if (ctx->debug_opts.EmitTraces) {
            std::cout << mali::formatTraceLine(++ctx->debug_opts.TraceStepCounter, "LIR2LLVM", "lir2llvm", "mod") << "\n";
        }
        if (ctx->emit_bisect) {
            size_t insts = 0;
            for (const auto& BB : F->Blocks) insts += BB->InstList.size();
            std::cout << "[BISECT:LIR2LLVM] step=00 pass=lir2llvm bbs=" << F->Blocks.size()
                      << " insts=" << insts << "\n";
        }
        if (ctx->debug_opts.shouldEmitPass("llvm-ir", "lir2llvm")) {
            std::cout << "=== [LIR2LLVM PASS: lir2llvm] LLVM IR ===\n"
                      << F->printIR(ctx->debug_opts.DebugAttribution);
        }
        if (ctx->debug_opts.shouldStopAfter("lir2llvm")) {
            ctx->debug_opts.Stopped = true;
        }
    }

    // Snapshot 1: Vector LLVM IR right after lir2llvm (before MaliScalarizer)
    if (!ctx->llvm_module->Functions.empty()) {
        ctx->ir_after_lir2llvm = printModuleGlobalsAndFunctionIR(*ctx->llvm_module);
    }

    // Snapshot 2: Scalarized LLVM IR immediately after mali::Mali::MaliScalarizer (0x024ae970)
    {
        mali::LLVMContext PreviewCtx;
        mali::Module PreviewM(ctx->shader_name + "_scalar_preview", PreviewCtx);
        populateLLVMModuleFromLIR(ctx, PreviewM);
        mali::FunctionAnalysisManager FAM;
        mali::Mali::MaliScalarizer Scalarizer;
        for (auto& Fn : PreviewM.Functions) {
            Scalarizer.run(*Fn, FAM);
        }
        if (!PreviewM.Functions.empty()) {
            ctx->ir_after_mali_scalarizer = printModuleGlobalsAndFunctionIR(PreviewM);
        }
    }

    if (ctx->has_ray_query) {
        ctx->llvm_module->getOrInsertNamedMetadata("mali.ray_query.linked_bitcode");
    }
    if (ctx->has_ray_tracing) {
        ctx->llvm_module->getOrInsertNamedMetadata("mali.ray_tracing.linked_bitcode");
    }
    return 0;
}



} // namespace cmpbe
