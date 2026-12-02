#include "subpass_cmpbe_lir/CmpbeLirPassesInternal.h"
#include <algorithm>
#include <functional>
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
#include "subpass_lir2llvm/Lir2LlvmPostLower.h"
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
    std::unordered_map<uint32_t, Value*> ComputeLeaByteOff;
    std::unordered_map<uint32_t, uint32_t> ComputeLeaBinding;
    std::unordered_map<uint32_t, Value*> ComputeLeaDynDescIdx;
    std::unordered_set<uint32_t> ComputeLeaIsWorkgroup;
    std::unordered_map<uint32_t, Value*> ComputeSsboBaseInBB;
    std::unordered_map<Value*, Value*> ComputeIdxToByteOff;
    std::unordered_map<uint64_t, Value*> ComputeGepInBB;
    std::unordered_map<uint32_t, Value*> ComputePendingMulIdx64;
    auto materializeComputeByteOff = [&](uint32_t LeaId, BasicBlock* CurB) -> Value* {
        if (ComputePendingMulIdx64.count(LeaId)) {
            Value* Idx64 = ComputePendingMulIdx64[LeaId];
            ComputePendingMulIdx64.erase(LeaId);
            if (ComputeIdxToByteOff.count(Idx64)) {
                ComputeLeaByteOff[LeaId] = ComputeIdxToByteOff[Idx64];
            } else {
                auto MulI = std::make_unique<Instruction>("mul", "lea_" + std::to_string(LeaId) + ".boff", I64);
                MulI->addOperand(Idx64);
                MulI->addOperand(F->getOrCreateConstInt(4, I64));
                Value* BO = CurB->appendInst(std::move(MulI));
                ComputeIdxToByteOff[Idx64] = BO;
                ComputeLeaByteOff[LeaId] = BO;
            }
        }
        return ComputeLeaByteOff[LeaId];
    };
    Value* ComputeGlobalIdComps[3] = {nullptr, nullptr, nullptr};
    Type* V3I32 = Type::getFixedVectorTy(I32, 3);
    Type* P1I8 = Type::getPointerTy(Type::getInt8Ty(Ctx), /*AddrSpace=*/1);
    const bool IsR54Compute = (!ctx->reference_r55p0 && F->StageKind == "compute");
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

    std::unordered_map<std::string, Value*> InVarInEntry;
    std::unordered_map<BasicBlock*, BasicBlock*> DiscardExitBBMap;
    for (size_t bbi = 0; bbi < ctx->lir.blocks.size(); ++bbi) {
        const auto& LBB = ctx->lir.blocks[bbi];
        BasicBlock* BB = F->Blocks[bbi + LirBlockOffset].get();

        std::unordered_map<uint32_t, Instruction*> RtBlendInBB;
        std::unordered_map<uint32_t, std::array<Value*, 4>> RtBlendLanesInBB;
        std::unordered_map<uint32_t, std::array<Value*, 4>> RtBlendWidePartsInBB;
        std::unordered_map<uint64_t, Instruction*> OutAttrInBB;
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
        ComputeIdxToByteOff.clear();
        std::unordered_map<std::string, Value*> InVarInBB;
        std::unordered_map<Value*, Value*> FdivRecipInBB;
        std::unordered_map<uint64_t, Instruction*> InUni128InBB;
        ComputeSsboBaseInBB.clear();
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
                if (!ctx->reference_r55p0 && N.op == cmpbe_op::VECTOR_COMBINE && N.args.size() == 2) {
                    auto* E0 = dynamic_cast<Instruction*>(getValOrDefault(N.args[0], ResTy->getElementType()));
                    auto* E1 = dynamic_cast<Instruction*>(getValOrDefault(N.args[1], ResTy->getElementType()));
                    if (E0 && E1 && E0->OpcodeName == "extractelement" && E1->OpcodeName == "extractelement" &&
                        E0->getNumOperands() >= 2 && E1->getNumOperands() >= 2 &&
                        E0->getOperand(0) == E1->getOperand(0) &&
                        E0->getOperand(0) && E0->getOperand(0)->getType() &&
                        E0->getOperand(0)->getType()->isVectorTy() &&
                        E0->getOperand(1)->IsConstant && E1->getOperand(1)->IsConstant) {
                        auto Shuf = std::make_unique<Instruction>("shufflevector", N.name, Type::getVectorTy(E0->getOperand(0)->getType()->getElementType(), 2));
                        Shuf->addOperand(E0->getOperand(0));
                        Shuf->addOperand(F->getOrCreateUndef(E0->getOperand(0)->getType()));
                        Shuf->ShuffleMask = {
                            static_cast<int>(E0->getOperand(1)->ConstInt),
                            static_cast<int>(E1->getOperand(1)->ConstInt)
                        };
                        NodeToVal[N.id] = BB->appendInst(std::move(Shuf));
                        break;
                    }
                }
                if (IsR54Compute && N.args.size() == 2 && ResTy && ResTy->isVectorTy() &&
                    ResTy->getNumElements() == 2 &&
                    (ResTy->getElementType()->isFloatTy() || ResTy->getElementType()->isIntegerTy(32))) {
                    Type* ElemTy = ResTy->getElementType();
                    Type* V1Ty = Type::getFixedVectorTy(ElemTy, 1);
                    auto V0 = std::make_unique<Instruction>("insertelement", N.name + ".v0", V1Ty);
                    V0->addOperand(F->getOrCreateUndef(V1Ty));
                    V0->addOperand(getValOrDefault(N.args[0], ElemTy));
                    V0->addOperand(F->getOrCreateConstInt(0, I32));
                    Value* V0V = BB->appendInst(std::move(V0));

                    auto S0 = std::make_unique<Instruction>("shufflevector", N.name + ".s0", ResTy);
                    S0->addOperand(V0V);
                    S0->addOperand(F->getOrCreateUndef(V1Ty));
                    S0->ShuffleMask = {0, -1};
                    Value* S0V = BB->appendInst(std::move(S0));

                    auto V1 = std::make_unique<Instruction>("insertelement", N.name + ".v1", V1Ty);
                    V1->addOperand(F->getOrCreateUndef(V1Ty));
                    V1->addOperand(getValOrDefault(N.args[1], ElemTy));
                    V1->addOperand(F->getOrCreateConstInt(0, I32));
                    Value* V1V = BB->appendInst(std::move(V1));

                    auto S1 = std::make_unique<Instruction>("shufflevector", N.name + ".s1", ResTy);
                    S1->addOperand(V1V);
                    S1->addOperand(F->getOrCreateUndef(V1Ty));
                    S1->ShuffleMask = {-1, 0};
                    Value* S1V = BB->appendInst(std::move(S1));

                    auto Merge = std::make_unique<Instruction>("shufflevector", N.name, ResTy);
                    Merge->addOperand(S0V);
                    Merge->addOperand(S1V);
                    Merge->ShuffleMask = {0, 3};
                    NodeToVal[N.id] = BB->appendInst(std::move(Merge));
                    break;
                }
                if (IsR54Compute && N.args.size() == 4 && ResTy && ResTy->isVectorTy() &&
                    ResTy->getNumElements() == 4 && ResTy->getElementType()->isIntegerTy(32)) {
                    Type* ElemTy = ResTy->getElementType();
                    Type* V1Ty = Type::getFixedVectorTy(ElemTy, 1);
                    Value* Widens[4];
                    for (int k = 0; k < 4; ++k) {
                        auto Vk = std::make_unique<Instruction>("insertelement", N.name + ".v" + std::to_string(k), V1Ty);
                        Vk->addOperand(F->getOrCreateUndef(V1Ty));
                        Vk->addOperand(getValOrDefault(N.args[k], ElemTy));
                        Vk->addOperand(F->getOrCreateConstInt(0, I32));
                        Value* VkV = BB->appendInst(std::move(Vk));
                        auto Sk = std::make_unique<Instruction>("shufflevector", N.name + ".w" + std::to_string(k), ResTy);
                        Sk->addOperand(VkV);
                        Sk->addOperand(F->getOrCreateUndef(V1Ty));
                        Sk->ShuffleMask = {k == 0 ? 0 : -1, k == 1 ? 0 : -1, k == 2 ? 0 : -1, k == 3 ? 0 : -1};
                        Widens[k] = BB->appendInst(std::move(Sk));
                    }
                    auto M01 = std::make_unique<Instruction>("shufflevector", N.name + ".m01", ResTy);
                    M01->addOperand(Widens[0]); M01->addOperand(Widens[1]); M01->ShuffleMask = {0, 5, -1, -1};
                    Value* M01V = BB->appendInst(std::move(M01));
                    auto M012 = std::make_unique<Instruction>("shufflevector", N.name + ".m012", ResTy);
                    M012->addOperand(M01V); M012->addOperand(Widens[2]); M012->ShuffleMask = {0, 1, 6, -1};
                    Value* M012V = BB->appendInst(std::move(M012));
                    auto M0123 = std::make_unique<Instruction>("shufflevector", N.name, ResTy);
                    M0123->addOperand(M012V); M0123->addOperand(Widens[3]); M0123->ShuffleMask = {0, 1, 2, 7};
                    NodeToVal[N.id] = BB->appendInst(std::move(M0123));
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
                if (!ctx->reference_r55p0 && ctx->stage == ShaderStage::Vertex &&
                    N.byte_offset >= 0 && ResTy->getScalarType()->isFloatingPointTy()) {
                    Value* VecVal = nullptr;
                    auto AttrIt = InAttrInBB.find(AttrKey);
                    if (AttrIt != InAttrInBB.end()) {
                        VecVal = AttrIt->second;
                    } else {
                        if (!SymHandleVal.count(N.sym_id)) {
                            auto SH = std::make_unique<Instruction>("call", "sym_inp_" + std::to_string(N.sym_id), I32);
                            SH->IntrinsicName = mali::intrinsics::getAttributeIndex(false);
                            SH->addOperand(F->getOrCreateConstInt(static_cast<int64_t>(SymHandleVal.size()), I32));
                            SymHandleVal[N.sym_id] = BB->appendInst(std::move(SH));
                        }
                        auto VIdx = std::make_unique<Instruction>("call", N.name + ".vidx", I32);
                        VIdx->IntrinsicName = "llvm.bifrost.get.vertex.index.i32";
                        Value* VIdxV = BB->appendInst(std::move(VIdx));

                        auto IIdx = std::make_unique<Instruction>("call", N.name + ".iidx", I32);
                        IIdx->IntrinsicName = "llvm.bifrost.get.instance.index.i32";
                        Value* IIdxV = BB->appendInst(std::move(IIdx));

                        auto VOff = std::make_unique<Instruction>("call", N.name + ".voff", I32);
                        VOff->IntrinsicName = "llvm.bifrost.ld.uniform.i32";
                        VOff->addOperand(F->getOrCreateConstInt(2, I32));
                        VOff->addOperand(F->getOrCreateConstInt(80, I32));
                        VOff->ByteOffset = 80;
                        VOff->setMetadataTag("mali.lea.unpack", "1");
                        Value* VOffV = BB->appendInst(std::move(VOff));

                        auto VAddr = std::make_unique<Instruction>("add", N.name + ".vaddr", I32);
                        VAddr->addOperand(VIdxV);
                        VAddr->addOperand(VOffV);
                        VAddr->setMetadataTag("mali.lea.unpack", "1");
                        Value* VAddrV = BB->appendInst(std::move(VAddr));

                        auto LdV = std::make_unique<Instruction>("call", N.name + ".v4", V4F32);
                        LdV->IntrinsicName = "llvm.bifrost.ld.attr.v4f32";
                        LdV->ByteOffset = N.byte_offset & ~15;
                        LdV->addOperand(SymHandleVal[N.sym_id]);
                        LdV->addOperand(VAddrV);
                        LdV->addOperand(IIdxV);
                        VecVal = BB->appendInst(std::move(LdV));
                        InAttrInBB[AttrKey] = VecVal;
                    }
                    if (!ResTy->isVectorTy()) {
                        int Lane = (N.byte_offset & 15) / 4;
                        auto Ext = std::make_unique<Instruction>("extractelement", N.name, F32);
                        Ext->addOperand(VecVal);
                        Ext->addOperand(F->getOrCreateConstInt(Lane, I32));
                        NodeToVal[N.id] = BB->appendInst(std::move(Ext));
                    } else {
                        NodeToVal[N.id] = VecVal;
                    }
                    break;
                }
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
                if (!ctx->reference_r55p0 && N.sub_pred == "var_special") {
                    Value* FragXY = nullptr;
                    auto FcIt = InVarInBB.find("__fragcoord_xy__");
                    if (FcIt != InVarInBB.end()) {
                        FragXY = FcIt->second;
                    } else {
                        Type* I16T = Type::getInt16Ty(Ctx);
                        Type* V2I16 = Type::getVectorTy(I16T, 2);
                        Type* V2F32 = Type::getVectorTy(F32, 2);
                        Type* P1V2I16 = Type::getPointerTy(V2I16, /*AddrSpace=*/1);

                        auto Cid = std::make_unique<Instruction>("call", "sample_cid", I32);
                        Cid->IntrinsicName = mali::intrinsics::getSampleCentroidId(false);
                        Value* CidV = BB->appendInst(std::move(Cid));

                        auto Shr = std::make_unique<Instruction>("lshr", "sample_shr", I32);
                        Shr->addOperand(CidV);
                        Shr->addOperand(F->getOrCreateConstInt(16, I32));
                        Value* ShrV = BB->appendInst(std::move(Shr));

                        auto Mask = std::make_unique<Instruction>("and", "sample_idx", I32);
                        Mask->addOperand(ShrV);
                        Mask->addOperand(F->getOrCreateConstInt(63, I32));
                        Value* IdxV = BB->appendInst(std::move(Mask));

                        auto PosArr = std::make_unique<Instruction>("call", "sample_pos_arr", P1V2I16);
                        PosArr->IntrinsicName = "llvm.bifrost.get.sample.position.array";
                        Value* ArrV = BB->appendInst(std::move(PosArr));

                        auto Gep = std::make_unique<Instruction>("getelementptr", "sample_pos_gep", P1V2I16);
                        Gep->addOperand(ArrV);
                        Gep->addOperand(IdxV);
                        Value* GepV = BB->appendInst(std::move(Gep));

                        auto LdPos = std::make_unique<Instruction>("load", "sample_pos_i16", V2I16);
                        LdPos->addOperand(GepV);
                        Value* PosI16 = BB->appendInst(std::move(LdPos));

                        auto Sitofp = std::make_unique<Instruction>("sitofp", "sample_pos_f", V2F32);
                        Sitofp->addOperand(PosI16);
                        Value* PosF = BB->appendInst(std::move(Sitofp));

                        auto Scale = std::make_unique<Instruction>("fmul", "sample_pos_off", V2F32);
                        Scale->addOperand(PosF);
                        Scale->addOperand(F->getOrCreateConstFloat(0.00390625, V2F32));
                        Value* OffV = BB->appendInst(std::move(Scale));

                        auto FragXyI16 = std::make_unique<Instruction>("call", "frag_xy_i16", V2I16);
                        FragXyI16->IntrinsicName = "llvm.bifrost.get.fragment.xy";
                        Value* XyI16 = BB->appendInst(std::move(FragXyI16));

                        auto Uitofp = std::make_unique<Instruction>("uitofp", "frag_xy_f", V2F32);
                        Uitofp->addOperand(XyI16);
                        Value* XyF = BB->appendInst(std::move(Uitofp));

                        auto AddXY = std::make_unique<Instruction>("fadd", "fragcoord_xy", V2F32);
                        AddXY->addOperand(XyF);
                        AddXY->addOperand(OffV);
                        FragXY = BB->appendInst(std::move(AddXY));
                        InVarInBB["__fragcoord_xy__"] = FragXY;
                    }
                    if (N.num_components == 1) {
                        int64_t Lane = (static_cast<uint32_t>(std::max(0, N.byte_offset)) % 16u) / 4u;
                        if (Lane <= 1) {
                            auto Ext = std::make_unique<Instruction>("extractelement", N.name, F32);
                            Ext->addOperand(FragXY);
                            Ext->addOperand(F->getOrCreateConstInt(Lane, I32));
                            NodeToVal[N.id] = BB->appendInst(std::move(Ext));
                            break;
                        } else {
                            auto Sys = std::make_unique<Instruction>("call", N.name, F32);
                            Sys->IntrinsicName = "llvm.bifrost.ld.var.sys.f32";
                            Sys->addOperand(F->getOrCreateConstInt(Lane == 2 ? 0 : 65536, I64));
                            NodeToVal[N.id] = BB->appendInst(std::move(Sys));
                            break;
                        }
                    } else if (N.num_components == 2) {
                        NodeToVal[N.id] = FragXY;
                        break;
                    } else {
                        auto Widen = std::make_unique<Instruction>("shufflevector", N.name, V4F32);
                        Widen->addOperand(FragXY);
                        Widen->addOperand(F->getOrCreateUndef(Type::getVectorTy(F32, 2)));
                        Widen->ShuffleMask = {0, 1, -1, -1};
                        NodeToVal[N.id] = BB->appendInst(std::move(Widen));
                        break;
                    }
                }
                bool IsNoPersp = (!ctx->reference_r55p0 && VarSym && VarSym->no_perspective);
                std::string VarKey;
                Value* BaseVarVal = nullptr;
                if (N.args.empty()) {
                    VarKey = std::to_string(N.sym_id) + ":" + std::to_string(N.byte_offset / 16u) + ":" + N.sub_pred;
                    auto VarIt = InVarInBB.find(VarKey);
                    if (VarIt != InVarInBB.end()) {
                        BaseVarVal = VarIt->second;
                    } else if (!ctx->reference_r55p0) {
                        auto EntryIt = InVarInEntry.find(VarKey);
                        if (EntryIt != InVarInEntry.end()) {
                            BaseVarVal = EntryIt->second;
                        }
                    }
                }
                if (!BaseVarVal) {
                    bool FirstAttrHandle = true;
                    for (const auto& KV : SymHandleVal) {
                        if (auto* SI = dynamic_cast<Instruction*>(KV.second)) {
                            if (mali::intrinsics::isAttrIndex(SI->IntrinsicName)) {
                                FirstAttrHandle = false;
                                break;
                            }
                        }
                    }
                    if (!SymHandleVal.count(N.sym_id)) {
                        int64_t AttrIdx = 0;
                        for (const auto& KV : SymHandleVal) {
                            if (auto* SI = dynamic_cast<Instruction*>(KV.second)) {
                                if (mali::intrinsics::isAttrIndex(SI->IntrinsicName)) ++AttrIdx;
                            }
                        }
                        auto SH = std::make_unique<Instruction>("call", "sym_inp_" + std::to_string(N.sym_id), I32);
                        SH->IntrinsicName = mali::intrinsics::getAttributeIndex(ctx->reference_r55p0);
                        SH->addOperand(F->getOrCreateConstInt(AttrIdx, I32));
                        BasicBlock* EntryBB = F->Blocks[LirBlockOffset].get();
                        if (!ctx->reference_r55p0 && FirstAttrHandle && !EntryBB->InstList.empty()) {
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
                    Value* BaryForVar = FragBarycentric;
                    if (!BaryForVar || (!ctx->reference_r55p0 && !FirstAttrHandle)) {
                        auto Bary = std::make_unique<Instruction>("call", "bary_ij", I32);
                        Bary->IntrinsicName = mali::intrinsics::getSampleCentroidId(ctx->reference_r55p0);
                        BaryForVar = BB->appendInst(std::move(Bary));
                        if (!FragBarycentric) FragBarycentric = BaryForVar;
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
                    I->addOperand(BaryForVar);
                    I->addOperand(SymHandleVal[N.sym_id]);
                    for (uint32_t A : N.args) I->addOperand(getValOrDefault(A, I32));
                    BaseVarVal = BB->appendInst(std::move(I));
                    if (!VarKey.empty()) {
                        InVarInBB[VarKey] = BaseVarVal;
                        if (bbi == 0) InVarInEntry[VarKey] = BaseVarVal;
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
                if (IsR54Compute && N.sub_pred == "global_id") {
                    if (!ComputeGlobalIdComps[0]) {
                        Value* Vec = F->getOrCreateUndef(V3I32);
                        for (int c = 0; c < 3; ++c) {
                            auto Gid = std::make_unique<Instruction>("call", "gid_" + std::to_string(c), I32);
                            Gid->IntrinsicName = "llvm.bifrost.get.global.id";
                            Gid->addOperand(F->getOrCreateConstInt(c, I32));
                            Value* GidVal = BB->appendInst(std::move(Gid));
                            ComputeGlobalIdComps[c] = GidVal;

                            auto Ins = std::make_unique<Instruction>("insertelement", "gid_vec_" + std::to_string(c), V3I32);
                            Ins->addOperand(Vec);
                            Ins->addOperand(GidVal);
                            Ins->addOperand(F->getOrCreateConstInt(c, I32));
                            Vec = BB->appendInst(std::move(Ins));
                        }
                    }
                    int Comp = (N.byte_offset >= 0 && N.byte_offset < 3) ? N.byte_offset : 0;
                    NodeToVal[N.id] = ComputeGlobalIdComps[Comp];
                    break;
                }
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
                if (IsR54Compute && N.sym_id != 0 && !N.args.empty()) {
                    const cmpbe_symbol* PreSym = ctx->lir.findSymbol(N.sym_id);
                    uint32_t PreBinding = PreSym ? PreSym->binding : 0u;
                    if (N.sub_pred == "ssbo_array" && N.args.size() >= 2) {
                        auto AddB = std::make_unique<Instruction>("add", N.name + ".bidx", I32);
                        AddB->addOperand(F->getOrCreateConstInt(static_cast<int64_t>(PreBinding), I32));
                        AddB->addOperand(getValOrDefault(N.args[1], I32));
                        ComputeLeaDynDescIdx[N.id] = BB->appendInst(std::move(AddB));
                    }
                    Value* IdxVal = getValOrDefault(N.args[0], I32);
                    Value* ByteOff = nullptr;
                    auto BoIt = (N.byte_offset == 0) ? ComputeIdxToByteOff.find(IdxVal) : ComputeIdxToByteOff.end();
                    if (BoIt != ComputeIdxToByteOff.end()) {
                        ByteOff = BoIt->second;
                        if (ComputeIdxToByteOff.count(ByteOff)) ByteOff = ComputeIdxToByteOff[ByteOff];
                    } else {
                        auto ZextI = std::make_unique<Instruction>("zext", N.name + ".zext", I64);
                        ZextI->addOperand(IdxVal);
                        Value* Idx64 = BB->appendInst(std::move(ZextI));

                        bool HasAtomicInBB = false;
                        for (const auto& Other : LBB.nodes) {
                            if (Other.op == cmpbe_op::ATOMIC_RMW) { HasAtomicInBB = true; break; }
                        }
                        auto* IdxInst = dynamic_cast<Instruction*>(IdxVal);
                        if (HasAtomicInBB && N.byte_offset == 0 && !ComputeIdxToByteOff.empty() &&
                            IdxInst && IdxInst->OpcodeName == "add") {
                            ComputePendingMulIdx64[N.id] = Idx64;
                            ComputeIdxToByteOff[IdxVal] = Idx64; // sentinel; resolved via Idx64
                            ByteOff = Idx64;
                        } else {
                            auto MulI = std::make_unique<Instruction>("mul", N.name + ".boff", I64);
                            MulI->addOperand(Idx64);
                            MulI->addOperand(F->getOrCreateConstInt(4, I64));
                            ByteOff = BB->appendInst(std::move(MulI));
                            if (N.byte_offset == 0) ComputeIdxToByteOff[IdxVal] = ByteOff;
                        }
                    }
                    if (N.byte_offset != 0) {
                        auto AddOff = std::make_unique<Instruction>("add", N.name + ".coff", I64);
                        AddOff->addOperand(ByteOff);
                        AddOff->addOperand(F->getOrCreateConstInt(N.byte_offset, I64));
                        ByteOff = BB->appendInst(std::move(AddOff));
                    }
                    const cmpbe_symbol* Sym = ctx->lir.findSymbol(N.sym_id);
                    uint32_t Binding = Sym ? Sym->binding : 0u;
                    ComputeLeaByteOff[N.id] = ByteOff;
                    ComputeLeaBinding[N.id] = Binding;
                    if (N.sub_pred == "workgroup") {
                        ComputeLeaIsWorkgroup.insert(N.id);
                    }
                    NodeToVal[N.id] = ByteOff;
                    break;
                }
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
                if (IsR54Compute && !N.args.empty() && ComputeLeaByteOff.count(N.args[0])) {
                    uint32_t LeaId = N.args[0];
                    uint32_t Binding = ComputeLeaBinding[LeaId];
                    Value* ByteOff = materializeComputeByteOff(LeaId, BB);
                    if (ComputeLeaIsWorkgroup.count(LeaId)) {
                        Type* P3I8 = Type::getPointerTy(Type::getInt8Ty(Ctx), /*AddrSpace=*/3);
                        auto Gep = std::make_unique<Instruction>("getelementptr", N.name + ".gep", P3I8);
                        Gep->CmpPredicate = "inbounds_wg";
                        Gep->addOperand(F->getOrCreateUndef(P3I8));
                        Gep->addOperand(ByteOff);
                        Value* GepVal = BB->appendInst(std::move(Gep));
                        Type* TypedPtr = Type::getPointerTy(ResTy, /*AddrSpace=*/3);
                        auto Bc = std::make_unique<Instruction>("bitcast", N.name + ".ptr", TypedPtr);
                        Bc->addOperand(GepVal);
                        Value* PtrVal = BB->appendInst(std::move(Bc));
                        auto Ld = std::make_unique<Instruction>("load", N.name, ResTy);
                        Ld->addOperand(PtrVal);
                        NodeToVal[N.id] = BB->appendInst(std::move(Ld));
                        break;
                    }
                    Value* BasePtr = nullptr;
                    if (ComputeLeaDynDescIdx.count(LeaId)) {
                        auto MulD = std::make_unique<Instruction>("mul", N.name + ".doff", I32);
                        MulD->addOperand(ComputeLeaDynDescIdx[LeaId]);
                        MulD->addOperand(F->getOrCreateConstInt(32, I32));
                        Value* MulDV = BB->appendInst(std::move(MulD));
                        auto AddD = std::make_unique<Instruction>("add", N.name + ".daddr", I32);
                        AddD->addOperand(MulDV);
                        AddD->addOperand(F->getOrCreateConstInt(8, I32));
                        Value* AddDV = BB->appendInst(std::move(AddD));
                        auto LdU = std::make_unique<Instruction>("call", N.name + ".base", P1I8);
                        LdU->IntrinsicName = "llvm.bifrost.ld.uniform.p1i8";
                        LdU->addOperand(F->getOrCreateConstInt(4, I32));
                        LdU->addOperand(AddDV);
                        LdU->addOperand(F->getOrCreateConstInt(62, I32));
                        BasePtr = BB->appendInst(std::move(LdU));
                    } else {
                        auto BIt = ComputeSsboBaseInBB.find(Binding);
                        if (BIt != ComputeSsboBaseInBB.end()) {
                            BasePtr = BIt->second;
                        } else {
                            auto LdU = std::make_unique<Instruction>("call", "ssbo_base_" + std::to_string(Binding), P1I8);
                            LdU->IntrinsicName = "llvm.bifrost.ld.uniform.p1i8";
                            LdU->addOperand(F->getOrCreateConstInt(4, I32));
                            LdU->addOperand(F->getOrCreateConstInt(8 + static_cast<int64_t>(Binding) * 32, I32));
                            LdU->addOperand(F->getOrCreateConstInt(62, I32));
                            BasePtr = BB->appendInst(std::move(LdU));
                            ComputeSsboBaseInBB[Binding] = BasePtr;
                        }
                    }
                    auto Gep = std::make_unique<Instruction>("getelementptr", N.name + ".gep", P1I8);
                    Gep->addOperand(BasePtr);
                    Gep->addOperand(ByteOff);
                    Value* GepVal = BB->appendInst(std::move(Gep));

                    Type* TypedPtr = Type::getPointerTy(ResTy, /*AddrSpace=*/1);
                    auto Bc = std::make_unique<Instruction>("bitcast", N.name + ".ptr", TypedPtr);
                    Bc->addOperand(GepVal);
                    Value* PtrVal = BB->appendInst(std::move(Bc));

                    auto Ld = std::make_unique<Instruction>("load", N.name, ResTy);
                    Ld->addOperand(PtrVal);
                    NodeToVal[N.id] = BB->appendInst(std::move(Ld));
                    break;
                }
                auto I = std::make_unique<Instruction>("call", N.name, ResTy);
                I->IntrinsicName = ResTy->isVectorTy() ? "llvm.bifrost.2664.v4i32" : "llvm.bifrost.2467.i32";
                I->ByteOffset = N.byte_offset;
                for (uint32_t A : N.args) I->addOperand(getValOrDefault(A, I32));
                NodeToVal[N.id] = BB->appendInst(std::move(I));
                break;
            }
            case cmpbe_op::RODATA_LOAD: {
                if (IsR54Compute && N.args.size() >= 2) {
                    Value* IdxV = getValOrDefault(N.args[1], I32);
                    auto ZextI = std::make_unique<Instruction>("zext", N.name + ".zext", I64);
                    ZextI->addOperand(IdxV);
                    Value* Idx64 = BB->appendInst(std::move(ZextI));
                    auto MulI = std::make_unique<Instruction>("mul", N.name + ".boff", I64);
                    MulI->addOperand(Idx64);
                    MulI->addOperand(F->getOrCreateConstInt(4, I64));
                    Value* BOff = BB->appendInst(std::move(MulI));
                    Type* P2I8 = Type::getPointerTy(Type::getInt8Ty(Ctx), /*AddrSpace=*/2);
                    auto Gep = std::make_unique<Instruction>("getelementptr", N.name + ".gep", P2I8);
                    Gep->CmpPredicate = "inbounds_rodata";
                    Gep->addOperand(F->getOrCreateUndef(P2I8));
                    Gep->addOperand(BOff);
                    Value* GepV = BB->appendInst(std::move(Gep));
                    Type* TypedPtr = Type::getPointerTy(ResTy, /*AddrSpace=*/2);
                    auto Bc = std::make_unique<Instruction>("bitcast", N.name + ".ptr", TypedPtr);
                    Bc->addOperand(GepV);
                    Value* PtrV = BB->appendInst(std::move(Bc));
                    auto Ld = std::make_unique<Instruction>("load", N.name, ResTy);
                    Ld->addOperand(PtrV);
                    NodeToVal[N.id] = BB->appendInst(std::move(Ld));
                    break;
                }
                auto I = std::make_unique<Instruction>("call", N.name, ResTy);
                I->IntrinsicName = "llvm.mali.ld.rodata.i32";
                I->ByteOffset = N.byte_offset;
                if (N.args.size() >= 2) I->addOperand(getValOrDefault(N.args[1], I32));
                NodeToVal[N.id] = BB->appendInst(std::move(I));
                break;
            }
            case cmpbe_op::ST_BUFFER:
            case cmpbe_op::IMAGE_WRITE: {
                if (IsR54Compute && N.op == cmpbe_op::ST_BUFFER &&
                    N.args.size() >= 2 && ComputeLeaByteOff.count(N.args[1])) {
                    Value* StoreVal = getValOrDefault(N.args[0]);
                    if (auto* BcInst = dynamic_cast<Instruction*>(StoreVal)) {
                        if (BcInst->OpcodeName == "bitcast" && BcInst->Operands.size() == 1 &&
                            BcInst->Operands[0] && BcInst->Operands[0]->getType() &&
                            (BcInst->Operands[0]->getType()->isFloatTy() || BcInst->Operands[0]->getType()->isVectorTy()) &&
                            BcInst->getType() && BcInst->getType()->isIntegerTy(32) &&
                            BcInst->use_empty()) {
                            StoreVal = BcInst->Operands[0];
                            for (auto it = BB->InstList.begin(); it != BB->InstList.end(); ++it) {
                                if (it->get() == BcInst) {
                                    for (Value* Op : BcInst->Operands) {
                                        if (Op) Op->removeUser(BcInst);
                                    }
                                    BB->InstList.erase(it);
                                    break;
                                }
                            }
                        }
                    }
                    uint32_t LeaId = N.args[1];
                    uint32_t Binding = ComputeLeaBinding[LeaId];
                    Value* ByteOff = materializeComputeByteOff(LeaId, BB);
                    if (ComputeLeaIsWorkgroup.count(LeaId)) {
                        Type* P3I8 = Type::getPointerTy(Type::getInt8Ty(Ctx), /*AddrSpace=*/3);
                        auto Gep = std::make_unique<Instruction>("getelementptr", "wg_st_gep_" + std::to_string(N.id), P3I8);
                        Gep->CmpPredicate = "inbounds_wg";
                        Gep->addOperand(F->getOrCreateUndef(P3I8));
                        Gep->addOperand(ByteOff);
                        Value* GepVal = BB->appendInst(std::move(Gep));
                        Type* ValTy = StoreVal->getType() ? StoreVal->getType() : I32;
                        Type* TypedPtr = Type::getPointerTy(ValTy, /*AddrSpace=*/3);
                        auto Bc = std::make_unique<Instruction>("bitcast", "wg_st_ptr_" + std::to_string(N.id), TypedPtr);
                        Bc->addOperand(GepVal);
                        Value* PtrVal = BB->appendInst(std::move(Bc));
                        auto St = std::make_unique<Instruction>("store", "", VoidT);
                        St->addOperand(StoreVal);
                        St->addOperand(PtrVal);
                        BB->appendInst(std::move(St));
                        break;
                    }
                    Value* BasePtr = nullptr;
                    auto BIt = ComputeSsboBaseInBB.find(Binding);
                    if (BIt != ComputeSsboBaseInBB.end()) {
                        BasePtr = BIt->second;
                    } else {
                        auto LdU = std::make_unique<Instruction>("call", "ssbo_base_" + std::to_string(Binding), P1I8);
                        LdU->IntrinsicName = "llvm.bifrost.ld.uniform.p1i8";
                        LdU->addOperand(F->getOrCreateConstInt(4, I32));
                        LdU->addOperand(F->getOrCreateConstInt(8 + static_cast<int64_t>(Binding) * 32, I32));
                        LdU->addOperand(F->getOrCreateConstInt(62, I32));
                        BasePtr = BB->appendInst(std::move(LdU));
                        ComputeSsboBaseInBB[Binding] = BasePtr;
                    }
                    uint64_t GepKey = (static_cast<uint64_t>(Binding) << 48) ^ reinterpret_cast<uintptr_t>(ByteOff);
                    Value* GepVal = nullptr;
                    if (ComputeGepInBB.count(GepKey)) {
                        GepVal = ComputeGepInBB[GepKey];
                    } else {
                        auto Gep = std::make_unique<Instruction>("getelementptr", "st_gep_" + std::to_string(N.id), P1I8);
                        Gep->addOperand(BasePtr);
                        Gep->addOperand(ByteOff);
                        GepVal = BB->appendInst(std::move(Gep));
                        ComputeGepInBB[GepKey] = GepVal;
                    }

                    if (auto* LdI = dynamic_cast<Instruction*>(StoreVal)) {
                        if (LdI->OpcodeName == "load" && LdI->Operands.size() == 1) {
                            if (auto* BcI = dynamic_cast<Instruction*>(LdI->Operands[0])) {
                                if (BcI->OpcodeName == "bitcast" && BcI->getType() && BcI->getType()->getPointerAddressSpace() == 2) {
                                    // Sink rodata bitcast+load right before output bitcast+store (matches r54p3)
                                    std::unique_ptr<Instruction> SavedBc, SavedLd;
                                    for (auto it = BB->InstList.begin(); it != BB->InstList.end();) {
                                        if (it->get() == BcI) { SavedBc = std::move(*it); it = BB->InstList.erase(it); }
                                        else if (it->get() == LdI) { SavedLd = std::move(*it); it = BB->InstList.erase(it); }
                                        else ++it;
                                    }
                                    if (SavedBc) BB->InstList.push_back(std::move(SavedBc));
                                    if (SavedLd) BB->InstList.push_back(std::move(SavedLd));
                                }
                            }
                        }
                    }
                    Type* ValTy = StoreVal->getType() ? StoreVal->getType() : I32;
                    Type* TypedPtr = Type::getPointerTy(ValTy, /*AddrSpace=*/1);
                    auto Bc = std::make_unique<Instruction>("bitcast", "st_ptr_" + std::to_string(N.id), TypedPtr);
                    Bc->addOperand(GepVal);
                    Value* PtrVal = BB->appendInst(std::move(Bc));

                    auto St = std::make_unique<Instruction>("store", "", VoidT);
                    St->addOperand(StoreVal);
                    St->addOperand(PtrVal);
                    BB->appendInst(std::move(St));
                    break;
                }
                if (IsR54Compute && N.op == cmpbe_op::IMAGE_WRITE &&
                    (N.sub_pred == "lea_tex_imm" || N.sub_pred == "lea_tex_dyn") && N.args.size() >= 2) {
                    Value* CoordV = getValOrDefault(N.args[0]);
                    Value* TexelV = getValOrDefault(N.args[1]);
                    Type* I16 = Type::getInt16Ty(Ctx);
                    Type* V2I16 = Type::getVectorTy(I16, 2);
                    Type* V2I32 = Type::getVectorTy(I32, 2);
                    Type* V3I32 = Type::getVectorTy(I32, 3);
                    Type* V4I32 = Type::getVectorTy(I32, 4);
                    Type* P106V4I32 = Type::getPointerTy(V4I32, /*AddrSpace=*/106);
                    Value* DescArg = F->getOrCreateConstInt(3, I32);
                    if (N.sub_pred == "lea_tex_dyn" && N.args.size() >= 3) {
                        Value* DynIdx = getValOrDefault(N.args[2], I32);
                        size_t InsertPos = BB->InstList.size();
                        for (size_t k = 0; k < BB->InstList.size(); ++k) {
                            if (BB->InstList[k].get() == DynIdx) { InsertPos = k + 1; break; }
                        }
                        auto Mul1 = std::make_unique<Instruction>("mul", "imgw.dm1", I32);
                        Mul1->addOperand(F->getOrCreateConstInt(1, I32));
                        Mul1->addOperand(DynIdx);
                        Value* Mul1V = Mul1.get();
                        BB->InstList.insert(BB->InstList.begin() + static_cast<ptrdiff_t>(InsertPos++), std::move(Mul1));
                        auto Add0 = std::make_unique<Instruction>("add", "imgw.da0", I32);
                        Add0->addOperand(F->getOrCreateConstInt(0, I32));
                        Add0->addOperand(Mul1V);
                        Value* Add0V = Add0.get();
                        BB->InstList.insert(BB->InstList.begin() + static_cast<ptrdiff_t>(InsertPos++), std::move(Add0));
                        auto Add4 = std::make_unique<Instruction>("add", "imgw.da4", I32);
                        Add4->addOperand(F->getOrCreateConstInt(4, I32));
                        Add4->addOperand(Add0V);
                        Value* Add4V = Add4.get();
                        BB->InstList.insert(BB->InstList.begin() + static_cast<ptrdiff_t>(InsertPos++), std::move(Add4));

                        auto Bcast = std::make_unique<Instruction>("call", "imgw.bcast", I32);
                        Bcast->IntrinsicName = "llvm.bifrost.subgroup.broadcast.any.i32";
                        Bcast->addOperand(Add4V);
                        DescArg = BB->appendInst(std::move(Bcast));
                    }
                    auto Tr = std::make_unique<Instruction>("trunc", "imgw.c16", V2I16);
                    Tr->addOperand(CoordV);
                    Value* TrV = BB->appendInst(std::move(Tr));
                    auto Bc1 = std::make_unique<Instruction>("bitcast", "imgw.c32", I32);
                    Bc1->addOperand(TrV);
                    Value* Bc1V = BB->appendInst(std::move(Bc1));
                    auto Bc2 = std::make_unique<Instruction>("bitcast", "imgw.cv2", V2I16);
                    Bc2->addOperand(Bc1V);
                    Value* Bc2V = BB->appendInst(std::move(Bc2));
                    auto Lea = std::make_unique<Instruction>("call", "imgw.lea", V3I32);
                    Lea->IntrinsicName = "llvm.bifrost.lea.attr.tex.u32";
                    Lea->addOperand(Bc2V);
                    Lea->addOperand(F->getOrCreateConstInt(0, V2I16));
                    Lea->addOperand(DescArg);
                    Lea->addOperand(F->getOrCreateConstInt(4, I32));
                    Value* LeaV = BB->appendInst(std::move(Lea));
                    auto E0 = std::make_unique<Instruction>("extractelement", "imgw.e0", I32);
                    E0->addOperand(LeaV); E0->addOperand(F->getOrCreateConstInt(0, I64));
                    Value* E0V = BB->appendInst(std::move(E0));
                    auto E1 = std::make_unique<Instruction>("extractelement", "imgw.e1", I32);
                    E1->addOperand(LeaV); E1->addOperand(F->getOrCreateConstInt(1, I64));
                    Value* E1V = BB->appendInst(std::move(E1));
                    auto Ins0 = std::make_unique<Instruction>("insertelement", "imgw.p0", V2I32);
                    Ins0->addOperand(F->getOrCreateUndef(V2I32)); Ins0->addOperand(E0V); Ins0->addOperand(F->getOrCreateConstInt(0, I64));
                    Value* Ins0V = BB->appendInst(std::move(Ins0));
                    auto Ins1 = std::make_unique<Instruction>("insertelement", "imgw.p1", V2I32);
                    Ins1->addOperand(Ins0V); Ins1->addOperand(E1V); Ins1->addOperand(F->getOrCreateConstInt(1, I64));
                    Value* Ins1V = BB->appendInst(std::move(Ins1));
                    auto Bc64 = std::make_unique<Instruction>("bitcast", "imgw.p64", I64);
                    Bc64->addOperand(Ins1V);
                    Value* Bc64V = BB->appendInst(std::move(Bc64));
                    auto I2P = std::make_unique<Instruction>("inttoptr", "imgw.ptr", P106V4I32);
                    I2P->addOperand(Bc64V);
                    Value* PtrV = BB->appendInst(std::move(I2P));
                    auto E2 = std::make_unique<Instruction>("extractelement", "imgw.fmt", I32);
                    E2->addOperand(LeaV); E2->addOperand(F->getOrCreateConstInt(2, I64));
                    Value* FmtV = BB->appendInst(std::move(E2));
                    auto StCvt = std::make_unique<Instruction>("call", "", VoidT);
                    StCvt->IntrinsicName = "llvm.bifrost.st.ucvt.v4i32.p106v4i32";
                    StCvt->addOperand(TexelV);
                    StCvt->addOperand(PtrV);
                    StCvt->addOperand(FmtV);
                    BB->appendInst(std::move(StCvt));
                    break;
                }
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
                if (IsR54Compute && N.op == cmpbe_op::TEX_FETCH &&
                    (N.sub_pred == "ld_tex_imm" || N.sub_pred == "ld_tex_dyn") && !N.args.empty()) {
                    Value* CoordV = getValOrDefault(N.args[0]);
                    Type* I16 = Type::getInt16Ty(Ctx);
                    Type* V2I16 = Type::getVectorTy(I16, 2);
                    Type* V4I32 = Type::getVectorTy(I32, 4);
                    Value* DescArg = F->getOrCreateConstInt(3, I32);
                    if (N.sub_pred == "ld_tex_dyn" && N.args.size() >= 2) {
                        Value* DynIdx = getValOrDefault(N.args[1], I32);
                        // Insert mul 1, add 0, add 4 right after DynIdx (before coord vector construction)
                        size_t InsertPos = BB->InstList.size();
                        for (size_t k = 0; k < BB->InstList.size(); ++k) {
                            if (BB->InstList[k].get() == DynIdx) { InsertPos = k + 1; break; }
                        }
                        auto Mul1 = std::make_unique<Instruction>("mul", N.name + ".dm1", I32);
                        Mul1->addOperand(F->getOrCreateConstInt(1, I32));
                        Mul1->addOperand(DynIdx);
                        Value* Mul1V = Mul1.get();
                        BB->InstList.insert(BB->InstList.begin() + static_cast<ptrdiff_t>(InsertPos++), std::move(Mul1));
                        auto Add0 = std::make_unique<Instruction>("add", N.name + ".da0", I32);
                        Add0->addOperand(F->getOrCreateConstInt(0, I32));
                        Add0->addOperand(Mul1V);
                        Value* Add0V = Add0.get();
                        BB->InstList.insert(BB->InstList.begin() + static_cast<ptrdiff_t>(InsertPos++), std::move(Add0));
                        auto Add4 = std::make_unique<Instruction>("add", N.name + ".da4", I32);
                        Add4->addOperand(F->getOrCreateConstInt(4, I32));
                        Add4->addOperand(Add0V);
                        Value* Add4V = Add4.get();
                        BB->InstList.insert(BB->InstList.begin() + static_cast<ptrdiff_t>(InsertPos++), std::move(Add4));

                        auto Bcast = std::make_unique<Instruction>("call", N.name + ".bcast", I32);
                        Bcast->IntrinsicName = "llvm.bifrost.subgroup.broadcast.any.i32";
                        Bcast->addOperand(Add4V);
                        DescArg = BB->appendInst(std::move(Bcast));
                    }
                    auto Tr = std::make_unique<Instruction>("trunc", N.name + ".c16", V2I16);
                    Tr->addOperand(CoordV);
                    Value* TrV = BB->appendInst(std::move(Tr));
                    auto Bc1 = std::make_unique<Instruction>("bitcast", N.name + ".c32", I32);
                    Bc1->addOperand(TrV);
                    Value* Bc1V = BB->appendInst(std::move(Bc1));
                    auto Bc2 = std::make_unique<Instruction>("bitcast", N.name + ".cv2", V2I16);
                    Bc2->addOperand(Bc1V);
                    Value* Bc2V = BB->appendInst(std::move(Bc2));
                    auto LdTex = std::make_unique<Instruction>("call", N.name, V4I32);
                    LdTex->IntrinsicName = "llvm.bifrost.ld.uattr.tex.v4i32";
                    LdTex->addOperand(Bc2V);
                    LdTex->addOperand(F->getOrCreateConstInt(0, V2I16));
                    LdTex->addOperand(DescArg);
                    LdTex->addOperand(F->getOrCreateConstInt(4, I32));
                    NodeToVal[N.id] = BB->appendInst(std::move(LdTex));
                    break;
                }
                std::vector<Value*> TexArgs;
                TexArgs.reserve(N.args.size());
                for (uint32_t A : N.args) TexArgs.push_back(getValOrDefault(A));
                NodeToVal[N.id] = mali::subpass_lir2llvm::lowerTextureSample(F, BB, ctx, N, TexArgs);
                break;
            }
            case cmpbe_op::TEX_GATHER: {
                if (IsR54Compute) {
                    std::vector<Value*> TexArgs;
                    TexArgs.reserve(N.args.size());
                    for (uint32_t A : N.args) TexArgs.push_back(getValOrDefault(A));
                    NodeToVal[N.id] = mali::subpass_lir2llvm::lowerTextureSample(F, BB, ctx, N, TexArgs);
                    break;
                }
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
                    Value* DenV = getValOrDefault(N.args[1], ResTy);
                    Value* RcpV = nullptr;
                    auto RIt = FdivRecipInBB.find(DenV);
                    if (RIt != FdivRecipInBB.end()) {
                        RcpV = RIt->second;
                    } else {
                        auto R = std::make_unique<Instruction>("call", N.name + ".rcp", ResTy);
                        R->IntrinsicName = "llvm.bifrost.recip.fast.f32";
                        R->FastMathNSZ = true;
                        if (IsR54Compute) R->FastMathContract = true;
                        R->FastMathMaliNNan = true;
                        if (N.relaxed_precision) R->setMetadataTag("mali.relaxed_precision", "half");
                        R->addOperand(DenV);
                        RcpV = BB->appendInst(std::move(R));
                        FdivRecipInBB[DenV] = RcpV;
                    }
                    if (ctx->reference_r55p0 && NumV && NumV->IsConstant && std::abs(NumV->ConstFP - 1.0) < 1e-7) {
                        NodeToVal[N.id] = RcpV;
                        break;
                    }
                    auto M = std::make_unique<Instruction>("fmul", N.name, ResTy);
                    M->FastMathNSZ = true;
                    if (IsR54Compute) M->FastMathContract = true;
                    M->FastMathMaliNNan = true;
                    if (N.relaxed_precision) M->setMetadataTag("mali.relaxed_precision", "half");
                    if (NumV && NumV->IsConstant) {
                        M->addOperand(RcpV);
                        M->addOperand(NumV);
                    } else {
                        M->addOperand(NumV);
                        M->addOperand(RcpV);
                    }
                    NodeToVal[N.id] = BB->appendInst(std::move(M));
                    break;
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
                if (IsR54Compute && N.op == cmpbe_op::AND && N.args.size() >= 2 && ResTy->isIntegerTy(32)) {
                    Value* Lhs = getValOrDefault(N.args[0], ResTy);
                    Value* Rhs = getValOrDefault(N.args[1], ResTy);
                    if (Rhs && Rhs->IsConstant && Rhs->ConstInt == 65535) {
                        auto Tr = std::make_unique<Instruction>("trunc", N.name + ".i16", I16);
                        Tr->addOperand(Lhs);
                        Value* TrVal = BB->appendInst(std::move(Tr));
                        auto Zx = std::make_unique<Instruction>("zext", N.name, I32);
                        Zx->addOperand(TrVal);
                        NodeToVal[N.id] = BB->appendInst(std::move(Zx));
                        break;
                    }
                }
                if (IsR54Compute && N.op == cmpbe_op::SHL && N.args.size() >= 2 && ResTy->isIntegerTy(32)) {
                    Value* Lhs = getValOrDefault(N.args[0], ResTy);
                    Value* Rhs = getValOrDefault(N.args[1], ResTy);
                    if (Rhs && Rhs->IsConstant && Rhs->ConstInt >= 1 && Rhs->ConstInt <= 30) {
                        auto Mul = std::make_unique<Instruction>("mul", N.name, I32);
                        Mul->addOperand(Lhs);
                        Mul->addOperand(F->getOrCreateConstInt(1LL << Rhs->ConstInt, I32));
                        NodeToVal[N.id] = BB->appendInst(std::move(Mul));
                        break;
                    }
                }
                auto I = std::make_unique<Instruction>(OpStr, N.name, ResTy);
                if (N.args.size() >= 2) {
                    Value* OpA = getValOrDefault(N.args[0], ResTy);
                    Value* OpB = getValOrDefault(N.args[1], ResTy);
                    if (IsR54Compute && N.op == cmpbe_op::OR && BB->InstList.size() >= 2) {
                        auto* IA = dynamic_cast<Instruction*>(OpA);
                        auto* IB = dynamic_cast<Instruction*>(OpB);
                        if (IA && IB && IA->OpcodeName == "mul" && IB->OpcodeName == "lshr" &&
                            BB->InstList[BB->InstList.size() - 2].get() == IA &&
                            BB->InstList[BB->InstList.size() - 1].get() == IB) {
                            std::swap(BB->InstList[BB->InstList.size() - 2], BB->InstList[BB->InstList.size() - 1]);
                        }
                    }
                    I->addOperand(OpA);
                    I->addOperand(OpB);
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
                const char* Intr = (!ctx->reference_r55p0 && ResTy && ResTy->isFloatTy()) ? "llvm.fabs.f32" : "llvm.mali.fabs.f32";
                if (N.op == cmpbe_op::FNEG)   Intr = "llvm.mali.fneg.f32";
                else if (N.op == cmpbe_op::FFLOOR) Intr = (N.sub_pred == "trunc") ? "llvm.trunc.f32" : ((N.sub_pred == "round") ? "llvm.round.f32" : "llvm.floor.f32");
                else if (N.op == cmpbe_op::FCEIL)  Intr = "llvm.ceil.f32";
                else if (N.op == cmpbe_op::FFRACT) Intr = "llvm.mali.ffract.f32";
                else if (N.op == cmpbe_op::FSQRT)  Intr = (!ctx->reference_r55p0 && ResTy && ResTy->isFloatTy()) ? "llvm.bifrost.sqrt.fast.f32" : "llvm.sqrt.f32";
                else if (N.op == cmpbe_op::FRSQ)   Intr = (!ctx->reference_r55p0 && ResTy && ResTy->isFloatTy()) ? "llvm.bifrost.rsqrt.fast.f32" : "llvm.mali.frsq.f32";
                else if (N.op == cmpbe_op::FEXP2)  Intr = (!ctx->reference_r55p0 && ResTy && ResTy->isFloatTy())
                                                               ? "llvm.bifrost.exp2.fast.f32" : "llvm.exp2.f32";
                else if (N.op == cmpbe_op::FLOG2)  Intr = (!ctx->reference_r55p0 && ResTy && ResTy->isFloatTy())
                                                               ? "llvm.bifrost.log2.fast.f32" : "llvm.log2.f32";
                else if (N.op == cmpbe_op::FSIN)   Intr = (!ctx->reference_r55p0 && ResTy && ResTy->isFloatTy()) ? "llvm.bifrost.sin.gles.f32" : "llvm.sin.f32";
                else if (N.op == cmpbe_op::FCOS)   Intr = (!ctx->reference_r55p0 && ResTy && ResTy->isFloatTy())
                                                               ? "llvm.bifrost.cos.gles.f32" : "llvm.cos.f32";
                auto I = std::make_unique<Instruction>("call", N.name, ResTy);
                I->IntrinsicName = Intr;
                if (((!ctx->reference_r55p0 && (N.op == cmpbe_op::FLOG2 || N.op == cmpbe_op::FSQRT || N.op == cmpbe_op::FRSQ || N.op == cmpbe_op::FEXP2 || N.op == cmpbe_op::FCOS || N.op == cmpbe_op::FSIN)) ||
                     ((N.op == cmpbe_op::FFLOOR || N.op == cmpbe_op::FABS) && IsR54Compute)) &&
                    ResTy && ResTy->isFloatTy()) {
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
                else if (N.op == cmpbe_op::FIND_UMSB) {
                    if (IsR54Compute && !N.args.empty()) {
                        auto Clz = std::make_unique<Instruction>("call", N.name + ".ctlz", ResTy);
                        Clz->IntrinsicName = "llvm.ctlz.i32";
                        Clz->addOperand(getValOrDefault(N.args[0], ResTy));
                        Clz->addOperand(F->getOrCreateConstInt(0, &Ctx.Int1Ty));
                        Value* ClzV = BB->appendInst(std::move(Clz));
                        auto Sub = std::make_unique<Instruction>("sub", N.name, ResTy);
                        Sub->addOperand(F->getOrCreateConstInt(31, ResTy));
                        Sub->addOperand(ClzV);
                        NodeToVal[N.id] = BB->appendInst(std::move(Sub));
                        break;
                    }
                    Intr = "llvm.mali.findumsb.i32";
                }
                else if (N.op == cmpbe_op::DPDX)           Intr = "llvm.mali.dpdx.f32";
                else if (N.op == cmpbe_op::DPDY)           Intr = "llvm.mali.dpdy.f32";
                else if (N.op == cmpbe_op::ATOMIC_RMW) {
                    if (IsR54Compute && !N.args.empty() && ComputeLeaByteOff.count(N.args[0])) {
                        uint32_t LeaId = N.args[0];
                        uint32_t Binding = ComputeLeaBinding[LeaId];
                        Value* ByteOff = materializeComputeByteOff(LeaId, BB);
                        Value* BasePtr = nullptr;
                        auto BIt = ComputeSsboBaseInBB.find(Binding);
                        if (BIt != ComputeSsboBaseInBB.end()) {
                            BasePtr = BIt->second;
                        } else {
                            auto LdU = std::make_unique<Instruction>("call", "ssbo_base_" + std::to_string(Binding), P1I8);
                            LdU->IntrinsicName = "llvm.bifrost.ld.uniform.p1i8";
                            LdU->addOperand(F->getOrCreateConstInt(4, I32));
                            LdU->addOperand(F->getOrCreateConstInt(8 + static_cast<int64_t>(Binding) * 32, I32));
                            LdU->addOperand(F->getOrCreateConstInt(62, I32));
                            BasePtr = BB->appendInst(std::move(LdU));
                            ComputeSsboBaseInBB[Binding] = BasePtr;
                        }
                        uint64_t GepKey = (static_cast<uint64_t>(Binding) << 48) ^ reinterpret_cast<uintptr_t>(ByteOff);
                        Value* GepV = nullptr;
                        if (ComputeGepInBB.count(GepKey)) {
                            GepV = ComputeGepInBB[GepKey];
                        } else {
                            auto Gep = std::make_unique<Instruction>("getelementptr", N.name + ".gep", P1I8);
                            Gep->addOperand(BasePtr);
                            Gep->addOperand(ByteOff);
                            GepV = BB->appendInst(std::move(Gep));
                            ComputeGepInBB[GepKey] = GepV;
                        }
                        Type* TypedPtr = Type::getPointerTy(I32, /*AddrSpace=*/1);
                        auto Bc = std::make_unique<Instruction>("bitcast", N.name + ".ptr", TypedPtr);
                        Bc->addOperand(GepV);
                        Value* PtrV = BB->appendInst(std::move(Bc));
                        if (N.sub_pred == "acmpxchg" && N.args.size() >= 3) {
                            auto CX = std::make_unique<Instruction>("cmpxchg", N.name + ".pair", I32);
                            CX->addOperand(PtrV);
                            CX->addOperand(getValOrDefault(N.args[1], I32));
                            CX->addOperand(getValOrDefault(N.args[2], I32));
                            Value* PairV = BB->appendInst(std::move(CX));
                            auto EV = std::make_unique<Instruction>("extractvalue", N.name, I32);
                            EV->addOperand(PairV);
                            EV->addOperand(F->getOrCreateConstInt(0, I32));
                            NodeToVal[N.id] = BB->appendInst(std::move(EV));
                            break;
                        }
                        auto Rmw = std::make_unique<Instruction>("atomicrmw", N.name, I32);
                        std::string OpKind = "add";
                        if (N.sub_pred == "axchg") OpKind = "xchg";
                        else if (N.sub_pred == "asub") OpKind = "sub";
                        else if (N.sub_pred == "aand") OpKind = "and";
                        else if (N.sub_pred == "aor") OpKind = "or";
                        else if (N.sub_pred == "axor") OpKind = "xor";
                        else if (N.sub_pred == "amin") OpKind = "umin";
                        else if (N.sub_pred == "amax") OpKind = "umax";
                        Rmw->CmpPredicate = OpKind;
                        Rmw->addOperand(PtrV);
                        if (N.sub_pred == "ainc" || N.sub_pred == "adec") {
                            Rmw->addOperand(F->getOrCreateConstInt(N.sub_pred == "ainc" ? 1 : -1, I32));
                        } else if (N.args.size() >= 2) {
                            Rmw->addOperand(getValOrDefault(N.args[1], I32));
                        } else {
                            Rmw->addOperand(F->getOrCreateConstInt(1, I32));
                        }
                        NodeToVal[N.id] = BB->appendInst(std::move(Rmw));
                        break;
                    }
                    Intr = "llvm.mali.atomic." + (N.sub_pred.empty() ? std::string("aadd") : N.sub_pred);
                }
                else if (N.op == cmpbe_op::CONTROL_BARRIER) {
                    if (IsR54Compute) {
                        auto Bar = std::make_unique<Instruction>("call", "", VoidT);
                        Bar->IntrinsicName = "llvm.bifrost.barrier";
                        BB->appendInst(std::move(Bar));
                        break;
                    }
                    Intr = "llvm.mali.barrier";
                }
                else if (N.op == cmpbe_op::SUBGROUP_ADD)   Intr = "llvm.mali.subgroup.add.i32";
                else if (N.op == cmpbe_op::IABS) {
                    if (IsR54Compute && !N.args.empty()) {
                        auto AbsI = std::make_unique<Instruction>("call", N.name, ResTy);
                        std::string Sfx = "i32";
                        if (ResTy && ResTy->isVectorTy() && ResTy->getElementType() && ResTy->getElementType()->isIntegerTy())
                            Sfx = "v" + std::to_string(ResTy->getNumElements()) + "i" + std::to_string((ResTy->getElementType()->isIntegerTy(8) ? 8 : ResTy->getElementType()->isIntegerTy(16) ? 16 : 32));
                        AbsI->IntrinsicName = "llvm.abs." + Sfx;
                        AbsI->addOperand(getValOrDefault(N.args[0], ResTy));
                        AbsI->addOperand(F->getOrCreateConstInt(0, &Ctx.Int1Ty));
                        NodeToVal[N.id] = BB->appendInst(std::move(AbsI));
                        break;
                    }
                    Intr = (!ctx->reference_r55p0) ? "llvm.abs.i32" : "llvm.mali.iabs.i32";
                }
                else if (N.op == cmpbe_op::FREXP) {
                    if (IsR54Compute && !N.args.empty()) {
                        int ExtractedLane = -1;
                        for (const auto& Other : LBB.nodes) {
                            if (Other.op == cmpbe_op::SWIZZLE && Other.num_components == 1 &&
                                !Other.args.empty() && Other.args[0] == N.id) {
                                ExtractedLane = Other.swizzle.empty() ? 0 : Other.swizzle[0];
                                break;
                            }
                        }
                        if (ExtractedLane == 0 || ExtractedLane == 1) {
                            Type* OutTy = (ExtractedLane == 0) ? F32 : I32;
                            auto CallI = std::make_unique<Instruction>("call", N.name, OutTy);
                            CallI->IntrinsicName = (ExtractedLane == 0) ? "llvm.bifrost.frexpm.f32" : "llvm.bifrost.frexpe.i32";
                            if (ExtractedLane == 0) {
                                CallI->FastMathNSZ = true;
                                CallI->FastMathContract = !N.no_contraction;
                            }
                            CallI->addOperand(getValOrDefault(N.args[0], F32));
                            NodeToVal[N.id] = BB->appendInst(std::move(CallI));
                            break;
                        }
                    }
                    Intr = "llvm.mali.frexp.f32";
                }
                else if (N.op == cmpbe_op::LDEXP_OP)       Intr = (IsR54Compute && ResTy && ResTy->isFloatTy()) ? "llvm.bifrost.ldexp.f32" : "llvm.mali.ldexp.f32";
                else if (N.op == cmpbe_op::ATAN_OP) {
                    if (IsR54Compute && N.args.size() >= 2 && ResTy && ResTy->isFloatTy()) {
                        auto CallI = std::make_unique<Instruction>("call", N.name, ResTy);
                        CallI->IntrinsicName = "llvm.bifrost.atan2.f32";
                        CallI->FastMathNSZ = true;
                        CallI->FastMathContract = !N.no_contraction;
                        CallI->addOperand(getValOrDefault(N.args[0], F32));
                        CallI->addOperand(getValOrDefault(N.args[1], F32));
                        NodeToVal[N.id] = BB->appendInst(std::move(CallI));
                        break;
                    }
                    Intr = "llvm.mali.atan.f32";
                }
                else if (N.op == cmpbe_op::PACK_HALF2X16) {
                    if (IsR54Compute && !N.args.empty()) {
                        Value* VecArg = getValOrDefault(N.args[0]);
                        Value *XVal = nullptr, *YVal = nullptr;
                        std::vector<Instruction*> DeadVecInsts;
                        if (auto* I1 = dynamic_cast<Instruction*>(VecArg)) {
                            if (I1->OpcodeName == "insertelement" && I1->Operands.size() >= 2) {
                                if (auto* I0 = dynamic_cast<Instruction*>(I1->Operands[0])) {
                                    if (I0->OpcodeName == "insertelement" && I0->Operands.size() >= 2) {
                                        XVal = I0->Operands[1];
                                        YVal = I1->Operands[1];
                                        DeadVecInsts = {I1, I0};
                                    }
                                }
                            } else if (I1->OpcodeName == "shufflevector" && I1->Operands.size() >= 2) {
                                auto* ShX = dynamic_cast<Instruction*>(I1->Operands[0]);
                                auto* ShY = dynamic_cast<Instruction*>(I1->Operands[1]);
                                if (ShX && ShY && ShX->OpcodeName == "shufflevector" && ShY->OpcodeName == "shufflevector" &&
                                    !ShX->Operands.empty() && !ShY->Operands.empty()) {
                                    auto* InsX = dynamic_cast<Instruction*>(ShX->Operands[0]);
                                    auto* InsY = dynamic_cast<Instruction*>(ShY->Operands[0]);
                                    if (InsX && InsY && InsX->OpcodeName == "insertelement" && InsY->OpcodeName == "insertelement" &&
                                        InsX->Operands.size() >= 2 && InsY->Operands.size() >= 2) {
                                        XVal = InsX->Operands[1];
                                        YVal = InsY->Operands[1];
                                        DeadVecInsts = {I1, ShY, InsY, ShX, InsX};
                                    }
                                }
                            }
                        }
                        if (XVal && YVal && !DeadVecInsts.empty()) {
                            auto eraseFromBB = [&](Instruction* Dead) {
                                for (auto it = BB->InstList.begin(); it != BB->InstList.end(); ++it) {
                                    if (it->get() == Dead) {
                                        for (Value* Op : Dead->Operands) if (Op) Op->removeUser(Dead);
                                        BB->InstList.erase(it);
                                        break;
                                    }
                                }
                            };
                            for (Instruction* D : DeadVecInsts) eraseFromBB(D);
                            Type* HalfT = &Ctx.HalfTy;
                            Type* V1F16 = Type::getFixedVectorTy(HalfT, 1);
                            Type* V2F16 = Type::getFixedVectorTy(HalfT, 2);
                            auto TrY = std::make_unique<Instruction>("fptrunc", N.name + ".h1", HalfT);
                            TrY->addOperand(YVal);
                            Value* HY = BB->appendInst(std::move(TrY));
                            auto IV1 = std::make_unique<Instruction>("insertelement", N.name + ".v1y", V1F16);
                            IV1->addOperand(F->getOrCreateUndef(V1F16));
                            IV1->addOperand(HY);
                            IV1->addOperand(F->getOrCreateConstInt(0, I32));
                            Value* V1Y = BB->appendInst(std::move(IV1));
                            auto ShY = std::make_unique<Instruction>("shufflevector", N.name + ".sy", V2F16);
                            ShY->addOperand(V1Y);
                            ShY->addOperand(F->getOrCreateUndef(V1F16));
                            ShY->ShuffleMask = {-1, 0};
                            Value* SY = BB->appendInst(std::move(ShY));

                            auto TrX = std::make_unique<Instruction>("fptrunc", N.name + ".h0", HalfT);
                            TrX->addOperand(XVal);
                            Value* HX = BB->appendInst(std::move(TrX));
                            auto IV0 = std::make_unique<Instruction>("insertelement", N.name + ".v1x", V1F16);
                            IV0->addOperand(F->getOrCreateUndef(V1F16));
                            IV0->addOperand(HX);
                            IV0->addOperand(F->getOrCreateConstInt(0, I32));
                            Value* V1X = BB->appendInst(std::move(IV0));
                            auto ShX = std::make_unique<Instruction>("shufflevector", N.name + ".sx", V2F16);
                            ShX->addOperand(V1X);
                            ShX->addOperand(F->getOrCreateUndef(V1F16));
                            ShX->ShuffleMask = {0, -1};
                            Value* SX = BB->appendInst(std::move(ShX));

                            auto Merge = std::make_unique<Instruction>("shufflevector", N.name, V2F16);
                            Merge->addOperand(SX);
                            Merge->addOperand(SY);
                            Merge->ShuffleMask = {0, 3};
                            NodeToVal[N.id] = BB->appendInst(std::move(Merge));
                            break;
                        }
                    }
                    Intr = "llvm.mali.pack.half2x16";
                }
                else if (N.op == cmpbe_op::UNPACK_HALF2X16) {
                    if (IsR54Compute && !N.args.empty()) {
                        Type* V2F16 = Type::getVectorTy(&Ctx.HalfTy, 2);
                        auto Bc = std::make_unique<Instruction>("bitcast", N.name, V2F16);
                        Bc->addOperand(getValOrDefault(N.args[0], &Ctx.Int32Ty));
                        NodeToVal[N.id] = BB->appendInst(std::move(Bc));
                        break;
                    }
                    Intr = "llvm.mali.unpack.half2x16";
                }
                else if (N.op == cmpbe_op::SUBGROUP_BALLOT) {
                    if (IsR54Compute && !N.args.empty()) {
                        Value* PredV = getValOrDefault(N.args[0], &Ctx.Int1Ty);
                        auto Sx = std::make_unique<Instruction>("sext", N.name + ".sext", I32);
                        Sx->addOperand(PredV);
                        Value* SxV = BB->appendInst(std::move(Sx));
                        auto CallI = std::make_unique<Instruction>("call", N.name, I32);
                        CallI->IntrinsicName = "llvm.bifrost.wmask.i32";
                        CallI->addOperand(SxV);
                        CallI->addOperand(F->getOrCreateConstInt(3, I32));
                        NodeToVal[N.id] = BB->appendInst(std::move(CallI));
                        break;
                    }
                    Intr = "llvm.mali.ballot.i32";
                }
                else if (N.op == cmpbe_op::SUBGROUP_SHUFFLE) Intr = IsR54Compute ? "llvm.bifrost.subgroup.shuffle.xor.i32" : "llvm.mali.shuffle.i32";
                else if (N.op == cmpbe_op::IDPADD) {
                    if (IsR54Compute && N.args.size() >= 3) {
                        Type* V4I8 = Type::getFixedVectorTy(&Ctx.Int8Ty, 4);
                        auto Bc0 = std::make_unique<Instruction>("bitcast", N.name + ".a", V4I8);
                        Bc0->addOperand(getValOrDefault(N.args[0], I32));
                        Value* V0 = BB->appendInst(std::move(Bc0));
                        auto Bc1 = std::make_unique<Instruction>("bitcast", N.name + ".b", V4I8);
                        Bc1->addOperand(getValOrDefault(N.args[1], I32));
                        Value* V1 = BB->appendInst(std::move(Bc1));
                        auto CallI = std::make_unique<Instruction>("call", N.name, I32);
                        CallI->IntrinsicName = "llvm.bifrost.idpadd.ss.sat.i32";
                        CallI->addOperand(V0);
                        CallI->addOperand(V1);
                        CallI->addOperand(getValOrDefault(N.args[2], I32));
                        NodeToVal[N.id] = BB->appendInst(std::move(CallI));
                        break;
                    }
                    Intr = "llvm.mali.idpadd.i32";
                }
                else if (N.op == cmpbe_op::MKVEC) {
                    if (IsR54Compute && N.args.size() >= 2 && N.args[0] != N.args[1]) {
                        Value* A = getValOrDefault(N.args[0]);
                        Value* B = getValOrDefault(N.args[1]);
                        if (A && B && A->getType() && A->getType()->isVectorTy() &&
                            A->getType()->getNumElements() == 4 && A->getType()->getElementType() &&
                            A->getType()->getElementType()->isIntegerTy(8)) {
                            Type* V4I8 = A->getType();
                            auto ShB = std::make_unique<Instruction>("shufflevector", N.name + ".b", V4I8);
                            ShB->addOperand(B);
                            ShB->addOperand(F->getOrCreateUndef(V4I8));
                            ShB->ShuffleMask = {-1, 0, -1, 0};
                            Value* SB = BB->appendInst(std::move(ShB));
                            auto ShA = std::make_unique<Instruction>("shufflevector", N.name + ".a", V4I8);
                            ShA->addOperand(A);
                            ShA->addOperand(F->getOrCreateUndef(V4I8));
                            ShA->ShuffleMask = {0, -1, 0, -1};
                            Value* SA = BB->appendInst(std::move(ShA));
                            auto ShM = std::make_unique<Instruction>("shufflevector", N.name, V4I8);
                            ShM->addOperand(SA);
                            ShM->addOperand(SB);
                            ShM->ShuffleMask = {0, 5, 2, 7};
                            NodeToVal[N.id] = BB->appendInst(std::move(ShM));
                            break;
                        }
                    }
                    if (IsR54Compute && N.args.size() >= 1) {
                        Type* V2I16 = Type::getFixedVectorTy(I16, 2);
                        Value* SrcV = getValOrDefault(N.args[0]);
                        if (SrcV && SrcV->getType() && SrcV->getType()->isIntegerTy(32)) {
                            auto BcIn = std::make_unique<Instruction>("bitcast", N.name + ".v2i16", V2I16);
                            BcIn->addOperand(SrcV);
                            SrcV = BB->appendInst(std::move(BcIn));
                        }
                        bool IsV4I8 = (SrcV && SrcV->getType() && SrcV->getType()->isVectorTy() &&
                                       SrcV->getType()->getNumElements() == 4 && SrcV->getType()->getElementType() &&
                                       SrcV->getType()->getElementType()->isIntegerTy(8));
                        Type* ShufResTy = IsV4I8 ? Type::getFixedVectorTy(&Ctx.Int8Ty, 2) : V2I16;
                        Type* ShufUndefTy = IsV4I8 ? SrcV->getType() : V2I16;
                        auto Shuf = std::make_unique<Instruction>("shufflevector", N.name, ShufResTy);
                        Shuf->addOperand(SrcV);
                        Shuf->addOperand(F->getOrCreateUndef(ShufUndefTy));
                        Shuf->ShuffleMask = IsV4I8 ? std::vector<int>{0, 1} : std::vector<int>{1, 0};
                        NodeToVal[N.id] = BB->appendInst(std::move(Shuf));
                        break;
                    }
                    Intr = "llvm.mali.mkvec.i32";
                }
                else if (N.op == cmpbe_op::ZS_EMIT) Intr = "llvm.mali.zs_emit.f32";
                Type* CallTy = (N.op == cmpbe_op::MKVEC || N.op == cmpbe_op::IDPADD) ? I32 : ResTy;
                auto I = std::make_unique<Instruction>("call", N.name, CallTy);
                I->IntrinsicName = Intr;
                if (IsR54Compute && N.op == cmpbe_op::LDEXP_OP && ResTy && ResTy->isFloatTy()) {
                    I->FastMathNSZ = true;
                    I->FastMathContract = !N.no_contraction;
                    I->FastMathMaliNNan = true;
                }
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
                if (IsR54Compute && (N.op == cmpbe_op::FMIN || N.op == cmpbe_op::FMAX) && ResTy && ResTy->isFloatTy()) {
                    I->FastMathNSZ = true;
                    I->FastMathContract = !N.no_contraction;
                    I->FastMathMaliNNan = true;
                }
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
                else if (N.op == cmpbe_op::FMA) {
                    if (IsR54Compute && N.args.size() >= 3 && ResTy && ResTy->isFloatTy()) {
                        auto Mul = std::make_unique<Instruction>("fmul", N.name + ".mul", ResTy);
                        Mul->FastMathNSZ = true;
                        Mul->FastMathContract = !N.no_contraction;
                        Mul->FastMathMaliNNan = true;
                        Mul->addOperand(getValOrDefault(N.args[0], ResTy));
                        Mul->addOperand(getValOrDefault(N.args[1], ResTy));
                        Value* MulV = BB->appendInst(std::move(Mul));
                        auto Add = std::make_unique<Instruction>("fadd", N.name, ResTy);
                        Add->FastMathNSZ = true;
                        Add->FastMathContract = !N.no_contraction;
                        Add->FastMathMaliNNan = true;
                        Add->addOperand(MulV);
                        Add->addOperand(getValOrDefault(N.args[2], ResTy));
                        NodeToVal[N.id] = BB->appendInst(std::move(Add));
                        break;
                    }
                    Intr = "llvm.fma.f32";
                }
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
                if (IsR54Compute && N.op == cmpbe_op::BITCAST && !N.args.empty()) {
                    Value* SrcV = getValOrDefault(N.args[0]);
                    if (SrcV && SrcV->getType() == ResTy) {
                        NodeToVal[N.id] = SrcV;
                        break;
                    }
                }
                if (!ctx->reference_r55p0 && (N.op == cmpbe_op::CAST_F2S || N.op == cmpbe_op::CAST_F2U) && !N.args.empty() &&
                    ResTy && (ResTy->isIntegerTy(32) || (IsR54Compute && ResTy->isVectorTy() && ResTy->getNumElements() == 2 && ResTy->getElementType() && ResTy->getElementType()->isIntegerTy(16)))) {
                    Value* SrcV = getValOrDefault(N.args[0]);
                    auto CallI = std::make_unique<Instruction>("call", N.name, ResTy);
                    const char* Sfx = ResTy->isVectorTy() ? ".v2i16" : ".i32";
                    CallI->IntrinsicName = std::string(N.op == cmpbe_op::CAST_F2S ? "llvm.bifrost.fptosi.tz" : "llvm.bifrost.fptoui.tz") + Sfx;
                    CallI->addOperand(SrcV);
                    NodeToVal[N.id] = BB->appendInst(std::move(CallI));
                    break;
                }
                if (!ctx->reference_r55p0 && (N.op == cmpbe_op::CAST_S2F || N.op == cmpbe_op::CAST_U2F) && !N.args.empty() &&
                    ResTy && (ResTy->isFloatTy() || (IsR54Compute && ResTy->isVectorTy() && ResTy->getNumElements() == 2 && ResTy->getElementType() && ResTy->getElementType()->isHalfTy()))) {
                    Value* SrcV = getValOrDefault(N.args[0]);
                    bool MatchScalar = (ResTy->isFloatTy() && SrcV && SrcV->getType() && SrcV->getType()->isIntegerTy(32));
                    bool MatchV2i16 = (ResTy->isVectorTy() && SrcV && SrcV->getType() && SrcV->getType()->isVectorTy() &&
                                       SrcV->getType()->getNumElements() == 2 && SrcV->getType()->getElementType() &&
                                       SrcV->getType()->getElementType()->isIntegerTy(16));
                    if (MatchScalar || MatchV2i16) {
                        auto CallI = std::make_unique<Instruction>("call", N.name, ResTy);
                        const char* Sfx = MatchV2i16 ? ".v2f16" : ".f32";
                        CallI->IntrinsicName = std::string(N.op == cmpbe_op::CAST_S2F ? "llvm.bifrost.sitofp.te" : "llvm.bifrost.uitofp.te") + Sfx;
                        CallI->FastMathNSZ = true;
                        CallI->FastMathContract = true;
                        CallI->FastMathMaliNNan = true;
                        CallI->addOperand(SrcV);
                        NodeToVal[N.id] = BB->appendInst(std::move(CallI));
                        break;
                    }
                }
                const char* OpStr = "bitcast";
                if (N.sub_pred == "unpack_half2x16") OpStr = "bitcast";
                else if (N.op == cmpbe_op::CAST_F2S) OpStr = "fptosi";
                else if (N.op == cmpbe_op::CAST_F2U) OpStr = "fptoui";
                else if (N.op == cmpbe_op::CAST_S2F) OpStr = "sitofp";
                else if (N.op == cmpbe_op::CAST_U2F) OpStr = "uitofp";
                else if (N.op == cmpbe_op::CAST_F2F) OpStr = (N.bit_width == 16) ? "fptrunc" : "fpext";
                else if (N.op == cmpbe_op::CAST_I2I) {
                    uint32_t SrcBits = 32;
                    if (!N.args.empty()) {
                        Value* SV = getValOrDefault(N.args[0]);
                        if (SV && SV->getType()) {
                            Type* SE = SV->getType()->isVectorTy() ? SV->getType()->getElementType() : SV->getType();
                            if (SE && SE->isIntegerTy()) SrcBits = SE->isIntegerTy(8) ? 8 : (SE->isIntegerTy(16) ? 16 : (SE->isIntegerTy(64) ? 64 : 32));
                        }
                    }
                    OpStr = (N.bit_width < SrcBits) ? "trunc" : (N.is_signed ? "sext" : "zext");
                }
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
                if (!F->ReferenceR55p0 && N.op == cmpbe_op::FCMP && N.sub_pred == "one" && N.args.size() >= 2) {
                    Value* Lhs = getValOrDefault(N.args[0]);
                    Value* Rhs = getValOrDefault(N.args[1]);
                    auto Lt = std::make_unique<Instruction>("fcmp", N.name + ".lt", ResTy);
                    Lt->CmpPredicate = "olt";
                    Lt->FastMathContract = true;
                    Lt->FastMathNSZ = true;
                    Lt->FastMathMaliNNan = true;
                    Lt->addOperand(Lhs);
                    Lt->addOperand(Rhs);
                    Value* LtV = BB->appendInst(std::move(Lt));

                    auto Gt = std::make_unique<Instruction>("fcmp", N.name + ".gt", ResTy);
                    Gt->CmpPredicate = "ogt";
                    Gt->FastMathContract = true;
                    Gt->FastMathNSZ = true;
                    Gt->FastMathMaliNNan = true;
                    Gt->addOperand(Lhs);
                    Gt->addOperand(Rhs);
                    Value* GtV = BB->appendInst(std::move(Gt));

                    auto OrI = std::make_unique<Instruction>("or", N.name, ResTy);
                    OrI->addOperand(LtV);
                    OrI->addOperand(GtV);
                    NodeToVal[N.id] = BB->appendInst(std::move(OrI));
                    break;
                }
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
                if (N.args.size() >= 3) {
                    Value* CondV = getValOrDefault(N.args[0]);
                    if (!CondV->getType() || !CondV->getType()->isVectorTy()) {
                        CondV = getValOrDefault(N.args[0], I1);
                    }
                    Value* TV = getValOrDefault(N.args[1], ResTy);
                    Value* FV = getValOrDefault(N.args[2], ResTy);
                    if (!ctx->reference_r55p0 && N.is_if_convert_select && ResTy->isFloatTy() &&
                        TV && FV && !TV->IsConstant && !FV->IsConstant) {
                        auto asI32 = [&](Value* V, const std::string& Suf, bool PlaceAfterDef) -> Value* {
                            if (auto* BI = dynamic_cast<Instruction*>(V)) {
                                if (BI->OpcodeName == "bitcast" && BI->getNumOperands() >= 1 &&
                                    BI->getOperand(0)->getType() && BI->getOperand(0)->getType()->isIntegerTy(32)) {
                                    return BI->getOperand(0);
                                }
                            }
                            auto BC = std::make_unique<Instruction>("bitcast", N.name + Suf, I32);
                            BC->addOperand(V);
                            if (PlaceAfterDef) {
                                if (auto* DefI = dynamic_cast<Instruction*>(V)) {
                                    if (DefI->Parent == BB) {
                                        for (size_t idx = 0; idx < BB->InstList.size(); ++idx) {
                                            if (BB->InstList[idx].get() == DefI && idx + 1 < BB->InstList.size()) {
                                                return BB->insertBefore(BB->InstList[idx + 1].get(), std::move(BC));
                                            }
                                        }
                                    }
                                }
                            }
                            return BB->appendInst(std::move(BC));
                        };
                        Value* FI32 = asI32(FV, ".f_i32", /*PlaceAfterDef=*/true);
                        Value* TI32 = asI32(TV, ".t_i32", /*PlaceAfterDef=*/false);
                        auto SelI = std::make_unique<Instruction>("select", N.name + ".i32", I32);
                        SelI->addOperand(CondV);
                        SelI->addOperand(TI32);
                        SelI->addOperand(FI32);
                        Value* SelV = BB->appendInst(std::move(SelI));
                        auto OutF = std::make_unique<Instruction>("bitcast", N.name, F32);
                        OutF->addOperand(SelV);
                        NodeToVal[N.id] = BB->appendInst(std::move(OutF));
                        break;
                    }
                    auto I = std::make_unique<Instruction>("select", N.name, ResTy);
                    if (!ctx->reference_r55p0 && !N.is_if_convert_select && ResTy->getScalarType()->isFloatingPointTy()) {
                        I->FastMathNSZ = true;
                        I->FastMathContract = !N.no_contraction;
                        I->FastMathMaliNNan = true;
                    }
                    I->addOperand(CondV);
                    I->addOperand(TV);
                    I->addOperand(FV);
                    NodeToVal[N.id] = BB->appendInst(std::move(I));
                } else {
                    auto I = std::make_unique<Instruction>("select", N.name, ResTy);
                    NodeToVal[N.id] = BB->appendInst(std::move(I));
                }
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
                    // Single-lane extractelement; if extracting a half lane into float (e.g. UnpackHalf2x16),
                    // emit extractelement <N x half> -> half followed by fpext half -> float (matching r54p3).
                    Value* VecV = getValOrDefault(N.args[0]);
                    if (IsR54Compute && VecV && VecV->getType() && !VecV->getType()->isVectorTy()) {
                        NodeToVal[N.id] = VecV;
                        break;
                    }
                    bool NeedFpext = (IsR54Compute && VecV && VecV->getType() && VecV->getType()->isVectorTy() &&
                                      VecV->getType()->getElementType() && VecV->getType()->getElementType()->isHalfTy() &&
                                      ResTy && ResTy->isFloatTy());
                    Type* ExtTy = NeedFpext ? VecV->getType()->getElementType() : ResTy;
                    auto I = std::make_unique<Instruction>("extractelement", NeedFpext ? (N.name + ".h") : N.name, ExtTy);
                    I->addOperand(VecV);
                    int lane = N.swizzle.empty() ? 0 : N.swizzle[0];
                    if (IsR54Compute && lane == 0 && !N.args.empty()) {
                        if (const cmpbe::cmpbe_node* SrcN = ctx->lir.findNode(N.args[0])) {
                            if (SrcN->op == cmpbe_op::TEX_GATHER) lane = 2;
                        }
                    }
                    if (N.args.size() >= 2) {
                        I->addOperand(getValOrDefault(N.args[1], I32));
                    } else {
                        I->addOperand(F->getOrCreateConstInt(lane, I32));
                    }
                    Value* ExtV = nullptr;
                    if (auto* SrcCall = dynamic_cast<Instruction*>(VecV);
                        IsR54Compute && SrcCall && SrcCall->OpcodeName == "call" &&
                        SrcCall->IntrinsicName == "llvm.bifrost.ld.uattr.tex.v4i32") {
                        size_t InsPos = BB->InstList.size();
                        for (size_t k = 0; k < BB->InstList.size(); ++k) {
                            if (BB->InstList[k].get() == SrcCall) { InsPos = k + 1; break; }
                        }
                        ExtV = I.get();
                        BB->InstList.insert(BB->InstList.begin() + static_cast<ptrdiff_t>(InsPos), std::move(I));
                    } else {
                        ExtV = BB->appendInst(std::move(I));
                    }
                    if (NeedFpext) {
                        auto Fp = std::make_unique<Instruction>("fpext", N.name, ResTy);
                        Fp->addOperand(ExtV);
                        NodeToVal[N.id] = BB->appendInst(std::move(Fp));
                    } else {
                        NodeToVal[N.id] = ExtV;
                    }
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
                if (!ctx->reference_r55p0 && ctx->stage == ShaderStage::Vertex && N.sub_pred != "dyn_out") {
                    Type* V3I32 = Type::getVectorTy(I32, 3);
                    Type* V2I32 = Type::getVectorTy(I32, 2);
                    Type* P9V4F32 = Type::getPointerTy(V4F32, /*AddrSpace=*/9);

                    auto AIdx = std::make_unique<Instruction>("call", "out_aidx_" + std::to_string(N.id), I32);
                    AIdx->IntrinsicName = mali::intrinsics::getAttributeIndex(false);
                    AIdx->addOperand(F->getOrCreateConstInt(static_cast<int64_t>(N.byte_offset / 16u), I32));
                    Value* AIdxV = BB->appendInst(std::move(AIdx));

                    auto VId = std::make_unique<Instruction>("call", "out_vid_" + std::to_string(N.id), I32);
                    VId->IntrinsicName = "llvm.bifrost.get.internal.vertex.id.i32";
                    Value* VIdV = BB->appendInst(std::move(VId));

                    auto Lea = std::make_unique<Instruction>("call", "out_lea_" + std::to_string(N.id), V3I32);
                    Lea->IntrinsicName = "llvm.bifrost.lea.attr.v3i32";
                    Lea->ByteOffset = N.byte_offset;
                    Lea->addOperand(VIdV);
                    Lea->addOperand(AIdxV);
                    Lea->addOperand(F->getOrCreateConstInt(0, I32));
                    Lea->addOperand(F->getOrCreateConstInt(0, I32));
                    Value* LeaV = BB->appendInst(std::move(Lea));

                    auto E0 = std::make_unique<Instruction>("extractelement", "out_lo_" + std::to_string(N.id), I32);
                    E0->addOperand(LeaV);
                    E0->addOperand(F->getOrCreateConstInt(0, I32));
                    E0->setMetadataTag("mali.lea.unpack", "1");
                    Value* E0V = BB->appendInst(std::move(E0));

                    auto E1 = std::make_unique<Instruction>("extractelement", "out_hi_" + std::to_string(N.id), I32);
                    E1->addOperand(LeaV);
                    E1->addOperand(F->getOrCreateConstInt(1, I32));
                    E1->setMetadataTag("mali.lea.unpack", "1");
                    Value* E1V = BB->appendInst(std::move(E1));

                    auto P0 = std::make_unique<Instruction>("insertelement", "out_p0_" + std::to_string(N.id), V2I32);
                    P0->addOperand(F->getOrCreateUndef(V2I32));
                    P0->addOperand(E0V);
                    P0->addOperand(F->getOrCreateConstInt(0, I32));
                    P0->setMetadataTag("mali.lea.unpack", "1");
                    Value* P0V = BB->appendInst(std::move(P0));

                    auto P1 = std::make_unique<Instruction>("insertelement", "out_p1_" + std::to_string(N.id), V2I32);
                    P1->addOperand(P0V);
                    P1->addOperand(E1V);
                    P1->addOperand(F->getOrCreateConstInt(1, I32));
                    P1->setMetadataTag("mali.lea.unpack", "1");
                    Value* P1V = BB->appendInst(std::move(P1));

                    auto Bc = std::make_unique<Instruction>("bitcast", "out_i64_" + std::to_string(N.id), I64);
                    Bc->addOperand(P1V);
                    Bc->setMetadataTag("mali.lea.unpack", "1");
                    Value* BcV = BB->appendInst(std::move(Bc));

                    auto Ptr = std::make_unique<Instruction>("inttoptr", "out_ptr_" + std::to_string(N.id), P9V4F32);
                    Ptr->addOperand(BcV);
                    Ptr->setMetadataTag("mali.lea.unpack", "1");
                    Value* PtrV = BB->appendInst(std::move(Ptr));

                    auto E2 = std::make_unique<Instruction>("extractelement", "out_desc_" + std::to_string(N.id), I32);
                    E2->addOperand(LeaV);
                    E2->addOperand(F->getOrCreateConstInt(2, I32));
                    E2->setMetadataTag("mali.lea.unpack", "1");
                    Value* E2V = BB->appendInst(std::move(E2));

                    auto St = std::make_unique<Instruction>("call", "", VoidT);
                    St->IntrinsicName = "llvm.bifrost.st.cvt.v4f32.p9v4f32";
                    St->ByteOffset = N.byte_offset;
                    if (!N.args.empty()) {
                        St->addOperand(getValOrDefault(N.args[0]));
                        if (N.byte_offset == 0) {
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
                            St->setMetadataTag("mali.pos.zw", ZwMode);
                        }
                    }
                    St->addOperand(PtrV);
                    St->addOperand(E2V);
                    BB->appendInst(std::move(St));
                    break;
                }
                if (N.byte_offset > 0 && ctx->stage == ShaderStage::Vertex) {
                    uint64_t OutSlot = (static_cast<uint64_t>(N.sym_id) << 32) | static_cast<uint32_t>(N.byte_offset / 16u);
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
                    uint64_t OutSlot = (static_cast<uint64_t>(N.sym_id) << 32) | static_cast<uint32_t>(N.byte_offset / 16u);
                    OutAttrInBB[OutSlot] = EmittedSt;
                }
                break;
            }
            case cmpbe_op::ST_TILE: {
                uint32_t RtIdx = N.byte_offset / 16u;
                uint32_t LaneIdx = (N.byte_offset % 16u) / 4u;
                const cmpbe_node* BlendSrcNode0 = !N.args.empty() ? ctx->lir.findNode(N.args[0]) : nullptr;
                bool IsScalarLaneR54 = (!ctx->reference_r55p0 && HasDiscardInShader && bbi > 0 && BlendSrcNode0 && BlendSrcNode0->num_components == 1 && LaneIdx < 4);
                if (IsScalarLaneR54 && !RtBlendInBB.count(RtIdx)) {
                    Value* LaneVal = getValOrDefault(N.args[0], F32);
                    Type* V1F32 = Type::getFixedVectorTy(F32, 1);
                    auto Ins1 = std::make_unique<Instruction>("insertelement", "blend.ins." + std::to_string(LaneIdx), V1F32);
                    Ins1->addOperand(F->getOrCreateUndef(V1F32));
                    Ins1->addOperand(LaneVal);
                    Ins1->addOperand(F->getOrCreateConstInt(0, I32));
                    Value* V1P = BB->appendInst(std::move(Ins1));

                    auto Shuf4 = std::make_unique<Instruction>("shufflevector", "blend.widen." + std::to_string(LaneIdx), V4F32);
                    Shuf4->addOperand(V1P);
                    Shuf4->addOperand(F->getOrCreateUndef(V1F32));
                    Shuf4->ShuffleMask = {
                        (LaneIdx == 0) ? 0 : -1,
                        (LaneIdx == 1) ? 0 : -1,
                        (LaneIdx == 2) ? 0 : -1,
                        (LaneIdx == 3) ? 0 : -1
                    };
                    if (!RtBlendWidePartsInBB.count(RtIdx)) {
                        RtBlendWidePartsInBB[RtIdx] = {nullptr, nullptr, nullptr, nullptr};
                    }
                    RtBlendWidePartsInBB[RtIdx][LaneIdx] = BB->appendInst(std::move(Shuf4));
                    auto& Parts = RtBlendWidePartsInBB[RtIdx];
                    if (Parts[0] && Parts[1] && Parts[2] && Parts[3]) {
                        auto M01 = std::make_unique<Instruction>("shufflevector", "blend.m01", V4F32);
                        M01->addOperand(Parts[0]);
                        M01->addOperand(Parts[1]);
                        M01->ShuffleMask = {0, 5, -1, -1};
                        Value* P01 = BB->appendInst(std::move(M01));

                        auto M012 = std::make_unique<Instruction>("shufflevector", "blend.m012", V4F32);
                        M012->addOperand(P01);
                        M012->addOperand(Parts[2]);
                        M012->ShuffleMask = {0, 1, 6, -1};
                        Value* P012 = BB->appendInst(std::move(M012));

                        auto M0123 = std::make_unique<Instruction>("shufflevector", "blend.vec", V4F32);
                        M0123->addOperand(P012);
                        M0123->addOperand(Parts[3]);
                        M0123->ShuffleMask = {0, 1, 2, 7};
                        Value* Packed = BB->appendInst(std::move(M0123));

                        BasicBlock* BlendBB = BB;
                        if (HasDiscardInShader) {
                            auto ExIt = DiscardExitBBMap.find(BB);
                            if (ExIt != DiscardExitBBMap.end()) {
                                BlendBB = ExIt->second;
                            } else {
                                BasicBlock* ExitBB = F->createBasicBlock(BB->getName().str() + "_exit");
                                auto BrExit = std::make_unique<Instruction>("br", "", VoidT);
                                BrExit->addOperand(ExitBB);
                                BB->appendInst(std::move(BrExit));
                                BB->Successors.push_back(ExitBB);
                                ExitBB->Predecessors.push_back(BB);
                                DiscardExitBBMap[BB] = ExitBB;
                                BlendBB = ExitBB;
                            }
                        }
                        if (!FragCoverageInit) {
                            auto Cov = std::make_unique<Instruction>("call", "cov_init", I16);
                            Cov->IntrinsicName = mali::intrinsics::getCumulativeCoverage(ctx->reference_r55p0);
                            FragCoverageInit = BlendBB->appendInst(std::move(Cov));
                        }
                        Value* CoverageAfterAtest = FragCoverageInit;
                        if (HasDiscardInShader || ctx->has_frag_depth_out || ctx->has_sample_mask_out) {
                            auto Atest = std::make_unique<Instruction>("call", "atest_cov", I16);
                            Atest->IntrinsicName = mali::intrinsics::atest(F->ReferenceR55p0);
                            Atest->addOperand(F->getOrCreateConstFloat(0.0, F16));
                            Atest->addOperand(FragCoverageInit);
                            CoverageAfterAtest = BlendBB->appendInst(std::move(Atest));
                        }
                        auto BDesc = std::make_unique<Instruction>("call", "blend_desc", I64);
                        BDesc->IntrinsicName = mali::intrinsics::getInternalBlendDescriptor(ctx->reference_r55p0);
                        BDesc->addOperand(F->getOrCreateConstInt(0, I32));
                        Value* BDescVal = BlendBB->appendInst(std::move(BDesc));

                        auto BI = std::make_unique<Instruction>("call", "", VoidT);
                        BI->IntrinsicName = mali::intrinsics::blend("v4f32", ctx->reference_r55p0);
                        BI->ByteOffset = RtIdx * 16u;
                        BI->addOperand(Packed);
                        BI->addOperand(BDescVal);
                        BI->addOperand(CoverageAfterAtest);
                        RtBlendInBB[RtIdx] = BlendBB->appendInst(std::move(BI));
                    }
                    break;
                }
                auto RtIt = RtBlendInBB.find(RtIdx);
                if (RtIt != RtBlendInBB.end()) {
                    Instruction* ExistingBlend = RtIt->second;
                    if (!N.args.empty()) {
                        Value* LaneVal = getValOrDefault(N.args[0], F32);
                        if (!ctx->reference_r55p0 && LaneIdx < 4) {
                            RtBlendLanesInBB[RtIdx][LaneIdx] = LaneVal;
                            auto& Lanes = RtBlendLanesInBB[RtIdx];
                            if (Lanes[0] && Lanes[1] && Lanes[2] && Lanes[3]) {
                                Value* Packed = nullptr;
                                int NonZeroCount = 0;
                                int NonZeroLane = -1;
                                for (int k = 0; k < 4; ++k) {
                                    bool IsZero = Lanes[k]->IsConstant &&
                                                  ((Lanes[k]->getType() && Lanes[k]->getType()->isFloatingPointTy())
                                                       ? (Lanes[k]->ConstFP == 0.0)
                                                       : (Lanes[k]->ConstInt == 0));
                                    if (!IsZero) {
                                        ++NonZeroCount;
                                        NonZeroLane = k;
                                    }
                                }
                                if (NonZeroCount == 1 && NonZeroLane >= 0) {
                                    if (auto* ExtI = dynamic_cast<Instruction*>(Lanes[NonZeroLane])) {
                                        if (ExtI->OpcodeName == "extractelement" && ExtI->getNumOperands() >= 2 &&
                                            ExtI->getOperand(0) && ExtI->getOperand(0)->getType() &&
                                            ExtI->getOperand(0)->getType()->isVectorTy() &&
                                            ExtI->getOperand(0)->getType()->getNumElements() == 4 &&
                                            ExtI->getOperand(1)->IsConstant) {
                                            int SrcLane = static_cast<int>(ExtI->getOperand(1)->ConstInt);
                                            Value* SrcVec = ExtI->getOperand(0);
                                            auto Widen = std::make_unique<Instruction>("shufflevector", "blend.widen.z", V4F32);
                                            Widen->addOperand(SrcVec);
                                            Widen->addOperand(F->getOrCreateUndef(V4F32));
                                            Widen->ShuffleMask = {-1, -1, -1, -1};
                                            Widen->ShuffleMask[NonZeroLane] = SrcLane;
                                            Value* WidenVal = BB->insertBefore(ExistingBlend, std::move(Widen));

                                            auto Merge = std::make_unique<Instruction>("shufflevector", "blend.vec", V4F32);
                                            Merge->addOperand(mali::subpass_lir2llvm::getOrCreateZeroInitializer(F, V4F32));
                                            Merge->addOperand(WidenVal);
                                            Merge->ShuffleMask = {0, 1, 2, 3};
                                            Merge->ShuffleMask[NonZeroLane] = 4 + NonZeroLane;
                                            Packed = BB->insertBefore(ExistingBlend, std::move(Merge));
                                        }
                                    }
                                }
                                if (!Packed) {
                                // Sink ExistingBlend (and its blend descriptor) to the end of BB
                                // so all 4 lane producers strictly dominate the packed blend vector.
                                auto sinkToEnd = [&](Instruction* Target) {
                                    if (!Target || Target->Parent != BB) return;
                                    for (size_t idx = 0; idx < BB->InstList.size(); ++idx) {
                                        if (BB->InstList[idx].get() == Target) {
                                            auto UP = std::move(BB->InstList[idx]);
                                            BB->InstList.erase(BB->InstList.begin() + static_cast<ptrdiff_t>(idx));
                                            BB->InstList.push_back(std::move(UP));
                                            break;
                                        }
                                    }
                                };
                                if (ExistingBlend->getNumOperands() >= 2) {
                                    if (auto* BDescI = dynamic_cast<Instruction*>(ExistingBlend->getOperand(1))) {
                                        sinkToEnd(BDescI);
                                    }
                                }
                                sinkToEnd(ExistingBlend);

                                Type* V1F32 = Type::getFixedVectorTy(F32, 1);
                                Value* Parts[4] = {nullptr, nullptr, nullptr, nullptr};
                                for (int k = 0; k < 4; ++k) {
                                    // Match r54p3: when a lane is a single-use extractelement from a
                                    // <4 x float> vector (e.g. ld.var), widen directly via shufflevector.
                                    bool DirectVecWiden = false;
                                    if (auto* ExtI = dynamic_cast<Instruction*>(Lanes[k])) {
                                        if (ExtI->OpcodeName == "extractelement" && ExtI->getNumOperands() >= 2 &&
                                            ExtI->getOperand(0) && ExtI->getOperand(0)->getType() &&
                                            ExtI->getOperand(0)->getType()->isVectorTy() &&
                                            ExtI->getOperand(0)->getType()->getNumElements() == 4 &&
                                            ExtI->getOperand(1)->IsConstant && ExtI->users().empty()) {
                                            int SrcLane = static_cast<int>(ExtI->getOperand(1)->ConstInt);
                                            auto Shuf4 = std::make_unique<Instruction>("shufflevector", "blend.widen." + std::to_string(k), V4F32);
                                            Shuf4->addOperand(ExtI->getOperand(0));
                                            Shuf4->addOperand(F->getOrCreateUndef(V4F32));
                                            Shuf4->ShuffleMask = {-1, -1, -1, -1};
                                            Shuf4->ShuffleMask[k] = SrcLane;
                                            Parts[k] = BB->insertBefore(ExistingBlend, std::move(Shuf4));
                                            DirectVecWiden = true;
                                        }
                                    }
                                    if (!DirectVecWiden) {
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
                                Packed = BB->insertBefore(ExistingBlend, std::move(M0123));
                                }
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
                BasicBlock* TermBB = DiscardExitBBMap.count(BB) ? DiscardExitBBMap[BB] : BB;
                auto I = std::make_unique<Instruction>("br", "", VoidT);
                if (LabelToBB.count(N.target_bb)) {
                    BasicBlock* Dest = LabelToBB[N.target_bb];
                    I->addOperand(Dest);
                    TermBB->Successors.push_back(Dest);
                    Dest->Predecessors.push_back(TermBB);
                }
                TermBB->appendInst(std::move(I));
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
            case cmpbe_op::ALLOCA: {
                Type* P0I8 = Type::getPointerTy(Type::getInt8Ty(Ctx), /*AddrSpace=*/0);
                auto Al = std::make_unique<Instruction>("alloca", N.name, P0I8);
                Al->ByteOffset = N.byte_offset;
                NodeToVal[N.id] = BB->appendInst(std::move(Al));
                break;
            }
            case cmpbe_op::STORE_VAR: {
                if (N.args.size() >= 2) {
                    Type* P0I8 = Type::getPointerTy(Type::getInt8Ty(Ctx), /*AddrSpace=*/0);
                    Value* BasePtr = getValOrDefault(N.args[0], P0I8);
                    Value* Val = getValOrDefault(N.args[1], F32);
                    Value* ByteOff = F->getOrCreateConstInt(N.byte_offset, I32);
                    if (N.args.size() >= 3 && N.args[2] != 0) {
                        Value* DynIdx = getValOrDefault(N.args[2], I32);
                        auto Shl = std::make_unique<Instruction>("shl", N.name + ".shl", I32);
                        Shl->addOperand(DynIdx);
                        Shl->addOperand(F->getOrCreateConstInt(2, I32));
                        Value* DynOff = BB->appendInst(std::move(Shl));
                        if (N.byte_offset != 0) {
                            auto Add = std::make_unique<Instruction>("add", N.name + ".off", I32);
                            Add->addOperand(DynOff);
                            Add->addOperand(ByteOff);
                            ByteOff = BB->appendInst(std::move(Add));
                        } else {
                            ByteOff = DynOff;
                        }
                    }
                    auto Gep = std::make_unique<Instruction>("getelementptr", N.name + ".gep", P0I8);
                    Gep->addOperand(BasePtr);
                    Gep->addOperand(ByteOff);
                    Value* GepVal = BB->appendInst(std::move(Gep));
                    Type* ValTy = Val && Val->getType() ? Val->getType() : F32;
                    Type* TypedPtr = Type::getPointerTy(ValTy, /*AddrSpace=*/0);
                    auto Bc = std::make_unique<Instruction>("bitcast", N.name + ".ptr", TypedPtr);
                    Bc->addOperand(GepVal);
                    Value* PtrVal = BB->appendInst(std::move(Bc));
                    auto St = std::make_unique<Instruction>("store", "", VoidT);
                    St->addOperand(Val);
                    St->addOperand(PtrVal);
                    BB->appendInst(std::move(St));
                }
                break;
            }
            case cmpbe_op::LOAD_VAR: {
                if (!N.args.empty()) {
                    Type* P0I8 = Type::getPointerTy(Type::getInt8Ty(Ctx), /*AddrSpace=*/0);
                    Value* BasePtr = getValOrDefault(N.args[0], P0I8);
                    Value* ByteOff = F->getOrCreateConstInt(N.byte_offset, I32);
                    if (N.args.size() >= 2 && N.args[1] != 0) {
                        Value* DynIdx = getValOrDefault(N.args[1], I32);
                        auto Shl = std::make_unique<Instruction>("shl", N.name + ".shl", I32);
                        Shl->addOperand(DynIdx);
                        Shl->addOperand(F->getOrCreateConstInt(2, I32));
                        Value* DynOff = BB->appendInst(std::move(Shl));
                        if (N.byte_offset != 0) {
                            auto Add = std::make_unique<Instruction>("add", N.name + ".off", I32);
                            Add->addOperand(DynOff);
                            Add->addOperand(ByteOff);
                            ByteOff = BB->appendInst(std::move(Add));
                        } else {
                            ByteOff = DynOff;
                        }
                    }
                    auto Gep = std::make_unique<Instruction>("getelementptr", N.name + ".gep", P0I8);
                    Gep->addOperand(BasePtr);
                    Gep->addOperand(ByteOff);
                    Value* GepVal = BB->appendInst(std::move(Gep));
                    Type* TypedPtr = Type::getPointerTy(ResTy, /*AddrSpace=*/0);
                    auto Bc = std::make_unique<Instruction>("bitcast", N.name + ".ptr", TypedPtr);
                    Bc->addOperand(GepVal);
                    Value* PtrVal = BB->appendInst(std::move(Bc));
                    auto Ld = std::make_unique<Instruction>("load", N.name, ResTy);
                    Ld->addOperand(PtrVal);
                    NodeToVal[N.id] = BB->appendInst(std::move(Ld));
                }
                break;
            }
            case cmpbe_op::RET: {
                BasicBlock* RetBB = BB;
                if (!BB->InstList.empty() && BB->InstList.back()->OpcodeName == "br" &&
                    BB->Successors.size() == 1 && BB->Successors[0]->InstList.size() >= 1 &&
                    BB->Successors[0]->InstList.back()->OpcodeName != "ret") {
                    RetBB = BB->Successors[0];
                }
                auto I = std::make_unique<Instruction>("ret", "", VoidT);
                RetBB->appendInst(std::move(I));
                break;
            }
            default:
                break;
            }
        }
    }

    // Populate deferred PHI operands now that all blocks' NodeToVal entries exist
    if (!ctx->reference_r55p0) {
        if (!IsR54Compute) mali::subpass_lir2llvm::sinkSingleUseExtracts(F);

        // 1) Sink entry-block ld.var groups whose extracted lanes are only used in later blocks
        //    to just before the first discard (matching r54p3 lir2llvm demand placement).
        if (F->Blocks.size() > LirBlockOffset) {
            BasicBlock* EntryBB = F->Blocks[LirBlockOffset].get();
            Instruction* FirstDiscard = nullptr;
            for (const auto& Inst : EntryBB->InstList) {
                if (Inst->OpcodeName == "call" && mali::intrinsics::isDiscard(Inst->IntrinsicName)) {
                    FirstDiscard = Inst.get();
                    break;
                }
            }
            if (FirstDiscard) {
                std::vector<Instruction*> ToSink;
                for (size_t idx = 0; idx < EntryBB->InstList.size(); ++idx) {
                    Instruction* I = EntryBB->InstList[idx].get();
                    if (I == FirstDiscard) break;
                    if (I->OpcodeName == "call" && mali::intrinsics::isLdVar(I->IntrinsicName) && idx > 5) {
                        bool UsedInEntry = false;
                        std::vector<Instruction*> ExtInEntry;
                        for (Instruction* U : I->users()) {
                            if (U->Parent == EntryBB) {
                                if (U->OpcodeName == "extractelement") {
                                    ExtInEntry.push_back(U);
                                    for (Instruction* EU : U->users()) {
                                        if (EU->Parent == EntryBB) UsedInEntry = true;
                                    }
                                } else {
                                    UsedInEntry = true;
                                }
                            }
                        }
                        if (!UsedInEntry) {
                            if (I->getNumOperands() >= 3) {
                                if (auto* AttrI = dynamic_cast<Instruction*>(I->getOperand(2))) {
                                    if (AttrI->Parent == EntryBB && AttrI->users().size() == 1) ToSink.push_back(AttrI);
                                }
                            }
                            if (I->getNumOperands() >= 2) {
                                if (auto* BaryI = dynamic_cast<Instruction*>(I->getOperand(1))) {
                                    if (BaryI->Parent == EntryBB && BaryI->users().size() == 1) ToSink.push_back(BaryI);
                                }
                            }
                            ToSink.push_back(I);
                            for (Instruction* ExtI : ExtInEntry) ToSink.push_back(ExtI);
                        }
                    }
                }
                for (Instruction* Mv : ToSink) {
                    for (size_t k = 0; k < EntryBB->InstList.size(); ++k) {
                        if (EntryBB->InstList[k].get() == Mv) {
                            auto Ptr = std::move(EntryBB->InstList[k]);
                            EntryBB->InstList.erase(EntryBB->InstList.begin() + static_cast<ptrdiff_t>(k));
                            EntryBB->insertBefore(FirstDiscard, std::move(Ptr));
                            break;
                        }
                    }
                }
            }

            // 2) Hoist ld.uniform directly before recip.fast when immediately followed by fcmp using both
            //    (allowing an optional `fmul(recip.fast, 1.0)` between recip.fast and ld.uniform).
            for (size_t idx = 0; idx + 2 < EntryBB->InstList.size(); ++idx) {
                Instruction* Recip = EntryBB->InstList[idx].get();
                if (Recip->OpcodeName != "call" ||
                    Recip->IntrinsicName.find("recip.fast") == std::string::npos) continue;
                Instruction* Next = EntryBB->InstList[idx + 1].get();
                if (idx + 3 < EntryBB->InstList.size() && Next->OpcodeName == "fmul" &&
                    Next->getNumOperands() >= 2 && Next->getOperand(0) == Recip &&
                    Next->getOperand(1) && Next->getOperand(1)->IsConstant &&
                    std::abs(Next->getOperand(1)->ConstFP - 1.0) < 1e-7) {
                    Instruction* LdU = EntryBB->InstList[idx + 2].get();
                    Instruction* Cmp = EntryBB->InstList[idx + 3].get();
                    if (LdU->OpcodeName == "call" &&
                        mali::intrinsics::isLdUniform(LdU->IntrinsicName) &&
                        Cmp->OpcodeName == "fcmp" && Cmp->getNumOperands() >= 2 &&
                        Cmp->getOperand(0) == Next && Cmp->getOperand(1) == LdU) {
                        auto LdUPtr = std::move(EntryBB->InstList[idx + 2]);
                        EntryBB->InstList.erase(EntryBB->InstList.begin() + static_cast<ptrdiff_t>(idx + 2));
                        EntryBB->InstList.insert(EntryBB->InstList.begin() + static_cast<ptrdiff_t>(idx), std::move(LdUPtr));
                        continue;
                    }
                }
                Instruction* LdU = Next;
                Instruction* Cmp = EntryBB->InstList[idx + 2].get();
                if (LdU->OpcodeName == "call" &&
                    mali::intrinsics::isLdUniform(LdU->IntrinsicName) &&
                    Cmp->OpcodeName == "fcmp" && Cmp->getNumOperands() >= 2 &&
                    Cmp->getOperand(0) == Recip && Cmp->getOperand(1) == LdU) {
                    std::swap(EntryBB->InstList[idx], EntryBB->InstList[idx + 1]);
                }
            }
        }

        // 2b) Demand-driven ordering in blocks ending in a 4-lane scalar blend pack:
        //     r54p3 lir2llvm emits each blend channel's local def-chain in lane order (0, 1, 2, 3),
        //     visiting FMA's lane-0 addend before its lane-1 multiplicand when both are local selects.
        for (size_t bidx = LirBlockOffset + 1; HasDiscardInShader && bidx < F->Blocks.size(); ++bidx) {
            BasicBlock* BB = F->Blocks[bidx].get();
            Instruction* BlendVec = nullptr;
            for (const auto& Inst : BB->InstList) {
                if (Inst->OpcodeName == "shufflevector" && Inst->getName() == "blend.vec") {
                    BlendVec = Inst.get();
                    break;
                }
            }
            if (!BlendVec) continue;
            // Collect PHIs and terminators/m01/m012/blend.vec; reorder non-PHI, non-term body by DFS from blend.widen.0..3.
            std::vector<Instruction*> WidenRoots;
            for (int k = 0; k < 4; ++k) {
                std::string Nm = "blend.widen." + std::to_string(k);
                for (const auto& Inst : BB->InstList) {
                    if (Inst->getName() == Nm) {
                        WidenRoots.push_back(Inst.get());
                        break;
                    }
                }
            }
            if (WidenRoots.size() != 4) continue;
            bool HasLocalRgbProducer = false;
            for (int k = 0; k < 3; ++k) {
                Instruction* W = WidenRoots[k];
                if (W->getNumOperands() >= 1) {
                    if (auto* Ins = dynamic_cast<Instruction*>(W->getOperand(0))) {
                        if (Ins->getNumOperands() >= 2) {
                            if (auto* Prod = dynamic_cast<Instruction*>(Ins->getOperand(1))) {
                                if (Prod->Parent == BB) {
                                    HasLocalRgbProducer = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            if (!HasLocalRgbProducer) continue;

            std::unordered_map<Instruction*, size_t> OrigPos;
            for (size_t idx = 0; idx < BB->InstList.size(); ++idx) {
                OrigPos[BB->InstList[idx].get()] = idx;
            }
            std::unordered_set<Instruction*> Visited;
            std::vector<Instruction*> Ordered;
            // Keep all PHIs first in original order.
            for (const auto& Inst : BB->InstList) {
                if (Inst->OpcodeName == "phi") {
                    Visited.insert(Inst.get());
                    Ordered.push_back(Inst.get());
                }
            }
            std::function<void(Instruction*)> dfs = [&](Instruction* I) {
                if (!I || I->Parent != BB || !Visited.insert(I).second) return;
                // Visit operands in canonical r54p3 order; for FMA(a, b, c) visit a, c, b if c is lane0 and b is lane1.
                std::vector<size_t> OpOrder;
                for (size_t oi = 0; oi < I->getNumOperands(); ++oi) OpOrder.push_back(oi);
                if (I->OpcodeName == "call" && I->IntrinsicName.find("llvm.fma") != std::string::npos && OpOrder.size() == 3) {
                    auto getExtractLane = [](Value* V) -> int {
                        if (auto* SI = dynamic_cast<Instruction*>(V)) {
                            if (SI->OpcodeName == "select" && SI->getNumOperands() >= 2) V = SI->getOperand(1);
                        }
                        if (auto* EI = dynamic_cast<Instruction*>(V)) {
                            if (EI->OpcodeName == "extractelement" && EI->getNumOperands() >= 2 && EI->getOperand(1)->IsConstant)
                                return static_cast<int>(EI->getOperand(1)->ConstInt);
                        }
                        return -1;
                    };
                    int L1 = getExtractLane(I->getOperand(1));
                    int L2 = getExtractLane(I->getOperand(2));
                    if (L2 >= 0 && L1 >= 0 && L2 < L1) {
                        OpOrder = {0, 2, 1};
                    }
                }
                for (size_t oi : OpOrder) {
                    if (auto* OpI = dynamic_cast<Instruction*>(I->getOperand(oi))) {
                        if (OpI->Parent == BB && OpI->OpcodeName != "phi") {
                            dfs(OpI);
                        }
                    }
                }
                Ordered.push_back(I);
            };
            for (Instruction* WR : WidenRoots) dfs(WR);
            // Append remaining instructions (blend.m01, blend.m012, blend.vec, br/ret, etc.) in original order.
            for (const auto& Inst : BB->InstList) {
                if (!Visited.count(Inst.get())) {
                    Ordered.push_back(Inst.get());
                }
            }
            if (Ordered.size() == BB->InstList.size()) {
                std::unordered_map<Instruction*, std::unique_ptr<Instruction>> Owned;
                for (auto& UP : BB->InstList) {
                    Instruction* Raw = UP.get();
                    Owned[Raw] = std::move(UP);
                }
                BB->InstList.clear();
                for (Instruction* Raw : Ordered) {
                    BB->InstList.push_back(std::move(Owned[Raw]));
                }
            }
        }

        // Populate DeferredPhis before empty-else folding so PhiIncoming blocks can be retargeted
        for (const auto& DP : DeferredPhis) {
            for (uint32_t A : DP.Args) {
                DP.PhiInst->addOperand(getValOrDefault(A, DP.ResTy));
            }
            for (const auto& inc : DP.Incomings) {
                BasicBlock* PredBB = LabelToBB.count(inc.first) ? LabelToBB[inc.first] : DP.ParentBB;
                DP.PhiInst->PhiIncoming.push_back({PredBB, getValOrDefault(inc.second, DP.ResTy)});
            }
        }
        DeferredPhis.clear();
        mali::subpass_lir2llvm::runR54FragmentPostLowerCleanup(F, ctx, LirBlockOffset, HasDiscardInShader);

        // Fold empty else-block (single unconditional br %merge) directly into condbr -> %merge
        if (IsR54Compute) {
            for (size_t bi = 0; bi < F->Blocks.size(); ++bi) {
                BasicBlock* Hdr = F->Blocks[bi].get();
                if (Hdr->InstList.empty()) continue;
                Instruction* Term = Hdr->InstList.back().get();
                if (Term->OpcodeName != "condbr" || Term->getNumOperands() < 3) continue;
                auto* ThenBB = dynamic_cast<BasicBlock*>(Term->getOperand(1));
                auto* ElseBB = dynamic_cast<BasicBlock*>(Term->getOperand(2));
                if (!ThenBB || !ElseBB || ThenBB == ElseBB) continue;
                if (ElseBB->InstList.size() == 1 && ElseBB->InstList[0]->OpcodeName == "br" &&
                    ElseBB->Successors.size() == 1) {
                    BasicBlock* MergeBB = ElseBB->Successors[0];
                    if (ThenBB->Successors.size() == 1 && ThenBB->Successors[0] == MergeBB) {
                        Term->setOperand(2, MergeBB);
                        for (auto& S : Hdr->Successors) if (S == ElseBB) S = MergeBB;
                        for (auto& Inst : MergeBB->InstList) {
                            if (Inst->OpcodeName == "phi") {
                                for (auto& Inc : Inst->PhiIncoming) {
                                    if (Inc.first == ElseBB) Inc.first = Hdr;
                                }
                            }
                        }
                        for (auto it = F->Blocks.begin(); it != F->Blocks.end(); ++it) {
                            if (it->get() == ElseBB) { F->Blocks.erase(it); break; }
                        }
                        break;
                    }
                }
            }
        }

        // 3) Triangle-branch block layout: for condbr i1 %c, %then, %merge where %then -> br %merge,
        //    place %merge (and any dedicated exit block) before %then (matching r54p3 lir2llvm).
        for (size_t bi = 0; bi < F->Blocks.size(); ++bi) {
            BasicBlock* Hdr = F->Blocks[bi].get();
            if (Hdr->InstList.empty()) continue;
            Instruction* Term = Hdr->InstList.back().get();
            if (Term->OpcodeName != "condbr" || Term->getNumOperands() < 3) continue;
            auto* ThenBB = dynamic_cast<BasicBlock*>(Term->getOperand(1));
            auto* MergeBB = dynamic_cast<BasicBlock*>(Term->getOperand(2));
            if (!ThenBB || !MergeBB || ThenBB == MergeBB) continue;
            if (ThenBB->InstList.empty() || ThenBB->InstList.back()->OpcodeName != "br" ||
                ThenBB->Successors.size() != 1 || ThenBB->Successors[0] != MergeBB) {
                continue;
            }
            size_t ThenIdx = F->Blocks.size(), MergeIdx = F->Blocks.size();
            for (size_t k = 0; k < F->Blocks.size(); ++k) {
                if (F->Blocks[k].get() == ThenBB) ThenIdx = k;
                if (F->Blocks[k].get() == MergeBB) MergeIdx = k;
            }
            if (ThenIdx < MergeIdx && MergeIdx < F->Blocks.size()) {
                auto ThenPtr = std::move(F->Blocks[ThenIdx]);
                F->Blocks.erase(F->Blocks.begin() + static_cast<ptrdiff_t>(ThenIdx));
                F->Blocks.push_back(std::move(ThenPtr));
                break;
            }
        }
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
    pass_normalize_before_llvm(pm_ctx);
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
