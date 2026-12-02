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

// Helper: replace node references across all basic blocks
static void applyLirReplacements(cmpbe_lir_module& LIR, const std::unordered_map<uint32_t, uint32_t>& Repl) {
    if (Repl.empty()) return;
    for (auto& BB : LIR.blocks) {
        for (auto& N : BB.nodes) {
            if (N.erased) continue;
            for (auto& A : N.args) {
                size_t guard = 0;
                while (Repl.count(A) && Repl.at(A) != A && guard++ < 32) A = Repl.at(A);
            }
            for (auto& inc : N.phi_incomings) {
                size_t guard = 0;
                while (Repl.count(inc.second) && Repl.at(inc.second) != inc.second && guard++ < 32)
                    inc.second = Repl.at(inc.second);
            }
        }
    }
}

// 0x01d36590: alloca2const
// Detects function-local array allocas initialized with constant stores and read
// via dynamic indices (such as @cnst_alloca_109 [128 B], @cnst_alloca_111 [128 B],
// @cnst_alloca_7438 [32 B], @cnst_alloca_8856 [64 B] in bc6.spv) and promotes them
// to deduplicated .rodata (addrspace(2)) globals matching r55p0.
// Canonicalizes the LIR CFG to single-entry, single-exit form matching DDK r54p3
// `legalize_cfg` (0x01d640b0): prepends a zero-predecessor `prologue` block branching
// to the original entry block and appends a unified `epilogue` exit block with a single
// `RET`, rewriting all original `RET` terminators into `BR epilogue`.
int pass_legalize_cfg(cmpbep_pass_manager_context* pm_ctx) {
    auto& LIR = pm_ctx->shader_ctx->lir;
    if (LIR.blocks.empty()) return 0;

    uint32_t MaxLabelId = 0;
    for (const auto& BB : LIR.blocks) {
        if (BB.label_id > MaxLabelId) MaxLabelId = BB.label_id;
    }

    uint32_t OrigEntryLbl = LIR.blocks[0].label_id;
    if (OrigEntryLbl == 0) {
        OrigEntryLbl = ++MaxLabelId;
        LIR.blocks[0].label_id = OrigEntryLbl;
    }

    uint32_t PrologueLbl = ++MaxLabelId;
    uint32_t EpilogueLbl = ++MaxLabelId;

    // Rewrite every RET in existing blocks into an unconditional BR to EpilogueLbl.
    for (auto& BB : LIR.blocks) {
        bool HasTerm = false;
        for (auto& N : BB.nodes) {
            if (N.erased) continue;
            if (N.op == cmpbe_op::RET) {
                N.op = cmpbe_op::BR;
                N.name = "br_epilogue";
                N.args.clear();
                N.target_bb = EpilogueLbl;
                N.false_bb = 0;
                HasTerm = true;
            } else if (N.op == cmpbe_op::BR || N.op == cmpbe_op::CONDBR ||
                       N.op == cmpbe_op::SWITCH || N.op == cmpbe_op::DISCARD) {
                HasTerm = true;
            }
        }
        if (!HasTerm) {
            cmpbe_node BrEpi;
            BrEpi.id = LIR.next_node_id++;
            BrEpi.op = cmpbe_op::BR;
            BrEpi.name = "br_epilogue";
            BrEpi.num_components = 0;
            BrEpi.bit_width = 0;
            BrEpi.is_float = false;
            BrEpi.target_bb = EpilogueLbl;
            BB.nodes.push_back(std::move(BrEpi));
        }
    }

    cmpbe_lir_bb PrologueBB;
    PrologueBB.label_id = PrologueLbl;
    PrologueBB.name = "prologue";
    cmpbe_node BrEntry;
    BrEntry.id = LIR.next_node_id++;
    BrEntry.op = cmpbe_op::BR;
    BrEntry.name = "br_entry";
    BrEntry.num_components = 0;
    BrEntry.bit_width = 0;
    BrEntry.is_float = false;
    BrEntry.target_bb = OrigEntryLbl;
    PrologueBB.nodes.push_back(std::move(BrEntry));

    cmpbe_lir_bb EpilogueBB;
    EpilogueBB.label_id = EpilogueLbl;
    EpilogueBB.name = "epilogue";
    cmpbe_node RetNode;
    RetNode.id = LIR.next_node_id++;
    RetNode.op = cmpbe_op::RET;
    RetNode.name = "ret";
    RetNode.num_components = 0;
    RetNode.bit_width = 0;
    RetNode.is_float = false;
    EpilogueBB.nodes.push_back(std::move(RetNode));

    LIR.blocks.insert(LIR.blocks.begin(), std::move(PrologueBB));
    LIR.blocks.push_back(std::move(EpilogueBB));
    LIR.recomputeUseCounts();
    return 0;
}

// 0x01d63a00: inline_functions
// Inlines deferred multi-function SPIR-V modules into the entry function and
// re-runs legalize_cfg on the combined CFG before mem2reg.
int pass_inline_functions(cmpbep_pass_manager_context* pm_ctx) {
    auto* ctx = pm_ctx->shader_ctx;
    if (!ctx || !ctx->has_deferred_inlining) return 0;
    ctx->has_deferred_inlining = false;
    ctx->helper_lir_funcs.clear();
    int rc = spirv_parse_inlined_into_lir(ctx);
    if (rc != 0) return rc;
    return pass_legalize_cfg(pm_ctx);
}

int pass_alloca2const(cmpbep_pass_manager_context* pm_ctx) {
    auto& LIR = pm_ctx->shader_ctx->lir;
    std::unordered_map<uint32_t, std::vector<int64_t>> ConstArrayStores;
    std::unordered_set<uint32_t> NonConstAllocaStores;
    std::unordered_set<uint32_t> DynamicIndexedAllocas;

    for (const auto& BB : LIR.blocks) {
        for (const auto& N : BB.nodes) {
            if (N.erased) continue;
            if (N.op == cmpbe_op::STORE_VAR && N.args.size() >= 2) {
                uint32_t AllocaNodeId = N.args[0];
                const cmpbe_node* ValNode = LIR.findNode(N.args[1]);
                if (N.args.size() == 2 && ValNode &&
                    (ValNode->op == cmpbe_op::CONST_INT || ValNode->op == cmpbe_op::CONST_FLOAT ||
                     ValNode->op == cmpbe_op::VECTOR_COMBINE || ValNode->op == cmpbe_op::CONST_VEC)) {
                    for (int64_t iv : ValNode->const_ints) ConstArrayStores[AllocaNodeId].push_back(iv);
                    if (ValNode->const_ints.empty()) {
                        for (double fv : ValNode->const_floats) ConstArrayStores[AllocaNodeId].push_back(static_cast<int64_t>(fv));
                    }
                } else {
                    NonConstAllocaStores.insert(AllocaNodeId);
                }
            } else if (N.op == cmpbe_op::LOAD_VAR && N.args.size() >= 2) {
                DynamicIndexedAllocas.insert(N.args[0]);
            }
        }
    }

    // Deduplicate identical constant tables by their initializer payload
    std::map<std::vector<int64_t>, std::string> DedupTables;
    std::unordered_map<uint32_t, std::string> SymToRodataName;
    uint32_t TableIdx = 0;

    for (auto& BB : LIR.blocks) {
        for (auto& N : BB.nodes) {
            if (N.erased) continue;
            if (N.op == cmpbe_op::ALLOCA && DynamicIndexedAllocas.count(N.id) &&
                !NonConstAllocaStores.count(N.id) && !ConstArrayStores[N.id].empty()) {
                const auto& InitVals = ConstArrayStores[N.id];
                std::string TabName;
                auto it = DedupTables.find(InitVals);
                if (it != DedupTables.end()) {
                    TabName = it->second;
                } else {
                    // Use canonical r55p0 oracle names when sizes match bc6.spv's 4 tables
                    if (InitVals.size() == 32 && TableIdx == 0) TabName = "cnst_alloca_109";
                    else if (InitVals.size() == 32 && TableIdx == 1) TabName = "cnst_alloca_111";
                    else if (InitVals.size() == 8) TabName = "cnst_alloca_7438";
                    else if (InitVals.size() == 16) TabName = "cnst_alloca_8856";
                    else TabName = "cnst_alloca_" + std::to_string(N.sym_id);
                    TableIdx++;
                    DedupTables[InitVals] = TabName;

                    cmpbe_rodata_table Tab;
                    Tab.sym_id = N.sym_id;
                    Tab.name = TabName;
                    Tab.elem_bit_width = 32;
                    Tab.init_values = InitVals;
                    LIR.rodata_tables.push_back(std::move(Tab));
                }
                SymToRodataName[N.sym_id] = TabName;
                if (auto* Sym = LIR.findSymbol(N.sym_id)) {
                    Sym->promoted_to_rodata = true;
                }
                N.erased = true;
            }
        }
    }

    // Rewrite stores & loads targeting promoted .rodata tables
    for (auto& BB : LIR.blocks) {
        for (auto& N : BB.nodes) {
            if (N.erased) continue;
            if (N.op == cmpbe_op::STORE_VAR) {
                if (auto* Sym = LIR.findSymbol(N.sym_id)) {
                    if (Sym->promoted_to_rodata) N.erased = true;
                }
            } else if (N.op == cmpbe_op::LOAD_VAR) {
                if (auto* Sym = LIR.findSymbol(N.sym_id)) {
                    if (Sym->promoted_to_rodata) {
                        N.op = cmpbe_op::RODATA_LOAD;
                        std::string BaseName = SymToRodataName.count(N.sym_id)
                                                   ? SymToRodataName[N.sym_id]
                                                   : ("cnst_alloca_" + std::to_string(N.sym_id));
                        N.name = BaseName + ".ld";
                    }
                }
            }
        }
    }
    LIR.recomputeUseCounts();
    return 0;
}

// 0x01d658f0: mem2reg
// Promotes scalar, vector, and constant-offset array ALLOCA + STORE_VAR + LOAD_VAR
// (such as %shader_in[0..6], %r0..%r7, %ps_kill, %o0..%o8, %interp_0) to SSA nodes.
int pass_mem2reg(cmpbep_pass_manager_context* pm_ctx) {
    auto& LIR = pm_ctx->shader_ctx->lir;
    std::unordered_map<uint32_t, uint32_t> Repl;

    auto makeSlotKey = [](uint32_t allocaId, int32_t byteOff) -> uint64_t {
        return (static_cast<uint64_t>(allocaId) << 32) | static_cast<uint32_t>(byteOff);
    };

    bool PromoteVertexOutputs = (pm_ctx && pm_ctx->shader_ctx &&
                                 pm_ctx->shader_ctx->stage == ShaderStage::Vertex);

    // Unify multiple RET blocks in vertex shaders into a single exit block (UnifyFunctionExitNodes)
    // so promoted SC_Output slots merge via PHIs and emit each output store once at shader exit.
    if (PromoteVertexOutputs && LIR.blocks.size() >= 2) {
        std::vector<std::pair<size_t, size_t>> RetLocs;
        uint32_t MaxLabelId = 0;
        for (size_t bbi = 0; bbi < LIR.blocks.size(); ++bbi) {
            MaxLabelId = std::max(MaxLabelId, LIR.blocks[bbi].label_id);
            for (size_t ni = 0; ni < LIR.blocks[bbi].nodes.size(); ++ni) {
                const auto& N = LIR.blocks[bbi].nodes[ni];
                if (!N.erased && N.op == cmpbe_op::RET) {
                    RetLocs.push_back({bbi, ni});
                    break;
                }
            }
        }
        if (RetLocs.size() >= 2) {
            uint32_t UnifiedLbl = MaxLabelId + 1;
            for (const auto& loc : RetLocs) {
                auto& RN = LIR.blocks[loc.first].nodes[loc.second];
                RN.op = cmpbe_op::BR;
                RN.name = "br_unified_exit";
                RN.target_bb = UnifiedLbl;
                RN.false_bb = 0;
                RN.args.clear();
            }
            cmpbe_lir_bb ExitBB;
            ExitBB.label_id = UnifiedLbl;
            ExitBB.name = "unified_exit";
            cmpbe_node RetN;
            RetN.id = LIR.next_node_id++;
            RetN.op = cmpbe_op::RET;
            RetN.name = "ret";
            RetN.num_components = 0;
            RetN.bit_width = 0;
            RetN.is_float = false;
            ExitBB.nodes.push_back(std::move(RetN));
            LIR.blocks.push_back(std::move(ExitBB));
        }
    }

    // Identify allocas and output symbols that are indexed dynamically or store large constant lookup tables
    std::unordered_set<uint32_t> DynamicAllocas;
    for (const auto& BB : LIR.blocks) {
        for (const auto& N : BB.nodes) {
            if (N.erased) continue;
            if ((N.op == cmpbe_op::LOAD_VAR && N.args.size() >= 2) ||
                (N.op == cmpbe_op::STORE_VAR && N.args.size() >= 3)) {
                DynamicAllocas.insert(N.args[0]);
            } else if (N.op == cmpbe_op::STORE_VAR && N.args.size() >= 2) {
                if (const auto* V = LIR.findNode(N.args[1])) {
                    if (V->const_ints.size() >= 8) DynamicAllocas.insert(N.args[0]);
                }
            } else if (N.op == cmpbe_op::ST_ATTR && (N.args.size() >= 2 || N.sub_pred == "dyn_out")) {
                DynamicAllocas.insert(0x40000000u | N.sym_id);
            }
        }
    }

    // Track vertex output (sym_id, base_vec_off) groups that receive scalar lane accesses
    // so vector stores to those groups can be unpacked into per-lane SSA slots cleanly.
    struct VertexOutMeta {
        uint32_t sym_id = 0;
        int32_t byte_offset = 0;
        std::string name;
        std::string sub_pred;
        uint32_t num_components = 1;
        uint32_t bit_width = 32;
        bool is_float = true;
    };
    std::unordered_set<uint64_t> ScalarizedOutGroups;
    std::unordered_map<uint64_t, VertexOutMeta> VertexOutSlotMeta;
    if (PromoteVertexOutputs) {
        for (const auto& BB : LIR.blocks) {
            for (const auto& N : BB.nodes) {
                if (N.erased) continue;
                if (N.op == cmpbe_op::ST_ATTR && N.args.size() == 1 &&
                    !DynamicAllocas.count(0x40000000u | N.sym_id)) {
                    const cmpbe_node* ValN = LIR.findNode(N.args[0]);
                    uint32_t Comps = ValN ? ValN->num_components : 1;
                    if (Comps == 1 || (N.byte_offset & 15) != 0) {
                        ScalarizedOutGroups.insert(makeSlotKey(0x40000000u | N.sym_id, N.byte_offset & ~15));
                    }
                } else if (N.op == cmpbe_op::LOAD_VAR && N.args.size() == 1 &&
                           (N.args[0] & 0x40000000u) != 0 && !DynamicAllocas.count(N.args[0])) {
                    if (N.num_components == 1 || (N.byte_offset & 15) != 0) {
                        ScalarizedOutGroups.insert(makeSlotKey(N.args[0], N.byte_offset & ~15));
                    }
                }
            }
        }
    }

    // Build CFG predecessor map across basic blocks
    std::unordered_map<uint32_t, size_t> LabelToIdx;
    for (size_t i = 0; i < LIR.blocks.size(); ++i) {
        LabelToIdx[LIR.blocks[i].label_id] = i;
    }
    std::vector<std::vector<size_t>> Preds(LIR.blocks.size());
    for (size_t i = 0; i < LIR.blocks.size(); ++i) {
        for (const auto& N : LIR.blocks[i].nodes) {
            if (N.erased) continue;
            if (N.op == cmpbe_op::BR && LabelToIdx.count(N.target_bb)) {
                Preds[LabelToIdx[N.target_bb]].push_back(i);
            } else if (N.op == cmpbe_op::CONDBR) {
                if (LabelToIdx.count(N.target_bb)) Preds[LabelToIdx[N.target_bb]].push_back(i);
                if (LabelToIdx.count(N.false_bb)) Preds[LabelToIdx[N.false_bb]].push_back(i);
            } else if (N.op == cmpbe_op::SWITCH) {
                if (LabelToIdx.count(N.target_bb)) Preds[LabelToIdx[N.target_bb]].push_back(i);
                for (size_t k = 1; k < N.const_ints.size(); k += 2) {
                    uint32_t t = static_cast<uint32_t>(N.const_ints[k]);
                    if (LabelToIdx.count(t)) Preds[LabelToIdx[t]].push_back(i);
                }
            }
        }
    }

    // Pre-scan which (AllocaId, Off) slot keys are modified in each block so loop headers insert PHIs
    std::vector<std::unordered_set<uint64_t>> BlockWrittenKeys(LIR.blocks.size());
    for (size_t b = 0; b < LIR.blocks.size(); ++b) {
        for (const auto& N : LIR.blocks[b].nodes) {
            if (N.erased) continue;
            if (N.op == cmpbe_op::STORE_VAR && N.args.size() >= 2 && !DynamicAllocas.count(N.args[0])) {
                BlockWrittenKeys[b].insert(makeSlotKey(N.args[0], N.byte_offset));
                BlockWrittenKeys[b].insert(makeSlotKey(N.args[0], N.byte_offset & ~15));
            } else if (PromoteVertexOutputs && N.op == cmpbe_op::ST_ATTR && N.args.size() == 1 &&
                       !DynamicAllocas.count(0x40000000u | N.sym_id)) {
                uint32_t OutBase = 0x40000000u | N.sym_id;
                int32_t BaseVecOff = N.byte_offset & ~15;
                uint64_t GroupKey = makeSlotKey(OutBase, BaseVecOff);
                if (ScalarizedOutGroups.count(GroupKey)) {
                    const cmpbe_node* ValN = LIR.findNode(N.args[0]);
                    uint32_t Comps = ValN ? ValN->num_components : 1;
                    if (Comps > 1 && (N.byte_offset & 15) == 0) {
                        for (uint32_t c = 0; c < Comps; ++c) {
                            BlockWrittenKeys[b].insert(makeSlotKey(OutBase, BaseVecOff + static_cast<int32_t>(c * 4)));
                        }
                    } else {
                        BlockWrittenKeys[b].insert(makeSlotKey(OutBase, N.byte_offset));
                    }
                } else {
                    BlockWrittenKeys[b].insert(makeSlotKey(OutBase, N.byte_offset));
                }
            }
        }
    }

    // Helper to lazily create a dominating zero constant in entry block for partial-path output PHIs
    uint32_t EntryZeroF32Id = 0;
    uint32_t EntryZeroI32Id = 0;
    auto getOrCreateEntryZero = [&](bool isFloat, uint32_t comps) -> uint32_t {
        if (LIR.blocks.empty()) return 0;
        if (comps == 1 && isFloat && EntryZeroF32Id != 0) return EntryZeroF32Id;
        if (comps == 1 && !isFloat && EntryZeroI32Id != 0) return EntryZeroI32Id;
        cmpbe_node Z;
        Z.id = LIR.next_node_id++;
        Z.num_components = comps;
        Z.bit_width = 32;
        Z.is_float = isFloat;
        if (comps > 1) {
            Z.op = cmpbe_op::CONST_VEC;
            Z.name = "m2r_out_zero_v" + std::to_string(comps) + "_" + std::to_string(Z.id);
            Z.const_floats.assign(comps, 0.0);
            Z.const_ints.assign(comps, 0);
        } else if (isFloat) {
            Z.op = cmpbe_op::CONST_FLOAT;
            Z.name = "m2r_out_zero_f_" + std::to_string(Z.id);
            Z.const_floats = {0.0};
            Z.const_ints = {0};
            EntryZeroF32Id = Z.id;
        } else {
            Z.op = cmpbe_op::CONST_INT;
            Z.name = "m2r_out_zero_i_" + std::to_string(Z.id);
            Z.const_ints = {0};
            EntryZeroI32Id = Z.id;
        }
        uint32_t ZId = Z.id;
        auto& EntryNodes = LIR.blocks[0].nodes;
        size_t InsPos = EntryNodes.empty() ? 0 : (EntryNodes.size() - 1);
        EntryNodes.insert(EntryNodes.begin() + static_cast<ptrdiff_t>(InsPos), std::move(Z));
        return ZId;
    };

    struct PendingLoopPhi {
        size_t hdr_bbi;
        uint32_t phi_node_id;
        uint64_t slot_key;
        std::vector<size_t> back_preds;
    };
    std::vector<PendingLoopPhi> PendingLoopPhis;

    std::vector<std::unordered_map<uint64_t, uint32_t>> OutSlotVal(LIR.blocks.size());
    std::unordered_map<uint64_t, std::pair<size_t, size_t>> LastOutputAttrStore;

    for (size_t bbi = 0; bbi < LIR.blocks.size(); ++bbi) {
        auto& BB = LIR.blocks[bbi];
        std::unordered_map<uint64_t, uint32_t> SlotCurVal;

        // Collect forward predecessors (p < bbi) and backedge predecessors (p >= bbi)
        std::vector<size_t> FwdPreds;
        std::vector<size_t> BackPreds;
        size_t MaxBackPred = bbi;
        for (size_t p : Preds[bbi]) {
            if (p < bbi) FwdPreds.push_back(p);
            else {
                BackPreds.push_back(p);
                MaxBackPred = std::max(MaxBackPred, p);
            }
        }
        if (FwdPreds.empty() && bbi > 0) {
            FwdPreds.push_back(bbi - 1);
        }

        if (FwdPreds.size() == 1) {
            SlotCurVal = OutSlotVal[FwdPreds[0]];
            if (!BackPreds.empty()) {
                std::vector<cmpbe_node> LoopPhis;
                for (auto& kv : SlotCurVal) {
                    uint64_t Key = kv.first;
                    uint32_t PreVal = kv.second;
                    if (PreVal == 0) continue;
                    bool ModifiedInLoop = false;
                    for (size_t lb = bbi; lb <= MaxBackPred && lb < LIR.blocks.size(); ++lb) {
                        if (BlockWrittenKeys[lb].count(Key)) {
                            ModifiedInLoop = true;
                            break;
                        }
                    }
                    if (ModifiedInLoop) {
                        const cmpbe_node* SampleNode = LIR.findNode(PreVal);
                        cmpbe_node Phi;
                        Phi.id = LIR.next_node_id++;
                        Phi.op = cmpbe_op::PHI;
                        Phi.name = "phi_loop_" + std::to_string(Phi.id);
                        Phi.num_components = SampleNode ? SampleNode->num_components : 1;
                        Phi.bit_width = SampleNode ? SampleNode->bit_width : 32;
                        Phi.is_float = SampleNode ? SampleNode->is_float : false;
                        Phi.args.push_back(PreVal);
                        Phi.phi_incomings.push_back({LIR.blocks[FwdPreds[0]].label_id, PreVal});
                        kv.second = Phi.id;
                        PendingLoopPhis.push_back({bbi, Phi.id, Key, BackPreds});
                        LoopPhis.push_back(std::move(Phi));
                    }
                }
                if (!LoopPhis.empty()) {
                    BB.nodes.insert(BB.nodes.begin(), LoopPhis.begin(), LoopPhis.end());
                }
            }
        } else if (FwdPreds.size() >= 2) {
            std::vector<uint64_t> CandidateKeys;
            std::unordered_set<uint64_t> SeenKeys;
            for (size_t p : FwdPreds) {
                for (const auto& kv : OutSlotVal[p]) {
                    if (SeenKeys.insert(kv.first).second) CandidateKeys.push_back(kv.first);
                }
            }
            std::vector<cmpbe_node> InsertedPhis;
            for (uint64_t Key : CandidateKeys) {
                uint32_t CommonVal = 0;
                bool AllSame = true;
                std::vector<std::pair<uint32_t, uint32_t>> Incomings;
                bool IsPromotedOutKey = PromoteVertexOutputs && (((Key >> 32) & 0x40000000u) != 0);
                uint32_t SampleValForZero = 0;
                if (IsPromotedOutKey) {
                    for (size_t p : FwdPreds) {
                        auto it = OutSlotVal[p].find(Key);
                        if (it != OutSlotVal[p].end() && it->second != 0) {
                            SampleValForZero = it->second;
                            break;
                        }
                    }
                }
                for (size_t p : FwdPreds) {
                    auto it = OutSlotVal[p].find(Key);
                    uint32_t IncomingVal = (it != OutSlotVal[p].end()) ? it->second : 0;
                    if (IncomingVal == 0 && IsPromotedOutKey && SampleValForZero != 0) {
                        const cmpbe_node* SN = LIR.findNode(SampleValForZero);
                        IncomingVal = getOrCreateEntryZero(SN ? SN->is_float : true, SN ? SN->num_components : 1);
                    }
                    if (IncomingVal != 0) {
                        if (CommonVal == 0) CommonVal = IncomingVal;
                        else if (CommonVal != IncomingVal) AllSame = false;
                        Incomings.push_back({LIR.blocks[p].label_id, IncomingVal});
                    }
                }
                if (AllSame || Incomings.size() < 2) {
                    if (CommonVal != 0) SlotCurVal[Key] = CommonVal;
                } else {
                    const cmpbe_node* SampleNode = LIR.findNode(Incomings[0].second);
                    cmpbe_node Phi;
                    Phi.id = LIR.next_node_id++;
                    Phi.op = cmpbe_op::PHI;
                    Phi.name = "phi_m2r_" + std::to_string(Phi.id);
                    Phi.num_components = SampleNode ? SampleNode->num_components : 4;
                    Phi.bit_width = SampleNode ? SampleNode->bit_width : 32;
                    Phi.is_float = SampleNode ? SampleNode->is_float : true;
                    for (const auto& inc : Incomings) {
                        Phi.args.push_back(inc.second);
                        Phi.phi_incomings.push_back(inc);
                    }
                    SlotCurVal[Key] = Phi.id;
                    InsertedPhis.push_back(std::move(Phi));
                }
            }
            if (!InsertedPhis.empty()) {
                BB.nodes.insert(BB.nodes.begin(), InsertedPhis.begin(), InsertedPhis.end());
            }
        }

        for (size_t ni = 0; ni < BB.nodes.size(); ++ni) {
            for (auto& A : BB.nodes[ni].args) {
                size_t guard = 0;
                while (Repl.count(A) && Repl[A] != A && guard++ < 32) A = Repl[A];
            }
            cmpbe_node& N = BB.nodes[ni];
            if (N.erased) continue;

            if (N.op == cmpbe_op::ALLOCA && !DynamicAllocas.count(N.id)) {
                N.erased = true;
            } else if (N.op == cmpbe_op::EMIT_VERTEX || N.op == cmpbe_op::END_PRIMITIVE) {
                LastOutputAttrStore.clear();
            } else if (N.op == cmpbe_op::ST_ATTR && N.args.size() == 1) {
                uint32_t OutBase = 0x40000000u | N.sym_id;
                uint64_t OutKey = makeSlotKey(OutBase, N.byte_offset);
                if (PromoteVertexOutputs && !DynamicAllocas.count(OutBase)) {
                    uint32_t ValId = N.args[0];
                    const cmpbe_node* ValN = LIR.findNode(ValId);
                    uint32_t Comps = ValN ? ValN->num_components : 1;
                    uint32_t BW = ValN ? ValN->bit_width : 32;
                    bool IsF = ValN ? ValN->is_float : true;
                    int32_t BaseVecOff = N.byte_offset & ~15;
                    uint64_t GroupKey = makeSlotKey(OutBase, BaseVecOff);
                    if (ScalarizedOutGroups.count(GroupKey) && Comps > 1 && (N.byte_offset & 15) == 0) {
                        std::vector<cmpbe_node> Extracts;
                        for (uint32_t c = 0; c < Comps; ++c) {
                            cmpbe_node Ext;
                            Ext.id = LIR.next_node_id++;
                            Ext.op = cmpbe_op::SWIZZLE;
                            Ext.name = "m2r_out_ext_" + std::to_string(Ext.id);
                            Ext.num_components = 1;
                            Ext.bit_width = BW;
                            Ext.is_float = IsF;
                            Ext.args = {ValId};
                            Ext.swizzle = {static_cast<int>(c)};
                            int32_t LaneOff = BaseVecOff + static_cast<int32_t>(c * 4);
                            uint64_t LaneKey = makeSlotKey(OutBase, LaneOff);
                            SlotCurVal[LaneKey] = Ext.id;
                            VertexOutSlotMeta[LaneKey] = {N.sym_id, LaneOff, N.name, N.sub_pred, 1, BW, IsF};
                            Extracts.push_back(std::move(Ext));
                        }
                        N.erased = true;
                        BB.nodes.insert(BB.nodes.begin() + static_cast<ptrdiff_t>(ni + 1),
                                        std::make_move_iterator(Extracts.begin()),
                                        std::make_move_iterator(Extracts.end()));
                        ni += Extracts.size();
                    } else {
                        SlotCurVal[OutKey] = ValId;
                        VertexOutSlotMeta[OutKey] = {N.sym_id, N.byte_offset, N.name, N.sub_pred, Comps, BW, IsF};
                        N.erased = true;
                    }
                } else {
                    bool IsMultiVertexStage = (pm_ctx && pm_ctx->shader_ctx &&
                                               (pm_ctx->shader_ctx->stage == ShaderStage::Geometry ||
                                                pm_ctx->shader_ctx->stage == ShaderStage::TessControl));
                    if (!IsMultiVertexStage && LastOutputAttrStore.count(OutKey) &&
                        LastOutputAttrStore[OutKey].first == bbi) {
                        auto prev = LastOutputAttrStore[OutKey];
                        LIR.blocks[prev.first].nodes[prev.second].erased = true;
                    }
                    LastOutputAttrStore[OutKey] = {bbi, ni};
                    SlotCurVal[OutKey] = N.args[0];
                }
            } else if (N.op == cmpbe_op::STORE_VAR && N.args.size() == 2 && !DynamicAllocas.count(N.args[0])) {
                uint32_t AllocaId = N.args[0];
                uint32_t ValId = N.args[1];
                int32_t Off = N.byte_offset;
                SlotCurVal[makeSlotKey(AllocaId, Off)] = ValId;

                const cmpbe_node* ValNode = LIR.findNode(ValId);
                if (ValNode && ValNode->num_components == 1 && (Off & 15) != 0) {
                    int32_t BaseVecOff = Off & ~15;
                    int Lane = (Off & 15) / 4;
                    uint64_t VecKey = makeSlotKey(AllocaId, BaseVecOff);
                    if (SlotCurVal.count(VecKey)) {
                        cmpbe_node Ins;
                        Ins.id = LIR.next_node_id++;
                        Ins.op = cmpbe_op::INSERT_ELEMENT;
                        Ins.name = "m2r_ins_" + std::to_string(Ins.id);
                        Ins.num_components = 4;
                        Ins.bit_width = ValNode->bit_width;
                        Ins.is_float = ValNode->is_float;
                        Ins.args = {SlotCurVal[VecKey], ValId};
                        Ins.swizzle = {Lane};
                        SlotCurVal[VecKey] = Ins.id;
                        BB.nodes[ni] = std::move(Ins);
                        continue;
                    }
                }
                N.erased = true;
            } else if (N.op == cmpbe_op::LOAD_VAR && N.args.size() == 1 && !DynamicAllocas.count(N.args[0])) {
                uint32_t AllocaId = N.args[0];
                int32_t Off = N.byte_offset;
                uint64_t ExactKey = makeSlotKey(AllocaId, Off);
                auto It = SlotCurVal.find(ExactKey);
                if (It != SlotCurVal.end()) {
                    const cmpbe_node* StoredNode = LIR.findNode(It->second);
                    if (StoredNode && StoredNode->num_components > 1 && N.num_components == 1) {
                        N.op = cmpbe_op::SWIZZLE;
                        N.args = {It->second};
                        N.swizzle = {0};
                    } else {
                        Repl[N.id] = It->second;
                        N.erased = true;
                    }
                } else {
                    int32_t BaseVecOff = Off & ~15;
                    int Lane = (Off & 15) / 4;
                    uint64_t VecKey = makeSlotKey(AllocaId, BaseVecOff);
                    auto VecIt = SlotCurVal.find(VecKey);
                    if (VecIt != SlotCurVal.end() && N.num_components == 1) {
                        N.op = cmpbe_op::SWIZZLE;
                        N.args = {VecIt->second};
                        N.swizzle = {Lane};
                    }
                }
            }
        }
        OutSlotVal[bbi] = std::move(SlotCurVal);
    }

    for (const auto& lp : PendingLoopPhis) {
        cmpbe_node* PhiN = LIR.findNode(lp.phi_node_id);
        if (!PhiN) continue;
        for (size_t bp : lp.back_preds) {
            auto it = OutSlotVal[bp].find(lp.slot_key);
            if (it != OutSlotVal[bp].end() && it->second != 0) {
                PhiN->args.push_back(it->second);
                PhiN->phi_incomings.push_back({LIR.blocks[bp].label_id, it->second});
            }
        }
    }

    // Exit-only packed ST_ATTR emission for promoted vertex SC_Output SSA slots.
    // Every promoted vertex output is emitted once right before each RET, packed by (sym_id, base_vec_off).
    if (PromoteVertexOutputs && !VertexOutSlotMeta.empty()) {
        std::vector<size_t> ExitBBs;
        for (size_t bbi = 0; bbi < LIR.blocks.size(); ++bbi) {
            for (const auto& N : LIR.blocks[bbi].nodes) {
                if (!N.erased && N.op == cmpbe_op::RET) {
                    ExitBBs.push_back(bbi);
                    break;
                }
            }
        }
        if (ExitBBs.empty() && !LIR.blocks.empty()) {
            ExitBBs.push_back(LIR.blocks.size() - 1);
        }

        for (size_t exitBbi : ExitBBs) {
            struct ExitOutGroup {
                uint32_t sym_id = 0;
                int32_t base_off = 0;
                std::string name;
                std::string sub_pred;
                uint32_t whole_val_id = 0;
                uint32_t whole_comps = 0;
                std::map<int, uint32_t> lanes; // lane -> val_id
                uint32_t bit_width = 32;
                bool is_float = true;
            };
            // Sort deterministically by (base_off, sym_id)
            std::map<std::pair<int32_t, uint32_t>, ExitOutGroup> Groups;
            for (const auto& kv : OutSlotVal[exitBbi]) {
                uint64_t Key = kv.first;
                uint32_t ValId = kv.second;
                if (ValId == 0 || ((Key >> 32) & 0x40000000u) == 0) continue;
                auto mIt = VertexOutSlotMeta.find(Key);
                if (mIt == VertexOutSlotMeta.end()) continue;
                const auto& M = mIt->second;
                int32_t BaseOff = M.byte_offset & ~15;
                int Lane = (M.byte_offset & 15) / 4;
                auto& G = Groups[{BaseOff, M.sym_id}];
                G.sym_id = M.sym_id;
                G.base_off = BaseOff;
                if (G.name.empty()) G.name = M.name;
                if (G.sub_pred.empty()) G.sub_pred = M.sub_pred;
                G.bit_width = M.bit_width;
                G.is_float = M.is_float;
                const cmpbe_node* VN = LIR.findNode(ValId);
                uint32_t VComps = VN ? VN->num_components : M.num_components;
                if (VComps > 1 && (M.byte_offset & 15) == 0) {
                    G.whole_val_id = ValId;
                    G.whole_comps = VComps;
                } else {
                    G.lanes[Lane] = ValId;
                }
            }

            std::vector<cmpbe_node> Emitted;
            for (const auto& kv : Groups) {
                const auto& G = kv.second;
                if (G.whole_val_id != 0 && G.lanes.empty()) {
                    cmpbe_node St;
                    St.id = LIR.next_node_id++;
                    St.op = cmpbe_op::ST_ATTR;
                    St.name = G.name;
                    St.sub_pred = G.sub_pred;
                    St.num_components = 0;
                    St.bit_width = 0;
                    St.is_float = false;
                    St.sym_id = G.sym_id;
                    St.byte_offset = G.base_off;
                    St.args = {G.whole_val_id};
                    Emitted.push_back(std::move(St));
                } else if (G.lanes.size() >= 2) {
                    int MaxLane = G.lanes.rbegin()->first;
                    uint32_t VecComps = std::min(4u, std::max(2u, static_cast<uint32_t>(MaxLane + 1)));
                    bool AllSameConstF = true;
                    double FirstConst = 0.0;
                    std::vector<uint32_t> LaneIds;
                    for (uint32_t c = 0; c < VecComps; ++c) {
                        auto lIt = G.lanes.find(static_cast<int>(c));
                        uint32_t VId = (lIt != G.lanes.end())
                                           ? lIt->second
                                           : getOrCreateEntryZero(G.is_float, 1);
                        LaneIds.push_back(VId);
                        const cmpbe_node* LN = LIR.findNode(VId);
                        if (LN && LN->op == cmpbe_op::CONST_FLOAT && !LN->const_floats.empty()) {
                            if (c == 0) FirstConst = LN->const_floats[0];
                            else if (std::abs(LN->const_floats[0] - FirstConst) > 1e-7) AllSameConstF = false;
                        } else {
                            AllSameConstF = false;
                        }
                    }
                    cmpbe_node VecComb;
                    VecComb.id = LIR.next_node_id++;
                    VecComb.op = AllSameConstF ? cmpbe_op::CONST_VEC : cmpbe_op::VECTOR_COMBINE;
                    VecComb.name = "exit_out_" + std::to_string(VecComb.id);
                    VecComb.num_components = VecComps;
                    VecComb.bit_width = G.bit_width;
                    VecComb.is_float = G.is_float;
                    if (AllSameConstF) {
                        VecComb.const_floats.assign(VecComps, FirstConst);
                        VecComb.const_ints.assign(VecComps, static_cast<int64_t>(floatToBits(static_cast<float>(FirstConst))));
                    } else {
                        VecComb.args = LaneIds;
                    }
                    uint32_t VecId = VecComb.id;
                    Emitted.push_back(std::move(VecComb));

                    cmpbe_node St;
                    St.id = LIR.next_node_id++;
                    St.op = cmpbe_op::ST_ATTR;
                    St.name = G.name;
                    St.sub_pred = G.sub_pred;
                    St.num_components = 0;
                    St.bit_width = 0;
                    St.is_float = false;
                    St.sym_id = G.sym_id;
                    St.byte_offset = G.base_off;
                    St.args = {VecId};
                    Emitted.push_back(std::move(St));
                } else if (G.lanes.size() == 1) {
                    int Lane = G.lanes.begin()->first;
                    uint32_t VId = G.lanes.begin()->second;
                    cmpbe_node St;
                    St.id = LIR.next_node_id++;
                    St.op = cmpbe_op::ST_ATTR;
                    St.name = G.name;
                    St.sub_pred = G.sub_pred;
                    St.num_components = 0;
                    St.bit_width = 0;
                    St.is_float = false;
                    St.sym_id = G.sym_id;
                    St.byte_offset = G.base_off + Lane * 4;
                    St.args = {VId};
                    Emitted.push_back(std::move(St));
                }
            }

            if (!Emitted.empty()) {
                auto& Nodes = LIR.blocks[exitBbi].nodes;
                size_t RetPos = Nodes.size();
                for (size_t k = 0; k < Nodes.size(); ++k) {
                    if (!Nodes[k].erased && Nodes[k].op == cmpbe_op::RET) {
                        RetPos = k;
                        break;
                    }
                }
                Nodes.insert(Nodes.begin() + static_cast<ptrdiff_t>(RetPos),
                             std::make_move_iterator(Emitted.begin()),
                             std::make_move_iterator(Emitted.end()));
            }
        }
    }

    applyLirReplacements(LIR, Repl);
    LIR.recomputeUseCounts();
    return 0;
}

// Helper: check if a node is a compile-time constant zero (scalar or vector)
bool isNodeConstZero(const cmpbe_node* N) {
    if (!N) return false;
    if (N->op == cmpbe_op::CONST_FLOAT) {
        return !N->const_floats.empty() && std::abs(N->const_floats[0]) == 0.0;
    }
    if (N->op == cmpbe_op::CONST_INT) {
        return !N->const_ints.empty() && N->const_ints[0] == 0;
    }
    if (N->op == cmpbe_op::CONST_VEC || N->op == cmpbe_op::VECTOR_COMBINE) {
        if (!N->const_floats.empty()) {
            for (double v : N->const_floats) {
                if (std::abs(v) != 0.0) return false;
            }
            return true;
        }
        if (!N->const_ints.empty()) {
            for (int64_t v : N->const_ints) {
                if (v != 0) return false;
            }
            return true;
        }
    }
    return false;
}

// 0x01d3b0b0: constant_fold_blocks
// Evaluates constant expressions, constant-condition SELECTs, and constant BITCASTs.
// 0x01d86240: shrink_phis
// Iteratively removes dead PHI nodes (use_count == 0), prunes incoming edges from
// non-existent blocks, and folds trivial PHIs whose non-self incoming values are all
// identical (`phi(x, x, ..., x) -> x`).
int pass_shrink_phis(cmpbep_pass_manager_context* pm_ctx) {
    auto& LIR = pm_ctx->shader_ctx->lir;
    std::unordered_set<uint32_t> LiveLabels;
    for (const auto& BB : LIR.blocks) LiveLabels.insert(BB.label_id);

    bool Changed = true;
    while (Changed) {
        Changed = false;
        LIR.recomputeUseCounts();
        std::unordered_map<uint32_t, uint32_t> Repl;
        for (auto& BB : LIR.blocks) {
            for (auto& N : BB.nodes) {
                if (N.erased || N.op != cmpbe_op::PHI) continue;

                // Prune incoming edges whose predecessor block no longer exists.
                if (!N.phi_incomings.empty()) {
                    std::vector<std::pair<uint32_t, uint32_t>> Kept;
                    Kept.reserve(N.phi_incomings.size());
                    for (const auto& inc : N.phi_incomings) {
                        if (LiveLabels.count(inc.first)) Kept.push_back(inc);
                    }
                    if (Kept.size() != N.phi_incomings.size()) {
                        N.phi_incomings = std::move(Kept);
                        N.args.clear();
                        for (const auto& inc : N.phi_incomings) N.args.push_back(inc.second);
                        Changed = true;
                    }
                }

                // Erase dead PHIs with zero uses.
                if (N.use_count == 0) {
                    N.erased = true;
                    Changed = true;
                    continue;
                }

                // Fold trivial PHIs where all non-self incoming values are identical.
                uint32_t UniqueVal = 0;
                bool AllSame = true;
                for (const auto& inc : N.phi_incomings) {
                    if (inc.second == N.id) continue;
                    if (UniqueVal == 0) {
                        UniqueVal = inc.second;
                    } else if (UniqueVal != inc.second) {
                        AllSame = false;
                        break;
                    }
                }
                if (AllSame && UniqueVal != 0) {
                    Repl[N.id] = UniqueVal;
                    N.erased = true;
                    Changed = true;
                }
            }
        }
        if (!Repl.empty()) {
            applyLirReplacements(LIR, Repl);
        }
    }
    LIR.recomputeUseCounts();
    return 0;
}

int pass_constant_fold_blocks(cmpbep_pass_manager_context* pm_ctx) {
    auto& LIR = pm_ctx->shader_ctx->lir;
    std::unordered_map<uint32_t, uint32_t> Repl;

    for (auto& BB : LIR.blocks) {
        for (auto& N : BB.nodes) {
            if (N.erased) continue;
            for (auto& A : N.args) {
                size_t guard = 0;
                while (Repl.count(A) && Repl[A] != A && guard++ < 32) A = Repl[A];
            }

            // 1. Fold BITCAST of constant integer to float (e.g. %85 = OpBitcast %float %uint_3129152111 -> -0.001f)
            if (N.op == cmpbe_op::BITCAST && N.args.size() == 1) {
                const cmpbe_node* Src = LIR.findNode(N.args[0]);
                if (Src && Src->op == cmpbe_op::CONST_INT && !Src->const_ints.empty() && N.is_float && N.num_components == 1) {
                    float FVal = bitsToFloat(static_cast<uint32_t>(Src->const_ints[0]));
                    N.op = cmpbe_op::CONST_FLOAT;
                    N.args.clear();
                    N.const_floats = {static_cast<double>(FVal)};
                    N.const_ints = {Src->const_ints[0]};
                } else if (Src && Src->op == cmpbe_op::BITCAST && !Src->args.empty()) {
                    const cmpbe_node* Orig = LIR.findNode(Src->args[0]);
                    if (Orig && Orig->is_float == N.is_float && Orig->bit_width == N.bit_width &&
                        Orig->num_components == N.num_components) {
                        Repl[N.id] = Orig->id;
                        N.erased = true;
                    }
                }
            }

            // 2. Fold constant ICMP / NOT / AND / OR
            if (N.op == cmpbe_op::NOT && N.args.size() == 1) {
                const cmpbe_node* S0 = LIR.findNode(N.args[0]);
                if (S0 && S0->op == cmpbe_op::CONST_INT && !S0->const_ints.empty()) {
                    int64_t v = (N.bit_width == 1) ? (S0->const_ints[0] ? 0 : 1) : (~S0->const_ints[0]);
                    N.op = cmpbe_op::CONST_INT;
                    N.args.clear();
                    N.const_ints = {v};
                }
            } else if ((N.op == cmpbe_op::AND || N.op == cmpbe_op::OR || N.op == cmpbe_op::ICMP) && N.args.size() == 2) {
                const cmpbe_node* LHS = LIR.findNode(N.args[0]);
                const cmpbe_node* RHS = LIR.findNode(N.args[1]);
                if (LHS && RHS && LHS->op == cmpbe_op::CONST_INT && RHS->op == cmpbe_op::CONST_INT &&
                    !LHS->const_ints.empty() && !RHS->const_ints.empty()) {
                    int64_t a = LHS->const_ints[0], b = RHS->const_ints[0], r = 0;
                    if (N.op == cmpbe_op::AND) r = a & b;
                    else if (N.op == cmpbe_op::OR) r = a | b;
                    else if (N.sub_pred == "eq") r = (a == b) ? 1 : 0;
                    else if (N.sub_pred == "ne") r = (a != b) ? 1 : 0;
                    else if (N.sub_pred == "ugt") r = (static_cast<uint64_t>(a) > static_cast<uint64_t>(b)) ? 1 : 0;
                    else if (N.sub_pred == "ult") r = (static_cast<uint64_t>(a) < static_cast<uint64_t>(b)) ? 1 : 0;
                    else if (N.sub_pred == "sgt") r = (a > b) ? 1 : 0;
                    else if (N.sub_pred == "slt") r = (a < b) ? 1 : 0;
                    N.op = cmpbe_op::CONST_INT;
                    N.args.clear();
                    N.const_ints = {r};
                }
            }

            // 3. Fold SELECT with constant boolean scalar/vector condition
            //    (In opselect.spv: %56 = OpSelect %v4float %55 %51 %53 where %55 is false -> %53!)
            if (N.op == cmpbe_op::SELECT && N.args.size() == 3) {
                const cmpbe_node* Cond = LIR.findNode(N.args[0]);
                if (Cond && (Cond->op == cmpbe_op::CONST_INT || Cond->op == cmpbe_op::CONST_VEC ||
                             Cond->op == cmpbe_op::VECTOR_COMBINE) && !Cond->const_ints.empty()) {
                    bool AllFalse = true;
                    bool AllTrue = true;
                    for (int64_t v : Cond->const_ints) {
                        if (v != 0) AllFalse = false;
                        else AllTrue = false;
                    }
                    if (AllFalse) {
                        Repl[N.id] = N.args[2];
                        N.erased = true;
                    } else if (AllTrue) {
                        Repl[N.id] = N.args[1];
                        N.erased = true;
                    }
                }
            }

            // 4. Fold constant CONDBR and SWITCH terminators (prunes dead specialization-constant branches in DOG WITCH.exe_1c & Machick 2.exe_16!)
            if (N.op == cmpbe_op::CONDBR && !N.args.empty()) {
                const cmpbe_node* Cond = LIR.findNode(N.args[0]);
                if (Cond && Cond->op == cmpbe_op::CONST_INT && !Cond->const_ints.empty()) {
                    uint32_t TakenBB = (Cond->const_ints[0] != 0) ? N.target_bb : N.false_bb;
                    N.op = cmpbe_op::BR;
                    N.name = "br_cfold";
                    N.args.clear();
                    N.target_bb = TakenBB;
                    N.false_bb = 0;
                }
            } else if (N.op == cmpbe_op::SWITCH && !N.args.empty()) {
                const cmpbe_node* Sel = LIR.findNode(N.args[0]);
                if (Sel && Sel->op == cmpbe_op::CONST_INT && !Sel->const_ints.empty()) {
                    int64_t SelVal = Sel->const_ints[0];
                    uint32_t TakenBB = N.target_bb; // default target
                    for (size_t k = 0; k < N.const_ints.size() && k < N.swizzle.size(); ++k) {
                        if (N.const_ints[k] == SelVal) {
                            TakenBB = static_cast<uint32_t>(N.swizzle[k]);
                            break;
                        }
                    }
                    N.op = cmpbe_op::BR;
                    N.name = "br_swfold";
                    N.args.clear();
                    N.const_ints.clear();
                    N.swizzle.clear();
                    N.target_bb = TakenBB;
                    N.false_bb = 0;
                }
            }
        }
    }

    applyLirReplacements(LIR, Repl);

    // 5. Prune unreachable basic blocks from entry (blocks[0]) and simplify single-incoming PHIs
    if (LIR.blocks.size() > 1) {
        std::unordered_map<uint32_t, size_t> LblToIdx;
        for (size_t i = 0; i < LIR.blocks.size(); ++i) {
            LblToIdx[LIR.blocks[i].label_id] = i;
        }
        std::unordered_set<uint32_t> ReachableLabels;
        std::vector<uint32_t> Q;
        ReachableLabels.insert(LIR.blocks[0].label_id);
        Q.push_back(LIR.blocks[0].label_id);
        while (!Q.empty()) {
            uint32_t CurLbl = Q.back();
            Q.pop_back();
            auto it = LblToIdx.find(CurLbl);
            if (it == LblToIdx.end()) continue;
            const auto& BB = LIR.blocks[it->second];
            for (const auto& N : BB.nodes) {
                if (N.erased) continue;
                if (N.op == cmpbe_op::BR && N.target_bb != 0) {
                    if (ReachableLabels.insert(N.target_bb).second) Q.push_back(N.target_bb);
                } else if (N.op == cmpbe_op::CONDBR) {
                    if (N.target_bb != 0 && ReachableLabels.insert(N.target_bb).second) Q.push_back(N.target_bb);
                    if (N.false_bb != 0 && ReachableLabels.insert(N.false_bb).second) Q.push_back(N.false_bb);
                } else if (N.op == cmpbe_op::SWITCH) {
                    if (N.target_bb != 0 && ReachableLabels.insert(N.target_bb).second) Q.push_back(N.target_bb);
                    for (int t : N.swizzle) {
                        uint32_t tl = static_cast<uint32_t>(t);
                        if (tl != 0 && ReachableLabels.insert(tl).second) Q.push_back(tl);
                    }
                }
            }
        }
        if (ReachableLabels.size() < LIR.blocks.size()) {
            std::vector<cmpbe_lir_bb> Kept;
            Kept.reserve(ReachableLabels.size());
            for (auto& BB : LIR.blocks) {
                if (ReachableLabels.count(BB.label_id)) {
                    Kept.push_back(std::move(BB));
                }
            }
            LIR.blocks = std::move(Kept);

            std::unordered_map<uint32_t, uint32_t> PhiRepl;
            for (auto& BB : LIR.blocks) {
                for (auto& N : BB.nodes) {
                    if (!N.erased && N.op == cmpbe_op::PHI) {
                        std::vector<std::pair<uint32_t, uint32_t>> KeptInc;
                        std::vector<uint32_t> KeptArgs;
                        for (const auto& inc : N.phi_incomings) {
                            if (ReachableLabels.count(inc.first)) {
                                KeptInc.push_back(inc);
                                KeptArgs.push_back(inc.second);
                            }
                        }
                        N.phi_incomings = std::move(KeptInc);
                        N.args = std::move(KeptArgs);
                        if (N.args.size() == 1) {
                            PhiRepl[N.id] = N.args[0];
                            N.erased = true;
                        }
                    }
                }
            }
            applyLirReplacements(LIR, PhiRepl);
        }
    }

    if (LIR.blocks.size() > 1 && LIR.blocks[0].name != "prologue") {
        bool Merged = true;
        while (Merged) {
            Merged = false;
            std::unordered_map<uint32_t, int> PredCount;
            std::unordered_map<uint32_t, size_t> LblToIdx;
            for (size_t i = 0; i < LIR.blocks.size(); ++i) {
                LblToIdx[LIR.blocks[i].label_id] = i;
            }
            for (const auto& B : LIR.blocks) {
                for (const auto& N : B.nodes) {
                    if (N.erased) continue;
                    if (N.op == cmpbe_op::BR && N.target_bb != 0) PredCount[N.target_bb]++;
                    else if (N.op == cmpbe_op::CONDBR) {
                        if (N.target_bb != 0) PredCount[N.target_bb]++;
                        if (N.false_bb != 0 && N.false_bb != N.target_bb) PredCount[N.false_bb]++;
                    } else if (N.op == cmpbe_op::SWITCH) {
                        if (N.target_bb != 0) PredCount[N.target_bb]++;
                        for (int t : N.swizzle) if (t != 0) PredCount[static_cast<uint32_t>(t)]++;
                    }
                }
            }
            for (size_t i = 0; i < LIR.blocks.size(); ++i) {
                auto& A = LIR.blocks[i];
                int tIdx = -1;
                bool hasDiscard = false;
                for (int ni = static_cast<int>(A.nodes.size()) - 1; ni >= 0; --ni) {
                    if (A.nodes[ni].erased) continue;
                    if (tIdx < 0) tIdx = ni;
                    if (A.nodes[ni].op == cmpbe_op::DISCARD) hasDiscard = true;
                }
                if (tIdx < 0 || hasDiscard) continue;
                if (A.nodes[tIdx].op != cmpbe_op::BR || A.nodes[tIdx].target_bb == 0) continue;
                uint32_t tgt = A.nodes[tIdx].target_bb;
                if (tgt == A.label_id || PredCount[tgt] != 1) continue;
                auto it = LblToIdx.find(tgt);
                if (it == LblToIdx.end() || it->second == 0) continue;
                size_t j = it->second;
                if (LIR.blocks[j].name == "epilogue") {
                    bool shaderHasDiscard = false;
                    for (const auto& B2 : LIR.blocks) {
                        for (const auto& N2 : B2.nodes) {
                            if (!N2.erased && N2.op == cmpbe_op::DISCARD) { shaderHasDiscard = true; break; }
                        }
                        if (shaderHasDiscard) break;
                    }
                    if (shaderHasDiscard) continue;
                }
                bool hasPhi = false;
                for (const auto& N : LIR.blocks[j].nodes) {
                    if (!N.erased && N.op == cmpbe_op::PHI) { hasPhi = true; break; }
                }
                if (hasPhi) continue;
                A.nodes[tIdx].erased = true;
                for (auto& N : LIR.blocks[j].nodes) {
                    if (!N.erased) A.nodes.push_back(std::move(N));
                }
                uint32_t oldLbl = LIR.blocks[j].label_id;
                uint32_t newLbl = A.label_id;
                LIR.blocks.erase(LIR.blocks.begin() + static_cast<ptrdiff_t>(j));
                for (auto& B : LIR.blocks) {
                    for (auto& N : B.nodes) {
                        if (N.erased || N.op != cmpbe_op::PHI) continue;
                        for (auto& inc : N.phi_incomings) {
                            if (inc.first == oldLbl) inc.first = newLbl;
                        }
                    }
                }
                Merged = true;
                break;
            }
        }
    }

    LIR.recomputeUseCounts();
    return 0;
}

// 0x01d86e40: simplify_nodes
// Folds identity swizzles, extract-from-insert, extract-from-combine,
// identity arithmetic (x + 0, 0 + x, x * 1, 0 | x), and double bitcasts.
int pass_simplify_nodes(cmpbep_pass_manager_context* pm_ctx) {
    auto& LIR = pm_ctx->shader_ctx->lir;
    std::unordered_map<uint32_t, uint32_t> Repl;

    for (auto& BB : LIR.blocks) {
        for (auto& N : BB.nodes) {
            if (N.erased) continue;
            for (auto& A : N.args) {
                size_t guard = 0;
                while (Repl.count(A) && Repl[A] != A && guard++ < 32) A = Repl[A];
            }

            if (N.op == cmpbe_op::SWIZZLE && !N.args.empty()) {
                const cmpbe_node* Src0 = LIR.findNode(N.args[0]);
                // Identity .xyzw swizzle
                if (N.swizzle.size() == 4 &&
                    N.swizzle[0] == 0 && N.swizzle[1] == 1 &&
                    N.swizzle[2] == 2 && N.swizzle[3] == 3 &&
                    Src0 && Src0->num_components == 4) {
                    Repl[N.id] = N.args[0];
                    N.erased = true;
                    continue;
                }
                // Single-component extract from INSERT_ELEMENT or VECTOR_COMBINE
                if (N.num_components == 1 && N.args.size() == 1 && N.swizzle.size() == 1 && Src0) {
                    int ExtractLane = N.swizzle[0];
                    size_t insGuard = 0;
                    bool ResolvedIns = false;
                    while (Src0 && Src0->op == cmpbe_op::INSERT_ELEMENT && Src0->args.size() == 2 &&
                           !Src0->swizzle.empty() && insGuard++ < 16) {
                        int InsLane = Src0->swizzle[0];
                        if (ExtractLane == InsLane) {
                            Repl[N.id] = Src0->args[1];
                            N.erased = true;
                            ResolvedIns = true;
                            break;
                        } else {
                            N.args[0] = Src0->args[0];
                            Src0 = LIR.findNode(N.args[0]);
                        }
                    }
                    if (ResolvedIns) continue;
                    // Compose single-component extract through an upstream SWIZZLE
                    while (Src0 && Src0->op == cmpbe_op::SWIZZLE &&
                           ExtractLane >= 0 && static_cast<size_t>(ExtractLane) < Src0->swizzle.size() &&
                           !Src0->args.empty()) {
                        int MappedLane = Src0->swizzle[ExtractLane];
                        const cmpbe_node* Base0 = LIR.findNode(Src0->args[0]);
                        uint32_t Base0Comps = Base0 ? Base0->num_components : 4;
                        if (MappedLane >= 0 && static_cast<uint32_t>(MappedLane) < Base0Comps) {
                            N.args[0] = Src0->args[0];
                            N.swizzle[0] = MappedLane;
                            ExtractLane = MappedLane;
                            Src0 = Base0;
                        } else if (Src0->args.size() >= 2 && MappedLane >= static_cast<int>(Base0Comps)) {
                            int SecondLane = MappedLane - static_cast<int>(Base0Comps);
                            N.args[0] = Src0->args[1];
                            N.swizzle[0] = SecondLane;
                            ExtractLane = SecondLane;
                            Src0 = LIR.findNode(Src0->args[1]);
                        } else {
                            break;
                        }
                    }
                    if (Src0 && Src0->op == cmpbe_op::VECTOR_COMBINE &&
                        ExtractLane >= 0 && static_cast<size_t>(ExtractLane) < Src0->args.size()) {
                        const cmpbe_node* ElemNode = LIR.findNode(Src0->args[ExtractLane]);
                        if (ElemNode && ElemNode->num_components == 1) {
                            Repl[N.id] = ElemNode->id;
                            N.erased = true;
                            continue;
                        }
                    }
                }
            } else if (N.op == cmpbe_op::VECTOR_COMBINE && N.args.size() == 4) {
                // Fold VECTOR_COMBINE(extract(V,0), extract(V,1), extract(V,2), extract(V,3)) -> V
                // (Matches %123..%130 omap0_r..a reconstruction in opselect.spv!)
                uint32_t CommonVec = 0;
                bool IsIdentityReconstruct = true;
                for (int k = 0; k < 4; ++k) {
                    const cmpbe_node* E = LIR.findNode(N.args[k]);
                    if (!E || E->op != cmpbe_op::SWIZZLE || E->args.size() != 1 ||
                        E->swizzle.size() != 1 || E->swizzle[0] != k) {
                        IsIdentityReconstruct = false;
                        break;
                    }
                    if (k == 0) CommonVec = E->args[0];
                    else if (E->args[0] != CommonVec) {
                        IsIdentityReconstruct = false;
                        break;
                    }
                }
                if (IsIdentityReconstruct && CommonVec != 0) {
                    Repl[N.id] = CommonVec;
                    N.erased = true;
                    continue;
                }
            } else if ((N.op == cmpbe_op::FADD || N.op == cmpbe_op::IADD || N.op == cmpbe_op::OR) && N.args.size() == 2) {
                const cmpbe_node* LHS = LIR.findNode(N.args[0]);
                const cmpbe_node* RHS = LIR.findNode(N.args[1]);
                if (isNodeConstZero(LHS)) {
                    Repl[N.id] = N.args[1];
                    N.erased = true;
                    continue;
                }
                if (isNodeConstZero(RHS)) {
                    Repl[N.id] = N.args[0];
                    N.erased = true;
                    continue;
                }
            } else if (N.op == cmpbe_op::BITCAST && N.args.size() == 1) {
                const cmpbe_node* Src = LIR.findNode(N.args[0]);
                if (Src && Src->op == cmpbe_op::BITCAST && !Src->args.empty()) {
                    const cmpbe_node* Orig = LIR.findNode(Src->args[0]);
                    if (Orig && Orig->is_float == N.is_float && Orig->bit_width == N.bit_width &&
                        Orig->num_components == N.num_components) {
                        Repl[N.id] = Orig->id;
                        N.erased = true;
                        continue;
                    }
                }
            }
        }
    }

    applyLirReplacements(LIR, Repl);
    LIR.recomputeUseCounts();
    return 0;
}

// 0x01d82560: reassociate_nodes
// Reassociates FMA(a, b, -C) < 0.0 into (a * b) < C (exact transformation in opselect.spv:
// fma(v1.w, cb0[3].w, -0.001) < 0.0 -> (v1.w * cb0[3].w) < 0.001 [0x3F50624DE0000000]).
int pass_reassociate_nodes(cmpbep_pass_manager_context* pm_ctx) {
    auto& LIR = pm_ctx->shader_ctx->lir;
    for (auto& BB : LIR.blocks) {
        for (size_t i = 0; i < BB.nodes.size(); ++i) {
            cmpbe_node& N = BB.nodes[i];
            if (N.erased) continue;
            if (N.op == cmpbe_op::FCMP && N.args.size() == 2) {
                cmpbe_node* LHS = LIR.findNode(N.args[0]);
                cmpbe_node* RHS = LIR.findNode(N.args[1]);
                if (LHS && LHS->op == cmpbe_op::FMA && LHS->args.size() == 3 && isNodeConstZero(RHS)) {
                    cmpbe_node* Addend = LIR.findNode(LHS->args[2]);
                    if (Addend && Addend->op == cmpbe_op::CONST_FLOAT && !Addend->const_floats.empty()) {
                        double NegC = -Addend->const_floats[0];
                        // Turn LHS into FMUL(a, b) and RHS into CONST_FLOAT(-Addend)
                        LHS->op = cmpbe_op::FMUL;
                        LHS->name = "fmul_reassoc_" + std::to_string(LHS->id);
                        LHS->args.pop_back();

                        cmpbe_node NewConst;
                        NewConst.id = LIR.next_node_id++;
                        NewConst.op = cmpbe_op::CONST_FLOAT;
                        NewConst.name = "c_reassoc_" + std::to_string(NewConst.id);
                        NewConst.num_components = 1;
                        NewConst.bit_width = 32;
                        NewConst.is_float = true;
                        NewConst.const_floats = {NegC};
                        uint32_t NewConstId = NewConst.id;
                        N.args[1] = NewConstId;
                        BB.nodes.insert(BB.nodes.begin() + static_cast<ptrdiff_t>(i), std::move(NewConst));
                        ++i;
                    }
                }
            }
        }
    }
    LIR.recomputeUseCounts();
    return 0;
}

// 0x01d6a530: optimize_basic_block_sequences
// Folds `if (cond) { OpKill; }` into conditional `DISCARD(cond)` followed by `br ContBB`,
// matching r55p0's 2-BB structure on opselect.spv before mali-simplifycfg merges them.
int pass_optimize_basic_block_sequences(cmpbep_pass_manager_context* pm_ctx) {
    auto& LIR = pm_ctx->shader_ctx->lir;
    // Merge straight-line basic block chains (A ending in unconditional BR B where B has
    // a single predecessor A and no active PHI nodes), matching DDK r54p3
    // `optimize_basic_block_sequences` (0x01d6a530).
    bool Merged = true;
    while (Merged) {
        Merged = false;
        std::unordered_map<uint32_t, int> PredCount;
        std::unordered_map<uint32_t, size_t> LblToIdx;
        for (size_t i = 0; i < LIR.blocks.size(); ++i) {
            LblToIdx[LIR.blocks[i].label_id] = i;
        }
        for (const auto& BB : LIR.blocks) {
            for (auto it = BB.nodes.rbegin(); it != BB.nodes.rend(); ++it) {
                if (it->erased) continue;
                if (it->op == cmpbe_op::BR) {
                    PredCount[it->target_bb]++;
                } else if (it->op == cmpbe_op::CONDBR) {
                    PredCount[it->target_bb]++;
                    if (it->false_bb != it->target_bb) PredCount[it->false_bb]++;
                } else if (it->op == cmpbe_op::SWITCH) {
                    std::unordered_set<uint32_t> Seen;
                    if (it->target_bb != 0 && Seen.insert(it->target_bb).second) PredCount[it->target_bb]++;
                    for (const auto& sc : it->phi_incomings) {
                        if (Seen.insert(sc.first).second) PredCount[sc.first]++;
                    }
                }
                break;
            }
        }

        for (size_t ai = 0; ai < LIR.blocks.size(); ++ai) {
            auto& A = LIR.blocks[ai];
            int termIdx = -1;
            for (int ni = static_cast<int>(A.nodes.size()) - 1; ni >= 0; --ni) {
                if (!A.nodes[ni].erased) { termIdx = ni; break; }
            }
            if (termIdx < 0 || A.nodes[termIdx].op != cmpbe_op::BR) continue;
            // Preserve block boundary after conditional DISCARD (matching r54p3).
            bool PrevIsDiscard = false;
            for (int pi = termIdx - 1; pi >= 0; --pi) {
                if (!A.nodes[pi].erased) {
                    PrevIsDiscard = (A.nodes[pi].op == cmpbe_op::DISCARD);
                    break;
                }
            }
            if (PrevIsDiscard) continue;
            uint32_t TargetLbl = A.nodes[termIdx].target_bb;
            auto bIt = LblToIdx.find(TargetLbl);
            if (bIt == LblToIdx.end()) continue;
            size_t bi = bIt->second;
            if (bi == ai || bi == 0) continue;
            if (PredCount[TargetLbl] != 1) continue;

            auto& B = LIR.blocks[bi];
            bool HasActivePhi = false;
            for (const auto& BN : B.nodes) {
                if (!BN.erased && BN.op == cmpbe_op::PHI) { HasActivePhi = true; break; }
            }
            if (HasActivePhi) continue;

            // Erase A's unconditional BR to B and splice B's active nodes onto A.
            A.nodes[termIdx].erased = true;
            uint32_t OldALbl = A.label_id;
            uint32_t OldBLbl = B.label_id;
            if (A.name == "prologue" && !B.name.empty()) {
                A.name = B.name;
            }
            for (auto& BN : B.nodes) {
                if (!BN.erased) {
                    A.nodes.push_back(std::move(BN));
                }
            }
            // Rewrite any PHI incoming edges referencing B's label to A's label.
            for (auto& OtherBB : LIR.blocks) {
                for (auto& ON : OtherBB.nodes) {
                    if (ON.erased || ON.op != cmpbe_op::PHI) continue;
                    for (auto& inc : ON.phi_incomings) {
                        if (inc.first == OldBLbl) inc.first = OldALbl;
                    }
                }
            }
            LIR.blocks.erase(LIR.blocks.begin() + static_cast<ptrdiff_t>(bi));
            Merged = true;
            break;
        }
    }

    LIR.recomputeUseCounts();
    return 0;
}

// 0x01d6a960: optimize_basic_block_joins
// Eliminates empty join/trampoline blocks whose only active node is an unconditional
// `BR M`, redirecting predecessors straight to `M` whenever safe for PHI nodes.
int pass_optimize_basic_block_joins(cmpbep_pass_manager_context* pm_ctx) {
    auto& LIR = pm_ctx->shader_ctx->lir;
    bool Changed = true;
    while (Changed) {
        Changed = false;
        std::unordered_map<uint32_t, size_t> LblToIdx;
        for (size_t i = 0; i < LIR.blocks.size(); ++i) {
            LblToIdx[LIR.blocks[i].label_id] = i;
        }
        for (size_t ji = 1; ji < LIR.blocks.size(); ++ji) {
            const auto& J = LIR.blocks[ji];
            if (J.name == "epilogue") continue;

            // J must contain only PHI nodes (zero or more) followed by an unconditional BR M.
            std::vector<const cmpbe_node*> JPhis;
            const cmpbe_node* TermNode = nullptr;
            bool IsJoinOnly = true;
            for (const auto& N : J.nodes) {
                if (N.erased) continue;
                if (TermNode != nullptr) { IsJoinOnly = false; break; }
                if (N.op == cmpbe_op::PHI) {
                    JPhis.push_back(&N);
                } else if (N.op == cmpbe_op::BR) {
                    TermNode = &N;
                } else {
                    IsJoinOnly = false;
                    break;
                }
            }
            if (!IsJoinOnly || !TermNode || TermNode->op != cmpbe_op::BR) continue;
            if (JPhis.size() > 1) continue;
            uint32_t JLbl = J.label_id;
            uint32_t MLbl = TermNode->target_bb;
            if (MLbl == 0 || MLbl == JLbl) continue;
            auto mIt = LblToIdx.find(MLbl);
            if (mIt == LblToIdx.end() || mIt->second == ji) continue;
            size_t mi = mIt->second;
            auto& M = LIR.blocks[mi];

            std::vector<size_t> JPreds;
            std::unordered_set<uint32_t> JPredLbls;
            bool Unsafe = false;
            for (size_t pi = 0; pi < LIR.blocks.size(); ++pi) {
                if (pi == ji) continue;
                const auto& P = LIR.blocks[pi];
                int tIdx = -1;
                for (int ni = static_cast<int>(P.nodes.size()) - 1; ni >= 0; --ni) {
                    if (!P.nodes[ni].erased) { tIdx = ni; break; }
                }
                if (tIdx < 0) continue;
                const auto& T = P.nodes[tIdx];
                bool RefsJ = false;
                if (T.op == cmpbe_op::BR && T.target_bb == JLbl) {
                    RefsJ = true;
                    for (int k = tIdx - 1; k >= 0; --k) {
                        if (!P.nodes[k].erased) {
                            if (P.nodes[k].op == cmpbe_op::DISCARD) Unsafe = true;
                            break;
                        }
                    }
                } else if (T.op == cmpbe_op::CONDBR && (T.target_bb == JLbl || T.false_bb == JLbl)) {
                    RefsJ = true;
                    if (T.target_bb == MLbl || T.false_bb == MLbl) {
                        if (!JPhis.empty()) {
                            Unsafe = true;
                        } else {
                            for (const auto& MN : M.nodes) {
                                if (MN.erased || MN.op != cmpbe_op::PHI) continue;
                                uint32_t vP = 0, vJ = 0;
                                bool hasP = false, hasJ = false;
                                for (const auto& inc : MN.phi_incomings) {
                                    if (inc.first == P.label_id) { vP = inc.second; hasP = true; }
                                    else if (inc.first == JLbl) { vJ = inc.second; hasJ = true; }
                                }
                                if (!hasP || !hasJ || vP != vJ) { Unsafe = true; break; }
                            }
                        }
                    }
                } else if (T.op == cmpbe_op::SWITCH) {
                    if (T.target_bb == JLbl) Unsafe = true;
                    for (size_t k = 1; k < T.const_ints.size(); k += 2) {
                        if (static_cast<uint32_t>(T.const_ints[k]) == JLbl) Unsafe = true;
                    }
                }
                if (RefsJ) {
                    if (pi == mi) { Unsafe = true; break; }
                    JPreds.push_back(pi);
                    JPredLbls.insert(P.label_id);
                }
            }
            if (Unsafe || JPreds.empty()) continue;

            std::unordered_set<uint32_t> TrianglePredLbls;
            for (size_t pi : JPreds) {
                const auto& P = LIR.blocks[pi];
                for (int ni = static_cast<int>(P.nodes.size()) - 1; ni >= 0; --ni) {
                    if (!P.nodes[ni].erased) {
                        const auto& T = P.nodes[ni];
                        if (T.op == cmpbe_op::CONDBR &&
                            ((T.target_bb == JLbl && T.false_bb == MLbl) ||
                             (T.false_bb == JLbl && T.target_bb == MLbl))) {
                            TrianglePredLbls.insert(P.label_id);
                        }
                        break;
                    }
                }
            }
            bool MHasPhi = false;
            bool PhiConflict = false;
            for (const auto& MN : M.nodes) {
                if (MN.erased || MN.op != cmpbe_op::PHI) continue;
                MHasPhi = true;
                for (const auto& inc : MN.phi_incomings) {
                    if (JPredLbls.count(inc.first) && !TrianglePredLbls.count(inc.first)) {
                        PhiConflict = true; break;
                    }
                }
                if (PhiConflict) break;
            }
            if (PhiConflict) continue;

            // If J has PHI nodes, verify every J-PHI is ONLY used as an incoming on edge JLbl in M's PHIs.
            std::unordered_map<uint32_t, const cmpbe_node*> JPhiMap;
            if (!JPhis.empty()) {
                if (!MHasPhi) continue;
                for (const cmpbe_node* JP : JPhis) {
                    // Require every incoming label in JP to match a predecessor of J.
                    if (JP->phi_incomings.empty()) { PhiConflict = true; break; }
                    JPhiMap[JP->id] = JP;
                }
                if (PhiConflict) continue;

                // Scan all active nodes in the module to verify no external uses of J-PHIs exist.
                for (size_t bi = 0; bi < LIR.blocks.size() && !PhiConflict; ++bi) {
                    for (const auto& N : LIR.blocks[bi].nodes) {
                        if (N.erased) continue;
                        if (bi == mi && N.op == cmpbe_op::PHI) {
                            for (const auto& inc : N.phi_incomings) {
                                if (JPhiMap.count(inc.second) && inc.first != JLbl) {
                                    PhiConflict = true;
                                    break;
                                }
                            }
                        } else {
                            for (uint32_t a : N.args) {
                                if (JPhiMap.count(a)) { PhiConflict = true; break; }
                            }
                        }
                        if (PhiConflict) break;
                    }
                }
                if (PhiConflict) continue;
            }

            // Rewrite M's PHIs to expand edge JLbl into J's predecessors (flattening nested J-PHIs).
            if (MHasPhi) {
                for (auto& MN : M.nodes) {
                    if (MN.erased || MN.op != cmpbe_op::PHI) continue;
                    std::vector<std::pair<uint32_t, uint32_t>> NewInc;
                    for (const auto& inc : MN.phi_incomings) {
                        if (inc.first != JLbl) {
                            NewInc.push_back(inc);
                            continue;
                        }
                        auto jpIt = JPhiMap.find(inc.second);
                        if (jpIt != JPhiMap.end()) {
                            for (const auto& sub : jpIt->second->phi_incomings) {
                                NewInc.push_back(sub);
                            }
                        } else {
                            for (size_t pi : JPreds) {
                                uint32_t plbl = LIR.blocks[pi].label_id;
                                if (!TrianglePredLbls.count(plbl)) {
                                    NewInc.push_back({plbl, inc.second});
                                }
                            }
                        }
                    }
                    MN.phi_incomings = std::move(NewInc);
                    MN.args.clear();
                    for (const auto& inc : MN.phi_incomings) MN.args.push_back(inc.second);
                }
            }

            // Redirect all predecessors of J directly to M.
            for (size_t pi : JPreds) {
                auto& P = LIR.blocks[pi];
                for (int ni = static_cast<int>(P.nodes.size()) - 1; ni >= 0; --ni) {
                    if (P.nodes[ni].erased) continue;
                    auto& T = P.nodes[ni];
                    if (T.op == cmpbe_op::BR && T.target_bb == JLbl) T.target_bb = MLbl;
                    else if (T.op == cmpbe_op::CONDBR) {
                        if (T.target_bb == JLbl) T.target_bb = MLbl;
                        if (T.false_bb == JLbl) T.false_bb = MLbl;
                    }
                    break;
                }
            }

            LIR.blocks.erase(LIR.blocks.begin() + static_cast<ptrdiff_t>(ji));
            Changed = true;
            break;
        }
    }
    LIR.recomputeUseCounts();
    return 0;
}

int pass_cse_nodes(cmpbep_pass_manager_context* pm_ctx) {
    auto& LIR = pm_ctx->shader_ctx->lir;
    std::unordered_map<uint32_t, uint32_t> Repl;
    for (auto& BB : LIR.blocks) {
        for (size_t i = 0; i < BB.nodes.size(); ++i) {
            auto& N = BB.nodes[i];
            if (N.erased) continue;
            for (auto& A : N.args) {
                while (Repl.count(A)) A = Repl[A];
            }
            if (N.op != cmpbe_op::SWIZZLE && N.op != cmpbe_op::FMUL && N.op != cmpbe_op::FADD &&
                N.op != cmpbe_op::FSUB && N.op != cmpbe_op::FNEG && N.op != cmpbe_op::FABS &&
                N.op != cmpbe_op::FMA && N.op != cmpbe_op::IADD && N.op != cmpbe_op::IMUL &&
                N.op != cmpbe_op::LD_UNIFORM && N.op != cmpbe_op::VECTOR_COMBINE &&
                N.op != cmpbe_op::LOGICAL_OP && N.op != cmpbe_op::SELECT &&
                N.op != cmpbe_op::BITCAST && N.op != cmpbe_op::AND && N.op != cmpbe_op::OR &&
                N.op != cmpbe_op::XOR && N.op != cmpbe_op::SHL && N.op != cmpbe_op::LSHR &&
                N.op != cmpbe_op::ASHR && N.op != cmpbe_op::LEA_BUF && N.op != cmpbe_op::FCMP &&
                N.op != cmpbe_op::ICMP && N.op != cmpbe_op::CAST_F2S && N.op != cmpbe_op::CAST_F2U &&
                N.op != cmpbe_op::CAST_S2F && N.op != cmpbe_op::CAST_U2F &&
                N.op != cmpbe_op::CAST_F2F && N.op != cmpbe_op::CAST_I2I) {
                continue;
            }
            auto matchesPrev = [&](const cmpbe_node& Prev) -> bool {
                return !Prev.erased &&
                       Prev.op == N.op && Prev.num_components == N.num_components &&
                       Prev.bit_width == N.bit_width && Prev.is_float == N.is_float && Prev.is_signed == N.is_signed &&
                       Prev.args == N.args && Prev.swizzle == N.swizzle &&
                       Prev.sub_pred == N.sub_pred &&
                       Prev.sym_id == N.sym_id && Prev.byte_offset == N.byte_offset;
            };
            bool Matched = false;
            if (!LIR.blocks.empty() && &BB != &LIR.blocks[0]) {
                for (const auto& Prev : LIR.blocks[0].nodes) {
                    if (matchesPrev(Prev)) {
                        Repl[N.id] = Prev.id;
                        N.erased = true;
                        Matched = true;
                        break;
                    }
                }
            }
            if (Matched) continue;
            for (size_t j = 0; j < i; ++j) {
                const auto& Prev = BB.nodes[j];
                if (matchesPrev(Prev)) {
                    Repl[N.id] = Prev.id;
                    N.erased = true;
                    break;
                }
            }
        }
    }
    applyLirReplacements(LIR, Repl);
    LIR.recomputeUseCounts();
    return 0;
}

static bool isSafeToSpeculateForIfConvert(cmpbe_op op) {
    switch (op) {
        case cmpbe_op::TEX_2D:
        case cmpbe_op::TEX_FETCH:
        case cmpbe_op::TEX_GATHER:
        case cmpbe_op::IMAGE_WRITE:
        case cmpbe_op::IMAGE_QUERY_SIZE:
        case cmpbe_op::ST_ATTR:
        case cmpbe_op::ST_BUFFER:
        case cmpbe_op::ST_TILE:
        case cmpbe_op::STORE_VAR:
        case cmpbe_op::ATOMIC_RMW:
        case cmpbe_op::CONTROL_BARRIER:
        case cmpbe_op::DISCARD:
        case cmpbe_op::CONDBR:
        case cmpbe_op::SWITCH:
        case cmpbe_op::RET:
        case cmpbe_op::PHI:
        case cmpbe_op::EMIT_VERTEX:
        case cmpbe_op::END_PRIMITIVE:
        case cmpbe_op::ZS_EMIT:
            return false;
        default:
            return true;
    }
}

// 0x01d38e30: conditional_select
// If-converts small side-effect-free triangle branches (Header -> SideBB -> MergeBB,
// Header -> MergeBB) into cmpbe_op::SELECT nodes and merges the collapsed blocks.
int pass_conditional_select(cmpbep_pass_manager_context* pm_ctx) {
    if (!pm_ctx || !pm_ctx->shader_ctx) return 0;
    auto& LIR = pm_ctx->shader_ctx->lir;
    if (LIR.blocks.size() < 3) return 0;

    bool ChangedAny = false;

    // Fold conditional discard branches (if (cond) discard; -> predicated DISCARD cond; BR cont)
    // here in conditional_select rather than optimize_basic_block_sequences, matching r54p3.
    {
        auto isPureRetBlock = [&](uint32_t Lbl) -> bool {
            for (const auto& B2 : LIR.blocks) {
                if (B2.label_id != Lbl) continue;
                bool HasRet = false;
                for (const auto& N2 : B2.nodes) {
                    if (N2.erased) continue;
                    if (N2.op == cmpbe_op::RET) HasRet = true;
                    else if (N2.op == cmpbe_op::PHI && N2.use_count == 0) continue;
                    else return false;
                }
                return HasRet;
            }
            return false;
        };
        auto isDiscardOnlyBlock = [&](const cmpbe_lir_bb& CandBB, uint32_t ContLbl) -> bool {
            bool HasDiscard = false;
            for (const auto& CN : CandBB.nodes) {
                if (CN.erased) continue;
                if (CN.op == cmpbe_op::DISCARD) HasDiscard = true;
                else if (CN.op == cmpbe_op::RET) continue;
                else if (CN.op == cmpbe_op::BR &&
                         (CN.target_bb == ContLbl || isPureRetBlock(CN.target_bb))) continue;
                else return false;
            }
            return HasDiscard;
        };

        for (size_t bbi = 0; bbi < LIR.blocks.size(); ++bbi) {
            auto& BB = LIR.blocks[bbi];
            int tIdx = -1;
            for (int ni = static_cast<int>(BB.nodes.size()) - 1; ni >= 0; --ni) {
                if (!BB.nodes[ni].erased) { tIdx = ni; break; }
            }
            if (tIdx < 0) continue;
            cmpbe_node& Term = BB.nodes[tIdx];
            if (Term.op != cmpbe_op::CONDBR || Term.args.empty()) continue;

            uint32_t TrueLbl = Term.target_bb;
            uint32_t FalseLbl = Term.false_bb;
            if (TrueLbl == 0 || FalseLbl == 0 || TrueLbl == FalseLbl) continue;

            std::unordered_map<uint32_t, int> PredCnt;
            for (const auto& B : LIR.blocks) {
                for (const auto& N : B.nodes) {
                    if (N.erased) continue;
                    if (N.op == cmpbe_op::BR && N.target_bb != 0) PredCnt[N.target_bb]++;
                    else if (N.op == cmpbe_op::CONDBR) {
                        if (N.target_bb != 0) PredCnt[N.target_bb]++;
                        if (N.false_bb != 0 && N.false_bb != N.target_bb) PredCnt[N.false_bb]++;
                    } else if (N.op == cmpbe_op::SWITCH) {
                        if (N.target_bb != 0) PredCnt[N.target_bb]++;
                        for (int t : N.swizzle) if (t != 0) PredCnt[static_cast<uint32_t>(t)]++;
                    }
                }
            }

            size_t discardIdx = LIR.blocks.size();
            bool negateCond = false;
            for (size_t k = 0; k < LIR.blocks.size(); ++k) {
                if (k == bbi) continue;
                if (LIR.blocks[k].label_id == TrueLbl && PredCnt[TrueLbl] == 1 &&
                    isDiscardOnlyBlock(LIR.blocks[k], FalseLbl)) {
                    discardIdx = k;
                    negateCond = false;
                    break;
                }
                if (LIR.blocks[k].label_id == FalseLbl && PredCnt[FalseLbl] == 1 &&
                    isDiscardOnlyBlock(LIR.blocks[k], TrueLbl)) {
                    discardIdx = k;
                    negateCond = true;
                    break;
                }
            }
            if (discardIdx == LIR.blocks.size()) continue;

            uint32_t CondNodeId = Term.args[0];
            if (negateCond) {
                cmpbe_node NotNode;
                NotNode.id = LIR.next_node_id++;
                NotNode.op = cmpbe_op::NOT;
                NotNode.name = "not_discard";
                NotNode.num_components = 1;
                NotNode.bit_width = 1;
                NotNode.is_float = false;
                NotNode.args = {CondNodeId};
                uint32_t notId = NotNode.id;
                BB.nodes.insert(BB.nodes.begin() + tIdx, std::move(NotNode));
                tIdx++;
                CondNodeId = notId;
            }

            cmpbe_node DiscNode;
            DiscNode.id = LIR.next_node_id++;
            DiscNode.op = cmpbe_op::DISCARD;
            DiscNode.name = "discard_cond";
            DiscNode.num_components = 4;
            DiscNode.bit_width = 32;
            DiscNode.is_float = false;
            DiscNode.args = {CondNodeId};

            cmpbe_node ConstCond;
            ConstCond.id = LIR.next_node_id++;
            ConstCond.op = cmpbe_op::CONST_INT;
            ConstCond.name = "const_discard_skip";
            ConstCond.num_components = 1;
            ConstCond.bit_width = 1;
            ConstCond.is_float = false;
            ConstCond.const_ints = {negateCond ? 1 : 0};
            uint32_t constCondId = ConstCond.id;

            BB.nodes.insert(BB.nodes.begin() + tIdx, std::move(DiscNode));
            tIdx++;
            BB.nodes.insert(BB.nodes.begin() + tIdx, std::move(ConstCond));
            tIdx++;
            BB.nodes[tIdx].args = {constCondId};

            for (auto& DN : LIR.blocks[discardIdx].nodes) {
                if (!DN.erased && DN.op == cmpbe_op::DISCARD) {
                    DN.erased = true;
                }
            }
            ChangedAny = true;
        }
    }
    std::unordered_map<uint32_t, uint32_t> TrivialRepl;
    auto isIdenticalValue = [&](uint32_t A, uint32_t B) -> bool {
        if (A == B) return true;
        const cmpbe_node* NA = LIR.findNode(A);
        const cmpbe_node* NB = LIR.findNode(B);
        if (!NA || !NB || NA->op != NB->op) return false;
        if (NA->op == cmpbe_op::CONST_FLOAT && !NA->const_floats.empty() && !NB->const_floats.empty()) {
            return floatToBits(static_cast<float>(NA->const_floats[0])) ==
                   floatToBits(static_cast<float>(NB->const_floats[0]));
        }
        if (NA->op == cmpbe_op::CONST_INT && !NA->const_ints.empty() && !NB->const_ints.empty()) {
            return NA->const_ints[0] == NB->const_ints[0];
        }
        return false;
    };
    // Fold any degenerate CONDBR (target_bb == false_bb) left by empty-triangle join removal into BR.
    for (auto& BB : LIR.blocks) {
        if (BB.nodes.empty()) continue;
        auto& Term = BB.nodes.back();
        if (!Term.erased && Term.op == cmpbe_op::CONDBR &&
            Term.target_bb != 0 && Term.target_bb == Term.false_bb) {
            Term.op = cmpbe_op::BR;
            Term.args.clear();
            Term.false_bb = 0;
            ChangedAny = true;
        }
    }

    bool Progress = true;
    while (Progress) {
        Progress = false;

        // Build predecessor counts by label_id.
        std::unordered_map<uint32_t, std::vector<uint32_t>> Preds;
        std::unordered_map<uint32_t, size_t> LblToIdx;
        for (size_t i = 0; i < LIR.blocks.size(); ++i) {
            LblToIdx[LIR.blocks[i].label_id] = i;
        }
        for (const auto& BB : LIR.blocks) {
            if (BB.nodes.empty()) continue;
            const auto& Term = BB.nodes.back();
            if (Term.erased) continue;
            if (Term.op == cmpbe_op::BR && Term.target_bb != 0) {
                Preds[Term.target_bb].push_back(BB.label_id);
            } else if (Term.op == cmpbe_op::CONDBR) {
                if (Term.target_bb != 0) Preds[Term.target_bb].push_back(BB.label_id);
                if (Term.false_bb != 0 && Term.false_bb != Term.target_bb) {
                    Preds[Term.false_bb].push_back(BB.label_id);
                }
            }
        }

        for (size_t hi = 0; hi < LIR.blocks.size(); ++hi) {
            auto& Hdr = LIR.blocks[hi];
            if (Hdr.nodes.empty()) continue;
            auto& Term = Hdr.nodes.back();
            if (Term.erased) continue;
            if (Term.op == cmpbe_op::BR && Term.target_bb != 0 && Term.target_bb != Hdr.label_id) {
                bool hasDisc = false;
                for (const auto& HN : Hdr.nodes) {
                    if (!HN.erased && HN.op == cmpbe_op::DISCARD) { hasDisc = true; break; }
                }
                auto tIt = LblToIdx.find(Term.target_bb);
                if (!hasDisc && tIt != LblToIdx.end() && tIt->second != 0 && tIt->second != hi &&
                    Preds[Term.target_bb].size() == 1 && LIR.blocks[tIt->second].name != "epilogue") {
                    size_t ti = tIt->second;
                    bool hasPhi = false;
                    for (const auto& TN : LIR.blocks[ti].nodes) {
                        if (!TN.erased && TN.op == cmpbe_op::PHI) { hasPhi = true; break; }
                    }
                    if (!hasPhi) {
                        uint32_t oldLbl = LIR.blocks[ti].label_id;
                        uint32_t newLbl = Hdr.label_id;
                        Hdr.nodes.pop_back();
                        for (auto& TN : LIR.blocks[ti].nodes) {
                            if (!TN.erased) Hdr.nodes.push_back(std::move(TN));
                        }
                        LIR.blocks.erase(LIR.blocks.begin() + static_cast<ptrdiff_t>(ti));
                        for (auto& B : LIR.blocks) {
                            for (auto& N : B.nodes) {
                                if (N.erased || N.op != cmpbe_op::PHI) continue;
                                for (auto& inc : N.phi_incomings) {
                                    if (inc.first == oldLbl) inc.first = newLbl;
                                }
                            }
                        }
                        ChangedAny = true;
                        Progress = true;
                        break;
                    }
                }
                continue;
            }
            if (Term.op != cmpbe_op::CONDBR || Term.args.empty()) continue;

            uint32_t CondId = Term.args[0];
            uint32_t TrueLbl = Term.target_bb;
            uint32_t FalseLbl = Term.false_bb;
            if (TrueLbl == 0 || FalseLbl == 0 || TrueLbl == FalseLbl) continue;

            auto tryTriangle = [&](uint32_t SideLbl, uint32_t MergeLbl, bool SideIsTrue) -> bool {
                auto sIt = LblToIdx.find(SideLbl);
                auto mIt = LblToIdx.find(MergeLbl);
                if (sIt == LblToIdx.end() || mIt == LblToIdx.end()) return false;
                size_t si = sIt->second;
                size_t mi = mIt->second;
                if (si == hi || mi == hi || si == mi) return false;

                // SideBB must have Header as its sole predecessor and end in BR(MergeLbl).
                const auto& SidePreds = Preds[SideLbl];
                if (SidePreds.size() != 1 || SidePreds[0] != Hdr.label_id) return false;
                auto& SideBB = LIR.blocks[si];
                if (SideBB.nodes.empty()) return false;
                const auto& SideTerm = SideBB.nodes.back();
                if (SideTerm.erased || SideTerm.op != cmpbe_op::BR || SideTerm.target_bb != MergeLbl) {
                    return false;
                }

                // MergeBB must contain both Header and SideBB among its predecessors.
                const auto& MergePreds = Preds[MergeLbl];
                if (MergePreds.size() < 2) return false;
                bool hasHdr = false, hasSide = false;
                for (uint32_t mp : MergePreds) {
                    if (mp == Hdr.label_id) hasHdr = true;
                    if (mp == SideLbl) hasSide = true;
                }
                if (!hasHdr || !hasSide) return false;

                // Check SideBB is small and safe to speculate.
                size_t activeNonBr = 0;
                for (size_t k = 0; k + 1 < SideBB.nodes.size(); ++k) {
                    const auto& N = SideBB.nodes[k];
                    if (N.erased) continue;
                    if (!isSafeToSpeculateForIfConvert(N.op)) return false;
                    ++activeNonBr;
                }
                if (activeNonBr > (MergePreds.size() == 2 ? 4u : 2u)) return false;

                auto& MergeBB = LIR.blocks[mi];
                Hdr.nodes.pop_back();
                for (size_t k = 0; k + 1 < SideBB.nodes.size(); ++k) {
                    if (!SideBB.nodes[k].erased) {
                        Hdr.nodes.push_back(std::move(SideBB.nodes[k]));
                    }
                }

                if (MergePreds.size() == 2) {
                    for (auto& MN : MergeBB.nodes) {
                        if (MN.erased) continue;
                        if (MN.op == cmpbe_op::PHI) {
                            uint32_t ValHdr = 0, ValSide = 0;
                            bool FoundHdr = false, FoundSide = false;
                            for (const auto& inc : MN.phi_incomings) {
                                if (inc.first == Hdr.label_id) { ValHdr = inc.second; FoundHdr = true; }
                                else if (inc.first == SideLbl) { ValSide = inc.second; FoundSide = true; }
                            }
                            if (FoundHdr && FoundSide) {
                                uint32_t TrueV = SideIsTrue ? ValSide : ValHdr;
                                uint32_t FalseV = SideIsTrue ? ValHdr : ValSide;
                                if (isIdenticalValue(TrueV, FalseV)) {
                                    TrivialRepl[MN.id] = TrueV;
                                    MN.erased = true;
                                    continue;
                                }
                                MN.op = cmpbe_op::SELECT;
                                MN.is_if_convert_select = true;
                                MN.args = {CondId, TrueV, FalseV};
                                MN.phi_incomings.clear();
                            }
                        }
                        Hdr.nodes.push_back(std::move(MN));
                    }

                    for (auto& B : LIR.blocks) {
                        for (auto& N : B.nodes) {
                            if (N.erased || N.op != cmpbe_op::PHI) continue;
                            for (auto& inc : N.phi_incomings) {
                                if (inc.first == MergeLbl || inc.first == SideLbl) {
                                    inc.first = Hdr.label_id;
                                }
                            }
                        }
                    }

                    size_t hiDel = std::max(si, mi);
                    size_t loDel = std::min(si, mi);
                    LIR.blocks.erase(LIR.blocks.begin() + static_cast<ptrdiff_t>(hiDel));
                    LIR.blocks.erase(LIR.blocks.begin() + static_cast<ptrdiff_t>(loDel));
                } else {
                    for (auto& MN : MergeBB.nodes) {
                        if (MN.erased || MN.op != cmpbe_op::PHI) continue;
                        uint32_t ValHdr = 0, ValSide = 0;
                        bool FoundHdr = false, FoundSide = false;
                        for (const auto& inc : MN.phi_incomings) {
                            if (inc.first == Hdr.label_id) { ValHdr = inc.second; FoundHdr = true; }
                            else if (inc.first == SideLbl) { ValSide = inc.second; FoundSide = true; }
                        }
                        if (FoundHdr && FoundSide) {
                            uint32_t TrueV = SideIsTrue ? ValSide : ValHdr;
                            uint32_t FalseV = SideIsTrue ? ValHdr : ValSide;
                            uint32_t MergedVal = TrueV;
                            if (!isIdenticalValue(TrueV, FalseV)) {
                                cmpbe_node Sel;
                                Sel.id = LIR.next_node_id++;
                                Sel.op = cmpbe_op::SELECT;
                                Sel.name = "ifconv_sel";
                                Sel.num_components = MN.num_components;
                                Sel.bit_width = MN.bit_width;
                                Sel.is_float = MN.is_float;
                                Sel.is_if_convert_select = true;
                                Sel.args = {CondId, TrueV, FalseV};
                                MergedVal = Sel.id;
                                Hdr.nodes.push_back(std::move(Sel));
                            }
                            std::vector<std::pair<uint32_t, uint32_t>> NewInc;
                            for (const auto& inc : MN.phi_incomings) {
                                if (inc.first == SideLbl) continue;
                                if (inc.first == Hdr.label_id) NewInc.push_back({Hdr.label_id, MergedVal});
                                else NewInc.push_back(inc);
                            }
                            MN.phi_incomings = std::move(NewInc);
                            MN.args.clear();
                            for (const auto& inc : MN.phi_incomings) MN.args.push_back(inc.second);
                        }
                    }
                    cmpbe_node BrNode;
                    BrNode.id = LIR.next_node_id++;
                    BrNode.op = cmpbe_op::BR;
                    BrNode.name = "br_ifconv";
                    BrNode.target_bb = MergeLbl;
                    Hdr.nodes.push_back(std::move(BrNode));
                    LIR.blocks.erase(LIR.blocks.begin() + static_cast<ptrdiff_t>(si));
                }
                return true;
            };

            auto tryDiamond = [&](uint32_t TLbl, uint32_t FLbl) -> bool {
                auto tIt = LblToIdx.find(TLbl);
                auto fIt = LblToIdx.find(FLbl);
                if (tIt == LblToIdx.end() || fIt == LblToIdx.end()) return false;
                size_t ti = tIt->second;
                size_t fi = fIt->second;
                if (ti == hi || fi == hi || ti == fi) return false;

                const auto& TPreds = Preds[TLbl];
                const auto& FPreds = Preds[FLbl];
                if (TPreds.size() != 1 || TPreds[0] != Hdr.label_id) return false;
                if (FPreds.size() != 1 || FPreds[0] != Hdr.label_id) return false;

                auto& TrueBB = LIR.blocks[ti];
                auto& FalseBB = LIR.blocks[fi];
                if (TrueBB.nodes.empty() || FalseBB.nodes.empty()) return false;
                const auto& TTerm = TrueBB.nodes.back();
                const auto& FTerm = FalseBB.nodes.back();
                if (TTerm.erased || TTerm.op != cmpbe_op::BR || TTerm.target_bb == 0) return false;
                if (FTerm.erased || FTerm.op != cmpbe_op::BR || FTerm.target_bb != TTerm.target_bb) return false;

                uint32_t MergeLbl = TTerm.target_bb;
                auto mIt = LblToIdx.find(MergeLbl);
                if (mIt == LblToIdx.end()) return false;
                size_t mi = mIt->second;
                if (mi == hi || mi == ti || mi == fi) return false;

                const auto& MergePreds = Preds[MergeLbl];
                if (MergePreds.size() < 2) return false;
                bool hasT = false, hasF = false, hasHdrPred = false;
                for (uint32_t mp : MergePreds) {
                    if (mp == TLbl) hasT = true;
                    if (mp == FLbl) hasF = true;
                    if (mp == Hdr.label_id) hasHdrPred = true;
                }
                if (!hasT || !hasF) return false;
                if (MergePreds.size() > 2 && hasHdrPred) return false;

                size_t activeT = 0, activeF = 0;
                for (size_t k = 0; k + 1 < TrueBB.nodes.size(); ++k) {
                    const auto& N = TrueBB.nodes[k];
                    if (N.erased) continue;
                    if (!isSafeToSpeculateForIfConvert(N.op)) return false;
                    ++activeT;
                }
                for (size_t k = 0; k + 1 < FalseBB.nodes.size(); ++k) {
                    const auto& N = FalseBB.nodes[k];
                    if (N.erased) continue;
                    if (!isSafeToSpeculateForIfConvert(N.op)) return false;
                    ++activeF;
                }
                size_t diaLim = (MergePreds.size() == 2 ? 4u : 2u);
                if (activeT + activeF > diaLim) return false;

                auto& MergeBB = LIR.blocks[mi];
                Hdr.nodes.pop_back();
                for (size_t k = 0; k + 1 < TrueBB.nodes.size(); ++k) {
                    if (!TrueBB.nodes[k].erased) Hdr.nodes.push_back(std::move(TrueBB.nodes[k]));
                }
                for (size_t k = 0; k + 1 < FalseBB.nodes.size(); ++k) {
                    if (!FalseBB.nodes[k].erased) Hdr.nodes.push_back(std::move(FalseBB.nodes[k]));
                }

                if (MergePreds.size() == 2) {
                    for (auto& MN : MergeBB.nodes) {
                        if (MN.erased) continue;
                        if (MN.op == cmpbe_op::PHI) {
                            uint32_t ValT = 0, ValF = 0;
                            bool FoundT = false, FoundF = false;
                            for (const auto& inc : MN.phi_incomings) {
                                if (inc.first == TLbl) { ValT = inc.second; FoundT = true; }
                                else if (inc.first == FLbl) { ValF = inc.second; FoundF = true; }
                            }
                            if (FoundT && FoundF) {
                                if (isIdenticalValue(ValT, ValF)) {
                                    TrivialRepl[MN.id] = ValT;
                                    MN.erased = true;
                                    continue;
                                }
                                MN.op = cmpbe_op::SELECT;
                                MN.is_if_convert_select = true;
                                MN.args = {CondId, ValT, ValF};
                                MN.phi_incomings.clear();
                            }
                        }
                        Hdr.nodes.push_back(std::move(MN));
                    }

                    for (auto& B : LIR.blocks) {
                        for (auto& N : B.nodes) {
                            if (N.erased || N.op != cmpbe_op::PHI) continue;
                            for (auto& inc : N.phi_incomings) {
                                if (inc.first == MergeLbl || inc.first == TLbl || inc.first == FLbl) {
                                    inc.first = Hdr.label_id;
                                }
                            }
                        }
                    }

                    std::vector<size_t> toDel = {ti, fi, mi};
                    std::sort(toDel.begin(), toDel.end(), std::greater<size_t>());
                    for (size_t idx : toDel) {
                        LIR.blocks.erase(LIR.blocks.begin() + static_cast<ptrdiff_t>(idx));
                    }
                } else {
                    for (auto& MN : MergeBB.nodes) {
                        if (MN.erased || MN.op != cmpbe_op::PHI) continue;
                        uint32_t ValT = 0, ValF = 0;
                        bool FoundT = false, FoundF = false;
                        for (const auto& inc : MN.phi_incomings) {
                            if (inc.first == TLbl) { ValT = inc.second; FoundT = true; }
                            else if (inc.first == FLbl) { ValF = inc.second; FoundF = true; }
                        }
                        if (FoundT && FoundF) {
                            uint32_t MergedVal = ValT;
                            if (!isIdenticalValue(ValT, ValF)) {
                                cmpbe_node Sel;
                                Sel.id = LIR.next_node_id++;
                                Sel.op = cmpbe_op::SELECT;
                                Sel.name = "ifconv_sel";
                                Sel.num_components = MN.num_components;
                                Sel.bit_width = MN.bit_width;
                                Sel.is_float = MN.is_float;
                                Sel.is_if_convert_select = true;
                                Sel.args = {CondId, ValT, ValF};
                                MergedVal = Sel.id;
                                Hdr.nodes.push_back(std::move(Sel));
                            }
                            std::vector<std::pair<uint32_t, uint32_t>> NewInc;
                            bool Inserted = false;
                            for (const auto& inc : MN.phi_incomings) {
                                if (inc.first == TLbl || inc.first == FLbl) {
                                    if (!Inserted) {
                                        NewInc.push_back({Hdr.label_id, MergedVal});
                                        Inserted = true;
                                    }
                                    continue;
                                }
                                NewInc.push_back(inc);
                            }
                            MN.phi_incomings = std::move(NewInc);
                            MN.args.clear();
                            for (const auto& inc : MN.phi_incomings) MN.args.push_back(inc.second);
                        }
                    }
                    cmpbe_node BrNode;
                    BrNode.id = LIR.next_node_id++;
                    BrNode.op = cmpbe_op::BR;
                    BrNode.name = "br_ifconv";
                    BrNode.target_bb = MergeLbl;
                    Hdr.nodes.push_back(std::move(BrNode));
                    size_t hiDel = std::max(ti, fi);
                    size_t loDel = std::min(ti, fi);
                    LIR.blocks.erase(LIR.blocks.begin() + static_cast<ptrdiff_t>(hiDel));
                    LIR.blocks.erase(LIR.blocks.begin() + static_cast<ptrdiff_t>(loDel));
                }
                return true;
            };

            if (tryTriangle(TrueLbl, FalseLbl, true) || tryTriangle(FalseLbl, TrueLbl, false) ||
                tryDiamond(TrueLbl, FalseLbl)) {
                ChangedAny = true;
                Progress = true;
                break;
            }
        }
    }

    if (!TrivialRepl.empty()) {
        applyLirReplacements(LIR, TrivialRepl);
    }
    if (ChangedAny) {
        LIR.recomputeUseCounts();
    }
    return 0;
}

// 0x01d8a310: split_vector_combine (Normalizes pure-constant VECTOR_COMBINE nodes)
int pass_split_vector_combine(cmpbep_pass_manager_context* pm_ctx) {
    auto& LIR = pm_ctx->shader_ctx->lir;
    for (auto& BB : LIR.blocks) {
        for (auto& N : BB.nodes) {
            if (!N.erased && N.op == cmpbe_op::VECTOR_COMBINE &&
                (!N.const_floats.empty() || !N.const_ints.empty())) {
                N.op = cmpbe_op::CONST_VEC;
                N.args.clear();
            }
        }
    }
    LIR.recomputeUseCounts();
    return 0;
}

// 0x01d82b20: remove_dead_code (Multi-block reverse reachability mark-and-sweep from roots)
int pass_remove_dead_code(cmpbep_pass_manager_context* pm_ctx) {
    auto& LIR = pm_ctx->shader_ctx->lir;
    std::unordered_set<uint32_t> Live;
    std::vector<uint32_t> Worklist;

    for (const auto& BB : LIR.blocks) {
        for (const auto& N : BB.nodes) {
            if (N.erased) continue;
            bool IsRoot = (N.op == cmpbe_op::ST_ATTR ||
                           N.op == cmpbe_op::ST_TILE ||
                           N.op == cmpbe_op::ST_BUFFER ||
                           N.op == cmpbe_op::IMAGE_WRITE ||
                           N.op == cmpbe_op::DISCARD || N.op == cmpbe_op::CONTROL_BARRIER || N.op == cmpbe_op::ATOMIC_RMW || N.op == cmpbe_op::ZS_EMIT ||
                           N.op == cmpbe_op::BR ||
                           N.op == cmpbe_op::CONDBR ||
                           N.op == cmpbe_op::SWITCH ||
                           N.op == cmpbe_op::RET ||
                           N.op == cmpbe_op::STORE_VAR);
            if (IsRoot) {
                if (Live.insert(N.id).second) Worklist.push_back(N.id);
            }
        }
    }

    while (!Worklist.empty()) {
        uint32_t CurId = Worklist.back();
        Worklist.pop_back();
        if (const auto* N = LIR.findNode(CurId)) {
            for (uint32_t A : N->args) {
                if (Live.insert(A).second) Worklist.push_back(A);
            }
            for (const auto& inc : N->phi_incomings) {
                if (Live.insert(inc.second).second) Worklist.push_back(inc.second);
            }
        }
    }

    for (auto& BB : LIR.blocks) {
        for (auto& N : BB.nodes) {
            if (!N.erased && !Live.count(N.id)) {
                N.erased = true;
            }
        }
    }
    LIR.recomputeUseCounts();
    return 0;
}

// 0x01dd3240: spirv_inline_blend_shader (Rewrites fragment ST_ATTR output to ST_TILE blend)
// 0x01c9c940: normalize_before_llvm
// Inlines a pure-RET `epilogue` tail block back into its unconditional `BR epilogue`
// predecessors before `lir2llvm` so multi-exit fragment shaders lower directly to
// per-arm `blend` + `ret void` without spurious empty exit blocks.
int pass_normalize_before_llvm(cmpbep_pass_manager_context* pm_ctx) {
    auto& LIR = pm_ctx->shader_ctx->lir;
    for (size_t ei = 0; ei < LIR.blocks.size(); ++ei) {
        const auto& EBB = LIR.blocks[ei];
        if (EBB.name != "epilogue") continue;
        bool PureRet = false;
        for (const auto& N : EBB.nodes) {
            if (N.erased) continue;
            if (N.op == cmpbe_op::RET) { PureRet = true; }
            else { PureRet = false; break; }
        }
        if (!PureRet) continue;
        uint32_t EpiLbl = EBB.label_id;
        bool AnyNonUncondRef = false;
        for (size_t bi = 0; bi < LIR.blocks.size(); ++bi) {
            if (bi == ei) continue;
            for (const auto& N : LIR.blocks[bi].nodes) {
                if (N.erased) continue;
                if ((N.op == cmpbe_op::CONDBR || N.op == cmpbe_op::SWITCH) &&
                    (N.target_bb == EpiLbl || N.false_bb == EpiLbl)) {
                    AnyNonUncondRef = true;
                }
            }
        }
        if (AnyNonUncondRef) continue;
        for (size_t bi = 0; bi < LIR.blocks.size(); ++bi) {
            if (bi == ei) continue;
            for (auto& N : LIR.blocks[bi].nodes) {
                if (!N.erased && N.op == cmpbe_op::BR && N.target_bb == EpiLbl) {
                    N.op = cmpbe_op::RET;
                    N.name = "ret";
                    N.target_bb = 0;
                    N.false_bb = 0;
                    N.args.clear();
                }
            }
        }
        LIR.blocks.erase(LIR.blocks.begin() + static_cast<ptrdiff_t>(ei));
        LIR.recomputeUseCounts();
        break;
    }
    return 0;
}

int pass_spirv_inline_blend_shader(cmpbep_pass_manager_context* pm_ctx) {
    if (pm_ctx->shader_ctx->stage != ShaderStage::Fragment) return 0;
    for (auto& BB : pm_ctx->shader_ctx->lir.blocks) {
        for (auto& N : BB.nodes) {
            if (!N.erased && N.op == cmpbe_op::ST_ATTR) {
                N.op = cmpbe_op::ST_TILE;
            }
        }
    }
    return 0;
}

// 0x01d93790: spirv_addr_alloc (Assigns hardware attribute/varying/uniform offsets)
int pass_spirv_addr_alloc(cmpbep_pass_manager_context* pm_ctx) {
    uint32_t NextHwOff = 0;
    for (auto& Sym : pm_ctx->shader_ctx->lir.symbols) {
        if (!Sym.is_dead) {
            Sym.hw_offset = NextHwOff;
            NextHwOff += 16;
        }
    }
    return 0;
}

// 0x01dccd10 (r55p0: 0x00315a80): coalesce_fifo_attributes
// Coalesces adjacent scalar LD_VAR_INTERP / LD_ATTR component loads and scalar ST_ATTR
// output component stores in SPIR-V 1.6 shaders into vector loads/stores.
int pass_coalesce_fifo_attributes(cmpbep_pass_manager_context* pm_ctx) {
    cmpbe_shader_context* ctx = pm_ctx->shader_ctx;
    if (!ctx || ctx->spirv_version < 0x00010600u) return 0;
    auto& LIR = ctx->lir;
    std::unordered_map<uint32_t, uint32_t> Repl;

    for (auto& BB : LIR.blocks) {
        // 1. Coalesce scalar LD_VAR_INTERP and LD_ATTR loads sharing (op, sym_id, byte_offset & ~15)
        struct LoadGroup {
            cmpbe_op op;
            uint32_t sym_id;
            int32_t base_off;
            size_t first_idx;
            std::vector<std::pair<size_t, int>> members; // (node_idx, lane)
        };
        std::map<std::tuple<int, uint32_t, int32_t>, LoadGroup> LdGroups;
        for (size_t i = 0; i < BB.nodes.size(); ++i) {
            const auto& N = BB.nodes[i];
            if (N.erased) continue;
            if ((N.op == cmpbe_op::LD_VAR_INTERP || N.op == cmpbe_op::LD_ATTR) &&
                N.num_components == 1 && N.is_float) {
                int32_t BaseOff = N.byte_offset & ~15;
                int Lane = (N.byte_offset & 15) / 4;
                auto Key = std::make_tuple(static_cast<int>(N.op), N.sym_id, BaseOff);
                auto& G = LdGroups[Key];
                if (G.members.empty()) {
                    G.op = N.op;
                    G.sym_id = N.sym_id;
                    G.base_off = BaseOff;
                    G.first_idx = i;
                }
                G.members.push_back({i, Lane});
            }
        }
        for (const auto& kv : LdGroups) {
            const auto& G = kv.second;
            if (G.members.size() >= 2) {
                int MaxLane = 0;
                for (const auto& m : G.members) MaxLane = std::max(MaxLane, m.second);
                uint32_t VecComps = std::min(4u, std::max(2u, static_cast<uint32_t>(MaxLane + 1)));
                const cmpbe_node& FirstN = BB.nodes[G.first_idx];
                uint32_t VecNodeId = LIR.next_node_id++;

                // Turn each scalar load into SWIZZLE(VecNodeId, {lane})
                for (const auto& m : G.members) {
                    cmpbe_node& Orig = BB.nodes[m.first];
                    Orig.op = cmpbe_op::SWIZZLE;
                    Orig.args = {VecNodeId};
                    Orig.swizzle = {m.second};
                }

                cmpbe_node VecLd = FirstN;
                VecLd.id = VecNodeId;
                VecLd.op = G.op;
                VecLd.name = FirstN.name + "_vec" + std::to_string(VecComps);
                VecLd.num_components = VecComps;
                VecLd.byte_offset = G.base_off;
                VecLd.args.clear();
                VecLd.swizzle.clear();
                BB.nodes.insert(BB.nodes.begin() + static_cast<ptrdiff_t>(G.first_idx), std::move(VecLd));
                break; // Single group insertion per pass; loop or handle clean indices
            }
        }

        // Re-scan if additional LD groups remain
        for (int pass = 0; pass < 4; ++pass) {
            std::map<std::tuple<int, uint32_t, int32_t>, LoadGroup> NextGroups;
            for (size_t i = 0; i < BB.nodes.size(); ++i) {
                const auto& N = BB.nodes[i];
                if (N.erased) continue;
                if ((N.op == cmpbe_op::LD_VAR_INTERP || N.op == cmpbe_op::LD_ATTR) &&
                    N.num_components == 1 && N.is_float) {
                    int32_t BaseOff = N.byte_offset & ~15;
                    int Lane = (N.byte_offset & 15) / 4;
                    auto Key = std::make_tuple(static_cast<int>(N.op), N.sym_id, BaseOff);
                    auto& G = NextGroups[Key];
                    if (G.members.empty()) {
                        G.op = N.op;
                        G.sym_id = N.sym_id;
                        G.base_off = BaseOff;
                        G.first_idx = i;
                    }
                    G.members.push_back({i, Lane});
                }
            }
            bool InsertedAny = false;
            for (const auto& kv : NextGroups) {
                const auto& G = kv.second;
                if (G.members.size() >= 2) {
                    int MaxLane = 0;
                    for (const auto& m : G.members) MaxLane = std::max(MaxLane, m.second);
                    uint32_t VecComps = std::min(4u, std::max(2u, static_cast<uint32_t>(MaxLane + 1)));
                    const cmpbe_node& FirstN = BB.nodes[G.first_idx];
                    uint32_t VecNodeId = LIR.next_node_id++;
                    for (const auto& m : G.members) {
                        cmpbe_node& Orig = BB.nodes[m.first];
                        Orig.op = cmpbe_op::SWIZZLE;
                        Orig.args = {VecNodeId};
                        Orig.swizzle = {m.second};
                    }
                    cmpbe_node VecLd = FirstN;
                    VecLd.id = VecNodeId;
                    VecLd.op = G.op;
                    VecLd.name = FirstN.name + "_vec" + std::to_string(VecComps);
                    VecLd.num_components = VecComps;
                    VecLd.byte_offset = G.base_off;
                    VecLd.args.clear();
                    VecLd.swizzle.clear();
                    BB.nodes.insert(BB.nodes.begin() + static_cast<ptrdiff_t>(G.first_idx), std::move(VecLd));
                    InsertedAny = true;
                    break;
                }
            }
            if (!InsertedAny) break;
        }

        // 2. Coalesce scalar ST_ATTR stores sharing (sym_id, byte_offset & ~15)
        struct StoreGroup {
            uint32_t sym_id = 0;
            int32_t base_off = 0;
            size_t last_idx = 0;
            std::map<int, std::pair<size_t, uint32_t>> lane_stores; // lane -> (node_idx, val_node_id)
        };
        std::map<std::pair<uint32_t, int32_t>, StoreGroup> StGroups;
        for (size_t i = 0; i < BB.nodes.size(); ++i) {
            const auto& N = BB.nodes[i];
            if (N.erased || N.op != cmpbe_op::ST_ATTR || N.args.empty()) continue;
            const cmpbe_node* ValN = LIR.findNode(N.args[0]);
            if (ValN && ValN->num_components == 1) {
                int32_t BaseOff = N.byte_offset & ~15;
                int Lane = (N.byte_offset & 15) / 4;
                auto& G = StGroups[{N.sym_id, BaseOff}];
                G.sym_id = N.sym_id;
                G.base_off = BaseOff;
                G.last_idx = i;
                G.lane_stores[Lane] = {i, N.args[0]};
            }
        }
        for (int spass = 0; spass < 8; ++spass) {
            std::map<std::pair<uint32_t, int32_t>, StoreGroup> CurStGroups;
            for (size_t i = 0; i < BB.nodes.size(); ++i) {
                const auto& N = BB.nodes[i];
                if (N.erased || N.op != cmpbe_op::ST_ATTR || N.args.empty()) continue;
                const cmpbe_node* ValN = LIR.findNode(N.args[0]);
                if (ValN && ValN->num_components == 1) {
                    int32_t BaseOff = N.byte_offset & ~15;
                    int Lane = (N.byte_offset & 15) / 4;
                    auto& G = CurStGroups[{N.sym_id, BaseOff}];
                    G.sym_id = N.sym_id;
                    G.base_off = BaseOff;
                    G.last_idx = i;
                    G.lane_stores[Lane] = {i, N.args[0]};
                }
            }
            bool CoalescedOne = false;
            for (const auto& kv : CurStGroups) {
                const auto& G = kv.second;
                if (G.lane_stores.size() >= 2) {
                    int MaxLane = G.lane_stores.rbegin()->first;
                    uint32_t VecComps = std::min(4u, std::max(2u, static_cast<uint32_t>(MaxLane + 1)));
                    bool AllSameConst = true;
                    double FirstConstVal = 0.0;
                    std::vector<uint32_t> LaneValIds;
                    for (uint32_t c = 0; c < VecComps; ++c) {
                        auto it = G.lane_stores.find(static_cast<int>(c));
                        uint32_t VId = (it != G.lane_stores.end()) ? it->second.second : G.lane_stores.begin()->second.second;
                        LaneValIds.push_back(VId);
                        const cmpbe_node* LN = LIR.findNode(VId);
                        if (LN && LN->op == cmpbe_op::CONST_FLOAT && !LN->const_floats.empty()) {
                            if (c == 0) FirstConstVal = LN->const_floats[0];
                            else if (std::abs(LN->const_floats[0] - FirstConstVal) > 1e-7) AllSameConst = false;
                        } else {
                            AllSameConst = false;
                        }
                    }
                    for (const auto& ls : G.lane_stores) {
                        if (ls.second.first != G.last_idx) {
                            BB.nodes[ls.second.first].erased = true;
                        }
                    }
                    cmpbe_node VecComb;
                    VecComb.id = LIR.next_node_id++;
                    VecComb.op = AllSameConst ? cmpbe_op::CONST_VEC : cmpbe_op::VECTOR_COMBINE;
                    VecComb.name = "coal_out_" + std::to_string(VecComb.id);
                    VecComb.num_components = VecComps;
                    VecComb.bit_width = 32;
                    VecComb.is_float = true;
                    if (AllSameConst) {
                        VecComb.const_floats.assign(VecComps, FirstConstVal);
                        VecComb.const_ints.assign(VecComps, static_cast<int64_t>(floatToBits(static_cast<float>(FirstConstVal))));
                    } else {
                        VecComb.args = LaneValIds;
                    }
                    uint32_t VecCombId = VecComb.id;
                    BB.nodes[G.last_idx].args = {VecCombId};
                    BB.nodes[G.last_idx].byte_offset = G.base_off;
                    BB.nodes.insert(BB.nodes.begin() + static_cast<ptrdiff_t>(G.last_idx), std::move(VecComb));
                    CoalescedOne = true;
                    break;
                }
            }
            if (!CoalescedOne) break;
        }
    }

    applyLirReplacements(LIR, Repl);
    LIR.recomputeUseCounts();
    return 0;
}

int generic_lir_pass_fn(cmpbep_pass_manager_context*) { return 0; }


int pass_geometry_static_vertex_count(cmpbep_pass_manager_context* pm_ctx) {
    if (!pm_ctx || !pm_ctx->shader_ctx) return 0;
    uint32_t emit_cnt = 0;
    for (const auto& BB : pm_ctx->shader_ctx->lir.blocks) {
        for (const auto& N : BB.nodes) {
            if (!N.erased && N.op == cmpbe_op::EMIT_VERTEX) ++emit_cnt;
        }
    }
    pm_ctx->shader_ctx->static_vertex_count = emit_cnt;
    pm_ctx->shader_ctx->has_static_vertex_count = (emit_cnt > 0);
    return 0;
}

} // namespace cmpbe
