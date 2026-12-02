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
// Predicate functions from 0x01c80410 .. 0x01d941d0
// ============================================================================
static bool run_if_shading_multiple_views_at_once(const cmpbep_pass_manager_context* c) { return c->shader_ctx->is_multiview; }
static bool run_if_compute_shader(const cmpbep_pass_manager_context* c)                 { return c->shader_ctx->stage == ShaderStage::Compute; }
static bool run_if_geometry_shader(const cmpbep_pass_manager_context* c)                { return c->shader_ctx->stage == ShaderStage::Geometry; }
static bool run_if_fragment_shader(const cmpbep_pass_manager_context* c)                { return c->shader_ctx->stage == ShaderStage::Fragment; }
static bool run_if_tessellation_control_shader(const cmpbep_pass_manager_context* c)    { return c->shader_ctx->stage == ShaderStage::TessControl; }
static bool run_if_bifrost(const cmpbep_pass_manager_context*)                          { return false; }
static bool run_if_valhall(const cmpbep_pass_manager_context*)                          { return true; }
static bool cmpbep_should_run_fast_ld_tile(const cmpbep_pass_manager_context* c)        { return c->shader_ctx->stage == ShaderStage::Fragment; }
static bool cmpbep_run_if_large_shader(const cmpbep_pass_manager_context* c)            { return c->shader_ctx->is_large_shader; }
static bool run_if_builtin_gen(const cmpbep_pass_manager_context*)                      { return false; }
static bool run_if_yuv_samplers(const cmpbep_pass_manager_context* c)                   { return c->shader_ctx->has_yuv_samplers; }
static bool run_if_subsampled_images(const cmpbep_pass_manager_context* c)              { return c->shader_ctx->has_subsampled_images; }
static bool should_rewrite_position_fifo_outputs_for_sb(const cmpbep_pass_manager_context* c) {
    return c->shader_ctx->stage == ShaderStage::Vertex || c->shader_ctx->stage == ShaderStage::TessEval;
}
static bool run_if_structured_buffers(const cmpbep_pass_manager_context* c)             { return c->shader_ctx->has_structured_buffers; }
static bool run_if_offline_compiler(const cmpbep_pass_manager_context* c)               { return c->shader_ctx->is_offline_compiler; }
static bool cmpbep_should_run_remove_redundant_st_tile(const cmpbep_pass_manager_context* c) { return c->shader_ctx->stage == ShaderStage::Fragment; }
static bool cmpbep_should_run_texture_index_masking(const cmpbep_pass_manager_context*) { return true; }
static bool run_if_bfr_addr_alloc(const cmpbep_pass_manager_context*)                   { return true; }
static bool run_if_addr_alloc_late(const cmpbep_pass_manager_context*)                  { return true; }
static bool requires_noperspective_interpolation(const cmpbep_pass_manager_context* c)  { return c->shader_ctx->stage == ShaderStage::Fragment; }
static bool run_if_inlining_blend_shaders(const cmpbep_pass_manager_context* c)         { return c->shader_ctx->stage == ShaderStage::Fragment; }
static bool run_if_srt_and_vulkan(const cmpbep_pass_manager_context* c)                 { return c->shader_ctx->language == ShaderLanguage::SPIRV; }
static bool run_if_sample_mask_written(const cmpbep_pass_manager_context* c)            { return c->shader_ctx->sample_mask_written; }
static bool cmpbep_should_run_coalesce_ray_tracing_builtin(const cmpbep_pass_manager_context* c) {
    return c->shader_ctx->has_ray_tracing || c->shader_ctx->has_ray_query;
}
static bool run_if_ray_query(const cmpbep_pass_manager_context* c)                      { return c->shader_ctx->has_ray_query; }
static bool cmpbep_should_run_per_stage_caching(const cmpbep_pass_manager_context*)     { return true; }


// ============================================================================
// LIR Pass Descriptors (.data.rel.ro 0x02feec78 .. 0x02fff3e8)
// ============================================================================
#define DEFINE_LIR_DESC(VarName, NameStr, KindVal, FnPtr, VarFlag, VAddr) \
    static const cmpbep_pass_desc VarName = { NameStr, KindVal, 0, FnPtr, VarFlag, VAddr }

DEFINE_LIR_DESC(desc_legalize_cfg,                           "legalize_cfg",                           1, pass_legalize_cfg,                     0,    0x01d640b0);
DEFINE_LIR_DESC(desc_fast_ld_tile,                           "fast_ld_tile",                           1, generic_lir_pass_fn,                   0,    0x01dcdc10);
DEFINE_LIR_DESC(desc_split_blocks,                           "split_blocks",                           1, generic_lir_pass_fn,                   0,    0x01d88cb0);
DEFINE_LIR_DESC(desc_optimize_memcpy,                        "optimize_memcpy",                        0, generic_lir_pass_fn,                   0,    0x01d6b390);
DEFINE_LIR_DESC(desc_inline_functions,                       "inline_functions",                       0, pass_inline_functions,                 0,    0x01d63a00);
DEFINE_LIR_DESC(desc_tls2alloca,                             "tls2alloca",                             0, generic_lir_pass_fn,                   0,    0x01d88f90);
DEFINE_LIR_DESC(desc_mem2reg,                                "mem2reg",                                1, pass_mem2reg,                          0,    0x01d658f0);
DEFINE_LIR_DESC(desc_transform_for_multiview,                "transform_for_multiview",                1, generic_lir_pass_fn,                   0,    0x01d89220);
DEFINE_LIR_DESC(desc_mix_fast_path,                          "mix_fast_path",                          1, generic_lir_pass_fn,                   0,    0x01d69180);
DEFINE_LIR_DESC(desc_shrink_phis,                            "shrink_phis",                            1, pass_shrink_phis,                       0,    0x01d86240);
DEFINE_LIR_DESC(desc_pre_expand_optimize,                    "pre_expand_optimize",                    1, generic_lir_pass_fn,                   0,    0x01d80880);
DEFINE_LIR_DESC(desc_simplify_nodes,                         "simplify_nodes",                         1, pass_simplify_nodes,                   0,    0x01d86e40);
DEFINE_LIR_DESC(desc_workgroup2alloca,                       "workgroup2alloca",                       1, generic_lir_pass_fn,                   0,    0x01d8daf0);
DEFINE_LIR_DESC(desc_split_vector_combine,                   "split_vector_combine",                   1, pass_split_vector_combine,             0,    0x01d8a310);
DEFINE_LIR_DESC(desc_narrow_tl_wl,                           "narrow_tl_wl",                           1, generic_lir_pass_fn,                   0,    0x01d69a50);
DEFINE_LIR_DESC(desc_alloca2const,                           "alloca2const",                           1, pass_alloca2const,                     0,    0x01d36590);
DEFINE_LIR_DESC(desc_constant_fold_blocks,                   "constant_fold_blocks",                   1, pass_constant_fold_blocks,             0,    0x01d3b0b0);
DEFINE_LIR_DESC(desc_optimize_basic_block_sequences,         "optimize_basic_block_sequences",         1, pass_optimize_basic_block_sequences,   0,    0x01d6a530);
DEFINE_LIR_DESC(desc_optimize_basic_block_joins,             "optimize_basic_block_joins",             1, pass_optimize_basic_block_joins,       0,    0x01d6a960);
DEFINE_LIR_DESC(desc_forward_tls_const,                      "forward_tls_const",                      1, generic_lir_pass_fn,                   0,    0x01d61a30);
DEFINE_LIR_DESC(desc_loop_unroll,                            "loop_unroll",                            1, generic_lir_pass_fn,                   0,    0x01d64270);
DEFINE_LIR_DESC(desc_cse_nodes,                              "cse_nodes",                              1, pass_cse_nodes,                        0,    0x01d604d0);

DEFINE_LIR_DESC(desc_geometry_static_vertex_count,           "geometry_static_vertex_count",           0, pass_geometry_static_vertex_count,     0,    0x01d62490);
DEFINE_LIR_DESC(desc_remove_dead_code,                       "remove_dead_code",                       1, pass_remove_dead_code,                 0,    0x01d82b20);
DEFINE_LIR_DESC(desc_reassociate_nodes,                      "reassociate_nodes",                      1, pass_reassociate_nodes,                0,    0x01d82560);
DEFINE_LIR_DESC(desc_varying_precision,                      "varying_precision",                      1, generic_lir_pass_fn,                   0,    0x01d8c100);
DEFINE_LIR_DESC(desc_remove_undefs,                          "remove_undefs",                          1, generic_lir_pass_fn,                   0,    0x01d85ea0);
DEFINE_LIR_DESC(desc_cmpbep_sampler_srgb_workaround,         "cmpbep_sampler_srgb_workaround",         1, generic_lir_pass_fn,                   0,    0x01d860f0);
DEFINE_LIR_DESC(desc_coalesce_fifo_attributes,               "coalesce_fifo_attributes",               1, pass_coalesce_fifo_attributes,         0,    0x01dccd10);
DEFINE_LIR_DESC(desc_yuv_conversion,                         "yuv_conversion",                         1, generic_lir_pass_fn,                   0,    0x01dd38d0);
DEFINE_LIR_DESC(desc_subsampled_image_tex_expand,            "subsampled_image_tex_expand",            1, generic_lir_pass_fn,                   0,    0x01dcb9b0);
DEFINE_LIR_DESC(desc_fast_external_sampler_transform_variant,"fast_external_sampler_transform_variant",1, generic_lir_pass_fn,                   8192, 0x01c80710);
DEFINE_LIR_DESC(desc_no_index_buffer_variant,                "no_index_buffer_variant",                1, generic_lir_pass_fn,                   1024, 0x01d6a2d0);
DEFINE_LIR_DESC(desc_conditional_select,                     "conditional_select",                     1, pass_conditional_select,               0,    0x01d38e30);
DEFINE_LIR_DESC(desc_rewrite_position_fifo_outputs_for_sb,   "rewrite_position_fifo_outputs_for_sb",   0, generic_lir_pass_fn,                   0,    0x01dcfda0);
DEFINE_LIR_DESC(desc_rewrite_for_structured_buffers,         "rewrite_for_structured_buffers",         0, generic_lir_pass_fn,                   0,    0x01dcfdf0);
DEFINE_LIR_DESC(desc_remove_per_vertex_passthroughs,         "remove_per_vertex_passthroughs",         1, generic_lir_pass_fn,                   0,    0x01d85990);
DEFINE_LIR_DESC(desc_optimize_precision,                     "optimize_precision",                     1, generic_lir_pass_fn,                   0,    0x01d6c2f0);
DEFINE_LIR_DESC(desc_rewrite_sampler_transform_variant,      "rewrite_sampler_transform_variant",      1, generic_lir_pass_fn,                   64,   0x01d86000);
DEFINE_LIR_DESC(desc_range_analysis,                         "range_analysis",                         1, generic_lir_pass_fn,                   0,    0x01d81810);
DEFINE_LIR_DESC(desc_remove_redundant_st_tile,               "remove_redundant_st_tile",               1, generic_lir_pass_fn,                   0,    0x01d85a00);
DEFINE_LIR_DESC(desc_normalize_before_llvm,                  "normalize_before_llvm",                  1, generic_lir_pass_fn,                   0,    0x01c9c940);
DEFINE_LIR_DESC(desc_texture_index_masking,                  "texture_index_masking",                  1, generic_lir_pass_fn,                   0,    0x01dce6a0);
DEFINE_LIR_DESC(desc_program_metadata_pass,                  "program_metadata_pass",                  0, generic_lir_pass_fn,                   0,    0x01d81440);
DEFINE_LIR_DESC(desc_gles_addr_alloc,                        "gles_addr_alloc",                        0, generic_lir_pass_fn,                   0,    0x01c805d0);
DEFINE_LIR_DESC(desc_gles_addr_alloc_late,                   "gles_addr_alloc_late",                   0, generic_lir_pass_fn,                   0,    0x01dce230);
DEFINE_LIR_DESC(desc_vectorizer,                             "vectorizer",                             1, generic_lir_pass_fn,                   0,    0x01d8c780);
DEFINE_LIR_DESC(desc_lir2llvm,                               "lir2llvm",                               0, lir2llvm,                              0,    0x01c84280);
DEFINE_LIR_DESC(desc_cmpbep_noperspective_interpolation,     "cmpbep_noperspective_interpolation",     1, generic_lir_pass_fn,                   0,    0x01d93010);
DEFINE_LIR_DESC(desc_spirv_inline_blend_shader,              "spirv_inline_blend_shader",              0, pass_spirv_inline_blend_shader,        0,    0x01dd3240);
DEFINE_LIR_DESC(desc_dynamic_offset_buffer_expand,           "dynamic_offset_buffer_expand",           1, generic_lir_pass_fn,                   0,    0x01dd2d40);
DEFINE_LIR_DESC(desc_late_coverage,                          "late_coverage",                          1, generic_lir_pass_fn,                   0,    0x01dd3680);
DEFINE_LIR_DESC(desc_coalesce_ray_tracing_builtin,           "coalesce_ray_tracing_builtin",           1, generic_lir_pass_fn,                   0,    0x01dcdab0);
DEFINE_LIR_DESC(desc_specialize_ray_tracing,                 "specialize_ray_tracing",                 1, generic_lir_pass_fn,                   0,    0x01dcfef0);
DEFINE_LIR_DESC(desc_spirv_addr_alloc,                       "spirv_addr_alloc",                       0, pass_spirv_addr_alloc,                 0,    0x01d93790);
DEFINE_LIR_DESC(desc_spirv_per_stage_caching,                "spirv_per_stage_caching",                0, generic_lir_pass_fn,                   0,    0x01d942c0);

static const cmpbep_pass_table_entry GLES_Early_Table[37] = {
    { &desc_legalize_cfg,                   nullptr,                                0 },
    { &desc_fast_ld_tile,                   cmpbep_should_run_fast_ld_tile,         1 },
    { &desc_split_blocks,                   nullptr,                                0 },
    { &desc_optimize_memcpy,                nullptr,                                2 },
    { &desc_inline_functions,               nullptr,                                0 },
    { &desc_tls2alloca,                     nullptr,                                0 },
    { &desc_mem2reg,                        nullptr,                                0 },
    { &desc_transform_for_multiview,        run_if_shading_multiple_views_at_once,  0 },
    { &desc_mix_fast_path,                  nullptr,                                2 },
    { &desc_shrink_phis,                    nullptr,                                2 },
    { &desc_pre_expand_optimize,            nullptr,                                0 },
    { &desc_simplify_nodes,                 nullptr,                                0 },
    { &desc_workgroup2alloca,               run_if_compute_shader,                  2 },
    { &desc_split_vector_combine,           nullptr,                                0 },
    { &desc_narrow_tl_wl,                   nullptr,                                0 },
    { &desc_alloca2const,                   nullptr,                                1 },
    { &desc_constant_fold_blocks,           nullptr,                                1 },
    { &desc_optimize_basic_block_sequences, nullptr,                                2 },
    { &desc_optimize_basic_block_joins,     nullptr,                                2 },
    { &desc_forward_tls_const,              nullptr,                                1 },
    { &desc_loop_unroll,                    nullptr,                                2 },
    { &desc_constant_fold_blocks,           nullptr,                                2 },
    { &desc_optimize_basic_block_sequences, nullptr,                                1 },
    { &desc_optimize_basic_block_joins,     nullptr,                                0 },
    { &desc_cse_nodes,                      nullptr,                                1 },
    { &desc_simplify_nodes,                 nullptr,                                1 },
    { &desc_geometry_static_vertex_count,   run_if_geometry_shader,                 0 },
    { &desc_simplify_nodes,                 nullptr,                                1 },
    { &desc_mem2reg,                        nullptr,                                1 },
    { &desc_remove_dead_code,               nullptr,                                0 },
    { &desc_shrink_phis,                    nullptr,                                2 },
    { &desc_simplify_nodes,                 nullptr,                                1 },
    { &desc_reassociate_nodes,              nullptr,                                1 },
    { &desc_varying_precision,              run_if_fragment_shader,                 0 },
    { &desc_remove_undefs,                  nullptr,                                1 },
    { &desc_cmpbep_sampler_srgb_workaround, run_if_bifrost,                         0 },
    { &desc_coalesce_fifo_attributes,       run_if_valhall,                         0 },
};

static const cmpbep_pass_table_entry SPIRV_Early_Table[37] = {
    { &desc_legalize_cfg,                   nullptr,                                0 },
    { &desc_split_blocks,                   nullptr,                                0 },
    { &desc_remove_dead_code,               run_if_builtin_gen,                     2 },
    { &desc_optimize_memcpy,                nullptr,                                2 },
    { &desc_inline_functions,               nullptr,                                0 },
    { &desc_tls2alloca,                     nullptr,                                0 },
    { &desc_optimize_basic_block_sequences, cmpbep_run_if_large_shader,             0 },
    { &desc_mem2reg,                        nullptr,                                0 },
    { &desc_transform_for_multiview,        run_if_shading_multiple_views_at_once,  0 },
    { &desc_shrink_phis,                    nullptr,                                2 },
    { &desc_pre_expand_optimize,            nullptr,                                0 },
    { &desc_simplify_nodes,                 nullptr,                                0 },
    { &desc_yuv_conversion,                 run_if_yuv_samplers,                    0 },
    { &desc_subsampled_image_tex_expand,    run_if_subsampled_images,               0 },
    { &desc_split_vector_combine,           nullptr,                                0 },
    { &desc_narrow_tl_wl,                   nullptr,                                0 },
    { &desc_alloca2const,                   nullptr,                                0 },
    { &desc_constant_fold_blocks,           nullptr,                                0 },
    { &desc_optimize_basic_block_sequences, nullptr,                                2 },
    { &desc_optimize_basic_block_joins,     nullptr,                                2 },
    { &desc_forward_tls_const,              nullptr,                                1 },
    { &desc_loop_unroll,                    nullptr,                                2 },
    { &desc_constant_fold_blocks,           nullptr,                                2 },
    { &desc_optimize_basic_block_sequences, nullptr,                                1 },
    { &desc_optimize_basic_block_joins,     nullptr,                                0 },
    { &desc_cse_nodes,                      nullptr,                                1 },
    { &desc_simplify_nodes,                 nullptr,                                1 },
    { &desc_mem2reg,                        nullptr,                                1 },
    { &desc_remove_dead_code,               nullptr,                                0 },
    { &desc_shrink_phis,                    nullptr,                                2 },
    { &desc_narrow_tl_wl,                   nullptr,                                0 },
    { &desc_simplify_nodes,                 nullptr,                                1 },
    { &desc_reassociate_nodes,              nullptr,                                1 },
    { &desc_varying_precision,              run_if_fragment_shader,                 0 },
    { &desc_remove_undefs,                  nullptr,                                1 },
    { &desc_geometry_static_vertex_count,   run_if_geometry_shader,                 0 },
    { &desc_coalesce_fifo_attributes,       run_if_valhall,                         0 },
};

static const cmpbep_pass_table_entry GLES_Late_Table[21] = {
    { &desc_fast_external_sampler_transform_variant, run_if_fragment_shader,                 2 },
    { &desc_no_index_buffer_variant,                 run_if_tessellation_control_shader,     0 },
    { &desc_conditional_select,                      nullptr,                                0 },
    { &desc_rewrite_position_fifo_outputs_for_sb,    should_rewrite_position_fifo_outputs_for_sb, 0 },
    { &desc_rewrite_for_structured_buffers,          run_if_structured_buffers,              0 },
    { &desc_remove_per_vertex_passthroughs,          run_if_offline_compiler,                0 },
    { &desc_optimize_precision,                      nullptr,                                0 },
    { &desc_rewrite_sampler_transform_variant,       run_if_fragment_shader,                 2 },
    { &desc_range_analysis,                          nullptr,                                2 },
    { &desc_remove_dead_code,                        nullptr,                                0 },
    { &desc_shrink_phis,                             nullptr,                                2 },
    { &desc_simplify_nodes,                          nullptr,                                0 },
    { &desc_reassociate_nodes,                       nullptr,                                0 },
    { &desc_remove_redundant_st_tile,                cmpbep_should_run_remove_redundant_st_tile, 1 },
    { &desc_normalize_before_llvm,                   nullptr,                                0 },
    { &desc_texture_index_masking,                   cmpbep_should_run_texture_index_masking,0 },
    { &desc_program_metadata_pass,                   nullptr,                                0 },
    { &desc_gles_addr_alloc,                         run_if_bfr_addr_alloc,                  0 },
    { &desc_gles_addr_alloc_late,                    run_if_addr_alloc_late,                 0 },
    { &desc_vectorizer,                              nullptr,                                2 },
    { &desc_lir2llvm,                                nullptr,                                0 },
};

static const cmpbep_pass_table_entry SPIRV_Late_Table[27] = {
    { &desc_rewrite_position_fifo_outputs_for_sb,    should_rewrite_position_fifo_outputs_for_sb, 0 },
    { &desc_rewrite_for_structured_buffers,          run_if_structured_buffers,              0 },
    { &desc_remove_per_vertex_passthroughs,          run_if_offline_compiler,                0 },
    { &desc_cmpbep_noperspective_interpolation,      requires_noperspective_interpolation,   0 },
    { &desc_program_metadata_pass,                   nullptr,                                0 },
    { &desc_spirv_inline_blend_shader,               run_if_inlining_blend_shaders,          0 },
    { &desc_inline_functions,                        nullptr,                                0 },
    { &desc_conditional_select,                      nullptr,                                0 },
    { &desc_constant_fold_blocks,                    nullptr,                                2 },
    { &desc_range_analysis,                          nullptr,                                2 },
    { &desc_optimize_precision,                      nullptr,                                1 },
    { &desc_remove_dead_code,                        nullptr,                                0 },
    { &desc_dynamic_offset_buffer_expand,            run_if_srt_and_vulkan,                  0 },
    { &desc_shrink_phis,                             nullptr,                                2 },
    { &desc_simplify_nodes,                          nullptr,                                0 },
    { &desc_reassociate_nodes,                       nullptr,                                0 },
    { &desc_late_coverage,                           run_if_sample_mask_written,             2 },
    { &desc_coalesce_ray_tracing_builtin,            cmpbep_should_run_coalesce_ray_tracing_builtin, 0 },
    { &desc_specialize_ray_tracing,                  nullptr,                                0 },
    { &desc_loop_unroll,                             run_if_ray_query,                       2 },
    { &desc_optimize_basic_block_sequences,          run_if_ray_query,                       2 },
    { &desc_optimize_basic_block_joins,              run_if_ray_query,                       2 },
    { &desc_normalize_before_llvm,                   nullptr,                                0 },
    { &desc_spirv_addr_alloc,                        nullptr,                                0 },
    { &desc_texture_index_masking,                   cmpbep_should_run_texture_index_masking,0 },
    { &desc_vectorizer,                              nullptr,                                2 },
    { &desc_spirv_per_stage_caching,                 cmpbep_should_run_per_stage_caching,    0 },
};

static std::string summarizeLirNode(const cmpbe_node& n) {
    std::ostringstream oss;
    oss << "%" << n.id << " = op" << static_cast<int>(n.op)
        << " c=" << n.num_components << " w=" << n.bit_width;
    if (!n.sub_pred.empty()) oss << " pred=" << n.sub_pred;
    for (uint32_t a : n.args) oss << " %" << a;
    if (n.op == cmpbe_op::BR && n.target_bb != 0) {
        oss << " -> bb_" << n.target_bb;
    } else if (n.op == cmpbe_op::CONDBR) {
        oss << " ? bb_" << n.target_bb << " : bb_" << n.false_bb;
    }
    return oss.str();
}

int cmpbep_run_pass(cmpbep_pass_manager_context* pm_ctx, const cmpbep_pass_desc* desc) {
    if (!pm_ctx || !desc) return 2;
    cmpbe_shader_context* ctx = pm_ctx->shader_ctx;
    if (ctx->debug_opts.Stopped) return 0;

    std::unordered_map<uint32_t, std::string> preSnap;
    if (ctx->debug_opts.DebugAttribution) {
        for (const auto& BB : ctx->lir.blocks) {
            for (const auto& N : BB.nodes) {
                if (!N.erased) preSnap[N.id] = summarizeLirNode(N);
            }
        }
    }

    if (desc == &desc_legalize_cfg && ctx->has_deferred_inlining && !ctx->helper_lir_funcs.empty()) {
        cmpbe_lir_module SavedEntry = std::move(ctx->lir);
        for (auto& HelperMod : ctx->helper_lir_funcs) {
            ctx->lir = std::move(HelperMod);
            ctx->executed_lir_passes.push_back(desc->name);
            pass_legalize_cfg(pm_ctx);
            size_t hNodes = 0;
            for (const auto& HBB : ctx->lir.blocks)
                for (const auto& HN : HBB.nodes)
                    if (!HN.erased) hNodes++;
            if (ctx->emit_bisect) {
                std::cout << "[BISECT:LIR] step=" << ctx->executed_lir_passes.size()
                          << " pass=" << desc->name
                          << " bbs=" << ctx->lir.blocks.size()
                          << " insts=" << hNodes << "\n";
            }
            if (ctx->debug_opts.shouldEmitPass("lir", desc->name)) {
                std::cout << "=== [CMPBE LIR PASS #" << ctx->executed_lir_passes.size()
                          << ": " << desc->name << "] BBs=" << ctx->lir.blocks.size()
                          << " LIRNodes=" << hNodes << " ===\n";
            }
            HelperMod = std::move(ctx->lir);
        }
        ctx->lir = std::move(SavedEntry);
    }

    ctx->executed_lir_passes.push_back(desc->name);
    int rc = 0;
    if (desc->fn) {
        rc = desc->fn(pm_ctx);
    }

    if (ctx->debug_opts.DebugAttribution) {
        for (auto& BB : ctx->lir.blocks) {
            for (auto& N : BB.nodes) {
                if (N.erased) continue;
                auto it = preSnap.find(N.id);
                if (it == preSnap.end()) {
                    N.attr.recordCreation(ctx->debug_opts.NextLirAttrId++, 'L', desc->name);
                } else if (it->second != summarizeLirNode(N)) {
                    N.attr.recordTouch(desc->name);
                }
            }
        }
    }

    size_t activeNodes = 0;
    for (const auto& BB : ctx->lir.blocks) {
        for (const auto& N : BB.nodes) {
            if (!N.erased) activeNodes++;
        }
    }
    if (ctx->debug_opts.EmitTraces) {
        std::cout << mali::formatTraceLine(++ctx->debug_opts.TraceStepCounter, "LIR", desc->name, "mod") << "\n";
    }
    if (ctx->emit_bisect) {
        std::cout << "[BISECT:LIR] step=" << ctx->executed_lir_passes.size()
                  << " pass=" << desc->name
                  << " bbs=" << ctx->lir.blocks.size()
                  << " insts=" << activeNodes << "\n";
    }
    if (ctx->debug_opts.shouldEmitPass("lir", desc->name)) {
        std::cout << "=== [CMPBE LIR PASS #" << ctx->executed_lir_passes.size()
                  << ": " << desc->name << "] BBs=" << ctx->lir.blocks.size()
                  << " LIRNodes=" << activeNodes << " ===\n";
        for (const auto& BB : ctx->lir.blocks) {
            std::cout << BB.name << ":\n";
            for (const auto& N : BB.nodes) {
                if (N.erased) continue;
                std::cout << "  " << summarizeLirNode(N);
                if (ctx->debug_opts.DebugAttribution) {
                    std::cout << N.attr.formatComment();
                }
                std::cout << "\n";
            }
        }
    }
    if (ctx->debug_opts.shouldStopAfter(desc->name)) {
        ctx->debug_opts.Stopped = true;
    }
    return rc;
}

int cmpbep_run_pass_sequence(cmpbep_pass_manager_context* pm_ctx, const cmpbep_pass_table_entry* table, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        const auto& entry = table[i];
        if (pm_ctx->opt_level >= entry.min_opt_level) {
            if (!entry.pred || entry.pred(pm_ctx)) {
                int rc = cmpbep_run_pass(pm_ctx, entry.desc);
                if (rc != 0) return rc;
            }
        }
    }
    return 0;
}


// 0x01c7c140 (r55p0: 0x004dfe10): cmpbep_bfr_run_llvm_backend
static mali::PassConfig mapStageToPassConfig(const cmpbe_shader_context* ctx) {
    if (ctx->language == ShaderLanguage::OpenCL) return mali::PassConfig::OpenCL_Kernel;
    if (ctx->stage == ShaderStage::Blend)        return mali::PassConfig::BlendShader;
    if (ctx->stage == ShaderStage::GLES1_Xf)     return mali::PassConfig::GLES1_FastXf;

    bool IsSPIRV = (ctx->language == ShaderLanguage::SPIRV);
    switch (ctx->stage) {
        case ShaderStage::Vertex:      return IsSPIRV ? mali::PassConfig::SPIRV_Vertex   : mali::PassConfig::GLSL_Vertex;
        case ShaderStage::Fragment:    return IsSPIRV ? mali::PassConfig::SPIRV_Fragment : mali::PassConfig::GLSL_Fragment;
        case ShaderStage::Compute:     return IsSPIRV ? mali::PassConfig::SPIRV_Compute  : mali::PassConfig::GLSL_Compute;
        case ShaderStage::TessControl: return IsSPIRV ? mali::PassConfig::SPIRV_TessCtrl : mali::PassConfig::GLSL_TessCtrl;
        case ShaderStage::Geometry:    return IsSPIRV ? mali::PassConfig::SPIRV_Geometry : mali::PassConfig::GLSL_Geometry;
        case ShaderStage::TessEval:    return IsSPIRV ? mali::PassConfig::SPIRV_TessEval : mali::PassConfig::GLSL_TessEval;
        default:                       return mali::PassConfig::SPIRV_Fragment;
    }
}

int cmpbep_bfr_run_llvm_backend(cmpbe_shader_context* ctx) {
    if (!ctx || !ctx->llvm_module) return 2;
    if (ctx->debug_opts.Stopped) return 0;

    llvm::Triple TT("valhall-unknown-unknown");
    ctx->llvm_module->setTargetTriple(TT);
    std::string Features = ctx->suppress_inf_and_nan ? "+suppress-inf-and-nan" : "";

    mali::PassConfig PC = mapStageToPassConfig(ctx);
    mali::ValhallTargetMachine TM(TT, ctx->cpu_name, Features);
    mali::Mali::StaticPassManager StaticPM;

    ctx->selected_gen_pipeline = mali::Valhall::getSelectedGenBuilderName(ctx->cpu_name, TT, PC);
    mali::Valhall::buildStaticPassManager(TM, PC, StaticPM);

    StaticPM.run(*ctx->llvm_module);
    ctx->executed_backend_passes = StaticPM.getExecutedPassLog();

    if (!ctx->llvm_module->Functions.empty()) {
        ctx->ir_after_newpm = printModuleGlobalsAndFunctionIR(*ctx->llvm_module);
    }

    if (StaticPM.getPasses().size() > 12) {
        if (auto* DMP = dynamic_cast<mali::Mali::DummyModulePass*>(StaticPM.getPassEntry(12).Instance.get())) {
            ctx->executed_newpm_passes = DMP->LastExecutedNewPMPasses;
        }
    }
    return 0;
}

// 0x01c80130: cmpbe_compile_gles_shader (sz=724)
int cmpbe_compile_gles_shader(cmpbe_shader_context* ctx, uint32_t stage) {
    cmpbep_pass_manager_context pm_ctx{ctx, ctx->opt_level, stage};

    if (stage == 1 || stage == 2) {
        if (ctx->language == ShaderLanguage::SPIRV) {
            int rc = spirv_compile_shader(ctx);
            if (rc != 0) return rc;
            return cmpbep_run_pass_sequence(&pm_ctx, SPIRV_Early_Table, 37);
        } else {
            return cmpbep_run_pass_sequence(&pm_ctx, GLES_Early_Table, 37);
        }
    } else if (stage == 3) {
        if (ctx->language == ShaderLanguage::SPIRV) {
            int rc = cmpbep_run_pass_sequence(&pm_ctx, SPIRV_Late_Table, 27);
            if (rc != 0) return rc;
            if (!ctx->per_stage_cache_hit) {
                rc = cmpbep_run_pass(&pm_ctx, &desc_lir2llvm);
                if (rc != 0) return rc;
            }
        } else {
            int rc = cmpbep_run_pass_sequence(&pm_ctx, GLES_Late_Table, 21);
            if (rc != 0) return rc;
        }
        return cmpbep_bfr_run_llvm_backend(ctx);
    }
    return 0;
}

int do_single_part2_compilation(cmpbe_shader_context* ctx) {
    return cmpbe_compile_gles_shader(ctx, /*stage=*/3);
}

int cmpbe_v2_compile_multiple_shaders(std::vector<cmpbe_shader_context*>& shaders, uint8_t lto_flags) {
    if (shaders.empty()) return 0;
    uint32_t early_stage = (shaders.size() > 1) ? 2 : 1;

    for (cmpbe_shader_context* ctx : shaders) {
        int rc = cmpbe_compile_gles_shader(ctx, early_stage);
        if (rc != 0) return rc;
    }

    if (shaders.size() == 2 &&
        shaders[0]->stage == ShaderStage::Vertex &&
        shaders[1]->stage == ShaderStage::Fragment) {
        int rc = cmpbep_lto_vertex_fragment_pair(shaders[0], shaders[1], lto_flags);
        if (rc != 0) return rc;
    } else if (shaders.size() > 1) {
        cmpbe_shader_context *vert = nullptr, *tesc = nullptr, *tese = nullptr, *geom = nullptr, *frag = nullptr;
        for (cmpbe_shader_context* s : shaders) {
            if (s->stage == ShaderStage::Vertex)      vert = s;
            if (s->stage == ShaderStage::TessControl) tesc = s;
            if (s->stage == ShaderStage::TessEval)    tese = s;
            if (s->stage == ShaderStage::Geometry)    geom = s;
            if (s->stage == ShaderStage::Fragment)    frag = s;
        }
        int rc = cmpbep_lto_full_pipeline(vert, tesc, tese, geom, frag, lto_flags);
        if (rc != 0) return rc;
    }

    for (cmpbe_shader_context* ctx : shaders) {
        int rc = do_single_part2_compilation(ctx);
        if (rc != 0) return rc;
    }
    return 0;
}

} // namespace cmpbe
