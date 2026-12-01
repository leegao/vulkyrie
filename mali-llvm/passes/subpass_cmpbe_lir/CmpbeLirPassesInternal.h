#pragma once

#include <cstdint>
#include <cstring>

#include "cmpbe/CmpbeLIRPasses.h"

namespace cmpbe {

inline uint32_t floatToBits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(uint32_t));
    return u;
}

inline float bitsToFloat(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

std::string printModuleGlobalsAndFunctionIR(const mali::Module& M);
bool isNodeConstZero(const cmpbe_node* N);
int spirv_parse_inlined_into_lir(cmpbe_shader_context* ctx);
int pass_legalize_cfg(cmpbep_pass_manager_context* pm_ctx);
int pass_inline_functions(cmpbep_pass_manager_context* pm_ctx);
int pass_optimize_basic_block_joins(cmpbep_pass_manager_context* pm_ctx);
int pass_alloca2const(cmpbep_pass_manager_context* pm_ctx);
int pass_mem2reg(cmpbep_pass_manager_context* pm_ctx);
int pass_shrink_phis(cmpbep_pass_manager_context* pm_ctx);
int pass_constant_fold_blocks(cmpbep_pass_manager_context* pm_ctx);
int pass_simplify_nodes(cmpbep_pass_manager_context* pm_ctx);
int pass_reassociate_nodes(cmpbep_pass_manager_context* pm_ctx);
int pass_optimize_basic_block_sequences(cmpbep_pass_manager_context* pm_ctx);
int pass_cse_nodes(cmpbep_pass_manager_context* pm_ctx);
int pass_conditional_select(cmpbep_pass_manager_context* pm_ctx);
int pass_split_vector_combine(cmpbep_pass_manager_context* pm_ctx);
int pass_remove_dead_code(cmpbep_pass_manager_context* pm_ctx);
int pass_normalize_before_llvm(cmpbep_pass_manager_context* pm_ctx);
int pass_spirv_inline_blend_shader(cmpbep_pass_manager_context* pm_ctx);
int pass_spirv_addr_alloc(cmpbep_pass_manager_context* pm_ctx);
int pass_coalesce_fifo_attributes(cmpbep_pass_manager_context* pm_ctx);
int pass_geometry_static_vertex_count(cmpbep_pass_manager_context* pm_ctx);
int generic_lir_pass_fn(cmpbep_pass_manager_context* pm_ctx);

} // namespace cmpbe
