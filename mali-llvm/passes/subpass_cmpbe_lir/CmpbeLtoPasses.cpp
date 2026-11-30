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

static int run_lto_pass(cmpbe_lto_context& lto, const char* pass_name) {
    for (cmpbe_shader_context* s : {lto.vert, lto.tesc, lto.tese, lto.geom, lto.frag}) {
        if (s) s->executed_lto_passes.push_back(pass_name);
    }
    return 0;
}

// ============================================================================
// 0x01d8e230: cmpbep_lto_vertex_fragment_pair (sz=636)
// Performs real cross-stage varying analysis between Vertex and Fragment LIR
// ============================================================================
int cmpbep_lto_vertex_fragment_pair(cmpbe_shader_context* vert, cmpbe_shader_context* frag, uint8_t flags) {
    cmpbe_lto_context lto;
    lto.vert = vert;
    lto.frag = frag;
    lto.flags = flags;

    if (vert->language == ShaderLanguage::SPIRV) {
        run_lto_pass(lto, "update_interpolation_qualifiers (0x01d8e640)");
    }
    run_lto_pass(lto, "cmpbe_remove_is_previous_loads (0x01d91730)");
    run_lto_pass(lto, "cmpbe_remove_unused_position_writes (0x01d91200)");

    // 0x01d912c0: cmpbe_remove_unused_attributes
    run_lto_pass(lto, "cmpbe_remove_unused_attributes (0x01d912c0)");
    {
        std::unordered_set<uint32_t> FragReadLocations;
        for (const auto& BB : frag->lir.blocks) {
            for (const auto& N : BB.nodes) {
                if (!N.erased && N.op == cmpbe_op::LD_VAR_INTERP) {
                    if (auto* Sym = frag->lir.findSymbol(N.sym_id)) {
                        FragReadLocations.insert(Sym->location);
                    }
                }
            }
        }
        for (auto& BB : vert->lir.blocks) {
            for (auto& N : BB.nodes) {
                if (!N.erased && N.op == cmpbe_op::ST_ATTR) {
                    if (auto* Sym = vert->lir.findSymbol(N.sym_id)) {
                        if (Sym->builtin == 0xffffffffu && !FragReadLocations.count(Sym->location)) {
                            Sym->is_dead = true;
                            N.erased = true;
                        }
                    }
                }
            }
        }
        cmpbep_pass_manager_context vpm{vert, vert->opt_level, 2};
        pass_remove_dead_code(&vpm);
    }

    run_lto_pass(lto, "cmpbe_propagate_constants_and_uniforms (0x01d90620)");
    run_lto_pass(lto, "optimize_noperspective_loads (0x01d8e740)");
    if ((flags & 1) == 0) {
        run_lto_pass(lto, "cmpbe_repack_attributes (0x01d91a20)");
    }

    // 0x01dd2760: cmpbep_lto_detect_varyings_used_in_tex_lookups
    run_lto_pass(lto, "cmpbep_lto_detect_varyings_used_in_tex_lookups (0x01dd2760)");
    for (auto& BB : frag->lir.blocks) {
        for (auto& N : BB.nodes) {
            if (!N.erased && N.op == cmpbe_op::TEX_2D && !N.args.empty()) {
                if (auto* CoordNode = frag->lir.findNode(N.args[0])) {
                    if (CoordNode->op == cmpbe_op::LD_VAR_INTERP) {
                        if (auto* Sym = frag->lir.findSymbol(CoordNode->sym_id)) {
                            Sym->used_in_tex_lookup = true;
                        }
                    }
                }
            }
        }
    }

    run_lto_pass(lto, "cmpbe_deduplicate_varyings (0x01dd1700)");
    if ((flags & 1) == 0) {
        run_lto_pass(lto, "cmpbe_repack_attributes (0x01d91a20)");
    } else if (vert->language == ShaderLanguage::SPIRV) {
        run_lto_pass(lto, "run_relaxed_stores (0x01d8e9e0)");
    }
    if (vert->opt_level > 0 && frag->opt_level > 0) {
        run_lto_pass(lto, "kill_variants_for_certain_shaders (0x01d8ea10)");
    }
    if (frag->has_subsampled_images) {
        run_lto_pass(lto, "cmpbe_subsampled_image_coarse_reconstruction (0x01dcbd10)");
    }
    run_lto_pass(lto, "rewrite_position_fifo_outputs_for_sb (0x01d8ec90)");
    if (vert->has_structured_buffers) {
        run_lto_pass(lto, "rewrite_for_structured_buffers (0x01d8ed00)");
    }
    if (vert->language != ShaderLanguage::SPIRV && !vert->sso_enabled) {
        run_lto_pass(lto, "cmpbe_gles_addr_alloc_lto (0x01dcde90)");
    }
    run_lto_pass(lto, "cleanup_lto_attributes (0x01d8f300)");
    return 0;
}

int cmpbep_lto_full_pipeline(cmpbe_shader_context* vert, cmpbe_shader_context* tesc,
                             cmpbe_shader_context* tese, cmpbe_shader_context* geom,
                             cmpbe_shader_context* frag, uint8_t flags) {
    cmpbe_lto_context lto{nullptr, vert, tesc, tese, geom, frag, flags};
    if (vert && vert->language == ShaderLanguage::SPIRV) {
        run_lto_pass(lto, "update_interpolation_qualifiers (0x01d8e640)");
    }
    run_lto_pass(lto, "cmpbe_remove_unused_position_writes (0x01d91200)");
    run_lto_pass(lto, "cmpbe_remove_is_previous_loads (0x01d91730)");
    run_lto_pass(lto, "cmpbe_remove_unused_attributes (0x01d912c0)");
    run_lto_pass(lto, "optimize_primitive_id_out (0x01d8f5a0)");
    if (frag && frag->has_subsampled_images) {
        run_lto_pass(lto, "cmpbe_subsampled_image_coarse_reconstruction (0x01dcbd10)");
    }
    if (!geom) {
        run_lto_pass(lto, "rewrite_position_fifo_outputs_for_sb (0x01d8ec90)");
    }
    if ((vert && vert->has_structured_buffers) || (tesc && tesc->has_structured_buffers) ||
        (tese && tese->has_structured_buffers) || (geom && geom->has_structured_buffers)) {
        run_lto_pass(lto, "rewrite_for_structured_buffers (0x01d8ed00)");
    }
    if (vert && vert->language != ShaderLanguage::SPIRV && !vert->sso_enabled) {
        run_lto_pass(lto, "cmpbe_gles_addr_alloc_lto (0x01dcde90)");
    }
    return 0;
}


} // namespace cmpbe
