#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>
#include <string>
#include "mali/MaliPassFramework.h"
#include "mali/MaliMetadata.h"
#include "mali/StaticPassManager.h"
#include "mali/MaliLegacyPasses.h"
#include "mali/MaliNewPMPasses.h"
#include "valhall/ValhallTargetMachine.h"
#include "valhall/ValhallMachinePasses.h"
#include "valhall/ValhallStaticPipelines.h"
#include "cmpbe/CmpbeLIRPasses.h"
// ----------------------------------------------------------------------------
// FILE: tools/mali_valhall_opt.cpp
// ----------------------------------------------------------------------------
// ============================================================================
// tools/mali_valhall_opt.cpp
// End-to-End SPIR-V 1.5 -> CMPBE LIR -> Cross-Stage LTO -> lir2llvm ->
// MaliScalarizer & DummyModulePass (NewPM) -> Valhall StaticPassManager ->
// Clause-Scheduled 64-bit Valhall Machine Code Driver.
// Supports both r54p3-00eac0 and r55p0-00rel0 subtargets (tTIx, tKRx, tDRx).
// ============================================================================

#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>

static const char* stageToString(cmpbe::ShaderStage st) {
    switch (st) {
        case cmpbe::ShaderStage::Vertex:      return "Vertex";
        case cmpbe::ShaderStage::Fragment:    return "Fragment";
        case cmpbe::ShaderStage::Compute:     return "Compute";
        case cmpbe::ShaderStage::TessControl: return "TessControl";
        case cmpbe::ShaderStage::TessEval:    return "TessEval";
        case cmpbe::ShaderStage::Geometry:    return "Geometry";
        case cmpbe::ShaderStage::GLES1_Xf:    return "GLES1_Xf";
        case cmpbe::ShaderStage::Blend:       return "Blend";
    }
    return "Fragment";
}

static void printShaderStageE2EReport(const cmpbe::cmpbe_shader_context& ctx) {
    std::cout << "======================================================================\n";
    std::cout << " STAGE: " << ctx.shader_name
              << " (" << stageToString(ctx.stage)
              << ", CPU=" << ctx.cpu_name
              << ", Reference=" << (ctx.reference_r55p0 ? "r55p0-00rel0" : "r54p3-00eac0")
              << ", StaticPipeline=" << ctx.selected_gen_pipeline << ")\n";
    std::cout << "======================================================================\n";

    std::cout << "\n[A] Input SPIR-V Binary (" << ctx.spirv_words.size()
              << " words / " << (ctx.spirv_words.size() * 4) << " bytes, "
              << ctx.lir.blocks.size() << " LIR basic blocks):\n";
    std::cout << cmpbe::disassembleSpirvWords(ctx.spirv_words);

    size_t ActiveLirNodes = 0;
    size_t ErasedLirNodes = 0;
    for (const auto& BB : ctx.lir.blocks) {
        for (const auto& N : BB.nodes) {
            if (N.erased) ErasedLirNodes++;
            else ActiveLirNodes++;
        }
    }
    std::cout << "\n[B] CMPBE LIR & Cross-Stage LTO Summary:\n";
    std::cout << "    - LIR Basic Blocks           : " << ctx.lir.blocks.size() << "\n";
    std::cout << "    - Promoted .rodata Tables    : " << ctx.lir.rodata_tables.size() << "\n";
    for (const auto& rt : ctx.lir.rodata_tables) {
        std::cout << "        * @" << rt.name << " (" << rt.init_values.size() << " elements in addrspace(2))\n";
    }
    std::cout << "    - LIR Passes Executed        : " << ctx.executed_lir_passes.size() << "\n";
    std::cout << "    - Cross-Stage LTO Passes     : " << ctx.executed_lto_passes.size() << "\n";
    std::cout << "    - Active LIR Nodes Remaining : " << ActiveLirNodes
              << " (" << ErasedLirNodes << " nodes pruned by mem2reg / alloca2const / conditional_select / simplify_nodes / LTO / DCE)\n";

    auto printTruncatedIR = [](const std::string& ir, size_t max_chars = 3200) {
        if (ir.size() <= max_chars) {
            std::cout << ir;
        } else {
            std::cout << ir.substr(0, max_chars)
                      << "\n  ; ... (" << ir.size() << " total bytes of LLVM IR)\n}\n";
        }
    };

    std::cout << "\n[C] Vector LLVM IR after lir2llvm (0x01c84280 / r55p0 0x001939f0) [BEFORE MaliScalarizer]:\n";
    printTruncatedIR(ctx.ir_after_lir2llvm);

    std::cout << "\n[D] Scalarized LLVM IR immediately after llvm::Mali::MaliScalarizer (0x024ae970 / r55p0 0x008e73a0):\n";
    printTruncatedIR(ctx.ir_after_mali_scalarizer);

    std::cout << "\n[E] Optimized LLVM IR after DummyModulePass (0x01f5aa30 / r55p0 0x004ec390) [72-step NewPM,\n"
              << "    including MaliIC FMA/UBFE/Select folding + SLP <2 x half> + IDVS + MaliUniformAllocation]:\n";
    printTruncatedIR(ctx.ir_after_newpm);

    if (ctx.llvm_module && !ctx.llvm_module->Functions.empty()) {
        const auto& MF = ctx.llvm_module->Functions.front()->getMachineFunction();
        std::cout << "\n[F] Emitted Valhall Clause-Scheduled Assembly & 64-bit Machine Code ("
                  << MF.EmittedBinaryWords.size() << " words / " << (MF.EmittedBinaryWords.size() * 8)
                  << " bytes, " << MF.NumPhysicalRegsUsed << " physical regs, RegMode=R"
                  << static_cast<int>(MF.RegMode) << ", FAU=" << MF.AllocatedFAUSlots << " slots):\n";
        size_t max_lines = MF.EmittedAssemblyLines.size();
        for (size_t i = 0; i < std::min(max_lines, MF.EmittedAssemblyLines.size()); ++i) {
            std::cout << MF.EmittedAssemblyLines[i] << "\n";
        }
        if (MF.EmittedAssemblyLines.size() > max_lines) {
            std::cout << "  ; ... (" << MF.EmittedAssemblyLines.size() << " total assembly lines emitted)\n";
        }
    }
    std::cout << "\n";
}


static void printHookablePasses() {
    std::cout << "[LIR]\n"
              << "  alloca2const\n"
              << "  conditional_select\n"
              << "  constant_fold_blocks\n"
              << "  cse_nodes\n"
              << "  forward_tls_const\n"
              << "  geometry_static_vertex_count\n"
              << "  inline_functions\n"
              << "  legalize_cfg\n"
              << "  loop_unroll\n"
              << "  mem2reg\n"
              << "  mix_fast_path\n"
              << "  narrow_tl_wl\n"
              << "  cmpbep_noperspective_interpolation\n"
              << "  no_index_buffer_variant\n"
              << "  optimize_basic_block_joins\n"
              << "  optimize_basic_block_sequences\n"
              << "  optimize_memcpy\n"
              << "  optimize_precision\n"
              << "  pre_expand_optimize\n"
              << "  program_metadata_pass\n"
              << "  range_analysis\n"
              << "  reassociate_nodes\n"
              << "  remove_dead_code\n"
              << "  remove_per_vertex_passthroughs\n"
              << "  remove_redundant_st_tile\n"
              << "  remove_undefs\n"
              << "  rewrite_sampler_transform_variant\n"
              << "  shrink_phis\n"
              << "  simplify_nodes\n"
              << "  split_blocks\n"
              << "  tls2alloca\n"
              << "  transform_for_multiview\n"
              << "  split_vector_combine\n"
              << "  varying_precision\n"
              << "  vectorizer\n"
              << "  workgroup2alloca\n"
              << "  spirv_addr_alloc\n"
              << "  spirv_per_stage_caching\n"
              << "  coalesce_fifo_attributes\n"
              << "  normalize_before_llvm\n\n"
              << "[LIR2LLVM]\n"
              << "  lir2llvm\n"
              << "  DummyModulePass\n\n"
              << "[NewPM(Module)]\n"
              << "  ValhallOptimizeFunctionCall\n"
              << "  MaliIDVSVariants\n"
              << "  MaliPilotShader\n"
              << "  ValhallOptimizeFunctionCallArgs\n"
              << "  MaliIndexAllocation\n"
              << "  mali-sink-eos-intrinsics\n"
              << "  mali-expand-lib-calls\n"
              << "  MaliUniformAllocation\n\n"
              << "[NewPM(Function)]\n"
              << "  MaliTexGatherOptimize\n"
              << "  MaliOptimizeNode\n"
              << "  MaliScalarizer\n"
              << "  mali-simplifycfg\n"
              << "  mali-latesimplifycfg\n"
              << "  MaliIC\n"
              << "  mali-loop-schedule\n"
              << "  MaliOptimizeDiscard\n"
              << "  MaliDeadVectorElementRemoval\n"
              << "  MaliLoadStoreVectorizer\n"
              << "  MaliSplitSelects\n"
              << "  DCEPass\n"
              << "  GVNPass\n"
              << "  SLPVectorizerPass\n"
              << "  LoopUnrollPass\n"
              << "  EarlyCSEPass\n"
              << "  ADCEPass\n"
              << "  DummyModulePassExit\n\n"
              << "[Valhall-MIR]\n"
              << "  ValhallDAGToDAGISel\n"
              << "  ValhallTexCombine\n"
              << "  ValhallMachineOptimizeNode\n"
              << "  ValhallAllocateFAU\n"
              << "  ValhallConstCSE\n"
              << "  ValhallOptimizeRegSequence\n"
              << "  ValhallPropagateOutputModifiers\n"
              << "  ValhallPropagateInputModifiers\n"
              << "  ValhallPeepholeOptimizer\n"
              << "  ValhallSmallConstantPropagation\n"
              << "  ValhallGlobalConstProp\n"
              << "  ValhallExpandBlend\n"
              << "  ValhallBreakLiveRange\n"
              << "  ValhallCreateImmSequence\n"
              << "  ValhallUnspiller\n"
              << "  ValhallSIMDStateSaveRestore\n"
              << "  ValhallPostRALICM\n"
              << "  ValhallInstructionPatcher\n"
              << "  ValhallPostRAOptimizeNode\n"
              << "  ValhallConvergence\n"
              << "  ValhallFinalize\n";
}

int main(int argc, char** argv) {
    std::string cpu = "tTIx.r0p0";
    std::string custom_spirv_path;
    std::string stage_arg;
    std::string emit_mode;
    std::string stop_at_pass;
    std::vector<std::string> pass_filters;
    bool dump_all_gens = false;
    bool ref_r55p0 = true;
    bool emit_bisect = false;
    bool debug_attribution = false;
    bool emit_traces = false;
    bool list_passes = false;
    bool explicit_cpu = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--cpu" && i + 1 < argc) {
            cpu = argv[++i];
            explicit_cpu = true;
        } else if (arg == "--reference-r55p0") {
            ref_r55p0 = true;
        } else if (arg == "--reference-r54p3") {
            ref_r55p0 = false;
            if (!explicit_cpu) cpu = "tTUx.r0p0";
        } else if ((arg == "--spirv" || arg == "--compile-spirv") && i + 1 < argc) {
            custom_spirv_path = argv[++i];
        } else if (arg == "--stage" && i + 1 < argc) {
            stage_arg = argv[++i];
        } else if (arg == "--emit" && i + 1 < argc) {
            emit_mode = argv[++i];
            if (emit_mode == "bisect") emit_bisect = true;
        } else if ((arg == "--pass" || arg == "--passes") && i + 1 < argc) {
            std::string raw = argv[++i];
            std::stringstream ss(raw);
            std::string item;
            while (std::getline(ss, item, ',')) {
                if (!item.empty()) pass_filters.push_back(item);
            }
        } else if (arg == "--stop-at" && i + 1 < argc) {
            stop_at_pass = argv[++i];
        } else if (arg == "--debug-attribution") {
            debug_attribution = true;
        } else if (arg == "--traces") {
            emit_traces = true;
        } else if (arg == "--list-passes") {
            list_passes = true;
        } else if (arg == "--verify-all-gens") {
            dump_all_gens = true;
        } else if (arg == "--emit-bisect") {
            emit_bisect = true;
        }
    }

    if (list_passes) {
        printHookablePasses();
        return 0;
    }

    bool quiet_ir_dump = (!emit_mode.empty() && emit_mode != "isa") || !stop_at_pass.empty() || emit_traces;
    if (!quiet_ir_dump) {
        std::cout << "======================================================================\n";
        std::cout << " ARM Mali Valhall (r54p3 / r55p0) End-to-End SPIR-V Shader Compiler\n";
        std::cout << " Full Pipeline: SPIR_Parser -> LIR -> LTO -> lir2llvm ->\n";
        std::cout << "                MaliScalarizer -> DummyModulePass -> Valhall ISA\n";
        std::cout << "======================================================================\n\n";
    }

    if (!custom_spirv_path.empty()) {
        std::ifstream in(custom_spirv_path, std::ios::binary);
        if (!in) {
            std::cerr << "ERROR: Could not open SPIR-V file: " << custom_spirv_path << "\n";
            return 1;
        }
        std::vector<char> bytes((std::istreambuf_iterator<char>(in)),
                                std::istreambuf_iterator<char>());
        if (bytes.size() < 20 || (bytes.size() % 4 != 0)) {
            std::cerr << "ERROR: Invalid SPIR-V binary size: " << bytes.size() << "\n";
            return 1;
        }
        cmpbe::cmpbe_shader_context single_ctx;
        single_ctx.shader_name = "main";
        single_ctx.language = cmpbe::ShaderLanguage::SPIRV;
        single_ctx.cpu_name = cpu;
        single_ctx.opt_level = 2;
        single_ctx.reference_r55p0 = ref_r55p0;
        single_ctx.emit_bisect = emit_bisect;
        single_ctx.debug_opts.EmitMode = emit_mode;
        single_ctx.debug_opts.DebugAttribution = debug_attribution;
        single_ctx.debug_opts.EmitTraces = emit_traces;
        for (const auto& pf : pass_filters) single_ctx.debug_opts.addPassFilter(pf);
        if (!stop_at_pass.empty()) single_ctx.debug_opts.setStopAt(stop_at_pass);
        if (stage_arg == "vertex" || stage_arg == "vert") single_ctx.stage = cmpbe::ShaderStage::Vertex;
        else if (stage_arg == "tessellation_control" || stage_arg == "tesc" || stage_arg == "tcs") single_ctx.stage = cmpbe::ShaderStage::TessControl;
        else if (stage_arg == "tessellation_evaluation" || stage_arg == "tese" || stage_arg == "tes") single_ctx.stage = cmpbe::ShaderStage::TessEval;
        else if (stage_arg == "geometry" || stage_arg == "geom") single_ctx.stage = cmpbe::ShaderStage::Geometry;
        else if (stage_arg == "compute" || stage_arg == "comp") single_ctx.stage = cmpbe::ShaderStage::Compute;
        else single_ctx.stage = cmpbe::ShaderStage::Fragment;

        single_ctx.spirv_words.resize(bytes.size() / 4);
        std::memcpy(single_ctx.spirv_words.data(), bytes.data(), bytes.size());

        std::vector<cmpbe::cmpbe_shader_context*> pipeline = { &single_ctx };
        int rc = cmpbe::cmpbe_v2_compile_multiple_shaders(pipeline, /*lto_flags=*/0);
        if (rc != 0) {
            std::cerr << "ERROR: cmpbe_v2_compile_multiple_shaders failed with rc=" << rc << "\n";
            return rc;
        }
        if (!quiet_ir_dump) {
            printShaderStageE2EReport(single_ctx);
        }
    } else {
        cmpbe::cmpbe_shader_context vert_ctx;
        vert_ctx.shader_name = "vs_main";
        vert_ctx.language = cmpbe::ShaderLanguage::SPIRV;
        vert_ctx.stage = cmpbe::ShaderStage::Vertex;
        vert_ctx.cpu_name = cpu;
        vert_ctx.opt_level = 2;
        vert_ctx.reference_r55p0 = ref_r55p0;
        vert_ctx.has_structured_buffers = true;
        vert_ctx.spirv_words = cmpbe::buildSampleVertexSpirvBinary();

        cmpbe::cmpbe_shader_context frag_ctx;
        frag_ctx.shader_name = "fs_main";
        frag_ctx.language = cmpbe::ShaderLanguage::SPIRV;
        frag_ctx.stage = cmpbe::ShaderStage::Fragment;
        frag_ctx.cpu_name = cpu;
        frag_ctx.opt_level = 2;
        frag_ctx.reference_r55p0 = ref_r55p0;
        frag_ctx.has_ray_query = true;
        frag_ctx.has_subsampled_images = true;
        frag_ctx.sample_mask_written = true;
        frag_ctx.spirv_words = cmpbe::buildSampleFragmentSpirvBinary();

        std::vector<cmpbe::cmpbe_shader_context*> pipeline = { &vert_ctx, &frag_ctx };
        int rc = cmpbe::cmpbe_v2_compile_multiple_shaders(pipeline, /*lto_flags=*/0);
        if (rc != 0) {
            std::cerr << "ERROR: cmpbe_v2_compile_multiple_shaders failed with rc=" << rc << "\n";
            return rc;
        }

        printShaderStageE2EReport(vert_ctx);
        printShaderStageE2EReport(frag_ctx);
    }

    if (dump_all_gens) {
        llvm::Triple TT("valhall-unknown-unknown");
        struct GenSpec {
            const char* name;
            mali::Valhall::StaticPipelineBuilderFn fn;
            const char* cpu;
            mali::PassConfig pc;
        };
        const GenSpec specs[20] = {
            {"gen0",  mali::Valhall::gen0,  "tVAx", mali::PassConfig::SPIRV_Vertex},
            {"gen1",  mali::Valhall::gen1,  "tVAx", mali::PassConfig::SPIRV_Fragment},
            {"gen2",  mali::Valhall::gen2,  "tVAx", mali::PassConfig::SPIRV_Compute},
            {"gen3",  mali::Valhall::gen3,  "tVAx", mali::PassConfig::SPIRV_TessCtrl},
            {"gen4",  mali::Valhall::gen4,  "tVAx", mali::PassConfig::BlendShader},
            {"gen5",  mali::Valhall::gen5,  "tVAx", mali::PassConfig::OpenCL_Kernel},
            {"gen6",  mali::Valhall::gen6,  "tTRx", mali::PassConfig::SPIRV_Vertex},
            {"gen7",  mali::Valhall::gen7,  "tTRx", mali::PassConfig::SPIRV_Fragment},
            {"gen8",  mali::Valhall::gen8,  "tTRx", mali::PassConfig::SPIRV_Compute},
            {"gen9",  mali::Valhall::gen9,  "tTRx", mali::PassConfig::SPIRV_TessCtrl},
            {"gen10", mali::Valhall::gen10, "tTRx", mali::PassConfig::BlendShader},
            {"gen11", mali::Valhall::gen11, "tTRx", mali::PassConfig::OpenCL_Kernel},
            {"gen12", mali::Valhall::gen12, "tTIx", mali::PassConfig::SPIRV_Vertex},
            {"gen13", mali::Valhall::gen13, "tTIx", mali::PassConfig::SPIRV_Fragment},
            {"gen14", mali::Valhall::gen14, "tTIx", mali::PassConfig::SPIRV_Compute},
            {"gen15", mali::Valhall::gen15, "tTIx", mali::PassConfig::SPIRV_TessCtrl},
            {"gen16", mali::Valhall::gen16, "tTIx", mali::PassConfig::BlendShader},
            {"gen17", mali::Valhall::gen17, "tTIx", mali::PassConfig::OpenCL_Kernel},
            {"gen18", mali::Valhall::gen18, "tKRx", mali::PassConfig::OpenCL_Kernel},
            {"gen19", mali::Valhall::gen19, "tDRx", mali::PassConfig::SPIRV_Fragment},
        };
        std::cout << "[2] Verifying All 20 StaticPassManager Builders (gen0 .. gen19, including tTIx/tKRx/tDRx):\n";
        for (const auto& s : specs) {
            mali::ValhallTargetMachine TM(TT, s.cpu);
            mali::Mali::StaticPassManager PM;
            s.fn(TM, s.pc, PM);
            mali::LLVMContext Ctx;
            mali::Module M("test_mod", Ctx);
            M.createFunction("main", false);
            PM.run(M);
            std::cout << "    - " << std::left << std::setw(6) << s.name
                      << " | CPU=" << s.cpu
                      << " | Passes=" << std::setw(3) << PM.getPasses().size()
                      << " | MustBeCached=" << std::setw(2) << PM.getMustBeCached().size()
                      << " | InvVecs=" << std::setw(2) << PM.getInvalidationTable().size()
                      << " | StepsExecuted=" << PM.getExecutedPassLog().size() << "\n";
        }
    }
    return 0;
}
