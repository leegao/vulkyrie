// llvm21_integration_test.cpp — Verifies unconditional LLVM-21 integration and
// zero-collision coexistence between upstream LLVM 21 IR headers and Mali IR/MIR.

#include <llvm/ADT/ArrayRef.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/StringRef.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/TargetParser/Triple.h>

#include "cmpbe/CmpbeLIRPasses.h"
#include "mali/MaliIR.h"
#include "mali/MaliMetadata.h"
#include "mali/MaliPassFramework.h"
#include "mali/StaticPassManager.h"
#include "valhall/ValhallMIR.h"
#include "valhall/ValhallStaticPipelines.h"
#include "valhall/ValhallTargetMachine.h"

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#define CHECK(cond)                                                                         \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__ << ": " #cond    \
                      << "\n";                                                              \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

namespace {

void testRealLlvm21Coexistence() {
    llvm::LLVMContext llvmCtx;
    llvm::Module llvmMod("upstream_llvm21_mod", llvmCtx);
    CHECK(llvmMod.getName() == "upstream_llvm21_mod");

    mali::LLVMContext maliCtx;
    mali::Module maliMod("mali_cleanroom_mod", maliCtx);
    CHECK(maliMod.getName() == "mali_cleanroom_mod");

    llvm::SmallVector<int, 4> vec = {1, 2, 3, 4};
    llvm::ArrayRef<int> ref(vec);
    CHECK(ref.size() == 4);
    CHECK(llvm::StringRef("__aux_pilot__").starts_with("__aux_"));
}

void testTripleAndSubtargetDispatch() {
    llvm::Triple valhallTT("valhall-unknown-unknown");
    CHECK(mali::isValhallTriple(valhallTT));
    CHECK(!mali::isBifrostTriple(valhallTT));
    CHECK(mali::Mali::MaliSubtarget::getSubtargetIndex("tTIx.r0p0", valhallTT) == 8);
    CHECK(mali::Mali::MaliSubtarget::getSubtargetIndex("tKRx.r0p0", valhallTT) == 9);
    CHECK(mali::Mali::MaliSubtarget::getSubtargetIndex("tDRx.r0p0", valhallTT) == 10);
    CHECK(mali::Mali::MaliSubtarget::getSubtargetIndex("tTUx.r0p0", valhallTT) == 6);
    CHECK(mali::Mali::MaliSubtarget::getSubtargetIndex("tVAx.r0p0", valhallTT) == 7);
    CHECK(mali::Mali::MaliSubtarget::getSubtargetIndex("tNAx.r0p0", valhallTT) == 3);

    llvm::Triple bifrostTT("bifrost-unknown-unknown");
    CHECK(mali::isBifrostTriple(bifrostTT));
    CHECK(!mali::isValhallTriple(bifrostTT));
    CHECK(mali::Mali::MaliSubtarget::getSubtargetIndex("tDVx.r0p0", bifrostTT) == 0);
    CHECK(mali::Mali::MaliSubtarget::getSubtargetIndex("tGOx.r0p0", bifrostTT) == 1);
    CHECK(mali::Mali::MaliSubtarget::getSubtargetIndex("tMIx.r0p0", bifrostTT) == 3);
}

void testAllStaticPipelines() {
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
    for (const auto& s : specs) {
        mali::ValhallTargetMachine TM(TT, s.cpu);
        mali::Mali::StaticPassManager PM;
        s.fn(TM, s.pc, PM);
        mali::LLVMContext Ctx;
        mali::Module M("test_mod", Ctx);
        M.createFunction("main", false);
        PM.run(M);
        CHECK(!PM.getPasses().empty());
        CHECK(!PM.getExecutedPassLog().empty());
    }
}

void testSampleShaderCompilation() {
    cmpbe::cmpbe_shader_context vert;
    vert.shader_name = "vs_main";
    vert.language = cmpbe::ShaderLanguage::SPIRV;
    vert.stage = cmpbe::ShaderStage::Vertex;
    vert.cpu_name = "tTIx.r0p0";
    vert.opt_level = 2;
    vert.reference_r55p0 = true;
    vert.has_structured_buffers = true;
    vert.spirv_words = cmpbe::buildSampleVertexSpirvBinary();

    cmpbe::cmpbe_shader_context frag;
    frag.shader_name = "fs_main";
    frag.language = cmpbe::ShaderLanguage::SPIRV;
    frag.stage = cmpbe::ShaderStage::Fragment;
    frag.cpu_name = "tTIx.r0p0";
    frag.opt_level = 2;
    frag.reference_r55p0 = true;
    frag.spirv_words = cmpbe::buildSampleFragmentSpirvBinary();

    std::vector<cmpbe::cmpbe_shader_context*> pipeline = {&vert, &frag};
    int rc = cmpbe::cmpbe_v2_compile_multiple_shaders(pipeline, 0);
    CHECK(rc == 0);
    CHECK(vert.llvm_module && !vert.llvm_module->Functions.empty());
    CHECK(!vert.llvm_module->Functions.front()->getMachineFunction().EmittedBinaryWords.empty());
    CHECK(frag.llvm_module && !frag.llvm_module->Functions.empty());
    CHECK(!frag.llvm_module->Functions.front()->getMachineFunction().EmittedBinaryWords.empty());
}

} // namespace

int main() {
    testRealLlvm21Coexistence();
    testTripleAndSubtargetDispatch();
    testAllStaticPipelines();
    testSampleShaderCompilation();
    std::cout << "mali_llvm21_integration_test: ALL PASSED\n";
    return 0;
}
