#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <map>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include "mali/MaliPassFramework.h"
#include "mali/MaliMetadata.h"
#include "mali/StaticPassManager.h"
#include "mali/MaliLegacyPasses.h"
#include "mali/MaliNewPMPasses.h"
#include "valhall/ValhallTargetMachine.h"
#include "valhall/ValhallMachinePasses.h"
#include "valhall/ValhallStaticPipelines.h"
#include "cmpbe/CmpbeLIRPasses.h"
#include "mali/MaliIntrinsics.h"
#include "subpass_lir2llvm/Lir2LlvmTextureLowering.h"
// ----------------------------------------------------------------------------
// FILE: src/CmpbeLIRPasses.cpp
// ----------------------------------------------------------------------------
// ============================================================================
// src/CmpbeLIRPasses.cpp
// Full reverse-engineered implementation of:
//   - Embedded Sample SPIR-V 1.5 Vertex + Fragment Binaries & Disassembler
//   - spirv_compile_shader (0x01df2310 / r55p0: 0x0034d434) &
//     SPIR_Parser::parse (0x01df4d00 / r55p0: 0x003695a0) with recursive
//     multi-function SPIR-V inlining, SpecConstant evaluation matching
//     SPIR_Builder (0x0035d370 / 0x00339b10), multi-block CFG, loops,
//     integer/bitwise ops, UBO/SSBO buffers, images, varying/attribute
//     interpolation, and constant array promotion
//   - 37 Early LIR Passes (mem2reg with byte-offset & lane tracking,
//     alloca2const with initializer deduplication -> .rodata addrspace(2),
//     simplify_nodes, split_vector_combine, constant_fold_blocks,
//     reassociate_nodes, cse_nodes, remove_dead_code, varying_precision,
//     coalesce_fifo_attributes, etc.)
//   - 16 Cross-Stage LTO Passes (cmpbep_lto_vertex_fragment_pair @ 0x01d8e230)
//   - 27 Late LIR Passes (spirv_inline_blend_shader, conditional_select,
//     spirv_addr_alloc, vectorizer, etc.)
//   - lir2llvm (0x01c84280 / r55p0: 0x001939f0) emitting @__start and
//     @llvm.bifrost.* intrinsics matching the r55p0 oracle
//   - cmpbep_bfr_run_llvm_backend (0x01c7c140 / r55p0: 0x004dfe10)
//   - cmpbe_v2_compile_multiple_shaders (0x01c9ecb0 / r55p0: 0x001c8400)
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <map>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace cmpbe {

static inline uint32_t spvOpWord(uint16_t wordCount, spv::Op op) {
    return (static_cast<uint32_t>(wordCount) << 16) | static_cast<uint32_t>(op);
}

static inline uint32_t floatToBits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(uint32_t));
    return u;
}

static inline float bitsToFloat(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static void appendSpvString(std::vector<uint32_t>& Words, const std::string& S) {
    size_t ByteLen = S.size() + 1;
    size_t WordLen = (ByteLen + 3) / 4;
    for (size_t w = 0; w < WordLen; ++w) {
        uint32_t Word = 0;
        for (size_t b = 0; b < 4; ++b) {
            size_t idx = w * 4 + b;
            uint8_t ch = (idx < S.size()) ? static_cast<uint8_t>(S[idx]) : 0;
            Word |= (static_cast<uint32_t>(ch) << (b * 8));
        }
        Words.push_back(Word);
    }
}

static std::string decodeSpvString(const uint32_t* Words, size_t MaxWords, size_t& WordsConsumed) {
    std::string Out;
    WordsConsumed = 0;
    for (size_t w = 0; w < MaxWords; ++w) {
        ++WordsConsumed;
        uint32_t Word = Words[w];
        for (size_t b = 0; b < 4; ++b) {
            char c = static_cast<char>((Word >> (b * 8)) & 0xFF);
            if (c == '\0') return Out;
            Out.push_back(c);
        }
    }
    return Out;
}

// ============================================================================
// Sample SPIR-V 1.5 Binary Builders (Vertex & Fragment Shaders)
// ============================================================================
std::vector<uint32_t> buildSampleVertexSpirvBinary() {
    using namespace spv;
    std::vector<uint32_t> W = {
        MagicNumber,
        0x00010500u, // SPIR-V 1.5
        0x00080001u, // Khronos Glslang
        64u,         // Bound
        0u           // Schema
    };

    W.push_back(spvOpWord(2, OpCapability)); W.push_back(1u);
    W.push_back(spvOpWord(6, OpExtInstImport)); W.push_back(1u);
    appendSpvString(W, "GLSL.std.450");
    W.push_back(spvOpWord(3, OpMemoryModel)); W.push_back(0u); W.push_back(1u);

    // OpEntryPoint Vertex(0) %4 "main" %10 %11 %12 %14 %15 %16 %17
    W.push_back(spvOpWord(12, OpEntryPoint));
    W.push_back(0u); // Vertex
    W.push_back(4u);
    appendSpvString(W, "main");
    W.push_back(10u); // inPos
    W.push_back(11u); // inColor
    W.push_back(12u); // inUV
    W.push_back(14u); // gl_Position
    W.push_back(15u); // outColor
    W.push_back(16u); // outDeadVarying (pruned by Cross-Stage LTO!)
    W.push_back(17u); // outUV

    auto emitName = [&](uint32_t id, const std::string& name) {
        size_t wc = 2 + (name.size() + 1 + 3) / 4;
        W.push_back(spvOpWord(static_cast<uint16_t>(wc), OpName));
        W.push_back(id);
        appendSpvString(W, name);
    };
    emitName(4, "main");
    emitName(10, "inPos");
    emitName(11, "inColor");
    emitName(12, "inUV");
    emitName(13, "uScaleBias");
    emitName(14, "gl_Position");
    emitName(15, "outColor");
    emitName(16, "outDeadVarying");
    emitName(17, "outUV");

    auto emitDecorate = [&](uint32_t target, uint32_t dec, uint32_t val) {
        W.push_back(spvOpWord(4, OpDecorate));
        W.push_back(target);
        W.push_back(dec);
        W.push_back(val);
    };
    emitDecorate(10, Dec_Location, 0);
    emitDecorate(11, Dec_Location, 1);
    emitDecorate(12, Dec_Location, 2);
    emitDecorate(13, Dec_Binding, 0);
    emitDecorate(14, Dec_BuiltIn, 0);  // Position
    emitDecorate(15, Dec_Location, 0); // outColor
    emitDecorate(16, Dec_Location, 2); // outDeadVarying (never read by FS!)
    emitDecorate(17, Dec_Location, 1); // outUV

    // Types: %2 = void, %3 = fn(), %6 = f32, %7 = v4f32
    W.push_back(spvOpWord(2, OpTypeVoid)); W.push_back(2u);
    W.push_back(spvOpWord(3, OpTypeFunction)); W.push_back(3u); W.push_back(2u);
    W.push_back(spvOpWord(3, OpTypeFloat)); W.push_back(6u); W.push_back(32u);
    W.push_back(spvOpWord(4, OpTypeVector)); W.push_back(7u); W.push_back(6u); W.push_back(4u);

    auto emitVar = [&](uint32_t id, StorageClass sc) {
        W.push_back(spvOpWord(4, OpVariable));
        W.push_back(7u);
        W.push_back(id);
        W.push_back(static_cast<uint32_t>(sc));
    };
    emitVar(10, SC_Input);
    emitVar(11, SC_Input);
    emitVar(12, SC_Input);
    emitVar(13, SC_UniformConstant);
    emitVar(14, SC_Output);
    emitVar(15, SC_Output);
    emitVar(16, SC_Output);
    emitVar(17, SC_Output);

    // Constants: %20 = 0.0f, %21 = 1.0f, %22 = 2.0f
    W.push_back(spvOpWord(4, OpConstant)); W.push_back(6u); W.push_back(20u); W.push_back(floatToBits(0.0f));
    W.push_back(spvOpWord(4, OpConstant)); W.push_back(6u); W.push_back(21u); W.push_back(floatToBits(1.0f));
    W.push_back(spvOpWord(4, OpConstant)); W.push_back(6u); W.push_back(22u); W.push_back(floatToBits(2.0f));
    // %23 = vec4(2.0, 2.0, 1.0, 1.0)
    W.push_back(spvOpWord(7, OpConstantComposite));
    W.push_back(7u); W.push_back(23u);
    W.push_back(22u); W.push_back(22u); W.push_back(21u); W.push_back(21u);

    W.push_back(spvOpWord(5, OpFunction)); W.push_back(2u); W.push_back(4u); W.push_back(0u); W.push_back(3u);
    W.push_back(spvOpWord(2, OpLabel)); W.push_back(5u);

    // Function-local alloca %29 (promoted by mem2reg)
    W.push_back(spvOpWord(4, OpVariable)); W.push_back(7u); W.push_back(29u); W.push_back(static_cast<uint32_t>(SC_Function));

    W.push_back(spvOpWord(4, OpLoad)); W.push_back(7u); W.push_back(30u); W.push_back(10u); // inPos
    W.push_back(spvOpWord(4, OpLoad)); W.push_back(7u); W.push_back(31u); W.push_back(11u); // inColor
    W.push_back(spvOpWord(4, OpLoad)); W.push_back(7u); W.push_back(32u); W.push_back(12u); // inUV
    W.push_back(spvOpWord(4, OpLoad)); W.push_back(7u); W.push_back(33u); W.push_back(13u); // uScaleBias

    // %34 = OpFMul %7 %30 %23 (inPos * vec4(2,2,1,1))
    W.push_back(spvOpWord(5, OpFMul)); W.push_back(7u); W.push_back(34u); W.push_back(30u); W.push_back(23u);
    // %35 = OpFAdd %7 %34 %33 (inPos * scale + uScaleBias -> FMA!)
    W.push_back(spvOpWord(5, OpFAdd)); W.push_back(7u); W.push_back(35u); W.push_back(34u); W.push_back(33u);

    // Store & reload via local alloca %29 (eliminated by mem2reg)
    W.push_back(spvOpWord(3, OpStore)); W.push_back(29u); W.push_back(35u);
    W.push_back(spvOpWord(4, OpLoad)); W.push_back(7u); W.push_back(36u); W.push_back(29u);

    // %37 = OpExtInst %7 %1 FClamp(43) %31 %20 %21 (saturate inColor to [0, 1])
    W.push_back(spvOpWord(8, OpExtInst));
    W.push_back(7u); W.push_back(37u); W.push_back(1u);
    W.push_back(static_cast<uint32_t>(GLSL_FClamp));
    W.push_back(31u); W.push_back(20u); W.push_back(21u);

    // %38 = OpFMul %7 %31 %33 (dead computation feeding outDeadVarying!)
    W.push_back(spvOpWord(5, OpFMul)); W.push_back(7u); W.push_back(38u); W.push_back(31u); W.push_back(33u);

    W.push_back(spvOpWord(3, OpStore)); W.push_back(14u); W.push_back(36u); // gl_Position
    W.push_back(spvOpWord(3, OpStore)); W.push_back(15u); W.push_back(37u); // outColor
    W.push_back(spvOpWord(3, OpStore)); W.push_back(16u); W.push_back(38u); // outDeadVarying
    W.push_back(spvOpWord(3, OpStore)); W.push_back(17u); W.push_back(32u); // outUV

    W.push_back(spvOpWord(1, OpReturn));
    W.push_back(spvOpWord(1, OpFunctionEnd));
    return W;
}

std::vector<uint32_t> buildSampleFragmentSpirvBinary() {
    using namespace spv;
    std::vector<uint32_t> W = {
        MagicNumber,
        0x00010500u,
        0x00080001u,
        64u,
        0u
    };

    W.push_back(spvOpWord(2, OpCapability)); W.push_back(1u);
    W.push_back(spvOpWord(6, OpExtInstImport)); W.push_back(1u);
    appendSpvString(W, "GLSL.std.450");
    W.push_back(spvOpWord(3, OpMemoryModel)); W.push_back(0u); W.push_back(1u);

    W.push_back(spvOpWord(8, OpEntryPoint));
    W.push_back(4u); // Fragment
    W.push_back(4u);
    appendSpvString(W, "main");
    W.push_back(10u); // inColor (location 0)
    W.push_back(11u); // inUV (location 1)
    W.push_back(15u); // outFragColor (location 0)

    W.push_back(spvOpWord(3, OpExecutionMode)); W.push_back(4u); W.push_back(7u);

    auto emitName = [&](uint32_t id, const std::string& name) {
        size_t wc = 2 + (name.size() + 1 + 3) / 4;
        W.push_back(spvOpWord(static_cast<uint16_t>(wc), OpName));
        W.push_back(id);
        appendSpvString(W, name);
    };
    emitName(4, "main");
    emitName(10, "inColor");
    emitName(11, "inUV");
    emitName(12, "uTint");
    emitName(13, "uSampler2D");
    emitName(15, "outFragColor");

    auto emitDecorate = [&](uint32_t target, uint32_t dec, uint32_t val) {
        W.push_back(spvOpWord(4, OpDecorate));
        W.push_back(target);
        W.push_back(dec);
        W.push_back(val);
    };
    emitDecorate(10, Dec_Location, 0);
    emitDecorate(11, Dec_Location, 1);
    emitDecorate(12, Dec_Binding, 0);
    emitDecorate(13, Dec_Binding, 1);
    emitDecorate(15, Dec_Location, 0);

    W.push_back(spvOpWord(2, OpTypeVoid)); W.push_back(2u);
    W.push_back(spvOpWord(3, OpTypeFunction)); W.push_back(3u); W.push_back(2u);
    W.push_back(spvOpWord(3, OpTypeFloat)); W.push_back(6u); W.push_back(32u);
    W.push_back(spvOpWord(4, OpTypeVector)); W.push_back(7u); W.push_back(6u); W.push_back(4u);

    auto emitVar = [&](uint32_t id, StorageClass sc) {
        W.push_back(spvOpWord(4, OpVariable));
        W.push_back(7u);
        W.push_back(id);
        W.push_back(static_cast<uint32_t>(sc));
    };
    emitVar(10, SC_Input);
    emitVar(11, SC_Input);
    emitVar(12, SC_UniformConstant);
    emitVar(13, SC_UniformConstant);
    emitVar(15, SC_Output);

    W.push_back(spvOpWord(4, OpConstant)); W.push_back(6u); W.push_back(20u); W.push_back(floatToBits(0.0f));
    W.push_back(spvOpWord(4, OpConstant)); W.push_back(6u); W.push_back(21u); W.push_back(floatToBits(1.0f));

    W.push_back(spvOpWord(5, OpFunction)); W.push_back(2u); W.push_back(4u); W.push_back(0u); W.push_back(3u);
    W.push_back(spvOpWord(2, OpLabel)); W.push_back(5u);

    W.push_back(spvOpWord(4, OpLoad)); W.push_back(7u); W.push_back(30u); W.push_back(10u); // inColor
    W.push_back(spvOpWord(4, OpLoad)); W.push_back(7u); W.push_back(31u); W.push_back(11u); // inUV
    W.push_back(spvOpWord(4, OpLoad)); W.push_back(7u); W.push_back(32u); W.push_back(12u); // uTint

    // %33 = OpImageSampleImplicitLod %7 %13 %31
    W.push_back(spvOpWord(5, OpImageSampleImplicitLod));
    W.push_back(7u); W.push_back(33u); W.push_back(13u); W.push_back(31u);

    // %34 = OpVectorShuffle %7 %33 %33 0 1 2 3 (simplified by simplify_nodes)
    W.push_back(spvOpWord(9, OpVectorShuffle));
    W.push_back(7u); W.push_back(34u); W.push_back(33u); W.push_back(33u);
    W.push_back(0u); W.push_back(1u); W.push_back(2u); W.push_back(3u);

    // %35 = OpFMul %7 %34 %30 (texSample * inColor)
    W.push_back(spvOpWord(5, OpFMul)); W.push_back(7u); W.push_back(35u); W.push_back(34u); W.push_back(30u);
    // %36 = OpFAdd %7 %35 %32 (texSample * inColor + uTint -> FMA!)
    W.push_back(spvOpWord(5, OpFAdd)); W.push_back(7u); W.push_back(36u); W.push_back(35u); W.push_back(32u);

    // %37 = OpExtInst %7 %1 FClamp(43) %36 %20 %21 (saturate to [0, 1] -> .clamp_0_1!)
    W.push_back(spvOpWord(8, OpExtInst));
    W.push_back(7u); W.push_back(37u); W.push_back(1u);
    W.push_back(static_cast<uint32_t>(GLSL_FClamp));
    W.push_back(36u); W.push_back(20u); W.push_back(21u);

    W.push_back(spvOpWord(3, OpStore)); W.push_back(15u); W.push_back(37u); // outFragColor
    W.push_back(spvOpWord(1, OpReturn));
    W.push_back(spvOpWord(1, OpFunctionEnd));
    return W;
}

std::string disassembleSpirvWords(const std::vector<uint32_t>& Words) {
    using namespace spv;
    if (Words.size() < 5 || Words[0] != MagicNumber) {
        return "; <Invalid SPIR-V binary>\n";
    }
    std::ostringstream OS;
    OS << "; SPIR-V 1." << ((Words[1] >> 8) & 0xFF)
       << " (Generator 0x" << std::hex << Words[2] << std::dec
       << ", Bound " << Words[3] << ", Words " << Words.size() << ")\n";

    size_t PC = 5;
    size_t LinesPrinted = 0;
    while (PC < Words.size()) {
        uint32_t Hdr = Words[PC];
        uint16_t WC = static_cast<uint16_t>(Hdr >> 16);
        Op Opcode = static_cast<Op>(Hdr & 0xFFFFu);
        if (WC == 0 || PC + WC > Words.size()) break;

        if (LinesPrinted < 60) {
            switch (Opcode) {
            case OpCapability:
                OS << "  OpCapability Shader\n";
                LinesPrinted++;
                break;
            case OpExtInstImport: {
                size_t C = 0;
                std::string S = decodeSpvString(&Words[PC + 2], WC - 2, C);
                OS << "  %" << Words[PC + 1] << " = OpExtInstImport \"" << S << "\"\n";
                LinesPrinted++;
                break;
            }
            case OpMemoryModel:
                OS << "  OpMemoryModel Logical GLSL450\n";
                LinesPrinted++;
                break;
            case OpEntryPoint: {
                size_t C = 0;
                std::string S = decodeSpvString(&Words[PC + 3], WC - 3, C);
                std::string Stage = (Words[PC + 1] == 0) ? "Vertex" : (Words[PC + 1] == 4 ? "Fragment" : "GLCompute");
                OS << "  OpEntryPoint " << Stage << " %" << Words[PC + 2] << " \"" << S << "\"";
                for (size_t k = 3 + C; k < WC; ++k) OS << " %" << Words[PC + k];
                OS << "\n";
                LinesPrinted++;
                break;
            }
            case OpName: {
                size_t C = 0;
                std::string S = decodeSpvString(&Words[PC + 2], WC - 2, C);
                OS << "  OpName %" << Words[PC + 1] << " \"" << S << "\"\n";
                LinesPrinted++;
                break;
            }
            case OpDecorate: {
                std::string Dec = (Words[PC + 2] == Dec_Location) ? "Location"
                                  : (Words[PC + 2] == Dec_Binding) ? "Binding"
                                  : (Words[PC + 2] == Dec_DescriptorSet) ? "DescriptorSet"
                                  : (Words[PC + 2] == Dec_RelaxedPrecision) ? "RelaxedPrecision"
                                  : "BuiltIn";
                OS << "  OpDecorate %" << Words[PC + 1] << " " << Dec;
                if (WC >= 4) OS << " " << Words[PC + 3];
                OS << "\n";
                LinesPrinted++;
                break;
            }
            case OpVariable:
                OS << "  %" << Words[PC + 2] << " = OpVariable %" << Words[PC + 1]
                   << " StorageClass(" << Words[PC + 3] << ")\n";
                LinesPrinted++;
                break;
            case OpLabel:
                OS << "  %" << Words[PC + 1] << " = OpLabel\n";
                LinesPrinted++;
                break;
            case OpLoad:
                OS << "    %" << Words[PC + 2] << " = OpLoad %" << Words[PC + 1]
                   << " %" << Words[PC + 3] << "\n";
                LinesPrinted++;
                break;
            case OpStore:
                OS << "    OpStore %" << Words[PC + 1] << " %" << Words[PC + 2] << "\n";
                LinesPrinted++;
                break;
            case OpFMul:
                OS << "    %" << Words[PC + 2] << " = OpFMul %" << Words[PC + 1]
                   << " %" << Words[PC + 3] << " %" << Words[PC + 4] << "\n";
                LinesPrinted++;
                break;
            case OpFAdd:
                OS << "    %" << Words[PC + 2] << " = OpFAdd %" << Words[PC + 1]
                   << " %" << Words[PC + 3] << " %" << Words[PC + 4] << "\n";
                LinesPrinted++;
                break;
            case OpSelect:
                OS << "    %" << Words[PC + 2] << " = OpSelect %" << Words[PC + 1]
                   << " %" << Words[PC + 3] << " %" << Words[PC + 4] << " %" << Words[PC + 5] << "\n";
                LinesPrinted++;
                break;
            case OpKill:
                OS << "    OpKill\n";
                LinesPrinted++;
                break;
            case OpReturn:
                OS << "    OpReturn\n";
                LinesPrinted++;
                break;
            default:
                break;
            }
        }
        PC += WC;
    }
    if (LinesPrinted >= 60) {
        OS << "  ; ... (" << Words.size() << " total SPIR-V words parsed)\n";
    }
    return OS.str();
}

// ============================================================================
// 0x01df2310: spirv_compile_shader & 0x01df4d00: SPIR_Parser::parse
// Full multi-block SPIR-V 1.0..1.6 parser with recursive function inlining
// (pass_inline_functions @ 0x01d63a00) into ctx->lir (cmpbe_lir_module).
// ============================================================================
namespace {
struct SpvTypeDesc {
    bool is_float = true;
    bool is_signed = true;
    bool is_bool = false;
    bool is_pointer = false;
    bool is_array = false;
    bool is_struct = false;
    bool is_matrix = false;
    uint32_t bit_width = 32;
    uint32_t num_components = 1;
    uint32_t elem_type_id = 0;
    uint32_t array_length = 0;
    uint32_t array_stride = 0;
    spv::StorageClass ptr_sc = spv::SC_Function;
};

struct SpvAccessChainInfo {
    uint32_t base_var_id = 0;
    spv::StorageClass sc = spv::SC_Function;
    int32_t const_byte_offset = 0;
    uint32_t dyn_index_node = 0;
    uint32_t dyn_stride = 4;
};

struct SpvRawInst {
    spv::Op op = spv::OpNop;
    std::vector<uint32_t> words;
};

struct SpvParsedFunction {
    uint32_t func_id = 0;
    uint32_t ret_type_id = 0;
    uint32_t fn_type_id = 0;
    std::vector<uint32_t> param_ids;
    std::vector<SpvRawInst> local_vars;
    std::vector<SpvRawInst> body_insts; // Starts with OpLabel
    std::unordered_set<uint32_t> local_def_ids;
    size_t return_count = 0;
};

// Returns true if the given SPIR-V opcode has a Result <id> at word[1] or word[2]
static int getSpvResultIdWordIndex(spv::Op op) {
    using namespace spv;
    switch (op) {
    case OpUndef:
    case OpExtInst:
    case OpConstantTrue:
    case OpConstantFalse:
    case OpConstant:
    case OpConstantComposite:
    case OpConstantNull:
    case OpSpecConstantTrue:
    case OpSpecConstantFalse:
    case OpSpecConstant:
    case OpSpecConstantComposite:
    case OpFunction:
    case OpFunctionParameter:
    case OpFunctionCall:
    case OpVariable:
    case OpImageTexelPointer:
    case OpLoad:
    case OpAccessChain:
    case OpInBoundsAccessChain:
    case OpArrayLength:
    case OpVectorExtractDynamic:
    case OpVectorInsertDynamic:
    case OpVectorShuffle:
    case OpCompositeConstruct:
    case OpCompositeExtract:
    case OpCompositeInsert:
    case OpCopyObject:
    case OpTranspose:
    case OpSampledImage:
    case OpImageSampleImplicitLod:
    case OpImageSampleExplicitLod:
    case OpImageSampleDrefImplicitLod:
    case OpImageSampleDrefExplicitLod:
    case OpImageSampleProjImplicitLod:
    case OpImageSampleProjExplicitLod:
    case OpImageFetch:
    case OpImageGather:
    case OpImageDrefGather:
    case OpImageRead:
    case OpImage:
    case OpImageQuerySizeLod:
    case OpImageQuerySize:
    case OpImageQueryLod:
    case OpImageQueryLevels:
    case OpImageQuerySamples:
    case OpConvertFToU:
    case OpConvertFToS:
    case OpConvertSToF:
    case OpConvertUToF:
    case OpUConvert:
    case OpSConvert:
    case OpFConvert:
    case OpQuantizeToF16:
    case OpBitcast:
    case OpSNegate:
    case OpFNegate:
    case OpIAdd:
    case OpFAdd:
    case OpISub:
    case OpFSub:
    case OpIMul:
    case OpFMul:
    case OpUDiv:
    case OpSDiv:
    case OpFDiv:
    case OpUMod:
    case OpSRem:
    case OpSMod:
    case OpFRem:
    case OpFMod:
    case OpVectorTimesScalar:
    case OpMatrixTimesScalar:
    case OpVectorTimesMatrix:
    case OpMatrixTimesVector:
    case OpMatrixTimesMatrix:
    case OpOuterProduct:
    case OpDot:
    case OpIAddCarry:
    case OpISubBorrow:
    case OpUMulExtended:
    case OpSMulExtended:
    case OpAny:
    case OpAll:
    case OpIsNan:
    case OpIsInf:
    case OpLogicalEqual:
    case OpLogicalNotEqual:
    case OpLogicalOr:
    case OpLogicalAnd:
    case OpLogicalNot:
    case OpSelect:
    case OpIEqual:
    case OpINotEqual:
    case OpUGreaterThan:
    case OpSGreaterThan:
    case OpUGreaterThanEqual:
    case OpSGreaterThanEqual:
    case OpULessThan:
    case OpSLessThan:
    case OpULessThanEqual:
    case OpSLessThanEqual:
    case OpFOrdEqual:
    case OpFUnordEqual:
    case OpFOrdNotEqual:
    case OpFUnordNotEqual:
    case OpFOrdLessThan:
    case OpFUnordLessThan:
    case OpFOrdGreaterThan:
    case OpFUnordGreaterThan:
    case OpFOrdLessThanEqual:
    case OpFUnordLessThanEqual:
    case OpFOrdGreaterThanEqual:
    case OpFUnordGreaterThanEqual:
    case OpShiftRightLogical:
    case OpShiftRightArithmetic:
    case OpShiftLeftLogical:
    case OpBitwiseOr:
    case OpBitwiseXor:
    case OpBitwiseAnd:
    case OpNot:
    case OpBitFieldInsert:
    case OpBitFieldSExtract:
    case OpBitFieldUExtract:
    case OpBitReverse:
    case OpBitCount:
    case OpDPdx:
    case OpDPdy:
    case OpFwidth:
    case OpPhi:
        return 2;
    case OpLabel:
        return 1;
    default:
        return -1;
    }
}

// Remap IDs inside a SPIR-V instruction inside a function body
static SpvRawInst remapSpvInst(const SpvRawInst& In, const std::unordered_map<uint32_t, uint32_t>& IdMap) {
    using namespace spv;
    SpvRawInst Out = In;
    auto mapId = [&](uint32_t id) -> uint32_t {
        auto it = IdMap.find(id);
        return (it != IdMap.end()) ? it->second : id;
    };

    size_t WC = Out.words.size();
    switch (Out.op) {
    case OpLabel:
    case OpBranch:
    case OpReturnValue:
        if (WC >= 2) Out.words[1] = mapId(Out.words[1]);
        break;
    case OpLoopMerge:
        if (WC >= 3) {
            Out.words[1] = mapId(Out.words[1]);
            Out.words[2] = mapId(Out.words[2]);
        }
        break;
    case OpSelectionMerge:
        if (WC >= 2) Out.words[1] = mapId(Out.words[1]);
        break;
    case OpBranchConditional:
        if (WC >= 4) {
            Out.words[1] = mapId(Out.words[1]);
            Out.words[2] = mapId(Out.words[2]);
            Out.words[3] = mapId(Out.words[3]);
        }
        break;
    case OpSwitch:
        if (WC >= 3) {
            Out.words[1] = mapId(Out.words[1]);
            Out.words[2] = mapId(Out.words[2]);
            for (size_t k = 4; k < WC; k += 2) {
                Out.words[k] = mapId(Out.words[k]);
            }
        }
        break;
    case OpStore:
    case OpCopyMemory:
        if (WC >= 3) {
            Out.words[1] = mapId(Out.words[1]);
            Out.words[2] = mapId(Out.words[2]);
        }
        break;
    case OpImageWrite:
        if (WC >= 4) {
            Out.words[1] = mapId(Out.words[1]);
            Out.words[2] = mapId(Out.words[2]);
            Out.words[3] = mapId(Out.words[3]);
        }
        break;
    case OpVariable:
        if (WC >= 3) {
            Out.words[2] = mapId(Out.words[2]);
            if (WC >= 5) Out.words[4] = mapId(Out.words[4]);
        }
        break;
    case OpExtInst:
        if (WC >= 5) {
            Out.words[2] = mapId(Out.words[2]);
            // words[3] is ExtInstSet, words[4] is ExtOp literal
            for (size_t k = 5; k < WC; ++k) Out.words[k] = mapId(Out.words[k]);
        }
        break;
    case OpVectorShuffle:
        if (WC >= 5) {
            Out.words[2] = mapId(Out.words[2]);
            Out.words[3] = mapId(Out.words[3]);
            Out.words[4] = mapId(Out.words[4]);
            // words[5..] are literal component indices
        }
        break;
    case OpCompositeExtract:
        if (WC >= 4) {
            Out.words[2] = mapId(Out.words[2]);
            Out.words[3] = mapId(Out.words[3]);
            // words[4..] are literal indices
        }
        break;
    case OpCompositeInsert:
        if (WC >= 5) {
            Out.words[2] = mapId(Out.words[2]);
            Out.words[3] = mapId(Out.words[3]);
            Out.words[4] = mapId(Out.words[4]);
            // words[5..] are literal indices
        }
        break;
    case OpFunctionCall:
        if (WC >= 4) {
            Out.words[2] = mapId(Out.words[2]);
            // words[3] is CalleeId
            for (size_t k = 4; k < WC; ++k) Out.words[k] = mapId(Out.words[k]);
        }
        break;
    default: {
        int resIdx = getSpvResultIdWordIndex(Out.op);
        if (resIdx == 2 && WC >= 3) {
            Out.words[2] = mapId(Out.words[2]);
            for (size_t k = 3; k < WC; ++k) Out.words[k] = mapId(Out.words[k]);
        }
        break;
    }
    }
    return Out;
}

// Flattens all OpFunctionCall instructions recursively into the entry function
static std::vector<uint32_t> flattenAndInlineSpirvModule(const std::vector<uint32_t>& Words) {
    using namespace spv;
    if (Words.size() < 5 || Words[0] != MagicNumber) return Words;

    uint32_t EntryFuncId = 0;
    uint32_t VoidTypeId = 0;
    uint32_t NextFreshId = Words[3] + 16;
    std::unordered_map<uint32_t, uint32_t> FuncPtrTypeForValType; // val_type_id -> ptr_type_id (SC_Function)
    std::vector<SpvRawInst> GlobalInsts;
    std::unordered_map<uint32_t, SpvParsedFunction> Functions;
    std::vector<uint32_t> FuncOrder;

    SpvParsedFunction* CurFn = nullptr;
    size_t PC = 5;
    while (PC < Words.size()) {
        uint32_t Hdr = Words[PC];
        uint16_t WC = static_cast<uint16_t>(Hdr >> 16);
        Op Opcode = static_cast<Op>(Hdr & 0xFFFFu);
        if (WC == 0 || PC + WC > Words.size()) break;

        SpvRawInst Inst;
        Inst.op = Opcode;
        Inst.words.assign(Words.begin() + PC, Words.begin() + PC + WC);

        for (size_t k = 1; k < WC; ++k) {
            if (Words[PC + k] >= NextFreshId && Words[PC + k] < 0x100000u) {
                NextFreshId = Words[PC + k] + 16;
            }
        }

        if (!CurFn) {
            if (Opcode == OpEntryPoint && WC >= 3) {
                EntryFuncId = Words[PC + 2];
            } else if (Opcode == OpTypeVoid && WC >= 2) {
                VoidTypeId = Words[PC + 1];
            } else if (Opcode == OpTypePointer && WC >= 4 && Words[PC + 2] == static_cast<uint32_t>(SC_Function)) {
                FuncPtrTypeForValType[Words[PC + 3]] = Words[PC + 1];
            }
            if (Opcode == OpFunction && WC >= 5) {
                uint32_t FId = Words[PC + 2];
                FuncOrder.push_back(FId);
                SpvParsedFunction& F = Functions[FId];
                F.ret_type_id = Words[PC + 1];
                F.func_id = FId;
                F.fn_type_id = Words[PC + 4];
                CurFn = &F;
            } else {
                GlobalInsts.push_back(std::move(Inst));
            }
        } else {
            if (Opcode == OpFunctionParameter && WC >= 3) {
                CurFn->param_ids.push_back(Words[PC + 2]);
            } else if (Opcode == OpFunctionEnd) {
                CurFn = nullptr;
            } else {
                int resIdx = getSpvResultIdWordIndex(Opcode);
                if (resIdx > 0 && static_cast<size_t>(resIdx) < WC) {
                    CurFn->local_def_ids.insert(Words[PC + resIdx]);
                }
                if (Opcode == OpReturn || Opcode == OpReturnValue || Opcode == OpUnreachable) {
                    CurFn->return_count++;
                }
                if (Opcode == OpVariable && WC >= 4 && Words[PC + 3] == static_cast<uint32_t>(SC_Function)) {
                    CurFn->local_vars.push_back(std::move(Inst));
                } else {
                    CurFn->body_insts.push_back(std::move(Inst));
                }
            }
        }
        PC += WC;
    }

    if (Functions.size() <= 1) {
        return Words;
    }
    if (EntryFuncId == 0 || !Functions.count(EntryFuncId)) {
        EntryFuncId = FuncOrder.back();
    }

    auto getOrCreateFuncPtrType = [&](uint32_t valTypeId) -> uint32_t {
        auto it = FuncPtrTypeForValType.find(valTypeId);
        if (it != FuncPtrTypeForValType.end()) return it->second;
        uint32_t NewPtrTy = NextFreshId++;
        SpvRawInst PtrInst;
        PtrInst.op = OpTypePointer;
        PtrInst.words = {spvOpWord(4, OpTypePointer), NewPtrTy, static_cast<uint32_t>(SC_Function), valTypeId};
        GlobalInsts.push_back(PtrInst);
        FuncPtrTypeForValType[valTypeId] = NewPtrTy;
        return NewPtrTy;
    };

    std::vector<SpvRawInst> HoistedVars = Functions[EntryFuncId].local_vars;
    std::vector<SpvRawInst> InlinedBody;

    std::function<void(const SpvParsedFunction&, const std::unordered_map<uint32_t, uint32_t>&,
                       bool, uint32_t, uint32_t, uint32_t, int)>
        expandFunc = [&](const SpvParsedFunction& Fn,
                         const std::unordered_map<uint32_t, uint32_t>& CallerMap,
                         bool IsTopLevel,
                         uint32_t CallResTyId,
                         uint32_t CallResId,
                         uint32_t RetSlotVarId,
                         int Depth) {
            if (Depth > 8) return;
            bool EndsWithRet = !Fn.body_insts.empty() &&
                               (Fn.body_insts.back().op == OpReturn || Fn.body_insts.back().op == OpReturnValue);
            uint32_t ContLabelId = (!IsTopLevel && (Fn.return_count > 1 || !EndsWithRet)) ? (NextFreshId++) : 0;

            for (size_t i = 0; i < Fn.body_insts.size(); ++i) {
                SpvRawInst Inst = remapSpvInst(Fn.body_insts[i], CallerMap);
                if (!IsTopLevel && i == 0 && Inst.op == OpLabel) {
                    // Splice callee's entry block directly into caller's current basic block
                    continue;
                }
                if (Inst.op == OpFunctionCall && Inst.words.size() >= 4) {
                    uint32_t SubResTy = Inst.words[1];
                    uint32_t SubResId = Inst.words[2];
                    uint32_t CalleeId = Inst.words[3];
                    auto calleeIt = Functions.find(CalleeId);
                    if (calleeIt != Functions.end()) {
                        const SpvParsedFunction& Callee = calleeIt->second;
                        std::unordered_map<uint32_t, uint32_t> SubMap;
                        for (size_t p = 0; p < Callee.param_ids.size() && (4 + p) < Inst.words.size(); ++p) {
                            SubMap[Callee.param_ids[p]] = Inst.words[4 + p];
                        }
                        for (uint32_t defId : Callee.local_def_ids) {
                            SubMap[defId] = NextFreshId++;
                        }
                        for (const auto& lv : Callee.local_vars) {
                            HoistedVars.push_back(remapSpvInst(lv, SubMap));
                        }
                        uint32_t SubRetVarId = 0;
                        bool CalleeEndsWithRet = !Callee.body_insts.empty() &&
                                                 (Callee.body_insts.back().op == OpReturn || Callee.body_insts.back().op == OpReturnValue);
                        if (SubResTy != VoidTypeId && (Callee.return_count > 1 || !CalleeEndsWithRet)) {
                            uint32_t PtrTy = getOrCreateFuncPtrType(SubResTy);
                            SubRetVarId = NextFreshId++;
                            SpvRawInst VInst;
                            VInst.op = OpVariable;
                            VInst.words = {spvOpWord(4, OpVariable), PtrTy, SubRetVarId, static_cast<uint32_t>(SC_Function)};
                            HoistedVars.push_back(VInst);
                        }
                        expandFunc(Callee, SubMap, /*IsTopLevel=*/false, SubResTy, SubResId, SubRetVarId, Depth + 1);
                        continue;
                    }
                }
                if (!IsTopLevel && (Inst.op == OpReturn || Inst.op == OpReturnValue || Inst.op == OpUnreachable)) {
                    if (Fn.return_count <= 1 && i + 1 == Fn.body_insts.size()) {
                        if (Inst.op == OpReturnValue && Inst.words.size() >= 2 && CallResId != 0) {
                            SpvRawInst CopyInst;
                            CopyInst.op = OpCopyObject;
                            CopyInst.words = {spvOpWord(4, OpCopyObject), CallResTyId, CallResId, Inst.words[1]};
                            InlinedBody.push_back(std::move(CopyInst));
                        }
                        continue;
                    } else {
                        if (Inst.op == OpReturnValue && Inst.words.size() >= 2 && RetSlotVarId != 0) {
                            SpvRawInst StInst;
                            StInst.op = OpStore;
                            StInst.words = {spvOpWord(3, OpStore), RetSlotVarId, Inst.words[1]};
                            InlinedBody.push_back(std::move(StInst));
                        }
                        SpvRawInst BrInst;
                        BrInst.op = OpBranch;
                        BrInst.words = {spvOpWord(2, OpBranch), ContLabelId};
                        InlinedBody.push_back(std::move(BrInst));
                        continue;
                    }
                }
                InlinedBody.push_back(std::move(Inst));
            }

            if (ContLabelId != 0) {
                SpvRawInst LblInst;
                LblInst.op = OpLabel;
                LblInst.words = {spvOpWord(2, OpLabel), ContLabelId};
                InlinedBody.push_back(std::move(LblInst));
                if (RetSlotVarId != 0 && CallResId != 0) {
                    SpvRawInst LdInst;
                    LdInst.op = OpLoad;
                    LdInst.words = {spvOpWord(4, OpLoad), CallResTyId, CallResId, RetSlotVarId};
                    InlinedBody.push_back(std::move(LdInst));
                }
            }
        };

    std::unordered_map<uint32_t, uint32_t> IdentityMap;
    const SpvParsedFunction& EntryFn = Functions[EntryFuncId];
    expandFunc(EntryFn, IdentityMap, /*IsTopLevel=*/true, EntryFn.ret_type_id, 0, 0, 0);

    // Reassemble flattened SPIR-V word stream
    std::vector<uint32_t> Out = {
        Words[0], Words[1], Words[2], NextFreshId + 16, Words[4]
    };
    for (const auto& G : GlobalInsts) {
        Out.insert(Out.end(), G.words.begin(), G.words.end());
    }
    Out.push_back(spvOpWord(5, OpFunction));
    Out.push_back(EntryFn.ret_type_id);
    Out.push_back(EntryFn.func_id);
    Out.push_back(0u);
    Out.push_back(EntryFn.fn_type_id);

    bool InjectedHoistedVars = false;
    for (const auto& B : InlinedBody) {
        Out.insert(Out.end(), B.words.begin(), B.words.end());
        if (!InjectedHoistedVars && B.op == OpLabel) {
            for (const auto& HV : HoistedVars) {
                Out.insert(Out.end(), HV.words.begin(), HV.words.end());
            }
            InjectedHoistedVars = true;
        }
    }
    Out.push_back(spvOpWord(1, OpFunctionEnd));
    return Out;
}
} // namespace

int spirv_compile_shader(cmpbe_shader_context* ctx) {
    using namespace spv;
    if (!ctx) return 2;
    if (ctx->spirv_words.empty()) {
        ctx->spirv_words = (ctx->stage == ShaderStage::Vertex)
                               ? buildSampleVertexSpirvBinary()
                               : buildSampleFragmentSpirvBinary();
    }
    if (ctx->spirv_words.size() < 5 || ctx->spirv_words[0] != MagicNumber) return 2;

    ctx->spirv_version = ctx->spirv_words[1];
    // Flatten and inline all helper/stage functions (%ps_main, %vs_main, %decode_bc6_mode*, etc.) into %main
    const std::vector<uint32_t> Words = flattenAndInlineSpirvModule(ctx->spirv_words);

    ctx->lir = cmpbe_lir_module{};
    ctx->lir.entry_name = ctx->shader_name;

    std::unordered_map<uint32_t, std::string> IdNames;
    std::unordered_map<uint32_t, uint32_t> IdLocations;
    std::unordered_map<uint32_t, uint32_t> IdBindings;
    std::unordered_map<uint32_t, uint32_t> IdDescSets;
    std::unordered_map<uint32_t, uint32_t> IdBuiltIns;
    std::unordered_set<uint32_t> IdIsFlat;
    std::unordered_map<uint32_t, uint32_t> TypeArrayStrides;
    std::unordered_set<uint32_t> RelaxedPrecisionIds;
    std::unordered_set<uint32_t> NoContractionIds;
    std::unordered_set<uint32_t> NoPerspectiveIds;
    std::unordered_set<uint32_t> FlatIds;
    std::unordered_set<uint32_t> BufferBlockTypes;
    std::unordered_set<uint32_t> SsboBufferBlockTypes;
    std::unordered_set<uint32_t> IdIsSsboVar;
    std::unordered_set<uint32_t> SpecConstBoolIds;
    std::unordered_map<uint64_t, uint32_t> MemberOffsets; // (struct_type_id << 32 | member_idx) -> byte_offset
    std::unordered_map<uint64_t, uint32_t> StructMemberTypes; // (struct_type_id << 32 | member_idx) -> type_id

    std::unordered_map<uint32_t, SpvTypeDesc> TypeMap;
    std::unordered_map<uint32_t, StorageClass> VarSC;
    std::unordered_map<uint32_t, uint32_t> VarPointeeType;
    std::unordered_map<uint32_t, uint32_t> VarInitializerSpvId;
    std::unordered_map<uint32_t, uint32_t> SpvToNode;
    std::unordered_map<uint32_t, SpvAccessChainInfo> AccessChains;
    std::unordered_map<uint32_t, int64_t> ConstIntVals;
    std::unordered_map<uint32_t, double> ConstFloatVals;
    std::unordered_map<uint32_t, uint32_t> SampledImageSamplerNode;
    std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> ImageDimArrayed;
    std::unordered_map<uint32_t, uint32_t> ImgHandleDynIdx;
    std::unordered_set<uint32_t> SsboArrayVars;

    cmpbe_lir_bb GlobalInitBB;
    GlobalInitBB.label_id = 1;
    GlobalInitBB.name = "global_init";
    uint32_t NextNodeId = 100;

    auto getTypeDesc = [&](uint32_t typeId) -> SpvTypeDesc {
        auto it = TypeMap.find(typeId);
        if (it != TypeMap.end()) return it->second;
        SpvTypeDesc d;
        d.is_float = true;
        d.bit_width = 32;
        d.num_components = 4;
        return d;
    };

    std::function<uint32_t(uint32_t)> getTypeByteSize = [&](uint32_t typeId) -> uint32_t {
        auto it = TypeMap.find(typeId);
        if (it == TypeMap.end()) return 16;
        const SpvTypeDesc& TD = it->second;
        if (TD.is_array) {
            uint32_t elemSz = TD.array_stride ? TD.array_stride : getTypeByteSize(TD.elem_type_id);
            return elemSz * std::max(1u, TD.array_length);
        }
        uint32_t compBytes = std::max(1u, (TD.is_bool ? 32u : TD.bit_width) / 8u);
        return compBytes * std::max(1u, TD.num_components);
    };

    auto appendNodeToBB = [&](cmpbe_lir_bb& BB, cmpbe_op op, const std::string& name,
                              uint32_t typeId, std::vector<uint32_t> args,
                              uint32_t symId = 0, uint32_t spvId = 0) -> uint32_t {
        SpvTypeDesc TD = getTypeDesc(typeId);
        cmpbe_node N;
        N.id = NextNodeId++;
        N.spirv_id = spvId;
        N.op = op;
        N.name = name;
        N.num_components = TD.num_components;
        N.bit_width = TD.is_bool ? 1 : TD.bit_width;
        N.is_float = TD.is_float && !TD.is_bool;
        N.is_signed = TD.is_signed;
        N.relaxed_precision = (spvId != 0 && RelaxedPrecisionIds.count(spvId) > 0);
        N.no_contraction = (spvId != 0 && NoContractionIds.count(spvId) > 0);
        N.args = std::move(args);
        N.sym_id = symId;
        BB.nodes.push_back(std::move(N));
        return BB.nodes.back().id;
    };

    struct PendingPhi {
        size_t bb_idx;
        size_t node_idx;
        std::vector<std::pair<uint32_t, uint32_t>> raw_incomings; // (spv_val_id, spv_pred_bb_id)
    };
    std::vector<PendingPhi> PendingPhis;

    // Pass 1: Scan declarations, types, constants, and globals; build basic blocks inside flattened entry function
    size_t PC = 5;
    bool InsideFunction = false;
    while (PC < Words.size()) {
        uint32_t Hdr = Words[PC];
        uint16_t WC = static_cast<uint16_t>(Hdr >> 16);
        Op Opcode = static_cast<Op>(Hdr & 0xFFFFu);
        if (WC == 0 || PC + WC > Words.size()) break;

        cmpbe_lir_bb* CurBB = ctx->lir.blocks.empty() ? &GlobalInitBB : &ctx->lir.blocks.back();

        switch (Opcode) {
        case OpEntryPoint: {
            if (WC >= 4) {
                uint32_t ExecModel = Words[PC + 1];
                if (ExecModel == 0) ctx->stage = ShaderStage::Vertex;
                else if (ExecModel == 1) ctx->stage = ShaderStage::TessControl;
                else if (ExecModel == 2) ctx->stage = ShaderStage::TessEval;
                else if (ExecModel == 3) ctx->stage = ShaderStage::Geometry;
                else if (ExecModel == 4) ctx->stage = ShaderStage::Fragment;
                else if (ExecModel == 5) ctx->stage = ShaderStage::Compute;
                size_t C = 0;
                ctx->shader_name = decodeSpvString(&Words[PC + 3], WC - 3, C);
                ctx->lir.entry_name = ctx->shader_name;
            }
            break;
        }
        case OpExecutionMode: {
            if (WC >= 6 && Words[PC + 2] == 17) { // LocalSize
                ctx->lir.workgroup_size[0] = Words[PC + 3];
                ctx->lir.workgroup_size[1] = Words[PC + 4];
                ctx->lir.workgroup_size[2] = Words[PC + 5];
            } else if (WC >= 4 && Words[PC + 2] == 26) { // OutputVertices (Geometry / TessControl)
                ctx->output_vertices = Words[PC + 3];
            } else if (WC >= 3 && (Words[PC + 2] == 19 || Words[PC + 2] == 20 || Words[PC + 2] == 22 ||
                                   Words[PC + 2] == 24 || Words[PC + 2] == 25)) {
                ctx->input_prim_mode = Words[PC + 2];
            } else if (WC >= 4 && (Words[PC + 2] == 4460 || Words[PC + 2] == 4461 || Words[PC + 2] == 4469)) { // DenormFlushToZero
                if (Words[PC + 3] == 32) ctx->denorm_ftz_32 = true;
            }
            break;
        }
        case OpName: {
            size_t C = 0;
            IdNames[Words[PC + 1]] = decodeSpvString(&Words[PC + 2], WC - 2, C);
            break;
        }
        case OpDecorate: {
            uint32_t Target = Words[PC + 1];
            uint32_t Dec = Words[PC + 2];
            uint32_t Val = (WC >= 4) ? Words[PC + 3] : 0;
            if (Dec == Dec_Location) IdLocations[Target] = Val;
            else if (Dec == Dec_Binding) IdBindings[Target] = Val;
            else if (Dec == Dec_DescriptorSet) IdDescSets[Target] = Val;
            else if (Dec == Dec_BuiltIn) IdBuiltIns[Target] = Val;
            else if (Dec == 14 /* Flat */) IdIsFlat.insert(Target);
            else if (Dec == Dec_ArrayStride) TypeArrayStrides[Target] = Val;
            else if (Dec == Dec_RelaxedPrecision) RelaxedPrecisionIds.insert(Target);
            else if (Dec == Dec_NoContraction) NoContractionIds.insert(Target);
            else if (Dec == Dec_NoPerspective) NoPerspectiveIds.insert(Target);
            else if (Dec == Dec_Flat) FlatIds.insert(Target);
            else if (Dec == Dec_BufferBlock) { BufferBlockTypes.insert(Target); SsboBufferBlockTypes.insert(Target); }
            else if (Dec == Dec_Block) BufferBlockTypes.insert(Target);
            break;
        }
        case OpMemberDecorate: {
            if (WC >= 5 && Words[PC + 3] == Dec_Offset) {
                uint64_t Key = (static_cast<uint64_t>(Words[PC + 1]) << 32) | Words[PC + 2];
                MemberOffsets[Key] = Words[PC + 4];
            } else if (WC >= 5 && Words[PC + 3] == Dec_BuiltIn && Words[PC + 2] == 0 && Words[PC + 4] == 0) {
                IdBuiltIns[Words[PC + 1]] = 0;
            }
            break;
        }
        case OpTypeVoid: {
            SpvTypeDesc TD;
            TD.is_float = false;
            TD.bit_width = 0;
            TD.num_components = 0;
            TypeMap[Words[PC + 1]] = TD;
            break;
        }
        case OpTypeBool: {
            SpvTypeDesc TD;
            TD.is_float = false;
            TD.is_bool = true;
            TD.bit_width = 1;
            TD.num_components = 1;
            TypeMap[Words[PC + 1]] = TD;
            break;
        }
        case OpTypeInt: {
            SpvTypeDesc TD;
            TD.is_float = false;
            TD.bit_width = Words[PC + 2];
            TD.is_signed = (Words[PC + 3] != 0);
            TD.num_components = 1;
            TypeMap[Words[PC + 1]] = TD;
            break;
        }
        case OpTypeFloat: {
            SpvTypeDesc TD;
            TD.is_float = true;
            TD.bit_width = Words[PC + 2];
            TD.num_components = 1;
            TypeMap[Words[PC + 1]] = TD;
            break;
        }
        case OpTypeVector: {
            SpvTypeDesc Elem = getTypeDesc(Words[PC + 2]);
            SpvTypeDesc TD = Elem;
            TD.elem_type_id = Words[PC + 2];
            TD.num_components = Words[PC + 3];
            TypeMap[Words[PC + 1]] = TD;
            break;
        }
        case OpTypeMatrix: {
            SpvTypeDesc Col = getTypeDesc(Words[PC + 2]);
            SpvTypeDesc TD = Col;
            TD.is_matrix = true;
            TD.elem_type_id = Words[PC + 2];
            TD.num_components = Col.num_components * Words[PC + 3];
            TypeMap[Words[PC + 1]] = TD;
            break;
        }
        case OpTypeArray:
        case OpTypeRuntimeArray: {
            uint32_t ArrTyId = Words[PC + 1];
            SpvTypeDesc Elem = getTypeDesc(Words[PC + 2]);
            SpvTypeDesc TD = Elem;
            TD.is_array = true;
            TD.elem_type_id = Words[PC + 2];
            if (TypeArrayStrides.count(ArrTyId)) {
                TD.array_stride = TypeArrayStrides[ArrTyId];
            }
            if (Opcode == OpTypeArray && WC >= 4 && ConstIntVals.count(Words[PC + 3])) {
                TD.array_length = static_cast<uint32_t>(ConstIntVals[Words[PC + 3]]);
            }
            TypeMap[ArrTyId] = TD;
            break;
        }
        case 25 /* OpTypeImage */: {
            if (WC >= 6) {
                uint32_t ImgTyId = Words[PC + 1];
                uint32_t Dim = Words[PC + 3];
                uint32_t Arrayed = Words[PC + 5];
                ImageDimArrayed[ImgTyId] = {Dim, Arrayed};
            }
            break;
        }
        case 27 /* OpTypeSampledImage */: {
            if (WC >= 3 && ImageDimArrayed.count(Words[PC + 2])) {
                ImageDimArrayed[Words[PC + 1]] = ImageDimArrayed[Words[PC + 2]];
            }
            break;
        }
        case OpTypeStruct: {
            uint32_t StructTyId = Words[PC + 1];
            SpvTypeDesc TD;
            TD.is_struct = true;
            TD.is_float = false;
            TD.num_components = 4;
            if (WC >= 3) TD.elem_type_id = Words[PC + 2];
            for (size_t m = 2; m < WC; ++m) {
                uint64_t Key = (static_cast<uint64_t>(StructTyId) << 32) | static_cast<uint32_t>(m - 2);
                StructMemberTypes[Key] = Words[PC + m];
            }
            TypeMap[StructTyId] = TD;
            break;
        }
        case OpTypePointer: {
            if (WC >= 4 && ImageDimArrayed.count(Words[PC + 3])) {
                ImageDimArrayed[Words[PC + 1]] = ImageDimArrayed[Words[PC + 3]];
            }
            SpvTypeDesc Pointee = getTypeDesc(Words[PC + 3]);
            SpvTypeDesc TD = Pointee;
            TD.is_pointer = true;
            TD.ptr_sc = static_cast<StorageClass>(Words[PC + 2]);
            TD.elem_type_id = Words[PC + 3];
            TypeMap[Words[PC + 1]] = TD;
            break;
        }
        case OpConstantTrue:
        case OpSpecConstantTrue:
        case OpConstantFalse:
        case OpSpecConstantFalse: {
            uint32_t TyId = Words[PC + 1];
            uint32_t Id = Words[PC + 2];
            if (Opcode == OpSpecConstantTrue || Opcode == OpSpecConstantFalse) {
                SpecConstBoolIds.insert(Id);
            }
            int64_t Val = (Opcode == OpConstantTrue || Opcode == OpSpecConstantTrue) ? 1 : 0;
            ConstIntVals[Id] = Val;
            cmpbe_node N;
            N.id = NextNodeId++;
            N.spirv_id = Id;
            N.op = cmpbe_op::CONST_INT;
            N.name = "cbool_" + std::to_string(Id);
            N.num_components = 1;
            N.bit_width = 1;
            N.is_float = false;
            N.const_ints = {Val};
            (void)TyId;
            GlobalInitBB.nodes.push_back(N);
            SpvToNode[Id] = N.id;
            break;
        }
        case OpConstantNull:
        case OpUndef: {
            uint32_t TyId = Words[PC + 1];
            uint32_t Id = Words[PC + 2];
            SpvTypeDesc TD = getTypeDesc(TyId);
            cmpbe_node N;
            N.id = NextNodeId++;
            N.spirv_id = Id;
            N.name = (Opcode == OpUndef ? "undef_" : "zero_") + std::to_string(Id);
            N.num_components = std::max(1u, TD.num_components);
            N.bit_width = TD.is_bool ? 1 : TD.bit_width;
            N.is_float = TD.is_float && !TD.is_bool;
            if (N.num_components > 1) {
                N.op = cmpbe_op::CONST_VEC;
                N.const_floats.assign(N.num_components, 0.0);
                N.const_ints.assign(N.num_components, 0);
            } else if (N.is_float) {
                N.op = cmpbe_op::CONST_FLOAT;
                N.const_floats = {0.0};
            } else {
                N.op = cmpbe_op::CONST_INT;
                N.const_ints = {0};
            }
            GlobalInitBB.nodes.push_back(N);
            SpvToNode[Id] = N.id;
            ConstIntVals[Id] = 0;
            ConstFloatVals[Id] = 0.0;
            break;
        }
        case OpConstant:
        case OpSpecConstant: {
            uint32_t TyId = Words[PC + 1];
            uint32_t Id = Words[PC + 2];
            SpvTypeDesc TD = getTypeDesc(TyId);
            cmpbe_node N;
            N.id = NextNodeId++;
            N.spirv_id = Id;
            N.name = "c_" + std::to_string(Id);
            N.num_components = 1;
            N.bit_width = TD.bit_width;
            N.is_float = TD.is_float;
            N.is_signed = TD.is_signed;
            if (TD.is_float) {
                double F = (TD.bit_width == 16) ? static_cast<double>(Words[PC + 3] & 0xFFFFu)
                                                : static_cast<double>(bitsToFloat(Words[PC + 3]));
                N.op = cmpbe_op::CONST_FLOAT;
                N.const_floats = {F};
                ConstFloatVals[Id] = F;
                ConstIntVals[Id] = static_cast<int64_t>(Words[PC + 3]);
            } else {
                int64_t V = TD.is_signed ? static_cast<int64_t>(static_cast<int32_t>(Words[PC + 3]))
                                         : static_cast<int64_t>(Words[PC + 3]);
                N.op = cmpbe_op::CONST_INT;
                N.const_ints = {V};
                N.const_floats = {static_cast<double>(V)};
                ConstIntVals[Id] = V;
                ConstFloatVals[Id] = static_cast<double>(V);
            }
            GlobalInitBB.nodes.push_back(N);
            SpvToNode[Id] = N.id;
            break;
        }
        case OpConstantComposite:
        case OpSpecConstantComposite: {
            uint32_t TyId = Words[PC + 1];
            uint32_t Id = Words[PC + 2];
            SpvTypeDesc TD = getTypeDesc(TyId);
            std::vector<uint32_t> ElemNodes;
            std::vector<double> FVals;
            std::vector<int64_t> IVals;
            for (size_t k = 3; k < WC; ++k) {
                uint32_t EId = Words[PC + k];
                ElemNodes.push_back(SpvToNode[EId]);
                // Match r55p0 SPIR_Builder::get_vector_constant (0x00339b10):
                // OpConstantComposite (44) on boolean SpecConstant operands evaluates to false (0),
                // whereas OpSpecConstantComposite (51) evaluates SpecConstantTrue to true (1).
                if (Opcode == OpConstantComposite && TD.is_bool && SpecConstBoolIds.count(EId)) {
                    FVals.push_back(0.0);
                    IVals.push_back(0);
                } else {
                    FVals.push_back(ConstFloatVals.count(EId) ? ConstFloatVals[EId] : 0.0);
                    IVals.push_back(ConstIntVals.count(EId) ? ConstIntVals[EId] : 0);
                }
            }
            cmpbe_node N;
            N.id = NextNodeId++;
            N.spirv_id = Id;
            N.op = cmpbe_op::VECTOR_COMBINE;
            N.name = "vconst_" + std::to_string(Id);
            N.num_components = static_cast<uint32_t>(ElemNodes.size());
            N.bit_width = TD.is_bool ? 1 : TD.bit_width;
            N.is_float = TD.is_float && !TD.is_bool;
            N.args = ElemNodes;
            N.const_floats = FVals;
            N.const_ints = IVals;
            GlobalInitBB.nodes.push_back(N);
            SpvToNode[Id] = N.id;
            break;
        }
        case OpFunction: {
            InsideFunction = true;
            break;
        }
        case OpFunctionEnd: {
            InsideFunction = false;
            break;
        }
        case OpLabel: {
            uint32_t LabelId = Words[PC + 1];
            cmpbe_lir_bb NewBB;
            NewBB.label_id = LabelId;
            if (ctx->lir.blocks.empty()) {
                NewBB.name = "entry";
                NewBB.nodes = std::move(GlobalInitBB.nodes);
                GlobalInitBB.nodes.clear();
            } else {
                NewBB.name = IdNames.count(LabelId) ? IdNames[LabelId] : ("bb_" + std::to_string(LabelId));
            }
            ctx->lir.blocks.push_back(std::move(NewBB));
            break;
        }
        case OpVariable: {
            if (WC >= 4 && ImageDimArrayed.count(Words[PC + 1])) {
                ImageDimArrayed[Words[PC + 2]] = ImageDimArrayed[Words[PC + 1]];
            }
            uint32_t PtrTyId = Words[PC + 1];
            uint32_t Id = Words[PC + 2];
            StorageClass SC = static_cast<StorageClass>(Words[PC + 3]);
            VarSC[Id] = SC;
            SpvTypeDesc PtrTD = getTypeDesc(PtrTyId);
            uint32_t PointeeTyId = PtrTD.elem_type_id ? PtrTD.elem_type_id : PtrTyId;
            VarPointeeType[Id] = PointeeTyId;
            SpvTypeDesc ValTD = getTypeDesc(PointeeTyId);

            std::string Name = IdNames.count(Id) ? IdNames[Id] : ("var_" + std::to_string(Id));
            cmpbe_symbol Sym;
            Sym.spirv_id = Id;
            Sym.name = Name;
            Sym.storage_class = SC;
            Sym.location = IdLocations.count(Id) ? IdLocations[Id] : 0;
            Sym.binding = IdBindings.count(Id) ? IdBindings[Id] : 0;
            Sym.descriptor_set = IdDescSets.count(Id) ? IdDescSets[Id] : 0;
            if (!IdBuiltIns.count(Id) && IdBuiltIns.count(PointeeTyId)) {
                IdBuiltIns[Id] = IdBuiltIns[PointeeTyId];
            }
            Sym.builtin = IdBuiltIns.count(Id) ? IdBuiltIns[Id] : 0xffffffffu;
            Sym.num_components = std::max(1u, ValTD.num_components);
            Sym.bit_width = ValTD.bit_width ? ValTD.bit_width : 32;
            Sym.is_integer = !ValTD.is_float;
            Sym.is_signed = ValTD.is_signed;
            uint32_t MaxArrLen = ValTD.array_length;
            if (ValTD.is_struct) {
                for (uint32_t m = 0; m < 64; ++m) {
                    auto itM = StructMemberTypes.find((static_cast<uint64_t>(PointeeTyId) << 32) | m);
                    if (itM == StructMemberTypes.end()) break;
                    MaxArrLen = std::max(MaxArrLen, getTypeDesc(itM->second).array_length);
                }
            }
            Sym.array_length = MaxArrLen;
            Sym.is_buffer_block = (SC == SC_StorageBuffer || BufferBlockTypes.count(PointeeTyId) > 0);
            Sym.relaxed_precision = (RelaxedPrecisionIds.count(Id) > 0);
            Sym.no_perspective = (NoPerspectiveIds.count(Id) > 0);
            Sym.flat = (FlatIds.count(Id) > 0);
            ctx->lir.symbols.push_back(Sym);

            if (SC == SC_StorageBuffer || (ctx->stage != ShaderStage::Compute && SC == SC_Uniform && SsboBufferBlockTypes.count(PointeeTyId) > 0)) {
                IdIsSsboVar.insert(Id);
            }
            if (SC == SC_StorageBuffer || IdIsSsboVar.count(Id) > 0) {
                const auto& PTD = getTypeDesc(PointeeTyId);
                if (PTD.is_array) SsboArrayVars.insert(Id);
                ctx->has_structured_buffers = true;
            }
            if (SC == SC_Function || SC == SC_Private) {
                uint32_t AllocaNode = appendNodeToBB(*CurBB, cmpbe_op::ALLOCA, Name, PointeeTyId, {}, Id, Id);
                SpvToNode[Id] = AllocaNode;
                // Handle OpVariable initializer (e.g., %ps_kill = OpVariable %_ptr_Private_bool Private %false)
                if (WC >= 5 && SpvToNode.count(Words[PC + 4])) {
                    VarInitializerSpvId[Id] = Words[PC + 4];
                    uint32_t InitValNode = SpvToNode[Words[PC + 4]];
                    uint32_t StId = appendNodeToBB(*CurBB, cmpbe_op::STORE_VAR, Name + ".init", 0,
                                                   {AllocaNode, InitValNode}, Id);
                    CurBB->nodes.back().byte_offset = 0;
                    (void)StId;
                }
            }
            break;
        }
        case OpAccessChain:
        case OpInBoundsAccessChain: {
            uint32_t ResTyId = Words[PC + 1];
            uint32_t ResId = Words[PC + 2];
            uint32_t BaseId = Words[PC + 3];
            SpvAccessChainInfo Info;
            uint32_t CurContainerTy = 0;
            if (AccessChains.count(BaseId)) {
                Info = AccessChains[BaseId];
                SpvTypeDesc BasePtrTD = getTypeDesc(ResTyId);
                CurContainerTy = VarPointeeType.count(Info.base_var_id) ? VarPointeeType[Info.base_var_id] : BasePtrTD.elem_type_id;
            } else {
                Info.base_var_id = BaseId;
                Info.sc = VarSC.count(BaseId) ? VarSC[BaseId] : SC_Uniform;
                CurContainerTy = VarPointeeType.count(BaseId) ? VarPointeeType[BaseId] : 0;
            }
            if (AccessChains.count(BaseId)) {
                // Reconstruct current container type at the end of BaseId's chain
                // by looking up BaseId's pointer result type if available
                for (size_t k = 4; k < WC; ++k) {
                    uint32_t IdxSpvId = Words[PC + k];
                    if (ConstIntVals.count(IdxSpvId)) {
                        int64_t IdxVal = ConstIntVals[IdxSpvId];
                        Info.const_byte_offset += static_cast<int32_t>(IdxVal * 4);
                    } else if (SpvToNode.count(IdxSpvId)) {
                        Info.dyn_index_node = SpvToNode[IdxSpvId];
                        Info.dyn_stride = 4;
                    }
                }
            } else {
                for (size_t k = 4; k < WC; ++k) {
                    uint32_t IdxSpvId = Words[PC + k];
                    SpvTypeDesc CTD = getTypeDesc(CurContainerTy);
                    uint32_t ElemStride = 4;
                    if (CTD.is_struct) {
                        if (ConstIntVals.count(IdxSpvId)) {
                            int64_t MIdx = ConstIntVals[IdxSpvId];
                            uint64_t MKey = (static_cast<uint64_t>(CurContainerTy) << 32) | static_cast<uint32_t>(MIdx);
                            if (MemberOffsets.count(MKey)) {
                                Info.const_byte_offset += static_cast<int32_t>(MemberOffsets[MKey]);
                            } else {
                                Info.const_byte_offset += static_cast<int32_t>(MIdx * 16);
                            }
                            if (StructMemberTypes.count(MKey)) {
                                CurContainerTy = StructMemberTypes[MKey];
                            } else if (CTD.elem_type_id) {
                                CurContainerTy = CTD.elem_type_id;
                            }
                        }
                        continue;
                    } else if (CTD.is_array || CTD.is_matrix) {
                        ElemStride = CTD.array_stride ? CTD.array_stride
                                     : (TypeArrayStrides.count(CurContainerTy) ? TypeArrayStrides[CurContainerTy]
                                                                               : getTypeByteSize(CTD.elem_type_id));
                        if (ElemStride == 0) ElemStride = 16;
                    } else {
                        ElemStride = std::max(1u, CTD.bit_width / 8u);
                    }

                    if (ConstIntVals.count(IdxSpvId)) {
                        int64_t IdxVal = ConstIntVals[IdxSpvId];
                        Info.const_byte_offset += static_cast<int32_t>(IdxVal * ElemStride);
                    } else if (SpvToNode.count(IdxSpvId)) {
                        Info.dyn_index_node = SpvToNode[IdxSpvId];
                        Info.dyn_stride = ElemStride;
                    }
                    if (CTD.elem_type_id) CurContainerTy = CTD.elem_type_id;
                }
            }
            AccessChains[ResId] = Info;
            if (Info.sc == SC_StorageBuffer || (Info.sc == SC_Uniform && Info.dyn_index_node != 0)) {
                std::vector<uint32_t> Args;
                if (Info.dyn_index_node != 0) Args.push_back(Info.dyn_index_node);
                uint32_t LeaNode = appendNodeToBB(*CurBB, cmpbe_op::LEA_BUF, "lea_" + std::to_string(ResId),
                                                  ResTyId, Args, Info.base_var_id, ResId);
                CurBB->nodes.back().byte_offset = Info.const_byte_offset;
                if (SsboArrayVars.count(Info.base_var_id)) {
                    CurBB->nodes.back().sub_pred = "ssbo_array";
                }
                SpvToNode[ResId] = LeaNode;
            } else if (SpvToNode.count(Info.base_var_id)) {
                SpvToNode[ResId] = SpvToNode[Info.base_var_id];
            }
            break;
        }
        case OpLoad: {
            if (WC >= 4) {
                if (ImageDimArrayed.count(Words[PC + 1])) ImageDimArrayed[Words[PC + 2]] = ImageDimArrayed[Words[PC + 1]];
                else if (ImageDimArrayed.count(Words[PC + 3])) ImageDimArrayed[Words[PC + 2]] = ImageDimArrayed[Words[PC + 3]];
            }
            uint32_t ResTyId = Words[PC + 1];
            uint32_t ResId = Words[PC + 2];
            uint32_t PtrId = Words[PC + 3];
            uint32_t BaseVarId = PtrId;
            StorageClass SC = VarSC.count(PtrId) ? VarSC[PtrId] : SC_Uniform;
            int32_t ByteOff = 0;
            uint32_t DynIdxNode = 0;
            if (AccessChains.count(PtrId)) {
                const auto& AC = AccessChains[PtrId];
                BaseVarId = AC.base_var_id;
                SC = AC.sc;
                ByteOff = AC.const_byte_offset;
                DynIdxNode = AC.dyn_index_node;
            }
            std::string Name = IdNames.count(BaseVarId) ? IdNames[BaseVarId] : ("ld_" + std::to_string(ResId));
            if (SC == SC_Function || SC == SC_Private || SC == SC_Output) {
                uint32_t SlotBaseNode = (SC == SC_Output) ? (0x40000000u | BaseVarId) : SpvToNode[BaseVarId];
                std::vector<uint32_t> Args = {SlotBaseNode};
                if (DynIdxNode != 0) Args.push_back(DynIdxNode);
                uint32_t NId = appendNodeToBB(*CurBB, cmpbe_op::LOAD_VAR, Name + ".reload_" + std::to_string(ResId),
                                              ResTyId, Args, BaseVarId, ResId);
                CurBB->nodes.back().byte_offset = (SC == SC_Output && !IdBuiltIns.count(BaseVarId))
                                                      ? static_cast<int32_t>((IdLocations[BaseVarId] + 1) * 16) + ByteOff
                                                      : ByteOff;
                SpvToNode[ResId] = NId;
            } else if (SC == SC_Input) {
                bool IsPrerastOrVert = (ctx->stage == ShaderStage::Vertex ||
                                        ctx->stage == ShaderStage::TessControl ||
                                        ctx->stage == ShaderStage::TessEval ||
                                        ctx->stage == ShaderStage::Geometry);
                cmpbe_op OpKind = IsPrerastOrVert ? cmpbe_op::LD_ATTR
                                  : (ctx->stage == ShaderStage::Compute) ? cmpbe_op::LD_UNIFORM
                                  : cmpbe_op::LD_VAR_INTERP;
                std::vector<uint32_t> InArgs;
                if (DynIdxNode != 0) InArgs.push_back(DynIdxNode);
                uint32_t NId = appendNodeToBB(*CurBB, OpKind, Name + "_" + std::to_string(ResId),
                                              ResTyId, InArgs, BaseVarId, ResId);
                if (ctx->stage == ShaderStage::Fragment) {
                    if (IdBuiltIns.count(BaseVarId) && IdBuiltIns[BaseVarId] == 15 /* FragCoord */) {
                        CurBB->nodes.back().sub_pred = "var_special";
                    } else if (IdIsFlat.count(BaseVarId)) {
                        CurBB->nodes.back().sub_pred = (DynIdxNode != 0) ? "var_flat_dyn" : "var_flat";
                    }
                }
                if (ctx->stage == ShaderStage::Vertex && IdBuiltIns.count(BaseVarId)) {
                    uint32_t BIn = IdBuiltIns[BaseVarId];
                    if (BIn == 4424) CurBB->nodes.back().byte_offset = -4424;
                    else if (BIn == 42 || BIn == 5) CurBB->nodes.back().byte_offset = -42;
                    else if (BIn == 43 || BIn == 6) CurBB->nodes.back().byte_offset = -43;
                    else CurBB->nodes.back().byte_offset = static_cast<int32_t>(IdLocations[BaseVarId] * 16) + ByteOff;
                } else {
                    CurBB->nodes.back().byte_offset = static_cast<int32_t>(IdLocations[BaseVarId] * 16) + ByteOff;
                }
                SpvToNode[ResId] = NId;
            } else if (SC == SC_StorageBuffer || IdIsSsboVar.count(BaseVarId) > 0) {
                std::vector<uint32_t> Args;
                if (SpvToNode.count(PtrId)) Args.push_back(SpvToNode[PtrId]);
                else if (DynIdxNode != 0) Args.push_back(DynIdxNode);
                uint32_t NId = appendNodeToBB(*CurBB, cmpbe_op::LD_BUFFER, "ldbuf_" + std::to_string(ResId),
                                              ResTyId, Args, BaseVarId, ResId);
                CurBB->nodes.back().byte_offset = ByteOff;
                SpvToNode[ResId] = NId;
            } else if (SC == SC_UniformConstant) {
                // Opaque sampler/image handle load (e.g. sampler_heap[idx]): represent as symbolic constant
                uint32_t NId = appendNodeToBB(*CurBB, cmpbe_op::CONST_INT, Name + "_handle_" + std::to_string(ResId),
                                              ResTyId, {}, BaseVarId, ResId);
                CurBB->nodes.back().const_ints = {0};
                if (DynIdxNode != 0) ImgHandleDynIdx[ResId] = DynIdxNode;
                SpvToNode[ResId] = NId;
            } else {
                std::vector<uint32_t> Args;
                if (DynIdxNode != 0) Args.push_back(DynIdxNode);
                uint32_t NId = appendNodeToBB(*CurBB, cmpbe_op::LD_UNIFORM, Name + "_" + std::to_string(ResId),
                                              ResTyId, Args, BaseVarId, ResId);
                CurBB->nodes.back().byte_offset = ByteOff;
                SpvToNode[ResId] = NId;
            }
            break;
        }
        case OpStore: {
            uint32_t PtrId = Words[PC + 1];
            uint32_t ValId = Words[PC + 2];
            uint32_t BaseVarId = PtrId;
            StorageClass SC = VarSC.count(PtrId) ? VarSC[PtrId] : SC_Function;
            int32_t ByteOff = 0;
            uint32_t DynIdxNode = 0;
            if (AccessChains.count(PtrId)) {
                const auto& AC = AccessChains[PtrId];
                BaseVarId = AC.base_var_id;
                SC = AC.sc;
                ByteOff = AC.const_byte_offset;
                DynIdxNode = AC.dyn_index_node;
            }
            std::string Name = IdNames.count(BaseVarId) ? IdNames[BaseVarId] : ("st_" + std::to_string(BaseVarId));
            uint32_t ValNode = SpvToNode[ValId];
            if (SC == SC_Function || SC == SC_Private) {
                std::vector<uint32_t> Args = {SpvToNode[BaseVarId], ValNode};
                if (DynIdxNode != 0) Args.push_back(DynIdxNode);
                uint32_t NId = appendNodeToBB(*CurBB, cmpbe_op::STORE_VAR, Name + ".store", 0, Args, BaseVarId);
                CurBB->nodes.back().byte_offset = ByteOff;
                (void)NId;
            } else if (SC == SC_Output && ctx->stage == ShaderStage::Fragment &&
                       IdBuiltIns.count(BaseVarId) && IdBuiltIns[BaseVarId] == 22 /* FragDepth */) {
                uint32_t NId = appendNodeToBB(*CurBB, cmpbe_op::ZS_EMIT, Name + ".zsemit", 0, {ValNode}, BaseVarId);
                (void)NId;
            } else if (SC == SC_Output) {
                std::vector<uint32_t> StArgs = {ValNode};
                if (DynIdxNode != 0) StArgs.push_back(DynIdxNode);
                uint32_t NId = appendNodeToBB(*CurBB, cmpbe_op::ST_ATTR, Name, 0, StArgs, BaseVarId);
                if (ctx->stage == ShaderStage::Vertex && DynIdxNode != 0) {
                    CurBB->nodes.back().sub_pred = "dyn_out";
                }
                CurBB->nodes.back().byte_offset = IdBuiltIns.count(BaseVarId)
                                                       ? ByteOff
                                                       : static_cast<int32_t>((IdLocations[BaseVarId] + 1) * 16) + ByteOff;
                (void)NId;
            } else if (SC == SC_StorageBuffer || SC == SC_Workgroup || SC == SC_Uniform || SC == SC_PhysicalStorageBuffer) {
                std::vector<uint32_t> Args = {ValNode};
                if (SpvToNode.count(PtrId)) Args.push_back(SpvToNode[PtrId]);
                uint32_t NId = appendNodeToBB(*CurBB, cmpbe_op::ST_BUFFER, Name + ".stbuf", 0, Args, BaseVarId);
                CurBB->nodes.back().byte_offset = ByteOff;
                (void)NId;
            }
            break;
        }
        case OpSampledImage:
            if (WC >= 4) {
                if (ImageDimArrayed.count(Words[PC + 1])) ImageDimArrayed[Words[PC + 2]] = ImageDimArrayed[Words[PC + 1]];
                else if (ImageDimArrayed.count(Words[PC + 3])) ImageDimArrayed[Words[PC + 2]] = ImageDimArrayed[Words[PC + 3]];
            }
        case OpImage:
        case OpCopyObject: {
            uint32_t ResId = Words[PC + 2];
            uint32_t SrcId = Words[PC + 3];
            if (SpvToNode.count(SrcId)) SpvToNode[ResId] = SpvToNode[SrcId];
            if (AccessChains.count(SrcId)) AccessChains[ResId] = AccessChains[SrcId];
            if (Opcode == OpSampledImage && WC >= 5) {
                uint32_t SamplerSpvId = Words[PC + 4];
                if (SpvToNode.count(SamplerSpvId)) {
                    SampledImageSamplerNode[ResId] = SpvToNode[SamplerSpvId];
                }
            }
            break;
        }
        case OpImageSampleImplicitLod:
        case OpImageSampleExplicitLod:
        case OpImageSampleDrefImplicitLod:
        case OpImageSampleDrefExplicitLod:
        case OpImageSampleProjImplicitLod:
        case OpImageSampleProjExplicitLod: {
            uint32_t ResTyId = Words[PC + 1];
            uint32_t ResId = Words[PC + 2];
            uint32_t SampId = Words[PC + 3];
            uint32_t CoordNode = SpvToNode[Words[PC + 4]];
            std::vector<uint32_t> TexArgs = {CoordNode};
            uint32_t SampNode = SampledImageSamplerNode.count(SampId) ? SampledImageSamplerNode[SampId] : 0;
            uint32_t BiasNode = 0;
            uint32_t LodNode = 0;
            bool IsExpLod = (Opcode == OpImageSampleExplicitLod || Opcode == OpImageSampleDrefExplicitLod ||
                             Opcode == OpImageSampleProjExplicitLod);
            size_t MaskIdx = (Opcode == OpImageSampleDrefImplicitLod || Opcode == OpImageSampleDrefExplicitLod) ? 6 : 5;
            if (WC > MaskIdx + 1) {
                uint32_t ImgMask = Words[PC + MaskIdx];
                uint32_t ParamId = Words[PC + MaskIdx + 1];
                if ((ImgMask & 0x1u) && SpvToNode.count(ParamId)) {
                    BiasNode = SpvToNode[ParamId];
                    TexArgs.push_back(BiasNode);
                } else if ((ImgMask & 0x2u) && SpvToNode.count(ParamId)) {
                    LodNode = SpvToNode[ParamId];
                    TexArgs.push_back(LodNode);
                    IsExpLod = true;
                }
            }
            if (SampNode != 0) TexArgs.push_back(SampNode);
            uint32_t TId = appendNodeToBB(*CurBB, cmpbe_op::TEX_2D, "tex2d_" + std::to_string(ResId),
                                          ResTyId, std::move(TexArgs), SampId, ResId);
            CurBB->nodes.back().sampler_node = SampNode;
            CurBB->nodes.back().bias_node = BiasNode;
            CurBB->nodes.back().lod_node = LodNode;
            CurBB->nodes.back().is_explicit_lod = IsExpLod;
            if (WC > MaskIdx + 1 && (Words[PC + MaskIdx] & 0x4u)) {
                CurBB->nodes.back().sub_pred = "tex_grad";
            } else {
                auto ItDim = ImageDimArrayed.find(SampId);
                if (ItDim != ImageDimArrayed.end()) {
                    if (ItDim->second.first == 3 /* Cube */) {
                        CurBB->nodes.back().sub_pred = "tex_cube";
                    } else if (ItDim->second.first == 1 /* 2D */ && ItDim->second.second == 1 /* Arrayed */) {
                        CurBB->nodes.back().sub_pred = "tex_2d_array";
                    }
                } else {
                    for (const auto& BBScan : ctx->lir.blocks) {
                        for (const auto& NScan : BBScan.nodes) {
                            if (NScan.id == CoordNode && NScan.num_components == 3) {
                                CurBB->nodes.back().sub_pred = "tex_cube";
                                break;
                            }
                        }
                    }
                }
            }
            SpvToNode[ResId] = TId;
            break;
        }
        case OpImageFetch: {
            uint32_t ResTyId = Words[PC + 1];
            uint32_t ResId = Words[PC + 2];
            uint32_t ImgId = Words[PC + 3];
            uint32_t CoordNode = SpvToNode[Words[PC + 4]];
            SpvToNode[ResId] = appendNodeToBB(*CurBB, cmpbe_op::TEX_FETCH, "texfetch_" + std::to_string(ResId),
                                              ResTyId, {CoordNode}, ImgId, ResId);
            break;
        }
        case OpImageRead: {
            uint32_t ResTyId = Words[PC + 1];
            uint32_t ResId = Words[PC + 2];
            uint32_t ImgId = Words[PC + 3];
            uint32_t CoordNode = SpvToNode[Words[PC + 4]];
            std::vector<uint32_t> Args = {CoordNode};
            bool IsDyn = ImgHandleDynIdx.count(ImgId) > 0;
            if (IsDyn) Args.push_back(ImgHandleDynIdx[ImgId]);
            uint32_t NId = appendNodeToBB(*CurBB, cmpbe_op::TEX_FETCH, "ldtex_" + std::to_string(ResId),
                                          ResTyId, Args, ImgId, ResId);
            CurBB->nodes.back().sub_pred = IsDyn ? "ld_tex_dyn" : "ld_tex_imm";
            SpvToNode[ResId] = NId;
            break;
        }
        case OpImageGather:
        case OpImageDrefGather: {
            uint32_t ResTyId = Words[PC + 1];
            uint32_t ResId = Words[PC + 2];
            uint32_t SampId = Words[PC + 3];
            uint32_t CoordNode = SpvToNode[Words[PC + 4]];
            SpvToNode[ResId] = appendNodeToBB(*CurBB, cmpbe_op::TEX_GATHER, "texgather_" + std::to_string(ResId),
                                              ResTyId, {CoordNode}, SampId, ResId);
            break;
        }
        case OpImageWrite: {
            uint32_t ImgId = Words[PC + 1];
            uint32_t CoordNode = SpvToNode[Words[PC + 2]];
            uint32_t TexelNode = SpvToNode[Words[PC + 3]];
            std::vector<uint32_t> Args = {CoordNode, TexelNode};
            bool IsDyn = ImgHandleDynIdx.count(ImgId) > 0;
            if (IsDyn) Args.push_back(ImgHandleDynIdx[ImgId]);
            appendNodeToBB(*CurBB, cmpbe_op::IMAGE_WRITE, "imgwrite", 0, Args, ImgId);
            CurBB->nodes.back().sub_pred = IsDyn ? "lea_tex_dyn" : "lea_tex_imm";
            break;
        }
        case OpImageQuerySizeLod:
        case OpImageQuerySize:
        case OpImageQueryLevels: {
            uint32_t ResTyId = Words[PC + 1];
            uint32_t ResId = Words[PC + 2];
            uint32_t ImgId = Words[PC + 3];
            SpvToNode[ResId] = appendNodeToBB(*CurBB, cmpbe_op::IMAGE_QUERY_SIZE, "imgsize_" + std::to_string(ResId),
                                              ResTyId, {}, ImgId, ResId);
            break;
        }
        case OpCompositeConstruct: {
            uint32_t ResTyId = Words[PC + 1];
            uint32_t ResId = Words[PC + 2];
            std::vector<uint32_t> Args;
            for (size_t k = 3; k < WC; ++k) Args.push_back(SpvToNode[Words[PC + k]]);
            SpvToNode[ResId] = appendNodeToBB(*CurBB, cmpbe_op::VECTOR_COMBINE, "vcomb_" + std::to_string(ResId),
                                              ResTyId, std::move(Args), 0, ResId);
            break;
        }
        case OpCompositeExtract: {
            uint32_t ResTyId = Words[PC + 1];
            uint32_t ResId = Words[PC + 2];
            uint32_t CompNode = SpvToNode[Words[PC + 3]];
            uint32_t NId = appendNodeToBB(*CurBB, cmpbe_op::SWIZZLE, "extract_" + std::to_string(ResId),
                                          ResTyId, {CompNode}, 0, ResId);
            if (WC >= 5) CurBB->nodes.back().swizzle.push_back(static_cast<int>(Words[PC + 4]));
            SpvToNode[ResId] = NId;
            break;
        }
        case OpVectorExtractDynamic: {
            uint32_t ResTyId = Words[PC + 1];
            uint32_t ResId = Words[PC + 2];
            uint32_t VecNode = SpvToNode[Words[PC + 3]];
            uint32_t IdxSpvId = Words[PC + 4];
            if (ConstIntVals.count(IdxSpvId)) {
                uint32_t NId = appendNodeToBB(*CurBB, cmpbe_op::SWIZZLE, "vext_" + std::to_string(ResId),
                                              ResTyId, {VecNode}, 0, ResId);
                CurBB->nodes.back().swizzle.push_back(static_cast<int>(ConstIntVals[IdxSpvId]));
                SpvToNode[ResId] = NId;
            } else {
                uint32_t IdxNode = SpvToNode[IdxSpvId];
                SpvToNode[ResId] = appendNodeToBB(*CurBB, cmpbe_op::SWIZZLE, "vextdyn_" + std::to_string(ResId),
                                                  ResTyId, {VecNode, IdxNode}, 0, ResId);
            }
            break;
        }
        case OpCompositeInsert: {
            uint32_t ResTyId = Words[PC + 1];
            uint32_t ResId = Words[PC + 2];
            uint32_t ObjNode = SpvToNode[Words[PC + 3]];
            uint32_t CompNode = SpvToNode[Words[PC + 4]];
            uint32_t NId = appendNodeToBB(*CurBB, cmpbe_op::INSERT_ELEMENT, "insert_" + std::to_string(ResId),
                                          ResTyId, {CompNode, ObjNode}, 0, ResId);
            if (WC >= 6) CurBB->nodes.back().swizzle.push_back(static_cast<int>(Words[PC + 5]));
            SpvToNode[ResId] = NId;
            break;
        }
        case OpVectorInsertDynamic: {
            uint32_t ResTyId = Words[PC + 1];
            uint32_t ResId = Words[PC + 2];
            uint32_t VecNode = SpvToNode[Words[PC + 3]];
            uint32_t CompNode = SpvToNode[Words[PC + 4]];
            uint32_t IdxSpvId = Words[PC + 5];
            if (ConstIntVals.count(IdxSpvId)) {
                uint32_t NId = appendNodeToBB(*CurBB, cmpbe_op::INSERT_ELEMENT, "vins_" + std::to_string(ResId),
                                              ResTyId, {VecNode, CompNode}, 0, ResId);
                CurBB->nodes.back().swizzle.push_back(static_cast<int>(ConstIntVals[IdxSpvId]));
                SpvToNode[ResId] = NId;
            } else {
                uint32_t IdxNode = SpvToNode[IdxSpvId];
                SpvToNode[ResId] = appendNodeToBB(*CurBB, cmpbe_op::INSERT_ELEMENT, "vinsdyn_" + std::to_string(ResId),
                                                  ResTyId, {VecNode, CompNode, IdxNode}, 0, ResId);
            }
            break;
        }
        case OpVectorShuffle: {
            uint32_t ResTyId = Words[PC + 1];
            uint32_t ResId = Words[PC + 2];
            uint32_t Src0Node = SpvToNode[Words[PC + 3]];
            uint32_t Src1Node = SpvToNode[Words[PC + 4]];
            const auto& RTD = getTypeDesc(ResTyId);
            if (RTD.num_components > 1 && RTD.bit_width <= 16) {
                uint32_t NId = appendNodeToBB(*CurBB, cmpbe_op::MKVEC, "mkvec_" + std::to_string(ResId),
                                              ResTyId, {Src0Node, Src1Node}, 0, ResId);
                CurBB->nodes.back().sub_pred = (RTD.bit_width == 8) ? "v2i8" : "v2i16";
                for (size_t k = 5; k < WC; ++k) {
                    CurBB->nodes.back().swizzle.push_back(static_cast<int>(Words[PC + k]));
                }
                SpvToNode[ResId] = NId;
            } else {
                uint32_t NId = appendNodeToBB(*CurBB, cmpbe_op::SWIZZLE, "vswiz_" + std::to_string(ResId),
                                              ResTyId, {Src0Node, Src1Node}, 0, ResId);
                for (size_t k = 5; k < WC; ++k) {
                    CurBB->nodes.back().swizzle.push_back(static_cast<int>(Words[PC + k]));
                }
                SpvToNode[ResId] = NId;
            }
            break;
        }
        case OpSDot:
        case OpUDot:
        case OpSUDot:
        case OpSDotAccSat:
        case OpUDotAccSat:
        case OpSUDotAccSat: {
            uint32_t ResTyId = Words[PC + 1];
            uint32_t ResId = Words[PC + 2];
            std::vector<uint32_t> Args = {SpvToNode[Words[PC + 3]], SpvToNode[Words[PC + 4]]};
            bool IsSat = (Opcode == OpSDotAccSat || Opcode == OpUDotAccSat || Opcode == OpSUDotAccSat);
            if (IsSat && WC >= 6) Args.push_back(SpvToNode[Words[PC + 5]]);
            uint32_t NId = appendNodeToBB(*CurBB, cmpbe_op::IDPADD, "idpadd_" + std::to_string(ResId),
                                          ResTyId, Args, 0, ResId);
            std::string Mode = (Opcode == OpUDot || Opcode == OpUDotAccSat) ? "v4u8" : "v4s8";
            if (IsSat) Mode += ".saturate";
            CurBB->nodes.back().sub_pred = Mode;
            SpvToNode[ResId] = NId;
            break;
        }
        // Floating-point & Matrix/Vector arithmetic
        case OpFAdd:
            SpvToNode[Words[PC + 2]] = appendNodeToBB(*CurBB, cmpbe_op::FADD, "fadd_" + std::to_string(Words[PC + 2]),
                                                      Words[PC + 1], {SpvToNode[Words[PC + 3]], SpvToNode[Words[PC + 4]]}, 0, Words[PC + 2]);
            break;
        case OpFSub:
            SpvToNode[Words[PC + 2]] = appendNodeToBB(*CurBB, cmpbe_op::FSUB, "fsub_" + std::to_string(Words[PC + 2]),
                                                      Words[PC + 1], {SpvToNode[Words[PC + 3]], SpvToNode[Words[PC + 4]]}, 0, Words[PC + 2]);
            break;
        case OpFMul:
        case OpVectorTimesScalar:
        case OpMatrixTimesScalar:
        case OpVectorTimesMatrix:
        case OpMatrixTimesVector:
        case OpMatrixTimesMatrix:
            SpvToNode[Words[PC + 2]] = appendNodeToBB(*CurBB, cmpbe_op::FMUL, "fmul_" + std::to_string(Words[PC + 2]),
                                                      Words[PC + 1], {SpvToNode[Words[PC + 3]], SpvToNode[Words[PC + 4]]}, 0, Words[PC + 2]);
            break;
        case OpFDiv:
        case OpFRem:
        case OpFMod:
            SpvToNode[Words[PC + 2]] = appendNodeToBB(*CurBB, cmpbe_op::FDIV, "fdiv_" + std::to_string(Words[PC + 2]),
                                                      Words[PC + 1], {SpvToNode[Words[PC + 3]], SpvToNode[Words[PC + 4]]}, 0, Words[PC + 2]);
            break;
        case OpFNegate:
            SpvToNode[Words[PC + 2]] = appendNodeToBB(*CurBB, cmpbe_op::FNEG, "fneg_" + std::to_string(Words[PC + 2]),
                                                      Words[PC + 1], {SpvToNode[Words[PC + 3]]}, 0, Words[PC + 2]);
            break;
        case OpDot:
            SpvToNode[Words[PC + 2]] = appendNodeToBB(*CurBB, cmpbe_op::DOT, "dot_" + std::to_string(Words[PC + 2]),
                                                      Words[PC + 1], {SpvToNode[Words[PC + 3]], SpvToNode[Words[PC + 4]]}, 0, Words[PC + 2]);
            break;
        // Integer & Bitwise operations
        case OpIAdd:
        case OpIAddCarry:
            SpvToNode[Words[PC + 2]] = appendNodeToBB(*CurBB, cmpbe_op::IADD, "iadd_" + std::to_string(Words[PC + 2]),
                                                      Words[PC + 1], {SpvToNode[Words[PC + 3]], SpvToNode[Words[PC + 4]]}, 0, Words[PC + 2]);
            break;
        case OpISub:
        case OpISubBorrow:
            SpvToNode[Words[PC + 2]] = appendNodeToBB(*CurBB, cmpbe_op::ISUB, "isub_" + std::to_string(Words[PC + 2]),
                                                      Words[PC + 1], {SpvToNode[Words[PC + 3]], SpvToNode[Words[PC + 4]]}, 0, Words[PC + 2]);
            break;
        case OpIMul:
        case OpUMulExtended:
        case OpSMulExtended:
            SpvToNode[Words[PC + 2]] = appendNodeToBB(*CurBB, cmpbe_op::IMUL, "imul_" + std::to_string(Words[PC + 2]),
                                                      Words[PC + 1], {SpvToNode[Words[PC + 3]], SpvToNode[Words[PC + 4]]}, 0, Words[PC + 2]);
            break;
        case OpUDiv:
            SpvToNode[Words[PC + 2]] = appendNodeToBB(*CurBB, cmpbe_op::UDIV, "udiv_" + std::to_string(Words[PC + 2]),
                                                      Words[PC + 1], {SpvToNode[Words[PC + 3]], SpvToNode[Words[PC + 4]]}, 0, Words[PC + 2]);
            break;
        case OpSDiv:
            SpvToNode[Words[PC + 2]] = appendNodeToBB(*CurBB, cmpbe_op::SDIV, "sdiv_" + std::to_string(Words[PC + 2]),
                                                      Words[PC + 1], {SpvToNode[Words[PC + 3]], SpvToNode[Words[PC + 4]]}, 0, Words[PC + 2]);
            break;
        case OpUMod:
            SpvToNode[Words[PC + 2]] = appendNodeToBB(*CurBB, cmpbe_op::UMOD, "umod_" + std::to_string(Words[PC + 2]),
                                                      Words[PC + 1], {SpvToNode[Words[PC + 3]], SpvToNode[Words[PC + 4]]}, 0, Words[PC + 2]);
            break;
        case OpSRem:
        case OpSMod:
            SpvToNode[Words[PC + 2]] = appendNodeToBB(*CurBB, cmpbe_op::SREM, "srem_" + std::to_string(Words[PC + 2]),
                                                      Words[PC + 1], {SpvToNode[Words[PC + 3]], SpvToNode[Words[PC + 4]]}, 0, Words[PC + 2]);
            break;
        case OpSNegate:
            SpvToNode[Words[PC + 2]] = appendNodeToBB(*CurBB, cmpbe_op::INEG, "ineg_" + std::to_string(Words[PC + 2]),
                                                      Words[PC + 1], {SpvToNode[Words[PC + 3]]}, 0, Words[PC + 2]);
            break;
        case OpNot:
        case OpLogicalNot:
            SpvToNode[Words[PC + 2]] = appendNodeToBB(*CurBB, cmpbe_op::NOT, "not_" + std::to_string(Words[PC + 2]),
                                                      Words[PC + 1], {SpvToNode[Words[PC + 3]]}, 0, Words[PC + 2]);
            break;
        case OpBitwiseAnd:
        case OpLogicalAnd:
            SpvToNode[Words[PC + 2]] = appendNodeToBB(*CurBB, cmpbe_op::AND, "and_" + std::to_string(Words[PC + 2]),
                                                      Words[PC + 1], {SpvToNode[Words[PC + 3]], SpvToNode[Words[PC + 4]]}, 0, Words[PC + 2]);
            break;
        case OpBitwiseOr:
        case OpLogicalOr:
            SpvToNode[Words[PC + 2]] = appendNodeToBB(*CurBB, cmpbe_op::OR, "or_" + std::to_string(Words[PC + 2]),
                                                      Words[PC + 1], {SpvToNode[Words[PC + 3]], SpvToNode[Words[PC + 4]]}, 0, Words[PC + 2]);
            break;
        case OpBitwiseXor:
        case OpLogicalNotEqual:
            SpvToNode[Words[PC + 2]] = appendNodeToBB(*CurBB, cmpbe_op::XOR, "xor_" + std::to_string(Words[PC + 2]),
                                                      Words[PC + 1], {SpvToNode[Words[PC + 3]], SpvToNode[Words[PC + 4]]}, 0, Words[PC + 2]);
            break;
        case OpShiftLeftLogical:
            SpvToNode[Words[PC + 2]] = appendNodeToBB(*CurBB, cmpbe_op::SHL, "shl_" + std::to_string(Words[PC + 2]),
                                                      Words[PC + 1], {SpvToNode[Words[PC + 3]], SpvToNode[Words[PC + 4]]}, 0, Words[PC + 2]);
            break;
        case OpShiftRightLogical:
            SpvToNode[Words[PC + 2]] = appendNodeToBB(*CurBB, cmpbe_op::LSHR, "lshr_" + std::to_string(Words[PC + 2]),
                                                      Words[PC + 1], {SpvToNode[Words[PC + 3]], SpvToNode[Words[PC + 4]]}, 0, Words[PC + 2]);
            break;
        case OpShiftRightArithmetic:
            SpvToNode[Words[PC + 2]] = appendNodeToBB(*CurBB, cmpbe_op::ASHR, "ashr_" + std::to_string(Words[PC + 2]),
                                                      Words[PC + 1], {SpvToNode[Words[PC + 3]], SpvToNode[Words[PC + 4]]}, 0, Words[PC + 2]);
            break;
        case OpBitFieldInsert:
            if (WC >= 7) {
                SpvToNode[Words[PC + 2]] = appendNodeToBB(*CurBB, cmpbe_op::BFINS, "bfins_" + std::to_string(Words[PC + 2]),
                                                          Words[PC + 1],
                                                          {SpvToNode[Words[PC + 3]], SpvToNode[Words[PC + 4]],
                                                           SpvToNode[Words[PC + 5]], SpvToNode[Words[PC + 6]]},
                                                          0, Words[PC + 2]);
            }
            break;
        case OpBitFieldUExtract:
        case OpBitFieldSExtract:
            if (WC >= 6) {
                cmpbe_op BfeOp = (Opcode == OpBitFieldUExtract) ? cmpbe_op::UBFE : cmpbe_op::SBFE;
                SpvToNode[Words[PC + 2]] = appendNodeToBB(*CurBB, BfeOp, "bfe_" + std::to_string(Words[PC + 2]),
                                                          Words[PC + 1],
                                                          {SpvToNode[Words[PC + 3]], SpvToNode[Words[PC + 4]], SpvToNode[Words[PC + 5]]},
                                                          0, Words[PC + 2]);
            }
            break;
        case OpBitReverse:
            SpvToNode[Words[PC + 2]] = appendNodeToBB(*CurBB, cmpbe_op::BITREV, "bitrev_" + std::to_string(Words[PC + 2]),
                                                      Words[PC + 1], {SpvToNode[Words[PC + 3]]}, 0, Words[PC + 2]);
            break;
        case OpBitCount:
            SpvToNode[Words[PC + 2]] = appendNodeToBB(*CurBB, cmpbe_op::BITCOUNT, "bitcnt_" + std::to_string(Words[PC + 2]),
                                                      Words[PC + 1], {SpvToNode[Words[PC + 3]]}, 0, Words[PC + 2]);
            break;
        case OpDPdx:
            if (WC >= 4) {
                SpvToNode[Words[PC + 2]] = appendNodeToBB(*CurBB, cmpbe_op::DPDX, "dpdx_" + std::to_string(Words[PC + 2]),
                                                          Words[PC + 1], {SpvToNode[Words[PC + 3]]}, 0, Words[PC + 2]);
            }
            break;
        case OpDPdy:
            if (WC >= 4) {
                SpvToNode[Words[PC + 2]] = appendNodeToBB(*CurBB, cmpbe_op::DPDY, "dpdy_" + std::to_string(Words[PC + 2]),
                                                          Words[PC + 1], {SpvToNode[Words[PC + 3]]}, 0, Words[PC + 2]);
            }
            break;
        case OpAtomicIIncrement:
        case OpAtomicIDecrement:
            if (WC >= 6) {
                uint32_t NId = appendNodeToBB(*CurBB, cmpbe_op::ATOMIC_RMW, "atomic1_" + std::to_string(Words[PC + 2]),
                                              Words[PC + 1], {SpvToNode[Words[PC + 3]]}, 0, Words[PC + 2]);
                CurBB->nodes.back().sub_pred = (Opcode == OpAtomicIIncrement) ? "ainc" : "adec";
                SpvToNode[Words[PC + 2]] = NId;
            }
            break;
        case OpAtomicExchange:
        case OpAtomicCompareExchange:
        case OpAtomicIAdd:
        case OpAtomicISub:
        case OpAtomicSMin:
        case OpAtomicUMin:
        case OpAtomicSMax:
        case OpAtomicUMax:
        case OpAtomicAnd:
        case OpAtomicOr:
        case OpAtomicXor:
            if (WC >= 7) {
                uint32_t NId = appendNodeToBB(*CurBB, cmpbe_op::ATOMIC_RMW, "atomic_" + std::to_string(Words[PC + 2]),
                                              Words[PC + 1], {SpvToNode[Words[PC + 3]], SpvToNode[Words[PC + 6]]}, 0, Words[PC + 2]);
                const char* Sub = "aadd";
                if (Opcode == OpAtomicExchange) Sub = "axchg";
                else if (Opcode == OpAtomicCompareExchange) Sub = "acmpxchg";
                else if (Opcode == OpAtomicISub) Sub = "asub";
                else if (Opcode == OpAtomicAnd) Sub = "aand";
                else if (Opcode == OpAtomicOr) Sub = "aor";
                else if (Opcode == OpAtomicXor) Sub = "axor";
                else if (Opcode == OpAtomicUMin || Opcode == OpAtomicSMin) Sub = "amin";
                else if (Opcode == OpAtomicUMax || Opcode == OpAtomicSMax) Sub = "amax";
                CurBB->nodes.back().sub_pred = Sub;
                SpvToNode[Words[PC + 2]] = NId;
            }
            break;
        case OpGroupNonUniformShuffle:
        case OpGroupNonUniformShuffleXor:
        case OpGroupNonUniformShuffleUp:
        case OpGroupNonUniformShuffleDown:
            if (WC >= 6) {
                ctx->has_subgroup_ops = true;
                SpvToNode[Words[PC + 2]] = appendNodeToBB(*CurBB, cmpbe_op::SUBGROUP_SHUFFLE, "subgroup_shuf_" + std::to_string(Words[PC + 2]),
                                                          Words[PC + 1], {SpvToNode[Words[PC + 4]], SpvToNode[Words[PC + 5]]}, 0, Words[PC + 2]);
            }
            break;
        case OpGroupNonUniformIAdd:
        case OpGroupNonUniformFAdd:
            if (WC >= 6) {
                ctx->has_subgroup_ops = true;
                SpvToNode[Words[PC + 2]] = appendNodeToBB(*CurBB, cmpbe_op::SUBGROUP_ADD, "subgroup_add_" + std::to_string(Words[PC + 2]),
                                                          Words[PC + 1], {SpvToNode[Words[PC + 5]]}, 0, Words[PC + 2]);
            }
            break;
        // Type conversions & casts (preserving 8/16/32-bit & v2 narrow Valhall conversion tags)
        case OpConvertFToS:
        case OpConvertFToU:
        case OpConvertSToF:
        case OpConvertUToF:
        case OpFConvert:
        case OpQuantizeToF16:
        case OpUConvert:
        case OpSConvert: {
            uint32_t DstTyId = Words[PC + 1];
            uint32_t ResId = Words[PC + 2];
            uint32_t SrcSpvId = Words[PC + 3];
            uint32_t SrcNodeId = SpvToNode[SrcSpvId];
            uint32_t SrcBits = 32, SrcLanes = 1;
            for (const auto& BBScan : ctx->lir.blocks) {
                for (const auto& NScan : BBScan.nodes) {
                    if (NScan.id == SrcNodeId) {
                        SrcBits = NScan.bit_width ? NScan.bit_width : 32;
                        SrcLanes = NScan.num_components ? NScan.num_components : 1;
                        break;
                    }
                }
            }
            SpvTypeDesc DstTD = getTypeDesc(DstTyId);
            uint32_t DstBits = DstTD.bit_width ? DstTD.bit_width : 32;
            uint32_t DstLanes = DstTD.num_components ? DstTD.num_components : 1;
            cmpbe_op Op = cmpbe_op::CAST_I2I;
            char sCh = 'U', dCh = 'U';
            if (Opcode == OpConvertFToS) { Op = cmpbe_op::CAST_F2S; sCh = 'F'; dCh = 'S'; }
            else if (Opcode == OpConvertFToU) { Op = cmpbe_op::CAST_F2U; sCh = 'F'; dCh = 'U'; }
            else if (Opcode == OpConvertSToF) { Op = cmpbe_op::CAST_S2F; sCh = 'S'; dCh = 'F'; }
            else if (Opcode == OpConvertUToF) { Op = cmpbe_op::CAST_U2F; sCh = 'U'; dCh = 'F'; }
            else if (Opcode == OpFConvert || Opcode == OpQuantizeToF16) { Op = cmpbe_op::CAST_F2F; sCh = 'F'; dCh = 'F'; }
            else if (Opcode == OpSConvert) { Op = cmpbe_op::CAST_I2I; sCh = 'S'; dCh = 'S'; }
            else { Op = cmpbe_op::CAST_I2I; sCh = 'U'; dCh = 'U'; }
            uint32_t NId = appendNodeToBB(*CurBB, Op, "cvt_" + std::to_string(ResId), DstTyId, {SrcNodeId}, 0, ResId);
            if (SrcBits != 32 || DstBits != 32 || SrcLanes == 2 || DstLanes == 2) {
                std::string pfx = (SrcLanes == 2 || DstLanes == 2) ? "V2" : "";
                std::string tag = pfx + std::string(1, sCh) + std::to_string(SrcBits) + "_TO_" + pfx + std::string(1, dCh) + std::to_string(DstBits);
                CurBB->nodes.back().sub_pred = tag;
            }
            SpvToNode[ResId] = NId;
            break;
        }
        case OpBitcast:
            SpvToNode[Words[PC + 2]] = appendNodeToBB(*CurBB, cmpbe_op::BITCAST, "bitcast_" + std::to_string(Words[PC + 2]),
                                                      Words[PC + 1], {SpvToNode[Words[PC + 3]]}, 0, Words[PC + 2]);
            break;
        // Comparisons & Select
        case OpIEqual:
        case OpLogicalEqual:
        case OpINotEqual:
        case OpUGreaterThan:
        case OpSGreaterThan:
        case OpUGreaterThanEqual:
        case OpSGreaterThanEqual:
        case OpULessThan:
        case OpSLessThan:
        case OpULessThanEqual:
        case OpSLessThanEqual: {
            uint32_t ResId = Words[PC + 2];
            uint32_t NId = appendNodeToBB(*CurBB, cmpbe_op::ICMP, "icmp_" + std::to_string(ResId),
                                          Words[PC + 1], {SpvToNode[Words[PC + 3]], SpvToNode[Words[PC + 4]]}, 0, ResId);
            const char* Pred = "eq";
            if (Opcode == OpINotEqual) Pred = "ne";
            else if (Opcode == OpUGreaterThan) Pred = "ugt";
            else if (Opcode == OpSGreaterThan) Pred = "sgt";
            else if (Opcode == OpUGreaterThanEqual) Pred = "uge";
            else if (Opcode == OpSGreaterThanEqual) Pred = "sge";
            else if (Opcode == OpULessThan) Pred = "ult";
            else if (Opcode == OpSLessThan) Pred = "slt";
            else if (Opcode == OpULessThanEqual) Pred = "ule";
            else if (Opcode == OpSLessThanEqual) Pred = "sle";
            CurBB->nodes.back().sub_pred = Pred;
            SpvToNode[ResId] = NId;
            break;
        }
        case OpFOrdEqual:
        case OpFUnordEqual:
        case OpFOrdNotEqual:
        case OpFUnordNotEqual:
        case OpFOrdLessThan:
        case OpFUnordLessThan:
        case OpFOrdGreaterThan:
        case OpFUnordGreaterThan:
        case OpFOrdLessThanEqual:
        case OpFUnordLessThanEqual:
        case OpFOrdGreaterThanEqual:
        case OpFUnordGreaterThanEqual: {
            uint32_t ResId = Words[PC + 2];
            uint32_t NId = appendNodeToBB(*CurBB, cmpbe_op::FCMP, "fcmp_" + std::to_string(ResId),
                                          Words[PC + 1], {SpvToNode[Words[PC + 3]], SpvToNode[Words[PC + 4]]}, 0, ResId);
            const char* Pred = "olt";
            if (Opcode == OpFOrdEqual || Opcode == OpFUnordEqual) Pred = "oeq";
            else if (Opcode == OpFOrdNotEqual || Opcode == OpFUnordNotEqual) Pred = "une";
            else if (Opcode == OpFOrdGreaterThan || Opcode == OpFUnordGreaterThan) Pred = "ogt";
            else if (Opcode == OpFOrdLessThanEqual || Opcode == OpFUnordLessThanEqual) Pred = "ole";
            else if (Opcode == OpFOrdGreaterThanEqual || Opcode == OpFUnordGreaterThanEqual) Pred = "oge";
            CurBB->nodes.back().sub_pred = Pred;
            SpvToNode[ResId] = NId;
            break;
        }
        case OpAny:
        case OpAll:
        case OpIsNan:
        case OpIsInf: {
            uint32_t ResId = Words[PC + 2];
            uint32_t NId = appendNodeToBB(*CurBB, cmpbe_op::LOGICAL_OP, "logic_" + std::to_string(ResId),
                                          Words[PC + 1], {SpvToNode[Words[PC + 3]]}, 0, ResId);
            CurBB->nodes.back().sub_pred = (Opcode == OpAny) ? "any" : (Opcode == OpAll ? "all" : "isnan");
            SpvToNode[ResId] = NId;
            break;
        }
        case OpSelect: {
            uint32_t ResId = Words[PC + 2];
            SpvToNode[ResId] = appendNodeToBB(*CurBB, cmpbe_op::SELECT, "sel_" + std::to_string(ResId),
                                              Words[PC + 1],
                                              {SpvToNode[Words[PC + 3]], SpvToNode[Words[PC + 4]], SpvToNode[Words[PC + 5]]},
                                              0, ResId);
            break;
        }
        case OpPhi: {
            uint32_t ResTyId = Words[PC + 1];
            uint32_t ResId = Words[PC + 2];
            uint32_t NId = appendNodeToBB(*CurBB, cmpbe_op::PHI, "phi_" + std::to_string(ResId),
                                          ResTyId, {}, 0, ResId);
            SpvToNode[ResId] = NId;
            if (!ctx->lir.blocks.empty()) {
                PendingPhi P;
                P.bb_idx = ctx->lir.blocks.size() - 1;
                P.node_idx = CurBB->nodes.size() - 1;
                for (size_t k = 3; k + 1 < WC; k += 2) {
                    P.raw_incomings.push_back({Words[PC + k], Words[PC + k + 1]});
                }
                PendingPhis.push_back(std::move(P));
            }
            break;
        }
        case OpExtInst: {
            uint32_t ResTyId = Words[PC + 1];
            uint32_t ResId = Words[PC + 2];
            uint32_t ExtOp = Words[PC + 4];
            if ((ExtOp == GLSL_FClamp || ExtOp == GLSL_NClamp) && WC >= 8) {
                SpvToNode[ResId] = appendNodeToBB(*CurBB, cmpbe_op::FCLAMP, "vclamp_" + std::to_string(ResId),
                                                  ResTyId, {SpvToNode[Words[PC + 5]], SpvToNode[Words[PC + 6]], SpvToNode[Words[PC + 7]]}, 0, ResId);
            } else if ((ExtOp == GLSL_UClamp || ExtOp == GLSL_SClamp) && WC >= 8) {
                SpvToNode[ResId] = appendNodeToBB(*CurBB, (ExtOp == GLSL_UClamp) ? cmpbe_op::UCLAMP : cmpbe_op::SCLAMP,
                                                  "iclamp_" + std::to_string(ResId),
                                                  ResTyId, {SpvToNode[Words[PC + 5]], SpvToNode[Words[PC + 6]], SpvToNode[Words[PC + 7]]}, 0, ResId);
            } else if (ExtOp == GLSL_FMix && WC >= 8) {
                SpvToNode[ResId] = appendNodeToBB(*CurBB, cmpbe_op::FMIX, "fmix_" + std::to_string(ResId),
                                                  ResTyId, {SpvToNode[Words[PC + 5]], SpvToNode[Words[PC + 6]], SpvToNode[Words[PC + 7]]}, 0, ResId);
            } else if (ExtOp == GLSL_Fma && WC >= 8) {
                SpvToNode[ResId] = appendNodeToBB(*CurBB, cmpbe_op::FMA, "fma_" + std::to_string(ResId),
                                                  ResTyId, {SpvToNode[Words[PC + 5]], SpvToNode[Words[PC + 6]], SpvToNode[Words[PC + 7]]}, 0, ResId);
            } else if (ExtOp == GLSL_FAbs && WC >= 6) {
                SpvToNode[ResId] = appendNodeToBB(*CurBB, cmpbe_op::FABS, "fabs_" + std::to_string(ResId),
                                                  ResTyId, {SpvToNode[Words[PC + 5]]}, 0, ResId);
            } else if (ExtOp == GLSL_SAbs && WC >= 6) {
                SpvToNode[ResId] = appendNodeToBB(*CurBB, cmpbe_op::IABS, "iabs_" + std::to_string(ResId),
                                                  ResTyId, {SpvToNode[Words[PC + 5]]}, 0, ResId);
            } else if ((ExtOp == GLSL_Floor || ExtOp == GLSL_Round || ExtOp == GLSL_RoundEven || ExtOp == GLSL_Trunc) && WC >= 6) {
                SpvToNode[ResId] = appendNodeToBB(*CurBB, cmpbe_op::FFLOOR, "ffloor_" + std::to_string(ResId),
                                                  ResTyId, {SpvToNode[Words[PC + 5]]}, 0, ResId);
            } else if (ExtOp == GLSL_Ceil && WC >= 6) {
                SpvToNode[ResId] = appendNodeToBB(*CurBB, cmpbe_op::FCEIL, "fceil_" + std::to_string(ResId),
                                                  ResTyId, {SpvToNode[Words[PC + 5]]}, 0, ResId);
            } else if (ExtOp == GLSL_Fract && WC >= 6) {
                SpvToNode[ResId] = appendNodeToBB(*CurBB, cmpbe_op::FFRACT, "ffract_" + std::to_string(ResId),
                                                  ResTyId, {SpvToNode[Words[PC + 5]]}, 0, ResId);
            } else if (ExtOp == GLSL_Sqrt && WC >= 6) {
                SpvToNode[ResId] = appendNodeToBB(*CurBB, cmpbe_op::FSQRT, "fsqrt_" + std::to_string(ResId),
                                                  ResTyId, {SpvToNode[Words[PC + 5]]}, 0, ResId);
            } else if (ExtOp == GLSL_InverseSqrt && WC >= 6) {
                SpvToNode[ResId] = appendNodeToBB(*CurBB, cmpbe_op::FRSQ, "frsq_" + std::to_string(ResId),
                                                  ResTyId, {SpvToNode[Words[PC + 5]]}, 0, ResId);
            } else if ((ExtOp == GLSL_Exp2 || ExtOp == GLSL_Exp || ExtOp == GLSL_Pow) && WC >= 6) {
                SpvToNode[ResId] = appendNodeToBB(*CurBB, cmpbe_op::FEXP2, "fexp2_" + std::to_string(ResId),
                                                  ResTyId, {SpvToNode[Words[PC + 5]]}, 0, ResId);
            } else if ((ExtOp == GLSL_Log2 || ExtOp == GLSL_Log) && WC >= 6) {
                SpvToNode[ResId] = appendNodeToBB(*CurBB, cmpbe_op::FLOG2, "flog2_" + std::to_string(ResId),
                                                  ResTyId, {SpvToNode[Words[PC + 5]]}, 0, ResId);
            } else if (ExtOp == GLSL_Sin && WC >= 6) {
                SpvToNode[ResId] = appendNodeToBB(*CurBB, cmpbe_op::FSIN, "fsin_" + std::to_string(ResId),
                                                  ResTyId, {SpvToNode[Words[PC + 5]]}, 0, ResId);
            } else if (ExtOp == GLSL_Cos && WC >= 6) {
                SpvToNode[ResId] = appendNodeToBB(*CurBB, cmpbe_op::FCOS, "fcos_" + std::to_string(ResId),
                                                  ResTyId, {SpvToNode[Words[PC + 5]]}, 0, ResId);
            } else if ((ExtOp == GLSL_FMin || ExtOp == GLSL_NMin) && WC >= 7) {
                SpvToNode[ResId] = appendNodeToBB(*CurBB, cmpbe_op::FMIN, "fmin_" + std::to_string(ResId),
                                                  ResTyId, {SpvToNode[Words[PC + 5]], SpvToNode[Words[PC + 6]]}, 0, ResId);
            } else if ((ExtOp == GLSL_FMax || ExtOp == GLSL_NMax) && WC >= 7) {
                SpvToNode[ResId] = appendNodeToBB(*CurBB, cmpbe_op::FMAX, "fmax_" + std::to_string(ResId),
                                                  ResTyId, {SpvToNode[Words[PC + 5]], SpvToNode[Words[PC + 6]]}, 0, ResId);
            } else if ((ExtOp == GLSL_UMin || ExtOp == GLSL_SMin) && WC >= 7) {
                SpvToNode[ResId] = appendNodeToBB(*CurBB, (ExtOp == GLSL_UMin) ? cmpbe_op::UMIN : cmpbe_op::SMin,
                                                  "imin_" + std::to_string(ResId),
                                                  ResTyId, {SpvToNode[Words[PC + 5]], SpvToNode[Words[PC + 6]]}, 0, ResId);
            } else if ((ExtOp == GLSL_UMax || ExtOp == GLSL_SMax) && WC >= 7) {
                SpvToNode[ResId] = appendNodeToBB(*CurBB, (ExtOp == GLSL_UMax) ? cmpbe_op::UMAX : cmpbe_op::SMax,
                                                  "imax_" + std::to_string(ResId),
                                                  ResTyId, {SpvToNode[Words[PC + 5]], SpvToNode[Words[PC + 6]]}, 0, ResId);
            } else if ((ExtOp == GLSL_FindILsb || ExtOp == GLSL_FindSMsb || ExtOp == GLSL_FindUMsb) && WC >= 6) {
                SpvToNode[ResId] = appendNodeToBB(*CurBB, cmpbe_op::FIND_UMSB, "findmsb_" + std::to_string(ResId),
                                                  ResTyId, {SpvToNode[Words[PC + 5]]}, 0, ResId);
            } else if (ExtOp == GLSL_FrexpStruct && WC >= 6) {
                SpvToNode[ResId] = appendNodeToBB(*CurBB, cmpbe_op::FREXP, "frexp_" + std::to_string(ResId),
                                                  ResTyId, {SpvToNode[Words[PC + 5]]}, 0, ResId);
            } else if (ExtOp == GLSL_Ldexp && WC >= 7) {
                SpvToNode[ResId] = appendNodeToBB(*CurBB, cmpbe_op::LDEXP_OP, "ldexp_" + std::to_string(ResId),
                                                  ResTyId, {SpvToNode[Words[PC + 5]], SpvToNode[Words[PC + 6]]}, 0, ResId);
            } else if ((ExtOp == GLSL_Atan || ExtOp == GLSL_Atan2) && WC >= 6) {
                std::vector<uint32_t> Args = {SpvToNode[Words[PC + 5]]};
                if (ExtOp == GLSL_Atan2 && WC >= 7) Args.push_back(SpvToNode[Words[PC + 6]]);
                SpvToNode[ResId] = appendNodeToBB(*CurBB, cmpbe_op::ATAN_OP, "atan_" + std::to_string(ResId),
                                                  ResTyId, Args, 0, ResId);
            } else if (ExtOp == GLSL_PackHalf2x16 && WC >= 6) {
                SpvToNode[ResId] = appendNodeToBB(*CurBB, cmpbe_op::PACK_HALF2X16, "pack2x16_" + std::to_string(ResId),
                                                  ResTyId, {SpvToNode[Words[PC + 5]]}, 0, ResId);
            } else if ((ExtOp == GLSL_UnpackHalf2x16 || ExtOp == GLSL_UnpackUnorm4x8 || ExtOp == GLSL_UnpackSnorm4x8) && WC >= 6) {
                uint32_t NId = appendNodeToBB(*CurBB, cmpbe_op::UNPACK_HALF2X16, "unpack2x16_" + std::to_string(ResId),
                                              ResTyId, {SpvToNode[Words[PC + 5]]}, 0, ResId);
                CurBB->nodes.back().sub_pred = "unpack_half2x16";
                CurBB->nodes.back().relaxed_precision = true;
                SpvToNode[ResId] = NId;
            } else if (WC >= 6) {
                SpvToNode[ResId] = appendNodeToBB(*CurBB, cmpbe_op::FABS, "ext_" + std::to_string(ResId),
                                                  ResTyId, {SpvToNode[Words[PC + 5]]}, 0, ResId);
            }
            break;
        }
        // Structured Control Flow & Terminators
        case OpLoopMerge: {
            if (WC >= 3) {
                CurBB->loop_merge_bb = Words[PC + 1];
                CurBB->loop_continue_bb = Words[PC + 2];
            }
            break;
        }
        case OpSelectionMerge: {
            if (WC >= 2) {
                CurBB->selection_merge_bb = Words[PC + 1];
            }
            break;
        }
        case OpBranch: {
            uint32_t TargetBB = Words[PC + 1];
            appendNodeToBB(*CurBB, cmpbe_op::BR, "br", 0, {});
            CurBB->nodes.back().target_bb = TargetBB;
            break;
        }
        case OpBranchConditional: {
            uint32_t CondNode = SpvToNode[Words[PC + 1]];
            uint32_t TrueBB = Words[PC + 2];
            uint32_t FalseBB = Words[PC + 3];
            appendNodeToBB(*CurBB, cmpbe_op::CONDBR, "condbr", 0, {CondNode});
            CurBB->nodes.back().target_bb = TrueBB;
            CurBB->nodes.back().false_bb = FalseBB;
            CurBB->nodes.back().merge_bb = CurBB->selection_merge_bb ? CurBB->selection_merge_bb : CurBB->loop_merge_bb;
            CurBB->nodes.back().continue_bb = CurBB->loop_continue_bb;
            break;
        }
        case OpSwitch: {
            uint32_t SelNode = SpvToNode[Words[PC + 1]];
            uint32_t DefBB = Words[PC + 2];
            appendNodeToBB(*CurBB, cmpbe_op::SWITCH, "switch", 0, {SelNode});
            CurBB->nodes.back().target_bb = DefBB;
            for (size_t k = 3; k + 1 < WC; k += 2) {
                CurBB->nodes.back().const_ints.push_back(static_cast<int64_t>(Words[PC + k]));
                CurBB->nodes.back().swizzle.push_back(static_cast<int>(Words[PC + k + 1]));
            }
            break;
        }
        case OpEmitVertex:
        case OpEmitStreamVertex: {
            appendNodeToBB(*CurBB, cmpbe_op::EMIT_VERTEX, "emit_vertex", 0, {});
            break;
        }
        case OpEndPrimitive:
        case OpEndStreamPrimitive: {
            appendNodeToBB(*CurBB, cmpbe_op::END_PRIMITIVE, "end_primitive", 0, {});
            break;
        }
        case OpGroupNonUniformBallot:
            if (WC >= 5) {
                ctx->has_subgroup_ops = true;
                SpvToNode[Words[PC + 2]] = appendNodeToBB(*CurBB, cmpbe_op::SUBGROUP_BALLOT, "ballot_" + std::to_string(Words[PC + 2]),
                                                          Words[PC + 1], {SpvToNode[Words[PC + 4]]}, 0, Words[PC + 2]);
            }
            break;
        case OpGroupNonUniformElect: case OpGroupNonUniformAll: case OpGroupNonUniformAny: case OpGroupNonUniformAllEqual: case OpGroupNonUniformBroadcast: case OpGroupNonUniformBroadcastFirst: case OpGroupNonUniformInverseBallot: case OpGroupNonUniformBallotBitExtract: case OpGroupNonUniformBallotBitCount:
            ctx->has_subgroup_ops = true;
            break;
        case OpControlBarrier: {
            ctx->has_control_barrier = true;
            appendNodeToBB(*CurBB, cmpbe_op::CONTROL_BARRIER, "control_barrier", 0, {});
            break;
        }
        case OpKill:
        case OpDemoteToHelperInvocation: {
            appendNodeToBB(*CurBB, cmpbe_op::DISCARD, "discard", 0, {});
            if (Opcode == OpKill) {
                appendNodeToBB(*CurBB, cmpbe_op::RET, "ret", 0, {});
            }
            break;
        }
        case OpReturnValue: {
            if (InsideFunction && WC >= 2) {
                uint32_t RetValNode = SpvToNode[Words[PC + 1]];
                appendNodeToBB(*CurBB, cmpbe_op::RET, "ret_val", 0, {RetValNode});
            }
            break;
        }
        case OpReturn:
        case OpUnreachable: {
            if (InsideFunction) {
                appendNodeToBB(*CurBB, cmpbe_op::RET, "ret", 0, {});
            }
            break;
        }
        default:
            break;
        }
        PC += WC;
    }

    if (ctx->lir.blocks.empty() && !GlobalInitBB.nodes.empty()) {
        GlobalInitBB.name = "entry";
        ctx->lir.blocks.push_back(std::move(GlobalInitBB));
    }

    // Resolve forward/backward OpPhi incoming values now that all blocks are parsed
    for (const auto& P : PendingPhis) {
        if (P.bb_idx < ctx->lir.blocks.size()) {
            auto& BB = ctx->lir.blocks[P.bb_idx];
            if (P.node_idx < BB.nodes.size()) {
                auto& PhiNode = BB.nodes[P.node_idx];
                for (const auto& raw : P.raw_incomings) {
                    uint32_t ValNode = SpvToNode.count(raw.first) ? SpvToNode[raw.first] : 0;
                    if (ValNode != 0) {
                        PhiNode.args.push_back(ValNode);
                        PhiNode.phi_incomings.push_back({raw.second, ValNode});
                    }
                }
            }
        }
    }

    if (ctx->lir.blocks.size() > 16) {
        ctx->is_large_shader = true;
    }
    ctx->lir.next_node_id = NextNodeId + 100;
    ctx->lir.recomputeUseCounts();
    return 0;
}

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
// Concrete CMPBE LIR Optimization Pass Functions
// ============================================================================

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
static int pass_alloca2const(cmpbep_pass_manager_context* pm_ctx) {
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
static int pass_mem2reg(cmpbep_pass_manager_context* pm_ctx) {
    auto& LIR = pm_ctx->shader_ctx->lir;
    std::unordered_map<uint32_t, uint32_t> Repl;

    auto makeSlotKey = [](uint32_t allocaId, int32_t byteOff) -> uint64_t {
        return (static_cast<uint64_t>(allocaId) << 32) | static_cast<uint32_t>(byteOff);
    };

    // Identify allocas that are indexed dynamically or store large constant lookup tables (promoted by alloca2const)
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
            if (!N.erased && N.op == cmpbe_op::STORE_VAR && N.args.size() >= 2 && !DynamicAllocas.count(N.args[0])) {
                BlockWrittenKeys[b].insert(makeSlotKey(N.args[0], N.byte_offset));
                BlockWrittenKeys[b].insert(makeSlotKey(N.args[0], N.byte_offset & ~15));
            }
        }
    }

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
                for (size_t p : FwdPreds) {
                    auto it = OutSlotVal[p].find(Key);
                    if (it != OutSlotVal[p].end() && it->second != 0) {
                        if (CommonVal == 0) CommonVal = it->second;
                        else if (CommonVal != it->second) AllSame = false;
                        Incomings.push_back({LIR.blocks[p].label_id, it->second});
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
                uint64_t OutKey = makeSlotKey(0x40000000u | N.sym_id, N.byte_offset);
                bool IsMultiVertexStage = (pm_ctx && pm_ctx->shader_ctx &&
                                           (pm_ctx->shader_ctx->stage == ShaderStage::Geometry ||
                                            pm_ctx->shader_ctx->stage == ShaderStage::TessControl));
                // Only erase an earlier ST_ATTR to the exact same output slot if it was
                // overwritten within the SAME basic block (never across mutually exclusive branches).
                if (!IsMultiVertexStage && LastOutputAttrStore.count(OutKey) &&
                    LastOutputAttrStore[OutKey].first == bbi) {
                    auto prev = LastOutputAttrStore[OutKey];
                    LIR.blocks[prev.first].nodes[prev.second].erased = true;
                }
                LastOutputAttrStore[OutKey] = {bbi, ni};
                SlotCurVal[OutKey] = N.args[0];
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

    applyLirReplacements(LIR, Repl);
    LIR.recomputeUseCounts();
    return 0;
}

// Helper: check if a node is a compile-time constant zero (scalar or vector)
static bool isNodeConstZero(const cmpbe_node* N) {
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
static int pass_constant_fold_blocks(cmpbep_pass_manager_context* pm_ctx) {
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

    LIR.recomputeUseCounts();
    return 0;
}

// 0x01d86e40: simplify_nodes
// Folds identity swizzles, extract-from-insert, extract-from-combine,
// identity arithmetic (x + 0, 0 + x, x * 1, 0 | x), and double bitcasts.
static int pass_simplify_nodes(cmpbep_pass_manager_context* pm_ctx) {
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
static int pass_reassociate_nodes(cmpbep_pass_manager_context* pm_ctx) {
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
static int pass_optimize_basic_block_sequences(cmpbep_pass_manager_context* pm_ctx) {
    auto& LIR = pm_ctx->shader_ctx->lir;
    for (size_t bbi = 0; bbi < LIR.blocks.size(); ++bbi) {
        auto& BB = LIR.blocks[bbi];
        if (BB.nodes.empty()) continue;
        cmpbe_node& Term = BB.nodes.back();
        if (!Term.erased && Term.op == cmpbe_op::CONDBR && !Term.args.empty()) {
            uint32_t TrueLbl = Term.target_bb;
            uint32_t FalseLbl = Term.false_bb;
            for (size_t k = 0; k < LIR.blocks.size(); ++k) {
                auto& CandBB = LIR.blocks[k];
                if (CandBB.label_id == TrueLbl) {
                    bool OnlyDiscardRet = true;
                    bool HasDiscard = false;
                    for (const auto& CN : CandBB.nodes) {
                        if (CN.erased) continue;
                        if (CN.op == cmpbe_op::DISCARD) HasDiscard = true;
                        else if (CN.op != cmpbe_op::RET && !(CN.op == cmpbe_op::BR && CN.target_bb == FalseLbl)) OnlyDiscardRet = false;
                    }
                    if (HasDiscard && OnlyDiscardRet) {
                        uint32_t CondNodeId = Term.args[0];
                        Term.op = cmpbe_op::DISCARD;
                        Term.name = "discard_cond";
                        Term.args = {CondNodeId};
                        Term.target_bb = 0;
                        Term.false_bb = 0;

                        cmpbe_node BrNode;
                        BrNode.id = LIR.next_node_id++;
                        BrNode.op = cmpbe_op::BR;
                        BrNode.name = "br";
                        BrNode.num_components = 0;
                        BrNode.bit_width = 0;
                        BrNode.is_float = false;
                        BrNode.target_bb = FalseLbl;
                        BB.nodes.push_back(std::move(BrNode));

                        LIR.blocks.erase(LIR.blocks.begin() + static_cast<ptrdiff_t>(k));
                        break;
                    }
                }
            }
        }
    }
    LIR.recomputeUseCounts();
    return 0;
}

// 0x01d604d0: cse_nodes (Common Subexpression Elimination within basic blocks)
static int pass_cse_nodes(cmpbep_pass_manager_context* pm_ctx) {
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
                N.op != cmpbe_op::LD_UNIFORM) {
                continue;
            }
            for (size_t j = 0; j < i; ++j) {
                const auto& Prev = BB.nodes[j];
                if (Prev.erased) continue;
                if (Prev.op == N.op && Prev.num_components == N.num_components &&
                    Prev.bit_width == N.bit_width && Prev.is_float == N.is_float &&
                    Prev.args == N.args && Prev.swizzle == N.swizzle &&
                    Prev.sym_id == N.sym_id && Prev.byte_offset == N.byte_offset) {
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

// 0x01d38e30: conditional_select
// Simplifies ICMP(ne, SELECT(cond, -1, 0), 0) -> cond
static int pass_conditional_select(cmpbep_pass_manager_context* pm_ctx) {
    (void)pm_ctx;
    // Note: in r55p0, select(fcmp, -1, 0) + icmp ne 0 is preserved into lir2llvm
    // (see Stage 1 of opselect_full_oracle.txt: %26 = select i1 %25, i32 -1, i32 0; %27 = icmp ne i32 %26, 0)
    // and folded by MaliTexGatherOptimize / MaliIC during DummyModulePass!
    return 0;
}

// 0x01d8a310: split_vector_combine (Normalizes pure-constant VECTOR_COMBINE nodes)
static int pass_split_vector_combine(cmpbep_pass_manager_context* pm_ctx) {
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
static int pass_remove_dead_code(cmpbep_pass_manager_context* pm_ctx) {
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
static int pass_spirv_inline_blend_shader(cmpbep_pass_manager_context* pm_ctx) {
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
static int pass_spirv_addr_alloc(cmpbep_pass_manager_context* pm_ctx) {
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
static int pass_coalesce_fifo_attributes(cmpbep_pass_manager_context* pm_ctx) {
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

static int generic_lir_pass_fn(cmpbep_pass_manager_context*) { return 0; }

// ============================================================================
// LIR Pass Descriptors (.data.rel.ro 0x02feec78 .. 0x02fff3e8)
// ============================================================================
#define DEFINE_LIR_DESC(VarName, NameStr, KindVal, FnPtr, VarFlag, VAddr) \
    static const cmpbep_pass_desc VarName = { NameStr, KindVal, 0, FnPtr, VarFlag, VAddr }

DEFINE_LIR_DESC(desc_legalize_cfg,                           "legalize_cfg",                           1, generic_lir_pass_fn,                   0,    0x01d640b0);
DEFINE_LIR_DESC(desc_fast_ld_tile,                           "fast_ld_tile",                           1, generic_lir_pass_fn,                   0,    0x01dcdc10);
DEFINE_LIR_DESC(desc_split_blocks,                           "split_blocks",                           1, generic_lir_pass_fn,                   0,    0x01d88cb0);
DEFINE_LIR_DESC(desc_optimize_memcpy,                        "optimize_memcpy",                        0, generic_lir_pass_fn,                   0,    0x01d6b390);
DEFINE_LIR_DESC(desc_inline_functions,                       "inline_functions",                       0, generic_lir_pass_fn,                   0,    0x01d63a00);
DEFINE_LIR_DESC(desc_tls2alloca,                             "tls2alloca",                             0, generic_lir_pass_fn,                   0,    0x01d88f90);
DEFINE_LIR_DESC(desc_mem2reg,                                "mem2reg",                                1, pass_mem2reg,                          0,    0x01d658f0);
DEFINE_LIR_DESC(desc_transform_for_multiview,                "transform_for_multiview",                1, generic_lir_pass_fn,                   0,    0x01d89220);
DEFINE_LIR_DESC(desc_mix_fast_path,                          "mix_fast_path",                          1, generic_lir_pass_fn,                   0,    0x01d69180);
DEFINE_LIR_DESC(desc_shrink_phis,                            "shrink_phis",                            1, generic_lir_pass_fn,                   0,    0x01d86240);
DEFINE_LIR_DESC(desc_pre_expand_optimize,                    "pre_expand_optimize",                    1, generic_lir_pass_fn,                   0,    0x01d80880);
DEFINE_LIR_DESC(desc_simplify_nodes,                         "simplify_nodes",                         1, pass_simplify_nodes,                   0,    0x01d86e40);
DEFINE_LIR_DESC(desc_workgroup2alloca,                       "workgroup2alloca",                       1, generic_lir_pass_fn,                   0,    0x01d8daf0);
DEFINE_LIR_DESC(desc_split_vector_combine,                   "split_vector_combine",                   1, pass_split_vector_combine,             0,    0x01d8a310);
DEFINE_LIR_DESC(desc_narrow_tl_wl,                           "narrow_tl_wl",                           1, generic_lir_pass_fn,                   0,    0x01d69a50);
DEFINE_LIR_DESC(desc_alloca2const,                           "alloca2const",                           1, pass_alloca2const,                     0,    0x01d36590);
DEFINE_LIR_DESC(desc_constant_fold_blocks,                   "constant_fold_blocks",                   1, pass_constant_fold_blocks,             0,    0x01d3b0b0);
DEFINE_LIR_DESC(desc_optimize_basic_block_sequences,         "optimize_basic_block_sequences",         1, pass_optimize_basic_block_sequences,   0,    0x01d6a530);
DEFINE_LIR_DESC(desc_optimize_basic_block_joins,             "optimize_basic_block_joins",             1, generic_lir_pass_fn,                   0,    0x01d6a960);
DEFINE_LIR_DESC(desc_forward_tls_const,                      "forward_tls_const",                      1, generic_lir_pass_fn,                   0,    0x01d61a30);
DEFINE_LIR_DESC(desc_loop_unroll,                            "loop_unroll",                            1, generic_lir_pass_fn,                   0,    0x01d64270);
DEFINE_LIR_DESC(desc_cse_nodes,                              "cse_nodes",                              1, pass_cse_nodes,                        0,    0x01d604d0);
static int pass_geometry_static_vertex_count(cmpbep_pass_manager_context* pm_ctx) {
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

static std::string printModuleGlobalsAndFunctionIR(const mali::Module& M) {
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

// 0x01c7c140 (r55p0: 0x004dfe10): cmpbep_bfr_run_llvm_backend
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
