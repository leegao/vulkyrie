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
    uint32_t ssbo_desc_idx_node = 0;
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

static int parseSpirvWordsIntoModule(cmpbe_shader_context* ctx,
                                     const std::vector<uint32_t>& Words,
                                     uint32_t TargetFuncId) {
    using namespace spv;
    if (!ctx || Words.size() < 5 || Words[0] != MagicNumber) return 2;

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
            TD.is_struct = false;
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
            uint32_t FnId = (WC >= 3) ? Words[PC + 2] : 0;
            InsideFunction = (TargetFuncId == 0 || FnId == TargetFuncId);
            break;
        }
        case OpFunctionEnd: {
            InsideFunction = false;
            break;
        }
        case OpLabel: {
            if (!InsideFunction) break;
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
                        if (k == 4 && SsboArrayVars.count(Info.base_var_id)) {
                            Info.ssbo_desc_idx_node = SpvToNode[IdxSpvId];
                        } else {
                            Info.dyn_index_node = SpvToNode[IdxSpvId];
                            Info.dyn_stride = ElemStride;
                        }
                    }
                    if (CTD.elem_type_id) CurContainerTy = CTD.elem_type_id;
                }
            }
            AccessChains[ResId] = Info;
            if (Info.sc == SC_StorageBuffer || Info.sc == SC_Workgroup ||
                (Info.sc == SC_Uniform && Info.dyn_index_node != 0)) {
                std::vector<uint32_t> Args;
                if (Info.dyn_index_node != 0) Args.push_back(Info.dyn_index_node);
                if (Info.ssbo_desc_idx_node != 0) Args.push_back(Info.ssbo_desc_idx_node);
                uint32_t LeaNode = appendNodeToBB(*CurBB, cmpbe_op::LEA_BUF, "lea_" + std::to_string(ResId),
                                                  ResTyId, Args, Info.base_var_id, ResId);
                CurBB->nodes.back().byte_offset = Info.const_byte_offset;
                if (Info.sc == SC_Workgroup) {
                    CurBB->nodes.back().sub_pred = "workgroup";
                } else if (SsboArrayVars.count(Info.base_var_id)) {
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
                } else if (ctx->stage == ShaderStage::Compute && IdBuiltIns.count(BaseVarId)) {
                    uint32_t BIn = IdBuiltIns[BaseVarId];
                    if (BIn == 28) CurBB->nodes.back().sub_pred = "global_id";
                    else if (BIn == 27) CurBB->nodes.back().sub_pred = "local_id";
                    else if (BIn == 26) CurBB->nodes.back().sub_pred = "workgroup_id";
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
            } else if (SC == SC_StorageBuffer || SC == SC_Workgroup || IdIsSsboVar.count(BaseVarId) > 0) {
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
            uint32_t TexSymId = SampId;
            if (SpvToNode.count(SampId)) {
                if (const cmpbe_node* SN = ctx->lir.findNode(SpvToNode[SampId])) {
                    if (SN->sym_id != 0) TexSymId = SN->sym_id;
                }
            }
            uint32_t TId = appendNodeToBB(*CurBB, cmpbe_op::TEX_2D, "tex2d_" + std::to_string(ResId),
                                          ResTyId, std::move(TexArgs), TexSymId, ResId);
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
        case OpImageQueryLod: {
            uint32_t ResTyId = Words[PC + 1];
            uint32_t ResId = Words[PC + 2];
            uint32_t SampId = Words[PC + 3];
            uint32_t CoordNode = SpvToNode[Words[PC + 4]];
            std::vector<uint32_t> TexArgs = {CoordNode};
            uint32_t SampNode = SampledImageSamplerNode.count(SampId) ? SampledImageSamplerNode[SampId] : 0;
            if (SampNode != 0) TexArgs.push_back(SampNode);
            uint32_t TexSymId = SampId;
            if (SpvToNode.count(SampId)) {
                if (const cmpbe_node* SN = ctx->lir.findNode(SpvToNode[SampId])) {
                    if (SN->sym_id != 0) TexSymId = SN->sym_id;
                }
            }
            uint32_t TId = appendNodeToBB(*CurBB, cmpbe_op::TEX_2D, "texlod_" + std::to_string(ResId),
                                          ResTyId, std::move(TexArgs), TexSymId, ResId);
            CurBB->nodes.back().sampler_node = SampNode;
            CurBB->nodes.back().sub_pred = "tex_query_lod";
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
        case OpAtomicCompareExchange:
            if (WC >= 9) {
                uint32_t NId = appendNodeToBB(*CurBB, cmpbe_op::ATOMIC_RMW, "atomic_" + std::to_string(Words[PC + 2]),
                                              Words[PC + 1],
                                              {SpvToNode[Words[PC + 3]], SpvToNode[Words[PC + 8]], SpvToNode[Words[PC + 7]]},
                                              0, Words[PC + 2]);
                CurBB->nodes.back().sub_pred = "acmpxchg";
                SpvToNode[Words[PC + 2]] = NId;
            }
            break;
        case OpAtomicExchange:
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
            else if (Opcode == OpFOrdNotEqual) Pred = "one";
            else if (Opcode == OpFUnordNotEqual) Pred = "une";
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
                const char* Pfx = (ExtOp == GLSL_Trunc) ? "ftrunc_" : ((ExtOp == GLSL_Floor) ? "ffloor_" : "fround_");
                SpvToNode[ResId] = appendNodeToBB(*CurBB, cmpbe_op::FFLOOR, std::string(Pfx) + std::to_string(ResId),
                                                  ResTyId, {SpvToNode[Words[PC + 5]]}, 0, ResId);
                if (ExtOp == GLSL_Trunc) CurBB->nodes.back().sub_pred = "trunc";
                else if (ExtOp == GLSL_Round || ExtOp == GLSL_RoundEven) CurBB->nodes.back().sub_pred = "round";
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
            } else if (ExtOp == GLSL_Pow && WC >= 7) {
                uint32_t LogN = appendNodeToBB(*CurBB, cmpbe_op::FLOG2, "pow_log2_" + std::to_string(ResId),
                                               ResTyId, {SpvToNode[Words[PC + 5]]}, 0, ResId);
                uint32_t MulN = appendNodeToBB(*CurBB, cmpbe_op::FMUL, "pow_mul_" + std::to_string(ResId),
                                               ResTyId, {LogN, SpvToNode[Words[PC + 6]]}, 0, ResId);
                SpvToNode[ResId] = appendNodeToBB(*CurBB, cmpbe_op::FEXP2, "pow_exp2_" + std::to_string(ResId),
                                                  ResTyId, {MulN}, 0, ResId);
            } else if ((ExtOp == GLSL_Exp2 || ExtOp == GLSL_Exp) && WC >= 6) {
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

    if (ctx->lir.blocks.size() > 256) {
        ctx->is_large_shader = true;
    }
    ctx->lir.next_node_id = NextNodeId + 100;

    // Prune unreferenced SPIR-V constant nodes (e.g., compile-time OpAccessChain
    // indices or unused declarations) so entry does not carry dead CONST_* bloat
    // into legalize_cfg and mem2reg.
    for (int iter = 0; iter < 8; ++iter) {
        ctx->lir.recomputeUseCounts();
        bool removed = false;
        for (auto& BB : ctx->lir.blocks) {
            auto it = std::remove_if(BB.nodes.begin(), BB.nodes.end(),
                                     [](const auto& N) {
                                         return N.use_count == 0 &&
                                                (N.op == cmpbe_op::CONST_INT ||
                                                 N.op == cmpbe_op::CONST_FLOAT ||
                                                 N.op == cmpbe_op::CONST_VEC);
                                     });
            if (it != BB.nodes.end()) {
                BB.nodes.erase(it, BB.nodes.end());
                removed = true;
            }
        }
        if (!removed) break;
    }
    ctx->lir.recomputeUseCounts();
    return 0;
}

int spirv_parse_inlined_into_lir(cmpbe_shader_context* ctx) {
    if (!ctx || ctx->spirv_words.size() < 5) return 2;
    const std::vector<uint32_t> Flattened = flattenAndInlineSpirvModule(ctx->spirv_words);
    return parseSpirvWordsIntoModule(ctx, Flattened, 0);
}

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
    ctx->helper_lir_funcs.clear();
    ctx->has_deferred_inlining = false;

    uint32_t EntryFuncId = 0;
    std::vector<uint32_t> FuncIds;
    bool HasFuncCall = false;
    for (size_t pc = 5; pc < ctx->spirv_words.size();) {
        uint32_t w = ctx->spirv_words[pc];
        uint16_t op = static_cast<uint16_t>(w & 0xFFFFu);
        uint16_t wc = static_cast<uint16_t>(w >> 16);
        if (wc == 0 || pc + wc > ctx->spirv_words.size()) break;
        if (op == OpEntryPoint && wc >= 3 && EntryFuncId == 0) EntryFuncId = ctx->spirv_words[pc + 2];
        else if (op == OpFunction && wc >= 3) FuncIds.push_back(ctx->spirv_words[pc + 2]);
        else if (op == OpFunctionCall) HasFuncCall = true;
        pc += wc;
    }

    if (HasFuncCall && FuncIds.size() >= 2 && EntryFuncId != 0) {
        for (uint32_t fid : FuncIds) {
            if (fid == EntryFuncId) continue;
            if (parseSpirvWordsIntoModule(ctx, ctx->spirv_words, fid) == 0 && !ctx->lir.blocks.empty()) {
                ctx->helper_lir_funcs.push_back(std::move(ctx->lir));
            }
        }
        int rc = parseSpirvWordsIntoModule(ctx, ctx->spirv_words, EntryFuncId);
        if (rc != 0) return rc;
        ctx->has_deferred_inlining = true;
        return 0;
    }

    return spirv_parse_inlined_into_lir(ctx);
}

} // namespace cmpbe
