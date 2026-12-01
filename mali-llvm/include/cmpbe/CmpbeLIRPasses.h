#pragma once
#include "mali/MaliIR.h"
#include "mali/StaticPassManager.h"
#include "valhall/ValhallTargetMachine.h"
// ----------------------------------------------------------------------------
// FILE: include/cmpbe/CmpbeLIRPasses.h
// ----------------------------------------------------------------------------

namespace cmpbe {

enum class ShaderLanguage : uint32_t {
    GLES_ESSL = 0, // [ctx + 128] == 0
    SPIRV     = 1, // [ctx + 128] == 1
    OpenCL    = 2
};

enum class ShaderStage : uint32_t {
    Vertex      = 0,
    Fragment    = 1,
    Compute     = 2,
    TessControl = 3,
    TessEval    = 4,
    Geometry    = 5,
    GLES1_Xf    = 6,
    Blend       = 7
};

// ============================================================================
// SPIR-V Constants & Opcodes (Used by SPIR_Parser::parse at 0x01df4d00 / r55p0)
// ============================================================================
namespace spv {
constexpr uint32_t MagicNumber = 0x07230203u;

enum Op : uint16_t {
    OpNop = 0,
    OpUndef = 1,
    OpSourceContinued = 2,
    OpSource = 3,
    OpSourceExtension = 4,
    OpName = 5,
    OpMemberName = 6,
    OpString = 7,
    OpLine = 8,
    OpExtension = 10,
    OpExtInstImport = 11,
    OpExtInst = 12,
    OpMemoryModel = 14,
    OpEntryPoint = 15,
    OpExecutionMode = 16,
    OpCapability = 17,
    OpTypeVoid = 19,
    OpTypeBool = 20,
    OpTypeInt = 21,
    OpTypeFloat = 22,
    OpTypeVector = 23,
    OpTypeMatrix = 24,
    OpTypeImage = 25,
    OpTypeSampler = 26,
    OpTypeSampledImage = 27,
    OpTypeArray = 28,
    OpTypeRuntimeArray = 29,
    OpTypeStruct = 30,
    OpTypePointer = 32,
    OpTypeFunction = 33,
    OpConstantTrue = 41,
    OpConstantFalse = 42,
    OpConstant = 43,
    OpConstantComposite = 44,
    OpConstantNull = 46,
    OpSpecConstantTrue = 48,
    OpSpecConstantFalse = 49,
    OpSpecConstant = 50,
    OpSpecConstantComposite = 51,
    OpFunction = 54,
    OpFunctionParameter = 55,
    OpFunctionEnd = 56,
    OpFunctionCall = 57,
    OpVariable = 59,
    OpImageTexelPointer = 60,
    OpLoad = 61,
    OpStore = 62,
    OpCopyMemory = 63,
    OpAccessChain = 65,
    OpInBoundsAccessChain = 66,
    OpArrayLength = 68,
    OpDecorate = 71,
    OpMemberDecorate = 72,
    OpDecorationGroup = 73,
    OpGroupDecorate = 74,
    OpVectorExtractDynamic = 77,
    OpVectorInsertDynamic = 78,
    OpVectorShuffle = 79,
    OpCompositeConstruct = 80,
    OpCompositeExtract = 81,
    OpCompositeInsert = 82,
    OpCopyObject = 83,
    OpTranspose = 84,
    OpSampledImage = 86,
    OpImageSampleImplicitLod = 87,
    OpImageSampleExplicitLod = 88,
    OpImageSampleDrefImplicitLod = 89,
    OpImageSampleDrefExplicitLod = 90,
    OpImageSampleProjImplicitLod = 91,
    OpImageSampleProjExplicitLod = 92,
    OpImageFetch = 95,
    OpImageGather = 96,
    OpImageDrefGather = 97,
    OpImageRead = 98,
    OpImageWrite = 99,
    OpImage = 100,
    OpImageQuerySizeLod = 103,
    OpImageQuerySize = 104,
    OpImageQueryLod = 105,
    OpImageQueryLevels = 106,
    OpImageQuerySamples = 107,
    OpConvertFToU = 109,
    OpConvertFToS = 110,
    OpConvertSToF = 111,
    OpConvertUToF = 112,
    OpUConvert = 113,
    OpSConvert = 114,
    OpFConvert = 115,
    OpQuantizeToF16 = 116,
    OpBitcast = 124,
    OpSNegate = 126,
    OpFNegate = 127,
    OpIAdd = 128,
    OpFAdd = 129,
    OpISub = 130,
    OpFSub = 131,
    OpIMul = 132,
    OpFMul = 133,
    OpUDiv = 134,
    OpSDiv = 135,
    OpFDiv = 136,
    OpUMod = 137,
    OpSRem = 138,
    OpSMod = 139,
    OpFRem = 140,
    OpFMod = 141,
    OpVectorTimesScalar = 142,
    OpMatrixTimesScalar = 143,
    OpVectorTimesMatrix = 144,
    OpMatrixTimesVector = 145,
    OpMatrixTimesMatrix = 146,
    OpOuterProduct = 147,
    OpDot = 148,
    OpSDot = 4450,
    OpUDot = 4451,
    OpSUDot = 4452,
    OpSDotAccSat = 4453,
    OpUDotAccSat = 4454,
    OpSUDotAccSat = 4455,
    OpIAddCarry = 149,
    OpISubBorrow = 150,
    OpUMulExtended = 151,
    OpSMulExtended = 152,
    OpAny = 154,
    OpAll = 155,
    OpIsNan = 156,
    OpIsInf = 157,
    OpLogicalEqual = 164,
    OpLogicalNotEqual = 165,
    OpLogicalOr = 166,
    OpLogicalAnd = 167,
    OpLogicalNot = 168,
    OpSelect = 169,
    OpIEqual = 170,
    OpINotEqual = 171,
    OpUGreaterThan = 172,
    OpSGreaterThan = 173,
    OpUGreaterThanEqual = 174,
    OpSGreaterThanEqual = 175,
    OpULessThan = 176,
    OpSLessThan = 177,
    OpULessThanEqual = 178,
    OpSLessThanEqual = 179,
    OpFOrdEqual = 180,
    OpFUnordEqual = 181,
    OpFOrdNotEqual = 182,
    OpFUnordNotEqual = 183,
    OpFOrdLessThan = 184,
    OpFUnordLessThan = 185,
    OpFOrdGreaterThan = 186,
    OpFUnordGreaterThan = 187,
    OpFOrdLessThanEqual = 188,
    OpFUnordLessThanEqual = 189,
    OpFOrdGreaterThanEqual = 190,
    OpFUnordGreaterThanEqual = 191,
    OpShiftRightLogical = 194,
    OpShiftRightArithmetic = 195,
    OpShiftLeftLogical = 196,
    OpBitwiseOr = 197,
    OpBitwiseXor = 198,
    OpBitwiseAnd = 199,
    OpNot = 200,
    OpBitFieldInsert = 201,
    OpBitFieldSExtract = 202,
    OpBitFieldUExtract = 203,
    OpBitReverse = 204,
    OpBitCount = 205,
    OpDPdx = 207,
    OpDPdy = 208,
    OpFwidth = 209,
    OpEmitVertex = 218,
    OpEndPrimitive = 219,
    OpEmitStreamVertex = 220,
    OpEndStreamPrimitive = 221,
    OpControlBarrier = 224,
    OpAtomicExchange = 229,
    OpAtomicCompareExchange = 230,
    OpAtomicIIncrement = 232,
    OpAtomicIDecrement = 233,
    OpAtomicIAdd = 234,
    OpAtomicISub = 235,
    OpAtomicSMin = 236,
    OpAtomicUMin = 237,
    OpAtomicSMax = 238,
    OpAtomicUMax = 239,
    OpAtomicAnd = 240,
    OpAtomicOr = 241,
    OpAtomicXor = 242,
    OpMemoryBarrier = 225,
    OpPhi = 245,
    OpLoopMerge = 246,
    OpSelectionMerge = 247,
    OpLabel = 248,
    OpBranch = 249,
    OpBranchConditional = 250,
    OpSwitch = 251,
    OpKill = 252,
    OpReturn = 253,
    OpReturnValue = 254,
    OpUnreachable = 255,
    OpExecutionModeId = 331,
    OpGroupNonUniformElect = 333,
    OpGroupNonUniformAll = 334,
    OpGroupNonUniformAny = 335,
    OpGroupNonUniformAllEqual = 336,
    OpGroupNonUniformBroadcast = 337,
    OpGroupNonUniformBroadcastFirst = 338,
    OpGroupNonUniformBallot = 339,
    OpGroupNonUniformInverseBallot = 340,
    OpGroupNonUniformBallotBitExtract = 341,
    OpGroupNonUniformBallotBitCount = 342,
    OpGroupNonUniformShuffle = 345,
    OpGroupNonUniformShuffleXor = 346,
    OpGroupNonUniformShuffleUp = 347,
    OpGroupNonUniformShuffleDown = 348,
    OpGroupNonUniformIAdd = 349,
    OpGroupNonUniformFAdd = 350,
    OpDemoteToHelperInvocation = 5380
};

enum StorageClass : uint32_t {
    SC_UniformConstant = 0,
    SC_Input = 1,
    SC_Uniform = 2,
    SC_Output = 3,
    SC_Workgroup = 4,
    SC_CrossWorkgroup = 5,
    SC_Private = 6,
    SC_Function = 7,
    SC_Generic = 8,
    SC_PushConstant = 9,
    SC_AtomicCounter = 10,
    SC_Image = 11,
    SC_StorageBuffer = 12,
    SC_PhysicalStorageBuffer = 5349
};

enum Decoration : uint32_t {
    Dec_RelaxedPrecision = 0,
    Dec_NoContraction = 42,
    Dec_SpecId = 1,
    Dec_Block = 2,
    Dec_BufferBlock = 3,
    Dec_RowMajor = 4,
    Dec_ColMajor = 5,
    Dec_ArrayStride = 6,
    Dec_MatrixStride = 7,
    Dec_BuiltIn = 11,
    Dec_NoPerspective = 13,
    Dec_Flat = 14,
    Dec_NonWritable = 24,
    Dec_NonReadable = 25,
    Dec_Location = 30,
    Dec_Component = 31,
    Dec_Index = 32,
    Dec_Binding = 33,
    Dec_DescriptorSet = 34,
    Dec_Offset = 35,
    Dec_Patch = 38
};

enum GLSLStd450 : uint32_t {
    GLSL_Round = 1,
    GLSL_RoundEven = 2,
    GLSL_Trunc = 3,
    GLSL_FAbs = 4,
    GLSL_SAbs = 5,
    GLSL_FSign = 6,
    GLSL_SSign = 7,
    GLSL_Floor = 8,
    GLSL_Ceil = 9,
    GLSL_Fract = 10,
    GLSL_Radians = 11,
    GLSL_Degrees = 12,
    GLSL_Sin = 13,
    GLSL_Cos = 14,
    GLSL_Tan = 15,
    GLSL_Asin = 16,
    GLSL_Acos = 17,
    GLSL_Atan = 18,
    GLSL_Atan2 = 25,
    GLSL_Pow = 26,
    GLSL_Exp = 27,
    GLSL_Log = 28,
    GLSL_Exp2 = 29,
    GLSL_Log2 = 30,
    GLSL_Sqrt = 31,
    GLSL_InverseSqrt = 32,
    GLSL_Determinant = 33,
    GLSL_MatrixInverse = 34,
    GLSL_FMin = 37,
    GLSL_UMin = 38,
    GLSL_SMin = 39,
    GLSL_FMax = 40,
    GLSL_UMax = 41,
    GLSL_SMax = 42,
    GLSL_FClamp = 43,
    GLSL_UClamp = 44,
    GLSL_SClamp = 45,
    GLSL_FMix = 46,
    GLSL_Step = 48,
    GLSL_SmoothStep = 49,
    GLSL_Fma = 50,
    GLSL_FrexpStruct = 52,
    GLSL_Ldexp = 53,
    GLSL_PackHalf2x16 = 58,
    GLSL_UnpackHalf2x16 = 62,
    GLSL_Length = 66,
    GLSL_Distance = 67,
    GLSL_Cross = 68,
    GLSL_Normalize = 69,
    GLSL_FaceForward = 70,
    GLSL_Reflect = 71,
    GLSL_Refract = 72,
    GLSL_PackSnorm4x8 = 54,
    GLSL_PackUnorm4x8 = 55,
    GLSL_PackUnorm2x16 = 56,
    GLSL_PackSnorm2x16 = 57,
    GLSL_UnpackSnorm2x16 = 60,
    GLSL_UnpackUnorm2x16 = 61,
    GLSL_UnpackSnorm4x8 = 63,
    GLSL_UnpackUnorm4x8 = 64,
    GLSL_FindILsb = 73,
    GLSL_FindSMsb = 74,
    GLSL_FindUMsb = 75,
    GLSL_NMin = 79,
    GLSL_NMax = 80,
    GLSL_NClamp = 81
};
} // namespace spv

// ============================================================================
// CMPBE Linear IR (LIR) Data Structures (Reconstructed from 0x01c81a70..0x01e04c60)
// ============================================================================
enum class cmpbe_op : uint32_t {
    NOP = 0,
    CONST_FLOAT,
    CONST_INT,
    CONST_VEC,
    ALLOCA,
    LOAD_VAR,         // Local/TLS load
    STORE_VAR,        // Local/TLS store
    LD_ATTR,          // Vertex input attribute load (@llvm.bifrost.2651 / ld.attr)
    ST_ATTR,          // Vertex output varying/position store (@llvm.bifrost.2807 / st.attr)
    LD_VAR_INTERP,    // Fragment input varying load (@llvm.bifrost.2667 / ld.var)
    LD_UNIFORM,       // Uniform buffer / push constant load (@llvm.bifrost.2665 / ld.uni)
    LEA_BUF,          // Buffer address calculation (@llvm.bifrost.2695 / lea.buf)
    LD_BUFFER,        // Storage/UBO buffer load (@llvm.bifrost.2664 / ld.buf)
    ST_BUFFER,        // Storage buffer / image store (@llvm.bifrost.2767 / st.buf)
    RODATA_LOAD,      // Promoted constant lookup table load (@cnst_alloca_* in addrspace(2))
    TEX_2D,           // 2D texture sample
    TEX_FETCH,        // 2D texel fetch (OpImageFetch / OpImageRead)
    TEX_GATHER,       // 2D texture gather
    IMAGE_WRITE,      // OpImageWrite -> ST_CVT
    IMAGE_QUERY_SIZE, // OpImageQuerySizeLod / OpImageQuerySize
    FADD,
    FSUB,
    FMUL,
    FDIV,
    FMA,
    FNEG,
    FABS,
    FFLOOR,
    FCEIL,
    FFRACT,
    FSQRT,
    FRSQ,
    FEXP2,
    FLOG2,
    FSIN,
    FCOS,
    FMIN,
    FMAX,
    FCLAMP,
    FMIX,
    DOT,
    IADD,
    ISUB,
    IMUL,
    UDIV,
    SDIV,
    UMOD,
    SREM,
    INEG,
    NOT,
    AND,
    OR,
    XOR,
    SHL,
    LSHR,
    ASHR,
    BFINS,            // OpBitFieldInsert
    UBFE,             // OpBitFieldUExtract
    SBFE,             // OpBitFieldSExtract
    BITREV,           // OpBitReverse
    BITCOUNT,         // OpBitCount
    UMIN,
    SMin,
    UMAX,
    SMax,
    UCLAMP,
    SCLAMP,
    CAST_F2S,
    CAST_F2U,
    CAST_S2F,
    CAST_U2F,
    CAST_F2F,
    CAST_I2I,
    BITCAST,
    FCMP,             // Ordered/Unordered FP compare
    ICMP,             // Signed/Unsigned/Equality Integer compare
    LOGICAL_OP,       // OpLogicalAnd / OpLogicalOr / OpLogicalNot / OpAny / OpAll
    SELECT,
    PHI,
    VECTOR_COMBINE,   // CompositeConstruct
    SWIZZLE,          // VectorShuffle / CompositeExtract
    INSERT_ELEMENT,
    EMIT_VERTEX,      // OpEmitVertex (Geometry shader vertex emission)
    END_PRIMITIVE,    // OpEndPrimitive (Geometry shader strip restart)
    CONTROL_BARRIER,
    DPDX,
    DPDY,
    FIND_UMSB,
    SUBGROUP_ADD,
    IABS,
    FREXP,
    LDEXP_OP,
    ATAN_OP,
    PACK_HALF2X16,
    UNPACK_HALF2X16,
    SUBGROUP_BALLOT,
    SUBGROUP_SHUFFLE,
    IDPADD,
    MKVEC,
    FWIDTH,
    ATOMIC_RMW,
    SUBGROUP_OP,
    ZS_EMIT,  // OpControlBarrier (TessControl / Compute barrier)
    DISCARD,          // OpKill / OpDemoteToHelperInvocation (@llvm.bifrost.2508)
    ST_TILE,          // Fragment output tile store / blend (@llvm.bifrost.2479)
    BR,               // Unconditional branch
    CONDBR,           // Conditional branch (with optional merge/continue targets)
    SWITCH,           // Multi-way switch branch
    RET
};

struct cmpbe_symbol {
    uint32_t spirv_id = 0;
    std::string name;
    spv::StorageClass storage_class = spv::SC_Function;
    uint32_t location = 0;
    uint32_t binding = 0;
    uint32_t descriptor_set = 0;
    uint32_t builtin = 0xffffffffu;
    uint32_t num_components = 4;
    uint32_t bit_width = 32;
    uint32_t hw_offset = 0;
    uint32_t array_length = 0;
    bool is_integer = false;
    bool is_signed = true;
    bool is_buffer_block = false;
    bool relaxed_precision = false;
    bool no_perspective = false;
    bool flat = false;
    bool used_in_tex_lookup = false;
    bool promoted_to_rodata = false;
    bool is_dead = false;
};

struct cmpbe_rodata_table {
    uint32_t sym_id = 0;
    std::string name;
    uint32_t elem_bit_width = 32;
    std::vector<int64_t> init_values;
};

struct cmpbe_node {
    uint32_t id = 0;
    uint32_t spirv_id = 0;
    cmpbe_op op = cmpbe_op::NOP;
    std::string name;
    std::string sub_pred; // e.g., "olt", "ogt", "oeq", "ult", "slt", "eq", "ne"
    uint32_t num_components = 4;
    uint32_t bit_width = 32; // 1, 8, 16, 32, or 64
    bool is_float = true;
    bool is_signed = true;
    bool relaxed_precision = false;
    bool no_contraction = false;
    bool is_if_convert_select = false;
    std::vector<uint32_t> args; // IDs of operand cmpbe_nodes
    std::vector<std::pair<uint32_t, uint32_t>> phi_incomings; // (pred_label_id, val_node_id)
    std::vector<double> const_floats;
    std::vector<int64_t> const_ints;
    std::vector<int> swizzle;
    uint32_t sym_id = 0;
    int32_t byte_offset = 0;
    int32_t tex_offset_s = 0;
    int32_t tex_offset_t = 0;
    uint32_t sampler_node = 0;
    uint32_t bias_node = 0;
    uint32_t lod_node = 0;
    bool is_explicit_lod = false;
    uint32_t target_bb = 0;
    uint32_t false_bb = 0;
    uint32_t merge_bb = 0;
    uint32_t continue_bb = 0;
    uint32_t use_count = 0;
    bool erased = false;
    mali::PassAttribution attr;
};

struct cmpbe_lir_bb {
    uint32_t label_id = 0;
    std::string name = "entry";
    uint32_t loop_merge_bb = 0;
    uint32_t loop_continue_bb = 0;
    uint32_t selection_merge_bb = 0;
    std::vector<cmpbe_node> nodes;
};

struct cmpbe_lir_module {
    std::string entry_name = "main";
    uint32_t workgroup_size[3] = {1, 1, 1};
    std::vector<cmpbe_symbol> symbols;
    std::vector<cmpbe_rodata_table> rodata_tables;
    std::vector<cmpbe_lir_bb> blocks;
    uint32_t next_node_id = 1000;

    cmpbe_symbol* findSymbol(uint32_t spirv_id) {
        for (auto& s : symbols) {
            if (s.spirv_id == spirv_id) return &s;
        }
        return nullptr;
    }

    const cmpbe_symbol* findSymbol(uint32_t spirv_id) const {
        for (const auto& s : symbols) {
            if (s.spirv_id == spirv_id) return &s;
        }
        return nullptr;
    }

    cmpbe_symbol* findSymbolByLocation(spv::StorageClass sc, uint32_t loc) {
        for (auto& s : symbols) {
            if (!s.is_dead && s.storage_class == sc && s.location == loc && s.builtin == 0xffffffffu)
                return &s;
        }
        return nullptr;
    }

    cmpbe_node* findNode(uint32_t id) {
        for (auto& bb : blocks) {
            for (auto& n : bb.nodes) {
                if (!n.erased && n.id == id) return &n;
            }
        }
        return nullptr;
    }

    const cmpbe_node* findNode(uint32_t id) const {
        for (const auto& bb : blocks) {
            for (const auto& n : bb.nodes) {
                if (!n.erased && n.id == id) return &n;
            }
        }
        return nullptr;
    }

    void recomputeUseCounts() {
        for (auto& bb : blocks) {
            for (auto& n : bb.nodes) n.use_count = 0;
        }
        for (auto& bb : blocks) {
            for (auto& n : bb.nodes) {
                if (n.erased) continue;
                for (uint32_t arg_id : n.args) {
                    if (auto* def = findNode(arg_id)) def->use_count++;
                }
                for (const auto& inc : n.phi_incomings) {
                    if (auto* def = findNode(inc.second)) def->use_count++;
                }
            }
        }
    }
};

struct cmpbep_pass_manager_context;

// Reconstructed from 32-byte cmpbep_pass_desc in .data.rel.ro (0x02ffdbb0 .. 0x02fff3e8)
struct cmpbep_pass_desc {
    const char* name;                                      // +0x00
    uint32_t kind;                                         // +0x08 (0 = module/context pass, 1 = per-variant function pass)
    uint32_t pad;                                          // +0x0c
    int (*fn)(cmpbep_pass_manager_context*);               // +0x10
    uint32_t variant_flag;                                 // +0x18 (0, 64, 1024, 8192)
    uint64_t binary_vaddr;                                 // Original vaddr in libGLES_mali.so
};

// Reconstructed from 24-byte cmpbep_pass_table_entry (0x02fee6d8, 0x02ffe030, 0x02feea68, 0x02ffe3c0)
struct cmpbep_pass_table_entry {
    const cmpbep_pass_desc* desc;                          // +0x00
    bool (*pred)(const cmpbep_pass_manager_context*);      // +0x08 (NULL = always run)
    uint32_t min_opt_level;                                // +0x10 (0, 1, or 2)
};

struct cmpbe_shader_context {
    std::string shader_name = "main";
    ShaderLanguage language = ShaderLanguage::SPIRV;       // [ctx + 128]
    ShaderStage stage = ShaderStage::Fragment;             // [ctx + 132]
    std::string cpu_name = "tTUx.r0p0";                    // Valhall subtarget CPU
    uint32_t opt_level = 2;
    bool suppress_inf_and_nan = false;
    bool is_multiview = false;
    bool has_yuv_samplers = false;
    bool has_subsampled_images = false;
    bool has_ray_query = false;
    bool has_ray_tracing = false;
    bool has_structured_buffers = false;
    bool is_large_shader = false;
    bool is_offline_compiler = false;
    bool sample_mask_written = false;
    bool has_control_barrier = false;
    bool sso_enabled = false;
    bool per_stage_cache_hit = false;
    bool reference_r55p0 = true;
    bool emit_bisect = false;
    mali::PassDebugOptions debug_opts;
    bool denorm_ftz_32 = false;
    uint32_t spirv_version = 0x00010500u;
    uint32_t output_vertices = 0;
    uint32_t input_prim_mode = 0;
    uint32_t static_vertex_count = 0;
    bool has_static_vertex_count = false;
    bool has_derivatives = false;
    bool has_noperspective = false;
    bool has_sample_mask_out = false;
    bool has_frag_depth_out = false;
    bool has_shared_mem = false;
    bool has_subgroup_ops = false;
    uint32_t mrt_count = 1;

    // Input SPIR-V binary word stream
    std::vector<uint32_t> spirv_words;

    // Parsed & optimized CMPBE LIR module
    cmpbe_lir_module lir;
    std::vector<cmpbe_lir_module> helper_lir_funcs;
    bool has_deferred_inlining = false;

    // Generated & optimized LLVM IR Module + snapshots
    std::unique_ptr<mali::LLVMContext> llvm_ctx;
    std::unique_ptr<mali::Module> llvm_module;
    std::string ir_after_lir2llvm;
    std::string ir_after_mali_scalarizer;
    std::string ir_after_newpm;

    // Execution logs
    std::vector<std::string> executed_lir_passes;
    std::vector<std::string> executed_lto_passes;
    std::vector<std::string> executed_newpm_passes;
    std::vector<std::string> executed_backend_passes;
    std::string selected_gen_pipeline;
};

struct cmpbep_pass_manager_context {
    cmpbe_shader_context* shader_ctx = nullptr;
    uint32_t opt_level = 2;
    uint32_t compile_stage = 1; // 1 = single-stage early, 2 = multi-stage early, 3 = late middle-end + backend
};

struct cmpbe_lto_context {
    void* arena = nullptr;                                 // [sp + 8]
    cmpbe_shader_context* vert = nullptr;                  // [sp + 16]
    cmpbe_shader_context* tesc = nullptr;                  // [sp + 24]
    cmpbe_shader_context* tese = nullptr;                  // [sp + 32]
    cmpbe_shader_context* geom = nullptr;                  // [sp + 40]
    cmpbe_shader_context* frag = nullptr;                  // [sp + 48]
    uint8_t flags = 0;                                     // [sp + 56]
};

// Embedded sample SPIR-V 1.5 binaries (Vertex + Fragment) & Disassembler
std::vector<uint32_t> buildSampleVertexSpirvBinary();
std::vector<uint32_t> buildSampleFragmentSpirvBinary();
std::string disassembleSpirvWords(const std::vector<uint32_t>& words);

// SPIR-V Frontend Parser (Reconstructed from spirv_compile_shader 0x01df2310 & SPIR_Parser::parse 0x01df4d00)
int spirv_compile_shader(cmpbe_shader_context* ctx);

// Core CMPBE driver functions reconstructed from libGLES_mali.so & libMali-Gxx_r55p0-00rel0.so
int cmpbep_run_pass(cmpbep_pass_manager_context* pm_ctx, const cmpbep_pass_desc* desc); // 0x01d805d0
int cmpbep_run_pass_sequence(cmpbep_pass_manager_context* pm_ctx, const cmpbep_pass_table_entry* table, size_t count); // 0x01d807b0
int lir2llvm(cmpbep_pass_manager_context* pm_ctx);                                       // 0x01c84280 (r55p0: 0x001939f0)
int cmpbep_bfr_run_llvm_backend(cmpbe_shader_context* ctx);                              // 0x01c7c140 (r55p0: 0x004dfe10)
int cmpbe_compile_gles_shader(cmpbe_shader_context* ctx, uint32_t stage);                // 0x01c80130
int cmpbep_lto_vertex_fragment_pair(cmpbe_shader_context* vert, cmpbe_shader_context* frag, uint8_t flags); // 0x01d8e230
int cmpbep_lto_full_pipeline(cmpbe_shader_context* vert, cmpbe_shader_context* tesc,
                             cmpbe_shader_context* tese, cmpbe_shader_context* geom,
                             cmpbe_shader_context* frag, uint8_t flags);                 // 0x01d8f3a0
int do_single_part2_compilation(cmpbe_shader_context* ctx);                              // 0x01ca1630

// Top-level entry point requested: 0x01c9ecb0 (r55p0: 0x001c8400)
int cmpbe_v2_compile_multiple_shaders(std::vector<cmpbe_shader_context*>& shaders, uint8_t lto_flags = 0);

} // namespace cmpbe
