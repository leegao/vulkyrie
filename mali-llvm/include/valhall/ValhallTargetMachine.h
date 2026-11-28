#pragma once
#include "llvm_compat/LLVMCompat.h"
#include "mali/MaliMetadata.h"
// ----------------------------------------------------------------------------
// FILE: include/valhall/ValhallTargetMachine.h
// ----------------------------------------------------------------------------

namespace llvm {

// Reconstructed from cmpbep_bfr_run_llvm_backend (0x01c7c140) PassConfig enum (1..15)
enum class PassConfig : uint32_t {
    GLSL_Vertex     = 1,  // Pool 0x03146a30 -> col 0
    GLSL_Fragment   = 2,  // Pool 0x03146a60 -> col 1
    GLSL_Compute    = 3,  // Pool 0x03146a90 -> col 2
    GLSL_TessCtrl   = 4,  // Pool 0x03146ac0 -> col 3
    GLSL_Geometry   = 5,  // Pool 0x03146af0 -> col 4
    GLSL_TessEval   = 6,  // Pool 0x03146b20 -> col 5
    GLES1_FastXf    = 7,  // Pool 0x03146b80 -> col 6
    BlendShader     = 8,  // Pool 0x03146b50 -> col 7
    SPIRV_Vertex    = 9,  // Pool 0x03146bb0 -> col 8
    SPIRV_Fragment  = 10, // Pool 0x03146be0 -> col 9
    SPIRV_Compute   = 11, // Pool 0x03146c10 -> col 10
    SPIRV_TessCtrl  = 12, // Pool 0x03146c40 -> col 11
    SPIRV_Geometry  = 13, // Pool 0x03146c70 -> col 12
    SPIRV_TessEval  = 14, // Pool 0x03146ca0 -> col 13
    OpenCL_Kernel   = 15  // ValhallOpenCLPassConfig -> col 14
};

inline const char* getPassConfigName(PassConfig PC) {
    switch (PC) {
        case PassConfig::GLSL_Vertex:    return "GLSL_Vertex (1)";
        case PassConfig::GLSL_Fragment:  return "GLSL_Fragment (2)";
        case PassConfig::GLSL_Compute:   return "GLSL_Compute (3)";
        case PassConfig::GLSL_TessCtrl:  return "GLSL_TessCtrl (4)";
        case PassConfig::GLSL_Geometry:  return "GLSL_Geometry (5)";
        case PassConfig::GLSL_TessEval:  return "GLSL_TessEval (6)";
        case PassConfig::GLES1_FastXf:   return "GLES1_FastXf (7)";
        case PassConfig::BlendShader:    return "BlendShader (8)";
        case PassConfig::SPIRV_Vertex:   return "SPIRV_Vertex (9)";
        case PassConfig::SPIRV_Fragment: return "SPIRV_Fragment (10)";
        case PassConfig::SPIRV_Compute:  return "SPIRV_Compute (11)";
        case PassConfig::SPIRV_TessCtrl: return "SPIRV_TessCtrl (12)";
        case PassConfig::SPIRV_Geometry: return "SPIRV_Geometry (13)";
        case PassConfig::SPIRV_TessEval: return "SPIRV_TessEval (14)";
        case PassConfig::OpenCL_Kernel:  return "OpenCL_Kernel (15)";
    }
    return "Unknown";
}

class ValhallSubtarget : public Mali::MaliSubtarget {
public:
    ValhallSubtarget(StringRef CPU, const Triple& TT)
        : Mali::MaliSubtarget(CPU, TT) {}
};

// Reconstructed from llvm::ValhallTargetMachine (0x01f58eb0 .. 0x01f59500)
class ValhallTargetMachine {
    Triple TargetTriple;
    std::string CPU;
    std::string Features;
    ValhallSubtarget Subtarget;
public:
    ValhallTargetMachine(const Triple& TT, StringRef CpuStr, StringRef FeatStr = "")
        : TargetTriple(TT), CPU(CpuStr.str()), Features(FeatStr.str()), Subtarget(CpuStr, TT) {}

    const Triple& getTargetTriple() const { return TargetTriple; }
    StringRef getTargetCPU() const { return CPU; }
    StringRef getTargetFeatureString() const { return Features; }
    const ValhallSubtarget* getSubtargetImpl() const { return &Subtarget; }
    const Mali::MaliSubtarget* getMaliSubtargetImpl() const { return &Subtarget; } // 0x01f59410
    bool hasTLSAddressHashingSupport() const { return true; } // 0x01f59420
};

// Reconstructed from (anonymous namespace)::ValhallPassConfig (0x01f596d0 .. 0x01f5a9d0)
class ValhallPassConfig {
protected:
    ValhallTargetMachine& TM;
    PassConfig ConfigKind;
public:
    ValhallPassConfig(ValhallTargetMachine& T, PassConfig PC)
        : TM(T), ConfigKind(PC) {}
    virtual ~ValhallPassConfig() = default;

    bool doEarlyCopyPropagation() const { return true; } // 0x01f59700
    virtual bool isBlendConfig() const { return ConfigKind == PassConfig::BlendShader; } // 0x01f5a510
    virtual bool isComputeConfig() const { return ConfigKind == PassConfig::GLSL_Compute || ConfigKind == PassConfig::SPIRV_Compute; } // 0x01f5a530
    virtual bool isFragConfig() const { return ConfigKind == PassConfig::GLSL_Fragment || ConfigKind == PassConfig::SPIRV_Fragment; } // 0x01f5a550
    virtual bool isGles1Config() const { return ConfigKind == PassConfig::GLES1_FastXf; } // 0x01f5a570
    virtual bool isVertConfig() const { return ConfigKind == PassConfig::GLSL_Vertex || ConfigKind == PassConfig::SPIRV_Vertex; } // 0x01f5a590
    virtual bool isTescConfig() const { return ConfigKind == PassConfig::GLSL_TessCtrl || ConfigKind == PassConfig::SPIRV_TessCtrl; } // 0x01f5a5b0
};
} // namespace llvm
