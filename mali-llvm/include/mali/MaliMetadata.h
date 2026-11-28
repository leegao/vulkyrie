#pragma once
#include "llvm_compat/LLVMCompat.h"
// ----------------------------------------------------------------------------
// FILE: include/mali/MaliMetadata.h
// ----------------------------------------------------------------------------

namespace llvm {
namespace Mali {

enum class SubgroupSize : uint32_t {
    SG_8  = 8,
    SG_16 = 16
};

inline uint32_t convSGSizeToInt(SubgroupSize S) {
    return static_cast<uint32_t>(S);
}

// Reconstructed from llvm::Mali::MaliSubtarget (r54p3: 0x02426e10 / r55p0: 0x00807410)
// Supports both r54p3 (8 Valhall archs) and r55p0 (14 unified archs including tTIx, tKRx, tDRx)
class MaliSubtarget {
    std::string CPUString;
    Triple TargetTriple;
public:
    MaliSubtarget(StringRef CPU, const Triple& TT)
        : CPUString(CPU.str()), TargetTriple(TT) {}
    virtual ~MaliSubtarget() = default;

    StringRef getCPU() const { return CPUString; }
    const Triple& getTargetTriple() const { return TargetTriple; }

    // Maps any CPU string or product name to one of the 11 Valhall row indices (0..10)
    // in the expanded DispatchTable (0..7 = r54p3 archs, 8 = tTIx, 9 = tKRx, 10 = tDRx)
    static uint32_t getSubtargetIndex(StringRef CPU, const Triple& TT) {
        auto [Prefix, Suffix] = CPU.split('.');
        (void)Suffix;
        if (TT.getArch() == Triple::bifrost) {
            static constexpr const char* BifrostArchs[6] = {
                "tDVx", "tGOx", "tHEx", "tMIx", "tNOx", "tSIx"
            };
            for (uint32_t i = 0; i < 6; ++i) {
                if (Prefix == BifrostArchs[i]) return i;
            }
            return 0;
        }
        // Check r55p0 new Valhall/5th-Gen architectures and product name aliases
        if (Prefix == "tTIx" || Prefix == "Mali-G615" || Prefix == "Immortalis-G715") return 8;
        if (Prefix == "tKRx" || Prefix == "Mali-G720" || Prefix == "Mali-G620" || Prefix == "Immortalis-G720") return 9;
        if (Prefix == "tDRx" || Prefix == "Immortalis-G925" || Prefix == "Mali-G725" || Prefix == "Mali-G625") return 10;
        if (Prefix == "Mali-G715") return 6; // tTUx
        if (Prefix == "Mali-G710" || Prefix == "Mali-G510" || Prefix == "Mali-G310") return 7; // tVAx
        if (Prefix == "Mali-G78AE") return 0; // tBAx
        if (Prefix == "Mali-G68") return 2;   // tGRx
        if (Prefix == "Mali-G57") return 3;   // tNAx
        if (Prefix == "Mali-G78") return 4;   // tODx
        if (Prefix == "Mali-G77") return 5;   // tTRx

        static constexpr const char* ValhallArchs[8] = {
            "tBAx", // 0: Borr (Mali-G78AE) -> Row 0 (gen0..gen5)
            "tBEx", // 1: Valhall Gen2     -> Row 1 (gen0..gen5)
            "tGRx", // 2: Grim (Mali-G68)  -> Row 2 (gen0..gen5)
            "tNAx", // 3: Natt (Mali-G57)  -> Row 3 (gen6..gen11)
            "tODx", // 4: Odin (Mali-G78)  -> Row 4 (gen0..gen5)
            "tTRx", // 5: Trondheim (G77)  -> Row 5 (gen6..gen11)
            "tTUx", // 6: Turse (G715)     -> Row 6 (gen12..gen17)
            "tVAx"  // 7: Valhall (G710)   -> Row 7 (gen0..gen5)
        };
        for (uint32_t i = 0; i < 8; ++i) {
            if (Prefix == ValhallArchs[i]) return i;
        }
        return 7; // Default to tVAx
    }

    // Returns the exact r55p0 14-row subtarget index (0..13) from 0x00807410
    static uint32_t getR55P0SubtargetIndex(StringRef CPU) {
        auto [Prefix, Suffix] = CPU.split('.');
        (void)Suffix;
        static constexpr const char* R55Archs[14] = {
            "tMIx", "tHEx", "tSIx", "tNOx", "tGOx", "tDVx",
            "tTRx", "tNAx", "tBEx", "tODx", "tVAx", "tTIx", "tKRx", "tDRx"
        };
        for (uint32_t i = 0; i < 14; ++i) {
            if (Prefix == R55Archs[i]) return i;
        }
        if (Prefix == "tTUx" || Prefix == "Mali-G615" || Prefix == "Mali-G715") return 11; // tTIx
        if (Prefix == "Mali-G720") return 12; // tKRx
        if (Prefix == "Immortalis-G925") return 13; // tDRx
        return 10; // tVAx
    }

    bool isTuArch() const {
        uint32_t idx = getSubtargetIndex(CPUString, TargetTriple);
        return idx == 6 || idx >= 8; // tTUx, tTIx, tKRx, tDRx (Warp16 Valhall Gen4 / 5th Gen)
    }
    bool isGen5Arch() const {
        uint32_t idx = getSubtargetIndex(CPUString, TargetTriple);
        return idx == 9 || idx == 10; // tKRx (G720) or tDRx (G925)
    }
    bool isFirstGenValhall() const {
        uint32_t idx = getSubtargetIndex(CPUString, TargetTriple);
        return idx == 3 || idx == 5; // tNAx or tTRx
    }
    uint32_t getNumThreadsPerWarp() const {
        return isTuArch() ? 16 : 8; // 0x02413ba0
    }
};

// Reconstructed from llvm::Mali::MaliModuleMD (0x00ab8930)
class MaliModuleMD {
    const Module* Mod = nullptr;
public:
    bool HasBarriers = false;
    bool HasBarrierTex = false;
    bool HasSideEffects = false;
    bool HasRayTracing = false;
    bool HasRayQuery = false;
    uint32_t MaxCoreID = 16;
    uint32_t WLSAllocatedBytes = 0;

    explicit MaliModuleMD(const Module* M) : Mod(M) {
        if (Mod) {
            if (Mod->getNamedMetadata("module_metadata")) {
                // Parsed from NamedMDNode("module_metadata")
            }
        }
    }
    const Module* getModule() const { return Mod; }
};

// Reconstructed from llvm::Mali::MaliFunctionMD (0x01e4faf0)
class MaliFunctionMD {
public:
    enum class ShaderClass { Entry, AuxPilot, PositionShader, AttributeShader, Helper };
    ShaderClass Kind = ShaderClass::Entry;
    uint32_t SIMDMaxStack = 4;

    static ShaderClass classify(const Function& F) {
        StringRef N = F.getName();
        if (N == "__aux_pilot__") return ShaderClass::AuxPilot;
        if (N == "__position_shader") return ShaderClass::PositionShader;
        if (N == "__attribute_shader") return ShaderClass::AttributeShader;
        if (F.getMetadata("function_metadata")) return ShaderClass::Entry;
        return ShaderClass::Helper;
    }
};

} // namespace Mali
} // namespace llvm
