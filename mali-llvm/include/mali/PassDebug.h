#pragma once

// PassDebug.h — Per-pass IR inspection, early-stop filtering, and debug-mode
// instruction provenance attribution shared across LIR, LLVM-IR, and Valhall MIR.

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace mali {

/// Debug-mode provenance record attached to an IR node or machine instruction.
/// Populated only when PassDebugOptions::DebugAttribution is enabled.
struct PassAttribution {
    uint64_t Id = 0;
    char LayerPrefix = 'I'; // 'L' = LIR, 'I' = LLVM-IR, 'M' = Valhall MIR
    std::string CreatedBy;
    std::vector<std::string> TouchedBy;
    std::string Origin; // Optional upstream lineage tag (e.g. "I14(MaliScalarizer)")

    void recordCreation(uint64_t NewId, char Prefix, const std::string& PassName) {
        if (Id == 0) {
            Id = NewId;
            LayerPrefix = Prefix;
        }
        if (CreatedBy.empty()) {
            CreatedBy = PassName;
        }
    }

    void recordTouch(const std::string& PassName) {
        if (PassName.empty()) return;
        if (TouchedBy.empty() || TouchedBy.back() != PassName) {
            TouchedBy.push_back(PassName);
        }
    }

    std::string formatComment() const {
        if (Id == 0 && CreatedBy.empty() && TouchedBy.empty() && Origin.empty()) {
            return "";
        }
        std::ostringstream oss;
        oss << " ; @attr id=" << LayerPrefix << Id;
        if (!CreatedBy.empty()) {
            oss << " created=" << CreatedBy;
        }
        if (!TouchedBy.empty()) {
            oss << " touched=[";
            for (size_t i = 0; i < TouchedBy.size(); ++i) {
                if (i) oss << ",";
                oss << TouchedBy[i];
            }
            oss << "]";
        }
        if (!Origin.empty()) {
            oss << " origin=" << Origin;
        }
        return oss.str();
    }
};

/// Normalizes a pass name for case/punctuation-insensitive matching across
/// mali-llvm and panthor_r54p3_oracle naming conventions.
inline std::string normalizePassKey(const std::string& Name) {
    std::string Out;
    Out.reserve(Name.size());
    for (unsigned char C : Name) {
        if (C == '-' || C == '_' || C == ' ' || C == ':') continue;
        Out.push_back(static_cast<char>(std::tolower(C)));
    }
    return Out;
}

/// Maps known mali-llvm pass names to their canonical panthor_r54p3_oracle
/// equivalents so --pass and --stop-at accept either spelling.
inline std::string canonicalizeOraclePassName(const std::string& Name) {
    std::string K = normalizePassKey(Name);
    static const std::unordered_map<std::string, std::string> Aliases = {
        {"isel", "ValhallDAGToDAGISel"},
        {"valhalldagtodagisel", "ValhallDAGToDAGISel"},
        {"valhallglobaloutputmodifiers", "ValhallPropagateOutputModifiers"},
        {"valhallpropagateoutputmodifiers", "ValhallPropagateOutputModifiers"},
        {"valhallglobalinputmodifiers", "ValhallPropagateInputModifiers"},
        {"valhallpropagateinputmodifiers", "ValhallPropagateInputModifiers"},
        {"valhallscp", "ValhallSmallConstantPropagation"},
        {"valhallsmallconstantpropagation", "ValhallSmallConstantPropagation"},
        {"valhallgcp", "ValhallGlobalConstProp"},
        {"valhallglobalconstprop", "ValhallGlobalConstProp"},
        {"valhallinstrpatcher", "ValhallInstructionPatcher"},
        {"valhallinstructionpatcher", "ValhallInstructionPatcher"},
        {"maliidvsvariantpass", "MaliIDVSVariants"},
        {"maliidvsvariants", "MaliIDVSVariants"},
        {"malisinkeosintrinsics", "mali-sink-eos-intrinsics"},
        {"maliexpandlibcalls", "mali-expand-lib-calls"},
        {"simplifycfgpass", "mali-simplifycfg"},
        {"malisimplifycfg", "mali-simplifycfg"},
        {"malilatesimplifycfg", "mali-latesimplifycfg"},
        {"maliloopschedule", "mali-loop-schedule"},
        {"dummymodulepass", "DummyModulePass"},
        {"dummymodulepassexit", "DummyModulePassExit"},
        {"lir2llvm", "lir2llvm"},
    };
    auto It = Aliases.find(K);
    return It != Aliases.end() ? It->second : Name;
}

/// Configuration controlling intermediate IR emission, pass filtering, early
/// stop, and debug-mode instruction attribution across all compiler layers.
struct PassDebugOptions {
    std::string EmitMode; // "", "isa", "lir", "llvm-ir", "isa-ir", "bisect", "all"
    std::set<std::string> PassFilters; // Canonicalized normalized keys; empty = all
    std::string StopAtPass;            // Canonicalized normalized key; empty = run full pipeline
    bool DebugAttribution = false;
    bool Stopped = false;
    uint64_t NextLirAttrId = 1;
    uint64_t NextIrAttrId = 1;
    uint64_t NextMirAttrId = 1;
    uint32_t NewPMStepCounter = 0;
    uint32_t MirStepCounter = 0;

    void addPassFilter(const std::string& PassName) {
        if (PassName.empty()) return;
        PassFilters.insert(normalizePassKey(canonicalizeOraclePassName(PassName)));
        PassFilters.insert(normalizePassKey(PassName));
    }

    void setStopAt(const std::string& PassName) {
        if (PassName.empty()) {
            StopAtPass.clear();
            return;
        }
        StopAtPass = normalizePassKey(canonicalizeOraclePassName(PassName));
    }

    bool matchesPass(const std::string& PassName, const std::string& QueryKey) const {
        if (QueryKey.empty()) return false;
        std::string K1 = normalizePassKey(PassName);
        std::string K2 = normalizePassKey(canonicalizeOraclePassName(PassName));
        return K1 == QueryKey || K2 == QueryKey;
    }

    bool shouldEmitLayer(const std::string& Layer) const {
        if (EmitMode == "all") return true;
        return EmitMode == Layer;
    }

    bool shouldEmitPass(const std::string& Layer, const std::string& PassName) const {
        if (!StopAtPass.empty() && matchesPass(PassName, StopAtPass)) {
            return true;
        }
        if (!shouldEmitLayer(Layer)) return false;
        if (PassFilters.empty()) return true;
        std::string K1 = normalizePassKey(PassName);
        std::string K2 = normalizePassKey(canonicalizeOraclePassName(PassName));
        return PassFilters.count(K1) > 0 || PassFilters.count(K2) > 0;
    }

    bool shouldStopAfter(const std::string& PassName) const {
        return !StopAtPass.empty() && matchesPass(PassName, StopAtPass);
    }
};

} // namespace mali
