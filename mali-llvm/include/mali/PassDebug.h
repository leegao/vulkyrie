#pragma once

// PassDebug.h — Per-pass IR inspection, DDK equivalence tags, execution trace
// emission (--traces), early-stop filtering, and debug-mode instruction
// provenance attribution shared across LIR, LLVM-IR, and Valhall MIR.

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <iomanip>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace mali {

/// Metadata linking a mali-llvm pass or analysis to its equivalent DDK r54p3 pass.
struct DdkPassTag {
    const char* DdkName = "";
    const char* Layer = "";
    const char* Kind = "transform"; // "transform" or "analysis"
    uint64_t SlotRva = 0;           // r54p3 slot_rva from ddk_google_r54p3_compiler --list-passes
};

/// Debug-mode provenance record attached to an IR node or machine instruction.
/// Populated only when PassDebugOptions::DebugAttribution is enabled.
struct PassAttribution {
    uint64_t Id = 0;
    char LayerPrefix = 'I'; // 'L' = LIR, 'I' = LLVM-IR, 'M' = Valhall MIR
    std::string CreatedBy;
    std::vector<std::string> TouchedBy;
    std::string Origin;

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
/// mali-llvm and ddk_google_r54p3_compiler naming conventions.
inline std::string normalizePassKey(const std::string& Name) {
    std::string Out;
    Out.reserve(Name.size());
    for (unsigned char C : Name) {
        if (C == '-' || C == '_' || C == ' ' || C == ':') continue;
        Out.push_back(static_cast<char>(std::tolower(C)));
    }
    return Out;
}

/// Maps known mali-llvm pass names to their canonical ddk_google_r54p3_compiler
/// equivalents so --pass, --stop-at, and --traces accept either spelling.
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

/// Returns DDK r54p3 pass equivalence tag (ddk_name, layer, kind, slot_rva).
inline DdkPassTag lookupDdkPassTag(const std::string& PassName, const char* DefaultLayer = "MIR") {
    std::string Canon = canonicalizeOraclePassName(PassName);
    std::string K = normalizePassKey(Canon);
    static const std::unordered_map<std::string, DdkPassTag> Table = {
        // LIR
        {"alloca2const", {"alloca2const", "LIR", "transform", 0x02ffdbc0}},
        {"conditionalselect", {"conditional_select", "LIR", "transform", 0x02ffdbe0}},
        {"constantfoldblocks", {"constant_fold_blocks", "LIR", "transform", 0x02ffdc00}},
        {"csenodes", {"cse_nodes", "LIR", "transform", 0x02ffdc20}},
        {"forwardtlsconst", {"forward_tls_const", "LIR", "transform", 0x02ffdc40}},
        {"inlinefunctions", {"inline_functions", "LIR", "transform", 0x02ffdc80}},
        {"legalizecfg", {"legalize_cfg", "LIR", "transform", 0x02ffdca0}},
        {"loopunroll", {"loop_unroll", "LIR", "transform", 0x02ffdcc0}},
        {"mem2reg", {"mem2reg", "LIR", "transform", 0x02ffdce0}},
        {"mixfastpath", {"mix_fast_path", "LIR", "transform", 0x02ffdd00}},
        {"narrowtlwl", {"narrow_tl_wl", "LIR", "transform", 0x02ffdd20}},
        {"optimizebasicblocksequences", {"optimize_basic_block_sequences", "LIR", "transform", 0x02ffdd60}},
        {"optimizebasicblockjoins", {"optimize_basic_block_joins", "LIR", "transform", 0x02ffdd80}},
        {"optimizememcpy", {"optimize_memcpy", "LIR", "transform", 0x02ffdda0}},
        {"optimizeprecision", {"optimize_precision", "LIR", "transform", 0x02ffddc0}},
        {"preexpandoptimize", {"pre_expand_optimize", "LIR", "transform", 0x02ffdde0}},
        {"programmetadatapass", {"program_metadata_pass", "LIR", "analysis", 0x02ffde00}},
        {"rangeanalysis", {"range_analysis", "LIR", "analysis", 0x02ffde20}},
        {"reassociatenodes", {"reassociate_nodes", "LIR", "transform", 0x02ffde40}},
        {"removedeadcode", {"remove_dead_code", "LIR", "transform", 0x02ffde60}},
        {"removeundefs", {"remove_undefs", "LIR", "transform", 0x02ffdec0}},
        {"shrinkphis", {"shrink_phis", "LIR", "transform", 0x02ffdf20}},
        {"simplifynodes", {"simplify_nodes", "LIR", "transform", 0x02ffdf40}},
        {"splitblocks", {"split_blocks", "LIR", "transform", 0x02ffdf60}},
        {"tls2alloca", {"tls2alloca", "LIR", "transform", 0x02ffdf80}},
        {"splitvectorcombine", {"split_vector_combine", "LIR", "transform", 0x02ffdfc0}},
        {"varyingprecision", {"varying_precision", "LIR", "transform", 0x02ffdfe0}},
        {"vectorizer", {"vectorizer", "LIR", "transform", 0x02ffe000}},
        {"spirvaddralloc", {"spirv_addr_alloc", "LIR", "transform", 0x02ffe690}},
        {"spirvperstagecaching", {"spirv_per_stage_caching", "LIR", "analysis", 0x02ffe6b0}},
        {"coalescefifoattributes", {"coalesce_fifo_attributes", "LIR", "transform", 0x02fff298}},
        {"normalizebeforellvm", {"normalize_before_llvm", "LIR", "transform", 0x02feed18}},
        // LIR2LLVM & NewPM Module
        {"lir2llvm", {"lir2llvm", "LIR2LLVM", "transform", 0x02f72f10}},
        {"dummymodulepass", {"DummyModulePass", "LIR2LLVM", "transform", 0x02f72f10}},
        {"valhalloptimizefunctioncall", {"ValhallOptimizeFunctionCall", "NewPM(Module)", "transform", 0x02f73010}},
        {"maliidvsvariants", {"MaliIDVSVariants", "NewPM(Module)", "transform", 0x02f73610}},
        {"malipilotshader", {"MaliPilotShader", "NewPM(Module)", "transform", 0x02f73590}},
        {"valhalloptimizefunctioncallargs", {"ValhallOptimizeFunctionCallArgs", "NewPM(Module)", "transform", 0x02f735d0}},
        {"maliindexallocation", {"MaliIndexAllocation", "NewPM(Module)", "transform", 0x02f73690}},
        {"malisinkeosintrinsics", {"mali-sink-eos-intrinsics", "NewPM(Module)", "transform", 0x02f736d0}},
        {"maliexpandlibcalls", {"mali-expand-lib-calls", "NewPM(Module)", "transform", 0x02f73710}},
        {"maliuniformallocation", {"MaliUniformAllocation", "NewPM(Module)", "transform", 0x02f737d0}},
        {"malimemdeps", {"MaliMemDeps", "NewPM(Module)", "analysis", 0}},
        {"malialphainfo", {"MaliAlphaInfo", "NewPM(Module)", "analysis", 0}},
        // NewPM Function
        {"malitexgatheroptimize", {"MaliTexGatherOptimize", "NewPM(Function)", "transform", 0x02f73290}},
        {"malioptimizenode", {"MaliOptimizeNode", "NewPM(Function)", "transform", 0x02f732d0}},
        {"maliscalarizer", {"MaliScalarizer", "NewPM(Function)", "transform", 0x02f73190}},
        {"malisimplifycfg", {"mali-simplifycfg", "NewPM(Function)", "transform", 0x02f73110}},
        {"malilatesimplifycfg", {"mali-latesimplifycfg", "NewPM(Function)", "transform", 0x02f738d0}},
        {"maliic", {"MaliIC", "NewPM(Function)", "transform", 0x02f73090}},
        {"maliloopschedule", {"mali-loop-schedule", "NewPM(Function)", "transform", 0x02f733d0}},
        {"malioptimizediscard", {"MaliOptimizeDiscard", "NewPM(Function)", "transform", 0x02f73350}},
        {"malideadvectorelementremoval", {"MaliDeadVectorElementRemoval", "NewPM(Function)", "transform", 0x02f73650}},
        {"maliloadstorevectorizer", {"MaliLoadStoreVectorizer", "NewPM(Function)", "transform", 0x02f73810}},
        {"malisplitselects", {"MaliSplitSelects", "NewPM(Function)", "transform", 0x02f73950}},
        {"dcepass", {"DCEPass", "NewPM(Function)", "transform", 0x02f77cb8}},
        {"gvnpass", {"GVNPass", "NewPM(Function)", "transform", 0x02f7b8c0}},
        {"slpvectorizerpass", {"SLPVectorizerPass", "NewPM(Function)", "transform", 0x02f7c480}},
        {"loopunrollpass", {"LoopUnrollPass", "NewPM(Function)", "transform", 0x02f7c380}},
        {"earlycsepass", {"EarlyCSEPass", "NewPM(Function)", "transform", 0x02f7afc0}},
        {"adcepass", {"ADCEPass", "NewPM(Function)", "transform", 0x02f7b540}},
        // Valhall MIR & Machine Analyses
        {"valhalldagtodagisel", {"ValhallDAGToDAGISel", "Valhall-MIR", "transform", 0x02f74660}},
        {"valhalltexcombine", {"ValhallTexCombine", "Valhall-MIR", "transform", 0x02f74f10}},
        {"valhallmachineoptimizenode", {"ValhallMachineOptimizeNode", "Valhall-MIR", "transform", 0x02f71830}},
        {"valhallallocatefau", {"ValhallAllocateFAU", "Valhall-MIR", "transform", 0x02f6f8a8}},
        {"valhallconstcse", {"ValhallConstCSE", "Valhall-MIR", "transform", 0x02f6fce0}},
        {"valhalloptimizeregsequence", {"ValhallOptimizeRegSequence", "Valhall-MIR", "transform", 0x02f718f8}},
        {"valhallpropagateoutputmodifiers", {"ValhallPropagateOutputModifiers", "Valhall-MIR", "transform", 0x02f703e8}},
        {"valhallpropagateinputmodifiers", {"ValhallPropagateInputModifiers", "Valhall-MIR", "transform", 0x02f70320}},
        {"valhallpeepholeoptimizer", {"ValhallPeepholeOptimizer", "Valhall-MIR", "transform", 0x02f719c0}},
        {"valhallsmallconstantpropagation", {"ValhallSmallConstantPropagation", "Valhall-MIR", "transform", 0x02f72300}},
        {"valhallglobalconstprop", {"ValhallGlobalConstProp", "Valhall-MIR", "transform", 0x02f70258}},
        {"valhallexpandblend", {"ValhallExpandBlend", "Valhall-MIR", "transform", 0x02f6ff38}},
        {"valhallbreakliverange", {"ValhallBreakLiveRange", "Valhall-MIR", "transform", 0x02f6fb50}},
        {"valhallcreateimmsequence", {"ValhallCreateImmSequence", "Valhall-MIR", "transform", 0x02f6fe70}},
        {"valhallunspiller", {"ValhallUnspiller", "Valhall-MIR", "transform", 0x02f75148}},
        {"valhallsimdstatesaverestore", {"ValhallSIMDStateSaveRestore", "Valhall-MIR", "transform", 0x02f71fe0}},
        {"valhallpostralicm", {"ValhallPostRALICM", "Valhall-MIR", "transform", 0x02f71b50}},
        {"valhallinstructionpatcher", {"ValhallInstructionPatcher", "Valhall-MIR", "transform", 0x02f71460}},
        {"valhallpostraoptimizenode", {"ValhallPostRAOptimizeNode", "Valhall-MIR", "transform", 0x02f71c18}},
        {"valhallconvergence", {"ValhallConvergence", "Valhall-MIR", "transform", 0x02f6fda8}},
        {"valhallexpandviewporttransform", {"ValhallExpandViewportTransform", "Valhall-MIR", "transform", 0x02f70000}},
        {"valhallfinalize", {"ValhallFinalize", "Valhall-MIR", "transform", 0x02f700c8}},
        // Machine Analyses (tracked in --traces for shape-of-analyses comparison)
        {"machinedomtree", {"machinedomtree", "Valhall-MIR", "analysis", 0}},
        {"machineloops", {"machine-loops", "Valhall-MIR", "analysis", 0}},
        {"machineblockfreq", {"machine-block-freq", "Valhall-MIR", "analysis", 0}},
        {"lazymachineblockfreq", {"lazy-machine-block-freq", "Valhall-MIR", "analysis", 0}},
        {"machinepostdomtree", {"machinepostdomtree", "Valhall-MIR", "analysis", 0}},
        {"slotindexes", {"slotindexes", "Valhall-MIR", "analysis", 0}},
        {"liveintervals", {"liveintervals", "Valhall-MIR", "analysis", 0}},
        {"livestacks", {"livestacks", "Valhall-MIR", "analysis", 0}},
        {"liveregmatrix", {"liveregmatrix", "Valhall-MIR", "analysis", 0}},
        {"virtregmap", {"virtregmap", "Valhall-MIR", "analysis", 0}},
        {"valhallclausedepanalysis", {"ValhallClauseDepAnalysis", "Valhall-MIR", "analysis", 0}},
        {"valhallstaticinstrcount", {"ValhallStaticInstrCount", "Valhall-MIR", "analysis", 0}},
    };
    auto It = Table.find(K);
    if (It != Table.end()) return It->second;
    bool IsAnalysis = (K.find("analysis") != std::string::npos ||
                       K.find("domtree") != std::string::npos ||
                       K.find("freq") != std::string::npos ||
                       K.find("live") != std::string::npos);
    return DdkPassTag{"", DefaultLayer, IsAnalysis ? "analysis" : "transform", 0};
}

/// Formats a single structured [TRACE:<LAYER>] line for --traces mode.
inline std::string formatTraceLine(uint32_t Step, const std::string& Layer,
                                   const std::string& VmPass, const std::string& Scope = "fn") {
    DdkPassTag Tag = lookupDdkPassTag(VmPass, Layer.c_str());
    std::string Ddk = (Tag.DdkName && Tag.DdkName[0]) ? Tag.DdkName : canonicalizeOraclePassName(VmPass);
    std::ostringstream oss;
    oss << "[TRACE:" << Layer << "] step=" << Step
        << " pass=" << VmPass
        << " ddk=" << Ddk
        << " kind=" << Tag.Kind;
    if (Tag.SlotRva != 0) {
        oss << " slot_rva=0x" << std::hex << std::setw(8) << std::setfill('0') << Tag.SlotRva << std::dec;
    }
    oss << " scope=" << Scope;
    return oss.str();
}

/// Configuration controlling intermediate IR emission, pass filtering, early
/// stop, execution trace (--traces), and debug-mode instruction attribution.
struct PassDebugOptions {
    std::string EmitMode;
    std::set<std::string> PassFilters;
    std::string StopAtPass;
    bool DebugAttribution = false;
    bool EmitTraces = false;
    bool Stopped = false;
    uint64_t NextLirAttrId = 1;
    uint64_t NextIrAttrId = 1;
    uint64_t NextMirAttrId = 1;
    uint32_t NewPMStepCounter = 0;
    uint32_t MirStepCounter = 0;
    uint32_t TraceStepCounter = 0;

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
