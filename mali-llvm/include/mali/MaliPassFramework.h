#pragma once

// MaliPassFramework.h — Lightweight Legacy & NewPM pass execution hierarchy for Mali IR / Valhall MIR.
//
// Operates over `mali::Module`, `mali::Function`, and `mali::MachineFunction` in `namespace mali`
// so it coexists cleanly with real LLVM 21 PassManager headers.

#include "mali/MaliIR.h"
#include "valhall/ValhallMIR.h"

namespace mali {

using AnalysisKey = const void*;
using PassID = const void*;

namespace Mali { class MaliAnalysisResolver; }

/// Declares required and preserved analyses for a Legacy-style pass.
class AnalysisUsage {
    bool PreservesAll = false;
    bool PreservesCFG = false;
    std::vector<PassID> Required;
    std::vector<PassID> Preserved;

public:
    void setPreservesAll() { PreservesAll = true; }
    void setPreservesCFG() { PreservesCFG = true; }
    void addRequiredID(PassID ID) { Required.push_back(ID); }
    void addPreservedID(PassID ID) { Preserved.push_back(ID); }
    const std::vector<PassID>& getRequired() const { return Required; }
};

enum PassKind {
    PT_BasicBlock,
    PT_Region,
    PT_Loop,
    PT_Function,
    PT_CallGraphSCC,
    PT_Module,
    PT_PassManager
};

/// Base class for Legacy-style Mali passes scheduled by StaticPassManager.
class Pass {
    Mali::MaliAnalysisResolver* Resolver = nullptr;
    PassID PID;
    PassKind Kind;

public:
    explicit Pass(PassKind K, char& IDRef) : PID(&IDRef), Kind(K) {}
    virtual ~Pass() = default;

    PassKind getPassKind() const { return Kind; }
    PassID getPassID() const { return PID; }
    void setResolver(Mali::MaliAnalysisResolver* R) { Resolver = R; }
    Mali::MaliAnalysisResolver* getResolver() const { return Resolver; }

    virtual StringRef getPassName() const { return "Anonymous Pass"; }
    virtual bool doInitialization(Module&) { return false; }
    virtual bool doFinalization(Module&) { return false; }
    virtual void getAnalysisUsage(AnalysisUsage&) const {}
    virtual void releaseMemory() {}
    virtual void* getAdjustedAnalysisPointer(PassID) { return this; }
};

class ModulePass : public Pass {
public:
    explicit ModulePass(char& IDRef) : Pass(PT_Module, IDRef) {}
    virtual bool runOnModule(Module& M) = 0;
};

class FunctionPass : public Pass {
public:
    explicit FunctionPass(char& IDRef) : Pass(PT_Function, IDRef) {}
    virtual bool runOnFunction(Function& F) = 0;
};

class MachineFunctionPass : public FunctionPass {
public:
    explicit MachineFunctionPass(char& IDRef) : FunctionPass(IDRef) {}
    bool runOnFunction(Function& F) override {
        if (F.isDeclaration()) return false;
        MachineFunction& MF = F.getMachineFunction();
        if (MF.ShouldSkip) return false;
        return runOnMachineFunction(MF);
    }
    virtual bool runOnMachineFunction(MachineFunction& MF) = 0;
};

class ImmutablePass : public ModulePass {
public:
    explicit ImmutablePass(char& IDRef) : ModulePass(IDRef) {}
    bool runOnModule(Module&) override { return false; }
};

/// Analysis preservation token returned by NewPM-style passes.
class PreservedAnalyses {
    bool All = false;

public:
    static PreservedAnalyses all() {
        PreservedAnalyses P;
        P.All = true;
        return P;
    }
    static PreservedAnalyses none() { return PreservedAnalyses(); }
    bool areAllPreserved() const { return All; }
};

/// Loop descriptor used by Mali's NewPM loop pass pipeline.
class Loop {
public:
    BasicBlock* Header = nullptr;
    uint32_t TripCountHint = 4;
    bool IsRotated = false;
    bool IsSimplified = true;
    explicit Loop(BasicBlock* H = nullptr) : Header(H) {}
};

struct LoopStandardAnalysisResults {};
struct LPMUpdater {};

template <typename IRUnitT, typename... ExtraArgTs>
class AnalysisManager {
public:
    struct Invalidator {};
    std::vector<std::string> RegisteredAnalyses;
    void registerPass(std::string Name) { RegisteredAnalyses.push_back(std::move(Name)); }
};

using LoopAnalysisManager = AnalysisManager<Loop, LoopStandardAnalysisResults&>;
using FunctionAnalysisManager = AnalysisManager<Function>;
using ModuleAnalysisManager = AnalysisManager<Module>;

template <typename DerivedT>
struct PassInfoMixin {
    static StringRef name() { return "NewPMPass"; }
};

namespace detail {
template <typename IRUnitT, typename AnalysisManagerT, typename... ExtraArgTs>
struct PassConcept {
    virtual ~PassConcept() = default;
    virtual PreservedAnalyses run(IRUnitT& IR, AnalysisManagerT& AM, ExtraArgTs... ExtraArgs) = 0;
    virtual StringRef name() const = 0;
};

template <typename IRUnitT, typename PassT, typename PreservedAnalysesT, typename AnalysisManagerT,
          typename... ExtraArgTs>
struct PassModel : PassConcept<IRUnitT, AnalysisManagerT, ExtraArgTs...> {
    PassT Pass;
    explicit PassModel(PassT P) : Pass(std::move(P)) {}
    PreservedAnalysesT run(IRUnitT& IR, AnalysisManagerT& AM, ExtraArgTs... ExtraArgs) override {
        return Pass.run(IR, AM, ExtraArgs...);
    }
    StringRef name() const override { return PassT::name(); }
};
} // namespace detail

/// Type-erased NewPM pass pipeline container with execution trace logging.
template <typename IRUnitT, typename AnalysisManagerT = AnalysisManager<IRUnitT>, typename... ExtraArgTs>
class PassManager : public PassInfoMixin<PassManager<IRUnitT, AnalysisManagerT, ExtraArgTs...>> {
    std::vector<std::unique_ptr<detail::PassConcept<IRUnitT, AnalysisManagerT, ExtraArgTs...>>> Passes;
    std::vector<std::string> ExecutionTrace;

public:
    PassManager() = default;
    PassManager(PassManager&&) noexcept = default;
    PassManager& operator=(PassManager&&) noexcept = default;

    template <typename PassT>
    void addPass(PassT&& P) {
        using ModelT = detail::PassModel<IRUnitT, std::decay_t<PassT>, PreservedAnalyses, AnalysisManagerT,
                                         ExtraArgTs...>;
        Passes.push_back(std::make_unique<ModelT>(std::forward<PassT>(P)));
    }

    PreservedAnalyses run(IRUnitT& IR, AnalysisManagerT& AM, ExtraArgTs... ExtraArgs) {
        for (auto& P : Passes) {
            std::string PassName = P->name().str();
            bool IsAdaptor = (PassName == "ModuleToFunctionPassAdaptor" ||
                              PassName == "FunctionToLoopPassAdaptor");
            PassDebugOptions* Opts = nullptr;
            bool Bisect = false;
            Function* TargetFn = nullptr;
            if constexpr (std::is_same_v<IRUnitT, Function>) {
                Opts = IR.DebugOpts;
                Bisect = IR.EmitBisect && !IR.IsPilotShader;
                TargetFn = &IR;
            } else if constexpr (std::is_same_v<IRUnitT, Module>) {
                Opts = IR.DebugOpts;
                Bisect = IR.EmitBisect;
                if (!IR.Functions.empty() && !IR.Functions.front()->IsPilotShader) {
                    TargetFn = IR.Functions.front().get();
                }
            }
            if (Opts && Opts->Stopped) {
                break;
            }

            std::unordered_map<const Instruction*, std::string> PreSnap;
            if (!IsAdaptor && TargetFn && Opts && Opts->DebugAttribution) {
                for (const auto& BB : TargetFn->Blocks) {
                    for (const auto& I : BB->InstList) {
                        PreSnap[I.get()] = I->print(false);
                    }
                }
            }

            ExecutionTrace.push_back(PassName);
            P->run(IR, AM, ExtraArgs...);

            if (!IsAdaptor && TargetFn) {
                std::string CanonName = canonicalizeOraclePassName(PassName);
                if (Opts && Opts->DebugAttribution) {
                    for (const auto& BB : TargetFn->Blocks) {
                        for (const auto& I : BB->InstList) {
                            auto It = PreSnap.find(I.get());
                            if (It == PreSnap.end()) {
                                I->Attr.recordCreation(Opts->NextIrAttrId++, 'I', CanonName);
                            } else if (It->second != I->print(false)) {
                                I->Attr.recordTouch(CanonName);
                            }
                        }
                    }
                }
                if (Opts && Opts->EmitTraces) {
                    const char* ScopeStr = std::is_same_v<IRUnitT, Module> ? "mod" : "fn";
                    std::cout << formatTraceLine(++Opts->TraceStepCounter, "NEWPM", PassName, ScopeStr) << "\n";
                }
                if (Bisect) {
                    size_t InstCount = 0;
                    for (const auto& BB : TargetFn->Blocks) InstCount += BB->InstList.size();
                    uint32_t StepNum = Opts ? ++Opts->NewPMStepCounter : 0;
                    std::cout << "[BISECT:NEWPM] step=" << StepNum
                              << " pass=" << CanonName
                              << " bbs=" << TargetFn->Blocks.size()
                              << " insts=" << InstCount << "\n";
                }
                if (Opts && Opts->shouldEmitPass("llvm-ir", PassName)) {
                    std::cout << "=== [NewPM PASS: " << CanonName << "] LLVM IR (ddk=" << CanonName << ") ===\n"
                              << TargetFn->printIR(Opts->DebugAttribution);
                }
                if (Opts && Opts->shouldStopAfter(PassName)) {
                    Opts->Stopped = true;
                    break;
                }
            }
        }
        return PreservedAnalyses::all();
    }

    size_t size() const { return Passes.size(); }
    const std::vector<std::string>& getExecutionTrace() const { return ExecutionTrace; }
};

using ModulePassManager = PassManager<Module, ModuleAnalysisManager>;
using FunctionPassManager = PassManager<Function, FunctionAnalysisManager>;
using LoopPassManager = PassManager<Loop, LoopAnalysisManager, LoopStandardAnalysisResults&, LPMUpdater&>;

class FunctionToLoopPassAdaptor : public PassInfoMixin<FunctionToLoopPassAdaptor> {
    LoopPassManager LPM;
    bool UseMemorySSA = false;

public:
    explicit FunctionToLoopPassAdaptor(LoopPassManager&& PM, bool MemSSA = false)
        : LPM(std::move(PM)), UseMemorySSA(MemSSA) {}
    static StringRef name() { return "FunctionToLoopPassAdaptor"; }
    PreservedAnalyses run(Function& F, FunctionAnalysisManager&) {
        LoopAnalysisManager LAM;
        LoopStandardAnalysisResults AR;
        LPMUpdater U;
        for (auto& BB : F.Blocks) {
            Loop L(BB.get());
            LPM.run(L, LAM, AR, U);
        }
        (void)UseMemorySSA;
        return PreservedAnalyses::all();
    }
};

inline FunctionToLoopPassAdaptor createFunctionToLoopPassAdaptor(LoopPassManager&& LPM,
                                                                 bool UseMemorySSA = false,
                                                                 bool UseBlockFrequencyInfo = false,
                                                                 bool DebugLogging = false) {
    (void)UseBlockFrequencyInfo;
    (void)DebugLogging;
    return FunctionToLoopPassAdaptor(std::move(LPM), UseMemorySSA);
}

class ModuleToFunctionPassAdaptor : public PassInfoMixin<ModuleToFunctionPassAdaptor> {
    FunctionPassManager FPM;

public:
    explicit ModuleToFunctionPassAdaptor(FunctionPassManager&& PM) : FPM(std::move(PM)) {}
    static StringRef name() { return "ModuleToFunctionPassAdaptor"; }
    PreservedAnalyses run(Module& M, ModuleAnalysisManager&) {
        FunctionAnalysisManager FAM;
        for (auto& F : M.Functions) {
            if (!F->isDeclaration()) {
                FPM.run(*F, FAM);
            }
        }
        return PreservedAnalyses::all();
    }
};

inline ModuleToFunctionPassAdaptor createModuleToFunctionPassAdaptor(FunctionPassManager&& FPM) {
    return ModuleToFunctionPassAdaptor(std::move(FPM));
}

} // namespace mali
