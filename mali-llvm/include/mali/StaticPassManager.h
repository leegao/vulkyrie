#pragma once
#include "mali/MaliPassFramework.h"
#include "mali/MaliMetadata.h"
// ----------------------------------------------------------------------------
// FILE: include/mali/StaticPassManager.h
// ----------------------------------------------------------------------------

namespace mali {
namespace Mali {

// ============================================================================
// Reconstructed from 64-byte llvm::Mali::MaliPassInfo in gen0..gen17
// ============================================================================
struct MaliPassInfo {
    const char* PassArgument = nullptr;               // +0x00
    PassID PassTypeID = nullptr;                      // +0x08
    Pass* (*NormalCtor)() = nullptr;                  // +0x10
    uint8_t CustomTargetCtorFlag = 0;                 // +0x18
    uint8_t IsAnalysisFlag = 0;                       // +0x19
    std::vector<PassID> ImplementedAnalyses;          // +0x20 (SmallVector<PassID, 2>)
};

class StaticPassManager;

// ============================================================================
// Reconstructed from llvm::Mali::MaliAnalysisResolver (0x0241c6b0)
// ============================================================================
class MaliAnalysisResolver {
    StaticPassManager& PM;
public:
    explicit MaliAnalysisResolver(StaticPassManager& P) : PM(P) {}
    Pass* getAnalysisIfAvailable(PassID ID, bool Direction = true) const;
    Pass* findImplPass(Pass* P, PassID ID, Function& F);
};

// ============================================================================
// Reconstructed from llvm::Mali::MaliFunctionPassManager (0x0241b9e0..0x0241c600)
// ============================================================================
class MaliFunctionPassManager {
public:
    struct PipelineStep {
        uint32_t PassIndex;
        int32_t CachedSlot;
        int32_t InvalidationIndex;
    };
private:
    StaticPassManager& ParentPM;
    std::string Name;
    std::vector<PipelineStep> Steps;
public:
    MaliFunctionPassManager(StaticPassManager& PM, std::string N, std::vector<PipelineStep> S)
        : ParentPM(PM), Name(std::move(N)), Steps(std::move(S)) {}

    bool doInitialization(Module& M); // 0x0241b9e0
    bool runOnFunction(Function& F);  // 0x0241bf60
    bool runOnModule(Module& M);      // 0x0241bc20
    bool doFinalization(Module& M);   // 0x0241bb00
    const std::string& getName() const { return Name; }
    const std::vector<PipelineStep>& getSteps() const { return Steps; }
};

// ============================================================================
// Reconstructed from llvm::Mali::MaliModulePassManager (0x0241ca40..0x0241d400)
// ============================================================================
class MaliModulePassManager {
public:
    struct ModuleStep {
        bool IsFPM = false;
        uint32_t Index = 0; // Pass index or FPM index
        int32_t CachedSlot = -1;
        int32_t InvalidationIndex = -1;
    };
private:
    StaticPassManager& ParentPM;
    std::string Name;
    std::vector<ModuleStep> Steps;
public:
    MaliModulePassManager(StaticPassManager& PM, std::string N, std::vector<ModuleStep> S)
        : ParentPM(PM), Name(std::move(N)), Steps(std::move(S)) {}

    bool doInitialization(Module& M); // 0x0241ca40
    bool runOnModule(Module& M);      // 0x0241cd90
    bool doFinalization(Module& M);   // 0x0241cb70
    const std::vector<ModuleStep>& getSteps() const { return Steps; }
};

// ============================================================================
// Reconstructed from llvm::Mali::StaticPassManager (0x02417d50..0x02419130)
// ============================================================================
class StaticPassManager {
public:
    struct PassEntry {
        uint32_t Index = 0;
        std::string Argument;
        std::string CtorName;
        bool SpecialCtor = false;
        bool IsAnalysis = false;
        int32_t CachedSlot = -1;
        int32_t InvalidationIndex = -1;
        std::unique_ptr<Pass> Instance;
    };

private:
    std::vector<PassEntry> Passes;
    std::vector<uint32_t> MustBeCached;
    std::vector<std::vector<uint32_t>> InvalidationTable;
    std::vector<std::unique_ptr<MaliFunctionPassManager>> FPMList;
    std::vector<std::unique_ptr<MaliModulePassManager>> MPMList;
    std::vector<Pass*> CachedAnalysisSlots;
    std::unique_ptr<MaliAnalysisResolver> Resolver;
    std::vector<std::string> ExecutedPassLog;
    bool TimingEnabled = false;

public:
    StaticPassManager(); // 0x02417d50
    ~StaticPassManager() = default;

    void setPasses(std::vector<PassEntry> P);
    void setMustBeCached(std::vector<uint32_t> C);
    void setInvalidationTable(std::vector<std::vector<uint32_t>> Inv);
    void addFPM(std::string Name, std::vector<MaliFunctionPassManager::PipelineStep> Steps);
    void addMPM(std::string Name, std::vector<MaliModulePassManager::ModuleStep> Steps);

    // 0x02418530: llvm::Mali::StaticPassManager::TLPassManagerImpl::run(llvm::Module&)
    bool run(Module& M);

    PassEntry& getPassEntry(uint32_t Idx) { return Passes.at(Idx); }
    const std::vector<PassEntry>& getPasses() const { return Passes; }
    const std::vector<uint32_t>& getMustBeCached() const { return MustBeCached; }
    const std::vector<std::vector<uint32_t>>& getInvalidationTable() const { return InvalidationTable; }
    MaliFunctionPassManager* getFPM(uint32_t Idx) { return FPMList.at(Idx).get(); }
    void recordCachedAnalysis(int32_t Slot, Pass* P);
    void invalidateAnalyses(int32_t InvIdx);
    Pass* getCachedAnalysisByID(PassID ID) const;
    void logPassExecution(const std::string& PassArg, const std::string& Scope);
    const std::vector<std::string>& getExecutedPassLog() const { return ExecutedPassLog; }
};

} // namespace Mali
} // namespace mali
