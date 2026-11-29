#include <iostream>
#include <algorithm>
#include "mali/MaliPassFramework.h"
#include "mali/MaliMetadata.h"
#include "mali/StaticPassManager.h"
// ----------------------------------------------------------------------------
// FILE: src/StaticPassManager.cpp
// ----------------------------------------------------------------------------

namespace mali {
namespace Mali {

Pass* MaliAnalysisResolver::getAnalysisIfAvailable(PassID ID, bool) const {
    return PM.getCachedAnalysisByID(ID);
}

Pass* MaliAnalysisResolver::findImplPass(Pass*, PassID ID, Function&) {
    return PM.getCachedAnalysisByID(ID);
}

bool MaliFunctionPassManager::doInitialization(Module& M) {
    bool Changed = false;
    for (const auto& Step : Steps) {
        auto& PE = ParentPM.getPassEntry(Step.PassIndex);
        if (PE.Instance) {
            Changed |= PE.Instance->doInitialization(M);
        }
    }
    return Changed;
}

// 0x0241bf60: llvm::Mali::MaliFunctionPassManager::runOnFunction(llvm::Function&)
bool MaliFunctionPassManager::runOnFunction(Function& F) {
    if (F.isDeclaration()) return false;
    bool Changed = false;
    for (const auto& Step : Steps) {
        if (F.DebugOpts && F.DebugOpts->Stopped) break;
        auto& PE = ParentPM.getPassEntry(Step.PassIndex);
        ParentPM.logPassExecution(PE.Argument, Name + "(" + F.getName().str() + ")");
        if (PE.Instance) {
            if (auto* FP = dynamic_cast<FunctionPass*>(PE.Instance.get())) {
                auto& MF = F.getMachineFunction();
                std::unordered_map<const MachineInstr*, std::string> PreSnap;
                if (F.DebugOpts && F.DebugOpts->DebugAttribution && !F.IsPilotShader) {
                    for (const auto& MBB : MF.Blocks) {
                        for (const auto& MI : MBB->Instrs) {
                            PreSnap[MI.get()] = MI->print(false);
                        }
                    }
                }
                Changed |= FP->runOnFunction(F);
                std::string CanonName = canonicalizeOraclePassName(PE.Argument);
                if (!F.IsPilotShader && F.DebugOpts && F.DebugOpts->EmitTraces) {
                    std::cout << formatTraceLine(++F.DebugOpts->TraceStepCounter, "MIR", PE.Argument, "fn") << "\n";
                }
                if (!F.IsPilotShader && !MF.Blocks.empty()) {
                    if (F.DebugOpts && F.DebugOpts->DebugAttribution) {
                        for (const auto& MBB : MF.Blocks) {
                            for (const auto& MI : MBB->Instrs) {
                                auto It = PreSnap.find(MI.get());
                                if (It == PreSnap.end()) {
                                    MI->Attr.recordCreation(F.DebugOpts->NextMirAttrId++, 'M', CanonName);
                                } else if (It->second != MI->print(false)) {
                                    MI->Attr.recordTouch(CanonName);
                                }
                            }
                        }
                    }
                    if (F.EmitBisect) {
                        size_t miCount = 0;
                        for (const auto& MBB : MF.Blocks) miCount += MBB->Instrs.size();
                        std::cout << "[BISECT:MIR] pass=" << CanonName
                                  << " bbs=" << MF.Blocks.size()
                                  << " insts=" << miCount << "\n";
                    }
                    if (F.DebugOpts && F.DebugOpts->shouldEmitPass("isa-ir", PE.Argument)) {
                        std::cout << "=== [PASS: " << CanonName << "] Valhall MachineFunction MIR (ddk=" << CanonName << ") ===\n"
                                  << MF.printMIR(F.DebugOpts->DebugAttribution);
                    }
                    if (F.DebugOpts && F.DebugOpts->shouldStopAfter(PE.Argument)) {
                        F.DebugOpts->Stopped = true;
                        break;
                    }
                }
            }
            if (Step.CachedSlot >= 0) {
                ParentPM.recordCachedAnalysis(Step.CachedSlot, PE.Instance.get());
            }
        }
        if (Step.InvalidationIndex >= 0) {
            ParentPM.invalidateAnalyses(Step.InvalidationIndex);
        }
    }
    return Changed;
}

// 0x0241bc20: llvm::Mali::MaliFunctionPassManager::runOnModule(llvm::Module&)
bool MaliFunctionPassManager::runOnModule(Module& M) {
    bool Changed = doInitialization(M);
    for (auto& F : M.Functions) {
        if (!F->isDeclaration()) {
            Changed |= runOnFunction(*F);
        }
    }
    Changed |= doFinalization(M);
    return Changed;
}

bool MaliFunctionPassManager::doFinalization(Module& M) {
    bool Changed = false;
    for (const auto& Step : Steps) {
        auto& PE = ParentPM.getPassEntry(Step.PassIndex);
        if (PE.Instance) {
            Changed |= PE.Instance->doFinalization(M);
        }
    }
    return Changed;
}

bool MaliModulePassManager::doInitialization(Module& M) {
    bool Changed = false;
    for (const auto& Step : Steps) {
        if (!Step.IsFPM) {
            auto& PE = ParentPM.getPassEntry(Step.Index);
            if (PE.Instance) Changed |= PE.Instance->doInitialization(M);
        }
    }
    return Changed;
}

// 0x0241cd90: llvm::Mali::MaliModulePassManager::runOnModule(llvm::Module&)
bool MaliModulePassManager::runOnModule(Module& M) {
    bool Changed = false;
    for (const auto& Step : Steps) {
        if (M.DebugOpts && M.DebugOpts->Stopped) break;
        if (Step.IsFPM) {
            MaliFunctionPassManager* FPM = ParentPM.getFPM(Step.Index);
            ParentPM.logPassExecution(FPM->getName(), "MPM_0");
            Changed |= FPM->runOnModule(M);
        } else {
            auto& PE = ParentPM.getPassEntry(Step.Index);
            ParentPM.logPassExecution(PE.Argument, "MPM_0");
            if (PE.Instance) {
                if (auto* MP = dynamic_cast<ModulePass*>(PE.Instance.get())) {
                    Changed |= MP->runOnModule(M);
                }
                if (Step.CachedSlot >= 0) {
                    ParentPM.recordCachedAnalysis(Step.CachedSlot, PE.Instance.get());
                }
            }
            if (Step.InvalidationIndex >= 0) {
                ParentPM.invalidateAnalyses(Step.InvalidationIndex);
            }
        }
    }
    return Changed;
}

bool MaliModulePassManager::doFinalization(Module& M) {
    bool Changed = false;
    for (const auto& Step : Steps) {
        if (!Step.IsFPM) {
            auto& PE = ParentPM.getPassEntry(Step.Index);
            if (PE.Instance) Changed |= PE.Instance->doFinalization(M);
        }
    }
    return Changed;
}

StaticPassManager::StaticPassManager()
    : Resolver(std::make_unique<MaliAnalysisResolver>(*this)) {}

void StaticPassManager::setPasses(std::vector<PassEntry> P) {
    Passes = std::move(P);
    for (auto& PE : Passes) {
        if (PE.Instance) {
            PE.Instance->setResolver(Resolver.get());
        }
    }
}

void StaticPassManager::setMustBeCached(std::vector<uint32_t> C) {
    MustBeCached = std::move(C);
    CachedAnalysisSlots.assign(MustBeCached.size(), nullptr);
}

void StaticPassManager::setInvalidationTable(std::vector<std::vector<uint32_t>> Inv) {
    InvalidationTable = std::move(Inv);
}

void StaticPassManager::addFPM(std::string Name, std::vector<MaliFunctionPassManager::PipelineStep> Steps) {
    FPMList.push_back(std::make_unique<MaliFunctionPassManager>(*this, std::move(Name), std::move(Steps)));
}

void StaticPassManager::addMPM(std::string Name, std::vector<MaliModulePassManager::ModuleStep> Steps) {
    MPMList.push_back(std::make_unique<MaliModulePassManager>(*this, std::move(Name), std::move(Steps)));
}

void StaticPassManager::recordCachedAnalysis(int32_t Slot, Pass* P) {
    if (Slot >= 0 && static_cast<size_t>(Slot) < CachedAnalysisSlots.size()) {
        CachedAnalysisSlots[Slot] = P;
    }
}

void StaticPassManager::invalidateAnalyses(int32_t InvIdx) {
    if (InvIdx < 0 || static_cast<size_t>(InvIdx) >= InvalidationTable.size()) return;
    for (uint32_t PassIdx : InvalidationTable[InvIdx]) {
        for (size_t Slot = 0; Slot < MustBeCached.size(); ++Slot) {
            if (MustBeCached[Slot] == PassIdx) {
                if (CachedAnalysisSlots[Slot]) {
                    CachedAnalysisSlots[Slot]->releaseMemory();
                    CachedAnalysisSlots[Slot] = nullptr;
                }
            }
        }
    }
}

Pass* StaticPassManager::getCachedAnalysisByID(PassID ID) const {
    for (Pass* P : CachedAnalysisSlots) {
        if (P && P->getPassID() == ID) return P;
    }
    return nullptr;
}

void StaticPassManager::logPassExecution(const std::string& PassArg, const std::string& Scope) {
    ExecutedPassLog.push_back(Scope + "::" + PassArg);
}

// 0x02418530: llvm::Mali::StaticPassManager::TLPassManagerImpl::run(llvm::Module&)
bool StaticPassManager::run(Module& M) {
    ExecutedPassLog.clear();
    if (MPMList.empty()) return false;
    auto& RootMPM = *MPMList.front();
    bool Changed = RootMPM.doInitialization(M);
    Changed |= RootMPM.runOnModule(M);
    Changed |= RootMPM.doFinalization(M);
    for (Pass* P : CachedAnalysisSlots) {
        if (P) P->releaseMemory();
    }
    if (M.EmitBisect && !(M.DebugOpts && M.DebugOpts->Stopped) && !M.Functions.empty()) {
        const auto& MF = M.Functions.front()->getMachineFunction();
        size_t totalInstrs = 0;
        size_t totalClauses = 0;
        std::map<std::string, size_t> hist;
        for (const auto& MBB : MF.Blocks) {
            totalInstrs += MBB->Instrs.size();
            totalClauses += MBB->Clauses.size();
            for (const auto& MI : MBB->Instrs) {
                std::string root = MI->Mnemonic;
                auto dot = root.find('.');
                if (dot != std::string::npos) root = root.substr(0, dot);
                hist[root]++;
            }
        }
        std::cout << "[BISECT:OBJC] clauses=" << totalClauses
                  << " instrs=" << totalInstrs
                  << " bytes=" << (MF.EmittedBinaryWords.size() * 8) << " hist={";
        bool first = true;
        for (const auto& kv : hist) {
            if (!first) std::cout << ", ";
            std::cout << kv.first << ":" << kv.second;
            first = false;
        }
        std::cout << "}\n";
    }
    if (TimingEnabled) {
        M.getOrInsertNamedMetadata("mali.pass.timing");
    }
    return Changed;
}

} // namespace Mali
} // namespace mali
