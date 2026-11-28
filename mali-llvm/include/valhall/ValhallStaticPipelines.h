#pragma once
#include "llvm_compat/LLVMCompat.h"
#include "valhall/ValhallTargetMachine.h"
#include "mali/StaticPassManager.h"
#include "valhall/ValhallMachinePasses.h"
// ----------------------------------------------------------------------------
// FILE: include/valhall/ValhallStaticPipelines.h
// ----------------------------------------------------------------------------

namespace llvm {
namespace Valhall {

using StaticPipelineBuilderFn = void (*)(ValhallTargetMachine&, PassConfig, Mali::StaticPassManager&);

// 20 Static Pass Manager Builders (gen0..gen17 from r54p3 + gen18..gen19 from r55p0 tKRx/tDRx)
void gen0(ValhallTargetMachine& TM, PassConfig PC, Mali::StaticPassManager& PM);  // 0x01e221a0 (r55p0: gen12 0x00399ff0)
void gen1(ValhallTargetMachine& TM, PassConfig PC, Mali::StaticPassManager& PM);  // 0x01e242c0 (r55p0: gen13 0x0039bf90)
void gen2(ValhallTargetMachine& TM, PassConfig PC, Mali::StaticPassManager& PM);  // 0x01e26550 (r55p0: gen14 0x0039e0c0)
void gen3(ValhallTargetMachine& TM, PassConfig PC, Mali::StaticPassManager& PM);  // 0x01e286e0 (r55p0: gen15 0x003a00d0)
void gen4(ValhallTargetMachine& TM, PassConfig PC, Mali::StaticPassManager& PM);  // 0x01e2a7c0 (r55p0: gen16 0x003a2040)
void gen5(ValhallTargetMachine& TM, PassConfig PC, Mali::StaticPassManager& PM);  // 0x01e2c870 (r55p0: gen17 0x003a3f80)
void gen6(ValhallTargetMachine& TM, PassConfig PC, Mali::StaticPassManager& PM);  // 0x01e2eac0 (r55p0: gen6  0x0038db30)
void gen7(ValhallTargetMachine& TM, PassConfig PC, Mali::StaticPassManager& PM);  // 0x01e30bb0 (r55p0: gen7  0x0038faa0)
void gen8(ValhallTargetMachine& TM, PassConfig PC, Mali::StaticPassManager& PM);  // 0x01e32e20 (r55p0: gen8  0x00391ba0)
void gen9(ValhallTargetMachine& TM, PassConfig PC, Mali::StaticPassManager& PM);  // 0x01e34f60 (r55p0: gen9  0x00393b60)
void gen10(ValhallTargetMachine& TM, PassConfig PC, Mali::StaticPassManager& PM); // 0x01e37020 (r55p0: gen10 0x00395ac0)
void gen11(ValhallTargetMachine& TM, PassConfig PC, Mali::StaticPassManager& PM); // 0x01e39090 (r55p0: gen11 0x003979b0)
void gen12(ValhallTargetMachine& TM, PassConfig PC, Mali::StaticPassManager& PM); // 0x01e3b2a0 (r55p0: gen18 0x003a6040)
void gen13(ValhallTargetMachine& TM, PassConfig PC, Mali::StaticPassManager& PM); // 0x01e3d4f0 (r55p0: gen19 0x003a81c0)
void gen14(ValhallTargetMachine& TM, PassConfig PC, Mali::StaticPassManager& PM); // 0x01e3f8a0 (r55p0: gen20 0x003aa4c0)
void gen15(ValhallTargetMachine& TM, PassConfig PC, Mali::StaticPassManager& PM); // 0x01e41b50 (r55p0: gen21 0x003ac6a0)
void gen16(ValhallTargetMachine& TM, PassConfig PC, Mali::StaticPassManager& PM); // 0x01e43d70 (r55p0: gen22 0x003ae800)
void gen17(ValhallTargetMachine& TM, PassConfig PC, Mali::StaticPassManager& PM); // 0x01e45f50 (r55p0: gen23 0x003b0910)
void gen18(ValhallTargetMachine& TM, PassConfig PC, Mali::StaticPassManager& PM); // r55p0: tKRx/tDRx (G720/G925) OpenCL/Compute
void gen19(ValhallTargetMachine& TM, PassConfig PC, Mali::StaticPassManager& PM); // r55p0: tKRx/tDRx (G720/G925) Fragment

// 0x01e22120 (r55p0: 0x0037be10): llvm::Valhall::buildStaticPassManager
void buildStaticPassManager(ValhallTargetMachine& TM, PassConfig PC, Mali::StaticPassManager& PM);

// Helper to get builder name for (CPU, PassConfig)
const char* getSelectedGenBuilderName(StringRef CPU, const Triple& TT, PassConfig PC);

} // namespace Valhall
} // namespace llvm
