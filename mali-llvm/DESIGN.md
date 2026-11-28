# Design Document: `mali-llvm`

## Overview

`mali-llvm` is a modular C++17 reconstruction of the ARM Mali Valhall GPU shader compiler pipeline (`libGLES_mali.so` r54p3-00eac0 and `libMali-Gxx_r55p0-00rel0.so`). It provides a complete end-to-end SPIR-V 1.5 → CMPBE Linear IR (LIR) → Cross-Stage LTO → `lir2llvm` → `MaliScalarizer` → `DummyModulePass` (NewPM) → Valhall Backend → Clause-Scheduled 64-bit Valhall ISA machine code pipeline.

`mali-llvm` unconditionally links against LLVM-21 (`llvm-config-21` on the host or the pinned prebuilt at `third_party/prebuilts/llvm-21`). Upstream LLVM-21 ADT and target-parser types (`llvm::StringRef`, `llvm::SmallVector`, `llvm::ArrayRef`, `llvm::Triple`) are used directly, while Mali's clean-room SSA IR, Valhall Machine IR (MIR), and lightweight pass framework live in `namespace mali` so translation units can freely include upstream LLVM-21 IR headers (`<llvm/IR/Module.h>`, `<llvm/IR/IRBuilder.h>`, etc.) without symbol or ODR collisions.

## Architecture & Pipeline Flow

```
SPIR-V Binary (Vertex + Fragment / Compute / Tess / Geom)
        ↓
[SPIR_Parser::parse]  (reconstructed from 0x01df4d00)
        ↓
CMPBE LIR (Linear IR) — nodes, symbols, basic blocks
        ↓
LIR Optimization Passes (mem2reg, simplify_nodes, DCE, etc.)
        ↓
Cross-Stage LTO (Vertex ↔ Fragment pair analysis)
        ↓
lir2llvm (LIR → mali::Module)
        ↓
MaliScalarizer (vector scalarization)
        ↓
DummyModulePass (NewPM — 72-step pipeline)
        ↓
Valhall StaticPassManager (Legacy PM — 115–127 passes per gen)
        ↓
Valhall Machine IR (MIR) — clauses, scoreboard slots, modifiers
        ↓
ValhallFinalize (clause scheduling + dependency analysis)
        ↓
ValhallAsmPrinter (64-bit machine word encoding)
```

## File Structure

| Component | Path | Description |
|---|---|---|
| `MaliIR.h` | `include/mali/MaliIR.h` | Clean-room Mali SSA IR in `namespace mali` (`Type`, `LLVMContext`, `MDNode`, `NamedMDNode`, `Value`, `Instruction`, `BasicBlock`, `GlobalVariable`, `Function`, `Module`), backed directly by real LLVM-21 `<llvm/ADT/StringRef.h>`, `<llvm/ADT/SmallVector.h>`, `<llvm/ADT/ArrayRef.h>`, and `<llvm/TargetParser/Triple.h>`. |
| `ValhallMIR.h` | `include/valhall/ValhallMIR.h` | Valhall Machine IR in `namespace mali` (`MachineOperand`, `MachineInstr`, `ValhallClause`, `MachineBasicBlock`, `MachineFunction`). |
| `MaliPassFramework.h` | `include/mali/MaliPassFramework.h` | Lightweight Legacy & NewPM pass hierarchy (`Pass`, `ModulePass`, `FunctionPass`, `MachineFunctionPass`, `ImmutablePass`, `PreservedAnalyses`, `PassManager`, `AnalysisManager`, adaptors) operating on `mali::Module` / `mali::MachineFunction`. |
| `MaliMetadata.h` | `include/mali/MaliMetadata.h` | Mali subtarget (`MaliSubtarget`), module metadata (`MaliModuleMD`), function metadata (`MaliFunctionMD`), subgroup size enum. |
| `StaticPassManager.h` / `.cpp` | `include/mali/`, `src/` | `StaticPassManager` (reconstructed from `0x02417d50`): pass entry table, cached analysis slots, invalidation table, FPM/MPM lists, `run()` execution. |
| `MaliNewPMPasses.h` / `DummyModulePassNewPM.cpp` | `include/mali/`, `src/` | Custom `mali::Mali` NewPM passes and `DummyModulePass::runOnModule()` 72-step pipeline. |
| `MaliLegacyPasses.h` / `.cpp` | `include/mali/`, `src/` | Custom legacy `ModulePass` / `FunctionPass` / `MachineFunctionPass` implementations. |
| `ValhallTargetMachine.h` | `include/valhall/` | `PassConfig` enum (15 shader configurations), `ValhallSubtarget`, `ValhallTargetMachine`, `ValhallPassConfig`. |
| `ValhallMachinePasses.h` / `.cpp` | `include/valhall/`, `src/` | Valhall machine passes (`ValhallDAGToDAGISel`, `ValhallFinalize`, `ValhallInstructionPatcher`, `ValhallAsmPrinter`, etc.). |
| `ValhallStaticPipelines.h` / `.cpp` | `include/valhall/`, `src/` | 20 static pipeline builders (`gen0`..`gen19`, covering r54p3 and r55p0 `tTIx`/`tKRx`/`tDRx`). |
| `CmpbeLIRPasses.h` / `.cpp` | `include/cmpbe/`, `src/` | SPIR-V parser, CMPBE LIR passes, Cross-Stage LTO, `lir2llvm`, and end-to-end driver. |
| `GlibcCompat.cpp` | `src/` | Weak `__isoc23_strtol*` shims for linking GLIBC 2.38+ prebuilt LLVM-21 static libs on GLIBC < 2.38 hosts. |
| `mali_valhall_opt.cpp` | `tools/` | Main CLI entry point (`--cpu`, `--spirv`, `--stage`, `--reference-r55p0`, `--reference-r54p3`, `--verify-all-gens`, `--emit-bisect`). |
| `llvm21_integration_test.cpp` | `tests/` | CTest verifying upstream LLVM-21 header coexistence, `llvm::Triple` / `llvm::StringRef` subtarget dispatch, all 20 static pipelines, and sample shader compilation. |

## Build & Usage

```bash
# Configure and build from repository root (uses llvm-config-21 or third_party/prebuilts/llvm-21)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target mali-valhall-opt mali-pass-bisect mali_llvm21_integration_test -j$(nproc)
ctest --test-dir build --output-on-failure

# Run
./build/mali-llvm/mali-valhall-opt --cpu tTIx.r0p0 --spirv shader.spv
./build/mali-llvm/mali-valhall-opt --verify-all-gens
```
