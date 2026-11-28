# Design Document: `mali-llvm/main.cc`

## Overview

`main.cc` is an amalgamated (~10,347 lines) single-file C++17 reconstruction of the ARM Mali Valhall GPU shader compiler pipeline (`libGLES_mali.so` r54p3-00eac0). It provides a complete end-to-end SPIR-V 1.5 → CMPBE Linear IR (LIR) → Cross-Stage LTO → `lir2llvm` → `MaliScalarizer` → `DummyModulePass` (NewPM) → Valhall Backend → Clause-Scheduled 64-bit Valhall ISA machine code pipeline.

The file supports both standalone builds (`-DUSE_SYSTEM_LLVM=1` uses real LLVM 15 headers; otherwise it provides a full standalone C++17 compatibility layer) and is structured as a series of logical "files" embedded in comments.

---

## Architecture & Pipeline Flow

```
SPIR-V Binary (Vertex + Fragment)
        ↓
[SPIR_Parser::parse]  (reconstructed from 0x01df4d00)
        ↓
CMPBE LIR (Linear IR) — nodes, symbols, basic blocks
        ↓
LIR Optimization Passes (mem2reg, simplify_nodes, DCE, etc.)
        ↓
Cross-Stage LTO (Vertex ↔ Fragment pair analysis)
        ↓
lir2llvm (LIR → LLVM IR Module)
        ↓
MaliScalarizer (vector scalarization)
        ↓
DummyModulePass (NewPM — 72-step pipeline)
        ↓
Valhall StaticPassManager (Legacy PM — 115-127 passes per gen)
        ↓
Valhall Machine IR (MIR) — clauses, scoreboard slots, modifiers
        ↓
ValhallFinalize (clause scheduling + dependency analysis)
        ↓
ValhallAsmPrinter (64-bit machine word encoding)
```

---

## File Structure (Logical Components)

| Component | Lines | Description |
|---|---|---|
| `LLVMCompat.h` | 1–1106 | Standalone LLVM 15 compatibility layer: `StringRef`, `Triple`, `Type`, `LLVMContext`, `Value`, `Instruction`, `BasicBlock`, `MachineOperand`, `MachineInstr`, `MachineBasicBlock`, `MachineFunction`, `Module`, `Pass` hierarchy (Legacy + NewPM), `PassManager`, adaptors. |
| `MaliMetadata.h` | 1109–1221 | Mali subtarget (`MaliSubtarget`), module metadata (`MaliModuleMD`), function metadata (`MaliFunctionMD`), subgroup size enum. |
| `StaticPassManager.h` | 1223–1359 | `StaticPassManager` (reconstructed from 0x02417d50): pass entry table, cached analysis slots, invalidation table, FPM/MPM lists, `run()` execution. |
| `MaliNewPMPasses.h` | 1361–1780 | 40 custom `llvm::Mali` NewPM passes (`MaliTexCombineAnalysis`, `MaliScalarizer`, `MaliIC`, `MaliPilotShader`, `ValhallSIMDConv`, etc.) + standard LLVM passes (`DCEPass`, `GVNPass`, `SimplifyCFGPass`, etc.). |
| `MaliLegacyPasses.h` | 1782–1969 | 16 custom legacy `ModulePass` / `FunctionPass` / `MachineFunctionPass` implementations (`DummyModulePass`, `MaliVectElemConstPropLegacy`, `MaliSinkEOSIntrinsicsLegacy`, `MaliCodeGenPrepareLegacy`, etc.). |
| `ValhallMachinePasses.h` | 1971–2421 | 43 custom `llvm::Valhall` machine-level passes (`ValhallDAGToDAGISel`, `ValhallFinalize`, `ValhallInstructionPatcher`, `ValhallAsmPrinter`, etc.) + factory functions. |
| `ValhallTargetMachine.h` | 2423–2512 | `PassConfig` enum (15 shader configurations), `ValhallSubtarget`, `ValhallTargetMachine`, `ValhallPassConfig`. |
| `ValhallStaticPipelines.h` | 2514–2550 | 18 static pipeline builders (`gen0`..`gen17`) mapped by (subtarget, pass config) via `DispatchTable[8][15]`. Each builder defines 115–127 `RawPassSpec` entries. |
| `CmpbeLIRPasses.h` | 2552–2919 | CMPBE shader compiler backend: SPIR-V constants/opcodes (`spv` namespace), LIR data structures (`cmpbe_op`, `cmpbe_symbol`, `cmpbe_node`, `cmpbe_lir_bb`, `cmpbe_lir_module`), shader context (`cmpbe_shader_context`), LTO context, pass descriptors (`cmpbep_pass_desc`), pass tables (`GLES_Early_Table`, `SPIRV_Early_Table`, `GLES_Late_Table`, `SPIRV_Late_Table`). |
| `StaticPassManager.cpp` | 2921–3119 | Implementation of `MaliAnalysisResolver`, `MaliFunctionPassManager`, `MaliModulePassManager`, `StaticPassManager` methods (`run`, `recordCachedAnalysis`, `invalidateAnalyses`, etc.). |
| `DummyModulePassNewPM.cpp` | 3121–4776 | Real NewPM pass implementations (`DeadArgumentEliminationPass`, `DCEPass`, `ADCEPass`, `GVNPass`, `SimplifyCFGPass`, `MaliIC`, `MaliScalarizer`, `MaliPilotShader`, etc.) + `DummyModulePass::runOnModule()` which constructs the full 72-step `ModulePassManager` / `FunctionPassManager` / `LoopPassManager` pipeline. |
| `MaliLegacyPasses.cpp` | 4778–5186 | Legacy pass implementations (`MaliVectElemConstPropLegacy`, `MaliSinkEOSIntrinsicsLegacy`, `MaliFunctionOrderLegacy`, `MaliCodeGenPrepareLegacy`, `MaliFeaturePresenceLegacy`, `MaliGlobalVarAllocLegacy`, `MaliTextureSkipLegacy`, `MaliOptimizeSubgroupLegacy`, `MaliHWIssues*Legacy`, `MaliVectorTransformLegacy`, `MaliRemoveKillFlag`, `MaliPreRegAlloc`, `MaliFIElimination`, `MaliVRegLiveOverLoops`). |
| `ValhallMachinePasses.cpp` | 5188–6050 | Valhall machine pass implementations (`ValhallTexLoweringLegacy`, `ValhallPreISelLegacy`, `ValhallDAGToDAGISel` — full ISel lowering, `ValhallMachineOptimizeNode`, `ValhallAllocateFAU`, `ValhallGlobalOutputModifiers`, `ValhallPeepholeOptimizer`, `ValhallInstructionPatcher` — VReg→Phys mapping, `ValhallFinalize` — clause scheduling, `ValhallAsmPrinter` — 64-bit encoding). |
| `ValhallStaticPipelines.cpp` | 6052–8720 | 18 `gen*()` functions (each 8,000–9,000 bytes) defining `RawPassSpec` arrays and calling `populateFromSpec()` to build `StaticPassManager` instances. Includes `DispatchTable` and `getSelectedGenBuilderName()`. |
| `CmpbeLIRPasses.cpp` | 8722–10172 | CMPBE LIR pass implementations (`mem2reg`, `simplify_nodes`, `split_vector_combine`, `remove_dead_code`, `spirv_inline_blend_shader`, `spirv_addr_alloc`, `lir2llvm`, `populateLLVMModuleFromLIR`, `mapStageToPassConfig`, `cmpbep_bfr_run_llvm_backend`, `cmpbe_compile_gles_shader`, `cmpbep_lto_vertex_fragment_pair`, `cmpbep_lto_full_pipeline`, `cmpbe_v2_compile_multiple_shaders`, `printShaderStageE2EReport`). |
| `mali_valhall_opt.cpp` | 10174–10347 | Main entry point (`main()`): parses `--cpu`, `--spirv`, `--verify-all-gens`; constructs `vert_ctx` and `frag_ctx`; runs `cmpbe_v2_compile_multiple_shaders()`; prints end-to-end reports; verifies all 18 pipeline builders when `--verify-all-gens` is set. |

---

## Key Design Patterns

### 1. Amalgamated Single-File Build
All headers and source files are concatenated into one `.cpp` file with embedded file-boundary comments (`// FILE: ...`). This allows standalone compilation without a complex build system.

### 2. Dual LLVM Mode
The file uses `#if defined(USE_SYSTEM_LLVM) && __has_include(<llvm/IR/Module.h>)` to either include real LLVM 15 headers or fall back to a complete standalone C++17 compatibility layer (`namespace llvm { ... }`).

### 3. Reverse-Engineered Pass Hierarchy
Every pass class and method is reconstructed from `libGLES_mali.so` binary addresses (e.g., `0x024ae970` for `MaliScalarizer`, `0x01e6bc10` for `ValhallFinalize`). The file includes original binary sizes (`sz=...`) and vtable slot references.

### 4. Static Pipeline Dispatch
The `ValhallStaticPipelines.h` defines 18 pipeline generators (`gen0`..`gen17`) mapped by an 8×15 `DispatchTable` indexed by `(subtarget_index, pass_config)`. Each generator defines 115–127 `RawPassSpec` entries that populate a `StaticPassManager`.

### 5. CMPBE LIR (Linear IR)
A custom intermediate representation (`cmpbe_op`, `cmpbe_node`, `cmpbe_lir_bb`, `cmpbe_lir_module`) is used between SPIR-V parsing and LLVM IR generation. It supports basic optimization passes (`mem2reg`, `simplify_nodes`, `remove_dead_code`) and cross-stage LTO.

---

## Key Data Structures

- **`llvm::StringRef`** — lightweight string reference (standalone or real LLVM).
- **`llvm::Type`** — scalar, vector, pointer, struct types with `TypeID` enum.
- **`llvm::Value`** — base SSA value with `Name`, `VTy`, metadata (`AttachedMD`), user tracking (`Users`), constant/undef flags.
- **`llvm::Instruction`** — opcode, operands, metadata tags (`FastMathContract`, `NoSignedWrap`, `CmpPredicate`, `ShuffleMask`, `ByteOffset`), `print()`.
- **`llvm::BasicBlock`** — instruction list (`InstList`), terminator, predecessors/successors.
- **`llvm::MachineOperand`** — register (`MO_Register`), immediate (`MO_Immediate`), FP immediate (`MO_FPImmediate`), FAU (`MO_FAU`), frame index (`MO_FrameIndex`), metadata (`MO_Metadata`). Includes modifier flags (`NegMod`, `AbsMod`, `WidenMod`).
- **`llvm::MachineInstr`** — opcode (`uint32_t`), mnemonic, operands, modifier bits, clamp/update mode, dependency slot, wait mask, clause ID, encoded 64-bit word.
- **`ValhallClause`** — clause grouping for Valhall hardware scheduling (`ClauseID`, `ClauseType`, `WaitMask`, `DepSlot`, `Instructions`).
- **`MachineBasicBlock`** — machine-level basic block with `Clauses`, `Successors`, `Predecessors`, `LiveIns`.
- **`MachineFunction`** — links to `Function*`, blocks, virtual register counter, FAU slots, stack size, emitted binary words/assembly lines.
- **`cmpbe_op`** — LIR operation enum (`NOP`, `CONST_FLOAT`, `FADD`, `FMUL`, `TEX_2D`, `ST_ATTR`, `RET`, etc.).
- **`cmpbe_node`** — LIR node (`id`, `op`, `name`, `args`, `const_floats`, `swizzle`, `sym_id`, `byte_offset`, `use_count`, `erased`).
- **`cmpbe_lir_module`** — LIR module (`entry_name`, `symbols`, `blocks`, `next_node_id`, `findSymbol`, `findNode`, `recomputeUseCounts`).
- **`cmpbe_shader_context`** — shader compilation context (`shader_name`, `language`, `stage`, `cpu_name`, `opt_level`, `spirv_words`, `lir`, `llvm_ctx`, `llvm_module`, execution logs, `selected_gen_pipeline`).

---

## Key Functions & Entry Points

- **`main()`** (`main.cc` L10237) — Parses CLI args (`--cpu`, `--spirv`, `--verify-all-gens`), constructs vertex/fragment shader contexts, runs `cmpbe_v2_compile_multiple_shaders()`, prints E2E reports.
- **`cmpbe_v2_compile_multiple_shaders()`** — Multi-shader pipeline entry point; runs early LIR passes, cross-stage LTO (`cmpbep_lto_vertex_fragment_pair` / `cmpbep_lto_full_pipeline`), and late compilation (`do_single_part2_compilation`).
- **`spirv_compile_shader()`** — SPIR-V parser (`OpCapability`, `OpEntryPoint`, `OpName`, `OpDecorate`, `OpVariable`, `OpConstant`, `OpLoad`, `OpStore`, `OpFMul`, `OpFAdd`, `OpImageSampleImplicitLod`, `OpVectorShuffle`, `OpExtInst`, `OpReturn`).
- **`lir2llvm()`** — Converts `cmpbe_lir_module` to `llvm::Module` (`populateLLVMModuleFromLIR`).
- **`DummyModulePass::runOnModule()`** — Constructs and executes the full 72-step NewPM pipeline (`ModulePassManager` with nested `FunctionPassManager` and `LoopPassManager` instances).
- **`StaticPassManager::run()`** — Executes the legacy pass pipeline (`MPM_0` with nested `FPM_0`, `FPM_1`, `FPM_2`, `LPM_0`, `LPM_1a`, `LPM_1b`, `LPM_2`, etc.).
- **`ValhallDAGToDAGISel::runOnMachineFunction()`** — Full ISel lowering from LLVM IR `Instruction` to `MachineInstr` (vector extract/insert, binary ops, casts, compares, selects, intrinsics, message-passing instructions, terminators).
- **`ValhallFinalize::runOnMachineFunction()`** — Clause scheduling: groups instructions into `ValhallClause` objects with dependency slots (`.slot0`/`.slot1`) and wait masks (`.wait(slot0)`).
- **`encodeValhallMachineWord()`** — Encodes a `MachineInstr` into a 64-bit Valhall ISA word (`WaitAndSlot`, `OpcodeBits`, `Dst`, `Src2`, `Src1`, `Src0`, `Mod`).

---

## Build & Usage

```bash
# Standalone build (no system LLVM required)
g++ -std=c++17 -O2 -Wall -Wextra mali_valhall_llvm_passes.cpp -o mali-valhall-opt

# With real LLVM 15
g++ -std=c++17 -O2 -Wall -Wextra -DUSE_SYSTEM_LLVM=1 mali_valhall_llvm_passes.cpp -o mali-valhall-opt $(llvm-config --cxxflags --ldflags --libs core ir passes codegen)

# Run
./mali-valhall-opt --cpu tTUx.r0p0 --spirv shader.spv
./mali-valhall-opt --verify-all-gens
```

---

## Reverse-Engineering Notes

- Every pass class references its original binary address in `libGLES_mali.so` (e.g., `0x024ae970` for `MaliScalarizer`).
- Size annotations (`sz=...`) indicate reconstructed function sizes from binary analysis.
- The `DummyModulePass` (`0x01f59110`) acts as a bridge between the legacy `ModulePass` interface and the modern `NewPM` (`PassInfoMixin`, `PassConcept`, `PassModel`) pipeline.
- The `StaticPassManager` (`0x02417d50`) manages 131 passes across 18 pipeline configurations (`gen0`..`gen17`) mapped by `(subtarget, shader_stage)`.
- `cmpbep_pass_table_entry` defines predicate functions (`pred`) and minimum optimization levels (`min_opt_level`) for conditional LIR pass execution.
