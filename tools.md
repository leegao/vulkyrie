# `tools.md` — Build Rules & CLI Tools

Comprehensive reference for every **build rule** and **command-line tool** in this
repository (the clean-room ARM Mali Valhall SPIR-V → Valhall-ISA compiler).

> **Scope note:** the `oracles/` directory is a **separate git project** (see
> `.gitmodules`) and is intentionally **excluded** from this document. Where an
> in-scope tool *invokes* an oracle binary, that invocation is documented only to
> the extent needed to use the in-scope tool.

---

## Table of Contents

1. [Quick Reference](#1-quick-reference)
2. [Build Rules](#2-build-rules)
   - [2.1 Top-level `CMakeLists.txt`](#21-top-level-cmakeliststxt)
   - [2.2 `mali-llvm/CMakeLists.txt`](#22-mali-llvcmakelists-txt)
   - [2.3 `build_and_diff_spirv.sh` (build orchestration)](#23-build_and_diff_spirvsh-build-orchestration)
   - [2.4 Fallback direct `g++` build](#24-fallback-direct-g-build)
   - [2.5 Build outputs & install layout](#25-build-outputs--install-layout)
   - [2.6 Build dependencies](#26-build-dependencies)
3. [CLI Tools](#3-cli-tools)
   - [3.1 `mali-valhall-opt`](#31-mali-valhall-opt)
   - [3.2 `mali-pass-bisect`](#32-mali-pass-bisect)
   - [3.3 `build_and_diff_spirv.sh`](#33-build_and_diff_spirvsh)
   - [3.4 `mali_spirv_fuzz.py`](#34-mali_spirv_fuzzpy)
   - [3.5 `mali_differential_fuzz.py`](#35-mali_differential_fuzzpy)
   - [3.6 `sweep_results/run_ied_audit.py`](#36-sweep_resultsrun_ied_auditpy)
   - [3.7 `sweep_results/run_spirv400_ied_sweep.py`](#37-sweep_resultsrun_spirv400_ied_sweeppy)
4. [Environment Variables](#4-environment-variables)
5. [Input / Output Formats](#5-input--output-formats)

---

## 1. Quick Reference

### Build

| What | Command |
| :--- | :--- |
| Configure + build everything | `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j$(nproc)` |
| Build only the clean-room compiler | `cmake -S mali-llvm -B build/mali-llvm && cmake --build build/mali-llvm` |
| Build + run a diff in one shot | `./build_and_diff_spirv.sh <shader.spv> [stage]` |
| Build only (no diff) | `./build_and_diff_spirv.sh --build-only` |

### Tools

| Tool | Type | Purpose |
| :--- | :--- | :--- |
| `mali-valhall-opt` | C++ binary | End-to-end SPIR-V → Valhall ISA compiler / disassembler |
| `mali-pass-bisect` | C++ binary | 4-layer pass-by-pass differential bisection vs. r55p0 oracle |
| `build_and_diff_spirv.sh` | Bash + embedded Python | Build + opcode-histogram diff runner |
| `mali_spirv_fuzz.py` | Python | Mali-targeted SPIR-V mutation fuzzer |
| `mali_differential_fuzz.py` | Python | Differential fuzzing campaign runner |
| `sweep_results/run_ied_audit.py` | Python | Instruction-Edit-Distance (IED) audit over sweep JSON |
| `sweep_results/run_spirv400_ied_sweep.py` | Python | 400-shader real-world IED sweep (extracts `spirv.tar.xz`) |

---

## 2. Build Rules

The project uses **CMake ≥ 3.16** (C++17, C99). There is **no top-level
`Makefile`** in the current tree (the docs reference one, but only the CMake path
exists). The `oracles/` subdirectory is added by the top-level CMake but is a
separate project.

### 2.1 Top-level `CMakeLists.txt`

`project(mali_valhall_compiler LANGUAGES C CXX)` — C++17 required, extensions off.

**Vulkan header discovery** (in order):

1. System headers via `find_path(VULKAN_INCLUDE_DIR NAMES vulkan/vulkan.h)`.
2. Bundled `third_party/vulkan/include/vulkan/vulkan.h`.
3. Otherwise `FATAL_ERROR`.

**LLVM-21 discovery** (in order):

1. If `llvm-config-21` is on `PATH`:
   - `--includedir` → include dir.
   - `--link-static --libfiles` → static libs wrapped in `-Wl,--start-group … --end-group`.
   - Fallback: `--libdir` + `-lLLVM`.
2. Otherwise use the CMake cache variable **`-DLLVM21_DIR=…`** if set, else probe
   `third_party/prebuilts/llvm-21` (or `-DLLVM21_DIR=…`). Static libs are globbed
   from `${LLVM21_DIR}/lib/*.a`.
   - If LLVM-21 headers or static libs are missing, configuration fails with a
     `FATAL_ERROR`.

**Subdirectories:** `add_subdirectory(mali-llvm)` and `add_subdirectory(oracles)`.

### 2.2 `mali-llvm/CMakeLists.txt`

`project(mali-llvm LANGUAGES CXX)`, C++17.

**Include directories:** `include/`, `include/mali`, `include/valhall`,
`include/cmpbe`, plus `${LLVM21_INC_DIR}` as a `SYSTEM` include directory.

**Target `mali_llvm_core`** (static library) — sources:

```
src/CmpbeLIRPasses.cpp
src/DummyModulePassNewPM.cpp
src/MaliLegacyPasses.cpp
src/StaticPassManager.cpp
src/ValhallMachinePasses.cpp
src/ValhallStaticPipelines.cpp
```

- Compile options: `-Wall -Wextra -O2`.
- Unconditionally links real LLVM-21 (`${LLVM21_LINK_LIBS}` + `mali_glibc_compat` + `${LLVM21_SYS_LIBS}`), using `third_party/prebuilts/llvm-21` (or host `llvm-config-21`).

**Target `mali-valhall-opt`** (the main compiler) — source `tools/mali_valhall_opt.cpp`, links `mali_llvm_core`.

**Target `mali-pass-bisect`** — source `tools/mali_pass_bisect.cpp`,
compiled `-Wall -Wextra -O2`.

**Target `mali_llvm21_integration_test`** (CTest) — source `tests/llvm21_integration_test.cpp`, links `mali_llvm_core`.

**Install:** both binaries → `bin/`; headers → `include/mali-llvm/`.

### 2.3 `build_and_diff_spirv.sh` (build orchestration)

Two identical copies exist: repo root `./build_and_diff_spirv.sh` and
`mali-llvm/build_and_diff_spirv.sh`. The script:

1. Locates the source root (`CMakeLists.txt` + `src/`) from several candidate
   locations.
2. Rebuilds `mali-valhall-opt` (and `mali-pass-bisect`) **only if** missing or
   stale (`src/ValhallMachinePasses.cpp` newer than the binary), or always when
   `--build-only` is passed:
   - Preferred: `cmake -S <root> -B <root>/build -DCMAKE_BUILD_TYPE=Release`
     then `cmake --build … -j$(nproc)`, copying binaries next to the root.
   - Fallback: `make -C <root>` if a `Makefile` exists.
   - Last resort: direct `g++` (see §2.4).
3. Optionally builds the oracles via `oracles/Makefile` (out of scope).
4. Runs the diff (see §3.3).

### 2.4 Fallback direct `g++` build

Used when neither CMake nor a Makefile is available:

```bash
g++ -O2 -std=c++17 -Wall -Wextra \
  -I<root>/include -I<root>/include/mali -I<root>/include/valhall -I<root>/include/cmpbe \
  -isystem <repo>/third_party/prebuilts/llvm-21/include \
  <root>/src/*.cpp <root>/tools/mali_valhall_opt.cpp \
  -Wl,--start-group <repo>/third_party/prebuilts/llvm-21/lib/*.a -Wl,--end-group \
  -ldl -lpthread -lm -o <root>/mali-valhall-opt

# Bisection tool (standalone, no LLVM needed):
g++ -O2 -std=c++17 -Wall <root>/tools/mali_pass_bisect.cpp -o <root>/mali-pass-bisect
```

### 2.5 Build outputs & install layout

| Artifact | Location (build tree) | Copied to (repo) |
| :--- | :--- | :--- |
| `mali-valhall-opt` | `build/mali-llvm/mali-valhall-opt` | `mali-llvm/mali-valhall-opt` |
| `mali-pass-bisect` | `build/mali-llvm/mali-pass-bisect` | `mali-llvm/mali-pass-bisect` |
| CMake cache | `build/CMakeCache.txt` | — |

`build/`, `third_party/prebuilts/llvm-21/`, `third_party/vulkan/`, `docs/*.md`,
and `sweep_results/` are git-ignored.

### 2.6 Build dependencies

| Dependency | Required? | Notes |
| :--- | :--- | :--- |
| CMake ≥ 3.16 | Yes (primary) | C++17 / C99 |
| C++17 compiler (g++/clang++) | Yes | `-Wall -Wextra -O2` |
| `pthread` | Yes | linked by `mali-valhall-opt` |
| Vulkan headers | Yes | system or `third_party/vulkan/include` |
| LLVM-21 | Yes (unconditional) | `llvm-config-21` or `-DLLVM21_DIR=…` / `third_party/prebuilts/llvm-21` |
| Python 3 | For fuzz/diff/sweep tools | stdlib only |
| `oracles/` submodule | For oracle-based diff/fuzz/bisect | separate git project |

---

## 3. CLI Tools

### 3.1 `mali-valhall-opt`

The end-to-end compiler. Pipeline:
`SPIR_Parser → CMPBE LIR → Cross-Stage LTO → lir2llvm → MaliScalarizer →
DummyModulePass (NewPM) → Valhall StaticPassManager → Clause-Scheduled 64-bit
Valhall ISA`.

**Source:** `mali-llvm/tools/mali_valhall_opt.cpp` · **Binary:** `mali-valhall-opt`

#### Flags

| Flag | Argument | Default | Meaning |
| :--- | :--- | :--- | :--- |
| `--spirv`, `--compile-spirv` | `<file.spv>` | *(none)* | Compile this SPIR-V binary. If omitted, compiles built-in sample vertex + fragment shaders. |
| `--stage` | `<stage>` | `fragment` | Shader stage (see table below). |
| `--cpu` | `<cpu>` | `tTIx.r0p0` | Target CPU/subtarget string. Setting this marks the CPU as explicit. |
| `--reference-r55p0` | — | *(on)* | Target the r55p0-00rel0 reference (default). |
| `--reference-r54p3` | — | — | Target the r54p3-00eac0 reference; if `--cpu` was not given explicitly, switches CPU to `tTUx.r0p0`. |
| `--verify-all-gens` | — | off | After compiling, instantiate and run all 20 static pipeline builders (`gen0`…`gen19`) and print a pass-count table. |
| `--emit-bisect` | — | off | Emit `[BISECT:*]` instrumentation lines (consumed by `mali-pass-bisect`). |

**`--stage` accepted values** (anything else → `fragment`):

`vertex`/`vert`, `tessellation_control`/`tesc`/`tcs`,
`tessellation_evaluation`/`tese`/`tes`, `geometry`/`geom`, `compute`/`comp`.

#### Environment variables

None read directly. (CPU selection is via `--cpu`; reference selection via flags.)

#### Inputs

- A SPIR-V 1.x binary (`.spv`). Must be ≥ 20 bytes and a multiple of 4 bytes,
  otherwise the tool errors out.

#### Outputs

A human-readable end-to-end report on **stdout** with sections:

- `[A]` Input SPIR-V disassembly + word/byte/LIR-block counts.
- `[B]` CMPBE LIR & Cross-Stage LTO summary (blocks, `.rodata` tables, pass counts, active/erased nodes).
- `[C]` Vector LLVM IR after `lir2llvm` (before `MaliScalarizer`).
- `[D]` Scalarized LLVM IR after `MaliScalarizer`.
- `[E]` Optimized LLVM IR after `DummyModulePass` (NewPM).
- `[F]` Emitted Valhall clause-scheduled assembly + 64-bit machine words
  (word/byte count, physical regs, reg mode, FAU slots).

With `--verify-all-gens`, an extra `[2]` table lists each `gen*` builder with
CPU, pass count, cached analyses, invalidation table size, and steps executed.

#### Exit codes

`0` success · `1` file open / invalid-size error · `rc` from
`cmpbe_v2_compile_multiple_shaders` on compile failure.

#### Examples

```bash
# Compile a fragment shader against r55p0 (default)
./mali-valhall-opt --spirv shader.spv --stage fragment --reference-r55p0

# Compile a compute shader against r54p3
./mali-valhall-opt --spirv cs.spv --stage compute --reference-r54p3

# Use a specific subtarget
./mali-valhall-opt --cpu tKRx --spirv fs.spv --stage frag

# Verify all 20 pipeline builders
./mali-valhall-opt --verify-all-gens

# Emit bisection instrumentation
./mali-valhall-opt --spirv shader.spv --stage frag --reference-r55p0 --emit-bisect
```

---

### 3.2 `mali-pass-bisect`

4-layer pass-by-pass differential bisection driver. Runs the clean-room compiler
(`--emit-bisect`) and the r55p0 oracle (`--emit bisect`) on the same SPIR-V and
prints a side-by-side comparison of LIR, LLVM-IR (NewPM), Valhall MIR, and final
OBJC ISA.

**Source:** `mali-llvm/tools/mali_pass_bisect.cpp` · **Binary:** `mali-pass-bisect`

#### Flags

| Flag | Argument | Default | Meaning |
| :--- | :--- | :--- | :--- |
| `--spirv`, `-s` | `<file.spv>` | — | SPIR-V shader to bisect. A bare positional argument is also accepted. |
| `--stage` | `<stage>` | `fragment` | `frag`→fragment, `vert`→vertex, `comp`→compute (anything else passes through). |
| `--opt-bin` | `<path>` | `./mali-valhall-opt` | Path to the clean-room compiler. |
| `--r55-bin` | `<path>` | auto-detected | Path to `mali_r55p0_pass_runner` (searches `./`, `../oracles/`, and a container path). |

#### Environment variables

None. (The r55 oracle binary itself may read `MALI_R55P0_SO`, but that belongs to
`oracles/`.)

#### Inputs

A SPIR-V file plus the two binaries above.

#### Outputs

A `4-LAYER PASS-BY-PASS DIFFERENTIAL BISECTION REPORT` on stdout:

- **Layer 1** — CMPBE LIR pass pipeline (r55p0 vs vm node counts).
- **Layer 2** — `lir2llvm` & DummyModulePass (NewPM) instruction counts + exit histograms.
- **Layer 3** — Valhall MIR pass pipeline with per-pass deltas, **First Diverging Pass (FDP)** and **Largest Drift Pass**.
- **Layer 4** — Final OBJC/MBS2 ISA summary (clauses, instrs, bytes, net delta, opcode histograms).

#### Exit codes

`0` (prints usage and returns `0` if no SPIR-V given).

#### Examples

```bash
./mali-pass-bisect --spirv shader.spv --stage frag \
  --opt-bin ./mali-valhall-opt --r55-bin ./oracles/mali_r55p0_pass_runner

# Positional form
./mali-pass-bisect shader.spv comp
```

---

### 3.3 `build_and_diff_spirv.sh`

Builds the compiler (and oracles when present) then runs a side-by-side
instruction & opcode-histogram diff on a SPIR-V file or a directory of them.

**Locations:** repo root and `mali-llvm/` (identical).

#### Modes

| Invocation | Behavior |
| :--- | :--- |
| `./build_and_diff_spirv.sh <shader.spv> [vertex\|fragment\|compute\|auto]` | Build, then diff one shader (`auto` detects stage from `OpEntryPoint`). |
| `./build_and_diff_spirv.sh --dir <spirv_directory>` | Diff every `*.spv` in a directory; prints per-shader counts + totals (exact matches / within ±5). |
| `./build_and_diff_spirv.sh --bisect <shader.spv> [stage]` | Build, then exec `mali-pass-bisect` on the shader. |
| `./build_and_diff_spirv.sh --build-only` | Build only, then exit. |

#### Environment variables

None required. Uses `nproc` (fallback `4`) for parallelism.

#### Inputs / Outputs

- **Input:** one `.spv` file or a directory of `.spv` files.
- **Output:** stdout report — per-shader instruction counts for the r55p0 oracle,
  `mali-valhall-opt --reference-r55p0`, and `--reference-r54p3`; an opcode-root
  histogram comparison; and a side-by-side disassembly (first 45 instructions).
  In `--dir` mode, a summary table with exact-match and ±5 counts.

#### Examples

```bash
./build_and_diff_spirv.sh shaders/samples/edge_frag_mrt_3rt.spv auto
./build_and_diff_spirv.sh --dir shaders/samples
./build_and_diff_spirv.sh --bisect shader.spv frag
./build_and_diff_spirv.sh --build-only
```

---

### 3.4 `mali_spirv_fuzz.py`

Mali-targeted SPIR-V mutation fuzzer (a `spirv-fuzz`-style pass engine). Applies
five Mali-specific mutation passes and writes a mutated `.spv`.

**Source:** `mali-llvm/tools/mali_spirv_fuzz.py`

#### Positional arguments

| Arg | Required | Default | Meaning |
| :--- | :--- | :--- | :--- |
| `<input.spv>` | Yes | — | Seed SPIR-V module. |
| `<output.spv>` | Yes | — | Destination for the mutated module. |
| `[seed]` | No | `1337` | RNG seed (integer). |

#### Mutation passes (applied in order)

1. `fau_pressure` — stresses Valhall FAU table (64-slot) allocation.
2. `warp_convergence` — injects `OpControlBarrier` / `OpMemoryBarrier`.
3. `quad_derivatives` — injects `OpDPdx`/`OpDPdy`/`OpFwidth`/coarse/fine.
4. `packed_fp16` — injects 16-bit packed float ops + `RelaxedPrecision`.
5. `dead_blocks` — injects dead blocks/branches/unrolled loops.

#### Environment variables

None.

#### Inputs / Outputs

- **Input:** a valid SPIR-V binary.
- **Output:** mutated SPIR-V binary at `<output.spv>`; prints the count and list
  of applied transformations to stdout.

#### Example

```bash
python3 mali-llvm/tools/mali_spirv_fuzz.py seed.spv mutant.spv 10000
```

---

### 3.5 `mali_differential_fuzz.py`

Automated differential fuzzing campaign runner. Mutates seeds with
`mali_spirv_fuzz.py`, runs the r55p0 oracle (and optionally the r54p3 oracle) and
the clean-room compiler, and detects crashes / hangs / instruction-count drift.

**Source:** `mali-llvm/tools/mali_differential_fuzz.py`

#### Flags (argparse)

| Flag | Default | Meaning |
| :--- | :--- | :--- |
| `--seeds <dir>` | `shaders/samples/` | Directory of seed `*.spv` files. |
| `--output <dir>` | `/tmp/fuzz_campaign` | Output dir for mutants, `crashes/`, and `diffs/`. |
| `--iterations <N>` | `50` | Number of fuzzing iterations. |
| `--check-r54` | off | Also run the r54p3 ARM64 oracle under QEMU. |

#### Environment variables

None read directly. Resolves default binary paths relative to the repo:
`oracles/mali_r55p0_pass_runner`, `oracles/mali_r54p3_arm64_runner`,
`mali-llvm/mali-valhall-opt`.

#### Inputs / Outputs

- **Input:** seed `.spv` files in `--seeds`.
- **Output:** campaign log on stdout; artifacts under `--output`
  (`mutant_*.spv`, `crashes/`, `diffs/`). Each iteration uses a 15 s timeout
  (20 s for r54p3).

#### Example

```bash
python3 mali-llvm/tools/mali_differential_fuzz.py \
  --seeds shaders/samples --output /tmp/fuzz_campaign --iterations 100 --check-r54
```

---

### 3.6 `sweep_results/run_ied_audit.py`

Computes structured **Instruction Edit Distance (IED = Op-ED + Field-ED)** across
two sweep JSON files (default: the 129-shader `corpus_synth` set + the 31-shader
targeted set = 160 DDK-compiling shaders) and prints aggregate diagnostics.

**Source:** `sweep_results/run_ied_audit.py`

#### Positional arguments

| Arg | Default | Meaning |
| :--- | :--- | :--- |
| `[cs_file]` | `corpus_synth_sweep_r2.json` | Corpus-synth sweep JSON (129 shaders). |
| `[t40_file]` | `sweep_after_r2.json` | Targeted sweep JSON (31 shaders). |
| `[out_json]` | *(none)* | If given, writes the per-shader IED report JSON here. |

> JSON inputs are resolved under a hard-coded `INTER` path
> (`…/artifacts/file_generation/ttl=63d/intermediate`). Edit `INTER` at the top
> of the file to point at your own sweep directory.

#### Environment variables

None.

#### Inputs / Outputs

- **Input:** two sweep JSON files containing `ddk_insts` / `vm_insts` arrays.
- **Output:** stdout IED summary (total/mean IED, zero-IED counts, top opcode
  substitutions/deletions/insertions, top field mismatches) and an optional JSON
  report.

#### Example

```bash
cd sweep_results
python3 run_ied_audit.py corpus_synth_sweep_r2.json sweep_after_r2.json ied_report.json
```

---

### 3.7 `sweep_results/run_spirv400_ied_sweep.py`

Extracts 400 random SPIR-V shaders (seed 42) from `spirv.tar.xz`, runs the r54p3
DDK oracle vs. the unfaked `mali-valhall-opt --reference-r54p3`, and computes an
IED sweep in parallel. Reuses already-extracted shaders if present.

**Source:** `sweep_results/run_spirv400_ied_sweep.py`

#### Arguments

None (all paths are hard-coded at the top of the file: `ROOT`, `TAR_PATH`,
`EXTRACT_DIR`, `RUNNER`, `DDK_SO`, `VM_OPT`). Edit those constants to relocate.

#### Environment variables

- Sets **`MALI_DDK_LIB`** (to `DDK_SO`) in the child environment for the r54p3
  runner. (The runner is part of `oracles/`.)

#### Inputs / Outputs

- **Input:** `spirv.tar.xz` (400 sampled `.spv` members).
- **Output:** stdout sweep summary (DDK-compiled counts, total/mean/median IED,
  mean/median similarity, top substitutions/deletions/insertions/field
  mismatches) plus `spirv_400_ied_summary.json` and `spirv_400_samples.json`
  under `INTER`.

#### Example

```bash
cd sweep_results
python3 run_spirv400_ied_sweep.py
```

---

## 4. Environment Variables

| Variable | Read / set by | Purpose |
| :--- | :--- | :--- |
| `LLVM21_DIR` | CMake (`-DLLVM21_DIR=…`) | Path to a pinned LLVM-21 install for the oracles build. |
| `MALI_DDK_LIB` | set by `run_spirv400_ied_sweep.py` | Path to `libGLES_mali.so` for the r54p3 oracle runner. |
| `MALI_R55P0_SO`, `LIBGLES_MALI_SO` | `oracles/` runners (**out of scope**) | Override oracle `.so` paths. |
| `MALI_DDK_SO` | `oracles/` standalone CMake (**out of scope**) | DDK `.so` for the r54p3 AOT oracle. |

No in-scope C++ tool reads environment variables; all configuration is via flags.

---

## 5. Input / Output Formats

### SPIR-V input
- Little-endian SPIR-V binary, magic `0x07230203`, size ≥ 20 bytes and a multiple
  of 4. Stage is taken from `--stage`, or auto-detected from `OpEntryPoint`'s
  execution model (0=vertex, 1=tess control, 2=tess eval, 3=geometry,
  4=fragment, 5=compute).

### `mali-valhall-opt` ISA output (parsed by the diff/fuzz tools)
- One instruction per line of the form `/* 0x<16-hex-word>*/ <MNEMONIC> <operands>`.
- The opcode "root" is the mnemonic prefix before the first `.`.

### Oracle ISA output (parsed from `oracles/` runners)
- One instruction per line: `<idx> [0x<addr>] <16-hex-word> <MNEMONIC> <operands>`.

### Sweep JSON
- Arrays of instruction dicts (`hex`, `mnem`, `ops`, `root`) plus per-shader
  metadata (`name`, `stage`, `ddk_count`, `vm_count`, `delta`, `ied`, …).

### IED metric (`run_ied_audit.py`)
- `IED = Op-ED + Field-ED`.
- **Op-ED**: 1.0 per opcode substitution/insertion/deletion (DP alignment).
- **Field-ED**: 0.25 per differing field (`type`, `mode`, `slot`, `flow`) on a
  matched opcode.
- `sim_pct = max(0, 1 − IED / max(m, n)) × 100`.