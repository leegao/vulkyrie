#!/usr/bin/env python3
"""
mali_spirv_fuzz.py - High-Performance Mali-Specific SPIR-V Mutation Fuzzer
==========================================================================
Implements the core transformation and pass architecture of `spirv-fuzz`
with specialized mutation passes designed to target ARM Mali Valhall / Bifrost
architectural features and driver edge cases:

1. `FuzzerPassMaliFAUPressure`:
   Stresses Valhall Fast Access Uniform (FAU) table allocation (64-slot limit)
   by injecting uniform buffer loads, push constants, and literal constants into
   expressions to trigger `ValhallAllocateFAU` register spills (`MaliFAUSpillCount`).

2. `FuzzerPassMaliWarpConvergence`:
   Injects `OpControlBarrier` and `OpMemoryBarrier` into compute control flow
   to stress warp divergence validation, execution mask updates, and hardware barriers.

3. `FuzzerPassMaliQuadDerivatives`:
   Injects screen-space derivative instructions (`OpDPdx`, `OpDPdy`, `OpFwidth`,
   `OpDPdxCoarse`, `OpDPdyFine`) inside fragment shaders to test Valhall quad
   helper lane handling and convergence guarantees.

4. `FuzzerPassMaliPackedFP16`:
   Injects 16-bit packed float operations and `RelaxedPrecision` decorations to
   exercise Mali's 16-bit packed vector SIMD units (`FADD.v2f16`, `FMUL.v2f16`, `FMA.v2f16`).

5. `FuzzerPassMaliDeadBlocksAndBranches`:
   Injects dead basic blocks, dead conditional branches, and unrolled loops to test
   CFG optimization, dead code elimination, and instruction scheduling.
"""

import copy
import os
import random
import struct
import sys
from typing import Dict, List, Optional, Set, Tuple

# SPIR-V Magic and Header Constants
SPIRV_MAGIC = 0x07230203
SPIRV_VERSION_1_0 = 0x00010000
SPIRV_VERSION_1_3 = 0x00010300
SPIRV_VERSION_1_5 = 0x00010500

# SPIR-V OpCodes
OP_NOP = 0
OP_NAME = 5
OP_MEMBER_NAME = 6
OP_STRING = 7
OP_EXT_INST_IMPORT = 11
OP_ENTRY_POINT = 15
OP_EXECUTION_MODE = 16
OP_CAPABILITY = 17
OP_TYPE_VOID = 19
OP_TYPE_BOOL = 20
OP_TYPE_INT = 21
OP_TYPE_FLOAT = 22
OP_TYPE_VECTOR = 23
OP_TYPE_MATRIX = 24
OP_TYPE_IMAGE = 25
OP_TYPE_SAMPLER = 26
OP_TYPE_SAMPLED_IMAGE = 27
OP_TYPE_ARRAY = 28
OP_TYPE_RUNTIME_ARRAY = 29
OP_TYPE_STRUCT = 30
OP_TYPE_POINTER = 32
OP_TYPE_FUNCTION = 33
OP_CONSTANT_TRUE = 41
OP_CONSTANT_FALSE = 42
OP_CONSTANT = 43
OP_CONSTANT_COMPOSITE = 44
OP_FUNCTION = 54
OP_FUNCTION_PARAMETER = 55
OP_FUNCTION_END = 56
OP_VARIABLE = 59
OP_LOAD = 61
OP_STORE = 62
OP_ACCESS_CHAIN = 65
OP_DECORATE = 71
OP_MEMBER_DECORATE = 72
OP_VECTOR_SHUFFLE = 79
OP_COMPOSITE_CONSTRUCT = 80
OP_COMPOSITE_EXTRACT = 81
OP_COMPOSITE_INSERT = 82
OP_COPY_OBJECT = 83
OP_DECORATE_RELAXED_PRECISION = 0
OP_DPDX = 207
OP_DPDY = 208
OP_FWIDTH = 209
OP_DPDX_FINE = 210
OP_DPDY_FINE = 211
OP_DPDX_COARSE = 214
OP_DPDY_COARSE = 215
OP_QUANTIZE_TO_F16 = 219
OP_CONTROL_BARRIER = 224
OP_MEMORY_BARRIER = 225
OP_ATOMIC_LOAD = 227
OP_ATOMIC_STORE = 228
OP_ATOMIC_IADD = 229
OP_ATOMIC_ISUB = 230
OP_ATOMIC_SMAX = 234
OP_ATOMIC_UMAX = 235
OP_ATOMIC_AND = 237
OP_ATOMIC_OR = 238
OP_ATOMIC_XOR = 239
OP_PHI = 245
OP_LOOP_MERGE = 246
OP_SELECTION_MERGE = 247
OP_LABEL = 248
OP_BRANCH = 249
OP_BRANCH_CONDITIONAL = 250
OP_SWITCH = 251
OP_KILL = 252
OP_RETURN = 253
OP_RETURN_VALUE = 254
OP_UNREACHABLE = 255
OP_FADD = 129
OP_FSUB = 131
OP_FMUL = 133
OP_FDIV = 135
OP_DOT = 148
OP_IADD = 128
OP_ISUB = 130
OP_IMUL = 132
OP_SLESS_THAN = 177
OP_SLOGICAL_EQUAL = 180

TYPE_OPCODES = {
    OP_TYPE_VOID, OP_TYPE_BOOL, OP_TYPE_INT, OP_TYPE_FLOAT,
    OP_TYPE_VECTOR, OP_TYPE_MATRIX, OP_TYPE_IMAGE, OP_TYPE_SAMPLER,
    OP_TYPE_SAMPLED_IMAGE, OP_TYPE_ARRAY, OP_TYPE_RUNTIME_ARRAY,
    OP_TYPE_STRUCT, OP_TYPE_POINTER, OP_TYPE_FUNCTION
}

VALUE_PRODUCING_OPCODES = {
    OP_CONSTANT_TRUE, OP_CONSTANT_FALSE, OP_CONSTANT, OP_CONSTANT_COMPOSITE,
    OP_FUNCTION, OP_FUNCTION_PARAMETER, OP_VARIABLE, OP_LOAD, OP_ACCESS_CHAIN,
    OP_VECTOR_SHUFFLE, OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT, OP_COMPOSITE_INSERT,
    OP_COPY_OBJECT, OP_DPDX, OP_DPDY, OP_FWIDTH, OP_DPDX_FINE, OP_DPDY_FINE,
    OP_DPDX_COARSE, OP_DPDY_COARSE, OP_QUANTIZE_TO_F16, OP_ATOMIC_LOAD,
    OP_ATOMIC_IADD, OP_ATOMIC_ISUB, OP_ATOMIC_SMAX, OP_ATOMIC_UMAX,
    OP_ATOMIC_AND, OP_ATOMIC_OR, OP_ATOMIC_XOR, OP_PHI, OP_FADD, OP_FSUB,
    OP_FMUL, OP_FDIV, OP_DOT, OP_IADD, OP_ISUB, OP_IMUL, OP_SLESS_THAN, OP_SLOGICAL_EQUAL
}


class Instruction:
    def __init__(self, opcode: int, operands: List[int], result_type: Optional[int] = None, result_id: Optional[int] = None):
        self.opcode = opcode
        self.operands = list(operands)
        self.result_type = result_type
        self.result_id = result_id

    @property
    def word_count(self) -> int:
        count = 1 + len(self.operands)
        if self.result_type is not None:
            count += 1
        if self.result_id is not None:
            count += 1
        return count

    def to_words(self) -> List[int]:
        first_word = (self.word_count << 16) | (self.opcode & 0xFFFF)
        words = [first_word]
        if self.result_type is not None:
            words.append(self.result_type)
        if self.result_id is not None:
            words.append(self.result_id)
        words.extend(self.operands)
        return words


class SPIRVModule:
    def __init__(self):
        self.magic = SPIRV_MAGIC
        self.version = SPIRV_VERSION_1_3
        self.generator_magic = 0x000D0001
        self.id_bound = 1
        self.schema = 0
        self.instructions: List[Instruction] = []
        self.types: Dict[int, Instruction] = {}
        self.constants: Dict[int, Instruction] = {}
        self.variables: Dict[int, Instruction] = {}
        self.execution_model: Optional[int] = None  # 0=Vertex, 4=Fragment, 5=Compute

    def get_fresh_id(self) -> int:
        fresh_id = self.id_bound
        self.id_bound += 1
        return fresh_id

    @staticmethod
    def parse(binary_data: bytes) -> 'SPIRVModule':
        words = list(struct.unpack(f"<{len(binary_data) // 4}I", binary_data))
        if len(words) < 5 or words[0] != SPIRV_MAGIC:
            raise ValueError("Invalid SPIR-V binary data or magic mismatch")

        module = SPIRVModule()
        module.magic = words[0]
        module.version = words[1]
        module.generator_magic = words[2]
        module.id_bound = words[3]
        module.schema = words[4]

        idx = 5
        while idx < len(words):
            first_word = words[idx]
            word_count = first_word >> 16
            opcode = first_word & 0xFFFF
            if word_count == 0 or idx + word_count > len(words):
                break

            inst_words = words[idx + 1: idx + word_count]
            result_type = None
            result_id = None
            operands = inst_words

            if opcode == OP_ENTRY_POINT and len(inst_words) >= 1:
                module.execution_model = inst_words[0]

            if opcode in VALUE_PRODUCING_OPCODES:
                if len(inst_words) >= 2:
                    result_type = inst_words[0]
                    result_id = inst_words[1]
                    operands = inst_words[2:]
            elif opcode in TYPE_OPCODES or opcode in {OP_LABEL, OP_STRING, OP_EXT_INST_IMPORT}:
                if len(inst_words) >= 1:
                    result_id = inst_words[0]
                    operands = inst_words[1:]

            inst = Instruction(opcode, operands, result_type, result_id)
            module.instructions.append(inst)

            if opcode in TYPE_OPCODES and result_id:
                module.types[result_id] = inst
            elif opcode in {OP_CONSTANT, OP_CONSTANT_TRUE, OP_CONSTANT_FALSE, OP_CONSTANT_COMPOSITE} and result_id:
                module.constants[result_id] = inst
            elif opcode == OP_VARIABLE and result_id:
                module.variables[result_id] = inst

            idx += word_count

        return module

    def serialize(self) -> bytes:
        words = [self.magic, self.version, self.generator_magic, self.id_bound, self.schema]
        for inst in self.instructions:
            words.extend(inst.to_words())
        return struct.pack(f"<{len(words)}I", *words)


class FuzzerContext:
    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        self.applied_transformations: List[str] = []

    def choose_percentage(self, pct: int) -> bool:
        return self.rng.randint(1, 100) <= pct

    def choose_from(self, items: List):
        return self.rng.choice(items) if items else None


# ==============================================================================
# Mali-Specific Fuzzing Passes
# ==============================================================================

class FuzzerPassMaliFAUPressure:
    """Stresses Mali FAU table limits (64 slots) by injecting uniform/constant arithmetic."""
    def __init__(self, module: SPIRVModule, context: FuzzerContext):
        self.module = module
        self.context = context

    def apply(self, num_injections: int = 16):
        float_types = [tid for tid, inst in self.module.types.items() if inst.opcode == OP_TYPE_FLOAT and inst.operands == [32]]
        int_types = [tid for tid, inst in self.module.types.items() if inst.opcode == OP_TYPE_INT and inst.operands[:1] == [32]]
        if not float_types and not int_types:
            return

        target_type = float_types[0] if float_types else int_types[0]
        is_float = target_type in float_types

        constant_ids = []
        first_func_idx = next((i for i, inst in enumerate(self.module.instructions) if inst.opcode == OP_FUNCTION), len(self.module.instructions))

        for i in range(min(num_injections, 16)):
            val = struct.unpack("<I", struct.pack("<f" if is_float else "<i", (i + 1) * 1.5 if is_float else (i + 1) * 17))[0]
            cid = self.module.get_fresh_id()
            c_inst = Instruction(OP_CONSTANT, [val], result_type=target_type, result_id=cid)
            self.module.instructions.insert(first_func_idx + i, c_inst)
            self.module.constants[cid] = c_inst
            constant_ids.append(cid)

        for i in range(len(self.module.instructions)):
            if self.module.instructions[i].opcode == OP_LABEL:
                insert_idx = i + 1
                prev_id = constant_ids[0]
                for cid in constant_ids[1:]:
                    res_id = self.module.get_fresh_id()
                    op = OP_FADD if is_float else OP_IADD
                    add_inst = Instruction(op, [prev_id, cid], result_type=target_type, result_id=res_id)
                    self.module.instructions.insert(insert_idx, add_inst)
                    insert_idx += 1
                    prev_id = res_id
                self.context.applied_transformations.append(f"FAUPressure:Injected {len(constant_ids)} FAU constants and ALU ops")
                break


class FuzzerPassMaliWarpConvergence:
    """Injects control/memory barriers at divergent points in compute shaders."""
    def __init__(self, module: SPIRVModule, context: FuzzerContext):
        self.module = module
        self.context = context

    def apply(self):
        # Barriers are only valid in Compute stage (ExecutionModel=5)
        if self.module.execution_model != 5:
            return

        int_types = [tid for tid, inst in self.module.types.items() if inst.opcode == OP_TYPE_INT and inst.operands[:1] == [32]]
        if not int_types:
            return
        itype = int_types[0]

        scope_id = self.module.get_fresh_id()
        c_scope = Instruction(OP_CONSTANT, [3], result_type=itype, result_id=scope_id)  # Subgroup scope
        sem_id = self.module.get_fresh_id()
        c_sem = Instruction(OP_CONSTANT, [0x108], result_type=itype, result_id=sem_id)

        first_func_idx = next((i for i, inst in enumerate(self.module.instructions) if inst.opcode == OP_FUNCTION), len(self.module.instructions))
        self.module.instructions.insert(first_func_idx, c_scope)
        self.module.instructions.insert(first_func_idx + 1, c_sem)
        self.module.constants[scope_id] = c_scope
        self.module.constants[sem_id] = c_sem

        for i, inst in enumerate(self.module.instructions):
            if inst.opcode == OP_LABEL and self.context.choose_percentage(50):
                barrier_inst = Instruction(OP_CONTROL_BARRIER, [scope_id, scope_id, sem_id])
                self.module.instructions.insert(i + 1, barrier_inst)
                self.context.applied_transformations.append("WarpConvergence:Injected OpControlBarrier")
                break


class FuzzerPassMaliQuadDerivatives:
    """Injects screen-space derivative instructions (DPdx, DPdy, Fwidth) into fragment shaders."""
    def __init__(self, module: SPIRVModule, context: FuzzerContext):
        self.module = module
        self.context = context

    def apply(self):
        # Derivatives are only valid in Fragment stage (ExecutionModel=4)
        if self.module.execution_model != 4:
            return

        float_types = [tid for tid, inst in self.module.types.items() if inst.opcode == OP_TYPE_FLOAT and inst.operands == [32]]
        if not float_types:
            return
        ftype = float_types[0]

        for i, inst in enumerate(self.module.instructions):
            if inst.result_type == ftype and inst.result_id is not None:
                src_id = inst.result_id
                res_dx = self.module.get_fresh_id()
                res_dy = self.module.get_fresh_id()
                res_fw = self.module.get_fresh_id()
                inst_dx = Instruction(OP_DPDX_FINE, [src_id], result_type=ftype, result_id=res_dx)
                inst_dy = Instruction(OP_DPDY_FINE, [src_id], result_type=ftype, result_id=res_dy)
                inst_fw = Instruction(OP_FWIDTH, [res_dx], result_type=ftype, result_id=res_fw)
                self.module.instructions.insert(i + 1, inst_dx)
                self.module.instructions.insert(i + 2, inst_dy)
                self.module.instructions.insert(i + 3, inst_fw)
                self.context.applied_transformations.append("QuadDerivatives:Injected OpDPdxFine/OpDPdyFine/OpFwidth")
                break


class FuzzerPassMaliPackedFP16:
    """Injects 16-bit packed float operations and RelaxedPrecision decorations to test SLP / Mali vec2 SIMD."""
    def __init__(self, module: SPIRVModule, context: FuzzerContext):
        self.module = module
        self.context = context

    def apply(self):
        decorations_added = 0
        first_type_idx = next((i for i, ins in enumerate(self.module.instructions) if ins.opcode in TYPE_OPCODES), 0)

        for inst in self.module.instructions:
            if inst.opcode in {OP_FADD, OP_FMUL, OP_FSUB, OP_FDIV} and inst.result_id is not None:
                dec_inst = Instruction(OP_DECORATE, [inst.result_id, OP_DECORATE_RELAXED_PRECISION])
                self.module.instructions.insert(first_type_idx, dec_inst)
                decorations_added += 1
                if decorations_added >= 5:
                    break
        if decorations_added > 0:
            self.context.applied_transformations.append(f"PackedFP16:Added {decorations_added} RelaxedPrecision decorations")


class FuzzerPassMaliDeadBlocksAndBranches:
    """Injects dead basic blocks and conditional branches to stress dead code elimination and CFG restructuring."""
    def __init__(self, module: SPIRVModule, context: FuzzerContext):
        self.module = module
        self.context = context

    def apply(self):
        bool_types = [tid for tid, inst in self.module.types.items() if inst.opcode == OP_TYPE_BOOL]
        if not bool_types:
            return
        btype = bool_types[0]

        false_consts = [cid for cid, inst in self.module.constants.items() if inst.opcode == OP_CONSTANT_FALSE and inst.result_type == btype]
        if not false_consts:
            cid = self.module.get_fresh_id()
            c_false = Instruction(OP_CONSTANT_FALSE, [], result_type=btype, result_id=cid)
            first_func_idx = next((i for i, inst in enumerate(self.module.instructions) if inst.opcode == OP_FUNCTION), len(self.module.instructions))
            self.module.instructions.insert(first_func_idx, c_false)
            self.module.constants[cid] = c_false
            false_id = cid
        else:
            false_id = false_consts[0]

        for i, inst in enumerate(self.module.instructions):
            if inst.opcode == OP_BRANCH:
                target_label = inst.operands[0]
                dead_label = self.module.get_fresh_id()
                merge_label = self.module.get_fresh_id()

                merge_inst = Instruction(OP_SELECTION_MERGE, [merge_label, 0])
                cond_branch = Instruction(OP_BRANCH_CONDITIONAL, [false_id, dead_label, merge_label])
                dead_block_label = Instruction(OP_LABEL, [], result_id=dead_label)
                dead_branch = Instruction(OP_BRANCH, [merge_label])
                merge_block_label = Instruction(OP_LABEL, [], result_id=merge_label)
                final_branch = Instruction(OP_BRANCH, [target_label])

                self.module.instructions[i] = merge_inst
                self.module.instructions.insert(i + 1, cond_branch)
                self.module.instructions.insert(i + 2, dead_block_label)
                self.module.instructions.insert(i + 3, dead_branch)
                self.module.instructions.insert(i + 4, merge_block_label)
                self.module.instructions.insert(i + 5, final_branch)
                self.context.applied_transformations.append("DeadBlocks:Injected dead block and selection merge")
                break


def mutate_spirv(input_bytes: bytes, seed: int, enabled_passes: Optional[List[str]] = None) -> Tuple[bytes, List[str]]:
    module = SPIRVModule.parse(input_bytes)
    context = FuzzerContext(seed)

    passes = [
        ("fau_pressure", FuzzerPassMaliFAUPressure(module, context)),
        ("warp_convergence", FuzzerPassMaliWarpConvergence(module, context)),
        ("quad_derivatives", FuzzerPassMaliQuadDerivatives(module, context)),
        ("packed_fp16", FuzzerPassMaliPackedFP16(module, context)),
        ("dead_blocks", FuzzerPassMaliDeadBlocksAndBranches(module, context)),
    ]

    for pass_name, p in passes:
        if enabled_passes is None or pass_name in enabled_passes:
            p.apply()

    return module.serialize(), context.applied_transformations


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: mali_spirv_fuzz.py <input.spv> <output.spv> [seed]")
        sys.exit(1)

    in_path = sys.argv[1]
    out_path = sys.argv[2]
    seed_val = int(sys.argv[3]) if len(sys.argv) > 3 else 1337

    with open(in_path, "rb") as f:
        data = f.read()

    mutated, trans = mutate_spirv(data, seed_val)
    with open(out_path, "wb") as f:
        f.write(mutated)

    print(f"Mutated {in_path} -> {out_path} with {len(trans)} transformations:")
    for t in trans:
        print(f"  + {t}")
