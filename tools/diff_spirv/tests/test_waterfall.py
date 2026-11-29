"""Unit tests for tools.diff_spirv.passes, tools.diff_spirv.ir, and waterfall diffing."""

from __future__ import annotations

from pathlib import Path
import unittest

from tools.diff_spirv.ir.canonical import (
    format_canonical_disasm,
    parse_llvm_ir_dump,
    parse_mir_dump,
)
from tools.diff_spirv.ir.edit_distance import align_canonical_ir, format_side_by_side
from tools.diff_spirv.passes.registry import (
    canonicalize_pass_name,
    match_pass_sequences,
    oracle_to_vm_pass,
    vm_to_oracle_pass,
)
from tools.diff_spirv.shrink import locate_spirv_tools


class TestPassRegistry(unittest.TestCase):
    def test_bidirectional_aliases(self) -> None:
        self.assertEqual(vm_to_oracle_pass("isel"), "ValhallDAGToDAGISel")
        self.assertEqual(oracle_to_vm_pass("ValhallDAGToDAGISel"), "isel")
        self.assertEqual(vm_to_oracle_pass("valhall-scp"), "ValhallSmallConstantPropagation")
        self.assertEqual(canonicalize_pass_name("ValhallGlobalOutputModifiers"), "ValhallPropagateOutputModifiers")

    def test_match_pass_sequences_preserves_occurrences(self) -> None:
        oracle_seq = [
            ("NEWPM", "MaliScalarizer"),
            ("NEWPM", "MaliIC"),
            ("NEWPM", "MaliIC"),
            ("MIR", "ValhallDAGToDAGISel"),
            ("MIR", "ValhallPropagateOutputModifiers"),
        ]
        vm_seq = [
            ("NEWPM", "MaliScalarizer"),
            ("NEWPM", "MaliIC"),
            ("NEWPM", "MaliIC"),
            ("MIR", "isel"),
            ("MIR", "ValhallGlobalOutputModifiers"),
        ]
        matched = match_pass_sequences(oracle_seq, vm_seq)
        self.assertEqual(len(matched), 5)
        self.assertEqual(matched[1].occurrence, 0)
        self.assertEqual(matched[2].occurrence, 1)
        self.assertEqual(matched[3].canonical, "ValhallDAGToDAGISel")
        self.assertEqual(matched[3].vm_name, "isel")
        self.assertEqual(matched[4].canonical, "ValhallPropagateOutputModifiers")


class TestCanonicalIRAndEditDistance(unittest.TestCase):
    def test_llvm_ir_canonical_equivalence(self) -> None:
        oracle_ir = """
=== [NewPM PASS: MaliScalarizer] LLVM IR ===
define void @__start() {
  %1 = call i32 @llvm.bifrost.get.attribute.index(metadata !2)
  %2 = call <4 x float> @llvm.bifrost.ld.var.v4f32(i64 2, i32 %1)
  %3 = extractelement <4 x float> %2, i32 0
  %4 = fmul float %3, 2.000000e+00
  ret void
}
"""
        vm_ir = """
=== [NewPM PASS: MaliScalarizer] LLVM IR ===
define void @__start() /* stage=fragment */ {
entry:
  %sym_inp = call i32 @llvm.bifrost.2587 !md ; @attr id=I1 created=lir2llvm
  %ld_var = call <4 x float> @llvm.bifrost.2667.v4f32 2, %sym_inp ; @attr id=I2 created=lir2llvm touched=[MaliMemDeps]
  %lane0 = extractelement float %ld_var, 0 ; @attr id=I3 created=MaliScalarizer
  %mul0 = fmul float %lane0, 2.0000 ; @attr id=I4 created=MaliScalarizer
  ret ; @attr id=I5 created=lir2llvm
}
"""
        p54 = parse_llvm_ir_dump(oracle_ir, compiler="r54p3", pass_name="MaliScalarizer")
        pvm = parse_llvm_ir_dump(vm_ir, compiler="mali-llvm", pass_name="MaliScalarizer")
        self.assertEqual(len(p54.insts), 5)
        self.assertEqual(len(pvm.insts), 5)
        self.assertIsNotNone(pvm.insts[1].attr)
        self.assertEqual(pvm.insts[1].attr.created_by, "lir2llvm")
        self.assertEqual(pvm.insts[1].attr.touched_by, ["MaliMemDeps"])

        aln = align_canonical_ir(p54.insts, pvm.insts)
        self.assertEqual(aln.op_ed, 0.0)
        self.assertGreaterEqual(aln.similarity_pct, 90.0)

        dis = format_canonical_disasm(pvm, include_attribution=True)
        self.assertIn("+MaliScalarizer", dis)

    def test_mir_canonical_and_side_by_side(self) -> None:
        oracle_mir = """
=== [PASS: ValhallDAGToDAGISel] Valhall MachineFunction MIR ===
# Machine code for function __start:
bb.0 (%ir-block.0):
  %5:gp64regs = LD_VAR_IMM_W_v2f32 killed %2:gpregs, 0, 0
  %8:gpregs = nnan nsz FMA_f32 killed %6:gpregs, 0, %7:gpregs
  %9:gpregs = PSEUDO_FCLAMP_0_1_f32 killed %8:gpregs
"""
        vm_mir = """
=== [PASS: ValhallDAGToDAGISel] Valhall MachineFunction MIR ===
# Machine code for function __start:
bb.0 (entry):
  LD_VAR_IMM.v2.f32 %vreg0, R61, #0 ; @attr id=M1 created=ValhallDAGToDAGISel
  FMA.f32 %vreg1, %vreg0, #2.0000 ; @attr id=M2 created=ValhallDAGToDAGISel touched=[ValhallPeepholeOptimizer]
"""
        p54 = parse_mir_dump(oracle_mir, compiler="r54p3", pass_name="ValhallDAGToDAGISel")
        pvm = parse_mir_dump(vm_mir, compiler="mali-llvm", pass_name="ValhallDAGToDAGISel")
        self.assertEqual([i.op for i in p54.insts], ["LD_VAR_IMM", "FMA", "FCLAMP_0_1"])
        self.assertEqual([i.op for i in pvm.insts], ["LD_VAR_IMM", "FMA"])

        aln = align_canonical_ir(p54.insts, pvm.insts)
        self.assertEqual(aln.op_dels["FCLAMP_0_1"], 1)
        sbs = format_side_by_side(aln, show_attribution=True)
        self.assertIn("FCLAMP_0_1", sbs)
        self.assertIn("+ValhallDAGToDAGISel", sbs)


class TestSpirvToolsDiscovery(unittest.TestCase):
    def test_prebuilt_spirv_reduce_exists(self) -> None:
        repo_root = str(Path(__file__).resolve().parents[3])
        spv_dir = locate_spirv_tools(repo_root)
        self.assertIsNotNone(spv_dir)
        self.assertTrue((spv_dir / "spirv-reduce").is_file())




class TestTraceShapeAndMultiPass(unittest.TestCase):
    def test_trace_shape_comparison(self) -> None:
        from tools.diff_spirv.passes.trace_diff import compare_trace_shapes, parse_trace_output

        r54_out = """
[BISECT:LIR] step=1 pass=legalize_cfg bbs=1 insts=10
[BISECT:LIR] step=2 pass=mem2reg bbs=1 insts=8
[BISECT:NEWPM] step=1 pass=MaliScalarizer bbs=1 insts=12
[BISECT:MIR] step=1 pass=ValhallDAGToDAGISel bbs=1 insts=9
"""
        vm_out = """
[TRACE:LIR] step=1 pass=legalize_cfg ddk=legalize_cfg kind=transform slot_rva=0x02ffdca0 scope=mod
[TRACE:LIR] step=2 pass=mem2reg ddk=mem2reg kind=transform slot_rva=0x02ffdce0 scope=mod
[TRACE:NEWPM] step=3 pass=MaliScalarizer ddk=MaliScalarizer kind=transform slot_rva=0x02f73190 scope=fn
[TRACE:MIR] step=4 pass=isel ddk=ValhallDAGToDAGISel kind=transform slot_rva=0x02f74660 scope=fn
[TRACE:MIR] step=5 pass=machinedomtree ddk=machinedomtree kind=analysis scope=fn
"""
        e54 = parse_trace_output(r54_out)
        evm = parse_trace_output(vm_out)
        shapes = compare_trace_shapes(e54, evm, include_analyses=False)
        by_layer = {s.layer: s for s in shapes}
        self.assertEqual(by_layer["LIR"].lcs_overlap_pct, 100.0)
        self.assertEqual(by_layer["NEWPM"].lcs_overlap_pct, 100.0)
        self.assertEqual(by_layer["MIR"].lcs_overlap_pct, 100.0)
        self.assertEqual(sum(1 for e in evm if e.kind == "analysis"), 1)

    def test_parse_all_passes_stage_headers(self) -> None:
        from tools.diff_spirv.ir.canonical import parse_all_passes_dump

        dump = """
=== [STAGE: lir2llvm / DummyModulePass Entry] LLVM Module IR (120 bytes) ===
define void @__start() {
  %1 = fmul float 1.0, 2.0
  ret void
}
=== [NewPM PASS: MaliScalarizer] LLVM IR (120 bytes) ===
define void @__start() {
  %1 = fmul float 1.0, 2.0
  ret void
}
"""
        blocks = parse_all_passes_dump(dump, "llvm-ir", "r54p3")
        self.assertEqual([name for name, _ in blocks], ["lir2llvm", "MaliScalarizer"])


if __name__ == "__main__":
    unittest.main()
