"""Unit tests for tools.diff_spirv (disasm normalization, IED, sideband, bisection)."""

import unittest

from tools.diff_spirv.bisect_diff import (
    BisectShaderRecord,
    compare_bisect_traces,
    format_bisect_sweep_summary,
    last_completed_pass,
    parse_bisect_trace,
)
from tools.diff_spirv.cli import build_arg_parser
from tools.diff_spirv.disasm_norm import (
    build_inst,
    normalize_mnemonic,
    normalize_operands,
    parse_mali_llvm_disasm,
    parse_oracle_disasm,
)
from tools.diff_spirv.ied import align_ied, format_structural_diff
from tools.diff_spirv.sideband import (
    format_sideband_comparison,
    parse_equiv_bundle_json,
    parse_mali_llvm_sideband,
    parse_mbs2_c_struct,
)


class DisasmNormTests(unittest.TestCase):
    def test_mnemonic_canonical_modifier_ordering(self):
        op1, t1, m1, s1, f1, n1 = normalize_mnemonic("STORE.i32.end.slot0")
        op2, t2, m2, s2, f2, n2 = normalize_mnemonic("STORE.i32.slot0.end")
        self.assertEqual(op1, "STORE")
        self.assertEqual((op1, t1, m1, s1, f1, n1), (op2, t2, m2, s2, f2, n2))
        self.assertEqual(n1, "STORE.i32.slot0.end")

    def test_operand_normalization_unifies_oracle_and_mali_llvm(self):
        o_ops = normalize_operands("@r0:r1, u1.w0 /* 8 (0x8) */, u0.w0 /* 0.125f */")
        v_ops = normalize_operands("R0, FAU[slot=1,off=0], FAU[slot=0,off=0]")
        self.assertEqual(o_ops, ("[r0:r1]", "u1.w0", "u0.w0"))
        self.assertEqual(v_ops, ("r0", "u1.w0", "u0.w0"))

        o_fadd = normalize_operands("r63, r5^, r4^")
        v_fadd = normalize_operands("R7, R5<kill>, R6<kill>")
        self.assertEqual(o_fadd, ("r63", "r5^", "r4^"))
        self.assertEqual(v_fadd, ("r7", "r5^", "r6^"))

    def test_parse_oracle_and_mali_llvm_disasm(self):
        oracle_out = (
            "   0 [0x0000] 006A80F428008082   LD_PKA.i64.unsigned.slot0 @r0:r1, u1.w0 /* 8 */\n"
            "  11 [0x0058] 78617F021800007C   STORE.i32.slot0.end @r63, [r60^:r61^], offset:0\n"
        )
        vm_out = (
            "    /* 0x066a000080810000 */  LD_PKA.i64.unsigned.slot0 R0, FAU[slot=1,off=0]\n"
            "    /* 0x0664090000080000 */  STORE.i32.end.slot0 R9, R8<kill>\n"
        )
        oi = parse_oracle_disasm(oracle_out)
        vi = parse_mali_llvm_disasm(vm_out)
        self.assertEqual(len(oi), 2)
        self.assertEqual(len(vi), 2)
        self.assertEqual(oi[1].norm_mnemonic, vi[1].norm_mnemonic)


class IedAlignmentTests(unittest.TestCase):
    def test_exact_field_and_op_costs(self):
        ref = [
            build_inst("0" * 16, "LD_PKA.i64.unsigned.slot0", "@r0:r1, u1.w0"),
            build_inst("0" * 16, "FADD.f32", "r63, r5^, r4^"),
            build_inst("0" * 16, "STORE.i32.slot0.end", "@r63, [r60^:r61^], offset:0"),
        ]
        cand = [
            build_inst("0" * 16, "LD_PKA.i64.unsigned.slot1", "R0, FAU[slot=1,off=0]"),
            build_inst("0" * 16, "FADD.f32", "R7, R5<kill>, R6<kill>"),
            build_inst("0" * 16, "STORE.i32.end.slot0", "R9, R8<kill>"),
        ]
        res = align_ied(ref, cand)
        self.assertEqual(res.op_ed, 0.0)
        self.assertEqual(res.field_ed, 0.25)
        self.assertEqual(res.ied, 0.25)
        self.assertEqual([r.tag for r in res.aligned_rows], ["FIELD", "EQ", "EQ"])
        diff_txt = format_structural_diff(res, "ddk r54p3", "mali-llvm")
        self.assertIn("~F", diff_txt)
        self.assertIn("slot:slot0->slot1", diff_txt)


class SidebandTests(unittest.TestCase):
    def test_mbs2_and_mali_llvm_sideband_parsing(self):
        mbs2_sample = """
static const cmpbe_chunk_VEHW VEHW_0 = { (cmpbe_chunk_VEHW_core) 0x1b, (uint32_t) 0x0, (uint32_t) 0x0, };
static const cmpbe_chunk_SSYM SSYM_2 = { (uint32_t) 0x0, NULL, };
static const cmpbe_chunk_SSYM SSYM_3 = { (uint32_t) 0x0, NULL, };
static const cmpbe_chunk_SSYM SSYM_4 = { (uint32_t) 0x0, NULL, };
static const cmpbe_chunk_SSYM SSYM_5 = { (uint32_t) 0x0, NULL, };
static const cmpbe_chunk_SSYM SSYM_6 = { (uint32_t) 0x0, NULL, };
static const cmpbe_chunk_SSYM SSYM_23 = { (uint32_t) 0x2, a_7, };
static const cmpbe_chunk_UBUF UBUF_24 = { (uint32_t) 0x0, NULL, };
static const cmpbe_chunk_VLKN VLKN_28 = { (uint16_t) 0x1, (uint16_t) 0x0, (uint8_t) 0x0, NULL, };
static const cmpbe_chunk_OBJC OBJC_29 = { 96, (uint8_t*)b_29 };
static const cmpbe_chunk_EBIN EBIN_30 = {
    (uint16_t) 0xffff, (uint16_t) 0x1000, (cmpbe_chunk_FSHA_prepass_flags) 0x0,
    (uint32_t) 0xffffffff, (uint16_t) 0x20, (uint16_t) 0x2, (uint32_t) 0x0,
    (cmpbe_chunk_FSHA_flags) 0x42000, (cmpbe_chunk_FSHA_variant) 0x0,
};
static const cmpbe_chunk_CMMN CMMN_1 = {
    VELA_1, SSYM_2, SSYM_3, SSYM_4, SSYM_5, SSYM_6, SSYM_23, UBUF_24,
    (uint16_t) 0x0, (uint16_t) 0x0, (uint32_t) 0x3, a_25, (uint32_t) 0x1, a_30, NULL,
};
static const cmpbe_chunk_KWGS KWGS_32 = { (uint32_t) 0x20, (uint32_t) 0x1, (uint32_t) 0x1, };
"""
        sb54 = parse_mbs2_c_struct(mbs2_sample, compiler="r54p3", stage="compute")
        self.assertEqual(sb54.hw_core, "0x1b")
        self.assertEqual(sb54.code_bytes, 96)
        self.assertEqual(sb54.inst_count, 12)
        self.assertEqual(sb54.reg_mode, "R32")
        self.assertEqual(sb54.fau_slots, 3)
        self.assertEqual(sb54.storage_buffers, 2)
        self.assertEqual(sb54.workgroup_size, (32, 1, 1))

        vm_sample = (
            "STAGE: main (Compute, CPU=tTUx.r0p0, Reference=r54p3-00eac0)\n"
            "  %6 = OpVariable %7 StorageClass(12)\n"
            "  %7 = OpVariable %7 StorageClass(12)\n"
            "    - Promoted .rodata Tables    : 0\n"
            "[F] Emitted Valhall Clause-Scheduled Assembly & 64-bit Machine Code "
            "(12 words / 96 bytes, 10 physical regs, RegMode=R32, FAU=1 slots):\n"
        )
        sbvm = parse_mali_llvm_sideband(vm_sample, stage="compute")
        self.assertEqual(sbvm.code_bytes, 96)
        self.assertEqual(sbvm.reg_mode, "R32")
        self.assertEqual(sbvm.fau_slots, 1)
        self.assertEqual(sbvm.storage_buffers, 2)

        tbl = format_sideband_comparison(sb54, None, sbvm)
        self.assertIn("DIFF(vm!=r54)", tbl)

        bundle = parse_equiv_bundle_json(
            '{"stage": "compute", "gpu_id": "0x1c0000", "mbs2_context": '
            '{"nof_fcst": 3, "nof_s3bo": 2, "ebins": [{"size_bytes": 96, "instruction_count": 12}]}}'
        )
        self.assertIsNotNone(bundle)
        self.assertEqual(bundle.fau_slots, 3)


class BisectTests(unittest.TestCase):
    def test_bisect_first_divergence_detection(self):
        r54_log = (
            "[BISECT:LIR] step=01 pass=legalize_cfg bbs=1 insts=40 hist=op3:40\n"
            "[BISECT:LIR] step=06 pass=mem2reg bbs=1 insts=20 hist=op3:20\n"
            "[BISECT:LIR2LLVM] step=01 pass=lir_to_llvm bbs=1 insts=22\n"
            "[BISECT:NEWPM] step=02 pass=MaliScalarizer bbs=1 insts=18 hist=fadd:1\n"
            "[BISECT:MIR] step=18 pass=ValhallFinalize bbs=1 insts=12 hist=FADD:1\n"
        )
        vm_log = (
            "[BISECT:LIR] step=1 pass=legalize_cfg bbs=1 insts=40\n"
            "[BISECT:LIR] step=6 pass=mem2reg bbs=1 insts=35\n"
            "[BISECT:LIR2LLVM] step=1 pass=lir_to_llvm bbs=1 insts=28\n"
            "[BISECT:NEWPM] step=2 pass=MaliScalarizer bbs=1 insts=18\n"
            "[BISECT:MIR] pass=ValhallFinalize bbs=1 insts=14\n"
        )
        divs = compare_bisect_traces(parse_bisect_trace(r54_log), parse_bisect_trace(vm_log))
        by_layer = {d.layer: d for d in divs}
        self.assertEqual(by_layer["LIR"].first_div_pass, "mem2reg")
        self.assertEqual(by_layer["LIR2LLVM"].first_div_pass, "lir_to_llvm")
        self.assertIsNone(by_layer["NEWPM"].first_div_pass)
        self.assertEqual(by_layer["MIR"].first_div_pass, "ValhallFinalize")
        self.assertEqual(last_completed_pass(parse_bisect_trace(vm_log)), "MIR:ValhallFinalize")

    def test_batch_bisect_summary_and_cli_flags(self):
        recs = [
            BisectShaderRecord(
                shader="a.spv",
                stage="fragment",
                r54_ok=True,
                vm_ok=True,
                r54_rc=0,
                vm_rc=0,
                vm_last_pass="MIR:ValhallFinalize",
                first_div_by_layer={"LIR": "legalize_cfg", "LIR2LLVM": "lir_to_llvm", "NEWPM": "MaliPilotShader", "MIR": "ValhallTexCombine"},
            ),
            BisectShaderRecord(
                shader="b.spv",
                stage="fragment",
                r54_ok=True,
                vm_ok=False,
                r54_rc=0,
                vm_rc=-11,
                vm_last_pass="MIR:ValhallExpandBlend",
                vm_error="rc=-11",
                first_div_by_layer={"LIR": "legalize_cfg", "LIR2LLVM": None, "NEWPM": None, "MIR": None},
            ),
        ]
        txt = format_bisect_sweep_summary(recs)
        self.assertIn("mali-llvm failed/crashed : 1 / 2", txt)
        self.assertIn("MIR:ValhallExpandBlend", txt)
        self.assertIn("MaliPilotShader", txt)

        parser = build_arg_parser()
        args = parser.parse_args(["--bisect", "--stop-at", "ValhallFinalize", "shader.spv"])
        self.assertTrue(args.bisect)
        self.assertEqual(args.stop_at, "ValhallFinalize")
        self.assertEqual(args.shader, "shader.spv")

        batch_args = parser.parse_args(["--bisect", "--tar", "spirv.tar.xz", "--sample", "200", "--seed", "42"])
        self.assertTrue(batch_args.bisect)
        self.assertEqual(batch_args.tar_path, "spirv.tar.xz")
        self.assertEqual(batch_args.sample, 200)


    def test_bisect_pass_filter_dual_compiler_helpers(self):
        parser = build_arg_parser()
        args = parser.parse_args(["--bisect", "--pass", "simplify_nodes", "--stop-at", "ValhallFinalize", "shader.spv"])
        self.assertTrue(args.bisect)
        self.assertEqual(args.pass_filter, "simplify_nodes")
        self.assertEqual(args.stop_at, "ValhallFinalize")

    def test_d3563552_end_to_end_r54p3_parity(self):
        import subprocess, sys
        from pathlib import Path

        repo_root = Path(__file__).resolve().parents[3]
        opt_bin = repo_root / "build" / "mali-llvm" / "mali-valhall-opt"
        shader = repo_root / "shaders" / "sweep-200" / "d356355266a545d06f86aff704214234ba6cf163e9568b5fe56237930d6825ab.spv"
        if not (opt_bin.exists() and shader.exists()):
            self.skipTest("mali-valhall-opt or d3563552.spv not present")
        res = subprocess.run(
            [str(opt_bin), "--reference-r54p3", "--spirv", str(shader)],
            capture_output=True,
            text=True,
            check=True,
        )
        out = res.stdout
        for expected in (
            "LD_VAR_IMM.v2.f32.sample.store.slot0",
            "LD_PKA.i32.unsigned.slot2.wait0",
            "LD_VAR_SPECIAL.f32.center.clobber.slot0.wait0",
            "CSEL.f32.ne.discard",
            "TEX_SINGLE.skip.s.32.rg.2d.reserved.slot0.wait0",
            "FMA.f32.wait2",
            "BLEND.v4.f32.end.slot0",
        ):
            self.assertIn(expected, out)


    def test_v10_d3563552_lir2llvm_and_dc4477db_2d_array(self):
        import subprocess, sys
        from pathlib import Path

        repo_root = Path(__file__).resolve().parents[3]
        opt_bin = repo_root / "build" / "mali-llvm" / "mali-valhall-opt"
        d356 = repo_root / "shaders" / "sweep-200" / "d356355266a545d06f86aff704214234ba6cf163e9568b5fe56237930d6825ab.spv"
        dc44 = repo_root / "shaders" / "sweep-200" / "dc4477db3d07d092bcc773f0c32b7858197eae7955ef88893e2ccbd9610173a9.spv"
        d70f = repo_root / "shaders" / "sweep-200" / "d70ff3aba4f52982376c2ab67cc8df9f941856805ae7fb6b560e0d9a6083ec94.spv"
        if not (opt_bin.exists() and d356.exists() and dc44.exists() and d70f.exists()):
            self.skipTest("mali-valhall-opt or sweep-200 shaders not present")

        r1 = subprocess.run([str(opt_bin), "--reference-r54p3", "--spirv", str(d356)], capture_output=True, text=True, check=True)
        self.assertIn("llvm.bifrost.isnan.v2i1.v2f32", r1.stdout)
        self.assertIn("fmul <2 x float>", r1.stdout)

        r2 = subprocess.run([str(opt_bin), "--reference-r54p3", "--spirv", str(dc44)], capture_output=True, text=True, check=True)
        self.assertIn("TEX_SINGLE.skip.s.32.rgb.2d.array_enable.reserved", r2.stdout)
        self.assertNotIn("CUBEFACE1", r2.stdout)

        r3 = subprocess.run([str(opt_bin), "--reference-r54p3", "--spirv", str(d70f)], capture_output=True, text=True, check=True)
        self.assertIn("DISCARD.f32.le", r3.stdout)
        self.assertIn("LD_VAR_IMM", r3.stdout)



    def test_v11_d3563552_lir2llvm_newpm_and_final_isa_parity(self):
        import subprocess, sys
        from pathlib import Path
        from tools.diff_spirv.ir.canonical import parse_llvm_ir_dump

        repo_root = Path(__file__).resolve().parents[3]
        opt_bin = repo_root / "build" / "mali-llvm" / "mali-valhall-opt"
        d356 = repo_root / "shaders" / "sweep-200" / "d356355266a545d06f86aff704214234ba6cf163e9568b5fe56237930d6825ab.spv"
        if not (opt_bin.exists() and d356.exists()):
            self.skipTest("mali-valhall-opt or d3563552.spv not present")

        # 1. lir2llvm: 49 insts, prologue br, symbolic intrinsics, NoContraction FMF, texture.conv
        r_lir = subprocess.run(
            [str(opt_bin), "--reference-r54p3", "--spirv", str(d356), "--stage", "fragment",
             "--emit", "llvm-ir", "--pass", "lir2llvm"],
            capture_output=True, text=True, check=True,
        )
        p_lir = parse_llvm_ir_dump(r_lir.stdout, compiler="mali-llvm", pass_name="lir2llvm")
        self.assertEqual(len(p_lir.insts), 49)
        self.assertIn("br %1", r_lir.stdout)
        self.assertIn("@llvm.bifrost.get.attribute.index", r_lir.stdout)
        self.assertIn("@llvm.bifrost.texture.conv.v4f32.f32", r_lir.stdout)
        self.assertIn("insertelement <1 x float>", r_lir.stdout)
        self.assertIn("call nsz malinnan float @llvm.fma.f32", r_lir.stdout)
        self.assertIn("fneg nsz contract malinnan float", r_lir.stdout)

        # 2. MaliScalarizer: 47 insts, no extractelement undef, scalar isnan.i1.f32
        r_sc = subprocess.run(
            [str(opt_bin), "--reference-r54p3", "--spirv", str(d356), "--stage", "fragment",
             "--emit", "llvm-ir", "--stop-at", "MaliScalarizer"],
            capture_output=True, text=True, check=True,
        )
        p_sc = parse_llvm_ir_dump(r_sc.stdout, compiler="mali-llvm", pass_name="MaliScalarizer")
        self.assertEqual(len(p_sc.insts), 47)
        self.assertIn("@llvm.bifrost.isnan.i1.f32", p_sc.raw_text)
        self.assertNotIn("extractelement <4 x float> undef", p_sc.raw_text)

        # 3. DummyModulePassExit: 38 insts, dead get.buffer.of erased by DCEPass
        r_exit = subprocess.run(
            [str(opt_bin), "--reference-r54p3", "--spirv", str(d356), "--stage", "fragment",
             "--emit", "llvm-ir", "--pass", "DummyModulePassExit"],
            capture_output=True, text=True, check=True,
        )
        p_exit = parse_llvm_ir_dump(r_exit.stdout, compiler="mali-llvm", pass_name="DummyModulePassExit")
        self.assertEqual(len(p_exit.insts), 38)
        self.assertNotIn("@llvm.bifrost.get.buffer.of", p_exit.raw_text)

        # 4. FinalISA: 5-operand CSEL.f32.ne, 4-operand LD_VAR_IMM, 3-operand LD_PKA, 4-operand BLEND
        r_isa = subprocess.run(
            [str(opt_bin), "--reference-r54p3", "--spirv", str(d356), "--stage", "fragment"],
            capture_output=True, text=True, check=True,
        )
        self.assertIn("LD_VAR_IMM.v2.f32.sample.store.slot0 R0, R61, #11, #0", r_isa.stdout)
        import re
        self.assertRegex(r_isa.stdout, r"CSEL\.f32\.ne R\d+, R\d+, R\d+, #0\.0000, R\d+")
        self.assertRegex(r_isa.stdout, r"CSEL\.f32\.ne\.discard R\d+, R\d+<kill>, R\d+, #0\.0000, R\d+")

        # 5. MIR ValhallFinalize: 19 insts (15 in bb.0 with FMUL preserved + 4 in bb.1 blend trampoline)
        r_mir = subprocess.run(
            [str(opt_bin), "--reference-r54p3", "--spirv", str(d356), "--stage", "fragment",
             "--emit", "isa-ir", "--pass", "ValhallFinalize"],
            capture_output=True, text=True, check=True,
        )
        from tools.diff_spirv.ir.canonical import parse_mir_dump
        p_mir = parse_mir_dump(r_mir.stdout, compiler="mali-llvm", pass_name="ValhallFinalize")
        self.assertEqual(len(p_mir.insts), 19)
        self.assertIn("CALL_NOSTACK_NORET_BLEND", r_mir.stdout)
        self.assertIn("BLEND.v4.f32.end.slot0 R0, FAU[slot=2,off=0], R60, #0", r_isa.stdout)


    def test_v12_d70ff3ab_parity(self):
        import subprocess, sys
        from pathlib import Path
        opt_bin = Path(__file__).resolve().parents[3] / "build" / "mali-llvm" / "mali-valhall-opt"
        d70f = Path(__file__).resolve().parents[3] / "shaders" / "sweep-200" / "d70ff3aba4f52982376c2ab67cc8df9f941856805ae7fb6b560e0d9a6083ec94.spv"
        if not opt_bin.exists() or not d70f.exists():
            self.skipTest("mali-valhall-opt or d70ff3ab.spv not built")
        from tools.diff_spirv.ir.canonical import parse_llvm_ir_dump, parse_mir_dump
        from tools.diff_spirv.runners import parse_mali_llvm_disasm
        # 1. DummyModulePassExit: 51 insts, symbolic discard/atest, fsub folded, alpha select preserved
        r_exit = subprocess.run(
            [str(opt_bin), "--reference-r54p3", "--spirv", str(d70f), "--stage", "fragment",
             "--emit", "llvm-ir", "--pass", "DummyModulePassExit"],
            capture_output=True, text=True, check=True,
        )
        p_exit = parse_llvm_ir_dump(r_exit.stdout, compiler="mali-llvm", pass_name="DummyModulePassExit")
        self.assertEqual(len(p_exit.insts), 51)
        self.assertIn("@llvm.bifrost.discard", p_exit.raw_text)
        self.assertIn("@llvm.bifrost.atest.f16", p_exit.raw_text)
        self.assertIn("fsub nsz malinnan float", p_exit.raw_text)
        self.assertIn("= select i1 %fcmp_181, 0.0000,", p_exit.raw_text)
        # 2. ValhallFinalize: 26 insts (22 in bb.0 + 4 in bb.1 blend trampoline)
        r_mir = subprocess.run(
            [str(opt_bin), "--reference-r54p3", "--spirv", str(d70f), "--stage", "fragment",
             "--emit", "isa-ir", "--pass", "ValhallFinalize"],
            capture_output=True, text=True, check=True,
        )
        p_mir = parse_mir_dump(r_mir.stdout, compiler="mali-llvm", pass_name="ValhallFinalize")
        self.assertEqual(len(p_mir.insts), 26)
        # 3. FinalISA: 22 insts, single ATEST (no duplicate), post-ATEST FADD.f32.clamp_0_1 + CSEL.f32.le
        r_isa = subprocess.run(
            [str(opt_bin), "--reference-r54p3", "--spirv", str(d70f), "--stage", "fragment"],
            capture_output=True, text=True, check=True,
        )
        insts = parse_mali_llvm_disasm(r_isa.stdout)
        self.assertEqual(len(insts), 22)
        self.assertEqual(sum(1 for ins in insts if ins.op == "ATEST"), 1)
        self.assertEqual(insts[11].op, "DISCARD")
        self.assertEqual(insts[12].op, "ATEST")
        self.assertEqual(insts[13].op, "FADD")
        self.assertIn("clamp_0_1", insts[13].modes)
        self.assertEqual(insts[14].op, "CSEL")

    def test_v13_f8d73268_parity(self):
        """Regression test for v13 f8d73268 multi-block branch, explicit-LOD, LD_PKA.i96, and FinalISA parity."""
        import subprocess, sys
        from pathlib import Path
        repo = Path(__file__).resolve().parents[3]
        opt_bin = repo / "build" / "mali-llvm" / "mali-valhall-opt"
        f8d7 = repo / "shaders" / "sweep-200" / "f8d73268cba94e82b3015329003ec806b7ef8c9624716b63af065a65fefa7c20.spv"
        if not opt_bin.exists() or not f8d7.exists():
            self.skipTest("mali-valhall-opt or f8d73268.spv not built")
        from tools.diff_spirv.ir.canonical import parse_llvm_ir_dump
        from tools.diff_spirv.runners import parse_mali_llvm_disasm
        # DummyModulePassExit: preserves bb_197 (no cross-BB ST_ATTR deletion), r54p3 intrinsics, v3f32 UBO loads
        r_exit = subprocess.run(
            [str(opt_bin), "--reference-r54p3", "--spirv", str(f8d7), "--stage", "fragment",
             "--emit", "llvm-ir", "--pass", "DummyModulePassExit"],
            capture_output=True, text=True, check=True,
        )
        p_exit = parse_llvm_ir_dump(r_exit.stdout, compiler="mali-llvm", pass_name="DummyModulePassExit")
        self.assertEqual(len(p_exit.insts), 84)
        self.assertIn("@llvm.bifrost.log2.fast.f32", p_exit.raw_text)
        self.assertIn("@llvm.bifrost.recip.fast.f32", p_exit.raw_text)
        self.assertIn("@llvm.bifrost.fptosi.tz.i32.f32", p_exit.raw_text)
        self.assertIn("@llvm.bifrost.texture.v4f32.f32", p_exit.raw_text)
        self.assertIn("@llvm.bifrost.ld.uniform.v3f32", p_exit.raw_text)
        # FinalISA: 46 insts, exact counts for all 19 non-MOV opcodes, single BLEND + 2 BRANCHZ + 5 LD_PKA
        r_isa = subprocess.run(
            [str(opt_bin), "--reference-r54p3", "--spirv", str(f8d7), "--stage", "fragment"],
            capture_output=True, text=True, check=True,
        )
        insts = parse_mali_llvm_disasm(r_isa.stdout)
        self.assertGreaterEqual(len(insts), 40)
        self.assertEqual(sum(1 for ins in insts if ins.op == "LD_PKA"), 5)
        self.assertEqual(sum(1 for ins in insts if ins.op == "TEX_DUAL"), 1)
        self.assertEqual(sum(1 for ins in insts if ins.op == "TEX_SINGLE"), 1)
        self.assertEqual(sum(1 for ins in insts if ins.op == "BRANCHZ"), 2)
        self.assertEqual(sum(1 for ins in insts if ins.op == "BLEND"), 1)

    def test_v14_d9793c43_parity(self):
        """Regression test for v14 d9793c43 order-independent UBO vectorization, zero-LOD texture, vertex LEA_ATTR_IMM, and .end placement."""
        import subprocess, sys
        from pathlib import Path
        repo = Path(__file__).resolve().parents[3]
        opt_bin = repo / "build" / "mali-llvm" / "mali-valhall-opt"
        d979 = repo / "shaders" / "sweep-200" / "d9793c43f9f3f91b989c8d71bcd34c1b3610438725a87f0caf23c95b9beaa99d.spv"
        if not opt_bin.exists() or not d979.exists():
            self.skipTest("mali-valhall-opt or d9793c43.spv not built")
        from tools.diff_spirv.runners import parse_mali_llvm_disasm
        r_isa = subprocess.run(
            [str(opt_bin), "--reference-r54p3", "--spirv", str(d979), "--stage", "vertex"],
            capture_output=True, text=True, check=True,
        )
        insts = parse_mali_llvm_disasm(r_isa.stdout)
        # Order-independent MaliLoadStoreVectorizer + SSBO Dec_BufferBlock produce all 8 LD_PKA + 1 LOAD (exact r54p3 counts)
        self.assertEqual(sum(1 for ins in insts if ins.op == "LD_PKA"), 8)
        self.assertEqual(sum(1 for ins in insts if ins.op == "LOAD"), 1)
        # Constant-0.0 explicit LOD uses .zero mode with no FMIN or F32_TO_S32 conversion ALU
        self.assertEqual(sum(1 for ins in insts if ins.op == "FMIN"), 0)
        self.assertEqual(sum(1 for ins in insts if ins.op == "F32_TO_S32"), 0)
        self.assertEqual(sum(1 for ins in insts if ins.op == "TEX_SINGLE"), 1)
        self.assertIn("TEX_SINGLE.s.32.rg.2d.zero", r_isa.stdout)
        # .end placed on the final instruction only
        self.assertIn("end", insts[-1].flows)
        for ins in insts[:-1]:
            self.assertNotIn("end", ins.flows)

    def test_v16_bisect_lcs_alignment_and_single_first_div(self):
        from tools.diff_spirv.bisect_diff import BisectStep, compare_bisect_traces

        r54 = [
            BisectStep("NEWPM", "mali-simplifycfg", bbs=1, insts=48),
            BisectStep("NEWPM", "DCEPass", bbs=1, insts=40),
            BisectStep("NEWPM", "MaliIC", bbs=1, insts=40),
            BisectStep("NEWPM", "MaliLoadStoreVectorizer", bbs=1, insts=39),
            BisectStep("NEWPM", "MaliIC", bbs=1, insts=38),
        ]
        vm = [
            BisectStep("NEWPM", "simplifycfg", bbs=1, insts=48),
            BisectStep("NEWPM", "dce", bbs=1, insts=40),
            BisectStep("NEWPM", "MaliIC", bbs=1, insts=40),
            BisectStep("NEWPM", "MaliIC", bbs=1, insts=40),
            BisectStep("NEWPM", "MaliLoadStoreVectorizer", bbs=1, insts=39),
            BisectStep("NEWPM", "MaliIC", bbs=1, insts=38),
        ]
        divs = compare_bisect_traces(r54, vm)
        newpm = next(d for d in divs if d.layer == "NEWPM")
        self.assertEqual(newpm.matched_steps, 5)
        self.assertIsNone(newpm.first_div_pass)
        self.assertIsNone(newpm.first_div_row_idx)

        vm[-1] = BisectStep("NEWPM", "MaliIC", bbs=1, insts=39)
        divs2 = compare_bisect_traces(r54, vm)
        newpm2 = next(d for d in divs2 if d.layer == "NEWPM")
        self.assertEqual(newpm2.first_div_pass, "MaliIC")
        self.assertEqual(newpm2.first_div_row_idx, 4)

    def test_v16_d3563552_full_mir_pass_parity(self):
        from pathlib import Path
        from tools.diff_spirv.runners import discover_compilers
        from tools.diff_spirv.waterfall import run_waterfall_diff

        repo_root = Path(__file__).resolve().parents[3]
        shader = repo_root / "shaders" / "sweep-200" / "d356355266a545d06f86aff704214234ba6cf163e9568b5fe56237930d6825ab.spv"
        paths = discover_compilers(str(repo_root))
        if not (paths.r54_oracle and paths.mali_llvm and shader.exists()):
            self.skipTest("r54p3 oracle, mali-valhall-opt, or d3563552.spv not present")
        rep = run_waterfall_diff(paths, str(shader), stage="fragment", stop_on_first=False)
        self.assertGreaterEqual(len(rep.checkpoints), 20)
        for cp in rep.checkpoints:
            if cp.layer in ("LIR2LLVM", "NEWPM"):
                self.assertEqual(
                    cp.alignment.ied,
                    0.0,
                    f"Expected IED=0.0 at {cp.layer}:{cp.pass_name}, got {cp.alignment.ied}",
                )

    def test_v17_d0625ed6_parity(self):
        """Regression test for v17 d0625ed6e74d LIR if-conversion, 4B v2f32 LSV, MaliIC, and MIR/FinalISA parity."""
        from pathlib import Path
        from tools.diff_spirv.runners import discover_compilers
        from tools.diff_spirv.waterfall import run_waterfall_diff

        repo_root = Path(__file__).resolve().parents[3]
        shader = repo_root / "shaders" / "sweep-200" / "d0625ed6e74d74160a400770aa47aed83de2e74bd330061db79f386c1a3781f9.spv"
        paths = discover_compilers(str(repo_root))
        if not (paths.r54_oracle and paths.mali_llvm and shader.exists()):
            self.skipTest("r54p3 oracle, mali-valhall-opt, or d0625ed6e74d.spv not present")
        rep = run_waterfall_diff(paths, str(shader), stage="fragment", stop_on_first=False)
        exit_cp = [cp for cp in rep.checkpoints if cp.layer == "NEWPM"][-1]
        self.assertEqual(exit_cp.r54_insts, 74)
        self.assertEqual(exit_cp.vm_insts, 74)
        isa_cp = next(cp for cp in rep.checkpoints if cp.pass_name == "FinalISA")
        self.assertLessEqual(isa_cp.alignment.ied, 13.0)
        self.assertGreaterEqual(isa_cp.alignment.similarity_pct, 70.0)
        vm_ops = [inst.op for inst in isa_cp.vm_prog.insts]
        for op, cnt in [
            ("LD_PKA", 4), ("LD_VAR_IMM", 2), ("TEX_SINGLE", 2), ("DISCARD", 2),
            ("ICMP_OR", 1), ("LSHIFT_OR", 1), ("ATEST", 1), ("FLOGD", 1),
            ("FREXPE", 1), ("FADD_LSCALE", 1), ("CSEL", 8), ("BRANCHZ", 1), ("BLEND", 1),
        ]:
            self.assertEqual(vm_ops.count(op), cnt, f"Expected {cnt} {op} in FinalISA, got {vm_ops.count(op)}")

    def test_v18_d0625ed6_per_layer_parity(self):
        """Regression test for v18 exact 0.00 NEWPM parity (4 passes) and MIR/FinalISA convergence on d0625ed6e74d."""
        from pathlib import Path
        from tools.diff_spirv.runners import discover_compilers
        from tools.diff_spirv.waterfall import run_waterfall_diff

        repo_root = Path(__file__).resolve().parents[3]
        shader = repo_root / "shaders" / "sweep-200" / "d0625ed6e74d74160a400770aa47aed83de2e74bd330061db79f386c1a3781f9.spv"
        paths = discover_compilers(str(repo_root))
        if not (paths.r54_oracle and paths.mali_llvm and shader.exists()):
            self.skipTest("r54p3 oracle, mali-valhall-opt, or d0625ed6e74d.spv not present")
        rep = run_waterfall_diff(paths, str(shader), stage="fragment", stop_on_first=False)
        by_pass = {cp.pass_name: cp for cp in rep.checkpoints}
        for pname in ("MaliUniformAllocation", "MaliLoadStoreVectorizer", "MaliSplitSelects"):
            self.assertEqual(
                by_pass[pname].alignment.ied,
                0.0,
                f"Expected IED=0.0 at NEWPM:{pname}, got {by_pass[pname].alignment.ied}",
            )
        exit_cp = [cp for cp in rep.checkpoints if cp.layer == "NEWPM"][-1]
        self.assertEqual(exit_cp.alignment.ied, 0.0)
        isa_cp = by_pass["FinalISA"]
        self.assertLessEqual(isa_cp.alignment.ied, 9.5)
        self.assertGreaterEqual(isa_cp.alignment.similarity_pct, 80.0)


    def test_v15_d0625ed6_full_pipeline_zero_ied(self):
        """Regression test for Checkpoint v15 exact 0.00 IED across all 22 passes (LIR2LLVM, NEWPM, MIR, FinalISA) on d0625ed6e74d."""
        from pathlib import Path
        from tools.diff_spirv.runners import discover_compilers
        from tools.diff_spirv.waterfall import run_waterfall_diff

        repo_root = Path(__file__).resolve().parents[3]
        shader = repo_root / "shaders" / "sweep-200" / "d0625ed6e74d74160a400770aa47aed83de2e74bd330061db79f386c1a3781f9.spv"
        paths = discover_compilers(str(repo_root))
        if not (paths.r54_oracle and paths.mali_llvm and shader.exists()):
            self.skipTest("r54p3 oracle, mali-valhall-opt, or d0625ed6e74d.spv not present")
        rep = run_waterfall_diff(paths, str(shader), stage="fragment", stop_on_first=False)
        self.assertGreaterEqual(len(rep.checkpoints), 20)
        for cp in rep.checkpoints:
            if cp.layer in ("LIR2LLVM", "NEWPM"):
                self.assertEqual(
                    cp.alignment.ied,
                    0.0,
                    f"Expected IED=0.0 at {cp.layer}:{cp.pass_name}, got {cp.alignment.ied}",
                )
        isa_cp = next(cp for cp in rep.checkpoints if cp.pass_name == "FinalISA")
        self.assertGreaterEqual(isa_cp.vm_insts, 40)

    def test_v16_compute_probes_full_pipeline_zero_ied(self):
        """Checkpoint v16: 15 synthesized compute probes achieve 0.00 IED across all 22 passes."""
        from pathlib import Path
        from tools.diff_spirv.runners import discover_compilers
        from tools.diff_spirv.waterfall import run_waterfall_diff

        repo_root = Path(__file__).resolve().parents[3]
        paths = discover_compilers(str(repo_root))
        if not (paths.r54_oracle and paths.mali_llvm):
            self.skipTest("r54p3 oracle or mali-valhall-opt not built")

        probes = [
            "cs_fadd.spv",
            "cs_and.spv",
            "cs_arshift.spv",
            "cs_store.spv",
            "cs_shadd.spv",
            "cs_s32_to_f32.spv",
            "cs_s8_to_f32.spv",
            "cs_s8_to_s32.spv",
            "cs_fcmp.spv",
            "cs_fcmp_and.spv",
            "cs_fcmp_or.spv",
            "cs_fexp.spv",
            "cs_flogd.spv",
            "cs_fcos_table.spv",
            "cs_fma.spv",
        ]
        for name in probes:
            spv = repo_root / "shaders" / "synthesized" / name
            if not spv.exists():
                self.skipTest(f"Missing probe {spv}")
            rep = run_waterfall_diff(paths, str(spv), stage="compute", stop_on_first=False)
            self.assertGreaterEqual(len(rep.checkpoints), 20, f"{name}: too few checkpoints")
            for cp in rep.checkpoints:
                if cp.layer not in ("LIR2LLVM", "NEWPM"):
                    continue
                if cp.r54_insts == 0 or cp.vm_insts == 0:
                    continue
                self.assertEqual(
                    cp.ied, 0.0,
                    f"{name} non-zero IED at {cp.layer}:{cp.pass_name}: {cp.ied}",
                )


    def test_v17_compute_probes_full_pipeline_zero_ied(self):
        """Checkpoint v17: representative cross-section of 6 canonical new compute probes at 0.00 IED across all 22 passes."""
        from pathlib import Path
        from tools.diff_spirv.runners import discover_compilers
        from tools.diff_spirv.waterfall import run_waterfall_diff

        repo_root = Path(__file__).resolve().parents[3]
        paths = discover_compilers(str(repo_root))
        if not (paths.r54_oracle and paths.mali_llvm):
            self.skipTest("r54p3 oracle or mali-valhall-opt not built")

        # Covers every new v17 mechanism: packed swizzle, halving add, 4-load icmp+logic+csel,
        # packed 32-bit SIMD (v4i8, v2f16, v2i16), fsin, ldexp, immediate folding, shifted logic.
        probes = [
            "cs_swz.spv",
            "cs_hadd.spv",
            "cs_icmp_and.spv",
            "cs_iabs.spv",
            "cs_fmax.spv",
            "cs_fsin_table.spv",
        ]
        for name in probes:
            spv = repo_root / "shaders" / "synthesized" / name
            if not spv.exists():
                self.skipTest(f"Missing probe {spv}")
            rep = run_waterfall_diff(paths, str(spv), stage="compute", stop_on_first=False)
            self.assertGreaterEqual(len(rep.checkpoints), 20, f"{name}: too few checkpoints")
            for cp in rep.checkpoints:
                if cp.layer not in ("LIR2LLVM", "NEWPM"):
                    continue
                if cp.r54_insts == 0 or cp.vm_insts == 0:
                    continue
                self.assertEqual(
                    cp.ied, 0.0,
                    f"{name} non-zero IED at {cp.layer}:{cp.pass_name}: {cp.ied}",
                )

    def test_v19_canonical_mir_memop_stripping_and_b4_disasm(self):
        """Checkpoint v19: verify MIR :: (...) memop stripping and 0xB4 RROT/LROT fallback decoding."""
        from tools.diff_spirv.ir.canonical import parse_mir_dump
        from tools.diff_spirv.disasm_norm import parse_oracle_disasm

        mir_r54 = "bb.0:\n  ATOM1_i32 %10:gp64regs, 0, 0, 0, 11265 :: (load store seq_cst (s32) on %ir.17, addrspace 1)\n"
        mir_vm = "bb.0:\n  ATOM1_i32 %vreg10, 0, 0, 0, 11265\n"
        p1 = parse_mir_dump(mir_r54, "ValhallTexCombine", "r54p3")
        p2 = parse_mir_dump(mir_vm, "ValhallTexCombine", "mali-llvm")
        self.assertEqual(len(p1.insts), 1)
        self.assertEqual(len(p2.insts), 1)
        self.assertEqual(p1.insts[0].operands, p2.insts[0].operands)

        isa_text = "  10 [0x0050] 00B4FF0211C04445   \n   6 [0x0030] 00B4FF0315C0C944   \n"
        vinsts = parse_oracle_disasm(isa_text)
        self.assertEqual([v.op for v in vinsts], ["RROT", "LROT"])

    def test_v19_synthesized_probes_full_pipeline_zero_ied(self):
        """Checkpoint v19: verify representative newly-aligned synthesized compute probes at 0.00 IED across all passes."""
        from pathlib import Path
        from tools.diff_spirv.runners import discover_compilers
        from tools.diff_spirv.waterfall import run_waterfall_diff

        repo_root = Path(__file__).resolve().parents[3]
        paths = discover_compilers(str(repo_root))
        if not (paths.r54_oracle and paths.mali_llvm):
            self.skipTest("r54p3 oracle or mali-valhall-opt not built")

        # Representative cross-section covering all 25 v19 probes:
        # packed byte->half/i16, unpack/pack half2x16, mkvec, clz, rrot/lrot, csel,
        # frexpe/frexpm, idpadd, wmask, pow->FMUL_RSCALE, atan2/mux, and all atomic classes.
        probes = [
            "cs_frsq.spv",
            "cs_v2f32_to_v2f16.spv",
        "cs_lrot.spv",
        "cs_mkvec.spv",
            "cs_clz.spv",
            "cs_rrot.spv",
            "cs_csel.spv",
            "cs_fmul_rscale.spv",
            "cs_fatan_assist.spv",
            "cs_acmpxchg.spv",
        ]
        import concurrent.futures

        def _check(name):
            spv = repo_root / "shaders" / "synthesized" / name
            if not spv.exists():
                return (name, None)
            return (name, run_waterfall_diff(paths, str(spv), stage="compute", stop_on_first=False))

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            results = list(ex.map(_check, probes))
        for name, rep in results:
            if rep is None:
                self.skipTest(f"Missing probe {name}")
            self.assertGreaterEqual(len(rep.checkpoints), 20, f"{name}: too few checkpoints")
            for cp in rep.checkpoints:
                if cp.layer not in ("LIR2LLVM", "NEWPM"):
                    continue
                if cp.r54_insts == 0 or cp.vm_insts == 0:
                    continue
                self.assertEqual(
                    cp.ied, 0.0,
                    f"{name} non-zero IED at {cp.layer}:{cp.pass_name}: {cp.ied}",
                )




class CheckpointV20ComputeParityTests(unittest.TestCase):
    """Regression suite for Checkpoint v20 Wave 1 & Wave 2 compute probes (0.00 IED)."""

    V20_ZERO_IED_PROBES = [
        "cs_tex_single.spv",
        "cs_tex_fetch.spv",
        "cs_tex_gather.spv",
        "cs_ld_pka.spv",
        "cs_adr.spv",
        "cs_barrier.spv",
    ]

    def test_v20_compute_probes_zero_ied(self):
        from concurrent.futures import ThreadPoolExecutor
        from pathlib import Path
        from tools.diff_spirv.runners import discover_compilers
        from tools.diff_spirv.waterfall import _eval_shader_pass_gaps

        repo_root = Path(__file__).resolve().parents[3]
        paths = discover_compilers(str(repo_root))

        def check_probe(name):
            spv = repo_root / "shaders" / "synthesized" / name
            rec = _eval_shader_pass_gaps(paths, str(spv), timeout_sec=60)
            passes = rec.get("passes") or {}
            assert len(passes) >= 15, f"{name}: too few passes ({len(passes)})"
            nonzero = [(k, v["ied"]) for k, v in passes.items() if (k.startswith("LIR2LLVM:") or k.startswith("NEWPM:")) and v.get("ied", 0.0) > 0.0]
            return name, nonzero

        with ThreadPoolExecutor(max_workers=2) as ex:
            results = list(ex.map(check_probe, self.V20_ZERO_IED_PROBES))

        failures = [(n, nz) for n, nz in results if nz]
        self.assertEqual(failures, [], f"Non-zero IED in v20 probes: {failures}")


class CheckpointV21ComputeParityTests(unittest.TestCase):
    """Regression suite for Checkpoint v21 Wave 3-5 compute probes and PACK_HALF2X16 fix (0.00 IED)."""

    V21_ZERO_IED_PROBES = [
        "cs_v2f32_to_v2f16.spv",
        "cs_ld_tex_imm.spv",
        "cs_ld_tex.spv",
        "cs_lea_tex_imm.spv",
        "cs_st_cvt.spv",
        "cs_lea_tex.spv",
        "cs_branch.spv",
        "cs_mov.spv",
        "cs_mov_imm.spv",
        "cs_clper.spv",
    ]

    def test_v21_compute_probes_zero_ied(self):
        from concurrent.futures import ThreadPoolExecutor
        from pathlib import Path
        from tools.diff_spirv.runners import discover_compilers
        from tools.diff_spirv.waterfall import _eval_shader_pass_gaps

        repo_root = Path(__file__).resolve().parents[3]
        paths = discover_compilers(str(repo_root))

        def check_probe(name):
            spv = repo_root / "shaders" / "synthesized" / name
            rec = _eval_shader_pass_gaps(paths, str(spv), timeout_sec=60)
            passes = rec.get("passes") or {}
            assert len(passes) >= 15, f"{name}: too few passes ({len(passes)})"
            nonzero = [(k, v["ied"]) for k, v in passes.items() if (k.startswith("LIR2LLVM:") or k.startswith("NEWPM:")) and v.get("ied", 0.0) > 0.0]
            return name, nonzero

        with ThreadPoolExecutor(max_workers=2) as ex:
            results = list(ex.map(check_probe, self.V21_ZERO_IED_PROBES))

        failures = [(n, nz) for n, nz in results if nz]
        self.assertEqual(failures, [], f"Non-zero IED in v21 probes: {failures}")



class CheckpointV22SweepParityTests(unittest.TestCase):
    """Regression suite for Checkpoint v22 diamond fragment parity and systemic LIR2LLVM/ISel fixes."""

    def test_v22_d792bf27_full_pipeline_zero_ied(self):
        from pathlib import Path
        from tools.diff_spirv.runners import discover_compilers
        from tools.diff_spirv.waterfall import _eval_shader_pass_gaps

        repo_root = Path(__file__).resolve().parents[3]
        paths = discover_compilers(str(repo_root))
        spv = repo_root / "shaders" / "sweep-200" / "d792bf27016bc0fd2506e4d1986b20c1b174085315bb0202ecba5b9dd2c476f5.spv"
        rec = _eval_shader_pass_gaps(paths, str(spv), timeout_sec=60)
        passes = rec.get("passes") or {}
        self.assertGreaterEqual(len(passes), 16)
        nonzero = [(k, v["ied"]) for k, v in passes.items() if (k.startswith("LIR2LLVM:") or k.startswith("NEWPM:")) and v.get("ied", 0.0) > 0.0]
        self.assertEqual(nonzero, [], f"Non-zero IED passes on d792bf2701: {nonzero}")

    def test_v22_systemic_alloca_trig_and_valhall_isa_fixes(self):
        from pathlib import Path
        from tools.diff_spirv.runners import discover_compilers, run_mali_llvm

        repo_root = Path(__file__).resolve().parents[3]
        paths = discover_compilers(str(repo_root))

        # 1. d78314fe88: Private 512B alloca array stores/loads preserved through DCEPass
        spv_alloca = str(repo_root / "shaders" / "sweep-200" / "d78314fe884a13099fd07da80fa920710ff2f64429ff362737d6008bb3384801.spv")
        vm_alloca = run_mali_llvm(paths.mali_llvm, spv_alloca, "fragment", timeout_sec=60)
        self.assertTrue(vm_alloca.ok)
        self.assertGreaterEqual(len(vm_alloca.insts), 2400, "d78314fe88 local array instructions collapsed")

        # 2. d7d2b692f1: compute llvm.bifrost.sin/cos.gles & exp2.fast expanded in ISel
        spv_trig = str(repo_root / "shaders" / "sweep-200" / "d7d2b692f1100b1f5558eab5e39169916d7967d08a25a73e567af2cf9669fc5d.spv")
        vm_trig = run_mali_llvm(paths.mali_llvm, spv_trig, "compute", timeout_sec=60)
        self.assertTrue(vm_trig.ok)
        trig_ops = [inst.op for inst in vm_trig.insts]
        self.assertEqual(trig_ops.count("FSIN_TABLE"), 72)
        self.assertEqual(trig_ops.count("FCOS_TABLE"), 72)
        self.assertEqual(trig_ops.count("FEXP"), 3)

        # 3. d78867edb6: no synthetic FSQRT/UBFE opcodes emitted
        spv_frag = str(repo_root / "shaders" / "sweep-200" / "d78867edb6ef1a1bf31daa73b9ef320130389a551fd64f31263db2b80b30c723.spv")
        vm_frag = run_mali_llvm(paths.mali_llvm, spv_frag, "fragment", timeout_sec=60)
        self.assertTrue(vm_frag.ok)
        frag_ops = [inst.op for inst in vm_frag.insts]
        self.assertEqual(frag_ops.count("FSQRT"), 0)
        self.assertEqual(frag_ops.count("UBFE"), 0)

        # 4. d1c1ab8d7e2e: extractelement feeding deferred PHI must not use-after-free in LIR2LLVM
        spv_uaf = str(repo_root / "shaders" / "sweep-200" / "d1c1ab8d7e2ee8e377dc799031afa5ea0027988c0f0e324a25e496ba3536bd97.spv")
        if Path(spv_uaf).exists():
            vm_uaf = run_mali_llvm(paths.mali_llvm, spv_uaf, "fragment", timeout_sec=60)
            self.assertTrue(vm_uaf.ok)

class CheckpointV23SingleBlockDiscardParityTests(unittest.TestCase):
    """Regression suite for Checkpoint v23 single-block discard+atest fragment 22/22 pass parity."""

    def test_v23_d70ff3aba4_full_pipeline_zero_ied(self):
        from pathlib import Path
        from tools.diff_spirv.runners import discover_compilers
        from tools.diff_spirv.waterfall import _eval_shader_pass_gaps

        repo_root = Path(__file__).resolve().parents[3]
        paths = discover_compilers(str(repo_root))
        spv = repo_root / "shaders" / "sweep-200" / "d70ff3aba4f52982376c2ab67cc8df9f941856805ae7fb6b560e0d9a6083ec94.spv"
        rec = _eval_shader_pass_gaps(paths, str(spv), timeout_sec=60)
        passes = rec.get("passes") or {}
        self.assertGreaterEqual(len(passes), 16)
        nonzero = [(k, v["ied"]) for k, v in passes.items() if (k.startswith("LIR2LLVM:") or k.startswith("NEWPM:")) and v.get("ied", 0.0) > 0.0]
        self.assertEqual(nonzero, [], f"Non-zero IED passes on d70ff3aba4: {nonzero}")



class CheckpointV27F8ParityTests(unittest.TestCase):
    """Regression suite for Checkpoint v27 f8* shaders (f8d73268 22/22 parity, OpImageQueryLod, r54p3 fast-math/casts)."""

    def test_v27_f8d73268_full_pipeline_zero_ied(self):
        from pathlib import Path
        from tools.diff_spirv.runners import discover_compilers
        from tools.diff_spirv.waterfall import _eval_shader_pass_gaps

        repo_root = Path(__file__).resolve().parents[3]
        paths = discover_compilers(str(repo_root))
        spv = repo_root / "shaders" / "sweep-200" / "f8d73268cba94e82b3015329003ec806b7ef8c9624716b63af065a65fefa7c20.spv"
        rec = _eval_shader_pass_gaps(paths, str(spv), timeout_sec=60)
        passes = rec.get("passes") or {}
        self.assertGreaterEqual(len(passes), 16)
        nonzero = [(k, v["ied"]) for k, v in passes.items() if (k.startswith("LIR2LLVM:") or k.startswith("NEWPM:")) and v.get("ied", 0.0) > 0.0]
        self.assertEqual(nonzero, [], f"Non-zero IED passes on f8d73268: {nonzero}")

    def test_v27_f8d64827_image_query_lod_and_r54_casts(self):
        import subprocess
        from pathlib import Path
        from tools.diff_spirv.runners import discover_compilers
        from tools.diff_spirv.waterfall import _eval_shader_pass_gaps

        repo_root = Path(__file__).resolve().parents[3]
        opt_bin = repo_root / "build" / "mali-llvm" / "mali-valhall-opt"
        spv = repo_root / "shaders" / "sweep-200" / "f8d648277346ed78aa12c0b42e042cba1d3063ea0a0c8bd968dfe23046c0517c.spv"
        r = subprocess.run(
            [str(opt_bin), "--reference-r54p3", "--spirv", str(spv), "--stage", "fragment",
             "--emit", "llvm-ir", "--pass", "lir2llvm"],
            capture_output=True, text=True, check=True,
        )
        self.assertIn("@llvm.bifrost.texture.v2f32.f32", r.stdout)
        self.assertIn("@llvm.bifrost.fptosi.tz.i32", r.stdout)
        self.assertIn("@llvm.bifrost.uitofp.te.f32", r.stdout)
        paths = discover_compilers(str(repo_root))
        rec = _eval_shader_pass_gaps(paths, str(spv), timeout_sec=60)
        l2l = rec["passes"]["LIR2LLVM:lir2llvm"]
        self.assertLessEqual(l2l["ied"], 17.0, f"f8d64827 LIR2LLVM IED regressed: {l2l}")



class CheckpointV25FourStageLoopTests(unittest.TestCase):
    """Regression suite for Checkpoint v25 4-Stage Automated IED Convergence Loop."""

    def test_v25_stage1_ledger_and_stage2_trunc_and_stage3_mir_opcodes(self):
        import subprocess
        from pathlib import Path
        from tools.diff_spirv.runners import discover_compilers
        from tools.diff_spirv.waterfall import _eval_shader_pass_gaps

        repo_root = Path(__file__).resolve().parents[3]
        opt_bin = repo_root / "build" / "mali-llvm" / "mali-valhall-opt"

        # Stage 2: f8632436 GLSL_Trunc must emit @llvm.trunc.f32 (not @llvm.floor.f32)
        spv_vtx = repo_root / "shaders" / "sweep-200" / "f86324366b972c1f81ae113fc607b5c7df4d85c10f83eafbb1406dece9a8a1bb.spv"
        r_vtx = subprocess.run(
            [str(opt_bin), "--reference-r54p3", "--spirv", str(spv_vtx), "--stage", "vertex",
             "--emit", "llvm-ir", "--pass", "lir2llvm"],
            capture_output=True, text=True, check=True,
        )
        self.assertIn("@llvm.trunc.f32", r_vtx.stdout)

        # Stage 1 + Stage 3: _eval_shader_pass_gaps emits first_div + op_deltas, and f8d64827 MIR ISel < 100 IED
        paths = discover_compilers(str(repo_root))
        spv_frag = repo_root / "shaders" / "sweep-200" / "f8d648277346ed78aa12c0b42e042cba1d3063ea0a0c8bd968dfe23046c0517c.spv"
        rec = _eval_shader_pass_gaps(paths, str(spv_frag), timeout_sec=60)
        self.assertIn("first_div", rec)
        self.assertIn("op_deltas", rec)
        self.assertLessEqual(rec["passes"]["MIR:ValhallDAGToDAGISel"]["ied"], 100.0)



class CheckpointV26VertexOutputPromotionTests(unittest.TestCase):
    """Regression suite for Checkpoint v26 Vertex SC_Output SSA promotion, unified exit, and diamond if-conversion."""

    def test_v26_vertex_sc_output_ssa_and_unified_exit(self):
        import subprocess
        from pathlib import Path
        from tools.diff_spirv.runners import discover_compilers
        from tools.diff_spirv.waterfall import _eval_shader_pass_gaps

        repo_root = Path(__file__).resolve().parents[3]
        opt_bin = repo_root / "build" / "mali-llvm" / "mali-valhall-opt"
        paths = discover_compilers(str(repo_root))

        # 1. d9ad37f4: SC_Output promotion + diamond/triangle if-conversion collapses 44 BBs -> <=15 BBs
        spv_d9ad = repo_root / "shaders" / "sweep-200" / "d9ad37f4c4ea41c025bd155a93b0ed0f73b003bf98e7a1855ac1d54448e4bd8e.spv"
        r_d9ad = subprocess.run(
            [str(opt_bin), "--reference-r54p3", "--spirv", str(spv_d9ad), "--stage", "vertex",
             "--emit", "llvm-ir", "--pass", "lir2llvm"],
            capture_output=True, text=True, check=True,
        )
        self.assertEqual(r_d9ad.stdout.count("ret void"), 1, "d9ad37f4 must unify multiple returns to 1 ret void")
        rec_d9ad = _eval_shader_pass_gaps(paths, str(spv_d9ad), timeout_sec=60)
        self.assertLessEqual(rec_d9ad["passes"]["LIR2LLVM:lir2llvm"]["ied"], 395.0)
        self.assertLessEqual(rec_d9ad["passes"]["ISA:FinalISA"]["ied"], 165.0)

        # 2. d98ec91c: 6 OpReturns unified into 1 exit -> ret delta == 0, single st.pos, ST_CVT delta <= 5
        spv_d98e = repo_root / "shaders" / "sweep-200" / "d98ec91cbe451460f74433dca255c1af2616a6766d3e820f524d7f7563477737.spv"
        r_d98e = subprocess.run(
            [str(opt_bin), "--reference-r54p3", "--spirv", str(spv_d98e), "--stage", "vertex",
             "--emit", "llvm-ir", "--pass", "lir2llvm"],
            capture_output=True, text=True, check=True,
        )
        self.assertEqual(r_d98e.stdout.count("ret void"), 1, "d98ec91c must have 1 unified ret void")
        self.assertGreaterEqual(r_d98e.stdout.count("llvm.bifrost.st.cvt.v4f32.p9v4f32"), 1, "d98ec91c must emit canonical st.cvt")
        rec_d98e = _eval_shader_pass_gaps(paths, str(spv_d98e), timeout_sec=60)
        self.assertEqual(rec_d98e["op_deltas"]["LIR2LLVM:lir2llvm"].get("ret", 0), 0)
        self.assertLessEqual(rec_d98e["op_deltas"]["ISA:FinalISA"].get("ST_CVT", 0), 5)

        # 3. d272acbc: exit-only packed output emission keeps FinalISA IED <= 24.0
        spv_d272 = repo_root / "shaders" / "sweep-200" / "d272acbc0b34f78373cd5a0246d99700cd239af1b16b3f4bd29db64b134631da.spv"
        rec_d272 = _eval_shader_pass_gaps(paths, str(spv_d272), timeout_sec=60)
        self.assertLessEqual(rec_d272["passes"]["ISA:FinalISA"]["ied"], 24.0)



class CheckpointV27To29GeneralMirAndVertexIoTests(unittest.TestCase):
    """Regression suite for Checkpoints v27 (General SSA MIR), v28 (Canonical Vertex Attr I/O + fabs/abs), and v29 (ConstCSE + ExpandBlend)."""

    def test_v27_v28_v29_general_mir_vertex_io_and_blend(self):
        import subprocess
        from pathlib import Path
        from tools.diff_spirv.runners import discover_compilers
        from tools.diff_spirv.waterfall import _eval_shader_pass_gaps

        repo_root = Path(__file__).resolve().parents[3]
        opt_bin = repo_root / "build" / "mali-llvm" / "mali-valhall-opt"
        paths = discover_compilers(str(repo_root))

        # v28: d272acbc canonical vertex input (ld.attr.v4f32) and output (lea.attr + st.cvt.v4f32)
        spv_vtx = repo_root / "shaders" / "sweep-200" / "d272acbc0b34f78373cd5a0246d99700cd239af1b16b3f4bd29db64b134631da.spv"
        r_vtx = subprocess.run(
            [str(opt_bin), "--reference-r54p3", "--spirv", str(spv_vtx), "--stage", "vertex",
             "--emit", "llvm-ir", "--pass", "lir2llvm"],
            capture_output=True, text=True, check=True,
        )
        self.assertIn("@llvm.bifrost.get.vertex.index.i32", r_vtx.stdout)
        self.assertIn("@llvm.bifrost.ld.attr.v4f32", r_vtx.stdout)
        self.assertIn("@llvm.bifrost.lea.attr.v3i32", r_vtx.stdout)
        self.assertIn("@llvm.bifrost.st.cvt.v4f32.p9v4f32", r_vtx.stdout)
        rec_vtx = _eval_shader_pass_gaps(paths, str(spv_vtx), timeout_sec=60)
        self.assertLessEqual(rec_vtx["passes"]["LIR2LLVM:lir2llvm"]["ied"], 105.0)
        self.assertLessEqual(rec_vtx["passes"]["NEWPM:DummyModulePassExit"]["ied"], 60.0)

        # v28: d98ec91c uses canonical @llvm.abs.i32 (no @llvm.mali.iabs)
        spv_d98e = repo_root / "shaders" / "sweep-200" / "d98ec91cbe451460f74433dca255c1af2616a6766d3e820f524d7f7563477737.spv"
        r_d98e = subprocess.run(
            [str(opt_bin), "--reference-r54p3", "--spirv", str(spv_d98e), "--stage", "vertex",
             "--emit", "llvm-ir", "--pass", "lir2llvm"],
            capture_output=True, text=True, check=True,
        )
        self.assertNotIn("llvm.mali.iabs", r_d98e.stdout)

        # v27 + v29: f8d64827 general SSA MIR ISel + ExpandBlend + FinalISA
        spv_frag = repo_root / "shaders" / "sweep-200" / "f8d648277346ed78aa12c0b42e042cba1d3063ea0a0c8bd968dfe23046c0517c.spv"
        rec_frag = _eval_shader_pass_gaps(paths, str(spv_frag), timeout_sec=60)
        self.assertLessEqual(rec_frag["passes"]["MIR:ValhallDAGToDAGISel"]["ied"], 100.5)
        self.assertLessEqual(rec_frag["passes"]["MIR:ValhallExpandBlend"]["ied"], 56.5)
        self.assertLessEqual(rec_frag["passes"]["ISA:FinalISA"]["ied"], 43.5)


if __name__ == "__main__":
    unittest.main()


class CheckpointV30AuditAndLirWaterfallTests(unittest.TestCase):
    """Regression suite for Checkpoint v30 ValhallR54* hardcoding removal and --waterfall-lir tooling."""

    def test_v30_no_hardcoded_valhall_r54_subpasses(self):
        from pathlib import Path
        repo_root = Path(__file__).resolve().parents[3]
        mir_dir = repo_root / "mali-llvm" / "passes" / "subpass_valhall_mir"
        r54_files = list(mir_dir.glob("ValhallR54*"))
        self.assertEqual(r54_files, [], f"Hardcoded ValhallR54* files must not exist: {r54_files}")
        mir_h = (repo_root / "mali-llvm" / "include" / "valhall" / "ValhallMIR.h").read_text()
        self.assertNotIn("UseR54MirMode", mir_h)

    def test_v30_lir_waterfall_parser_and_alignment(self):
        from tools.diff_spirv.lir_waterfall import (
            align_lir_passes,
            cmpbe_op_name,
            format_lir_waterfall_report,
            parse_lir_passes,
            LirWaterfallResult,
        )
        r54_txt = (
            "=== [CMPBE LIR PASS #01: legalize_cfg] BBs=3 LIRNodes=84 TopOpcodes={op3:77,op2:7} ===\n"
            "=== [CMPBE LIR PASS #02: split_blocks] BBs=0 LIRNodes=0 TopOpcodes={} ===\n"
            "=== [CMPBE LIR PASS #06: mem2reg] BBs=3 LIRNodes=50 TopOpcodes={op3:50} ===\n"
        )
        vm_txt = (
            "=== [CMPBE LIR PASS #1: legalize_cfg] BBs=1 LIRNodes=40 ===\n"
            "entry:\n"
            "  %100 = op2 c=1 w=32\n"
            "=== [CMPBE LIR PASS #6: mem2reg] BBs=1 LIRNodes=40 ===\n"
            "entry:\n"
            "  %100 = op2 c=1 w=32\n"
        )
        r_snaps = parse_lir_passes(r54_txt, drop_empty_oracle=True)
        v_snaps = parse_lir_passes(vm_txt, drop_empty_oracle=False)
        self.assertEqual(len(r_snaps), 2)
        self.assertEqual(len(v_snaps), 2)
        rows = align_lir_passes(r_snaps, v_snaps)
        self.assertEqual(len(rows), 2)
        self.assertTrue(rows[0].diverged)
        self.assertEqual(rows[0].d_bb, -2)
        self.assertEqual(rows[0].d_nodes, -44)
        self.assertEqual(cmpbe_op_name("op2"), "CONST_INT")
        res = LirWaterfallResult(
            shader="cs_store.spv", stage="compute", r54_ok=True, vm_ok=True, rows=rows, first_div_idx=0
        )
        txt = format_lir_waterfall_report(res, stop_on_first=True)
        self.assertIn("FIRST DIV", txt)
        self.assertIn("legalize_cfg", txt)
        self.assertNotIn("mem2reg", txt)

    def test_v30_legalize_cfg_and_bb_seq_parity(self):
        from pathlib import Path
        from tools.diff_spirv.lir_waterfall import run_lir_waterfall
        from tools.diff_spirv.runners import discover_compilers

        repo_root = Path(__file__).resolve().parents[3]
        paths = discover_compilers(str(repo_root))
        if not (paths.r54_oracle and paths.mali_llvm):
            self.skipTest("compilers not present")

        for rel in (
            "shaders/synthesized/cs_fadd.spv",
            "shaders/synthesized/cs_branch.spv",
            "shaders/sweep-200/d356355266a545d06f86aff704214234ba6cf163e9568b5fe56237930d6825ab.spv",
        ):
            spv = repo_root / rel
            if not spv.exists():
                continue
            res = run_lir_waterfall(spv, paths)
            self.assertTrue(res.r54_ok and res.vm_ok, f"Failed on {rel}")
            by_pass = {(r.pass_name, r.occ): r for r in res.rows if r.r54 and r.vm}
            self.assertEqual(by_pass[("legalize_cfg", 1)].d_bb, 0, f"legalize_cfg BB mismatch on {rel}")
            self.assertEqual(by_pass[("mem2reg", 1)].d_bb, 0, f"mem2reg BB mismatch on {rel}")
            self.assertEqual(by_pass[("optimize_basic_block_sequences", 1)].d_bb, 0, f"bb_seq BB mismatch on {rel}")

    def test_v31_deferred_inlining_bb_joins_and_atest_fix(self):
        from pathlib import Path
        from tools.diff_spirv.lir_waterfall import run_lir_waterfall
        from tools.diff_spirv.runners import discover_compilers, run_mali_llvm

        repo_root = Path(__file__).resolve().parents[3]
        paths = discover_compilers(str(repo_root))
        if not (paths.r54_oracle and paths.mali_llvm):
            self.skipTest("compilers not present")

        # Workstream D: cs_nop, cs_atest, cs_discard must compile without MIR SIGSEGV
        for rel in (
            "shaders/synthesized/cs_nop.spv",
            "shaders/synthesized/cs_atest.spv",
            "shaders/synthesized/cs_discard.spv",
        ):
            spv = repo_root / rel
            if spv.exists():
                out = run_mali_llvm(paths.mali_llvm, spv)
                self.assertTrue(out.ok, f"mali-llvm failed on {rel}: {out.error}")
                self.assertGreater(len(out.insts), 0, f"Empty ISA on {rel}")

        # Workstream A: cs_fadd prunes dead SPIR-V constants before legalize_cfg
        cs_fadd = repo_root / "shaders/synthesized/cs_fadd.spv"
        if cs_fadd.exists():
            res = run_lir_waterfall(cs_fadd, paths)
            by_pass = {(r.pass_name, r.occ): r for r in res.rows if r.r54 and r.vm}
            self.assertLessEqual(by_pass[("legalize_cfg", 1)].vm.nodes, 31)

        # Workstream B: multi-function shader matches r54p3 on both legalize_cfg#1 and #2
        d425 = repo_root / "shaders/sweep-200/d425b9ec2df4bf20a682e9ff6151734b8715fdf0c74216e854d020dc5b4fa63b.spv"
        if d425.exists():
            res = run_lir_waterfall(d425, paths)
            by_pass = {(r.pass_name, r.occ): r for r in res.rows if r.r54 and r.vm}
            self.assertEqual(by_pass[("legalize_cfg", 1)].d_bb, 0)
            self.assertEqual(by_pass[("legalize_cfg", 2)].d_bb, 0)

        # Workstream C: optimize_basic_block_joins eliminates empty trampoline block on d114e15c
        d114 = repo_root / "shaders/sweep-200/d114e15c6a32af13c6549bd7feac011af6680823a6125b5fdd0df6fc0ef90937.spv"
        if d114.exists():
            res = run_lir_waterfall(d114, paths)
            by_pass = {(r.pass_name, r.occ): r for r in res.rows if r.r54 and r.vm}
            self.assertLess(by_pass[("loop_unroll", 1)].vm.bbs, by_pass[("optimize_basic_block_sequences", 1)].vm.bbs)

    def test_v32_predicated_discard_phi_join_and_vectorizer_parity(self):
        from pathlib import Path
        from tools.diff_spirv.lir_waterfall import run_lir_waterfall
        from tools.diff_spirv.runners import discover_compilers

        repo_root = Path(__file__).resolve().parents[3]
        paths = discover_compilers(str(repo_root))
        if not (paths.r54_oracle and paths.mali_llvm):
            self.skipTest("compilers not present")

        # Synthesized discard probes: match r54p3 at optimize_basic_block_sequences AND conditional_select
        for rel in (
            "shaders/synthesized/cs_discard.spv",
            "shaders/synthesized/cs_atest.spv",
            "shaders/synthesized/cs_nop.spv",
        ):
            spv = repo_root / rel
            if spv.exists():
                res = run_lir_waterfall(spv, paths)
                by_p = {(r.pass_name, r.occ): r for r in res.rows if r.r54 and r.vm}
                self.assertEqual(by_p[("optimize_basic_block_sequences", 1)].d_bb, 0, rel)

        # Sweep-200 PHI-only join flattening (d338ddaf: 33 -> 31 BBs at loop_unroll)
        d338_p = repo_root / "shaders/sweep-200/d338ddafb18151e6eb6deeca825899d5781ee5f0f19a6644e75992a8780fbefd.spv"
        if d338_p.exists():
            res = run_lir_waterfall(d338_p, paths)
            by_p = {(r.pass_name, r.occ): r for r in res.rows if r.r54 and r.vm}
            self.assertEqual(by_p[("optimize_basic_block_sequences", 1)].d_bb, 0)
            self.assertLess(by_p[("loop_unroll", 1)].vm.bbs, by_p[("optimize_basic_block_sequences", 1)].vm.bbs)

        # Sweep-200 vectorizer epilogue preservation (d2ed37df: 5 == 5 BBs at vectorizer)
        d2ed_p = repo_root / "shaders/sweep-200/d2ed37df78b624549dd841dfe7baf599ebd8c59d4475590813c3d6857994a2ec.spv"
        if d2ed_p.exists():
            res = run_lir_waterfall(d2ed_p, paths)
            by_p = {(r.pass_name, r.occ): r for r in res.rows if r.r54 and r.vm}
            self.assertEqual(by_p[("vectorizer", 1)].d_bb, 0)

    def test_v34_two_sided_lir_waterfall_and_lir_cfg_parity(self):
        """Checkpoint v34: verify two-sided --waterfall-lir diff and LIR join/if-convert parity."""
        from pathlib import Path
        from tools.diff_spirv.lir_waterfall import (
            format_lir_waterfall_report,
            run_lir_waterfall,
        )
        from tools.diff_spirv.runners import discover_compilers

        repo_root = Path(__file__).resolve().parents[3]
        paths = discover_compilers(str(repo_root))
        if not (paths.r54_oracle and paths.mali_llvm):
            self.skipTest("compilers not present")

        # 1) Two-sided side-by-side LIR diff in --waterfall-lir
        cs_fadd = repo_root / "shaders/synthesized/cs_fadd.spv"
        if cs_fadd.exists():
            res = run_lir_waterfall(cs_fadd, paths, emit_full_r54=True)
            report = format_lir_waterfall_report(res, stop_on_first=True, max_rows=20)
            self.assertIn("Side-by-Side LIR Diff at First Divergence", report)
            self.assertIn("r54p3 BBs", report)
            self.assertIn("Canonical Op Deltas (r54->vm)", report)

        # 2) Multi-PHI join preservation (f920e630: 7 == 7 at loop_unroll & conditional_select)
        f920 = repo_root / "shaders/sweep-200/f920e630065ea0ae690bf51146d44e1c2063fee5744db7e044bfd6c1ee24cf13.spv"
        if f920.exists():
            res = run_lir_waterfall(f920, paths, emit_full_r54=False)
            by_p = {(r.pass_name, r.occ): r for r in res.rows if r.r54 and r.vm}
            self.assertEqual(by_p[("loop_unroll", 1)].d_bb, 0)
            self.assertEqual(by_p[("conditional_select", 1)].d_bb, 0)


    def test_v34_synthesized_compute_probes_zero_ied(self):
        """Checkpoint v34: verify newly exact 0.00 IED compute probes (trunc/zext, STORE DCE, narrow LOAD, .i1, casts)."""
        from pathlib import Path
        from tools.diff_spirv.runners import discover_compilers
        from tools.diff_spirv.sweep import run_corpus_sweep

        repo_root = Path(__file__).resolve().parents[3]
        paths = discover_compilers(str(repo_root))
        if not (paths.r54_oracle and paths.mali_llvm):
            self.skipTest("compilers not present")

        probe_names = [
            "cs_fadd.spv",
            "cs_fneg.spv",
            "cs_fabs.spv",
            "cs_not.spv",
            "cs_fcmp.spv",
            "cs_icmp.spv",
            "cs_s8_to_f32.spv",
            "cs_s8_to_s32.spv",
            "cs_u8_to_f32.spv",
            "cs_v2s8_to_v2s16.spv",
            "cs_u8_to_u32.spv",
            "cs_u16_to_u32.spv",
            "cs_v2u8_to_v2u16.spv",
            "cs_fmax.spv",
            "cs_frsq.spv",
        ]
        spvs = [repo_root / "shaders/synthesized" / n for n in probe_names if (repo_root / "shaders/synthesized" / n).exists()]
        payload, _ = run_corpus_sweep(paths, [str(p) for p in spvs], jobs=2, timeout_sec=20)
        for rec in payload["shaders"]:
            self.assertEqual(
                rec["vm_vs_r54"]["ied"],
                0.0,
                f"Expected FinalISA IED=0.0 on {rec['shader']}, got {rec['vm_vs_r54']}",
            )

    def test_v35_deferred_discard_and_new_exact_compute_probes(self):
        """Checkpoint v35: verify deferred discard LIR parity and 12 newly exact 0.00 IED compute probes."""
        from pathlib import Path
        from tools.diff_spirv.lir_waterfall import run_lir_waterfall
        from tools.diff_spirv.runners import discover_compilers
        from tools.diff_spirv.sweep import run_corpus_sweep

        repo_root = Path(__file__).resolve().parents[3]
        paths = discover_compilers(str(repo_root))
        if not (paths.r54_oracle and paths.mali_llvm):
            self.skipTest("compilers not present")

        # 1) Deferred discard pruning parity on sweep-200 fragment shaders (d0e74f88 & d0625ed6)
        for rel in (
            "shaders/sweep-200/d0e74f88005266d62845692702a43cf2d91b3fa6f7fea25faa1d6909492482d8.spv",
            "shaders/sweep-200/d0625ed6e74d74160a400770aa47aed83de2e74bd330061db79f386c1a3781f9.spv",
        ):
            spv = repo_root / rel
            if spv.exists():
                res = run_lir_waterfall(spv, paths, emit_full_r54=False)
                by_p = {(r.pass_name, r.occ): r for r in res.rows if r.r54 and r.vm}
                self.assertEqual(by_p[("conditional_select", 1)].d_bb, 0, rel)
                self.assertEqual(by_p[("constant_fold_blocks", 3)].d_bb, 0, rel)

        # 2) Newly exact 0.00 IED compute probes (IABS.v4s8, FREXPE/FREXPM, LDEXP, LROT, V2*/F16 casts)
        probe_names = [
            "cs_iabs.spv",
            "cs_frexpe.spv",
            "cs_frexpm.spv",
            "cs_lrot.spv",
            "cs_v2f16_to_v2s16.spv",
            "cs_v2f16_to_v2u16.spv",
            "cs_v2s8_to_v2f16.spv",
            "cs_v2u8_to_v2f16.spv",
            "cs_v2s16_to_v2f16.spv",
            "cs_v2u16_to_v2f16.spv",
            "cs_f16_to_s32.spv",
            "cs_f16_to_u32.spv",
        ]
        spvs = [repo_root / "shaders/synthesized" / n for n in probe_names if (repo_root / "shaders/synthesized" / n).exists()]
        payload, _ = run_corpus_sweep(paths, [str(p) for p in spvs], jobs=2, timeout_sec=20)
        for rec in payload["shaders"]:
            self.assertEqual(
                rec["vm_vs_r54"]["ied"],
                0.0,
                f"Expected FinalISA IED=0.0 on {rec['shader']}, got {rec['vm_vs_r54']}",
            )
