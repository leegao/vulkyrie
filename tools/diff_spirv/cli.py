"""CLI entrypoint for 3-way Valhall SPIR-V comparison, IED, sideband diff, and bisection."""

from __future__ import annotations

import argparse
import json
from collections import Counter
import os
from pathlib import Path
import sys
from typing import List, Optional

from .bisect_diff import run_bisect_sweep, run_bisect_tar_sweep, run_bisection
from .ied import align_ied, format_structural_diff
from .runners import (
    CompilerPaths,
    detect_spirv_stage,
    discover_compilers,
    run_mali_llvm,
    run_r54_oracle,
    run_r55_oracle,
)
from .sideband import format_sideband_comparison
from .passes.registry import discover_passes
from .passes.trace_diff import run_trace_shape_comparison
from .shrink import shrink_diverging_shader
from .sweep import run_corpus_sweep, run_tar_sample_sweep
from .lir_waterfall import format_lir_waterfall_report, run_lir_waterfall, run_lir_waterfall_sweep
from .waterfall import format_waterfall_report, run_pass_gap_sweep, run_waterfall_diff, run_waterfall_sweep


def _format_opcode_histogram(r54_insts, r55_insts, vm_insts) -> str:
    h54 = Counter(i.op for i in r54_insts)
    h55 = Counter(i.op for i in r55_insts)
    hvm = Counter(i.op for i in vm_insts)
    lines = [
        "--- 3-Way Opcode Histogram (ddk r54p3 vs libMali r55p0 vs mali-llvm) ---",
        f"  {'Opcode':<18} | {'ddk r54p3':>10} | {'r55p0':>10} | {'mali-llvm':>10} | {'vm - r54':>9}",
        "  " + "-" * 68,
    ]
    for op in sorted(set(h54) | set(h55) | set(hvm)):
        c54, c55, cvm = h54.get(op, 0), h55.get(op, 0), hvm.get(op, 0)
        delta = "==" if cvm == c54 else f"{cvm - c54:+d}"
        lines.append(f"  {op:<18} | {c54:10d} | {c55:10d} | {cvm:10d} | {delta:>9}")
    return "\n".join(lines)


def run_single_3way_diff(
    paths: CompilerPaths,
    spv_path: str,
    stage: str = "auto",
    timeout_sec: int = 20,
    max_rows: int = 60,
    show_raw: bool = False,
) -> int:
    """Run 3-way comparison on a single SPIR-V shader and print IED, sideband, and structural diffs."""
    stg = detect_spirv_stage(spv_path) if stage == "auto" else stage
    print("=" * 90)
    print(f" 3-WAY VALHALL DIFF: {os.path.basename(spv_path)} ({os.path.getsize(spv_path)} bytes) | STAGE: {stg}")
    print("=" * 90)

    r54 = run_r54_oracle(paths.r54_oracle, spv_path, stage=stg, timeout_sec=timeout_sec) if paths.r54_oracle else None
    r55 = run_r55_oracle(paths.r55_oracle, spv_path, stage=stg, timeout_sec=timeout_sec, lib_dir=paths.r55_lib_dir) if paths.r55_oracle else None
    vm = run_mali_llvm(paths.mali_llvm, spv_path, stage=stg, reference="r54p3", timeout_sec=timeout_sec) if paths.mali_llvm else None

    def _status(res, label):
        if res is None:
            return f"  - {label:<30}: <unavailable>"
        if not res.ok:
            return f"  - {label:<30}: FAILED ({res.error})"
        return f"  - {label:<30}: {len(res.insts):4d} insts ({res.elapsed_ms:.0f} ms)"

    print(_status(r54, "ddk r54p3 (reference)"))
    print(_status(r55, "libMali r55p0"))
    print(_status(vm, "mali-llvm (--reference-r54p3)"))

    print("\n--- Pairwise Instruction Edit Distance (IED = Op-ED + Field-ED) ---")
    if r54 and r54.ok and vm and vm.ok:
        aln_vm_54 = align_ied(r54.insts, vm.insts)
        print(
            f"  * [NORTH STAR] mali-llvm vs ddk r54p3 : IED={aln_vm_54.ied:6.2f} "
            f"(Op-ED={aln_vm_54.op_ed:.2f}, Field-ED={aln_vm_54.field_ed:.2f}) | "
            f"Sim={aln_vm_54.similarity_pct:5.1f}% | CountDelta={aln_vm_54.count_delta:+d}"
        )
    else:
        aln_vm_54 = None

    if r55 and r55.ok and vm and vm.ok:
        aln_vm_55 = align_ied(r55.insts, vm.insts)
        print(
            f"  * mali-llvm vs libMali r55p0          : IED={aln_vm_55.ied:6.2f} "
            f"(Op-ED={aln_vm_55.op_ed:.2f}, Field-ED={aln_vm_55.field_ed:.2f}) | "
            f"Sim={aln_vm_55.similarity_pct:5.1f}% | CountDelta={aln_vm_55.count_delta:+d}"
        )
    else:
        aln_vm_55 = None

    if r54 and r54.ok and r55 and r55.ok:
        aln_55_54 = align_ied(r54.insts, r55.insts)
        print(
            f"  * libMali r55p0 vs ddk r54p3          : IED={aln_55_54.ied:6.2f} "
            f"(Op-ED={aln_55_54.op_ed:.2f}, Field-ED={aln_55_54.field_ed:.2f}) | "
            f"Sim={aln_55_54.similarity_pct:5.1f}% | CountDelta={aln_55_54.count_delta:+d}"
        )
    else:
        aln_55_54 = None

    print()
    print(format_sideband_comparison(
        r54.sideband if r54 else None,
        r55.sideband if r55 else None,
        vm.sideband if vm else None,
    ))

    print()
    print(_format_opcode_histogram(
        r54.insts if r54 else [],
        r55.insts if r55 else [],
        vm.insts if vm else [],
    ))

    if aln_vm_54 is not None:
        print()
        print(format_structural_diff(aln_vm_54, "ddk r54p3", "mali-llvm", max_rows=max_rows, show_raw=show_raw))
    elif aln_vm_55 is not None:
        print()
        print(format_structural_diff(aln_vm_55, "libMali r55p0", "mali-llvm", max_rows=max_rows, show_raw=show_raw))

    if aln_55_54 is not None and aln_55_54.ied > 0:
        print()
        print(format_structural_diff(aln_55_54, "ddk r54p3", "libMali r55p0", max_rows=max_rows, show_raw=show_raw))

    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="3-way Valhall SPIR-V comparison (ddk r54p3 vs libMali r55p0 vs mali-llvm)"
    )
    p.add_argument("shader", nargs="?", help="Path to a single .spv shader")
    p.add_argument("stage_pos", nargs="?", default="auto", help="Optional positional stage override")
    p.add_argument("--stage", default=None, help="Shader stage (auto|vertex|fragment|compute|tesc|tese|geom)")
    p.add_argument("--dir", dest="spv_dir", help="Sweep all .spv shaders in a directory (combine with --bisect for batch bisection)")
    p.add_argument("--tar", dest="tar_path", help="Randomly sample and sweep .spv shaders from a .tar.xz archive (combine with --bisect for batch bisection)")
    p.add_argument("--sample", type=int, default=200, help="Number of shaders to sample from --tar (default: 200)")
    p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed for --tar sampling (default: 42)")
    p.add_argument("--keep-sample-dir", default=None, help="Directory to retain extracted --tar sample shaders")
    p.add_argument("--bisect", action="store_true", help="Run multi-layer pipeline bisection (ddk r54p3 vs mali-llvm)")
    p.add_argument("--pass", dest="pass_filter", default=None, help="Optional pass name for r54p3 IR drill-down in --bisect")
    p.add_argument("--stop-at", dest="stop_at", default=None, help="Stop r54p3 oracle at pass <name> and emit its IR in --bisect")
    p.add_argument("--waterfall", action="store_true", help="Run first-divergence waterfall across matched passes with side-by-side canonical IR")
    p.add_argument("--waterfall-lir", action="store_true", help="Run Layer-1 CMPBE LIR first-divergence waterfall (stops at first diverging LIR pass)")
    p.add_argument("--diff-lir-full", metavar="PASS[#N]", help="Side-by-side full LIR dump of r54p3 (--emit lir-full) vs mali-llvm for a single pass")
    p.add_argument("--full-waterfall", action="store_true", help="Check all waterfall passes without stopping at first divergence")
    p.add_argument("--shrink", action="store_true", help="Shrink a diverging shader with spirv-reduce (requires single shader)")
    p.add_argument("--shrink-out", default=None, help="Output path for shrunk .spv shader (default: <shader>.reduced.spv)")
    p.add_argument("--list-passes", action="store_true", help="List hookable passes on ddk_google_r54p3_compiler and mali-valhall-opt")
    p.add_argument("--pass-gaps", action="store_true", help="Measure per-pass IR edit-distance gaps across all pipeline layers")
    p.add_argument("--traces", action="store_true", help="Compare pass & analysis execution trace shape between oracle and mali-llvm")
    p.add_argument("--json-out", default=None, help="Write structured sweep or bisect JSON report to path")
    p.add_argument("--jobs", type=int, default=4, help="Parallel worker threads for sweeps (default: 4)")
    p.add_argument("--timeout", type=int, default=20, help="Per-shader compiler timeout in seconds (default: 20)")
    p.add_argument("--max-rows", type=int, default=60, help="Max aligned diff rows to display (default: 60)")
    p.add_argument("--show-raw", action="store_true", help="Display raw unnormalized disassembly in structural diff")
    p.add_argument("--repo-root", default=None, help="Repository root for binary discovery")
    p.add_argument("--r54-bin", default=None, help="Explicit path to ddk_google_r54p3_compiler")
    p.add_argument("--r55-bin", default=None, help="Explicit path to mali_r55p0_pass_runner")
    p.add_argument("--opt-bin", default=None, help="Explicit path to mali-valhall-opt")
    p.add_argument("--r55-lib-dir", default=None, help="Directory containing libMali-Gxx_r55p0-00rel0.so")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    repo_root = args.repo_root or str(Path(__file__).resolve().parents[2])
    paths = discover_compilers(
        repo_root=repo_root,
        r54_bin=args.r54_bin,
        r55_bin=args.r55_bin,
        opt_bin=args.opt_bin,
        r55_lib_dir=args.r55_lib_dir,
    )
    stage = args.stage or args.stage_pos or "auto"

    if args.list_passes:
        o_passes, vm_passes = discover_passes(paths.r54_oracle, paths.mali_llvm)
        print("=== ddk_google_r54p3_compiler passes ===")
        for sec, plist in o_passes.items():
            print(f"[{sec}] ({len(plist)}): {', '.join(plist)}")
        print("\n=== mali-valhall-opt passes ===")
        for sec, plist in vm_passes.items():
            print(f"[{sec}] ({len(plist)}): {', '.join(plist)}")
        return 0

    if args.traces:
        if not args.shader:
            parser.error("--traces requires <shader.spv>")
        _, report = run_trace_shape_comparison(paths, args.shader, stage=stage, timeout_sec=args.timeout)
        print(report)
        return 0

    if args.pass_gaps:
        if args.spv_dir:
            spv_files = sorted(str(p) for p in Path(args.spv_dir).rglob("*.spv"))
        elif args.shader:
            spv_files = [args.shader]
        else:
            parser.error("--pass-gaps requires <shader.spv> or --dir <dir>")
        _, report = run_pass_gap_sweep(
            paths,
            spv_files,
            jobs=args.jobs,
            timeout_sec=args.timeout,
            json_out=args.json_out,
        )
        print(report)
        return 0

    if args.diff_lir_full:
        if not args.shader:
            parser.error("--diff-lir-full requires <shader.spv>")
        from tools.diff_spirv.lir_waterfall import run_lir_full_diff
        print(run_lir_full_diff(Path(args.shader), paths, args.diff_lir_full, stage=args.stage))
        return 0

    if args.waterfall_lir:
        if args.spv_dir:
            spv_dir = Path(args.spv_dir)
            spv_files = sorted(spv_dir.glob("*.spv"))
            if not spv_files:
                parser.error(f"No .spv files found in {spv_dir}")
            payload, report = run_lir_waterfall_sweep(
                spv_files,
                paths,
                jobs=args.jobs,
                timeout=args.timeout,
            )
            print(report)
            if args.json_out:
                Path(args.json_out).write_text(json.dumps(payload, indent=2))
            return 0
        if not args.shader:
            parser.error("--waterfall-lir requires <shader.spv> or --dir <dir>")
        spv_path = Path(args.shader)
        lres = run_lir_waterfall(
            spv_path,
            paths,
            stage=stage,
            timeout=args.timeout,
        )
        print(
            format_lir_waterfall_report(
                lres,
                stop_on_first=not args.full_waterfall,
                max_rows=args.max_rows,
            )
        )
        if args.json_out:
            Path(args.json_out).write_text(json.dumps({
                "shader": lres.shader,
                "stage": lres.stage,
                "r54_ok": lres.r54_ok,
                "vm_ok": lres.vm_ok,
                "first_div_idx": lres.first_div_idx,
                "rows": [
                    {
                        "pass": r.pass_name,
                        "occ": r.occ,
                        "r54_bb": r.r54.bbs if r.r54 else None,
                        "r54_nodes": r.r54.nodes if r.r54 else None,
                        "vm_bb": r.vm.bbs if r.vm else None,
                        "vm_nodes": r.vm.nodes if r.vm else None,
                        "d_bb": r.d_bb,
                        "d_nodes": r.d_nodes,
                        "diverged": r.diverged,
                    }
                    for r in lres.rows
                ],
            }, indent=2))
        return 0 if (lres.r54_ok and lres.vm_ok) else 1

    if args.waterfall:
        if args.spv_dir:
            spv_files = sorted(str(p) for p in Path(args.spv_dir).rglob("*.spv"))
            _, report = run_waterfall_sweep(
                paths,
                spv_files,
                jobs=args.jobs,
                timeout_sec=args.timeout,
                json_out=args.json_out,
                stop_on_first=not args.full_waterfall,
            )
            print(report)
            return 0
        if not args.shader:
            parser.error("--waterfall requires <shader.spv> or --dir <dir>")
        wres = run_waterfall_diff(
            paths,
            args.shader,
            stage=stage,
            timeout_sec=args.timeout,
            debug_attribution=True,
            stop_on_first=not args.full_waterfall,
        )
        print(format_waterfall_report(wres, max_rows=args.max_rows, show_attribution=True))
        if args.shrink and wres.first_divergence is not None:
            out_spv = args.shrink_out or (args.shader + ".reduced.spv")
            sres = shrink_diverging_shader(
                repo_root,
                paths,
                args.shader,
                out_spv,
                target_pass=wres.first_divergence.pass_name,
                stage=stage,
            )
            print(
                f"\n[SHRINK] ok={sres.ok} | {sres.orig_bytes}B -> {sres.reduced_bytes}B "
                f"({sres.reduction_pct:.1f}% reduction) | out={sres.output_path}"
                + (f" | note={sres.error}" if sres.error else "")
            )
        return 0

    if args.shrink:
        if not args.shader:
            parser.error("--shrink requires <shader.spv>")
        out_spv = args.shrink_out or (args.shader + ".reduced.spv")
        sres = shrink_diverging_shader(
            repo_root,
            paths,
            args.shader,
            out_spv,
            target_pass=args.pass_filter,
            stage=stage,
        )
        print(
            f"[SHRINK] ok={sres.ok} | {sres.orig_bytes}B -> {sres.reduced_bytes}B "
            f"({sres.reduction_pct:.1f}% reduction) | out={sres.output_path}"
            + (f" | note={sres.error}" if sres.error else "")
        )
        return 0 if sres.ok else 1

    if args.bisect:
        if args.tar_path:
            _, report = run_bisect_tar_sweep(
                paths,
                tar_path=args.tar_path,
                sample_size=args.sample,
                seed=args.seed,
                jobs=args.jobs,
                timeout_sec=args.timeout,
                json_out=args.json_out,
                keep_extracted_dir=args.keep_sample_dir,
            )
            print(report)
            return 0
        if args.spv_dir:
            spv_files = sorted(str(p) for p in Path(args.spv_dir).rglob("*.spv"))
            _, report = run_bisect_sweep(
                paths,
                spv_files,
                jobs=args.jobs,
                timeout_sec=args.timeout,
                json_out=args.json_out,
            )
            print(report)
            return 0
        if not args.shader:
            parser.error("--bisect requires <shader.spv>, --dir <dir>, or --tar <archive>")
        _, report = run_bisection(
            paths,
            args.shader,
            stage=stage,
            timeout_sec=args.timeout,
            pass_filter=args.pass_filter,
            stop_at=args.stop_at,
        )
        print(report)
        return 0

    if args.tar_path:
        _, report = run_tar_sample_sweep(
            paths,
            tar_path=args.tar_path,
            sample_size=args.sample,
            seed=args.seed,
            jobs=args.jobs,
            timeout_sec=args.timeout,
            json_out=args.json_out,
            keep_extracted_dir=args.keep_sample_dir,
        )
        print(report)
        return 0

    if args.spv_dir:
        spv_files = sorted(str(p) for p in Path(args.spv_dir).rglob("*.spv"))
        _, report = run_corpus_sweep(
            paths,
            spv_files,
            jobs=args.jobs,
            timeout_sec=args.timeout,
            json_out=args.json_out,
        )
        print(report)
        return 0

    if args.shader:
        return run_single_3way_diff(
            paths,
            args.shader,
            stage=stage,
            timeout_sec=args.timeout,
            max_rows=args.max_rows,
            show_raw=args.show_raw,
        )

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
