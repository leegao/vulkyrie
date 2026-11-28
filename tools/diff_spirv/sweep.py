"""Parallel 3-way shader corpus sweep and root-cause aggregation."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import tempfile
from typing import Dict, List, Optional, Tuple

from .ied import align_ied
from .runners import (
    CompilerPaths,
    detect_spirv_stage,
    run_mali_llvm,
    run_r54_oracle,
    run_r55_oracle,
)


def extract_random_sample_from_tar(
    tar_path: str,
    sample_size: int,
    seed: int,
    dest_dir: str,
) -> List[str]:
    """Deterministically sample N .spv files from a .tar.xz archive using multi-threaded xz."""
    listing = subprocess.run(
        ["bash", "-c", f'xz -dc -T0 "{tar_path}" | tar -tf -'],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    all_spvs = sorted(line.strip() for line in listing.stdout.splitlines() if line.strip().endswith(".spv"))
    rng = random.Random(seed)
    chosen = sorted(rng.sample(all_spvs, min(sample_size, len(all_spvs))))

    list_file = Path(dest_dir) / "sample_list.txt"
    list_file.write_text("\n".join(chosen) + "\n")
    subprocess.run(
        ["bash", "-c", f'xz -dc -T0 "{tar_path}" | tar -m -xf - -C "{dest_dir}" -T "{list_file}"'],
        check=True,
    )
    return [str(Path(dest_dir) / rel) for rel in chosen]


def evaluate_single_shader(
    paths: CompilerPaths,
    spv_path: str,
    timeout_sec: int = 20,
) -> Dict[str, object]:
    """Run all available compilers on one shader and compute 3-way IED + sideband summary."""
    stage = detect_spirv_stage(spv_path)
    r54 = run_r54_oracle(paths.r54_oracle, spv_path, stage=stage, timeout_sec=timeout_sec) if paths.r54_oracle else None
    r55 = run_r55_oracle(paths.r55_oracle, spv_path, stage=stage, timeout_sec=timeout_sec, lib_dir=paths.r55_lib_dir) if paths.r55_oracle else None
    vm = run_mali_llvm(paths.mali_llvm, spv_path, stage=stage, reference="r54p3", timeout_sec=timeout_sec) if paths.mali_llvm else None

    entry: Dict[str, object] = {
        "shader": os.path.basename(spv_path),
        "path": spv_path,
        "size_bytes": os.path.getsize(spv_path) if os.path.exists(spv_path) else 0,
        "stage": stage,
        "r54_ok": bool(r54 and r54.ok),
        "r55_ok": bool(r55 and r55.ok),
        "vm_ok": bool(vm and vm.ok),
        "r54_n": len(r54.insts) if r54 else 0,
        "r55_n": len(r55.insts) if r55 else 0,
        "vm_n": len(vm.insts) if vm else 0,
        "r54_err": r54.error if r54 else "no binary",
        "r55_err": r55.error if r55 else "no binary",
        "vm_err": vm.error if vm else "no binary",
        "sideband": {
            "r54": r54.sideband.to_dict() if r54 else None,
            "r55": r55.sideband.to_dict() if r55 else None,
            "vm": vm.sideband.to_dict() if vm else None,
        },
    }

    # Primary North Star: mali-llvm vs ddk r54p3
    if r54 and r54.ok and vm and vm.ok:
        aln = align_ied(r54.insts, vm.insts, keep_rows=False)
        entry["vm_vs_r54"] = aln.to_summary_dict()
        entry["_vm_vs_r54_raw"] = aln
    else:
        entry["vm_vs_r54"] = None

    # Secondary: mali-llvm vs libMali r55p0
    if r55 and r55.ok and vm and vm.ok:
        aln55 = align_ied(r55.insts, vm.insts, keep_rows=False)
        entry["vm_vs_r55"] = aln55.to_summary_dict()
    else:
        entry["vm_vs_r55"] = None

    # Reference baseline: libMali r55p0 vs ddk r54p3
    if r54 and r54.ok and r55 and r55.ok:
        aln_ref = align_ied(r54.insts, r55.insts, keep_rows=False)
        entry["r55_vs_r54"] = aln_ref.to_summary_dict()
    else:
        entry["r55_vs_r54"] = None

    return entry


def run_corpus_sweep(
    paths: CompilerPaths,
    spv_files: List[str],
    jobs: int = 4,
    timeout_sec: int = 20,
    json_out: Optional[str] = None,
) -> Tuple[Dict[str, object], str]:
    """Sweep a list of SPIR-V shaders in parallel and return (summary_dict, formatted_report)."""
    raw_entries: List[Dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        futs = [ex.submit(evaluate_single_shader, paths, fp, timeout_sec) for fp in spv_files]
        for fut in futs:
            raw_entries.append(fut.result())

    op_subs = Counter()
    op_dels = Counter()
    op_inss = Counter()
    field_diffs = Counter()

    ieds_vm_r54: List[float] = []
    sims_vm_r54: List[float] = []
    op_eds_vm_r54: List[float] = []
    field_eds_vm_r54: List[float] = []
    sims_vm_r55: List[float] = []
    sims_r55_r54: List[float] = []

    by_stage: Dict[str, List[Dict[str, object]]] = {}
    sideband_diffs = Counter()

    for e in raw_entries:
        aln = e.pop("_vm_vs_r54_raw", None)
        if aln is not None:
            op_subs.update(aln.op_subs)
            op_dels.update(aln.op_dels)
            op_inss.update(aln.op_inss)
            field_diffs.update(aln.field_diffs)

        if e["vm_vs_r54"]:
            m = e["vm_vs_r54"]
            ieds_vm_r54.append(m["ied"])
            sims_vm_r54.append(m["similarity_pct"])
            op_eds_vm_r54.append(m["op_ed"])
            field_eds_vm_r54.append(m["field_ed"])
            by_stage.setdefault(str(e["stage"]), []).append(e)
        if e["vm_vs_r55"]:
            sims_vm_r55.append(e["vm_vs_r55"]["similarity_pct"])
        if e["r55_vs_r54"]:
            sims_r55_r54.append(e["r55_vs_r54"]["similarity_pct"])

        sb54 = e["sideband"]["r54"]
        sbvm = e["sideband"]["vm"]
        if e["r54_ok"] and e["vm_ok"] and sb54 and sbvm:
            for k in ("reg_mode", "work_regs", "fau_slots", "storage_buffers", "uniform_buffers", "images_textures", "inputs", "outputs"):
                if sb54.get(k) is not None and sbvm.get(k) is not None and sb54.get(k) != sbvm.get(k):
                    sideband_diffs[k] += 1

    stage_summary = {}
    for stg, items in sorted(by_stage.items()):
        s_ieds = [x["vm_vs_r54"]["ied"] for x in items]
        s_sims = [x["vm_vs_r54"]["similarity_pct"] for x in items]
        stage_summary[stg] = {
            "count": len(items),
            "mean_ied": round(statistics.mean(s_ieds), 2),
            "median_ied": round(statistics.median(s_ieds), 2),
            "mean_sim_pct": round(statistics.mean(s_sims), 1),
            "median_sim_pct": round(statistics.median(s_sims), 1),
        }

    summary = {
        "total_shaders": len(raw_entries),
        "r54_compiled": sum(1 for e in raw_entries if e["r54_ok"]),
        "r55_compiled": sum(1 for e in raw_entries if e["r55_ok"]),
        "vm_compiled": sum(1 for e in raw_entries if e["vm_ok"]),
        "compared_vm_vs_r54": len(ieds_vm_r54),
        "vm_vs_r54_metrics": {
            "mean_ied": round(statistics.mean(ieds_vm_r54), 2) if ieds_vm_r54 else 0.0,
            "median_ied": round(statistics.median(ieds_vm_r54), 2) if ieds_vm_r54 else 0.0,
            "mean_op_ed": round(statistics.mean(op_eds_vm_r54), 2) if op_eds_vm_r54 else 0.0,
            "mean_field_ed": round(statistics.mean(field_eds_vm_r54), 2) if field_eds_vm_r54 else 0.0,
            "mean_sim_pct": round(statistics.mean(sims_vm_r54), 1) if sims_vm_r54 else 0.0,
            "median_sim_pct": round(statistics.median(sims_vm_r54), 1) if sims_vm_r54 else 0.0,
            "exact_ied_zero": sum(1 for x in ieds_vm_r54 if x == 0.0),
            "sim_ge_80": sum(1 for x in sims_vm_r54 if x >= 80.0),
            "sim_ge_50": sum(1 for x in sims_vm_r54 if x >= 50.0),
        },
        "vm_vs_r55_mean_sim_pct": round(statistics.mean(sims_vm_r55), 1) if sims_vm_r55 else 0.0,
        "r55_vs_r54_mean_sim_pct": round(statistics.mean(sims_r55_r54), 1) if sims_r55_r54 else 0.0,
        "by_stage": stage_summary,
        "sideband_diff_counts": dict(sideband_diffs.most_common()),
        "top_op_dels": [{"op": op, "count": c} for op, c in op_dels.most_common(25)],
        "top_op_inss": [{"op": op, "count": c} for op, c in op_inss.most_common(25)],
        "top_op_subs": [{"r54": a, "vm": b, "count": c} for (a, b), c in op_subs.most_common(25)],
        "top_field_diffs": [
            {"op": op, "field": f, "r54": a, "vm": b, "count": c}
            for (op, f, a, b), c in field_diffs.most_common(25)
        ],
        "shaders": raw_entries,
    }

    if json_out:
        Path(json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(json_out).write_text(json.dumps(summary, indent=2))

    # Format concise CLI report
    lines: List[str] = []
    lines.append(f"3-Way Sweep Summary ({len(raw_entries)} shaders | North Star: mali-llvm vs ddk r54p3 IED)")
    lines.append(
        f"{'Shader':<32} | {'Stage':<8} | {'r54':>5} | {'r55':>5} | {'vm':>5} | "
        f"{'IED':>6} | {'OpED':>5} | {'FldED':>5} | {'Sim%':>6} | {'r55~54':>6}"
    )
    lines.append("-" * 108)
    for e in raw_entries[:60]:
        m = e["vm_vs_r54"]
        mr = e["r55_vs_r54"]
        ied_s = f"{m['ied']:6.2f}" if m else "   n/a"
        op_s = f"{m['op_ed']:5.1f}" if m else "  n/a"
        fl_s = f"{m['field_ed']:5.2f}" if m else "  n/a"
        sim_s = f"{m['similarity_pct']:5.1f}%" if m else "   n/a"
        ref_s = f"{mr['similarity_pct']:5.1f}%" if mr else "   n/a"
        lines.append(
            f"{str(e['shader'])[:32]:<32} | {str(e['stage'])[:8]:<8} | {e['r54_n']:5d} | {e['r55_n']:5d} | "
            f"{e['vm_n']:5d} | {ied_s} | {op_s} | {fl_s} | {sim_s} | {ref_s}"
        )
    if len(raw_entries) > 60:
        lines.append(f"... ({len(raw_entries) - 60} more shaders in JSON output)")
    lines.append("-" * 108)
    vm_m = summary["vm_vs_r54_metrics"]
    lines.append(
        f"Compiled: r54p3={summary['r54_compiled']}/{summary['total_shaders']}, "
        f"r55p0={summary['r55_compiled']}/{summary['total_shaders']}, "
        f"mali-llvm={summary['vm_compiled']}/{summary['total_shaders']}"
    )
    lines.append(
        f"North Star (mali-llvm vs ddk r54p3, N={summary['compared_vm_vs_r54']}): "
        f"Mean IED={vm_m['mean_ied']:.2f} (Op-ED={vm_m['mean_op_ed']:.2f}, Field-ED={vm_m['mean_field_ed']:.2f}) | "
        f"Mean Sim={vm_m['mean_sim_pct']:.1f}% | Median Sim={vm_m['median_sim_pct']:.1f}% | "
        f"Exact(IED=0)={vm_m['exact_ied_zero']}"
    )
    lines.append(
        f"Reference Baseline (r55p0 vs r54p3): Mean Sim={summary['r55_vs_r54_mean_sim_pct']:.1f}% | "
        f"mali-llvm vs r55p0: Mean Sim={summary['vm_vs_r55_mean_sim_pct']:.1f}%"
    )
    return summary, "\n".join(lines)


def run_tar_sample_sweep(
    paths: CompilerPaths,
    tar_path: str,
    sample_size: int = 200,
    seed: int = 42,
    jobs: int = 4,
    timeout_sec: int = 20,
    json_out: Optional[str] = None,
    keep_extracted_dir: Optional[str] = None,
) -> Tuple[Dict[str, object], str]:
    """Extract a deterministic random sample from a .tar.xz archive and sweep it."""
    tmp_dir = keep_extracted_dir or tempfile.mkdtemp(prefix="diff_spirv_sample_")
    Path(tmp_dir).mkdir(parents=True, exist_ok=True)
    try:
        spv_files = extract_random_sample_from_tar(tar_path, sample_size, seed, tmp_dir)
        return run_corpus_sweep(paths, spv_files, jobs=jobs, timeout_sec=timeout_sec, json_out=json_out)
    finally:
        if not keep_extracted_dir:
            shutil.rmtree(tmp_dir, ignore_errors=True)
