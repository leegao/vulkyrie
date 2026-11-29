"""Canonical pass registry and alignment between ddk_google_r54p3_compiler and mali-llvm."""

from __future__ import annotations

from dataclasses import dataclass
import subprocess
from typing import Dict, List, Optional, Sequence, Tuple

from ..runners import _build_r54_env


@dataclass(frozen=True)
class PassSpec:
    """A single compiler pass paired across ddk_google_r54p3_compiler and mali-llvm."""

    layer: str          # "LIR", "LIR2LLVM", "NEWPM", "MIR", "ISA"
    canonical: str      # Canonical name (matches ddk_google_r54p3_compiler --list-passes)
    oracle_name: str    # Name accepted by ddk_google_r54p3_compiler --pass / --stop-at
    vm_name: str        # Name accepted by mali-valhall-opt --pass / --stop-at
    emit_mode: str      # "lir", "llvm-ir", "isa-ir", or "isa"


@dataclass
class MatchedPass:
    """Aligned occurrence of a pass in both oracle and mali-llvm execution traces."""

    layer: str
    canonical: str
    oracle_name: str
    vm_name: str
    emit_mode: str
    occurrence: int = 0


# Bidirectional alias map between mali-llvm internal pass names and
# ddk_google_r54p3_compiler canonical pass names.
_VM_TO_ORACLE: Dict[str, str] = {
    "isel": "ValhallDAGToDAGISel",
    "ValhallGlobalOutputModifiers": "ValhallPropagateOutputModifiers",
    "ValhallGlobalInputModifiers": "ValhallPropagateInputModifiers",
    "valhall-scp": "ValhallSmallConstantPropagation",
    "valhall-gcp": "ValhallGlobalConstProp",
    "ValhallInstrPatcher": "ValhallInstructionPatcher",
    "MaliIDVSVariantPass": "MaliIDVSVariants",
    "MaliSinkEOSIntrinsics": "mali-sink-eos-intrinsics",
    "MaliExpandLibCalls": "mali-expand-lib-calls",
    "SimplifyCFGPass": "mali-simplifycfg",
    "MaliLateSimplifyCFG": "mali-latesimplifycfg",
    "MaliLoopSchedule": "mali-loop-schedule",
}

_ORACLE_TO_VM: Dict[str, str] = {v: k for k, v in _VM_TO_ORACLE.items()}

# Ordered waterfall checkpoints covering every major IR boundary and key
# optimization/lowering pass shared by ddk_google_r54p3_compiler and mali-llvm.
DEFAULT_WATERFALL_CHECKPOINTS: List[PassSpec] = [
    # Layer 1: LIR -> LLVM IR boundary
    PassSpec("LIR2LLVM", "DummyModulePass", "DummyModulePass", "lir2llvm", "llvm-ir"),
    # Layer 2: NewPM LLVM IR passes (in pipeline execution order)
    PassSpec("NEWPM", "MaliScalarizer", "MaliScalarizer", "MaliScalarizer", "llvm-ir"),
    PassSpec("NEWPM", "DCEPass", "DCEPass", "DCEPass", "llvm-ir"),
    PassSpec("NEWPM", "GVNPass", "GVNPass", "GVNPass", "llvm-ir"),
    PassSpec("NEWPM", "MaliOptimizeNode", "MaliOptimizeNode", "MaliOptimizeNode", "llvm-ir"),
    PassSpec("NEWPM", "MaliIC", "MaliIC", "MaliIC", "llvm-ir"),
    PassSpec("NEWPM", "MaliUniformAllocation", "MaliUniformAllocation", "MaliUniformAllocation", "llvm-ir"),
    PassSpec("NEWPM", "MaliLoadStoreVectorizer", "MaliLoadStoreVectorizer", "MaliLoadStoreVectorizer", "llvm-ir"),
    PassSpec("NEWPM", "MaliSplitSelects", "MaliSplitSelects", "MaliSplitSelects", "llvm-ir"),
    # Layer 3: Valhall Machine IR passes (in pipeline execution order)
    PassSpec("MIR", "ValhallDAGToDAGISel", "ValhallDAGToDAGISel", "ValhallDAGToDAGISel", "isa-ir"),
    PassSpec("MIR", "ValhallTexCombine", "ValhallTexCombine", "ValhallTexCombine", "isa-ir"),
    PassSpec("MIR", "ValhallMachineOptimizeNode", "ValhallMachineOptimizeNode", "ValhallMachineOptimizeNode", "isa-ir"),
    PassSpec("MIR", "ValhallAllocateFAU", "ValhallAllocateFAU", "ValhallAllocateFAU", "isa-ir"),
    PassSpec("MIR", "ValhallConstCSE", "ValhallConstCSE", "ValhallConstCSE", "isa-ir"),
    PassSpec("MIR", "ValhallPropagateOutputModifiers", "ValhallPropagateOutputModifiers", "ValhallPropagateOutputModifiers", "isa-ir"),
    PassSpec("MIR", "ValhallPropagateInputModifiers", "ValhallPropagateInputModifiers", "ValhallPropagateInputModifiers", "isa-ir"),
    PassSpec("MIR", "ValhallPeepholeOptimizer", "ValhallPeepholeOptimizer", "ValhallPeepholeOptimizer", "isa-ir"),
    PassSpec("MIR", "ValhallSmallConstantPropagation", "ValhallSmallConstantPropagation", "ValhallSmallConstantPropagation", "isa-ir"),
    PassSpec("MIR", "ValhallGlobalConstProp", "ValhallGlobalConstProp", "ValhallGlobalConstProp", "isa-ir"),
    PassSpec("MIR", "ValhallExpandBlend", "ValhallExpandBlend", "ValhallExpandBlend", "isa-ir"),
    PassSpec("MIR", "ValhallFinalize", "ValhallFinalize", "ValhallFinalize", "isa-ir"),
    # Layer 4: Final Valhall ISA
    PassSpec("ISA", "FinalISA", "FinalISA", "FinalISA", "isa"),
]


def norm_pass_key(name: str) -> str:
    """Normalize a pass name for case- and punctuation-insensitive lookup."""
    return name.lower().replace("-", "").replace("_", "").replace(":", "").strip()


_NORM_VM_TO_ORACLE: Dict[str, str] = {norm_pass_key(k): v for k, v in _VM_TO_ORACLE.items()}
_NORM_ORACLE_TO_VM: Dict[str, str] = {norm_pass_key(k): v for k, v in _ORACLE_TO_VM.items()}


def vm_to_oracle_pass(name: str) -> str:
    """Convert a mali-llvm pass name to its canonical ddk_google_r54p3_compiler name."""
    return _NORM_VM_TO_ORACLE.get(norm_pass_key(name), name)


def oracle_to_vm_pass(name: str) -> str:
    """Convert a ddk_google_r54p3_compiler pass name to its native mali-llvm name."""
    return _NORM_ORACLE_TO_VM.get(norm_pass_key(name), name)


def canonicalize_pass_name(name: str) -> str:
    """Return the canonical pass name shared across waterfall diagnostics."""
    return vm_to_oracle_pass(name)


def _parse_list_passes_output(stdout_text: str) -> Dict[str, List[str]]:
    by_section: Dict[str, List[str]] = {}
    section = ""
    for raw in stdout_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            by_section.setdefault(section, [])
            continue
        if section:
            name = line.split()[0]
            by_section[section].append(name)
    return by_section


def discover_passes(
    oracle_bin: Optional[str] = None,
    opt_bin: Optional[str] = None,
) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    """Query --list-passes on ddk_google_r54p3_compiler and mali-valhall-opt."""
    oracle_passes: Dict[str, List[str]] = {}
    vm_passes: Dict[str, List[str]] = {}

    if oracle_bin:
        try:
            proc = subprocess.run(
                [oracle_bin, "--list-passes"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                errors="replace",
                env=_build_r54_env(oracle_bin),
                timeout=10,
            )
            if proc.returncode == 0:
                oracle_passes = _parse_list_passes_output(proc.stdout)
        except (OSError, subprocess.TimeoutExpired):
            pass

    if opt_bin:
        try:
            proc = subprocess.run(
                [opt_bin, "--list-passes"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                errors="replace",
                timeout=10,
            )
            if proc.returncode == 0:
                vm_passes = _parse_list_passes_output(proc.stdout)
        except (OSError, subprocess.TimeoutExpired):
            pass

    return oracle_passes, vm_passes


def match_pass_sequences(
    oracle_names: Sequence[Tuple[str, str]],
    vm_names: Sequence[Tuple[str, str]],
) -> List[MatchedPass]:
    """Align (layer, pass_name) traces from oracle and mali-llvm in execution order.

    Returns the ordered list of matched passes present in both runs, preserving
    occurrence indices for passes that run multiple times (e.g., MaliIC, GVNPass).
    """
    layer_to_emit = {
        "LIR": "lir",
        "LIR2LLVM": "llvm-ir",
        "NEWPM": "llvm-ir",
        "MIR": "isa-ir",
        "ISA": "isa",
    }

    vm_buckets: Dict[Tuple[str, str], List[str]] = {}
    for layer, pname in vm_names:
        canon = canonicalize_pass_name(pname)
        key = (layer, norm_pass_key(canon))
        vm_buckets.setdefault(key, []).append(pname)

    used: Dict[Tuple[str, str], int] = {}
    matched: List[MatchedPass] = []
    for layer, oname in oracle_names:
        canon = canonicalize_pass_name(oname)
        key = (layer, norm_pass_key(canon))
        cands = vm_buckets.get(key, [])
        occ = used.get(key, 0)
        if occ < len(cands):
            used[key] = occ + 1
            matched.append(
                MatchedPass(
                    layer=layer,
                    canonical=canon,
                    oracle_name=oname,
                    vm_name=cands[occ],
                    emit_mode=layer_to_emit.get(layer, "llvm-ir"),
                    occurrence=occ,
                )
            )
    return matched
