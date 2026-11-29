"""Pass matching and canonical registry between ddk_google_r54p3_compiler and mali-llvm."""

from .registry import (
    DEFAULT_WATERFALL_CHECKPOINTS,
    MatchedPass,
    PassSpec,
    canonicalize_pass_name,
    discover_passes,
    match_pass_sequences,
    norm_pass_key,
    oracle_to_vm_pass,
    vm_to_oracle_pass,
)

__all__ = [
    "DEFAULT_WATERFALL_CHECKPOINTS",
    "MatchedPass",
    "PassSpec",
    "canonicalize_pass_name",
    "discover_passes",
    "match_pass_sequences",
    "norm_pass_key",
    "oracle_to_vm_pass",
    "vm_to_oracle_pass",
]
