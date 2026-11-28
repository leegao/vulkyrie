#!/usr/bin/env bash
# Thin wrapper forwarding to the repository root build_and_diff_spirv.sh.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${SCRIPT_DIR}/../build_and_diff_spirv.sh" "$@"