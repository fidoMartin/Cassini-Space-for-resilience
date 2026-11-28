#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# Shared arguments only. Explicit --out would cause collisions.
for arg in "$@"; do
    case "$arg" in --out|--out=*) echo 'Use individual run scripts for custom output directories.' >&2; exit 2;; esac
done
for method in cusum edge_texture neighbourhood pca_eof; do
    bash "$HERE/run_${method}.sh" "$@"
done
