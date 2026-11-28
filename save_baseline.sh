#!/usr/bin/env bash
# Run from the CASSINI repository root.
set -euo pipefail
src="${1:-results}"
dest="${2:-experiments/baseline}"
methods=(historical_median_mad rolling_temporal_median cusum spatial_edge_texture neighbourhood_anomaly_density pca_eof_residual)
if [[ -e "$dest" ]]; then
    echo "Refusing to overwrite existing baseline: $dest" >&2
    exit 1
fi
files=()
for method in "${methods[@]}"; do
    files+=("$method/summary.json")
done
files+=(ensemble/summary.json ensemble/overview.png ensemble/threshold_sweep.csv)
for method in binary_voting continuous_arithmetic; do
    files+=("ensemble/$method/summary.json" "ensemble/$method/candidates.csv" "ensemble/$method/detection_maps.png")
done
# Check all required files before creating the snapshot.
for file in "${files[@]}"; do
    if [[ ! -f "$src/$file" ]]; then
        echo "Missing required file: $src/$file" >&2
        exit 1
    fi
done
for method in "${methods[@]}"; do
    for name in overview.png detection_maps.png candidates.csv; do
        if [[ -f "$src/$method/$name" ]]; then
            files+=("$method/$name")
        else
            echo "Optional file missing: $src/$method/$name" >&2
        fi
    done
done
mkdir -p "$(dirname "$dest")"
tmp=$(mktemp -d "$(dirname "$dest")/.baseline.XXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
for file in "${files[@]}"; do
    mkdir -p "$tmp/$(dirname "$file")"
    cp -- "$src/$file" "$tmp/$file"
done
cat > "$tmp/README.md" <<'EOT'
# Baseline experiment

Snapshot of the preliminary six-detector and ensemble results before further
parameter calibration. The JSON summaries record the actual run configuration.
The snapshot contains metadata, plots and candidate tables, not raw satellite
observations or full raster outputs. Detection scores are not probabilities of
construction; candidates have not been independently validated.

Verify that the summaries correspond to the intended untuned runs before committing.
EOT
printf '\nCaptured (UTC): %s\n' "$(date -u +%FT%TZ)" >> "$tmp/README.md"
mv -T -- "$tmp" "$dest"
trap - EXIT
printf 'Baseline saved: %s\n' "$dest"
du -sh "$dest"
