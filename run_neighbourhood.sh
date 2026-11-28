#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export OPENBLAS_NUM_THREADS=${DETECTOR_BLAS_THREADS:-2}
export OMP_NUM_THREADS=${DETECTOR_BLAS_THREADS:-2}
exec "${PYTHON:-python3}" "$HERE/detect_buildings_neighbourhood.py" "${NDVI_FILE:-data/result_NDVI.nc}" "${RGB_FILE:-data/result_TrueC.nc}" "$@"
