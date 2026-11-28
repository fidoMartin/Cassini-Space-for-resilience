# Additional optical building-change detectors — operational manual

Four new methods for the CASSINI change-detection project. The existing historical median/MAD and rolling temporal median scripts are not modified. All outputs are candidate surface changes, not validated buildings or evidence of illegal development.

## Installation and execution

Copy the contents of this package (at least both common Python modules, the four `detect_buildings_*.py` entry points, `run_*.sh`, and `requirements.txt`) into the CASSINI project directory alongside the existing detectors. Keep the two helper modules in the same directory as the new entry points. Run commands from the CASSINI root directory. Existing Python environments with the previous dependencies need no new libraries.

```bash
python3 -m venv .venv  # optional if you already have an environment
source .venv/bin/activate
pip install -r requirements.txt
bash run_all.sh
```

Default inputs: `data/result_NDVI.nc`, `data/result_TrueC.nc`. Run one procedure at a time:

```bash
bash run_cusum.sh
bash run_edge_texture.sh
bash run_neighbourhood.sh
bash run_pca_eof.sh
```

Or call Python directly, e.g.:

```bash
python detect_buildings_cusum.py data/result_NDVI.nc data/result_TrueC.nc
python detect_buildings_edge_texture.py data/result_NDVI.nc data/result_TrueC.nc
python detect_buildings_neighbourhood.py data/result_NDVI.nc data/result_TrueC.nc
python detect_buildings_pca_eof.py data/result_NDVI.nc data/result_TrueC.nc
```

Use `--help` with each Python command or individual Bash wrapper for the full argument list. To preserve multiple experiments, set a different output directory on an individual command:

```bash
bash run_pca_eof.sh --rank 3 --out results/pca_eof_residual/rank3
bash run_neighbourhood.sh --size 7 --out results/neighbourhood_anomaly_density/size7
```

The Bash wrappers accept `NDVI_FILE`, `RGB_FILE`, `PYTHON`, and `DETECTOR_BLAS_THREADS` environment variables. Default BLAS thread limit is 2. `run_all.sh` forwards **common** arguments only; it rejects `--out` to prevent output collisions. Run from project root; relative input and output paths are interpreted from the current working directory. Default output directories are overwritten on repeat runs. The included results were generated using the exact supplied files, at their container absolute paths; your local paths need not match. NetCDF files are not duplicated inside the archive.

## Shared processing

- Same NetCDF4/HDF5 input validation and raster exports as the earlier updated scripts: `NDVI`, `B04`, `B03`, `B02`, `(t,y,x)`, identical dates, projected metre grid and CRS.
- Decode fill values, scale/offset; reject invalid NDVI outside [-1,1] and RGB outside [0,1]; apply `dataMask` and optional `SCL` if present. Joint NDVI/RGB validity is used for consistent acquisition selection. The supplied True Colour file has dataMask but no SCL, so residual cloud contamination remains possible. The dataMask is not a cloud mask.
- Default historical years 2015–2020 (42 observations), recent years 2024–2026 (44 observations), May–September only. Annual medians require at least 4 jointly valid observations. CUSUM uses intervening years as well. Annual composites weight years equally for annual statistics; the fixed full-period composites and EOF use individual observations. Require a minimum 8 valid samples in each comparison period.
- Four-connected components of at least 4 pixels, without morphological dilation in the final raster. Display contours alone may be dilated to improve visibility. Candidate IDs ranked by median score, then area, then original component ID.

Common options:

| Argument | Default | Meaning |
|---|---|---|
| `--old START END` | 2015 2020 | Inclusive historical years |
| `--recent START END` | 2024 2026 | Inclusive recent years |
| `--months START END` | 5 9 | Inclusive calendar months |
| `--min-obs` | 8 | Minimum jointly valid acquisitions per comparison period |
| `--min-year-obs` | 4 | Minimum valid acquisitions per year |
| `--min-years` | 2 | Minimum supporting recent years; edge also uses this for historical feature availability |
| `--min-pixels` | 4 | Minimum four-connected region area in pixels |
| `--out PATH` | results/PROCEDURE | Individual output override |

## 03 — CUSUM (`results/cusum`)

Page CUSUM, one-sided for vegetation loss and two-sided separately for each RGB channel. Baseline centre and scale from historical annual medians: robust median, max(1.4826 MAD, floor). With standardized anomaly z, positive accumulator is max(0, previous + z - k), negative accumulator uses -z. Joint evidence is the smaller of the vegetation-loss accumulator and the strongest signed RGB accumulator, divided by threshold h. Peak joint evidence across monitoring years is retained. Missing annual composite resets all accumulators, rather than becoming evidence. Final detection requires a peak >= 1 and at least two recent years with a standardized NDVI loss and RGB projection in the direction of the recent median RGB shift. Score = peak joint evidence × fraction of valid recent years supporting the directional change. This is a retrospective persistence-confirmed detector, not a real-time alarm. `change_year.tif` is the first joint threshold crossing, not the construction onset; 0 means eligible but not retained, -1 nodata. The diagnostic first-crossing band also covers pre-filter detections.

| Option | Default |
|---|---|
| `--drift` (k) | 0.5 |
| `--threshold` (h) | 5 |
| `--ndvi-floor` | 0.06 |
| `--rgb-floor` | 0.035 |
| `--min-baseline-years` | 3 |
| `--recent-z` | 1 |

Annual sampling is chosen to reduce irregular acquisition frequency and seasonality; it loses within-year timing. Changes within the historical reference may not be detected. A large anomaly can trigger a crossing in one year; recent confirmation suppresses some transients. Thresholds are not calibrated to a statistical false-alarm rate.

## 04 — Spatial edge and texture (`results/spatial_edge_texture`)

Each valid annual RGB composite is converted to equal-weight luminance. Gaussian smoothing (sigma in pixels), followed by normalized Sobel gradient magnitude, gives the edge feature. Local standard deviation of luminance over an odd square window gives texture. Missing-neighbour support is explicitly masked. Historical and recent medians of annual features are compared; only positive increases count. Score = maximum of the two positive threshold-normalized changes multiplied by each feature's own recent annual support fraction. Binary detection requires at least one feature's composite increase and enough recent years exceeding its threshold. No NDVI-loss gate; joint optical data availability still required. This gives complementary evidence for changes on already bare land.

| Option | Default |
|---|---|
| `--sigma` | 0.7 pixel |
| `--texture-size` | 5 pixels (50 m) |
| `--edge-change` | 0.015 |
| `--texture-change` | 0.02 |

Edge strength is luminance change per pixel; texture is local luminance standard deviation. It is not a Hough/rectangle classifier. Crop boundaries, shadows, alignment differences and tree clearing can trigger it. Uniform surfaces and structures below resolution may not be detected.

## 05 — Neighbourhood anomaly density (`results/neighbourhood_anomaly_density`)

Seeds: both fixed-composite NDVI loss and RGB RMS change must pass absolute thresholds, and at least two recent annual composites must support the same NDVI loss and directional RGB change. For every eligible centre, the hard density is the fraction of valid pixels within its square neighbourhood that are seeds. Only centres with enough valid neighbours and hard density >= threshold are retained. The continuous score is the neighbourhood mean of clipped (0–1) joint absolute threshold-normalized evidence × annual support fraction, divided by density threshold. The soft evidence does not require the centre or every neighbouring pixel to pass seed thresholds. The denominator excludes missing pixels and out-of-image cells.

| Option | Default |
|---|---|
| `--ndvi-loss` | 0.10 |
| `--rgb-change` | 0.035 |
| `--size` | 5 pixels (50 m) |
| `--density` | 0.24 |
| `--min-coverage` | 0.8 |

At full coverage this is about 6 seeds in a 25-pixel neighbourhood. This method intentionally maps neighbourhood centres, including unchanged pixels surrounded by changes. Its flagged area is therefore not a sum of individual changed pixels or a building footprint. Adjacent detections can merge into large components.

## 06 — PCA/EOF residual (`results/pca_eof_residual`)

Combine NDVI and RGB into a (time, pixel × 4) feature matrix. Keep pixels with at least the specified historical observation fraction (and min-obs). Standardize each historical feature by its historical median and robust scale floor, impute missing historical anomalies as zero, and centre the resulting matrix by its historical mean. Fit EOFs ONLY using historical observations via the method of snapshots (eigendecomposition of A A^T, 42 × 42 for these inputs), never a huge spatial covariance matrix. Compute each frame's coefficients by small least-squares solve on valid coordinates only; recent missing values stay missing. Undo the feature scaling for residuals. Compare historical and recent residual medians using negative NDVI and RGB RMS shift and their robust residual scales. Score = minimum of four nonnegative threshold-normalized residual shift measures × recent observation persistence. Binary detection also requires sufficient per-year support. `eof_coefficients.json` provides dates and projection coefficients; `eof_variance.png` plots explained historical variance for retained modes.

| Option | Default |
|---|---|
| `--rank` | 5 |
| `--ndvi-floor` | 0.04 |
| `--rgb-floor` | 0.025 |
| `--ndvi-z` | 2.5 |
| `--rgb-z` | 2.5 |
| `--ndvi-loss` | 0.08 |
| `--rgb-change` | 0.025 |
| `--persistence` | 0.55 |
| `--min-fit-fraction` | 0.7 |

Low-rank background removal is global and the retained modes need not have a unique physical interpretation. Genuine changes resembling historical modes can be removed, and dominant recent changes can influence fitted projection coefficients. Rank has not been optimized. Explained variance describes the historical standardized, imputed matrix, not construction detection accuracy. PCA requires more RAM and CPU than the other methods; the wrappers run methods sequentially. This implementation does not use cloud computing or scikit-learn.

## Common output schema (same grid as existing methods)

Each procedure creates its own directory under `results/`:

- `detection_score.tif` — float32, -9999 NoData, nonnegative evidence strength. No probability interpretation; different score scales across methods. Unthresholded with respect to the final hard persistence and component filters, but evidence still depends on configured thresholds and persistence terms. Changing thresholds can require recomputing scores. A score of 1 does not always reproduce the mask.
- `detection_mask.tif` — uint8, 0 eligible/non-detected, 1 detected, 255 NoData/insufficient data.
- `candidate_labels.tif` — int32 IDs, 0 eligible/non-detected, -1 NoData.
- `diagnostics.tif` — named bands with intermediate results, masked outside the method's eligibility domain.
- `rgb_composites.tif` — 6 bands: old and recent RGB, for contextual visual interpretation.
- `candidates.csv` — region ID, pixel count, raster area in m², centroid longitude/latitude, full-period median NDVI and RGB change (context, not necessarily the detector's decision variable), median and maximum evidence. CUSUM additionally reports modal crossing year.
- `candidates.geojson` — WGS84 polygon geometry with corresponding CSV properties; centroid may be outside a concave polygon.
- `detection_maps.png`, `overview.png`, `top_candidates.png` — evidence and mask, context and diagnostic maps, highest-ranked candidate imagery and NDVI time series. Map score display clips at the 99th percentile or 1, whichever is greater; GeoTIFF retains the full values. Top-candidate NDVI series are contextual and do not show PCA residuals or CUSUM accumulators.
- `summary.json` — run parameters, quality-control and output counts, eligibility and score metadata, method details.

## Testing and results

```bash
python test_detectors.py
python test_detectors.py --results results
```

The first command tests synthetic permanent, temporary (one recent year), unchanged and missing-data cases for each method. The second also checks output raster type, NoData, mask-label consistency, common CRS/affine/shape, CSV/GeoJSON count and areas. These are regression and structural tests, not ground-truth validation. See `test_report.txt` and `run.log` for the actual execution. All four methods ran on 222 acquisitions of the supplied NDVI and True Colour inputs; 42 historical and 44 recent seasonal acquisitions were used. All have 133136 eligible pixels with the initial settings, and their grids match the earlier historical median/MAD result.

| Procedure | Regions | Pixels | Area (ha) |
|---|---:|---:|---:|
| CUSUM | 302 | 6466 | 64.66 |
| Spatial edge/texture | 558 | 15441 | 154.41 |
| Neighbourhood density | 153 | 32904 | 329.04 |
| PCA/EOF residual | 90 | 937 | 9.37 |

No parameter fitting to the previously highlighted site or fusion was performed. The neighbourhood method is intentionally permissive, and component counts are affected by merging. The four methods use the same optical acquisitions and have correlated errors. Do not interpret agreement as independent confirmation. For later calibration, use independently labelled construction and non-construction sites, consider spatially separate train/validation areas, and treat different detection footprints (edges versus neighbourhood centres) appropriately. No Sentinel-1/SAR or legal buffer overlay is included.
