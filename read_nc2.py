"""Render first and last acquisitions from openEO NDVI and Highlight exports."""
import argparse
from contextlib import ExitStack
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from netCDF4 import Dataset, num2date


def acquisition_times(ds):
    t = ds["t"]
    return num2date(t[:], t.units, getattr(t, "calendar", "standard"))


def read_plane(ds, band, index):
    variable = ds[band]
    dims = variable.dimensions
    if len(dims) != 3 or set(dims) != {"t", "y", "x"}:
        raise ValueError(f"{band}: expected t, y, x dimensions, got {dims}")
    key = tuple(index if d == "t" else slice(None) for d in dims)
    plane = np.ma.masked_invalid(variable[key])
    if dims.index("x") < dims.index("y"):
        plane = plane.T
    if ds["y"][0] < ds["y"][-1]:
        plane = plane[::-1]
    if ds["x"][0] > ds["x"][-1]:
        plane = plane[:, ::-1]
    return plane


def render(rows, output):
    base = rows[0][1]
    times = acquisition_times(base)
    if not len(times):
        raise ValueError("The input contains no acquisitions.")
    for _, ds in rows[1:]:
        for coord in ("x", "y"):
            if not np.array_equal(ds[coord][:], base[coord][:]):
                raise ValueError(f"The files have different {coord} coordinates.")
        if not np.array_equal(acquisition_times(ds), times):
            raise ValueError("The files have different acquisition dates.")

    fig, axes = plt.subplots(len(rows), 2, figsize=(10, 3.9 * len(rows)),
                             layout="constrained", squeeze=False)
    for row, (label, ds) in enumerate(rows):
        for col, i in enumerate((0, len(times) - 1)):
            ax = axes[row, col]
            if label == "NDVI":
                im = ax.imshow(read_plane(ds, "NDVI", i), interpolation="nearest",
                               origin="upper", cmap="RdYlGn", vmin=-1, vmax=1)
            else:
                rgb = np.stack([read_plane(ds, b, i).filled(np.nan)
                                for b in ("B04", "B03", "B02")], axis=-1)
                valid = np.isfinite(rgb).all(axis=-1)
                if "dataMask" in ds.variables:
                    valid &= read_plane(ds, "dataMask", i).filled(0) > 0
                rgba = np.dstack((np.clip(np.nan_to_num(rgb), 0, 1), valid))
                ax.imshow(rgba, origin="upper", interpolation="nearest")
            if row == 0:
                ax.set_title(f"{times[i]:%Y-%m-%d}   ·   Frame {i}")
            ax.set_xticks([])
            ax.set_yticks([])
        axes[row, 0].set_ylabel(label, fontsize=13)
        if label == "NDVI":
            fig.colorbar(im, ax=axes[row, :], location="bottom", shrink=.55,
                         aspect=40, label="NDVI")
    fig.savefig(output, dpi=170)
    plt.close(fig)
    print(output.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Primary NetCDF input")
    parser.add_argument("-v", "--variable", type=str.lower, choices=("ndvi", "highlight"))
    parser.add_argument("--highlight", type=Path, help="Add RGB above the primary NDVI file")
    parser.add_argument("-o", "--output", type=Path, help="Output PNG path")
    args = parser.parse_args()
    with ExitStack() as stack:
        ds = stack.enter_context(Dataset(args.path))
        mode = args.variable or ("ndvi" if "NDVI" in ds.variables else "highlight")
        if args.highlight and mode != "ndvi":
            parser.error("--highlight requires an NDVI primary input")
        rows = []
        if args.highlight:
            rows.append(("Highlight RGB", stack.enter_context(Dataset(args.highlight))))
        rows.append(("NDVI" if mode == "ndvi" else "Highlight RGB", ds))
        for label, dataset in rows:
            bands = ("NDVI",) if label == "NDVI" else ("B04", "B03", "B02")
            missing = set(bands).difference(dataset.variables)
            if missing:
                parser.error(f"{dataset.filepath()} is missing {', '.join(sorted(missing))}")
        default = "sentinel2_endpoint_frames.png" if args.highlight else f"{args.path.stem}_endpoints.png"
        render(rows, args.output or Path(default))


if __name__ == "__main__":
    main()
