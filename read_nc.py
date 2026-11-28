"""Run: python -i load_ndvi.py path/to/result.nc"""
import argparse
import atexit
from datetime import date, datetime

import numpy as np

from netCDF4 import Dataset, num2date


def open_variable(path, variable_name="NDVI"):
    """Return the open dataset and the requested variable. Caller closes the dataset."""
    ds = Dataset(path, mode="r")
    requested = variable_name.casefold()

    for name, variable in ds.variables.items():
        if name.casefold() == requested:
            return ds, variable

    available = ", ".join(ds.variables)
    ds.close()
    raise KeyError(f"Variable {variable_name!r} not found. Available: {available}")

def read_map(variable, index=0):
    """Read one acquisition, leaving spatial dimensions in file order."""
    key = tuple(index if dim.lower() in ("t", "time") else slice(None)
                for dim in variable.dimensions)
    return variable[key]


def plot_timeframe(variable, times, start, end, *, kind="series", show=True):
    """Plot spatial mean NDVI by date, or a per-pixel temporal mean (kind="map").

    Both YYYY-MM-DD bounds are inclusive. Returns the Matplotlib figure and axes.
    """
    import matplotlib.pyplot as plt

    first, last = date.fromisoformat(start), date.fromisoformat(end)
    if first > last:
        raise ValueError("The start date must be on or before the end date.")
    if kind not in ("series", "map"):
        raise ValueError("kind must be 'series' or 'map'.")
    if times is None or any(not hasattr(t, "year") for t in times):
        raise ValueError("Decoded acquisition dates are required.")
    selected = []
    for i, t in enumerate(times):
        stamp = datetime(t.year, t.month, t.day, t.hour, t.minute, t.second)
        if first <= stamp.date() <= last:
            selected.append((stamp, i))
    if not selected:
        raise ValueError(f"No acquisitions between {start} and {end}.")

    selected.sort()
    if kind == "series":
        means = []
        for _, i in selected:
            frame = np.ma.masked_invalid(read_map(variable, i))
            means.append(float(frame.mean()) if frame.count() else np.nan)
        fig, ax = plt.subplots(layout="constrained")
        ax.plot([t for t, _ in selected], means, ".-")
        ax.set(xlabel="Acquisition date", ylabel="Spatial mean NDVI")
        fig.autofmt_xdate()
    else:
        dims = [d for d in variable.dimensions if d.lower() not in ("t", "time")]
        if len(dims) != 2:
            raise ValueError(f"Expected two spatial dimensions, found {dims}.")
        total = np.zeros([len(variable.group().dimensions[d]) for d in dims])
        count = np.zeros(total.shape, dtype=np.int32)
        for _, i in selected:
            frame = np.ma.masked_invalid(read_map(variable, i))
            total += frame.filled(0)
            count += ~np.ma.getmaskarray(frame)
        mean = np.ma.array(total / np.maximum(count, 1), mask=count == 0)
        # Put x/longitude on the horizontal axis if stored first.
        if dims[0].lower() in ("x", "lon", "longitude"):
            dims.reverse()
            mean = mean.T
        coords = variable.group().variables
        y, x = (coords.get(d) for d in dims)
        fig, ax = plt.subplots(layout="constrained")
        mesh = ax.pcolormesh(x[:] if x is not None else np.arange(mean.shape[1]),
                             y[:] if y is not None else np.arange(mean.shape[0]),
                             mean, shading="auto", cmap="RdYlGn", vmin=-1, vmax=1)
        ax.set(xlabel=dims[1], ylabel=dims[0], aspect="equal")
        fig.colorbar(mesh, ax=ax, label="Temporal mean NDVI")
    ax.set_title(f"{start} to {end} ({len(selected)} acquisitions)")
    if show:
        plt.show()
    return fig, ax


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="Downloaded NDVI NetCDF file")
    parser.add_argument("--variable", "-v", default="NDVI", help="Name of the variable to plot")
    args = parser.parse_args()
    ds, var = open_variable(args.path, args.variable if hasattr(args, "variable") else "NDVI")
    atexit.register(ds.close)
    print("Variables:", ", ".join(ds.variables))
    print("NDVI dimensions:", dict(zip(var.dimensions, var.shape)))
    time_dim = next((d for d in var.dimensions if d.lower() in ("t", "time")), None)
    times = None

    
    if time_dim in ds.variables:
        time = ds.variables[time_dim]
        times = time[:]
        if "since" in getattr(time, "units", ""):
            times = num2date(times, time.units, getattr(time, "calendar", "standard"))
        print("First five acquisition times:", list(map(str, times[:5])))

    fig, ax = plot_timeframe(var, times, "2015-08-07", "2025-06-30", show=False)
    fig.savefig(f"{var.name}_june_2025_series.png", dpi=180, bbox_inches="tight")
    
    fig, ax = plot_timeframe(var, times, "2015-08-07", "2025-06-30", kind="map", show=False)
    fig.savefig(f"{var.name}_june_2025_map.png", dpi=180, bbox_inches="tight")
