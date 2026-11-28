"""Run: python -i load_ndvi.py path/to/result.nc"""
import argparse
import atexit

from netCDF4 import Dataset, num2date


def open_ndvi(path):
    """Open an openEO NetCDF for reading. The caller owns the open dataset."""
    ds = Dataset(path, mode="r")
    for name, variable in ds.variables.items():
        if name.casefold() == "ndvi":
            return ds, variable
    names = ", ".join(ds.variables)
    ds.close()
    raise KeyError(f"No NDVI variable found. Available variables: {names}")


def read_map(variable, index=0):
    """Read one acquisition, leaving spatial dimensions in file order."""
    key = tuple(index if dim.lower() in ("t", "time") else slice(None)
                for dim in variable.dimensions)
    return variable[key]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="Downloaded NDVI NetCDF file")
    args = parser.parse_args()
    ds, ndvi = open_ndvi(args.path)
    atexit.register(ds.close)
    print("Variables:", ", ".join(ds.variables))
    print("NDVI dimensions:", dict(zip(ndvi.dimensions, ndvi.shape)))
    time_dim = next((d for d in ndvi.dimensions if d.lower() in ("t", "time")), None)
    times = None
    if time_dim in ds.variables:
        time = ds.variables[time_dim]
        times = time[:]
        if "since" in getattr(time, "units", ""):
            times = num2date(times, time.units, getattr(time, "calendar", "standard"))
        print("First five acquisition times:", list(map(str, times[:5])))
