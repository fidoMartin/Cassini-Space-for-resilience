#!/usr/bin/env python3
"""Persistent optical surface-change screening for aligned openEO NetCDF4 rasters."""
import argparse
import csv
import json
import warnings
from pathlib import Path

import h5py
import numpy as np
from scipy import ndimage as ndi
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import rasterio
from rasterio.transform import from_origin
from rasterio.features import shapes
from rasterio.warp import transform_geom
from pyproj import CRS, Transformer


def string(value):
    return value.decode() if isinstance(value, bytes) else str(value)


def load(path, names, limits):
    """Read the supplied HDF5/NetCDF4 layout; reject unfamiliar grids/encodings."""
    with h5py.File(path, 'r') as f:
        x, y = f['x'][:], f['y'][:]
        units = string(f['t'].attrs['units'])
        if not units.startswith('days since '):
            raise ValueError(f'Unsupported time units: {units}')
        raw_t = f['t'][:]
        if not np.all(np.isfinite(raw_t)) or not np.all(raw_t == np.floor(raw_t)):
            raise ValueError('Expected integer day offsets')
        cal = string(f['t'].attrs.get('calendar', 'standard'))
        if cal not in ('standard', 'gregorian', 'proleptic_gregorian'):
            raise ValueError(f'Unsupported calendar: {cal}')
        t = np.datetime64(units.split('since ')[1][:10], 'D') + raw_t.astype('timedelta64[D]')
        crs = CRS.from_wkt(string(f['crs'].attrs['crs_wkt']))
        if not crs.is_projected or any(abs(axis.unit_conversion_factor - 1) > 1e-8 for axis in crs.axis_info[:2]):
            raise ValueError('Expected a projected grid in metres')
        if len(x) < 2 or len(y) < 2 or not np.all(np.diff(x) > 0) or not np.all(np.diff(y) < 0):
            raise ValueError('Expected increasing x and decreasing y coordinates')
        if not np.allclose(np.diff(x), x[1]-x[0]) or not np.allclose(np.diff(y), y[1]-y[0]):
            raise ValueError('Nonuniform raster grid')
        arrays, qc = [], {}
        for name in names:
            v = f[name]
            if v.shape != (len(t), len(y), len(x)) or [list(d.keys()) for d in v.dims] != [['t'], ['y'], ['x']]:
                raise ValueError(f'{name}: expected (t,y,x) dimension scales')
            a = v[:].astype(np.float32)
            for attr in ('_FillValue', 'missing_value'):
                if attr in v.attrs:
                    for fill in np.atleast_1d(v.attrs[attr]):
                        a[a == fill] = np.nan
            a = a * float(v.attrs.get('scale_factor', 1)) + float(v.attrs.get('add_offset', 0))
            bad = np.isfinite(a) & ((a < limits[0]) | (a > limits[1]))
            qc[name] = {'outside_range': int(bad.sum()), 'nonfinite_before_range_mask': int((~np.isfinite(a)).sum())}
            a[bad | ~np.isfinite(a)] = np.nan
            arrays.append(a)
        # A dataMask, if present, is an availability mask, not a cloud mask.
        if 'dataMask' in f:
            dm = f['dataMask'][:]
            if dm.shape != arrays[0].shape or [list(d.keys()) for d in f['dataMask'].dims] != [['t'], ['y'], ['x']]:
                raise ValueError('dataMask does not match raster layout')
            for a in arrays:
                a[~(dm > 0)] = np.nan
        if 'SCL' in f:
            scl = f['SCL'][:]
            if scl.shape != arrays[0].shape or [list(d.keys()) for d in f['SCL'].dims] != [['t'], ['y'], ['x']]:
                raise ValueError('SCL does not match raster layout')
            # Keep vegetation, bare/nonvegetated land, water, and unclassified.
            for a in arrays:
                a[~np.isin(scl, [4, 5, 6, 7])] = np.nan
        qc['dataMask_present'] = 'dataMask' in f
        qc['SCL_present'] = 'SCL' in f
    if len(np.unique(t)) != len(t) or not np.all(t[1:] > t[:-1]):
        raise ValueError('Acquisition dates must be unique and increasing')
    return t, x, y, crs, arrays, qc


def med(a, axis=0):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='All-NaN slice encountered')
        return np.nanmedian(a, axis=axis)


def baseline(a, old, recent, floor):
    ref = med(a[old])
    mad = med(np.abs(a[old] - ref))
    return ref, med(a[recent]), mad, np.maximum(1.4826 * mad, floor)


def rms(a):
    return np.sqrt(np.mean(a*a, axis=-1))


def fraction(hits, valid):
    n = valid.sum(axis=0)
    return np.divide(hits.sum(axis=0), n, out=np.full(n.shape, np.nan, dtype=np.float32), where=n>0)


def write_tif(path, data, transform, crs, descriptions, integer=False):
    a = np.asarray(data)
    if a.ndim == 2:
        a = a[None]
    dtype, nodata = ('int32', -1) if integer else ('float32', -9999.)
    with rasterio.open(path, 'w', driver='GTiff', height=a.shape[1], width=a.shape[2], count=a.shape[0],
                       dtype=dtype, crs=crs.to_wkt(), transform=transform, nodata=nodata, compress='deflate') as out:
        out.write(np.where(np.isfinite(a), a, nodata).astype(dtype))
        for i, desc in enumerate(descriptions, 1):
            out.set_band_description(i, desc)


def write_detection_maps(out, score, eligible, labels, transform, crs, extent):
    """Common fusion interface: nonnegative float score and uint8 0/1/255 mask."""
    score = np.where(eligible & np.isfinite(score), np.maximum(score, 0), np.nan).astype(np.float32)
    if not np.array_equal(np.isfinite(score), eligible):
        raise ValueError('Detection score must be finite at every eligible pixel')
    mask = np.where(eligible, labels > 0, 255).astype(np.uint8)
    write_tif(out/'detection_score.tif', score, transform, crs,
              ['Continuous detection evidence (higher = stronger; not probability)'])
    with rasterio.open(out/'detection_mask.tif', 'w', driver='GTiff',
                       height=mask.shape[0], width=mask.shape[1], count=1,
                       dtype='uint8', nodata=255, crs=crs.to_wkt(),
                       transform=transform, compress='deflate') as ds:
        ds.write(mask, 1)
        ds.set_band_description(1, 'Final detection: 0=no detection, 1=detected, 255=no data')
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout='constrained')
    good = score[np.isfinite(score)]
    vmax = max(1., float(np.percentile(good, 99))) if good.size else 1.
    cmap = plt.get_cmap('magma').copy(); cmap.set_bad('#bcbcbc')
    im = axes[0].imshow(score, extent=extent, cmap=cmap, vmin=0, vmax=vmax,
                        interpolation='nearest')
    fig.colorbar(im, ax=axes[0], shrink=.75, extend='max', label='Evidence score')
    axes[0].set_title('Continuous detection score')
    binary_cmap = ListedColormap(['#f2f2f2', '#d34b29']); binary_cmap.set_bad('#bcbcbc')
    im = axes[1].imshow(np.ma.masked_equal(mask, 255), extent=extent,
                        cmap=binary_cmap, vmin=0, vmax=1, interpolation='nearest')
    bar = fig.colorbar(im, ax=axes[1], shrink=.75, ticks=[0,1]); bar.ax.set_yticklabels(['No detection','Detected'])
    axes[1].set_title('Final binary mask (after spatial filter)')
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle('Gray = insufficient observations | score display clipped at 99th percentile or 1')
    fig.savefig(out/'detection_maps.png', dpi=160); plt.close(fig)
    return dict(score_file='detection_score.tif', mask_file='detection_mask.tif',
                preview_file='detection_maps.png', score_nodata=-9999., mask_nodata=255,
                mask_values={'0':'eligible, not detected','1':'detected','255':'not eligible'},
                score_min=float(good.min()) if good.size else None,
                score_max=float(good.max()) if good.size else None,
                score_eligible_pixels=int(good.size), score_is_probability=False)


def rgb_view(rgb):
    return np.clip(np.nan_to_num(rgb), 0, 1)


def draw_top(out, rows, labels, ref_rgb, new_rgb, ndvi, t, old, recent, season):
    if not rows: return
    subset = rows[:min(8,len(rows))]
    fig, axes = plt.subplots(len(subset), 3, figsize=(12, 2.6*len(subset)), squeeze=False, layout='constrained')
    for ax, row in zip(axes, subset):
        mask = labels == row['id']; yy, xx = np.where(mask)
        sy = slice(max(0, yy.min()-10), min(mask.shape[0], yy.max()+11)); sx = slice(max(0, xx.min()-10), min(mask.shape[1], xx.max()+11))
        for j, rgb in enumerate((ref_rgb,new_rgb)):
            ax[j].imshow(rgb_view(rgb[sy,sx]), interpolation='nearest')
            crop = mask[sy,sx]; outline = ndi.binary_dilation(crop) & ~crop
            ax[j].imshow(np.ma.masked_where(~outline, outline), cmap=ListedColormap(['#ff4d25']), interpolation='nearest')
            ax[j].set_title(f"#{row['id']} | {'historical' if j==0 else 'recent'} | {row['pixels']} px", fontsize=9); ax[j].axis('off')
        series = med(ndvi[:,mask],axis=1)
        ax[2].scatter(t[season],series[season],s=7,color='#777777',label='Other season samples')
        ax[2].scatter(t[old],series[old],s=9,color='#2367a0',label='Historical')
        ax[2].scatter(t[recent],series[recent],s=9,color='#c45628',label='Recent')
        ax[2].set_ylim(-1,1); ax[2].set_ylabel('Median NDVI'); ax[2].tick_params(axis='x', labelrotation=20)
        if row is subset[0]: ax[2].legend(fontsize=7,loc='lower left')
    fig.suptitle('Highest-ranked candidates — not verified buildings', fontsize=14)
    fig.savefig(out/'top_candidates.png',dpi=145); plt.close(fig)


