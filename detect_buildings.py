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


def draw_results(out, ref, new, r0, r1, mad, loss, zn, zr, pers, edge, labels, extent, args):
    fig, axes = plt.subplots(3, 4, figsize=(17, 11), layout='constrained')
    def plot(ax, data, title, cmap=None, vmin=None, vmax=None):
        im = ax.imshow(data, extent=extent, cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest')
        ax.set_title(title, fontsize=10); ax.set_xticks([]); ax.set_yticks([])
        if cmap: fig.colorbar(im, ax=ax, shrink=.70)
    p = axes.ravel()
    plot(p[0], rgb_view(r0), 'Historical RGB median')
    plot(p[1], rgb_view(r1), 'Recent RGB median')
    plot(p[2], ref, 'Historical NDVI median', 'RdYlGn', -1, 1)
    plot(p[3], new, 'Recent NDVI median', 'RdYlGn', -1, 1)
    plot(p[4], mad, 'Historical NDVI MAD (raw)', 'magma', 0, .3)
    plot(p[5], loss, 'NDVI loss (old − new)', 'RdBu_r', -.5, .5)
    plot(p[6], zn, 'Robust NDVI loss score', 'RdBu_r', -6, 6)
    plot(p[7], zr, 'Robust RGB change score', 'magma', 0, 6)
    plot(p[8], pers, 'Recent joint persistence', 'viridis', 0, 1)
    plot(p[9], edge, 'Increase in RGB luminance edge strength', 'magma', 0, .15)
    plot(p[10], np.where(labels>0, 1., 0.), 'Retained change regions', 'gray_r', 0, 1)
    plot(p[11], rgb_view(r1), 'Candidate regions on recent composite')
    if np.any(labels>0):
        # Dilation for display only; the labels and reported areas remain unchanged.
        outline = ndi.binary_dilation(labels>0, iterations=2) & ~(labels>0)
        p[11].imshow(np.ma.masked_where(~outline, outline), extent=extent, cmap=ListedColormap(['#ff4d25']), interpolation='nearest', alpha=.85)
    fig.suptitle(f'Persistent optical surface change | {args.old[0]}–{args.old[1]} vs {args.recent[0]}–{args.recent[1]} | months {args.months[0]}–{args.months[1]}', fontsize=15)
    fig.savefig(out/'overview.png', dpi=160); plt.close(fig)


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


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('ndvi',type=Path); p.add_argument('rgb',type=Path)
    p.add_argument('--out',type=Path,default=Path('results/historical_median_mad'), help='Output directory (default: results/historical_median_mad)')
    p.add_argument('--old',nargs=2,type=int,default=[2015,2020],metavar=('START_YEAR','END_YEAR'))
    p.add_argument('--recent',nargs=2,type=int,default=[2024,2026],metavar=('START_YEAR','END_YEAR'))
    p.add_argument('--months',nargs=2,type=int,default=[5,9],metavar=('START_MONTH','END_MONTH'))
    p.add_argument('--ndvi-z',type=float,default=2.5); p.add_argument('--rgb-z',type=float,default=2.5)
    p.add_argument('--ndvi-loss',type=float,default=.12); p.add_argument('--rgb-change',type=float,default=.035)
    p.add_argument('--ndvi-floor',type=float,default=.04); p.add_argument('--rgb-floor',type=float,default=.025)
    p.add_argument('--persistence',type=float,default=.55); p.add_argument('--min-years',type=int,default=2)
    p.add_argument('--min-obs',type=int,default=8); p.add_argument('--min-year-obs',type=int,default=4)
    p.add_argument('--min-pixels',type=int,default=4)
    a=p.parse_args()
    if not a.old[0]<=a.old[1]<a.recent[0]<=a.recent[1] or not 1<=a.months[0]<=a.months[1]<=12:
        p.error('Use ordered, nonoverlapping year ranges and ordered months 1–12')
    if not 0<a.persistence<=1 or any(v<=0 for v in [a.ndvi_z,a.rgb_z,a.ndvi_loss,a.rgb_change,a.ndvi_floor,a.rgb_floor,a.min_years,a.min_obs,a.min_year_obs,a.min_pixels]):
        p.error('Thresholds/counts must be positive; persistence must be in (0,1]')
    if a.min_years>a.recent[1]-a.recent[0]+1: p.error('--min-years exceeds recent year range')
    t,x,y,crs,arr,q1=load(a.ndvi,['NDVI'],(-1,1)); ndvi=arr[0]
    t2,x2,y2,crs2,arr,q2=load(a.rgb,['B04','B03','B02'],(0,1))
    if not (np.array_equal(t,t2) and np.array_equal(x,x2) and np.array_equal(y,y2) and crs==crs2):
        raise ValueError('NDVI and RGB grids/dates differ; co-register before use')
    rgb=np.stack(arr,axis=-1); del arr
    years=t.astype('datetime64[Y]').astype(int)+1970; months=t.astype('datetime64[M]').astype(int)%12+1
    season=(months>=a.months[0])&(months<=a.months[1]); old=season&(years>=a.old[0])&(years<=a.old[1]); recent=season&(years>=a.recent[0])&(years<=a.recent[1])
    if min(old.sum(),recent.sum())<a.min_obs: raise ValueError('Not enough seasonal observations in one reference period')
    print(f'Historical: {old.sum()} | Recent: {recent.sum()}',flush=True)
    # Joint validity ensures all channels describe the same samples.
    valid=np.isfinite(ndvi)&np.isfinite(rgb).all(axis=-1)
    ndvi[~valid]=np.nan; rgb[~valid]=np.nan
    n0,n1,mad,ns=baseline(ndvi,old,recent,a.ndvi_floor)
    r0,r1,rmad,rs=baseline(rgb,old,recent,a.rgb_floor)
    loss=n0-n1; zn=loss/ns; delta=r1-r0; color=rms(delta); zr=rms(delta/rs)
    # Directional projection tests whether each acquisition changes in the same
    # RGB direction as the recent median (rather than arbitrary brightness noise).
    direction=np.divide(delta,np.linalg.norm(delta,axis=-1,keepdims=True),out=np.zeros_like(delta),where=np.linalg.norm(delta,axis=-1,keepdims=True)>0)
    projection=np.sum((rgb[recent]-r0)*direction,axis=-1)/np.sqrt(3)
    hits=(n0-ndvi[recent]>=np.maximum(a.ndvi_loss,ns)) & (projection>=np.maximum(a.rgb_change,.5*color)) & valid[recent]
    pers=fraction(hits,valid[recent]); year_pass=np.zeros(n0.shape,np.int16)
    yr_counts={}
    for yr in np.unique(years[recent]):
        ix=years[recent]==yr; count=valid[recent][ix].sum(axis=0)
        year_pass+=(count>=a.min_year_obs)&(fraction(hits[ix],valid[recent][ix])>=a.persistence)
        yr_counts[str(yr)]=int(ix.sum())
    old_count=valid[old].sum(axis=0); new_count=valid[recent].sum(axis=0)
    eligible=(old_count>=a.min_obs)&(new_count>=a.min_obs)
    raw=eligible&(loss>=a.ndvi_loss)&(zn>=a.ndvi_z)&(color>=a.rgb_change)&(zr>=a.rgb_z)
    persistent=raw&(pers>=a.persistence)&(year_pass>=a.min_years)
    # Four-connected components; do not inflate area with closing/dilation.
    lab,n=ndi.label(persistent); counts=np.bincount(lab.ravel()); keep=np.flatnonzero(counts>=a.min_pixels); keep=keep[keep!=0]
    # Local edge increase as supplementary evidence (not a hard gate).
    def grad(r):
        lum=np.mean(r,axis=-1); good=np.isfinite(lum); filled=np.where(good,lum,0)
        weight=ndi.gaussian_filter(good.astype(float),.7); sm=ndi.gaussian_filter(filled,.7)/np.maximum(weight,1e-6)
        g=np.hypot(ndi.sobel(sm,axis=0)/8,ndi.sobel(sm,axis=1)/8); g[weight<.99]=np.nan
        return g
    edge=np.maximum(grad(r1)-grad(r0),0)
    # Rank by median of the weaker evidence multiplied by persistence; heuristic, not probability.
    score=np.minimum(zn,zr)*pers
    # Continuous evidence before hard persistence/year/component filters.
    # Scale all four composite terms relative to their configured thresholds.
    detection_score = np.maximum(0, np.minimum.reduce([
        loss/a.ndvi_loss, zn/a.ndvi_z, color/a.rgb_change, zr/a.rgb_z
    ])) * pers
    ranked=sorted(keep,key=lambda k:(-float(med(score[lab==k])),-int(counts[k]),int(k)))
    remap=np.zeros(n+1,np.int32); remap[ranked]=np.arange(1,len(ranked)+1); labels=remap[lab]
    dx=float(x[1]-x[0]); dy=float(y[0]-y[1]); transform=from_origin(x[0]-dx/2,y[0]+dy/2,dx,dy)
    extent=[x[0]-dx/2,x[-1]+dx/2,y[-1]-dy/2,y[0]+dy/2]; to_ll=Transformer.from_crs(crs,4326,always_xy=True)
    rows=[]
    for k in range(1,len(ranked)+1):
        mask=labels==k; yy,xx=np.where(mask); lon,lat=to_ll.transform(float(x[xx].mean()),float(y[yy].mean()))
        rows.append(dict(id=k,pixels=int(mask.sum()),area_m2=float(mask.sum()*dx*dy),longitude=float(lon),latitude=float(lat),ndvi_old=float(med(n0[mask])),ndvi_recent=float(med(n1[mask])),ndvi_loss=float(med(loss[mask])),ndvi_z=float(med(zn[mask])),rgb_z=float(med(zr[mask])),rgb_change=float(med(color[mask])),persistence=float(med(pers[mask])),support_years=float(med(year_pass[mask])),edge_increase=float(med(edge[mask])) if np.isfinite(edge[mask]).any() else None,rank_score=float(med(score[mask]))))
    out=a.out; out.mkdir(parents=True,exist_ok=True)
    fields=['id','pixels','area_m2','longitude','latitude','ndvi_old','ndvi_recent','ndvi_loss','ndvi_z','rgb_z','rgb_change','persistence','support_years','edge_increase','rank_score']
    with (out/'candidates.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    features=[]
    for geom,k in shapes(labels,mask=labels>0,transform=transform,connectivity=4):
        features.append(dict(type='Feature',geometry=transform_geom(crs.to_wkt(),'EPSG:4326',geom),properties=rows[int(k)-1]))
    (out/'candidates.geojson').write_text(json.dumps(dict(type='FeatureCollection',features=features),indent=2,allow_nan=False))
    bands=[n0,n1,mad,ns,loss,zn,color,zr,pers,year_pass,edge,old_count,new_count,raw,persistent]
    names=['NDVI historical median','NDVI recent median','NDVI historical MAD','NDVI robust scale with floor','NDVI loss','NDVI loss robust score','RGB RMS change','RGB robust RMS change score','Joint recent persistence','Supporting recent years','Positive edge gradient change','Historical valid observations','Recent valid observations','Composite threshold pass','Persistence threshold pass']
    write_tif(out/'diagnostics.tif',np.stack(bands),transform,crs,names)
    export_info=write_detection_maps(out,detection_score,eligible,labels,transform,crs,extent)
    export_info['score_formula']='max(0,min(NDVI_loss/ndvi_loss_threshold, NDVI_z/ndvi_z_threshold, RGB_change/rgb_change_threshold, RGB_z/rgb_z_threshold))*joint_recent_persistence'
    write_tif(out/'candidate_labels.tif',np.where(eligible,labels,-1),transform,crs,['Candidate ID (0=background; -1=no data)'],True)
    write_tif(out/'rgb_composites.tif',np.concatenate([r0,r1],axis=-1).transpose(2,0,1),transform,crs,['Old red','Old green','Old blue','Recent red','Recent green','Recent blue'])
    draw_results(out,n0,n1,r0,r1,mad,loss,zn,zr,pers,edge,labels,extent,a)
    # Remove stale optional plot when rerunning into the same directory.
    (out/'top_candidates.png').unlink(missing_ok=True)
    draw_top(out,rows,labels,r0,r1,ndvi,t,old,recent,season)
    summary=dict(parameters={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},acquisitions=len(t),first=str(t[0]),last=str(t[-1]),shape=[len(y),len(x)],crs=crs.to_string(),pixel_area_m2=dx*dy,historical_count=int(old.sum()),recent_count=int(recent.sum()),recent_year_counts=yr_counts,quality_control={'ndvi':q1,'rgb':q2},eligible_pixels=int(eligible.sum()),composite_pass_pixels=int(raw.sum()),persistent_pass_pixels=int(persistent.sum()),candidate_regions=len(rows),candidate_pixels=int((labels>0).sum()),candidate_area_m2=float((labels>0).sum()*dx*dy),warning='Optical change candidates only. No building ground truth, no SAR, no legal-status assessment. Thresholds are heuristic. Absence of SCL limits cloud screening.')
    summary['procedure']='historical_median_mad'
    summary['fusion_outputs']=export_info
    (out/'summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__': main()
