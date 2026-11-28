#!/usr/bin/env python3
"""Rolling temporal median optical change screening."""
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

"""
Example usage:
python detect_buildings.py \
    data/result_NDVI.nc \
    data/result_Highlight.nc

"""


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


def grad(r):
    lum=np.mean(r,axis=-1); good=np.isfinite(lum)
    weight=ndi.gaussian_filter(good.astype(float),.7)
    sm=ndi.gaussian_filter(np.where(good,lum,0),.7)/np.maximum(weight,1e-6)
    g=np.hypot(ndi.sobel(sm,axis=0)/8,ndi.sobel(sm,axis=1)/8); g[weight<.99]=np.nan
    return g


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('ndvi',type=Path); p.add_argument('rgb',type=Path)
    p.add_argument('--out',type=Path,default=Path('results/rolling_temporal_median'), help='Output directory (default: results/rolling_temporal_median)')
    p.add_argument('--months',nargs=2,type=int,default=[5,9])
    p.add_argument('--window-years',type=int,default=2); p.add_argument('--step-years',type=int,default=1)
    p.add_argument('--ndvi-loss',type=float,default=.12); p.add_argument('--rgb-change',type=float,default=.035)
    p.add_argument('--persistence',type=float,default=.55); p.add_argument('--min-obs',type=int,default=8)
    p.add_argument('--min-year-obs',type=int,default=4); p.add_argument('--min-pixels',type=int,default=4)
    p.add_argument('--latest-years',type=int,default=2,help='0 disables latest confirmation')
    p.add_argument('--ndvi-floor',type=float,default=.04); p.add_argument('--rgb-floor',type=float,default=.025)
    a=p.parse_args()
    if not 1<=a.months[0]<=a.months[1]<=12 or not 0<a.persistence<=1 or a.latest_years<0 or any(v<=0 for v in [a.window_years,a.step_years,a.ndvi_loss,a.rgb_change,a.min_obs,a.min_year_obs,a.min_pixels,a.ndvi_floor,a.rgb_floor]): p.error('Invalid thresholds, counts or months')
    t,x,y,crs,arr,q1=load(a.ndvi,['NDVI'],(-1,1)); ndvi=arr[0]
    t2,x2,y2,crs2,arr,q2=load(a.rgb,['B04','B03','B02'],(0,1))
    if not (np.array_equal(t,t2) and np.array_equal(x,x2) and np.array_equal(y,y2) and crs==crs2): raise ValueError('Input grids/dates differ')
    rgb=np.stack(arr,axis=-1); del arr
    years=t.astype('datetime64[Y]').astype(int)+1970; months=t.astype('datetime64[M]').astype(int)%12+1
    season=(months>=a.months[0])&(months<=a.months[1]); yr0=int(years[season].min()); yr1=int(years[season].max())
    valid=np.isfinite(ndvi)&np.isfinite(rgb).all(axis=-1); ndvi[~valid]=np.nan; rgb[~valid]=np.nan
    dims=ndvi.shape[1:]; w=a.window_years
    by_year={yr:season&(years==yr) for yr in range(yr0,yr1+1)}
    counts={yr:valid[ix].sum(axis=0) for yr,ix in by_year.items()}
    latest_yrs=list(range(yr1-a.latest_years+1,yr1+1)) if a.latest_years else []
    if a.latest_years>yr1-yr0+1 or any(by_year[yr].sum()<a.min_year_obs for yr in latest_yrs): raise ValueError('Insufficient latest observations')
    latest=season&np.isin(years,latest_yrs)
    last_n=med(ndvi[latest]) if latest_yrs else None; last_rgb=med(rgb[latest]) if latest_yrs else None
    names=['ndvi_old','ndvi_recent','mad','scale','ndvi_loss','ndvi_z','rgb_change','rgb_z','persistence','support_years','edge_increase','old_count','new_count','latest_persistence','rank_score']
    maps={k:np.full(dims,np.nan,np.float32) for k in names}
    before_rgb=np.full((*dims,3),np.nan,np.float32); after_rgb=before_rgb.copy()
    detection_score=np.zeros(dims,np.float32)  # max continuous evidence across all eligible windows
    best=np.full(dims,-np.inf,np.float32); best_stage=np.full(dims,-1,np.int8); event=np.zeros(dims,np.int16)
    ever_eligible=np.zeros(dims,bool); ever_raw=ever_eligible.copy(); ever_post=ever_eligible.copy(); ever_confirm=ever_eligible.copy()
    window_stats=[]; composites={}
    for boundary in range(yr0+w,yr1-w+2,a.step_years):
        preyrs=list(range(boundary-w,boundary)); postyrs=list(range(boundary,boundary+w))
        pre=season&np.isin(years,preyrs); post=season&np.isin(years,postyrs)
        if min(pre.sum(),post.sum())<a.min_obs or any(by_year[yr].sum()<a.min_year_obs for yr in preyrs+postyrs):
            window_stats.append(dict(boundary_year=boundary,skipped='Insufficient acquisitions')); continue
        print(f'Window {preyrs} -> {postyrs}',flush=True)
        n0,n1,mad,ns=baseline(ndvi,pre,post,a.ndvi_floor); r0,r1,rmad,rs=baseline(rgb,pre,post,a.rgb_floor)
        composites[boundary]=(r0,r1)
        loss=n0-n1; delta=r1-r0; color=rms(delta); zn=loss/ns; zr=rms(delta/rs)
        norm=np.linalg.norm(delta,axis=-1,keepdims=True); direction=np.divide(delta,norm,out=np.zeros_like(delta),where=norm>0)
        def hits(ix):
            projection=np.sum((rgb[ix]-r0)*direction,axis=-1)/np.sqrt(3)
            return (n0-ndvi[ix]>=a.ndvi_loss)&(projection>=a.rgb_change)&valid[ix]
        old_count=valid[pre].sum(axis=0); new_count=valid[post].sum(axis=0)
        eligible=(old_count>=a.min_obs)&(new_count>=a.min_obs)
        for yr in set(preyrs+postyrs+latest_yrs): eligible &= counts[yr]>=a.min_year_obs
        raw=eligible&(loss>=a.ndvi_loss)&(color>=a.rgb_change)
        h=hits(post); pers=fraction(h,valid[post]); support=np.zeros(dims,np.int16)
        for yr in postyrs:
            ix=years[post]==yr; support+=fraction(h[ix],valid[post][ix])>=a.persistence
        persistent=raw&(pers>=a.persistence)&(support==w)
        lp=np.full(dims,np.nan,np.float32); confirmed=persistent.copy()
        if latest_yrs:
            lh=hits(latest); lp=fraction(lh,valid[latest]); confirmed &= lp>=a.persistence
            for yr in latest_yrs:
                ix=years[latest]==yr; confirmed &= fraction(lh[ix],valid[latest][ix])>=a.persistence
            confirmed &= (n0-last_n>=a.ndvi_loss)&(np.sum((last_rgb-r0)*direction,axis=-1)/np.sqrt(3)>=a.rgb_change)
        ever_eligible|=eligible; ever_raw|=raw; ever_post|=persistent; ever_confirm|=confirmed
        # Select strongest confirmed window; otherwise show best lower-stage window for diagnostics.
        stage=np.where(eligible,0,-1); stage[raw]=1; stage[persistent]=2; stage[confirmed]=3
        score=np.minimum(loss/a.ndvi_loss,color/a.rgb_change)*np.nan_to_num(pers,nan=0)
        if latest_yrs: score*=np.nan_to_num(lp,nan=0)
        # Independent of stage-prioritised selection used for original diagnostics/ranking.
        detection_score[eligible]=np.maximum(detection_score[eligible],np.maximum(0,score[eligible]))
        choose=eligible&((stage>best_stage)|((stage==best_stage)&(score>best)))
        best[choose]=score[choose]; best_stage[choose]=stage[choose]; event[choose]=boundary
        vals=[n0,n1,mad,ns,loss,zn,color,zr,pers,support,np.maximum(grad(r1)-grad(r0),0),old_count,new_count,lp,score]
        for name,val in zip(names,vals): maps[name][choose]=val[choose]
        before_rgb[choose]=r0[choose]; after_rgb[choose]=r1[choose]
        window_stats.append(dict(boundary_year=boundary,pre_years=preyrs,post_years=postyrs,pre_observations=int(pre.sum()),post_observations=int(post.sum()),eligible_pixels=int(eligible.sum()),raw_pixels=int(raw.sum()),persistent_pixels=int(persistent.sum()),confirmed_pixels=int(confirmed.sum())))
        print(f'  raw={raw.sum()} persistent={persistent.sum()} confirmed={confirmed.sum()}',flush=True)
    if not ever_eligible.any(): raise ValueError('No eligible rolling windows')
    lab,n=ndi.label(ever_confirm); sizes=np.bincount(lab.ravel()); keep=np.flatnonzero(sizes>=a.min_pixels); keep=keep[keep!=0]
    ranked=sorted(keep,key=lambda k:(-float(med(best[lab==k])),-int(sizes[k]),int(k)))
    remap=np.zeros(n+1,np.int32); remap[ranked]=np.arange(1,len(ranked)+1); labels=remap[lab]
    dx=float(x[1]-x[0]); dy=float(y[0]-y[1]); transform=from_origin(x[0]-dx/2,y[0]+dy/2,dx,dy)
    extent=[x[0]-dx/2,x[-1]+dx/2,y[-1]-dy/2,y[0]+dy/2]; to_ll=Transformer.from_crs(crs,4326,always_xy=True)
    rows=[]; metric_keys=['ndvi_old','ndvi_recent','ndvi_loss','ndvi_z','rgb_z','rgb_change','persistence','support_years','edge_increase','rank_score','latest_persistence']
    for k in range(1,len(ranked)+1):
        mask=labels==k; yy,xx=np.where(mask); lon,lat=to_ll.transform(float(x[xx].mean()),float(y[yy].mean()))
        ev=event[mask]; un,ct=np.unique(ev,return_counts=True); mode=int(un[np.argmax(ct)])
        row=dict(id=k,pixels=int(mask.sum()),area_m2=float(mask.sum()*dx*dy),longitude=float(lon),latitude=float(lat))
        for key in metric_keys:
            v=maps[key][mask]; row[key]=float(med(v)) if np.isfinite(v).any() else None
        row.update(boundary_year=mode,boundary_year_min=int(ev.min()),boundary_year_max=int(ev.max()),boundary_agreement=float(ct.max()/len(ev))); rows.append(row)
    out=a.out; out.mkdir(parents=True,exist_ok=True)
    fields=['id','pixels','area_m2','longitude','latitude']+metric_keys+['boundary_year','boundary_year_min','boundary_year_max','boundary_agreement']
    with (out/'candidates.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    features=[dict(type='Feature',geometry=transform_geom(crs.to_wkt(),'EPSG:4326',geom),properties=rows[int(k)-1]) for geom,k in shapes(labels,mask=labels>0,transform=transform,connectivity=4)]
    (out/'candidates.geojson').write_text(json.dumps(dict(type='FeatureCollection',features=features),indent=2,allow_nan=False))
    write_tif(out/'diagnostics.tif',np.stack([maps[k] for k in names]+[np.where(ever_eligible,event,np.nan),ever_raw,ever_post,ever_confirm]),transform,crs,names+['Selected boundary year','Any composite threshold pass','Any local persistence pass','Any latest-confirmed pass'])
    export_info=write_detection_maps(out,detection_score,ever_eligible,labels,transform,crs,extent)
    export_info['score_formula']='max_over_eligible_windows(max(0,min(NDVI_loss/ndvi_loss_threshold, RGB_change/rgb_change_threshold))*local_persistence*latest_persistence_if_enabled)'
    write_tif(out/'candidate_labels.tif',np.where(ever_eligible,labels,-1),transform,crs,['Candidate ID (0=background; -1=no data)'],True)
    write_tif(out/'change_year.tif',np.where(labels>0,event,np.where(ever_eligible,0,-1)),transform,crs,['Selected boundary year (0=background; -1=no data)'],True)
    write_tif(out/'rgb_composites.tif',np.concatenate([before_rgb,after_rgb],axis=-1).transpose(2,0,1),transform,crs,['Before red','Before green','Before blue','After red','After green','After blue'])
    fig,axes=plt.subplots(3,4,figsize=(17,11),layout='constrained')
    def plot(ax,data,title,cmap=None,vmin=None,vmax=None):
        im=ax.imshow(data,extent=extent,cmap=cmap,vmin=vmin,vmax=vmax,interpolation='nearest'); ax.set_title(title,fontsize=10); ax.set_xticks([]); ax.set_yticks([])
        if cmap: fig.colorbar(im,ax=ax,shrink=.7)
    panels=[(rgb_view(before_rgb),'Selected before RGB'),(rgb_view(after_rgb),'Selected after RGB'),(maps['ndvi_old'],'Before NDVI','RdYlGn',-1,1),(maps['ndvi_recent'],'After NDVI','RdYlGn',-1,1),(maps['mad'],'Before NDVI MAD','magma',0,.3),(maps['ndvi_loss'],'NDVI decrease','RdBu_r',-.5,.5),(maps['ndvi_z'],'NDVI robust score (diagnostic)','RdBu_r',-6,6),(maps['rgb_change'],'RGB RMS change','magma',0,.2),(maps['persistence'],'Local persistence','viridis',0,1),(np.where(labels>0,event,np.nan),'Candidate boundary year','viridis',yr0+w,yr1-w+1),(labels>0,'Retained regions','gray_r',0,1),(rgb_view(last_rgb if latest_yrs else after_rgb),'Candidates on latest RGB' if latest_yrs else 'Candidates on selected RGB')]
    for ax,panel in zip(axes.ravel(),panels): plot(ax,*panel)
    outline=ndi.binary_dilation(labels>0,iterations=2)&~(labels>0)
    axes.ravel()[-1].imshow(np.ma.masked_where(~outline,outline),extent=extent,cmap=ListedColormap(['#ff4d25']),alpha=.85,interpolation='nearest')
    fig.suptitle(f'Rolling temporal median | {w} years before / after | selected-window mosaics (not single-date images)',fontsize=14)
    fig.savefig(out/'overview.png',dpi=160); plt.close(fig)
    (out/'top_candidates.png').unlink(missing_ok=True)
    if rows:
        fig,axes=plt.subplots(min(8,len(rows)),3,figsize=(12,2.65*min(8,len(rows))),squeeze=False,layout='constrained')
        for ax,row in zip(axes,rows[:8]):
            mask=labels==row['id']; yy,xx=np.where(mask); b=row['boundary_year']; r0,r1=composites[b]
            sy=slice(max(0,yy.min()-10),min(dims[0],yy.max()+11)); sx=slice(max(0,xx.min()-10),min(dims[1],xx.max()+11))
            for j,r in enumerate((r0,r1)):
                ax[j].imshow(rgb_view(r[sy,sx])); crop=mask[sy,sx]; outline=ndi.binary_dilation(crop)&~crop
                ax[j].imshow(np.ma.masked_where(~outline,outline),cmap=ListedColormap(['#ff4d25']),interpolation='nearest'); ax[j].axis('off')
                ax[j].set_title(f"#{row['id']} | {b-w}–{b-1}" if j==0 else f"{b}–{b+w-1} | {row['pixels']} px",fontsize=9)
            series=med(ndvi[:,mask],axis=1); ax[2].scatter(t[season],series[season],s=7,color='#777777')
            for yr in range(yr0,yr1+1):
                ix=by_year[yr]
                if ix.any(): ax[2].scatter(np.datetime64(f'{yr}-07-15'),med(series[ix]),s=22,color='#2367a0')
            ax[2].axvline(np.datetime64(f'{b}-01-01'),color='#c45628',ls='--'); ax[2].set_ylim(-1,1); ax[2].set_ylabel('Region median NDVI'); ax[2].tick_params(axis='x',labelrotation=20)
        fig.suptitle('Highest-ranked rolling candidates | dashed line = selected boundary, not construction date')
        fig.savefig(out/'top_candidates.png',dpi=145); plt.close(fig)
    summary=dict(parameters={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},method='rolling temporal median, absolute thresholds, local and latest persistence',acquisitions=len(t),first=str(t[0]),last=str(t[-1]),shape=list(dims),crs=crs.to_string(),pixel_area_m2=dx*dy,seasonal_acquisitions={str(yr):int(ix.sum()) for yr,ix in by_year.items()},latest_confirmation_years=latest_yrs,windows=window_stats,quality_control={'ndvi':q1,'rgb':q2},eligible_pixels=int(ever_eligible.sum()),composite_pass_pixels=int(ever_raw.sum()),persistent_pass_pixels=int(ever_post.sum()),latest_confirmed_pixels=int(ever_confirm.sum()),candidate_regions=len(rows),candidate_pixels=int((labels>0).sum()),candidate_area_m2=float((labels>0).sum()*dx*dy),warning='Optical candidates only. Boundary year is not exact construction date. No SCL or SAR; thresholds heuristic.')
    summary['procedure']='rolling_temporal_median'
    summary['fusion_outputs']=export_info
    (out/'summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__': main()
