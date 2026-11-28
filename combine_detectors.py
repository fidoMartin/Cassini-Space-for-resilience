#!/usr/bin/env python3
"""Fuse six detector outputs; no NetCDF required. See --help."""
import argparse, csv, json, warnings
from pathlib import Path
import numpy as np
import rasterio
from rasterio.features import shapes
from rasterio.warp import transform_geom
from scipy.ndimage import label, maximum_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METHODS = ('historical_median_mad', 'rolling_temporal_median', 'cusum',
           'spatial_edge_texture', 'neighbourhood_anomaly_density', 'pca_eof_residual')
STRUCTURE = np.array([[0,1,0],[1,1,1],[0,1,0]])


def read(path, grid=None):
    with rasterio.open(path) as src:
        key = (src.height, src.width, src.transform, src.crs)
        if grid is not None and key != grid:
            raise ValueError(f'Grid mismatch: {path}; align before fusion')
        a = src.read(1, masked=True).astype('float32').filled(np.nan)
        return a, key


def normalize(a, percentile):
    valid = np.isfinite(a)
    if np.any(a[valid] < 0):
        raise ValueError('Negative evidence encountered')
    scale = float(np.percentile(a[valid], percentile)) if valid.any() else 0.
    fallback = False
    if scale <= 0 and np.any(a[valid] > 0):
        scale = float(np.percentile(a[valid & (a > 0)], percentile))
        fallback = True
    out = np.full(a.shape, np.nan, dtype='float32')
    out[valid] = np.clip(a[valid]/scale, 0, 1) if scale > 0 else 0
    return out, scale, fallback


def fuse(masks, scores, min_valid, percentile):
    """Count votes, and average separately normalized continuous maps."""
    mask_valid = np.isfinite(masks)
    if np.any(~np.isin(masks[mask_valid], [0, 1])):
        raise ValueError('Expected binary masks (0/1 with 255 as NoData)')
    votes = np.sum(masks == 1, axis=0)
    n_mask = mask_valid.sum(axis=0)
    normalized, scales, fallback = zip(*(normalize(a, percentile) for a in scores))
    normalized = np.stack(normalized)
    n_score = np.isfinite(normalized).sum(axis=0)
    mean = np.divide(np.nansum(normalized, axis=0), n_score,
                     out=np.full(n_score.shape, np.nan, dtype='float32'), where=n_score>0)
    mean[n_score < min_valid] = np.nan
    fraction = np.divide(votes, n_mask, out=np.full(n_mask.shape, np.nan, dtype='float32'), where=n_mask>=min_valid)
    return votes, n_mask, fraction, mean, n_score, normalized, scales, fallback


def write(path, a, grid, dtype='float32', nodata=-9999, description=None):
    h,w,transform,crs = grid
    with rasterio.open(path, 'w', driver='GTiff', height=h, width=w, count=1,
                       dtype=dtype, crs=crs, transform=transform, nodata=nodata,
                       compress='deflate') as dst:
        dst.write(np.where(np.isfinite(a), a, nodata).astype(dtype), 1)
        if description: dst.set_band_description(1, description)


def components(raw, min_pixels):
    ids, _ = label(raw, structure=STRUCTURE)
    counts = np.bincount(ids.ravel())
    keep = counts >= min_pixels; keep[0] = False
    return label(keep[ids], structure=STRUCTURE)[0]


def export(out, score, eligible, raw, grid, min_pixels, votes, mean, title, background=None):
    out.mkdir(parents=True, exist_ok=True)
    ids = components(raw & eligible, min_pixels)
    binary = np.where(eligible, ids>0, 255).astype('uint8')
    write(out/'detection_score.tif', np.where(eligible, score, np.nan), grid, description=title)
    write(out/'detection_mask.tif', binary, grid, 'uint8', 255, '0=no, 1=yes, 255=NoData')
    write(out/'candidate_labels.tif', np.where(eligible, ids, -1), grid, 'int32', -1)
    _,_,transform,crs=grid
    area=abs(transform.a*transform.e-transform.b*transform.d)
    # area is m² only when projected in metres (validated in main).
    rows=[]; features=[]
    for geom, k in shapes(ids.astype('int32'), mask=ids>0, transform=transform, connectivity=4):
        k=int(k); hit=ids==k
        row=dict(id=k,pixels=int(hit.sum()),area_m2=float(hit.sum()*area),
                 mean_score=float(np.mean(score[hit])),mean_votes=float(np.mean(votes[hit])),
                 mean_continuous=float(np.nanmean(mean[hit])) if np.isfinite(mean[hit]).any() else None)
        rows.append(row)
        features.append(dict(type='Feature',geometry=transform_geom(crs,'EPSG:4326',geom),properties=row))
    with (out/'candidates.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['id','pixels','area_m2','mean_score','mean_votes','mean_continuous']);w.writeheader();w.writerows(rows)
    (out/'candidates.geojson').write_text(json.dumps(dict(type='FeatureCollection',features=features),allow_nan=False))
    fig,ax=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    im=ax[0].imshow(np.where(eligible,score,np.nan),vmin=0,vmax=1,cmap='magma');fig.colorbar(im,ax=ax[0],shrink=.8)
    ax[0].set_title(title)
    if background is not None:
        ax[1].imshow(background)
        ax[1].imshow(np.ma.masked_where(ids==0,ids>0),cmap=matplotlib.colors.ListedColormap(['red']),alpha=.6)
    else: ax[1].imshow(np.where(eligible,ids>0,np.nan),vmin=0,vmax=1,cmap='gray_r')
    ax[1].set_title(f'Final mask — {len(rows)} regions')
    for a in ax:a.set_axis_off()
    fig.savefig(out/'detection_maps.png',dpi=150);plt.close(fig)
    stats=dict(candidate_regions=len(rows),candidate_pixels=int((ids>0).sum()),candidate_area_m2=float((ids>0).sum()*area),eligible_pixels=int(eligible.sum()))
    (out/'summary.json').write_text(json.dumps(stats,indent=2))
    return ids>0,stats


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=Path('results'))
    p.add_argument('--out',type=Path,default=None)
    p.add_argument('--min-votes',type=int,default=3)
    p.add_argument('--mean-threshold',type=float,default=.60)
    p.add_argument('--percentile',type=float,default=99.)
    p.add_argument('--min-valid',type=int,default=6)
    p.add_argument('--min-pixels',type=int,default=4)
    p.add_argument('--edge-gate',action='store_true',help='Also export experimental edge-confirmed masks')
    p.add_argument('--edge-radius',type=int,default=1,help='Edge confirmation neighbourhood radius in pixels')
    p.add_argument('--allow-mixed-inputs',action='store_true',help='Allow summaries with different source basenames')
    a=p.parse_args()
    if not (1<=a.min_votes<=6 and 1<=a.min_valid<=6 and 0<a.mean_threshold<=1 and 0<a.percentile<=100 and a.min_pixels>=1 and a.edge_radius>=0):p.error('Invalid thresholds')
    out=a.out or a.results/'ensemble'; out.mkdir(parents=True,exist_ok=True)
    grid=None; masks=[];scores=[];provenance={}
    for method in METHODS:
        d=a.results/method
        m,grid=read(d/'detection_mask.tif',grid)
        s,_=read(d/'detection_score.tif',grid)
        m[m==255]=np.nan;s[s==-9999]=np.nan
        masks.append(m);scores.append(s)
        meta=d/'summary.json'
        if meta.exists():
            params=json.loads(meta.read_text()).get('parameters',{})
            provenance[method]={key:Path(params[key]).name for key in ('ndvi','rgb') if key in params}
        else:provenance[method]={}
    for key in ('ndvi','rgb'):
        names={v[key] for v in provenance.values() if key in v}
        if len(names)>1 and not a.allow_mixed_inputs:raise ValueError(f'Mixed {key} inputs: {names}. Rerun consistently or explicitly allow mixing.')
        if any(key not in v for v in provenance.values()):warnings.warn(f'Incomplete {key} provenance: verify source consistency manually')
    if grid[3] is None or not grid[3].is_projected or grid[3].linear_units.lower() not in ('metre','meter','metres','meters','m'):
        raise ValueError('Expected projected grid in metres for area calculations')
    masks=np.stack(masks);scores=np.stack(scores)
    votes,nm,fraction,mean,ns,norm,scales,fallback=fuse(masks,scores,a.min_valid,a.percentile)
    ev=nm>=a.min_valid; es=ns>=a.min_valid
    write(out/'vote_count.tif',np.where(nm>0,votes,np.nan),grid,'uint8',255)
    write(out/'valid_detector_count.tif',nm,grid,'uint8',255)
    write(out/'valid_score_count.tif',ns,grid,'uint8',255)
    write(out/'continuous_mean.tif',mean,grid)
    write(out/'vote_fraction.tif',fraction,grid)
    nd=out/'normalized_scores';nd.mkdir(exist_ok=True)
    for method,s in zip(METHODS,norm):write(nd/(method+'.tif'),s,grid)
    background=None
    rgb=a.results/'historical_median_mad'/'rgb_composites.tif'
    if rgb.exists():
        with rasterio.open(rgb) as ds:
            if (ds.height,ds.width,ds.transform,ds.crs)==grid and ds.count>=6:
                background=np.clip(ds.read([4,5,6],masked=True).filled(0).transpose(1,2,0),0,1)
    bv,bs=export(out/'binary_voting',fraction,ev,votes>=a.min_votes,grid,a.min_pixels,votes,mean,'Equal-weight vote fraction',background)
    cv,cs=export(out/'continuous_arithmetic',mean,es,mean>=a.mean_threshold,grid,a.min_pixels,votes,mean,'Mean normalized evidence',background)
    sweeps=[]; sd=out/'threshold_sweep';sd.mkdir(exist_ok=True)
    for k in range(1,7):
        ids=components(ev&(votes>=k),a.min_pixels); sweeps.append(dict(method='binary',threshold=k,pixels=int((ids>0).sum()),regions=int(ids.max())))
        write(sd/f'votes_ge_{k}.tif',np.where(ev,ids>0,255),grid,'uint8',255)
    for th in (.3,.4,.5,.6,.7,.8,.9):
        ids=components(es&(mean>=th),a.min_pixels);sweeps.append(dict(method='continuous',threshold=th,pixels=int((ids>0).sum()),regions=int(ids.max())))
        write(sd/f'mean_ge_{th:.1f}.tif',np.where(es,ids>0,255),grid,'uint8',255)
    with (out/'threshold_sweep.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(sweeps[0]));w.writeheader();w.writerows(sweeps)
    experiment={}
    if a.edge_gate:
        # Do not count missing centre pixels as confirmed or rejected by edge method.
        e=masks[METHODS.index('spatial_edge_texture')]
        known=np.isfinite(e); support=maximum_filter(e==1,size=2*a.edge_radius+1,mode='constant',cval=0)
        # Unknown neighbours can hide edge evidence: if no support and any unknown, mark unknown.
        unknown=maximum_filter(~known,size=2*a.edge_radius+1,mode='constant',cval=0)
        gate_valid=known & (support | ~unknown)
        for name,score,valid,raw in [('binary',fraction,ev,votes>=a.min_votes),('continuous',mean,es,mean>=a.mean_threshold)]:
            _,st=export(out/('edge_confirmed_'+name),score,valid&gate_valid,raw&support,grid,a.min_pixels,votes,mean,'Evidence with experimental edge gate',background)
            experiment[name]=st
        write(out/'edge_support.tif',np.where(gate_valid,support,255),grid,'uint8',255)
    fig,axs=plt.subplots(2,3,figsize=(14,9),layout='constrained')
    for ax,arr,title,cmap,vmax in zip(axs.flat,[np.where(ev,votes,np.nan),mean,np.where(ev,bv,np.nan),np.where(es,cv,np.nan),np.where(ev&es,bv.astype(int)+2*cv.astype(int),np.nan),nm],['Vote count','Mean normalized evidence',f'Votes ≥ {a.min_votes}',f'Mean ≥ {a.mean_threshold:g}','Agreement (1=vote, 2=mean, 3=both)','Valid detector count'],['viridis','magma','gray_r','gray_r','viridis','viridis'],[6,1,1,1,3,6]):
        im=ax.imshow(arr,vmin=0,vmax=vmax,cmap=cmap);ax.set_title(title);ax.set_axis_off();fig.colorbar(im,ax=ax,shrink=.65)
    fig.savefig(out/'overview.png',dpi=150);plt.close(fig)
    summary=dict(parameters={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},provenance=provenance,normalization={m:dict(scale=s,positive_only_fallback=f) for m,s,f in zip(METHODS,scales,fallback)},binary_voting=bs,continuous_arithmetic=cs,intersection_pixels=int((bv&cv).sum()),union_pixels=int((bv|cv).sum()),experimental_edge_confirmation=experiment,warning='Relative evidence, not probability or verified construction. Edge gate is not a vegetation classifier.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
