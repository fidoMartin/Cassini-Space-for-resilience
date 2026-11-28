#!/usr/bin/env python3
"""Synthetic regression tests, plus optional validation of real-run GIS products."""
from types import SimpleNamespace
from pathlib import Path
import argparse, csv, json
import numpy as np
import rasterio
from detector_methods import METHODS, parse, med


def synthetic(a):
    rng=np.random.default_rng(42)
    years=np.repeat(np.arange(2016,2027),6)
    t=np.array([np.datetime64(f'{y}-{m:02}-01') for y in range(2016,2027) for m in [5,6,7,8,9,9]])
    # Dates are distinct even for the two September frames.
    t[5::6]+=np.timedelta64(15,'D')
    h=w=32; spatial=rng.normal(0,.004,(h,w,4)); background=np.array([.68,.20,.24,.18])+spatial
    # One broad temporal mode, plus small random measurement noise.
    pattern=np.linspace(-1,1,w)[None,:,None]*np.array([.035,.025,.025,.025])
    cube=(background+np.sin(np.arange(len(t))[:,None,None,None]*.8)*pattern+rng.normal(0,.003,(len(t),h,w,4))).astype(np.float32)
    patch=(slice(10,18),slice(10,18)); cube[years>=2022,patch[0],patch[1]]+=np.array([-.42,.28,.28,.28])
    cube[years==2025,24:29,24:29]+=np.array([-.40,.25,.25,.25]) # temporary disturbance
    cube[:,0:3,0:3]=np.nan
    old=(years>=a.old[0])&(years<=a.old[1]); recent=(years>=a.recent[0])&(years<=a.recent[1]); valid=np.isfinite(cube).all(axis=-1)
    annual_years=np.arange(a.old[0],a.recent[1]+1); annual=np.stack([med(cube[years==y]) if (years==y).any() else np.full((h,w,4),np.nan) for y in annual_years])
    n0=med(cube[old,...,0]); n1=med(cube[recent,...,0]); r0=med(cube[old,...,1:]); r1=med(cube[recent,...,1:]); old_count=valid[old].sum(axis=0); new_count=valid[recent].sum(axis=0)
    return SimpleNamespace(t=t,years=years,old=old,recent=recent,annual_years=annual_years,annual=annual,ao=annual_years<=a.old[1],an=annual_years>=a.recent[0],ndvi=cube[...,0],rgb=cube[...,1:],n0=n0,n1=n1,r0=r0,r1=r1,eligible=(old_count>=a.min_obs)&(new_count>=a.min_obs),old_count=old_count,recent_count=new_count)


def test_synthetic():
    for name,method in METHODS.items():
        a=parse(name,['ndvi.nc','rgb.nc']); d=synthetic(a)
        score,eligible,raw,diag,info,year=method(d,a)
        assert np.isfinite(score[eligible]).all(),name
        assert (score[eligible]>=0).all(),name
        assert not eligible[1,1] and not raw[1,1],name
        assert raw[8:20,8:20].any(),f'{name}: failed permanent patch'
        assert not raw[24:29,24:29].any(),f'{name}: transient false positive'
        assert not raw[5:7,5:7].any(),f'{name}: unchanged false positive'
        if year is not None: assert year[13,13]>=2022,name
        print(name,'synthetic permanent / transient / unchanged / missing tests passed')


def test_outputs(root):
    ref=None
    for method in METHODS:
        out=root/method
        summary=json.loads((out/'summary.json').read_text())
        with rasterio.open(out/'detection_score.tif') as s,rasterio.open(out/'detection_mask.tif') as m,rasterio.open(out/'candidate_labels.tif') as l:
            score=s.read(1); mask=m.read(1); label=l.read(1)
            grid=(s.crs,s.transform,s.shape)
            assert grid==(m.crs,m.transform,m.shape)==(l.crs,l.transform,l.shape)
            if ref is None: ref=grid
            assert grid==ref
            assert s.dtypes[0]=='float32' and s.nodata==-9999 and m.dtypes[0]=='uint8' and m.nodata==255
            assert set(np.unique(mask))<={0,1,255}
            assert np.array_equal(mask==255,score==s.nodata) and np.array_equal(mask==255,label==-1)
            assert np.isfinite(score[mask!=255]).all() and (score[mask!=255]>=0).all()
            assert np.array_equal(mask==1,label>0)
        with (out/'candidates.csv').open() as f: rows=list(csv.DictReader(f))
        features=json.loads((out/'candidates.geojson').read_text())['features']
        assert len(rows)==len(features)==summary['candidate_regions']
        assert sum(int(r['pixels']) for r in rows)==int((mask==1).sum())==summary['candidate_pixels']
        assert np.isclose(sum(float(r['area_m2']) for r in rows),summary['candidate_area_m2'])
        for r in rows:
            assert int((label==int(r['id'])).sum())==int(r['pixels'])
        assert all((out/f).is_file() for f in ['overview.png','top_candidates.png','detection_maps.png','diagnostics.tif','rgb_composites.tif'])
        print(method,'GIS, NoData, candidate count/area and common grid checks passed')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--results',type=Path); a=p.parse_args(); test_synthetic()
    if a.results: test_outputs(a.results)
