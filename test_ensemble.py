import json, csv
from pathlib import Path
import numpy as np
import rasterio
from combine_detectors import normalize, fuse, components, METHODS

# Known votes, equal-weight means, missing values and scale invariance.
m=np.array([[[1,0,1,np.nan]],[[1,0,np.nan,np.nan]],[[0,0,0,1]]],dtype='float32')
s=np.array([[[2,0,2,np.nan]],[[10,0,np.nan,np.nan]],[[0,0,0,4]]],dtype='float32')
v,n,f,avg,ns,*_=fuse(m,s,2,100)
assert v.tolist()==[[2,0,1,1]] and n.tolist()==[[3,3,2,1]]
np.testing.assert_allclose(f,[[2/3,0,.5,np.nan]],equal_nan=True)
np.testing.assert_allclose(avg,[[2/3,0,.5,np.nan]],equal_nan=True)
s[1]*=17
np.testing.assert_allclose(fuse(m,s,2,100)[3],avg,equal_nan=True)
assert normalize(np.zeros((5,5)),99)[1]==0
x=np.zeros((100,100));x[0,0]=5
assert normalize(x,99)[2] and normalize(x,99)[0][0,0]==1
assert components(np.eye(3,dtype=bool),2).max()==0
print('PASS synthetic vote counts, missing data, scaling, sparse/all-zero score and spatial filtering')

root=Path('results/ensemble')
if root.exists():
    summary=json.loads((root/'summary.json').read_text())
    with rasterio.open(root/'vote_count.tif') as ds:
        grid=ds.shape,ds.crs,ds.transform; vote=ds.read(1)
    with rasterio.open(root/'continuous_mean.tif') as ds:mean=ds.read(1)
    masks=[]
    for method in METHODS:
        with rasterio.open(Path('results')/method/'detection_mask.tif') as ds:
            assert (ds.shape,ds.crs,ds.transform)==grid;masks.append(ds.read(1))
    np.testing.assert_array_equal(vote,np.sum(np.stack(masks)==1,axis=0))
    for name in ('binary_voting','continuous_arithmetic','edge_confirmed_binary','edge_confirmed_continuous'):
        d=root/name
        if not d.exists():continue
        with rasterio.open(d/'detection_mask.tif') as ds:
            assert (ds.shape,ds.crs,ds.transform)==grid and ds.nodata==255
            mask=ds.read(1);assert set(np.unique(mask))<={0,1,255}
        with rasterio.open(d/'detection_score.tif') as ds:
            assert (ds.shape,ds.crs,ds.transform)==grid and ds.nodata==-9999
            score=ds.read(1);assert np.array_equal(score==-9999,mask==255)
        with rasterio.open(d/'candidate_labels.tif') as ds: ids=ds.read(1)
        assert np.array_equal(ids>0,mask==1)
        with (d/'candidates.csv').open() as f: rows=list(csv.DictReader(f))
        assert len(rows)==len(json.loads((d/'candidates.geojson').read_text())['features'])
        assert sum(int(r['pixels']) for r in rows)==int((mask==1).sum())
        print('PASS real-data GIS consistency:',name)
