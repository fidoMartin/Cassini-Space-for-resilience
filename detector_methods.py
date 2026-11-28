"""Four optical change detectors; run individual entry points or run_all.sh."""
import argparse
import json
import csv
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from detector_common import (load, med, rms, fraction, write_tif, write_detection_maps,
    draw_top, rgb_view, plt, ListedColormap, from_origin, Transformer, shapes, transform_geom)

PROCEDURES = ('cusum', 'spatial_edge_texture', 'neighbourhood_anomaly_density', 'pca_eof_residual')


def parse(method, argv=None):
    p=argparse.ArgumentParser(description=f'{method}: persistent optical change screening')
    p.add_argument('ndvi', type=Path); p.add_argument('rgb', type=Path)
    p.add_argument('--out', type=Path, default=Path('results')/method)
    p.add_argument('--old', nargs=2, type=int, default=[2015,2020]); p.add_argument('--recent', nargs=2, type=int, default=[2024,2026])
    p.add_argument('--months', nargs=2, type=int, default=[5,9]); p.add_argument('--min-obs',type=int,default=8)
    p.add_argument('--min-year-obs',type=int,default=4); p.add_argument('--min-years',type=int,default=2); p.add_argument('--min-pixels',type=int,default=4)
    if method=='cusum':
        p.add_argument('--drift',type=float,default=.5); p.add_argument('--threshold',type=float,default=5.)
        p.add_argument('--ndvi-floor',type=float,default=.06); p.add_argument('--rgb-floor',type=float,default=.035)
        p.add_argument('--min-baseline-years',type=int,default=3)
        p.add_argument('--recent-z',type=float,default=1.)
    elif method=='spatial_edge_texture':
        p.add_argument('--sigma',type=float,default=.7); p.add_argument('--texture-size',type=int,default=5)
        p.add_argument('--edge-change',type=float,default=.015); p.add_argument('--texture-change',type=float,default=.02)
    elif method=='neighbourhood_anomaly_density':
        p.add_argument('--ndvi-loss',type=float,default=.10); p.add_argument('--rgb-change',type=float,default=.035)
        p.add_argument('--size',type=int,default=5); p.add_argument('--density',type=float,default=.24)
        p.add_argument('--min-coverage',type=float,default=.8)
    elif method=='pca_eof_residual':
        p.add_argument('--rank',type=int,default=5); p.add_argument('--ndvi-floor',type=float,default=.04)
        p.add_argument('--rgb-floor',type=float,default=.025); p.add_argument('--ndvi-z',type=float,default=2.5)
        p.add_argument('--rgb-z',type=float,default=2.5); p.add_argument('--ndvi-loss',type=float,default=.08)
        p.add_argument('--rgb-change',type=float,default=.025); p.add_argument('--persistence',type=float,default=.55)
        p.add_argument('--min-fit-fraction',type=float,default=.7)
    a=p.parse_args(argv)
    if not a.old[0]<=a.old[1]<a.recent[0]<=a.recent[1] or not 1<=a.months[0]<=a.months[1]<=12: p.error('Invalid periods/months')
    if not 1<=a.min_years<=a.recent[1]-a.recent[0]+1: p.error('Invalid min-years')
    for k,v in vars(a).items():
        if isinstance(v,(int,float)) and (not np.isfinite(v) or v<=0): p.error(f'{k} must be positive and finite')
        if k in ('density','min_coverage','persistence','min_fit_fraction') and v>1: p.error(f'{k} must be <=1')
        if k in ('size','texture_size') and (v<3 or v%2==0): p.error(f'{k} must be odd and >=3')
    return a


class Data:
    def __init__(self,a):
        t,x,y,crs,ar,q1=load(a.ndvi,['NDVI'],(-1,1)); ndvi=ar[0]
        t2,x2,y2,crs2,ar,q2=load(a.rgb,['B04','B03','B02'],(0,1))
        if not (np.array_equal(t,t2) and np.array_equal(x,x2) and np.array_equal(y,y2) and crs==crs2):
            raise ValueError('NDVI/RGB dates or grids differ')
        self.t,self.x,self.y,self.crs=t,x,y,crs; self.qc={'ndvi':q1,'rgb':q2}
        self.rgb=np.stack(ar,axis=-1); self.ndvi=ndvi; del ar
        self.valid=np.isfinite(ndvi)&np.isfinite(self.rgb).all(axis=-1)
        self.ndvi[~self.valid]=np.nan; self.rgb[~self.valid]=np.nan
        self.years=t.astype('datetime64[Y]').astype(int)+1970; months=t.astype('datetime64[M]').astype(int)%12+1
        self.season=(months>=a.months[0])&(months<=a.months[1]); self.old=self.season&(self.years>=a.old[0])&(self.years<=a.old[1]); self.recent=self.season&(self.years>=a.recent[0])&(self.years<=a.recent[1])
        if min(self.old.sum(),self.recent.sum())<a.min_obs: raise ValueError('Not enough seasonal samples')
        self.old_count=self.valid[self.old].sum(axis=0); self.recent_count=self.valid[self.recent].sum(axis=0)
        self.eligible=(self.old_count>=a.min_obs)&(self.recent_count>=a.min_obs)
        self.n0=med(ndvi[self.old]); self.n1=med(ndvi[self.recent]); self.r0=med(self.rgb[self.old]); self.r1=med(self.rgb[self.recent])
        self.annual_years=np.arange(a.old[0],a.recent[1]+1); annual=[]; counts=[]
        for yr in self.annual_years:
            ix=self.season&(self.years==yr); count=self.valid[ix].sum(axis=0); counts.append(count)
            if ix.any(): z=np.concatenate([med(ndvi[ix])[...,None],med(self.rgb[ix])],axis=-1)
            else: z=np.full((*self.n0.shape,4),np.nan,np.float32)
            z[count<a.min_year_obs]=np.nan; annual.append(z)
        self.annual=np.stack(annual); self.annual_counts=np.stack(counts)
        self.ao=(self.annual_years>=a.old[0])&(self.annual_years<=a.old[1]); self.an=(self.annual_years>=a.recent[0])&(self.annual_years<=a.recent[1])
        self.dx=float(x[1]-x[0]); self.dy=float(y[0]-y[1]); self.transform=from_origin(x[0]-self.dx/2,y[0]+self.dy/2,self.dx,self.dy)
        self.extent=[x[0]-self.dx/2,x[-1]+self.dx/2,y[-1]-self.dy/2,y[0]+self.dy/2]


def directional(delta, changes):
    norm=np.linalg.norm(delta,axis=-1,keepdims=True)
    unit=np.divide(delta,norm,out=np.zeros_like(delta),where=norm>0)
    return np.sum(changes*unit,axis=-1)/np.sqrt(delta.shape[-1])


def cusum(d,a):
    """One-sided vegetation and two-sided RGB Page CUSUM on annual medians."""
    historical=d.annual[d.ao]; center=med(historical); scale=np.maximum(1.4826*med(np.abs(historical-center)),[a.ndvi_floor]+[a.rgb_floor]*3)
    z=(d.annual-center)/scale; valid=np.isfinite(z).all(axis=-1)
    baseline_years=np.isfinite(historical).all(axis=-1).sum(axis=0)
    recent_valid=valid[d.an].sum(axis=0)
    eligible=d.eligible&(baseline_years>=a.min_baseline_years)&(recent_valid>=a.min_years)
    cn=np.zeros(d.n0.shape); cp=np.zeros((*d.n0.shape,3)); cm=cp.copy(); peak=cn.copy(); first=np.zeros(d.n0.shape,np.int32); peak_year=first.copy()
    # A missing annual composite breaks the run; never interpret missing as evidence.
    for i,yr in enumerate(d.annual_years):
        if yr<=a.old[1]: continue
        good=valid[i]; zz=np.nan_to_num(z[i],nan=0.)
        cn=np.where(good,np.maximum(0,cn-zz[...,0]-a.drift),0)
        cp=np.where(good[...,None],np.maximum(0,cp+zz[...,1:]-a.drift),0)
        cm=np.where(good[...,None],np.maximum(0,cm-zz[...,1:]-a.drift),0)
        joint=np.minimum(cn,np.maximum(cp,cm).max(axis=-1))/a.threshold
        better=joint>peak; peak_year[better]=yr; peak=np.maximum(peak,joint)
        first[(first==0)&(joint>=1)]=yr
    rz=z[d.an]; delta=med(rz[...,1:]); projection=directional(delta,rz[...,1:])
    # Use a common recent RGB direction and require both changes in a valid year.
    hits=(rz[...,0]<=-a.recent_z)&(projection>=a.recent_z)&valid[d.an]
    support=hits.sum(axis=0); pers=np.divide(support,recent_valid,out=np.zeros_like(peak),where=recent_valid>0)
    score=peak*pers; raw=eligible&(peak>=1)&(support>=a.min_years)
    return score,eligible,raw,{'Peak joint CUSUM / threshold':peak,'Recent supporting years':support,'Recent annual persistence':pers,'Baseline valid years':baseline_years,'Recent valid years':recent_valid,'Terminal vegetation CUSUM':cn,'Terminal RGB CUSUM':np.maximum(cp,cm).max(axis=-1),'First joint crossing year (0=none)':first,'Peak CUSUM year (0=none)':peak_year}, {'score_formula':'peak joint annual CUSUM / threshold * recent support fraction','change_year_definition':'first joint CUSUM threshold crossing, not construction date'}, first


def local_stats(rgb,a):
    """Gradient of smoothed luminance and local luminance standard deviation."""
    lum=np.mean(rgb,axis=-1); good=np.isfinite(lum); v=np.where(good,lum,0.)
    w=ndi.gaussian_filter(good.astype(np.float32),a.sigma,mode='reflect'); sm=ndi.gaussian_filter(v,a.sigma,mode='reflect')/np.maximum(w,1e-6)
    edge=np.hypot(ndi.sobel(sm,axis=0,mode='reflect')/8,ndi.sobel(sm,axis=1,mode='reflect')/8)
    # Sobel stencil must itself have full Gaussian support.
    edge[ndi.minimum_filter(w,size=3,mode='reflect')<.99]=np.nan
    cover=ndi.uniform_filter(good.astype(np.float32),size=a.texture_size,mode='reflect')
    mu=ndi.uniform_filter(v,size=a.texture_size,mode='reflect')/np.maximum(cover,1e-6)
    var=ndi.uniform_filter(v*v,size=a.texture_size,mode='reflect')/np.maximum(cover,1e-6)-mu*mu
    tex=np.sqrt(np.maximum(var,0)); tex[cover<.99]=np.nan
    return np.stack([edge,tex],axis=-1)


def edge_texture(d,a):
    features=np.stack([local_stats(v[...,1:],a) for v in d.annual]); old=features[d.ao]; new=features[d.an]
    base=med(old); latest=med(new); delta=latest-base; ratios=delta/np.array([a.edge_change,a.texture_change]); valid=np.isfinite(new)
    old_n=np.isfinite(old).sum(axis=0); recent_n=valid.sum(axis=0)
    ok=(old_n>=a.min_years)&(recent_n>=a.min_years)&np.isfinite(ratios)
    support=((new-base)>=np.array([a.edge_change,a.texture_change])).sum(axis=0)
    pers=np.divide(support,recent_n,out=np.zeros_like(ratios),where=recent_n>0)
    evidence=np.where(ok,np.maximum(ratios,0)*pers,0); score=evidence.max(axis=-1)
    eligible=d.eligible&ok.any(axis=-1); raw=eligible&np.any(ok&(ratios>=1)&(support>=a.min_years),axis=-1)
    return score,eligible,raw,{'Historical edge':base[...,0],'Recent edge':latest[...,0],'Edge increase':delta[...,0],'Historical texture':base[...,1],'Recent texture':latest[...,1],'Texture increase':delta[...,1],'Edge supporting years':support[...,0],'Texture supporting years':support[...,1],'Edge evidence':evidence[...,0],'Texture evidence':evidence[...,1]}, {'score_formula':'max of positive edge/texture changes divided by thresholds, times corresponding recent annual persistence','texture_definition':'local luminance standard deviation; not a building classifier'}, None


def neighbourhood(d,a):
    loss=d.n0-d.n1; delta=d.r1-d.r0; color=rms(delta)
    yr=d.annual[d.an]; valid=np.isfinite(yr).all(axis=-1); proj=directional(delta,yr[...,1:]-d.r0)
    hits=(d.n0-yr[...,0]>=a.ndvi_loss)&(proj>=a.rgb_change)&valid
    support=hits.sum(axis=0); n=valid.sum(axis=0)
    eligible=d.eligible&(n>=a.min_years)
    ratio=np.maximum(0,np.minimum(loss/a.ndvi_loss,color/a.rgb_change))
    persistence=np.divide(support,n,out=np.zeros_like(ratio),where=n>0)
    seeds=eligible&(ratio>=1)&(support>=a.min_years)
    # Soft evidence uses recent annual support; clipped per pixel to avoid one extreme outlier dominating.
    soft=np.where(eligible,np.clip(ratio,0,1)*persistence,0)
    def filt(v): return ndi.uniform_filter(v.astype(np.float32),size=a.size,mode='constant',cval=0)
    # Coverage denominator accounts for raster boundaries, not fictitious outside pixels.
    area=filt(np.ones_like(ratio)); coverage=filt(eligible)/np.maximum(area,1e-6); denom=filt(eligible)
    density=np.divide(filt(seeds),denom,out=np.zeros_like(ratio),where=denom>0)
    soft_density=np.divide(filt(soft),denom,out=np.zeros_like(ratio),where=denom>0)
    ok=eligible&(coverage>=a.min_coverage); raw=ok&(density>=a.density)
    return soft_density/a.density,ok,raw,{'NDVI loss':loss,'RGB RMS change':color,'Annual supporting years':support,'Seed persistence':persistence,'Binary anomaly seeds':seeds,'Local valid coverage':coverage,'Hard anomaly density':density,'Soft anomaly density':soft_density}, {'score_formula':'neighbourhood mean of clipped joint absolute evidence times annual support fraction / density threshold','area_warning':'Flags neighbourhood centres, including unchanged pixels surrounded by changes; not building footprint'},None


def pca_eof(d,a):
    """Historical-only multichannel EOF, missing-aware projection, residual shift."""
    # Work on historical and recent seasonal samples, shape (time, pixel*channel).
    ix=d.old|d.recent; times=d.t[ix]; yy=d.years[ix]; is_old=d.old[ix]; is_new=d.recent[ix]
    z=np.concatenate([d.ndvi[ix,...,None],d.rgb[ix]],axis=-1).reshape(ix.sum(),-1)
    hist=z[is_old]; good_pixel=(d.old_count>=max(a.min_obs,int(np.ceil(a.min_fit_fraction*is_old.sum()))))
    fit=np.repeat(good_pixel.ravel(),4)
    if not fit.any(): raise ValueError('No pixels meet EOF fit coverage')
    center=med(hist[:,fit]); scale=np.maximum(1.4826*med(np.abs(hist[:,fit]-center)),np.tile([a.ndvi_floor]+[a.rgb_floor]*3,good_pixel.sum())).astype(np.float32)
    # Historical median imputation, then exact centering for SVD of imputed data.
    A=np.nan_to_num((hist[:,fit]-center)/scale,nan=0.).astype(np.float32)
    mean=A.mean(axis=0); A-=mean
    eig,U=np.linalg.eigh(A@A.T); order=np.argsort(eig)[::-1]; eig=np.maximum(eig[order],0); U=U[:,order]
    k=min(a.rank,int((eig>max(float(eig[0])*1e-7,1e-8)).sum()))
    if k<1: raise ValueError('Historical EOF matrix has no nonzero modes')
    modes=(U[:,:k].T@A)/np.sqrt(eig[:k,None]); del A,hist
    res=np.full(z.shape,np.nan,np.float32); coeff=[]
    # Solve low-dimensional least squares on valid coordinates only. No imputed recent measurements.
    for i,row in enumerate(z):
        v=(row[fit]-center)/scale-mean; valid=np.isfinite(v)
        if valid.sum()<k: coeff.append([None]*k); continue
        B=modes[:,valid]; gram=B@B.T
        if np.linalg.matrix_rank(gram)<k: coeff.append([None]*k); continue
        c=np.linalg.solve(gram,B@v[valid]); r=(v-c@modes)*scale
        res[i,fit]=r; coeff.append(c.tolist())
    res=res.reshape(len(z),*d.n0.shape,4); del z
    ro=res[is_old]; rn=res[is_new]; r0=med(ro); r1=med(rn)
    rs=np.maximum(1.4826*med(np.abs(ro-r0)),[a.ndvi_floor]+[a.rgb_floor]*3)
    delta=r1-r0; loss=-delta[...,0]; color=rms(delta[...,1:]); zn=loss/rs[...,0]; zr=rms(delta[...,1:]/rs[...,1:])
    valid=np.isfinite(rn).all(axis=-1); oldvalid=np.isfinite(ro).all(axis=-1)
    proj=directional(delta[...,1:],rn[...,1:]-r0[...,1:]); hits=(r0[...,0]-rn[...,0]>=a.ndvi_loss)&(proj>=a.rgb_change)&valid
    pers=fraction(hits,valid); support=np.zeros(d.n0.shape,np.int16)
    for yr in np.unique(yy[is_new]):
        sel=yy[is_new]==yr; support+=(valid[sel].sum(axis=0)>=a.min_year_obs)&(fraction(hits[sel],valid[sel])>=a.persistence)
    enough_years=sum((valid[yy[is_new]==yr].sum(axis=0)>=a.min_year_obs).astype(np.int16) for yr in np.unique(yy[is_new]))
    eligible=d.eligible&good_pixel&(oldvalid.sum(axis=0)>=a.min_obs)&(valid.sum(axis=0)>=a.min_obs)&(enough_years>=a.min_years)
    ratio=np.maximum(0,np.minimum.reduce([loss/a.ndvi_loss,color/a.rgb_change,zn/a.ndvi_z,zr/a.rgb_z])); score=ratio*pers
    raw=eligible&(ratio>=1)&(pers>=a.persistence)&(support>=a.min_years)
    info={'score_formula':'minimum of four threshold-normalised residual shift measures times recent persistence','eof_rank_used':k,'explained_variance_fraction':(eig[:k]/eig.sum()).tolist(),'fit_pixels':int(good_pixel.sum()),'historical_observations':int(is_old.sum()),'projection':'historical-only imputation and centering; least squares on valid coordinates, per frame','eof_coefficients':{'dates':[str(t) for t in times],'coefficients':coeff}}
    return score,eligible,raw,{'Historical NDVI residual median':r0[...,0],'Recent NDVI residual median':r1[...,0],'NDVI residual loss':loss,'RGB residual RMS change':color,'NDVI residual robust z':zn,'RGB residual robust z':zr,'Recent residual persistence':pers,'Recent supporting years':support,'EOF fitting pixel':good_pixel},info,None

METHODS=dict(zip(PROCEDURES,[cusum,edge_texture,neighbourhood,pca_eof]))


def export(method,d,a,result):
    score,eligible,raw,diag,info,change_year=result
    score=np.asarray(score); eligible=np.asarray(eligible,bool); raw=np.asarray(raw,bool)
    if not np.isfinite(score[eligible]).all() or np.any(raw&~eligible): raise ValueError('Invalid eligible score or detection')
    lab,n=ndi.label(raw); counts=np.bincount(lab.ravel()); keep=np.flatnonzero(counts>=a.min_pixels); keep=keep[keep!=0]
    boxes=ndi.find_objects(lab); rank=[]
    for k in keep:
        sl=boxes[k-1]; rank.append((int(k),float(med(score[sl][lab[sl]==k])),int(counts[k])))
    rank.sort(key=lambda item:(-item[1],-item[2],item[0])); remap=np.zeros(n+1,np.int32)
    for i,(k,_,_) in enumerate(rank,1): remap[k]=i
    labels=remap[lab]; out=a.out; out.mkdir(parents=True,exist_ok=True)
    to_ll=Transformer.from_crs(d.crs,4326,always_xy=True); rows=[]
    fields=['id','pixels','area_m2','longitude','latitude','ndvi_old','ndvi_recent','ndvi_loss','rgb_change','rank_score','max_score']
    if change_year is not None: fields+=['change_year']
    for i,(k,s,npx) in enumerate(rank,1):
        sl=boxes[k-1]; m=lab[sl]==k; y,x=np.where(m); lon,lat=to_ll.transform(float(d.x[x+sl[1].start].mean()),float(d.y[y+sl[0].start].mean()))
        row=dict(id=i,pixels=npx,area_m2=npx*d.dx*d.dy,longitude=lon,latitude=lat,ndvi_old=float(med(d.n0[sl][m])),ndvi_recent=float(med(d.n1[sl][m])),ndvi_loss=float(med((d.n0[sl]-d.n1[sl])[m])),rgb_change=float(med(rms(d.r1[sl]-d.r0[sl])[m])),rank_score=s,max_score=float(score[sl][m].max()))
        if change_year is not None:
            yr=change_year[sl][m]; vals,ct=np.unique(yr[yr>0],return_counts=True); row['change_year']=int(vals[ct.argmax()]) if len(vals) else None
        rows.append(row)
    with (out/'candidates.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    features=[dict(type='Feature',geometry=transform_geom(d.crs.to_wkt(),'EPSG:4326',geom),properties=rows[int(k)-1]) for geom,k in shapes(labels,mask=labels>0,transform=d.transform,connectivity=4)]
    (out/'candidates.geojson').write_text(json.dumps(dict(type='FeatureCollection',features=features),indent=2,allow_nan=False))
    export_info=write_detection_maps(out,score,eligible,labels,d.transform,d.crs,d.extent)
    export_info['score_formula']=info['score_formula']
    write_tif(out/'candidate_labels.tif',np.where(eligible,labels,-1),d.transform,d.crs,['Candidate ID (0=background; -1=no data)'],True)
    write_tif(out/'rgb_composites.tif',np.concatenate([d.r0,d.r1],axis=-1).transpose(2,0,1),d.transform,d.crs,['Old red','Old green','Old blue','Recent red','Recent green','Recent blue'])
    diag={**diag,'Historical valid observations':d.old_count,'Recent valid observations':d.recent_count,'Eligible':eligible,'Pre spatial filter detection':raw}
    write_tif(out/'diagnostics.tif',np.stack([np.where(eligible,v,np.nan) for v in diag.values()]),d.transform,d.crs,list(diag))
    if change_year is not None: write_tif(out/'change_year.tif',np.where(eligible,np.where(labels>0,change_year,0),-1),d.transform,d.crs,['First CUSUM crossing (0=not detected; -1=no data)'],True)
    fig,axes=plt.subplots(2,4,figsize=(15,8),layout='constrained'); ax=axes.ravel()
    def show(i,v,title,cmap=None,vmin=None,vmax=None):
        im=ax[i].imshow(v,extent=d.extent,cmap=cmap,vmin=vmin,vmax=vmax,interpolation='nearest'); ax[i].set_title(title,fontsize=10); ax[i].set_xticks([]); ax[i].set_yticks([])
        if cmap: fig.colorbar(im,ax=ax[i],shrink=.75)
    show(0,rgb_view(d.r0),'Historical RGB median'); show(1,rgb_view(d.r1),'Recent RGB median'); show(2,rgb_view(d.r1),'Recent RGB + candidate contours')
    if labels.any():
        outline=ndi.binary_dilation(labels>0,iterations=1)&~(labels>0)
        ax[2].imshow(np.ma.masked_where(~outline,outline),extent=d.extent,cmap=ListedColormap(['#ff4d25']),interpolation='nearest')
    good=score[eligible]; show(3,np.where(eligible,score,np.nan),'Continuous evidence','magma',0,max(1,float(np.percentile(good,99))) if good.size else 1)
    preferred={'cusum':['Peak joint CUSUM / threshold','Recent supporting years','First joint crossing year (0=none)','Terminal vegetation CUSUM'], 'spatial_edge_texture':['Historical edge','Edge increase','Texture increase','Texture supporting years'], 'neighbourhood_anomaly_density':['NDVI loss','Binary anomaly seeds','Hard anomaly density','Soft anomaly density'], 'pca_eof_residual':['NDVI residual loss','RGB residual RMS change','NDVI residual robust z','Recent residual persistence']}[method]
    for i,key in enumerate(preferred,4): show(i,np.where(eligible,diag[key],np.nan),key,'viridis')
    fig.suptitle(method.replace('_',' ').title()+' — candidate surface changes, not verified buildings'); fig.savefig(out/'overview.png',dpi=145); plt.close(fig)
    (out/'top_candidates.png').unlink(missing_ok=True)
    if rows: draw_top(out,rows,labels,d.r0,d.r1,d.ndvi,d.t,d.old,d.recent,d.season)
    else:
        fig,ax=plt.subplots(figsize=(8,2)); ax.text(.5,.5,'No candidate regions passed the configured filters.',ha='center',va='center'); ax.axis('off'); fig.savefig(out/'top_candidates.png',dpi=145); plt.close(fig)
    if 'eof_coefficients' in info:
        coeff=info.pop('eof_coefficients'); (out/'eof_coefficients.json').write_text(json.dumps(coeff,indent=2,allow_nan=False))
        fig,ax=plt.subplots(figsize=(9,4),layout='constrained'); v=np.array(info['explained_variance_fraction']); ax.bar(np.arange(1,len(v)+1),100*v); ax.set(xlabel='EOF mode',ylabel='Explained historical variance (%)',title='Historical EOF eigenvalue spectrum (retained modes)'); fig.savefig(out/'eof_variance.png',dpi=145); plt.close(fig)
    summary=dict(procedure=method,parameters={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},acquisitions=len(d.t),first=str(d.t[0]),last=str(d.t[-1]),shape=[len(d.y),len(d.x)],crs=d.crs.to_string(),pixel_area_m2=d.dx*d.dy,historical_count=int(d.old.sum()),recent_count=int(d.recent.sum()),quality_control=d.qc,eligible_pixels=int(eligible.sum()),pre_spatial_filter_pixels=int(raw.sum()),candidate_regions=len(rows),candidate_pixels=int((labels>0).sum()),candidate_area_m2=float((labels>0).sum()*d.dx*d.dy),fusion_outputs=export_info,method_details=info,warning='Heuristic optical change candidates, not validated buildings. SCL absent in supplied data. Scores are not probabilities.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)); print(method,':',len(rows),'regions;',summary['candidate_pixels'],'pixels;',summary['eligible_pixels'],'eligible',flush=True)
    return summary


def main(method,argv=None):
    a=parse(method,argv); print(f'Loading data for {method}',flush=True); d=Data(a)
    print(f'{d.old.sum()} historical and {d.recent.sum()} recent acquisitions; {d.n0.shape} grid',flush=True)
    return export(method,d,a,METHODS[method](d,a))

if __name__=='__main__':
    import sys
    if len(sys.argv)<2 or sys.argv[1] not in METHODS: raise SystemExit('Usage: detector_methods.py '+ '|'.join(PROCEDURES)+' NDVI RGB [options]')
    main(sys.argv[1],sys.argv[2:])
