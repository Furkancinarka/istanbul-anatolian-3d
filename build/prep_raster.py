"""Warp terrain and satellite data onto the local 1:1 metre grid."""
import sys,time,os,numpy as np,rasterio
from rasterio.warp import reproject,Resampling
from rasterio.transform import from_origin
from common import *
t0=time.time(); what=sys.argv[1]
if what=='dem':
    with rasterio.open(os.path.join(RAW,'dem','gedtm.tif')) as d:
        a=d.read(1).astype('f4')
        if d.nodata is not None: a[a==d.nodata]=np.nan
        s=d.scales[0]; a*=s if s!=1 else (0.1 if np.issubdtype(np.dtype(d.dtypes[0]),np.integer) else 1)
        a=np.nan_to_num(a,nan=0.)
        nx,ny=(X1-X0)//G+1,(Y1-Y0)//G+1       # node-centred grid, row 0 = north
        o=np.zeros((ny,nx),'f4')
        reproject(a,o,src_transform=d.transform,src_crs=d.crs,dst_transform=from_origin(X0-G/2,Y1+G/2,G,G),dst_crs=CRS,resampling=Resampling.cubic_spline,num_threads=4)
    np.save(os.path.join(WORK,'dem10.npy'),o); print('dem',o.shape,o.min(),o.max(),np.percentile(o,[1,50,99]))
else:
    # 10 m cell-centred grid
    w,h=(X1-X0)//10,(Y1-Y0)//10; tf=from_origin(X0,Y1,10,10)
    def warp(f):
        with rasterio.open(os.path.join(RAW,'s2',f)) as d:
            o=np.zeros((d.count,h,w),'f4'); src=d.read().astype('f4')
            reproject(src,o,src_transform=d.transform,src_crs=d.crs,dst_transform=tf,dst_crs=CRS,resampling=Resampling.cubic,num_threads=4,src_nodata=0,dst_nodata=0)
        return o
    b=what
    p,q=warp(f'PF_{b}.tif'),warp(f'QF_{b}.tif')
    vp,vq=(p.min(0)>0),(q.min(0)>0); ov=vp&vq
    print(b,'overlap',ov.mean(),'uncovered',(~(vp|vq)).mean())
    z=np.load(os.path.join(WORK,'dem10.npy')); z=(z[:-1,:-1]+z[1:,1:])/2; land=ov&(z>8); del z
    qs=np.linspace(0,100,65)                   # quantile match on land only: sea glare differs between orbits
    for c in range(len(p)):
        A,B=np.percentile(p[c][land],qs),np.percentile(q[c][land],qs); B=np.maximum.accumulate(B+np.arange(65)*1e-3)
        m=q[c]; hi=m>B[-1]; q[c]=np.where(vq,np.where(hi,m-B[-1]+A[-1],np.interp(m,B,A)),0); print('median',c,A[32],B[32])
    import cv2
    wgt=np.clip(cv2.distanceTransform(vp.astype('u1'),cv2.DIST_L2,5)/60,0,1); wgt[~vq]=1; wgt[~vp]=0
    o=p*wgt+q*(1-wgt)
    if b=='TCI': np.save(os.path.join(WORK,'rgb10.npy'),np.clip(o,0,255).astype('u1').transpose(1,2,0))
    else: np.save(os.path.join(WORK,b+'.npy'),np.clip(o[0],0,65535).astype('u2'))
print(what,round(time.time()-t0),'s')
