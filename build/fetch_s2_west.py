"""Same scenes as fetch_s2.py, read a little further west (28.90 E) for Fatih."""
import common; common.BBOX=(28.90,)+common.BBOX[1:]
import sys,os,rasterio,time
from rasterio.windows import from_bounds,Window
from rasterio.warp import transform_bounds
from common import *
import numpy as np
R='https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/35/T/PF/2026/7/S2A_35TPF_20260727_1_L2A/'; b=sys.argv[1]; f=os.path.join(RAW,'s2',f'PF_{b}.tif'); old=rasterio.open(f); O_=old.read(); x1=old.bounds.left
with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_MULTIRANGE='YES',GDAL_HTTP_MAX_RETRY='5'):
    with rasterio.open('/vsicurl/'+R+b+'.tif') as d:
        x0=transform_bounds(4326,d.crs,28.895,40.9,28.9,41.1)[0]; x0=x1-np.ceil((x1-x0)/10)*10; w=from_bounds(x0,old.bounds.bottom,x1,old.bounds.top,d.transform).round_offsets().round_lengths(); a=d.read(window=w); tf=d.window_transform(w)
assert a.shape[1]==O_.shape[1]; p=old.profile; old.close(); o=np.concatenate([a,O_],2); p=dict(driver='GTiff',count=o.shape[0],dtype=o.dtype,crs=p['crs'],width=o.shape[2],height=o.shape[1],transform=tf,compress='deflate')
with rasterio.open(f.replace('.tif','_w.tif'),'w',**p) as q:q.write(o)
print(b,a.shape,o.shape,'seam means',a[0][:,-20:].mean(),O_[0][:,:20].mean())
