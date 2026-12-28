"""Read only the Istanbul window of cloud-free Sentinel-2 scenes from 27 July 2026."""
import rasterio,os,sys,time
from rasterio.windows import from_bounds,Window
from rasterio.warp import transform_bounds
from common import *
R='https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/35/T/'
SC={'PF':R+'PF/2026/7/S2A_35TPF_20260727_1_L2A/','QF':R+'QF/2026/7/S2B_35TQF_20260727_0_L2A/','PFb':R+'PF/2026/7/S2B_35TPF_20260727_0_L2A/'}
sc,b=sys.argv[1].split('/')
t=time.time()
with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_MULTIRANGE='YES',GDAL_NUM_THREADS='4',GDAL_HTTP_MAX_RETRY='5'):
    with rasterio.open('/vsicurl/'+SC[sc]+b+'.tif') as d:
        w=from_bounds(*transform_bounds(4326,d.crs,*BBOX,densify_pts=50),d.transform).round_offsets().round_lengths().intersection(Window(0,0,d.width,d.height))
        a=d.read(window=w)
        p=dict(driver='GTiff',count=a.shape[0],dtype=a.dtype,crs=d.crs,width=a.shape[2],height=a.shape[1],transform=d.window_transform(w),compress='deflate')
        with rasterio.open(os.path.join(RAW,'s2',f'{sc}_{b}.tif'),'w',**p) as o:o.write(a)
        print(sc,b,a.shape,a.mean(),round((a[0]==0).mean(),3),round(time.time()-t),'s')
