import rasterio,os,numpy as np
from rasterio.windows import from_bounds
from common import *
u='/vsicurl/https://s3.opengeohub.org/global/dtm/v1.2/gedtm_rf_m_30m_s_20060101_20151231_go_epsg.4326.3855_v1.2.tif'
with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_MULTIRANGE='YES'):
    with rasterio.open(u) as d:
        w=from_bounds(BBOX[0]-.05,BBOX[1]-.05,BBOX[2]+.05,BBOX[3]+.05,d.transform).round_offsets().round_lengths()
        a=d.read(1,window=w); p=d.profile; print(d.dtypes,d.scales,d.offsets,d.nodata,d.res)
        p.update(driver='GTiff',width=a.shape[1],height=a.shape[0],transform=d.window_transform(w),tiled=False,compress='deflate',BIGTIFF='NO')
        for k in ('blockxsize','blockysize'): p.pop(k,None)
        with rasterio.open(os.path.join(RAW,'dem','gedtm.tif'),'w',**p) as o: o.write(a,1)
        print(a.shape,np.nanmin(a),np.nanmax(a))
