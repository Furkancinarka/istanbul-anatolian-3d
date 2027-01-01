"""Shared settings. World frame: metres, local transverse Mercator centred on the area (k=1), so 1 unit = 1 m."""
import os, sys
S=os.environ['IST_WORK']            # temp folder holding raw/ and work/
RAW=os.path.join(S,'raw'); WORK=os.path.join(S,'work')
OUT=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'app','data')
BBOX=(28.95,40.77,29.97,41.25)      # lon/lat
CRS='+proj=tmerc +lat_0=41.0 +lon_0=29.4 +k=1 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs'
def tr(src=4326):
    from pyproj import Transformer
    return Transformer.from_crs(src,CRS,always_xy=True)
X0,Y0,X1,Y1=-42000,-26000,48000,28000   # local metres
T=2000                                    # tile size
NX,NY=(X1-X0)//T,(Y1-Y0)//T
G=10                                      # terrain grid step
