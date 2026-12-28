import sys,os,time
from common import *
import pyarrow.dataset as ds, pyarrow.fs as fs, pyarrow.compute as pc, pyarrow.parquet as pq
R='overturemaps-us-west-2/release/2026-12-16.0/'
th,ty=sys.argv[1].split('/')
s3=fs.S3FileSystem(anonymous=True,region='us-west-2')
d=ds.dataset(f'{R}theme={th}/type={ty}/',filesystem=s3,format='parquet')
B=lambda k:pc.field('bbox',k)
f=(B('xmin')<BBOX[2])&(B('xmax')>BBOX[0])&(B('ymin')<BBOX[3])&(B('ymax')>BBOX[1])
if ty=='division_area': f=f&(pc.field('subtype')=='county')
t=time.time(); tb=d.to_table(filter=f)
pq.write_table(tb,os.path.join(RAW,'overture',ty+'.parquet')); print(ty,tb.num_rows,round(time.time()-t),'s',flush=True)
