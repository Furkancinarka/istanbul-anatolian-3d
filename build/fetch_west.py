"""Fetch the strip west of the first download (28.90-28.95 E), so that the whole of Fatih is covered, and merge it in."""
import sys,os,time,shutil
from common import *
W=(28.90,40.955,28.95,41.085); what=sys.argv[1]; t=time.time()
if '/' in what and what[0] in 'bdtl':
    import pyarrow as pa,pyarrow.dataset as ds,pyarrow.fs as fs,pyarrow.compute as pc,pyarrow.parquet as pq
    th,ty=what.split('/'); d=ds.dataset(f'overturemaps-us-west-2/release/2026-12-16.0/theme={th}/type={ty}/',filesystem=fs.S3FileSystem(anonymous=True,region='us-west-2'),format='parquet')
    B=lambda k:pc.field('bbox',k); f=(B('xmin')<W[2])&(B('xmax')>W[0])&(B('ymin')<W[3])&(B('ymax')>W[1])
    if ty=='division_area': f=f&(pc.field('subtype')=='county')
    w=d.to_table(filter=f); p=os.path.join(RAW,'overture',ty+'.parquet'); old=p.replace('overture'+os.sep,'overture_first'+os.sep); os.makedirs(os.path.dirname(old),exist_ok=True)
    if not os.path.exists(old): shutil.copy2(p,old)
    a=pq.read_table(old); w=w.filter(pc.invert(pc.is_in(w['id'],value_set=a['id'].combine_chunks()))).select(a.column_names).cast(a.schema); pq.write_table(pa.concat_tables([a,w]),p); print(ty,'+',w.num_rows,round(w.nbytes/1e6,1),'MB in memory',round(time.time()-t),'s')
