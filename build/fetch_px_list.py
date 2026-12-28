"""Street photo metadata from Panoramax's weekly GeoParquet export (their recommended bulk route; the API must not be crawled)."""
import io,sys,time,requests,pyarrow as pa,pyarrow.parquet as pq,pyarrow.compute as pc
from common import *
U='https://api.panoramax.xyz/data/geoparquet/panoramax.parquet'
class Web(io.RawIOBase):
    def __init__(s): s.s=requests.Session(); s.s.headers['User-Agent']='istanbul-3d-builder/1.0'; r=s.s.get(U,headers={'Range':'bytes=0-3'},timeout=60); s.n=int(r.headers['Content-Range'].split('/')[1]); s.p=0; s.got=0
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.p
    def seek(s,o,w=0): s.p=o if w==0 else s.p+o if w==1 else s.n+o; return s.p
    def read(s,n=-1):
        n=s.n-s.p if n is None or n<0 else min(n,s.n-s.p)
        if n<=0: return b''
        for k in range(5):
            try: r=s.s.get(U,headers={'Range':f'bytes={s.p}-{s.p+n-1}'},timeout=120); r.raise_for_status(); break
            except Exception:
                if k==4: raise
                time.sleep(3*(k+1))
        s.p+=len(r.content); s.got+=len(r.content); return r.content
if __name__=='__main__':
    t0=time.time(); w=Web(); f=pq.ParquetFile(pa.PythonFile(w,mode='r'),pre_buffer=True); m=f.metadata
    print('export GB',round(w.n/1e9,2),'rows',m.num_rows,'groups',m.num_row_groups); print([c for c in f.schema_arrow.names]); names=[m.row_group(0).column(i).path_in_schema for i in range(m.num_columns)]
    bb=[(i,n) for i,n in enumerate(names) if 'bbox' in n]; print(bb)
    ix={n.split('.')[-1]:i for i,n in bb}; hit=[]
    for g in range(m.num_row_groups):
        r=m.row_group(g)
        try:
            a=r.column(ix['xmin']).statistics; b=r.column(ix['ymin']).statistics
            if a.max>=BBOX[0] and a.min<=BBOX[2] and b.max>=BBOX[1] and b.min<=BBOX[3]: hit.append(g)
        except Exception as e: hit.append(g)
    print('row groups touching the area',len(hit),'MB',round(sum(m.row_group(g).total_byte_size for g in hit)/1e6),'| read so far MB',round(w.got/1e6,1),round(time.time()-t0),'s')
    cols=['id','geometry','bbox','collection','datetime','license','quality:horizontal_accuracy','view:azimuth','pers:interior_orientation','assets','providers','instance','panoramax:horizontal_pixel_density']
    T_=[]
    for g in hit:
        a=f.read_row_group(g,columns=cols); b=a['bbox'].combine_chunks(); x,y=pc.struct_field(b,'xmin'),pc.struct_field(b,'ymin')
        k=pc.and_(pc.and_(pc.greater(x,BBOX[0]),pc.less(x,BBOX[2])),pc.and_(pc.greater(y,BBOX[1]),pc.less(y,BBOX[3]))); T_.append(a.filter(k)); print(g,T_[-1].num_rows,'MB read',round(w.got/1e6),flush=True)
    t=pa.concat_tables(T_); pq.write_table(t,os.path.join(RAW,'px','list.parquet')); print('photos in area',t.num_rows,round(time.time()-t0),'s')
