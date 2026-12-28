"""Stream the 3.5 GB footprint file in byte ranges, keep only features inside the area."""
import requests,re,sys,os,time
from multiprocessing import Pool
from common import *
U='https://huggingface.co/datasets/zhu-xlab/GBA.ODbLPolygon/resolve/main/europe/e025_n45_e030_n40.geojson'
import math
mx=lambda lon:lon*20037508.342789/180
my=lambda lat:math.log(math.tan(math.pi/4+math.radians(lat)/2))*6378137
X0,Y0,X1,Y1=mx(BBOX[0]),my(BBOX[1]),mx(BBOX[2]),my(BBOX[3])
num=re.compile(rb'"coordinates":\s*\[[\[\s]*(-?[\d.eE+]+),\s*(-?[\d.eE+]+)')
def job(a):
    i,s,e,total=a; pos=s; buf=b''; n=k=0; first=(i>0); tries=0
    out=open(os.path.join(RAW,'gba',f'part{i:02d}.jsonl'),'wb')
    def emit(l):
        nonlocal n,k
        n+=1; m=num.search(l)
        if m and X0<float(m[1])<X1 and Y0<float(m[2])<Y1: out.write(l.strip().rstrip(b',')+b'\n'); k+=1
    done=False
    while not done:
        try:
            r=requests.get(U,headers={'Range':f'bytes={pos}-{total-1}'},stream=True,timeout=40); r.raise_for_status()
            for c in r.iter_content(1<<20):
                base=pos-len(buf); buf+=c; pos+=len(c)
                L=buf.split(b'\n'); buf=L.pop()
                for l in L:
                    if first: first=False; base+=len(l)+1; continue
                    if base>e: done=True; break       # line starts past our range: next worker owns it
                    emit(l); base+=len(l)+1
                if done: break
            else:
                if buf: emit(buf)
                done=True
            r.close()
        except Exception as x:
            tries+=1
            if tries>8: raise
            time.sleep(2)
    out.close(); return n,k
if __name__=='__main__':
    h=requests.get(U,headers={'Range':'bytes=0-1'},timeout=40); T=int(h.headers['Content-Range'].split('/')[1]); N=10
    t=time.time(); st=[T*i//N for i in range(N+1)]
    with Pool(N) as p: r=p.map(job,[(i,st[i],st[i+1]-1,T) for i in range(N)])
    print('scanned',sum(a for a,_ in r),'kept',sum(b for _,b in r),round(time.time()-t),'s')
