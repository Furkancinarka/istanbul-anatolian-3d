"""Align each panorama to the building outlines using the sky edge; then measure building heights from the aligned photo."""
import sys,time,pickle,numpy as np,cv2,shapely,numba as nb,pyarrow.parquet as pq
from common import *
NA=720                                            # azimuth bins (0.5 deg)
def sky_edge(im):
    """Elevation (deg) where the sky ends, per azimuth bin, and a confidence flag."""
    s=cv2.resize(im,(NA,360),interpolation=cv2.INTER_AREA)[:182]; f=s.astype('f4'); b,g,r=f[...,0],f[...,1],f[...,2]; lum=f.mean(2)
    gr=np.abs(cv2.Sobel(lum,cv2.CV_32F,0,1,ksize=3))/4+np.abs(cv2.Sobel(lum,cv2.CV_32F,1,0,ksize=3))/4
    top=np.median(lum[25:60]); blue=(b>r+14)&(b>g-3)&(lum>85); cloud=(np.abs(b-r)<34)&(b>=r-7)&(lum>max(118,min(top,225)*.72))
    m=((blue|cloud)&(gr<13)).astype('u1'); m[:20]=1; m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((5,3),'u1'))
    n,lab=cv2.connectedComponents(m,connectivity=4); k=lab==lab[5,NA//2]; bad=~k; bad=cv2.morphologyEx(bad.astype('u1'),cv2.MORPH_OPEN,np.ones((3,2),'u1'))>0; bad[-1]=True
    e=bad.argmax(0); return 90-(e+.5)*.5
@nb.njit(cache=True)
def cast(px,py,S,H,cam,NA):
    """Nearest wall per azimuth: distance and wall index; and the highest predicted sky line over all walls."""
    D=np.full(NA,1e9); I=np.full(NA,-1); E=np.zeros(NA)
    for k in range(len(S)):
        x0,y0,x1,y1=S[k,0]-px,S[k,1]-py,S[k,2]-px,S[k,3]-py
        if x0*(y1-y0)-y0*(x1-x0)<=0: pass
        a0=np.arctan2(x0,y0); a1=np.arctan2(x1,y1); d=a1-a0
        if d>np.pi: d-=2*np.pi
        if d<-np.pi: d+=2*np.pi
        if d<0: a0=a1; d=-d
        i0=int(np.ceil(a0/(2*np.pi)*NA-.5)); n=int(np.floor((a0+d)/(2*np.pi)*NA-.5))-i0
        ex,ey=x1-x0,y1-y0
        for q in range(n+1):
            i=(i0+q)%NA; th=(i+.5)/NA*2*np.pi; dx,dy=np.sin(th),np.cos(th); den=dx*ey-dy*ex
            if abs(den)<1e-9: continue
            t=(x0*ey-y0*ex)/den
            if t>.3:
                el=np.degrees(np.arctan2(H[k]-cam,t))
                if el>E[i]: E[i]=el
                if t<D[i]: D[i]=t; I[i]=k
    return D,I,E
@nb.njit(cache=True)
def fit(obs,px,py,S,H,cam,NA,R,step,A,ast):
    best=-9.; out=np.zeros(4); n=int(R/step); o=np.minimum(obs,62.); om=o-o.mean(); os_=np.sqrt((om*om).sum())+1e-6
    for iy in range(-n,n+1):
        for ix in range(-n,n+1):
            if ix*ix+iy*iy>n*n+1: continue
            D,I,E=cast(px+ix*step,py+iy*step,S,H,cam,NA)
            if D.min()<1.6: continue
            E=np.minimum(E,62.); em=E-E.mean(); es=np.sqrt((em*em).sum())+1e-6
            for a in range(-A,A+1,ast):
                s=0.
                for i in range(NA): s+=om[(i+a)%NA]*em[i]
                c=s/(os_*es)-.0016*((ix*step)**2+(iy*step)**2)-.00002*a*a
                if c>best:
                    best=c; out[0]=ix*step; out[1]=iy*step; out[2]=a; out[3]=c
    return out
G=None
def init():
    global G
    Z=np.load(os.path.join(WORK,'facade_plan.npz')); G=dict(Z=Z,**{k:Z[k] for k in('W','done','order','P','az','row')}); G['ids']=pq.read_table(os.path.join(RAW,'px','list.parquet'),columns=['id'])['id'].to_pylist()
    q=np.load(os.path.join(WORK,'segs.npz')); G['S'],G['SB'],G['SH'],G['cell']=q['S'],q['SB'],q['SH'],None
    k=(q['key']); G['key'],G['st']=k,q['st']
def segs(x,y,R=70):
    ks=[]; c=50
    for a in range(int((x-R-X0)//c),int((x+R-X0)//c)+1):
        for b in range(int((y-R-Y0)//c),int((y+R-Y0)//c)+1):
            k=a*10000+b; i=np.searchsorted(G['key'],k)
            if i<len(G['key']) and G['key'][i]==k: ks.append(np.arange(G['st'][i],G['st'][i+1]))
    return np.concatenate(ks) if ks else np.zeros(0,int)
def one(o):
    f=os.path.join(RAW,'px','sd',G['ids'][G['row'][o]]+'.jpg')
    if not os.path.exists(f): return None
    im=cv2.imread(f)
    if im is None or im.shape[1]<1500: return None
    e=sky_edge(im); az=G['az'][o]; e=np.roll(e,int(round((az-180)/360*NA)))      # bins now true azimuth
    x,y=G['P'][o]; k=segs(x,y)
    if len(k)<8: return None
    S,H=G['S'][k],G['SH'][k].astype('f8'); r=fit(e,x,y,S,H,2.4,NA,6.,1.5,30,2); r2=fit(np.roll(e,-int(r[2])),x+r[0],y+r[1],S,H,2.4,NA,1.,.5,2,1); dx,dy,a,c=r[0]+r2[0],r[1]+r2[1],r[2]+r2[2],r2[3]
    D,I,E=cast(x+dx,y+dy,S,H,2.4,NA); ob=np.roll(e,-int(a)); hs={}
    for i in range(NA):                                # wall height seen in each direction
        if I[i]>=0 and 4<D[i]<45 and 3<ob[i]<72 and E[i]<=np.degrees(np.arctan2(H[I[i]]-2.4,D[i]))+1.5: hs.setdefault(int(G['SB'][k[I[i]]]),[]).append(2.4+D[i]*np.tan(np.radians(ob[i])))
    return o,dx,dy,-a*360/NA,c,{b:(float(np.percentile(v,40)),len(v),float(np.percentile(v,75)-np.percentile(v,25))) for b,v in hs.items() if len(v)>=5}
if __name__=='__main__':
    from multiprocessing import Pool
    t0=time.time(); sp=os.path.join(WORK,'segs.npz')
    B=pickle.load(open(os.path.join(WORK,'buildings.pkl'),'rb')); 
    if not os.path.exists(sp):
        Z=np.load(os.path.join(WORK,'facade_plan.npz')); near=np.unique(shapely.STRtree(B['g']).query(shapely.points(Z['P'][Z['order'][:20000]]),predicate='dwithin',distance=75)[1]); S=[];SB=[]
        for i in near:
            for p in ([B['g'][i]] if B['g'][i].geom_type=='Polygon' else [q for q in getattr(B['g'][i],'geoms',[]) if q.geom_type=='Polygon']):
                r=np.asarray(p.simplify(.2).exterior.coords)[:,:2]
                S.append(np.hstack([r[:-1],r[1:]])); SB+= [i]*(len(r)-1)
        S=np.vstack(S); SB=np.array(SB); m=(S[:,:2]+S[:,2:])/2; key=((m[:,0]-X0)//50).astype(int)*10000+((m[:,1]-Y0)//50).astype(int); o=np.argsort(key,kind='stable'); u,st=np.unique(key[o],return_index=True); np.savez(sp,S=S[o],SB=SB[o],SH=B['h'][SB[o]],key=u,st=np.r_[st,len(o)]); print('segments',len(S),round(time.time()-t0),'s')
    init(); L=[o for o in G['order'][:20000] if os.path.exists(os.path.join(RAW,'px','sd',G['ids'][G['row'][o]]+'.jpg'))]
    if len(sys.argv)>1 and sys.argv[1].isdigit(): L=L[:int(sys.argv[1])]
    fp=os.path.join(WORK,'facade_fit.pkl'); R=pickle.load(open(fp,'rb')) if os.path.exists(fp) and '--all' not in sys.argv else []; have={r[0] for r in R}; L=[o for o in L if o not in have]; print('new photos',len(L),flush=True)
    with Pool(5,init) as p: R+=[r for r in p.imap_unordered(one,L,chunksize=8) if r]
    pickle.dump(R,open(os.path.join(WORK,'facade_fit.pkl'),'wb')); c=np.array([r[4] for r in R]); print('photos',len(R),'sky-line match pct',np.percentile(c,[10,25,50,75,90]).round(2),'shift m',np.median(np.hypot([r[1] for r in R],[r[2] for r in R])).round(1),'turn deg',np.percentile([r[3] for r in R],[10,50,90]).round(1),round(time.time()-t0),'s')
    H={}
    for r in R:
        if r[4]<.45: continue
        for b,(h,n,iq) in r[5].items():
            if iq<max(2,.18*h): H.setdefault(b,[]).append((h,n*r[4]))
    b=np.array(list(H)); h=np.array([sum(a*w for a,w in v)/sum(w for _,w in v) for v in H.values()]); tg=B['tag'][b]; z=np.load(os.path.join(WORK,'hcal.npz')); s=z['h'][b]
    tr_=B['h'][b][tg]; print('buildings measured',len(b),'checked against tagged',tg.sum(),'| photo height error m',np.abs(h[tg]-tr_).mean().round(2),'median',np.median(np.abs(h[tg]-tr_)).round(2),'bias',(h[tg]-tr_).mean().round(2),'| raw satellite',np.abs(s[tg]-tr_).mean().round(2))
