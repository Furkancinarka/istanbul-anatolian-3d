"""Cut real facades out of the aligned panoramas (one crop per wall) and choose a library of clean ones for buildings nobody photographed."""
import sys,time,pickle,collections,numpy as np,cv2,pyarrow.parquet as pq
from common import *
PPM=16; GF=3.4                                    # crop resolution; ground floor height left out of library facades
cv2.setNumThreads(1); G=None
def init():
    global G
    import tile as K; K.init(); Z=np.load(os.path.join(WORK,'facade_plan.npz')); B=pickle.load(open(os.path.join(WORK,'buildings.pkl'),'rb')); F=pickle.load(open(os.path.join(WORK,'facade_fit.pkl'),'rb'))
    G=dict(zat=K.zat,W=Z['W'],done=Z['done'],P=Z['P'],az=Z['az'],row=Z['row'],F={r[0]:r for r in F},ids=pq.read_table(os.path.join(RAW,'px','list.parquet'),columns=['id'])['id'].to_pylist(),h=np.load(os.path.join(WORK,'photo_h.npz')),bh=B['h']); G['zt']=dict(zip(G['h']['b'].tolist(),G['h']['zt'].tolist())); G['by']=collections.defaultdict(list)
    for j,o in enumerate(G['done']):
        if o in G['F']: G['by'][o].append(j)
def level(l):
    """How level the horizontal edges of a rectified facade are: 0 poor .. 1 perfect."""
    gx=cv2.Sobel(l,cv2.CV_32F,1,0,ksize=3); gy=cv2.Sobel(l,cv2.CV_32F,0,1,ksize=3); a=np.abs(gy); m=(a>14)&(np.abs(gx)<.6*a); return float(a[m&(np.abs(gx)<.07*a)].sum()/(a[m].sum()+1e-3)) if m.sum()>40 else 0.
def rhythm(l,ppm):
    """Floor-to-floor height (m) and how regular it is, from the repeating pattern of rows."""
    p=np.abs(cv2.Sobel(cv2.GaussianBlur(l,(0,0),1),cv2.CV_32F,0,1,ksize=3)).mean(1); p=p-cv2.GaussianBlur(p[:,None],(0,0),ppm*2)[:,0]; best=(0.,0.)
    for k in range(int(2.55*ppm),int(3.7*ppm)+1):
        if k*2>len(p): break
        a,b=p[:-k],p[k:]; c=float((a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum()+1e-6))
        if c>best[1]: best=(k/ppm,c)
    return best
def grid(w,p,a,zb,zt,zc,nx,ny,W_,H_):
    A,Q=w[:2],w[2:4]; u=(np.arange(nx)+.5)/nx; z=zt-(np.arange(ny)+.5)/ny*(zt-zb)-zc-2.4; X=A[0]+(Q[0]-A[0])*u-p[0]; Y=A[1]+(Q[1]-A[1])*u-p[1]; rr=np.hypot(X,Y); hd=np.degrees(np.arctan2(X,Y))-a
    return np.tile(((hd/360+.5)%1*W_).astype('f4'),(ny,1)),((.5-np.degrees(np.arctan2(z[:,None],rr[None]))/180)*H_).astype('f4')
def one(o):
    r=G['F'][o]
    if r[4]<.55: return []
    im=cv2.imread(os.path.join(RAW,'px','sd',G['ids'][G['row'][o]]+'.jpg'))
    if im is None: return []
    H_,W_=im.shape[:2]; p=G['P'][o]+[r[1],r[2]]; a=G['az'][o]+r[3]; zc=float(G['zat'](*p)); ref=im[int(H_*.2):int(H_*.56)]; g=np.clip(118/max(30,np.percentile(ref.mean(2),55)),.72,1.6); im2=np.hstack([im,im[:,:64]]); out=[]; gry=cv2.cvtColor(im2,cv2.COLOR_BGR2GRAY).astype('f4'); T=[]
    for j in G['by'][o]:                          # fine heading correction: the true heading makes floors and window sills level
        w=G['W'][j]; b=int(w[4]); L=np.hypot(*(w[2:4]-w[:2])); d=np.hypot(*(p-(w[:2]+w[2:4])/2))
        if b in G['zt'] and d>3:
            zb=float(G['zat'](*w[:2]))+2.5; zt=G['zt'][b]
            if zt-zb>4: T.append((L*min(zt-zb,20)/d,w,zb,zt))
    T=sorted(T,key=lambda q:-q[0])[:3]
    if T:
        of=np.arange(-9,9.1,1.); sc=[sum(k*level(cv2.remap(gry,*grid(w,p,a+q,zb,zt,zc,110,110,W_,H_),cv2.INTER_LINEAR)) for k,w,zb,zt in T)/sum(t[0] for t in T)-.0012*q*q for q in of]
        a+=of[int(np.argmax(sc))]
    for j in G['by'][o]:
        w=G['W'][j]; b=int(w[4]); A,Q=w[:2],w[2:4]; L=np.hypot(*(Q-A)); n=np.array([Q[1]-A[1],A[0]-Q[0]])/L; v=p-(A+Q)/2; pd=float(v@n)
        if pd<2.6 or b not in G['zt']: continue
        zb=float(min(G['zat'](*A),G['zat'](*Q)))-.15; zt=G['zt'][b]; h=zt-zb
        if h<3 or h>110: continue
        ppm=min(PPM,640/L,900/h,2.2*326/max(np.hypot(*v),4)); nx,ny=max(16,int(L*ppm)),max(24,int(h*ppm)); mx,my=grid(w,p,a,zb,zt,zc,nx,ny,W_,H_)
        c=cv2.remap(im2,mx,my,cv2.INTER_AREA if ppm<8 else cv2.INTER_LINEAR); f=c.astype('f4'); bl,gn,rd=f[...,0],f[...,1],f[...,2]; lum=f.mean(2); low=my>H_*.632     # camera mast / logo area
        gx=np.abs(cv2.Sobel(lum,cv2.CV_32F,1,0))+np.abs(cv2.Sobel(lum,cv2.CV_32F,0,1)); flat=cv2.blur(gx,(7,7))<26
        sky=flat&(((bl>rd+18)&(lum>105))|((lum>168)&(bl>=rd-4)&(np.abs(bl-rd)<30))); m=np.zeros_like(sky); k=cv2.connectedComponents(sky.astype('u1'),connectivity=4)[1]; t_=np.unique(np.r_[k[0],k[1]]); m=np.isin(k,t_[t_>0])&sky; mf=float(m.mean()); m=cv2.dilate(m.astype('u1'),np.ones((max(3,int(ppm*.55)|1),)*2,'u1'))>0
        grn=(gn>rd*1.06)&(gn>bl*1.10)&(gn>28); sf,gf=mf,float(grn[~m].mean()) if (~m).any() else 1.
        lv=level(lum[:max(8,int(ny*(1-min(.5,2.5/h))))])
        if sf>.15 or gf>.30 or (lv<.34 and h>7): continue
        pr,ac=rhythm(lum[:max(8,int(ny*(1-min(.5,3./h))))],ppm)
        body=~m&~grn&(np.arange(ny)[:,None]<ny*(1-min(.5,2.2/h)))
        if body.sum()<60: continue
        md=np.median(f[body],0); hi=np.median(f[body&(lum>=np.median(lum[body]))],0); f=np.where((m|low)[...,None],hi,f)*g; mean=np.clip(hi*g,0,255)[::-1]
        inc=pd/np.hypot(*v); sh=float(cv2.Laplacian(lum[:int(ny*.8)],cv2.CV_32F).var()) if ny>20 else 0
        out.append((j,b,L,h,zb,zt,sf,gf,inc,pd,ppm,sh,mean.round().astype(int).tolist(),lv,pr,ac,cv2.imencode('.jpg',np.clip(f,0,255).astype('u1'),[cv2.IMWRITE_JPEG_QUALITY,92])[1].tobytes()))
    return out
if __name__=='__main__':
    from multiprocessing import Pool
    t0=time.time(); F=pickle.load(open(os.path.join(WORK,'facade_fit.pkl'),'rb')); B=pickle.load(open(os.path.join(WORK,'buildings.pkl'),'rb')); Z=np.load(os.path.join(WORK,'facade_plan.npz')); import tile as K; K.init()
    H=collections.defaultdict(list)                  # roof level above sea for each building, from every photo that sees it
    for o,dx,dy,da,c,hs in F:
        if c<.55: continue
        zc=float(K.zat(*(Z['P'][o]+[dx,dy])))
        for b,(h,n,iq) in hs.items():
            if iq<max(2.,.2*h) and 2.5<h<120: H[b].append((zc+h,n*c))
    b=np.array(sorted(H)); zt=np.array([np.average([v for v,_ in H[k]],weights=[w for _,w in H[k]]) for k in b]); np.savez(os.path.join(WORK,'photo_h.npz'),b=b,zt=zt); print('roof levels',len(b))
    with Pool(int(os.environ.get('NW',5)),init) as p: 
        fh=open(os.path.join(WORK,'crops.bin'),'wb'); R=[]
        for r in p.imap_unordered(one,[r[0] for r in F],chunksize=6):
            for x in r: R.append((*x[:-1],fh.tell(),len(x[-1]))); fh.write(x[-1])
        n_=fh.tell(); fh.close()
    pickle.dump(R,open(os.path.join(WORK,'crops.pkl'),'wb'),4); print('facades',len(R),'buildings',len({r[1] for r in R}),'MB',round(n_/1e6),round(time.time()-t0),'s')
