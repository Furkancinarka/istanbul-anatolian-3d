"""Kit for landmarks modelled one by one: walls with real openings, columns, mouldings, balustrades, pediments, and carved stone textures.
Everything is drawn by this file: no photo is used as a texture. Three levels of detail come out of the same calls (m.lod 0 close, 1 middle, 2 far)."""
import numpy as np,cv2,shapely
from shapely.geometry.polygon import orient
# texture layers
STONE,RUST,SCROLL,PANEL,FLUTE,LEAF,ROSE,EGG,LATT,LACE,SPEAR,PLAST,LEAD,PAVE,GRASS,GRAVEL,CLOCK,HEDGE,BALU,TREL=range(20); NL=20
# special materials
WIN,GOLD,WATER,IRON,DOOR,WHITE=32,33,34,35,36,37
CUT={LATT,LACE,SPEAR,BALU,TREL}
V=lambda *a:np.array(a,float)
class M:
    def __init__(s,lod): s.lod=lod; s.p=[]; s.n=[]; s.u=[]; s.c=[]; s.m=[]; s.i=[]; s.k=0
    def add(s,p,n,u,idx,col,mat,ao=255):
        p=np.asarray(p,float).reshape(-1,3); k=len(p); n=np.broadcast_to(np.asarray(n,float),(k,3)); u=np.asarray(u,float).reshape(-1,2); t=np.asarray(idx).reshape(-1,3)
        # make every triangle face the way its normal says
        g=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]); f=(g*(n[t[:,0]]+n[t[:,1]]+n[t[:,2]])).sum(1)<0; t=t.copy(); t[f]=t[f][:,::-1]; t=t[np.linalg.norm(g,axis=1)>1e-7]
        # keep texture coordinates small: whole repeats can be dropped (never for special materials)
        if mat<32 and k: u=u-np.round(u.mean(0)/8)*8
        c=np.empty((k,4)); c[:,:3]=col; c[:,3]=ao; s.p.append(p); s.n.append(n); s.u.append(u); s.c.append(c); s.m.append(np.full(k,mat)); s.i.append(t+s.k); s.k+=k
    def quad(s,a,b,c,d,col,mat,uv=None,n=None,ao=255,sc=1.):
        P=np.array([a,b,c,d],float)
        if n is None: n=np.cross(P[1]-P[0],P[2]-P[0]); l=np.linalg.norm(n); n=np.cross(P[2]-P[0],P[3]-P[0]) if l<1e-9 else n; n=n/(np.linalg.norm(n)+1e-12)
        if uv is None: w=np.linalg.norm(P[1]-P[0]); h=np.linalg.norm(P[3]-P[0]); uv=[(0,0),(w*sc,0),(w*sc,h*sc),(0,h*sc)]
        s.add(P,n,uv,[0,1,2,0,2,3],col,mat,ao)
class F:
    """Frame of one wall: s runs along it (left to right seen from outside), z up, o outward."""
    def __init__(f,m,a,b,g): f.m=m; f.a=np.asarray(a,float)[:2]; d=np.asarray(b,float)[:2]-f.a; f.L=float(np.hypot(*d)); f.d=d/f.L; f.n=V(f.d[1],-f.d[0]); f.g=g; f.N=V(*f.n,0); f.D=V(*f.d,0)
    def P(f,s,z,o=0.): q=f.a+f.d*s+f.n*o; return V(q[0],q[1],f.g+z)
    def rect(f,s0,s1,z0,z1,o,col,mat,uv=None,ao=255,sc=1.):
        if s1-s0<1e-3 or z1-z0<1e-3: return
        f.m.quad(f.P(s0,z0,o),f.P(s1,z0,o),f.P(s1,z1,o),f.P(s0,z1,o),col,mat,uv if uv is not None else [(s0*sc,z0*sc),(s1*sc,z0*sc),(s1*sc,z1*sc),(s0*sc,z1*sc)],f.N,ao)
    def fit(f,s0,s1,z0,z1,o,col,mat,nu=None,ao=255):            # texture stretched to whole repeats; layer tiles are 4 m in the shader
        nu=nu or 1; f.rect(s0,s1,z0,z1,o,col,mat,[(0,0),(4*nu,0),(4*nu,4),(0,4)],ao)
    def box(f,s0,s1,z0,z1,o0,o1,col,mat=STONE,top=True,bot=True,tcol=None,ao=255):
        f.rect(s0,s1,z0,z1,o1,col,mat,ao=ao); q=f.P
        if o1-o0>.02:
            f.m.quad(q(s0,z0,o0),q(s0,z0,o1),q(s0,z1,o1),q(s0,z1,o0),col,mat,[(o0,z0),(o1,z0),(o1,z1),(o0,z1)],-f.D,ao); f.m.quad(q(s1,z0,o1),q(s1,z0,o0),q(s1,z1,o0),q(s1,z1,o1),col,mat,[(o1,z0),(o0,z0),(o0,z1),(o1,z1)],f.D,ao)
            if top: f.m.quad(q(s0,z1,o1),q(s1,z1,o1),q(s1,z1,o0),q(s0,z1,o0),col if tcol is None else tcol,STONE if mat<32 else mat,[(s0,o1),(s1,o1),(s1,o0),(s0,o0)],V(0,0,1))
            if bot and f.m.lod<2: f.m.quad(q(s0,z0,o0),q(s1,z0,o0),q(s1,z0,o1),q(s0,z0,o1),col,STONE if mat<32 else mat,[(s0,o0),(s1,o0),(s1,o1),(s0,o1)],V(0,0,-1),150)
    def run(f,s0,s1,prof,col,mat=STONE,caps=True,ao=255):       # moulding: profile [(out,z)] from bottom to top, straight, with closed and returned ends
        pr=np.asarray(prof,float)
        if f.m.lod==2: pr=pr[[0,int(pr[:,0].argmax()),-1]] if len(pr)>3 else pr
        for (o0,z0),(o1,z1) in zip(pr,pr[1:]):
            n=f.N*(z1-z0)-V(0,0,1)*(o1-o0); l=np.linalg.norm(n)
            if l<1e-6: continue
            f.m.quad(f.P(s0,z0,o0),f.P(s1,z0,o0),f.P(s1,z1,o1),f.P(s0,z1,o1),col,mat,[(s0,z0),(s1,z0),(s1,z0+l),(s0,z0+l)],n/l,ao if n[2]>-.2*l else min(ao,190))
        if caps:
            b=pr[:,0].min(); R=np.vstack([pr,[[b,pr[-1,1]],[b,pr[0,1]]]])
            for s,sg in((s0,-1),(s1,1)):
                q=[f.P(s,z,o) for o,z in R]; c=f.P(s,(pr[0,1]+pr[-1,1])/2,b); idx=[(0,k+1,(k+1)%len(R)+1) for k in range(len(R))]
                for k in range(len(pr)-1): f.m.add([f.P(s,pr[k,1],b),f.P(s,pr[k,1],pr[k,0]),f.P(s,pr[k+1,1],pr[k+1,0]),f.P(s,pr[k+1,1],b)],f.D*sg,[(b,pr[k,1]),(pr[k,0],pr[k,1]),(pr[k+1,0],pr[k+1,1]),(b,pr[k+1,1])],[0,1,2,0,2,3],col,mat)
    def head(f,c,w,zt,kind,seg):         # points of an opening's head, left to right; the crown is at zt
        h=w/2
        if kind=='r': return [(c-h,zt),(c+h,zt)]
        r=h if kind=='a' else (h*h+(w*.16)**2)/(2*w*.16); rise=h if kind=='a' else w*.16; t0=np.arcsin(min(1,h/r)); return [(c+r*np.sin(t),zt-r+r*np.cos(t)) for t in np.linspace(-t0,t0,seg+1)]
    def wall(f,s0,s1,z0,z1,ops,col,mat=STONE,o=0.,depth=.42,win=WIN,rcol=None):
        """ops: [(centre, width, sill, crown, 'a' arch | 's' flat arch | 'r' square)], not overlapping."""
        m=f.m; seg={0:12,1:6,2:4}[m.lod]; ops=sorted(ops); x=s0; rc=col if rcol is None else rcol
        for c,w,a,b,k in ops:
            l,r=c-w/2,c+w/2; f.rect(x,l,z0,z1,o,col,mat); f.rect(l,r,z0,a,o,col,mat); H=f.head(c,w,b,k,seg); dp=depth if m.lod<2 else .12
            for (xa,za),(xb,zb) in zip(H,H[1:]):
                f.m.quad(f.P(xa,za,o),f.P(xb,zb,o),f.P(xb,z1,o),f.P(xa,z1,o),col,mat,[(xa,za),(xb,zb),(xb,z1),(xa,z1)],f.N)
                if m.lod<2: nn=-V(0,0,1)*(xb-xa)+f.D*(zb-za); m.quad(f.P(xa,za,o),f.P(xb,zb,o),f.P(xb,zb,o-dp),f.P(xa,za,o-dp),rc,STONE,None,nn/np.linalg.norm(nn),170)
            if m.lod<2:
                zs=H[0][1]; m.quad(f.P(l,a,o),f.P(l,zs,o),f.P(l,zs,o-dp),f.P(l,a,o-dp),rc,STONE,None,f.D,200); m.quad(f.P(r,a,o),f.P(r,zs,o),f.P(r,zs,o-dp),f.P(r,a,o-dp),rc,STONE,None,-f.D,200); m.quad(f.P(l,a,o),f.P(r,a,o),f.P(r,a,o-dp),f.P(l,a,o-dp),rc,STONE,None,V(0,0,1))
            if win is not None: f.glass(c,w,a,H,o-dp,k,win)
            x=r
        f.rect(x,s1,z0,z1,o,col,mat)
    def glass(f,c,w,a,H,o,k,win=WIN):
        p=[f.P(c-w/2,a,o),f.P(c+w/2,a,o)]+[f.P(x,z,o) for x,z in H[::-1]]; u=[(-w/2,0),(w/2,0)]+[(x-c,z-a) for x,z in H[::-1]]; zt=max(z for _,z in H)-a
        f.m.add(p,f.N,u,[(0,i,i+1) for i in range(1,len(p)-1)],(min(255,w*40),min(255,zt*20),{'a':255,'s':120,'r':0}[k]),win)
    def sweep(f,path,w,out,col,o=0.,mat=STONE,closed=False):     # raised band of width w (outside the path) around an opening
        P=np.asarray(path,float); d=np.diff(P,axis=0); d/=np.linalg.norm(d,axis=1)[:,None]+1e-9; n=np.column_stack([-d[:,1],d[:,0]]); v=np.vstack([n[:1],n[1:]+n[:-1],n[-1:]]); v/=np.maximum((v*np.vstack([n[:1],n])).sum(1)[:,None],.3); Q=P+v*w; pr=[(0,0),(0,out),(.7,out),(.78,out*.55),(1,out*.45),(1,0)] if f.m.lod==0 else [(0,out),(1,out),(1,0)]; L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]
        for i in range(len(P)-1):
            for (a,x),(b,y) in zip(pr,pr[1:]):
                A=P[i]+(Q[i]-P[i])*a; B=P[i+1]+(Q[i+1]-P[i+1])*a; C=P[i+1]+(Q[i+1]-P[i+1])*b; D_=P[i]+(Q[i]-P[i])*b
                nn=(f.D*n[i][0]+V(0,0,1)*n[i][1])*(x-y)+f.N*(b-a)*w if abs(x-y)>1e-6 or b!=a else f.N
                if a==b: nn=(f.D*n[i][0]+V(0,0,1)*n[i][1])*(1 if x>y else -1)
                f.m.quad(f.P(*A,o+x),f.P(*B,o+x),f.P(*C,o+y),f.P(*D_,o+y),col,mat,[(L[i],a*w),(L[i+1],a*w),(L[i+1],b*w),(L[i],b*w)],nn/(np.linalg.norm(nn)+1e-9))
    def around(f,c,w,a,b,k,bw,out,col,o=0.,mat=STONE):          # architrave around an opening
        H=f.head(c,w,b,k,{0:12,1:6,2:4}[f.m.lod]); f.sweep([(c-w/2,a)]+H+[(c+w/2,a)] if k!='r' else [(c-w/2,a),*H,(c+w/2,a)],bw,out,col,o,mat)
    def tri(f,a,b,c,o,col,mat=STONE): f.m.add([f.P(*a,o),f.P(*b,o),f.P(*c,o)],f.N,[a,b,c],[0,1,2],col,mat)
    def blocks(f,s0,s1,pitch,w,z0,z1,o0,o1,col):                # brackets under a cornice
        if f.m.lod: return
        n=max(1,int(round((s1-s0)/pitch)))
        for k in range(n):
            s=s0+(k+.5)*(s1-s0)/n; q=f.P; m=f.m; a,b=s-w/2,s+w/2
            m.quad(q(a,z0,o1*.8),q(b,z0,o1*.8),q(b,z1,o1),q(a,z1,o1),col,LEAF,[(0,0),(1,0),(1,1),(0,1)],f.N); m.quad(q(a,z0,o0),q(a,z0,o1*.8),q(a,z1,o1),q(a,z1,o0),col,STONE,None,-f.D,200); m.quad(q(b,z0,o1*.8),q(b,z0,o0),q(b,z1,o0),q(b,z1,o1),col,STONE,None,f.D,200); m.quad(q(a,z0,o0),q(b,z0,o0),q(b,z0,o1*.8),q(a,z0,o1*.8),col,STONE,None,V(0,0,-1),150)
def lathe(m,c,z,prof,col,mat=STONE,k=16,nu=2,ao=255,arc=None):
    """Turned shape: prof [(radius,height)]. arc=(from,to) for a part of the circle."""
    pr=np.asarray(prof,float); k=max(4,{0:k,1:max(6,k//2),2:5}[m.lod])
    if m.lod==2 and len(pr)>4: pr=pr[np.unique(np.linspace(0,len(pr)-1,4).astype(int))]
    t=np.linspace(0,2*np.pi,k+1) if arc is None else np.linspace(*arc,k+1); cs=np.column_stack([np.cos(t),np.sin(t)])
    for (r0,z0),(r1,z1) in zip(pr,pr[1:]):
        l=np.hypot(r1-r0,z1-z0)
        if l<1e-5: continue
        nr,nz=(z1-z0)/l,-(r1-r0)/l; a=np.column_stack([c[0]+cs[:,0]*r0,c[1]+cs[:,1]*r0,np.full(k+1,z+z0)]); b=np.column_stack([c[0]+cs[:,0]*r1,c[1]+cs[:,1]*r1,np.full(k+1,z+z1)]); n=np.column_stack([cs*nr,np.full(k+1,nz)]); u=np.linspace(0,4*nu,k+1); j=np.arange(k)
        m.add(np.vstack([a,b]),np.vstack([n,n]),np.vstack([np.column_stack([u,np.full(k+1,z0)]),np.column_stack([u,np.full(k+1,z0+l)])]),np.vstack([np.column_stack([j,j+1,j+k+2]),np.column_stack([j,j+k+2,j+k+1])]),col,mat,ao if nz>-.5 else min(ao,170))
def column(f,s,o,z0,z1,r,col,order='c',flute=True,arc=None,ped=0.):
    """Column with base, swelling shaft and carved capital; z0..z1 is the whole height."""
    m=f.m; c=f.P(s,0,o)[:2]; H=z1-z0; ch=r*(2.3 if order=='c' else 1.35); g=f.g
    if ped: f.box(s-r*1.45,s+r*1.45,z0,z0+ped,o-r*1.45,o+r*1.45,col); z0+=ped
    f.box(s-r*1.35,s+r*1.35,z0,z0+r*.35,o-r*1.35,o+r*1.35,col)
    lathe(m,c,g+z0+r*.35,[(r*1.32,0),(r*1.36,r*.14),(r*1.28,r*.3),(r*1.12,r*.36),(r*1.10,r*.5),(r*1.2,r*.6),(r*1.14,r*.74),(r*1.0,r*.82)],col,STONE,16)
    a,b=z0+r*1.17,z1-ch; lathe(m,c,g,[(r,a),(r*.995,a+(b-a)*.35),(r*.94,a+(b-a)*.7),(r*.86,b)],col,FLUTE if flute else STONE,20,nu=3)
    t=r*.86; lathe(m,c,g+b,[(t*1.08,0),(t*1.1,ch*.05),(t*1.0,ch*.08),(t*1.06,ch*.3),(t*1.16,ch*.55),(t*1.36,ch*.78),(t*1.5,ch*.86)],col,LEAF,16,nu=2)
    w=r*1.38
    if m.lod==0:                                    # corner volutes
        for sx in(-1,1):
            for so in(-1,1): q=f.P(s+sx*w*.84,0,o+so*w*.84)[:2]; lathe(m,q,g+z1-ch*.42,[(.02,0),(r*.2,r*.02),(r*.27,r*.2),(r*.2,r*.4),(.02,r*.42)],col,STONE,8)
    f.box(s-w,s+w,z1-ch*.16,z1,o-w,o+w,col)
def pilaster(f,s,w,z0,z1,d,col,o=0.,flute=True,mat=None):
    ch=w*1.05; f.box(s-w*.58,s+w*.58,z0,z0+w*.42,o,o+d*1.35,col); f.box(s-w/2,s+w/2,z0+w*.42,z1-ch,o,o+d,col,mat if mat is not None else STONE,top=False,bot=False)
    if flute: f.rect(s-w/2,s+w/2,z0+w*.42,z1-ch,o+d+.012,col,FLUTE,[(0,0),(4*.75,0),(4*.75,z1-z0),(0,z1-z0)]) if f.m.lod<2 else None
    q=f.P; m=f.m; a,b=z1-ch,z1-ch*.16; e=w*.16
    m.quad(q(s-w/2,a,o+d),q(s+w/2,a,o+d),q(s+w/2+e,b,o+d+e),q(s-w/2-e,b,o+d+e),col,LEAF,[(0,0),(2,0),(2,2),(0,2)])
    if m.lod<2: m.quad(q(s-w/2,a,o),q(s-w/2,a,o+d),q(s-w/2-e,b,o+d+e),q(s-w/2-e,b,o),col,LEAF,[(0,0),(.6,0),(.6,2),(0,2)]); m.quad(q(s+w/2,a,o+d),q(s+w/2,a,o),q(s+w/2+e,b,o),q(s+w/2+e,b,o+d+e),col,LEAF,[(0,0),(.6,0),(.6,2),(0,2)])
    f.box(s-w/2-e*1.2,s+w/2+e*1.2,b,z1,o,o+d+e*1.3,col)
CORN=lambda z,h,p:[(.0,z),(.06*p,z+h*.06),(.16*p,z+h*.18),(.22*p,z+h*.22),(.30*p,z+h*.42),(.86*p,z+h*.46),(.86*p,z+h*.66),(.92*p,z+h*.70),(1.0*p,z+h*.90),(1.0*p,z+h)]
def entab(f,s0,s1,z0,z1,o,p,col,carve=SCROLL,pitch=.62,ends=False,frac=(.24,.66)):
    """Architrave, carved frieze and bracketed cornice."""
    h=z1-z0; a,b=z0+h*frac[0],z0+h*frac[1]; f.rect(s0,s1,z0,a,o+.10,col,STONE); f.run(s0,s1,[(o+.10,z0),(o+.10,a-.08),(o+.20,a),(o+.0,a+.02)],col,STONE,caps=ends); n=max(1,round((s1-s0)/(2*(b-a))))
    f.rect(s0,s1,a,b,o+.02,col,carve,[(0,0),(4*n,0),(4*n,4),(0,4)]); c=CORN(b,z1-b,p); f.run(s0,s1,[(o+x,z) for x,z in c],col,STONE,caps=ends)
    hh=z1-b; f.blocks(s0,s1,pitch,pitch*.42,b+hh*.18,b+hh*.44,o+.2*p,o+.82*p,col)
def urn(m,c,z,h,col,mat=STONE,k=12):
    lathe(m,c,z,[(.30*h*.5,0),(.30*h*.5,h*.05),(.12*h*.5,h*.10),(.10*h*.5,h*.16),(.30*h*.5,h*.26),(.44*h*.5,h*.40),(.44*h*.5,h*.50),(.26*h*.5,h*.58),(.30*h*.5,h*.62),(.16*h*.5,h*.72),(.10*h*.5,h*.80),(.16*h*.5,h*.86),(.02,h)],col,mat,k)
def trophy(f,s,o,z,h,w,col):
    """The carved crest on each pier: an urn held by scrolls and leaves."""
    m=f.m; c=f.P(s,0,o)[:2]; lathe(m,c,f.g+z,[(w*.36,0),(w*.40,h*.10),(w*.30,h*.2),(w*.34,h*.42),(w*.24,h*.58),(w*.10,h*.66),(w*.14,h*.78),(w*.08,h*.9),(.02,h)],col,LEAF,12)
    if m.lod<2:
        for sx in(-1,1):
            for so in((-1,1) if m.lod==0 else (1,)):
                q=f.P(s+sx*w*.34,0,o+so*w*.30)[:2]; lathe(m,q,f.g+z,[(w*.13,0),(w*.18,h*.10),(w*.17,h*.24),(w*.08,h*.36),(.02,h*.42)],col,LEAF,8)
def balustrade(f,s0,s1,z0,z1,o,col,t=.26):
    """Stone rail on turned balusters."""
    L=s1-s0
    if L<.25: return
    h=z1-z0; f.box(s0,s1,z0,z0+h*.14,o-t/2,o+t/2,col,bot=False); f.box(s0,s1,z1-h*.16,z1,o-t*.62,o+t*.62,col)
    if f.m.lod==0:
        n=max(1,int(L/.34)); r=.085
        for k in range(n): lathe(f.m,f.P(s0+(k+.5)*L/n,0,o)[:2],f.g+z0+h*.14,[(r*.8,0),(r*.8,h*.05),(r*.5,h*.1),(r*1.12,h*.28),(r*.55,h*.5),(r*.5,h*.6),(r*.85,h*.7)],col,STONE,6)
    else: f.rect(s0,s1,z0+h*.14,z1-h*.16,o,col,BALU,[(0,0),(L/.34/4*1.,0),(L/.34/4*1.,4),(0,4)])
def parapet(f,z0,z1,col,o=0.,bal=True,peds=None,fin=None,pitch=5.2):
    """Roof edge: plinth blocks, balustrade groups between, urns on the blocks."""
    L=f.L; n=max(1,int(round(L/pitch))); w=.75
    for k in range(n+1):
        s=min(max(k*L/n,w/2),L-w/2); f.box(s-w/2,s+w/2,z0,z1+.06,o-.36,o+.14,col,bot=False)
    for k in range(n):
        a,b=k*L/n+(w if k==0 else w/2),(k+1)*L/n-(w if k==n-1 else w/2); q=(b-a)
        if q<1.6 or not bal: f.box(a,b,z0,z1,o-.24,o+.02,col,bot=False); continue
        e=q*.14; f.box(a,a+e,z0,z1,o-.24,o+.02,col,bot=False); f.box(b-e,b,z0,z1,o-.24,o+.02,col,bot=False); balustrade(f,a+e,b-e,z0,z1,o-.11,col)
def pediment(f,s0,s1,z,h,o,col,back=6.,emblem=True,roof=(128,136,142),p=.75):
    c=(s0+s1)/2; L=(s1-s0)/2; t=.62; f.tri((s0,z),(s1,z),(c,z+h),o,col,STONE)
    hh=h*.62; ww=L*1.05; f.m.add([f.P(c-ww*.72,z+.12,o+.03),f.P(c+ww*.72,z+.12,o+.03),f.P(c,z+hh*1.18,o+.03)],f.N,[(0,0),(4,0),(2,4*.9)],[0,1,2],col,PANEL)
    for sg in(-1,1):                                            # raking cornice
        a=V(c+sg*(L+p),z-p*h/L*.0); b=V(c,z+h); d=(b-a)/np.linalg.norm(b-a); nn=V(-d[1],d[0])*(-sg if d[0]*sg<0 else sg); nn=nn if nn[1]>0 else -nn
        pr=[(0,0),(.25,.05),(.28,.30),(p,.34),(p,t),(.0,t)] if f.m.lod<2 else [(0,0),(p,.3),(p,t),(0,t)]
        for (x0,y0),(x1,y1) in zip(pr,pr[1:]):
            A,B=a+nn*y0,b+nn*y0/abs(nn[1])*1.; C,D_=b+nn*y1/abs(nn[1]),a+nn*y1; B[0]=C[0]=c
            n=f.N*(y1-y0)-(f.D*nn[0]+V(0,0,1)*nn[1])*(x1-x0); f.m.quad(f.P(*A,o+x0),f.P(*B,o+x0),f.P(*C,o+x1),f.P(*D_,o+x1),col,STONE,None,n/(np.linalg.norm(n)+1e-9))
        e0=V(c+sg*(L+p),z+t); e1=V(c,z+h+t/abs(nn[1])); n=(f.D*nn[0]+V(0,0,1)*nn[1]); f.m.quad(f.P(*e0,o+p),f.P(*e1,o+p),f.P(*e1,o-back),f.P(*e0,o-back),roof,LEAD,None,n)
    f.run(s0-p,s1+p,[(o,z-.35),(o+.3,z-.2),(o+p,z-.15),(o+p,z+.05),(o,z+.08)],col)
    if emblem: medallion(f,c,z+h*.44,h*.15,o+.05,(214,170,64),GOLD)
def medallion(f,s,z,r,o,col,mat=STONE,bulge=.35):
    k={0:20,1:12,2:6}[f.m.lod]; t=np.linspace(0,2*np.pi,k,endpoint=False); c=f.P(s,z,o+r*bulge); p=[c]+[f.P(s+r*np.cos(a),z+r*1.12*np.sin(a),o+.02) for a in t]; n=[f.N]+[(f.N*.75+f.D*np.cos(a)*.66+V(0,0,1)*np.sin(a)*.66) for a in t]
    f.m.add(p,np.array(n)/np.linalg.norm(n,axis=1)[:,None],[(2,2)]+[(2+2*np.cos(a),2+2*np.sin(a)) for a in t],[(0,i+1,(i+1)%k+1) for i in range(k)],col,mat)
def capoly(m,p,z,col,mat,sc=1.,down=False):
    import mapbox_earcut as ec
    for q in (shapely.get_parts(p) if p.geom_type!='Polygon' else [p]):
        if q.geom_type!='Polygon' or q.area<.3: continue
        rs=[np.asarray(r.coords)[:-1,:2] for r in [q.exterior,*q.interiors]]; v=np.vstack(rs); i=ec.triangulate_float64(v,np.cumsum([len(r) for r in rs]).astype('u4')).reshape(-1,3)
        o=np.round(v.mean(0)/8)*8; zz=z(v) if callable(z) else np.full(len(v),z)
        # large faces are cut so that texture coordinates stay in range
        m.add(np.column_stack([v,zz]),V(0,0,-1 if down else 1),(v-o)*sc,i,col,mat)
def hiproof(m,p,z,slope,col,maxh=5.,mat=LEAD):
    """Low roof: the outline drawn in towards its middle."""
    r=p; h=0.; st=1.4 if m.lod==0 else 2.6
    while h<maxh:
        q=r.buffer(-st,join_style=2); q=max(shapely.get_parts(q),key=lambda a:a.area) if not q.is_empty else q
        if q.is_empty or q.area<8: break
        g=shapely.difference(r,q); zz=lambda v,q=q,h=h:z+h+slope*np.minimum(shapely.distance(shapely.points(v),shapely.boundary(r)),st)
        import mapbox_earcut as ec
        for w in shapely.get_parts(g):
            if w.area<.05: continue
            rs=[np.asarray(a.coords)[:-1,:2] for a in [w.exterior,*w.interiors]]; v=np.vstack(rs); i=ec.triangulate_float64(v,np.cumsum([len(a) for a in rs]).astype('u4')).reshape(-1,3); pz=zz(v); P=np.column_stack([v,pz]); T=P[i]; n=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]); l=np.linalg.norm(n,axis=1); k=l>1e-6; T,n=T[k],n[k]/l[k][:,None]; n[n[:,2]<0]*=-1
            # texture runs up the slope
            e=np.column_stack([-n[:,1],n[:,0]]); le=np.hypot(*e.T); e=np.where(le[:,None]>1e-6,e/np.maximum(le,1e-6)[:,None],[1,0]); uu=np.einsum('ijk,ik->ij',T[:,:,:2]-v.mean(0),e); m.add(T.reshape(-1,3),np.repeat(n,3,0),np.column_stack([uu.ravel(),T[:,:,2].ravel()*2]),np.arange(len(T)*3),col,mat)
        r=q; h+=slope*st
    capoly(m,r,z+h,col,mat); return z+h
# ---------------------------------------------------------------- carved stone textures
SZ=512
def _round(mask,r):      # soft rounded relief from a drawn shape
    d=cv2.distanceTransform((mask>127).astype('u1'),cv2.DIST_L2,5); return np.sqrt(np.clip(1-(1-np.clip(d/r,0,1))**2,0,1))
def _spiral(im,c,r,turns,t0,sg,w,val=255):
    t=np.linspace(0,1,90); a=t0+sg*t*turns*2*np.pi; R=r*(1-t)**.8+3; p=np.column_stack([c[0]+R*np.cos(a),c[1]+R*np.sin(a)])
    for k in range(89): cv2.line(im,tuple(int(v*8) for v in p[k]),tuple(int(v*8) for v in p[k+1]),val,max(2,int(w*(1-.55*t[k]))),cv2.LINE_AA,3)
    return p
def _leaf(im,c,a,l,w):
    t=np.linspace(0,1,20); e=w*np.sin(np.pi*t**.75)*(1+.18*np.sin(t*22)); d=np.array([np.cos(a),np.sin(a)]); n=np.array([-d[1],d[0]]); b=np.array(c)+np.outer(t*l,d)+np.outer(np.sin(t*2)*l*.12,n); cv2.fillPoly(im,[np.round(np.vstack([b+n*e[:,None],(b-n*e[:,None])[::-1]])*8).astype('i4')],255,cv2.LINE_AA,3)
def textures():
    """Returns (normal xy + cavity, brightness or cut-out mask) for all layers."""
    S=SZ*2; rg=np.random.default_rng(5); yy,xx=np.mgrid[0:S,0:S]/S; out=[]
    def noise(k,o=4,seed=0):
        r=np.random.default_rng(seed); a=np.zeros((S,S),'f4'); w=1.
        for j in range(o): n=k*2**j; q=r.random((n,n)).astype('f4'); q=np.pad(q,2,mode='wrap'); b=cv2.resize(q,None,fx=S/n,fy=S/n,interpolation=cv2.INTER_CUBIC); e=int(2*S/n); a+=w*b[e:e+S,e:e+S]; w*=.55
        return (a-a.min())/(a.max()-a.min())
    fine=noise(64,4,1); cloud=noise(4,5,2); Z=np.zeros((S,S),'f4')
    def layer(h,amp,alb,cut=None):        # height in units of relief, amp = steepness
        h=h.astype('f4'); gx=(np.roll(h,-1,1)-np.roll(h,1,1))*amp; gy=-(np.roll(h,-1,0)-np.roll(h,1,0))*amp; nx,ny=-gx,-gy; l=np.sqrt(nx*nx+ny*ny+1); cav=np.clip(.5+(h-cv2.blur(np.pad(h,64,mode='wrap'),(61,61))[64:-64,64:-64])*1.15,0,1)
        A=np.dstack([nx/l*.5+.5,ny/l*.5+.5,cav]); A=cv2.resize(A.astype('f4'),(SZ,SZ),interpolation=cv2.INTER_AREA); b=cv2.resize((alb if cut is None else cut).astype('f4'),(SZ,SZ),interpolation=cv2.INTER_AREA); out.append((np.clip(A*255,0,255).astype('u1'),np.clip(b*255,0,255).astype('u1')))
    base=.80+.10*(fine-.5)+.16*(cloud-.5)
    def courses(rows,bl,j,soft):          # tile = 4 m
        h=np.ones((S,S),'f4'); tone=np.zeros((S,S),'f4'); H=S//rows
        for r in range(rows):
            off=int((r%2)*S/bl/2); w=S//bl
            for b in range(bl+1):
                x0=b*w-off; t=rg.uniform(-1,1)
                for s_ in(0,S): cv2.rectangle(tone,(x0+s_,r*H),(x0+w+s_,r*H+H),float(t),-1)
                for s_ in(0,S): cv2.line(h,(x0+s_,r*H),(x0+s_,r*H+H),0,j)
            cv2.line(h,(0,r*H),(S,r*H),0,j)
        cv2.line(h,(0,S-1),(S,S-1),0,j); tone[:,:]=tone; return cv2.GaussianBlur(np.pad(h,16,mode='wrap'),(0,0),soft)[16:-16,16:-16],tone
    h,t=courses(8,4,2,1.2); layer(h*.5+fine*.16,3.2,base+t*.045-(1-h)*.10)                       # STONE
    h,t=courses(8,4,9,3.0); layer(h*1.6+fine*.3,3.6,base+t*.06-(1-h)*.22)                        # RUST
    im=np.zeros((S,S),'u1')                                                                        # SCROLL: running acanthus, 2 waves a tile; drawn in a 2:1 stretched cell
    for k,(cx,sg) in enumerate(((S*.25,1),(S*.75,-1))):
        cy=S*(.5+.06*sg); _spiral(im,(cx,cy),S*.20,1.9,np.pi*(.5 if sg>0 else -.5),sg,46); cv2.circle(im,(int(cx),int(cy)),34,255,-1)
        for a in np.linspace(0,2*np.pi,9)[:-1]: _leaf(im,(cx+np.cos(a)*S*.20,cy+np.sin(a)*S*.22),a+sg*.8,S*.13,S*.030)
        for a in np.linspace(.3,2*np.pi+.3,7)[:-1]: _leaf(im,(cx+np.cos(a)*36,cy+np.sin(a)*36),a,S*.055,S*.016)
    p=[(int(x),int(S*.5+S*.33*np.sin(x/S*2*np.pi))) for x in range(0,S+1,8)]; cv2.polylines(im,[np.array(p)],False,255,26,cv2.LINE_AA)
    h=_round(im,15); layer(h*3.+fine*.2,2.6,base*.94+h*.10)
    im=np.zeros((S,S),'u1')                                                                        # PANEL: cartouche between mirrored scrolls
    for sx in(-1,1):
        q=lambda x,y:(S*(.5+sx*x),S*y)
        _spiral(im,q(.27,.50),S*.13,1.8,np.pi*(.5),sx,40); _spiral(im,q(.42,.64),S*.07,1.5,-np.pi*.5,-sx,26); _spiral(im,q(.40,.32),S*.07,1.5,np.pi*.5,sx,26)
        for a,x,y,l in((.2,.30,.30,.15),(2.5,.20,.72,.14),(-.9,.34,.76,.13),(.9,.16,.24,.12),(3.0,.46,.5,.08)): _leaf(im,q(x,y),a if sx>0 else np.pi-a,S*l,S*.032)
    cv2.ellipse(im,(S//2,int(S*.5)),(int(S*.125),int(S*.22)),0,0,360,0,-1); cv2.ellipse(im,(S//2,int(S*.5)),(int(S*.115),int(S*.21)),0,0,360,255,30,cv2.LINE_AA); cv2.ellipse(im,(S//2,int(S*.5)),(int(S*.075),int(S*.15)),0,0,360,255,-1)
    for a in(-2.2,-1.57,-.94): _leaf(im,(S*.5+np.cos(a)*S*.05,S*.27),a,S*.17,S*.04)
    for a in(2.2,1.57,.94): _leaf(im,(S*.5+np.cos(a)*S*.05,S*.72),a,S*.15,S*.036)
    h=_round(im,16); layer(h*3.2+fine*.2,2.6,base*.94+h*.10)
    f=np.abs(np.sin(xx*np.pi*8)); layer(f*2.6+fine*.1,2.2,base*.90+f*.12)                       # FLUTE: 8 per tile
    im=np.zeros((S,S),'u1')                                                                        # LEAF: two rows of acanthus
    for row,(y,n_,hh) in enumerate(((S*.98,4,.50),(S*.60,4,.56))):
        for k in range(n_+1):
            x=(k+(row*.5))*S/n_
            for a in np.linspace(-.9,.9,5): _leaf(im,(x,y),-np.pi/2+a,S*hh*(1-.25*abs(a)),S*.030)
    h=_round(im,13); layer(h*2.6+fine*.15,2.4,base*.90+h*.12)
    r=np.hypot(xx-.5,yy-.5)*2; a=np.arctan2(yy-.5,xx-.5); h=np.where(r<.22,np.sqrt(np.clip(1-(r/.22)**2,0,1)),np.where(r<.70,np.abs(np.cos(a*6))**.6*(1-np.abs(r-.46)/.26).clip(0,1),0))+np.exp(-((r-.86)/.06)**2); layer(h*2.4+fine*.15,3.,base*.93+h*.08)   # ROSE
    h=np.abs(np.sin(xx*np.pi*6))**.5*np.clip(1-np.abs(yy-.5)*2.4,0,1)**.5; layer(h*2.4,2.6,base*.92+h*.1)                                     # EGG
    def cutlayer(im,r=9): k=(im/255.).astype('f4'); layer(_round(im,r)*1.6,2.4,k,cut=k)
    im=np.zeros((S,S),'u1')                                                                        # LATT: diagonal lattice with rosettes
    for k in range(-8,17): x=k*S//8; cv2.line(im,(x,0),(x+S,S),255,24,cv2.LINE_AA); cv2.line(im,(x,S),(x+S,0),255,24,cv2.LINE_AA)
    for j in range(9):
        for i in range(9): cv2.circle(im,(i*S//8,j*S//8),30,255,-1,cv2.LINE_AA); cv2.circle(im,(i*S//8+S//16,j*S//8+S//16),30,255,-1,cv2.LINE_AA)
    cutlayer(im)
    im=np.zeros((S,S),'u1')                                                                        # LACE: gate leaves, cast scrollwork
    for sx in(-1,1):
        q=lambda x,y:(S*(.5+sx*x),S*y)
        for y,s_ in((.20,1),(.44,-1),(.68,1),(.88,-1)): _spiral(im,q(.24,y),S*.13,1.7,np.pi*.5*s_,sx*s_,22); _spiral(im,q(.42,y+.10),S*.06,1.3,0,-sx,16)
        for k,y in enumerate((.1,.32,.56,.78)): _leaf(im,q(.05,y),(.7 if sx>0 else np.pi-.7),S*.14,S*.020)
    for x in(.02,.5,.98): cv2.line(im,(int(S*x),0),(int(S*x),S),255,26)
    for y in(.0,.335,.665,1.): cv2.line(im,(0,int(S*y)),(S,int(S*y)),255,20)
    for y in(.33,.66): cv2.ellipse(im,(S//2,int(S*y)),(int(S*.09),int(S*.12)),0,0,360,255,18,cv2.LINE_AA)
    cutlayer(im,7)
    im=np.zeros((S,S),'u1')                                                                        # SPEAR: one fence panel with a hanging curve
    top=lambda x:S*(.10+.36*np.sin(np.pi*x)**1.15)
    for k in range(25): x=(k+.5)/25; cv2.line(im,(int(x*S),S),(int(x*S),int(top(x))),255,9,cv2.LINE_AA); cv2.circle(im,(int(x*S),int(top(x))),12,255,-1,cv2.LINE_AA)
    for dy,w_ in((.05,12),(.13,10)): cv2.polylines(im,[np.array([(int(x*S),int(top(x)+dy*S)) for x in np.linspace(0,1,60)])],False,255,w_,cv2.LINE_AA)
    for k in range(25): x=(k+.5)/25; cv2.circle(im,(int(x*S),int(top(x)+.09*S)),15,255,5,cv2.LINE_AA)
    for y in(.72,.80,.985): cv2.line(im,(0,int(S*y)),(S,int(S*y)),255,11)
    for k in range(13): cv2.circle(im,(int((k+.5)/13*S),int(.76*S)),16,255,5,cv2.LINE_AA)
    cutlayer(im,5)
    layer(fine*.25+cloud*.3,1.5,.86+.06*(fine-.5)+.16*(cloud-.5))                                 # PLAST
    s_=np.exp(-((np.mod(xx*8,1)-.5)/.06)**2); layer(s_*1.4+fine*.12+cloud*.3,2.4,.72+.20*(cloud-.5)+.06*fine-s_*.05)        # LEAD: standing seams 0.5 m apart
    h,t=courses(8,5,4,1.6); layer(h*.8+fine*.3,2.6,.78+t*.07+.14*(cloud-.5)-(1-h)*.25)            # PAVE
    g=noise(128,3,7); layer(g*1.2,1.6,.62+.5*(g-.5)+.24*(cloud-.5))                                # GRASS
    g=noise(200,2,9); layer(g*.8,1.6,.80+.3*(g-.5)+.12*(cloud-.5))                                 # GRAVEL
    im=np.zeros((S,S),'u1'); cv2.circle(im,(S//2,S//2),int(S*.49),255,-1); cv2.circle(im,(S//2,S//2),int(S*.47),60,16,cv2.LINE_AA); cv2.circle(im,(S//2,S//2),int(S*.33),90,6,cv2.LINE_AA)   # CLOCK, 10:10
    for k in range(60):
        a=k*np.pi/30; l=.40 if k%5==0 else .445; cv2.line(im,tuple(int(S*(.5+.465*v)) for v in(np.sin(a),-np.cos(a))),tuple(int(S*(.5+l*v)) for v in(np.sin(a),-np.cos(a))),15,14 if k%5==0 else 5,cv2.LINE_AA)
    for a,l,w_ in((2*np.pi*(10+1/6)/12,.22,22),(2*np.pi/6,.34,14)): cv2.line(im,(S//2,S//2),(int(S*(.5+l*np.sin(a))),int(S*(.5-l*np.cos(a)))),10,w_,cv2.LINE_AA)
    layer(Z,1,im/255.)
    g=noise(40,4,11); layer(g*2.4,2.6,.35+.75*g)                                                    # HEDGE
    im=np.zeros((S,S),'u1')                                                                        # BALU: four turned balusters a tile
    prof=[(0,.34),(.07,.34),(.1,.2),(.30,.44),(.55,.22),(.70,.19),(.84,.30),(.9,.36),(1,.36)]; ys=np.linspace(0,1,S); w_=np.interp(ys,*zip(*prof))*S/4*.95
    for k in range(4): c=(k+.5)*S/4; im[np.abs(np.arange(S)[None,:]-c)<w_[::-1,None]]=255
    cutlayer(im,40)
    im=np.zeros((S,S),'u1')                                                                        # TREL: basement grilles
    for k in range(5): v_=int(k*S/4); cv2.line(im,(v_,0),(v_,S),255,24); cv2.line(im,(0,v_),(S,v_),255,24)
    for j in range(4):
        for i in range(4): cv2.circle(im,(int((i+.5)*S/4),int((j+.5)*S/4)),int(S*.085),255,20,cv2.LINE_AA)
    cutlayer(im,9)
    assert len(out)==NL,len(out); return np.vstack([a for a,_ in out]),np.vstack([b for _,b in out])
