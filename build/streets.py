"""Street surfaces for one tile: every carriageway merged into one shape with rounded corners, pavements, medians, kerbs and paint."""
import gzip,json,struct,numpy as np,shapely
from shapely.geometry.polygon import orient
import mapbox_earcut as ec
Q=32; CELL=250
FOOTC={'footway','path','steps','cycleway','pedestrian','bridleway'}; RANK=dict(motorway=6,trunk=5,primary=4,secondary=3,tertiary=2,residential=1,unclassified=1,living_street=1)
WALK=dict(primary=2.8,secondary=2.6,tertiary=2.2,residential=1.6,unclassified=1.5,living_street=1.3)
def parts(g): return [q for q in shapely.get_parts(shapely.get_parts(g)) if q.geom_type=='Polygon' and not q.is_empty] if g is not None and not g.is_empty else []
snap=lambda g:shapely.set_precision(g,1/Q)
def lineset(g): return [q for q in shapely.get_parts(g) if q.geom_type=='LineString' and q.length>.4]
def U(g):
    """Union on a 3 cm grid. The plain cascaded union is far quicker on thousands of overlapping strips, so it goes first; near-touching edges fall back to the grid overlay."""
    try:
        r=shapely.union_all(g); r=snap(r)
        if r.is_valid: return r
    except shapely.errors.GEOSException: pass
    return shapely.union_all([snap(q) for q in g] if isinstance(g,list) else snap(g),grid_size=1/Q)
def flat(g):                                              # areas only: snapping can leave stray lines behind
    g=snap(g); return g if g.geom_type in('Polygon','MultiPolygon') else shapely.Polygon() if g.is_empty or not parts(g) else shapely.multipolygons(parts(g))
def D(a,b):
    a,b=flat(a),flat(b)
    try: return shapely.difference(a,b,grid_size=1/Q)
    except shapely.errors.GEOSException: return flat(shapely.difference(a.buffer(0),b.buffer(.004).buffer(0)))      # a knot the grid overlay cannot resolve
def surfaces(d,bx):
    """Returns (asphalt, pavement, median, paths) as polygons, a little beyond the tile."""
    big=shapely.box(bx[0]-70,bx[1]-70,bx[2]+70,bx[3]+70); R=[r for r in d['road'] if r['t']=='g' and r['c']!='rail']; car=[r for r in R if r['c'] not in FOOTC and r['c']!='track']; E=shapely.Polygon()
    if not R: return E,E,E,E,[]
    ln=lambda rs:np.array([shapely.clip_by_rect(r['g'],*big.bounds) for r in rs],object)
    g=ln(car); w=np.array([r['w'] for r in car]); bld=U(shapely.buffer(d['bfoot'],.02,quad_segs=1)) if len(d['bfoot']) else E
    if len(car):
        A=U(shapely.buffer(g,w/2,quad_segs=4)); F=parts(D(A.buffer(4,quad_segs=5).buffer(-4,quad_segs=5),A)); A=U([A]+[f.buffer(.02) for f in F if f.area<26])
        A=U([shapely.Polygon(p.exterior,[h for h in p.interiors if shapely.Polygon(h).area>14]) for p in parts(A)]); A=snap(A.simplify(.05))
        med=[f for f in F if f.area>=26]+[q for p in parts(A) for q in (shapely.Polygon(h) for h in p.interiors) if q.area<4000 and q.buffer(-4.5).is_empty]
        M=D(D(U(med),A),bld) if med else E; M=snap(U([p for p in parts(M.buffer(-.25).buffer(.25,quad_segs=2)) if p.area>5]))
        nb=[]; k=[i for i,r in enumerate(car) if r['c'] in WALK and not r.get('link')]; P=E
        if k: P=U(shapely.buffer(g[k],[w[i]/2+min(WALK[car[i]['c']],9) for i in k],quad_segs=4)); P=P.buffer(1.2,quad_segs=3).buffer(-1.2,quad_segs=3); shapely.prepare(P); nb=shapely.buffer([b for b in d['bfoot'] if P.dwithin(b,4)],.02,quad_segs=1)
        if len(nb): J=U([P,*nb]); P=U([P]+[f for f in parts(D(J.buffer(1.9,quad_segs=1,join_style='mitre').buffer(-1.9,quad_segs=1,join_style='mitre'),J)) if f.dwithin(P,.05)])      # paved right up to the house fronts
        P=D(D(D(P,A),M),bld); P=D(P.buffer(-.3,quad_segs=2).buffer(.3,quad_segs=2),A); P=D(snap(U([p for p in parts(P.simplify(.05)) if p.area>3])),A)
    else: A=M=P=E
    foot=[r for r in R if r['c'] in FOOTC]; W=E
    if foot: W=D(U(shapely.buffer(ln(foot),[r['w']/2 for r in foot],quad_segs=3)),A); W=D(D(D(W,P),M),bld); W=snap(U([p for p in parts(W.simplify(.05)) if p.area>2]))
    return A,P,M,W,car
def gardens(d,bx,S):
    """Gardens around detached houses, and the low walls or hedges that close them off."""
    A,P,M,W,_=S; E=shapely.Polygon(); b=d['b']; v=b['g'][b['villa']] if len(b['g']) else []
    if not len(v): return E,np.zeros((0,5))
    box=shapely.box(*bx); hs=U(shapely.buffer(d['bfoot'],.02,quad_segs=1))
    G=D(U(shapely.buffer(v,6.5,join_style='mitre',quad_segs=1)),hs)
    for g in(A,P,M,W):
        if not g.is_empty: G=D(G,g.buffer(.02))
    G=shapely.intersection(G,box); G=snap(U([p for p in parts(G.buffer(-.5,join_style='mitre').buffer(.5,join_style='mitre')) if p.area>30]))
    F=[]; rng=np.random.default_rng(d['ix']*77+d['iy']); T=shapely.STRtree(d['bfoot'])
    for p in parts(G):
        kind=int(rng.random()<.45); H=round(rng.uniform(.9,1.7)*10)
        for r in[p.exterior,*p.interiors]:
            c=np.asarray(r.coords)[:,:2]; m=(c[1:]+c[:-1])/2; l=np.hypot(*np.diff(c,axis=0).T); free=np.ones(len(m),bool); free[T.query(shapely.points(m),predicate='dwithin',distance=.6)[0]]=False; e=(np.abs(m[:,0]-bx[0])<.05)|(np.abs(m[:,0]-bx[2])<.05)|(np.abs(m[:,1]-bx[1])<.05)|(np.abs(m[:,1]-bx[3])<.05)
            for j in np.flatnonzero(free&~e&(l>.3)):
                a_,b_=c[j],c[j+1]
                if l[j]>9 and rng.random()<.6: u=(b_-a_)/l[j]; o=rng.uniform(2,l[j]-5); F+=[(*a_,*(a_+u*o),kind*100+H),(*(a_+u*(o+2.8)),*b_,kind*100+H)]; continue       # a gateway
                F.append((*a_,*b_,kind*100+H))
    return G,np.array(F,float).reshape(-1,5)
def quad(p,q,hw):
    v=q-p; l=np.hypot(*v)
    if l<.05: return None
    n=np.array([-v[1],v[0]])/l*hw; return np.array([p-n,q-n,q+n,p+n])
def paint(d,bx,car,A):
    """Convex polygons (kind, points). 4 paint, 5 iron covers, 6 repaired patches."""
    out=[]; n=len(car)
    if not n: return out
    G_=np.array([r['g'] for r in car],object); w=np.array([r['w'] for r in car]); rk=np.array([RANK.get(r['c'],0) for r in car]); L=shapely.length(G_); body=shapely.buffer(G_,w/2,cap_style='flat',quad_segs=3); T=shapely.STRtree(G_); TB=shapely.STRtree(body)
    a,b=T.query(G_,predicate='intersects'); k=(a!=b)&(rk[a]>=1); hits=[[] for _ in car]
    def dr(i,s,sg):
        p0=G_[i].interpolate(np.clip(s,0,L[i])); p1=G_[i].interpolate(np.clip(s+4*sg,0,L[i])); v=np.array([p1.x-p0.x,p1.y-p0.y]); l=np.hypot(*v); return v/l if l>.3 else None
    for i,j in zip(a[k],b[k]):
        x=shapely.intersection(G_[i],G_[j]); x=shapely.get_parts(x)[:1]
        if not len(x) or x[0].geom_type!='Point': continue
        s,t=G_[i].project(x[0]),G_[j].project(x[0]); di=[v for v in(dr(i,s,1) if s<L[i]-1 else None,dr(i,s,-1) if s>1 else None) if v is not None]; dj=[v for v in(dr(j,t,1) if t<L[j]-1 else None,dr(j,t,-1) if t>1 else None) if v is not None]
        if not di or not dj: continue
        c=max(abs(u@v) for u in di for v in dj); cont=len(di)==1 and len(dj)==1 and di[0]@dj[0]<-.8; hits[i].append((j,s,c,cont))
    zeb=[]; taken=[]
    def free(p,i,same):
        q=TB.query(p,predicate='intersects'); return all(j==i or j in same for j in q)
    def zebra(i,s,real=False):
        p=G_[i].interpolate(s); v=dr(i,s,1 if s<L[i]-4.1 else -1)
        if v is None or any((p.x-q[0])**2+(p.y-q[1])**2<(64 if real else 256) for q in taken): return False
        m=np.array([p.x,p.y]); u=np.array([-v[1],v[0]]); hw=w[i]/2-.25; taken.append(m)
        for o in np.arange(-hw+.25,hw-.1,1.): out.append((4,quad(m+u*o-v*1.6,m+u*o+v*1.6,.25)))
        zeb.append(shapely.Point(m).buffer(2.6)); return True
    cr=[q['g'] for q in d['infra'] if q.get('class')=='crossing' and q['g'].geom_type=='Point']      # mapped crossings, at their real place
    if cr:
        i,j=T.query_nearest(cr,max_distance=3.5,all_matches=False)
        for c,r in zip(i,j): zebra(r,G_[r].project(cr[c]),True)
    for i in range(n):                                     # where two larger streets meet
        if rk[i]<2 or rk[i]>4: continue
        same={j for j,_,_,ct in hits[i] if ct}
        for j,s,c,ct in hits[i]:
            if ct or c>.75 or rk[j]<2: continue
            for sg in(1,-1):
                e=s+sg*(w[j]/2+4.2)
                if not 2<e<L[i]-2: continue
                p=G_[i].interpolate(e); 
                if not free(shapely.Point(p).buffer(w[i]/2-.3),i,same): continue
                v=dr(i,e,1)
                if v is None or not zebra(i,e): continue
                st=e+sg*2.9                                # stop line, on the side that arrives at the junction
                if 1<st<L[i]-1 and not(car[i]['ow'] and sg>0):
                    p=G_[i].interpolate(st); m=np.array([p.x,p.y]); r=np.array([v[1],-v[0]])*(-sg); hw=w[i]/2-.3; lo=-hw if car[i]['ow'] else .15; out.append((4,quad(m+r*lo,m+r*hw,.2)))
                    lanes=max(1,round((w[i] if car[i]['ow'] else w[i]/2)/3.3)); ar=st+sg*7
                    if lanes>1 and 3<ar<L[i]-3 and w[i]>=8:
                        p=G_[i].interpolate(ar); m=np.array([p.x,p.y]); f=-v*sg
                        for l in range(lanes):
                            o=lo+(l+.5)*(hw-lo)/lanes; c_=m+r*o; out.append((4,quad(c_-f*2.2,c_+f*.6,.08))); out.append((4,np.array([c_+f*.6-r*.38,c_+f*.6+r*.38,c_+f*2.2])))
    zt=shapely.union_all(zeb) if zeb else None; rng=np.random.default_rng(d['ix']*991+d['iy'])
    for i in range(n):
        g=G_[i]; ow=car[i]['ow']; wi=w[i]
        if L[i]<6: continue
        if rk[i]>=2 and wi>=6:
            same=[j for j,_,_,ct in hits[i] if ct]; cen=[];edge=[]
            for j,s,c,ct in hits[i]:
                if ct: continue
                if c>.86:
                    if (rk[j],L[j],j)>(rk[i],L[i],i): cen.append(body[j]); edge.append(body[j])
                    continue
                f=G_[j].buffer(w[j]/2+1.4,cap_style='square',quad_segs=2); edge.append(f)
                if rk[j]>=2: cen.append(f)
            for j in TB.query(body[i],predicate='intersects'):
                if j!=i and j not in same and (rk[j],L[j],j)>(rk[i],L[i],i): edge.append(body[j]); cen.append(body[j])
            if zt is not None: cen.append(zt); edge.append(zt)
            cen,edge=[shapely.union_all(q) if q else None for q in(cen,edge)]; lanes=max(2,round(wi/3.3)) if ow or wi>=11.5 else 2; big=rk[i]>=5
            S=[(-wi/2+wi*k/lanes,not(not ow and k*2==lanes and lanes>2),.06,cen) for k in range(1,lanes)]
            if big or (rk[i]==4 and ow): S+=[(-wi/2+.3,False,.07,edge),(wi/2-.3,False,.07,edge)]
            for off,dash,hw,cut in S:
                l=g.offset_curve(off,quad_segs=3) if abs(off)>.01 else g
                if l.is_empty: continue
                if cut is not None: l=l.difference(cut)
                for q in lineset(l):
                    if dash:
                        if q.length<3: continue
                        s=np.arange(1,q.length-2,9.); c=shapely.get_coordinates(q); cs=np.r_[0,np.cumsum(np.hypot(*np.diff(c,axis=0).T))]; f=lambda s:np.column_stack([np.interp(s,cs,c[:,0]),np.interp(s,cs,c[:,1])])
                        for x,y in zip(f(s),f(s+3)): out.append((4,quad(x,y,hw)))
                    else:
                        c=shapely.get_coordinates(q.simplify(.04))
                        for x,y in zip(c,c[1:]): out.append((4,quad(x,y,hw)))
        if rk[i]>=1 and rk[i]<5:                          # iron covers and repaired trenches
            for s in np.arange(rng.uniform(4,30),L[i]-3,rng.uniform(26,44)):
                v=dr(i,s,1)
                if v is None: continue
                p=g.interpolate(s); o=rng.uniform(-.28,.28)*wi; m=np.array([p.x,p.y])+np.array([-v[1],v[0]])*o
                if rng.random()<.62: t=np.linspace(0,2*np.pi,9)[:-1]; out.append((5,m+np.column_stack([np.cos(t),np.sin(t)])*.33))
                if rng.random()<.3: l=rng.uniform(1.5,7); hw=rng.uniform(.35,1.1); x=quad(m-v*l/2,m+v*l/2,min(hw,wi*.3)); out.append((6,x))
    bxp=shapely.box(*bx)
    o2=[]
    for k,p in out:
        if p is None: continue
        ins=(p[:,0]>=bx[0])&(p[:,0]<=bx[2])&(p[:,1]>=bx[1])&(p[:,1]<=bx[3])
        if ins.all(): o2.append((k,p))
        elif ins.any():
            g=shapely.Polygon(p).intersection(bxp)
            if g.geom_type=='Polygon' and g.area>.01: o2.append((k,np.asarray(g.exterior.coords)[:-1]))
    return o2
def tris(p):
    rs=[np.asarray(p.exterior.coords)[:-1,:2]]+[np.asarray(q.coords)[:-1,:2] for q in p.interiors]; v=np.vstack(rs); return v,ec.triangulate_float64(v,np.cumsum([len(r) for r in rs]).astype('u4')).astype('u4')
def pack(d,bx,S,marks,GD,FN):
    """Per 250 m cell: vertices (x, y, height in cm, kind), triangles, and kerb lines with the pavement on their left."""
    A,P,M,W,_=S; cx,cy=(bx[0]+bx[2])/2,(bx[1]+bx[3])/2; n=int((bx[2]-bx[0])/CELL); cells=[]; byc={}
    for k,p in marks: c=p.mean(0); byc.setdefault((min(n-1,max(0,int((c[1]-bx[1])//CELL))),min(n-1,max(0,int((c[0]-bx[0])//CELL)))),[]).append((k,p))
    for g in(A,P,M,W,GD): shapely.prepare(g)
    fm=(FN[:,:2]+FN[:,2:4])/2-np.array(bx[:2]); fc=np.clip(fm[:,1]//CELL,0,n-1)*n+np.clip(fm[:,0]//CELL,0,n-1)
    for iy in range(n):
        for ix in range(n):
            b=(bx[0]+ix*CELL,bx[1]+iy*CELL,bx[0]+ix*CELL+CELL,bx[1]+iy*CELL+CELL); V=[];I=[];K=[];nv=0
            near=shapely.clip_by_rect(A,b[0]-5,b[1]-5,b[2]+5,b[3]+5); bb=shapely.box(*b)
            for kind,g in((0,A),(1,P),(3,M),(7,W),(8,GD)):
                if g.is_empty: continue
                q=shapely.clip_by_rect(g,*b)
                if not q.is_valid: q=shapely.make_valid(q)
                for p in parts(q):
                    if p.area<.05: continue
                    p=orient(p); v,t=tris(p); h=np.zeros(len(v))
                    if kind in(1,3):
                        dd=shapely.distance(shapely.points(v),near) if not near.is_empty else np.full(len(v),9.); dd=np.where(np.isfinite(dd),dd,9.); h=np.where(dd<.07,12,np.maximum(3,12-4.5*dd)) if kind==1 else np.full(len(v),13.)
                        for r in[p.exterior,*p.interiors]:
                            c=np.asarray(r.coords)[:,:2]; m=(c[1:]+c[:-1])/2; l=np.hypot(*np.diff(c,axis=0).T); dm=shapely.distance(shapely.points(m),near) if not near.is_empty else np.full(len(m),9.); ed=[(np.abs(c[:-1,a]-e)<.02)&(np.abs(c[1:,a]-e)<.02) for a,e in((0,b[0]),(0,b[2]),(1,b[1]),(1,b[3]))]
                            ok=(dm<.07)&(l>.05)&~np.any(ed,0); K.append(np.column_stack([c[:-1],c[1:]])[ok])
                    elif kind==7: h[:]=3
                    V.append(np.column_stack([v,h,np.full(len(v),3 if kind==8 else kind)])); I.append(t+nv); nv+=len(v)
            for k,p in byc.get((iy,ix),[]): V.append(np.column_stack([p,np.zeros(len(p)),np.full(len(p),k)])); I.append(np.array([(0,a,a+1) for a in range(1,len(p)-1)],'u4').ravel()+nv); nv+=len(p)
            cells.append((np.vstack(V) if V else np.zeros((0,4)),np.concatenate(I) if I else np.zeros(0,'u4'),np.vstack(K) if K else np.zeros((0,4)),FN[fc==iy*n+ix]))
    hd=[];bl=[];c0=np.array([cx,cy])
    for v,i,k,f in cells:
        fq=np.column_stack([np.clip(np.round((f[:,:4]-[cx,cy,cx,cy])*Q),-32000,32000),f[:,4]]).astype('<i2')
        q=np.clip(np.round((v[:,:2]-c0)*Q),-32000,32000).astype('<i2'); hk=v[:,2:].round().astype('u1'); kk=np.clip(np.round((k-[cx,cy,cx,cy])*Q),-32000,32000).astype('<i2'); hd+=[len(v),len(i),len(k),len(f)]; bl.append((q,hk,i,kk,fq))
    cat=lambda j,t:np.concatenate([b[j].ravel() for b in bl]).astype(t).tobytes()
    return np.array(hd,'<u4').tobytes()+cat(2,'<u4')+cat(0,'<i2')+cat(3,'<i2')+cat(4,'<i2')+cat(1,'u1'),hd
