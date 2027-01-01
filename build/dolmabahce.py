"""Dolmabahce Palace, modelled one by one from its real outline and from photographs (used for looking only): Ceremonial Hall, Selamlik, Harem,
Treasury Gate, Gate of the Sultan, sea fence with its gates, clock tower and the gardens with their real lawns and ponds.
Plan positions and lengths are real; heights were read off photographs against the known lengths, so expect errors of about a metre. Ornament is in the style of the original, not a copy."""
import os,pickle,json,numpy as np,shapely
from shapely.geometry.polygon import orient
from common import *
import arch as A
from arch import *
O_=np.array([-33600.,4400.]); G0=2.3
ST=np.array([224,211,186.]); HL=np.array([204,190,163.]); WH=np.array([236,231,219.]); PK=np.array([208,156,142.]); RED=np.array([168,62,50.]); LD=np.array([140,147,152.]); PL=np.array([226,210,178.]); IR=np.array([238,238,234.])
NM={'hall':'Dolmabahçe Sarayı Muayede Salonu','sel':'Dolmabahçe Sarayı Selamlık Bölümü','har':'Dolmabahçe Sarayı Harem Bölümü','tre':'Dolmabahçe Sarayı Hazine Kapısı','sul':'Dolmabahçe Sarayı Saltanat Kapı','off':'Dolmabahçe Sarayı Hazine-i Hassa Dairesi','clk':'Dolmabahçe Saat Kulesi','mus':'Milli Saraylar Resim Müzesi;Resim Müzesi'}
SOLID={NM[k] for k in('hall','sel','har','off','clk','mus')}; OPEN={NM['tre'],NM['sul']}
def site():
    """Outlines and grounds from the map data, kept in one small file."""
    f=os.path.join(WORK,'dolma.pkl')
    if os.path.exists(f): return pickle.load(open(f,'rb'))
    L=lambda n:pickle.load(open(os.path.join(WORK,n+'.pkl'),'rb')); B=L('buildings'); d={}; one=lambda g:orient(max(shapely.get_parts(g),key=lambda q:q.area))
    for k,n in NM.items(): i=[j for j,q in enumerate(B['name']) if q==n][0]; d[k]=one(B['g'][i])
    lu=L('land_use'); d['park']=one([a['g'] for a in lu if a.get('name')=='Dolmabahçe Sarayı' and a['class']=='park'][0]); bx=d['park']
    d['lawn']=[a['g'] for a in lu if a['class']=='grass' and a['g'].geom_type in('Polygon','MultiPolygon') and bx.buffer(3).contains(a['g'].centroid) and a['g'].area<5000]
    w=L('water'); d['pond']=[one(a['g']) for a in w if a['class'] in('pond','water','basin') and a['g'].geom_type in('Polygon','MultiPolygon') and bx.contains(a['g'].centroid)]; d['sea']=shapely.union_all([shapely.intersection(shapely.make_valid(a['g']),shapely.box(-34200,3900,-33100,4800)) for a in w if a['subtype']=='ocean'])
    inf=L('infrastructure'); ln=lambda c:[shapely.get_coordinates(a['g'])[:,:2] for a in inf if a['class']==c and a['g'].geom_type=='LineString' and bx.buffer(4).contains(a['g'].centroid)]; d['fence']=ln('fence'); d['wall']=ln('wall')
    T=shapely.STRtree(B['g']); d['others']=[B['g'][i] for i in T.query(bx)]; pickle.dump(d,open(f,'wb')); return d
def flatten(Z):
    """The height data took the palace for a hill. Lay its grounds flat again, with a gentle way out to the street."""
    d=site(); P=d['park']; x0,y0,x1,y1=P.buffer(140).bounds; j0,j1=int((x0-X0)//G),int((x1-X0)//G)+2; i0,i1=int((Y1-y1)//G),int((Y1-y0)//G)+2; xx,yy=np.meshgrid(X0+np.arange(j0,j1)*G,Y1-np.arange(i0,i1)*G); q=shapely.points(xx,yy); ds=shapely.distance(P.buffer(5),q); se=shapely.distance(d['sea'],q)
    lim=np.where(ds<=0,G0-.25,G0+.05*ds+.45*np.maximum(ds-45,0)); z=np.array(Z[i0:i1,j0:j1]); z=np.minimum(z,lim); z=np.where((ds<=0)&(se>7.5),G0-.25,z); z=np.where((ds<=0)&(se<=7.5),-1.6,z); z=np.where((se<=0)&(ds<60),np.minimum(z,-2.2),z); Z[i0:i1,j0:j1]=z
def flat_heights():
    a,b=os.path.join(WORK,'z.npy'),os.path.join(WORK,'z_flat.npy')
    if not os.path.exists(b) or os.path.getmtime(b)<max(os.path.getmtime(a),os.path.getmtime(__file__)): Z=np.load(a); flatten(Z); np.save(b+'.tmp.npy',Z); os.replace(b+'.tmp.npy',b)
    return b
def stairs():
    f0=np.array([-7.3,-10.3])+O_; f1=np.array([51.9,12.3])+O_; u=(f1-f0)/np.hypot(*(f1-f0)); v=np.array([-u[1],u[0]]); return shapely.Polygon([f0-u*2-v*25,f1+u*2-v*25,f1+u*2,f0-u*2])
def paved():
    d=site(); return d['park'].difference(shapely.union_all([q.buffer(1.) for q in d['lawn']]+[d['sea']]))
def edges(m,p,g):
    c=np.asarray(p.exterior.coords)[:,:2]; return [F(m,a,b,g) for a,b in zip(c,c[1:]) if np.hypot(*(b-a))>.05]
def buried(f,others):
    q=shapely.Point(*(f.a+f.d*f.L/2+f.n*.7)); return any(o.contains(q) for o in others)
# ------------------------------------------------------------------ the two wings
Zs=(1.9,8.2,9.7,15.6,17.1,18.6)
def bays(L,pitch=2.25,end=.95,most=5):
    """Window centres in groups, and the piers between the groups."""
    a=L-2*end; n=int(a/pitch)
    if n<1: return [],([.45,L-.45] if L>3 else [])
    k=max(1,int(np.ceil(n/most))); pw=.9; n=int((a-(k-1)*pw)/pitch); n=max(n,k); per=[n//k+(1 if i<n%k else 0) for i in range(k)]; u=(a-(k-1)*pw)/n; x=end; c=[]; pr=[.45]
    for i,q in enumerate(per):
        c.append([x+(j+.5)*u for j in range(q)]); x+=q*u
        if i<k-1: pr.append(x+pw/2); x+=pw
    return c,pr+[L-.45]
def stone_side(f,col=ST,port=0,low=False):
    z1,z2,z3,z4,z5,z6=Zs; L=f.L; m=f.m
    f.rect(0,L,-3,z1,0,col*.95,RUST); f.run(0,L,[(0,z1-.25),(.18,z1-.18),(.22,z1),(0,z1+.08)],col)
    if L<2.2:
        for a,b in((z1,z2),(z3,z4)): f.rect(0,L,a,b,0,col,STONE)
        gr,pr=[],[]
    else: gr,pr=bays(L)
    if port:                                                   # colonnade in the middle, a tall arched window on either side
        pw=3.45; half=port*pw/2; c=L/2; A1=[(c+(i-(port-1)/2)*pw,2.0,z1+.05,z2-1.1,'a') for i in range(port)]; side=c-half
        fl=[c-half-2.0,c+half+2.0] if side>3.6 else []; ex=[]
        rest=max(0,c-half-3.9); gr=[]; n=int((rest-.6)/2.1)
        if n>0: u=(rest-.6)/n; gr=[[.6+(i+.5)*u for i in range(n)],[L-rest+(i+.5)*u for i in range(n)]]
        pr=[.45,L-.45]+([rest+.35,L-rest-.35] if n>0 else [])+([c-half-.35,c+half+.35])
        o1=A1+[(x,2.1,z1+.75,z2-1.0,'a') for x in fl]; o2=[(c+(i-(port-1)/2)*pw,2.0,z3+.25,z4-.9,'a') for i in range(port)]+[(x,2.1,z3+.3,z4-.9,'a') for x in fl]
    else: o1,o2=[],[]
    W=[x for q in gr for x in q]; kind='a' if low else 's'; o1+=[(x,1.25,z1+.8,z1+4.25,kind) for x in W]; o2+=[(x,1.25 if not low else 1.0,z3+.25,z3+(3.65 if not low else 2.6),'r') for x in W]
    if L>=2.2:
        f.wall(0,L,z1,z2,o1,col); f.wall(0,L,z3,z4,o2,col)
        if m.lod<2:
            for c_,w,a,b,k in o1+o2: f.around(c_,w,a,b,k,.22 if w<1.6 else .34,.09 if w<1.6 else .14,col*1.03); f.box(c_-w/2-.25,c_+w/2+.25,a-.16,a,0,.16,col) if a>z1+.3 else None
        for q in gr:
            a,b=q[0]-.9,q[-1]+.9; nu=max(1,round((b-a)/2.4)); f.fit(a,b,z1+4.75,z1+5.75,.05,col*1.02,SCROLL,nu); f.fit(a,b,z3+4.35,z3+5.35,.05,col*1.02,SCROLL if not low else PANEL,nu)
            for x in q: f.rect(x-.55,x+.55,.5,1.4,.02,(60,58,54),STONE); f.fit(x-.55,x+.55,.5,1.4,.05,WH,TREL) if m.lod<2 else None
        for s in pr:
            for a,b in((z1+.1,z2),(z3,z4)): pilaster(f,s,.62,a,b,.16,col,flute=False)
    entab(f,0,L,z2,z3,0,.5,col); entab(f,0,L,z4,z5,0,.95,col,pitch=.55); parapet(f,z5,z6,col,o=.35)
    for s in np.linspace(.4,L-.4,max(2,int(round(L/7.5))+1)) if L>5 else []: urn(m,f.P(s,0,.24)[:2],f.g+z6+.05,1.35,col)
    if port: portico(f,c,port,pw,col)
def portico(f,c,n,pw,col,d=3.1):
    z1,z2,z3,z4,z5,z6=Zs; m=f.m; w=n*pw/2; a,b=c-w-.35,c+w+.35; X=[c-w+i*pw for i in range(n+1)]
    f.box(a-.3,b+.3,-3,z1,0,d+.5,col*.97,RUST)                # platform and steps
    k=12 if m.lod==0 else 6 if m.lod==1 else 1
    for i in range(k): zt=z1*(1-(i+1)/(k+1)); f.box(c-w*.82,c+w*.82,-3 if i==k-1 else zt-.4,zt,d+.5,d+.5+(i+1)*.36*(12/k),WH,bot=False)
    for s in(-1,1): x=c+s*(w*.82+.5); f.box(x-.5,x+.5,-3,z1+.9,d+.5,d+4.4,col); urn(m,f.P(x,0,d+3.7)[:2],f.g+z1+.9,1.9,(86,92,86),STONE) if m.lod<2 else None
    for zlo,zhi,r,o in((z1,z2,.40,'i'),(z3,z4,.37,'c')):
        for x in X: column(f,x,d,zlo,zhi,r,col*1.04,flute=zlo<5)
        for x in(X[0],X[-1]): pilaster(f,x,.6,zlo,zhi,.2,col,flute=False)
    for zlo,zhi,p in((z2,z3,.4),(z4,z5,.8)):                  # entablatures carried by the columns, with returns to the wall
        ft=F(m,f.P(a,0,d+.42)[:2],f.P(b,0,d+.42)[:2],f.g); entab(ft,0,ft.L,zlo,zhi,0,p,col,ends=True); l=F(m,f.P(a,0,0)[:2],f.P(a,0,d+.42)[:2],f.g); r=F(m,f.P(b,0,d+.42)[:2],f.P(b,0,0)[:2],f.g)
        for q in(l,r):
            if q is l: q=F(m,f.P(a,0,0)[:2],f.P(a,0,d+.42)[:2],f.g); q.n=-f.d if (q.n@-f.d)<0 else q.n; q.N=V(*q.n,0)
            entab(q,0,q.L,zlo,zhi,0,p,col)
        f.box(a,b,zlo+.05,zhi-.02,0,d+.4,col,top=True)
    bl=F(m,f.P(X[0]+.3,0,d)[:2],f.P(X[-1]-.3,0,d)[:2],f.g)
    for i in range(n): balustrade(bl,i*pw+.1,(i+1)*pw-.7,z3,z3+1.05,0,col)
    pediment(f,a,b,z5,w*.40,d+.42,col,back=9.)
def pink_side(f):
    L=f.L; f.rect(0,L,-3,1.9,0,PK*.86,PLAST); f.run(0,L,[(0,1.8),(.14,1.85),(.14,2.05),(0,2.1)],WH); gr,pr=bays(L,2.3,.9,8); W=[x for q in gr for x in q]
    if L<2.2: f.rect(0,L,1.9,16,0,PK,PLAST)
    else:
        f.wall(0,L,1.9,7.4,[(x,1.2,2.9,5.9,'s') for x in W],PK,PLAST); f.wall(0,L,7.4,13.,[(x,1.2,8.6,11.8,'r') for x in W],PK,PLAST); f.wall(0,L,13.,16,[(x,1.15,13.7,14.9,'r') for x in W],PK,PLAST)
        if f.m.lod<2:
            for x in W: f.around(x,1.2,2.9,5.9,'s',.20,.07,WH); f.around(x,1.2,8.6,11.8,'r',.20,.07,WH); f.around(x,1.15,13.7,14.9,'r',.14,.05,WH); f.fit(x-.55,x+.55,.6,1.5,.04,WH,TREL)
        for s in pr: f.box(s-.35,s+.35,2.1,16,0,.12,WH*.97,PLAST)
    f.run(0,L,[(0,7.2),(.16,7.3),(.2,7.55),(0,7.65)],WH); f.run(0,L,[(0,15.9),(.15,16),(.2,16.3),(.7,16.5),(.75,16.8),(0,16.9)],WH)
def selamlik(m,K,s):
    d=site(); p=d['sel']; oth=[d['hall']]; E=edges(m,p,G0); big={}
    for f in E:
        if buried(f,oth): f.rect(0,f.L,0,Zs[4],0,ST,STONE); continue
        mid=f.a+f.d*f.L/2-O_; port=0
        if f.L>20 and f.n[1]<-.5: port=3
        if 12<f.L<16 and f.n[0]<-.5 and mid[1]<-32: port=3
        stone_side(f,port=port)
    hiproof(m,p.buffer(-.6,join_style=2),G0+Zs[4]+.25,.26,LD,3.6); q=p.representative_point(); c=p.centroid
    lathe(m,(c.x+6,c.y+4),G0+19.2,[(9,0),(9.1,1.2),(8.6,1.5),(7.2,3.6),(4.6,5.2),(1.5,6.0),(.02,6.1)],(150,160,170),LEAD,32,nu=14)
def harem(m,K,s):
    d=site(); p=d['har']; oth=[d['hall']]; E=edges(m,p,G0)
    for f in E:
        if buried(f,oth): f.rect(0,f.L,0,Zs[4],0,ST,STONE); continue
        mid=f.a+f.d*f.L/2-O_; out=f.n@np.array([.357,-.934]); sea=out>.3 and mid[1]<.364*mid[0]+12 or abs(out)<.5 and mid[1]<.364*mid[0]+4
        if sea: stone_side(f,port=5 if f.L>26 else 0)
        else: pink_side(f)
    hiproof(m,p.buffer(.3,join_style=2),G0+Zs[4]-.1,.26,LD,4.2)
# ------------------------------------------------------------------ Ceremonial Hall
def order(f,s,lv,free,col):
    """Pair of columns or pilasters with the broken-out blocks above, for one storey."""
    z0,z1,z2,z3=lv; w=.92
    for x in(s-w,s+w):
        if free: column(f,x,1.05,z0,z1,.60,col*1.02,ped=.0); pilaster(f,x,.95,z0,z1,.16,col,flute=False)
        else: pilaster(f,x,1.05,z0,z1,.34,col)
    o=1.85 if free else .62; a,b=s-w-.85,s+w+.85; f.box(a,b,z1,z1+(z2-z1)*.62,0,o,col); ft=F(f.m,f.P(a,0,o)[:2],f.P(b,0,o)[:2],f.g); ft.fit(0,ft.L/2-.1,z1+(z2-z1)*.20,z1+(z2-z1)*.58,.03,col,PANEL); ft.fit(ft.L/2+.1,ft.L,z1+(z2-z1)*.20,z1+(z2-z1)*.58,.03,col,PANEL)
    zb=z1+(z2-z1)*.60; pr=[(x,z) for x,z in CORN(zb,z2-zb,.95)]; ft.run(-.0,ft.L,pr,col,caps=True); ft.blocks(0,ft.L,.6,.26,zb+(z2-zb)*.18,zb+(z2-zb)*.44,.2,.78,col)
    for q,sd in((F(f.m,f.P(a,0,0)[:2],f.P(a,0,o)[:2],f.g),-1),(F(f.m,f.P(b,0,0)[:2],f.P(b,0,o)[:2],f.g),1)): q.n=f.d*sd; q.N=V(*q.n,0); q.run(0,q.L,pr,col,caps=False)
    f.box(a,b,z2,z3,0,o+.1,col)
H0=2.3; L1=(H0+.5,13.5,16.3,17.4); L2=(17.4,26.6,31.6,31.7); PT=34.8
def hall_side(f,piers,free,col=HL,doors=True):
    m=f.m; L=f.L; f.rect(0,L,-3,H0,0,col*.95,RUST); f.run(0,L,[(0,H0-.2),(.25,H0-.1),(.25,H0+.45),(0,H0+.5)],col); cs=[(a+b)/2 for a,b in zip(piers,piers[1:])]; wd=[b-a-3.5 for a,b in zip(piers,piers[1:])]
    lo=[(c,3.0,H0+.15,10.5,'a') for c in cs]; up=[(c+e,1.35,19.3,24.8,'a') for c in cs for e in(-.88,.88)]
    f.wall(0,L,H0,L1[1],lo,col,depth=.8); f.wall(0,L,L1[3]-.2,L2[1],up,col,depth=.6)
    for c,w in zip(cs,wd):
        h=min(w/2-.1,2.75)
        if m.lod<2:
            f.around(c,3.0,H0+.15,10.5,'a',.75,.28,col*1.03); f.around(c,4.5,8.9,11.25,'a',.14,.12,col)
            for e in(-1.95,1.95): column(f,c+e,.30,H0+.5,8.9,.24,col*1.05,flute=False); f.box(c+e-.5,c+e+.5,8.9,9.35,0,.62,col)
            medallion(f,c,10.75,.55,.25,col*1.05,LEAF)
            f.fit(c-h,c+h,11.75,13.15,.10,col*1.03,SCROLL,2); f.sweep([(c-h,11.7),(c+h,11.7),(c+h,13.2),(c-h,13.2),(c-h,11.7)][::-1],.12,.08,col)
            # upper window: frame, middle shaft, apron with carving, curved pediment holding a shield, rosettes
            f.box(c-2.3,c+2.3,17.5,19.05,0,.42,col); f.fit(c-2.1,c+2.1,17.75,18.85,.45,col*1.04,SCROLL,2); f.run(c-2.4,c+2.4,[(.42,19.0),(.60,19.08),(.60,19.25),(0,19.3)],col)
            for e in(-.88,.88): f.around(c+e,1.35,19.3,24.8,'a',.22,.14,col*1.03)
            for e in(-1.95,0,1.95): column(f,c+e,.26,19.3,23.9 if e==0 else 25.3,.19,col*1.05,flute=False)
            entab(f,c-2.35,c+2.35,25.3,26.25,.05,.45,col,ends=True); t=np.linspace(-1,1,13 if m.lod==0 else 7); arc=[(c+2.5*x,26.3+1.25*(1-x*x)) for x in t]; f.sweep(arc,.32,.5,col)
            for (xa,za),(xb,zb) in zip(arc,arc[1:]): f.m.quad(f.P(xa,26.25,.12),f.P(xb,26.25,.12),f.P(xb,zb,.12),f.P(xa,za,.12),col,STONE,None,f.N)
            medallion(f,c,27.2,.72,.30,col*1.06,LEAF,.5); f.fit(c-1.9,c+1.9,26.4,28.3,.34,col*1.05,PANEL)
            for e in(-1,1): f.fit(c+e*(h-.45)-.55,c+e*(h-.45)+.55,28.0,29.1,.08,col*1.04,ROSE)
        # walls and friezes between the piers
        f.rect(c-w/2-1.8,c+w/2+1.8,L2[1],L2[2],0,col,STONE); f.fit(c-w/2,c+w/2,28.9,30.0,.06,col*1.03,EGG,2)
    entab(f,0,L,L1[1],L1[2],0,.8,col,frac=(.20,.62)); f.rect(0,L,L1[2],L1[3],.05,col,STONE); zb=30.0; f.run(0,L,CORN(zb,1.6,1.0),col); f.blocks(0,L,.62,.27,zb+.28,zb+.72,.2,.8,col)
    for i,s in enumerate(piers): order(f,s,L1,i in free,col); order(f,s,L2,i in free,col); o=1.5 if i in free else .5; f.box(s-1.45,s+1.45,31.6,PT+.25,-.9,o,col); f.fit(s-1.1,s+1.1,32.2,34.3,o+.03,col,PANEL); f.run(s-1.55,s+1.55,[(o,PT),(o+.2,PT+.15),(o+.2,PT+.35),(-.9,PT+.4)],col); trophy(f,s,(o-.6)/2,PT+.35,3.1,2.7,col*1.06)
    for a,b in zip(piers,piers[1:]): f.box(a+1.45,b-1.45,31.6,32.0,-.3,.1,col); f.fit(a+1.45,b-1.45,32.0,34.35,-.1,col*1.05,LATT,max(1,round((b-a-2.9)/2.35))); f.box(a+1.45,b-1.45,34.35,34.8,-.35,.15,col)
def hall(m,K,s):
    d=site(); f0=np.array([-7.3,-10.3])+O_; f1=np.array([51.9,12.3])+O_; u=(f1-f0)/np.hypot(*(f1-f0)); W=float(np.hypot(*(f1-f0))); v=np.array([-u[1],u[0]]); Q=lambda x,y:f0+u*x+v*y; D=14.; col=HL
    pr=np.array([2.0,11.0,19.7,27.9,35.5,43.7,52.4,61.4])*W/63.4; f=F(m,Q(0,0),Q(W,0),G0); hall_side(f,pr,{2,3,4,5})
    for a,b in((Q(W,0),Q(W,D)),(Q(0,D),Q(0,0))): hall_side(F(m,a,b,G0),[1.75,D-1.75],set())
    fb=F(m,Q(W,D),Q(0,D),G0); fb.rect(0,W,0,PT-.4,0,col,STONE)
    capoly(m,shapely.Polygon([Q(0,0),Q(W,0),Q(W,D),Q(0,D)]),G0+32.4,LD,LEAD)
    # the domed hall itself, behind: plain piers and great lunette windows
    hw=23.; c=W/2; yb=D+41.; R=[Q(c-hw,D),Q(c+hw,D),Q(c+hw,yb),Q(c-hw,yb)]; zt=30.5; PC=np.array([214,200,172.])
    for a,b in((R[1],R[2]),(R[2],R[3]),(R[3],R[0])):
        g=F(m,a,b,G0); n=5; pw=g.L/n; g.rect(0,g.L,-3,2,0,PC*.9,RUST); g.wall(0,g.L,2,15.5,[((i+.5)*pw,2.2,4.2,10.5,'a') for i in range(n)],PC,PLAST); g.wall(0,g.L,15.5,zt-2,[((i+.5)*pw,pw*.56,19.,19.+pw*.56*.5+2.4,'a') for i in range(n)],PC,PLAST,depth=.7); g.rect(0,g.L,zt-2,zt,0,PC,STONE)
        if m.lod<2:
            for i in range(n): g.around((i+.5)*pw,pw*.56,19.,19.+pw*.28+2.4,'a',.5,.2,WH*.95); g.around((i+.5)*pw,2.2,4.2,10.5,'a',.3,.12,WH*.95)
        for i in range(n+1): x=min(max(i*pw,.9),g.L-.9); g.box(x-.9,x+.9,0,zt-2,0,.55,PC,PLAST)
        g.run(0,g.L,[(0,15.2),(.3,15.4),(.45,15.8),(0,16)],WH*.95); g.run(0,g.L,CORN(zt-1.6,1.6,1.1),WH*.95); g.blocks(0,g.L,.8,.3,zt-1.3,zt-.9,.2,.85,WH*.95)
    e=.9; B=[c-hw-e,c+hw+e]; base=[Q(B[0],3.5),Q(B[1],3.5),Q(B[1],yb+e),Q(B[0],yb+e)]; top=[Q(c-3.2,(D+yb)/2-5.6),Q(c+3.2,(D+yb)/2-5.6),Q(c+3.2,(D+yb)/2+.8),Q(c-3.2,(D+yb)/2+.8)]; zz=(zt+2.1,41.)
    for i in range(4): j=(i+1)%4; m.quad([*base[i],G0+zz[0]],[*base[j],G0+zz[0]],[*top[j],G0+zz[1]],[*top[i],G0+zz[1]],(168,176,182),LEAD); m.quad([*base[i],G0+zt-.1],[*base[j],G0+zt-.1],[*base[j],G0+zz[0]],[*base[i],G0+zz[0]],LD,STONE) if i else None
    m.quad(*[[*q,G0+zz[1]] for q in top],(160,168,176),LEAD,n=V(0,0,1)); t=Q(c,(D+yb)/2-2.4); lathe(m,t,G0+41,[(2.2,0),(2.2,1.1),(1.2,1.6),(.14,1.8),(.10,10.5),(.02,10.6)],(120,126,130),STONE,8)
    # lower links to the two wings
    rest=d['hall'].difference(shapely.union_all([shapely.Polygon([Q(-.05,-25),Q(W+.05,-25),Q(W+.05,D+.05),Q(-.05,D+.05)]),shapely.Polygon(R).buffer(.3)])).buffer(-.3).buffer(.3,join_style=2); oth=[d['sel'],d['har'],shapely.Polygon([Q(0,0),Q(W,0),Q(W,D),Q(0,D)]),shapely.Polygon(R)]
    for q in shapely.get_parts(rest):
        if q.geom_type!='Polygon' or q.area<25: continue
        q=orient(q.simplify(.25))
        for g in edges(m,q,G0):
            if buried(g,oth): g.rect(0,g.L,0,Zs[4],0,ST,STONE)
            else: stone_side(g,low=g.L>4)
        capoly(m,q.buffer(-.2),G0+Zs[4]+.2,LD,LEAD)
    # ceremonial stairs in three flights between stone piers
    sw=27.; x0=c-sw/2; f.box(x0,x0+sw,-3,H0,0,3.4,WH*.93); k=14 if m.lod==0 else 7 if m.lod==1 else 2
    for i in range(k):
        zt_=H0*(1-(i+1)/(k+1)); o=3.4+(i+1)*5.0/k; n=12 if m.lod==0 else 6; xs=np.linspace(x0+.4,x0+sw-.4,n+1); bow=lambda x:o+1.5*(i+1)/k*np.cos((x-c)/sw*np.pi)
        for xa,xb in zip(xs,xs[1:]):
            a_,b_=bow(xa),bow(xb); f.m.quad(f.P(xa,-1 if i==k-1 else zt_-.35,a_),f.P(xb,-1 if i==k-1 else zt_-.35,b_),f.P(xb,zt_,b_),f.P(xa,zt_,a_),WH*.9,STONE,None,f.N); f.m.quad(f.P(xa,zt_,a_),f.P(xb,zt_,b_),f.P(xb,zt_,3.2),f.P(xa,zt_,3.2),WH,STONE,None,V(0,0,1))
    for x in(x0-.3,x0+sw/3,x0+2*sw/3,x0+sw+.3): f.box(x-.95,x+.95,-3,H0+1.0,2.6,9.2,col); ff=F(m,f.P(x-.95,0,9.2)[:2],f.P(x+.95,0,9.2)[:2],G0); ff.fit(.15,1.75,.9,2.6,.03,col,ROSE); f.run(x-1.05,x+1.05,[(9.2,H0+.9),(9.4,H0+1.0),(9.4,H0+1.2),(2.5,H0+1.25)],col); lathe(m,f.P(x,0,7.6)[:2],G0+H0+1.2,[(.55,0),(.55,.3),(.2,.5),(.24,.8),(.72,1.3),(.82,1.8),(.95,2.2),(.7,2.2)],(64,72,66),LEAF,12)
# ------------------------------------------------------------------ gates, fence, clock tower
def gate(m,c,u,L,dp,hw,ha,h1,h2,col,g,rich=True,wing=None):
    """Triumphal gate: an arched passage between paired columns under a carved attic. c centre, u along the front, seen from the side -n."""
    v=np.array([-u[1],u[0]]); a=c-u*L/2-v*dp/2; f=F(m,a,a+u*L,g); b=F(m,a+u*L+v*dp,a+v*dp,g); cs=L/2
    for q in(f,b):
        q.wall(0,L,-1,h1,[(cs,hw,-1,ha,'a')],col,win=None,depth=dp/2+.01); q.around(cs,hw,0,ha,'a',.75,.35,col*1.04); medallion(q,cs,ha+.35,.6,.45,col*1.06,LEAF); q.rect(0,L,-1,.9,.25,col*.95,RUST) if False else None
        xs=[x for x in(cs-hw/2-1.5,cs+hw/2+1.5,.9+1.3,L-.9-1.3,.9,L-.9)]
        for x in xs: column(q,x,1.0,0,h1*.80,.46,col*1.04,ped=1.1)
        for x0,x1 in((2.9,cs-hw/2-2.2),(cs+hw/2+2.2,L-2.9)):
            if x1-x0>1.2: q.around((x0+x1)/2,x1-x0-.5,1.6,h1*.55,'a',.25,.14,col); q.fit(x0,x1,h1*.58,h1*.76,.08,col*1.05,PANEL); q.fit(x0+.2,x1-.2,2.2,h1*.40,.06,col*1.04,PANEL)
        q.fit(cs-hw/2-.6,cs+hw/2+.6,ha+.9,h1*.79,.12,col*1.03,SCROLL,2); ft=F(m,q.P(0,0,1.55)[:2],q.P(L,0,1.55)[:2],g); q.box(0,L,h1*.80,h1,0,1.55,col); entab(ft,0,L,h1*.80,h1,0,.8,col,ends=True)
        if rich:
            q.box(0,L,h1,h1+.5,-dp/2,1.3,col); q.fit(.4,L-.4,h1+.5,h1+(h2-h1)*.45,.8,col*1.04,LATT,max(2,round(L/2))); q.box(0,L,h1+(h2-h1)*.45,h1+(h2-h1)*.52,.55,1.1,col)
            for x in(.9,3.,L-3.,L-.9): q.box(x-.75,x+.75,h1,h1+(h2-h1)*.60,-.4,1.2,col); q.fit(x-.6,x+.6,h1+.6,h1+(h2-h1)*.55,1.23,col,PANEL); trophy(q,x,.4,h1+(h2-h1)*.60,(h2-h1)*.45,1.6,col*1.05)
            w=hw*.95; q.box(cs-w,cs+w,h1,h2*.97,-.4,1.1,col); q.fit(cs-w*.9,cs+w*.9,h1+.4,h2*.95,1.13,col*1.05,PANEL); medallion(q,cs,(h1+h2)/2+.2,1.0,1.15,(90,120,96),GOLD,.3); q.run(cs-w-.3,cs+w+.3,[(1.1,h2*.95),(1.6,h2*.98),(1.6,h2+.1),(.2,h2+.2)],col); [trophy(q,cs+e*w*.8,.4,h2+.1,1.7,1.3,col*1.05) for e in(-1,0,1)]
        else: q.run(0,L,[(1.3,h1),(1.9,h1+.3),(1.9,h1+.5),(-.2,h1+.6)],col)
    for x,nn in((0,-u),(L,u)):
        q=F(m,*((a+v*dp,a) if x==0 else (a+u*L,a+u*L+v*dp)),g); q.rect(0,dp,-1,h1,0,col,STONE); q.run(0,dp,CORN(h1*.9,h1*.1,.7),col)
    capoly(m,shapely.Polygon([a,a+u*L,a+u*L+v*dp,a+v*dp]),g+h1+.3,LD,LEAD)
    for s in(-1,1): p0=c+u*s*hw/2; p1=p0-u*s*hw*.20+v*hw*.45; fl=F(m,p0,p1,g); fl.fit(0,fl.L,.1,ha*.62,0,IR,LACE); fl.fit(0,fl.L,ha*.62,ha*.9,0,IR,LACE)
def pier(m,p,g,h,w,col,u):
    f=F(m,p-u*w/2-np.array([u[1],-u[0]])*-w/2,p+u*w/2-np.array([u[1],-u[0]])*-w/2,g); f.box(0,w,-.6,.7,-w-.12,.12,col); f.box(0,w,.7,h-.5,-w,0,col); f.fit(w*.16,w*.84,1.,h-.8,.02,col,PANEL) if m.lod<2 else None; f.run(-.1,w+.1,[(0,h-.5),(.16,h-.35),(.16,h-.1),(-w-.1,h)],col); f.box(-.1,w+.1,h-.5,h-.1,-w-.16,0,col); urn(m,p,g+h-.05,h*.46,col,LEAF if m.lod==0 else STONE,10)
def gates(m,K,s):
    d=site(); r=d['tre'].minimum_rotated_rectangle; c=np.array(d['tre'].centroid.coords[0]); q=np.asarray(orient(r).exterior.coords)[:4,:2]; e=[q[1]-q[0],q[2]-q[1]]; l=max(e,key=lambda v:np.hypot(*v)); u=l/np.hypot(*l); u=u if u[1]<0 else -u      # front looks west
    gate(m,c,u,19.,7.2,5.2,9.6,13.2,18.8,WH*.95,G0)
    c=np.array(d['sul'].centroid.coords[0]); q=np.asarray(orient(d['sul'].minimum_rotated_rectangle).exterior.coords)[:4,:2]; e=[q[1]-q[0],q[2]-q[1]]; l=max(e,key=lambda v:np.hypot(*v)); u=l/np.hypot(*l); u=u if u[0]<0 else -u
    gate(m,c,u,19.,4.4,5.,9.4,13.,18.6,ST*.98,G0)
    # garden and street walls: pale stone outside, red inside
    cen=np.array([-33640,4470.])
    for w in d['wall']:
        w=w if shapely.LinearRing(np.vstack([w,cen])).is_ccw else w[::-1]
        for a,b in zip(w,w[1:]):
            L=np.hypot(*(b-a))
            if L<.6 or d['tre'].buffer(1).contains(shapely.Point((a+b)/2)) or d['sul'].buffer(1).contains(shapely.Point((a+b)/2)): continue
            f=F(m,a,b,G0); h=6.2; f.box(0,L,-1,h,-.35,.35,ST*.96,STONE); i=F(m,b,a,G0); i.rect(0,L,-.5,h-.3,.37,RED,PLAST); f.run(0,L,[(.35,h-.4),(.6,h-.1),(.6,h+.15),(-.6,h+.3)],ST); n=max(1,round(L/6.5))
            for k in range(n): f.fit((k+.25)*L/n,(k+.75)*L/n,1.6,4.4,.37,ST,PANEL); pilaster(f,min(max(k*L/n,.4),L-.4),.6,.3,h-.4,.14,ST,o=.35,flute=False)
def fence(m,K,s):
    """Stone piers with urns and hanging curves of white ironwork along the quay, with the sea gates."""
    d=site(); w=max(d['fence'],key=lambda q:np.hypot(*(q[-1]-q[0]))); w=w if w[0][0]<w[-1][0] else w[::-1]; ln=shapely.LineString(w); L=ln.length; P=lambda s:np.array(ln.interpolate(s).coords[0]); hc=np.array([22.3,1.])+O_; sc=ln.project(shapely.Point(hc)); ga=sorted([sc,sc-62,sc+62,sc-170,sc+118]); ga=[q for q in ga if 8<q<L-8]
    st=[0.]; 
    for q in ga+[None]:
        e=(q-3.1) if q else L; a=st[-1]; n=max(1,round((e-a)/7.4)); st+=[a+(e-a)*(k+1)/n for k in range(n)]
        if q: st.append(q+3.1)
    for a,b in zip(st,st[1:]):
        A_,B_=P(a),P(b); u=(B_-A_)/np.hypot(*(B_-A_)); f=F(m,A_,B_,G0); isg=any(abs((a+b)/2-q)<.1 for q in ga); pier(m,A_,G0,3.5,1.05,WH*.97,u)
        if isg:
            for x in(.75,f.L-.75): c=f.P(x,0,0)[:2]; pier(m,c,G0,5.6,1.15,WH,u); [column(f,x+e,.75,0,5.,.2,WH,flute=True) for e in(-.3,.3)]
            f.box(1.1,f.L-1.1,5.0,5.5,-.3,.3,WH); f.fit(1.3,f.L-1.3,5.5,7.0,0,WH,LACE); medallion(f,f.L/2,6.4,.7,0,WH*1.02,LEAF); hf=(f.L-2.6)/2
            for x0 in(1.3,1.3+hf): f.fit(x0,x0+hf,.1,2.6,0,IR,LACE); f.fit(x0,x0+hf,2.6,5.0,0,IR,LACE)
        else: f.box(.4,f.L-.4,-.6,.75,-.22,.22,WH*.95); f.fit(.5,f.L-.5,.75,3.0,0,IR,SPEAR)
    pier(m,P(L),G0,3.5,1.05,WH*.97,u)
def clock(m,K,s):
    d=site(); q=np.asarray(orient(d['clk'].minimum_rotated_rectangle).exterior.coords)[:4,:2]; c=q.mean(0); u=(q[1]-q[0])/np.hypot(*(q[1]-q[0])); v=np.array([-u[1],u[0]]); col=ST*.94; g=s['g']
    tier=[(4.3,0,7.6),(3.55,8.6,14.4),(2.9,15.4,20.2),(2.75,21.3,25.6)]
    for i in range(4): a=c-u*6.-v*6.; 
    for hw,z0,z1 in((5.6,-2,.35),(5.1,.35,.75)): 
        for k in range(4): e=[(-1,-1),(1,-1),(1,1),(-1,1)]; A_=c+(u*e[k][0]+v*e[k][1])*hw; B_=c+(u*e[(k+1)%4][0]+v*e[(k+1)%4][1])*hw; F(m,A_,B_,g).rect(0,2*hw,z0,z1,0,col,STONE)
        capoly(m,shapely.Polygon([c+(u*x+v*y)*hw for x,y in((-1,-1),(1,-1),(1,1),(-1,1))]),g+z1,col,PAVE)
    for t,(hw,z0,z1) in enumerate(tier):
        zn=tier[t+1][1] if t<3 else 26.6
        for k in range(4):
            e=[(-1,-1),(1,-1),(1,1),(-1,1)]; A_=c+(u*e[k][0]+v*e[k][1])*hw; B_=c+(u*e[(k+1)%4][0]+v*e[(k+1)%4][1])*hw; f=F(m,A_,B_,g); L=f.L; z=z0 if t else .7; x=L/2
            if t==0: f.wall(0,L,z,z1,[(x,2.3,z,z+5.2,'a')],col,win=DOOR); f.around(x,2.3,z,z+5.2,'a',.35,.16,col); f.fit(x-.55,x+.55,z+3.55,z+4.65,.02,WH,CLOCK); [column(f,x+e_,.55,z,z1,.30,col*1.05,ped=.8) for e_ in(-3.2,-2.3,2.3,3.2)]
            if t==1: f.wall(0,L,z,z1,[(x,1.7,z+.9,z+4.3,'a')],col); f.around(x,1.7,z+.9,z+4.3,'a',.3,.14,col); [column(f,x+e_,.42,z,z1,.24,col*1.05,ped=.5) for e_ in(-2.75,-2.0,2.0,2.75)]; f.fit(x-.9,x+.9,z-.9,z+.7,.55,col*1.05,PANEL); medallion(f,x,z+.0,.7,.5,col*1.05,LEAF)
            if t==2: f.wall(0,L,z,z1,[(x,1.3,z+.9,z+3.6,'r')],col); f.around(x,1.3,z+.9,z+3.6,'r',.28,.14,col); [pilaster(f,e_,.6,z,z1,.16,col) for e_ in(.5,L-.5)]; f.fit(x-.9,x+.9,z-.9,z+.5,.4,col*1.05,PANEL)
            if t==3: f.rect(0,L,z,z1,0,col,STONE); f.fit(x-1.05,x+1.05,z+1.5,z+3.6,.10,WH*1.05,CLOCK); medallion(f,x,z+2.55,1.28,-.28,col*1.04,STONE,.9) if False else f.sweep([(x+1.05*np.cos(a_),z+2.55+1.05*np.sin(a_)) for a_ in np.linspace(np.pi*2,0,25 if m.lod==0 else 13)],.24,.16,col); [pilaster(f,e_,.55,z,z1,.16,col) for e_ in(.5,L-.5)]
            entab(f,0,L,z1,zn-.15 if t<3 else zn,.0,.75-.1*t if t!=2 else .9,col,pitch=.5); [trophy(f,e_,-.1,zn-.1,1.5 if t<2 else .9,1.3-.2*t,col*1.05) for e_ in(.5,) if t!=2]
            if t==2: b_=F(m,f.P(-.6,0,.6)[:2],f.P(L+.6,0,.6)[:2],g); balustrade(b_,0,b_.L,zn-.1,zn+.95,0,col)
            if t==3: f.fit(x-1.4,x+1.4,zn,zn+1.1,.1,col*1.05,PANEL)
        capoly(m,shapely.Polygon([c+(u*x+v*y)*(hw+.5) for x,y in((-1,-1),(1,-1),(1,1),(-1,1))]),g+zn-.15,col,STONE)
    lathe(m,c,g+26.5,[(2.5,0),(2.3,.6),(1.7,1.1),(1.8,1.5),(1.5,2.0),(.7,2.3),(.12,2.5),(.08,4.6),(.02,4.7)],col,LEAF,12); [m.quad([*(c+w_*-.9),g+29.9],[*(c+w_*.9),g+29.9],[*(c+w_*.9),g+30.],[*(c+w_*-.9),g+30.],(40,40,40),IRON) for w_ in(u,v)]
def offices(m,K,s):
    """Treasury office and the former Crown Prince's apartment: two plain storeys under a hipped roof."""
    d=site()
    for k,h,ch in(('off',12.2,0),('mus',13.4,8)):
        p=d[k]; g=s['g']
        for f in edges(m,p,g):
            L=f.L; gr,pr=bays(L,2.5,1.,9); W=[x for q in gr for x in q]; zf=h*.52; f.rect(0,L,-3,1.1,0,PL*.92,RUST)
            if L<2.4: f.rect(0,L,1.1,h,0,PL,PLAST)
            else:
                mid=L>11 and f.n[1]<-.5; arch_=lambda x:mid and abs(x-L/2)<3.9; f.wall(0,L,1.1,zf,[(x,1.5 if arch_(x) else 1.2,2.1 if not arch_(x) else 1.2,zf-1.1,'a' if arch_(x) else 'r') for x in W],PL,PLAST); f.wall(0,L,zf,h,[(x,1.5 if arch_(x) else 1.2,zf+1.2,h-1.4,'a' if arch_(x) else 'r') for x in W],PL,PLAST)
                if m.lod<2:
                    for x in W: w=1.5 if arch_(x) else 1.2; kk='a' if arch_(x) else 'r'; f.around(x,w,2.1 if not arch_(x) else 1.2,zf-1.1,kk,.18,.08,WH); f.around(x,w,zf+1.2,h-1.4,kk,.18,.08,WH)
                for x in pr: pilaster(f,x,.6,1.1,h-.2,.12,WH,flute=False)
            f.run(0,L,[(0,zf-.2),(.16,zf-.1),(.2,zf+.2),(0,zf+.3)],WH); f.run(0,L,CORN(h-.8,1.0,.8),WH); f.blocks(0,L,.6,.25,h-.62,h-.36,.15,.66,WH)
        hiproof(m,p.buffer(.7,join_style=2),g+h+.15,.34,(150,146,140),4.5)
        if ch:
            c=np.array(p.centroid.coords[0]); q=np.asarray(orient(p.minimum_rotated_rectangle).exterior.coords)[:4,:2]; l=max((q[1]-q[0],q[2]-q[1]),key=lambda v:np.hypot(*v))
            for t in np.linspace(-.42,.42,ch): o=c+l*t; f=F(m,o-np.array([.5,.35]),o+np.array([.5,-.35]),g); f.box(0,1.,h+1,h+6.3,-.8,0,PL,PLAST)
def grounds(m,K,s):
    """Gravel walks, the real lawns with low hedges, ponds with their fountains, lamp posts, and the marble quay."""
    d=site(); P=d['park']; sea=d['sea']; z=G0; b=[q.buffer(.2) for q in d['others']]+[d[k] for k in NM]; pd=[q for q in d['pond'] if q.area>30]; lawn=shapely.union_all([q.buffer(0) for q in d['lawn']]).difference(shapely.union_all(pd+b)); lawn=lawn.intersection(P)
    wl=shapely.union_all([shapely.LineString(w).buffer(.3) for w in d['wall']]); free=P.difference(shapely.union_all([sea,lawn]+pd)); grid=[shapely.box(x,y,x+32,y+32) for x in np.arange(P.bounds[0],P.bounds[2],32) for y in np.arange(P.bounds[1],P.bounds[3],32)]
    for g in grid:
        q=shapely.intersection(free,g); w=shapely.intersection(lawn,g)
        if not q.is_empty: capoly(m,q,z,(172,162,143),GRAVEL)
        if not w.is_empty: capoly(m,w,z+.07,(96,118,52),GRASS)
    if m.lod<2:
        for q in shapely.get_parts(lawn):
            if q.geom_type!='Polygon' or q.area<25: continue
            o=q.simplify(.35); i=o.buffer(-.45); ring=shapely.difference(o.buffer(-.05),i); capoly(m,ring,z+.5,(52,78,34),HEDGE)
            for r_ in (o.buffer(-.05),i):
                for r in shapely.get_parts(r_):
                    if r.geom_type!='Polygon' or r.is_empty: continue
                    e=np.asarray(orient(r).exterior.coords)[:,:2]
                    for a_,b_ in zip(e,e[1:]):
                        if np.hypot(*(b_-a_))>.15: f=F(m,*((a_,b_) if r_ is not i else (b_,a_)),z); f.rect(0,f.L,0,.5,0,(48,72,32),HEDGE)
    for q in pd:
        capoly(m,q.buffer(-.1),z-.02,(20,50,44),WATER); rim=shapely.difference(q.buffer(.55),q); capoly(m,rim,z+.38,WH,PAVE)
        for r,o_ in((q.buffer(.55),0),(q,1)):
            e=np.asarray(orient(r.simplify(.1)).exterior.coords)[:,:2]
            for a_,b_ in zip(e,e[1:]): f=F(m,*((a_,b_) if not o_ else (b_,a_)),z); f.rect(0,f.L,-.3,.38,0,WH*.95,STONE)
        c=np.array(q.centroid.coords[0]); k=min(1.5,np.sqrt(q.area)/13); lathe(m,c,z-.3,[(x*k,y*k) for x,y in((1.3,0),(1.1,.6),(.6,1.1),(.5,1.5),(.34,1.8),(.30,2.4),(.5,2.7),(1.5,3.1),(1.62,3.3),(1.2,3.3),(.3,3.25),(.18,3.9),(.3,4.1),(.85,4.4),(.9,4.5),(.2,4.5),(.12,5.2),(.02,5.5))],WH,LEAF,14)
    # lamps along the walks
    rg=np.random.default_rng(3); ed=shapely.get_parts(lawn); n=0
    for q in ed:
        if q.geom_type!='Polygon' or q.area<400: continue
        r=q.exterior
        for t in np.arange(6,r.length,26):
            c=np.array(r.interpolate(t).coords[0]); 
            if n>70: break
            n+=1; lathe(m,c,z,[(.34,0),(.34,.3),(.2,.45),(.24,.9),(.09,1.1),(.06,3.0),(.13,3.1),(.05,3.3),(.16,3.5),(.24,3.95),(.20,4.0),(.03,4.35)],IR,STONE,8)
    # quay: coping and wall down into the water
    l=shapely.intersection(sea.boundary,P.buffer(14)); 
    for q in shapely.get_parts(shapely.line_merge(l) if l.geom_type!='LineString' else l):
        if q.geom_type!='LineString' or q.length<12: continue
        c=shapely.get_coordinates(shapely.segmentize(q,20))[:,:2]; mid=q.interpolate(.5,normalized=True); k=len(c)//2; e=c[k]-c[k-1]; nn=np.array([e[1],-e[0]])/np.hypot(*e); c=c if sea.buffer(.01).contains(shapely.Point(*((c[k]+c[k-1])/2+nn*1.5))) else c[::-1]
        for a_,b_ in zip(c,c[1:]): f=F(m,a_,b_,z); f.rect(0,f.L,-7,-.35,.0,(150,144,130),RUST); f.box(0,f.L,-.35,.10,-1.3,.25,(206,200,186),STONE); f.rect(0,0,0,0,0,WH,STONE); m.quad(f.P(0,.04,-1.3),f.P(f.L,.04,-1.3),f.P(f.L,.04,-7),f.P(0,.04,-7),(204,198,184),PAVE,[(0,0),(f.L,0),(f.L,5.7),(0,5.7)],V(0,0,1))
def jobs(B):
    d=site(); return [('Ceremonial Hall','hall',d['hall'],dict(g=G0)),('Selamlik','selamlik',d['sel'],dict(g=G0)),('Harem','harem',d['har'],dict(g=G0)),('Palace gates','gates',d['tre'],dict(g=G0)),('Sea fence','fence',d['hall'],dict(g=G0)),('Clock tower','clock',d['clk'],dict(g=G0)),('Palace offices','offices',d['off'],dict(g=G0)),('Palace grounds','grounds',d['hall'],dict(g=G0))]
