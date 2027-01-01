"""Build every tile: terrain, ground texture, road/water distance maps, 3D buildings, bridge decks, trees."""
import re,pickle,json,gzip,struct,sys,time,collections,numpy as np,shapely,cv2
from shapely.geometry.polygon import orient
import mapbox_earcut as ec
from common import *
import streets, historic as HI
cv2.setNumThreads(1)
N=T//G+1; TX=1024; SS=4
Z=RGB=ND_R=ND_N=None; LIB=[]; PT=None
def init():
    global Z,RGB,ND_R,ND_N,LIB,PT
    import dolmabahce as DO; Z=np.load(DO.flat_heights(),mmap_mode='r'); RGB=np.load(os.path.join(WORK,'rgb10.npy'),mmap_mode='r'); ND_R=np.load(os.path.join(WORK,'B04.npy'),mmap_mode='r'); ND_N=np.load(os.path.join(WORK,'B08.npy'),mmap_mode='r')
    global PARK,PAVED,STAIR; PARK=DO.site()['park']; PAVED=DO.paved(); STAIR=DO.stairs(); shapely.prepare(PARK); LMC.update(DO.SOLID); LM.update(DO.OPEN)
def lib():
    global LB,LIB,PT,LC,LM_,LXY,LF
    p=os.path.join(WORK,'flib.json')
    if os.path.exists(p):
        LIB=json.load(open(p)); PT=pickle.load(open(os.path.join(WORK,'photo_tab.pkl'),'rb')); LC=np.array([q['cl'] for q in LIB]); LM_=np.array([q['mean'] for q in LIB],float); LXY=np.array([q['xy'] for q in LIB],float); LF=np.array([q['fl'] for q in LIB]); LB=np.zeros(len(LIB)); LB[[k for k in BADF if k<len(LIB)]]=40
def srgb(l): return np.where(l<=.0031308,l*12.92,1.055*np.power(np.maximum(l,1e-6),1/2.4)-.055)
def albedo(v): return srgb(np.clip(v.astype('f4')/255*.44,0,1))      # satellite reflectance -> display colour
def zat(x,y):
    ny,nx=Z.shape; u=np.clip((np.asarray(x,float)-X0)/G,0,nx-1.001); v=np.clip((Y1-np.asarray(y,float))/G,0,ny-1.001); i=v.astype(int); j=u.astype(int); fu=u-j; fv=v-i
    return (Z[i,j]*(1-fu)+Z[i,j+1]*fu)*(1-fv)+(Z[i+1,j]*(1-fu)+Z[i+1,j+1]*fu)*fv
def samp(A,x,y,o=cv2.INTER_LINEAR):     # 10 m cell-centred rasters
    c=np.asarray((np.asarray(x)-X0)/10-.5,'f4'); r=np.asarray((Y1-np.asarray(y))/10-.5,'f4'); c0,r0=max(int(c.min())-3,0),max(int(r.min())-3,0); s=np.asarray(A[r0:int(r.max())+5,c0:int(c.max())+5])
    if s.dtype==np.uint16: s=s.astype('f4')
    return cv2.remap(s,c-c0,r-r0,o,borderMode=cv2.BORDER_REPLICATE)
def polys(g):
    if g.geom_type=='Polygon': return [g] if not g.is_empty else []
    return [q for q in getattr(g,'geoms',[]) for q in polys(q)] if hasattr(g,'geoms') else []
VILLA=np.array([[246,242,232],[250,248,244],[240,228,204],[236,212,176],[230,200,170],[232,222,200],[214,224,222],[242,222,210]],'f4')
PLASTER=np.array([[232,222,200],[240,234,222],[222,206,178],[226,190,160],[214,170,140],[236,214,160],[206,200,190],[244,240,232],[198,186,168],[224,200,190],[190,196,192],[238,226,206]],'f4')
def hexc(s):
    try:
        s=s.lstrip('#'); return np.array([int(s[i:i+2],16) for i in(0,2,4)],'f4') if len(s)==6 else None
    except ValueError: return None
class Mesh:
    def __init__(m,cx,cy): m.sign=[]; m.photo=[]; m.meta=[]; m.box=[]; m.rec=None; m.rc=None; m.cx,m.cy=cx,cy; m.w=[]; m.v=[]; m.i=[]; m.n=0; m.nw=0; m.ni=0
    def wall(m,r,zb,zt,col,seed,style,fl=0,fac=None):      # r: closed ring, outward to the right of travel for CCW exteriors
        k=len(r)-1; a=np.zeros((k,11)); a[:,0:2]=r[:-1]; a[:,2:4]=r[1:]; a[:,4]=zb; a[:,5]=zt; a[:,6]=col[0]*65536+col[1]*256+col[2]; a[:,7]=seed; a[:,8]=style; a[:,9]=fl
        
        if fac is not None:                       # (building number, {wall key: photo number})
            b_,ph=fac; m.meta.append((m.nw,b_,style))
            if ph:
                for j,q in enumerate(np.round(a[:,:4]*10).astype(int).tolist()): a[j,10]=ph.get(tuple(q),0)
                a[a[:,10]>0,8]=6
        a=a[np.hypot(a[:,2]-a[:,0],a[:,3]-a[:,1])>.12]; m.w.append(a); m.nw+=len(a)
    def bx(m,p,zb,zt,wc,rc,pic=0):                       # one oriented box, used far away
        o=np.asarray(orient(p.minimum_rotated_rectangle).exterior.coords)[:4,:2]; c=o.mean(0); e1,e2=(o[1]-o[0])/2,(o[2]-o[1])/2; f=np.sqrt(min(1.,p.area/(4*np.hypot(*e1)*np.hypot(*e2)+1e-6))); e1=e1*f; m.box.append((m.nw,*c,*e1,np.hypot(*e2)*f,zb,zt,*wc,*rc,pic))
    def tri(m,p,idx,nrm,col,mat,seed=0):
        k=len(p); a=np.empty((k,11)); a[:,:3]=p; a[:,3]=mat; a[:,4:7]=nrm; a[:,7:10]=col; a[:,10]=seed; m.v.append(a); m.i.append(np.asarray(idx,'u4').ravel()+m.n); m.n+=k; m.ni+=np.size(idx)
    def face(m,p,col,mat,seed=0):                 # planar convex polygon
        p=np.asarray(p,float); n=np.cross(p[1]-p[0],p[2]-p[0]); n/=np.linalg.norm(n)+1e-9
        if n[2]<0 and mat<2: p=p[::-1]; n=-n
        m.tri(p,[(0,i,i+1) for i in range(1,len(p)-1)],n,col,mat,seed)
def cap(m,p,z,col,mat,seed=0):
    rs=[np.asarray(p.exterior.coords)[:-1,:2]]+[np.asarray(q.coords)[:-1,:2] for q in p.interiors]; v=np.vstack(rs)
    idx=ec.triangulate_float64(v,np.cumsum([len(r) for r in rs]).astype('u4'))
    if len(idx)<3: return
    t=idx.reshape(-1,3); a,b,c=v[t[:,0]],v[t[:,1]],v[t[:,2]]; f=((b-a)[:,0]*(c-a)[:,1]-(b-a)[:,1]*(c-a)[:,0])<0; t=t.copy(); t[f]=t[f][:,::-1]
    m.tri(np.column_stack([v,np.full(len(v),z)]),t,(0,0,1),col,mat,seed)
def hip(m,p,z,col,seed,slope=.55,over=.45):
    """Real hipped roof on near-rectangular plans; sloped skirt with a flat centre on irregular ones. Returns False if not possible."""
    A=p.area; o=p.minimum_rotated_rectangle
    if o.geom_type=='Polygon' and A/o.area>.84:
        q=np.asarray(orient(o).exterior.coords)[:4,:2]; e1,e2=q[1]-q[0],q[2]-q[1]; a,b=np.hypot(*e1),np.hypot(*e2)
        if a<b: q=np.roll(q,-1,0); e1,e2=q[1]-q[0],q[2]-q[1]; a,b=b,a
        u,v=e1/a,e2/b; c=q.mean(0); a=a/2+over; b=b/2+over; h=min(b*slope,5.5); r=a-b
        P=lambda s,t,zz:np.array([*(c+u*s+v*t),zz]); zb=z-over*slope*.5; A_,B_,C_,D_=P(-a,-b,zb),P(a,-b,zb),P(a,b,zb),P(-a,b,zb); R0,R1=P(-r,0,zb+h),P(r,0,zb+h)
        m.face([A_,B_,R1,R0],col,0,seed); m.face([C_,D_,R0,R1],col,0,seed); m.face([B_,C_,R1],col*.97,0,seed); m.face([D_,A_,R0],col*.97,0,seed); return True
    if p.interiors: return False
    d=min(.8*A/p.length,4.5); s=p.simplify(.3); i=s.buffer(-d,join_style='mitre',mitre_limit=8)
    a=np.asarray(orient(s).exterior.coords)[:-1,:2]
    if i.geom_type!='Polygon' or i.is_empty or i.interiors: return False
    b=np.asarray(orient(i).exterior.coords)[:-1,:2]
    if len(a)!=len(b): return False
    k=int(np.argmin(np.hypot(*(b-a[0]).T))); b=np.roll(b,-k,0); h=d*slope
    if np.hypot(*(b-a).T).max()>d*4: return False
    for j in range(len(a)):
        n=(j+1)%len(a); m.face([[*a[j],z],[*a[n],z],[*b[n],z+h],[*b[j],z+h]],col*(1 if j%2 else .97),0,seed)
    cap(m,shapely.Polygon(b),z+h,col,0,seed); return True
def lathe(m,x,y,z,prof,col,mat,k=12,seed=0):      # surface of revolution [(r,dz),...]
    a=np.linspace(0,2*np.pi,k+1)[:-1]; c,s=np.cos(a),np.sin(a)
    sg=[(np.array([b[1]-a_[1],a_[0]-b[0]],float)) for a_,b in zip(prof,prof[1:])]; sg=[v/(np.hypot(*v)+1e-9) for v in sg]
    for e,((r0,h0),(r1,h1)) in enumerate(zip(prof,prof[1:])):
        n0,n1=sg[e],sg[e]                            # round across gentle bends, sharp at real edges
        if e and sg[e-1]@sg[e]>.72: n0=sg[e-1]+sg[e]; n0=n0/np.hypot(*n0)
        if e+1<len(sg) and sg[e+1]@sg[e]>.72: n1=sg[e+1]+sg[e]; n1=n1/np.hypot(*n1)
        p=np.vstack([np.column_stack([x+r0*c,y+r0*s,np.full(k,z+h0)]),np.column_stack([x+r1*c,y+r1*s,np.full(k,z+h1)])]); n=np.vstack([np.column_stack([c*n0[0],s*n0[0],np.full(k,n0[1])]),np.column_stack([c*n1[0],s*n1[0],np.full(k,n1[1])])])
        j=np.arange(k); q=(j+1)%k; m.tri(p,np.column_stack([j,q,q+k,j,q+k,j+k]),n,np.array(col,'f4'),mat,seed)
def mosque(m,p,zb,zt,h,seed,full=True):
    c=p.representative_point() if not p.contains(p.centroid) else p.centroid; A=p.area; stone=(214,206,190); lead=(120,132,138); zr=zt-.6
    r=min(.36*np.sqrt(A),17); R=[(r,0),(r,r*.28)]+[(r*np.cos(t),r*.28+r*.9*np.sin(t)) for t in np.linspace(.12,np.pi/2-.02,6)]
    lathe(m,c.x,c.y,zr,R[:2],stone,2,16,seed); lathe(m,c.x,c.y,zr,R[1:],lead,4,16,seed)
    if A>140 and full:
        o=np.asarray(orient(p.minimum_rotated_rectangle).exterior.coords)[:4,:2]; H=np.clip(zt-zb+.9*np.sqrt(A)+6,20,62); n=2 if A>900 else 1; w=1.05+H*.012
        for q in o[:n]:
            q=q+(np.array([c.x,c.y])-q)/np.hypot(*(np.array([c.x,c.y])-q))*w*.6
            lathe(m,*q,zb,[(w*1.5,0),(w*1.5,H*.16),(w,H*.2),(w*.95,H*.62),(w*1.7,H*.645),(w*1.7,H*.67),(w*.8,H*.67),(w*.75,H*.83)],stone,2,10,seed); lathe(m,*q,zb,[(w*.95,H*.83),(.05,H)],lead,4,10,seed)
FLAT={'industrial','warehouse','commercial','retail','supermarket','school','hospital','university','train_station','parking','garages','hangar','greenhouse','stadium','office','sports_centre'}
def build(m,d,cx,cy):
    b=d['b']; g=b['g']; n=len(g); cnt=[]
    if not n: return [[m.nw,m.ni]]*3
    b['h']=b['h'].copy(); pz={}
    if PT:                                        # roof level measured in street photos
        for i in range(n):
            z_=PT['roof'].get(str(b['id'][i]))
            if z_ is not None: q=shapely.get_coordinates(g[i]); pz[i]=z_; b['h'][i]=max(3.,z_-float(np.median(zat(q[:,0],q[:,1]))))
    A=shapely.area(g); met=b['h']*np.sqrt(A); od=np.argsort(-met,kind='stable'); c=shapely.get_coordinates(shapely.point_on_surface(g)); rc=samp(RGB,c[:,:1],c[:,1:]).reshape(-1,3).astype('f4'); al=albedo(rc)*255
    red=(rc[:,0]+2)/(rc[:,1]+2); lum=rc.mean(1); th=[700,130]; cnt=[]
    m.photo=[]
    sea_=[a['g'] for a in d['water'] if a['subtype']=='ocean' and a['g'].geom_type in('Polygon','MultiPolygon')]; shore_=shapely.distance(shapely.points(c),shapely.union_all(sea_)) if sea_ else np.full(n,1e9)
    pitch=[a['g'] for a in d['lu'] if a['class']=='pitch' and a['g'].area>4000]
    GM=np.array(json.load(open(os.path.join(WORK,'great.json')))); mq=MQ([q for q,k in zip(g,b['cls']) if k=='mosque'])
    WM=HI.wallmask(d)
    for i in od:
        while th and met[i]<th[0]: cnt.append([m.nw,m.ni]); th.pop(0)
        if b['ug'][i] or b['name'][i] in LM or A[i]<150 and not b['name'][i] and PARK.contains(shapely.Point(c[i])): continue
        if WM[i]:
            for q in polys(g[i]): HI.walltower(m,cap,q,zat,float(b['h'][i]))
            continue
        if A[i]<170 and (b['h'][i]>18 or b['parts'][i] and max([float(q['height'] or 0) for q in d['parts'].get(b['id'][i],[])]+[0])>24) and not nm_(b,i) and len(GM) and (np.hypot(*(GM-c[i]).T).min()<130 or len(mq) and mq.dwithin(g[i],45).any()): continue   # minarets mapped as blocks: the mosque models bring their own
        if b['name'][i] in LMC or HI.great(b['name'][i],c[i]):                # modelled in landmarks.py; only the solid core is kept here, for collisions
            z_=float(np.median(zat(*shapely.get_coordinates(g[i]).T)))
            for p in polys(g[i].difference(STAIR).buffer(-1.5)): m.wall(np.asarray(orient(p).exterior.coords)[:,:2],z_-1,z_+5,(200,192,176),0,3+16)
            continue
        sid=int.from_bytes(b['id'][i].encode()[-4:],'little'); rnd=np.random.default_rng(sid); seed=int(rnd.integers(256)); cl=str(b['cls'][i]); h=float(b['h'][i]); nm=b['name'][i]
        if nm and 'Türbe' in nm: h=min(h,13.)
        pt=d['parts'].get(b['id'][i]) if b['parts'][i] else None; todo=[]
        if pt and any(p['height'] or p['num_floors'] for p in pt):
            for p in pt: todo.append((p['g'],float(p['height'] or (p['num_floors'] or 0)*3.05+1 or h),float(p['min_height'] or 0),p['facade_color'],p['roof_color']))
        else: todo=[(g[i],h,float(b['mh'][i]),b['fc'][i],b['rc'][i])]
        low_=min([q[2] for q in todo]) if todo else 0
        if low_>1.5 and not b['mh'][i]: todo.append((g[i],min(low_,max(4.,h*.6)),0.,todo[0][3],''))          # only upper parts are mapped: put the walls below them
        if nm and 'Türbe' in nm and A[i]<900:                # domed tomb
            zz=zat(*shapely.get_coordinates(g[i]).T); q_=polys(g[i])[0]; e_=float(np.median(zz)); H_=float(np.clip(.42*np.sqrt(A[i]),5,10)); w_=np.array([206,200,188]); cc_=np.asarray(q_.centroid.coords)[0]; r_=min(.40*np.sqrt(A[i]),q_.exterior.distance(q_.centroid)*.98)
            m.wall(np.asarray(orient(q_).exterior.coords)[:,:2],float(zz.min())-.8,e_+H_,w_,7,199,2,(i,{})); cap(m,q_,e_+H_,HI.LEAD,4,7); lathe(m,*cc_,e_+H_,[(r_*1.04,0),(r_*1.04,r_*.45)],w_,2,20,7); lathe(m,*cc_,e_+H_+r_*.45,[(r_*np.cos(t_),r_*.86*np.sin(t_)) for t_ in np.linspace(0,np.pi/2-.03,8)],HI.LEAD,4,20,7); m.bx(q_,e_-1,e_+H_+r_*.8,w_,HI.LEAD); continue
        if cl=='stadium' and A[i]>8000:
            q=[x for x in pitch if g[i].buffer(-5).intersects(x)]; hole=q[0].minimum_rotated_rectangle.buffer(7) if q else None
            if hole is not None: todo=[(g[i].difference(hole),max(h,24),0,'','')]
        if not nm and A[i]>4000 and -32480<c[i][0]<-32140 and 820<c[i][1]<1125: nm='Selimiye Kışlası'
        if nm in FIX: todo=[(g[i],float(FIX[nm][0]),0,FIX[nm][1],'')]; st_=3
        if nm=='Haydarpaşa Tren İstasyonu': todo=[(g[i],22.,0,'#d8c9a8','#5a6068')]
        co=np.vstack([shapely.get_coordinates(g[i]),c[i]]); zz=zat(co[:,0],co[:,1]); lo,me=float(zz.min())-.8,float(np.median(zz)); me=max(me,lo+.8); pics={}; pmean=None
        if i in pz:
            hz=pz[i]-me; h=hz if hz>2.5 else h
            if todo and todo[0][1]!=h and len(todo)==1: todo=[(todo[0][0],h,*todo[0][2:])]
            for q in PT['ph'].get(str(b['id'][i]),[]): m.photo.append(q); pics[q[0]]=len(m.photo); pmean=np.array(q[4],'f4') if pmean is None else pmean
        for gp,hh,mh,fc,rcol in todo:
            for p in polys(gp):
                p=orient(p.simplify(.12)); 
                if p.is_empty or p.area<4: continue
                a=p.area; fl=max(1,round((hh-1)/3.05)); zt=me+hh; zb=lo if mh<=0 else me+mh; f=hexc(fc) if fc else None
                w=f if f is not None else PLASTER[rnd.integers(len(PLASTER))]*rnd.uniform(.86,1.02)
                st=0
                if cl in('industrial','warehouse','hangar') or (a>1800 and fl<=4 and lum[i]>95): st=2; w=np.array([205,208,210],'f4')*rnd.uniform(.8,1.05) if f is None else f
                elif cl=='greenhouse': st=5; w=np.array([210,225,220],'f4')
                elif cl in('shed','garage','garages','roof','hut','carport','kiosk') or a<28: st=4
                elif cl in('mosque','church','chapel','monument','castle','tower') : st=3; w=np.array([214,206,190],'f4') if f is None else f
                elif (hh>75 and rnd.random()<.75) or cl in('office','commercial','mall','supermarket') and hh>14: st=1; w=np.array([[96,118,134],[120,132,140],[84,100,116],[140,146,148]],'f4')[rnd.integers(4)] if f is None else f
                redroof=st in(0,4) and hh<34 and a<900 and cl not in FLAT and (red[i]>1.16 or (a<170 and hh<11 and red[i]>1.0 and rnd.random()<.75)) and mh==0
                rk=hexc(rcol) if rcol else None
                if st==0 and hh>4 or cl=='train_station': pass
                if pmean is not None: st=0 if st in(1,2,4) and fl>=2 and hh<75 else st; w=pmean if st in(0,2,4) else w
                if nm in FIX: st=3; w=hexc(FIX[nm][1])
                if st==0 and LIB:                      # a real facade of the same size class, preferably from the same area
                    c_=0 if fl<=3 else 1 if fl<=7 else 2; e=np.hypot(*(LXY-c[i]).T)/2500; e=np.minimum(e-e.min(),4); sc=-LB-e*.2-np.abs(LF-fl)*.10-(LC!=c_)*1.2+rnd.gumbel(size=len(LIB))*.55-(0 if pmean is None else np.linalg.norm(LM_-pmean,axis=1)*.05); seed=int(np.argmax(sc))
                    if pmean is None: w=LM_[seed]*rnd.uniform(.88,1.12)*(1+rnd.normal(0,.035,3)) if f is None else f
                if st==0 and b['villa'][i] and fl<=3 and pmean is None: st=7; w=VILLA[rnd.integers(len(VILLA))]*rnd.uniform(.93,1.02) if f is None else f; redroof=redroof or (mh==0 and a<420 and rnd.random()<.9); seed=int(rnd.integers(256))
                kd=HI.kind(nm,cl,c[i][0],c[i][1],a,fl,rnd,shore_[i]) if pmean is None and st not in(5,) and mh<=0 and not (nm in FIX and nm not in HI.NOB) else 0
                if kd and cl!='roof': redroof=kd==2 or kd==1 and (not nm or HI.re.search('Kilise|Sinagog|Lisesi|Konsol|Kışla',nm)) and rnd.random()<.6 or kd==3; seed=int(rnd.integers(256)); st={1:71,2:135,3:199,4:65}[kd]; seed=250 if kd==1 and (nm in FIX or nm and a>700 and HI.re.search('Saray|Kasr',nm)) else seed%240; w=f if f is not None else {1:HI.CARVED,2:HI.TIMBER,3:HI.OLD,4:HI.MALLC}[kd][rnd.integers(len({1:HI.CARVED,2:HI.TIMBER,3:HI.OLD,4:HI.MALLC}[kd]))]*rnd.uniform(.94,1.04)
                w=np.clip(w,0,255).astype(int); fc_=(i,pics) if st in(0,1,2,65,71,135,199) or pics else None
                if cl=='roof' : # open canopy: just a slab
                    cap(m,p,zt,al[i] if rk is None else rk,1,seed); m.wall(np.asarray(p.exterior.coords)[:,:2],zt-.35,zt,(170,170,170),seed,3); continue
                rings=[np.asarray(p.exterior.coords)[:,:2]]+[np.asarray(r.coords)[:,:2] for r in p.interiors]
                if redroof or nm=='Haydarpaşa Tren İstasyonu':
                    tc=np.array([178,92,62],'f4')*rnd.uniform(.78,1.12)*.65+np.clip(al[i]*np.array([1.25,.92,.8]),0,235)*.35 if rk is None else rk
                    ze=zt-.9
                    if hip(m,p,ze,tc,seed,.55 if a<600 else .8):
                        m.bx(p,zb,ze+1.2,w,tc,st==0)
                        for r in rings: m.wall(r,zb,ze,w,seed,st,fl,fc_)
                        continue
                lead=kd==1 and nm and not redroof; dom=kd==3 and nm and a>130 and HI.re.search('Medrese|Hamam|İmaret|Bedesten|Külliye|Tabhane|Tâbhâne|Kervansaray|Türbe|Mutfak|Harem|Darüş|Sıbyan|Koğuş',nm)
                if (redroof and a>45 or lead) and not dom and len(p.exterior.coords)<160:
                    ze=zt-.7; tc=np.array([172,90,62],'f4')*rnd.uniform(.82,1.1) if not lead else (HI.COPPER if HI.COPPERN.search(nm) else HI.LEAD)
                    try: HI.roof(m,cap,p,ze,tc,seed,.46 if not lead else .36,.55 if not lead else .3,0 if not lead else 4,5.5 if a<2500 else 7.5); ok=True
                    except Exception: ok=False
                    if ok:
                        m.bx(p,zb,ze+1.,w,tc,0)
                        for r in rings: m.wall(r,zb,ze,w,seed,st,fl,fc_)
                        if lead and a>900: HI.cornice(m,p,ze,w)
                        continue
                if dom: HI.small_domes(m,lathe,cap,p,zt-.1,seed)
                par=.9 if a>70 and (st in(0,1,2,3,65) or st==71) and hh>5 else 0.
                for r in rings: m.wall(r,zb,zt,w,seed,st,fl,fc_)
                k=al[i] if rk is None else rk; k=k*.75+np.array([150,146,140])*.25 if st!=2 else k
                cap(m,p,zt-par,np.clip(k,25,245),1,seed); m.bx(p,zb,zt,w if st!=1 else w*.6,np.clip(k,25,245),st==0)
                if kd==4: HI.mall(m,cap,p,zt-par,zb,me,nm,w,seed,zat)
                if cl=='mosque' and mh==0 and a>60: mosque(m,p,zb,zt,hh,seed) if a<480 else HI.town_mosque(m,lathe,cap,p,zb,zt,me,rnd)
                elif st==0 and fl>=4 and a>140:     # stair / lift head, present on essentially every flat-roofed block here
                    o=np.asarray(orient(p.minimum_rotated_rectangle).exterior.coords)[:4,:2]; q=c[i]; u=(o[1]-o[0])/np.hypot(*(o[1]-o[0])); v=np.array([-u[1],u[0]]); r=np.array([q-u*2-v*1.6,q+u*2-v*1.6,q+u*2+v*1.6,q-u*2+v*1.6,q-u*2-v*1.6])
                    if p.contains(shapely.Polygon(r)): m.wall(r,zt-par,zt+1.9,w,seed,4); cap(m,shapely.Polygon(r),zt+1.9,np.array([150,146,140]),1,seed)
    bxx=(cx-T/2,cy-T/2,cx+T/2,cy+T/2); d['roadu']=shapely.union_all([r['g'] for r in d['road'] if r['t'] in('g','t') and r['c'] not in('footway','path','steps')]) if any(a['class'] in('city_wall','aqueduct') for a in d['infra']) else None; HI.city_wall(m,d,zat,bxx); HI.portals(m,d,json.load(open(os.path.join(WORK,'tunnels.json'))),bxx,zat)
    for p,z,core in HI.bazaar(m,d,bxx,cap,hip,zat):
        zt=z+(9.5 if core else 5.6); m.wall(np.asarray(p.exterior.coords)[:,:2],z-1,zt,(206,190,160),9,199,1,(0,{}))
        if core: cap(m,p,zt,HI.LEAD,4,9); HI.small_domes(m,lathe,cap,p,zt,9,7.5)
        else: hip(m,p,zt,np.array([178,92,60],'f4'),9,.45,.1) or cap(m,p,zt,np.array([178,92,60],'f4'),0,9)
        m.bx(p,z-1,zt+1.5,(206,190,160),(178,92,60))
    while th: cnt.append([m.nw,m.ni]); th.pop(0)
    return cnt+[[m.nw,m.ni]]
FIX={'Dolmabahçe Sarayı Muayede Salonu':(25,'#e6dcc6'),'Dolmabahçe Sarayı Selamlık Bölümü':(17,'#e6dcc6'),'Dolmabahçe Sarayı Harem Bölümü':(15,'#e2d6bc'),'Çırağan Sarayı':(20,'#d9cdb4'),'Kuleli Askerî Lisesi':(17,'#efece2'),'Beylerbeyi Sarayı':(17,'#efe8d8'),'Büyükada Eski Rum Yetimhanesi':(21,'#6b4a35'),'Hidiv Kasrı':(14,'#e9dcc0'),'Küçüksu Kasrı':(13,'#efe6d4'),'Adile Sultan Sarayı':(14,'#e8c9b8'),'Selimiye Kışlası':(20,'#e3d3ae')}      # well-known buildings: eaves height and colour
LM={'Büyük Çamlıca Camii','Çamlıca Televizyon Kulesi','Kız Kulesi'}; LMC={'Galata Kulesi','Beyazıt Kulesi Anıt Müzesi'}
class MQ:
    def __init__(s,g): s.g=np.array(g,object)
    def __len__(s): return len(s.g)
    def dwithin(s,q,r): return shapely.dwithin(s.g,q,r)
BADF=[2,4,9,10,11,13,14,16,17,19,21,22,27,28,29,30,31,35,36,37,51,58,60,62,66,111,70,77,78,79,87,97,103,109]     # library pictures that show a sign, the sky, a slanted corner or one big dark hole
def nm_(b,i): return b['name'][i] and not re.search('minare',b['name'][i],re.I)
def rails(d):
    """For any deck edge: how wide is the gap to the next lane at the same height? 0 = that lane runs right here, so no parapet; None = open air."""
    R=[r for r in d['road'] if r['t'] in('b','r','g') and not r.get('big')]; G=np.array([r['g'] for r in R],object); t=shapely.STRtree(G); W=np.array([r['w']/2+(0 if r['t']=='g' else .9 if r['w']>4 else .2) for r in R]); S={}
    def z(k,p):
        r=R[k]
        if k not in S: c=r['c3']; S[k]=(np.r_[0,np.cumsum(np.hypot(*np.diff(c[:,:2],axis=0).T))],c[:,2])
        s=shapely.line_locate_point(G[k],p); return float(np.interp(s,*S[k]))
    def gap(me,q,zq,reach=4.2):
        p=shapely.Point(q[0],q[1]); best=None
        for k in t.query(p,predicate='dwithin',distance=reach+14):
            if R[k] is me: continue
            g=shapely.distance(G[k],p)-W[k]
            if g>reach or abs(z(k,p)-zq)>1.3: continue
            if g>.05 and shapely.line_locate_point(G[k],p,normalized=True) in(0.,1.): continue      # only beside it, not beyond its end
            best=max(0.,g) if best is None else min(best,max(0.,g))
        return best
    return gap
def quay(m,d,bx):
    """Stone quay along every shore that has streets or houses close by: a paved edge and a wall down into the water."""
    sea=[a['g'] for a in d['water'] if a['subtype']=='ocean' and a['g'].geom_type in('Polygon','MultiPolygon')]
    if not sea: return
    big=shapely.box(bx[0]-20,bx[1]-20,bx[2]+20,bx[3]+20); sea=shapely.union_all([shapely.make_valid(shapely.clip_by_rect(q,*big.bounds)) for q in sea]); L=shapely.intersection(shapely.simplify(sea,.4).boundary,shapely.box(bx[0],bx[1],bx[2],bx[3]))
    near=[r['g'] for r in d['road'] if r['t']=='g' and r['c'] not in('track','path','bridleway')]+list(d['bfoot']); rock=[a['g'] for a in d['land'] if a['class'] in('beach','sand','rock','bare_rock','cliff','shingle')]
    if not near or L is None or L.is_empty: return
    t=shapely.STRtree(near); tr=shapely.STRtree(rock) if rock else None; shapely.prepare(sea); top=1.38
    for ln in shapely.get_parts(shapely.line_merge(L) if L.geom_type=='MultiLineString' else L):
        if ln.geom_type!='LineString' or ln.length<6: continue
        c=shapely.get_coordinates(shapely.segmentize(ln,14)); n=len(c)
        if n<2: continue
        e=np.diff(c,axis=0); e/=np.hypot(*e.T)[:,None]+1e-9; nn=np.column_stack([-e[:,1],e[:,0]]); mid=(c[1:]+c[:-1])/2
        k=int(len(mid)/2); s=1. if not sea.intersects(shapely.Point(mid[k]+nn[k]*1.5)) else -1.; nn*=s; v=np.vstack([nn[:1],nn[1:]+nn[:-1],nn[-1:]]); v/=np.maximum(np.hypot(*v.T)[:,None],.5); inn=c+v*6.5
        ok=[len(t.query(shapely.Point(p),predicate='dwithin',distance=60))>0 and not(tr is not None and len(tr.query(shapely.Point(p),predicate='dwithin',distance=12))) for p in mid]
        for i in range(n-1):
            if not ok[i] or PARK.dwithin(shapely.Point(mid[i]),12): continue
            a,b,A,B=c[i],c[i+1],inn[i],inn[i+1]
            if s<0: a,b,A,B=b,a,B,A
            F=lambda p,z:[p[0],p[1],z]
            m.face([F(a,top+.14),F(b,top+.14),F(b+(B-b)*.09,top+.14),F(a+(A-a)*.09,top+.14)],(186,180,168),2); m.face([F(a+(A-a)*.09,top),F(b+(B-b)*.09,top),F(B,top-.1),F(A,top-.1)],(168,163,153),2)
            m.face([F(a,-2.5),F(b,-2.5),F(b,top+.14),F(a,top+.14)],(150,144,132),2); m.face([F(B,top-1.),F(A,top-1.),F(A,top-.1),F(B,top-.1)],(150,144,132),2)
def decks(m,d,bx):
    x0,y0,x1,y1=bx; gap=rails(d)
    for r in d['road']:
        if r['t'] not in('b','r') or r.get('big'): continue
        ramp=r['t']=='r'
        c=r['c3']; w=r['w']/2+(.9 if r['w']>4 else .2); t=np.gradient(c[:,:2],axis=0); t/=np.hypot(*t.T)[:,None]+1e-9; nn=np.column_stack([-t[:,1],t[:,0]]); l=c[:,:2]+nn*w; q=c[:,:2]-nn*w; s=np.r_[0,np.cumsum(np.hypot(*np.diff(c[:,:2],axis=0).T))]; gz=zat(c[:,0],c[:,1])
        asp=np.array([74,75,78] if r['c']!='rail' else [110,100,92],'f4') if r['w']>3.2 else np.array([168,162,154],'f4'); con=np.array([176,172,165],'f4'); lastp=0
        for k in range(len(c)-1):
            mx,my=(c[k,:2]+c[k+1,:2])/2
            if not(x0<=mx<x1 and y0<=my<y1): continue
            a,b=c[k,2]+.12,c[k+1,2]+.12; A,B,C,D=[*q[k],a],[*q[k+1],b],[*l[k+1],b],[*l[k],a]; th=1.1 if r['w']>4 else .5; dn=lambda p,z:[p[0],p[1],p[2]-z]; up=lambda p,z:[p[0],p[1],p[2]+z]
            m.face([A,B,C,D],asp,3)
            if ramp:
                for P,Q,s1,s2 in((A,B,gz[k],gz[k+1]),(C,D,gz[k+1],gz[k])):
                    rl=.85 if min(P[2]-s1,Q[2]-s2)>.7 else .0; m.face([[P[0],P[1],s1-1.5],[Q[0],Q[1],s2-1.5],up(Q,rl),up(P,rl)],con,2)
                continue
            m.face([dn(D,th),dn(C,th),dn(B,th),dn(A,th)],con,2)
            for P,Q,sg in((A,B,-1),(C,D,1)):
                o=nn[k]*sg; P,Q=np.array(P),np.array(Q); nh=2 if r['w']>4 else 1
                for h in range(nh):
                    U,V=P+(Q-P)*h/nh,P+(Q-P)*(h+1)/nh; g_=gap(r,(U+V)/2,(U[2]+V[2])/2)
                    if g_ is None: m.face([dn(U,th),dn(V,th),up(V,.85),up(U,.85)],con,2)
                    elif g_>.15: e=np.r_[o*(g_/2+.15),0]; m.face([U,V,V+e,U+e] if sg<0 else [U,V,V+e,U+e],con,2); m.face([dn(U+e,th),dn(V+e,th),dn(V,th),dn(U,th)],con,2)      # strip between two carriageways of one bridge
            if r['w']>4 and s[k]-lastp>32 and c[k,2]-gz[k]>5:
                lastp=s[k]; o=c[k,:2]; e=nn[k]*min(w*.55,5); f=t[k]*.8; R=np.array([o-e-f,o+e-f,o+e+f,o-e+f,o-e-f]); m.wall(R if (np.cross(R[1]-R[0],R[2]-R[1])>0) else R[::-1],gz[k]-1,c[k,2]-th+.1,(176,172,165),0,3)
def textures(d,bx,nm,asph):
    x0,y0,x1,y1=bx; st=T/(TX-1); xs=x0+np.arange(TX)*st; ys=y1-np.arange(TX)*st; gx,gy=np.meshgrid(xs,ys)
    col=albedo(samp(RGB,gx,gy,cv2.INTER_CUBIC))*255; M=32; n=(TX+2*M)*SS; sc=SS/st; k16=16
    px=lambda c:np.round(np.column_stack([((c[:,0]-x0)/st+M+.5)*SS-.5,((y1-c[:,1])/st+M+.5)*SS-.5])*k16).astype('i4')
    def fill(gs):
        im=np.zeros((n,n),'u1')
        for g in gs:
            for p in polys(g): cv2.fillPoly(im,[px(np.asarray(r.coords)[:,:2]) for r in [p.exterior,*p.interiors]],255,cv2.LINE_8,4)
        return im
    dsm=lambda im:cv2.resize(im,(TX+2*M,)*2,interpolation=cv2.INTER_AREA)[M:-M,M:-M]
    lum=col.mean(2,keepdims=True); loc_=cv2.GaussianBlur(lum,(0,0),40)[...,None]
    tint=collections.defaultdict(list)
    for a in d['lu']+d['land']+d['infra']+d['water']:
        c=a.get('class'); g=a['g']
        if g.geom_type not in('Polygon','MultiPolygon'): continue
        q={'pitch':'pitch','grass':'grass','park':None,'garden':'grass','golf_course':'grass','cemetery':None,'pedestrian':'pave','plaza':'pave','parking':'asph','beach':'sand','sand':'sand','swimming_pool':'pool','track':'track','pier':'pave','platform':'pave','playground':'play'}.get(c)
        if q and not (q=='grass' and g.area>2e6): tint[q].append(g)
    if PAVED.intersects(shapely.box(*bx)): tint['pave']+=[PAVED]*3
    for q,(rgb,al) in dict(grass=((98,112,66),.45),pave=((172,164,152),.7),asph=((92,92,94),.75),sand=((214,196,158),.6),play=((168,120,92),.6),track=((158,82,62),.8),pitch=((92,112,66),.8),pool=((86,178,196),.9)).items():
        if tint[q]: a_=dsm(fill(tint[q])).astype('f4')[...,None]/255*al; col=col*(1-a_)+np.array(rgb,'f4')*a_
    rail=[r for r in d['road'] if r['t']=='g' and r['c']=='rail']
    def lines(rs):
        im=np.zeros((n,n),'u1')
        for r in rs: cv2.polylines(im,[px(r['c3'][:,:2])],False,255,max(1,int(round(r['w']*sc))),cv2.LINE_8,4)
        return im
    if rail: a_=dsm(lines(rail)).astype('f4')[...,None]/255*.8; col=col*(1-a_)+np.array((112,100,90),'f4')*a_
    PATH={'footway','path','steps','pedestrian','cycleway','bridleway','track'}
    car=[r for r in d['road'] if r['t']=='g' and r['c'] not in PATH and r['c']!='rail']; foot=[r for r in d['road'] if r['t']=='g' and r['c'] in PATH]
    def sdf(im,rng):       # signed distance in metres, inside positive
        s=(cv2.distanceTransform(im,cv2.DIST_L2,3)-cv2.distanceTransform(255-im,cv2.DIST_L2,3)) if im.any() else np.full(im.shape,-1e3,'f4')
        s=cv2.resize(np.clip(s/sc,-3*rng,3*rng),(TX+2*M,)*2,interpolation=cv2.INTER_AREA)[M:-M,M:-M]; return np.clip(np.round(128+s*127/rng),0,255).astype('u1')
    wat=[a['g'] for a in d['water'] if a['g'].geom_type in('Polygon','MultiPolygon') and a['class'] not in('swimming_pool','bay','cape','strait')]
    R_,W_,F_=sdf(fill([asph]),8.),sdf(fill(wat),8.),sdf(lines(foot),4.)
    F_=np.where(F_<90,0,F_)
    cv2.imwrite(os.path.join(OUT,'t',nm+'_c.webp'),np.clip(col,0,255).astype('u1')[...,::-1],[cv2.IMWRITE_WEBP_QUALITY,86]); cv2.imwrite(os.path.join(OUT,'t',nm+'_m.webp'),cv2.merge([F_,W_,R_]),[cv2.IMWRITE_WEBP_QUALITY,101])
    return R_,W_,F_
def trees(d,bx,R_,W_,F_,med,gd):
    x0,y0,x1,y1=bx; rg=np.random.default_rng(d['ix']*1000+d['iy']); s=8.5; k=int(T/s); j,i=np.meshgrid(np.arange(k),np.arange(k)); x=x0+(j+rg.random((k,k)))*T/k; y=y0+(i+rg.random((k,k)))*T/k
    r=samp(ND_R,x,y); ir=samp(ND_N,x,y); nd=(ir-r)/(ir+r+1); g=samp(RGB,x,y)[...,1].astype('f4')
    p=np.clip((nd-.36)/.30,0,1)**1.3*np.clip((97-g)/34,.0,1); x,y,nd,g,p=[a.ravel() for a in(x,y,nd,g,p)]
    st=T/(TX-1); u=np.clip(((x-x0)/st+.5).astype(int),0,TX-1); v=np.clip(((y1-y)/st+.5).astype(int),0,TX-1)
    TB=lambda F:(np.zeros(1),) 
    street=(R_[v,u]>8)&(R_[v,u]<128-20); p=np.where(street,np.maximum(p,.6*np.clip((nd-.12)/.25,0,1)),p)   # avenue trees: greenery too fine for a full 10 m pixel
    ok=(rg.random(len(p))<p)&(R_[v,u]<128-24)&(W_[v,u]<128-20)&(F_[v,u]<110)
    x,y,nd,g=x[ok],y[ok],nd[ok],g[ok]; big=np.zeros(len(x),bool)
    ex=[a['g'] for a in d['land'] if a['class']=='tree' and a['g'].geom_type=='Point' and x0<=a['g'].x<x1 and y0<=a['g'].y<y1]
    if ex: e=np.array([[q.x,q.y] for q in ex]); x,y,nd,g=np.r_[x,e[:,0]],np.r_[y,e[:,1]],np.r_[nd,np.full(len(e),.6)],np.r_[g,np.full(len(e),60)]
    for b_,pr_ in((med.buffer(-1.1).intersection(shapely.box(*bx)),.55),(gd.buffer(-1.2),.34)):       # planted medians and house gardens
        if not b_.is_empty: a_,c_,e_,f_=b_.bounds; u_,v_=np.meshgrid(np.arange(a_,e_,6.5),np.arange(c_,f_,6.5)); u_=(u_+rg.random(u_.shape)*4).ravel(); v_=(v_+rg.random(v_.shape)*4).ravel(); shapely.prepare(b_); k_=shapely.contains_xy(b_,u_,v_)&(rg.random(len(u_))<pr_); x,y,nd,g=np.r_[x,u_[k_]],np.r_[y,v_[k_]],np.r_[nd,np.full(k_.sum(),.45)],np.r_[g,np.full(k_.sum(),75)]
    # nothing grows inside pitches, farmland rows, or buildings
    P=shapely.points(x,y); bad=np.zeros(len(x),bool); ob=list(d['bfoot'])+[a['g'] for a in d['lu'] if a['class'] in('pitch','farmland','runway','apron','greenhouse_horticulture')]
    if len(x) and ob: t=shapely.STRtree(P); q=t.query(np.array(ob,object),predicate='intersects'); bad[q[1]]=True
    if len(x) and len(d['bfoot']): q=t.query(shapely.buffer(d['bfoot'],1.6,quad_segs=1),predicate='intersects'); bad[q[1]]=True
    x,y,nd,g=x[~bad],y[~bad],nd[~bad],g[~bad]; o=rg.permutation(len(x)); x,y,nd,g=x[o],y[o],nd[o],g[o]
    dense=np.clip((nd-.6)/.25,0,1); H=5+dense*8+rg.random(len(x))*4.5; con=(rg.random(len(x))<np.clip((52-g)/30,.08,.5)).astype('u1')
    a=np.zeros(len(x),[('x','<i2'),('y','<i2'),('z','<u2'),('h','u1'),('t','u1')]); a['x']=(x-(x0+x1)/2)*16; a['y']=(y-(y0+y1)/2)*16; a['z']=(zat(x,y)+64)*64; a['h']=np.clip(H*10,0,255); a['t']=con|(rg.integers(0,64,len(x))<<1).astype('u1'); return a
def street(m,w,d,nm,cx,cy):
    """Mark blind party walls and shop fronts, and hang the real shop names on the walls they belong to."""
    out=[]; f=os.path.join(OUT,'t',nm+'_s.json.gz')
    if m.meta:
        st=np.array([q[0] for q in m.meta]+[len(w)]); ex=np.concatenate([np.arange(a,min(a+200000,b)) for a,b in zip(st,st[1:])]) if len(st) else np.zeros(0,int); own=np.full(len(w),-1); 
        for (a,b_,_),e in zip(m.meta,st[1:]): own[a:e]=b_
        own[(w[:,8]==4)|(w[:,8]==7)]=-1; k=np.where(own>=0)[0]; e=w[k,2:4]-w[k,:2]; L=np.hypot(*e.T); n=np.column_stack([e[:,1],-e[:,0]])/np.maximum(L,.1)[:,None]; mid=(w[k,:2]+w[k,2:4])/2
        t=shapely.STRtree(d['bfoot']) if len(d['bfoot']) else None; blind=np.zeros(len(k),bool)
        if t is not None:
            for dd in(.9,2.4): blind[t.query(shapely.points(mid+n*dd),predicate='intersects')[0]]=True
        blind&=(w[k,8]<3)|(w[k,8]>=64); w[k[blind],8]+=16        # bit 4: blind side wall
        rd=[r['g'] for r in d['road'] if r['c'] in('primary','secondary','tertiary','residential','unclassified','pedestrian','living_street','service','trunk','footway') and r['t']=='g']; face=np.full(len(k),99.)
        if rd:
            q=np.where((L>3.2)&~blind)[0]; T_=shapely.STRtree(rd); P=shapely.points(mid[q]+n[q]*1.)
            i,j=T_.query_nearest(P,max_distance=26,all_matches=False); np_=shapely.get_coordinates(shapely.shortest_line(P[i],np.array(rd,object)[j])).reshape(-1,2,2); v=np_[:,1]-np_[:,0]; l=np.hypot(*v.T); ok=((v*n[q[i]]).sum(1)>.55*l); face[q[i[ok]]]=l[ok]
        p=os.path.join(WORK,'pl',nm+'.pkl'); cand=np.where(face<26)[0]
        if os.path.exists(p) and len(cand):
            pl=pickle.load(open(p,'rb')); T2=shapely.STRtree(shapely.linestrings(w[k[cand]][:,:4].reshape(-1,2,2))); used=collections.defaultdict(list); P=shapely.points([(q[2],q[3]) for q in pl]); i,j=T2.query(P,predicate='dwithin',distance=24); dd=shapely.distance(P[i],T2.geometries[j])+face[cand[j]]*.35; o=np.lexsort((dd,i)); gone=set()
            for a in o:
                z=i[a]
                if z in gone or len(out)>=1600: continue
                c_=cand[j[a]]; r=k[c_]; slots=max(1,int((L[c_]-.6)//4.2)); 
                if len(used[r])>=slots: continue
                gone.add(z)
                if w[r,8]==6: used[r].append(0); continue            # the photo already shows the real shop front
                g=float(zat(*mid[c_])); 
                if w[r,5]-g<2.8: continue
                s=len(used[r]); used[r].append(1); u0=.3+(L[c_]-.6)*s/slots; u1=.3+(L[c_]-.6)*(s+1)/slots; q0=w[r,:2]+e[c_]/L[c_]*u0; q1=w[r,:2]+e[c_]/L[c_]*u1; w[r,8]=int(w[r,8])|8
                out.append([pl[z][0],pl[z][1],*[int(round(v*10)) for v in(*(q0-[cx,cy]),*(q1-[cx,cy]),max(float(zat(*q0)),float(zat(*q1))))]])
    out+=[[n_,100+k_,*[int(round(v*10)) for v in(x0-cx,y0-cy,x1-cx,y1-cy,z_)]] for n_,k_,x0,y0,x1,y1,z_ in m.sign]
    if out: open(f,'wb').write(gzip.compress(json.dumps(out,ensure_ascii=False,separators=(',',':')).encode(),6))
    elif os.path.exists(f): os.remove(f)
    return len(out)
PG=2048; APPM=14
def atlas(m,nm):
    """Pack this tile's real facades into 2048 px pages. Table: x,y,w,h in pixels + page, then bottom and top level."""
    m.ptab=np.zeros((2*(len(m.photo)+1),4),'<f4') if getattr(m,'photo',None) else np.zeros((0,4),'<f4')
    if not len(m.ptab): return 0
    fh=open(os.path.join(WORK,'crops.bin'),'rb'); pages=[]; X=Y=H=PG; it=[]
    for a,q in enumerate(m.photo):
        fh.seek(q[5]); im=cv2.imdecode(np.frombuffer(fh.read(q[6]),'u1'),1); s=min(1,APPM/q[3],1000/im.shape[0],1000/im.shape[1]); im=cv2.resize(im,(max(12,int(im.shape[1]*s)),max(12,int(im.shape[0]*s))),interpolation=cv2.INTER_AREA) if s<1 else im; it.append((im,a,q))
    for im,a,q in sorted(it,key=lambda v:-v[0].shape[0]):
        h,w=im.shape[:2]; G_=8; W_,H_=-(-(w+2*G_)//8)*8,-(-(h+2*G_)//8)*8
        if X+W_>PG: X=0; Y+=H; H=H_
        if Y+H_>PG: pages.append(np.full((PG,PG,3),120,'u1')); X=Y=0; H=H_
        pages[-1][Y:Y+H_,X:X+W_]=cv2.copyMakeBorder(im,G_,H_-h-G_,G_,W_-w-G_,cv2.BORDER_REPLICATE)
        m.ptab[2*(a+1)]=(X+G_,Y+G_,w,h); m.ptab[2*(a+1)+1]=(len(pages)-1,q[1],q[2],0); X+=W_
    for k,p in enumerate(pages): cv2.imwrite(os.path.join(OUT,'f',f'{nm}_{k}.webp'),p[:PG if k<len(pages)-1 else PG],[cv2.IMWRITE_WEBP_QUALITY,72])
    return len(pages)
def far(m,nm,W,V,I,lod,cx,cy):
    """Light stand-in for the whole tile: big buildings in full, everything else one box each."""
    nw,ni=lod[0]; I=I[:ni]; nv=int(I.max())+1 if ni else 0; b=np.array([q for q in m.box if q[0]>=nw],float).reshape(-1,15); o=np.argsort(-(b[:,7]-b[:,6])*np.sqrt(np.hypot(b[:,3],b[:,4])*b[:,5]),kind='stable'); b=b[o]
    B=np.zeros(len(b),[('p','<i2',4),('z','<u2',2),('h','<u2'),('q','<u2'),('w','u1',4),('r','u1',4)]); B['p']=np.clip(np.round((b[:,1:5]-[cx,cy,0,0])*16),-32768,32767); B['z']=np.clip(np.round((b[:,6:8]+64)*64),0,65535); B['h']=np.clip(np.round(b[:,5]*16),1,65535); B['w'][:,:3]=np.clip(b[:,8:11],0,255); B['r'][:,:3]=np.clip(b[:,11:14],0,255); B["w"][:,3]=b[:,14]*255
    n8=int(((b[:,7]-b[:,6])*np.sqrt(4*np.hypot(b[:,3],b[:,4])*b[:,5])>130).sum()); os.makedirs(os.path.join(WORK,'far'),exist_ok=True); pickle.dump(dict(w=W[:nw].tobytes(),v=V[:nv].tobytes(),i=I.astype('<u4').tobytes(),b=B.tobytes(),nb=n8),open(os.path.join(WORK,'far',nm+'.pkl'),'wb'))
def run(nm):
    if not LIB: lib()
    t0=time.time(); d=pickle.load(open(os.path.join(WORK,'tiles',nm+'.pkl'),'rb')); ix,iy=d['ix'],d['iy']; x0,y0=X0+ix*T,Y0+iy*T; bx=(x0,y0,x0+T,y0+T); cx,cy=x0+T/2,y0+T/2
    r=int((Y1-(y0+T))/G); c=int((x0-X0)/G); h=np.asarray(Z[r:r+N,c:c+N]); m=Mesh(cx,cy); decks(m,d,bx); quay(m,d,bx); lod=build(m,d,cx,cy)
    from collections import Counter
    w=np.vstack(m.w) if m.w else np.zeros((0,11)); sg=street(m,w,d,nm,cx,cy); npg=atlas(m,nm)
    sec={'h':np.round((h+64)*64).astype('<u2').tobytes()}
    W=np.zeros(len(w),[('p','<i2',4),('z','<u2',2),('c','u1',4),('s','u1',4)])
    W['p']=np.clip(np.round((w[:,:4]-[cx,cy,cx,cy])*16),-32768,32767); W['z']=np.clip(np.round((w[:,4:6]+64)*64),0,65535); cc=w[:,6].astype('i8'); W['c']=np.column_stack([cc>>16,(cc>>8)&255,cc&255,w[:,7]]); W['s'][:,0]=w[:,8]; W['s'][:,1]=np.clip(w[:,9],0,255); W['s'][:,2]=w[:,10].astype(int)&255; W['s'][:,3]=w[:,10].astype(int)>>8; np_=w[:,10]==0; gd=lambda j:np.clip(np.round((zat(w[np_,j],w[np_,j+1])-w[np_,4])*8),0,255); W['s'][np_,2]=gd(0) if np_.any() else 0; W['s'][np_,3]=gd(2) if np_.any() else 0; sec['w']=W.tobytes()
    v=np.vstack(m.v) if m.v else np.zeros((0,11)); V=np.zeros(len(v),[('p','<i2',2),('z','<u2'),('m','u1'),('q','u1'),('n','i1',4),('c','u1',4)])
    V['p']=np.clip(np.round((v[:,:2]-[cx,cy])*16),-32768,32767); V['z']=np.clip(np.round((v[:,2]+64)*64),0,65535); V['m']=v[:,3]; V['n'][:,:3]=np.round(v[:,4:7]*127); V['c'][:,:3]=np.clip(v[:,7:10],0,255); V['c'][:,3]=v[:,10]; sec['v']=V.tobytes(); sec['i']=(np.concatenate(m.i) if m.i else np.zeros(0,'u4')).astype('<u4').tobytes()
    far(m,nm,W,V,np.concatenate(m.i) if m.i else np.zeros(0,'u4'),lod,cx,cy); sec['p']=m.ptab.tobytes()
    S_=streets.surfaces(d,bx); GD,FN=streets.gardens(d,bx,S_); gb,_=streets.pack(d,bx,S_,streets.paint(d,bx,S_[4],S_[0]),GD,FN); open(os.path.join(OUT,'t',nm+'_g.bin.gz'),'wb').write(gzip.compress(gb,6)); R_,W_,F_=textures(d,bx,nm,S_[0]); tr_=trees(d,bx,R_,W_,F_,S_[2],GD); sec['t']=tr_.tobytes()
    box=shapely.box(*bx); rd=[]
    for q in d['road']:
        c3=q['c3'] if q['t']!='t' else None
        if c3 is None or len(c3)<2: continue
        for g_ in shapely.get_parts(shapely.intersection(shapely.linestrings(c3),box)):       # every tile holds exactly its own stretch
            if g_.geom_type=='LineString' and g_.length>.3: rd.append([q['c'],round(q['w'],1),q['t'],int(q['ow']),q['n'] or '',np.round((shapely.get_coordinates(g_,include_z=True)-[cx,cy,0])*10).astype(int).ravel().tolist()])
    hd={'ix':ix,'iy':iy,'full':d['full'],'lod':lod,'zmax':float(max(h.max(),(w[:,5].max() if len(w) else 0),(v[:,2].max() if len(v) else 0))),'zmin':float(h.min()),'nb':int(d['b']['asia'].sum()),'nt':len(tr_),'np':len(m.ptab)//2,'pg':npg,'sg':sg}
    off=0; hd['sec']={}
    for k,b in sec.items(): b+=b'\0'*(-len(b)%4); sec[k]=b; hd['sec'][k]=[off,len(b)]; off+=len(b)
    j=json.dumps(hd).encode(); j+=b' '*(-len(j)%4)
    open(os.path.join(OUT,'t',nm+'.bin.gz'),'wb').write(gzip.compress(struct.pack('<I',len(j))+j+b''.join(sec.values()),6)); open(os.path.join(OUT,'t',nm+'_r.json.gz'),'wb').write(gzip.compress(json.dumps(rd,ensure_ascii=False,separators=(',',':')).encode(),6))
    return [ix,iy,int(d['full']),round(hd['zmin']),round(hd['zmax']),npg],dict(ph=len(m.photo),sg=sg,b=hd['nb'],w=len(w),v=len(v),i=len(sec['i'])//4,t=hd['nt'],s=time.time()-t0)
def safe(n):
    try: return (n,*run(n))
    except Exception as e:
        import traceback; return n,None,traceback.format_exc()[-400:]
if __name__=='__main__':
    from multiprocessing import Pool
    os.makedirs(os.path.join(OUT,'t'),exist_ok=True); L=[f'{a}_{b}' for a,b,_ in json.load(open(os.path.join(WORK,'tiles.json')))]
    if len(sys.argv)>1: L=sys.argv[1:]
    t0=time.time(); L.sort(key=lambda n:-os.path.getsize(os.path.join(WORK,'tiles',n+'.pkl'))); tot=collections.Counter(); T_=[]
    import ctypes
    class M_(ctypes.Structure): _fields_=[('n',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(k,ctypes.c_ulonglong) for k in('tot','free','a','b','c','d','e')]
    ms=M_(); ms.n=ctypes.sizeof(M_); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)); nw=max(2,min(8,len(L),int((ms.free/2**30-1.5)/.75))); print('workers',nw,flush=True)
    with Pool(nw,init) as p:
        bad=[]
        for a,(nm_r,q,s) in enumerate(p.imap_unordered(safe,L)):
            if q is None: bad.append(nm_r); print('FAILED',nm_r,s,flush=True); continue
            T_.append(q); tot.update(s)
            if a%100==0: print(a,'/',len(L),round(time.time()-t0),'s',flush=True)
    tl=os.path.join(WORK,'tilelist.json')
    if len(sys.argv)>1 and os.path.exists(tl): new={(q[0],q[1]) for q in T_}; T_+=[q for q in json.load(open(tl)) if (q[0],q[1]) not in new]      # some tiles only: keep the others' entries
    json.dump(T_,open(tl,'w'))
    print({k:round(v) for k,v in tot.items()},'wall time',round(time.time()-t0),'s')
    if bad: print(len(bad),'tiles failed:',*bad); sys.exit(1)
