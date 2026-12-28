"""Final terrain (coast, lakes), road network with bridge decks, and a per-tile split of every layer."""
import pickle,time,json,collections,numpy as np,shapely,shapely.ops,shapely.geometry,cv2
from shapely import STRtree
from rasterio.features import rasterize
from rasterio.transform import from_origin
from common import *
t0=time.time(); log=lambda *a:print(f'[{time.time()-t0:4.0f}s]',*a,flush=True)
L=lambda n:pickle.load(open(os.path.join(WORK,n+'.pkl'),'rb'))
dist,asia=L('asia'); water=L('water'); land=L('land'); lu=L('land_use'); infra=L('infrastructure'); seg=L('segment'); B=L('buildings'); parts=L('parts')
poly=lambda a:a['g'].geom_type in('Polygon','MultiPolygon')
# ---------- terrain
z=np.load(os.path.join(WORK,'dem10.npy')); ny,nx=z.shape
sea=shapely.union_all([shapely.make_valid(a['g']) for a in water if a['subtype']=='ocean' and poly(a)])
R=5; H,W=(Y1-Y0)//R+2,(X1-X0)//R+2                       # pixel centres every 5 m, aligned to 10 m nodes
m=rasterize([(sea,1)],out_shape=(H,W),transform=from_origin(X0-R/2,Y1+R/2,R,R),dtype='u1')
sd=(cv2.distanceTransform(1-m,cv2.DIST_L2,5)-cv2.distanceTransform(m,cv2.DIST_L2,5)); sd=cv2.GaussianBlur(sd,(0,0),1.0)[::2,::2][:ny,:nx]*R; log('sea',m.mean())
z=cv2.GaussianBlur(z,(0,0),1.0)
l=sd>0; z=np.where(l,np.minimum(np.maximum(z,np.minimum(1.4,sd*.14)),sd*1.0+.4),np.maximum(sd*.16,-28)).astype('f4')
lakes=[a['g'] for a in water if poly(a) and a['subtype'] in('water','lake','reservoir','pond','human_made') and a['class'] not in('swimming_pool','dock') and a['g'].area>1500 and not a['g'].intersects(sea)]
lab=rasterize([(g,i+1) for i,g in enumerate(lakes)],out_shape=z.shape,transform=from_origin(X0-5,Y1+5,G,G),dtype='i4',all_touched=True)
from scipy import ndimage as nd
ob=nd.find_objects(lab)
for i,s in enumerate(ob):
    if s is None: continue
    s=tuple(slice(max(0,q.start-3),q.stop+3) for q in s); M=lab[s]==i+1; lev=np.percentile(z[s][M],25); ring=cv2.dilate(M.astype('u1'),np.ones((5,5)))>0
    v=z[s]; v[ring&~M]=np.maximum(v[ring&~M],lev+.3); v[M]=lev
np.save(os.path.join(WORK,'z.npy'),z); log('lakes',len(lakes),'range',z.min(),z.max())
def zat(x,y):
    u=np.clip((np.asarray(x)-X0)/G,0,nx-1.001); v=np.clip((Y1-np.asarray(y))/G,0,ny-1.001); i=v.astype(int); j=u.astype(int); fu=u-j; fv=v-i
    return (z[i,j]*(1-fu)+z[i,j+1]*fu)*(1-fv)+(z[i+1,j]*(1-fu)+z[i+1,j+1]*fu)*fv
# ---------- roads
Wd=dict(motorway=11.5,trunk=10.5,primary=9,secondary=8.5,tertiary=7.5,residential=6,living_street=5,unclassified=6,service=4,unknown=4,track=3,footway=2,path=1.6,steps=2.2,pedestrian=5,cycleway=2.2,bridleway=2)
near=asia.buffer(3500); shapely.prepare(near)
P=[]                                                       # road pieces
def rng(fl,name,n):
    out=[]
    for f in fl or []:
        if name in (f.get('values') or []): b=f.get('between') or [0,1]; out.append((b[0] or 0,1 if b[1] is None else b[1]))
    return out
for a in seg:
    if a['subtype'] not in('road','rail') or a['g'].geom_type!='LineString' or not near.intersects(a['g']): continue
    rail=a['subtype']=='rail'; fl=a['rail_flags'] if rail else a['road_flags']; g=a['g']
    if rail and a['class'] in('subway','funicular','monorail') and not any('is_tunnel' in (f.get('values') or []) for f in fl or []) and a['class']!='subway': pass
    br,tn=rng(fl,'is_bridge',0),rng(fl,'is_tunnel',0); link=a['subclass']=='link' or bool(rng(fl,'is_link',0))
    lv=max([r.get('value') or 0 for r in a['level_rules'] or []]+[0]); neg=min([r.get('value') or 0 for r in a['level_rules'] or []]+[0])
    ow=any((r.get('access_type')=='denied' and ((r.get('when') or {}).get('heading')=='backward')) for r in a['access_restrictions'] or [])
    w=4.5 if rail else Wd.get(a['class'],4)
    if not rail:
        if link: w=6
        elif a['class'] in('primary','secondary','trunk') and not ow: w+=3
        elif ow and a['class']=='residential': w=5
        ws=[r.get('value') for r in a['width_rules'] or [] if r.get('value')]
        if ws and 1<ws[0]<40: w=ws[0]
    cuts=sorted({0.,1.,*[x for q in br+tn for x in q]})
    for c0,c1 in zip(cuts,cuts[1:]):
        if c1-c0<1e-6: continue
        mid=(c0+c1)/2; t='b' if any(p<=mid<=q for p,q in br) else 't' if any(p<=mid<=q for p,q in tn) else 'g'
        if rail and a['class']=='subway' and t=='g' and neg<0: t='t'
        s=shapely.ops.substring(g,c0,c1,normalized=True) if (c0,c1)!=(0.,1.) else g
        if s.length>.5: P.append(dict(g=s,t=t,c='rail' if rail else a['class'],w=float(w),n=a['name'],ow=ow,lv=lv,link=link))
log('road pieces',len(P),collections.Counter(p['t'] for p in P))
# bridge decks: node heights relaxed between ground ends, then lifted for clearance at <=6 % grade
br=[p for p in P if p['t']=='b']; key=lambda c:(round(c[0],1),round(c[1],1)); node={}; E=[]
for p in br:
    c=shapely.get_coordinates(p['g']); ks=[]
    for q in(c[0],c[-1]): ks.append(node.setdefault(key(q),len(node)))
    E.append((ks[0],ks[1],p['g'].length))
nc=np.zeros((len(node),2)); 
for k,i in node.items(): nc[i]=k
gnd=np.zeros(len(node),bool)
for p in P:
    if p['t']=='b': continue
    c=shapely.get_coordinates(p['g'])
    for q in c if len(c)<400 else c[[0,-1]]:
        i=node.get(key(q)); 
        if i is not None: gnd[i]=True
deg=np.bincount(np.array([e[:2] for e in E]).ravel(),minlength=len(node)); gnd|=deg==1
nz=zat(nc[:,0],nc[:,1]); fix=nz.copy(); nz=np.maximum(nz,1); D_=np.where(gnd,0,1e9); e=np.array([x[:2] for x in E]); le=np.array([x[2] for x in E])
for _ in range(400):
    np.minimum.at(D_,e[:,0],D_[e[:,1]]+le); np.minimum.at(D_,e[:,1],D_[e[:,0]]+le)
    a_=np.zeros(len(node)); b_=np.zeros(len(node)); w_=1/np.maximum(le,1); np.add.at(a_,e[:,0],w_*nz[e[:,1]]); np.add.at(a_,e[:,1],w_*nz[e[:,0]]); np.add.at(b_,e[:,0],w_); np.add.at(b_,e[:,1],w_)
    nz=np.where(gnd,nz,a_/b_)
def dens(g,s):
    n=max(1,int(np.ceil(g.length/s))); return shapely.get_coordinates(shapely.line_interpolate_point(g,np.linspace(0,g.length,n+1)))
# --- clearance: where a bridge crosses another road or railway, lift the deck and let the approaches climb to it
CAR=lambda p:p['c'] not in('rail','footway','path','steps','cycleway','pedestrian','track','bridleway')
gr=[p for p in P if p['t']=='g']; gt=STRtree([p['g'] for p in gr]); q0,q1=gt.query([p['g'] for p in br],predicate='intersects')
comp=np.arange(len(node))
def find(i):
    while comp[i]!=i: comp[i]=comp[comp[i]]; i=comp[i]
    return i
for i,j,_ in E: comp[find(i)]=find(j)
need=collections.defaultdict(float); crossed=set(); ncr=0
for k,g_ in zip(q0,q1):
    p,u=br[k],gr[g_]; x=p['g'].intersection(u['g']); i,j,ln=E[k]
    for pt in ([x] if x.geom_type=='Point' else [y for y in getattr(x,'geoms',[]) if y.geom_type=='Point']):
        t=p['g'].project(pt); 
        if min(t,ln-t)<2.5 or p['g'].length>900: continue
        f=t/ln; clr=1.2+(6.2 if u['c']=='rail' else 4.7 if CAR(u) else 2.7); need[find(i)]=max(need[find(i)],float(zat(pt.x,pt.y))+clr-(nz[i]*(1-f)+nz[j]*f)); crossed.add(id(u)); ncr+=1
R0={c_:min(v,7.5) for c_,v in need.items() if v>.3}; log('crossings under bridges',ncr,'bridge groups lifted',len(R0),'median lift',round(float(np.median(list(R0.values()))),1))
GRADE=.075; lift=np.array([R0.get(find(i),0.) for i in range(len(node))])
adj=collections.defaultdict(list); bn=shapely.STRtree(shapely.points(nc[lift>0])); 
cand=[p for p in gr if CAR(p) and id(p) not in crossed]; cg=np.array([p['g'] for p in cand],object); hit=np.unique(bn.query(cg,predicate='dwithin',distance=120)[0])
for k in hit:
    c=shapely.get_coordinates(cg[k]); l=np.hypot(*np.diff(c,axis=0).T); ks=[key(v) for v in c]
    for a_,b_,w_ in zip(ks,ks[1:],l): adj[a_].append((b_,w_)); adj[b_].append((a_,w_))
import heapq; rise={}; hq=[(-lift[i],k) for k,i in node.items() if lift[i]>0 and gnd[i]]; heapq.heapify(hq)
while hq:
    v,k=heapq.heappop(hq); v=-v
    if v<=rise.get(k,0)+1e-6: continue
    rise[k]=v
    for q,w_ in adj[k]:
        if v-GRADE*w_>rise.get(q,0)+.05: heapq.heappush(hq,(-(v-GRADE*w_),q))
for p,(i,j,ln) in zip(br,E):
    c=dens(p['g'],6); s=np.linspace(0,ln,len(c)); f=s/ln; q=(nz[i]+lift[i])*(1-f)+(nz[j]+lift[j])*f; tz=zat(c[:,0],c[:,1]); dg=np.minimum(D_[i]+s,D_[j]+ln-s)
    q=np.maximum(q,np.maximum(tz,0)+np.minimum(1.2,.05*dg)); p['c3']=np.column_stack([c,q])
new=[]; nr=0
for k in hit:                                      # split approach roads into raised ramp and normal ground part
    p=cand[k]; c=shapely.get_coordinates(p['g']); r=np.array([rise.get(key(v),0.) for v in c])
    if r.max()<.25: continue
    L_=np.r_[0,np.cumsum(np.hypot(*np.diff(c,axis=0).T))]; n_=max(1,int(np.ceil(L_[-1]/5))); s=np.unique(np.r_[np.linspace(0,L_[-1],n_+1),L_]); s=s[np.r_[True,np.diff(s)>.05]]; pts=np.column_stack([np.interp(s,L_,c[:,0]),np.interp(s,L_,c[:,1])])
    rr=np.zeros(len(s)); 
    for v,l0 in zip(r,L_): rr=np.maximum(rr,v-GRADE*np.abs(s-l0))
    up=rr>.12; e_=np.flatnonzero(np.diff(up.astype(int)))+1; parts_=np.split(np.arange(len(s)),e_); z_=zat(pts[:,0],pts[:,1])+rr
    for w_ in parts_:
        lo,hi_=w_[0],w_[-1]
        if up[lo]: lo=max(0,lo-1); hi_=min(len(s)-1,hi_+1)
        if hi_<=lo: continue
        sl=slice(lo,hi_+1); q=dict(p); q['g']=shapely.linestrings(pts[sl]); q['t']='r' if up[w_[0]] else 'g'; q['c3']=np.column_stack([pts[sl],z_[sl]]); new.append(q); nr+=up[w_[0]]
    p['dead']=True
P=[p for p in P if not p.get('dead')]+new; log('ramp pieces',int(nr))
BIG={'15T':((-31084,5558),(-30420.5,4705.5),62,67),'FSM':((-28991,10163.5),(-27906.5,10226),65,69),'YSS':((-24775,22954),(-23571,22224),82,86)}  # tower centres, deck z at towers / midspan
for p in br:
    for k,(A,Q,zt,zm) in BIG.items():
        A,Q=np.array(A,float),np.array(Q,float); ln=np.hypot(*(Q-A)); d=(Q-A)/ln
        if p['g'].length<900 or p['g'].distance(shapely.Point((A+Q)/2))>40: continue
        c=p['c3']; u=((c[:,:2]-A)@d)/ln; z0,z1=(c[0,2],c[-1,2]) if u[0]<u[-1] else (c[-1,2],c[0,2]); lo,hi_=u.min(),u.max()
        mid=zt+(zm-zt)*4*u*(1-u); e0=z0+(zt-z0)*np.clip((u-lo)/max(-lo,1e-6),0,1); e1=z1+(zt-z1)*np.clip((hi_-u)/max(hi_-1,1e-6),0,1)
        c[:,2]=np.where(u<0,e0,np.where(u>1,e1,mid)); p['big']=k; log('big',k,p['c'],round(p['g'].length),'ends',round(z0),round(z1))
for p in P:
    if p['t'] not in('b','r') and 'c3' not in p: c=dens(p['g'],12) if p['t']=='g' else shapely.get_coordinates(p['g']); p['c3']=np.column_stack([c,zat(c[:,0],c[:,1])])
# ---------- split
pickle.dump(P,open(os.path.join(WORK,'roads.pkl'),'wb'),4)
tiles={}; boxes=[]; ids=[]
for iy in range(NY):
    for ix in range(NX): boxes.append(shapely.box(X0+ix*T,Y0+iy*T,X0+ix*T+T,Y0+iy*T+T)); ids.append((ix,iy))
boxes=np.array(boxes,object); shapely.prepare(asia); land3=asia.buffer(2500); shapely.prepare(land3)
hi=shapely.intersects(land3,boxes); full=shapely.intersects(asia,boxes); log('tiles hi-res',hi.sum(),'with city',full.sum())
bufb=shapely.buffer(boxes,40,join_style='mitre')
def split(gs): 
    t=STRtree(gs); q=t.query(bufb[hi],predicate='intersects'); o=collections.defaultdict(list)
    for a,b in zip(*q): o[a].append(b)
    return o
hid=np.where(hi)[0]
S=dict(road=split([p['g'] for p in P]),water=split([a['g'] for a in water]),land=split([a['g'] for a in land]),lu=split([a['g'] for a in lu]),infra=split([a['g'] for a in infra]))
cen=shapely.get_coordinates(shapely.centroid(B['g'])); bt=((cen[:,1]-Y0)//T).astype(int)*NX+((cen[:,0]-X0)//T).astype(int); order=np.argsort(bt,kind='stable'); st=np.searchsorted(bt[order],np.arange(NX*NY+1))
allb=split(B['g'])
os.makedirs(os.path.join(WORK,'tiles'),exist_ok=True)
bid=collections.defaultdict(list)
for p in parts: bid[p['building_id']].append(p)
for a,k in enumerate(hid):
    ix,iy=ids[k]; o=order[st[k]:st[k+1]]
    d={n:[{x:y for x,y in src[i].items() if x in('g','t','c','w','n','ow','lv','link','c3','big','subtype','class','name','height')} for i in S[n].get(a,[])] for n,src in(('road',P),('water',water),('land',land),('lu',lu),('infra',infra))}
    d['b']={q:B[q][o] for q in B}; d['bfoot']=B['g'][allb.get(a,[])]; d['parts']={i:bid[i] for i in B['id'][o] if i in bid}; d['ix'],d['iy'],d['full']=ix,iy,bool(full[k])
    pickle.dump(d,open(os.path.join(WORK,'tiles',f'{ix}_{iy}.pkl'),'wb'),4)
json.dump([[*ids[k],bool(full[k])] for k in hid],open(os.path.join(WORK,'tiles.json'),'w')); log('done')
