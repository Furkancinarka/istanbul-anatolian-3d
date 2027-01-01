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
# roads at ground level always stand on land: quays and fills that the mapped coastline cuts through are given back to the land
def onland():
    out=[]
    for a in seg:
        if a['subtype'] not in('road','rail') or a['g'].geom_type!='LineString' or not near_.intersects(a['g']): continue
        cut=sorted([tuple(f['between']) if f.get('between') else (0.,1.) for f in ((a['road_flags'] if a['subtype']=='road' else a['rail_flags']) or []) if 'is_bridge' in (f.get('values') or []) or 'is_tunnel' in (f.get('values') or [])]); p0=0.
        for c0,c1 in cut+[(1.,1.)]:
            if c0-p0>1e-6: out.append((shapely.ops.substring(a['g'],p0,c0,normalized=True),a['class'],a['subtype'],a,p0,c0))
            p0=max(p0,c1)
    return out
def spans():                                            # the mapped bridges themselves
    o=[]
    for a in seg:
        if a['subtype'] in('road','rail') and a['g'].geom_type=='LineString':
            for f in (a['road_flags'] if a['subtype']=='road' else a['rail_flags']) or []:
                if 'is_bridge' in (f.get('values') or []): b=f.get('between') or [0,1]; o.append(shapely.ops.substring(a['g'],b[0] or 0,1 if b[1] is None else b[1],normalized=True))
    return np.array(o,object)
near_=asia.buffer(3500); shapely.prepare(near_); gl_=[q for q in onland() if q[1] not in('subway',)]; ga=np.array([q[0] for q in gl_],object); hw0=np.array([13. if q[1] in('motorway','trunk','primary','secondary') else 9. if q[2]=='rail' or q[1] in('tertiary','residential','unclassified','living_street') else 6. for q in gl_])
wet=[a for a in water if poly(a) and a['class'] not in('swimming_pool','dock')]; wm=rasterize([(shapely.make_valid(a['g']),i+1) for i,a in enumerate(wet)],out_shape=((Y1-Y0)//5,(X1-X0)//5),transform=from_origin(X0,Y1,5,5),dtype='i4',all_touched=True)
ll=shapely.length(ga); ns=np.maximum(2,np.ceil(ll/4).astype(int)+1); ow_=np.repeat(np.arange(len(ga)),ns); ks=np.arange(len(ow_))-np.repeat(np.cumsum(ns)-ns,ns); pt_=shapely.get_coordinates(shapely.line_interpolate_point(ga[ow_],ks/(ns[ow_]-1),normalized=True))
r_=((Y1-pt_[:,1])/5).astype(int); c_=((pt_[:,0]-X0)/5).astype(int); ok_=(r_>=0)&(c_>=0)&(r_<wm.shape[0])&(c_<wm.shape[1]); hit_=np.zeros(len(ow_),'i4'); hit_[ok_]=wm[r_[ok_],c_[ok_]]
wl=np.bincount(ow_,weights=(hit_>0)*(ll/(ns-1))[ow_],minlength=len(ga)); fill=collections.defaultdict(set); good=(wl>0)&(wl<250)
# a lane or tram track mapped beside a bridge without its bridge tag belongs on the bridge, not on a strip of made-up land
sp_=spans(); wetp=hit_>0; dd_=np.full(len(ow_),99.); ix_,d2_=STRtree(sp_).query_nearest(shapely.points(pt_[wetp]),max_distance=28,return_distance=True,all_matches=False); dd_[np.flatnonzero(wetp)[ix_[0]]]=d2_
nw_=np.bincount(ow_,weights=wetp,minlength=len(ga)); nb_=np.bincount(ow_,weights=wetp&(dd_<28),minlength=len(ga)); beside=(wl>22)&(nb_>.6*nw_); nbes=0
for o_ in np.flatnonzero(beside):
    k_=np.flatnonzero((ow_==o_)&wetp) if False else np.arange(np.searchsorted(ow_,o_),np.searchsorted(ow_,o_,'right')); k_=k_[wetp[k_]]; f0=ks[k_[0]]/(ns[o_]-1); f1=ks[k_[-1]]/(ns[o_]-1); mg=4/ll[o_]; _,_,sub_,a_,p0,c0=gl_[o_]
    fl_={'values':['is_bridge'],'between':[p0+(c0-p0)*max(0.,f0-mg),p0+(c0-p0)*min(1.,f1+mg)]}; n_='road_flags' if sub_=='road' else 'rail_flags'; a_[n_]=list(a_[n_] if a_[n_] is not None else [])+[fl_]; nbes+=1
good&=~beside; nfill=int(good.sum()); log('lanes beside bridges put on the bridge',nbes,'left over open water',int(((wl>=250)&~beside).sum()))
for o_,h_ in set(zip(ow_[hit_>0].tolist(),hit_[hit_>0].tolist())):
    if good[o_]: fill[h_-1].add(o_)
log('shore roads found',nfill)
for j_,f_ in fill.items():
    f_=list(f_); g_=shapely.difference(shapely.make_valid(wet[j_]['g']),shapely.union_all(shapely.buffer(ga[f_],hw0[f_],quad_segs=2))); pp=[q for q in shapely.get_parts(g_) if q.geom_type=='Polygon' and q.area>40]
    wet[j_]['g']=shapely.multipolygons(pp) if pp else shapely.Polygon()
del wm
water=[a for a in water if not a['g'].is_empty]; sea=shapely.union_all([shapely.make_valid(a['g']) for a in water if a['subtype']=='ocean' and poly(a)]); log('roads given solid ground at the water',nfill,'water bodies changed',len(fill))
R=5; H,W=(Y1-Y0)//R+2,(X1-X0)//R+2                       # pixel centres every 5 m, aligned to 10 m nodes
m=rasterize([(sea,1)],out_shape=(H,W),transform=from_origin(X0-R/2,Y1+R/2,R,R),dtype='u1')
sd=(cv2.distanceTransform(1-m,cv2.DIST_L2,5)-cv2.distanceTransform(m,cv2.DIST_L2,5)); sd=cv2.GaussianBlur(sd,(0,0),1.0)[::2,::2][:ny,:nx]*R; log('sea',m.mean())
z=cv2.GaussianBlur(z,(0,0),1.0)
l=sd>0; z=np.where(l,np.minimum(np.maximum(z,np.minimum(1.3,.25+sd*.17)),sd*1.0+.4),np.maximum(sd*.16,-28)).astype('f4')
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
CAR=lambda p:p['c'] not in('rail','footway','path','steps','cycleway','pedestrian','track','bridleway')
# --- tunnels: short or flat underpasses become ordinary connected streets, the others keep a portal at each end
kn=lambda c:(round(float(c[0]),1),round(float(c[1]),1))
def tunnels():
    T=[p for p in P if p['t']=='t' and CAR(p)]; par=list(range(len(T))); nd={}
    def f(i):
        while par[i]!=i: i=par[i]
        return i
    for i,p in enumerate(T):
        for e in(0,-1):
            k=kn(p['g'].coords[e])
            if k in nd: par[f(i)]=f(nd[k])
            nd[k]=i
    C=collections.defaultdict(list)
    for i,p in enumerate(T): C[f(i)].append(p)
    return list(C.values())
ends_=collections.Counter(kn(p['g'].coords[e]) for p in P if CAR(p) and p['t']!='t' for e in(0,-1)); bt_=STRtree(B['g']); flat_=0
for g in tunnels():
    LN=sum(p['g'].length for p in g); ex=hit_=0.
    for p in g:
        l_=p['g']; s_=np.arange(0,l_.length+1,4); q=shapely.get_coordinates(shapely.line_interpolate_point(l_,s_)); h_=zat(q[:,0],q[:,1]); a_,b_=(float(zat(*l_.coords[e][:2])) for e in(0,-1)); ex=max(ex,(h_-(a_+(b_-a_)*s_/max(l_.length,1))).max()); hit_=max(hit_,max([shapely.intersection(l_,B['g'][j]).length for j in bt_.query(l_,predicate='intersects')],default=0))
    if LN<600 and ex<3 and hit_<=3:
        for p in g: p['t']='g'; p['lv']=0; p['was_t']=True
        flat_+=1
log('underpasses joined to the street network',flat_,'tunnels left',len(tunnels()))
# --- streets never run through walls: narrow each one to the room its real buildings leave
cars=[p for p in P if p['t']=='g' and CAR(p)]; cg_=np.array([p['g'] for p in cars],object); cl_=shapely.length(cg_)
def along(step):
    n=np.maximum(2,np.ceil(cl_/step).astype(int)+1); own=np.repeat(np.arange(len(cars)),n); k=np.arange(len(own))-np.repeat(np.cumsum(n)-n,n); return own,shapely.get_coordinates(shapely.line_interpolate_point(cg_[own],k/(n[own]-1),normalized=True))
own,xy=along(6); sol=~B['ug']&~np.isin(B['cls'],['roof','greenhouse'])&(B['mh']<3); d_=np.full(len(xy),12.); i_,dd=STRtree(B['g'][sol]).query_nearest(shapely.points(xy),max_distance=12,return_distance=True,all_matches=False); d_[i_[0]]=dd
o_=np.lexsort((d_,own)); st_=np.searchsorted(own[o_],np.arange(len(cars))); n_=np.bincount(own,minlength=len(cars)); room=2*d_[o_][st_+(n_*.15).astype(int)]-.7; nar=0
for p,r_ in zip(cars,room):
    w_=float(np.clip(r_,3.,max(3.,p['w']))); nar+=w_<p['w']-.3; p['w']=min(p['w'],w_)
log('streets narrowed to fit between buildings',nar)
# --- level the ground across every street (10 m grid), so that streets do not lean sideways on hills
from scipy.spatial import cKDTree
own,xy=along(4); hw_=np.array([p['w']/2 for p in cars])[own]; zb=cv2.GaussianBlur(z,(0,0),1.3); inb=(xy[:,0]>X0)&(xy[:,0]<X1)&(xy[:,1]>Y0)&(xy[:,1]<Y1); xy,hw_=xy[inb],hw_[inb]
def smp(A_,x,y):
    u=np.clip((x-X0)/G,0,nx-1.001); v=np.clip((Y1-y)/G,0,ny-1.001); i=v.astype(int); j=u.astype(int); fu=u-j; fv=v-i; return (A_[i,j]*(1-fu)+A_[i,j+1]*fu)*(1-fv)+(A_[i+1,j]*(1-fu)+A_[i+1,j+1]*fu)*fv
zr=smp(zb,xy[:,0],xy[:,1]); M=np.zeros(z.shape,'u1'); M[np.clip(np.round((Y1-xy[:,1])/G).astype(int),0,ny-1),np.clip(np.round((xy[:,0]-X0)/G).astype(int),0,nx-1)]=1; M=cv2.dilate(M,np.ones((7,7),'u1'))&l&(lab==0)
ri,ci=np.nonzero(M); q_=np.column_stack([X0+ci*G,Y1-ri*G]); tr_=cKDTree(xy)
for a_ in range(0,len(q_),400000):
    e_=slice(a_,a_+400000); dk,ik=tr_.query(q_[e_],k=6,workers=6); wk=np.exp(-(dk-dk[:,:1])/1.5); v_=(zr[ik]*wk).sum(1)/wk.sum(1); t_=np.clip((hw_[ik[:,0]]+19-dk[:,0])/10,0,1); t_=t_*t_*(3-2*t_); r_,c_=ri[e_],ci[e_]; z[r_,c_]=np.minimum(z[r_,c_]*(1-t_)+np.maximum(v_,np.minimum(.9,z[r_,c_]))*t_,sd[r_,c_]+.4)
k_=smp(z,xy[:,0],xy[:,1])<.75; u_,v_=(xy[k_,0]-X0)/G,(Y1-xy[k_,1])/G
for a_ in(0,1):
    for b_ in(0,1): r_,c_=np.clip(v_.astype(int)+a_,0,ny-1),np.clip(u_.astype(int)+b_,0,nx-1); z[r_,c_]=np.maximum(z[r_,c_],1.)      # no street dips below the water
np.save(os.path.join(WORK,'z.npy'),z); log('ground levelled at',len(q_),'points, lifted out of the water',int(k_.sum()))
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
nz=zat(nc[:,0],nc[:,1]); fix=nz.copy(); nz=np.where(gnd,nz,np.maximum(nz,1)); D_=np.where(gnd,0,1e9); e=np.array([x[:2] for x in E]); le=np.array([x[2] for x in E])
for _ in range(400):
    np.minimum.at(D_,e[:,0],D_[e[:,1]]+le); np.minimum.at(D_,e[:,1],D_[e[:,0]]+le)
    a_=np.zeros(len(node)); b_=np.zeros(len(node)); w_=1/np.maximum(le,1); np.add.at(a_,e[:,0],w_*nz[e[:,1]]); np.add.at(a_,e[:,1],w_*nz[e[:,0]]); np.add.at(b_,e[:,0],w_); np.add.at(b_,e[:,1],w_)
    nz=np.where(gnd,nz,a_/b_)
# --- clearance: a deck that crosses another road or railway has to be high enough there. The height needed spreads from the crossing along decks and
# streets alike, falling at the normal grade; wherever something has to stay on the ground (dead ends, footways, the street passing below) it is capped
# by a steeper climb from there. One height per junction, so a deck and the street it joins always meet.
GR_=lambda p:.035 if p['c']=='rail' else .07 if CAR(p) else .45
CP_=lambda p:.06 if p['c']=='rail' else .15 if CAR(p) else .6
import heapq
gr=[p for p in P if p['t']=='g']; gt=STRtree([p['g'] for p in gr]); q0,q1=gt.query([p['g'] for p in br],predicate='intersects'); peak=collections.defaultdict(list); low=collections.defaultdict(list); want={}; ncr=0
def up_(d,k,v):
    if v>d.get(k,0)+.02: d[k]=v; return True
for k,g_ in zip(q0,q1):
    p,u=br[k],gr[g_]; x=p['g'].intersection(u['g']); i,j,ln=E[k]
    if p['g'].length>900: continue
    for pt in ([x] if x.geom_type=='Point' else [y for y in getattr(x,'geoms',[]) if y.geom_type=='Point']):
        t=p['g'].project(pt); tu=u['g'].project(pt)
        if min(t,ln-t)<2.5: continue
        f=t/ln; clr=1.2+(6.2 if u['c']=='rail' else 4.7 if CAR(u) else 2.7); h=min(7.5,float(zat(pt.x,pt.y))+clr-(nz[i]*(1-f)+nz[j]*f)); low[id(u)].append(tu); ncr+=1
        if h>.3: peak[k].append((t,h))
nk=[None]*len(node)
for k_,i in node.items(): nk[i]=k_
adj=collections.defaultdict(list)                          # node -> (node, length, grade, cap grade)
for k,(p,(i,j,ln)) in enumerate(zip(br,E)): a_,b_=nk[i],nk[j]; g1,g2=GR_(p),CP_(p); adj[a_].append((b_,ln,g1,g2)); adj[b_].append((a_,ln,g1,g2))
seed=[nk[i] for k in peak for i in E[k][:2]]; cand=[p for p in gr if CAR(p) or p['c']=='rail']; cg=np.array([p['g'] for p in cand],object)
hit=np.unique(STRtree(shapely.points(np.array(seed))).query(cg,predicate='dwithin',distance=260)[0]); cap={}; touch=set()
for k in hit:
    p=cand[k]; c=shapely.get_coordinates(p['g']); l=np.hypot(*np.diff(c,axis=0).T); ks=[key(v) for v in c]; L_=np.r_[0,np.cumsum(l)]; g1,g2=GR_(p),CP_(p)
    for a_,b_,w_ in zip(ks,ks[1:],l): adj[a_].append((b_,w_,g1,g2)); adj[b_].append((a_,w_,g1,g2))
    touch.update(ks)
    for tu in low.get(id(p),[]):
        for a_,l0 in zip(ks,L_): cap[a_]=min(cap.get(a_,99.),g2*max(0.,abs(l0-tu)-7))
for i,a_ in enumerate(nk):
    if a_ not in touch and (gnd[i] or deg[i]==1): cap[a_]=0.        # dead end, or only footways join here: stays on the ground
    elif deg[i]==1 and a_ not in touch: cap[a_]=0.
for a_ in touch:
    if len(adj[a_])==1: cap[a_]=0.                              # the loose end of a lane
hq=[(v,a_) for a_,v in cap.items()]; heapq.heapify(hq)
while hq:
    v,a_=heapq.heappop(hq)
    if v>cap.get(a_,99.)+1e-9 or v>9: continue
    for b_,w_,_,g2 in adj[a_]:
        if v+g2*w_<cap.get(b_,99.)-1e-6: cap[b_]=v+g2*w_; heapq.heappush(hq,(cap[b_],b_))
rise={}
for k,L_ in peak.items():
    i,j,ln=E[k]; g1=GR_(br[k])
    for t,h in L_: up_(rise,nk[i],h-g1*t); up_(rise,nk[j],h-g1*(ln-t))
for a_ in list(rise): rise[a_]=min(rise[a_],cap.get(a_,99.))
hq=[(-v,a_) for a_,v in rise.items()]; heapq.heapify(hq)
while hq:
    v,a_=heapq.heappop(hq); v=-v
    if v<rise.get(a_,0)-1e-9: continue
    for b_,w_,g1,_ in adj[a_]:
        q=min(v-g1*w_,cap.get(b_,99.))
        if q>.02 and up_(rise,b_,q): heapq.heappush(hq,(-q,b_))
def dens(g,s):
    n=max(1,int(np.ceil(g.length/s))); return shapely.get_coordinates(shapely.line_interpolate_point(g,np.linspace(0,g.length,n+1)))
short=0
for k,(p,(i,j,ln)) in enumerate(zip(br,E)):
    c=dens(p['g'],6); s=np.linspace(0,ln,len(c)); f=s/ln; g1,g2=GR_(p),CP_(p); ri,rj=rise.get(nk[i],0.),rise.get(nk[j],0.); w_=np.maximum(np.maximum(ri-g1*s,rj-g1*(ln-s)),0)
    for t,h in peak.get(k,[]): w_=np.maximum(w_,h-g1*np.maximum(0,np.abs(s-t)-4))
    w_=np.minimum(w_,np.minimum(ri+g2*s,rj+g2*(ln-s))); tz=zat(c[:,0],c[:,1]); dg=np.minimum(D_[i]+s,D_[j]+ln-s)
    for t,h in peak.get(k,[]): short+=h-np.interp(t,s,w_)>1.
    q=nz[i]*(1-f)+nz[j]*f+w_; mid=np.maximum(tz,0)+np.minimum(1.2,.05*dg); ed=np.minimum(s,ln-s); q=np.where(ed>.1,np.maximum(q,np.minimum(mid,q+ed*.2)),q); p['c3']=np.column_stack([c,q])
log('crossings under bridges',ncr,'decks lifted',len(peak),'crossings left lower than they should be',int(short))
new=[]; nr=0
for k in hit:                                      # split approach streets into a raised ramp and the normal ground part
    p=cand[k]; c=shapely.get_coordinates(p['g']); ks=[key(v) for v in c]; r=np.array([rise.get(v,0.) for v in ks]); cp=np.array([cap.get(v,99.) for v in ks])
    if r.max()<.15: continue
    g1,g2=GR_(p),CP_(p); L_=np.r_[0,np.cumsum(np.hypot(*np.diff(c,axis=0).T))]; n_=max(1,int(np.ceil(L_[-1]/5))); s=np.unique(np.r_[np.linspace(0,L_[-1],n_+1),L_]); s=s[np.r_[True,np.diff(s)>.05]]; s[-1]=L_[-1]; pts=np.column_stack([np.interp(s,L_,c[:,0]),np.interp(s,L_,c[:,1])])
    rr=np.zeros(len(s)); cc=np.full(len(s),99.)
    for v,q,l0 in zip(r,cp,L_): rr=np.maximum(rr,v-g1*np.abs(s-l0)); cc=np.minimum(cc,np.maximum(q,v)+g2*np.abs(s-l0))
    for tu in low.get(id(p),[]): cc=np.minimum(cc,g2*np.maximum(0,np.abs(s-tu)-7))
    rr=np.minimum(rr,cc); up=rr>.12; e_=np.flatnonzero(np.diff(up.astype(int)))+1; parts_=np.split(np.arange(len(s)),e_); z_=zat(pts[:,0],pts[:,1])+rr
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
# --- decks that a hill would bury: the long bridges' approaches ride over it, for the others the ground is cut back
GC=[p for p in P if p['t']=='g' and CAR(p)]; gct=STRtree([p['g'] for p in GC]); dug=0
def cells(l_,r_):
    b_=l_.bounds; j0,j1=int((b_[0]-r_-X0)/G),int((b_[2]+r_-X0)/G)+2; i0,i1=int((Y1-b_[3]-r_)/G),int((Y1-b_[1]+r_)/G)+2; j0,i0=max(j0,0),max(i0,0); jj,ii=np.meshgrid(np.arange(j0,min(j1,nx)),np.arange(i0,min(i1,ny))); q=shapely.points(X0+jj*G,Y1-ii*G); return ii,jj,shapely.distance(l_,q),shapely.line_locate_point(l_,q)
for p in P:
    if p['t'] not in 'br' or not CAR(p): continue
    c=p['c3']; l_=shapely.linestrings(c[:,:2]); a_=np.r_[0,np.cumsum(np.hypot(*np.diff(c[:,:2],axis=0).T))]; s_=np.arange(0,l_.length+2,3); q=shapely.get_coordinates(shapely.line_interpolate_point(l_,s_)); h_=zat(q[:,0],q[:,1]); d_=np.interp(s_,a_,c[:,2])
    cr=[]
    for j in gct.query(l_,predicate='crosses'):
        for x_ in shapely.get_parts(shapely.intersection(l_,GC[j]['g'])):
            if x_.geom_type=='Point': k_=float(shapely.line_locate_point(l_,x_)); cr.append((k_,float(zat(x_.x,x_.y)),x_))
    if p.get('big'):
        want_=np.maximum(h_+.4,-99); up_=np.zeros(len(s_)); m_=want_>d_+.02
        pk=[(t,w) for t,w in zip(s_[m_],want_[m_])]+[(t,z_+4.9) for t,z_,_ in cr if np.interp(t,a_,c[:,2])<z_+4.5]
        if pk:
            lift=np.zeros(len(a_)); e_=np.minimum(a_,a_[-1]-a_)
            for t,w in pk: lift=np.maximum(lift,np.maximum(0,w-np.interp(t,a_,c[:,2])-.045*np.abs(a_-t)))
            c[:,2]+=np.minimum(lift,e_*.07); log('approach raised',p['n'],round(float(lift.max()),1))
        continue
    if (h_>d_+.15).any():
        i_,j_,ds,t_=cells(l_,30); lim=np.interp(t_,a_,c[:,2])-.35+np.maximum(0,ds-p['w']/2-6)*.5; n_=z[i_,j_]>lim; z[i_,j_]=np.minimum(z[i_,j_],lim); dug+=int(n_.sum())
    for t,z_,x_ in cr:
        v_=np.interp(t,a_,c[:,2])-z_
        if .25<v_<1.3: i_,j_,ds,_t=cells(x_.buffer(.1).exterior,40); z[i_,j_]=np.maximum(z[i_,j_],z_+v_-.12-np.maximum(0,ds-9)*.09)          # the deck all but lies on the street: they meet at one level
        elif 1.3<=v_<2.6: i_,j_,ds,_t=cells(x_.buffer(.1).exterior,40); z[i_,j_]=np.minimum(z[i_,j_],z_+v_-2.8+np.maximum(0,ds-9)*.1)
np.save(os.path.join(WORK,'z.npy'),z); log('ground cut back from buried decks, points',dug)
# --- a ramp that lies across a joined underpass is open there, like a short bridge
WT=[p for p in P if p.get('was_t') and p['t']=='g']; wtt=STRtree([p['g'] for p in WT]); add_=[]; nop=0
for p in P:
    if p['t']!='r' or not CAR(p): continue
    c=p['c3']; l_=shapely.linestrings(c[:,:2]); a_=np.r_[0,np.cumsum(np.hypot(*np.diff(c[:,:2],axis=0).T))]; iv=[]
    for j in wtt.query(l_,predicate='crosses'):
        for x_ in shapely.get_parts(shapely.intersection(l_,WT[j]['g'])):
            if x_.geom_type=='Point':
                t=float(shapely.line_locate_point(l_,x_))
                if np.interp(t,a_,c[:,2])-float(zat(x_.x,x_.y))>1.1: iv.append([max(0,t-WT[j]['w']/2-3.5),min(a_[-1],t+WT[j]['w']/2+3.5)])
    if not iv: continue
    iv.sort(); mg=[iv[0]]
    for u,v in iv[1:]:
        if u<mg[-1][1]+2: mg[-1][1]=max(mg[-1][1],v)
        else: mg.append([u,v])
    cut=sorted({0.,float(a_[-1]),*[x for q in mg for x in q]})
    for u,v in zip(cut,cut[1:]):
        if v-u<.3: continue
        s_=np.unique(np.r_[u,a_[(a_>u+.05)&(a_<v-.05)],v]); n_=np.column_stack([np.interp(s_,a_,c[:,k]) for k in range(3)]); q=dict(p); q['g']=shapely.linestrings(n_[:,:2]); q['c3']=n_; q['t']='b' if any(x<=(u+v)/2<=y for x,y in mg) else 'r'; nop+=q['t']=='b'; add_.append(q)
    p['dead']=True
P=[p for p in P if not p.get('dead')]+add_; log('ramps opened over underpasses',nop)
# --- portals of the real tunnels, each with the way through to its exit
TL=[]; at_={}
for p in P:
    if CAR(p) and p['t']!='t':
        for e in(0,-1): at_[kn(p['g'].coords[e])]=float(p['c3'][e][2]) if p['t'] in 'br' else None
for g in tunnels():
    N_=collections.defaultdict(list)
    for i,p in enumerate(g):
        for e in(0,-1): N_[kn(p['g'].coords[e])].append((i,e))
    u_=lambda c:(lambda v:v/max(np.hypot(*v),1e-6))(np.asarray(c,float))
    def way(i,e): c=shapely.get_coordinates(g[i]['g']); c=c if e==0 else c[::-1]; l_=shapely.linestrings(c); k=min(6.,l_.length/2); return u_(np.array(l_.interpolate(k).coords[0])-c[0]),u_(c[-1]-np.array(l_.interpolate(l_.length-k).coords[0])),kn(c[-1])
    lc={}
    for k,v in N_.items():
        if k not in ends_ or len(v)!=1: continue
        i,e=v[0]; lc[k]=(i,e)
    for k,(i,e) in lc.items():
        d0,d1,n_=way(i,e); L_=g[i]['g'].length; seen={i}
        while n_ not in lc:
            o_=[(float(way(a,b)[0]@d1),a,b) for a,b in N_[n_] if a not in seen]
            if not o_: break
            _,i2,e2=max(o_); seen.add(i2); d1,n_=way(i2,e2)[1:]; L_+=g[i2]['g'].length
        if n_ in lc and n_!=k: TL.append(dict(k=k,x=n_,d=d0.tolist(),w=g[i]['w'],L=round(L_),n=g[i]['n'] or '',ow=bool(g[i]['ow']) and e!=0,z=at_.get(k) if at_.get(k) is not None else float(zat(*k)),hill=bool(max(zat(k[0]+d0[0]*t,k[1]+d0[1]*t) for t in(15,25,40))>zat(*k)+2.5)))
ix_={tuple(q['k']):i for i,q in enumerate(TL)}; TL=[q for q in TL if tuple(q['x']) in ix_]; ix_={tuple(q['k']):i for i,q in enumerate(TL)}
for q in TL: q['x']=ix_.get(tuple(q['x']),-1)
json.dump(TL,open(os.path.join(WORK,'tunnels.json'),'w')); log('tunnel portals',len(TL),'of',len(tunnels()),'tunnels')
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
