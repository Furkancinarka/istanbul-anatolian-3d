"""Decide which street panorama shows which real wall: close, facing, and not hidden behind another building."""
import pickle,time,numpy as np,shapely,pyarrow.parquet as pq,collections
from shapely import STRtree
from scipy.spatial import cKDTree
from common import *
t0=time.time(); log=lambda *a:print(f'[{time.time()-t0:3.0f}s]',*a,flush=True)
B=pickle.load(open(os.path.join(WORK,'buildings.pkl'),'rb')); dist,asia=pickle.load(open(os.path.join(WORK,'asia.pkl'),'rb'))
t=pq.read_table(os.path.join(RAW,'px','list.parquet')); c=shapely.get_coordinates(shapely.from_wkb(t['geometry'].to_numpy(zero_copy_only=False))); x,y=tr().transform(c[:,0],c[:,1]); P=np.column_stack([x,y])
fov=np.array([(i or {}).get('field_of_view') or 0 for i in t['pers:interior_orientation'].to_pylist()]); az=np.array([np.nan if a is None else a for a in t['view:azimuth'].to_pylist()],float)
shapely.prepare(asia); ok=(fov==360)&np.isfinite(az)&shapely.contains(asia,shapely.points(P)); ix=np.where(ok)[0]; P=P[ix]; az=az[ix]
tree=STRtree(B['g']); inside=np.zeros(len(P),bool); inside[tree.query(shapely.points(P),predicate='intersects')[0]]=True; ix,P,az=ix[~inside],P[~inside],az[~inside]; log('usable panoramas',len(P),'(dropped inside buildings:',inside.sum(),')')
kd=cKDTree(P); W=[]                                   # walls of buildings near photos: x0,y0,x1,y1,building
near=np.unique(tree.query(shapely.points(P),predicate='dwithin',distance=32)[1]); log('buildings within 32 m of a photo',len(near))
for i in near:
    if B['ug'][i] or B['h'][i]<3: continue
    for p in ([B['g'][i]] if B['g'][i].geom_type=='Polygon' else list(getattr(B['g'][i],'geoms',[]))):
        if p.geom_type!='Polygon' or p.area<20: continue
        r=np.asarray(shapely.geometry.polygon.orient(p.simplify(.12)).exterior.coords)[:,:2]; d=np.hypot(*np.diff(r,axis=0).T)
        for k in np.where(d>=3.5)[0]: W.append((*r[k],*r[k+1],i))
W=np.array(W); m=(W[:,:2]+W[:,2:4])/2; e=W[:,2:4]-W[:,:2]; L=np.hypot(*e.T); n=np.column_stack([e[:,1],-e[:,0]])/L[:,None]; log('candidate walls',len(W))
q=kd.query_ball_point(m,32,workers=6); a=np.repeat(np.arange(len(W)),[len(v) for v in q]); b=np.concatenate([np.array(v,int) for v in q]); v=P[b]-m[a]; dd=np.hypot(*v.T); cs=(v*n[a]).sum(1)/dd
H=B['h'][W[a,4].astype(int)]; perp=(v*n[a]).sum(1); k=(cs>.5)&(perp>3.2)&(np.maximum(L[a]/2,1)/np.maximum(perp,1)<4); a,b,dd,cs,perp,H=a[k],b[k],dd[k],cs[k],perp[k],H[k]; log('pairs',len(a))
ideal=np.clip(H*.55,7,18); sc=cs*np.exp(-((dd-ideal)/14)**2)
o=np.lexsort((-sc,a)); a,b,sc,dd=a[o],b[o],sc[o],dd[o]; rank=np.arange(len(a))-np.searchsorted(a,a); k=rank<10; a,b,sc,dd=a[k],b[k],sc[k],dd[k]
vis=np.ones(len(a),bool)
for f in(.2,.5,.8):                                   # sight lines to three points on the wall
    tgt=W[a,:2]+e[a]*f+n[a]*.35; ln=shapely.linestrings(np.stack([P[b],tgt],1)); vis[np.unique(tree.query(ln,predicate='intersects')[0])]=False
a,b,sc,dd=a[vis],b[vis],sc[vis],dd[vis]; log('visible walls',len(np.unique(a)),'visible pairs',len(a))
# greedy: reuse as few photos as possible while staying near each wall's best score
best=np.zeros(len(W)); np.maximum.at(best,a,sc); good=sc>=.72*best[a]; a,b,sc=a[good],b[good],sc[good]; wt=np.minimum(L[a],25)*sc
gain=np.bincount(b,wt,len(P)); by=collections.defaultdict(list); wp=collections.defaultdict(list)
for j,(u,z) in enumerate(zip(a,b)): by[z].append(j); wp[u].append(j)
import heapq; hq=[(-g,i) for i,g in enumerate(gain) if g>0]; heapq.heapify(hq); done=np.full(len(W),-1); order=[]; cum=[]
while hq:
    g,i=heapq.heappop(hq); 
    if -g>gain[i]+1e-6:
        if gain[i]>1e-6: heapq.heappush(hq,(-gain[i],i))
        continue
    new=[j for j in by[i] if done[a[j]]<0]
    if not new: continue
    order.append(i); cum.append((len(new),L[a[new]].sum()))
    for j in new:
        done[a[j]]=i
        for z in wp[a[j]]: gain[b[z]]-=wt[z]
order=np.array(order); cw=np.cumsum([q[0] for q in cum]); log('photos needed for everything',len(order),'walls',cw[-1],'buildings',len(np.unique(W[done>=0,4])))
for n_ in(3000,5000,8000,12000,16000,20000):
    if n_<len(order): s=set(order[:n_]); w=np.array([d in s for d in done]); print(f'  best {n_} photos -> {w.sum()} walls on {len(np.unique(W[w,4]))} buildings')
np.savez(os.path.join(WORK,'facade_plan.npz'),W=W,done=done,order=order,P=P,az=az,row=ix); 
dn=list(dist); 
for n__ in dn: shapely.prepare(dist[n__])
bc=shapely.points(shapely.get_coordinates(shapely.centroid(B['g'][np.unique(W[done>=0,4]).astype(int)]))); print({k:int(shapely.contains(v,bc).sum()) for k,v in dist.items()}); log('ok')
