"""Join buildings with measured heights, project everything to local metres, split into 2 km tiles."""
import json,glob,re,time,pickle,collections,numpy as np,shapely
import pyarrow.parquet as pq
from shapely import STRtree
from common import *
t0=time.time(); log=lambda *a:print(f'[{time.time()-t0:5.0f}s]',*a,flush=True)
P4=tr(); PM=tr(3857)
def loc(g,p=P4): return shapely.transform(g,lambda c:np.column_stack(p.transform(c[:,0],c[:,1])))
def rd(n,cols): return pq.read_table(os.path.join(RAW,'overture',n+'.parquet'),columns=cols)
def geo(tb): return loc(shapely.from_wkb(tb['geometry'].to_numpy(zero_copy_only=False)))
nm=lambda x:(x or {}).get('primary') if x else None
# --- Anatolian-side districts
D=rd('division_area',['names','geometry','is_land']); dn=[nm(x) for x in D['names'].to_pylist()]; dg=geo(D)
WANT=['Adalar','Ataşehir','Beykoz','Çekmeköy','Kadıköy','Kartal','Maltepe','Pendik','Sancaktepe','Sultanbeyli','Şile','Tuzla','Ümraniye','Üsküdar']
dist={}
for n,g in zip(dn,dg):
    if n in WANT: dist[n]=shapely.union(dist[n],g) if n in dist else g
log('districts',len(dist),'missing',set(WANT)-set(dist))
asia=shapely.make_valid(shapely.union_all(list(dist.values()))); asia_b=asia.buffer(2500); shapely.prepare(asia_b)   # city plus a 2.5 km strip so the opposite shore is not bare
# --- GBA measured heights
H=json.load(open(os.path.join(RAW,'gba','lod1.json'),'rb')); log('heights',len(H))
ids=[];polys=[]
for f in sorted(glob.glob(os.path.join(RAW,'gba','part*.jsonl'))):
    for l in open(f,'rb'):
        j=json.loads(l); p=j['properties']; ids.append(p['source']+p['id']+p['region']); polys.append(shapely.geometry.shape(j['geometry']))
gh=np.array([H.get(i,{}).get('height',np.nan) for i in ids],'f4'); src=collections.Counter(re.match('[a-zA-Z]*',i)[0] for i in ids); del H
osmh={i[3:-3]:h for i,h in zip(ids,gh) if i.startswith('osm') and h==h}
gg=loc(np.array(polys,object),PM); log('footprints',len(ids),src,'with height',np.isfinite(gh).mean())
# --- buildings
C=['geometry','sources','height','num_floors','min_height','is_underground','class','subtype','roof_shape','facade_color','roof_color','has_parts','names','id']
B=rd('building',C); g=shapely.make_valid(geo(B)); c=shapely.centroid(g); keep=shapely.intersects(asia_b,c)&(shapely.area(g)>6)
idx=np.where(keep)[0]; B=B.take(idx); g=g[idx]; c=c[idx]; log('buildings on Asian side',len(idx))
h=np.full(len(g),np.nan); how=np.zeros(len(g),'u1')
rec=[(s[0]['record_id'] or '') if s and s[0]['dataset']=='OpenStreetMap' else '' for s in B['sources'].to_pylist()]
for i,r in enumerate(rec):
    if r:
        v=osmh.get(r[1:].split('@')[0]) if r[0]=='w' else None
        if v is not None: h[i]=v; how[i]=1
bad=np.where(~np.isfinite(h))[0]; ok=np.isfinite(gh); T_=STRtree(gg[ok]); q=T_.query(shapely.point_on_surface(g[bad]),predicate='within')
h[bad[q[0]]]=gh[ok][q[1]]; how[bad[q[0]]]=2
bad=np.where(~np.isfinite(h))[0]; good=np.where(np.isfinite(h))[0]
from scipy.spatial import cKDTree
xy=shapely.get_coordinates(c); d,nn=cKDTree(xy[good]).query(xy[bad],k=5); h[bad]=np.median(h[good][nn],1); how[bad]=3
nf=np.array([x if x else np.nan for x in B['num_floors'].to_pylist()],float); oh=np.array([x if x else np.nan for x in B['height'].to_pylist()],float)
m=np.isfinite(nf)&(how<3)&(nf<80); r=(nf[m]*3.05+1); 
for a,b in [(1,3),(4,6),(7,10),(11,16),(17,60)]:
    s=(nf[m]>=a)&(nf[m]<=b); log(f'floors {a}-{b}: n={s.sum()} tagged~{np.median(r[s]) if s.any() else 0:.1f} m, satellite median {np.median(h[m][s]) if s.any() else 0:.1f} m')
np.savez(os.path.join(WORK,'hcal.npz'),nf=nf,oh=oh,h=h,how=how,area=shapely.area(g))
u=np.isfinite(nf)&(nf<80); h[u]=nf[u]*3.05+1; how[u]=4
u=np.isfinite(oh)&(oh<400); h[u]=oh[u]; how[u]=5
h=np.clip(h,2.6,400); log('height source: 1 id-match 2 spatial 3 neighbour 4 floors 5 tagged',np.bincount(how,minlength=6))
cls=B['class'].to_pylist(); names=[nm(x) for x in B['names'].to_pylist()]
bl=dict(asia=shapely.intersects(asia.buffer(60),c),g=g,h=h.astype('f4'),how=how,cls=np.array([x or '' for x in cls]),name=np.array([x or '' for x in names],object),mh=np.array([x or 0 for x in B['min_height'].to_pylist()],'f4'),
  parts=np.array([bool(x) for x in B['has_parts'].to_pylist()]),ug=np.array([bool(x) for x in B['is_underground'].to_pylist()]),fc=np.array([x or '' for x in B['facade_color'].to_pylist()]),rc=np.array([x or '' for x in B['roof_color'].to_pylist()]),rs=np.array([x or '' for x in B['roof_shape'].to_pylist()]),id=np.array(B['id'].to_pylist(),object))
pickle.dump(bl,open(os.path.join(WORK,'buildings.pkl'),'wb'),4)
log('named landmarks',sum(1 for x in names if x),'classes',collections.Counter(cls).most_common(25))
A=rd('building_part',['geometry','height','min_height','num_floors','min_floor','facade_color','roof_color','roof_shape','roof_height','building_id','is_underground']); ag=geo(A); k=np.where(shapely.intersects(asia_b,shapely.centroid(ag)))[0]
A=A.take(k); part=A.drop(['geometry']).to_pylist()
for p_,x in zip(part,ag[k]): p_['g']=x
pickle.dump(part,open(os.path.join(WORK,'parts.pkl'),'wb'),4); log('building parts',len(part))
# --- other layers
def dump(n,cols,f=None):
    tb=rd(n,['geometry','names','subtype','class']+cols); g=geo(tb); L=tb.drop(['geometry']).to_pylist()
    for a,b in zip(L,g): a['g']=b; a['name']=nm(a.pop('names'))
    pickle.dump(L,open(os.path.join(WORK,n+'.pkl'),'wb'),4); log(n,len(L),collections.Counter((a['subtype'],a['class']) for a in L).most_common(28))
dump('water',['is_salt','level']); dump('land',['elevation','source_tags']); dump('land_use',['surface']); dump('infrastructure',['height','source_tags'])
dump('segment',['road_surface','road_flags','rail_flags','width_rules','level_rules','subclass','access_restrictions'])
pickle.dump((dist,asia),open(os.path.join(WORK,'asia.pkl'),'wb'),4); log('done')
