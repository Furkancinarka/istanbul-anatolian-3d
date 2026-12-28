"""Shops and other named places (Overture), split per tile."""
import pickle,collections,numpy as np,shapely,pyarrow.parquet as pq
from common import *
t=pq.read_table(os.path.join(RAW,'overture','place.parquet'),columns=['geometry','names','confidence','operating_status','basic_category']); c=shapely.get_coordinates(shapely.from_wkb(t['geometry'].to_numpy(zero_copy_only=False))); x,y=tr().transform(c[:,0],c[:,1]); D=collections.defaultdict(list)
KIND=[('pharm',1),('bank',2),('atm',-1),('restaurant',3),('cafe',3),('coffee',3),('bakery',3),('food',3),('bar',3),('grocery',4),('supermarket',4),('market',4),('convenience',4),('beauty',5),('hair',5),('salon',5),('barber',5),('cloth',5),('fashion',5),('auto',6),('car_',6),('gas_station',6),('school',7),('education',7),('hospital',7),('clinic',7),('doctor',7),('dentist',7),('hotel',7),('mosque',-1),('park',-1),('bus_st',-1),('metro',-1),('station',-1),('beach',-1),('monument',-1),('landmark',-1),('neighborhood',-1),('street',-1),('place_of_worship',-1)]
n=0; cs=collections.Counter()
for a,b,nm,cf,op,ct in zip(x,y,t['names'].to_pylist(),t['confidence'].to_pylist(),t['operating_status'].to_pylist(),t['basic_category'].to_pylist()):
    s=(nm or {}).get('primary') or ''; s=' '.join(s.split())
    if not 2<len(s)<60 or (cf or 0)<.55 or (op and op!='open') or 'http' in s: continue
    k=next((v for w,v in KIND if w in (ct or '')),0); cs[ct]+=1
    if k<0: continue
    if len(s)>30: s=s[:30].rsplit(' ',1)[0]
    ix,iy=int((a-X0)//T),int((b-Y0)//T); D[f'{ix}_{iy}'].append((s,k,a,b,cf)); n+=1
os.makedirs(os.path.join(WORK,'pl'),exist_ok=True)
for k,v in D.items(): pickle.dump(sorted(v,key=lambda q:-q[4]),open(os.path.join(WORK,'pl',k+'.pkl'),'wb'))
print('places kept',n,'of',len(t),'in tiles',len(D),cs.most_common(12))
