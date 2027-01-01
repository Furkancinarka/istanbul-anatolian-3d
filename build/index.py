"""Write app/data/index.json and the light whole-city packs from the built tiles."""
import json,gzip,struct,pickle
from concurrent.futures import ThreadPoolExecutor
from common import *
m=json.load(open(os.path.join(WORK,'meta.json'),encoding='utf8')); t=sorted(json.load(open(os.path.join(WORK,'tilelist.json'))))
def hd(q):
    f=gzip.open(os.path.join(OUT,'t',f'{q[0]}_{q[1]}.bin.gz')); n=struct.unpack('<I',f.read(4))[0]; h=json.loads(f.read(n)); return h['nb'],h['nt'],h.get('np',0),h.get('sg',0)
r=list(ThreadPoolExecutor(8).map(hd,t)); lib=json.load(open(os.path.join(WORK,'flib.json')))
# whole city, light: big buildings in full plus one box per remaining building, in 8 km squares so that only the squares in view are loaded
import glob
g={}
for q in t: g.setdefault((q[0]//4,q[1]//4),[]).append((f'{q[0]}_{q[1]}',pickle.load(open(os.path.join(WORK,'far',f'{q[0]}_{q[1]}.pkl'),'rb'))))
g={k:[e for e in v if e[1]['nb'] or any(len(e[1][x]) for x in 'wvib')] for k,v in g.items()}; g={k:v for k,v in g.items() if v}; packs=list(g.values()); sz=[sum(len(d[x]) for _,d in p for x in 'wvib') for p in packs]
pos=[(X0+(k[0]*4+2)*T,Y0+(k[1]*4+2)*T,2.9*T) for k in g]
for f in glob.glob(os.path.join(OUT,'city*.bin.gz')): os.remove(f)
tot=0
def wr(k):
    H=[]; o=0; buf=[]
    for nm,d in packs[k]:
        e=dict(nm=nm,nb=d['nb'])
        for x in 'wvib': b=d[x]; b+=b'\0'*(-len(b)%4); e[x]=[o,len(b)]; buf.append(b); o+=len(b)
        H.append(e)
    j=json.dumps(H).encode(); j+=b' '*(-len(j)%4); z=gzip.compress(struct.pack('<I',len(j))+j+b''.join(buf),6); open(os.path.join(OUT,f'city{k}.bin.gz'),'wb').write(z); return len(z)
z=list(ThreadPoolExecutor(3).map(wr,range(len(packs))))
d=dict(meta=m,tiles=t,buildings=sum(a[0] for a in r),trees=sum(a[1] for a in r),facades=sum(max(0,a[2]-1) for a in r),signs=sum(a[3] for a in r),packs=pos,lib=[[q['L'],q['k'],*q['mean'],q['win']] for q in lib])
tj=os.path.join(WORK,'tunnels.json')
if os.path.exists(tj):
    TQ=json.load(open(tj)); K_=set((a,b) for a,b,_ in json.load(open(os.path.join(WORK,'tiles.json')))); in_=lambda q:(int((q['k'][0]-X0)//T),int((q['k'][1]-Y0)//T)) in K_
    for q in TQ: q['o']=q['x'] if in_(TQ[q['x']]) else -1                  # the far end lies outside the map: closed
    json.dump([[round(q['k'][0],1),round(q['k'][1],1),round(q['z'],1),round(q['d'][0],3),round(q['d'][1],3),round(q['w'],1),q['o'],q['L'],q['n']] for q in TQ],open(os.path.join(OUT,'tunnels.json'),'w',encoding='utf8'),ensure_ascii=False,separators=(',',':'))
json.dump(d,open(os.path.join(OUT,'index.json'),'w',encoding='utf8'),ensure_ascii=False,separators=(',',':')); print(len(t),'tiles',d['buildings'],'buildings',d['trees'],'trees',d['facades'],'real facades',d['signs'],'shop signs; city packs MB',round(sum(z)/1e6,1),'raw',round(sum(sz)/1e6))
