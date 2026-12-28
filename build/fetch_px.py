"""Download the chosen panoramas (2048 px, CC BY-SA 4.0) at a gentle, fixed pace. Safe to stop and resume."""
import sys,time,threading,queue,requests,numpy as np,pyarrow.parquet as pq
from common import *
N=int(sys.argv[1]); RATE=2.5; Z=np.load(os.path.join(WORK,'facade_plan.npz')); t=pq.read_table(os.path.join(RAW,'px','list.parquet'),columns=['id','assets']); D=os.path.join(RAW,'px','sd')
rows=Z['row'][Z['order'][:N]]; ids=t['id'].to_pylist(); A=t['assets'].take(rows).to_pylist(); q=queue.Queue(); todo=0
for r,a in zip(rows,A):
    u=[x['href'] for x in a if 'visual' in (x['roles'] or [])]
    if u and u[0].startswith('https://') and not os.path.exists(os.path.join(D,ids[r]+'.jpg')): q.put((ids[r],u[0])); todo+=1
lk=threading.Lock(); nx=[time.time()]; st=dict(ok=0,bad=0,by=0); fails=[0]; pause=[0.]; t0=time.time(); print('to fetch',todo,flush=True)
def work():
    s=requests.Session(); s.headers['User-Agent']='istanbul-3d-builder/1.0'
    while True:
        if fails[0]>=8: return                      # the server refuses us: stop, do not hammer it
        try: i,u=q.get_nowait()
        except queue.Empty: return
        for k in range(5):
            with lk: w=max(nx[0],pause[0])-time.time(); nx[0]=max(nx[0],time.time(),pause[0])+1/RATE
            if w>0: time.sleep(w)
            try:
                r=s.get(u,timeout=40)
                if r.status_code==200 and r.content[:2]==b'\xff\xd8' and len(r.content)<4e6:
                    p=os.path.join(D,i+'.jpg'); open(p+'.part','wb').write(r.content); os.replace(p+'.part',p); st['ok']+=1; st['by']+=len(r.content); fails[0]=0; break
                if r.status_code in(429,503): pause[0]=time.time()+float(r.headers.get('Retry-After') or 30)
                elif r.status_code in(403,404,410): st['bad']+=1; break
            except Exception: fails[0]+=1; time.sleep(5*(k+1))
        else: st['bad']+=1
        n=st['ok']+st['bad']
        if n%500==0: print(n,'/',todo,st,round(time.time()-t0),'s',flush=True)
T=[threading.Thread(target=work) for _ in range(4)]; [x.start() for x in T]; [x.join() for x in T]; print('PHOTOS DONE',st,round(time.time()-t0),'s')
