import sys,gzip,struct,json,os,numpy as np,cv2; from concurrent.futures import ThreadPoolExecutor
D=sys.argv[1]; idx=json.load(open(D+'/index.json',encoding='utf8')); bad=[]; edge=[]; H={}; nb=0
def chk(q):
    n=f'{q[0]}_{q[1]}'; b=gzip.open(f'{D}/t/{n}.bin.gz').read(); j=struct.unpack('<I',b[:4])[0]; h=json.loads(b[4:4+j]); o=4+j; s=lambda k:b[o+h['sec'][k][0]:o+sum(h['sec'][k])]
    z=np.frombuffer(s('h')[:201*201*2],'<u2').reshape(201,201)/64-64; i=np.frombuffer(s('i'),'<u4'); nv=len(s('v'))//16; w=np.frombuffer(s('w')[:len(s('w'))//20*20],'<u2').reshape(-1,10); e=[]
    if len(i) and i.max()>=nv: e.append('index')
    if len(w) and (w[:,5]<=w[:,4]).any(): e.append(f'walls upside down {(w[:,5]<=w[:,4]).sum()}')
    for f in('_c.webp','_m.webp'):
        if cv2.imread(f'{D}/t/{n}{f}') is None: e.append(f)
    json.loads(gzip.open(f'{D}/t/{n}_r.json.gz').read()); return n,z,e,(w[:,5]/64-w[:,4]/64).max() if len(w) else 0
with ThreadPoolExecutor(6) as p:
    for n,z,e,m in p.map(chk,idx['tiles']):
        H[n]=z
        if e: bad.append((n,e))
seam=max([np.abs(H[f'{a}_{b}'][:,-1]-H[f'{a+1}_{b}'][:,0]).max() for a,b,*_ in idx['tiles'] if f'{a+1}_{b}' in H]+[np.abs(H[f'{a}_{b}'][0]-H[f'{a}_{b+1}'][-1]).max() for a,b,*_ in idx['tiles'] if f'{a}_{b+1}' in H])
print('tiles read',len(H),'broken',bad[:5],len(bad),'| worst height gap between neighbouring tiles',seam,'m')
