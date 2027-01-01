"""Builds the individually modelled landmarks: app/data/m/<number>.bin.gz in full detail, app/data/m/far.bin.gz with the two lighter versions of all of them, and the carved stone textures."""
import pickle,json,gzip,struct,sys,os,time,numpy as np,shapely,cv2
from common import *
import arch as A, mosques, historic as HI
D=os.path.join(OUT,'m'); REC=[('p','<f4',3),('n','i1',4),('u','<i2',2),('c','u1',4)]
def pack(m,o):
    """Position relative to o; uv in 1/200 m; material number beside the normal."""
    p=np.vstack(m.p); V=np.zeros(len(p),REC); V['p']=p-o; n=np.vstack(m.n); V['n'][:,:3]=np.round(n/np.maximum(np.linalg.norm(n,axis=1),1e-9)[:,None]*127); V['n'][:,3]=np.concatenate(m.m); V['u']=np.clip(np.round(np.vstack(m.u)*200),-32768,32767); V['c']=np.clip(np.vstack(m.c),0,255); I=np.vstack(m.i).astype('<u4')
    # identical corners are stored once
    k=V.view(('V',V.dtype.itemsize)).ravel(); _,f,r=np.unique(k,return_index=True,return_inverse=True); order=np.argsort(np.argsort(f)); V=V[np.sort(f)]; I=order[r.ravel()][I].astype('<u4'); return V,I.ravel()
def jobs():
    B=pickle.load(open(os.path.join(WORK,'buildings.pkl'),'rb')); C=shapely.get_coordinates(shapely.centroid(B['g'])); out=[]; done=set()
    for i,n in enumerate(B['name']):
        s=HI.great(n,C[i]) if n else None
        if s and n not in done and B['g'][i].area>150: done.add(n); p=B['g'][i]; p=p if p.geom_type=='Polygon' else max(shapely.get_parts(p),key=lambda q:q.area); out.append((n,'mosque',p,s))
    try:
        import dolmabahce as DO; out+=DO.jobs(B)
    except ImportError: pass
    return out
def one(j):
    import tile as K
    K.init(); n,kind,p,s=j; t=time.time(); c=p.centroid; g=float(np.median(K.zat(*shapely.get_coordinates(p).T))) if kind=='mosque' else s['g']; o=np.array([round(c.x),round(c.y),0.]); L=[]
    for l in range(3):
        m=A.M(l)
        if kind=='mosque': mosques.mosque(m,p,g,s)
        else:
            import dolmabahce as DO; getattr(DO,kind)(m,K,s)
        L.append(pack(m,o))
    return n,kind,o,L,time.time()-t
if __name__=='__main__':
    from multiprocessing import Pool
    os.makedirs(D,exist_ok=True); J=jobs(); names=[q[0] for q in J]
    if '--tex' in sys.argv or not os.path.exists(os.path.join(D,'na.webp')): a,b=A.textures(); cv2.imwrite(os.path.join(D,'na.webp'),a[...,::-1],[cv2.IMWRITE_WEBP_QUALITY,92]); cv2.imwrite(os.path.join(D,'al.webp'),b,[cv2.IMWRITE_WEBP_QUALITY,90])
    with Pool(6) as P: R=P.map(one,J,chunksize=1)
    idx=[]; buf=b''
    for k,(n,kind,o,L,t) in enumerate(R):
        V,I=L[0]; x=V['p']; e=dict(n=n,o=[float(v) for v in o],lo=[float(v) for v in x.min(0)],hi=[float(v) for v in x.max(0)],l=[])
        open(os.path.join(D,f'{k}.bin.gz'),'wb').write(gzip.compress(struct.pack('<II',len(V),len(I))+V.tobytes()+I.tobytes(),6))
        for V,I in L[1:]: e['l'].append([len(buf),len(V),len(I)]); buf+=V.tobytes()+I.tobytes()
        idx.append(e); print(n,kind,'triangles',[len(q[1])//3 for q in L],round(os.path.getsize(os.path.join(D,f'{k}.bin.gz'))/1e3),'kB',round(t,1),'s')
    j=json.dumps(idx,ensure_ascii=False).encode(); j+=b' '*(-len(j)%4); open(os.path.join(D,'far.bin.gz'),'wb').write(gzip.compress(struct.pack('<I',len(j))+j+buf,6)); print('far',round(os.path.getsize(os.path.join(D,'far.bin.gz'))/1e6,2),'MB')
