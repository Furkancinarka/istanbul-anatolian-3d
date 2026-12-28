"""Choose clean real facades as a library for unphotographed buildings, and index which crop belongs to which wall."""
import pickle,json,time,numpy as np,cv2,collections
from common import *
S=512; NL=192
# reviewed by eye: bad crops, or facades that carry a business name and must not be reused elsewhere (wall position)
BAN=[[-11209,-12707],[-14635,-11883],[-19456,-7307],[-9535,-13161],[-14973,-12643],[-9511,-10348],[-11249,-11355],[-18465,-10675],[-10350,-11348],[-15841,-11976],[-17382,-10573],[-11446,-13397],[-18034,-10627],[-15260,-4341],[-9869,-10510],[-9562,-12670],[-18684,-10384],[-15480,-11684],[-18606,-10008],[-17532,-10670],[-11284,-12668],[-19473,-10007],[-25082,-5363],[-19212,-10345],[-16051,-7809],[-18096,-12020],[-18902,-10378],[-19646,-10232]]
if __name__=='__main__':
    t0=time.time(); R=pickle.load(open(os.path.join(WORK,'crops.pkl'),'rb')); f=open(os.path.join(WORK,'crops.bin'),'rb'); B=pickle.load(open(os.path.join(WORK,'buildings.pkl'),'rb')); W=np.load(os.path.join(WORK,'facade_plan.npz'))['W']; sat=B['h']; tg=B['tag']
    def rd(r): f.seek(r[-2]); return cv2.imdecode(np.frombuffer(f.read(r[-1]),'u1'),1)
    # photo table: wall key -> crop, building id -> roof level
    ph={}; roof={}; bad=0
    for r in R:
        b=r[1]; h=r[3]; s=float(sat[b])
        if (tg[b] and abs(h-s)>max(5.5,.35*s)) or (not tg[b] and (h>2.4*s+9 or h<.4*s-1)): bad+=1; continue
        w=W[r[0]]; i=str(B['id'][b]); ph.setdefault(i,[]).append((tuple(np.round(w[:4]*10).astype(int).tolist()),r[4],r[5],r[10],r[12],r[-2],r[-1])); roof[i]=r[5]
    pickle.dump(dict(ph=ph,roof=roof),open(os.path.join(WORK,'photo_tab.pkl'),'wb'),4); print('photo walls',sum(map(len,ph.values())),'buildings',len(ph),'rejected on height',bad)
    # library
    C=[r for r in R if (r[13]>.45 or r[3]<11 and r[13]>.36) and r[15]>(.38 if r[3]>=11 else .25) and r[7]<.035 and r[6]<.012 and r[8]>.72 and 7<=r[2]<=34 and r[3]>5.5 and r[10]>9 and r[11]>120]; print('library candidates',len(C)); I=[]
    for r in C:
        im=rd(r); ppm=r[10]; ny,nx=im.shape[:2]; pr=r[14]; g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype('f4'); e=cv2.GaussianBlur((np.abs(cv2.Sobel(g,cv2.CV_32F,1,0)).mean(1))[:,None],(0,0),ppm*.12)[:,0]
        a0=int(.35*ppm); a1=int(min(1.5,pr)*ppm); 
        if a1>=len(e): continue
        t=a0+int(np.argmin(e[a0:a1])); k=int((r[3]-3.-t/ppm)/pr)
        if k<1: continue
        k=min(k,9); x0,x1=int(nx*.03),int(nx*.97); c=im[t:t+int(round(k*pr*ppm)),x0:x1]
        lum=c.astype('f4').mean(2); 
        if lum.std()<14 or c.shape[0]<30 or np.median(lum)<82: continue
        sd=max(2,c.shape[1]//9); ed=np.concatenate([c[:,:sd],c[:,-sd:]],1).astype('f4'); el=ed.mean(2)
        if (((ed[...,0]>ed[...,2]+16)&(el>105))|(el>205)).mean()>.10: continue      # sky at the sides
        l,q=lum[:,:len(lum[0])//5],lum[:,-(len(lum[0])//5):]
        if abs(np.median(l)-np.median(q))>38: continue            # another building in view at one side
        hs=cv2.cvtColor(cv2.resize(c,(24,24),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2LAB).astype('f4'); mean=c.reshape(-1,3).mean(0)[::-1]
        win=float((lum<np.median(lum)*.62).mean())
        I.append(dict(c=c,L=r[2]*.94,k=k,pr=pr,mean=mean,xy=W[r[0],:2].tolist(),fl=round((r[3]-1)/3.05),win=win,sc=r[13]+.6*r[15]+min(r[11],900)/2500-2*r[7],ft=np.r_[hs[...,0].mean(1)*.35,hs[...,0].mean(0)*.35,hs.reshape(-1,3).mean(0)*2.2,k*6]))
    print('usable',len(I)); out=[]; cl=lambda q:0 if q['fl']<=3 else 1 if q['fl']<=7 else 2
    for c_,n in((0,48),(1,88),(2,56)):
        J=[q for q in I if cl(q)==c_]
        if not J: continue
        F=np.array([q['ft'] for q in J]); s=np.array([q['sc'] for q in J]); d=np.full(len(J),60.)
        for _ in range(min(n,len(J))):
            z=int(np.argmax(np.minimum(d,60)*s**2)); 
            if d[z]<=0: break
            J[z]['cl']=c_; out.append(J[z]); d=np.minimum(d,np.linalg.norm(F-F[z],axis=1)); d[z]=0
    out=[q for q in out if [round(v) for v in q['xy']] not in BAN][:NL]; os.makedirs(os.path.join(OUT,'f'),exist_ok=True); meta=[]
    for p in range(0,len(out),16):
        sh=np.zeros((4*S,4*S,3),'u1')
        for i,q in enumerate(out[p:p+16]): sh[i//4*S:i//4*S+S,i%4*S:i%4*S+S]=cv2.resize(q['c'],(S,S),interpolation=cv2.INTER_AREA if q['c'].shape[0]>S else cv2.INTER_CUBIC)
        cv2.imwrite(os.path.join(OUT,'f',f'l{p//16}.webp'),sh,[cv2.IMWRITE_WEBP_QUALITY,84])
    for q in out: meta.append(dict(L=round(q['L'],2),k=q['k'],cl=q['cl'],fl=q['fl'],mean=[int(v) for v in q['mean']],xy=[round(v) for v in q['xy']],win=round(q['win'],2)))
    json.dump(meta,open(os.path.join(WORK,'flib.json'),'w')); print('library',len(out),collections.Counter(q['cl'] for q in out),'MB',round(sum(os.path.getsize(os.path.join(OUT,'f',x)) for x in os.listdir(os.path.join(OUT,'f')))/1e6,1),round(time.time()-t0),'s')
