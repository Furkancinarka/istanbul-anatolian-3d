"""Overview layer, place labels and hand-built landmarks: the three Bosphorus bridges, Camlica Tower and Mosque, Maiden's Tower."""
import pickle,json,gzip,struct,numpy as np,shapely,cv2
import tile as K
from tile import Mesh,lathe,cap,albedo
from prep_big import BIG
from common import *
K.init(); zat=K.zat; tt=tr(); L=lambda n:pickle.load(open(os.path.join(WORK,n+'.pkl'),'rb')); P=L('roads'); B=L('buildings')
M=Mesh(0,0); CON=(196,194,188); STEEL=np.array([150,158,164],'f4'); STONE=np.array([222,218,208],'f4'); LEAD=(120,134,142)
def beam(a,b,r,col,mat=4,k=6,r1=None):           # tube between two points
    a,b=np.array(a,float),np.array(b,float); d=(b-a)/np.linalg.norm(b-a); u=np.cross(d,[0,0,1] if abs(d[2])<.95 else [1,0,0]); u/=np.linalg.norm(u); v=np.cross(d,u); t=np.linspace(0,2*np.pi,k,endpoint=False)+np.pi/k; o=np.outer(np.cos(t),u)+np.outer(np.sin(t),v); r1=r if r1 is None else r1
    j=np.arange(k); q=(j+1)%k; M.tri(np.vstack([a+o*r,b+o*r1]),np.column_stack([j,q,q+k,j,q+k,j+k]),np.vstack([o,o]),np.array(col,'f4'),mat)
def bridge(key,H,half,sag,legw,cross,hang,dw,rail=None):
    A,Q,zt,zm=BIG[key]; A,Q=np.array(A,float),np.array(Q,float); S=np.hypot(*(Q-A)); d=(Q-A)/S; n=np.array([-d[1],d[0]]); dz=lambda u:zt+(zm-zt)*4*u*(1-u)
    own=[p for p in P if p.get('big')==key]; c=max(own,key=lambda p:len(p['c3']))['c3']; u=(c[:,:2]-A)@d/S; o=np.argsort(u); mids=[]
    lo,hi=u.min(),u.max(); cen=np.mean([np.interp(.5,*(lambda uu,nn:(uu[np.argsort(uu)],nn[np.argsort(uu)]))((p['c3'][:,:2]-A)@d/S,(p['c3'][:,:2]-A)@n)) for p in own])
    pt=lambda uu,off,z:np.array([*(A+d*S*uu+n*(cen+off)),z])
    us=np.unique(np.r_[np.linspace(max(lo,-.45),0,16),np.linspace(0,1,60),np.linspace(1,min(hi,1.45),16)])
    zd=np.interp(us,u[o],c[o,2])
    # follow the real (curved) approaches, straight on the main span
    off=np.interp(us,u[o],((c[:,:2]-A)@n)[o]); k0=np.interp(.5,u[o],((c[:,:2]-A)@n)[o]); off=off-k0
    for i in range(len(us)-1):
        a=[pt(us[i],off[i]+s*dw,zd[i]) for s in(-1,1)]; b=[pt(us[i+1],off[i+1]+s*dw,zd[i+1]) for s in(-1,1)]; D=np.array([0,0,3.]); t=np.array([0,0,1.1])
        M.face([a[0],b[0],b[1],a[1]],(72,73,76),3); M.face([a[1]-D,b[1]-D,b[0]-D,a[0]-D],STEEL,4)
        for s in(0,1): M.face([a[s]-D,b[s]-D,b[s]+t,a[s]+t],STEEL,4)
        M.face([pt(us[i],off[i]-.5,zd[i]+.9),pt(us[i+1],off[i+1]-.5,zd[i+1]+.9),pt(us[i+1],off[i+1]+.5,zd[i+1]+.9),pt(us[i],off[i]+.5,zd[i]+.9)],CON,2)
        if (us[i]<-.02 or us[i+1]>1.02) and i%2==0:
            q=pt(us[i],off[i],0); g=float(zat(q[0],q[1]))
            if zd[i]-g>9: [beam([*pt(us[i],off[i]+s*dw*.6,0)[:2],g-2],[*pt(us[i],off[i]+s*dw*.6,0)[:2],zd[i]-3],1.6,CON,2,8) for s in(-1,1)]
    for uu in(0,1):
        q=pt(uu,0,0); g=max(float(zat(q[0],q[1])),0)-6; top=H
        for s in(-1,1):
            f=(lambda z:half) if key!='YSS' else (lambda z:half*(1.5-.62*(z-g)/(top-g)))
            zz=np.linspace(g,top,7)
            for a,b in zip(zz,zz[1:]):
                pa,pb=pt(uu,s*f(a),a),pt(uu,s*f(b),b); beam(pa,pb,legw*1.25,CON if key=='YSS' else STEEL,2 if key=='YSS' else 4,4)
        for z in cross: beam(pt(uu,-half*(1 if key!='YSS' else 1.2),z),pt(uu,half*(1 if key!='YSS' else 1.2),z),legw*.9,CON if key=='YSS' else STEEL,2 if key=='YSS' else 4,4)
        beam([*pt(uu,0,0)[:2],-20],[*pt(uu,0,0)[:2],3 if float(zat(q[0],q[1]))<1 else g+7],half*1.25,CON,2,12)
    cab=lambda v:dz(.5)+sag+(H-2-dz(.5)-sag)*(2*v-1)**2
    ch=half if key!='YSS' else half*.88
    for s in(-1,1):
        v=np.linspace(0,1,49); pts=[pt(x,s*ch,cab(x)) for x in v]; [beam(a,b,.42,(188,190,190)) for a,b in zip(pts,pts[1:])]
        for e,uu in((lo,0),(hi,1)):
            e=max(e,-.30) if uu==0 else min(e,1.30); q=pt(e,s*ch,0); zz=max(float(zat(q[0],q[1])),np.interp(e,u[o],c[o,2])-2); beam(pt(uu,s*ch,H-2),[*q[:2],zz],.42,(188,190,190))
        for x in np.arange(hang/S,1,hang/S):
            if key=='YSS' and not .3<x<.7: continue
            z=cab(x)
            if key=='15T': beam(pt(x,s*ch,z),pt(x+(.5 if int(x*S/hang)%2 else -.5)*hang/S,s*dw*.97,dz(x)),.09,(170,172,172),4,3)
            else: beam(pt(x,s*ch,z),pt(x,s*dw*.97,dz(x)),.09,(170,172,172),4,3)
        if key=='YSS':                             # hybrid design: stiffening stay cables
            for i in range(1,23):
                x=i*.0185
                for a,b in((0,x),(1,1-x),(0,-x*.72),(1,1+x*.72)): beam(pt(a,s*ch*.9,H-12-(22-i)*2.6),pt(b,s*dw*.97,np.interp(b,u[o],c[o,2])),.16,(206,208,208),4,3)
    print(key,'span',round(S),'m, tower',H,'m, deck width',2*dw)
bridge('15T',165,17,3,2.6,[60,105,163],18,16.7)
bridge('FSM',172,18.5,3,2.6,[61,115,170],18,19.7)
bridge('YSS',322,30,5,5.0,[74,300],24,29.2)
# --- Camlica TV tower: 369 m over a 221 m a.s.l. site
i=[k for k,n in enumerate(B['name']) if n=='Çamlıca Televizyon Kulesi'][0]; c=B['g'][i].centroid; g=float(zat(c.x,c.y)); print('TV tower base',round(g),'footprint',round(B['g'][i].area))
lathe(M,c.x,c.y,g-3,[(21,0),(17,16),(12.5,34),(10.2,60),(9.6,110),(10.6,136),(15.5,152),(19.5,172),(20.4,186),(18.6,202),(14,214),(9.4,221)],(206,208,210),4,40)
for z in np.arange(140,216,4.2):
    r=np.interp(z,[136,152,172,186,202,214],[10.6,15.5,19.5,20.4,18.6,14])+.12; lathe(M,c.x,c.y,g-3,[(r,z),(r,z+2.3)],(52,66,80),4,40)
lathe(M,c.x,c.y,g-3,[(9.4,221),(4.2,228),(3.8,262),(3.0,264),(2.8,300),(1.9,302),(1.6,340),(.7,342),(.4,372)],(214,214,212),4,14)
# --- Buyuk Camlica Mosque: 72 m main dome (34 m wide), four 107.1 m and two 90 m minarets
i=[k for k,n in enumerate(B['name']) if n=='Büyük Çamlıca Camii'][0]; p=B['g'][i]; o=np.asarray(shapely.geometry.polygon.orient(p.minimum_rotated_rectangle).exterior.coords)[:4,:2]; c=o.mean(0); e1,e2=o[1]-o[0],o[2]-o[1]; g=float(np.median(zat(o[:,0],o[:,1]))); print('mosque obb',np.hypot(*e1).round(),np.hypot(*e2).round(),'area',round(p.area),'base',round(g))
a=e1/np.hypot(*e1); b=e2/np.hypot(*e2); la,lb=np.hypot(*e1),np.hypot(*e2); 
def block(cx,cy,w,l,z0,z1,col=STONE):
    q=np.array([c+a*(cx+s*w/2)+b*(cy+t*l/2) for s,t in((-1,-1),(1,-1),(1,1),(-1,1))])
    for j in range(4): k=(j+1)%4; M.face([[*q[j],g+z0],[*q[k],g+z0],[*q[k],g+z1],[*q[j],g+z1]],col,2)
    M.face([[*x,g+z1] for x in q],LEAD,4)
def dome(cx,cy,r,z,k=28,rise=.8):
    q=c+a*cx+b*cy; lathe(M,*q,g,[(r,z-r*.22),(r,z)],STONE,2,k); lathe(M,*q,g,[(r*np.cos(t),z+r*rise*np.sin(t)) for t in np.linspace(0,np.pi/2-.02,8)],LEAD,4,k); lathe(M,*q,g,[(.35,z+r*rise),(.05,z+r*rise+r*.16)],(200,170,80),4,6)
hw=min(la,lb)*.42
block(0,0,hw*2,hw*2,-4,22); block(0,0,hw*1.5,hw*1.5,22,34); block(0,0,38,38,34,48); dome(0,0,17,56,36,.94)
for s,t in((1,0),(-1,0),(0,1),(0,-1)): dome(s*hw*.55,t*hw*.55,hw*.33,35)
for s in(-1,1):
    for t in(-1,1): dome(s*hw*.78,t*hw*.78,hw*.17,23); dome(s*hw*.55,t*hw*.55,hw*.15,35)
for s,t,H in((1.08,1.08,107.1),(-1.08,1.08,107.1),(1.08,-1.08,107.1),(-1.08,-1.08,107.1),(1.08,0,90),(-1.08,0,90)):
    q=c+a*s*hw+b*t*hw; w=2.1; pr=[(w*1.7,-5),(w*1.7,H*.2),(w,H*.24)]
    for f in(.5,.62,.74): pr+=[(w*.95,H*f),(w*1.6,H*f+1.6),(w*1.6,H*f+2.8),(w*.85,H*f+2.8)]
    lathe(M,*q,g,pr+[(w*.75,H*.85)],STONE,2,14); lathe(M,*q,g,[(w*.95,H*.85),(.05,H)],LEAD,4,14)
# --- Maiden's Tower on its islet
x,y=tt.transform(29.00412,41.02112); sh=lambda w,l,ox=0,oy=0:[(x+ox-w/2,y+oy-l/2),(x+ox+w/2,y+oy-l/2),(x+ox+w/2,y+oy+l/2),(x+ox-w/2,y+oy+l/2)]
def bx(w,l,z0,z1,col,ox=0,oy=0,top=(150,146,140)):
    q=sh(w,l,ox,oy)
    for j in range(4): k=(j+1)%4; M.face([[*q[j],z0],[*q[k],z0],[*q[k],z1],[*q[j],z1]],col,2)
    M.face([[*v,z1] for v in q],top,2)
bx(46,32,-14,2.2,(150,146,138)); bx(24,15,2.2,9.5,(226,214,190),3,0,(150,70,50)); bx(8.4,8.4,2.2,17.5,(226,214,190),-9,0); bx(9.6,9.6,17.5,18.6,(236,230,214),-9,0); lathe(M,x-9,y,18.6,[(3.1,0),(3.1,3.2)],(236,230,214),2,12); lathe(M,x-9,y,21.8,[(3.6,0),(2.6,1.7),(.5,2.6),(.12,7.)],LEAD,4,12)
# --- corner towers of other well-known buildings, placed on their real outlines
def tower(x,y,prof,cap_,col,k=12):
    g=float(zat(x,y)); lathe(M,x,y,g-2,prof,col,2,k); lathe(M,x,y,g-2,cap_,LEAD,4,k)
def corners(f,inset):
    o=np.asarray(shapely.geometry.polygon.orient(f.minimum_rotated_rectangle).exterior.coords)[:4,:2]; c=o.mean(0); return o+(c-o)/np.hypot(*(c-o).T)[:,None]*inset
def named(n): return [B['g'][i] for i,q in enumerate(B['name']) if q==n][0]
for q in np.array([[-32149,994],[-32243,827],[-32468,954],[-32374,1121]])+(np.array([-32308.,974.])-np.array([[-32149,994],[-32243,827],[-32468,954],[-32374,1121]]))*.045:      # Selimiye Barracks: four seven-storey towers
    tower(*q,[(6.2,0),(6.2,33),(6.8,33.6),(6.8,34.6),(5.2,34.6),(5.2,38)],[(6.0,38),(4.6,40.5),(2.2,43),(.5,47),(.08,52)],(227,211,174),8)
o=corners(named('Haydarpaşa Tren İstasyonu'),6); o=o[np.argsort(o[:,0]+o[:,1])][:2]          # station: two round turrets on the sea side
for q in o: tower(*q,[(4.6,0),(4.6,26),(5.1,26.5),(5.1,27.5)],[(5.3,27.5),(3.6,33),(1.4,39),(.1,45)],(216,201,168),16)
o=corners(named('Kuleli Askerî Lisesi'),8); o=o[np.argsort(o[:,0])][:2]                     # Kuleli: two towers with conical caps facing the Bosphorus
for q in o: tower(*q,[(5.,0),(5.,27),(5.6,27.5),(5.6,29)],[(5.9,29),(3.4,37),(.1,47)],(239,236,226),12)
p=named('Hidiv Kasrı'); c_=corners(p,8)[np.argmax(corners(p,8)[:,1])]; tower(*c_,[(3.4,0),(3.4,25),(4.1,25.5),(4.1,26.5),(3.1,26.5),(3.1,30)],[(3.9,30),(.2,33.5)],(233,220,192),14)
i=[k for k,n in enumerate(B['name']) if n and 'Saracoğlu' in n and B['g'][k].area>15000][0]     # stadium: corner pylons with floodlights
for q in corners(B['g'][i],5):
    g=float(zat(*q)); beam([*q,g-2],[*q,g+46],1.6,STEEL,4,8,1.1); bx_=lambda d:[q[0]+d,q[1],g+46]; beam([q[0]-6,q[1],g+44],[q[0]+6,q[1],g+44],1.5,(232,234,236),4,4)
# --- the great mosques are built by monuments.py; only their places are noted here
import historic as HI
Cn=shapely.get_coordinates(shapely.centroid(B['g']))
json.dump([[float(v) for v in Cn[i]] for i,n in enumerate(B['name']) if n and HI.great(n,Cn[i])],open(os.path.join(WORK,'great.json'),'w'))
def put(lon,lat): return tt.transform(lon,lat)
x,y=named('Galata Kulesi').centroid.coords[0]; g=float(zat(x,y)); SB=(196,178,146)          # Galata Tower: 62.6 m to the tip, 16.5 m across
lathe(M,x,y,g-2,[(8.6,0),(8.25,10),(8.2,38),(8.7,38.6),(8.7,39.6),(8.0,39.6),(7.9,44.5),(8.6,45),(8.6,46.2),(6.9,46.2),(6.9,50.5)],SB,2,28); lathe(M,x,y,g-2,[(7.6,50.5),(4.2,56.5),(.5,62.6),(.12,64.6)],(92,106,116),4,28)
for zz,nw in((14,8),(22,8),(30,8),(41,14),(47.2,14)):
    for k in range(nw):
        t=2*np.pi*k/nw; r=7.02 if zz>46 else 8.28; d_=np.array([np.cos(t),np.sin(t)]); q=np.array([x,y])+d_*r; w_=np.array([-d_[1],d_[0]])*(.55 if zz>40 else .35); h_=2.3 if zz>40 else 1.5; M.face([[*(q-w_),g+zz-2],[*(q+w_),g+zz-2],[*(q+w_),g+zz-2+h_],[*(q-w_),g+zz-2+h_]],(50,48,46),2)
x,y=named('Beyazıt Kulesi Anıt Müzesi').centroid.coords[0]; g=float(zat(x,y)); lathe(M,x,y,g-2,[(6.2,0),(6.2,8),(4.6,11),(4.0,50),(5.4,53),(5.4,58.5),(4.5,58.5),(4.5,64),(3.9,64),(3.9,69),(3.3,69),(3.3,74)],(216,210,196),2,16); lathe(M,x,y,g-2,[(3.6,74),(.4,80),(.1,87)],LEAD,4,16)
def ob(x,y,w,w1,h,col,pl=2.5):
    g=float(zat(x,y)); R=lambda s,z:[[x-s,y-s,g+z],[x+s,y-s,g+z],[x+s,y+s,g+z],[x-s,y+s,g+z]]
    for s0,z0,s1,z1,c in((w*1.5,-1,w*1.5,pl,(206,200,188)),(w,pl,w1,h*.94,col),(w1,h*.94,.05,h,col)):
        a_,b_=R(s0,z0),R(s1,z1)
        for j in range(4): M.face([a_[j],a_[(j+1)%4],b_[(j+1)%4],b_[j]],c,2)
        if z0<0: M.face(R(s1,z1),c,2)
ob(-35734,745,1.25,.95,25,(200,172,150),5.5); ob(-35774,679,1.7,1.5,31,(176,160,136),3); ob(-35754,712,.35,.3,6.5,(96,112,98),.6)     # Theodosius' obelisk, walled obelisk, serpent column
x,y=put(28.97113,41.00869); g=float(zat(x,y)); lathe(M,x,y,g-1,[(3.2,0),(3.2,9),(1.75,10),(1.7,16),(1.85,16.3),(1.7,16.6),(1.65,23),(1.8,23.3),(1.6,23.6),(1.55,31),(2.1,31.5),(2.1,35)],(128,84,74),2,14)   # Column of Constantine
v=np.vstack(M.v); V=np.zeros(len(v),[('p','<f4',3),('n','i1',4),('c','u1',4)]); V['p']=v[:,:3]; V['n'][:,:3]=np.round(v[:,4:7]*127); V['n'][:,3]=v[:,3]; V['c'][:,:3]=np.clip(v[:,7:10],0,255); I=np.concatenate(M.i).astype('<u4')
open(os.path.join(OUT,'landmarks.bin.gz'),'wb').write(gzip.compress(struct.pack('<II',len(V),len(I))+V.tobytes()+I.tobytes())); print('landmark tris',len(I)//3)
# --- overview: 40 m heights and 10 m colour for the whole area
z=np.asarray(K.Z[::4,::4]); mn=z.copy(); print('overview',z.shape); open(os.path.join(OUT,'far_h.bin.gz'),'wb').write(gzip.compress(np.round((z+64)*64).astype('<u2').tobytes()))
A=(albedo(np.asarray(K.RGB))*255).astype('u1'); h2=A.shape[1]//2
for n,q in(('far_w',A[:,:h2]),('far_e',A[:,h2:])): cv2.imwrite(os.path.join(OUT,n+'.webp'),cv2.resize(q,(4096,5120),interpolation=cv2.INTER_AREA)[...,::-1],[cv2.IMWRITE_WEBP_QUALITY,84])
# --- labels
lab=[]; dist,asia=L('asia')
for n,gm in dist.items():
    q=shapely.maximum_inscribed_circle(max(K.polys(gm),key=lambda t:t.area),tolerance=50); q=shapely.get_coordinates(q)[0]; lab.append([n,round(q[0]),round(q[1]),round(float(zat(*q))),0])
for a in L('land'):
    if a['class']=='peak' and a['name'] and asia.contains(a['g']): lab.append([a['name'],round(a['g'].x),round(a['g'].y),round(float(zat(a['g'].x,a['g'].y))),2])
big=np.argsort(-B['h'])[:0]
seen=set()
for i in np.argsort(-(B['h']*1.0+np.sqrt(shapely.area(B['g']))*.4)):
    n=B['name'][i]
    if n and B['asia'][i] and n not in seen and len(n)>4 and 'Blok' not in n and len(seen)<260: seen.add(n); q=B['g'][i].centroid; lab.append([n,round(q.x),round(q.y),round(float(zat(q.x,q.y)+B['h'][i])),1])
json.dump(dict(x0=X0,y0=Y0,x1=X1,y1=Y1,T=T,labels=lab),open(os.path.join(WORK,'meta.json'),'w',encoding='utf8'),ensure_ascii=False); print('labels',len(lab))
