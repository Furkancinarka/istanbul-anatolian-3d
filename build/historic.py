"""Historic and special buildings: what a building is (from its mapped name, class and quarter), and the shapes that go with it.
Positions, outlines and orientation are real; dome sizes and minaret heights of the great mosques follow their published dimensions.
Which ordinary old house gets a timber or stone front is an informed guess based on the quarter it stands in."""
import re,numpy as np,shapely
from shapely.geometry.polygon import orient
STONE=np.array([214,206,188],'f4'); LEAD=np.array([126,136,144],'f4'); COPPER=np.array([126,168,148],'f4'); TILE=np.array([176,92,62],'f4'); GOLD=(200,170,80)
# --- great mosques: name -> dome diameter, dome top, half domes (2 on the axis, 4 all round, 0 none), minarets [(along, across, height)], hall side in m, courtyard length, wall colour
# along: -1 courtyard's outer end, 0 wall between courtyard and hall, 1 far end of the hall; across: -1..1
GREAT={
 'Ayasofya':dict(D=31.9,H=55.6,half=2,hall=(74,70),yard=0,col=(206,168,142),turn=123,mins=[(0,-1.02,60),(0,1.02,60),(1,-1.05,55),(1,1.05,58)],butt=1),
 'Süleymaniye Camii':dict(D=26.5,H=53,half=2,hall=(60,62),yard=46,mins=[(0,-1,76),(0,1,76),(-1,-1,56),(-1,1,56)]),
 'Sultanahmet Camii':dict(D=23.5,H=43,half=4,hall=(53,58),yard=50,mins=[(0,-1.04,64),(0,1.04,64),(1,-1.04,64),(1,1.04,64),(-1,-1,56),(-1,1,56)]),
 'Fatih Camii':dict(D=26,H=44,half=4,hall=(50,54),yard=44,mins=[(0,-1.03,57),(0,1.03,57)],near=(-37866,2286)),
 'Beyazıt Camii':dict(D=16.8,H=38,half=2,hall=(42,42),yard=40,mins=[(0,-1.75,58),(0,1.75,58)]),
 'Şehzadebaşı Camii':dict(D=19,H=37,half=4,hall=(42,42),yard=38,mins=[(0,-1.05,55),(0,1.05,55)]),
 'Yeni Camii':dict(D=17.5,H=36,half=4,hall=(42,42),yard=38,mins=[(0,-1.05,52),(0,1.05,52)],near=(-35992,1968)),
 'Nuruosmaniye Camisi':dict(D=25.4,H=43.5,half=0,hall=(34,34),yard=24,mins=[(0,-1.12,54),(0,1.12,54)]),
 'Yavuz Sultan Selim Câmi':dict(D=24.5,H=33,half=0,hall=(30,30),yard=36,mins=[(0,-1.1,46),(0,1.1,46)]),
 'Büyük Mecidiye Camii':dict(D=12.2,H=30,half=0,hall=(18,18),yard=0,mins=[(0,-1.08,40),(0,1.08,40)],col=(232,222,204),slim=1),
 'Bezmialem Valide Sultan Camii':dict(D=17,H=33,half=0,hall=(25,25),yard=0,mins=[(0,-1.06,43),(0,1.06,43)],col=(228,220,204),near=(-34039,4160),slim=1),
 'Nusretiye Camii':dict(D=15,H=33,half=0,hall=(20,20),yard=0,mins=[(0,-1.12,48),(0,1.12,48)],col=(224,216,200),slim=1),
 'Yıldız Hamidiye Camii':dict(D=9,H=27,half=0,hall=(15,15),yard=0,mins=[(0,0,40)],col=(230,222,206),slim=1),
 'Kılıç Ali Paşa Camii':dict(D=12.7,H=27,half=2,hall=(29,26),yard=0,mins=[(0,1.05,42)]),
 'Laleli Camii':dict(D=12.5,H=29,half=0,hall=(24,22),yard=24,mins=[(0,-1.05,45),(0,1.05,45)]),
 'Büyük Selimiye Camii':dict(D=14.6,H=32,half=0,hall=(25,25),yard=0,mins=[(0,-1.1,47),(0,1.1,47)]),
 'Mihrimah Sultan Camii':dict(D=20,H=37,half=0,hall=(28,28),yard=0,mins=[(0,1.1,48)],near=(-39042,3356)),
 'Yeni Valide Camii':dict(D=13.5,H=30,half=0,hall=(25,25),yard=26,mins=[(0,-1.05,46),(0,1.05,46)]),
 'Atik Valide Camii':dict(D=12.7,H=27,half=2,hall=(34,26),yard=28,mins=[(0,-1.05,42),(0,1.05,42)]),
 'Eyüp Sultan Camii':dict(D=17.5,H=32,half=2,hall=(32,32),yard=26,mins=[(0,-1.05,50),(0,1.05,50)],near=(-39202,5438)),
}
def great(name,c):
    s=GREAT.get(name)
    return s if s and ('near' not in s or np.hypot(c[0]-s['near'][0],c[1]-s['near'][1])<60) else None
def great_mosque(m,lathe,cap,p,g,s):
    """Central dome on a stepped base with half domes, small domes on the corners and round the courtyard, minarets. m: mesh, p: real outline, g: ground."""
    o=np.asarray(orient(p.minimum_rotated_rectangle).exterior.coords)[:4,:2]; cen=np.asarray(p.centroid.coords)[0]; az=np.radians(s.get('turn',151)); q=np.array([np.sin(az),np.cos(az)])
    e=[(o[(i+1)%4]-o[i])/np.hypot(*(o[(i+1)%4]-o[i])) for i in range(4)]; a=max(e,key=lambda v:v@q); b=np.array([-a[1],a[0]]); pr=shapely.get_coordinates(p); u,v=(pr-cen)@a,(pr-cen)@b; u0,u1=u.min(),u.max(); cv=(v.min()+v.max())/2
    hl,hw=s['hall']; yd=min(s['yard'],max(0,u1-u0-hl)) if s['yard'] and (u1-u0)>hl*1.25 else s['yard']; tot=hl+yd; k=(u1-u0)/tot if s['yard'] else 1.; k=float(np.clip(k,.86,1.14)); hl*=k; yd*=k
    w0=min(hw*k,(v.max()-v.min())*1.02) if (v.max()-v.min())>hw*.7 else hw; uc=u1-hl/2; col=np.array(s.get('col',STONE),'f4'); R=s['D']/2; H=s['H']
    P=lambda x,y,z:np.array([*(cen+a*x+b*(cv+y)),g+z])
    def box(x0,x1,y0,y1,z0,z1,c=col,top=LEAD):
        r=[(x0,y0),(x1,y0),(x1,y1),(x0,y1)]
        for i in range(4):
            j=(i+1)%4; m.face([P(*r[i],z0),P(*r[j],z0),P(*r[j],z1),P(*r[i],z1)],c,2)
        m.face([P(*t,z1) for t in r],top,4)
    def dome(x,y,r,z,k_=18,rise=.84,drum=.3):
        t=P(x,y,0)[:2]; lathe(m,*t,g,[(r*1.03,z-r*drum),(r*1.03,z)],col,2,k_); lathe(m,*t,g,[(r*np.cos(h),z+r*rise*np.sin(h)) for h in np.linspace(0,np.pi/2-.03,6 if k_>12 else 4)],LEAD,4,k_)
        if r>3: lathe(m,*t,g,[(.25,z+r*rise),(.04,z+r*rise+max(1.6,r*.2))],GOLD,4,5)
    def halfd(x,y,r,z,dx,dy,k_=14):              # quarter sphere leaning against the centre
        an=np.arctan2(dy,dx)+np.linspace(-np.pi/2,np.pi/2,k_+1); el=np.linspace(0,np.pi/2,6)
        for i in range(k_):
            m.face([P(x+r*np.cos(an[i]),y+r*np.sin(an[i]),z-r*.42),P(x+r*np.cos(an[i+1]),y+r*np.sin(an[i+1]),z-r*.42),P(x+r*np.cos(an[i+1]),y+r*np.sin(an[i+1]),z),P(x+r*np.cos(an[i]),y+r*np.sin(an[i]),z)],col,2)
            for h0,h1 in zip(el,el[1:]):
                f=lambda t,h:P(x+r*np.cos(h)*np.cos(t),y+r*np.cos(h)*np.sin(t),z+r*.86*np.sin(h)); m.face([f(an[i],h0),f(an[i+1],h0),f(an[i+1],h1),f(an[i],h1)][:4 if h1<1.5 else 3],LEAD,4)
    top=H-R*.84; hx,hy=hl/2,w0/2; h1=top*.50; h2=top*.78; sq=R*1.12
    box(uc-hx,uc+hx,-hy,hy,-3,h1); box(uc-sq,uc+sq,-sq,sq,h1,top-R*.18)
    for sx in(-1,1):                                # weight towers round the main dome
        for sy in(-1,1): dome(uc+sx*sq*1.0,sy*sq*1.0,R*.17,top-R*.05,10,1.0,1.4)
    dome(uc,0,R,top,32,.84,.22)
    for i in range(24):                             # dark windows round the drum
        t=2*np.pi*i/24; d=np.array([np.cos(t),np.sin(t)]); n=np.array([-d[1],d[0]])*R*.055; c0=d*R*1.045; m.face([P(uc+c0[0]-n[0],c0[1]-n[1],top-R*.19),P(uc+c0[0]+n[0],c0[1]+n[1],top-R*.19),P(uc+c0[0]+n[0],c0[1]+n[1],top-R*.03),P(uc+c0[0]-n[0],c0[1]-n[1],top-R*.03)],(52,54,58),2)
    dirs=[(1,0),(-1,0)]+([(0,1),(0,-1)] if s['half']==4 else []) if s['half'] else []
    for dx,dy in dirs:
        r=min(R*.92,(hx if dx else hy)-sq*.35); halfd(uc+dx*sq*.98,dy*sq*.98,r,top-R*.28,dx,dy)
        for t in(-1,1): x,y=(dx*sq+dx*r*.62)+dy*t*r*.72,(dy*sq+dy*r*.62)+dx*t*r*.72; halfd(uc+x,y,r*.42,h2-R*.12,dx+dy*t*.8,dy+dx*t*.8,8)
    for sx in(-1,1):                                # corner domes of the hall
        for sy in(-1,1):
            rr=max(1.6,min(hx,hy)*.17); 
            if hx-sq>rr*1.3 and hy-sq>rr*1.3: dome(uc+sx*(hx-rr*1.35),sy*(hy-rr*1.35),rr,h1+rr*.5,12)
    if not dirs or s['half']==2:                    # great arches / side aisles
        n_=5; rr=min(3.4,hl/n_*.42)
        if hy-sq>rr*1.6:
            for sy in(-1,1): [dome(uc-hx+hl*(i+.5)/n_,sy*(hy-rr*1.25),rr,h1+rr*.3,10) for i in range(n_)]
    if s.get('butt'):                               # Hagia Sophia: four heavy buttresses
        for sx in(-1,1):
            for sy in(-1,1): box(uc+sx*R*.92-3.6,uc+sx*R*.92+3.6,min(sy*sq*.7,sy*hy*.98),max(sy*sq*.7,sy*hy*.98),h1,top-R*.36)
    wn=lambda y0,y1,x,z0,z1:m.face([P(x,y0,z0),P(x,y1,z0),P(x,y1,z1),P(x,y0,z1)],(58,60,64),2)
    for zf in((.16,.36),(.50,.68),(.78,.92)):           # rows of windows on the hall
        for i in range(max(4,int(hl/5))):
            x=uc-hx+hl*(i+.5)/max(4,int(hl/5)); 
            for sy in(-1,1): m.face([P(x-.75,sy*(hy+.06),h1*zf[0]),P(x+.75,sy*(hy+.06),h1*zf[0]),P(x+.75,sy*(hy+.06),h1*zf[1]),P(x-.75,sy*(hy+.06),h1*zf[1])],(58,60,64),2)
        for i in range(max(4,int(w0/5))): y=-hy+w0*(i+.5)/max(4,int(w0/5)); wn(y-.75,y+.75,uc+hx+.06,h1*zf[0],h1*zf[1]); wn(y-.75,y+.75,uc-hx-.06,h1*zf[0],h1*zf[1])
    xe=uc-hx
    if yd>10:                                       # courtyard with domed arcades
        x0=xe-yd; t=min(6.4,yd*.17); za=min(9.5,h1*.62); hc=hy*.98
        box(x0,xe,-hc,-hc+t,-3,za); box(x0,xe,hc-t,hc,-3,za); box(x0,x0+t,-hc+t,hc-t,-3,za); box(xe-t,xe,-hc+t,hc-t,-3,za*1.12)
        nx=max(3,round((yd-t)/t)); ny=max(3,round((2*hc-t)/t)); r=t*.40
        for i in range(nx+1):
            for sy in(-1,1): dome(x0+t/2+(yd-t)*i/nx,sy*(hc-t/2),r,za+r*.4,10)
        for j in range(1,ny):
            y=-hc+t/2+(2*hc-t)*j/ny; dome(x0+t/2,y,r,za+r*.4,10); dome(xe-t/2,y,r*1.05,za*1.12+r*.4,10)
        for i in range(nx):                         # arches towards the court
            x=x0+t+(yd-2*t)*(i+.5)/nx; w=(yd-2*t)/nx*.36
            for sy in(-1,1): m.face([P(x-w,sy*(hc-t-.06),.2),P(x+w,sy*(hc-t-.06),.2),P(x+w,sy*(hc-t-.06),za*.62),P(x+w*.5,sy*(hc-t-.06),za*.78),P(x-w*.5,sy*(hc-t-.06),za*.78),P(x-w,sy*(hc-t-.06),za*.62)],(70,68,64),2)
        for c_ in range(12):
            t0,t1=2*np.pi*c_/12,2*np.pi*(c_+1)/12
        f=P((x0+xe)/2,0,0)[:2]; lathe(m,*f,g,[(3,-1),(3,3.6)],col,2,6); lathe(m,*f,g,[(3.5,3.6),(0.1,5.6)],LEAD,4,6)
    for al,ac,Hm in s['mins']:
        x=xe+al*hl if al>=0 else xe+al*yd*.97+1.5; y=ac*hy; t=P(x,y,0)[:2]; w=1.25 if s.get('slim') else 1.25+Hm*.011; pf=[(w*1.55,-3),(w*1.55,Hm*.20),(w*1.02,Hm*.25)]; bal=(.50,.66) if Hm<60 else (.44,.57,.70)
        for f in bal: pf+=[(w*.98,Hm*f-1.5),(w*1.65,Hm*f),(w*1.65,Hm*f+1.15),(w*.9,Hm*f+1.15)]
        lathe(m,*t,g,pf+[(w*.84,Hm*.82)],col if name_red(s,al,ac) is None else name_red(s,al,ac),2,12); lathe(m,*t,g,[(w*1.02,Hm*.82),(.07,Hm*.975)],LEAD,4,12); lathe(m,*t,g,[(.16,Hm*.975),(.03,Hm)],GOLD,4,4)
    return (uc,hx,hy)
def name_red(s,al,ac): return (172,128,108) if s.get('butt') and al==1 and ac>0 else None       # Hagia Sophia's brick minaret
# ---- what kind of building is it?
PAL=re.compile(r'Saray[ıi]?\b|Sarayı|Kasrı|Kasr|Köşkü|Konağı|Yalısı|Dairesi|Muayede|Kışlası|Gar[ıi]\b|İstasyonu|Büyük Postane|Erkek Lisesi|Kız Lisesi|Askerî Lisesi|Arkeoloji|Valiliği|Defterdar|Konsolos|Konsül|Kilise|Patrik|Sinagog|Pasaj|Palas|Müzesi|İskelesi|Vakıf Han|Adliye|Rektörlük',re.I)
HAN=re.compile(r'Medrese|Hamam|Hanı\b|İmaret|Külliye|Türbe|Tabhane|Tâbhâne|Kervansaray|Bedesten|Sarnıc|Darüşşifa|Bâb|Bab-ı|Çarşısı|Saray Mutfak|Harem-i|Kutsal Emanet|Koğuşu|Aya İrini|Kariye|Fethiye|Zeyrek|Tekfur|İbrahim Paşa Sarayı|Matbaa-i|Kulesi|Burcu|Sıbyan|Kütüphanesi',re.I)
NOT=re.compile(r'Apart|Sitesi|Residence|Nikah|Spor|Düğün|Otel|Hotel|Yurdu|İş Han|Metro|Plaza|Ortaokul|İlkokul|Sünnet|Adalet|Beyaz Saray|Kültür Merkezi|Otobüs|Tenet|Hastane',re.I)
COPPERN=re.compile(r'Çırağan'); MALL=re.compile(r'\bAVM\b|Alışveriş|Shopping|Outlet|Zorlu Center|Akmerkez|İstinyePark|Kanyon|Buyaka|Meydan İstanbul|Capitol|Viaport Marina|ÖzdilekPark')
# quarters with old fabric: (lon, lat, radius m, share of timber houses, share of carved stone fronts)
Q_=[(28.9495,41.0315,620,.30,.10),(28.9625,41.0175,520,.38,.06),(28.9570,41.0200,330,.45,.04),(28.9800,41.0040,560,.34,.12),(28.9690,41.0045,520,.20,.10),(28.9400,41.0060,900,.14,.04),(28.9365,41.0280,500,.16,.04),(29.0310,41.0365,430,.42,.08),(29.0530,41.0520,420,.34,.05),(29.0655,41.0730,450,.38,.04),(29.0740,41.0840,500,.36,.03),(29.0430,41.0680,420,.48,.06),(29.0270,41.0480,300,.20,.16),
    (28.9775,41.0315,780,.02,.55),(28.9745,41.0255,420,.03,.50),(28.9765,41.0145,520,.03,.38),(28.9705,41.0120,480,.03,.24),(28.9870,41.0480,500,.02,.22),(29.0260,40.9870,650,.06,.16),(29.0300,40.9960,380,.05,.20),(29.0150,41.0240,600,.16,.08),
    (29.1280,40.8740,1300,.55,.03),(29.0880,40.8760,1000,.50,.03),(29.0660,40.8800,800,.45,.02),(29.0530,40.9080,800,.40,.03)]
QXY=None
def quarter(x,y):
    global QXY
    if QXY is None:
        from common import tr
        t=tr(); QXY=[(*t.transform(a,b),r,w,s) for a,b,r,w,s in Q_]
    w=s=0.
    for a,b,r,w_,s_ in QXY:
        d=np.hypot(x-a,y-b)/r
        if d<1.3: k=1-max(0,d-.75)/.55; w=max(w,w_*k); s=max(s,s_*k)
    return w,s
def kind(nm,cl,x,y,a,fl,rnd,shore):
    """0 nothing special, 1 carved stone (palace, station, Pera fronts), 2 timber house, 3 Ottoman stone and brick, 4 mall"""
    if nm:
        if MALL.search(nm) and a>900: return 4
        if not NOT.search(nm):
            if HAN.search(nm): return 3
            if PAL.search(nm) and a>60: return 2 if re.search('Yalısı|Köşkü|Konağı',nm) and a<900 and fl<=4 else 1
    if cl in('church','train_station') and a>120: return 1
    if cl=='retail' and a>7000: return 4
    if cl in('industrial','warehouse','shed','garage','roof','hut','greenhouse','mosque'): return 0
    w,s=quarter(x,y); r=rnd.random()
    if shore<45 and fl<=3 and a>70 and r<.55: return 2
    if fl<=4 and a<380 and r<w: return 2
    if 3<=fl<=7 and a<1600 and w<=r<w+s: return 1
    return 0
TIMBER=np.array([[122,78,54],[104,70,50],[236,230,216],[226,200,160],[196,122,96],[168,186,182],[206,182,120],[150,160,140],[214,170,160],[90,74,62]],'f4')
CARVED=np.array([[222,210,184],[206,196,176],[232,224,208],[200,184,158],[214,198,170],[190,182,170],[226,206,188]],'f4')
def roof(m,cap,p,z,col,seed,slope=.5,over=.5,mat=0,maxh=6.5):
    """Pitched roof on any outline, courtyards included: rings stepped inwards, closed by a small flat ridge."""
    import mapbox_earcut as ec
    s=p.simplify(.4); s=s if s.geom_type=='Polygon' and not s.is_empty else p
    cur=s.buffer(over,join_style='mitre',mitre_limit=2.5); cur=cur if cur.geom_type=='Polygon' else s; r=shapely.maximum_inscribed_circle(s).length; hh=min(r*slope,maxh); d=0.; z0=z-over*slope; steps=[.34,.67,.93]
    for f in steps:
        out=[]; nx=s.buffer(-r*f,join_style='mitre',mitre_limit=3)
        np_=[q for q in shapely.get_parts(nx) if q.geom_type=='Polygon' and q.area>.3] if not nx.is_empty else []
        for c in shapely.get_parts(cur) if cur.geom_type!='Polygon' else [cur]:
            ins=[q for q in np_ if c.contains(q.representative_point())]; rs=[np.asarray(c.exterior.coords)[:-1,:2]]+[np.asarray(h.coords)[:-1,:2] for h in c.interiors]; zs=[np.full(len(q),z0) for q in rs]; fill=[]
            rest=c
            for q in ins: rest=rest.difference(q)
            z1=z+hh*f
            for w in shapely.get_parts(rest):
                if w.geom_type!='Polygon' or w.area<.02: continue
                w=orient(w); rr=[np.asarray(t.coords)[:-1,:2] for t in [w.exterior,*w.interiors]]; v=np.vstack(rr); ix=ec.triangulate_float64(v,np.cumsum([len(t) for t in rr]).astype('u4')).reshape(-1,3)
                if not len(ix): continue
                db=shapely.distance(shapely.points(v),shapely.union_all([c.exterior,*c.interiors])); zz=np.where(db<.02,z0,z1); pv=np.column_stack([v,zz]); A,B,C=pv[ix[:,0]],pv[ix[:,1]],pv[ix[:,2]]; n=np.cross(B-A,C-A); fl=n[:,2]<0; n[fl]*=-1; ix=ix.copy(); ix[fl]=ix[fl][:,::-1]; n/=np.linalg.norm(n,axis=1)[:,None]+1e-9
                m.tri(pv[ix].reshape(-1,3),np.arange(ix.size),np.repeat(n,3,0),col,mat,seed)
            for q in ins: out.append(q)
        if not out: return
        cur=shapely.multipolygons(out) if len(out)>1 else out[0]; z0=z+hh*f
    for c in shapely.get_parts(cur) if cur.geom_type!='Polygon' else [cur]: cap(m,c,z0,col,mat,seed)
def small_domes(m,lathe,cap,p,z,seed,pitch=6.6):
    """Rows of lead domes, as on medreses, baths, caravanserais and covered markets."""
    s=p.buffer(-.4); r=shapely.maximum_inscribed_circle(s).length if not s.is_empty else 0
    o=np.asarray(orient(p.minimum_rotated_rectangle).exterior.coords)[:4,:2]; e1=o[1]-o[0]; e2=o[3]-o[0]; L1,L2=np.hypot(*e1),np.hypot(*e2); e1/=L1; e2/=L2; pt=[]
    pitch=max(pitch,np.sqrt(p.area/90)); n1,n2=max(1,round(L1/pitch)),max(1,round(L2/pitch))
    for i in range(n1):
        for j in range(n2):
            c=o[0]+e1*L1*(i+.5)/n1+e2*L2*(j+.5)/n2
            if s.contains(shapely.Point(c)): rr=min(.43*min(L1/n1,L2/n2),s.exterior.distance(shapely.Point(c))+.3); pt.append((c,rr))
    for c,rr in pt:
        if rr>1.1: lathe(m,*c,z,[(rr,0),(rr,rr*.25),(rr*.82,rr*.72),(rr*.45,rr*1.05),(.05,rr*1.18)],LEAD,4,10,seed)
def portals(m,d_,TL,bx,zat):
    """Concrete mouths of the road tunnels: piers, lintel, dark opening, and wing walls where a hill rises behind."""
    K=np.array([q['k'] for q in TL]) if TL else np.zeros((0,2))
    for i,q in enumerate(TL):
        o=K[i]
        if not(bx[0]<=o[0]<bx[2] and bx[1]<=o[1]<bx[3]): continue
        d=np.array(q['d']); v=np.array([-d[1],d[0]]); hw=q['w']/2+.5; z=q['z']; H=5.3 if q['w']>3.5 else 4.2; T=z+H+1.3; D=9. if q['hill'] else 2.4; C=(158,156,150); col=np.array(C,'f4'); side={1:1.1,-1:1.1}
        for j in np.flatnonzero(np.hypot(*(K-o).T)<25):       # twin bores share the wall between them
            if j!=i and abs((K[j]-o)@d)<9:
                l=(K[j]-o)@v; sg=1 if l>0 else -1; side[sg]=min(side[sg],max(.3,(abs(l)-hw-TL[j]['w']/2-.5)/2))
        for sg in(1,-1):
            a,b=hw,hw+side[sg]; r=np.array([o+v*sg*a,o+v*sg*b,o+v*sg*b+d*D,o+v*sg*a+d*D,o+v*sg*a]); r=r if np.cross(r[1]-r[0],r[2]-r[1])>0 else r[::-1]; m.wall(r,z-2,T,C,20+i%50,3+16)
            if q['hill'] and side[sg]>1:
                p0=o+v*sg*b; p1=p0+(v*sg*.5-d*.87)*9
                for f in([[*p0,z-2],[*p1,z-2],[*p1,z+1.],[*p0,T]],[[*p0,T],[*p1,z+1.],[*p1,z-2],[*p0,z-2]]): m.face(f,col*.95,2)
        L,R=o+v*(hw+side[1]),o-v*(hw+side[-1]); q0,q1=o+v*hw,o-v*hw; P=lambda p,h:[*p,h]
        for A,B,lo,hi_,c,off in((L,R,z+H,T,col,-.12),(q0,q1,z-1.5,z+H,np.array([11,12,15],'f4'),.45)):
            f=[P(A+d*off,lo),P(B+d*off,lo),P(B+d*off,hi_),P(A+d*off,hi_)]; n=np.cross(np.subtract(f[1],f[0]),np.subtract(f[2],f[0])); m.face(f if n[:2]@d<0 else f[::-1],c,2)
        m.face([P(q0-d*.12,z+H),P(q1-d*.12,z+H),P(q1+d*.5,z+H),P(q0+d*.5,z+H)],col*.5,2); m.face([P(q0+d*.5,z+H),P(q1+d*.5,z+H),P(q1-d*.12,z+H),P(q0-d*.12,z+H)],col*.5,2); m.face([P(L-d*.12,T),P(R-d*.12,T),P(R+d*D,T),P(L+d*D,T)],col,2)
        if not q['hill']:                                    # on level ground the covered way sinks away under a grassy slope, as far as nothing stands there
            ob=[r['g'].buffer(r['w']/2+.6,cap_style='flat') for r in d_['road'] if r['t']=='g' and r['g'].distance(shapely.Point(o))<50]+[b for b in d_['bfoot'] if b.distance(shapely.Point(o))<50]
            for S in(34.,26.,18.,11.,0):
                if S and not any(shapely.Polygon([L+d*D,R+d*D,R+d*S,L+d*S]).intersects(x) for x in ob): break
            if S:
                zl,zr=float(zat(*(L+d*S)))-.3,float(zat(*(R+d*S)))-.3; gr=np.array([104,116,74],'f4'); a,b,c,e=P(L+d*D,T),P(R+d*D,T),P(R+d*S,zr),P(L+d*S,zl); f=[a,b,c,e]; n=np.cross(np.subtract(f[1],f[0]),np.subtract(f[2],f[0])); m.face(f if n[2]>0 else f[::-1],gr,2)
                for A,B,zz in((a,e,zl),(b,c,zr)): t=[A,B,[A[0],A[1],zz-2]]; m.face(t,col*.95,2); m.face(t[::-1],col*.95,2)
                r=np.array([L+d*D,R+d*D,R+d*S*.75,L+d*S*.75,L+d*D]); r=r if np.cross(r[1]-r[0],r[2]-r[1])>0 else r[::-1]; m.wall(r+0,z-1,z+.9,(104,116,74),3,3+16)
def merlon(m,p,z,col,bd):
    """Battlements along the outer edge of a wall top; edges that only cut a wall into steps (not on bd) get none."""
    for r in [p.exterior,*p.interiors]:
        c=np.asarray(r.coords)[:,:2]
        for a,b in zip(c,c[1:]):
            L=np.hypot(*(b-a))
            if L<1.6 or bd.distance(shapely.Point((a+b)/2))>.06: continue
            u=(b-a)/L; v=np.array([-u[1],u[0]]); n=max(1,int(L/2.4)); s=L/n
            for k in range(n):
                q=a+u*s*(k+.5)+v*.36; rr=[q-u*.6-v*.35,q+u*.6-v*.35,q+u*.6+v*.35,q-u*.6+v*.35]
                for j in range(4): m.face([[*rr[j],z],[*rr[(j+1)%4],z],[*rr[(j+1)%4],z+1.1],[*rr[j],z+1.1]],col,2)
                m.face([[*t,z+1.1] for t in rr],col,2)
def wallmask(d):
    """Footprints in the building layer that are really pieces of the city walls."""
    W=[a['g'] for a in d['infra'] if a['class']=='city_wall']; b=d['b']; g=b['g']
    if not W or not len(g): return np.zeros(len(g),bool)
    U=shapely.union_all([x.buffer(3.5) for x in W]); shapely.prepare(U); A=shapely.area(g)
    return (shapely.area(shapely.intersection(g,U))>.6*A)&np.array([not n or bool(re.search('Kapı$|Sur|Gate|Burc|Kule',n)) for n in b['name']])&(A>10)
def walltower(m,cap,p,zat,h):
    L=p.exterior.length
    if L>120 and p.area<3*L: return          # the wall itself: drawn from its own line
    c=shapely.get_coordinates(p); gz=zat(c[:,0],c[:,1]); zt=float(np.median(gz))+float(np.clip(h,11,16)); p=orient(p.simplify(.2)); col=np.array([186,168,142],'f4')
    for r in [p.exterior,*p.interiors]: m.wall(np.asarray(r.coords)[:,:2],float(gz.min())-1.5,zt,(186,168,142),7,215)
    cap(m,p,zt,col,2,7); merlon(m,p,zt,col,p.boundary)
def city_wall(m,d,zat,bx):
    """Land and sea walls along their mapped course, with towers about every 55 m. Real line; height and tower rhythm typical."""
    x0,y0,x1,y1=bx
    for a in d['infra']:
        g=a['g']; ac=a['class']
        if ac=='aqueduct' and g.geom_type in('Polygon','MultiPolygon'):      # Valens aqueduct: two tiers of arches
            o=np.asarray(orient(g.minimum_rotated_rectangle).exterior.coords)[:4,:2]; e1,e2=o[1]-o[0],o[2]-o[1]
            if np.hypot(*e1)<np.hypot(*e2): o=np.roll(o,-1,0); e1,e2=o[1]-o[0],o[2]-o[1]
            L=np.hypot(*e1); W=max(2.5,min(np.hypot(*e2),5.5)); u=e1/L; v=e2/np.hypot(*e2); c0=(o[0]+o[3])/2; n=max(3,int(L/5.6)); top=max(float(zat(*(c0+u*t))) for t in np.linspace(0,L,12))+13.; col=np.array([176,164,144],'f4')
            n=max(3,int(L/6.6)); st=L/n; road=d.get('roadu'); nr=np.array([-u[1],u[0]])
            pier=[i for i in range(n+1) if not(road is not None and road.dwithin(shapely.Point(c0+u*st*i),4.2)) or i in(0,n)]      # wider arches where a street runs through
            for i in pier:
                q=c0+u*st*i
                if not(x0<=q[0]<x1 and y0<=q[1]<y1): continue
                gz=float(zat(*q)); r=np.array([q-u*1.6-v*W/2,q+u*1.6-v*W/2,q+u*1.6+v*W/2,q-u*1.6+v*W/2,q-u*1.6-v*W/2]); r=r if np.cross(r[1]-r[0],r[2]-r[1])>0 else r[::-1]; m.wall(r,gz-2,top,(176,164,144),i*37%200,3+16)
            for i,j in zip(pier,pier[1:]):
                a0,a1=c0+u*(st*i+1.6),c0+u*(st*j-1.6); w=np.hypot(*(a1-a0)); md=(a0+a1)/2
                if not(x0<=md[0]<x1 and y0<=md[1]<y1) or w<.5: continue
                gz=float(zat(*md)); R=w/2; tiers=[(top-.9,min(R,3.6))]; lo=gz+(top-gz)*.52
                if top-gz>11 and j-i==1: tiers.append((lo,R))
                for zt,Rz in tiers:                       # the arch itself: straight strips between its curve and the course above
                    zt2=top if zt>lo+1 else lo+.9; K=10
                    for k in range(K):
                        t0,t1=np.pi*k/K,np.pi*(k+1)/K; p0,p1=md-u*R*np.cos(t0),md-u*R*np.cos(t1); z0,z1=zt-Rz+Rz*np.sin(t0),zt-Rz+Rz*np.sin(t1)
                        for sg in(-1,1): f=v*sg*W/2; m.face([[*(p0+f),z0],[*(p1+f),z1],[*(p1+f),zt2],[*(p0+f),zt2]],col,2)
                        f=v*W/2; m.face([[*(p0-f),z0],[*(p1-f),z1],[*(p1+f),z1],[*(p0+f),z0]],col*.8,2)
                    f=v*W/2; m.face([[*(a0-f),zt2],[*(a1-f),zt2],[*(a1+f),zt2],[*(a0+f),zt2]],col,2)
            continue
        if ac!='city_wall': continue
        ln=[g] if g.geom_type=='LineString' else []; col=np.array([186,168,142],'f4')
        if g.geom_type in('Polygon','MultiPolygon'):
            for p in shapely.get_parts(g):
                p=orient(p.simplify(.3)); bd=p.boundary; p=p.intersection(shapely.box(*bx))
                u0,v0,u1,v1=p.bounds if not p.is_empty else (0,0,0,0); cells=[p] if p.is_empty or max(u1-u0,v1-v0)<16 else [shapely.intersection(p,shapely.box(gx,gy,gx+14,gy+14)) for gx in np.arange(np.floor(u0/14)*14,u1,14) for gy in np.arange(np.floor(v0/14)*14,v1,14)]      # the wall steps down the slope
                for p in [orient(w) for q_ in cells for w in shapely.get_parts(q_) if w.geom_type=='Polygon']:
                    if p.area<2: continue
                    c=shapely.get_coordinates(p); gz=zat(c[:,0],c[:,1]); zt=float(np.median(gz))+8.5; zt=max(zt,float(gz.max())+5)
                    for r in [p.exterior,*p.interiors]: m.wall(np.asarray(r.coords)[:,:2],float(gz.min())-1,zt,(186,168,142),7,7+192+16)
                    import tile; tile.cap(m,p,zt,col,2,7); merlon(m,p,zt,col,bd)
        for l in ln:
            n=max(1,int(l.length/11)); pts=shapely.get_coordinates(shapely.line_interpolate_point(l,np.linspace(0,l.length,n+1))); 
            for i in range(n):
                a_,b_=pts[i],pts[i+1]; mid=(a_+b_)/2
                if not(x0<=mid[0]<x1 and y0<=mid[1]<y1): continue
                u=(b_-a_)/max(np.hypot(*(b_-a_)),.1); v=np.array([-u[1],u[0]]); g0=float(min(zat(*a_),zat(*b_))); rn=abs(np.sin(mid[0]*.113+mid[1]*.071)); H=10.5-4.5*(rn>.86)-1.2*rn; tw=i%5==2
                if d['roadu'] is not None and d['roadu'].dwithin(shapely.LineString([a_,b_]),1.5): continue              # a gate or a road through the wall
                def bxw(ca,hu,hv,z1):
                    r=np.array([ca-u*hu-v*hv,ca+u*hu-v*hv,ca+u*hu+v*hv,ca-u*hu+v*hv,ca-u*hu-v*hv]); m.wall(r,g0-1.5,z1,(186,168,142),int(rn*200),7+192+16); m.face([[*t,z1] for t in r[:4]],col*.95,2)
                    for k in range(int(hu*2/2.4)):
                        for sg in(-1,1): q=ca-u*hu+u*(1.2+2.4*k)+v*sg*(hv-.35); rr=[q-u*.6-v*.35,q+u*.6-v*.35,q+u*.6+v*.35,q-u*.6+v*.35]; [m.face([[*rr[j],z1],[*rr[(j+1)%4],z1],[*rr[(j+1)%4],z1+1.1],[*rr[j],z1+1.1]],col,2) for j in range(4)]; m.face([[*t,z1+1.1] for t in rr],col,2)
                bxw(mid,np.hypot(*(b_-a_))/2+.1,1.9,g0+H)
                if tw: bxw(mid,4.6,5.2,g0+H+5.5)
def bazaar(m,d,bx,cap,hipf,zat):
    """Covered market halls of the Grand Bazaar inside its mapped outline: long tiled roofs in rows, the domed inner hall in the middle."""
    for a in d['lu']:
        if a['name']!='Kapalı Çarşı': continue
        p=a['g'] if a['g'].geom_type=='Polygon' else max(shapely.get_parts(a['g']),key=lambda q:q.area); hs=shapely.union_all(d['bfoot']) if len(d['bfoot']) else shapely.Polygon(); p0=p.buffer(-.5); o=np.asarray(orient(p.minimum_rotated_rectangle).exterior.coords)[:4,:2]; e1,e2=o[1]-o[0],o[3]-o[0]; L1,L2=np.hypot(*e1),np.hypot(*e2); e1/=L1; e2/=L2; st=17.; rw=4.6; cm=p.centroid; rng=np.random.default_rng(4)
        for i in range(int(L1//st)+1):
            for j in range(int(L2//(st*1.7))+1):
                q=o[0]+e1*st*i+e2*st*1.7*j; r=shapely.Polygon([q,q+e1*(st-.0),q+e1*(st-.0)+e2*(st*1.7),q+e2*st*1.7]).intersection(p0).difference(hs)
                for s in shapely.get_parts(r):
                    if s.geom_type!='Polygon' or s.area<25: continue
                    c=s.centroid
                    if not(bx[0]<=c.x<bx[2] and bx[1]<=c.y<bx[3]): continue
                    z=float(zat(c.x,c.y)); yield orient(s),z,abs((np.array([c.x-cm.x,c.y-cm.y])@e1))<26 and abs((np.array([c.x-cm.x,c.y-cm.y])@e2))<22

OLD=np.array([[206,186,152],[196,170,138],[212,200,176],[186,150,120],[200,186,160]],'f4'); MALLC=np.array([[226,224,218],[196,190,180],[170,176,182],[214,202,184],[232,232,232]],'f4')
NOB={'Dolmabahçe Sarayı Muayede Salonu','Dolmabahçe Sarayı Selamlık Bölümü','Dolmabahçe Sarayı Harem Bölümü','Çırağan Sarayı','Beylerbeyi Sarayı','Küçüksu Kasrı','Hidiv Kasrı','Kuleli Askerî Lisesi','Adile Sultan Sarayı'}
def cornice(m,p,z,w):
    """Stone balustrade and a shallow gable over the middle of every long front of a palace."""
    c=np.asarray(orient(p.simplify(.5)).exterior.coords)[:,:2]; col=np.clip(np.array(w,'f4')*1.05,0,255); n=0
    for a,b in zip(c,c[1:]):
        L=np.hypot(*(b-a))
        if L<2: continue
        u=(b-a)/L; o=np.array([u[1],-u[0]]); A,B=a+o*.45,b+o*.45; P=lambda q,h:[q[0],q[1],z+h]
        m.face([P(A,-.9),P(B,-.9),P(B,.75),P(A,.75)],col,2); m.face([P(a-o*.1,.75),P(A,.75),P(B,.75),P(b-o*.1,.75)],col,2); m.face([P(a,-.9),P(b,-.9),P(B,-.9),P(A,-.9)],col*.7,2); m.face([P(b-o*.1,-.1),P(a-o*.1,-.1),P(a-o*.1,.75),P(b-o*.1,.75)],col*.8,2)
        if L>34 and n<4:
            n+=1; g=(a+b)/2; w_=min(9,L*.16); q0,q1=g-u*w_+o*.62,g+u*w_+o*.62; t=[z+.75,z+.75+w_*.36]; m.face([[*q0,t[0]],[*q1,t[0]],[*(g+o*.62),t[1]]],col,2); m.face([[*q0,t[0]],[*(g+o*.62),t[1]],[*(g-o*4),t[1]],[*(q0-o*4.6),t[0]]],LEAD,4); m.face([[*(g+o*.62),t[1]],[*q1,t[0]],[*(q1-o*4.6),t[0]],[*(g-o*4),t[1]]],LEAD,4)
            for s in np.linspace(-.86,.86,6):        # columns below the gable
                q=g+u*w_*s+o*.75; r=.42
                for i in range(6):
                    t0,t1=np.pi/3*i,np.pi/3*(i+1); m.face([[q[0]+r*np.cos(t0),q[1]+r*np.sin(t0),z-10.5],[q[0]+r*np.cos(t1),q[1]+r*np.sin(t1),z-10.5],[q[0]+r*np.cos(t1),q[1]+r*np.sin(t1),z-.9],[q[0]+r*np.cos(t0),q[1]+r*np.sin(t0),z-.9]],col,2)
def town_mosque(m,lathe,cap,p,zb,zt,me,rnd):
    o=np.asarray(orient(p.minimum_rotated_rectangle).exterior.coords)[:4,:2]; a,b=np.hypot(*(o[1]-o[0])),np.hypot(*(o[2]-o[1])); S=min(a,b)*.97; A=p.area; D=S*rnd.uniform(.42,.52); H=float(np.clip(S*.82+5,13,36)); n=2 if A>900 or rnd.random()<.25 else 1; Hm=float(np.clip(H*1.45+6,26,62))
    yd=max(0,max(a,b)-S-2) if max(a,b)>S*1.35 else 0
    great_mosque(m,lathe,cap,p,me,dict(D=D,H=H,half=int(rnd.choice([0,2,4],p=[.4,.25,.35])) if A>800 else 0,hall=(S,S),yard=yd,mins=[(0,-1.04,Hm),(0,1.04,Hm)][:n],slim=1,col=STONE*rnd.uniform(.94,1.08)))
def mall(m,cap,p,z,zb,me,nm,w,seed,zat):
    """What sits on and in front of a shopping centre: glass atrium roof, plant, entrance portal, name sign."""
    o=np.asarray(orient(p.minimum_rotated_rectangle).exterior.coords)[:4,:2]; e1,e2=o[1]-o[0],o[2]-o[1]
    if np.hypot(*e1)<np.hypot(*e2): o=np.roll(o,-1,0); e1,e2=o[1]-o[0],o[2]-o[1]
    L,W=np.hypot(*e1),np.hypot(*e2); u,v=e1/L,e2/W; c=np.asarray(p.representative_point().coords)[0] if not p.contains(p.centroid) else np.asarray(p.centroid.coords)[0]; s=p.buffer(-3); hl=L*.27; hw=min(8.,W*.12); g=np.array([96,124,140],'f4')
    while hl>8 and not s.contains(shapely.Polygon([c-u*hl-v*hw,c+u*hl-v*hw,c+u*hl+v*hw,c-u*hl+v*hw])): hl*=.8
    k=7; an=np.linspace(0,np.pi,k+1)
    for i in range(k):
        y0,h0,y1,h1=-hw*np.cos(an[i]),hw*.62*np.sin(an[i]),-hw*np.cos(an[i+1]),hw*.62*np.sin(an[i+1]); m.face([[*(c-u*hl+v*y0),z+.4+h0],[*(c+u*hl+v*y0),z+.4+h0],[*(c+u*hl+v*y1),z+.4+h1],[*(c-u*hl+v*y1),z+.4+h1]],g,4)
    for t in(-1,1): m.face([[*(c+u*hl*t+v*(-hw*np.cos(x))),z+.4+hw*.62*np.sin(x)] for x in an],g*.9,4)
    r=np.random.default_rng(seed)
    for _ in range(int(min(26,p.area/420))):         # roof plant
        q=o[0]+u*L*r.random()+v*W*r.random(); a,b,h=r.uniform(1.5,4),r.uniform(1.2,2.4),r.uniform(1.4,2.8); R=[q-u*a-v*b,q+u*a-v*b,q+u*a+v*b,q-u*a+v*b]
        if not s.contains(shapely.Polygon(R)) or abs((q-c)@v)<hw+b+1 and abs((q-c)@u)<hl+a: continue
        for j in range(4): m.face([[*R[j],z],[*R[(j+1)%4],z],[*R[(j+1)%4],z+h],[*R[j],z+h]],(178,180,182),4)
        m.face([[*t,z+h] for t in R],(164,166,168),4)
    cc=np.asarray(orient(p.simplify(.8)).exterior.coords)[:,:2]; l=np.hypot(*np.diff(cc,axis=0).T)
    for j in np.argsort(-l)[:2]:
        if l[j]<16: continue
        a,b=cc[j],cc[j+1]; d=(b-a)/l[j]; n=np.array([d[1],-d[0]]); q=(a+b)/2; gz=float(zat(*(q+n*3))); h=min(z-gz-.5,10.5); w_=min(7.5,l[j]*.25)
        if h<4: continue
        R=[q-d*w_-n*.3,q+d*w_-n*.3,q+d*w_+n*4.2,q-d*w_+n*4.2]; fr=np.array([58,62,66],'f4')
        for x0,x1 in((3,2),): pass
        m.face([[*R[3],gz+h],[*R[2],gz+h],[*R[1],gz+h],[*R[0],gz+h]],fr,4); m.face([[*R[3],gz+h-1.1],[*R[2],gz+h-1.1],[*R[2],gz+h],[*R[3],gz+h]],fr,4); m.face([[*(q-d*w_+n*.12),gz-1],[*(q+d*w_+n*.12),gz-1],[*(q+d*w_+n*.12),gz+h-1.1],[*(q-d*w_+n*.12),gz+h-1.1]],g*1.15,4)
        for t in(-1,1): f=q+d*w_*t*.95+n*3.8; rr=[f-d*.3-n*.3,f+d*.3-n*.3,f+d*.3+n*.3,f-d*.3+n*.3]; [m.face([[*rr[i],gz-1],[*rr[(i+1)%4],gz-1],[*rr[(i+1)%4],gz+h-1],[*rr[i],gz+h-1]],fr,4) for i in range(4)]
        sw=min(l[j]*.45,26.); m.sign.append((nm.replace(' Alışveriş Merkezi','').replace(' Shopping Center',''),int(seed)%5,*(q-d*sw/2+n*.25),*(q+d*sw/2+n*.25),min(z-.5-sw/8,gz+h+1.2)))
