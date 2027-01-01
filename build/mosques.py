"""The great mosques, modelled with the kit in arch.py. Positions and outlines are real, main sizes are the published ones (historic.GREAT);
window rows, galleries, courtyards and minarets follow the usual layout of each type, not a survey."""
import numpy as np,shapely
from shapely.geometry.polygon import orient
import arch as A
from arch import F,STONE,RUST,LEAF,LATT,LEAD,GOLD,WIN,DOOR,SCROLL,EGG
SC=np.array([203,197,184.]); LC=np.array([150,156,160.]); GC=(212,172,70)
def mosque(m,p,g,s):
    o=np.asarray(orient(p.minimum_rotated_rectangle).exterior.coords)[:4,:2]; cen=np.asarray(p.centroid.coords)[0]; az=np.radians(s.get('turn',151)); q=np.array([np.sin(az),np.cos(az)])
    e=[(o[(i+1)%4]-o[i])/np.hypot(*(o[(i+1)%4]-o[i])) for i in range(4)]; a=max(e,key=lambda v:v@q); b=np.array([-a[1],a[0]]); pr=shapely.get_coordinates(p); u,v=(pr-cen)@a,(pr-cen)@b; u0,u1=u.min(),u.max(); cv=(v.min()+v.max())/2
    hl,hw=s['hall']; yd=min(s['yard'],max(0,u1-u0-hl)) if s['yard'] and (u1-u0)>hl*1.25 else s['yard']; tot=hl+yd; k=(u1-u0)/tot if s['yard'] else 1.; k=float(np.clip(k,.86,1.14)); hl*=k; yd*=k
    w0=min(hw*k,(v.max()-v.min())*1.02) if (v.max()-v.min())>hw*.7 else hw; uc=u1-hl/2; R=s['D']/2; H=s['H']; lod=m.lod
    col=np.array(s['col'],float)*.97 if 'col' in s else SC; dk=col*.9
    P=lambda x,y:cen+a*x+b*(cv+y); f_=lambda x0,y0,x1,y1:F(m,P(x0,y0),P(x1,y1),g)
    top=H-R*.84; hx,hy=hl/2,w0/2; h1=top*.50; h2=top*.78; sq=R*1.12
    def ring(x0,x1,y0,y1): return [f_(x0,y0,x1,y0),f_(x1,y0,x1,y1),f_(x1,y1,x0,y1),f_(x0,y1,x0,y0)]
    def flat(x0,x1,y0,y1,z,c=LC,mat=LEAD): m.quad([*P(x0,y0),g+z],[*P(x1,y0),g+z],[*P(x1,y1),g+z],[*P(x0,y1),g+z],c,mat,[(0,0),(x1-x0,0),(x1-x0,y1-y0),(0,y1-y0)],A.V(0,0,1))
    def finial(c,z,h): A.lathe(m,c,z,[(h*.03,0),(h*.03,h*.15),(h*.13,h*.24),(h*.03,h*.36),(h*.09,h*.44),(h*.025,h*.54),(h*.06,h*.60),(h*.02,h*.68),(.01,h)],GC,GOLD,6)
    def shell(r,z,rise,n): return [(r*1.045,z-.02),(r*1.05,z+r*.03),(r*1.0,z+r*.045)]+[(r*np.cos(h),z+r*.045+r*rise*np.sin(h)) for h in np.linspace(.03,np.pi/2-.02,n)]
    def dome(x,y,r,z,k_=18,rise=.84,drum=.3,win=0,oct_=False):
        t=P(x,y); hd=r*drum
        if win and lod<2: rim(x,y,r*1.0,z-hd,z,win,0,2*np.pi)
        else: A.lathe(m,t,g,[(r*1.03,z-hd),(r*1.03,z)],col,STONE,8 if oct_ else k_,nu=max(1,round(r*1.5)))
        if lod<2: A.lathe(m,t,g,[(r*1.03,z-r*.06),(r*1.10,z-r*.02),(r*1.10,z+r*.02),(r*1.0,z+r*.04)],col,STONE,k_)
        A.lathe(m,t,g,shell(r,z,rise,10 if r>6 else 6),LC,LEAD,k_,nu=max(1,round(2*np.pi*r/4)))
        if r>1.5 and lod<2: finial(t,g+z+r*(rise+.03),max(1.2,r*.24))
    def rim(x,y,r,z0,z1,n,t0,t1,shift=0.):                  # cylinder of stone with a window in every facet and a small buttress between
        t=np.linspace(t0,t1,n+1); h=z1-z0
        for i in range(n):
            A0=(x+r*np.cos(t[i]),y+r*np.sin(t[i])); B0=(x+r*np.cos(t[i+1]),y+r*np.sin(t[i+1])); f=f_(*A0,*B0); w=min(f.L*.52,h*.46); f.wall(0,f.L,z0,z1,[(f.L/2,w,z0+h*.16,z0+h*.86,'a')],col,depth=.35)
            if lod==0: f.around(f.L/2,w,z0+h*.16,z0+h*.86,'a',w*.14,.07,col)
            b_=f.L*.10; f.box(-b_,b_,z0-.2,z1-h*.08,0,f.L*.16,col,bot=False)
    def halfd(x,y,r,z,an,win=7,rise=.86):
        z0=z-r*.42; t0,t1=an-np.pi/2,an+np.pi/2
        if lod<2: rim(x,y,r,z0,z,win,t0,t1)
        else: arcl(x,y,[(r,z0),(r,z)],col,STONE,t0,t1,win)
        arcl(x,y,shell(r,z,rise,8 if lod==0 else 5),LC,LEAD,t0,t1,18 if r>5 else 12)
    def arcl(x,y,prof,c,mat,t0,t1,n):
        th=np.arctan2(a[1],a[0]); A.lathe(m,P(x,y),g,prof,c,mat,n,nu=max(1,round(np.pi*prof[0][0]/4)),arc=(t0+th,t1+th))
    # ---- hall walls
    zs=[0,h1*.40,h1*.74,h1]
    def hall(f,porch=False):
        n=max(4,int(round(f.L/4.7))); pw=f.L/n
        f.rect(0,f.L,-4,0,.0,dk,RUST)
        for r,(z0,z1) in enumerate(zip(zs,zs[1:])):
            h=z1-z0; w=min(1.7,pw*.36)*(1. if r<2 else .85); ops=[((i+.5)*pw,w,z0+h*(.16 if r<2 else .14),z0+h*(.70 if r==0 else .80),'r' if r==0 else 'a') for i in range(n)]
            if r==0 and porch: ops=[q for q in ops if abs(q[0]-f.L/2)>pw*.8]+[(f.L/2,2.6,.1,min(4.6,z1-.6),'a')]
            f.wall(0,f.L,z0,z1,ops,col,depth=.5)
            if lod==0:
                for c,w_,a_,b_,kk in ops: f.around(c,w_,a_,b_,kk,.24,.10,col*1.03); (f.around(c,w_+.5,b_+.10,b_+.1+(w_+.5)*.62,'a',.16,.07,col) if r==0 and kk=='r' else None)
            f.run(0,f.L,[(0,z1-.45),(.12,z1-.38),(.30,z1-.12),(.30,z1),(0,z1+.04)],col)
        for i in range(0,n+1,2 if n>6 else 1):                  # flat buttresses
            x=min(max(i*pw,.55),f.L-.55); f.box(x-.55,x+.55,-4,zs[2]+h1*.10,0,.9,col,bot=False); f.m.quad(f.P(x-.55,zs[2]+h1*.10,.9),f.P(x+.55,zs[2]+h1*.10,.9),f.P(x+.55,zs[2]+h1*.20,0),f.P(x-.55,zs[2]+h1*.20,0),LC,LEAD) if lod<2 else None
        # roof edge
        f.run(0,f.L,[(0,h1),(.34,h1+.10),(.46,h1+.40),(.46,h1+.62),(-.35,h1+.70)],col)
    S=ring(uc-hx,uc+hx,-hy,hy); [hall(f,porch=i==3) for i,f in enumerate(S)]; flat(uc-hx,uc+hx,-hy,hy,h1+.3)
    if s.get('butt'):                                           # Hagia Sophia: heavy tower buttresses and tall tympanum
        for sx in(-1,1):
            for sy in(-1,1):
                x0,x1=uc+sx*R*.92-3.8,uc+sx*R*.92+3.8; y0,y1=sorted((sy*sq*.7,sy*hy*1.0)); zt=top-R*.30
                for f in ring(x0,x1,y0,y1): f.wall(0,f.L,h1,zt,[(f.L/2,1.2,h1+3,h1+5.4,'a'),] if f.L>5 else [],col); f.run(0,f.L,[(0,zt-.5),(.35,zt-.1),(.35,zt),(-.2,zt+.1)],col)
                flat(x0,x1,y0,y1,zt+.05)
    elif lod<2 and hl>40:                                       # two-storey side galleries between the buttresses
        for f in (S[0],S[2]):
            n=max(7,int(f.L/3.6)); w=f.L*.72; x0=f.L*.14; d=3.0; zz=zs[1]*.92; pw=w/n
            ft=F(m,f.P(x0,0,d)[:2],f.P(x0+w,0,d)[:2],g); ops=[((i+.5)*pw,pw*.74,.0,zz*.84,'a') for i in range(n)]; ft.wall(0,w,0,zz,ops,col,win=None,depth=.55)
            ft.run(0,w,[(0,zz-.3),(.25,zz),(.25,zz+.18),(0,zz+.2)],col); m.quad(ft.P(0,zz+.2,.3),ft.P(w,zz+.2,.3),f.P(x0+w,zz+1.3,0),f.P(x0,zz+1.3,0),LC,LEAD)
            for i in range(n+1): A.column(ft,min(max(i*pw,.3),w-.3),.12,0,zz*.84-pw*.37+.1,.20,col*1.04,flute=False) if lod==0 else None
            for e_ in(0,w): c0=f.P(x0+e_,0,0)[:2]; c1=f.P(x0+e_,0,d)[:2]; g_=F(m,*((c0,c1) if e_ else (c1,c0)),g); g_.rect(0,d,0,zz,0,col,STONE)
    # ---- the square below the main dome, with the great arches
    zb=top-R*.22; dirs=[(1,0),(-1,0)]+([(0,1),(0,-1)] if s['half']==4 else []) if s['half'] else []
    for i,f in enumerate(ring(uc-sq,uc+sq,-sq,sq)):
        d_=[(0,-1),(1,0),(0,1),(-1,0)][i]; L=f.L
        if d_ in dirs: f.rect(0,L,h1,zb,0,col,STONE)
        else:
            ops=[]; H_=zb-h1; rr=L*.42; rows=((.10,.27,7),(.36,.52,5),(.60,.74,3)) if H_>9 else ((.2,.45,5),(.55,.75,3))
            f.rect(0,L,h1,h1+H_*rows[0][0]*.6,0,col,STONE); z=h1+H_*rows[0][0]*.6
            for j,(a0,a1,n) in enumerate(rows):
                z2=h1+H_*((a1+rows[j+1][0])/2 if j+1<len(rows) else 1.); pw=L*.80/7; f.wall(0,L,z,z2,[(L/2+(t-(n-1)/2)*pw,pw*.46,h1+H_*a0,h1+H_*a1,'a') for t in range(n)],col,depth=.45)
                if lod==0: [f.around(L/2+(t-(n-1)/2)*pw,pw*.46,h1+H_*a0,h1+H_*a1,'a',.2,.09,col) for t in range(n)]
                z=z2
            if lod<2: t=np.linspace(0,np.pi,25 if lod==0 else 11); f.sweep([(L/2-rr*np.cos(x),h1+.2+max(0,(H_*.93-.8))*np.sin(x)**.9) for x in t],1.0,.7,col*1.02)
        f.run(0,L,[(0,zb-.5),(.2,zb-.3),(.5,zb),(.5,zb+.3),(-.3,zb+.4)],col)
    flat(uc-sq,uc+sq,-sq,sq,zb+.2)
    for sx in(-1,1):                                            # weight towers
        for sy in(-1,1):
            r=R*.17; t=P(uc+sx*sq*.99,sy*sq*.99); A.lathe(m,t,g,[(r*1.05,h1),(r*1.05,top-r*1.9),(r*1.3,top-r*1.6),(r*1.3,top-r*1.4),(r*.98,top-r*1.3),(r*.98,top-r*.35),(r*1.2,top-r*.1),(r*1.2,top+.1)],col,STONE,8,nu=2); dome(uc+sx*sq*.99,sy*sq*.99,r,top+r*.1,14,1.0,.1)
    dome(uc,0,R,top,48,.84,.24,win=32 if R>9 else 20)
    for dx,dy in dirs:
        r=min(R*.92,(hx if dx else hy)-sq*.35); an=np.arctan2(dy,dx); halfd(uc+dx*sq*.99,dy*sq*.99,r,top-R*.30,an,13)
        for t in(-1,1): x,y=(dx*sq+dx*r*.62)+dy*t*r*.72,(dy*sq+dy*r*.62)+dx*t*r*.72; halfd(uc+x,y,r*.42,h2-R*.10,np.arctan2(dy+dx*t*.8,dx+dy*t*.8),7)
    for sx in(-1,1):
        for sy in(-1,1):
            rr=max(1.6,min(hx,hy)*.17)
            if hx-sq>rr*1.3 and hy-sq>rr*1.3: dome(uc+sx*(hx-rr*1.35),sy*(hy-rr*1.35),rr,h1+rr*.75,20,drum=.55,win=8 if rr>3 else 0)
    if not dirs or s['half']==2:
        n_=5; rr=min(3.4,hl/n_*.42)
        if hy-sq>rr*1.6:
            for sy in(-1,1): [dome(uc-hx+hl*(i+.5)/n_,sy*(hy-rr*1.25),rr,h1+rr*.55,16,drum=.4) for i in range(n_)]
    # ---- courtyard
    xe=uc-hx
    if yd>10:
        x0=xe-yd; t=min(6.4,yd*.17); za=min(9.5,h1*.62); hc=hy*.98; zi=za*.62
        for i,f in enumerate((f_(x0,-hc,xe,-hc),f_(xe,hc,x0,hc),f_(x0,hc,x0,-hc))):
            n=max(4,int(round(f.L/4.6))); pw=f.L/n; f.rect(0,f.L,-4,0,0,dk,RUST); mid=f.L/2
            ops=[((j+.5)*pw,1.3,za*.13,za*.42,'r') for j in range(n) if i<2 or abs((j+.5)*pw-mid)>4]; f.wall(0,f.L,0,za*.55,ops+([(mid,2.6,.05,za*.5,'a')] if i==2 else []),col); f.wall(0,f.L,za*.55,za,[((j+.5)*pw,1.1,za*.62,za*.86,'a') for j in range(n) if i<2 or abs((j+.5)*pw-mid)>4],col)
            if lod==0: [f.around(c,w_,a_,b_,kk,.2,.08,col) for c,w_,a_,b_,kk in ops]
            f.run(0,f.L,[(0,za-.5),(.3,za-.1),(.3,za+.1),(-.2,za+.2)],col)
            if i==2: f.box(mid-3.6,mid+3.6,-3,za*1.38,0,1.3,col); f.run(mid-3.6,mid+3.6,[(1.3,za*1.38-.5),(1.7,za*1.38-.1),(1.7,za*1.38+.2),(1.2,za*1.38+.3)],col); f.fit(mid-1.7,mid+1.7,.05,za*.85,1.33,(70,64,58),DOOR); f.around(mid,3.4,.05,za*.95,'a',.5,.16,col,1.3); f.fit(mid-2.8,mid+2.8,za*1.02,za*1.25,1.33,col,SCROLL,3)
        for f in (f_(xe-t,-hc+t,x0+t,-hc+t),f_(x0+t,hc-t,xe-t,hc-t),f_(x0+t,-hc+t,x0+t,hc-t),f_(xe-t,hc-t,xe-t,-hc+t)):
            n=max(3,int(round(f.L/4.6))); pw=f.L/n
            if lod<2:
                f.wall(0,f.L,0,za,[((j+.5)*pw,pw*.80,.0,zi+pw*.18,'a') for j in range(n)],col,win=None,depth=.7)
                for j in range(n+1): A.column(f,min(max(j*pw,.4),f.L-.4),-.1,0,max(2.2,zi+pw*.18-pw*.40),.30,col*1.05,flute=False) if lod==0 else None
            else: f.rect(0,f.L,0,za,0,col*.7,STONE)
            f.run(0,f.L,[(0,za-.35),(.25,za-.05),(.25,za+.1),(-.2,za+.15)],col)
        for q in ((x0,xe,-hc,-hc+t),(x0,xe,hc-t,hc),(x0,x0+t,-hc+t,hc-t),(xe-t,xe,-hc+t,hc-t)): flat(*q,za+.08)
        nx=max(3,round((yd-t)/t)); ny=max(3,round((2*hc-t)/t)); r=t*.40
        for i in range(nx+1):
            for sy in(-1,1): dome(x0+t/2+(yd-t)*i/nx,sy*(hc-t/2),r,za+r*.45,16)
        for j in range(1,ny): y=-hc+t/2+(2*hc-t)*j/ny; dome(x0+t/2,y,r,za+r*.45,16); dome(xe-t/2,y,r*1.05,za+r*.5,16)
        f=P((x0+xe)/2,0); flat(x0+t,xe-t,-hc+t,hc-t,.12,(196,190,178),A.PAVE); A.lathe(m,f,g,[(3,-1),(3,1.1),(2.8,1.15),(2.8,3.4),(3.4,3.5),(3.5,3.8)],col,STONE,8); A.lathe(m,f,g,shell(3.2,3.8,.6,6),LC,LEAD,16,nu=5)
    # ---- minarets
    for al,ac,Hm in s['mins']:
        x=xe+al*hl if al>=0 else xe+al*yd*.97+1.5; y=ac*hy; t=P(x,y); w=1.15 if s.get('slim') else 1.25+Hm*.011; c=np.array((172,128,108.)) if s.get('butt') and al==1 and ac>0 else col*1.02; bal=(.50,.66) if Hm<60 else (.44,.57,.70)
        A.lathe(m,t,g,[(w*1.62,-4),(w*1.62,Hm*.17),(w*1.72,Hm*.172),(w*1.72,Hm*.18),(w*1.5,Hm*.185)],c,STONE,8,nu=2); A.lathe(m,t,g,[(w*1.5,Hm*.185),(w*1.04,Hm*.245),(w*1.10,Hm*.248),(w*1.10,Hm*.256),(w*1.0,Hm*.26)],c,STONE,16,nu=2)
        z=Hm*.26
        for i,f in enumerate(bal):
            r=w*(1-.05*i); zc=Hm*f; A.lathe(m,t,g,[(r,z),(r*.985,zc-1.7)],c,STONE,16,nu=2); A.lathe(m,t,g,[(r*.985,zc-1.7),(r*1.12,zc-1.5),(r*1.10,zc-1.1),(r*1.38,zc-.8),(r*1.36,zc-.5),(r*1.68,zc-.12),(r*1.74,zc)],c,LEAF,16,nu=4)
            A.lathe(m,t,g,[(r*1.74,zc),(r*1.74,zc+.12),(r*.9,zc+.13)],c,STONE,16); A.lathe(m,t,g,[(r*1.70,zc+.12),(r*1.70,zc+1.12)],c,LATT if lod==0 else STONE,16,nu=3); A.lathe(m,t,g,[(r*1.64,zc+1.1),(r*1.76,zc+1.12),(r*1.76,zc+1.24),(r*1.6,zc+1.25)],c,STONE,16); z=zc+.1
        r=w*.86; A.lathe(m,t,g,[(r,z),(r*.97,Hm*.815),(r*1.12,Hm*.818),(r*1.12,Hm*.83)],c,STONE,16,nu=2); A.lathe(m,t,g,[(r*1.18,Hm*.83),(r*1.08,Hm*.84),(r*.62,Hm*.905),(r*.10,Hm*.965)],LC*.88,LEAD,16,nu=2); finial(t,g+Hm*.96,Hm*.045)
