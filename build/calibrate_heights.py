"""Correct satellite heights with ~28k locally tagged buildings. Tested with whole 1.5 km blocks held out."""
import pickle,time,numpy as np,shapely
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingRegressor as H
from common import *
VOFF=0.
t0=time.time(); f=os.path.join(WORK,'buildings.pkl'); b=pickle.load(open(f,'rb')); z=np.load(os.path.join(WORK,'hcal.npz'))
g=b['g']; xy=shapely.get_coordinates(shapely.centroid(g)); s=z['h'].astype(float); ar=z['area']; per=shapely.length(g); n=len(g)
true=np.where(np.isfinite(z['oh'])&(z['oh']<400),z['oh'],np.where(z['nf']<80,z['nf']*3.05+1,np.nan)); tag=np.isfinite(true)
T_=cKDTree(xy); d,i=T_.query(xy,k=41,workers=6); nb=s[i[:,1:]]
apt=np.isin(b['cls'],['apartments']).astype(float); hou=np.isin(b['cls'],['house','detached','shed','garage','greenhouse','roof','hut','villa']).astype(float); ind=np.isin(b['cls'],['industrial','warehouse','commercial','retail','mosque','school']).astype(float)
base=np.column_stack([s,ar,per**2/ar/12.57,nb[:,:8].mean(1),np.median(nb,1),nb.max(1),d[:,8],d[:,40],np.median(ar[i[:,1:]],1),apt,hou,ind,apt[i[:,1:]].mean(1),z['how']==3,xy[:,0],xy[:,1]])
def tagfeat(train,q):          # nearby tagged heights, never the building itself
    t=cKDTree(xy[train]); dd,ii=t.query(xy[q],k=9,workers=6); v=true[train][ii]; self=dd<1e-6; w=np.exp(-dd/150)+1e-9; w[self]=0
    v=np.log(np.clip(v,3,45))                       # a lone tower must not lift the houses around it
    return np.column_stack([np.exp((v*w).sum(1)/w.sum(1)),np.where(self,1e9,dd).min(1)])
P=dict(max_iter=350,learning_rate=.06,max_leaf_nodes=40,min_samples_leaf=25,loss='squared_error',l2_regularization=1.)
idx=np.where(tag)[0]; blk=(np.floor(xy/1500)@[1,10007]).astype(int); u=np.unique(blk[idx]); r=np.random.default_rng(0).permutation(len(u)); fold=np.zeros(n,int); 
fold[idx]=(r%4)[np.searchsorted(u,blk[idx])]
pred=np.zeros(n)
for k in range(4):
    tr_=idx[fold[idx]!=k]; te=idx[fold[idx]==k]
    m=H(**P).fit(np.hstack([base[tr_],tagfeat(tr_,tr_)]),np.log(true[tr_])); pred[te]=np.exp(m.predict(np.hstack([base[te],tagfeat(tr_,te)])))
E=lambda p,m:(np.abs(p[m]-true[m]).mean(),(p[m]-true[m]).mean())
print('held-out blocks, mean abs error / bias (m)')
for a,c in [(0,1e9),(0,11),(11,20),(20,32),(32,50),(50,400)]:
    m=tag&(true>=a)&(true<c); print(f'  true {a:>3}-{c:<5.0f} n={m.sum():6d}  raw satellite %5.1f /%6.1f    calibrated %5.1f /%6.1f'%(*E(s,m),*E(pred,m)))
m=H(**P).fit(np.hstack([base[idx],tagfeat(idx,idx)]),np.log(true[idx])); q=np.where(~tag)[0]
h=np.where(tag,true,0.); h[q]=np.exp(m.predict(np.hstack([base[q],tagfeat(idx,q)])))
small=(ar<30)&~tag; h[small]=np.minimum(h[small],np.maximum(3,s[small])); lite=np.isin(b['cls'],['shed','garage','garages','greenhouse','roof','hut','carport'])&~tag; h[lite]=np.clip(s[lite],2.6,5)
# villas: detached, small, low on the satellite, in loosely built or green surroundings
from rasterio.transform import rowcol
t2=shapely.STRtree(g); gap=np.full(n,20.); a_,b_=t2.query(g,predicate='dwithin',distance=2.); tch=np.zeros(n,bool); tch[a_[a_!=b_]]=True
cov=np.zeros(n); near=i[:,1:]; dn=d[:,1:]; cov=(ar[near]*(dn<70)).sum(1)+ar; cov/=np.pi*70**2
R4,R8=[np.load(os.path.join(WORK,q+'.npy'),mmap_mode='r') for q in('B04','B08')]; r_=np.clip(((Y1-xy[:,1])/10).astype(int),2,R4.shape[0]-3); c_=np.clip(((xy[:,0]-X0)/10).astype(int),2,R4.shape[1]-3); nd=np.zeros(n)
for a in range(-2,3):
    for e in range(-2,3): x4=R4[r_+a,c_+e].astype(float); x8=R8[r_+a,c_+e].astype(float); nd+=(x8-x4)/(x8+x4+1)/25
base_v=~tch&(ar>45)&(ar<420)&(ind==0)&(cov<.34)
fl_=np.round((true-1)/3.05)
pv=np.where(tag,pred,h); best=base_v&(apt==0)&(s<9.5)&(nd>.2)&(pv<11.9); k=best&tag; kk=k&(true<400)
for off in(0,1,2,3): print(f'villa rule: {best.sum()} buildings, tagged {k.sum()}, 1-3 floors {100*(fl_[k]<=3).mean():.0f}%, height error with {off} m taken off: {np.abs(np.maximum(pred[kk]-off,4)-true[kk]).mean():.2f} bias {(np.maximum(pred[kk]-off,4)-true[kk]).mean():.2f}')
b['villa']=best&(~tag|(fl_<=3)); q_=b['villa']&~tag; h[q_]=np.maximum(h[q_]-VOFF,4.05); print('villas',b['villa'].sum(),'within 800 m of Camlica Tower',(b['villa']&(np.hypot(*(xy-[-28133,1872]).T)<800)).sum())
# Camlica: the slopes round the television tower are villas (told by someone who knows the place); the satellite grid of 10 m cannot tell a tall villa from a small block there
cam=(np.hypot(*(xy-[-28133,1872]).T)<1300)&(ar<330)&(ar>45)&~b['villa']&(~tag|(fl_<=3))&(ind==0)&(apt==0); b['villa']|=cam; h[cam&~tag]=np.minimum(h[cam&~tag],9.4); print('villas added round Camlica Tower',cam.sum())
# snap untagged apartment-type blocks to whole storeys
sn=~tag&~lite&~small&(ar<1500); h[sn]=np.maximum(1,np.round((h[sn]-1)/3.05))*3.05+1
b['h']=np.clip(h,2.6,400).astype('f4'); b['tag']=tag; pickle.dump(b,open(f,'wb'),4)
print('raw pct',np.percentile(s,[10,50,90,99]).round(1),'final pct',np.percentile(h,[10,50,90,99]).round(1),round(time.time()-t0),'s')
top=np.argsort(-h)[:14]; print([(round(float(h[k])),b['name'][k],bool(tag[k])) for k in top])
