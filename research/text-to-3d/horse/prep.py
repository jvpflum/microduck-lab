# Straighten the generated body (nose to +x, feet on z=0) and sort it into body / mane+tail / hooves. usage: prep.py in.usd tex_prefix out.npz
import sys,numpy as np
from PIL import Image
from pxr import Usd,UsdGeom
from scipy.spatial import cKDTree
from scipy.optimize import minimize
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components as CC
S=Usd.Stage.Open(sys.argv[1]); G=UsdGeom.Mesh([p for p in S.Traverse() if p.IsA(UsdGeom.Mesh)][0]); P=np.array(G.GetPointsAttr().Get(),float); F=np.array(G.GetFaceVertexIndicesAttr().Get()).reshape(-1,3); uv=np.array(UsdGeom.PrimvarsAPI(G).GetPrimvar('st').Get(),np.float32); Nn=np.array(G.GetNormalsAttr().Get(),float)
C=np.asarray(Image.open(sys.argv[2]+'color.png').convert('RGB')).astype(np.float32)/255; A=C.shape[0]; px=np.clip((uv[:,0]*A).astype(int),0,A-1); py=np.clip(((1-uv[:,1])*A).astype(int),0,A-1); col=C[py,px]
_,ix,w=np.unique(np.round(P,6),axis=0,return_index=True,return_inverse=True); w=w.ravel(); V=P[ix]; W=w[F]; good=(W[:,0]!=W[:,1])&(W[:,1]!=W[:,2])&(W[:,0]!=W[:,2]); n=len(V)
q=V[np.random.default_rng(0).choice(n,9000,False)]; q0=q.mean(0)
def err(p,full=False):
    c,s=np.cos(p[0]),np.sin(p[0]); x=(q-q0); a=np.stack([c*x[:,0]+s*x[:,1],-s*x[:,0]+c*x[:,1]-p[1],x[:,2]],1); d=cKDTree(a).query(a*[1,-1,1])[0]; return np.minimum(d,.03).mean()
g=min((err((t,0.)),t) for t in np.linspace(-np.pi/2,np.pi/2,37)[:-1]); r=min((minimize(err,(g[1]+k,o),method='Nelder-Mead',options=dict(xatol=1e-4,fatol=1e-6)) for k in(0,.04) for o in(-.01,.01)),key=lambda z:z.fun); c,s=np.cos(r.x[0]),np.sin(r.x[0])
rot=lambda X,o=0:np.stack([c*X[:,0]+s*X[:,1],-s*X[:,0]+c*X[:,1]-o,X[:,2]],1)
V=rot(V-[*q0[:2],0],r.x[1]); P2=rot(P-[*q0[:2],0],r.x[1]); N2=rot(Nn); hi=V[:,2]>V[:,2].max()*.85
if V[hi,0].mean()<np.median(V[:,0]):
    for a in(V,P2,N2): a[:,:2]*=-1
V[:,2]-=P2[:,2].min(); P2[:,2]-=P2[:,2].min(); print('symmetry error mm %.2f yaw %.1f'%(r.fun*1000,np.degrees(r.x[0])),'size',np.ptp(V,0).round(3),'x',V[:,0].min().round(3),V[:,0].max().round(3))
lum=np.zeros(n); cn=np.zeros(n); np.add.at(lum,w,col.mean(1)); np.add.at(cn,w,1); lum/=cn
e=np.r_[W[good][:,[0,1]],W[good][:,[1,2]],W[good][:,[2,0]]]; J=coo_matrix((np.ones(len(e)*2,np.float32),(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])),shape=(n,n)).tocsr(); J.data[:]=1; D=np.asarray(J.sum(1)).ravel()+1e-9
l=lum.copy()
for _ in range(12): l=.4*l+.6*(J@l)/D
h=np.histogram(l,64); thr=min((l[l<t].var()*(l<t).sum()+l[l>=t].var()*(l>=t).sum(),t) for t in np.linspace(*np.percentile(l,(3,97)),60)[1:-1])[1]; dark=l<thr; part=np.zeros(n,int); k=CC(J[dark][:,dark],directed=False)[1]; ids=np.where(dark)[0]; cnt=np.bincount(k); print('threshold %.3f'%thr)
for j in np.argsort(-cnt)[:24]:
    v=ids[k==j]; c_=V[v].mean(0); z=V[v,2]; kind=0
    H=V[:,2].max()
    if cnt[j]>n*.02 and z.max()>.6*H: kind=1
    part[v]=kind
    if z.min()<.03*H and cnt[j]>n*.002: kind=2; part[v[z<.068*H]]=2
    print(cnt[j],c_.round(3),'z',z.min().round(3),z.max().round(3),{0:'ignored',1:'hair',2:'hoof'}[kind])
gk=CC(J,directed=False)[1]; gc=np.bincount(gk); keepv=gc[gk]>n*.002; kf=keepv[w][F].all(1); print('pieces',len(gc),'crumb triangles dropped',(~kf).sum()); F=F[kf]; W=W[kf]; good=good[kf]

part[(V[:,2]>.562)&(np.abs(V[:,1])>.027)&(V[:,0]>.20)]=0; part[(part==1)&(V[:,2]<.385)&(V[:,2]>.14)&((V[:,0]>-.207)|((V[:,0]>-.225)&(V[:,2]>.31)))&(V[:,0]<0)]=0
for x,y,z in((.2525,-.042,.4955),(.2535,.037,.4985)): part[(np.hypot(V[:,0]-x,V[:,2]-z)<.0125)&(V[:,1]*y>0)&(np.abs(V[:,1])>.028)&(l<thr)]=2   # the inside of the ears is not mane
ss=lambda x,a,b:np.clip((x-a)/(b-a),0,1)**2*(3-2*np.clip((x-a)/(b-a),0,1))
def soft(a,k):
    for _ in range(k): a=.4*a+.6*(J@a)/(D[:,None] if a.ndim>1 else D)
    return a
def normals(V,F):
    a=np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]); n=np.zeros_like(V); [np.add.at(n,F[:,k],a) for k in range(3)]; return n/(np.linalg.norm(n,axis=1)[:,None]+1e-20)
# the ragged edge inside the good hind leg: pull spikes back to the smooth surface
reg=ss(V[:,2],.040,.052)*(1-ss(V[:,2],.150,.172))*ss(V[:,0],-.192,-.183)*(V[:,0]<-.10)*(V[:,1]<-.01); Vs=soft(V,40); dv=np.linalg.norm(V-Vs,axis=1)*(reg>0); wt=np.clip(soft(ss(dv,.0006,.0014),12)*4,0,1)*reg; V=V*(1-wt[:,None])+soft(Vs,60)*wt[:,None]; print('leg vertices smoothed',int((wt>.5).sum()))
# the far hind leg is unfinished: replace its lower part with a mirror of the good one, shaped to meet the stump
z0=.147; sec=lambda s,z,h=.0012:V[(np.abs(V[:,2]-z)<h)&(V[:,0]<-.10)&(V[:,0]>-.232)&(V[:,1]*s>.004)]*[1,s,1]
for z in(.12,.135,.147,.16): [print('z',z,'side',s,'n',len(q),'x',q[:,0].min().round(4),q[:,0].max().round(4),'|y|',q[:,1].min().round(4),q[:,1].max().round(4)) for s in(-1,1) for q in[sec(s,z)]]
qa,qb=sec(-1,z0)[:,:2],sec(1,z0)[:,:2]; ca,cb=[(q.max(0)+q.min(0))/2 for q in(qa,qb)]; th=np.linspace(-np.pi,np.pi,73)[:-1]
def rad(q,c): a=np.arctan2(*(q-c).T[::-1]); r=np.hypot(*(q-c).T); k=((a+np.pi)/(2*np.pi)*72).round().astype(int)%72; o=np.array([r[k==i].max() if (k==i).any() else np.nan for i in range(72)]); b=np.isnan(o); o[b]=np.interp(np.where(b)[0],np.where(~b)[0],o[~b],period=72); return np.convolve(np.r_[o[-3:],o,o[:3]],np.ones(5)/5,'same')[3:-3]
ra,rb=rad(qa,ca),rad(qb,cb); inb=lambda X:(X[:,0]<-.10)&(X[:,0]>-.232); P2=V[w].copy(); nv=normals(V,W[good]); ch=(wt>.01)[w]; N2[ch]=nv[w][ch]; leg=(inb(P2)&(P2[:,1]<-.004)&(P2[:,2]<z0+.003))&(part[w]!=1); stump=(inb(P2)&(P2[:,1]>.004)&(P2[:,2]<z0)); fl_=leg[F].all(1); drop=stump[F].all(1); u,iv=np.unique(F[fl_],return_inverse=True); iv=iv.reshape(-1,3)[:,::-1]
M=P2[u]*[1,-1,1]; a=np.arctan2(M[:,1]-ca[1],M[:,0]-ca[0]); k=(a+np.pi)/(2*np.pi)*72; rho=np.interp(k%72,np.arange(73),np.r_[rb,rb[0]]/np.r_[ra,ra[0]]); f=ss(M[:,2],.065,z0); M[:,:2]=(ca+(cb-ca)*f[:,None])+(M[:,:2]-ca)*(1+(rho-1)*f)[:,None]; n0=len(P2); print('mirrored',len(iv),'dropped',int(drop.sum()),'shift mm',((cb-ca)*1000).round(2),'fit',rho.min().round(2),rho.max().round(2))
Xs=np.stack([soft((part==k).astype(float),7) for k in(1,2)],1)
# one mesh again: the copy shares the good leg's texture space, so only the original triangles get painted
F=np.vstack([F[~drop],iv+n0]); npaint=int((~drop).sum()); P2=np.vstack([P2,M]); uv=np.vstack([uv,uv[u]]); mn=N2[u]*[1,-1,1]; N2=np.vstack([N2,mn]); w=np.r_[w,len(V)+np.arange(len(u))]; V=np.vstack([V,M]); part=np.r_[part,part[w[u]]]; Xs=np.vstack([Xs,Xs[w[u]]]); lum=np.r_[lum,lum[w[u]]]; W=w[F]; good=(W[:,0]!=W[:,1])&(W[:,1]!=W[:,2])&(W[:,0]!=W[:,2])
for x,y,z in((.2525,-.042,.4955),(.2535,.037,.4985)): q=V[(np.abs(V[:,0]-x)<.004)&(np.abs(V[:,2]-z)<.004)&(V[:,1]*y>0)]; print('eye surface',y,np.abs(q[:,1]).max().round(4))
np.savez(sys.argv[3],V=V,W=W,good=good,w=w,P=P2,N=N2,F=F,uv=uv,part=part,lum=lum,yaw=r.x[0],npaint=npaint,X=Xs)
