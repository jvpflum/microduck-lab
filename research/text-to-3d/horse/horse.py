# Fits the hand-built parts to the body. usage: horse.py body.npz out.npz
import sys,json,numpy as np
from tack import *
d=np.load(sys.argv[1]); V,W,good,part=d['V'],d['W'][d['good']],None,d['part']; H=V[:,2].max()
bodyf=(part[W]!=1).all(1); B=Body(V,W,bodyf); L=json.load(open(sys.argv[3])) if len(sys.argv)>3 else {}
g=lambda k,v:L.get(k,v)
# --- landmarks from the body itself
legz=.5*H; zc=g('zc',.60*H)
xs=np.linspace(*np.percentile(V[part!=1][:,0],(1,99)),60)
xa,xb=g('x_rear',-.20*H),g('x_front',.16*H); xm=g('x_saddle',-.02*H)
trunk=lambda P:P[:,2]>g('belly',.40*H)
Z=Barrel(B,xa,xb,zc,keep=trunk)
# --- saddle cloth, saddle, girth
rx=g('cloth_rx',.135*H); Zc=lambda x,t,s:np.full(np.broadcast(x,t).shape,.0015)
cl=drape(Z,'cloth','SleighRed',xm,0,rx,g('cloth_rt',1.75),.42,Zc,.0045,edge=.0030)
c_,s_=[np.sign(f(np.arange(180)*TAU/180))*np.abs(f(np.arange(180)*TAU/180))**.42 for f in(np.cos,np.sin)]
tube('cloth_line','Gold',Z.at(xm+rx*.86*c_,g('cloth_rt',1.75)*.93*s_,.0062),.0011,True,10)
for sd in(-1,1):
    for x0,t0,r,tr,di,ph in((-.060,1.30,.020,1.5,1,-1.2),(.060,1.30,.020,1.5,-1,np.pi+1.2)):
        q=spiral(0,0,r,tr,di,ph); rr=Z.f.ev(xm+x0*H/.6,sd*t0); tube('scroll','Gold',Z.at(xm+x0*H/.6+q[:,0],sd*(t0-q[:,1]/rr),.0066),.0012,taper=lambda t:1-.45*t)
srx=.098*H
def sh(x,t,s): u=(x-xm)/srx; b=np.exp(-(t/.62)**4); return .0055+b*(.004+.034*H/.6*ss(u,.38,.98)*np.exp(-(t/.40)**2)+.026*H/.6*ss(-u,.30,.95)*np.exp(-(t/.62)**2))
seat=drape(Z,'seat','SaddleRed',xm,0,srx,.98,.55,sh,.0075,edge=.0026)
pad=drape(Z,'cushion','VelvetGreen',xm-.004,0,srx*.66,.52,.8,lambda x,t,s:sh(x,t,s)+.0068,.0055,edge=.0014)
tube('horn','Gold',[Z.at(xm+srx*.80,0.,.030*H/.6)+[0,0,h] for h in(0,.006,.012)],.0048); rosette(Z.at(xm+srx*.80,0.,.045*H/.6),[.35,0,1],.0095)
band(B,'girth',[xm+.01,0,zc],[1,0,0],[0,0,1],.026*H/.6,.0035,keep=trunk)
for sd in(-1,1):   # stirrups
    x0=xm+.012; t=np.linspace(.78,1.95,40); C=Z.at(np.full(40,x0),sd*t,.0105+.002*np.sin(np.linspace(0,np.pi,40))); sweep('stirrup_leather','Leather',C,rrect(.0012,.0062,.0011),up=[0,sd,.3]); e=C[-1]; R=.017*H/.6
    a=np.linspace(0,TAU,61)[:-1]; y=e[1]+sd*.003; q=np.stack([x0+R*np.sin(a)*(1-.25*np.cos(a)),np.full(60,y),e[2]-R*.95+R*np.maximum(np.cos(a),-.72)],1); tube('stirrup','Gold',q,.0022,True); rosette(Z.at(x0,sd*.80,.0125),Z.at(x0,sd*.80,.02)-Z.at(x0,sd*.80,0),.0085)
# --- breast strap and rear strap: from under the cloth, tight round the chest / rump
def slanted(nm,xf_,zf,xs_,zs,sgn,w,trim=None):
    o=np.array([(xf_+xs_)/2,0,(zf+zs)/2]); n=np.cross(unit([xf_-xs_,0,zf-zs]),[0,1,0])*sgn; up=[sgn,0,0]; k=lambda P:(P[:,2]>g('belly',.40*H))&(P[:,0]*sgn>min(xs_*sgn,xf_*sgn)-.06)
    c=np.array([xs_,0,zs]); A,dd=band(B,nm,o,n,up,w,.0036,-1.62,1.62,keep=k,c=c); return A,dd
A,dd=slanted('breast',g('chest_x',.30*H),g('chest_z',.56*H),xm+rx*.7,g('strap_z',.66*H),1,.024*H/.6); m=len(A)//2
rosette(A[m,6],dd[m],.0155*H/.6)
for q in(.30,.70): i=int(len(A)*q); rosette(A[i,6],dd[i],.0075*H/.6)
A2,d2=slanted('breech',g('rump_x',-.36*H),g('rump_z',.58*H),xm-rx*.7,g('strap_z',.66*H),-1,.020*H/.6)
for q in(.22,.78): i=int(len(A2)*q); rosette(A2[i,6],d2[i],.0095*H/.6)
# --- bridle
ax=unit(g('muzzle_ax',[.80,0,-.60])); poll=np.array(g('poll',[.30*H,0,.90*H])); nose=np.array(g('nose',[.42*H,0,.78*H])); upn=np.cross(ax,[0,-1,0])
hd=lambda P:(P[:,2]>g('head_z',.70*H))&(P[:,0]>g('head_x',.20*H))
NB,nd_=band(B,'noseband',nose,ax,upn,.0125*H/.6,.0026,keep=hd,edge=.0011); ck=unit(g('crown_ax',[.45,0,-.90])); ck=unit(np.cross(g('crown_dir',[.25,0,1.]),[0,1,0]));
CB,cd=band(B,'crown',poll,ck,g('crown_dir',[.25,0,1.]),.0115*H/.6,.0026,keep=hd,edge=.0011)
def pick(A,D,sd,zt): i=min((i for i in range(len(A)) if A[i,6,1]*sd>0 and abs(D[i,1])>.6),key=lambda i:abs(A[i,6,2]-zt)); return A[i,6],D[i]
VL=B.V[np.unique(B.F)]; from scipy.spatial import cKDTree; T=cKDTree(VL)
for sd in(-1,1):
    p,pn=pick(NB,nd_,sd,g('ring_z',nose[2]-.01)); q,qn=pick(CB,cd,sd,g('cheek_z',poll[2]-.055*H/.6)); u=np.linspace(0,1,40)[:,None]; C=p*(1-u)+q*u
    y=np.array([np.abs(VL[T.query_ball_point(c*[1,0,1]+[0,sd*.03,0],.034)]*[0,1,0]).max(initial=0) if 0 else max([abs(v[1]) for v in VL[T.query_ball_point(c,.012)] if v[1]*sd>0] or [abs(c[1])]) for c in C]); y=np.maximum(smooth(np.maximum(y,np.abs(C[:,1])-.004),8,False),0); C[:,1]=sd*(y+.0012); sweep('cheek','SleighRed',C,rrect(.0014,.0056,.0013),up=[0,sd,0])
    for e in(-1,1): tube('cheek_edge','Gold',C+np.cross(unit(np.gradient(C,axis=0)),[0,sd,0])*e*.0056+[0,sd*.0008,0],.0010,n=10)
    rosette(C[0]+[0,sd*.001,0],[pn[0]*.3,sd,0],.0095*H/.6); rosette(C[-1]+[0,sd*.001,0],[0,sd,.1],.0085*H/.6)
    a=np.arange(40)*TAU/40; rg=C[0]+[.002,sd*.0035,-.0125*H/.6]; tube('ring','Gold',rg+np.stack([np.cos(a),0*a,np.sin(a)],1)*.0078*H/.6,.0013,True,10)
    s0=rg+[0,0,-.0078*H/.6]; e=Z.at(xm+srx*.80,sd*.16,.036*H/.6); w=np.linspace(0,1,60)[:,None]; mid=(s0+e)/2; wy=g('rein_y',.075*H/.6)
    R=catmull([s0,s0*.72+e*.28+[0,sd*(wy-abs(s0[1]*.72+e[1]*.28)),-.030*H/.6],s0*.38+e*.62+[0,sd*(wy*.95-abs(s0[1]*.38+e[1]*.62)),-.030*H/.6],e],20);
    for _ in range(6):   # keep the rein outside the neck
        dd_,ii=T.query(R); v=VL[ii]; bad=(np.abs(R[:,1])<np.abs(v[:,1])+.004)&(dd_<.03); R[bad,1]=sd*(np.abs(v[bad,1])+.0045); R[1:-1]=.5*R[1:-1]+.25*(R[:-2]+R[2:])
    sweep('rein','Leather',R,rrect(.0010,.0038,.0009),up=[0,sd,.2])
for c_e in g('eyes',[]): sd=np.sign(c_e[1]); lathe('eye','Eye',np.array(c_e)-np.array([.25,sd*.95,.05])*g('eye_in',.0055),[.25,sd,.05],[(1e-5 if k==0 else g('eye_r',.0105)*np.sin(q),g('eye_r',.0105)*np.cos(q)) for k,q in enumerate(np.linspace(0,np.pi*.8,24))])
# --- rockers
hf=V[part==2] if (part==2).sum()>100 else V[V[:,2]<.06*H]; lo=V[V[:,2]<.035*H]; fx,bx=[np.median(lo[(lo[:,0]>0)==q][:,0]) for q in(True,False)]; hy=np.abs(lo[:,1]).max(); mid=(fx+bx)/2; half=(fx-bx)/2; yr=g('rocker_y',hy+.006*H/.6); HL=half+.17*H; RR=g('rocker_r',1.05*H); bz=-.0085*H/.6
curve=lambda x:RR-np.sqrt(RR**2-np.minimum(np.abs(x),HL)**2)
t=np.linspace(-HL,HL,160); base=bz-curve(half)-.014*H/.6; C=np.stack([mid+t,0*t,base+curve(t)],1); tip=[]
for e in(1,-1):   # curled ends
    p=C[-1] if e>0 else C[0]; sl=np.arctan2(curve(HL)-curve(HL-.002),.002); a=np.linspace(0,1.15*np.pi,44)[1:]; r=.030*H/.6*(1-.45*np.linspace(0,1,43)); an=np.cumsum(np.r_[0,np.diff(a)]); q=[p]; h=sl
    for k in range(43): h=sl+a[k]; st=r[k]*(a[1]-a[0]); q.append(q[-1]+np.array([e*np.cos(h)*st,0,np.sin(h)*st]))
    tip.append(np.array(q[1:]))
C=np.vstack([tip[1][::-1],C,tip[0]]); C=resample(C,320); C[:,2]=smooth(C[:,2],2,False); s=np.linspace(-1,1,320); tp=1-.42*ss(np.abs(s),.72,1.)
for sd in(-1,1):
    K=C+[0,sd*yr,0]; hh,ww=.0135*H/.6,.0078*H/.6; Tn,N,_=frames(K,False,None);
    nrm=np.stack([-np.gradient(K[:,2]),0*s,np.gradient(K[:,0])],1); nrm=unit(nrm); bt=np.array([0,1.,0]); S=rrect(hh,ww,.0032*H/.6,8)
    A=K[:,None]+nrm[:,None]*(S[None,:,:1]*tp[:,None,None])+bt*(S[None,:,1:]*tp[:,None,None]); cap=lambda i:np.stack([K[i]+(A[i]-K[i])*f for f in(0.02,.6,.9)]); A=np.concatenate([cap(0),A,cap(-1)[::-1]]); v,f=grid(A,False,True); O.add('rocker','SleighRed',v,f)
    for q in(.62,-.62): tube('rocker_line','Gold',K+nrm*(hh*q*tp)[:,None]+[0,sd*ww,0]*tp[:,None]+[0,sd*.0001,0],.0011,n=10)
    for i in(0,-1): lathe('tipcap','Gold',K[i]+[0,0,0],[0,sd,0],[(1e-5,ww*.95),(.004,ww*.93),(.0075,ww*.72),(.0085,ww*.3),(.0085,-ww*.7),(1e-5,-ww*.8)])
    snow=(np.abs(s)<.93)&(nrm[:,2]>.55); Ks=K[snow]+nrm[snow]*(hh*tp[snow])[:,None]; u=np.linspace(0,1,len(Ks)); rng=np.random.default_rng(3+sd); wob=sum(np.interp(u,np.linspace(0,1,m_),rng.uniform(-1,1,m_))*a_ for m_,a_ in((9,.45),(27,.25),(80,.10))); sc=np.clip(1+wob,.35,1.8)*np.sqrt(np.clip(np.minimum(u,1-u)/.05,0,1)); a=np.linspace(0,np.pi,15); Sn=np.stack([np.sin(a)**.8,np.cos(a)],1)
    A=Ks[:,None]+nrm[snow][:,None]*(Sn[None,:,:1]*.0062*H/.6*sc[:,None,None]-.0008)+bt*(Sn[None,:,1:]*ww*.93*np.minimum(sc,1.06)[:,None,None]); v,f=grid(A); O.add('rocker_snow','SnowCap',v,f)
sl=lambda a,b,r:rrect(a,b,r,8)
for x_,dz in((fx,V[(V[:,0]>0)][:,2].min()),(bx,0)): sweep('foot_board','SleighRed',[[x_,y,bz+dz-.0005] for y in np.linspace(-yr,yr,24)],sl(.0075*H/.6,.034*H/.6,.0030),up=[0,0,1]); [tube('board_line','Gold',[[x_+e*.026*H/.6,y,bz+dz+.0070*H/.6] for y in np.linspace(-yr*.80,yr*.80,16)],.0011,n=10) for e in(-1,1)]
for x_ in(mid+half*1.0+.085*H,mid-half-.085*H,mid): sweep('cross_bar','Gold' if abs(x_-mid)<1e-6 else 'SleighRed',[[x_,y,base+curve(x_-mid)] for y in np.linspace(-yr,yr,16)],circ(.0062*H/.6,18))
for sd in(-1,1):
    for x_ in(fx,bx): rosette([x_,sd*(yr+.0078*H/.6),base+curve(x_-mid)+.002],[0,sd,0],.0090*H/.6)
# --- a little snow on the seat and rump, following the shapes
rg=np.random.default_rng(5); ph=rg.uniform(0,TAU,(6,2));
def soft_snow(nm,xc,rx_,rt,h0,amt):
    a=np.arange(180)*TAU/180; wob=1+.10*np.sin(3*a+ph[0,0])+.07*np.sin(5*a+ph[1,0])+.04*np.sin(11*a+ph[2,0]); s=np.linspace(0,1,36); X=xc+rx_*np.cos(a)[:,None]*wob[:,None]*s; Tt=rt*np.sin(a)[:,None]*wob[:,None]*s; X=np.clip(X,Z.x[0],Z.x[-1]); lump=1+.16*np.sin(X*95+ph[3,0])*np.cos(Tt*6+ph[3,1]); A=Z.at(X,Tt,h0(X,Tt)+amt*lump*np.sqrt(np.clip(1-s**2.6,0,1))-.0010); v,f=grid(A,True); O.add(nm,'SnowCap',v,f[:,::-1])
soft_snow('seat_snow',xm-.010,srx*.62,.46,lambda x,t:sh(x,t,0)+.0125,.0075*H/.6)
zmin=min(v[:,2].min() for n,m,v,f,u in O.M); print('parts',len(O.M),'quads',sum(len(f) for *_,f,u in O.M),'floor',round(zmin,4),'H',round(H,3),'feet x',round(fx,3),round(bx,3),'rocker y',round(yr,3))
np.savez(sys.argv[2],names=np.array([n for n,*_ in O.M]),mats=np.array([m for _,m,*_ in O.M]),floor=zmin,**{'v%d'%i:m[2] for i,m in enumerate(O.M)},**{'f%d'%i:m[3] for i,m in enumerate(O.M)})
