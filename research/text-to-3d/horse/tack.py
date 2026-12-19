# Hand-built tack and rockers fitted round a generated horse body. Everything is in metres, x = forward, y = left, z = up.
import numpy as np
from scipy.spatial import ConvexHull
TAU=2*np.pi
def unit(v): v=np.asarray(v,float); return v/(np.linalg.norm(v,axis=-1,keepdims=True)+1e-12)
def ss(x,a,b): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def catmull(P,n=12,closed=False):
    P=np.asarray(P,float); N=len(P); Q=np.vstack([P[-1],P,P[:2]]) if closed else np.vstack([2*P[0]-P[1],P,2*P[-1]-P[-2]]); out=[]
    for i in range(1,N+1 if closed else N):
        a,b,c,d=Q[i-1:i+3]; t=np.arange(n)[:,None]/n; out.append(.5*(2*b+(c-a)*t+(2*a-5*b+4*c-d)*t*t+(3*b-a-3*c+d)*t**3))
    return np.vstack(out+([] if closed else [P[-1:]]))
def resample(P,n,closed=False):
    P=np.asarray(P,float); Q=np.vstack([P,P[:1]]) if closed else P; L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(Q,axis=0),axis=1))]; e=np.linspace(0,L[-1],n+1)[:-1] if closed else np.linspace(0,L[-1],n)
    return np.stack([np.interp(e,L,Q[:,k]) for k in range(Q.shape[1])],1)
class Out:
    def __init__(z): z.M=[]
    def add(z,name,mat,v,f,uv=None): v=np.asarray(v,np.float32); f=np.asarray(f,np.int32); z.M.append((name+'_%d'%len(z.M),mat,v,f,uv))
O=Out()
def grid(A,cu=False,cv=False):   # quads of a grid of points A[i,j]
    n,m=A.shape[:2]; i,j=np.meshgrid(np.arange(n if cu else n-1),np.arange(m if cv else m-1),indexing='ij'); I,J=(i+1)%n,(j+1)%m
    return A.reshape(-1,3),np.stack([i*m+j,I*m+j,I*m+J,i*m+J],-1).reshape(-1,4)
def frames(C,closed=False,up=None):
    C=np.asarray(C,float); T=unit(np.roll(C,-1,0)-np.roll(C,1,0)) if closed else unit(np.gradient(C,axis=0)); N=np.zeros_like(C); u=np.array(up if up is not None else ([0,0,1] if abs(T[0][2])<.9 else [1,0,0]),float)
    for i in range(len(C)): u=u-T[i]*(u@T[i]); u/=np.linalg.norm(u)+1e-12; N[i]=u; u=np.array(up,float) if up is not None else u
    if closed and up is None:   # spread the leftover twist
        a=N[-1]-T[0]*(N[-1]@T[0]); w=np.arctan2(np.cross(a,N[0])@T[0],a@N[0]); g=w*np.arange(len(C))/len(C); B=np.cross(T,N); N=N*np.cos(g)[:,None]+B*np.sin(g)[:,None]
    return T,N,np.cross(T,N)
def sweep(name,mat,C,S,closed=False,up=None,scale=None,cap=True):   # S = section points (a along N, b along B)
    C=np.asarray(C,float); T,N,B=frames(C,closed,up); s=np.ones(len(C)) if scale is None else np.asarray(scale); S=np.asarray(S,float)
    A=C[:,None]+N[:,None]*(S[None,:,:1]*s[:,None,None])+B[:,None]*(S[None,:,1:]*s[:,None,None])
    if not closed and cap:   # domed ends
        r=np.abs(S).max(); E=lambda c,d,sc,N_,B_:[c+d*r*.55*sc*np.sin(q)+(N_*S[:,:1]+B_*S[:,1:])*sc*np.cos(q) for q in np.linspace(.35,np.pi/2-1e-3,5)]
        A=np.concatenate([np.array(E(C[0],-T[0],s[0],N[0],B[0]))[::-1],A,np.array(E(C[-1],T[-1],s[-1],N[-1],B[-1]))])
    v,f=grid(A,closed,True); O.add(name,mat,v,f)
circ=lambda r,n=14:np.stack([r*np.cos(np.arange(n)*TAU/n),r*np.sin(np.arange(n)*TAU/n)],1)
def rrect(a,b,r,n=6): return np.array([(sx*(a-r)+r*np.cos(q),sy*(b-r)+r*np.sin(q)) for sx,sy,q0 in((1,1,0),(-1,1,1),(-1,-1,2),(1,-1,3)) for q in np.linspace(q0*np.pi/2,(q0+1)*np.pi/2,n)])
def tube(name,mat,C,r,closed=False,n=14,taper=None): sweep(name,mat,C,circ(r,n),closed,scale=None if taper is None else taper(np.linspace(0,1,len(C))))
def lathe(name,mat,c,ax,prof,n=48):
    ax=unit(ax); u=unit(np.cross(ax,[0,0,1] if abs(ax[2])<.9 else [1,0,0])); w=np.cross(ax,u); a=np.arange(n)*TAU/n
    v,f=grid(np.array([np.asarray(c)+ax*h+(u*np.cos(a)[:,None]+w*np.sin(a)[:,None])*r for r,h in prof]),False,True); O.add(name,mat,v,f)
def rosette(c,ax,r): lathe('rosette','Gold',c,ax,[(1e-5,.30*r),(.22*r,.29*r),(.36*r,.20*r),(.48*r,.17*r),(.60*r,.26*r),(.78*r,.30*r),(.94*r,.22*r),(r,.05*r),(r,-.4*r)]); lathe('rosdot','SleighRed',np.asarray(c)+unit(ax)*.17*r,ax,[(1e-5,.30*r),(.14*r,.26*r),(.24*r,.14*r),(.30*r,-.05*r)])
class Body:
    def __init__(z,V,F,light): z.V,z.F,z.light=V,F[light],light
    def section(z,o,n,keep=None):
        n=unit(n); d=(z.V-o)@n; D=d[z.F]; P=[]
        for a,b in((0,1),(1,2),(2,0)):
            k=(D[:,a]>0)!=(D[:,b]>0); i,j=z.F[k,a],z.F[k,b]; t=(d[i]/(d[i]-d[j]))[:,None]; P.append(z.V[i]*(1-t)+z.V[j]*t)
        P=np.vstack(P); return P if keep is None else P[keep(P)]
    def ring(z,o,n,up,th,keep=None,c=None):   # distance from the centre to a tight band round the section, at angles th (0 = up, grows to +side)
        n=unit(n); up=unit(np.asarray(up,float)-n*(np.asarray(up,float)@n)); sd=np.cross(up,n); P=z.section(o,n,keep); c=o if c is None else c-n*((c-o)@n); q=np.stack([(P-c)@up,(P-c)@sd],1); H=ConvexHull(q); E=H.equations; dr=np.stack([np.cos(th),np.sin(th)],1); g=dr@E[:,:2].T
        r=np.where(g>1e-9,-E[:,2][None]/np.maximum(g,1e-9),np.inf).min(1); return c,r,up,sd
def smooth(a,k,closed):
    for _ in range(k): a=.5*a+.25*(np.roll(a,1,0)+np.roll(a,-1,0)) if closed else np.r_[a[:1],.5*a[1:-1]+.25*(a[:-2]+a[2:]),a[-1:]]
    return a
def band(B,name,o,n,up,w,th,a0=None,a1=None,mat='SleighRed',edge=.0016,keep=None,c=None,N=360,k=6):   # a strap pulled tight round the body in the plane (o,n)
    cl=a0 is None; t=np.arange(N)*TAU/N if cl else np.linspace(a0,a1,N); U=np.linspace(-1,1,13); R=[]; n=unit(n); C0=None
    for u_ in(-1,-.5,0,.5,1):
        c_,r,up_,sd=B.ring(np.asarray(o)+n*u_*w/2,n,up,t,keep,o if c is None else c); R.append(smooth(r,k,cl))
    R=np.array(R); R=np.array([[0]]) if False else R; Ri=np.array([np.interp(U,[-1,-.5,0,.5,1],R[:,i]) for i in range(N)]); Ri=.5*Ri+.5*Ri.max(1,keepdims=True)   # lie flat across
    d=np.cos(t)[:,None]*up_+np.sin(t)[:,None]*sd; c0=np.asarray(o if c is None else c,float); c0=c0-n*((c0-o)@n)
    top=th*(1-.35*np.abs(U)**5); A=c0+n*(U*w/2)[None,:,None]+d[:,None]*(Ri+top)[...,None]; lo=c0+n*(U[::-1]*w/2)[None,:,None]+d[:,None]*(Ri[:,::-1]-.003)[...,None]
    v,f=grid(np.concatenate([A,lo],1),cl,True); O.add(name,mat,v,f[:,::-1])
    if edge:
        for j in(0,-1): tube(name+'_edge','Gold',A[:,j]-d*edge*.2,edge,cl,12)
    return A,d
class Barrel:   # the trunk as radius(x, angle), for things that drape over it
    def __init__(z,B,x0,x1,zc,n=40,keep=None,m=241,tmax=2.2):
        z.x=np.linspace(x0,x1,n); z.t=np.linspace(-tmax,tmax,m); z.zc=zc; z.R=np.array([B.ring(np.array([x,0,zc]),[1,0,0],[0,0,1],z.t,keep)[1] for x in z.x]); z.R=(z.R+z.R[:,::-1])/2
        for _ in range(10): z.R=smooth(z.R,1,False); z.R=smooth(z.R.T,1,False).T
        from scipy.interpolate import RectBivariateSpline as S; z.f=S(z.x,z.t,z.R,kx=3,ky=3)
    def at(z,x,t,h=0): r=z.f.ev(x,t)+h; return np.stack([x,-r*np.sin(t)*-1,z.zc+r*np.cos(t)],-1)
def drape(Z,name,mat,xc,tc,rx,rt,e,h,th,s1=1.,edge=None,emat='Gold',n=180,m=40):   # rounded-rectangle panel over the barrel; h(x,t) = height above it
    a=np.arange(n)*TAU/n; c_,s_=np.cos(a),np.sin(a); sx,st=np.sign(c_)*np.abs(c_)**e,np.sign(s_)*np.abs(s_)**e; s=np.linspace(0,1,m)**.8*s1; X=xc+rx*sx[:,None]*s; T=tc+rt*st[:,None]*s
    lip=th*np.sqrt(np.clip(1-ss(s/s1,.90,1.)**2*.75,0,1)); A=Z.at(X,T,h(X,T,s/s1)+lip); L=Z.at(X[:,-1:],T[:,-1:],h(X[:,-1:],T[:,-1:],1.)-.002)
    v,f=grid(np.concatenate([A,L],1),True,False); O.add(name,mat,v,f[:,::-1])
    if edge: tube(name+'_edge',emat,A[:,-1],edge,True,12)
    return A
def spiral(cx,cz,r,turns,dirn,ph,n=90): t=np.linspace(0,1,n); q=ph+dirn*turns*TAU*t; R=r*(1-.86*t); return np.stack([cx+R*np.cos(q),cz+R*np.sin(q)],1)
