# Sculpts two pit bulls, one black and one red, from signed distance shapes -> marching cubes, then grows a short coat on them.
# Per vertex coat = (u: coat..white..pink skin, v: dark skin..deep coat..light coat), looked up in a small ramp texture per dog.
import numpy as np
from skimage.measure import marching_cubes
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from PIL import Image
A=lambda q:np.array(q,np.float32)
def ell(P,c,r,rot=None):
    q=P-A(c); q=q@A(rot) if rot is not None else q; r=A(r); k0=np.linalg.norm(q/r,axis=-1); k1=np.linalg.norm(q/(r*r),axis=-1)+1e-9; return k0*(k0-1)/k1
def cap(P,a,b,ra,rb):
    a,b=A(a),A(b); d=b-a; t=np.clip(((P-a)@d)/(d@d),0,1); return np.linalg.norm(P-a-t[...,None]*d,axis=-1)-(ra+(rb-ra)*t)
def rbox(P,c,h,r): q=np.abs(P-A(c))-(A(h)-r); return np.linalg.norm(np.maximum(q,0),axis=-1)+np.minimum(q.max(-1),0)-r
def su(a,b,k): h=np.clip(.5+.5*(b-a)/k,0,1); return b*(1-h)+a*h-k*h*(1-h)
def join(L,k):
    d=L[0]
    for x in L[1:]: d=su(d,x[0],x[1]) if isinstance(x,tuple) else su(d,x,k)
    return d
def ry(a): c,s=np.cos(a),np.sin(a); return [[c,0,s],[0,1,0],[-s,0,c]]
EYE=A((.0630,.0285,.2500)); EF=A((.88,.46,.06)); EF/=np.linalg.norm(EF); ES=np.cross(A((0,0,1)),EF); ES/=np.linalg.norm(ES); EU=np.cross(EF,ES)
def body(P,w):
    P=np.concatenate([P[...,:1],np.abs(P[...,1:2]),P[...,2:]],-1)
    d=join([ell(P,(-.070,0,.058),(.066,.060*w,.056)),cap(P,(-.062,0,.080),(.005,0,.150),.052*w,.050*w),(ell(P,(.020,0,.134),(.047,.058*w,.056)),.03),(cap(P,(.004,0,.165),(.026,0,.212),.046,.042),.03)],.03)
    d=su(d,ell(P,(.004,.043*w,.132),(.034,.024,.040)),.016); d=su(d,ell(P,(.048,.018,.122),(.022,.020,.030)),.012)           # shoulders, split chest
    d=su(d,cap(P,(.018,.043*w,.122),(.034,.043*w,.066),.0250,.0180),.016); d=su(d,cap(P,(.034,.043*w,.066),(.040,.043*w,.022),.0175,.0150),.012)
    toes=lambda c,k,r:[(ell(P,(c[0],c[1]+q*k,c[2]),r),.003) for q in(-1.5,-.5,.5,1.5)]
    d=su(d,join([ell(P,(.048,.043*w,.013),(.022,.0185,.0135))]+toes((.0645,.043*w,.0088),.0084,(.0105,.0049,.0086)),.004),.010)
    d=su(d,ell(P,(-.038,.056*w,.052),(.050,.0245,.046),ry(.35)),.014); d=su(d,join([ell(P,(.000,.068*w,.012),(.032,.0165,.012))]+toes((.026,.068*w,.0082),.0076,(.0095,.0044,.0080)),.004),.010)
    return np.maximum(d,-P[...,2])
def bez(t,*p): t=t[:,None]; a,b,c,d=map(A,p); return a*(1-t)**3+3*b*t*(1-t)**2+3*c*t*t*(1-t)+d*t**3
def earpts(dog):   # a thin folded leather-like flap: up and out, then over and forward
    E=((.006,.032,.262),(-.004,.050,.302),(.012,.074,.304),(.030,.078,.268)) if dog=='black' else ((.006,.032,.262),(-.006,.054,.300),(.008,.080,.300),(.026,.082,.264))
    t=np.linspace(0,1,170); C=bez(t,*E); T=np.gradient(C,axis=0); T/=np.linalg.norm(T,axis=1)[:,None]; W0=A((.50,-.62,.60)); W=W0-T*(T@W0)[:,None]; W/=np.linalg.norm(W,axis=1)[:,None]; N=np.cross(T,W); w=.0215*(1-t**2.0)**.8+.0016; s=np.linspace(-1,1,60)
    return (C[:,None]+W[:,None]*(s[None,:]*w[:,None])[...,None]+N[:,None]*(.0055*(s**2)[None,:]*np.sin(np.pi*np.minimum(1,t*1.15+.1))[:,None])[...,None]).reshape(-1,3)
def head(P,jaw,dog):
    P=np.concatenate([P[...,:1],np.abs(P[...,1:2]),P[...,2:]],-1); x,y,z=P[...,0],P[...,1],P[...,2]
    d=su(rbox(P,(.028,0,.2455),(.0415,.0465,.0315),.024),cap(P,(.008,0,.188),(.022,0,.226),.0435,.044),.026)                # broad flat skull, thick neck
    d=su(d,ell(P,(.036,.0375,.2255),(.031,.0180,.0270)),.013)                                                             # cheek muscle
    d=su(d,ell(P,(.0570,.0230,.2655),(.0130,.0150,.0070)),.009)                                                           # brow
    d=d+.0024*np.exp(-(y/.0042)**2)*np.clip((z-.249)/.012,0,1)*np.clip((x-.030)/.02,0,1)                                  # furrow down the forehead
    up=su(rbox(P,(.0880,0,.2290),(.0335,.0235,.0160),.0125),ell(P,(.0930,.0135,.2180),(.0285,.0135,.0150)),.006); up=su(up,ell(P,(.1110,.0068,.2195),(.0115,.0115,.0125)),.005)   # blocky muzzle, hanging lips
    d=su(d,up,.010)
    d=np.maximum(d,-np.maximum(np.maximum(y-.0008,np.maximum(.104-x,z-.2330)),-(d+.0022)))                                # split under the nose
    q=P-EYE; a_,t_,u_=q@EF,q@ES,q@EU; r=np.linalg.norm(q,axis=-1); d=np.maximum(d,-su(r-.0090,cap(P,EYE,EYE+EF*.022,.0078,.0120),.002))
    ap=(np.sqrt((t_/.0086)**2+((u_+.0004-.10*t_)/.0052)**2)-1)*.0045; lid=np.maximum(np.maximum(np.abs(r-.0098)-.0011,-ap),-a_-.003); d=su(d,lid,.0030)        # almond eyelids
    g=np.full(P.shape[:-1],1.,np.float32); m=(y>.026)&(z>.246)&(x<.075); dd,_=cKDTree(earpts(dog)).query(P[m],distance_upper_bound=.012,workers=-1); g[m]=np.minimum(dd,.012)-.0023; d=su(d,g,.0055)
    j=su(rbox(P,(.0800,0,.2025-jaw),(.0290,.0175,.0075),.0070),ell(P,(.0480,0,.2030),(.0300,.0290,.0150)),.012); d=su(d,j,.0010)
    return np.maximum(d,-np.maximum(cap(P,(.0780,.0250,.2085-jaw*.5),(.0560,.0385,.2200),.0017,.0010),-(d+.0030)))         # corner of the mouth
def nose(P):
    P=np.concatenate([P[...,:1],np.abs(P[...,1:2]),P[...,2:]],-1); d=su(rbox(P,(.1180,0,.2400),(.0085,.0125,.0082),.0070),ell(P,(.1195,.0085,.2370),(.0075,.0065,.0065)),.004)
    d=np.maximum(d,-ell(P,(.1275,.0056,.2385),(.0060,.0030,.0031))); d=np.maximum(d,-cap(P,(.1265,.0075,.2372),(.1200,.0150,.2350),.0015,.0010)); return np.maximum(d,-np.maximum(P[...,1]-.0006,np.maximum(.1245-P[...,0],P[...,2]-.2400)))
def tail(P): return su(cap(P,(0,0,0),(-.050,0,.016),.0115,.0085),cap(P,(-.050,0,.016),(-.094,0,.052),.0085,.0035),.010)
def mc(fn,lo,hi,h):
    ax=[np.arange(a,b,h,dtype=np.float32) for a,b in zip(lo,hi)]; D=fn(np.stack(np.meshgrid(*ax,indexing='ij'),-1)); v,f,_,_=marching_cubes(D,0.); g=np.stack(np.gradient(D,h),0); n=np.stack([map_coordinates(g[i],v.T,order=1) for i in range(3)],1); n/=np.linalg.norm(n,axis=1)[:,None]+1e-9; return v*h+np.array(lo),f[:,::-1],n
S=lambda x,a,b:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
def noise(v,f,seed):
    r=np.random.default_rng(seed); return sum(np.sin(v@(r.normal(size=3)*f*(1+.5*i))+r.uniform(0,6.3))/(1+.4*i) for i in range(7))/3.2
def coat(part,v,n,dog):   # w: white, s: shade of the coat, k: bare skin (dark lids and lips), p: pink skin
    x,y,z=v.T; ay=np.abs(y); N=noise(v,260,1); N2=noise(v,700,2); k=np.zeros(len(v)); p=np.zeros(len(v)); w=np.zeros(len(v))
    if part=='head':
        q=np.c_[x,ay,z]-EYE; k=np.maximum(k,1-S(np.linalg.norm(q,axis=1),.0112,.0135)); k=np.maximum(k,(1-S(np.abs(z-.2085-.52*np.maximum(0,.078-x)),.0012,.0030))*S(x,.058,.066)*S(-n[:,2]+.55,.2,.7)*.9); k=np.maximum(k,(1-S(np.linalg.norm((np.c_[x,ay,z]-A((.118,0,.2385)))*A((1,.75,1)),axis=1),.0125,.0150)))
        inner=S(ay,.044,.052)*S(z,.262,.268)*S(n[:,0]*.75-n[:,2]*.5,.10,.5);
    if dog=='black':
        s=.40+.16*N2+.10*N
        if part=='body': w=np.maximum((1-S(z+.003*N,.010,.017))*S(x+.002*N,.046,.056)*.85,.9*(1-S(np.hypot(ay*1.6,(z-.126)*.8)+.003*N,.010,.018))*S(x,.05,.06))
        if part=='head':
            w=.50*(1-S(z+.003*N,.212,.226))*S(x,.070,.092); w=np.maximum(w,.22*S(x,.072,.090)*(1-S(z,.236,.246))); w=np.maximum(w,.34*np.exp(-((x-.066)/.012)**2-((ay-.023)/.011)**2-((z-.267)/.007)**2)); w=np.maximum(w,.20*np.exp(-((ay-.040)/.012)**2-((z-.226)/.016)**2)*S(x,.045,.06)); p=inner*.45
    else:
        s=.50+.20*N+.12*N2
        if part=='body': w=np.maximum((1-S(ay*1.25+.005*N,.030,.040))*S(x+.15*(z-.12),.030,.046)*S(z,.060,.078),(1-S(z+.006*N,.028,.044))*S(x,-.04,-.01))
        if part=='head':
            blaze=.0045+.0105*S(z,.262,.280)+.010*S(z,.247,.232); w=(1-S(ay+.0016*N,blaze,blaze+.005))*S(x,.016,.030); w=np.maximum(w,S(x+.005*N-.25*np.maximum(0,z-.234),.066,.078)*(1-S(z+.002*N,.240,.248))); w=np.maximum(w,(1-S(ay+.003*N,.020,.032))*(1-S(z,.196,.206))*S(x,.026,.042)); w=np.maximum(w,.40*np.exp(-((x-.066)/.010)**2-((ay-.024)/.010)**2-((z-.266)/.006)**2)); p=np.maximum(inner*.35,.35*S(x,.098,.112)*(1-S(z,.226,.236)))
        if part=='tail': w=S(-x+.006*N,.078,.088)
    u=np.where(p>.02,.8+.2*np.clip(p,0,1),.8*np.clip(w,0,1)); return np.clip(u,0,1),np.clip((.18+.82*np.clip(s,0,1))*(1-k),0,1),k
lin=lambda c:np.array(c,float); srgb=lambda c:np.where(c<.0031308,c*12.92,1.055*np.clip(c,0,1)**(1/2.4)-.055)
PAL=dict(black=((.008,.0075,.0078),(.0085,.0085,.0100),(.060,.060,.068),(.60,.59,.58),(.10,.055,.050)),red=((.030,.012,.009),(.150,.048,.014),(.47,.190,.062),(.86,.81,.75),(.60,.31,.26)))
def colour(dog,u,v):
    sk,d0,d1,wh,pk=map(lin,PAL[dog]); u=np.asarray(u,float)[...,None]; v=np.asarray(v,float)[...,None]; a=np.clip(v/.18,0,1); c=d0*(1-np.clip((v-.18)/.82,0,1))+d1*np.clip((v-.18)/.82,0,1); U=np.clip(u/.8,0,1); c=c*(1-U)+wh*U; U=np.clip((u-.8)/.2,0,1); c=c*(1-U)+pk*U; return sk*(1-a)+c*a
for dog in('black','red'):
    g=np.linspace(0,1,128); U,V=np.meshgrid(g,g); Image.fromarray((srgb(colour(dog,U,V))*255).astype(np.uint8)).save('dogs/coat_%s.png'%dog)
    w={'black':1.05,'red':1.0}[dog]; jaw={'black':.0035,'red':.0010}[dog]; o={}; r=np.random.default_rng(5)
    for part,fn,lo,hi,h,m,L in(('body',lambda P:body(P,w),(-.15,-.11,-.004),(.09,.11,.27),.0015,300000,.0031),('head',lambda P:head(P,jaw,dog),(-.040,-.105,.140),(.130,.105,.310),.00095,210000,.0021),('tail',tail,(-.11,-.02,-.02),(.02,.02,.07),.0012,16000,.0030),('nose',nose,(.100,-.022,.222),(.134,.022,.256),.0005,0,0)):
        v,f,n=mc(fn,lo,hi,h); o[part+'_v']=v.astype(np.float32); o[part+'_f']=f.astype(np.int32); o[part+'_n']=n.astype(np.float32); print(dog,part,len(v),flush=True)
        if part=='nose': continue
        a,b,k=coat(part,v,n,dog); o[part+'_uv']=np.c_[.004+.992*a,1-(.004+.992*b)].astype(np.float32)
        ar=np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1); t=r.choice(len(f),m,p=ar/ar.sum()); b3=r.dirichlet((1,1,1),m).astype(np.float32); G=lambda z_:(z_[f[t]]*(b3[...,None] if z_.ndim>1 else b3)).sum(1)
        p,nn,ha,hb,hk=G(v),G(n),G(a),G(b),G(k); nn/=np.linalg.norm(nn,axis=1)[:,None]
        fl=p-np.array((.135,0,.236)) if part=='head' else np.tile(np.array({'body':(-.35,0,-1),'tail':(-1,0,.4)}[part]),(m,1)); fl=fl/np.linalg.norm(fl,axis=1)[:,None]; fl=fl-nn*(fl*nn).sum(1)[:,None]; fl/=np.linalg.norm(fl,axis=1)[:,None]+1e-6
        D=nn*.20+fl+r.normal(size=(m,3))*.09; D/=np.linalg.norm(D,axis=1)[:,None]; l=L*r.uniform(.65,1.15,m)
        if part=='head': l*=np.where(p[:,0]>.072,.60,1.)*np.where(np.abs(p[:,1])>.050,.70,1.)
        keep=(hk<.35)&(ha<.93)&((p[:,2]>.004) if part=='body' else (p[:,2]>.170) if part=='head' else True); wh=np.clip(ha/.8,0,1); hu=np.where(ha>.8,ha,.8*np.clip(np.where(r.random(m)<wh,wh*.35+.65,wh*.25),0,1)) if dog=='black' else np.clip(ha+r.normal(size=m)*.035,0,1); hv=np.clip(hb+r.normal(size=m)*.13,.18,1)
        bu=np.clip((hu*8).astype(int),0,7); bv=np.clip(((hv-.18)/.82*5).astype(int),0,4); B=bu*5+bv; l=l[:,None]; P3=np.stack([p-nn*.0004,p+D*l*.5+nn*.0002,p+D*l-nn*l*.10],1)[keep]; B=B[keep]; q=np.argsort(B,kind='stable'); o[part+'_h']=P3[q].astype(np.float32); o[part+'_hb']=B[q].astype(np.int32)
    o['pal']=np.array([colour(dog,(i//5+.5)/8,.18+.82*(i%5+.5)/5) for i in range(40)]); o['eye']=EYE; o['ef']=EF; o['jaw']=jaw; np.savez_compressed('dogs/%s.npz'%dog,**o)
