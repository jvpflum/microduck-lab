# Sculpts two pit bull type dogs, one black and one tan, as smooth toy figures (signed distance shapes -> marching cubes) with coat markings.
# The coat is stored per vertex as (u = how white, v = shade) and looked up in a small ramp texture per dog.
import numpy as np
from skimage.measure import marching_cubes
from scipy.ndimage import map_coordinates
from PIL import Image
def ell(P,c,r,rot=None):
    q=P-np.array(c,np.float32); q=q@np.array(rot,np.float32) if rot is not None else q; r=np.array(r,np.float32); k0=np.linalg.norm(q/r,axis=-1); k1=np.linalg.norm(q/(r*r),axis=-1)+1e-9; return k0*(k0-1)/k1
def cap(P,a,b,ra,rb):
    a,b=np.array(a,np.float32),np.array(b,np.float32); d=b-a; t=np.clip(((P-a)@d)/(d@d),0,1); return np.linalg.norm(P-a-t[...,None]*d,axis=-1)-(ra+(rb-ra)*t)
def su(a,b,k): h=np.clip(.5+.5*(b-a)/k,0,1); return b*(1-h)+a*h-k*h*(1-h)
def join(L,k):
    d=L[0]
    for x in L[1:]: d=su(d,x[0],x[1]) if isinstance(x,tuple) else su(d,x,k)
    return d
def rx(a): c,s=np.cos(a),np.sin(a); return [[1,0,0],[0,c,-s],[0,s,c]]
def ry(a): c,s=np.cos(a),np.sin(a); return [[c,0,s],[0,1,0],[-s,0,c]]
def body(P,w):
    L=[ell(P,(-.070,0,.058),(.066,.062*w,.056)),cap(P,(-.062,0,.080),(.005,0,.150),.054*w,.050*w),(ell(P,(.020,0,.134),(.046,.059*w,.056)),.03),(cap(P,(.006,0,.165),(.030,0,.212),.044,.040),.03)]
    d=join(L,.03)
    for s in(-1,1):
        d=su(d,cap(P,(.020,s*.040*w,.128),(.040,s*.040*w,.030),.0245,.0165),.018); pw=join([ell(P,(.050,s*.040*w,.013),(.023,.0185,.0135))]+[(ell(P,(.066,s*.040*w+k*.0098,.0095),(.0105,.0056,.0092)),.0035) for k in(-1,0,1)],.004); d=su(d,pw,.010)
        d=su(d,ell(P,(-.038,s*.056*w,.052),(.050,.0245,.046),ry(.35)),.014); hp=join([ell(P,(.000,s*.068*w,.012),(.032,.0165,.012))]+[(ell(P,(.026,s*.068*w+k*.0088,.0088),(.0098,.0050,.0085)),.0035) for k in(-1,0,1)],.004); d=su(d,hp,.010)
    return np.maximum(d,-P[...,2])
def head(P,jaw):
    d=join([ell(P,(.040,0,.243),(.047,.051,.041)),(cap(P,(.018,0,.196),(.032,0,.226),.039,.040),.03),(ell(P,(.083,0,.2265),(.036,.0275,.0185)),.016)],.02)
    for s in(-1,1):
        d=su(d,ell(P,(.048,s*.030,.226),(.030,.0245,.026)),.016); d=su(d,ell(P,(.090,s*.0135,.2165),(.0255,.0155,.0165)),.006)   # cheeks, lips
        d=su(d,ell(P,(.070,s*.021,.262),(.013,.0145,.0065)),.010)                                                           # brows
        d=np.maximum(d,-(ell(P,(.0855,s*.0215,.2465),(.0085,.0082,.0078))))
        e=su(su(cap(P,(.020,s*.040,.268),(.016,s*.058,.281),.0145,.0115),cap(P,(.016,s*.058,.281),(.036,s*.073,.268),.0115,.0090),.008),cap(P,(.036,s*.073,.268),(.047,s*.076,.253),.0090,.0048),.006); d=su(d,e,.009)
        d=su(d,-ell(P,(.030,s*.058,.266),(.013,.008,.010)),-.004) if 0 else d
    ay=np.abs(P[...,1]); d=np.maximum(d,-np.maximum(np.maximum(ay-.0011,np.abs(P[...,2]-.214)-.0095),.100-P[...,0]))   # line from the nose to the lips
    m=np.abs(P[...,2]-(.2035+.9*np.maximum(0,ay-.016)**1.35*6))-.0013; m=np.maximum(np.maximum(m,.072-P[...,0]),ay-.0335); d=np.maximum(d,-np.maximum(m,-(d+.0040)))   # mouth
    j=su(ell(P,(.078,0,.1995-jaw),(.028,.0195,.0095)),ell(P,(.058,0,.204),(.024,.026,.014)),.012); return np.minimum(su(d,j,.0035),9)
def tail(P): return su(cap(P,(0,0,0),(-.050,0,.016),.0115,.0085),cap(P,(-.050,0,.016),(-.094,0,.052),.0085,.0035),.010)
def mc(fn,lo,hi,h):
    ax=[np.arange(a,b,h,dtype=np.float32) for a,b in zip(lo,hi)]; P=np.stack(np.meshgrid(*ax,indexing='ij'),-1); D=fn(P); v,f,_,_=marching_cubes(D,0.); g=np.stack(np.gradient(D,h),0); n=np.stack([map_coordinates(g[i],v.T,order=1) for i in range(3)],1); n/=np.linalg.norm(n,axis=1)[:,None]+1e-9; return v*h+np.array(lo),f[:,::-1],n
S=lambda x,a,b:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
def noise(v,f,seed):
    r=np.random.default_rng(seed); return sum(np.sin(v@(r.normal(size=3)*f*(1+.5*i))+r.uniform(0,6.3))/(1+.4*i) for i in range(7))/3.2
def coat(part,v,n,dog):
    x,y,z=v.T; ay=np.abs(y); N=noise(v,260,1); N2=noise(v,700,2)
    if dog=='black':
        w=np.zeros(len(v)); s=.10+.05*N2
        if part=='body': w=np.maximum(w,(1-S(z+.003*N,.010,.017))*S(x+.002*N,.048,.058)*.85); w=np.maximum(w,.9*(1-S(np.hypot(ay*1.6,(z-.128)*.8)+.003*N,.010,.018))*S(x,.05,.06))   # white toes, small chest patch
        if part=='head':
            w=np.maximum(w,.55*(1-S(z+.004*N,.208,.224))*S(x,.074,.094)*(.75+.4*N2)); w=np.maximum(w,.30*np.exp(-((x-.076)/.012)**2-((ay-.020)/.011)**2-((z-.266)/.008)**2)*(1+N2)); w=np.maximum(w,.22*np.exp(-((ay-.036)/.014)**2-((z-.226)/.016)**2)*S(x,.05,.07)*(1+N2))   # grey muzzle, brows, cheeks
    else:
        w=np.zeros(len(v)); s=.42+.20*N+.10*N2-.12*S(z,.20,.06)*0
        if part=='body':
            w=np.maximum(w,(1-S(ay*1.25+.005*N,.030,.040))*S(x+.15*(z-.12),.030,.046)*S(z,.060,.078)); w=np.maximum(w,(1-S(z+.006*N,.028,.044))*S(x,-.04,-.01))   # white bib and socks
        if part=='head':
            blaze=.0055+.010*S(z,.262,.285)+.012*S(z,.246,.228); w=np.maximum(w,(1-S(ay+.0018*N,blaze,blaze+.005))*S(x,.030,.040)); w=np.maximum(w,S(x+.006*N-.35*np.maximum(0,z-.232),.066,.080)*(1-S(z+.003*N,.236,.246))); w=np.maximum(w,(1-S(ay+.003*N,.020,.032))*(1-S(z,.196,.206))*S(x,.030,.045)); w=np.maximum(w,.45*np.exp(-((x-.074)/.011)**2-((ay-.022)/.010)**2-((z-.266)/.007)**2))   # blaze, muzzle, throat, pale brows
        if part=='tail': w=np.maximum(w,S(-x+.006*N,.078,.088))
    if part=='head':   # dark eyelids; inside of the ear
        e=np.sqrt((x-.0855)**2+(ay-.0215)**2+(z-.2465)**2); s=np.where(e<.0115,s*.35,s); w=np.where(e<.0115,w*.15,w)
    return np.clip(w,0,1),np.clip(s,0,1)
lin=lambda c:np.array(c,float); srgb=lambda c:np.where(c<.0031308,c*12.92,1.055*np.clip(c,0,1)**(1/2.4)-.055)
for dog,(d0,d1,white) in dict(black=((.006,.0065,.008),(.035,.036,.042),(.62,.61,.60)),tan=((.16,.055,.018),(.52,.235,.090),(.84,.78,.72))).items():
    g=np.linspace(0,1,128); U,V=np.meshgrid(g,g); c=(lin(d0)*(1-V[...,None])+lin(d1)*V[...,None])*(1-U[...,None])+lin(white)*U[...,None]; Image.fromarray((srgb(c)*255).astype(np.uint8)).save('dogs/coat_%s.png'%dog)   # row 0 = v 0 here, flipped in the uv
    w={'black':1.06,'tan':1.0}[dog]; jaw={'black':.0055,'tan':.001}[dog]; o={}
    for part,fn,lo,hi,h in(('body',lambda P:body(P,w),(-.15,-.11,-.004),(.09,.11,.27),.0016),('head',lambda P:head(P,jaw),(-.035,-.095,.150),(.130,.095,.305),.0011),('tail',tail,(-.11,-.02,-.02),(.02,.02,.07),.0012)):
        v,f,n=mc(fn,lo,hi,h); a,b=coat(part,v,n,dog); gr=np.stack([noise(v*np.array([1,1,.35]),1000,20+i) for i in range(3)],1); n=n+.055*gr; n/=np.linalg.norm(n,axis=1)[:,None]; o[part+'_v']=v.astype(np.float32); o[part+'_f']=f.astype(np.int32); o[part+'_n']=n.astype(np.float32); o[part+'_uv']=np.c_[.004+.992*a,1-(.004+.992*b)].astype(np.float32); print(dog,part,len(v),len(f),flush=True)
    np.savez_compressed('dogs/%s.npz'%dog,**o)
