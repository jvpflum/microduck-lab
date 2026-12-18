# Tileable textures for the scene: knitting, gingerbread, wrapping papers.  writes ph/<name>/{Diffuse,nor_gl}.png
import numpy as np, os
from PIL import Image
r=np.random.default_rng(4)
def save(n,dif=None,h=None,k=1.):
    os.makedirs('ph/'+n,exist_ok=True)
    if dif is not None: Image.fromarray((np.clip(dif,0,1)*255).astype(np.uint8)).convert('RGB').save('ph/%s/Diffuse.png'%n)
    if h is not None:
        gx=(np.roll(h,-1,1)-np.roll(h,1,1))*k; gy=(np.roll(h,-1,0)-np.roll(h,1,0))*k; v=np.dstack([-gx,gy,np.ones_like(h)]); v/=np.linalg.norm(v,axis=2)[...,None]; Image.fromarray(((v*.5+.5)*255).astype(np.uint8)).save('ph/%s/nor_gl.png'%n)
def grain(n,lo,hi):
    f=np.fft.fftfreq(n)*n; k=np.hypot(*np.meshgrid(f,f)); q=np.real(np.fft.ifft2(np.fft.fft2(r.normal(size=(n,n)))*np.exp(-(k/hi)**2)*(1-np.exp(-(k/lo)**2)))); return q/q.std()
# stockinette: 8 x 8 stitches, each a pair of leaning yarn loops; u runs along the scarf
N=1024; c=N/8; Y,X=np.mgrid[0:N,0:N].astype(float); H=np.zeros((N,N)); fib=np.zeros((N,N))
for i in range(8):
    for j in range(8):
        for s in(-1,1):
            cx,cy=(i+.5)*c,(j+.5+s*.235)*c; dx=(X-cx+N/2)%N-N/2; dy=(Y-cy+N/2)%N-N/2; a=s*.52; p=dx*np.cos(a)+dy*np.sin(a); q=-dx*np.sin(a)+dy*np.cos(a)
            e=1-(p/(c*.80))**2-(q/(c*.285))**2; z=np.sqrt(np.maximum(e,0))*(1-.28*p/(c*.8)); m=z>H; H=np.where(m,z,H); fib=np.where(m,np.sin(p/c*26+q/c*34*s+i*3+j*5),fib)
H2=H+.045*fib*(H>.1)+.03*grain(N,60,300); save('knit',np.dstack([np.clip(.20+.80*np.clip(H,0,1)**.8+.05*fib*(H>.1)+.03*grain(N,60,300),0,1)]*3),H2,c*.16)
n=1024; g1,g2,g3=grain(n,3,16),grain(n,20,70),grain(n,90,320); pits=np.clip(g2-1.2,0,9)
b=np.array((.60,.36,.17)); save('ginger',np.clip(b*(1+.10*g1+.07*g2+.05*g3-.22*pits)[...,None],0,1),.5*g2+.22*g3-1.1*pits,1.5)
save('lumps',None,1.0*grain(n,4,14)*6+.8*grain(n,20,60)+.35*grain(n,120,400),.55)
P=512; yy,xx=np.mgrid[0:P,0:P]/P
def flake(cx,cy,R,w=.10):
    dx=(xx-cx+.5)%1-.5; dy=(yy-cy+.5)%1-.5; rr=np.hypot(dx,dy)/R; a=(np.arctan2(dy,dx)+np.pi/6)%(np.pi/3)-np.pi/6; px,py=rr*np.cos(a),np.abs(rr*np.sin(a)); d=(py<w*.6)&(px<1)
    for t,l in((.45,.34),(.70,.24)): s=px-t; d|=(s>-.02)&(s<l*.6)&(np.abs(py-s*1.2)<w*.55)
    return d
def star(cx,cy,R): dx=(xx-cx+.5)%1-.5; dy=(yy-cy+.5)%1-.5; a=(np.arctan2(dy,dx))%(2*np.pi/5)-np.pi/5; return np.hypot(dx,dy)*np.cos(a)<R*.42*(1+1.4*(np.abs(a)/(np.pi/5))**1.6)
def pap(n,base,*L):
    im=np.ones((P,P,3))*np.array(base)
    for m,col in L: im[m]=col
    save(n,im)
pap('pR',(.70,.03,.06),(flake(.25,.25,.20)|flake(.75,.75,.20),(.95,.93,.90)),(flake(.75,.25,.09,.14)|flake(.25,.75,.09,.14),(.93,.72,.36)))
pap('pG',(.03,.36,.17),(star(.25,.25,.17)|star(.75,.75,.17),(.95,.76,.36)),(star(.75,.25,.07)|star(.25,.75,.07),(.92,.93,.88)))
pap('pW',(.93,.92,.89),(((xx+yy)*4%1)<.36,(.74,.05,.08)),((((xx+yy)*4-.52)%1)<.10,(.06,.42,.20)))
pap('pB',(.06,.20,.55),(flake(.25,.25,.21)|flake(.75,.75,.21),(.85,.91,.98)),((np.hypot((xx*4)%1-.5,(yy*4)%1-.5)<.09),(.75,.84,.95)))
pap('pY',(.90,.66,.28),((np.hypot((xx*3)%1-.5,(yy*3)%1-.5)<.20)|(np.hypot((xx*3+.5)%1-.5,(yy*3+.5)%1-.5)<.20),(.70,.05,.07)))
