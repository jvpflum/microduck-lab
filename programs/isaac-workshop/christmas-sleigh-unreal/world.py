# Track, terrain, layout, animation tables and sound for the sleigh game. Scene metres, Z up, right handed; meshes are written 4x.
import json,math,os,sys,wave,numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import glb
R=os.environ.get('SLEIGH_ROOT','C:/Projects/MicroduckSleigh').replace('\\','/').rstrip('/')+'/'; O=R+'Import/'; G=R+'Game/Content/Data/'; os.makedirs(G,exist_ok=True); os.makedirs(O+'wav',exist_ok=True); SC=4.; U=400.
rng=np.random.default_rng(24)
# ---- closed track
th=np.linspace(0,2*math.pi,4001); r=7.6+1.25*np.sin(2*th+.6)+.95*np.sin(3*th+2.1); C=np.c_[r*np.cos(th)*1.08,r*np.sin(th)*.92]
L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C,axis=0),axis=1))]; N=int(round(L[-1]/.05)); s=np.arange(N)*L[-1]/N; P=np.c_[np.interp(s,L,C[:,0]),np.interp(s,L,C[:,1])]; LEN=L[-1]
Tn=np.roll(P,-1,0)-np.roll(P,1,0); Tn/=np.linalg.norm(Tn,axis=1)[:,None]; Nn=np.c_[-Tn[:,1],Tn[:,0]]   # left of travel; travel is counter-clockwise so left = inside
print('track length %.1f m, tightest radius %.2f m'%(LEN,1/np.abs(np.linalg.norm((np.roll(Tn,-1,0)-np.roll(Tn,1,0))/(2*LEN/N),axis=1)).max()))
HW=.60
def dist(x,y):
    q=np.c_[np.ravel(x),np.ravel(y)]; d=np.empty(len(q))
    for i in range(0,len(q),20000): d[i:i+20000]=np.sqrt(((q[i:i+20000,None]-P[None,::2])**2).sum(2).min(1))
    return d.reshape(np.shape(x))
W1=[(rng.normal(size=2)*f,rng.random()*6.28,a) for f,a in((.45,.10),(.30,.14),(.22,.12))]
W2=[(f*np.array([math.cos(t),math.sin(t)]),rng.random()*6.28,a/2.2) for f,a in((2.2,.045),(5.,.014),(11.,.005),(24.,.0016)) for t in rng.uniform(0,6.28,5)]
W3=[(rng.normal(size=2)*f,rng.random()*6.28,a) for f,a in((.10,.7),(.16,.5))]
sm=lambda t:(lambda c:c*c*(3-2*c))(np.clip(t,0,1))
def H(x,y,d=None):
    d=dist(x,y) if d is None else d; z=sum(a*np.sin(k[0]*x+k[1]*y+p) for k,p,a in W1); off=sm((d-HW+.08)/.5)
    z=z+off*sum(a*np.sin(k[0]*x+k[1]*y+p) for k,p,a in W2)+.11*sm((d-HW+.06)/.28)-.05*sm((d-1.2)/1.)
    return z+sm((np.hypot(x,y)-11)/14)*(sum(a*np.sin(k[0]*x+k[1]*y+p) for k,p,a in W3)+1.1)
h1=lambda x,y:float(H(np.array([x]),np.array([y]))[0])
E=16.; n=int(2*E/.05)+1; ax=np.linspace(-E,E,n); X,Y=np.meshgrid(ax,ax,indexing='ij'); Dm=dist(X,Y); Z=H(X,Y,Dm); Z.astype('<f4').tofile(G+'height.bin')
def grid(name,X,Y,Z,mask=None):
    gx=np.gradient(Z,X[:,0],axis=0); gy=np.gradient(Z,Y[0],axis=1); Nm=np.dstack([-gx,-gy,np.ones_like(Z)]); Nm/=np.linalg.norm(Nm,axis=2)[...,None]; V=np.dstack([X,Y,Z]).reshape(-1,3); Nm=Nm.reshape(-1,3); a,b=Z.shape
    i,j=np.meshgrid(np.arange(a-1),np.arange(b-1),indexing='ij'); q=(i*b+j).ravel()
    if mask is not None: q=q[mask.ravel()]
    F=np.r_[np.c_[q,q+b,q+b+1],np.c_[q,q+b+1,q+1]]; glb.write(O+'glb/'+name+'.glb',{'Snow':(V[F],Nm[F],V[F][:,:,:2]*3.2)},SC); print(name,len(F))
t=(n-1)//4
for i in range(4):
    for j in range(4): w=np.ix_(range(i*t,(i+1)*t+1),range(j*t,(j+1)*t+1)); grid('Ground_%d%d'%(i,j),X[w],Y[w],Z[w])
a=list(np.linspace(-E,E,81)); st=.4
while a[-1]<95: st*=1.12; a.append(a[-1]+st); a.insert(0,a[0]-st)
a=np.array(a); X2,Y2=np.meshgrid(a,a,indexing='ij'); Z2=H(X2,Y2); m=(X2[:-1,:-1]>=-E-1e-6)&(X2[1:,1:]<=E+1e-6)&(Y2[:-1,:-1]>=-E-1e-6)&(Y2[1:,1:]<=E+1e-6); grid('GroundFar',X2,Y2,Z2,~m)
# ---- layout helpers
at=lambda u:int(round((u%1)*N))%N
def side(u,o): i=at(u); return P[i]+Nn[i]*o,math.degrees(math.atan2(Tn[i,1],Tn[i,0]))
inst=[]; lights=[]; anim=[]; taken=[]
def put(mesh,x,y,rz=0,s=1,dz=0,store=inst,rad=0,**k):
    z=h1(x,y)+dz; store.append(dict(mesh=mesh,p=[round(v,4) for v in(x,y,z)],rz=round(rz,2),s=round(s,3),**k)); taken.append((x,y,rad)); return z
def light(x,y,z,c,i,r): lights.append(dict(p=[round(v,4) for v in(x,y,z)],c=c,i=i,r=r))
def face(u,o): (x,y),a=side(u,o); return x,y,a+(-90 if o>0 else 90)
WARM=[1,.56,.22]
# start village (u near 0), inside of the bend
x,y,a=face(.012,1.75); put('Rack',x,y,a+90,1.5,rad=1.); light(x+.0,y,h1(x,y)+2.2,[1,.12,.10],45,3.5)
for k,(u,o) in enumerate(((-.006,1.45),(.032,1.45))): x,y,a=face(u,o); put('Nut%d'%(k%2),x,y,a,1.5,rad=.3)
for d,u in((0,.044),(1,.052)): x,y,a=face(u,1.08); anim.append(dict(kind='dog',id=d,p=[x,y,h1(x,y)-.004],rz=a,s=1.35)); taken.append((x,y,.3))
x,y,a=face(.030,-1.35); put('Snowman',x,y,a,1.3,rad=.4)
x,y,a=face(.975,-1.55); put('Ginger',x,y,a+90,1.9,rad=.5); light(x,y,h1(x,y)+.75,WARM,10,1.6)
pu=[.060,.066,.073,.30,.306,.313,.52,.526,.70,.706,.713,.86,.866,.985]
for k,u in enumerate(pu): x,y,a=face(u,(-1)**(k//3)*(1.02+.10*(k%2))); anim.append(dict(kind='peng',id=k%7,p=[x,y,h1(x,y)-.004],rz=a+rng.uniform(-15,15),s=float(rng.uniform(1.,1.3)))); taken.append((x,y,.2))
for k,(u,o) in enumerate(((.18,-1.25),(.42,1.3),(.63,-1.3),(.80,1.25))): x,y,a=face(u,o); put('Snowman',x,y,a,1.1+.2*(k%2),rad=.4)
x,y,a=face(.36,-4.1); put('Cabin',x,y,a,1.,dz=-.12,rad=3.4); light(x+(P[at(.36)][0]-x)*.55,y+(P[at(.36)][1]-y)*.55,h1(x,y)+1.5,WARM,90,6)
x,y,a=face(.575,1.6); put('Ginger',x,y,a+90,2.2,rad=.6); light(x,y,h1(x,y)+.9,WARM,12,1.8)
for k,(u,o) in enumerate(((.20,1.5),(.47,-1.5),(.74,1.5))): x,y,a=face(u,o); put('Nut%d'%(k%2),x,y,a,1.5,rad=.3)
arches=[0.0,.125,.25,.375,.5,.625,.75,.875]
for u in arches: (x,y),a=side(u,0); put('Arch',x,y,a,2.15,rad=0); light(x,y,h1(x,y)+1.7,WARM,26,2.6)
m=int(LEN/.155)
for k in range(m):
    for q in(-1,1):
        u=k/m; (x,y),a=side(u,q*(HW+.10))
        if min(abs((u-v+.5)%1-.5) for v in arches)<.003: continue
        put('Gum%d'%((k+2*(q>0))%5),x,y,0,1.35,dz=-.004)
for k in range(26):
    q=1 if k%2 else -1; u=(k+.5)/26+.004; (x,y),a=side(u,q*.93); put('Cane0',x,y,a+90*q+rng.uniform(-15,15),1.35,rad=.15)
for k in range(22):
    q=-1 if k%2 else 1; u=(k+.25)/22; (x,y),a=side(u,q*.98); z=put('Lamp0',x,y,rng.uniform(0,360),1.15,rad=.2); light(x,y,z+.19,[1,.50,.17],16,2.4)
for k in range(46): q=rng.choice([-1,1]); (x,y),_=side(rng.random(),q*rng.uniform(1.05,1.5)); put('Orn%d'%rng.integers(3),x,y,rng.uniform(0,360),rng.uniform(.8,1.5),dz=.07)
for k in range(60): q=rng.choice([-1,1]); (x,y),_=side(rng.random(),q*rng.uniform(1.1,1.9)); put('Gift%d'%rng.integers(12),x,y,rng.uniform(0,360),rng.uniform(1.4,2.4),rad=.1)
# striped poles with strings of party bulbs round the outside of two bends
def bulbs(a,b,sag,n_):
    t_=(np.arange(n_)+.5)/n_; q=np.array(a)*(1-t_)[:,None]+np.array(b)*t_[:,None]; q[:,2]-=sag*4*t_*(1-t_); return q
wires=[]
for u0,u1,o,k_ in((.93,1.10,-1.18,9),(.22,.34,1.18,6),(.60,.72,-1.18,6)):
    pr=None
    for u in np.linspace(u0,u1,k_):
        (x,y),_=side(u,o); z=put('Pole',x,y,0,1.,dz=-.12,rad=.1); tp=(x,y,z+1.36)
        if pr:
            B=bulbs(pr,tp,.17,11); wires.append(bulbs(pr,tp,.17,40)+[0,0,.02])
            for i,b in enumerate(B): inst.append(dict(mesh='Bulb%d'%(i%4),p=[round(float(v),4) for v in b],rz=0,s=1.))
        pr=tp
def tube(C,r,k=6):
    C=np.asarray(C,float); d=np.gradient(C,axis=0); d/=np.linalg.norm(d,axis=1)[:,None]; A=np.cross(d,[0,.3,1]); A/=np.linalg.norm(A,axis=1)[:,None]; B=np.cross(d,A); w=np.arange(k)*2*math.pi/k; Nm=A[:,None]*np.cos(w)[None,:,None]+B[:,None]*np.sin(w)[None,:,None]; V=(C[:,None]+Nm*r).reshape(-1,3); Nm=Nm.reshape(-1,3); F=[]
    for i in range(len(C)-1):
        for j in range(k): a,b,c,e=i*k+j,i*k+(j+1)%k,(i+1)*k+(j+1)%k,(i+1)*k+j; F+=[(a,b,c),(a,c,e)]
    F=np.array(F); p=V[F]; q=Nm[F]; f=(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])*q[:,0]).sum(1)<0; F[f]=F[f][:,::-1]; return V[F],Nm[F],np.zeros((len(F),3,2))
def join(T): return tuple(np.concatenate([t_[i] for t_ in T]) for i in range(3))
glb.write(O+'glb/Wires.glb',{'Wire':join([tube(w,.0035) for w in wires])},SC)
def ball(r,seg=20):
    a=np.linspace(0,math.pi,seg//2+1); b=np.linspace(0,2*math.pi,seg+1); v=lambda i,j:np.array([math.sin(a[i])*math.cos(b[j]),math.sin(a[i])*math.sin(b[j]),math.cos(a[i])]); T=[]
    for i in range(seg//2):
        for j in range(seg):
            p=[v(i,j),v(i+1,j),v(i+1,j+1),v(i,j+1)]
            if i<seg//2-1: T.append((p[0],p[1],p[2]))
            if i>0: T.append((p[0],p[2],p[3]))
    T=np.array(T); return T*r,T,np.zeros((len(T),3,2))
for k,c in enumerate(('Red','Gold','Green','Blue')): glb.write(O+'glb/Bulb%d.glb'%k,{'Bulb'+c:ball(.021)},SC)
glb.write(O+'glb/Puff.glb',{'SnowPlain':ball(.01,8)},SC)
# the toy train runs its own loop on the inside of the track
TO=.86; rail=np.array([P[i]+Nn[i]*TO for i in range(N)]); rz_=H(rail[:,0],rail[:,1]); rz_=np.real(np.fft.ifft(np.fft.fft(rz_)*np.exp(-(np.fft.fftfreq(N)*N/40)**2)))+.02; rail=np.c_[rail,rz_]; cl=np.r_[rail,rail[:1]]; Nc=np.r_[Nn,Nn[:1]]
glb.write(O+'glb/Rails.glb',{'Steel':join([tube(cl+np.c_[Nc*q*.030,np.zeros(len(cl))],.0040,6) for q in(-1,1)])},SC)
def box(c,ax_,s): x=np.array(ax_); y=np.array([-x[1],x[0],0]); z=np.array([0,0,1.]); V=np.array([c+i*x*s[0]/2+j*y*s[1]/2+k*z*s[2]/2 for i in(-1,1) for j in(-1,1) for k in(-1,1)]); F=[(0,1,3),(0,3,2),(4,6,7),(4,7,5),(0,4,5),(0,5,1),(2,3,7),(2,7,6),(0,2,6),(0,6,4),(1,5,7),(1,7,3)]; return V[np.array(F)]
T=np.concatenate([box(rail[i]-[0,0,.010],[*Tn[i],0],(.018,.095,.012)) for i in range(N)]); fn=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]); glb.write(O+'glb/Ties.glb',{'Log':(T,np.repeat(fn[:,None],3,1),np.zeros((len(T),3,2)))},SC)
# ---- forest
TR=json.load(open(O+'trees.json')); tk=np.array([q for q in taken if q[2]>0]); trees=[]; k=0
for tries in range(60000):
    if k>=420: break
    ra=26*math.sqrt(rng.random()) if rng.random()<.8 else rng.uniform(26,55); an=rng.uniform(0,2*math.pi); x,y=ra*math.cos(an),ra*math.sin(an); sc=rng.uniform(.42,.95) if ra<16 else rng.uniform(.8,1.6); sp=int(rng.random()<.45); cr=(1.6 if sp==0 else 1.1)*sc
    if dist(np.array([x]),np.array([y]))[0]<1.12+cr or (np.hypot(tk[:,0]-x,tk[:,1]-y)<tk[:,2]+cr*.8).any(): continue
    if any((x-q[0])**2+(y-q[1])**2<(.75*(cr+q[3]))**2 for q in trees): continue
    trees.append((x,y,sp,cr,sc,rng.uniform(0,360))); k+=1
print('trees',len(trees)); nm=('Spruce','Fir'); near=sorted([t_ for t_ in trees if t_[2]==0],key=lambda q:dist(np.array([q[0]]),np.array([q[1]]))[0]-1.6*q[4])[:30:2]
for q,(x,y,sp,cr,sc,rz) in enumerate(near): inst.append(dict(mesh='TreeLights%d'%(q%4),p=[x,y,h1(x,y)-.05],rz=rz,s=sc)); i=np.argmin(((P-[x,y])**2).sum(1)); d=P[i]-[x,y]; d=d/np.linalg.norm(d)*(cr+.25); light(x+d[0],y+d[1],h1(x,y)+1.5*sc,[[1,.55,.25],[.35,1,.45],[1,.3,.25],[.4,.55,1]][q%4],22,3.2)
F=np.diag([1.,-1.,1.]); bi={}
def ue(M):  # row-vector RH metres -> row-vector UE cm
    M=np.asarray(M,float); o=np.eye(4); o[:3,:3]=F@M[:3,:3]@F; o[3,:3]=M[3,:3]@F*U; return o
for x,y,sp,cr,sc,rz in trees:
    c,s_=math.cos(math.radians(rz))*sc,math.sin(math.radians(rz))*sc; M=np.array([[c,s_,0,0],[-s_,c,0,0],[0,0,sc,0],[x,y,h1(x,y)-.05,1]])
    for b in('trunk','snow'): bi.setdefault(nm[sp]+'_'+b,[]).append(ue(M))
    for e in TR[nm[sp]]:
        for m_ in e['m']: bi.setdefault(e['mesh'],[]).append(ue(np.array(m_)@M))
with open(G+'trees.bin','wb') as f:
    f.write(np.int32(len(bi)).tobytes())
    for k_,v in bi.items(): b=k_.encode().ljust(64,b'\0'); f.write(b+np.int32(len(v)).tobytes()+np.array(v)[:,:,:3].astype('<f4').tobytes())
print('tree instances',{k_:len(v) for k_,v in bi.items()})
# ---- pickups
gifts=[]
for k in range(40):
    u=.018+k/40
    if min(abs((u-v+.5)%1-.5) for v in arches)<.006: u+=.009
    (x,y),_=side(u,.36*math.sin(k*1.25)); gifts.append([round(float(x),4),round(float(y),4),round(h1(x,y),4)])
json.dump(dict(scale=U,half=HW,length=LEN,path=P.round(4).tolist(),pathz=H(P[:,0],P[:,1],np.zeros(N)).round(4).tolist(),rail=rail.round(4).tolist(),hn=n,hext=E,inst=inst,lights=lights,anim=anim,gifts=gifts,arches=arches),open(G+'layout.json','w')); print('instances',len(inst),'lights',len(lights))
# ---- falling snow: tiny flakes, each with a constant UV that names it
nf=26000; c=rng.random((nf,3)); e3=np.eye(3); oc=np.array([[a*e3[0],b*e3[1],d*e3[2]] if a*b*d>0 else [b*e3[1],a*e3[0],d*e3[2]] for a in(1,-1) for b in(1,-1) for d in(1,-1)]); sz=.0012+.0016*rng.random(nf)**2; V=oc[None]*sz[:,None,None,None]+((c-.5)*[3.,3.,0])[:,None,None]; glb.write(O+'glb/Snowfall.glb',{'Flake':(V.reshape(-1,3,3),np.broadcast_to(oc,(nf,8,3,3)).reshape(-1,3,3),np.broadcast_to(c[:,None,None,:2],(nf,8,3,2)).reshape(-1,3,2))},SC)
# ---- animation tables
D=np.load(O+'motion.npz'); RG=json.load(open(O+'rig.json')); JN=['left_hip_yaw','left_hip_roll','left_hip_pitch','left_knee','left_ankle','neck_pitch','head_pitch','head_yaw','head_roll','right_hip_yaw','right_hip_roll','right_hip_pitch','right_knee','right_ankle']; LK=['trunk']+JN
def qm(q): w,x,y,z=q/np.linalg.norm(q); return np.array([[1-2*(y*y+z*z),2*(x*y+z*w),2*(x*z-y*w)],[2*(x*y-z*w),1-2*(x*x+z*z),2*(y*z+x*w)],[2*(x*z+y*w),2*(y*z-x*w),1-2*(x*x+y*y)]])  # row-vector
def fk(dk,root,q):
    out={}; J=dict(zip(JN,q))
    def go(l):
        if l in out: return out[l]
        if l=='trunk': out[l]=root; return root
        e=RG[dk][l]; a=J[l]; c_,s_=math.cos(a),math.sin(a); Rz=np.array([[c_,s_,0,0],[-s_,c_,0,0],[0,0,1,0],[0,0,0,1.]]); out[l]=Rz@np.array(e['rel'])@go(e['parent']); return out[l]
    return [ue(go(l))[:,:3] for l in LK]
def pose(v,ref): M=np.eye(4); M[:3,:3]=qm(v[3:7]); M[3,:3]=v[:3]-ref; return M
d=D['duck']; i0=600; PN=51; tab=np.zeros((5,PN+1,15,4,3),np.float32)
for k in range(5):
    x=np.arange(PN+1); w=d[i0:i0+PN+1,k]; e=w[PN]-w[0]; sp=np.polyfit(np.arange(i0,i0+PN),d[i0:i0+PN,k,0],1)
    for i in range(PN):
        v=w[i].copy(); v[7:]-=e[7:]*i/PN; v[2]-=e[2]*i/PN; v[3:7]-=(0 if i<0 else e[3:7]*i/PN); tab[k,i]=fk('Duck%d'%k,pose(v,np.array([sp[0]*(i0+i)+sp[1],np.median(w[:,1]),0])),v[7:])
    v=d[1450,k]; tab[k,PN]=fk('Duck%d'%k,pose(v,np.array([v[0],v[1],0])),v[7:])
tab.tofile(G+'ducks.bin'); fz=[d[i0:i0+PN,k,2].min() for k in range(5)]; print('duck trunk heights',np.round(fz,3),'stride',float(np.polyfit(np.arange(PN),d[i0:i0+PN,4,0],1)[0]*PN))
sl,sa=D['sleigh'],D['santa']; NS=160; st_=np.zeros((NS,15,4,3),np.float32)
for j in range(NS): i=400+4*j; S0=pose(sl[i],np.zeros(3)); M=pose(sa[i],np.zeros(3))@np.linalg.inv(S0); st_[j]=fk('Santa',M,sa[i][7:])
st_.tofile(G+'santa.bin')
S0=np.linalg.inv(pose(sl[300],np.zeros(3))); gl=[]
for k in range(12):
    M=pose(D['gift'][300,k],np.zeros(3))@S0
    if -.40<M[3,0]<.4 and abs(M[3,1])<.16 and M[3,2]>.08: gl.append(dict(mesh='Gift%d'%k,m=ue(M)[:,:3].round(4).tolist()))
json.dump(gl,open(G+'cargo.json','w')); print('cargo',len(gl))
# ---- sound: the bell arrangement from the video, cut to a seamless loop, plus quacks and chimes
SR=48000
def save(p,x):
    x=np.atleast_2d(x.T).T; w=wave.open(O+'wav/'+p+'.wav','wb'); w.setnchannels(x.shape[1]); w.setsampwidth(2); w.setframerate(SR); w.writeframes((np.clip(x,-1,1)*32767).astype('<i2').tobytes()); w.close()
src=open(os.path.dirname(os.path.abspath(__file__))+'/mix.py').read(); head=src[:src.index('# soft wind')].replace('T=31.7','T=16*4*60/126+4'); ns={}; exec(head,ns); Ln=int(16*4*60/126*SR); off=int(.35*SR); x=np.stack([ns['L'],ns['R']],1); x=x[off-int(.15*SR):]; y=x[:Ln].copy(); tl=x[Ln:Ln+int(3*SR)]; y[:len(tl)]+=tl; save('Music',y/np.abs(y).max()*.75)
q0=src.index('def quack('); q1=src.index('Q=np.zeros((2,n))'); ns2=dict(np=np,SR=SR); exec(src[q0:q1],ns2)
for k,f in enumerate((262,330,294,392,235)): save('Quack%d'%k,ns2['quack'](f,.18,k)*.6)
b=ns['bell']; c1=np.zeros(int(1.2*SR))
for k,m_ in enumerate((84,88,91,96)): y=b(ns['N'](m_),.9); i=int(k*.055*SR); c1[i:i+len(y)]+=y[:len(c1)-i]
save('Chime',c1/np.abs(c1).max()*.6); t_=np.arange(int(.5*SR))/SR; save('Whoosh',np.random.default_rng(2).normal(size=len(t_))*np.sin(np.pi*t_/.5)**2*.12); print('WORLD OK')
