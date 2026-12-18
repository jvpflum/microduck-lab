import sys,os,glob,math
SP=os.environ['XMAS_ISAAC_CACHE']   # <venv>\Lib\site-packages\isaacsim\extscache
L=glob.glob(SP+r'\omni.usd.libs-*')[0]; sys.path.insert(0,L); os.add_dll_directory(os.path.join(L,'bin'))
import numpy as np
from pxr import Usd,UsdGeom,UsdShade,UsdLux,Sdf,Gf,Vt
R=os.environ['XMAS_ROOT']; A=R+r'\assets'; P=R+r'\props'; T=R+r'\tex'; os.makedirs(T,exist_ok=True)
DUCK=os.environ['XMAS_DUCK_USD']
TREES=A+r'\nv\Assets\Vegetation\Trees'
rng=np.random.default_rng(12); u=lambda p:p.replace('\\','/')
V3=Gf.Vec3d
# ---------- night sky, generated (blue hour, stars, soft aurora)
def sky(path,w=4096,h=2048):
    el=(0.5-(np.arange(h)+.5)/h)*math.pi; az=(np.arange(w)+.5)/w*2*math.pi; E,Z=np.meshgrid(el,az,indexing='ij'); t=np.clip(E/(math.pi/2),0,1)[...,None]
    hor,mid,top=np.array([.085,.145,.34]),np.array([.034,.066,.20]),np.array([.008,.016,.065]); k=np.clip(t/.28,0,1); c=hor*(1-k)+mid*k; k=np.clip((t-.28)/.72,0,1)**.7; c=c*(1-k)+top*k
    c+=np.array([.55,.24,.12])*(np.exp(-np.clip(E,0,9)/.09)*(.5+.5*np.cos(Z-2.3))**3)[...,None]*.55
    aur=np.zeros_like(E)
    for a,b,f,s in((.42,.05,3,1.),(.60,.06,2,.6)):
        line=a+b*np.sin(f*Z+1.1)+.035*np.sin(7*Z); d=E-line; aur+=s*np.where(d>0,np.exp(-d/.16),np.exp(d/.018))*(.6+.4*np.sin(60*Z+6*np.sin(5*Z)))*(.55+.45*np.sin(2*Z+.6))
    c+=aur[...,None]*(np.array([.05,.34,.20])*(1-t)+np.array([.16,.08,.34])*t)*.55
    n=2600; i=rng.integers(0,int(h*.47),n); j=rng.integers(0,w,n); c[i,j]+=(rng.random(n)**5*5+.25)[:,None]*np.array([.9,.95,1.1]); c[E<0]=np.array([.10,.14,.24])
    m=c.max(-1); e=np.ceil(np.log2(np.maximum(m,1e-9))); q=np.zeros((h,w,4),np.uint8); q[...,:3]=np.clip(c/(2.**e)[...,None]*256,0,255); q[...,3]=e+128
    open(path,'wb').write(b'#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y %d +X %d\n'%(h,w)+q.tobytes())
sky(T+r'\night.hdr')
# ---------- stage + materials
out=R+r'\scene.usdc'
if os.path.exists(out): os.remove(out)
S=Usd.Stage.CreateNew(out); UsdGeom.SetStageUpAxis(S,'Z'); UsdGeom.SetStageMetersPerUnit(S,1.0); W=UsdGeom.Xform.Define(S,'/World'); S.SetDefaultPrim(W.GetPrim()); UsdGeom.Scope.Define(S,'/World/Looks')
F=Sdf.ValueTypeNames; MAT={}
def snownormal(n=2048):   # tileable grain: fine crystals plus soft lumps, no patches
    d=A+r'\ph\snowgrain'; os.makedirs(d,exist_ok=True); fx=np.fft.fftfreq(n)*n; k=np.hypot(*np.meshgrid(fx,fx)); h=0
    for lo,hi,amp in((10,45,.9),(45,160,.55),(160,520,.42)): q=np.real(np.fft.ifft2(np.fft.fft2(rng.normal(size=(n,n)))*np.exp(-(k/hi)**2)*(1-np.exp(-(k/lo)**2)))); gx_,gy_=np.roll(q,-1,1)-np.roll(q,1,1),np.roll(q,-1,0)-np.roll(q,1,0); z=np.hypot(gx_,gy_).std()+1e-9; h=h+amp*.22*np.dstack([-gx_,gy_])/z
    v=np.dstack([h,np.ones((n,n))]); v/=np.linalg.norm(v,axis=2)[...,None]; import struct,zlib; im=((v*.5+.5)*255).astype(np.uint8); raw=b''.join(b'\0'+im[i].tobytes() for i in range(n)); c=lambda t,x:struct.pack('>I',len(x))+t+x+struct.pack('>I',zlib.crc32(t+x)&0xffffffff); open(d+r'\nor_gl.png','wb').write(b'\x89PNG\r\n\x1a\n'+c(b'IHDR',struct.pack('>IIBBBBB',n,n,8,2,0,0,0))+c(b'IDAT',zlib.compress(raw,3))+c(b'IEND',b''))
def pbr(n,col=(1,1,1),rough=.5,metal=0,tex=None,scale=1,emis=None,ei=0,coat=False,world=False,op=None):
    m=UsdShade.Material.Define(S,'/World/Looks/'+n); s=UsdShade.Shader.Define(S,'/World/Looks/'+n+'/S'); s.SetSourceAsset('OmniPBR_ClearCoat.mdl' if coat else 'OmniPBR.mdl','mdl'); s.SetSourceAssetSubIdentifier('OmniPBR_ClearCoat' if coat else 'OmniPBR','mdl')
    I=lambda k,t,v:s.CreateInput(k,t).Set(v)
    I('diffuse_color_constant',F.Color3f,Gf.Vec3f(*col)); I('reflection_roughness_constant',F.Float,rough); I('metallic_constant',F.Float,float(metal))
    if coat: I('enable_clearcoat',F.Bool,True); I('clearcoat_weight',F.Float,.8); I('clearcoat_reflection_roughness',F.Float,.06)
    if tex:
        d=A+'\\ph\\'+tex; g=lambda k:u((glob.glob(d+'\\'+k+'.*') or [''])[0])
        if g('Diffuse') and col==(1,1,1): I('diffuse_texture',F.Asset,Sdf.AssetPath(g('Diffuse')))
        if g('nor_gl'): I('normalmap_texture',F.Asset,Sdf.AssetPath(g('nor_gl'))); I('bump_factor',F.Float,1.)
        I('project_uvw',F.Bool,True); I('world_or_object',F.Bool,world); I('texture_scale',F.Float2,Gf.Vec2f(scale,scale))
    if emis: I('enable_emission',F.Bool,True); I('emissive_color',F.Color3f,Gf.Vec3f(*emis)); I('emissive_intensity',F.Float,float(ei))
    o=s.CreateOutput('out',F.Token)
    for x in(m.CreateSurfaceOutput('mdl'),m.CreateVolumeOutput('mdl'),m.CreateDisplacementOutput('mdl')): x.ConnectToSource(o)
    MAT[n]=m; return m
pbr('SleighRed',(.42,.008,.012),.28,coat=True); pbr('Gold',(1.,.62,.20),.22,1); pbr('VelvetGreen',(.01,.13,.05),.85,tex='velour_velvet',scale=8); pbr('VelvetRed',(.50,.006,.012),.85,tex='velour_velvet',scale=12)
pbr('Fur',(.93,.93,.95),.9); pbr('Antler',(.23,.115,.05),.6); pbr('Leather',(.20,.035,.018),.45); pbr('Dark',(.01,.01,.01),.6); pbr('CandyWhite',(.90,.88,.86),.16,coat=True); pbr('CandyRed',(.62,.01,.015),.16,coat=True)
pbr('Log',(.10,.055,.03),.8); pbr('SnowPlain',(.86,.90,.96),.7); pbr('WindowGlow',(1,.6,.25),.5,emis=(1,.52,.18),ei=900); snownormal(); pbr('Snow',(.88,.91,.96),.55,tex='snowgrain',scale=3.2,world=True); pbr('Flake',(1,1,1),.12,1); pbr('Snowflake',(.95,.97,1),.6,emis=(.6,.75,1),ei=12)
pbr('NameGold',(1,.66,.22),.28,.6,emis=(1,.60,.18),ei=420); pbr('RedNose',(1,.02,.01),.15,emis=(1,.03,.01),ei=2600,coat=True); pbr('Flame',(1,.6,.2),.5,emis=(1,.50,.14),ei=9000); pbr('Wire',(.01,.05,.02),.5)
for n,c in dict(Red=(1,.06,.03),Green=(.05,1,.16),Gold=(1,.55,.12),Blue=(.08,.28,1)).items(): pbr('Bulb'+n,c,.3,emis=c,ei=3200)
KN=dict(Red=(.55,.02,.02),Green=(.02,.28,.09),Cream=(.80,.72,.55),Blue=(.03,.14,.42),Gold=(.75,.38,.04),Plum=(.30,.03,.22))
def tmat(n,tex,tint=(1,1,1),rough=.6,metal=0,scale=None,bump=1.,coat=False):   # our own tiles; scale=None uses the mesh UVs
    pbr(n,tint,rough,metal,coat=coat); s=UsdShade.Shader(S.GetPrimAtPath('/World/Looks/'+n+'/S')); d=A+'\\ph\\'+tex; I=lambda k,t,v:s.CreateInput(k,t).Set(v); f=lambda k:(glob.glob(d+'\\'+k+'.*') or [None])[0]
    if f('Diffuse'): I('diffuse_texture',F.Asset,Sdf.AssetPath(u(f('Diffuse')))); I('diffuse_tint',F.Color3f,Gf.Vec3f(*tint)); I('diffuse_color_constant',F.Color3f,Gf.Vec3f(1,1,1))
    if f('nor_gl'): I('normalmap_texture',F.Asset,Sdf.AssetPath(u(f('nor_gl')))); I('bump_factor',F.Float,float(bump))
    if scale: I('project_uvw',F.Bool,True); I('world_or_object',F.Bool,False); I('texture_scale',F.Float2,Gf.Vec2f(scale,scale))
for n,c in KN.items(): c=tuple(min(1,1.35*q) for q in c); tmat('Knit'+n,'knit',c,.92,bump=1.3); tmat('KnitP'+n,'knit',c,.92,scale=.45,bump=1.3)
tmat('SnowPack','lumps',(.88,.91,.96),.88,scale=1.5,bump=.8); tmat('SnowCap','lumps',(.88,.91,.96),.6,scale=5,bump=1.)
for n,t_,me in(('Red','pR',.12),('Green','pG',.12),('White','pW',0),('Blue','pB',.12),('Gold','pY',.35)): tmat('Paper'+n,t_,(1,1,1),.30,me,scale=17,coat=True)
BODY=dict(white=((.86,.86,.84),(1,.42,.01)),teal=((.02,.45,.45),(1,.25,.02)),purple=((.32,.14,.60),(1,.50,.02)),green=((.02,.30,.16),(1,.50,.02)),navy=((.02,.05,.17),(1,.50,.02)),yellow=((.95,.60,.05),(1,.22,.02)))
for n,(b,c) in BODY.items(): pbr('Body_'+n,b,.30,coat=True); pbr('Acc_'+n,c,.32,coat=True)
def bind(p,n): UsdShade.MaterialBindingAPI.Apply(p); UsdShade.MaterialBindingAPI(p).Bind(MAT[n],UsdShade.Tokens.strongerThanDescendants)
def xf(path,m=None,typ='Xform'):
    p=UsdGeom.Xform.Define(S,path); p.ClearXformOpOrder()
    if m is not None: p.AddTransformOp(opSuffix='m').Set(m)
    return p
def trs(t,rz=0,s=1,ry=0,rx=0):
    q=Gf.Rotation(V3(1,0,0),rx)*Gf.Rotation(V3(0,1,0),ry)*Gf.Rotation(V3(0,0,1),rz); return Gf.Matrix4d().SetScale(s)*Gf.Matrix4d().SetRotate(q)*Gf.Matrix4d().SetTranslate(V3(*t))
def prop(path,name,m,remap={}):
    xf(path,m); g=UsdGeom.Xform.Define(S,path+'/g'); g.GetPrim().GetReferences().AddReference(u(P+'\\'+name+'.usdc'))
    for p in Usd.PrimRange(g.GetPrim()):
        if p.IsA(UsdGeom.Mesh) or p.IsA(UsdGeom.Subset):
            if p.IsA(UsdGeom.Mesh) and UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Mesh(p)): UsdShade.MaterialBindingAPI(p).UnbindAllBindings(); continue
            b=UsdShade.MaterialBindingAPI(p).GetDirectBindingRel().GetTargets()
            if b:
                n=remap.get(b[0].name,b[0].name)
                if n in MAT: bind(p,n)
def mesh(path,v,f,m,nc=4,n=None):
    g=UsdGeom.Mesh.Define(S,path); g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(v,np.float32))); f=np.asarray(f,np.int32).reshape(-1,nc); g.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(f.ravel())); g.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f),nc,np.int32))); g.CreateSubdivisionSchemeAttr('none')
    if n is not None: g.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(n,np.float32))); g.SetNormalsInterpolation('vertex')
    bind(g.GetPrim(),m); return g
def tube(path,C,r,m,n=10):
    n=max(n,24) if m.startswith('Knit') else max(n,18); C=np.asarray(C,float); D=np.gradient(C,axis=0); D/=np.linalg.norm(D,axis=1)[:,None]; U=np.cross(D,[0,.3,1]); U/=np.linalg.norm(U,axis=1)[:,None]; B=np.cross(D,U); a=np.arange(n)*2*math.pi/n
    N=U[:,None]*np.cos(a)[None,:,None]+B[:,None]*np.sin(a)[None,:,None]; v=C[:,None]+N*r; k=len(C); f=[(i*n+j,i*n+(j+1)%n,(i+1)*n+(j+1)%n,(i+1)*n+j) for i in range(k-1) for j in range(n)]
    g=mesh(path,v.reshape(-1,3),f,m,4,N.reshape(-1,3))
    if m.startswith('Knit'):   # stitches run along the tube
        tl=.036 if r<.014 else .052; L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C,axis=0),axis=1))]/tl; w=max(4,round(2*math.pi*r/(tl/8)))/8; uv=np.array([(L[i+a_],w*(j+b_)/n) for i in range(k-1) for j in range(n) for a_,b_ in((0,0),(0,1),(1,1),(1,0))],np.float32); UsdGeom.PrimvarsAPI(g).CreatePrimvar('st',F.TexCoord2fArray,'faceVarying').Set(Vt.Vec2fArray.FromNumpy(uv))
    return g
def inst(path,protos,pos,idx,scale,ori=None):
    g=UsdGeom.PointInstancer.Define(S,path); rel=g.CreatePrototypesRel(); UsdGeom.Scope.Define(S,path+'/P')
    for i,f in enumerate(protos): rel.AddTarget(f(path+'/P/p%d'%i))
    g.CreatePositionsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(pos,np.float32))); g.CreateProtoIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(idx,np.int32))); sc=np.asarray(scale,np.float32); sc=np.repeat(sc[:,None],3,1) if sc.ndim==1 else sc; g.CreateScalesAttr(Vt.Vec3fArray.FromNumpy(sc))
    if ori is not None: g.CreateOrientationsAttr(Vt.QuathArray([Gf.Quath(float(q[0]),float(q[1]),float(q[2]),float(q[3])) for q in ori]))
    return g
def sph(m,seg=10,bump=0):
    seg=max(seg,28) if m[:2] in('Bu','Ba','Gu','Le','Co','Go','Re') else max(seg,16)   # round enough for 4K
    def f(p):
        a=np.linspace(0,math.pi,seg//2+1); b=np.arange(seg)*2*math.pi/seg; v=np.array([(math.sin(x)*math.cos(y),math.sin(x)*math.sin(y),math.cos(x)) for x in a for y in b]);
        if bump: v=v*(1+bump*np.sin(3*v[:,:1]+2*v[:,1:2]+1)*np.cos(4*v[:,2:]))
        mesh(p,v,[(i*seg+j,(i+1)*seg+j,(i+1)*seg+(j+1)%seg,i*seg+(j+1)%seg) for i in range(seg//2) for j in range(seg)],m,4,v/np.linalg.norm(v,axis=1)[:,None]); return Sdf.Path(p)
    return f
# ---------- ground
PX=[(.62,.105),(.62,-.105),(.92,.105),(.92,-.105),(1.23,0.)]
WV=[(f*rng.uniform(.75,1.3)*np.array([math.cos(t),math.sin(t)]),rng.random()*6.28,a/math.sqrt(6)) for f,a in((1.3,.030),(2.7,.014),(6,.0052),(13,.0021),(28,.0009),(60,.0004)) for t in rng.uniform(0,2*math.pi,7)]
FAR=[(rng.normal(size=2)*f,rng.random()*6.28,a) for f,a in((.10,.5),(.16,.35),(.35,.12))]
def H(x,y,detail=True):
    x=np.asarray(x,float); y=np.asarray(y,float); d=np.hypot(x-.5,y); ay=np.abs(y); z=np.zeros(np.broadcast(x,y).shape); off=np.clip((ay-.22)/.35,0,1)
    for k,p,a in WV: z=z+a*np.sin(k[0]*x+k[1]*y+p)*(off if a>.001 else 1)
    z=z+np.where(y>0,.10,.030)*(off*off*(3-2*off))+np.clip((d-3)/14,0,1)*sum(a*np.sin(k[0]*x+k[1]*y+p)+a*.8 for k,p,a in FAR)
    if detail:
        for s in(-1,1): z=z-.011*np.exp(-((y-s*.1)/.0095)**4)*(x<.33)+.0045*np.exp(-((np.abs(y-s*.1)-.018)/.008)**2)*(x<.33)
        for i,(px,py) in enumerate(PX):
            for s in(-1,1):
                for k in range(26):
                    fx=px-.06-k*.105-(.052 if s>0 else 0)+.006*math.sin(k*3+i); fy=py+s*.050+.004*math.sin(k*5+i)
                    if fx<-1.6: continue
                    q=((x-fx)/.030)**2+((y-fy)/.021)**2; z=z-.0085*np.exp(-q**3)+.0035*np.exp(-((np.sqrt(q)-1.25)/.22)**2)
    return z
def axis(a,b,h,far):
    c=list(np.arange(a,b,h)); s=h
    while c[-1]<far: s*=1.09; c.append(c[-1]+s)
    s=h
    while c[0]>-far: s*=1.09; c.insert(0,c[0]-s)
    return np.array(c)
gx,gy=axis(-3.,4.,.0062,90),axis(-1.35,1.5,.0062,90); X,Y=np.meshgrid(gx,gy,indexing='ij'); Z=H(X,Y,False); nx,ny=X.shape; dzx=np.gradient(Z,gx,axis=0); dzy=np.gradient(Z,gy,axis=1); N=np.dstack([-dzx,-dzy,np.ones_like(Z)]); N/=np.linalg.norm(N,axis=2)[...,None]
i,j=np.meshgrid(np.arange(nx-1),np.arange(ny-1),indexing='ij'); a=(i*ny+j).ravel(); fx=(gx>=-2.9)&(gx<=3.9); fy=np.abs(gy)<.245; hole=(fx[i]&fx[i+1]&fy[j]&fy[j+1]).ravel(); ix=np.where(fx)[0]; iy=np.where(fy)[0]; np.savez(R+r'\strip.npz',x=gx[ix],y=gy[iy],z=Z[np.ix_(ix,iy)],n=N[np.ix_(ix,iy)]); a=a[~hole]; mesh('/World/Snow',np.dstack([X,Y,Z]).reshape(-1,3),np.stack([a,a+ny,a+ny+1,a+1],1),'Snow',4,N.reshape(-1,3)); print('ground',nx,ny,flush=True)
def rq(n): q=rng.normal(size=(n,4)); return q/np.linalg.norm(q,axis=1)[:,None]
def tri(m):
    def f(p): mesh(p,[(math.cos(a),math.sin(a),0) for a in np.arange(6)*math.pi/3],[range(6)],m,6); return Sdf.Path(p)
    return f
n=110000; x=rng.uniform(-2.6,3.6,n); y=rng.uniform(-1.3,1.4,n); q=np.abs(y)>.22; x,y=x[q],y[q]; n=len(x); inst('/World/Glitter',[tri('Flake')],np.c_[x,y,H(x,y,False)+.0006],np.zeros(n),rng.uniform(.00025,.0007,n),rq(n))
n=11000; x=rng.uniform(-2.8,3.6,n); y=rng.uniform(-1.3,1.4,n); q=np.abs(y)>.22; x,y=x[q],y[q]; n=len(x); inst('/World/Crumbs',[sph('SnowPlain',14,.12)],np.c_[x,y,H(x,y,False)-.0004],np.zeros(n),rng.random(n)**6*.0038+.0005)
# ---------- ducks
JN={}
def duck(path,m,pose,color,outfit,knit):
    xf(path,m); r=UsdGeom.Xform.Define(S,path+'/R'); r.GetPrim().GetReferences().AddReference(u(DUCK),'/microduck')
    while True:
        I=[p for p in Usd.PrimRange(r.GetPrim()) if p.IsInstance()]
        if not I: break
        for p in I: p.SetInstanceable(False)
    G=path+'/R/Geometry/trunk_base'; tr=S.GetPrimAtPath(G); c=UsdGeom.XformCache(); base=c.GetLocalToWorldTransform(tr).GetInverse(); body={}
    for p in Usd.PrimRange(r.GetPrim()):
        if 'Joint' in p.GetTypeName():
            if not p.GetName().startswith('passive'): body[p.GetName()]=p.GetParent()
        if p.HasAttribute('physics:rigidBodyEnabled'): p.GetAttribute('physics:rigidBodyEnabled').Set(False)
    rest={k:c.GetLocalToWorldTransform(p)*base for k,p in body.items()}
    for k,q in pose.items():
        sgn=-1 if k.endswith(('hip_pitch','knee','ankle')) or k in('neck_pitch','head_pitch') else 1; ax=rest[k].TransformDir(V3(0,0,1)); ref={'yaw':ax[2],'roll':ax[0]}.get(k.rsplit('_',1)[-1],-ax[1]); q=q*(1 if ref>0 else -1)
        b=UsdGeom.Xformable(body[k]); l=b.GetLocalTransformation(); b.ClearXformOpOrder(); b.AddTransformOp(opSuffix='pose').Set(Gf.Matrix4d().SetRotate(Gf.Rotation(V3(0,0,1),math.degrees(q)))*l)
    for p in Usd.PrimRange(r.GetPrim()):
        if p.IsA(UsdGeom.Mesh):
            n=p.GetName()
            if n in('top_head_shell','left_shell','right_shell','upper_leg_left','upper_leg_right','hip_l'): bind(p,'Body_'+color)
            elif n in('foot_left','foot_right','ankle_left','ankle_right','jaw','bottom_head_shell','jaw_soft','soft_mouth_top','sole_left','sole_right'): bind(p,'Acc_'+color)
    def att(bname,name,m2,remap={}):
        bp=tr if bname is None else body[bname]; rm=Gf.Matrix4d(1) if bname is None else rest[bname]; prop(str(bp.GetPath())+'/'+name,name,m2*rm.GetInverse(),remap); return str(bp.GetPath())+'/'+name
    att('neck_pitch','scarf',trs((.026,0,.062)),{'Knit':'Knit'+knit})
    if outfit=='santa':
        h=att('head_roll','hat',trs((.012,0,.153),ry=-9)); fur(h+'/fur')
    else: att('head_roll','antlers',trs((.014,0,.158))); att(None,'harness',Gf.Matrix4d(1))
    if outfit=='lead':
        b=str(body['head_roll'].GetPath()); g=xf(b+'/nose',trs((.095,0,.1115),s=.0105)*rest['head_roll'].GetInverse()); sph('RedNose',28)(b+'/nose/s'); l=UsdLux.SphereLight.Define(S,b+'/nose/L'); l.CreateRadiusAttr(1.); l.CreateColorAttr(Gf.Vec3f(1,.04,.02)); l.CreateIntensityAttr(2500); l.CreateTreatAsPointAttr(False); UsdGeom.Imageable(l).MakeVisible(); l.AddTranslateOp().Set(V3(1.2,0,-.3))
    for p in [p for p in Usd.PrimRange(r.GetPrim()) if 'Joint' in p.GetTypeName()]: p.SetActive(False)
    return tr,body
def fur(path):
    n=15000; a=rng.uniform(0,2*math.pi,n); b=rng.uniform(0,2*math.pi,n); C=np.c_[.038*np.cos(a),.037*np.sin(a),np.full(n,.002)]; D=np.c_[np.cos(a)*np.cos(b),np.sin(a)*np.cos(b),np.sin(b)]; p0=C+D*.0082; n2=6000; d2=rng.normal(size=(n2,3)); d2/=np.linalg.norm(d2,axis=1)[:,None]; pom=np.array([-.080,.024,.034]); p0=np.r_[p0,pom+d2*.012]; D=np.r_[D,d2]; J=rng.normal(size=p0.shape)*.35; ln=rng.uniform(.003,.006,len(p0))[:,None]
    p1=p0+(D+J*.4)*ln*.5; p2=p0+(D+J+np.array([0,0,-.25]))*ln; pts=np.stack([p0,p1,p2],1).reshape(-1,3); g=UsdGeom.BasisCurves.Define(S,path); g.CreateTypeAttr('linear'); g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32))); g.CreateCurveVertexCountsAttr(Vt.IntArray([3]*len(p0))); g.CreateWidthsAttr(Vt.FloatArray.FromNumpy(np.tile(np.array([.00042,.0003,.00008],np.float32),len(p0)))); g.SetWidthsInterpolation('vertex'); bind(g.GetPrim(),'Fur')
HIP=np.array([.004,-.0175]); V1=np.array([-.0358,-.022]); V2=np.array([0,-.042])
def ik(tx,tz,foot=0):
    l1,l2=np.hypot(*V1),np.hypot(*V2); d=math.hypot(tx,tz); d=min(d,(l1+l2)*.995); base=math.atan2(tx,-tz); c=math.acos((l1*l1+d*d-l2*l2)/(2*l1*d)); th=base-c; kx,kz=l1*math.sin(th),-l1*math.cos(th); tx,tz=d*math.sin(base),-d*math.cos(base); t2=math.atan2(tx-kx,-(tz-kz)); r1=math.atan2(V1[0],-V1[1]); a1=th-r1; a2=t2-a1; return a1,a2,-(a1+a2)+foot
def run(ph,pitch,head=(0,0,0),lean=0):
    o={}
    for s,f in(('left',ph),('right',ph+math.pi)):
        fx=.036*math.cos(f); lift=max(0,math.sin(f))*.030; a=ik(fx+.004,-.070+lift); o.update({s+'_hip_pitch':a[0],s+'_knee':a[1],s+'_ankle':a[2]+pitch+(-.45*max(0,math.sin(f)) )})
    o.update(neck_pitch=-.28,head_pitch=.28+pitch*.8+head[0],head_yaw=head[1],head_roll=head[2]); return o
def soles(path):
    c=UsdGeom.BBoxCache(0,['default','render'],False); return min(c.ComputeWorldBound(p).ComputeAlignedRange().GetMin()[2] for p in Usd.PrimRange(S.GetPrimAtPath(path)) if p.IsA(UsdGeom.Mesh) and p.GetName() in('sole_left','sole_right') and p.GetParent().GetName()==p.GetName())
spec=[('teal','ant','Red',.3,(0,.18,.10)),('purple','ant','Cream',2.2,(.05,-.12,-.08)),('green','ant','Red',3.6,(-.08,.25,.12)),('navy','ant','Gold',5.2,(0,-.22,-.12)),('yellow','lead','Green',1.0,(-.02,-.22,.06))]
import json
RIG={}
def rig(path,color,outfit,knit):
    tr,body=duck(path,Gf.Matrix4d(1),{},color,outfit,knit); c=UsdGeom.XformCache(); RIG[path]=dict(trunk=[list(q) for q in c.GetLocalToWorldTransform(tr)],body={n:[str(q.GetPath()),[list(w) for w in UsdGeom.Xformable(q).GetLocalTransformation()]] for n,q in body.items()})
for k,(c,o,kn,ph,hd) in enumerate(spec): rig('/World/Duck%d'%k,c,o,kn)
rig('/World/Santa','white','santa','Green'); json.dump(RIG,open(R+r'\rig.json','w'))
OLD='''
for k,((c,o,kn,ph,hd),(x,y)) in enumerate(zip(spec,PX)):
    p='/World/Duck%d'%k; pit=.13; M=lambda z:trs((x,y,z),rz=[2,-3,3,-2,0][k],ry=math.degrees(pit)); duck(p,M(.2),run(ph,pit,hd),c,o,kn); z=.2-soles(p)+float(H(x,y))-.005; UsdGeom.Xformable(S.GetPrimAtPath(p)).GetOrderedXformOps()[0].Set(M(z)); trunk.append((p,M(z))); print(p,'trunk z',round(z,4),flush=True)
SZ=float(H(0,0,False))-.004; prop('/World/Sleigh','sleigh',trs((0,0,SZ),ry=-1.5))
a=ik(.066,-.030,.55); sit={}
for s in('left','right'): sit.update({s+'_hip_pitch':a[0],s+'_knee':a[1],s+'_ankle':a[2],s+'_hip_yaw':.18 if s=='left' else -.18})
sit.update(neck_pitch=-.12,head_pitch=.10,head_yaw=-.28,head_roll=.10); MS=trs((.055,0,SZ+.176),ry=-7); duck('/World/Santa',MS,sit,'white','santa','Green')
'''
SZ=0.; xf('/World/Team'); prop('/World/Sleigh','sleigh',Gf.Matrix4d(1))
def line(a,b,sag,n=24): t=np.linspace(0,1,n)[:,None]; q=np.array(a)*(1-t)+np.array(b)*t; q[:,2]-=sag*4*(t*(1-t))[:,0]; return q   # line3
# ---------- presents: same list and order as the physics
col=['PaperRed','PaperGreen','PaperWhite','PaperBlue','PaperGold']; rib=['Gold','Gold','SleighRed','Gold','SleighRed']
for k,(g,c) in enumerate(zip([5,0,2,1,3,4,0,4,4,3,1,4],[0,3,1,4,0,2,1,4,0,3,2,1])): prop('/World/Gift%d'%k,'gift%d'%g,Gf.Matrix4d(1),{'Paper':col[c],'Ribbon':rib[c]})
# ---------- trackside
for k,(x,y,rz,ry) in enumerate([(.28,.46,200,4),(.98,.47,170,-5),(1.68,.44,215,6),(-1.45,.47,150,-4),(-2.15,.45,190,5),(2.4,.46,160,-4)]): prop('/World/Cane%d'%k,'cane',trs((x,y,float(H(x,y))),rz,.95,ry))
def lamp(path,x,y,h,s,rz,I):
    z=float(H(x,y))-.012; xf(path,trs((x,y,z),rz,s)); g=UsdGeom.Xform.Define(S,path+'/g'); g.AddScaleOp().Set(Gf.Vec3f(.01)); g.GetPrim().GetReferences().AddReference(u(A+r'\nv\Assets\ArchVis\Residential\Decor\CandleHolders\BronzeLantern.usd')); xf(path+'/fl',trs((0,0,.137),s=1)); f=sph('Flame',14)(path+'/fl/f'); UsdGeom.Xformable(S.GetPrimAtPath(path+'/fl/f')).AddScaleOp().Set(Gf.Vec3f(.006,.006,.016)); l=UsdLux.SphereLight.Define(S,path+'/fl/L'); l.CreateRadiusAttr(.012); l.CreateIntensityAttr(I); l.CreateColorAttr(Gf.Vec3f(1,.50,.17)); l.AddTranslateOp().Set(V3(0,0,.03))
lamp('/World/Lamp0',.58,.43,0,.75,15,160000); lamp('/World/Lamp1',-1.12,.52,0,.8,40,160000); lamp('/World/Lamp2',-.62,-.70,0,.62,-20,90000)
# ---------- trees: NVIDIA Colorado Spruce + Douglas Fir with snow on the boughs
def treeasset(name):
    f=R+'\\tree_'+name+'.usdc'
    if os.path.exists(f): os.remove(f)
    t=Usd.Stage.CreateNew(f); UsdGeom.SetStageUpAxis(t,'Z'); UsdGeom.SetStageMetersPerUnit(t,1); r=UsdGeom.Xform.Define(t,'/Tree'); t.SetDefaultPrim(r.GetPrim()); g=UsdGeom.Xform.Define(t,'/Tree/g'); g.AddScaleOp().Set(Gf.Vec3f(.01)); g.GetPrim().GetReferences().AddReference(u(TREES+'\\'+name+'.usd')); src=Usd.Stage.Open(TREES+'\\'+name+'.usd'); B=[]
    for p in src.Traverse():
        if p.IsA(UsdGeom.PointInstancer):
            I=UsdGeom.PointInstancer(p); pr=src.GetPrimAtPath(I.GetPrototypesRel().GetTargets()[0]); v=np.array(UsdGeom.Mesh(pr).GetPointsAttr().Get())
            if len(v)<3000: continue
            v=v[rng.choice(len(v),min(len(v),5000),False)]; pm=np.array(UsdGeom.Xformable(pr).GetLocalTransformation());
            for M in I.ComputeInstanceTransformsAtTime(0,0,UsdGeom.PointInstancer.ExcludeProtoXform):
                m=pm@np.array(M); w=(np.c_[v,np.ones(len(v))]@m)[:,:3]; c=np.floor(w[:,:2]/4.2).astype(int); o=np.lexsort((-w[:,2],c[:,1],c[:,0])); c=c[o]; w=w[o]; k=np.r_[True,np.any(c[1:]!=c[:-1],axis=1)]; w=w[k]; B.append(w[rng.random(len(w))<.75])
    trunks=[str(p.GetPath()).replace('/Root','/Tree/g',1) for p in src.Traverse() if p.IsA(UsdGeom.Mesh) and p.GetName().endswith('_trunk')]+[str(p.GetPath()).replace('/Root','/Tree/g',1) for p in src.Traverse() if p.IsA(UsdGeom.Mesh) and len(UsdGeom.Mesh(p).GetPointsAttr().Get())<700]
    B=np.concatenate(B)*.01; print(name,'snow blobs',len(B),flush=True); global S; keep=S; S=t
    UsdGeom.Scope.Define(t,'/Tree/Looks'); m=UsdShade.Material.Define(t,'/Tree/Looks/Sn'); s=UsdShade.Shader.Define(t,'/Tree/Looks/Sn/S'); s.SetSourceAsset('OmniPBR.mdl','mdl'); s.SetSourceAssetSubIdentifier('OmniPBR','mdl'); s.CreateInput('diffuse_color_constant',F.Color3f).Set(Gf.Vec3f(.84,.89,.96)); s.CreateInput('reflection_roughness_constant',F.Float).Set(.75); m.CreateSurfaceOutput('mdl').ConnectToSource(s.CreateOutput('out',F.Token)); MAT['Sn']=m
    m=UsdShade.Material.Define(t,'/Tree/Looks/Bk'); s=UsdShade.Shader.Define(t,'/Tree/Looks/Bk/S'); s.SetSourceAsset('OmniPBR.mdl','mdl'); s.SetSourceAssetSubIdentifier('OmniPBR','mdl'); s.CreateInput('diffuse_color_constant',F.Color3f).Set(Gf.Vec3f(.075,.045,.03)); s.CreateInput('reflection_roughness_constant',F.Float).Set(.9); m.CreateSurfaceOutput('mdl').ConnectToSource(s.CreateOutput('out',F.Token)); MAT['Bk']=m
    for q in trunks: bind(t.GetPrimAtPath(q),'Bk')
    sc=rng.uniform(.013,.030,len(B)); inst('/Tree/snow',[sph('Sn',8,.15)],B+np.array([0,0,.004]),np.zeros(len(B)),np.c_[sc,sc,sc*.55]); S=keep; t.GetRootLayer().Save(); return f
TA=[treeasset('Colorado_Spruce'),treeasset('Douglas_Fir')]
def tree(k,a,x,y,s,rz): xf('/World/Tree%d'%k,trs((x,y,float(H(x,y,False))-.05),rz,s)); g=UsdGeom.Xform.Define(S,'/World/Tree%d/g'%k); g.GetPrim().GetReferences().AddReference(u(TA[a])); g.GetPrim().SetInstanceable(True)
near=[(0,-1.1,2.5,.36,20),(0,-2.9,1.5,.42,120),(1,-.1,3.4,.36,60),(0,.95,3.3,.34,200),(1,-2.5,3.2,.50,10),(0,-3.8,3.6,.75,250),(1,-4.3,.6,.55,90),(0,-.9,5.,.75,170),(1,.9,5.6,.65,300),(1,1.75,3.1,.40,40),(0,2.75,2.7,.46,140),(1,3.7,2.1,.50,220),(0,2.1,5.0,.70,80),(1,3.5,4.4,.75,10),(0,4.9,3.2,.80,190),(1,5.6,1.4,.75,90),(0,-5.4,2.2,.8,30)]
k=0
for a,x,y,s,rz in near: tree(k,a,x,y,s,rz); k+=1
d0=np.array([-.75,.66]); cab=np.array([1.95,-1.15])+d0*17+np.array([.66,.75])*1.0
while k<150:
    r=rng.uniform(7.5,48); th=math.atan2(.66,-.75)+rng.uniform(-1.9,.8); x,y=1.95+r*math.cos(th),-1.15+r*math.sin(th)
    if np.hypot(x-cab[0],y-cab[1])<5 or (r<np.hypot(*(cab-[1.95,-1.15])) and abs(math.atan2(y+1.15,x-1.95)-math.atan2(cab[1]+1.15,cab[0]-1.95))<.16): continue
    tree(k,int(rng.random()<.5),x,y,rng.uniform(.8,1.7),rng.uniform(0,360)); k+=1
prop('/World/Cabin','cabin',trs((cab[0],cab[1],float(H(cab[0],cab[1],False))-.1),-35)); l=UsdLux.SphereLight.Define(S,'/World/CabinGlow'); l.CreateRadiusAttr(.3); l.CreateIntensityAttr(60000); l.CreateColorAttr(Gf.Vec3f(1,.5,.18)); l.AddTranslateOp().Set(V3(cab[0]+2.6,cab[1]-2.6,1.6+float(H(cab[0],cab[1],False))))
# fairy lights wound round three near trees
for q,(ti,h,rb,tn) in enumerate(((0,1.38,.60,8),(1,1.6,.70,8),(3,1.3,.56,8))):
    a,x,y,s,_=near[ti]; z0=float(H(x,y,False)); t=np.linspace(.04,.96,900); R0=rb*(1-t)**.85+.02; an=t*tn*2*math.pi; C=np.c_[x+R0*np.cos(an),y+R0*np.sin(an),z0+.12+t*(h-.12)+.012*np.sin(an*9)]; tube('/World/Wire%d'%q,C,.0018,'Wire',6); L0=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C,axis=0),axis=1))]; e=np.arange(.02,L0[-1],.075); B=np.c_[[np.interp(e,L0,C[:,i]) for i in range(3)]].T; inst('/World/Bulbs%d'%q,[sph('Bulb'+c,12) for c in('Red','Gold','Green','Gold','Blue')],B,np.arange(len(B))%5,np.full(len(B),.0085))
    l=UsdLux.SphereLight.Define(S,'/World/TreeGlow%d'%q); l.CreateRadiusAttr(.18); l.CreateIntensityAttr(700); l.CreateColorAttr(Gf.Vec3f(1,.55,.25)); l.AddTranslateOp().Set(V3(x+.5,y-.6,z0+.5))
exec(open(R+r'\rack.py').read()); v_star,f_star=v,f; exec(open(R+r'\xmas.py').read()); exec(open(R+r'\more.py').read())
OLD2='''
# ---------- snow in the air
n=5200; cam=np.array([1.95,-1.22,.30]); r=rng.uniform(.25,1,n)**.5*6; th=math.atan2(.66,-.75)+rng.uniform(-.6,.6,n); pos=np.c_[cam[0]+r*np.cos(th),cam[1]+r*np.sin(th),rng.uniform(0,2.6,n)]; inst('/World/Falling',[sph('Snowflake',12,.1)],pos,np.zeros(n),rng.uniform(.0007,.0019,n))
Q=[]
for (x,y) in PX:
    for s in(-1,1): m=170; v=rng.normal(size=(m,3))*[.045,.018,.018]; v[:,2]=np.abs(v[:,2])*(1+np.clip(-v[:,0],0,1)*14); Q.append(v+[x-.085,y+s*.05,float(H(x,y))+.002])
for s in(-1,1): m=1500; t=rng.random(m)**1.3; Q.append(np.c_[.30-t*.85,s*(.1+np.abs(rng.normal(size=m))*(.012+.085*t)),SZ+.004+np.abs(rng.normal(size=m))*(.008+.055*np.sin(np.clip(t,0,1)*2.6))])
Q=np.concatenate(Q); inst('/World/Spray',[sph('SnowPlain',12,.15)],Q,np.zeros(len(Q)),rng.random(len(Q))**3*.0034+.0005)
'''
# ---------- light + camera
d=UsdLux.DomeLight.Define(S,'/World/Sky'); d.CreateTextureFileAttr(u(T+r'\night.hdr')); d.CreateTextureFormatAttr('latlong'); d.CreateIntensityAttr(2300)
def rect(n,pos,tgt,w,h,I,c):
    l=UsdLux.RectLight.Define(S,'/World/'+n); l.CreateWidthAttr(w); l.CreateHeightAttr(h); l.CreateIntensityAttr(I); l.CreateColorAttr(Gf.Vec3f(*c)); l.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(V3(*pos),V3(*tgt),V3(0,0,1)).GetInverse())
rect('Key',(2.9,-.2,1.5),(.7,0,.12),.9,.9,15000,(1,.78,.55)); rect('Rim',(-.9,1.9,1.7),(.5,0,.15),1.4,.7,17000,(.50,.67,1)); rect('Fill',(.2,-2.6,1.1),(.5,0,.12),1.6,1.,2600,(.66,.78,1))
def cam_(n,e,t,f,fs):
    c=UsdGeom.Camera.Define(S,'/World/'+n); c.CreateHorizontalApertureAttr(36.); c.CreateVerticalApertureAttr(20.25); c.CreateFocalLengthAttr(float(f)); c.CreateClippingRangeAttr(Gf.Vec2f(.02,400)); c.CreateFStopAttr(float(fs)*100); c.CreateFocusDistanceAttr(float(np.linalg.norm(np.array(e)-t[1]))); c.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(V3(*e),V3(*t[0]),V3(0,0,1)).GetInverse())
cam_('Hero',(2.02,-1.22,.30),((.52,.06,.175),np.array([.95,-.05,.18])),38,5.6); cam_('Side',(.55,-2.1,.35),((.5,0,.17),np.array([.5,0,.15])),42,8); cam_('CamSanta',(.75,-.62,.36),((-.03,0,.24),np.array([.08,0,.28])),40,8); cam_('Lead',(1.95,-.42,.17),((1.2,0,.16),np.array([1.3,0,.17])),45,8)
# the renderer tints anything below z=0, so the whole set is lifted clear of it
UsdGeom.XformCommonAPI(S.GetPrimAtPath('/World')).SetTranslate(V3(0,0,.6)); print('lift',S.GetPrimAtPath('/World').GetTypeName(),flush=True)
S.GetRootLayer().Save(); print('SCENE OK',os.path.getsize(out)//2**20,'MB',flush=True)
