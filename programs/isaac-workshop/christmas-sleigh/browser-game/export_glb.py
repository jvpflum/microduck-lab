"""Christmas sleigh scene (USD) -> web GLB + gait.json + textures. Works on a relinked COPY of scene.usdc.
usage: export_glb.py <dir holding work.usdc and src/> <web dir>"""
import sys,os,json,struct,math,collections
import numpy as np, fast_simplification as fs
from PIL import Image
from pxr import Usd,UsdGeom,UsdShade,Gf
D,OUT=sys.argv[1],sys.argv[2]; SRC=D+'/src'
S=Usd.Stage.Open(D+'/work.usdc'); XC=UsdGeom.XformCache(); P=S.GetPrimAtPath
W=lambda p:np.array(XC.GetLocalToWorldTransform(p))          # row-vector convention
RIG=json.load(open(SRC+'/rig.json'))
# ---------------- glTF writer
G=dict(asset=dict(version='2.0',generator='microduck sleigh export'),scene=0,scenes=[dict(nodes=[0])],nodes=[dict(name='zup',rotation=[-math.sqrt(.5),0,0,math.sqrt(.5)],children=[])],meshes=[],materials=[],accessors=[],bufferViews=[],buffers=[],extensionsUsed=['KHR_mesh_quantization','KHR_materials_emissive_strength','KHR_materials_clearcoat'],extensionsRequired=['KHR_mesh_quantization']); BIN=bytearray()
def acc(a,ctype,typ,target,norm=False,mm=False):
    while len(BIN)%4: BIN.append(0)
    o=len(BIN); BIN.extend(a.tobytes()); bv=dict(buffer=0,byteOffset=o,byteLength=a.nbytes,target=target)
    if target==34962: bv['byteStride']=a.strides[0]
    G['bufferViews'].append(bv); d=dict(bufferView=len(G['bufferViews'])-1,componentType=ctype,count=len(a),type=typ)
    if norm: d['normalized']=True
    if mm: d['min'],d['max']=a.min(0).tolist(),a.max(0).tolist()
    G['accessors'].append(d); return len(G['accessors'])-1
MID={}
def material(n):
    if n in MID: return MID[n]
    s=P('/World/Looks/%s/S'%n); g=lambda k,d:(UsdShade.Shader(s).GetInput(k).Get() if s and UsdShade.Shader(s).GetInput(k) and UsdShade.Shader(s).GetInput(k).Get() is not None else d)
    if s: c=[float(x) for x in g('diffuse_color_constant',(1,1,1))]; r=float(g('reflection_roughness_constant',.5)); me=float(g('metallic_constant',0)); e=[float(x) for x in g('emissive_color',(0,0,0))]; ei=float(g('emissive_intensity',0)); cc=bool(g('enable_clearcoat',False)); t=g('diffuse_tint',None); c=[float(x) for x in t] if t else c
    else: c,r,me,e,ei,cc=RAW.get(n,[.2,.2,.21]),.45,0.,[0,0,0],0,False
    m=dict(name=n,pbrMetallicRoughness=dict(baseColorFactor=[min(1,x) for x in c]+[1],roughnessFactor=r,metallicFactor=me),extensions={})
    if ei: m['emissiveFactor']=e; m['extensions']['KHR_materials_emissive_strength']=dict(emissiveStrength=min(6,max(1.2,ei/900)))
    if cc: m['extensions']['KHR_materials_clearcoat']=dict(clearcoatFactor=.8,clearcoatRoughnessFactor=.1)
    if not m['extensions']: del m['extensions']
    G['materials'].append(m); MID[n]=len(G['materials'])-1; return MID[n]
RAW={}
for p in Usd.PrimRange(P('/World/Duck0')):          # the robot's own (non OmniPBR) materials
    if p.IsA(UsdShade.Shader):
        for k in('diffuseColor','diffuse_color_constant'):
            i=UsdShade.Shader(p).GetInput(k)
            if i and i.Get() is not None: RAW[p.GetParent().GetName()]=[float(x) for x in i.Get()]
# ---------------- geometry
def weld(v,f):
    k=np.round(v*2e5).astype(np.int64); _,i,inv=np.unique(k,axis=0,return_index=True,return_inverse=True); f=inv.ravel()[f]; f=f[(f[:,0]!=f[:,1])&(f[:,1]!=f[:,2])&(f[:,0]!=f[:,2])]; return v[i],f,i
def simplify(v,f,n):
    if len(f)<=n*1.15: return v,f
    g=lambda v,f:[np.asarray(q,t) for q,t in zip(fs.simplify(v.astype(np.float32),f.astype(np.int32),target_count=int(n)),(float,int))]
    a,b=g(v,f); size=np.ptp(v,axis=0).max(); c=size/90
    while len(b)>n*1.3 and c<size/14:        # CAD parts full of holes stall: merge close points, then try again
        k=np.round(v/c).astype(np.int64); _,inv=np.unique(k,axis=0,return_inverse=True); inv=inv.ravel(); m=np.bincount(inv); q=np.stack([np.bincount(inv,v[:,i])/m for i in range(3)],1); h=inv[f]; h=h[(h[:,0]!=h[:,1])&(h[:,1]!=h[:,2])&(h[:,0]!=h[:,2])]; _,i=np.unique(np.sort(h,1),axis=0,return_index=True); h=h[i]
        if not len(h): break
        a2,b2=g(q,h) if len(h)>n else (q,h)
        if len(b2)<len(b): a,b=a2,b2
        c*=1.3
    return a,b
def crease(v,f,deg=42):      # corner normals, smoothed only across shallow edges
    e=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]); ar=np.linalg.norm(e,axis=1); ok=ar>1e-14; f,e,ar=f[ok],e[ok],ar[ok]; u=e/ar[:,None]
    cv=f.ravel(); cf=np.repeat(np.arange(len(f)),3); o=np.argsort(cv,kind='stable'); sv=cv[o]; sf=cf[o]; st=np.r_[0,np.flatnonzero(np.diff(sv))+1]; cnt=np.diff(np.r_[st,len(sv)]); N=np.zeros((len(cv),3)); co=math.cos(math.radians(deg))
    for d in np.unique(cnt):     # vertices of equal valence together
        b=st[cnt==d][:,None]+np.arange(d)
        for q in range(0,len(b),max(1,400000//(d*d))):
            bb=b[q:q+max(1,400000//(d*d))]; F=sf[bb]; U=u[F]; w=(np.einsum('aic,ajc->aij',U,U)>co); N[o[bb]]=np.einsum('aij,ajc->aic',w.astype(float),e[F])
    N/=np.linalg.norm(N,axis=1)[:,None]+1e-20; return f,N.reshape(-1,3,3)
FLIP=[]; FACE=[None]
def tris(p):
    m=UsdGeom.Mesh(p); v=np.array(m.GetPointsAttr().Get(),float); c=np.array(m.GetFaceVertexCountsAttr().Get()); x=np.array(m.GetFaceVertexIndicesAttr().Get()); st=np.r_[0,np.cumsum(c)[:-1]]; T=[];C=[];Q=[]
    for n in np.unique(c):
        b=st[c==n]
        for k in range(1,n-1): cc=np.stack([b,b+k,b+k+1],1); T.append(x[cc]); C.append(cc); Q.append(np.flatnonzero(c==n))
    f=np.concatenate(T); co=np.concatenate(C); FACE[0]=np.concatenate(Q)
    if m.GetOrientationAttr().Get()=='leftHanded': f=f[:,::-1]; co=co[:,::-1]
    N=m.GetNormalsAttr().Get()          # some sculpted meshes are wound inside out and rely on stored normals
    if N is not None and len(N) in(len(v),len(x)):
        N=np.array(N,float); n=(N[f] if len(N)==len(v) else N[co]).sum(1); g=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])
        if (n*g).sum()<0: f=f[:,::-1]; co=co[:,::-1]; FLIP.append(p.GetName())
    return v,f,co
def mname(p): m=UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0]; return m.GetPath().name if m else 'Dark'
UVSCALE=dict(Paper=17,Ginger=7,Knit=26,KnitP=26)
def uvs(v,f,N,n):
    b='Paper' if n.startswith('Paper') else 'Knit' if n.startswith('Knit') else n
    if b not in UVSCALE: return None
    q=v[f]; g=np.abs(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])).argmax(1); ax=np.array([[1,2],[0,2],[0,1]])[g]; return np.take_along_axis(q,ax[:,None,:].repeat(3,1),2)*UVSCALE[b]
def ico():
    a=np.linspace(0,math.pi,6); v=[(0,0,1)]+[(math.sin(x)*math.cos(y),math.sin(x)*math.sin(y),math.cos(x)) for x in a[1:-1] for y in np.arange(8)*math.pi/4]+[(0,0,-1)]; f=[(0,1+j,1+(j+1)%8) for j in range(8)]+[t for i in range(3) for j in range(8) for t in((1+i*8+j,9+i*8+j,9+i*8+(j+1)%8),(1+i*8+j,9+i*8+(j+1)%8,1+i*8+(j+1)%8))]+[(33,25+(j+1)%8,25+j) for j in range(8)]; return np.array(v,float),np.array(f)
BALL=ico()
class Bag(dict):
    def add(z,n,v,f,N=None,uv=None,col=None,deg=42):
        if not len(f): return
        if N is None: f,N=crease(v,f,deg)
        if uv is None: uv=uvs(v,f,N,n)
        z.setdefault(n,[]).append((v[f].reshape(-1,3),N.reshape(-1,3),None if uv is None else uv.reshape(-1,2),None if col is None else col[f].reshape(-1,3)))
def emit(bag,name):
    pr=[]; nt=0
    for n,L in bag.items():
        v=np.concatenate([l[0] for l in L]).astype(np.float32); N=np.round(np.concatenate([l[1] for l in L])*127).astype(np.int8); cols=[v,N.astype(np.float32)]; uv=col=None
        if L[0][2] is not None: uv=np.concatenate([l[2] for l in L]).astype(np.float32); cols.append(uv)
        if L[0][3] is not None: col=np.concatenate([l[3] for l in L]); cols.append(col.astype(np.float32))
        A=np.round(np.concatenate(cols,1)*np.r_[[2e5]*3,np.ones(sum(c.shape[1] for c in cols)-3)]*(1 if uv is None else 1),3); _,i,inv=np.unique(A,axis=0,return_index=True,return_inverse=True); inv=inv.ravel(); nt+=len(inv)//3
        at=dict(POSITION=acc(v[i],5126,'VEC3',34962,mm=True),NORMAL=acc(np.c_[N[i],np.zeros(len(i),np.int8)].astype(np.int8),5120,'VEC3',34962,True))
        if uv is not None: at['TEXCOORD_0']=acc(uv[i],5126,'VEC2',34962)
        if col is not None: at['COLOR_0']=acc(np.c_[np.clip(col[i]*255,0,255),np.full(len(i),255)].astype(np.uint8),5121,'VEC4',34962,True)
        pr.append(dict(attributes=at,indices=acc(inv.astype(np.uint16 if len(i)<65535 else np.uint32),5123 if len(i)<65535 else 5125,'SCALAR',34963),material=material(n)))
    G['meshes'].append(dict(name=name,primitives=pr)); return len(G['meshes'])-1,nt
def quat(M):
    q=Gf.Matrix4d(*M.tolist()).RemoveScaleShear().ExtractRotationQuat(); i=q.GetImaginary(); return [float(i[0]),float(i[1]),float(i[2]),float(q.GetReal())]
def node(name,parent,M=None,bag=None):
    d=dict(name=name); nt=0
    if M is not None: d['translation']=[float(x) for x in M[3,:3]]; d['rotation']=quat(M); s=np.linalg.norm(M[:3,:3],axis=1); d.update({} if np.allclose(s,1,atol=1e-4) else dict(scale=s.tolist()))
    if bag: d['mesh'],nt=emit(bag,name)
    G['nodes'].append(d); i=len(G['nodes'])-1; G['nodes'][parent].setdefault('children',[]).append(i); return i,nt
TEXT={}
def collect(root,anim,keep,skip,origin=None):
    """meshes under root, bucketed by nearest animated ancestor; returns {path:(bag,world matrix)}"""
    R={str(root.GetPath()):Bag()}; R.update({a:Bag() for a in anim})
    for p in Usd.PrimRange(root,Usd.TraverseInstanceProxies()):
        pa=str(p.GetPath())
        if '/P/' in pa or UsdGeom.Imageable(p) and UsdGeom.Imageable(p).ComputePurpose()=='guide' or skip(pa): continue
        own=max((a for a in R if pa==a or pa.startswith(a+'/')),key=len); inv=np.linalg.inv(W(P(own)))
        M=W(p)@inv
        if p.IsA(UsdGeom.PointInstancer):
            I=UsdGeom.PointInstancer(p); pos=np.array(I.GetPositionsAttr().Get(),float); idx=np.array(I.GetProtoIndicesAttr().Get()); sc=np.array(I.GetScalesAttr().Get(),float); pt=[P(t) for t in I.GetPrototypesRel().GetTargets()]
            for k,q in enumerate(pt):
                n=mname(q); i=np.flatnonzero(idx==k)
                if not len(i): continue
                v0,f0=BALL
                if n.startswith('Gum'): v0,f0,_=tris(q); v0,f0,_=weld(v0,f0); v0,f0=simplify(v0,f0,120)
                N0=v0/np.linalg.norm(v0,axis=1)[:,None]; v=(pos[i][:,None]+v0[None]*sc[i][:,None]).reshape(-1,3); f=(f0[None]+np.arange(len(i))[:,None,None]*len(v0)).reshape(-1,3); Nn=np.tile(N0,(len(i),1))@M[:3,:3]; Nn/=np.linalg.norm(Nn,axis=1)[:,None]
                v=v@M[:3,:3]+M[3,:3]; R[own].add(n,v,f,N=Nn[f])
        elif p.IsA(UsdGeom.Mesh):
            v,f,co=tris(p); n=mname(p)
            v=v@M[:3,:3]+M[3,:3]
            if np.linalg.det(M[:3,:3])<0: f=f[:,::-1]; co=co[:,::-1]
            if n=='RackFace' : st=np.array(UsdGeom.PrimvarsAPI(p).GetPrimvar('st').Get(),float); ff,N=crease(v,f); R[own].add(n,v,ff,N=N,uv=st[ff]*[1,-1]+[0,1]); continue
            if n.startswith('Coat_'):
                st=np.array(UsdGeom.PrimvarsAPI(p).GetPrimvar('st').Get(),float); im=TEXT.setdefault(n,np.asarray(Image.open(SRC+'/dogs/%s.png'%n.lower()).convert('RGB'),float)/255); h,w=im.shape[:2]; c=im[np.clip(((1-st[:,1])*h).astype(int),0,h-1),np.clip((st[:,0]*w).astype(int),0,w-1)]**2.2
                from scipy.spatial import cKDTree
                a,b=simplify(*weld(v,f)[:2],keep(pa,len(f))); _,j=cKDTree(v).query(a,k=6); R[own].add('Coat',a,b,col=c[j].mean(1),deg=80); continue
            if '/inlay' in pa: v=v*[1,1.014,1]                 # keep the lettering proud of the simplified panel
            sets=UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Mesh(p)); face=FACE[0]; todo=[(n,f)]
            if sets:                                          # one mesh, several materials (the candy canes)
                todo=[(mname(q.GetPrim()),f[np.isin(face,np.array(q.GetIndicesAttr().Get()))]) for q in sets]
            tot=keep(pa,len(f))
            for n,g in todo:
                if len(g): a,b,_=weld(v,g); a,b=simplify(a,b,max(8,tot*len(g)//len(f))); R[own].add(n,a,b)
    return {a:(b,W(P(a))) for a,b in R.items()}
def group(name,path,anim=(),keep=lambda p,n:n,skip=lambda p:False,extra=None,place=True):
    root=P(path); B=collect(root,[path+'/'+a for a in anim],keep,skip); top=B[path][1]; M=np.array(UsdGeom.Xformable(root).GetLocalTransformation())
    if extra: extra(B[path][0])
    r,t=node(name,0,M if place else np.eye(4),B[path][0]); tot=t; ids={path:r}
    for a in sorted((path+'/'+x for x in anim),key=len):
        par=max((q for q in ids if a.startswith(q+'/')),key=len); i,t=node(name+':'+a[len(path)+1:].replace('/','_'),ids[par],B[a][1]@np.linalg.inv(B[par][1]),B[a][0]); ids[a]=i; tot+=t
    print('%-10s tris %6d  glb %.2f MB'%(name,tot,len(BIN)/1e6),flush=True)
def blob(c,r,n=1,seed=0,sq=(1,1,1)):     # lumpy fluffy ball, stands in for hair curves
    v,f=BALL; v=v.copy(); v*=1+.06*np.sin(v*5+seed).sum(1)[:,None]; return np.array(c)+v*r*np.array(sq),f
def fluff(bag,M):                          # hat brim and pom-pom
    a=np.arange(28)*2*math.pi/28; b=np.arange(8)*math.pi/4; rr=.0125*(1+.10*np.sin(a*9)[:,None]*np.cos(b*3)); v=np.stack([(.038+rr*np.cos(b))*np.cos(a)[:,None],(.037+rr*np.cos(b))*np.sin(a)[:,None],.002+rr*np.sin(b)],-1).reshape(-1,3); f=[t for i in range(28) for j in range(8) for t in((i*8+j,(i+1)%28*8+j,(i+1)%28*8+(j+1)%8),(i*8+j,(i+1)%28*8+(j+1)%8,i*8+(j+1)%8))]; f=np.array(f)
    for v_,f_ in((v,f),blob((-.080,.024,.034),.0165)): bag.add('Fur',v_@M[:3,:3]+M[3,:3],f_,deg=80)
def hatfluff(root,hat,own=None):
    M=W(P(hat))@np.linalg.inv(W(P(own or root))); return lambda b:fluff(b,M)
# ---------------- the robot: one shared body, recoloured in the game
DROP=('seeed_bearing','raspberry','rpi_robot','banana','speaker','np_f970','trunk_base/trunk_base','bearing_roll/bearing_roll','power_support')
def dk(p,n):
    l=p.rsplit('/',1)[-1]
    if l.startswith(('top_head','left_shell','right_shell','bottom_head')): return 1500
    if l.startswith(('foot','hip_l','upper_leg_l','upper_leg_r','jaw','soft_mouth','face')): return 620
    if l.startswith(('antler','beam','tine','ear','loop','tail')): return min(n,160)
    if l.startswith('fringe'): return 12
    if l.startswith(('bell','ring','strap','band')): return min(n,70)
    if l in('s',): return 200
    return min(n,260)
def duck(name,path,bits):
    r=RIG[path]; tr=path+'/R/Geometry/trunk_base'; bod={n:q[0] for n,q in r['body'].items()}; inv={v:k for k,v in bod.items()}
    sk=lambda p:any(q in p[len(tr):] if '/' not in q else q in p for q in DROP) or (bits==('hat',) and '/harness/' in p) or '/fur' in p
    B=collect(P(tr),list(bod.values()),dk,sk)
    if 'hat' in bits: h=bod['head_roll']; fluff(B[h][0],W(P(h+'/hat'))@np.linalg.inv(W(P(h))))
    i,t=node(name,0,np.eye(4),B[tr][0]); ids={tr:i}; tot=t
    for a in sorted(bod.values(),key=len):
        par=max((q for q in ids if a.startswith(q+'/')),key=len); L=B[a][1]@np.linalg.inv(B[par][1]); j,_=node(name+':L_'+inv[a],ids[par],L); k,t=node(name+':'+inv[a],j,np.eye(4),B[a][0]); ids[a]=k; tot+=t
    print('%-10s tris %6d  glb %.2f MB'%(name,tot,len(BIN)/1e6),flush=True)
duck('duck','/World/Duck4',('lead',)); duck('santa','/World/Santa',('hat',))
cap=lambda m:(lambda p,n:min(n,m)); frac=lambda q,lo=40:(lambda p,n:max(lo,int(n*q)))
def sk_(p,n): l=p.rsplit('/',1)[-1]; return n if l.startswith('inlay') else 5000 if l.startswith('side') else 900 if l.startswith(('runner','inset','trim')) else min(n,160) if l.startswith(('strut','scroll','cross')) else 500
wire=lambda p:p.endswith('_w') or '/w_' in p
group('sleigh','/World/Sleigh',keep=sk_,skip=wire,place=False)
for k,g in enumerate((1,3,2,4,5,0)): group('gift%d'%k,'/World/Gift%d'%g,keep=cap(90),place=False)
group('cane','/World/Cane0',keep=cap(2600)); group('cabin','/World/Cabin')
group('rack','/World/Rack',keep=lambda p,n:min(n,700),skip=lambda p:wire(p) or p.endswith(('/wreath','/wr0')),extra=lambda b:(lambda a,c:b.add('Needle',np.stack([(.088+.021*(1+.35*np.sin(a*23)[:,None]*np.cos(c*2))*np.cos(c))*np.cos(a)[:,None],-.030+.019*np.sin(c)[None]*np.ones((len(a),1)),(.088+.021*np.cos(c))*np.sin(a)[:,None]+(.055+7.15*.04445)],-1).reshape(-1,3),np.array([t for i in range(len(a)) for j in range(len(c)) for t in((i*len(c)+j,i*len(c)+(j+1)%len(c),(i+1)%len(a)*len(c)+(j+1)%len(c)),(i*len(c)+j,(i+1)%len(a)*len(c)+(j+1)%len(c),(i+1)%len(a)*len(c)+j))]),deg=70))(np.arange(48)*2*math.pi/48,np.arange(8)*math.pi/4))
group('snowman','/World/Snowman',keep=cap(900),skip=lambda p:'/fur' in p,extra=hatfluff('/World/Snowman','/World/Snowman/hat'))
group('nut','/World/Nut0',keep=cap(420)); group('ginger','/World/Ginger',keep=cap(700))
group('peng','/World/Peng0',anim=('a0','a2'),keep=cap(420),skip=lambda p:'/fur' in p,extra=hatfluff('/World/Peng0','/World/Peng0/hat'))
for k in range(2):
    d='/World/Dog%d'%k; group('dog%d'%k,d,anim=('head','tail'),keep=lambda p,n:7000 if p.endswith('body/m') else 5200 if p.endswith('head/m') else 700 if p.endswith('tail/m') else min(n,600),skip=lambda p:'/fur' in p)
    if k==0:
        h=next(i for i,n in enumerate(G['nodes']) if n['name']=='dog0:head'); b=Bag(); fluff(b,W(P(d+'/head/o/hat'))@np.linalg.inv(W(P(d+'/head')))); node('dog0:fluff',h,np.eye(4),b)
group('train','/World/Train',anim=('L','C0','C1','C2','C3'),keep=cap(160),place=False)
for k in(0,1,2): group('orn%d'%k,'/World/Orn%d'%k,keep=cap(700)); group('ornc%d'%k,'/World/OrnC%d'%k,keep=cap(200))
G['buffers']=[dict(byteLength=len(BIN))]; J=json.dumps(G,separators=(',',':')).encode(); J+=b' '*(-len(J)%4); BIN.extend(b'\0'*(-len(BIN)%4)); G['buffers'][0]['byteLength']=len(BIN)
os.makedirs(OUT+'/../model',exist_ok=True); import base64
json.dump(dict(gltf=json.loads(J),bin=base64.b64encode(bytes(BIN)).decode()),open(OUT+'/scene.json','w'),separators=(',',':'))   # the page host serves json, not glb
open(OUT+'/../model/scene.glb','wb').write(struct.pack('<4sII',b'glTF',2,28+len(J)+len(BIN))+struct.pack('<I4s',len(J),b'JSON')+J+struct.pack('<I4s',len(BIN),b'BIN\0')+BIN)
# ---------------- recorded walk: the cleanest loop of each duck, plus where the presents sit in the sleigh
Z=np.load(SRC+'/final.npz'); du=Z['duck']; print('duck',du.shape,'sleigh',Z['sleigh'].shape,'gift',Z['gift'].shape,'santa',Z['santa'].shape)
JN=['left_hip_yaw','left_hip_roll','left_hip_pitch','left_knee','left_ankle','neck_pitch','head_pitch','head_yaw','head_roll','right_hip_yaw','right_hip_roll','right_hip_pitch','right_knee','right_ankle']
def eul(q): w,x,y,z=(q/np.linalg.norm(q,axis=1)[:,None]).T; return np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y)),np.arcsin(np.clip(2*(w*y-z*x),-1,1)),np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
walk=[]
for d in range(5):
    q=du[:,d]; r,p,y=eul(q[:,3:7]); y=np.unwrap(y); X=np.c_[q[:,7:],q[:,2],r,p,y]; best=None; V=np.gradient(X[:,:14],axis=0)
    for a in range(300,900,2):
        for n in range(70,150):
            e=np.abs(X[a+n,:14]-X[a,:14]).sum()+4*np.abs(V[a+n]-V[a]).sum()
            if best is None or e<best[0]: best=(e,a,n)
    e,a,n=best; C=X[a:a+n].copy(); C+=np.linspace(0,1,n,endpoint=False)[:,None]*(X[a]-X[a+n]); C[:,17]-=C[:,17].mean(); v=(q[a+n,0]-q[a,0])/(n*.02); print('duck',d,'loop',a,n,'err %.3f'%e,'speed %.3f'%v); walk.append(dict(v=round(float(v),4),f=np.round(C,3).tolist()))
def m4(p): q=p[3:7]/np.linalg.norm(p[3:7]); return np.array(Gf.Matrix4d().SetRotate(Gf.Quatd(float(q[0]),Gf.Vec3d(*map(float,q[1:]))))*Gf.Matrix4d().SetTranslate(Gf.Vec3d(*map(float,p[:3]))))
i=150; IS=np.linalg.inv(m4(Z['sleigh'][i])); gf=[]
for k in range(Z['gift'].shape[1]): M=m4(Z['gift'][i,k])@IS; gf.append(dict(p=np.round(M[3,:3],4).tolist(),q=np.round(quat(M),4).tolist()))
Ms=m4(Z['santa'][i])@IS; json.dump(dict(joints=JN,walk=walk,gifts=gf,santa=dict(p=np.round(Ms[3,:3],4).tolist(),q=np.round(quat(Ms),4).tolist(),j=np.round(Z['santa'][i,7:],3).tolist()),sleigh_z=round(float(Z['sleigh'][i,2]),4),sleigh_x=round(float(Z['sleigh'][i,0]),4),duck_x=np.round(du[i,:,0],3).tolist(),duck_y=np.round(du[i,:,1],3).tolist()),open(OUT+'/gait.json','w'),separators=(',',':'))
# ---------------- pictures
I=lambda p:Image.open(SRC+'/'+p).convert('RGB')
r=I('tex/rack_front.png'); print('rack',r.size); r.thumbnail((1024,2048)); r.save(OUT+'/rack.jpg',quality=86)
for n in('pR','pG','pW','pB','pY','knit','ginger'): I('ph/%s/Diffuse.png'%n).resize((256,256),Image.LANCZOS).save(OUT+'/%s.jpg'%n,quality=86)
I('ph/lumps/nor_gl.png').resize((512,512),Image.LANCZOS).save(OUT+'/lumps.jpg',quality=88)
b=open(SRC+'/tex/night.hdr','rb').read(); o=b.index(b'+X 4096\n')+8; a=np.frombuffer(b[o:],np.uint8).reshape(2048,4096,4); c=a[...,:3]/256.*2.**(a[...,3:].astype(float)-128); c=c.reshape(1024,2,2048,2,3).mean((1,3)); c=np.clip(c*1.5,0,1)**(1/2.2); Image.fromarray((c*255).astype(np.uint8)).save(OUT+'/sky.jpg',quality=88)
print({f:os.path.getsize(OUT+'/'+f)//1024 for f in os.listdir(OUT)})
print('flipped',len(FLIP),sorted(set(FLIP)))
