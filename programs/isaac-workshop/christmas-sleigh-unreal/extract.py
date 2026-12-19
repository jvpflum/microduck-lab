# Turns the Christmas scene (USD) into one GLB per prop, duck link and tree part, with UVs and material names baked in.
import sys,os,json,math,numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from pxr import Usd,UsdGeom,UsdShade,Gf,Sdf
import glb
R=os.environ.get('SLEIGH_ROOT','C:/Projects/MicroduckSleigh').replace('\\','/').rstrip('/')+'/'; D=R+'Source-art/'; O=R+'Import/'; os.makedirs(O+'glb',exist_ok=True); SC=4.
S=Usd.Stage.Open(D+'scene_local.usdc'); XC=UsdGeom.XformCache(); rng=np.random.default_rng(5)
def mtx(g): return np.array(g)
def l2w(p): return mtx(XC.GetLocalToWorldTransform(p))
MATS={}
def matname(prim):
    m,_=UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    if not m: return 'Default',{}
    n=m.GetPrim().GetName()
    if n not in MATS:
        q={}
        for s in Usd.PrimRange(m.GetPrim()):
            if s.IsA(UsdShade.Shader):
                for i in UsdShade.Shader(s).GetInputs():
                    v=i.Get()
                    if v is None: continue
                    q[i.GetBaseName()]=v.path if isinstance(v,Sdf.AssetPath) else (list(v) if hasattr(v,'__len__') and not isinstance(v,str) else v)
        MATS[n]=q
    return n,MATS[n]
def meshtris(prim):
    g=UsdGeom.Mesh(prim); P=np.array(g.GetPointsAttr().Get(),float); c=np.array(g.GetFaceVertexCountsAttr().Get()); ix=np.array(g.GetFaceVertexIndicesAttr().Get())
    if not len(P) or not len(c): return
    st=np.r_[0,np.cumsum(c)[:-1]]; C=[];F=[]   # corner index triples, face id
    for k in np.unique(c):
        if k<3: continue
        f=np.where(c==k)[0]
        for j in range(1,k-1): C.append(np.stack([st[f],st[f]+j,st[f]+j+1],1)); F.append(f)
    C=np.concatenate(C); F=np.concatenate(F); V=ix[C]; p=P[V]
    if g.GetOrientationAttr().Get()=='leftHanded': C=C[:,::-1]; V=V[:,::-1]; p=p[:,::-1]
    fn=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])
    def prim_(v,interp,idx=None):
        a=np.array(v,float)
        if idx is not None and len(idx): a=a[np.array(idx)]
        if interp in('vertex','varying') : return a[V]
        if interp=='faceVarying': return a[C]
        if interp=='uniform': return np.repeat(a[F][:,None],3,1)
        return None
    n=None; pv=UsdGeom.PrimvarsAPI(prim).GetPrimvar('normals')
    if pv and pv.HasValue(): n=prim_(pv.Get(),pv.GetInterpolation(),pv.GetIndices())
    elif g.GetNormalsAttr().Get(): n=prim_(g.GetNormalsAttr().Get(),g.GetNormalsInterpolation())
    if n is None:
        if g.GetSubdivisionSchemeAttr().Get()=='none' and len(P)>40 or g.GetSubdivisionSchemeAttr().Get()!='none':
            vn=np.zeros_like(P); [np.add.at(vn,V[:,j],fn) for j in range(3)]; n=vn[V]
            fu=fn/np.maximum(np.linalg.norm(fn,axis=1),1e-12)[:,None]; nu=n/np.maximum(np.linalg.norm(n,axis=2),1e-12)[...,None]; sharp=(nu*fu[:,None]).sum(2)<.75; n=np.where(sharp[...,None],np.repeat(fu[:,None],3,1),nu)
        else: n=np.repeat(fn[:,None],3,1)
    uv=None
    for q in UsdGeom.PrimvarsAPI(prim).GetPrimvars():
        if q.GetPrimvarName() in('st','UVMap') and q.HasValue(): uv=prim_(q.Get(),q.GetInterpolation(),q.GetIndices()); break
    subs=UsdGeom.Subset.GetAllGeomSubsets(g); out=[]
    if subs:
        left=np.ones(len(F),bool)
        for s in subs: w=np.isin(F,np.array(s.GetIndicesAttr().Get())); left&=~w; out.append((s.GetPrim(),w))
        if left.any(): out.append((prim,left))
    else: out=[(prim,np.ones(len(F),bool))]
    for b,w in out:
        nm,q=matname(b); u_=uv
        if q.get('project_uvw') or uv is None:   # box projection, baked: object space, metres
            s=q.get('texture_scale',[1,1])[0] if q.get('project_uvw') else 1.; ax=np.abs(fn).argmax(1); o=np.array([[1,2],[0,2],[0,1]])[ax]; u_=np.take_along_axis(p,np.repeat(o[:,None],3,1),2)*s
        yield nm,p[w],n[w],u_[w]
def xform(p,n,M):
    A=M[:3,:3]; N=np.linalg.inv(A).T; q=p@A+M[3,:3]; m=n@N
    if np.linalg.det(A)<0: q=q[:,::-1]; m=m[:,::-1]
    return q,m
def collect(prims,inv,skip=lambda p:False,curves=1.,parts=None,only=None):
    parts={} if parts is None else parts
    def add(nm,p,n,u): parts.setdefault(nm,[]).append((p,n,u))
    def walk(p):
        if skip(p) or not p.IsActive(): return
        if UsdGeom.Imageable(p) and UsdGeom.Imageable(p).ComputeVisibility()=='invisible': return
        if p.IsA(UsdGeom.PointInstancer):
            I=UsdGeom.PointInstancer(p); M=l2w(p)@inv; T=[mtx(m) for m in I.ComputeInstanceTransformsAtTime(0,0,UsdGeom.PointInstancer.ExcludeProtoXform)]; ids=np.array(I.GetProtoIndicesAttr().Get())
            for k,t in enumerate(I.GetPrototypesRel().GetTargets()):
                pr=S.GetPrimAtPath(t); w=np.where(ids==k)[0]
                for m in Usd.PrimRange(pr,Usd.TraverseInstanceProxies()):
                    if m.IsA(UsdGeom.Mesh):
                        L=l2w(m)@np.linalg.inv(l2w(pr))
                        for nm,a,b,u in meshtris(m):
                            for i in w: q,r=xform(a,b,L@T[i]@M); add(nm,q,r,u)
            return
        if p.IsA(UsdGeom.Mesh):
            M=l2w(p)@inv
            for nm,a,b,u in meshtris(p): q,r=xform(a,b,M); add(nm,q,r,u)
        if p.IsA(UsdGeom.BasisCurves) and curves>0:
            g=UsdGeom.BasisCurves(p); c=np.array(g.GetCurveVertexCountsAttr().Get()); P=np.array(g.GetPointsAttr().Get(),float).reshape(len(c),c[0],3); W=np.array(g.GetWidthsAttr().Get()).reshape(len(c),-1)
            k=rng.random(len(c))<curves; P,W=P[k],W[k]/math.sqrt(curves); a,b=P[:,0],P[:,-1]; d=b-a; s=np.cross(d,rng.normal(size=d.shape)); s/=np.linalg.norm(s,axis=1)[:,None]; w=W[:,:1]*.8
            mid=P[:,1] if c[0]>2 else (a+b)/2; t=np.cross(s,d/np.linalg.norm(d,axis=1)[:,None]); M=l2w(p)@inv; nm,_=matname(p)
            for e in(s,t):
                tri=np.stack([a-e*w,a+e*w,b],1); nn=np.repeat((d/np.linalg.norm(d,axis=1)[:,None])[:,None],3,1)
                for T_ in(tri,tri[:,::-1]): q,r=xform(T_,nn,M); add(nm,q,r,np.zeros((len(q),3,2)))
        for ch in p.GetFilteredChildren(Usd.TraverseInstanceProxies()): walk(ch)
    for p in prims: walk(p)
    return parts
STATS={}
def save(name,parts):
    parts={k:tuple(np.concatenate([x[i] for x in v]) for i in range(3)) for k,v in parts.items()}; parts={k:v for k,v in parts.items() if len(v[0])}
    if not parts: print('EMPTY',name); return
    glb.write(O+'glb/'+name+'.glb',parts,SC); a=np.concatenate([v[0].reshape(-1,3) for v in parts.values()]); STATS[name]=dict(tris=int(sum(len(v[0]) for v in parts.values())),lo=[round(float(x),3) for x in a.min(0)],hi=[round(float(x),3) for x in a.max(0)],mats=list(parts)); print(name,STATS[name]['tris'],STATS[name]['lo'],STATS[name]['hi'],flush=True)
W=lambda n:S.GetPrimAtPath('/World/'+n)
def T(x,y,z,rz=0): c,s=math.cos(rz),math.sin(rz); return np.array([[c,s,0,0],[-s,c,0,0],[0,0,1,0],[x,y,z+.6,1]],float)
def own(p): # frame with the prop's translation+yaw+scale
    return np.linalg.inv(l2w(p))
only=set(sys.argv[1:])
want=lambda g:not only or g in only
RIG=json.load(open(D+'rig.json'))
if want('ducks'):
    rig={}
    for path,r in RIG.items():
        dk=path.split('/')[-1]; link={v[0]:k for k,v in r['body'].items()}; tr=S.GetPrimAtPath(path+'/R/Geometry/trunk_base'); link[str(tr.GetPath())]='trunk'
        rig[dk]={}
        for lp,ln in link.items():
            p=S.GetPrimAtPath(lp); q=p.GetParent(); par=None
            while q and str(q.GetPath())!=path:
                if str(q.GetPath()) in link: par=q; break
                q=q.GetParent()
            rel=l2w(p)@np.linalg.inv(l2w(par)) if par else np.eye(4)
            rig[dk][ln]=dict(parent=link[str(par.GetPath())] if par else None,rel=rel.tolist())
            save('%s_%s'%(dk,ln),collect([p],np.linalg.inv(l2w(p)),skip=lambda c:str(c.GetPath())!=lp and str(c.GetPath()) in link,curves=1. if dk=='Santa' else 0))
    json.dump(rig,open(O+'rig.json','w'))
if want('props'):
    save('Sleigh',collect([W('Sleigh')],own(W('Sleigh'))))
    for k in range(12): save('Gift%d'%k,collect([W('Gift%d'%k)],own(W('Gift%d'%k))))
    for n in('Cane0','Lamp0','Snowman','Nut0','Nut1','Ginger','Cabin','Rack')+tuple('Peng%d'%k for k in range(7)):
        save(n,collect([W(n)],own(W(n)),curves=.35 if n[:4] in('Peng','Snow') else 1.))
    save('TrainL',collect([W('Train/L')],own(W('Train')))); [save('TrainC%d'%k,collect([W('Train/C%d'%k)],own(W('Train/C%d'%k)))) for k in range(4)]
    for d in(0,1):
        for q in('body','head','tail'): save('Dog%d_%s'%(d,q),collect([W('Dog%d/%s'%(d,q))],own(W('Dog%d/%s'%(d,q))),curves=0))
        save('Dog%d_extra'%d,collect([p for p in W('Dog%d'%d).GetChildren() if p.GetName() not in('body','head','tail')],own(W('Dog%d'%d)),curves=0))
    save('Arch',collect([W(n) for n in('Arch0','ArchN0','ArchL0_w','ArchL0_b','ArchS0')],np.linalg.inv(T(-2.35,0,0))))
    save('Pole',collect([W('Pole2_%d'%k) for k in range(16)]+[W('PoleT2')],np.linalg.inv(T(.22,1.30,0))))
    g=UsdGeom.PointInstancer(W('Gum'))
    for k,t in enumerate(g.GetPrototypesRel().GetTargets()): save('Gum%d'%k,collect([S.GetPrimAtPath(t)],np.linalg.inv(l2w(S.GetPrimAtPath(t)))@np.diag([.0165,.0165,.0165,1])))
    for k in range(3):
        o=W('Orn%d'%k); t=l2w(o)[3]; M=np.eye(4); M[3]=t; r=(.085,.060,.095)[k]; save('Orn%d'%k,collect([o,W('OrnC%d'%k)],np.linalg.inv(M)@np.diag([1/r*.08]*3+[1])))
if want('trees'):
    inst={}
    for n,tp in(('Spruce','Tree0'),('Fir','Tree2')):
        root=W(tp); inv=np.linalg.inv(l2w(root)); inst[n]=[]
        pis=[p for p in Usd.PrimRange(root,Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.PointInstancer)]
        save(n+'_trunk',collect([root],inv,skip=lambda p:p.IsA(UsdGeom.PointInstancer)))
        for p in pis:
            I=UsdGeom.PointInstancer(p)
            if p.GetName()=='snow':   # every clump as a 20-sided blob instead of a 240-triangle sphere
                g=(1+5**.5)/2; V=np.array([(-1,g,0),(1,g,0),(-1,-g,0),(1,-g,0),(0,-1,g),(0,1,g),(0,-1,-g),(0,1,-g),(g,0,-1),(g,0,1),(-g,0,-1),(-g,0,1)],float); V/=np.linalg.norm(V[0]); F_=np.array([(0,11,5),(0,5,1),(0,1,7),(0,7,10),(0,10,11),(1,5,9),(5,11,4),(11,10,2),(10,7,6),(7,1,8),(3,9,4),(3,4,2),(3,2,6),(3,6,8),(3,8,9),(4,9,5),(2,4,11),(6,2,10),(8,6,7),(9,8,1)])
                A=np.array([mtx(m) for m in I.ComputeInstanceTransformsAtTime(0,0,UsdGeom.PointInstancer.ExcludeProtoXform)])@(l2w(p)@inv); t=V[F_]; q=np.einsum('fcj,ijk->ifck',t,A[:,:3,:3])+A[:,None,None,3,:3]; N_=np.broadcast_to(t,(len(A),)+t.shape).reshape(-1,3,3); N_=N_*np.array([1,1,1.8]); print(n,'clumps',len(A)); save(n+'_snow',{'SnowTree':[(q.reshape(-1,3,3),N_,np.zeros((len(N_),3,2)))]}); continue
            nm=n+'_'+p.GetName().replace('_instancer','').split('_',2)[-1]
            ts=I.GetPrototypesRel().GetForwardedTargets(); pr=S.GetPrimAtPath(ts[0])
            if not pr: print('NOPROTO',p.GetPath(),ts); continue
            base=l2w(p)@inv; px=mtx(UsdGeom.Xformable(pr).GetLocalTransformation())
            C_=np.diag([.01,.01,.01,1]); save(nm,collect([pr],np.linalg.inv(l2w(pr))@C_))
            inst[n].append(dict(mesh=nm,m=[(np.linalg.inv(C_)@px@mtx(m)@base).round(6).tolist() for m in I.ComputeInstanceTransformsAtTime(0,0,UsdGeom.PointInstancer.ExcludeProtoXform)]))
    json.dump(inst,open(O+'trees.json','w'))
    near={1:(0,'MT0'),2:(1,'MT1'),0:(0,'Wire0'),3:(3,'Wire2')}
    for q,ti in((0,1),(1,2),(2,4),(3,9)):
        t=l2w(W('Tree%d'%ti)); save('TreeLights%d'%q,collect([W('MT%d_w'%q),W('MT%d_b'%q),W('MB%d'%q),W('MS%d'%q)],np.linalg.inv(t)))
if want('motion'):
    Z=np.load(D+'final.npz'); print({k:Z[k].shape for k in Z.files})
    d=Z['duck']; t=Z['t']; s=Z['sleigh']; print('sleigh v',[(round(float(t[i]),1),round(float((s[i+25,0]-s[i,0])/.5),3)) for i in range(0,len(t)-25,100)])
    np.savez(O+'motion.npz',**{k:Z[k] for k in Z.files})
    i=int(6/.02); print('sleigh',s[i],'santa',Z['santa'][i],'gifts',Z['gift'][i][:, :3].round(3).tolist()); a=d[200:700,4,7:]; a=a-a.mean(0)
    for j in(2,3): c=np.correlate(a[:,j],a[:,j],'full')[500:]; print('period samples',[k for k in range(5,120) if c[k-1]<c[k]>c[k+1]][:5])
old=json.load(open(O+'mats.json')) if only and os.path.exists(O+'mats.json') else {}; old.update(MATS); json.dump(old,open(O+'mats.json','w'),indent=0)
olds=json.load(open(O+'stats.json')) if only and os.path.exists(O+'stats.json') else {}; olds.update(STATS); json.dump(olds,open(O+'stats.json','w'),indent=0)
print('EXTRACT OK',len(STATS))
