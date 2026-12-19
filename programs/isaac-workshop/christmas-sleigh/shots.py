# Plays the recorded physics in the Omniverse scene and path traces it. args: out= shots=A,B1 w= h= spp= frames=0,50 (default all) step= still=1
# bake=viewer_scene.usda (with views=views.json only=<name>): save that posed moment as a scene for the live viewer, no render
import sys,os,time,json,math
os.environ['OMNI_KIT_ACCEPT_EULA']='YES'; T0=time.time()
a=dict(x.split('=',1) for x in sys.argv[1:]); W,HH=int(a.get('w',1280)),int(a.get('h',720)); spp=int(a.get('spp',64)); out=a['out']; os.makedirs(out,exist_ok=True); R=os.environ['XMAS_ROOT']
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'width':W,'height':HH,'renderer':'PathTracing'})
def main():
    import carb,numpy as np,omni.usd,omni.replicator.core as rep
    from PIL import Image
    from pxr import Usd,UsdGeom,UsdShade,UsdLux,Sdf,Gf,Vt
    s=carb.settings.get_settings()
    for k,v in {'/rtx/rendermode':'PathTracing','/rtx/pathtracing/spp':4,'/rtx/pathtracing/totalSpp':spp,'/rtx/pathtracing/maxBounces':8,'/rtx/pathtracing/maxSpecularAndTransmissionBounces':12,'/rtx/pathtracing/optixDenoiser/enabled':True,'/rtx/pathtracing/optixDenoiser/blendFactor':float(a.get('blend',.08)),'/rtx/pathtracing/fireflyFilter/enabled':True,'/rtx/pathtracing/adaptiveSampling/enabled':False,'/rtx/materialDb/syncLoads':True,'/rtx/hydra/materialSyncLoads':True,'/rtx/post/histogram/enabled':False,'/rtx/post/dof/enabled':True,'/rtx/post/dof/overrideEnabled':False,'/rtx/post/bloom/enabled':True,'/rtx/post/bloom/scale':float(a.get('bloom',.3)),'/rtx/post/lensFlares/enabled':False,'/app/viewport/grid/enabled':False}.items(): s.set(k,v)
    c=omni.usd.get_context(); c.open_stage(R+r'\scene.usdc')
    for k in range(8000):
        app.update()
        if k>40 and c.get_stage_loading_status()[2]==0: break
    S=c.get_stage(); S.SetEditTarget(Usd.EditTarget(S.GetSessionLayer())); V3=Gf.Vec3d; V3A=lambda x:Vt.Vec3fArray.FromNumpy(np.asarray(x,np.float32))
    print('[r] loaded %.0fs'%(time.time()-T0),flush=True)
    D=np.load(R+r'\sim\final.npz'); t=D['t']; RIG=json.load(open(R+r'\rig.json')); ST=np.load(R+r'\strip.npz'); BX,BH=float(D['bx'][0]),float(D['bump'])
    JN=['left_hip_yaw','left_hip_roll','left_hip_pitch','left_knee','left_ankle','neck_pitch','head_pitch','head_yaw','head_roll','right_hip_yaw','right_hip_roll','right_hip_pitch','right_knee','right_ankle']
    def mat(p):
        q=p[3:7]/np.linalg.norm(p[3:7]); return Gf.Matrix4d().SetRotate(Gf.Quatd(float(q[0]),V3(*map(float,q[1:]))))*Gf.Matrix4d().SetTranslate(V3(*map(float,p[:3])))
    def lerp(A,T):   # sample the 50 Hz recording at any time; quaternions sign-aligned
        x=np.clip(T/.02,0,len(t)-1.001); i=int(x); f=x-i; p,q=A[i],A[i+1].copy()
        flip=(p[...,3:7]*q[...,3:7]).sum(-1)<0; q[...,3:7]=np.where(flip[...,None],-q[...,3:7],q[...,3:7]); return p*(1-f)+q*f
    OP={}; TRN=[None]
    def setm(path,m):
        if path not in OP:
            x=UsdGeom.Xformable(S.GetPrimAtPath(path)); x.ClearXformOpOrder(); OP[path]=x.AddTransformOp(opSuffix='anim')
        OP[path].Set(m)
    TRI={p:Gf.Matrix4d(*[list(map(float,r)) for r in v['trunk']]).GetInverse() for p,v in RIG.items()}; BODY={p:{n:(q[0],Gf.Matrix4d(*[list(map(float,r)) for r in q[1]])) for n,q in v['body'].items()} for p,v in RIG.items()}
    def pose(path,trunk,q):
        setm(path,TRI[path]*trunk)
        for n,v in zip(JN,q): pp,l=BODY[path][n]; setm(pp,Gf.Matrix4d().SetRotate(Gf.Rotation(V3(0,0,1),math.degrees(float(v))))*l)
    # ---- dynamic geometry
    def bind(p,n): UsdShade.MaterialBindingAPI.Apply(p); UsdShade.MaterialBindingAPI(p).Bind(UsdShade.Material(S.GetPrimAtPath('/World/Looks/'+n)),UsdShade.Tokens.strongerThanDescendants)
    def newmesh(path,v,f,m):
        g=UsdGeom.Mesh.Define(S,path); g.CreatePointsAttr(V3A(v)); f=np.asarray(f,np.int32); g.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(f.ravel())); g.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f),f.shape[1],np.int32))); g.CreateSubdivisionSchemeAttr('none'); g.CreateNormalsAttr(V3A(np.tile([0,0,1.],(len(v),1)))); g.SetNormalsInterpolation('vertex'); bind(g.GetPrim(),m); return g
    class Tube:
        def __init__(z,path,n,r,m,k=8): z.n,z.r,z.k=n,r,k; z.g=newmesh(path,np.zeros((n*k,3)),[(i*k+j,i*k+(j+1)%k,(i+1)*k+(j+1)%k,(i+1)*k+j) for i in range(n-1) for j in range(k)],m)
        def set(z,C): C=np.asarray(C,float); d=np.gradient(C,axis=0); d/=np.linalg.norm(d,axis=1)[:,None]; U=np.cross(d,[0,.3,1]); U/=np.linalg.norm(U,axis=1)[:,None]; B=np.cross(d,U); w=np.arange(z.k)*2*math.pi/z.k; N=U[:,None]*np.cos(w)[None,:,None]+B[:,None]*np.sin(w)[None,:,None]; z.g.GetPointsAttr().Set(V3A((C[:,None]+N*z.r).reshape(-1,3))); z.g.GetNormalsAttr().Set(V3A(N.reshape(-1,3)))
    def ball(path,m,seg,bump=0):
        x=np.linspace(0,math.pi,seg//2+1); y=np.arange(seg)*2*math.pi/seg; v=np.array([(math.sin(i)*math.cos(j),math.sin(i)*math.sin(j),math.cos(i)) for i in x for j in y]); w=v*(1+bump*np.sin(3*v[:,:1]+2*v[:,1:2]+1)*np.cos(4*v[:,2:])); g=newmesh(path,w,[(i*seg+j,(i+1)*seg+j,(i+1)*seg+(j+1)%seg,i*seg+(j+1)%seg) for i in range(seg//2) for j in range(seg)],m); g.GetNormalsAttr().Set(V3A(v))
    class Cloud:
        def __init__(z,path,m,seg): seg=max(seg,16); z.g=UsdGeom.PointInstancer.Define(S,path); UsdGeom.Scope.Define(S,path+'/P'); ball(path+'/P/p0',m,seg,.04); z.g.CreatePrototypesRel().AddTarget(path+'/P/p0'); z.g.CreatePositionsAttr(); z.g.CreateScalesAttr(); z.g.CreateProtoIndicesAttr()
        def set(z,p,sc):
            if not len(p): p=np.array([[0,0,-5.]]); sc=np.array([1e-5])
            z.g.GetProtoIndicesAttr().Set(Vt.IntArray.FromNumpy(np.zeros(len(p),np.int32))); z.g.GetPositionsAttr().Set(V3A(p)); z.g.GetScalesAttr().Set(V3A(np.repeat(np.asarray(sc)[:,None],3,1)))
    def line(p,q,sag,n=20): u=np.linspace(0,1,n)[:,None]; r=np.array(p)*(1-u)+np.array(q)*u; r[:,2]-=sag*4*(u*(1-u))[:,0]; return r
    TT=[Tube('/World/Tack/t%d_%d'%(k,q),20,.0017,'Leather') for k in range(5) for q in(0,1)]; RE=[Tube('/World/Tack/rein%d'%q,40,.0013,'Leather') for q in(0,1)]
    # ---- snow track: footprints and runner grooves appear as the team makes them
    sx,sy,z0=ST['x'],ST['y'],ST['z']; nx,ny=z0.shape; ii,jj=np.meshgrid(np.arange(nx-1),np.arange(ny-1),indexing='ij'); q=(ii*ny+jj).ravel(); XX,YY=np.meshgrid(sx,sy,indexing='ij'); track=newmesh('/World/Track',np.dstack([XX,YY,z0]).reshape(-1,3),np.stack([q,q+ny,q+ny+1,q+1],1),'Snow'); SNOW=.0065
    edge=np.clip((.232-np.abs(YY))/.03,0,1); edge=edge*edge*(3-2*edge)
    F=D['foot']; stamps=[]; kicks=[]
    for d in range(5):
        for f in range(2):
            h=F[:,d,f,2]; lo=np.percentile(h[200:],5); down=h<lo+.0035; i0=None
            for i in range(1,len(h)):
                if down[i] and not down[i-1] and i>25: i0=i
                if i0 is not None and i-i0==2: stamps.append((t[i],*F[i,d,f][[0,1,3]])); i0=None
                if down[i-1] and not down[i] and i>100: kicks.append((t[i],*F[i,d,f][:2],1.))
    stamps.sort(); rng=np.random.default_rng(3); print('[r] footprints',len(stamps),flush=True)
    LOST=[k for k in range(D['gift'].shape[1]) if D['gift'][130,k,2]<.1]; print('[r] left behind at the start',LOST,flush=True)
    class Track:
        def reset(z,dx): z.dx=dx; z.i=0; z.z=z0+SNOW*edge; z.x1=-99.; z.z+=sum(BH*1.15*np.exp(-((XX-(BX-dx))/.075)**2-((YY-k*.1)/.022)**2) for k in(-1,1))
        def to(z,T):
            while z.i<len(stamps) and stamps[z.i][0]<=T:
                _,x,y,w=stamps[z.i]; z.i+=1; x-=z.dx; i0,i1=np.searchsorted(sx,[x-.09,x+.09]);
                if i1-i0<3: continue
                X=XX[i0:i1]-x; Y=YY[i0:i1]-y; cw,sw=math.cos(w),math.sin(w); u=(X*cw+Y*sw-.004)/.031; v=(-X*sw+Y*cw)/.020; r=(np.abs(u)**3.2+np.abs(v)**3.2)**(1/3.2); P=np.clip((1.12-r)/.22,0,1); P=P*P*(3-2*P); z.z[i0:i1]=z.z[i0:i1]*(1-P)+(-.0006)*P+.0028*np.exp(-((r-1.28)/.17)**2)*(z.z[i0:i1]>.002)
            xf=lerp(D['sleigh'][:,None],T)[0][0]+.31-z.dx; xb=xf-.02 if z.x1<-50 else z.x1
            if xf>xb or z.x1<-50:
                w=(sx<=xf)&(sx>(z.x1 if z.x1>-50 else -99));
                for k in(-1,1): e=np.abs(sy-k*.1); g=np.exp(-(e/.0098)**4); z.z[w]=z.z[w]*(1-g)+(-.0004)*g+.0035*np.exp(-((e-.0185)/.006)**2)
                z.x1=xf
            dzx=np.gradient(z.z,sx,axis=0); dzy=np.gradient(z.z,sy,axis=1); N=np.dstack([-dzx,-dzy,np.ones_like(dzx)]); N/=np.linalg.norm(N,axis=2)[...,None]; b=(edge<.02); N[b]=ST['n'][b]; track.GetPointsAttr().Set(V3A(np.dstack([XX,YY,z.z]).reshape(-1,3))); track.GetNormalsAttr().Set(V3A(N.reshape(-1,3)))
    TR=Track()
    # ---- powder kicked up by feet and runners (ballistic), and falling snow
    spray=Cloud('/World/Spray','SnowPlain',12); fall=Cloud('/World/Falling','Snowflake',10); P0=[];V0=[];TB=[];SC=[]
    for (T,x,y,w) in kicks: m=26; P0.append(np.c_[x-.02+rng.normal(size=m)*.012,y+rng.normal(size=m)*.010,np.full(m,.004)]); V0.append(np.c_[-.05-rng.random(m)*.28,rng.normal(size=m)*.09,.12+rng.random(m)*.42]); TB.append(T+rng.random(m)*.06); SC.append(rng.random(m)**3*.0026+.0004)
    for (T,x,y,w) in stamps: m=10; P0.append(np.c_[x+rng.normal(size=m)*.022,y+rng.normal(size=m)*.016,np.full(m,.004)]); V0.append(np.c_[rng.normal(size=(m,2))*.10,.08+rng.random(m)*.22]); TB.append(np.full(m,T)); SC.append(rng.random(m)**3*.0020+.0004)
    for T in np.arange(2,t[-1],.02):
        q0=lerp(D['sleigh'][:,None],T)[0][0]; v=(lerp(D['sleigh'][:,None],T+.05)[0][0]-q0)/.05
        if v<.03: continue
        m=int(26*min(1,v/.2)); sgn=rng.choice([-1,1],m); P0.append(np.c_[q0+.30-rng.random(m)**2*.45,sgn*(.1+rng.random(m)*.012),np.full(m,.005)]); V0.append(np.c_[v*.5+rng.normal(size=m)*.07,sgn*(.05+rng.random(m)*.20),.06+rng.random(m)*.36]); TB.append(T+rng.random(m)*.02); SC.append(rng.random(m)**3*.0026+.0004)
    P0,V0,TB,SC=np.concatenate(P0),np.concatenate(V0),np.concatenate(TB),np.concatenate(SC)
    nf=int(a.get('snow',88000)); f0=rng.uniform([-3.6,-2.4,0],[4.6,4.2,2.7],(nf,3)); fv=np.c_[-.10-.06*rng.random(nf),rng.normal(size=nf)*.03,-.26-.20*rng.random(nf)]; fw=rng.uniform(.5,2.2,nf); fp=rng.uniform(0,6.28,nf); fs=.0010+.0029*rng.random(nf)**2.2
    GM=[UsdShade.Shader(S.GetPrimAtPath('/World/Looks/Gum%s/S'%n)).GetInput('emissive_intensity') for n in 'RGYPB']
    GI=float(a.get('gum',8000)); NT=float(a.get('night',.58))
    for p in S.Traverse():
        if p.GetPath().pathString=='/World/Sky' or p.IsA(UsdLux.RectLight): z_=UsdLux.LightAPI(p).GetIntensityAttr(); z_.Set(float(z_.Get()*NT)); print('[r] dim',p.GetPath(),flush=True)
    for n_ in('Gold','White'): UsdShade.Shader(S.GetPrimAtPath('/World/Looks/Spark%s/S'%n_)).GetInput('emissive_intensity').Set(float(a.get('spark',26000)))
    MG=[Cloud('/World/Magic%d'%k,m,8) for k,m in enumerate(('SparkGold','SparkWhite'))]; rm=np.random.default_rng(11); nt=2600; tb=rm.random(nt)*3.2; tl=1.6+1.6*rm.random(nt); to=rm.normal(size=(nt,3)); tp=rm.uniform(0,6.28,nt); ts_=.0016+.0038*rm.random(nt)**2.5; nh=900; hu=rm.random(nh); hp=rm.uniform(0,6.28,nh); hr=rm.normal(size=(nh,3))*.028; hs=.0022+.0046*rm.random(nh)**2.5
    RKP=np.array(UsdGeom.Xformable(S.GetPrimAtPath('/World/Rack')).GetLocalTransformation().ExtractTranslation()); print('[r] rack at',RKP,flush=True)
    def magic(T,dx,C):   # stardust: a ribbon streaming off the sleigh, and a spiral climbing the rack
        ag=(C+tb)%tl; u=ag/tl; x0=np.interp(np.maximum(T-ag*.9,0),t,sxs)-dx; w=tp+C*2.2
        p=np.c_[x0-.26-.95*u+to[:,0]*.03,(.10+.16*u)*np.sin(u*10-C*1.5+(tp>3.14)*3.14)+to[:,1]*(.010+.028*u),.22+.62*u**1.2+(.06+.10*u)*np.cos(u*10-C*1.5+(tp>3.14)*3.14)+to[:,2]*(.010+.028*u)]; tw=(.25+.75*np.maximum(0,np.sin(w*3))**3)*np.sin(np.pi*np.minimum(1,u*1.02))**.6
        v=(hu+C*.10)%1; an_=v*2*math.pi*3.2; h=np.c_[RKP[0]+.50*np.cos(an_),RKP[1]+.16+.46*np.sin(an_),RKP[2]+.06+1.32*v]+hr; tw2=(.2+.8*np.maximum(0,np.sin(hp+C*6))**3)*np.sin(np.pi*v)**.4
        P_=np.r_[p,h]; s_=np.r_[ts_*tw,hs*tw2]+1e-5; P_[:,2]=np.maximum(P_[:,2],.01); k=np.arange(len(P_))%3==0
        MG[0].set(P_[~k],s_[~k]); MG[1].set(P_[k],s_[k])
    # ---- the finale: a comet of stardust that loops in and bursts on the star, snow glints, train steam, and everybody joins in
    STAR=np.array(UsdGeom.XformCache().GetLocalToWorldTransform(S.GetPrimAtPath('/World/Rack/star')).ExtractTranslation())-np.array(UsdGeom.XformCache().GetLocalToWorldTransform(S.GetPrimAtPath('/World')).ExtractTranslation()); STK=[.040,0.,0.]; print('[r] star',STAR,flush=True); CO=[Cloud('/World/Comet%d'%k,m,8) for k,m in enumerate(('SparkGold','SparkWhite','BulbRed','BulbGreen'))]; GLT=Cloud('/World/Glint','SparkWhite',6); STEAM=Cloud('/World/Steam','SnowPlain',10)
    rc=np.random.default_rng(21); nc=2400; cu=rc.random(nc); cj=rc.normal(size=(nc,3)); cs=.0030+.0075*rc.random(nc)**2.2; cp=rc.uniform(0,6.28,nc); nb=2200; bd=rc.normal(size=(nb,3)); bd/=np.linalg.norm(bd,axis=1)[:,None]; bv=.45+.75*rc.random(nb)**.6; bl=1.1+1.1*rc.random(nb); bs=.0040+.0085*rc.random(nb)**2.0; bp=rc.uniform(0,6.28,nb)
    GLP=np.load(R+r'\glitter.npy'); gp=rc.uniform(0,6.28,len(GLP)); gw=rc.uniform(1.2,3.8,len(GLP)); gs=.0007+.0015*rc.random(len(GLP))**2; ns=1100; sa_=rc.random(ns); sj=rc.normal(size=(ns,3)); ss=.0012+.0030*rc.random(ns)**1.6
    def arc(u,st): u=np.asarray(u,float)[:,None]; a0,a1,a2,a3=np.array((-2.7,.1,.45)) if st else np.array((2.9,.2,.5)),np.array((-1.2,-.2,1.9)) if st else np.array((1.5,-.3,1.9)),STAR+np.array((1.2,-.5,.5) if st else (-1.2,-.5,.5)),STAR; p=a0*(1-u)**3+3*a1*u*(1-u)**2+3*a2*u*u*(1-u)+a3*u**3; p[:,2]+=.09*np.sin(u[:,0]*15)*(1-u[:,0]); return p
    SHOW=[(1.1,3.7,1,STAR,1.),(13.7,15.9,0,STAR,1.),(24.1,26.6,1,STAR,1.35),(None,27.5,0,STAR+np.array((-1.35,.25,.10)),.9),(None,28.2,0,STAR+np.array((1.45,.25,.06)),.9),(None,29.0,0,STAR+np.array((0,0,.18)),1.2),(None,30.0,0,STAR+np.array((-1.1,.2,.16)),1.),(None,30.35,0,STAR+np.array((1.2,.2,.14)),1.)]
    def finale(C):
        P_=[];Z=[];K=[]
        for q,(c0,c1,st,at,g) in enumerate(SHOW):
            if c0 is not None and c0<C<c1+1.0:
                hd=(C-c0)/(c1-c0); u=hd-cu*.42*min(1,hd+.15); ok=(u>0)&(u<1); p=arc(u[ok],st); ag=(hd-u[ok])/.42; p+=cj[ok]*(.006+.055*ag[:,None]); p[:,2]-=.10*ag**2; P_.append(p); Z.append(cs[ok]*(1-ag).clip(0,1)**.7*(.35+.65*np.maximum(0,np.sin(cp[ok]+C*19)))); K.append(np.flatnonzero(ok)%3//2)
            ag=C-c1
            if 0<=ag<2.4:
                ok=bl>ag; e=(1-np.exp(-2.6*ag))/2.6; p=np.array(at)+bd[ok]*(bv[ok]*e*g*1.25)[:,None]; p[:,2]-=.17*ag**2; l=ag/bl[ok]; P_.append(p); Z.append(bs[ok]*(1-l)**.6*(.4+.6*np.maximum(0,np.sin(bp[ok]+C*(13+6*(bp[ok]>3)))))); K.append((np.flatnonzero(ok)+q)%4)
        if not P_: [z.set(np.zeros((0,3)),[]) for z in CO]; return
        P_,Z,K=np.concatenate(P_),np.concatenate(Z)+1e-5,np.concatenate(K)
        for k in range(4): CO[k].set(P_[K==k],Z[K==k])
    BASE={}; VW={}   # VW: the still being taken, when a list of views is given
    def rel(path,M):   # move a prop about its resting place, M in the parent's frame
        if path not in BASE: BASE[path]=UsdGeom.Xformable(S.GetPrimAtPath(path)).GetLocalTransformation()
        setm(path,BASE[path]*M)
    def own(path,M):
        if path not in BASE: BASE[path]=UsdGeom.Xformable(S.GetPrimAtPath(path)).GetLocalTransformation()
        setm(path,M*BASE[path])
    rot=lambda ax,d,c=(0,0,0): Gf.Matrix4d().SetTranslate(-V3(*c))*Gf.Matrix4d().SetRotate(Gf.Rotation(V3(*ax),d))*Gf.Matrix4d().SetTranslate(V3(*c))
    SG=UsdShade.Shader(S.GetPrimAtPath('/World/Looks/StarGold/S')).GetInput('emissive_intensity'); BT=60/126.
    def party(C,tx):   # in time with the music
        bt=(C-.35)/BT
        for k in range(7):
            b=bt+(k%2); h=abs(math.sin(math.pi*b/2)); own('/World/Peng%d'%k,rot((1,0,0),7*math.sin(math.pi*b/2))*Gf.Matrix4d().SetTranslate(V3(0,0,.032*h)))
            for e in(0,2): rel('/World/Peng%d/a%d'%(k,e),rot((1,0,0),(e-1)*(14+26*h),(-.002,(e-1)*.050,.135)))
        own('/World/Snowman',rot((1,0,0),2.2*math.sin(math.pi*bt/2)))
        for s,e in((-1,0),(1,2)):
            M=rot((1,0,0),s*(16+20*math.sin(math.pi*bt)) if s>0 else 5*math.sin(math.pi*bt/2),(.01,s*.095,.355))
            for n_ in('arm%d'%e,'f%d_0'%e,'f%d_1'%e,'mi%d'%e,'th%d'%e,'cf%d'%e): rel('/World/Snowman/'+n_,M)
        for k in range(3):
            own('/World/Nut%d'%k,rot((0,0,1),5*math.sin(math.pi*bt/2+k)))
            for s in(-1,1):
                M=rot((0,1,0),-24*s*math.sin(math.pi*bt+k)-10,(0,s*.060,.285))
                for n_ in('arm%d','hand%d','cuff%d','cufg%d'): rel('/World/Nut%d/'%k+n_%(s+1),M)
        SG.Set(float(4200*(.75+.55*math.sin(C*3.1)**2)+sum(9000*math.exp(-2.5*(C-c1)) for _,c1,_,at,_ in SHOW if C>=c1)))
        w=np.maximum(0,np.sin(gp+C*gw))**10; k=w>.05; GLT.set(GLP[k],gs[k]*w[k])
        ag=((C*.62+sa_)%1)*1.6; l=ag/1.6; puff=np.floor((C-ag)*3.2); off=np.sin(puff*12.9)*.012
        p=np.c_[tx+STK[0]-.30*ag+sj[:,0]*(.004+.026*l),STK[1]+off*l+sj[:,1]*(.004+.026*l),STK[2]+.17*ag**.75+sj[:,2]*(.004+.022*l)]; STEAM.set(p,ss*np.sin(np.pi*np.minimum(1,l*1.02+.03))**.5+1e-5)
    MI={n:UsdShade.Shader(S.GetPrimAtPath('/World/Looks/Bulb%s/S'%n)).GetInput('emissive_intensity') for n in('Red','Green','Gold','Blue')}; LG=[UsdShade.Shader(S.GetPrimAtPath('/World/Looks/%s/S'%n)).GetInput('emissive_intensity') for n in('LedBlue','LedGreen')]; FL=[(UsdLux.SphereLight(S.GetPrimAtPath('/World/Lamp%d/fl/L'%k)),I) for k,I in((0,160000.),(1,160000.),(2,90000.))]
    WHL=[str(q.GetPath()) for q in Usd.PrimRange(S.GetPrimAtPath('/World/Train')) if q.GetName().startswith('wh')]; ROD=[str(q.GetPath()) for q in Usd.PrimRange(S.GetPrimAtPath('/World/Train')) if q.GetName().startswith('rod')]
    cam=UsdGeom.Camera.Define(S,'/World/Film'); cam.CreateHorizontalApertureAttr(36.); cam.CreateVerticalApertureAttr(20.25); cam.CreateClippingRangeAttr(Gf.Vec2f(.02,400)); cop=cam.AddTransformOp()
    def frame(T,dx,clock,eye,tgt,f,fs_,foc,gift10=True):
        o=Gf.Matrix4d().SetTranslate(V3(-dx,0,0)); du=lerp(D['duck'],T); TRK=[mat(p)*o for p in du]
        for k in range(5): pose('/World/Duck%d'%k,TRK[k],du[k][7:])
        sl=lerp(D['sleigh'][:,None],T)[0]; SM=mat(sl)*o; setm('/World/Sleigh',SM); sa=lerp(D['santa'][:,None],T)[0]; SN=mat(sa)*o; pose('/World/Santa',SN,sa[7:]); G=lerp(D['gift'],T)
        for k in range(len(G)): setm('/World/Gift%d'%k,(mat(G[k]) if k not in LOST else Gf.Matrix4d().SetTranslate(V3(0,0,-9)))*o)
        ring=lambda k,q:np.array(TRK[k].Transform(V3(-.032,q*.041,.016))); front=lambda k,q:np.array(TRK[k].Transform(V3(.030,q*.041,.018))); hit=lambda y,q:np.array(SM.Transform(V3(.437,(.1 if y>0 else -.1),.125+.004*q)))
        for k in range(5):
            for q in(-1,1):
                side=1 if k in(0,2) else -1 if k in(1,3) else q; e=ring(k,q); b=hit(side,q) if k<2 else (front(k-2,q) if k<4 else front(2 if q>0 else 3,-q)); L=np.linalg.norm(e-b); TT[k*2+(q>0)].set(line(e,b,.004+max(0,(.30 if k>1 else .20)-L)*.35))
        for q in(-1,1): RE[q>0].set(line(SN.Transform(V3(.088,q*.018,.112)),np.array(TRK[4].Transform(V3(-.01,q*.042,.022))),.045,40))
        TR.to(T); g=T-TB; w=(g>0)&(g<1.0); p=P0[w]+V0[w]*g[w,None]; p[:,2]-=4.6*g[w]**2; k2=p[:,2]>.001; p=p[k2]; p[:,0]-=dx; spray.set(p,SC[w][k2])
        C=clock; p=f0+fv*C; p[:,0]+=.02*np.sin(fw*C+fp)-.16*math.sin(C*.55)-.05*math.sin(C*1.7+1); p[:,1]+=.02*np.cos(fw*C*.8+fp); p[:,0]=(p[:,0]+3.6)%8.2-3.6; p[:,1]=(p[:,1]+2.4)%6.6-2.4; p[:,2]%=2.7; k3=np.linalg.norm(p-np.array(eye),axis=1)>.30; fall.set(p[k3],fs[k3])
        tz=S.GetPrimAtPath('/World/Train').GetAttribute('xformOp:transform:m').Get() if TRN[0] is None else TRN[0]; TRN[0]=tz; setm('/World/Train',Gf.Matrix4d().SetTranslate(V3(-2.4+(clock*.34+1.0)%6.2,tz[3][1],tz[3][2])))
        ang=-(clock*.34)/.0205*.45   # wheels and rods turn with the train, slowed so the spokes never strobe at 25 fps
        for p_ in WHL: own(p_+'/r',rot((0,0,1),math.degrees(ang)))
        for p_ in ROD: own(p_,Gf.Matrix4d().SetTranslate(V3(.0095*math.cos(ang),0,.0095*math.sin(ang))))
        px_,pz_=.004+.0095*math.cos(ang),.0205+.0095*math.sin(ang); dz_=.0285-pz_; xh_=px_+math.sqrt(.022**2-dz_**2)
        for n_ in(0,2): setm('/World/Train/L/pis%d'%n_,Gf.Matrix4d().SetTranslate(V3(xh_,0,0))); setm('/World/Train/L/con%d'%n_,rot((0,1,0),-math.degrees(math.asin(dz_/.022)))*Gf.Matrix4d().SetTranslate(V3(px_,0,pz_)))
        for k,(n,m) in enumerate(MI.items()): m.Set(float(3200*(.55+.75*(.5+.5*math.sin(2*math.pi*(C*.55+k/4)))**1.5)))
        magic(T,dx,C); finale(C); tx_=-2.4+(clock*.34+1.0)%6.2; STK[1]=tz[3][1]; STK[2]=tz[3][2]+.112; party(C,tx_)
        for k,(rz_,px,py) in enumerate(((-122,.94,.67),(-116,1.23,.70))):   # the dogs watch the sleigh go by and wag their tails
            p_=VW.get('look') or SM.Transform(V3(.35,0,.2)); yw=math.degrees(math.atan2(p_[1]-py,p_[0]-px))-rz_; yw=(yw+180)%360-180; yw=max(-38,min(38,yw*.6)); ro=6*math.sin(C*.9+k*2.1)+3*math.sin(C*2.1+k); setm('/World/Dog%d/head'%k,Gf.Matrix4d().SetRotate(Gf.Rotation(V3(1,0,0),ro)*Gf.Rotation(V3(0,1,0),-3+2*math.sin(C*1.3+k))*Gf.Rotation(V3(0,0,1),yw))*Gf.Matrix4d().SetTranslate(V3(.018,0,.196)))
            setm('/World/Dog%d/tail'%k,Gf.Matrix4d().SetRotate(Gf.Rotation(V3(0,0,1),32*math.sin(C*13+k*1.7)))*Gf.Matrix4d().SetTranslate(V3(-.122,0,.046)))
        for k,m in enumerate(GM): m.Set(float(GI*(.45+1.1*(.5+.5*math.sin(2*math.pi*(C*.5-k/5)))**2)))
        LG[0].Set(float(5200*(.35+.65*(math.sin(C*9)+math.sin(C*23.7)>-.2)))); LG[1].Set(float(5200*(.35+.65*(math.sin(C*13+1)+math.sin(C*31.1)>-.4))))
        for k,(l,I) in enumerate(FL): l.GetIntensityAttr().Set(float(I*(1+.10*math.sin(C*11+k*2)+.07*math.sin(C*17.3+k))))
        cam.GetFocalLengthAttr().Set(float(f)); cam.GetFStopAttr().Set(float(fs_*100)); cam.GetFocusDistanceAttr().Set(float(foc if np.isscalar(foc) else np.linalg.norm(np.array(eye)-np.array(foc)))); cop.Set(Gf.Matrix4d().SetLookAt(V3(*map(float,eye)),V3(*map(float,tgt)),V3(0,0,1)).GetInverse())
        return TRK,SM
    ez=lambda x:x*x*(3-2*x); mix=lambda p,q,x:np.array(p,float)*(1-x)+np.array(q,float)*x
    sxs=np.convolve(np.pad(D['sleigh'][:,0],50,'edge'),np.ones(101)/101,'valid'); X=lambda T:float(np.interp(T,t,sxs))
    # name:(clock start, length s, sim start, world offset of the sim, camera(u 0..1, sleigh x in world))
    SH=dict(
      A=(0.,5.,2.9,1.10,lambda u,x:(mix((1.75,-1.95,.62),(1.45,-1.70,.42),ez(u)),mix((-.18,.35,.44),(-.02,.25,.34),ez(u)),30,8.,(x+.7,0,.15))),
      B1=(5.,4.2,4.2,.45,lambda u,x:(mix((x+1.98,-.86,.17),(x+1.86,-.98,.235),u),(x+.86,.0,.165),42,6.3,(x+1.22,-.02,.18))),
      B2=(9.2,4.1,5.0,.75,lambda u,x:(mix((x+.95,-1.02,.185),(x+.50,-1.06,.22),u),mix((x+.96,0,.125),(x+.56,0,.14),u),40,5.6,(x+.8,-.10,.1))),
      C=(13.3,4.2,3.0,1.50,lambda u,x:(mix((.42,-1.80,.30),(.16,-1.62,.46),ez(u)),mix((-.20,.5,.42),(-.34,.8,.49),ez(u)),30,9.,mix((-.3,0,.18),(-.45,1.0,.6),ez(min(1,u*1.3))))),
      D=(17.5,5.,8.35,1.30,lambda u,x:(mix((x+.62,-.88,.42),(x+.10,-1.06,.40),ez(u)),mix((x-.02,0,.215),(x-.16,-.05,.20),ez(u)),33,8.,(x-.02,-.08,.25))),
      E=(22.5,9.2,21.9,4.27,lambda u,x:(mix(mix((1.66,-1.28,.22),(1.74,-2.20,.58),ez(min(1,u*2.1))),(1.60,-2.42,.62),u),mix((.70,0,.15),(.22,.25,.42),ez(min(1,u*2.1))),34-5*ez(min(1,u*2.1)),8.,(.95,-.05,.17))))
    from PIL import ImageFilter
    def glow(im):   # soft halo round anything bright and colourful, scaled to the picture size
        f_=im.astype(np.float32)/255; mx=f_.max(2); sat=(mx-f_.min(2))/(mx+1e-4); m=np.clip((mx-.72)/.2,0,1)*np.clip((sat-.22)/.25,0,1); src=Image.fromarray((f_*m[...,None]*255).astype(np.uint8)); H_=np.zeros_like(f_)
        for r_,g_ in((.004,.55),(.012,.60),(.035,.55)): H_+=g_*np.asarray(src.filter(ImageFilter.GaussianBlur(r_*im.shape[1])),np.float32)/255
        H_*=float(a.get('glow',1.)); return ((1-(1-f_)*(1-np.clip(H_,0,.9)))*255+.5).clip(0,255).astype(np.uint8)
    # opening the stage puts the sampling back to its defaults (64 per pass), so set it again here
    s.set('/rtx/pathtracing/optixDenoiser/blendFactor',float(a.get('blend',0)))
    import concurrent.futures as cf_; PO_=cf_.ThreadPoolExecutor(4); Q_=[]
    def keep(im,f): Image.fromarray(glow(im).astype(np.uint8)).save(f+'.tmp','PNG',compress_level=2); os.replace(f+'.tmp',f)
    cur=None; rp=rep.create.render_product('/World/Film',(W,HH)); an=rep.AnnotatorRegistry.get_annotator('rgb'); an.attach([rp]); FPS=25; n=0; tt=time.time()
    if a.get('still'):
        jobs=[('still',k) for k in a['still'].split(',')]
    else: jobs=[]
    for nm in a.get('shots','A,B1,B2,C,D,E').split(',') if not jobs else []:
        N=round(SH[nm][1]*FPS); jobs+=[(nm,i) for i in ([int(q) for q in a['frames'].split(',')] if 'frames' in a else range(int(a.get('from',0)),N,int(a.get('step',1)))) if i<N]
    if 'off' in a:
        for o_ in a['off'].split(';'):
            for p in S.Traverse():
                if p.HasAPI(UsdLux.LightAPI): UsdGeom.Imageable(p).MakeInvisible() if any(p.GetPath().pathString.startswith('/World/'+z) for z in o_.split('+') if z) else UsdGeom.Imageable(p).MakeVisible()
            TR.reset(1.1); x=X(6.5)-1.1; e_,g_,f_,s_,c_=SH['A'][4](.7,x); frame(6.5,1.1,3.6,e_,g_,f_,s_,c_)
            for _ in range(10): app.update()
            rep.orchestrator.step(rt_subframes=12); Image.fromarray(np.asarray(an.get_data())[...,:3].astype(np.uint8)).save(os.path.join(out,'off_%s.png'%(o_ or 'none')))
        jobs=[]
    if 'views' in a:   # a list of stills: name, sleigh x, clock, eye, target, focal length, f-stop, focus point
        jobs=[('view',v) for v in json.load(open(os.path.join(R,a['views'])))]; jobs=[j for j in jobs if 'only' not in a or j[1]['name'] in a['only'].split(',')]
    if 'pick' in a: jobs=[(z.split(':')[0],int(z.split(':')[1])) for z in a['pick'].split(',')]
    for nm,i in jobs:
        if nm=='still': clock,_,T0_,dx,cf=(19.,1,float(a.get('t',9.52)),float(a.get('dx',1.33)),None); T=T0_; fn='still_%s.png'%i
        elif nm=='view': VW.clear(); VW.update(i); T=i.get('t',6.5); dx=X(T)-i['x']; clock=i['clock']; cf=None; fn='%s.png'%i['name']
        else: clock,ln,ts,dx,cf=SH[nm]; T=ts+i/FPS; clock+=i/FPS; fn='%s_%04d.png'%(nm,i)
        fp_=os.path.join(out,fn)
        if os.path.exists(fp_) and not a.get('force'): continue
        if cur!=(nm,dx): TR.reset(dx); cur=(nm,dx)
        x=X(T)-dx; eye,tgt,f,fs_,foc=cf(i/(ln*FPS-1),x) if cf else ((2.12,-1.60,.34),(.32,.22,.43),31,8.,(.95,-.05,.18))
        if nm=='view': eye,tgt,f,fs_,foc=i['eye'],i['tgt'],i['f'],i['fstop'],i.get('focus',i['tgt'])
        if 'cam' in a: c_=[float(z) for z in a['cam'].split(',')]; eye,tgt,f,fs_,foc=c_[:3],c_[3:6],c_[6],9.,c_[3:6]
        tm=time.time(); frame(T,dx,clock,eye,tgt,f,fs_,foc)
        if a.get('bake'):   # freeze this moment for the live scene viewer: the session layer holds every pose, light and particle
            bp=os.path.join(R,a['bake']); pz=os.path.splitext(bp)[0]+'_pose.usda'; S.GetSessionLayer().Export(pz)
            open(bp,'w').write('#usda 1.0\n(\n    subLayers = [@./%s@, @./scene.usdc@]\n    upAxis = "%s"\n    metersPerUnit = %g\n)\n'%(os.path.basename(pz),UsdGeom.GetStageUpAxis(S),UsdGeom.GetStageMetersPerUnit(S)))
            print('[r] BAKED',bp,flush=True); break
        if n==0:
            for _ in range(8): app.update()
            rep.orchestrator.step(rt_subframes=1)   # the capture tool notes its pass count here, at one pass; lowering the samples earlier makes every frame 4 times slower
            if a.get('check'):
                b=UsdGeom.BBoxCache(0,['default','render'],False)
                for k in range(5): z=[b.ComputeWorldBound(p).ComputeAlignedRange().GetMin()[2] for p in Usd.PrimRange(S.GetPrimAtPath('/World/Duck%d'%k)) if p.IsA(UsdGeom.Mesh) and p.GetName() in('sole_left','sole_right')]; print('[r] duck',k,'sole min z',np.round(z,4),flush=True)
        for k,v in (('/rtx/pathtracing/spp',4),('/rtx/pathtracing/totalSpp',spp)):
            if s.get(k)!=v: s.set(k,v)
        ta=time.time(); rep.orchestrator.step(rt_subframes=max(4,spp//4)); tb_=time.time()
        if n<12: print('[r] step %.1fs'%(tb_-ta),flush=True)
        im=np.array(an.get_data())[...,:3]; Q_=[q for q in Q_ if not (q.done() and q.result() is None)]; Q_.append(PO_.submit(keep,im,fp_)); n+=1
        while len(Q_)>6: Q_.pop(0).result()
        if n<4 or n%25==0: print('[r]',fn,'mean %.1f'%im.mean(),'set %.1fs render %.1fs avg %.1fs'%(ta-tm,time.time()-ta,(time.time()-tt)/n),flush=True)
    for q in Q_: q.result()
    print('[r] FRAMES',n,flush=True)
try: main()
except BaseException:
    import traceback; traceback.print_exc()
print('[r] end %.0fs'%(time.time()-T0),flush=True); sys.stdout.flush(); sys.stderr.flush(); os._exit(0)
