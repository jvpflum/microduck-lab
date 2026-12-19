# Repaints a fully generated rocking horse to match the hand-built props. Run it in a folder with Rocking_horse.usd, textures/, wood_*.jpg and grain.so
import numpy as np,sys,os,ctypes
from PIL import Image
from scipy import ndimage as nd
from pxr import Usd,UsdGeom,UsdShade,Sdf,Vt,Gf
Image.MAX_IMAGE_PIXELS=None
T='textures/Rocking_horse_'; rd_=lambda n:np.asarray(Image.open(T+n+'.png').convert('RGB'))
C8,O8,N8=rd_('color'),rd_('orm'),rd_('normal'); A=C8.shape[0]; K8=max(1,A//4096)
S0=Usd.Stage.Open('Rocking_horse.usd'); G=UsdGeom.Mesh(S0.GetPrimAtPath('/Rocking_horse/Mesh')); P=np.array(G.GetPointsAttr().Get(),np.float32); N=np.array(G.GetNormalsAttr().Get(),np.float32); F=np.array(G.GetFaceVertexIndicesAttr().Get(),np.int32).reshape(-1,3); uv=np.array(UsdGeom.PrimvarsAPI(G).GetPrimvar('st').Get(),np.float32)
L=ctypes.CDLL('./grain.so'); wd=np.asarray(Image.open('wood_nor.jpg').convert('RGB')).astype(np.float32)/255*2-1; wl=np.asarray(Image.open('wood_dif.jpg').convert('L').resize((wd.shape[1],wd.shape[0]))).astype(np.float32)/255; wl=wl/nd.uniform_filter(wl,255,mode='wrap')-1; z_=np.clip(wd[...,2],.2,1)
WT=np.ascontiguousarray(np.dstack([wd[...,0]/z_,-wd[...,1]/z_,wl]),np.float32); DT=np.zeros((A,A,5),np.float32); COV=np.zeros((A,A),np.uint8); p_=lambda x:x.ctypes.data_as(ctypes.c_void_p)
ss=lambda x,a,e:np.clip((x-a)/(e-a),0,1)**2*(3-2*np.clip((x-a)/(e-a),0,1))
def masks(c):
    mx,mn=c.max(2),c.min(2); d=mx-mn+1e-6; s=d/(mx+1e-6); r,g,b=c[...,0],c[...,1],c[...,2]
    h=np.where(mx==r,((g-b)/d)%6,np.where(mx==g,(b-r)/d+2,(r-g)/d+4))/6; hr=np.minimum(h,1-h)
    red=(1-ss(hr,.035,.055))*ss(s,.5,.65); return mx,s,red,ss(h,.045,.065)*(1-ss(h,.13,.16))*ss(s,.5,.62)*ss(mx,.36,.48)*(1-red)
# which painted parts are real: red must form a decent patch (not a nostril or an eye corner), gold trim must sit right beside red tack
from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components as CC; from scipy.spatial import cKDTree
_,wa=np.unique(np.round(P,6),axis=0,return_inverse=True); wa=wa.ravel(); nw=wa.max()+1; wF=wa[F]; e0=np.r_[wF[:,0],wF[:,1],wF[:,2]]; e1=np.r_[wF[:,1],wF[:,2],wF[:,0]]; ADJ=coo_matrix((np.ones(len(e0)*2,np.float32),(np.r_[e0,e1],np.r_[e1,e0])),shape=(nw,nw)).tocsr(); ADJ.data[:]=1; DEG=np.asarray(ADJ.sum(1)).ravel()[:,None]+1e-9
def soft(v,n):   # average with the neighbours on the surface, n times
    v=np.asarray(v,np.float32).reshape(len(v),-1)
    for _ in range(n): v=.4*v+.6*(ADJ@v)/DEG
    return v
px=np.clip((uv[:,0]*A).astype(int),0,A-1); py=np.clip(((1-uv[:,1])*A).astype(int),0,A-1); _,_,vr,_=masks(C8[py,px][None].astype(np.float32)/255); rw=np.zeros(nw,np.float32); np.maximum.at(rw,wa,vr[0]); wP=np.zeros((nw,3),np.float32); wP[wa]=P
CUT=.00022; isr=rw>.5; sub=ADJ[isr][:,isr]; lab=CC(sub,directed=False)[1]; big=np.zeros(nw,bool); big[isr]=np.bincount(lab)[lab]>nw*CUT; tack=wP[big&(wP[:,2]>.19)]
dr=cKDTree(tack).query(wP,workers=-1,distance_upper_bound=.05)[0]; gok=soft(1-ss(np.minimum(dr,.05),.013,.020),3); rok=soft((cKDTree(wP[big]).query(wP,workers=-1,distance_upper_bound=.05)[0]<.005).astype(np.float32),3); cnt=np.bincount(lab); Wr=wP[isr]; [print('red patch %.5f'%(cnt[k]/nw),'kept' if cnt[k]>nw*CUT else 'dropped',Wr[lab==k].mean(0).round(3),flush=True) for k in np.argsort(-cnt)[20:50]]
XV=np.ascontiguousarray(np.hstack([gok,rok])[wa],np.float32)
L.grain(len(P),len(F),p_(P),p_(N),p_(uv),p_(F),A,p_(WT),WT.shape[0],ctypes.c_float(.196),p_(XV),p_(DT),p_(COV))
c_=C8[::8,::8].astype(np.float32)/255; mx,_,red,gold=masks(c_); LR=float(np.median(c_.mean(2)[red>.8])); LG=float(np.median(mx[gold>.8]))
OUT=[np.zeros((A,A,3),np.uint8) for _ in range(3)]; PAD=80*K8; u8=lambda x:(x*255+.5).clip(0,255).astype(np.uint8)
for y0 in range(0,A,1024):   # in strips, so it needs little memory
    a0,a1=max(0,y0-PAD),min(A,y0+1024+PAD); c,o,no=[x[a0:a1].astype(np.float32)/255 for x in(C8,O8,N8)]; no=no*2-1; dt=DT[a0:a1]; cov=COV[a0:a1]
    if cov.mean()<1: ix=nd.distance_transform_edt(cov==0,return_distances=False,return_indices=True); dt=dt[ix[0],ix[1]]   # carry the edges into the gaps between pieces
    mx,s,red,gold=masks(c); gold=gold*dt[...,3]; red=red*dt[...,4]; red,gold=[nd.gaussian_filter(nd.median_filter(m,5),1.2*K8) for m in(red,gold)]
    near=nd.uniform_filter(((s<.5)&(mx>.55)).astype(np.float32),31*K8); z=15*K8; cl=np.stack([nd.grey_closing(c[...,k],size=(z,z)) for k in range(3)],-1); lum=c.mean(2)
    sp=ss(cl.mean(2)-lum,.05,.12)*ss(near,.62,.8)*((cl.max(2)>.55)&((cl.max(2)-cl.min(2))/(cl.max(2)+1e-6)<.5)); sp=nd.gaussian_filter(nd.grey_dilation(sp,size=(5*K8,5*K8)),1.5*K8)[...,None]
    out=c*(1-sp)+cl*sp; out=out*(1-red[...,None])+np.clip(np.array([.67,.085,.10],np.float32)*(lum/LR)[...,None].clip(.45,1.6),0,1)*red[...,None]
    out=out*(1-gold[...,None])+np.clip(np.array([.98,.78,.42],np.float32)*(mx/LG)[...,None].clip(.6,1.3),0,1)*gold[...,None]
    q=o.copy(); q[...,2]=.92*gold; q[...,1]=np.clip(o[...,1],.22,.6)*(1-np.maximum(red,gold))+.30*red+.26*gold
    no[...,:2]+=dt[...,:2]*(.45*(1-.65*gold))[...,None]; no/=np.linalg.norm(no,axis=2)[...,None]+1e-9
    out=out*(1+np.clip(dt[...,2:3]*.30,-.12,.10)*(1-gold[...,None])); q[...,1]=np.clip(q[...,1]-dt[...,2]*.25,.18,.75)
    k=slice(y0-a0,y0-a0+min(1024,A-y0)); [np.copyto(O_[y0:y0+1024],u8(x[k])) for O_,x in zip(OUT,(out,q,no*.5+.5))]
for n,x in zip(('color','orm','normal'),OUT): Image.fromarray(x).save(T+n+'_polished.png',compress_level=3)
cx=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]); print('atlas',A,'used %.2f'%COV.mean(),'triangles',len(F),'texels per mm in the scene %.1f'%(np.sqrt(float(COV.sum())/(np.linalg.norm(cx,axis=1).sum()/2))/1000/.567),flush=True)
del DT,COV,OUT,C8,O8,N8
# snow: lift the up-facing, open-to-the-sky parts of the mesh
R=.003; ij=((P[:,:2]-P[:,:2].min(0))/R).astype(int)+3; Z=np.full(ij.max(0)+4,-1.); np.maximum.at(Z,(ij[:,0],ij[:,1]),P[:,2]); Z=nd.grey_dilation(Z,size=(3,3)); sky=1-ss(Z[ij[:,0],ij[:,1]]-P[:,2],.006,.014)
rng=np.random.default_rng(5); K=[(rng.normal(size=3)*f,rng.random()*6.28) for f in (22,22,45,45,90)]; nz=sum(np.sin(P@k+p)/(1+i//2) for i,(k,p) in enumerate(K))/3
zone=np.where(P[:,2]<.17,1.,np.where(P[:,2]<.47,.8,.25)); w=ss(N[:,2],.62,.92)*sky*ss(nz+zone,.25,.85)
ww=np.zeros(nw,np.float32); np.maximum.at(ww,wa,w); it=max(6,int(60*len(F)/1e6)); ww=soft(ww,it)[:,0]; w=ww[wa]; wN=np.zeros((nw,3),np.float32); np.add.at(wN,wa,N); wN/=np.linalg.norm(wN,axis=1)[:,None]+1e-9; sm=ss(ww,.05,.5)[:,None]; qs=soft(wP,it)*sm+wP*(1-sm); q_=qs+wN*((ww*.5-.12)*.012)[:,None]; q_[:,2]+=ww*.008; Q=q_[wa]; keep=(w[F].max(1)>.06); f=F[keep]
e=wa[f]; n_=wa.max()+1; lb=CC(coo_matrix((np.ones(len(e)*2),(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,2]])),shape=(n_,n_)),directed=False)[1][e[:,0]]; f=f[np.bincount(lb)[lb]>=180*len(F)//200000]   # drop crumbs stuck to bolts and buckles
u,inv=np.unique(f,return_inverse=True); f=inv.reshape(-1,3); Q=Q[u].astype(np.float32)
_,wi=np.unique(np.round(P[u],6),axis=0,return_inverse=True); wi=wi.ravel(); fn=np.cross(Q[f[:,1]]-Q[f[:,0]],Q[f[:,2]]-Q[f[:,0]]); vn=np.zeros((wi.max()+1,3)); [np.add.at(vn,wi[f[:,k]],fn) for k in range(3)]; vn=vn[wi]; vn/=np.linalg.norm(vn,axis=1)[:,None]+1e-9; print('snow triangles',len(f),'of',len(F))
st=Usd.Stage.CreateNew('Rocking_horse_polished.usda'); UsdGeom.SetStageUpAxis(st,'Z'); UsdGeom.SetStageMetersPerUnit(st,1.); root=UsdGeom.Xform.Define(st,'/Rocking_horse'); st.SetDefaultPrim(root.GetPrim()); root.GetPrim().GetReferences().AddReference('./Rocking_horse.usd'); V=Sdf.ValueTypeNames
def mat(n,tex,col,rough,coat):
    M='/Rocking_horse/Looks/'+n; m=UsdShade.Material.Define(st,M); x=UsdShade.Shader.Define(st,M+'/Omni'); k='OmniPBR_ClearCoat' if coat else 'OmniPBR'; x.SetSourceAsset(k+'.mdl','mdl'); x.SetSourceAssetSubIdentifier(k,'mdl'); I=lambda a,t,v:x.CreateInput(a,t).Set(v)
    p=UsdShade.Shader.Define(st,M+'/Preview'); p.CreateIdAttr('UsdPreviewSurface'); J=lambda a,t,v=None:(lambda i:(i.Set(v) if v is not None else None,i)[1])(p.CreateInput(a,t))
    I('diffuse_color_constant',V.Color3f,Gf.Vec3f(*col)); I('reflection_roughness_constant',V.Float,rough); I('metallic_constant',V.Float,0.)
    if coat: I('enable_clearcoat',V.Bool,True); I('clearcoat_weight',V.Float,.8); I('clearcoat_reflection_roughness',V.Float,.06); J('clearcoat',V.Float,.8); J('clearcoatRoughness',V.Float,.06)
    if tex:
        fs=dict(color=T+'color_polished.png',orm=T+'orm_polished.png',normal=T+'normal_polished.png')
        for a,kx,cs in(('diffuse_texture','color','sRGB'),('ORM_texture','orm','raw'),('normalmap_texture','normal','raw')): i=x.CreateInput(a,V.Asset); i.Set('./'+fs[kx]); i.GetAttr().SetColorSpace(cs)
        I('enable_ORM_texture',V.Bool,True); I('reflection_roughness_texture_influence',V.Float,1.); I('metallic_texture_influence',V.Float,1.); I('ao_to_diffuse',V.Float,0.); I('bump_factor',V.Float,1.)
        rd=UsdShade.Shader.Define(st,M+'/UV'); rd.CreateIdAttr('UsdPrimvarReader_float2'); rd.CreateInput('varname',V.String).Set('st'); ro=rd.CreateOutput('result',V.Float2); X={}
        for kx,cs in(('color','sRGB'),('orm','raw'),('normal','raw')): t=UsdShade.Shader.Define(st,M+'/'+kx); t.CreateIdAttr('UsdUVTexture'); t.CreateInput('file',V.Asset).Set('./'+fs[kx]); t.CreateInput('sourceColorSpace',V.Token).Set(cs); t.CreateInput('st',V.Float2).ConnectToSource(ro); X[kx]=t
        X['normal'].CreateInput('scale',V.Float4).Set(Gf.Vec4f(2,2,2,1)); X['normal'].CreateInput('bias',V.Float4).Set(Gf.Vec4f(-1,-1,-1,0))
        for a,t,kx,ch,ot in(('diffuseColor',V.Color3f,'color','rgb',V.Float3),('roughness',V.Float,'orm','g',V.Float),('metallic',V.Float,'orm','b',V.Float),('normal',V.Normal3f,'normal','rgb',V.Float3)): J(a,t).ConnectToSource(X[kx].CreateOutput(ch,ot))
    else: J('diffuseColor',V.Color3f,Gf.Vec3f(*col)); J('roughness',V.Float,rough)
    z=x.CreateOutput('out',V.Token); [y.ConnectToSource(z) for y in (m.CreateSurfaceOutput('mdl'),m.CreateDisplacementOutput('mdl'),m.CreateVolumeOutput('mdl'))]; m.CreateSurfaceOutput().ConnectToSource(p.CreateOutput('surface',V.Token)); return m
paint=mat('Painted',True,(1,1,1),.3,True); snow=mat('HorseSnow',False,(.88,.91,.96),.6,False)
p=st.OverridePrim('/Rocking_horse/Mesh'); UsdShade.MaterialBindingAPI.Apply(p).Bind(paint,UsdShade.Tokens.strongerThanDescendants)
m=UsdGeom.Mesh.Define(st,'/Rocking_horse/Snow'); m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(Q)); m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(f.astype(np.int32).ravel())); m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f),3,np.int32))); m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(vn.astype(np.float32))); m.SetNormalsInterpolation('vertex'); m.CreateSubdivisionSchemeAttr('none'); m.CreateDoubleSidedAttr(True); UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(snow); st.GetRootLayer().Save()
