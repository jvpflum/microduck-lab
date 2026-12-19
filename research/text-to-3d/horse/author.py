# Writes the finished horse as USD. usage: author.py body.npz parts.npz outdir [tex]   (materials carry both an Omniverse and a plain preview version)
import sys,os,numpy as np
from pxr import Usd,UsdGeom,UsdShade,Sdf,Gf,Vt
d=np.load(sys.argv[1]); q=np.load(sys.argv[2]); out=sys.argv[3]; os.makedirs(out,exist_ok=True); tex=len(sys.argv)>4; F_=Sdf.ValueTypeNames; fl=float(q['floor'])
S=Usd.Stage.CreateNew(out+'/horse.usdc'); UsdGeom.SetStageUpAxis(S,'Z'); UsdGeom.SetStageMetersPerUnit(S,1); R=UsdGeom.Xform.Define(S,'/Horse'); S.SetDefaultPrim(R.GetPrim()); UsdGeom.Scope.Define(S,'/Horse/Looks'); M={}
# colour, roughness, metal, clear coat, the scene's own tile (folder, scale, bump)
DEF=dict(SleighRed=((.42,.008,.012),.28,0,1,None),SaddleRed=((.30,.006,.010),.38,0,1,None),Gold=((1.,.62,.20),.22,1,0,None),VelvetGreen=((.01,.13,.05),.85,0,0,('velour_velvet',8,1)),Leather=((.20,.035,.018),.45,0,0,None),SnowCap=((.88,.91,.96),.6,0,0,('lumps',5,1)),Eye=((.012,.007,.005),.06,0,1,None),Body=((.80,.62,.40),.30,0,1,None),Hair=((.085,.028,.014),.34,0,1,None),Hoof=((.035,.012,.008),.22,0,1,None))
PH=os.environ.get('XMAS_PH','../assets/ph/')   # tiling textures of the sleigh scene, relative to horse.usdc
def mat(n):
    c,r,m,coat,tile=DEF[n]; p='/Horse/Looks/'+n; X=UsdShade.Material.Define(S,p); s=UsdShade.Shader.Define(S,p+'/S'); k='OmniPBR_ClearCoat' if coat else 'OmniPBR'; s.SetSourceAsset(k+'.mdl','mdl'); s.SetSourceAssetSubIdentifier(k,'mdl'); I=lambda a,t,v,cs=None:(lambda i:(i.Set(v),cs and i.GetAttr().SetColorSpace(cs)))(s.CreateInput(a,t))
    I('diffuse_color_constant',F_.Color3f,Gf.Vec3f(*c)); I('reflection_roughness_constant',F_.Float,r); I('metallic_constant',F_.Float,float(m)); u=UsdShade.Shader.Define(S,p+'/P'); u.CreateIdAttr('UsdPreviewSurface'); ui=lambda a,t,v:u.CreateInput(a,t).Set(v)
    ui('diffuseColor',F_.Color3f,Gf.Vec3f(*c)); ui('roughness',F_.Float,r); ui('metallic',F_.Float,float(m)); ui('clearcoat',F_.Float,.8*coat); ui('clearcoatRoughness',F_.Float,.06)
    if coat: I('enable_clearcoat',F_.Bool,True); I('clearcoat_weight',F_.Float,.8); I('clearcoat_reflection_roughness',F_.Float,.06)
    if tile: I('normalmap_texture',F_.Asset,Sdf.AssetPath(PH+tile[0]+'/nor_gl.jpg' if tile[0]!='lumps' else PH+tile[0]+'/nor_gl.png')); I('bump_factor',F_.Float,float(tile[2])); I('project_uvw',F_.Bool,True); I('world_or_object',F_.Bool,False); I('texture_scale',F_.Float2,Gf.Vec2f(tile[1],tile[1]))
    if tex and n in('Body','Hair','Hoof'):
        t='./textures/body_'; I('diffuse_color_constant',F_.Color3f,Gf.Vec3f(1)); I('diffuse_texture',F_.Asset,Sdf.AssetPath(t+'color.png'),'sRGB'); I('normalmap_texture',F_.Asset,Sdf.AssetPath(t+'normal.png'),'raw'); I('bump_factor',F_.Float,1.); I('reflectionroughness_texture',F_.Asset,Sdf.AssetPath(t+'rough.png'),'raw'); I('reflection_roughness_texture_influence',F_.Float,1.)
        st=UsdShade.Shader.Define(S,p+'/st'); st.CreateIdAttr('UsdPrimvarReader_float2'); st.CreateInput('varname',F_.Token).Set('st'); so=st.CreateOutput('result',F_.Float2)
        for nm,f,cs,ty,o in(('diffuseColor','color','sRGB',F_.Color3f,'rgb'),('normal','normal','raw',F_.Normal3f,'rgb'),('roughness','rough','raw',F_.Float,'r')):
            w=UsdShade.Shader.Define(S,p+'/T'+f); w.CreateIdAttr('UsdUVTexture'); w.CreateInput('file',F_.Asset).Set(t+f+'.png'); w.CreateInput('sourceColorSpace',F_.Token).Set(cs); w.CreateInput('st',F_.Float2).ConnectToSource(so)
            if f=='normal': w.CreateInput('scale',F_.Float4).Set(Gf.Vec4f(2,2,2,1)); w.CreateInput('bias',F_.Float4).Set(Gf.Vec4f(-1,-1,-1,0))
            u.CreateInput(nm,ty).ConnectToSource(w.CreateOutput(o,F_.Float3 if o=='rgb' else F_.Float))
    o=s.CreateOutput('out',F_.Token); [x.ConnectToSource(o) for x in(X.CreateSurfaceOutput('mdl'),X.CreateVolumeOutput('mdl'),X.CreateDisplacementOutput('mdl'))]; X.CreateSurfaceOutput().ConnectToSource(u.CreateOutput('surface',F_.Token)); M[n]=X; return X
def mesh(p,v,f,m,n=None,uv=None):
    g=UsdGeom.Mesh.Define(S,p); v=v.astype(np.float32).copy(); v[:,2]-=fl; g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v)); g.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(f.astype(np.int32).ravel())); g.CreateFaceVertexCountsAttr(Vt.IntArray(len(f),f.shape[1])); g.CreateSubdivisionSchemeAttr('none'); g.CreateDoubleSidedAttr(True); g.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float,v.min(0))),Gf.Vec3f(*map(float,v.max(0)))]))
    if n is None:
        a=np.cross(v[f[:,2]]-v[f[:,0]],v[f[:,3]]-v[f[:,1]]); n=np.zeros_like(v); [np.add.at(n,f[:,k],a) for k in range(4)]
        _,w=np.unique(np.round(v,6),axis=0,return_inverse=True); w=w.ravel(); z=np.zeros((w.max()+1,3)); np.add.at(z,w,n); n=z[w]; n/=np.linalg.norm(n,axis=1)[:,None]+1e-20
    g.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(n.astype(np.float32))); g.SetNormalsInterpolation('vertex')
    if uv is not None: pv=UsdGeom.PrimvarsAPI(g).CreatePrimvar('st',F_.TexCoord2fArray,'vertex'); pv.Set(Vt.Vec2fArray.FromNumpy(uv.astype(np.float32)))
    UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(M.get(m) or mat(m))
nm=[str(x) for x in q['names']]; mt=[str(x) for x in q['mats']]
for i,(a,b) in enumerate(zip(nm,mt)):
    v,f=q['v%d'%i],q['f%d'%i]; c=np.cross(v[f[:,2]]-v[f[:,0]],v[f[:,3]]-v[f[:,1]]); ce=v[f].mean(1); vol=(ce*c).sum(); f=f if vol>0 else f[:,::-1]; mesh('/Horse/'+a,v,f,b)
fp=np.sort(d['part'][d['w']][d['F']],1)[:,1]
for k,b in((0,'Body'),(1,'Hair'),(2,'Hoof')):
    f=d['F'][fp==k]
    if len(f): u,iv=np.unique(f,return_inverse=True); mesh('/Horse/carving_'+b,d['P'][u],iv.reshape(-1,3),b,d['N'][u],d['uv'][u])
S.GetRootLayer().Save(); print('saved',out,'height',round(float(d['P'][:,2].max()-fl),3))
