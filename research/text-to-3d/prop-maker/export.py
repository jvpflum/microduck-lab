"""Raw Pixal3D GLBs -> finished prop files (GLB, light GLB, USD folder, USDZ).
usage: export.py SRC_HI SRC_LO OUTDIR SETTINGS_JSON      prints one JSON line
settings: name, metal (bool), level (true/false/null=auto), height_cm
The mesh in the GLBs is untouched: turn, size and floor position are node values, so this can be re-run on its own output.
USD points are baked: metres, Z up, standing on the origin."""
import io,json,os,re,struct,sys
import numpy as np
from PIL import Image
from scipy.spatial import ConvexHull
from pxr import Gf,Kind,Sdf,Usd,UsdGeom,UsdShade,UsdUtils,UsdValidation,Vt
Image.MAX_IMAGE_PIXELS=None
CT={5121:np.uint8,5123:np.uint16,5125:np.uint32,5126:np.float32}; NC={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4}

def load(f):
    b=open(f,'rb').read()
    if b[:4]!=b'glTF': raise SystemExit('not a GLB: '+f)
    n=struct.unpack_from('<I',b,12)[0]; return json.loads(b[20:20+n]),b[28+n:]
def acc(j,d,i):
    a=j['accessors'][i]; v=j['bufferViews'][a['bufferView']]; c=NC[a['type']]
    if v.get('byteStride'): raise SystemExit('interleaved GLB not supported')
    x=np.frombuffer(d,CT[a['componentType']],a['count']*c,v.get('byteOffset',0)+a.get('byteOffset',0))
    return x.reshape(-1,c) if c>1 else x
def image(j,d,tex):
    v=j['bufferViews'][j['images'][j['textures'][tex['index']]['source']]['bufferView']]
    return d[v.get('byteOffset',0):v.get('byteOffset',0)+v['byteLength']]
def write(f,j,d):
    d=bytes(d)+b'\0'*(-len(d)%4); j['buffers']=[{'byteLength':len(d)}]
    s=json.dumps(j,separators=(',',':')).encode(); s+=b' '*(-len(s)%4)
    with open(f,'wb') as o: o.write(struct.pack('<III',0x46546C67,2,28+len(s)+len(d))+struct.pack('<II',len(s),0x4E4F534A)+s+struct.pack('<II',len(d),0x004E4942)+d)

def base_turn(X):
    """quaternion that puts the widest base (within 35 deg of down) on the floor, and its angle"""
    h=ConvexHull(X); H=X[h.vertices].astype(float); size=np.ptp(X,0).max(); best=(0,None)
    for n in np.unique(np.round(h.equations[:,:3],3),axis=0):
        n=n/np.linalg.norm(n)
        if -n[1]<np.cos(np.radians(35)): continue
        s=H@n; c=H[s>s.max()-.015*size]; u=np.cross(n,[1,0,0]); u/=np.linalg.norm(u); w=np.cross(n,u)
        try: a=ConvexHull(np.c_[c@u,c@w]).volume
        except Exception: continue
        if a>best[0]: best=(a,n)
    if best[1] is None: return np.array([0,0,0,1.]),0.
    n=best[1]; t=np.array([0,-1.,0]); q=np.r_[np.cross(n,t),1+n@t]; q/=np.linalg.norm(q)
    return q,float(np.degrees(np.arccos(np.clip(n@t,-1,1))))
def mat(q):
    x,y,z,w=q; return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

def finish(src,dst,q,s,t,metal,name,shrink=None):
    j,d=load(src); j.get('asset',{}).pop('extras',None)
    for nd in j['nodes']:
        if 'mesh' in nd:
            nd.pop('matrix',None); nd.update(rotation=q.tolist(),scale=[s]*3,translation=t.tolist(),name=name)
    for m in j['materials']:
        m['name']=name+'_mat'; m.setdefault('pbrMetallicRoughness',{})['metallicFactor']=1.0 if metal else 0.0
    ims={im['bufferView']:im for im in j.get('images',[])}; out=bytearray()
    for i,v in enumerate(j['bufferViews']):
        x=d[v.get('byteOffset',0):v.get('byteOffset',0)+v['byteLength']]
        if shrink and i in ims:
            im=Image.open(io.BytesIO(x)).convert('RGB')
            if im.width>shrink: im=im.resize((shrink,shrink),Image.LANCZOS)
            o=io.BytesIO(); im.save(o,'JPEG',quality=88,subsampling=0); x=o.getvalue(); ims[i]['mimeType']='image/jpeg'
        out+=b'\0'*(-len(out)%4); v['byteOffset']=len(out); v['byteLength']=len(x); out+=x
    write(dst,j,out)

def usd(src,stagefile,texdir,q,s,t,metal,name,zup,jpeg=None):
    j,d=load(src); p=j['meshes'][0]['primitives'][0]; A=p['attributes']; R=mat(q)
    if zup: Z=np.array([[1,0,0],[0,0,-1],[0,1,0.]]); R=Z@R; t=Z@t
    P=(acc(j,d,A['POSITION'])@R.T*s+t).astype(np.float32); N=(acc(j,d,A['NORMAL'])@R.T).astype(np.float32)
    uv=acc(j,d,A['TEXCOORD_0']).astype(np.float32).copy(); uv[:,1]=1-uv[:,1]
    F=acc(j,d,p['indices']).astype(np.int32); assert len(F)%3==0
    os.makedirs(texdir,exist_ok=True); m=j['materials'][p.get('material',0)]; pbr=m['pbrMetallicRoughness']; rel=os.path.basename(texdir); files={}
    for key,tx in (('color',pbr.get('baseColorTexture')),('orm',pbr.get('metallicRoughnessTexture') or m.get('occlusionTexture')),('normal',m.get('normalTexture'))):
        if not tx: continue
        raw=image(j,d,tx); im=Image.open(io.BytesIO(raw))
        if jpeg:
            im=im.convert('RGB'); im=im.resize((jpeg,jpeg),Image.LANCZOS) if im.width>jpeg else im; fn=f'{name}_{key}.jpg'; im.save(f'{texdir}/{fn}',quality=90,subsampling=0)
        else:
            fn=f'{name}_{key}.'+('jpg' if im.format=='JPEG' else 'png'); open(f'{texdir}/{fn}','wb').write(raw)
        files[key]=f'./{rel}/{fn}'
    if os.path.exists(stagefile): os.remove(stagefile)
    st=Usd.Stage.CreateNew(stagefile); UsdGeom.SetStageUpAxis(st,UsdGeom.Tokens.z if zup else UsdGeom.Tokens.y); UsdGeom.SetStageMetersPerUnit(st,1.0)
    root=UsdGeom.Xform.Define(st,'/'+name); st.SetDefaultPrim(root.GetPrim()); Usd.ModelAPI(root).SetKind(Kind.Tokens.component)
    g=UsdGeom.Mesh.Define(st,f'/{name}/Mesh'); g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(P)); g.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(F))
    g.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(F)//3,3,np.int32))); g.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(N)); g.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    g.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none); g.CreateExtentAttr([Gf.Vec3f(*map(float,P.min(0))),Gf.Vec3f(*map(float,P.max(0)))]); g.CreateDoubleSidedAttr(bool(m.get('doubleSided')))
    UsdGeom.PrimvarsAPI(g).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,UsdGeom.Tokens.vertex).Set(Vt.Vec2fArray.FromNumpy(uv))
    M=f'/{name}/Looks/{name}_mat'; UsdGeom.Scope.Define(st,f'/{name}/Looks'); mt=UsdShade.Material.Define(st,M); sh=UsdShade.Shader.Define(st,M+'/Surface'); sh.CreateIdAttr('UsdPreviewSurface')
    rd=UsdShade.Shader.Define(st,M+'/UV'); rd.CreateIdAttr('UsdPrimvarReader_float2'); rd.CreateInput('varname',Sdf.ValueTypeNames.String).Set('st'); ro=rd.CreateOutput('result',Sdf.ValueTypeNames.Float2)
    V=Sdf.ValueTypeNames
    def tex(k,space):
        x=UsdShade.Shader.Define(st,f'{M}/{k}'); x.CreateIdAttr('UsdUVTexture'); x.CreateInput('file',V.Asset).Set(files[k]); x.CreateInput('sourceColorSpace',V.Token).Set(space)
        x.CreateInput('st',V.Float2).ConnectToSource(ro); [x.CreateInput(w,V.Token).Set('repeat') for w in ('wrapS','wrapT')]; return x
    if 'color' in files: sh.CreateInput('diffuseColor',V.Color3f).ConnectToSource(tex('color','sRGB').CreateOutput('rgb',V.Float3))
    mi=sh.CreateInput('metallic',V.Float)
    if 'orm' in files:
        o=tex('orm','raw'); sh.CreateInput('roughness',V.Float).ConnectToSource(o.CreateOutput('g',V.Float))
        if m.get('occlusionTexture'): sh.CreateInput('occlusion',V.Float).ConnectToSource(o.CreateOutput('r',V.Float))
        if metal: mi.ConnectToSource(o.CreateOutput('b',V.Float))
    if not metal or 'orm' not in files: mi.Set(0.0)
    if 'normal' in files:
        n=tex('normal','raw'); n.CreateInput('scale',V.Float4).Set(Gf.Vec4f(2,2,2,1)); n.CreateInput('bias',V.Float4).Set(Gf.Vec4f(-1,-1,-1,0)); sh.CreateInput('normal',V.Normal3f).ConnectToSource(n.CreateOutput('rgb',V.Float3))
    mt.CreateSurfaceOutput().ConnectToSource(sh.CreateOutput('surface',V.Token)); UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mt); st.GetRootLayer().Save()
    return len(F)//3
def check(f):
    r=UsdValidation.ValidationRegistry(); c=UsdValidation.ValidationContext(r.GetOrLoadAllValidators())
    return [f'{os.path.basename(f)}: {e.GetName()}: {e.GetMessage()}'[:300] for e in c.Validate(Usd.Stage.Open(f))]

def main():
    hi,lo,out,S=sys.argv[1],sys.argv[2],sys.argv[3],json.loads(sys.argv[4]); import shutil
    name=re.sub(r'\W+','_',S['name'],flags=re.A).strip('_')[:40] or 'prop'; name='_'+name if name[0].isdigit() else name
    j,d=load(hi); pr=j['meshes'][0]['primitives'][0]; X=acc(j,d,pr['attributes']['POSITION']).astype(float)
    q,ang=base_turn(X); lv=S.get('level'); lv=(ang<15) if lv is None else bool(lv)   # a big turn means a rocker or an odd base, so leave it
    if not lv: q=np.array([0,0,0,1.])
    Y=X@mat(q).T; s=float(S['height_cm'])/100/np.ptp(Y[:,1]); a,b=Y.min(0)*s,Y.max(0)*s; t=np.array([-(a[0]+b[0])/2,-a[1],-(a[2]+b[2])/2]); metal=bool(S.get('metal'))
    os.makedirs(out,exist_ok=True)
    finish(hi,f'{out}/{name}.glb',q,s,t,metal,name); finish(lo,f'{out}/{name}_light.glb',q,s,t,metal,name,2048)
    tris=usd(hi,f'{out}/usd/{name}.usd' if os.makedirs(f'{out}/usd',exist_ok=True) is None else '',f'{out}/usd/textures',q,s,t,metal,name,True)
    w=f'{out}/_z'; os.makedirs(w,exist_ok=True); usd(lo,f'{w}/{name}.usdc',f'{w}/textures',q,s,t,metal,name,False,2048)
    z=f'{out}/{name}.usdz'; ok=UsdUtils.CreateNewARKitUsdzPackage(f'{w}/{name}.usdc',z); shutil.rmtree(w)
    bad=check(f'{out}/usd/{name}.usd')+check(z)
    if not ok: bad.append('usdz packaging failed')
    print(json.dumps(dict(name=name,tilt=round(ang,1),level=lv,metal=metal,height_cm=S['height_cm'],size_cm=[round(float(v)*100,1) for v in (b-a)],tris=tris,problems=bad)))
main()
