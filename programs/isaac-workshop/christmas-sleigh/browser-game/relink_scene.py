"""Points a COPY of scene.usdc at local files. Run it in a folder holding src/; writes work.usdc.
XMAS_ROOT is the working folder the scene was built in, as written inside the file."""
from pxr import Sdf,UsdUtils,Usd,UsdGeom,UsdShade
import os,collections
R=os.path.abspath('src'); B=os.environ['XMAS_ROOT'].replace('\\','/').rstrip('/')+'/'
l=Sdf.Layer.FindOrOpen('src/scene.usdc')
def f(p):
    if p.endswith('microduck_allcollisions_backlash.usd'): return R+'/duck.usd'
    if p.startswith(B+'assets/ph/'): return R+'/ph/'+p[len(B+'assets/ph/'):]
    if 'assets/nv' in p: return ''
    if p.startswith(B): return R+'/'+p[len(B):]
    return p
UsdUtils.ModifyAssetPaths(l,f); l.Export('work.usdc')
S=Usd.Stage.Open('work.usdc'); A=collections.OrderedDict()
for p in S.Traverse():
    q=str(p.GetPath()).split('/'); k=q[2] if len(q)>2 else '-'; a=A.setdefault(k,[0]*5)
    if p.IsA(UsdGeom.Mesh):
        c=UsdGeom.Mesh(p).GetFaceVertexCountsAttr().Get(); a[0]+=1; a[1]+=(sum(c)-2*len(c)) if c else 0
    elif p.IsA(UsdGeom.PointInstancer): a[2]+=1; a[3]+=len(UsdGeom.PointInstancer(p).GetPositionsAttr().Get() or [])
    elif p.IsA(UsdGeom.BasisCurves): a[4]+=len(UsdGeom.BasisCurves(p).GetCurveVertexCountsAttr().Get() or [])
for k,v in A.items():
    if not k.startswith(('Tree','Pole')): print(k,*v)
for pth in ['/World/Duck4','/World/Sleigh']:
    for p in Usd.PrimRange(S.GetPrimAtPath(pth),Usd.TraverseInstanceProxies()):
        if p.IsA(UsdGeom.Mesh):
            m=UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0]; print(str(p.GetPath())[-110:],UsdGeom.Imageable(p).ComputePurpose(),UsdGeom.Imageable(p).ComputeVisibility(),len(UsdGeom.Mesh(p).GetFaceVertexCountsAttr().Get() or []),m.GetPath().name if m else None,[s.GetPrim().GetName() for s in UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Mesh(p))][:6])
