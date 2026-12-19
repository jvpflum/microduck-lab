# Points a copied scene at the files beside it. Put the copy in SLEIGH_ROOT/Source-art first.
import os
from pxr import Sdf,UsdUtils,Usd,UsdGeom
R=os.environ.get('SLEIGH_ROOT','C:/Projects/MicroduckSleigh').replace('\\','/').rstrip('/')+'/'; D=R+'Source-art/'
MARK='/'+os.environ.get('XMAS_FOLDER','mdxmas')+'/'   # folder name of the XMAS_ROOT the scene was built in
def rm(p):
    if 'microduck_allcollisions' in p: return D+'duck.usd'
    if MARK+'assets/nv/' in p: return D+'assets/nv/'+p.split(MARK+'assets/nv/')[1]
    if MARK+'assets/ph/' in p: return D+'ph/'+p.split(MARK+'assets/ph/')[1]
    if MARK+'tree_' in p: return D+os.path.basename(p).replace('.usdc','_local.usdc')
    if MARK in p: return D+p.split(MARK)[1]
    return p
for f in ('tree_Colorado_Spruce','tree_Douglas_Fir','scene'):
    L=Sdf.Layer.FindOrOpen(D+f+'.usdc'); N=Sdf.Layer.CreateAnonymous('.usdc'); N.TransferContent(L); UsdUtils.ModifyAssetPaths(N,rm); N.Export(D+f+'_local.usdc')
s=Usd.Stage.Open(D+'scene_local.usdc')
miss=[p for p in UsdUtils.ComputeAllDependencies(D+'scene_local.usdc')[2]]; print('UNRESOLVED',miss)
