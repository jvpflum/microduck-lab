# Quick stills with usdrecord. usage: preview.py tag name=eyex,eyey,eyez,tgtx,tgty,tgtz,focal ...   reads pv/<tag>/horse.usdc
import sys,subprocess,numpy as np
from concurrent.futures import ThreadPoolExecutor as T
t=sys.argv[1]; V={k.split('=')[0]:[float(x) for x in k.split('=')[1].split(',')] for k in sys.argv[2:]}
def look(e,c):
    e,c=np.array(e,float),np.array(c,float); z=(e-c)/np.linalg.norm(e-c); x=np.cross([0,0,1],z); x/=np.linalg.norm(x); y=np.cross(z,x); return '((%s),(%s),(%s),(%s))'%tuple(','.join('%.6f'%q for q in r)+',%d'%w for r,w in((x,0),(y,0),(z,0),(e,1)))
def go(k):
    v=V[k]; open('pv/%s_%s.usda'%(t,k),'w').write('#usda 1.0\n(\n upAxis="Z"\n metersPerUnit=1\n)\ndef Xform "B" (references=@./%s/horse.usdc@) {}\ndef Camera "Cam" {\n float focalLength=%g\n float horizontalAperture=36\n float verticalAperture=27\n float2 clippingRange=(0.01,100)\n matrix4d xformOp:transform=%s\n uniform token[] xformOpOrder=["xformOp:transform"]\n}\n'%(t,v[6],look(v[:3],v[3:6])))
    subprocess.run(['usdrecord','--camera','Cam','--imageWidth','1000','pv/%s_%s.usda'%(t,k),'pv/%s_%s.png'%(t,k)],capture_output=True); return k
print(list(T(3).map(go,V)))
