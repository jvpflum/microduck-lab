# Minimal GLB writer: one mesh, one primitive per material name. Input is Z-up right-handed metres.
import json,struct,numpy as np
def write(path,parts,scale=1.):
    """parts: {material: (pos Nx3x3, nrm Nx3x3, uv Nx3x2)}"""
    buf=bytearray(); acc=[]; views=[]; prims=[]; mats=[]
    def add(a,typ,mm=False):
        a=np.ascontiguousarray(a,np.float32); views.append(dict(buffer=0,byteOffset=len(buf),byteLength=a.nbytes,target=34962)); buf.extend(a.tobytes())
        d=dict(bufferView=len(views)-1,componentType=5126,count=len(a),type=typ)
        if mm: d.update(min=[float(x) for x in a.min(0)],max=[float(x) for x in a.max(0)])
        acc.append(d); return len(acc)-1
    for m,(p,n,u) in parts.items():
        if not len(p): continue
        p=p.reshape(-1,3)*scale; n=n.reshape(-1,3); u=u.reshape(-1,2); n=n/np.maximum(np.linalg.norm(n,axis=1),1e-9)[:,None]
        yup=lambda v:np.c_[v[:,0],v[:,2],-v[:,1]]
        mats.append(dict(name=m)); prims.append(dict(attributes=dict(POSITION=add(yup(p),'VEC3',True),NORMAL=add(yup(n),'VEC3'),TEXCOORD_0=add(u,'VEC2')),material=len(mats)-1))
    name=path.replace('\\','/').split('/')[-1][:-4]
    J=json.dumps(dict(asset=dict(version='2.0'),scene=0,scenes=[dict(nodes=[0])],nodes=[dict(mesh=0,name=name)],meshes=[dict(name=name,primitives=prims)],materials=mats,accessors=acc,bufferViews=views,buffers=[dict(byteLength=len(buf))])).encode(); J+=b' '*(-len(J)%4)
    with open(path,'wb') as f: f.write(struct.pack('<III',0x46546C67,2,28+len(J)+len(buf))+struct.pack('<II',len(J),0x4E4F534A)+J+struct.pack('<II',len(buf),0x004E4942)+buf)
