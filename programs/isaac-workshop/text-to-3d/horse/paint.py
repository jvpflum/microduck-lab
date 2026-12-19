# Paints the carving: plain colours per part, darker in the carved lines, wood grain on top. usage: paint.py body.npz tex_prefix outdir size
import sys,os,ctypes,numpy as np
from PIL import Image
from scipy import ndimage as nd
d=np.load(sys.argv[1]); T=sys.argv[2]; out=sys.argv[3]+'/textures/'; os.makedirs(out,exist_ok=True); A=int(sys.argv[4]); Image.MAX_IMAGE_PIXELS=None
P,N,uv=[np.ascontiguousarray(d[k],np.float32) for k in('P','N','uv')]; F=np.ascontiguousarray(d['F'][:int(d['npaint'])],np.int32); part=d['part'][d['w']]; X=np.ascontiguousarray(d['X'][d['w']],np.float32)
wd=np.asarray(Image.open('wood_nor.jpg').convert('RGB')).astype(np.float32)/255*2-1; wl=np.asarray(Image.open('wood_dif.jpg').convert('L').resize((wd.shape[1],wd.shape[0]))).astype(np.float32)/255; wl=wl/nd.uniform_filter(wl,255,mode='wrap')-1; z=np.clip(wd[...,2],.2,1)
WT=np.ascontiguousarray(np.dstack([wd[...,0]/z,-wd[...,1]/z,wl]),np.float32); DT=np.zeros((A,A,5),np.float32); cov=np.zeros((A,A),np.uint8); p_=lambda x:x.ctypes.data_as(ctypes.c_void_p)
ctypes.CDLL('./grain.so').grain(len(P),len(F),p_(P),p_(N),p_(uv),p_(F),A,p_(WT),WT.shape[0],ctypes.c_float(.196),p_(X),p_(DT),p_(cov))
ld=lambda n,m='RGB':Image.open(T+n+'.png').convert(m).resize((A,A),Image.BICUBIC); C,O,Nm=np.asarray(ld('color')),np.asarray(ld('orm')),np.asarray(ld('normal')); R=[np.zeros((A,A,3),np.uint8),np.zeros((A,A,3),np.uint8),np.zeros((A,A),np.uint8)]; pad=96; u8=lambda x:(x*255+.5).clip(0,255).astype(np.uint8)
lin=lambda c:np.where(np.array(c)<.0031308,np.array(c)*12.92,1.055*np.maximum(np.array(c),1e-9)**(1/2.4)-.055).astype(np.float32)
CB,CH,CF=lin((.72,.54,.33)),lin((.070,.024,.012)),lin((.030,.010,.007)); DK=lin((.20,.095,.040)); l=C[::16,::16].astype(np.float32).mean(2)/255; c0=cov[::16,::16]>0; h0=DT[::16,::16,3]>.5; mb,mh=np.median(l[c0&~h0]),np.median(l[c0&h0]) if (c0&h0).any() else .2
print('ao hist',np.histogram(O[::16,::16,0][c0],8,(0,256))[0]); print('cover %.2f'%cov.mean(),'median light body %.2f hair %.2f'%(mb,mh),'occlusion',np.percentile(O[::16,::16,0][c0],(2,25,50)).round())
for y in range(0,A,1024):
    a,b=max(0,y-pad),min(A,y+1024+pad); k=slice(y-a,y-a+min(1024,A-y)); ix=nd.distance_transform_edt(cov[a:b]==0,return_distances=False,return_indices=True); t=DT[a:b][ix[0],ix[1]]; lu=C[a:b].astype(np.float32).mean(2)/255; ao=O[a:b,:,0].astype(np.float32)/255; h,f=[nd.gaussian_filter(np.clip((t[...,j]-.40)/.2,0,1),1.5) for j in(3,4)]; bd=np.clip(1-h-f,0,1)
    cav=np.clip((.93-ao)/.55,0,1)**.8; rel=np.clip(lu/mb,.35,1.15); stain=np.clip(cav*.55+(1-rel)*.75,0,.85)*bd; base=CB*bd[...,None]+CH*h[...,None]+CF*f[...,None]; hl=np.clip(lu/mh,.5,2.1)*h+(1-h)
    col=base*(1-stain[...,None])+DK*stain[...,None]; col=col*hl[...,None]*(1+np.clip(t[...,2:3]*.26,-.11,.09)); n=Nm[a:b].astype(np.float32)/127.5-1; n[...,:2]+=t[...,:2]*.38; n/=np.linalg.norm(n,axis=2)[...,None]+1e-9; ro=.30*bd+.36*h+.22*f+stain*.22-t[...,2]*.2
    R[0][y:y+1024]=u8(col[k]); R[1][y:y+1024]=u8(n[k]*.5+.5); R[2][y:y+1024]=u8(np.clip(ro,.16,.7)[k])
for n,x in zip(('color','normal','rough'),R): Image.fromarray(x).save(out+'body_%s.png'%n,compress_level=3)
print('painted',A)
