# Side and front view of the sorted body on a 10 cm grid, for reading off the numbers in land.json. usage: measure.py body.npz out.png
import sys,numpy as np
from PIL import Image,ImageDraw
d=np.load(sys.argv[1]); V,p=d['V'],d['part']; S=1500; o=np.full((1050,2250,3),255,np.uint8); r=np.argsort(-V[:,1]);
for ax,x0,w in((0,0,1),(1,1500,1)):
    r=np.argsort(-V[:,1] if ax==0 else V[:,0]); a=(x0+(V[r,ax]+(.45 if ax==0 else .22))*S*1.0).astype(int); b=(980-V[r,2]*S).astype(int); k=(a>=0)&(a<2250)&(b>=0)&(b<1050); c=np.array([[225,190,140],[90,45,25],[30,30,30]])[p[r]]*(.45+.55*np.clip(d['lum'][r]/.6,0,1))[:,None]; o[b[k],a[k]]=c[k]
I=Image.fromarray(o); D=ImageDraw.Draw(I)
for i in range(-4,5): x=(i*.1+.45)*S; D.line([x,0,x,1050],fill=(200,80,80)); D.text((x+3,5),'%.1f'%(i*.1),fill=(200,0,0))
for i in range(0,7): y=980-i*.1*S; D.line([0,y,2250,y],fill=(80,80,200)); D.text((3,y+3),'%.1f'%(i*.1),fill=(0,0,200))
I.save(sys.argv[2])
