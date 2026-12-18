# The red home lab rack: 22U cabinet, faceplates drawn by the digital twin, wrapped in Christmas lights. exec'd by build_scene.py
def uvmat(n,tex,rough=.35,metal=.35,ei=0):
    pbr(n,(1,1,1),rough,metal); s=UsdShade.Shader(S.GetPrimAtPath('/World/Looks/'+n+'/S')); s.CreateInput('diffuse_texture',F.Asset).Set(Sdf.AssetPath(u(tex)))
    if ei: s.CreateInput('enable_emission',F.Bool).Set(True); s.CreateInput('emissive_color',F.Color3f).Set(Gf.Vec3f(1,1,1)); s.CreateInput('emissive_color_texture',F.Asset).Set(Sdf.AssetPath(u(tex))); s.CreateInput('emissive_intensity',F.Float).Set(float(ei))
uvmat('RackFace',T+r'\rack_front.png',.34,.30,9); pbr('RackBlack',(.035,.035,.04),.42,.35); pbr('RackRed',(.50,.006,.012),.25,.2,coat=True); pbr('RedGlow',(1,.02,.02),.4,emis=(1,.012,.02),ei=1500)
for n,c in dict(LedBlue=(.12,.45,1),LedGreen=(.1,1,.25),LedAmber=(1,.5,.08)).items(): pbr(n,c,.4,emis=c,ei=5200)
RK='/World/Rack'; rx,ry=-.46,1.02; rz0=float(H(rx,ry,False))-.015; xf(RK,trs((rx,ry,rz0),rz=12))   # front faces -Y, turned towards the camera
def bx(n,c,s,m):
    x,y,z=[q/2 for q in s]; v=[(c[0]+i*x,c[1]+j*y,c[2]+k*z) for i in(-1,1) for j in(-1,1) for k in(-1,1)]
    return mesh(RK+'/'+n,v,[(0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3)],m)
W2,DP,U_=.30,.40,.04445; HB=.055; HT=HB+22*U_; TOP=HT+.055
bx('base',(0,DP,HB/2),(.60,.80,HB),'RackRed'); bx('top',(0,DP,(HT+TOP)/2),(.60,.80,TOP-HT),'RackRed'); bx('back',(0,.79,(HB+HT)/2),(.60,.02,HT-HB),'RackBlack')
for s in(-1,1):
    bx('side%d'%(s+1),(s*.292,DP,(HB+HT)/2),(.016,.76,HT-HB),'RackBlack'); bx('post%d'%(s+1),(s*.2755,.02,(HB+HT)/2),(.049,.04,HT-HB),'RackRed')
    for q in(.02,.78): bx('edge%d_%d'%(s+1,int(q*100)),(s*.294,q,(HB+HT)/2),(.014,.044,HT-HB),'RackRed')
    tube(RK+'/glow%d'%(s+1),[(s*.2475,-.003,HB+.01+(HT-HB-.02)*i/10) for i in range(11)],.0032,'RedGlow',8)
tube(RK+'/glowT',[(-.2475+.495*i/10,-.003,HT-.004) for i in range(11)],.0032,'RedGlow',8); tube(RK+'/glowB',[(-.2475+.495*i/10,-.003,HB+.004) for i in range(11)],.0032,'RedGlow',8)
# one plate per device, each sitting at its own depth, textured from the twin
DEV=[(22,1,.030),(21,1,.004),(20,1,.000),(19,1,.006),(18,1,.001),(17,1,.006),(16,1,.002),(15,1,.010),(13,2,.004),(11,2,-.004),(10,1,.004),(8,2,.004),(6,2,.004),(5,1,.003),(3,2,-.006),(1,2,-.002)]
for k,(u0,h,dy) in enumerate(DEV):
    z0=HB+(u0-1)*U_+.0006; z1=HB+(u0-1+h)*U_-.0006; a0=.2413; y0=.012+dy; g=mesh(RK+'/dev%d'%k,[(-a0,y0,z0),(a0,y0,z0),(a0,y0,z1),(-a0,y0,z1)],[(0,1,2,3)],'RackFace'); v0,v1=(z0-HB)/(22*U_),(z1-HB)/(22*U_); pv=UsdGeom.PrimvarsAPI(g).CreatePrimvar('st',F.TexCoord2fArray,'vertex'); pv.Set(Vt.Vec2fArray([Gf.Vec2f(0,v0),Gf.Vec2f(1,v0),Gf.Vec2f(1,v1),Gf.Vec2f(0,v1)]))
    bx('body%d'%k,(0,y0+.16,(z0+z1)/2),(.44,.318,z1-z0),'RackBlack')
# status lights on the switch ports (px in the twin's 600-wide drawing; x from left, y inside the U)
def led(n,P,m):
    L=[((px/600-.5)*.4826,.0085,HB+(u0-py/55)*U_) for u0,px,py in P]; inst(RK+'/'+n,[sph(m,8)],L,np.zeros(len(L)),np.full(len(L),.0011))
led('ledA',[(18,96+i*16.9,20) for i in range(0,24,1) if i%3!=1]+[(20,391+i*19,9) for i in range(4)],'LedGreen'); led('ledB',[(18,96+i*16.9,20) for i in range(1,24,3)]+[(16,460+i*26,9) for i in range(4)]+[(12,100+i*130,14) for i in range(3)]+[(11,52+i*130,8) for i in range(4)],'LedBlue')
for s,I in((-1,2600),(1,2600)):
    l=UsdLux.SphereLight.Define(S,RK+'/gl%d'%(s+1)); l.CreateRadiusAttr(.03); l.CreateIntensityAttr(I); l.CreateColorAttr(Gf.Vec3f(1,.03,.05)); l.AddTranslateOp().Set(V3(s*.36,-.10,.35))
# snow cap
m=44; gx2=np.linspace(-.312,.312,m); gy2=np.linspace(-.014,.812,m); XX,YY=np.meshgrid(gx2,gy2,indexing='ij'); e=np.minimum(.312-np.abs(XX),np.minimum(YY+.014,.812-YY)); hh=.040*(1-np.exp(-np.clip(e,0,1)/.022))*(1+.22*np.sin(9*XX+1)*np.cos(8*YY)+.10*np.sin(23*XX+17*YY)); ZZ=TOP-.004+hh-np.where(e<.004,.010+.008*np.sin(40*XX+33*YY),0); a1,a2=np.gradient(ZZ,gx2,axis=0),np.gradient(ZZ,gy2,axis=1); NN=np.dstack([-a1,-a2,np.ones_like(ZZ)]); NN/=np.linalg.norm(NN,axis=2)[...,None]; ii,jj=np.meshgrid(np.arange(m-1),np.arange(m-1),indexing='ij'); q=(ii*m+jj).ravel(); mesh(RK+'/cap',np.dstack([XX,YY,ZZ]).reshape(-1,3),np.stack([q,q+m,q+m+1,q+1],1),'SnowPlain',4,NN.reshape(-1,3))
# Christmas lights: swagged down both posts, zig-zag across the red blanks, one loop round the roof line
def strand(n,C,gap=.052,off=.011,sz=.0088):
    C=np.asarray(C); tube(RK+'/w_'+n,C,.0016,'Wire',6); L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C,axis=0),axis=1))]; e=np.arange(.015,L[-1],gap); P=np.c_[[np.interp(e,L,C[:,i]) for i in range(3)]].T; P[:,1]-=off*.6; P[:,2]-=off*.8; inst(RK+'/b_'+n,[sph('Bulb'+c,12) for c in('Red','Gold','Green','Gold','Blue')],P,(np.arange(len(P))+len(n))%5,np.full(len(P),sz))
t=np.linspace(0,1,400)
ang=t*2*math.pi*7; strand('postL',np.c_[-.2755+.036*np.cos(ang),.0-.012-.028*np.abs(np.sin(ang))**.5*np.sign(np.sin(ang)).clip(0,1),HT-.01-(HT-HB-.03)*t]); strand('postR',np.c_[.2755+.036*np.cos(ang+1),.0-.012-.028*np.abs(np.sin(ang+1))**.5*np.sign(np.sin(ang+1)).clip(0,1),HT-.01-(HT-HB-.03)*t])
sw=lambda x,n,d:d*np.abs(np.sin(x*math.pi*n)); strand('roof',np.c_[-.305+.61*t,np.full(400,-.018),TOP-.006-sw(t,5,.045)],.045)
strand('swag1',np.c_[-.25+.5*t,np.full(400,-.012),HB+10.1*U_-.07*np.sin(t*math.pi)-.03*t],.05); strand('swag2',np.c_[.25-.5*t,np.full(400,-.012),HB+7.6*U_-.08*np.sin(t*math.pi)],.05)
strand('sideR',np.c_[np.full(400,.306),.0+.78*t,TOP-.02-sw(t,3,.09)],.055,0)
for q_,h_ in((.80,.10),(.56,.10),(.32,.10)): strand('side%d'%int(q_*100),np.c_[np.full(400,.306),.0+.78*t,TOP*q_+.05*np.cos(t*math.pi)-sw(t,2,h_)],.055,0)
# star on the snow cap, wreath-green garland bow left to the hat: the rack gets its own Santa hat
st=[];
for i in range(10): rr=.075 if i%2==0 else .031; aa=math.pi/2+i*math.pi/5; st.append((rr*math.cos(aa),0,rr*math.sin(aa)))
v=[(x,0,z) for x,_,z in st]+[(0,-.020,0),(0,.020,0)]; f=[(i,(i+1)%10,10) for i in range(10)]+[((i+1)%10,i,11) for i in range(10)]
pbr('StarGold',(1,.62,.18),.25,.8,emis=(1,.58,.16),ei=4200); xf(RK+'/star',trs((.0,.06,TOP+.118),s=1.15)); mesh(RK+'/star/m',v,f,'StarGold',3); tube(RK+'/starstem',[(0,.06,TOP+.01+.06*i/4) for i in range(5)],.004,'Gold',8)
print('rack top',round(rz0+TOP,3),flush=True)
