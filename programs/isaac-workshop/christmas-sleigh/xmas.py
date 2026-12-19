# More Christmas round the track: snowman, wreath, icicles, baubles, presents. exec'd by build_scene.py after rack.py
pbr('Carrot',(.95,.28,.03),.5); pbr('Coal',(.012,.012,.014),.5); pbr('Needle',(.012,.10,.035),.6); pbr('Ice',(.72,.86,1.),.06,coat=True)
for n_,c_ in dict(R=(.55,.008,.015),G=(1.,.62,.20),S=(.80,.83,.88)).items(): pbr('Bauble'+n_,c_,.12,.75,coat=True)
def one(path,m,c,s,seg=28,bump=0): xf(path,Gf.Matrix4d().SetScale(V3(*(s if hasattr(s,'__len__') else (s,s,s))))*Gf.Matrix4d().SetTranslate(V3(*c))); sph(m,seg,bump)(path+'/s')
# snowman, facing the cameras
sx_,sy_=.66,.82; sz_=float(H(sx_,sy_,False))-.02; SMN='/World/Snowman'; xf(SMN,trs((sx_,sy_,sz_),rz=-62))
one(SMN+'/b','SnowPack',(0,0,.135),(.155,.155,.145),48,.012); one(SMN+'/m','SnowPack',(0,0,.335),(.112,.112,.105),48,.012); one(SMN+'/h','SnowPack',(.004,0,.490),.080,48,.010)
for k,(y_,z_) in enumerate(((.027,.512),(-.027,.512))): one(SMN+'/eye%d'%k,'Coal',(.075,y_,z_),.0088,14)
for k in range(6): a_=(k-2.5)*.22; one(SMN+'/sm%d'%k,'Coal',(.076-.010*abs(a_),.040*math.sin(a_)*1.3,.470-.020*math.cos(a_)+.012),.0052,12)
for k,z_ in enumerate((.385,.335,.285)): one(SMN+'/bt%d'%k,'Coal',(.112-.018*abs(z_-.335)/.05*.5,0,z_),.0090,14)
th_=np.linspace(0,2*math.pi,15)[:-1]; mesh(SMN+'/nose',[(.074,.013*math.cos(q),.493+.013*math.sin(q)) for q in th_]+[(.150,.004,.486)],[(i,(i+1)%14,14) for i in range(14)],'Carrot',3)
prop(SMN+'/hat','hat',trs((-.004,0,.548),s=1.75,ry=-8)); fur(SMN+'/hat/fur'); tube(SMN+'/sc',[(.004+.090*math.cos(q),.090*math.sin(q),.424+.004*math.sin(2*q)) for q in np.linspace(math.pi,3*math.pi,60)],.0185,'KnitRed',14); tube(SMN+'/sc2',[(.086+.026*q,-.045-.012*q,.420-.145*q) for q in np.linspace(0,1,16)],.0150,'KnitRed',12)
for s in(-1,1):
    tube(SMN+'/arm%d'%(s+1),[(.01+.02*q,s*(.095+.155*q),.355+.13*q+.02*math.sin(5*q)) for q in np.linspace(0,1,12)],.0052,'Antler',8)
    for j,dz in enumerate((.05,-.004)): tube(SMN+'/f%d_%d'%(s+1,j),[(.027+.004*q,s*(.225+.045*q),.457+dz*q+.012*q) for q in np.linspace(0,1,5)],.0034,'Antler',6)
# wreath on the red blanks of the rack, with bow and lights
wz=HB+7.15*U_; n=5200; a_=rng.uniform(0,2*math.pi,n); b_=rng.uniform(0,2*math.pi,n); C=np.c_[.088*np.cos(a_),np.full(n,-.030),.088*np.sin(a_)+wz]; D_=np.c_[np.cos(a_)*np.cos(b_),np.sin(b_),np.sin(a_)*np.cos(b_)]; p0=C+D_*.007; tan=np.c_[-np.sin(a_),0*a_,np.cos(a_)]; p1=p0+(D_*.9+tan*.8+rng.normal(size=(n,3))*.35)*rng.uniform(.014,.026,n)[:,None]
g=UsdGeom.BasisCurves.Define(S,RK+'/wreath'); g.CreateTypeAttr('linear'); g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.stack([p0,p1],1).reshape(-1,3).astype(np.float32))); g.CreateCurveVertexCountsAttr(Vt.IntArray([2]*n)); g.CreateWidthsAttr(Vt.FloatArray.FromNumpy(np.tile(np.array([.0022,.0007],np.float32),n))); g.SetWidthsInterpolation('vertex'); bind(g.GetPrim(),'Needle')
tube(RK+'/wr0',[(.088*math.cos(q),-.030,.088*math.sin(q)+wz) for q in np.linspace(0,2*math.pi,50)],.011,'Needle',8)
inst(RK+'/wrb',[sph('BaubleR',18),sph('BaubleG',18)],[(.090*math.cos(q),-.052,.090*math.sin(q)+wz) for q in np.arange(11)*2*math.pi/11+.2],np.arange(11)%2,np.full(11,.0095)); inst(RK+'/wrl',[sph('BulbGold',12)],[(.087*math.cos(q),-.054,.087*math.sin(q)+wz) for q in np.arange(16)*2*math.pi/16],np.zeros(16),np.full(16,.0052))
for s in(-1,1):
    q=np.linspace(0,2*math.pi,24); L1=np.c_[s*(.030-.030*np.cos(q)),np.full(24,-.058),wz-.086+.019*np.sin(q)]; tube(RK+'/bw%d'%(s+1),L1,.0062,'VelvetRed',8); tube(RK+'/bt%d'%(s+1),[(s*(.004+.030*u_),-.056,wz-.090-.070*u_) for u_ in np.linspace(0,1,8)],.0062,'VelvetRed',8)
one(RK+'/bk','VelvetRed',(0,-.062,wz-.086),.011,16)
# icicles from the rack roof and the cabin-side edge
def icicles(path,A0,A1,n,lo,hi):
    v=[];f=[]; A0,A1=np.array(A0),np.array(A1)
    for i in range(n):
        c_=A0+(A1-A0)*((i+.5+rng.uniform(-.35,.35))/n); r_=rng.uniform(.0035,.0065); l_=rng.uniform(lo,hi)*(1.6 if rng.random()<.2 else 1); k0=len(v)
        for j,(w_,h_) in enumerate(((1.25,0),(.85,.25),(.5,.6),(.22,.88))): v+=[(c_[0]+r_*w_*math.cos(t_),c_[1]+r_*w_*math.sin(t_),c_[2]-l_*h_) for t_ in np.arange(8)*math.pi/4]
        v.append((c_[0],c_[1],c_[2]-l_)); f+=[(k0+j*8+q,k0+j*8+(q+1)%8,k0+(j+1)*8+q) for j in range(3) for q in range(8)]+[(k0+j*8+(q+1)%8,k0+(j+1)*8+(q+1)%8,k0+(j+1)*8+q) for j in range(3) for q in range(8)]+[(k0+24+q,k0+24+(q+1)%8,k0+32) for q in range(8)]
    v=np.array(v); mesh(path,v,f,'Ice',3)
icicles(RK+'/ice0',(-.30,-.010,TOP+.002),(.30,-.010,TOP+.002),26,.018,.055); icicles(RK+'/ice1',(.309,.0,TOP+.002),(.309,.78,TOP+.002),30,.018,.055)
# baubles and a star on the three lit trees, presents below them and round the rack
for q,(ti,h_,rb_) in enumerate(((0,1.38,.60),(1,1.6,.70),(3,1.3,.56))):
    _,x,y,s_,_=near[ti]; z0=float(H(x,y,False)); n=64; t_=rng.uniform(.06,.9,n)**1.15; an=rng.uniform(0,2*math.pi,n); R0=rb_*(1-t_)**.85+.028; inst('/World/Baubles%d'%q,[sph('BaubleR',20),sph('BaubleG',20),sph('BaubleS',20)],np.c_[x+R0*np.cos(an),y+R0*np.sin(an),z0+.10+t_*(h_-.12)],np.arange(n)%3,rng.uniform(.015,.024,n))
    xf('/World/TStar%d'%q,trs((x,y-.02,z0+h_+.085),rz=20,s=1.2)); mesh('/World/TStar%d/m'%q,v_star,f_star,'StarGold',3)
Pn=[(-.86,.86,0,20,0,1.5),(-.83,.98,1,70,3,1.5),(-.04,.90,5,-15,2,1.6),(.06,1.02,2,30,1,1.5),(-.02,.905,4,40,4,1.4),(.13,.84,3,10,0,1.3),(-.98,.74,4,50,2,1.3),
    (-1.05,1.80,0,15,1,2.2),(-.75,1.86,5,-30,0,2.2),(-1.35,1.84,2,40,2,2.0),(1.05,2.60,1,20,0,2.2),(.72,2.58,0,-25,4,2.2),(1.30,2.66,2,10,2,2.0),(2.05,.95,0,25,0,1.6),(2.20,.86,4,-20,1,1.5),(1.18,.72,5,35,2,1.4),(1.22,.71,4,-10,0,1.3)]
for k,(x,y,g_,rz_,c_,s_) in enumerate(Pn):
    z=float(H(x,y,False))-.004; z+= .04*1.6 if k==4 else .04*1.4 if k==16 else 0
    prop('/World/Deco%d'%k,'gift%d'%g_,trs((x,y,z),rz_,s_),{'Paper':['PaperRed','PaperGreen','PaperWhite','PaperBlue','PaperGold'][c_],'Ribbon':['Gold','Gold','SleighRed','Gold','SleighRed'][c_]})
for k,(x,y,rz_) in enumerate(((-.80,.70,200),(3.1,.5,170),(-2.75,.5,160))): prop('/World/CaneB%d'%k,'cane',trs((x,y,float(H(x,y,False))),rz_,.8,5))
print('xmas dressing ok',flush=True)
