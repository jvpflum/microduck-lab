# Over the top. exec'd by build_scene.py after xmas.py
for n_,c_,r_,m_ in(('NutBlue',(.015,.05,.28),.25,0),('NutRed',(.55,.01,.015),.22,0),('Skin',(.80,.46,.30),.5,0),('Ginger',(.36,.14,.04),.75,0),('Icing',(.93,.92,.90),.45,0),('PengB',(.018,.022,.032),.42,0),('Beak',(1.,.38,.02),.35,0),('TrainG',(.01,.22,.08),.2,0),('Steel',(.55,.56,.60),.3,.9),('Garland',(.015,.13,.045),.6,0)): pbr(n_,c_,r_,m_,coat=n_[:3] in('Nut','Gum','Tra'))
for n_,c_ in dict(GumR=(1,.03,.04),GumG=(.03,1,.14),GumY=(1,.55,.04),GumP=(1,.06,.62),GumB=(.05,.30,1)).items(): pbr(n_,tuple(.75*q for q in c_),.22,emis=c_,ei=900,coat=True)
pbr('SparkGold',(1,.75,.35),.4,emis=(1,.66,.24),ei=9000); pbr('SparkWhite',(.9,.95,1),.4,emis=(.75,.88,1),ei=9000)
for n_,t_ in(('NutBlue',(.015,.05,.28)),('NutRed',(.55,.01,.015)),('TrainG',(.01,.22,.08)),('Skin',(.80,.46,.30))): pbr(n_,t_,.34,0,tex='wood_table',scale=9,coat=True); UsdShade.Shader(S.GetPrimAtPath('/World/Looks/%s/S'%n_)).GetInput('bump_factor').Set(.45)   # painted wood
tmat('Ginger','ginger',(.86,.74,.62),.8,scale=7,bump=1.4); tmat('Icing','lumps',(.93,.92,.90),.42,scale=6,bump=.55); tmat('PengB','lumps',(.018,.022,.032),.55,scale=3.,bump=.9); tmat('PengW','lumps',(.90,.89,.87),.75,scale=3.,bump=.9)
def lathe(path,P,m,c=(0,0,0),n=28):
    n=max(n,48)
    P=np.asarray(P,float); a=np.arange(n)*2*math.pi/n; v=[(c[0]+r*math.cos(q),c[1]+r*math.sin(q),c[2]+z) for r,z in P for q in a]; d=np.gradient(P,axis=0); N=[]
    for i in range(len(P)): l=np.hypot(*d[i])+1e-9; N+=[(d[i][1]/l*math.cos(q),d[i][1]/l*math.sin(q),-d[i][0]/l) for q in a]
    return mesh(path,v,[(i*n+j,i*n+(j+1)%n,(i+1)*n+(j+1)%n,(i+1)*n+j) for i in range(len(P)-1) for j in range(n)],m,4,N)
def cyl(path,c,r,h,m,r2=None,n=28): r2=r if r2 is None else r2; e=min(.12*r,.12*h); return lathe(path,[(1e-4,0),(r-e,0),(r,e),(r2,h-e),(r2-e,h),(1e-4,h)],m,c,n)
def bo(path,c,s,m): x,y,z=[q/2 for q in s]; v=[(c[0]+i*x,c[1]+j*y,c[2]+k*z) for i in(-1,1) for j in(-1,1) for k in(-1,1)]; return mesh(path,v,[(0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3)],m)
B5=['BulbRed','BulbGold','BulbGreen','BulbGold','BulbBlue']
def lights(path,C,gap,sz,drop=.010,wire=True):
    C=np.asarray(C,float); L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C,axis=0),axis=1))]; e=np.arange(gap/2,L[-1],gap); P_=np.c_[[np.interp(e,L,C[:,i]) for i in range(3)]].T
    if wire: tube(path+'_w',C,.0017,'Wire',6)
    P_[:,2]-=drop; inst(path+'_b',[sph(b,12) for b in B5],P_,np.arange(len(P_))%5,np.full(len(P_),sz))
G0=lambda x,y:float(H(x,y,False))
# more lit trees, each with lights, baubles and a star
for q,ti in enumerate((1,2,4,9,10,11)):
    _,x,y,s_,_=near[ti]; h_,rb_=3.83*s_,1.67*s_; z0=G0(x,y); t_=np.linspace(.04,.96,900); R0=rb_*(1-t_)**.85+.02; an=t_*8*2*math.pi+q; C=np.c_[x+R0*np.cos(an),y+R0*np.sin(an),z0+.12+t_*(h_-.12)]; lights('/World/MT%d'%q,C,.085,.0105,0)
    n=56; t_=rng.uniform(.06,.9,n)**1.15; an=rng.uniform(0,2*math.pi,n); R0=rb_*(1-t_)**.85+.03; inst('/World/MB%d'%q,[sph('BaubleR',20),sph('BaubleG',20),sph('BaubleS',20)],np.c_[x+R0*np.cos(an),y+R0*np.sin(an),z0+.10+t_*(h_-.12)],np.arange(n)%3,rng.uniform(.018,.030,n)); xf('/World/MS%d'%q,trs((x,y-.02,z0+h_+.085),rz=20,s=1.3)); mesh('/World/MS%d/m'%q,v_star,f_star,'StarGold',3)
# garland arches over the track, wound with lights and topped with a star
for k,x in enumerate((-2.35,-1.62,2.75,3.45)):
    a_=np.linspace(0,math.pi,120); yz=np.c_[-.50*np.cos(a_),.30+.50*np.sin(a_)]; C=np.r_[[(x,-.50,G0(x,-.5)-.02+(.32-G0(x,-.5))*q) for q in np.linspace(0,1,20)[:-1]],np.c_[np.full(120,x),yz],[(x,.50,.30-(.32-G0(x,.5))*q) for q in np.linspace(0,1,20)[1:]]]
    tube('/World/Arch%d'%k,C,.017,'Garland',10); m_=5200; i_=rng.integers(1,len(C)-1,m_); D_=rng.normal(size=(m_,3)); D_/=np.linalg.norm(D_,axis=1)[:,None]; p0=C[i_]+(C[i_+1]-C[i_])*rng.random((m_,1))+D_*.013; p1=p0+D_*rng.uniform(.014,.028,(m_,1)); g=UsdGeom.BasisCurves.Define(S,'/World/ArchN%d'%k); g.CreateTypeAttr('linear'); g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.stack([p0,p1],1).reshape(-1,3).astype(np.float32))); g.CreateCurveVertexCountsAttr(Vt.IntArray([2]*m_)); g.CreateWidthsAttr(Vt.FloatArray.FromNumpy(np.tile(np.array([.0024,.0007],np.float32),m_))); g.SetWidthsInterpolation('vertex'); bind(g.GetPrim(),'Needle')
    w_=np.linspace(0,1,len(C))*2*math.pi*16; lights('/World/ArchL%d'%k,C+np.c_[.033*np.cos(w_),.033*np.sin(w_),0*w_],.048,.0092,0); xf('/World/ArchS%d'%k,trs((x,0,.90),rz=90,s=1.1)); mesh('/World/ArchS%d/m'%k,v_star,f_star,'StarGold',3)
# party lights strung between striped poles behind the track
PO=[(-2.6,.95),(-1.55,1.25),(.22,1.30),(1.45,1.35),(2.55,1.15),(3.6,.95)]
for k,(x,y) in enumerate(PO):
    z=G0(x,y)-.03;
    for j in range(16): cyl('/World/Pole%d_%d'%(k,j),(x,y,z+j*.08),.013,.0802,'CandyRed' if j%2 else 'CandyWhite',n=16)
    one('/World/PoleT%d'%k,'BaubleG',(x,y,z+1.30),.030,20)
    if k: (x0,y0)=PO[k-1]; lights('/World/Party%d'%k,line((x0,y0,G0(x0,y0)+1.24),(x,y,z+1.27),.16,60),.075,.0150,.016)
# gumdrops edging both sides of the track
gx_=np.arange(-2.8,3.8,.105); P_=np.array([(x,s*.30,G0(x,s*.30)+.004) for x in gx_ for s in(-1,1)]); gd=lambda m_:(lambda p:(lathe(p,[(max(1e-3,(1-min(1.,(z_/1.38))**2.5)**(1/2.2)),z_) for z_ in 1.38*np.sin(np.linspace(0,math.pi/2,22))],m_),Sdf.Path(p))[1]); inst('/World/Gum',[gd(q) for q in('GumR','GumG','GumY','GumP','GumB')],P_,(np.arange(len(P_))//2+(np.arange(len(P_))%2)*2)%5,np.full(len(P_),.0165))
# oversized glass ornaments half sunk in the snow
for k,(x,y,r_,m_) in enumerate(((-.98,-.62,.085,'BaubleR'),(-.82,-.84,.060,'BaubleG'),(-1.55,-.68,.095,'BaubleS'),(-1.40,.66,.085,'BaubleG'),(-1.25,.72,.055,'BaubleR'),(1.36,.66,.080,'BaubleS'),(1.50,.74,.060,'BaubleR'),(2.35,.70,.095,'BaubleR'),(2.52,.62,.060,'BaubleG'),(.30,.66,.060,'BaubleR'),(.38,.73,.048,'BaubleG'))):
    z=G0(x,y)+r_*.82; one('/World/Orn%d'%k,m_,(x,y,z),r_,48); xf('/World/OrnC%d'%k,trs((x,y,z),rz=k*50,ry=24,s=r_)); cyl('/World/OrnC%d/c'%k,(0,0,.95),.20,.22,'Gold'); tube('/World/OrnC%d/r'%k,[(.12*math.cos(q),0,1.27+.12*math.sin(q)) for q in np.linspace(0,2*math.pi,24)],.025,'Gold',8)
# nutcracker guards either side of the rack
def nut(path,x,y,rz,coatm):
    xf(path,trs((x,y,G0(x,y)-.005),rz,1.25)); q=path+'/'
    cyl(q+'base',(0,0,0),.075,.030,'TrainG');
    for s in(-1,1):
        cyl(q+'boot%d'%(s+1),(0,s*.026,.030),.022,.075,'Coal'); cyl(q+'leg%d'%(s+1),(0,s*.026,.105),.019,.070,'CandyWhite'); tube(q+'arm%d'%(s+1),[(.0,s*.060,.285),(.004,s*.074,.235),(.018,s*.070,.190)],.0135,coatm,12); one(q+'hand%d'%(s+1),'Skin',(.022,s*.069,.180),.0135,16); cyl(q+'ep%d'%(s+1),(0,s*.056,.288),.022,.010,'Gold'); one(q+'eye%d'%(s+1),'Coal',(.040,s*.016,.352),.0055,12); tube(q+'mo%d'%(s+1),[(.046,s*.002,.332),(.046,s*.014,.330),(.040,s*.026,.337)],.0042,'Icing',8)
    cyl(q+'body',(0,0,.170),.046,.130,coatm,.052); cyl(q+'belt',(0,0,.196),.050,.014,'Gold')
    for j in range(3): one(q+'bt%d'%j,'Gold',(.051,0,.226+.024*j),.0055,12)
    cyl(q+'neck',(0,0,.298),.026,.016,'Gold'); cyl(q+'head',(0,0,.308),.040,.068,'Skin'); one(q+'nose','Skin',(.043,0,.343),.0085,14); bo(q+'mouth',(.040,0,.322),(.006,.024,.011),'Icing'); cyl(q+'beard',(.026,0,.276),.012,.040,'Icing',.024)
    cyl(q+'hat',(0,0,.374),.043,.085,'Coal',.047); cyl(q+'hb',(0,0,.374),.0455,.012,'Gold'); one(q+'plume','CandyRed',(.034,0,.470),(.012,.012,.030),16); one(q+'badge','Gold',(.045,0,.420),(.005,.014,.016),14)
nut('/World/Nut0',-1.02,1.12,-70,'NutRed'); nut('/World/Nut1',.36,1.16,-100,'NutBlue'); nut('/World/Nut2',2.28,1.22,-125,'NutRed')
# gingerbread house
GH='/World/Ginger'; ghx,ghy=1.42,1.02; xf(GH,trs((ghx,ghy,G0(ghx,ghy)-.01),rz=-28,s=1.25)); bo(GH+'/b',(0,0,.085),(.26,.20,.17),'Ginger')
mesh(GH+'/gab',[(s*.13,y,z) for s in(-1,1) for y,z in((-.10,.17),(.10,.17),(0,.275))],[(0,2,1),(3,4,5)],'Ginger',3)
for s in(-1,1):
    mesh(GH+'/ro%d'%(s+1),[(-.155,s*.135,.145),(.155,s*.135,.145),(.155,0,.292),(-.155,0,.292)],[(0,1,2,3)],'Icing'); mesh(GH+'/rp%d'%(s+1),[(-.155,s*.135,.138),(.155,s*.135,.138),(.155,0,.285),(-.155,0,.285)],[(0,1,2,3)],'Ginger'); tube(GH+'/ed%d'%(s+1),[(-.158+.316*q,s*.136,.143-.010*abs(math.sin(q*math.pi*7))) for q in np.linspace(0,1,80)],.0075,'Icing',10)
    inst(GH+'/gu%d'%(s+1),[gd(m_) for m_ in('GumR','GumG','GumY','GumP','GumB')],[(-.125+.0625*i,s*(.115-.045*j),.170+.049*j+.002) for i in range(5) for j in range(3)],[(i*2+j)%5 for i in range(5) for j in range(3)],np.full(15,.0125))
    for e in(-1,1): tube(GH+'/c%d%d'%(s+1,e+1),[(e*.13,s*.10,.17*q) for q in np.linspace(0,1,6)],.0075,'Icing',8); bo(GH+'/w%d%d'%(s+1,e+1),(e*.070,s*.101,.095),(.050,.004,.052),'WindowGlow'); tube(GH+'/wf%d%d'%(s+1,e+1),[(e*.070+a,s*.104,.095+b) for a,b in((-.027,-.028),(.027,-.028),(.027,.028),(-.027,.028),(-.027,-.028))],.0036,'Icing',6)
bo(GH+'/door',(0,-.101,.052),(.052,.006,.104),'NutRed'); one(GH+'/knob','Gold',(.016,-.106,.050),.004,10); bo(GH+'/ch',(.075,.045,.275),(.045,.045,.085),'Ginger'); one(GH+'/chs','Icing',(.075,.045,.320),(.030,.030,.012),20); tube(GH+'/ridge',[(-.158+.0316*i,0,.294) for i in range(11)],.0095,'Icing',10)
for e in(-1,1):   # dress the two end walls: iced gables, a round lit window, gumdrop buttons
    q_=GH+'/end%d'%(e+1); xf(q_); tube(q_+'/ga',[(e*.137,y,z) for y,z in((-.132,.142),(-.066,.212),(0,.283),(.066,.212),(.132,.142))],.0085,'Icing',10); tube(q_+'/rw',[(e*.133,.034*math.cos(a),.150+.034*math.sin(a)) for a in np.linspace(0,2*math.pi,36)],.0055,'Icing',8)
    v=[(e*.1325,0,.150)]+[(e*.1325,.033*math.cos(a),.150+.033*math.sin(a)) for a in np.linspace(0,2*math.pi,33)[:-1]]; mesh(q_+'/gl',v,[(0,1+i,1+(i+1)%32) if e>0 else (0,1+(i+1)%32,1+i) for i in range(32)],'WindowGlow',3); tube(q_+'/c1',[(e*.134,y,.150) for y in(-.033,0,.033)],.003,'Icing',6); tube(q_+'/c2',[(e*.134,0.0001*k,.117+.033*k) for k in range(3)],.003,'Icing',6)
    tube(q_+'/wv',[(e*.133,-.096+.192*u_,.075+.008*math.sin(u_*math.pi*8)) for u_ in np.linspace(0,1,60)],.0042,'Icing',8)
    for k,g_ in enumerate(('GumR','GumY','GumG','GumP','GumB')): one(q_+'/gd%d'%k,g_,(e*.131,-.076+.038*k,.042),(.009,.0115,.0115),18)
# penguins in scarves, come to watch
def peng(path,x,y,rz,s,kn):
    xf(path,trs((x,y,G0(x,y)-.004),rz,s)); q=path+'/'; one(q+'b','PengB',(0,0,.085),(.052,.056,.085),32); one(q+'w','PengW',(.013,0,.078),(.044,.043,.070),32); one(q+'h','PengB',(.003,0,.185),(.042,.043,.041),28)
    for e in(-1,1): one(q+'f%d'%(e+1),'PengW',(.022,e*.015,.188),(.024,.019,.024),20); one(q+'e%d'%(e+1),'Coal',(.0445,e*.015,.194),.0052,12); one(q+'t%d'%(e+1),'Beak',(.026,e*.025,.006),(.030,.019,.007),18); xf(q+'a%d'%(e+1),trs((-.002,e*.056,.135),rx=e*24)); one(q+'a%d/x'%(e+1),'PengB',(0,0,-.040),(.022,.008,.048),18)
    lathe(q+'k',[(1e-4,.028),(.005,.015),(.010,0)],'Beak',n=14); UsdGeom.Xformable(S.GetPrimAtPath(q+'k')).AddTransformOp().Set(trs((.040,0,.180),ry=90))
    tube(q+'s',[(.040*math.cos(a),.041*math.sin(a),.150) for a in np.linspace(math.pi,3*math.pi,40)],.0105,'Knit'+kn,12); tube(q+'s2',[(.036+.012*a,.026,.150-.060*a) for a in np.linspace(0,1,8)],.0085,'Knit'+kn,10); prop(q+'hat','hat',trs((-.002,0,.218),s=.92,ry=-6)); fur(q+'hat/fur')
for k,a_ in enumerate(((-.62,.62,-60,1.1,'Green'),(-.22,.64,-95,.95,'Gold'),(1.80,.80,-130,.95,'Blue'),(-1.62,.70,-60,.85,'Plum'),(1.88,.66,-140,1.15,'Green'),(-1.84,.74,-50,1.1,'Red'),(2.75,.74,-140,1.,'Gold'))): peng('/World/Peng%d'%k,*a_)
# toy train on its own line behind the ducks; shots.py drives it along +X
TY=.362; tx=np.linspace(-2.9,3.9,240); TZ_=float(max(H(tx,np.full(240,TY),False)))+.004
for s in(-1,1): tube('/World/Rail%d'%(s+1),[(x,TY+s*.020,TZ_) for x in(-2.9,0,3.9)],.0026,'Steel',6)
inst('/World/Ties',[lambda p:(bo(p,(0,0,0),(1,1,1),'Log'),Sdf.Path(p))[1]],[(x,TY,TZ_-.006) for x in np.arange(-2.9,3.9,.034)],np.zeros(200),np.tile([.011,.062,.007],(200,1)))
TN='/World/Train'; xf(TN,Gf.Matrix4d().SetTranslate(V3(-1.2,TY,TZ_+.003)))
def wheels(p,xs):
    for i,x in enumerate(xs):
        for s in(-1,1): r_=.0145; xf(p+'/wh%d%d'%(i,s+1),trs((x,s*.021,r_),rx=90)); cyl(p+'/wh%d%d/c'%(i,s+1),(0,0,-.003),r_,.006,'Gold',n=24)
xf(TN+'/L'); wheels(TN+'/L',(-.045,-.008,.030)); bo(TN+'/L/ch',(-.005,0,.024),(.125,.042,.012),'Coal'); xf(TN+'/L/bl',trs((-.015,0,.050),ry=90)); cyl(TN+'/L/bl/c',(0,0,0),.0215,.078,'NutRed')
xf(TN+'/L/bn',trs((.060,0,.050),ry=90)); cyl(TN+'/L/bn/c',(0,0,0),.018,.006,'Gold'); one(TN+'/L/lamp','BulbGold',(.070,0,.052),.0075,14); bo(TN+'/L/cab',(-.043,0,.058),(.042,.046,.058),'TrainG'); bo(TN+'/L/roof',(-.043,0,.090),(.054,.056,.007),'NutRed'); cyl(TN+'/L/st',(.040,0,.066),.0065,.030,'Coal',.0105); cyl(TN+'/L/dm',(.010,0,.068),.009,.011,'Gold')
for j in range(4):
    p=TN+'/C%d'%j; xf(p,Gf.Matrix4d().SetTranslate(V3(-.125-.112*j,0,0))); wheels(p,(-.026,.026)); bo(p+'/b',(0,0,.026),(.092,.048,.014),('NutBlue','TrainG','NutRed','NutBlue')[j]); bo(p+'/cp',(.056,0,.022),(.022,.006,.005),'Steel')
    for e in(-1,1): tube(p+'/r%d'%(e+1),[(-.044,e*.024,.044),(.044,e*.024,.044)],.0026,'Gold',6)
    for i in range(2): prop(p+'/g%d'%i,'gift%d'%((4,0,3,4)[(i+j)%4]),trs(((-.022,.022)[i],0,.034),i*20+j*13,.46),{'Paper':col[(i*2+j)%5],'Ribbon':rib[(i*2+j)%5]})
# lights on the sleigh rim, and little ones in every pair of antlers
rim=[(.285,.262),(.245,.235),(.19,.175),(.11,.148),(.01,.150),(-.08,.178),(-.17,.245),(-.25,.315),(-.315,.335)]
for s in(-1,1): q=np.array(rim); t_=np.linspace(0,len(q)-1,120); C=np.c_[np.interp(t_,np.arange(len(q)),q[:,0]),np.full(120,s*.1235),np.interp(t_,np.arange(len(q)),q[:,1])+.004]; lights('/World/Sleigh/lt%d'%(s+1),C,.030,.0062,.004)
for p in RIG:
    hd=RIG[p]['body']['head_roll'][0]+'/antlers'
    if not S.GetPrimAtPath(hd): continue
    P_=[(x,s*y,z) for s in(-1,1) for x,y,z in((-.006,.031,.024),(-.018,.048,.044),(-.022,.061,.066),(-.010,.065,.089),(.026,.036,.037),(.016,.061,.063),(-.044,.068,.081))]; inst(hd+'/lt',[sph(b,10) for b in B5],P_,(np.arange(14)+len(p))%5,np.full(14,.0046))
# two dogs, sculpted by dogs.py; shots.py turns the heads and wags the tails
pbr('Amber',(.16,.060,.014),.05,coat=True); pbr('Pupil',(.003,.003,.003),.03,coat=True); pbr('NoseB',(.010,.010,.011),.34,coat=True); pbr('NoseP',(.16,.060,.045),.36,coat=True); pbr('Tongue',(.55,.12,.14),.3,coat=True); pbr('Glint',(1,1,1),.3,emis=(1,1,1),ei=1200)
def hound(path,dog,x,y,rz,s,nose,kn,hat):
    d_=np.load(R+r'\dogs\%s.npz'%dog); uvmat('Coat_'+dog,R+r'\dogs\coat_%s.png'%dog,.62,0); xf(path,trs((x,y,G0(x,y)-.004),rz,s)); pal=d_['pal']
    for i_,c_ in enumerate(pal): pbr('Hair_%s%d'%(dog,i_),tuple(float(q) for q in c_),.62)
    for part,piv in(('body',(0,0,0)),('head',(.018,0,.196)),('tail',(-.122,0,.046))):
        o_=np.array(piv,np.float32) if part=='head' else np.zeros(3,np.float32); xf(path+'/'+part,trs(piv)); g=mesh(path+'/'+part+'/m',d_[part+'_v']-o_,d_[part+'_f'],'Coat_'+dog,3,d_[part+'_n']); UsdGeom.PrimvarsAPI(g).CreatePrimvar('st',F.TexCoord2fArray,'vertex').Set(Vt.Vec2fArray.FromNumpy(d_[part+'_uv']))
        hb=d_[part+'_hb']; hh_=d_[part+'_h']-o_
        for i_ in np.unique(hb):   # the short coat, one set of curves per shade
            q_=hh_[hb==i_]; c=UsdGeom.BasisCurves.Define(S,path+'/%s/h%d'%(part,i_)); c.CreateTypeAttr('linear'); c.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(q_.reshape(-1,3))); c.CreateCurveVertexCountsAttr(Vt.IntArray([3]*len(q_))); c.CreateWidthsAttr(Vt.FloatArray.FromNumpy(np.tile(np.array([.00030,.00022,.00006],np.float32),len(q_)))); c.SetWidthsInterpolation('vertex'); bind(c.GetPrim(),'Hair_%s%d'%(dog,i_))
    h=path+'/head/o'; xf(h,trs((-.018,0,-.196))); E_,EF_=d_['eye'].astype(float),d_['ef'].astype(float)
    for e in(-1,1): M_=np.array((1,e,1)); c_=E_*M_; f_=EF_*M_; one(h+'/ir%d'%(e+1),'Amber',c_,.0089,36); one(h+'/pu%d'%(e+1),'Pupil',c_+f_*.0046,.0050,28); one(h+'/gl%d'%(e+1),'Glint',c_+f_*.0091+np.array((0,.0012,.0021)),.00075,10)
    mesh(h+'/nose',d_['nose_v'],d_['nose_f'],nose,3,d_['nose_n'])
    if dog=='black': one(h+'/to','Tongue',(.090,0,.2085),(.019,.0115,.0022),24)
    K='Knit'+kn; KP='KnitP'+kn
    tube(path+'/sc',[(.018+.055*math.cos(a),.054*math.sin(a),.184-.010*math.cos(a)) for a in np.linspace(math.pi,3*math.pi,60)],.0130,K); tube(path+'/sc2',[(.069+.014*a,.022+.006*a,.176-.075*a) for a in np.linspace(0,1,14)],.0118,K); tube(path+'/sc3',[(.071+.010*a,.008-.004*a,.174-.055*a) for a in np.linspace(0,1,14)],.0110,K); [one(path+'/kn%d'%i_,KP,c_,r_,24) for i_,(c_,r_) in enumerate((((.073,.012,.176),(.0155,.0165,.0145)),((.083,.028,.101),.0118),((.081,.004,.119),.0110)))]; one(path+'/bell','Gold',(.088,-.006,.164),.0095,24)
    prop(h+'/hat',hat,trs((.016,0,.281),s=1.16 if hat=='hat' else 1.05,ry=-10))
    if hat=='hat': fur(h+'/hat/fur')
    else:   # he has ears of his own
        for q_ in [p.GetPath() for p in Usd.PrimRange(S.GetPrimAtPath(h+'/hat')) if p.GetName().startswith('ear') and not p.GetParent().GetName().startswith('ear')]: S.GetPrimAtPath(q_).SetActive(False)
hound('/World/Dog0','black',.94,.67,-122,1.22,'NoseB','Red','hat'); hound('/World/Dog1','red',1.23,.70,-116,1.16,'NoseP','Green','antlers')
for p in list(S.GetPrimAtPath('/World').GetChildren()):   # clear presents and the candy cane out of the dogs' way
    if p.GetName().startswith('Deco') or p.GetName()=='Cane1':
        q_=UsdGeom.XformCache().GetLocalToWorldTransform(p).ExtractTranslation()
        if min(math.hypot(q_[0]-x,q_[1]-y) for x,y in((.94,.67),(1.23,.70),(1.15,.60)))<.22: p.SetActive(False); print('moved aside',p.GetName())
gl_=rng.uniform([-2.8,-1.9],[3.6,1.1],(7000,2)); gl_=gl_[np.abs(gl_[:,1])>.25]; np.save(R+r'\glitter.npy',np.c_[gl_,H(gl_[:,0],gl_[:,1],False)+.0012])   # where the snow glints
print('over the top ok',flush=True)
