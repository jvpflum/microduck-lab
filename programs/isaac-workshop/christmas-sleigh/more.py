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
# ---- small builders for the toys
def rbox(path,c,s,m,r=.003,k=5):   # box with rounded edges and true normals
    h=np.array(s,float)/2; r=min(r,.999*h.min()); q=h-r; c=np.array(c,float); lon=[(a0+j/k)*math.pi/2 for a0 in range(4) for j in range(k+1)]; sg=[((1,1),(-1,1),(-1,-1),(1,-1))[a0] for a0 in range(4) for j in range(k+1)]; V=[];N=[]
    for top in(1,-1):
        for i in (range(k+1) if top>0 else range(k,-1,-1)):
            t=i/k*math.pi/2
            for l,(sx,sy) in zip(lon,sg): n=np.array((math.sin(t)*math.cos(l),math.sin(t)*math.sin(l),top*math.cos(t))); N.append(n); V.append(c+np.array((sx*q[0],sy*q[1],top*q[2]))+n*r)
    w=len(lon); R_=len(V)//w; f=[(i*w+j,(i+1)*w+j,(i+1)*w+(j+1)%w,i*w+(j+1)%w) for i in range(R_-1) for j in range(w)]
    for top,row in((1,0),(-1,R_-1)):
        b0=row*w; e=[b0+a0*(k+1) for a0 in range(4)]; f.append(tuple(e if top>0 else e[::-1]))
    return mesh(path,V,f,m,4,N)
def uvquad(path,P,m):   # a flat picture: corners from lower left, anticlockwise
    g=mesh(path,P,[(0,1,2,3)],m); UsdGeom.PrimvarsAPI(g).CreatePrimvar('st',F.TexCoord2fArray,'vertex').Set(Vt.Vec2fArray([Gf.Vec2f(0,0),Gf.Vec2f(1,0),Gf.Vec2f(1,1),Gf.Vec2f(0,1)])); return g
def hair(path,p0,D,L,m,w=.0005,curl=0.):   # short strands from p0 along D
    p0,D=np.asarray(p0,float),np.asarray(D,float); n=len(p0); L=np.broadcast_to(np.asarray(L,float),(n,))[:,None]; D=D/np.linalg.norm(D,axis=1)[:,None]; dn=np.array([0,0,-1.])*curl; P_=np.stack([p0,p0+D*L*.55+dn*L*.15,p0+D*L*.9+dn*L*.6],1)
    g=UsdGeom.BasisCurves.Define(S,path); g.CreateTypeAttr('linear'); g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(P_.reshape(-1,3).astype(np.float32))); g.CreateCurveVertexCountsAttr(Vt.IntArray([3]*n)); g.CreateWidthsAttr(Vt.FloatArray.FromNumpy(np.tile(np.array([w,w*.7,w*.15],np.float32),n))); g.SetWidthsInterpolation('vertex'); bind(g.GetPrim(),m)
def ring(path,c,r,t,m,ax='z',n=64,k=16):   # a true torus
    V=[];N=[]
    for a in np.arange(n)*2*math.pi/n:
        for b in np.arange(k)*2*math.pi/k: p=((r+t*math.cos(b))*math.cos(a),(r+t*math.cos(b))*math.sin(a),t*math.sin(b)); q=(math.cos(b)*math.cos(a),math.cos(b)*math.sin(a),math.sin(b)); f=dict(z=lambda w:w,y=lambda w:(w[0],-w[2],w[1]),x=lambda w:(w[2],w[0],w[1]))[ax]; V.append(np.array(f(p))+c); N.append(f(q))
    return mesh(path,V,[(i*k+j,((i+1)%n)*k+j,((i+1)%n)*k+(j+1)%k,i*k+(j+1)%k) for i in range(n) for j in range(k)],m,4,N)
def wreath(path,c,r,ax,out,n,L,berry):   # needles, berries and a bow; ax picks the plane, out points at the viewer
    a=rng.uniform(0,2*math.pi,n); b=rng.uniform(0,2*math.pi,n); f=(lambda u_,v_,w_:np.c_[w_,u_,v_]) if ax=='x' else (lambda u_,v_,w_:np.c_[u_,w_,v_]); c=np.array(c,float)
    hair(path,c+f(r*np.cos(a),r*np.sin(a),0*a),f(np.cos(a)*np.cos(b)-.8*np.sin(a),np.sin(a)*np.cos(b)+.8*np.cos(a),out*(np.abs(np.sin(b))*.9+.15)),rng.uniform(.7,1.2,n)*L,'Garland',L*.17)
    q=np.arange(8)*math.pi/4+.2; inst(path+'b',[sph('BaubleR',18),sph('Gold',18)],c+f(r*np.cos(q),r*np.sin(q),np.full(8,out*L*.75)),np.arange(8)%2,np.full(8,berry))
    for s in(-1,1): q=np.linspace(0,2*math.pi,32); tube(path+'w%d'%(s+1),c+f(s*r*.36*(1-np.cos(q)),-r+r*.20*np.sin(q)*(1-.3*np.cos(q))+r*.10*(1-np.cos(q)),np.full(32,out*L*.95)),r*.075,'VelvetRed',12); tube(path+'t%d'%(s+1),c+f(s*r*np.linspace(.03,.36,10),-r-r*np.linspace(.02,.62,10),np.full(10,out*L*.9)),r*.07,'VelvetRed',12)
    one(path+'k','VelvetRed',tuple((c+f(np.zeros(1),np.full(1,-r),np.full(1,out*L)))[0]),r*.13,20)
def twist(path,c,r,h,pitch,ms=('CandyRed','CandyWhite'),n=48):   # barber pole
    xf(path); k=int(h/pitch*48); V=[(c[0]+r*math.cos(2*math.pi*(j/n+i/48)),c[1]+r*math.sin(2*math.pi*(j/n+i/48)),c[2]+i*h/k) for i in range(k+1) for j in range(n)]; N=[(math.cos(2*math.pi*(j/n+i/48)),math.sin(2*math.pi*(j/n+i/48)),0) for i in range(k+1) for j in range(n)]
    for q,m in enumerate(ms): mesh(path+'/s%d'%q,V,[(i*n+j,i*n+(j+1)%n,(i+1)*n+(j+1)%n,(i+1)*n+j) for i in range(k) for j in range(n) if (j*2//n)==q],m,4,N)
def orn_trim(path,k):   # on a unit ball
    xf(path); g_=('Gold','GlitW','Gold')[k%3]; at=lambda lat,n=96:[(1.004*math.cos(lat)*math.cos(q),1.004*math.cos(lat)*math.sin(q),1.004*math.sin(lat)) for q in np.linspace(0,2*math.pi,n+1)]
    for j,l in enumerate((.34,-.34,.46,-.46)): tube(path+'/b%d'%j,at(l),.016 if j<2 else .008,g_,10)
    q=np.linspace(0,2*math.pi,289); l=.20*np.arcsin(np.sin(q*9))/(math.pi/2); tube(path+'/z',np.c_[1.004*np.cos(l)*np.cos(q),1.004*np.cos(l)*np.sin(q),1.004*np.sin(l)],.015,'GlitW',10)
    P_=[(1.0*math.cos(l)*math.cos(q),1.0*math.cos(l)*math.sin(q),math.sin(l)) for q0 in range(18) for q,l in(((q0+.5)*math.pi/9,.0),((q0)*math.pi/9,.62))]; inst(path+'/d',[sph(g_,16)],P_,np.zeros(36),np.tile([.032,.022],18))
pbr('GlitW',(.92,.94,1.),.28,.55,coat=True); pbr('Blush',(.86,.20,.17),.6); pbr('EyeW',(.93,.93,.92),.12,coat=True); pbr('IrisB',(.03,.14,.42),.12,coat=True); pbr('Pup',(.004,.004,.005),.05,coat=True); pbr('Glin',(1,1,1),.3,emis=(1,1,1),ei=1500); pbr('CabGlow',(1,.6,.25),.5,emis=(1,.55,.20),ei=1500); pbr('Brass',(.95,.62,.24),.20,1); pbr('Iron',(.035,.037,.042),.38,.5); pbr('RodS',(.78,.79,.82),.22,1); pbr('HairB',(.030,.036,.050),.55); pbr('HairW',(.92,.91,.89),.75); pbr('CoalL',(.018,.018,.021),.28,coat=True); pbr('Plume',(.62,.02,.03),.7)
for n_,c_ in dict(WafP=(.90,.42,.50),WafG=(.45,.78,.55),WafY=(.95,.80,.42),WafB=(.45,.66,.90),WafW=(.92,.90,.87)).items(): tmat(n_,'lumps',c_,.55,scale=9,bump=.35,coat=False)
for n_,c_ in dict(LolP=(.85,.05,.35),LolG=(.05,.55,.16),LolY=(.95,.55,.05)).items(): pbr(n_,c_,.18,emis=c_,ei=60,coat=True)
pbr('Sugar',(.96,.97,1.),.22,0,coat=True)
def gumdrop(m_):   # unit dome with a coat of sugar
    def f(p):
        xf(p); z=1.38*np.sin(np.linspace(0,math.pi/2,26)); rr=lambda z_:np.maximum(1e-3,(1-np.minimum(1.,z_/1.38)**2.5)**(1/2.2)); lathe(p+'/m',list(zip(rr(z),z)),m_)
        n=1500; z_=1.38*rng.random(n)**.8*.985; a=rng.uniform(0,2*math.pi,n); r_=rr(z_); c=np.c_[r_*np.cos(a),r_*np.sin(a),z_]; s_=rng.uniform(.011,.026,n); O=np.array([(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)],float); Q=np.linalg.qr(rng.normal(size=(n,3,3)))[0]; V=(c[:,None]+np.einsum('nij,kj->nki',Q,O)*s_[:,None,None]).reshape(-1,3); F_=np.array([(0,2,4),(2,1,4),(1,3,4),(3,0,4),(2,0,5),(1,2,5),(3,1,5),(0,3,5)]); mesh(p+'/g',V,(np.arange(n)[:,None,None]*6+F_[None]).reshape(-1,3),'Sugar',3); return Sdf.Path(p)
    return f
B5=['BulbRed','BulbGold','BulbGreen','BulbGold','BulbBlue']
def lights(path,C,gap,sz,drop=.010,wire=True,wr=.0017):
    C=np.asarray(C,float); L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C,axis=0),axis=1))]; e=np.arange(gap/2,L[-1],gap); P_=np.c_[[np.interp(e,L,C[:,i]) for i in range(3)]].T
    if wire: tube(path+'_w',C,wr,'Wire',6)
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
    twist('/World/Pole%d'%k,(x,y,z),.013,1.28,.11)
    one('/World/PoleT%d'%k,'BaubleG',(x,y,z+1.30),.030,20)
    if k: (x0,y0)=PO[k-1]; lights('/World/Party%d'%k,line((x0,y0,G0(x0,y0)+1.24),(x,y,z+1.27),.16,60),.075,.0150,.016)
# gumdrops edging both sides of the track
gx_=np.arange(-2.8,3.8,.105); P_=np.array([(x,s*.30,G0(x,s*.30)+.004) for x in gx_ for s in(-1,1)]); gd=lambda m_:(lambda p:(lathe(p,[(max(1e-3,(1-min(1.,(z_/1.38))**2.5)**(1/2.2)),z_) for z_ in 1.38*np.sin(np.linspace(0,math.pi/2,22))],m_),Sdf.Path(p))[1]); inst('/World/Gum',[gumdrop(q) for q in('GumR','GumG','GumY','GumP','GumB')],P_,(np.arange(len(P_))//2+(np.arange(len(P_))%2)*2)%5,np.full(len(P_),.0165))
# oversized glass ornaments half sunk in the snow
for k,(x,y,r_,m_) in enumerate(((-.98,-.62,.085,'BaubleR'),(-.82,-.84,.060,'BaubleG'),(-1.55,-.68,.095,'BaubleS'),(-1.40,.66,.085,'BaubleG'),(-1.25,.72,.055,'BaubleR'),(1.70,.655,.055,'BaubleS'),(1.60,.62,.042,'BaubleR'),(2.35,.70,.095,'BaubleR'),(2.52,.62,.060,'BaubleG'),(.30,.66,.060,'BaubleR'),(.38,.73,.048,'BaubleG'))):
    z=G0(x,y)+r_*.82; one('/World/Orn%d'%k,m_,(x,y,z),r_,48); xf('/World/OrnC%d'%k,trs((x,y,z),rz=k*50,ry=24,s=r_)); cyl('/World/OrnC%d/c'%k,(0,0,.95),.20,.22,'Gold'); tube('/World/OrnC%d/r'%k,[(.12*math.cos(q),0,1.27+.12*math.sin(q)) for q in np.linspace(0,2*math.pi,24)],.025,'Gold',8)
    orn_trim('/World/OrnC%d/t'%k,k)
# nutcracker guards either side of the rack
def nut(path,x,y,rz,coatm):
    xf(path,trs((x,y,G0(x,y)-.005),rz,1.25)); q=path+'/'; trou='CandyWhite'
    cyl(q+'base',(0,0,0),.078,.018,'TrainG'); cyl(q+'base2',(0,0,.018),.068,.012,coatm); ring(q+'bg',(0,0,.018),.0725,.0022,'Gold')
    for s in(-1,1):
        n_=s+1
        lathe(q+'boot%d'%n_,[(1e-4,0),(.019,0),(.0225,.003),(.0225,.012),(.0195,.022),(.0195,.066),(.0222,.072),(.0222,.079),(1e-4,.079)],'CoalL',(0,s*.026,.030)); one(q+'toe%d'%n_,'CoalL',(.014,s*.026,.037),(.021,.0165,.0105),40); ring(q+'bt_%d'%n_,(0,s*.026,.106),.0216,.0020,'Gold')
        cyl(q+'leg%d'%n_,(0,s*.026,.105),.019,.070,trou); tube(q+'ls%d'%n_,[(0,s*.0455,.108),(0,s*.0455,.174)],.0022,'Gold',8)
        tube(q+'arm%d'%n_,[(0,s*(.060+.0140*math.sin(1.5*t)),.287-.092*t+.0) if t<.5 else (.030*(t-.5)**1.2,s*(.060+.0140*math.sin(1.5*t)),.287-.092*t) for t in np.linspace(0,1,24)],.0135,coatm,24)
        one(q+'hand%d'%n_,'Skin',(.022,s*.0735,.180),(.0125,.0115,.0145),32); tube(q+'cuff%d'%n_,[(.010,s*.0742,.206),(.014,s*.0741,.194)],.0163,'CandyWhite',28); ring(q+'cufg%d'%n_,(.0095,s*.0742,.207),.0158,.0018,'Gold')
        cyl(q+'ep%d'%n_,(0,s*.058,.292),.0215,.007,'Gold'); a_=np.linspace(0,2*math.pi,46)[:-1]; hair(q+'ef%d'%n_,np.c_[.0205*np.cos(a_),s*.058+.0205*np.sin(a_),np.full(45,.293)],np.c_[.3*np.cos(a_),.3*np.sin(a_),np.full(45,-1.)],.018,'Gold',.0024)
        # face
        one(q+'ew%d'%n_,'EyeW',(.0365,s*.0155,.352),(.0055,.0085,.0090),36); one(q+'eye%d'%n_,'IrisB',(.0398,s*.0150,.3515),(.0030,.0052,.0058),28); one(q+'ep_%d'%n_,'Pup',(.0418,s*.0148,.3515),(.0016,.0029,.0034),24); one(q+'eg%d'%n_,'Glin',(.0433,s*.0148+.0014,.3535),.0008,10)
        tube(q+'br%d'%n_,[(.0405,s*(.007+.018*t),.3645+.0040*math.sin(math.pi*t*.8)) for t in np.linspace(0,1,12)],.0022,'CoalL',10); one(q+'ch%d'%n_,'Blush',(.0335,s*.0235,.336),(.0035,.0070,.0062),28)
        m=[(.0475-.010*t*t,s*(.001+.034*t),.3300-.006*math.sin(math.pi*t*.9)+.013*t**3) for t in np.linspace(0,1,24)]; hair(q+'mo%d'%n_,np.repeat(m,26,0)+rng.normal(size=(24*26,3))*.0016,np.tile([.10,s*1.,-.05],(24*26,1))+rng.normal(size=(24*26,3))*.18+np.repeat(np.c_[np.zeros(24),np.zeros(24),np.linspace(-.3,.9,24)],26,0),.010,'HairW',.0011)
        hr=rng.uniform((-.9 if s<0 else .25),(-.25 if s<0 else .9),700)*math.pi; zz=rng.uniform(.318,.374,700); hair(q+'hr%d'%n_,np.c_[.040*np.cos(hr),.040*np.sin(hr),zz][np.cos(hr)<.35],np.c_[np.cos(hr)*.35,np.sin(hr)*.35,np.full(700,-1.)][np.cos(hr)<.35],.016,'HairW',.0011)
        tube(q+'cs%d'%n_,[(.030*(1-t)+.004,s*(.0425-.012*(1-t)*0),.374-.058*t) if t<.9 else (.030*(1-t)+.004,s*.0425,.374-.058*t) for t in np.linspace(0,1,8)],.0016,'Gold',8)
        tube(q+'xb%d'%n_,[(.0505*math.cos(a)+.0016,.0505*math.sin(a)*s,.206+.078*(a+.75)/1.5) for a in np.linspace(-.75,.75,30)],.0034,'CandyWhite',12)
    cyl(q+'body',(0,0,.170),.046,.130,coatm,.052); cyl(q+'skirt',(0,0,.163),.053,.030,coatm,.047); ring(q+'skg',(0,0,.166),.0528,.0022,'Gold'); cyl(q+'belt',(0,0,.196),.0500,.013,'CoalL'); rbox(q+'buck',(.0505,0,.2025),(.005,.020,.016),'Gold',.0018)
    for j in range(4):
        z_=.222+.019*j; one(q+'bt%d'%j,'Gold',(.0500+.0012*j,0,z_),.0048,24)
        tube(q+'fr%d'%j,[((.0497+.0010*j)*math.cos(a),(.0497+.0010*j)*math.sin(a),z_-.004*abs(math.sin(a*1.0))) for a in np.linspace(-.50,.50,24)],.0016,'Gold',8)
    cyl(q+'col',(0,0,.296),.031,.013,'Gold',.028); cyl(q+'head',(0,0,.308),.0395,.068,'Skin'); one(q+'nose','Skin',(.0435,0,.3415),(.0078,.0062,.0078),28)
    rbox(q+'mouth',(.0385,0,.3195),(.008,.030,.0135),'Pup',.0012)
    for j in range(6): rbox(q+'te%d'%j,(.0425,-.0105+.0042*j,.3225),(.0022,.0037,.0052),'EyeW',.0007,3)
    rbox(q+'jaw',(.0385,0,.3108),(.0095,.026,.0060),'Skin',.0018)
    n=2600; a_=rng.uniform(-1.05,1.05,n); z_=rng.uniform(.300,.3135,n); hair(q+'beard',np.c_[.0385*np.cos(a_),.0385*np.sin(a_),z_],np.c_[.55*np.cos(a_),.16*np.sin(a_)-.10*a_,np.full(n,-1.)]+rng.normal(size=(n,3))*.12,(.034-.016*np.abs(a_))*rng.uniform(.75,1.1,n),'HairW',.0012)
    cyl(q+'hat',(0,0,.374),.043,.085,'VelvetRed' if coatm=='NutBlue' else 'TrainG',.048); cyl(q+'hb',(0,0,.374),.0455,.010,'Gold'); cyl(q+'ht',(0,0,.452),.0495,.008,'Gold'); one(q+'hs','SnowCap',(0,0,.460),(.043,.043,.0085),40)
    visor=[(.030*math.cos(a)+.028*r_*math.cos(a),(.043+.006*r_)*math.sin(a),.3755-.006*r_*math.cos(a)) for r_ in(0,.5,1) for a in np.linspace(-1.25,1.25,24)]; mesh(q+'vis',visor,[(i*24+j,(i+1)*24+j,(i+1)*24+j+1,i*24+j+1) for i in range(2) for j in range(23)],'CoalL')
    xf(q+'badge',trs((.0485,0,.416),ry=0)); st=[(.0015,(.0155 if j%2==0 else .0070)*math.sin(j*math.pi/8),(.0155 if j%2==0 else .0070)*math.cos(j*math.pi/8)) for j in range(16)]; mesh(q+'badge/s',[(.0052,0,0)]+st,[(0,1+(j+1)%16,1+j) for j in range(16)],'Gold',3); one(q+'badge/g','BaubleR' if coatm=='NutBlue' else 'BaubleS',(.0045,0,0),.0046,24)
    for s in(-1,1): tube(q+'cord%d'%(s+1),[(.0475*math.cos(a*.95)+.003,.0475*math.sin(a*.95)*s,.446-.022*math.sin(math.pi*a/1.5)) for a in np.linspace(0,1.5,24)],.0014,'Gold',8)
    n=2200; t=rng.random(n); a_=rng.uniform(0,2*math.pi,n); r_=.004+.0040*np.sin(math.pi*t); hair(q+'plume',np.c_[.044+r_*np.cos(a_),r_*np.sin(a_),.446+.050*t],np.c_[np.cos(a_),np.sin(a_),np.full(n,.9)],.013*(1-.4*t),'Plume',.0010); cyl(q+'pls',(.044,0,.440),.0048,.010,'Gold')
nut('/World/Nut0',-1.02,1.12,-70,'NutRed'); nut('/World/Nut1',.36,1.16,-100,'NutBlue'); nut('/World/Nut2',2.28,1.22,-125,'NutRed')
# gingerbread house
GH='/World/Ginger'; ghx,ghy=1.42,1.02; xf(GH,trs((ghx,ghy,G0(ghx,ghy)-.01),rz=-28,s=1.25)); rbox(GH+'/b',(0,0,.085),(.26,.20,.17),'Ginger',.006)
mesh(GH+'/gab',[(s*.13,y,z) for s in(-1,1) for y,z in((-.10,.17),(.10,.17),(0,.275))],[(0,2,1),(3,4,5)],'Ginger',3)
WF=['WafP','WafW','WafG','WafY','WafB']; rn=math.hypot(.135,.147); un=np.array((0,.147,.135))/rn   # roof normal, +y side
def disc(m_):
    def f(p): lathe(p,[(1e-4,0),(.92,0),(1,.10),(1,.20),(.90,.28),(1e-4,.24)],m_,n=36); return Sdf.Path(p)
    return f
for s in(-1,1):
    v_,f_=[],[]; nx_,nt_=90,40   # thick poured icing with a wavy lip
    for i in range(nx_+1):
        for j in range(nt_+1):
            t=j/nt_; x_=-.158+.316*i/nx_; lip=(1+.030*math.sin(x_*130)+.022*math.sin(x_*71+1)); d=t*rn*(1+.028*lip); h=.0070*(1-max(0,(t-.90)/.10)**2)+.0010*math.sin(x_*55)*math.sin(t*9); e=min(1,min(i,nx_-i)/3.); h*=e**.5
            v_.append((x_,s*(d*.135/rn+un[1]*h),.292-d*.147/rn+un[2]*h))
    f_=[(i*(nt_+1)+j,(i+1)*(nt_+1)+j,(i+1)*(nt_+1)+j+1,i*(nt_+1)+j+1) for i in range(nx_) for j in range(nt_)]
    if s<0: f_=[q[::-1] for q in f_]
    mesh(GH+'/ro%d'%(s+1),v_,f_,'Icing'); mesh(GH+'/rp%d'%(s+1),[(-.152,s*.133,.136),(.152,s*.133,.136),(.152,0,.283),(-.152,0,.283)],[(0,1,2,3)],'Ginger')
    q_=Gf.Rotation(V3(0,0,1),V3(0,s*un[1],un[2])).GetQuat(); qq=[q_.GetReal(),*q_.GetImaginary()]; P_=[];I_=[]
    for row in range(6):
        for c_ in range(10 if row%2 else 11):
            t=.155+.148*row; x_=(-.140+.028*c_)+(.014 if row%2 else 0); P_.append((x_,s*(t*.135+un[1]*.0060),.292-t*.147+un[2]*.0060)); I_.append((row*2+c_*3)%5)
    inst(GH+'/waf%d'%(s+1),[disc(m_) for m_ in WF],P_,I_,np.full(len(P_),.0125),[qq]*len(P_))
    inst(GH+'/gu%d'%(s+1),[gumdrop(m_) for m_ in('GumR','GumG','GumY','GumP','GumB')],[(-.140+.035*i,s*.1365,.148) for i in range(9)],np.arange(9)%5,np.full(9,.0088))
    tube(GH+'/ed%d'%(s+1),[(-.158+.316*q,s*.139,.137-.006*abs(math.sin(q*math.pi*9))) for q in np.linspace(0,1,120)],.0062,'Icing',12)
    icicles(GH+'/ic%d'%(s+1),(-.15,s*.139,.133),(.15,s*.139,.133),17,.012,.030); bind(S.GetPrimAtPath(GH+'/ic%d'%(s+1)),'Icing')
    for e in(-1,1):
        twist(GH+'/c%d%d'%(s+1,e+1),(e*.130,s*.100,0),.0088,.150,.045)
        w_=GH+'/w%d%d'%(s+1,e+1); bo(w_,(e*.072,s*.1005,.092),(.046,.003,.050),'CabGlow'); X0=e*.072
        tube(GH+'/wf%d%d'%(s+1,e+1),[(X0+.026*(abs(math.cos(a))**.35)*np.sign(math.cos(a)),s*.104,.092+.028*(abs(math.sin(a))**.35)*np.sign(math.sin(a))) for a in np.linspace(0,2*math.pi,60)],.0038,'Icing',12)
        tube(w_+'m1',[(X0,s*.1035,.066),(X0,s*.1035,.118)],.0020,'Icing',8); tube(w_+'m2',[(X0-.023,s*.1035,.092),(X0+.023,s*.1035,.092)],.0020,'Icing',8); one(w_+'sn','Icing',(X0,s*.107,.0655),(.030,.0085,.0050),32)
        for k in(-1,1): one(w_+'pd%d'%(k+1),('WafP','WafG')[(k+1)//2],(X0+k*.034,s*.1025,.092),(.0055,.0030,.023),24)
for e in(-1,1): [one(GH+'/rb%d%d'%(e+1,i),'Icing',c,r_,32) for i,(c,r_) in enumerate((((e*.161,0,.2985),(.0060,.0100,.0100)),((e*.156,-.140,.141),.0078),((e*.156,.140,.141),.0078),((e*.158,-.139,.137),.0066),((e*.158,.139,.137),.0066)))]; tube(GH+'/ge%d'%(e+1),[(e*.1325,y,.1695+.0025*math.sin(y*260)) for y in np.linspace(-.104,.104,90)],.0046,'Icing',12); tube(GH+'/rk%d'%(e+1),[(e*.156,y,z) for y,z in zip(np.linspace(-.140,.140,60),.2935-np.abs(np.linspace(-.140,.140,60))*1.089-.0045*np.abs(np.sin(np.linspace(0,9*math.pi,60))))],.0070,'Icing',12)
rbox(GH+'/door',(0,-.1015,.050),(.052,.008,.100),'NutRed',.003); one(GH+'/knob','Gold',(.017,-.108,.048),.0038,20); tube(GH+'/df',[(-.030,-.105,0),(-.030,-.105,.092)]+[(.030*-math.cos(a),-.105,.096+.020*math.sin(a)) for a in np.linspace(0.05,math.pi-.05,20)]+[(.030,-.105,.092),(.030,-.105,0)],.0046,'Icing',12)
for k in(-1,1):
    for j in(0,1): rbox(GH+'/dp%d%d'%(k+1,j),(k*.0115,-.1055,.030+.044*j),(.018,.003,.034),'SleighRed',.0012)
wreath(GH+'/dwr',(0,-.1070,.074),.0110,'y',-1,1600,.0052,.0017)
for j in range(3): rbox(GH+'/st%d'%j,(0,-.112-.012*j,.0115-.004*j),(.066+.008*j,.014,.009),'Ginger',.002)
for k in(-1,1): xf(GH+'/lol%d'%(k+1),trs((k*.052,-.128,0))); tube(GH+'/lol%d/s'%(k+1),[(0,0,0),(0,0,.062)],.0026,'CandyWhite',10); one(GH+'/lol%d/d'%(k+1),('LolP','LolG')[(k+1)//2],(0,0,.076),(.0185,.0060,.0185),48); tube(GH+'/lol%d/w'%(k+1),[((.0165-.0155*t)*math.cos(t*14),-.0062*math.sqrt(max(0,1-((.0165-.0155*t)/.0185)**2))-.0004,.076+(.0165-.0155*t)*math.sin(t*14)) for t in np.linspace(0,1,140)],.0015,'Icing',8)
for r_ in range(6):   # brick chimney
    for c_ in range(2):
        rbox(GH+'/ck%d_%d'%(r_,c_),(.075+(.0115 if c_ else -.0115)*(1 if r_%2 else 1),.045,.243+.0145*r_),(.0215,.044,.0130),'Ginger' if (r_+c_)%2 else 'NutRed',.002)
rbox(GH+'/ckt',(.075,.045,.330),(.054,.054,.010),'Ginger',.003); one(GH+'/chs','Icing',(.075,.045,.338),(.029,.029,.010),40); tube(GH+'/ridge',[(-.162+.0054*i,0,.2985+.0016*math.sin(i*.9)) for i in range(61)],.0095,'Icing',14); inst(GH+'/rg',[gumdrop(m_) for m_ in('GumR','GumG','GumY','GumP','GumB')],[(-.138+.046*i,0,.305) for i in range(7) if abs(-.138+.046*i-.075)>.03 or 1],np.arange(7)%5,np.full(7,.0100))
for e in(-1,1):   # dress the two end walls: a round lit window, peppermints, piped waves and gumdrop buttons
    q_=GH+'/end%d'%(e+1); xf(q_); ring(q_+'/rw',(e*.133,0,.150),.034,.0058,'Icing','x')
    v=[(e*.1325,0,.150)]+[(e*.1325,.033*math.cos(a),.150+.033*math.sin(a)) for a in np.linspace(0,2*math.pi,33)[:-1]]; mesh(q_+'/gl',v,[(0,1+i,1+(i+1)%32) if e>0 else (0,1+(i+1)%32,1+i) for i in range(32)],'CabGlow',3); tube(q_+'/c1',[(e*.134,y,.150) for y in(-.033,0,.033)],.0026,'Icing',10); tube(q_+'/c2',[(e*.134,0.0001*k,.117+.033*k) for k in range(3)],.0026,'Icing',10)
    for j in(0,1): tube(q_+'/wv%d'%j,[(e*.133,-.090+.180*u_,(.082,.018)[j]+.006*math.sin(u_*math.pi*10)) for u_ in np.linspace(0,1,120)],.0034,'Icing',10)
    for k,g_ in enumerate(('GumR','GumY','GumG','GumP','GumB')): one(q_+'/gd%d'%k,g_,(e*.131,-.072+.036*k,.050),(.008,.0105,.0105),28)
    for k,(y_,z_) in enumerate(((0,.232),(-.058,.125),(.058,.125))):   # peppermint sweets
        xf(q_+'/pm%d'%k,trs((e*.131,y_,z_),ry=90*e)); lathe(q_+'/pm%d/w'%k,[(1e-4,0),(.0125,0),(.0140,.002),(.0140,.004),(.0120,.006),(1e-4,.0066)],'CandyWhite')
        V=[];Fc=[]
        for w in range(6):
            b0=len(V); V+=[(0,0,.0070)]+[(.0118*t*math.cos(w*math.pi/3+.9*t+d),.0118*t*math.sin(w*math.pi/3+.9*t+d),.0070-.0009*t) for t in np.linspace(.15,1,8) for d in(0,.52)]; Fc+=[(b0+1+2*i,b0+3+2*i,b0+4+2*i,b0+2+2*i) for i in range(7)]
        mesh(q_+'/pm%d/r'%k,V,Fc,'CandyRed')
# penguins in scarves, come to watch
def ell(c,r,n): q=rng.normal(size=(n,3)); q/=np.linalg.norm(q,axis=1)[:,None]; r=np.array(r); d=q/r; return np.array(c)+q*r,d/np.linalg.norm(d,axis=1)[:,None]
def peng(path,x,y,rz,s,kn,M=None,hat=True,nh=1.):
    xf(path,trs((x,y,G0(x,y)-.004),rz,s) if M is None else M); q=path+'/'
    EB=dict(b=((0,0,.085),(.052,.056,.085),'B'),w=((.013,0,.078),(.0435,.0430,.0715),'W'),h=((.003,0,.185),(.042,.043,.041),'B'),f0=((.0205,-.0150,.187),(.0245,.0185,.0235),'W'),f2=((.0205,.0150,.187),(.0245,.0185,.0235),'W'))
    for k,(c,r,m) in EB.items(): one(q+k,'PengB' if m=='B' else 'PengW',c,r,72)
    for k,(c,r,m) in EB.items():   # short down over the whole bird, each tuft from whichever shape is outermost
        P_,D_=ell(c,r,int((26000 if k=='b' else 15000 if k=='w' else 12000 if k=='h' else 5000)*nh)); ok=np.ones(len(P_),bool)
        for k2,(c2,r2,_) in EB.items():
            if k2!=k: ok&=(((P_-np.array(c2))/np.array(r2))**2).sum(1)>.995
        if hat: ok&=~((P_[:,2]>.214)&np.isin(k,['h','f0','f2']))
        P_,D_=P_[ok],D_[ok]; D_=D_*.55+np.array([0,0,-.8])+rng.normal(size=P_.shape)*.16; hair(q+'d_'+k,P_-.0004*D_,D_,rng.uniform(.0040,.0068,len(P_)),'Hair'+m,.00062)
    for e in(-1,1):
        n_=e+1; one(q+'e%d'%n_,'Pup',(.0432,e*.0155,.1925),(.0036,.0060,.0068),40); one(q+'eg%d'%n_,'Glin',(.0468,e*.0155+.0018,.1953),.0011,12); one(q+'bl%d'%n_,'Blush',(.0405,e*.0235,.1795),(.0040,.0060,.0042),28)
        one(q+'t%d'%n_,'Beak',(.024,e*.025,.006),(.026,.018,.0070),40); [one(q+'t%d_%d'%(n_,k+1),'Beak',(.045,e*.025+k*.0105,.0055),(.0105,.0062,.0058),28) for k in(-1,0,1)]
        xf(q+'a%d'%n_,trs((-.002,e*.056,.135),rx=e*24)); one(q+'a%d/x'%n_,'PengB',(0,0,-.040),(.021,.0085,.048),48); P_,D_=ell((0,0,-.040),(.021,.0085,.048),int(6000*nh)); hair(q+'a%d/d'%n_,P_,D_*.5+np.array([0,0,-.9])+rng.normal(size=P_.shape)*.12,rng.uniform(.004,.006,len(P_)),'HairB',.00062)
    lathe(q+'k',[(1e-4,.026),(.0022,.0245),(.0058,.015),(.0088,.006),(.0100,0)],'Beak'); UsdGeom.Xformable(S.GetPrimAtPath(q+'k')).AddTransformOp().Set(trs((.0405,0,.1800),ry=94))
    tube(q+'s',[(.0425*math.cos(a),.0435*math.sin(a),.150+.002*math.sin(3*a)) for a in np.linspace(math.pi,3*math.pi,60)],.0112,'Knit'+kn,24)
    for k,(y_,L_) in enumerate(((.026,.062),(.012,.048))):
        C=[(.041+.014*math.sin(a*1.5)+.004*k,y_+.004*a,.150-L_*a) for a in np.linspace(0,1,16)]; tube(q+'s2%d'%k,C,.0084,'Knit'+kn,24); e_=np.array(C[-1]); n=60; a_=rng.uniform(0,2*math.pi,n); rr=.0078*np.sqrt(rng.random(n)); hair(q+'fr%d'%k,e_+np.c_[rr*np.cos(a_),rr*np.sin(a_),np.full(n,.002)],np.c_[.25*np.cos(a_),.25*np.sin(a_),np.full(n,-1.)],.013,'Knit'+kn,.0018)
    if hat: prop(q+'hat','hat',trs((-.002,0,.218),s=.92,ry=-6)); fur(q+'hat/fur')
for k,a_ in enumerate(((-.62,.62,-60,1.1,'Green'),(-.22,.64,-95,.95,'Gold'),(1.80,.80,-130,.95,'Blue'),(-1.62,.70,-60,.85,'Plum'),(1.88,.66,-140,1.15,'Green'),(-1.84,.74,-50,1.1,'Red'),(2.75,.74,-140,1.,'Gold'))): peng('/World/Peng%d'%k,*a_)
# snowman: rosy cheeks, ridged carrot, rough coal, mittens and a fringed scarf
for e in(-1,1):
    one(SMN+'/ck%d'%(e+1),'Blush',(.0665,e*.041,.484),(.0075,.0115,.0095),36)
    q=(.0335,e*.262,.4885); one(SMN+'/mi%d'%(e+1),'KnitPRed',(q[0],q[1]+e*.012,q[2]+.014),(.0125,.0190,.0240),44); one(SMN+'/th%d'%(e+1),'KnitPRed',(q[0]+.004,q[1]-e*.008,q[2]+.012),(.0080,.0085,.0150),36); tube(SMN+'/cf%d'%(e+1),[(q[0],q[1]-e*.006,q[2]-.014),(q[0],q[1]+e*.001,q[2]-.003)],.0135,'KnitCream',24)
S.GetPrimAtPath(SMN+'/nose').SetActive(False); xf(SMN+'/nose2',trs((.072,0,.493),ry=95)); lathe(SMN+'/nose2/m',[(1e-4,-.004),(.0125,-.002)]+[(.0138*(1-t)**.75+.0010*(1 if i%3==0 else 0)*(1-t)+.0004,.082*t) for i,t in enumerate(np.linspace(.0,.97,28))]+[(1e-4,.082)],'Carrot')
C_=np.array((.112,-.057,.275)); n=90; a_=rng.uniform(0,2*math.pi,n); rr=.014*np.sqrt(rng.random(n)); hair(SMN+'/scf',C_+np.c_[rr*np.cos(a_),rr*np.sin(a_),np.full(n,.004)],np.c_[.2*np.cos(a_),.2*np.sin(a_),np.full(n,-1.)],.024,'KnitRed',.0026); tube(SMN+'/sc3',[(.088+.020*q,-.020+.004*q,.420-.105*q) for q in np.linspace(0,1,16)],.0150,'KnitRed',24); C_=np.array((.108,-.016,.315)); hair(SMN+'/scf2',C_+np.c_[rr*np.cos(a_),rr*np.sin(a_),np.full(n,.004)],np.c_[.2*np.cos(a_),.2*np.sin(a_),np.full(n,-1.)],.024,'KnitRed',.0026)
for n_,f_ in(('SignNPE','sign_npe'),('SignNOEL','sign_noel'),('Sign25','sign_25')): uvmat(n_,R+'\\'+f_+'.png',.35,0,45)
# ---- the North Pole Express, on its own line behind the ducks; shots.py drives it along +X, turns the wheels and works the rods
TY=.362; tx=np.linspace(-2.9,3.9,240); TZ_=float(max(H(tx,np.full(240,TY),False)))+.004
for s in(-1,1): tube('/World/Rail%d'%(s+1),[(x,TY+s*.020,TZ_) for x in(-2.9,0,3.9)],.0022,'RodS',12); tube('/World/RailF%d'%(s+1),[(x,TY+s*.020,TZ_-.0035) for x in(-2.9,0,3.9)],.0030,'Iron',12)
nt=200; jit=rng.normal(size=(nt,2))*[.0012,.0016]; inst('/World/Ties',[lambda p:(rbox(p,(0,0,0),(.013,.066,.008),'TieWood',.0018),Sdf.Path(p))[1]],np.c_[np.arange(nt)*.034-2.9+jit[:,0],TY+jit[:,1],np.full(nt,TZ_-.0085)],np.zeros(nt),np.ones(nt),[(math.cos(a/2),0,0,math.sin(a/2)) for a in rng.normal(size=nt)*.035]) if MAT.get('TieWood') or pbr('TieWood',(.16,.085,.045),.75,0,tex='wood_table',scale=14) else None
n=16000; x_=rng.uniform(-2.9,3.9,n); y_=TY+rng.normal(size=n)*.030; inst('/World/Ballast',[sph('SnowPlain',28,.05)],np.c_[x_,y_,np.full(n,TZ_-.0105)+rng.uniform(-.002,.002,n)],np.zeros(n),np.c_[rng.uniform(.0007,.0022,n)]*np.array([1.1,1.,.85]))
TN='/World/Train'; xf(TN,Gf.Matrix4d().SetTranslate(V3(-1.2,TY,TZ_+.0022)))
def wheel(p,x,s,r_,col_,crank=False):
    xf(p,trs((x,s*.0205,r_),rx=90)); R_=p+'/r'; xf(R_); o=-s   # local z points to -y
    lathe(R_+'/tyre',[(r_-.0032,-.0024),(r_,-.0024),(r_,.0024),(r_-.0032,.0024),(r_-.0032,-.0024)],'RodS',n=64); lathe(R_+'/rim',[(r_-.0050,-.0018),(r_-.0030,-.0020),(r_-.0030,.0020),(r_-.0050,.0018),(r_-.0050,-.0018)],col_,n=64); cyl(R_+'/fl',(0,0,-.0032*o-.0006),r_+.0016,.0012,'Iron',n=64); cyl(R_+'/hub',(0,0,-.0030),.0042,.0060,'Brass'); one(R_+'/cap','Brass',(0,0,o*.0032),(.0026,.0026,.0018),20)
    for k in range(8 if r_>.016 else 6): a=k*2*math.pi/(8 if r_>.016 else 6); tube(R_+'/sp%d'%k,[(.003*math.cos(a),.003*math.sin(a),0),((r_-.004)*math.cos(a),(r_-.004)*math.sin(a),0)],.00095,col_,10)
    if crank: cyl(R_+'/pin',(.0095,0,min(0,o*.0085)),.0017,.0085,'Brass'); mesh(R_+'/cw',[(0,0,o*.0021)]+[((r_-.0042)*math.cos(a),(r_-.0042)*math.sin(a),o*.0021) for a in np.linspace(math.pi-.62,math.pi+.62,14)],[(0,1+i,2+i) for i in range(13)],col_,3)
def pin(path,x0,x1,z0,z1,y,m='Brass',r=.00085): tube(path,[(x0,y,z0),(x1,y,z0),(x1,y,z1),(x0,y,z1),(x0,y,z0)][0:2],r,m,8); tube(path+'b',[(x1,y,z0),(x1,y,z1)],r,m,8); tube(path+'c',[(x1,y,z1),(x0,y,z1)],r,m,8); tube(path+'d',[(x0,y,z1),(x0,y,z0)],r,m,8); [one(path+'e%d'%i,m,c,r*1.6,12) for i,c in enumerate(((x0,y,z0),(x1,y,z0),(x1,y,z1),(x0,y,z1)))]
L=TN+'/L'; xf(L)
for s in(-1,1):
    n_=s+1; wheel(L+'/wh0%d'%n_,-.040,s,.0205,'NutRed',True); wheel(L+'/wh1%d'%n_,.004,s,.0205,'NutRed',True); wheel(L+'/wh2%d'%n_,.044,s,.0125,'NutRed')
    xf(L+'/rod%d'%n_,trs((0,0,0))); rbox(L+'/rod%d/b'%n_,(-.018,s*.0275,.0205),(.050,.0018,.0038),'RodS',.0008); [cyl(L+'/rod%d/e%d'%(n_,i),(0,0,0),.0036,.0026,'RodS') for i in range(2)]
    for i,x in enumerate((-.040,.004)): UsdGeom.Xformable(S.GetPrimAtPath(L+'/rod%d/e%d'%(n_,i))).AddTransformOp().Set(trs((x,s*.0275+.0013,.0205),rx=90))
    xf(L+'/cy%d'%n_,trs((.047,s*.0270,.0285),ry=90)); cyl(L+'/cy%d/c'%n_,(0,0,-.013),.0078,.026,'NutRed'); [ring(L+'/cy%d/r%d'%(n_,i),(0,0,z),.0078,.0011,'Brass') for i,z in enumerate((-.012,.012))]; xf(L+'/pis%d'%n_,trs((0,0,0))); tube(L+'/pis%d/a'%n_,[(0,s*.0300,.0285),(.020,s*.0300,.0285)],.0012,'RodS',10); rbox(L+'/pis%d/x'%n_,(0,s*.0300,.0285),(.0050,.0034,.0050),'RodS',.0008); xf(L+'/con%d'%n_,trs((0,0,0))); rbox(L+'/con%d/a'%n_,(.0110,s*.0300,0),(.0240,.0014,.0030),'RodS',.0006)
    rbox(L+'/run%d'%n_,(.012,s*.0245,.0435),(.096,.010,.0022),'Iron',.0009); tube(L+'/hr%d'%n_,[(-.012,s*.0235,.0640),(.058,s*.0235,.0640)],.0009,'Brass',8); [one(L+'/hs%d_%d'%(n_,i),'Brass',(x,s*.0232,.0640),.0016,14) for i,x in enumerate((-.010,.012,.034,.056))]
rbox(L+'/fr',(.004,0,.0300),(.126,.030,.0120),'Iron',.002); rbox(L+'/bb',(.068,0,.0285),(.006,.052,.0135),'NutRed',.0016)
for s in(-1,1): xf(L+'/bu%d'%(s+1),trs((.071,s*.0180,.0290),ry=90)); cyl(L+'/bu%d/a'%(s+1),(0,0,0),.0024,.006,'RodS'); cyl(L+'/bu%d/b'%(s+1),(0,0,.005),.0052,.0022,'RodS')
for k in range(9): y=(k-4)*.0056; tube(L+'/cow%d'%k,[(.070,y,.0225),(.070+.026*(1-abs(k-4)/4.6),y*1.12,.0045)],.0012,'Brass',10)
tube(L+'/cowb',[(.070+.026*(1-abs(k-4)/4.6),(k-4)*.0063,.0042) for k in range(9)],.0015,'Brass',10)
xf(L+'/bl',trs((0,0,.0600),ry=90)); cyl(L+'/bl/c',(0,0,-.020),.0215,.076,'NutRed',n=72); cyl(L+'/bl/sb',(0,0,.054),.0222,.022,'Iron',n=72)
for i,z in enumerate((-.012,.010,.032,.0545)): ring(L+'/bl/b%d'%i,(0,0,z),.0219,.0010 if i<3 else .0016,'Brass')
lathe(L+'/bl/door',[(1e-4,.0060),(.006,.0056),(.014,.0034),(.0180,0)],'Iron',(0,0,.076)); ring(L+'/bl/dr',(0,0,.0762),.0190,.0014,'Brass'); a_=np.arange(12)*math.pi/6; inst(L+'/bl/rv',[sph('Brass',14)],[(.0206*math.cos(q),.0206*math.sin(q),.0760) for q in a_],np.zeros(12),np.full(12,.0010))
wreath(L+'/wr',(.0795,0,.0600),.0120,'x',1,1800,.0052,.0017)
# headlamp, chimney, domes, bell and whistle
xf(L+'/hl',trs((.0640,0,.0905),ry=90)); cyl(L+'/hl/c',(0,0,-.006),.0070,.014,'Brass'); ring(L+'/hl/r',(0,0,.0082),.0070,.0011,'Brass'); one(L+'/hl/b','BulbGold',(0,0,.0078),(.0058,.0058,.0030),28); rbox(L+'/hlb',(.064,0,.0825),(.010,.008,.004),'Iron',.001)
lathe(L+'/st',[(.0090,0),(.0066,.003),(.0060,.008),(.0062,.016),(.0115,.024),(.0122,.027),(.0118,.0285),(.0085,.0285),(.0060,.022),(1e-4,.020)],'Iron',(.040,0,.0805)); ring(L+'/str',(.040,0,.1080),.0119,.0011,'Brass'); ring(L+'/stb',(.040,0,.0975),.0064,.0010,'Brass')
for i,(x,r_) in enumerate(((.018,.0088),(-.004,.0074))): lathe(L+'/dm%d'%i,[(r_*1.18,0),(r_,.0022),(r_,.0075),(r_*.86,.0112),(r_*.5,.0136),(1e-4,.0144)],'Brass',(x,0,.0800)); one(L+'/dk%d'%i,'Brass',(x,0,.0950),.0014,14)
for s in(-1,1): tube(L+'/by%d'%(s+1),[(.029,s*.0062,.0800),(.029,s*.0062,.0910),(.029,s*.0015,.0930)],.0007,'Iron',8)
lathe(L+'/bell',[(1e-4,.0080),(.0020,.0078),(.0030,.0050),(.0034,.0025),(.0048,0)],'Gold',(.029,0,.0842))
# cab: open windows, lit inside, with a penguin at the controls
for s in(-1,1): rbox(L+'/cw%d'%(s+1),(-.0440,s*.0245,.0520),(.0480,.0026,.0300),'TrainG',.0010); pin(L+'/cp%d'%(s+1),-.0640,-.0240,.0405,.0630,s*.0262); uvquad(L+'/cn%d'%(s+1),[(-.0440-s*-.0085*1,s*.0263,.0440),(-.0440+s*-.0085*1,s*.0263,.0440),(-.0440+s*-.0085*1,s*.0263,.0600),(-.0440-s*-.0085*1,s*.0263,.0600)],'Sign25')
for i,(x,s) in enumerate(((x,s) for x in(-.0665,-.0215) for s in(-1,1))): rbox(L+'/cq%d'%i,(x,s*.0243,.0820),(.0034,.0034,.0330),'TrainG',.0010)
rbox(L+'/cf',(-.0210,0,.0560),(.0030,.0490,.0380),'TrainG',.0010); rbox(L+'/cb',(-.0440,0,.0378),(.0500,.0500,.0030),'Iron',.0008)
for s in(-1,1): tube(L+'/ws%d'%(s+1),[(-.0648,s*.0250,.0672),(-.0232,s*.0250,.0672)],.0011,'Brass',8); tube(L+'/wt%d'%(s+1),[(-.0648,s*.0250,.0950),(-.0232,s*.0250,.0950)],.0011,'Brass',8)
def arch(path,r_,z0,x0,x1,th,m):   # curved roof slab
    aa=np.linspace(-.92,.92,40); V=[(x,q*math.sin(a),z0+q*math.cos(a)-r_*math.cos(.92)) for x in(x0,x1) for q in(r_,r_+th) for a in aa]; k=len(aa); F_=[]
    for i in range(k-1): F_+=[(i,i+1,2*k+i+1,2*k+i),(k+i,3*k+i,3*k+i+1,k+i+1),(i,k+i,k+i+1,i+1),(2*k+i,2*k+i+1,3*k+i+1,3*k+i)]
    F_+=[(0,2*k,3*k,k),(k-1,2*k-1,4*k-1,3*k-1)]; return mesh(path,V,F_,m)
arch(L+'/roof',.0370,.0970,-.0740,-.0140,.0026,'NutRed'); arch(L+'/rsn',.0385,.0988,-.0720,-.0165,.0034,'SnowCap')
lights(L+'/rl',[(-.0740+.0600*t,-.0300,.0972) for t in np.linspace(0,1,12)],.0098,.0019,.0018,True,.00055); lights(L+'/rk',[(-.0740+.0600*t,.0300,.0972) for t in np.linspace(0,1,12)],.0098,.0019,.0018,True,.00055)
one(L+'/lampin','CabGlow',(-.0450,0,.1020),(.0060,.0060,.0040),24); cyl(L+'/boil',(-.0265,0,.0660),.0060,.0010,'Brass'); peng(L+'/drv',0,0,0,1,'Red',trs((-.0470,-.0060,.0400),rz=-38,s=.245),True,.10)
tube(L+'/coup',[(-.0640,0,.0260),(-.0780,0,.0260)],.0016,'RodS',10)
# the wagons
CX=lambda j:-.1270-.1120*j
def chassis(p,col_,wc='Brass'):
    for i,x in enumerate((-.030,.030)):
        for s in(-1,1): wheel(p+'/wh%d%d'%(i,s+1),x,s,.0125,wc)
    rbox(p+'/un',(0,0,.0235),(.092,.030,.0060),'Iron',.0014); rbox(p+'/b',(0,0,.0300),(.098,.052,.0080),col_,.0016); tube(p+'/co',[(-.0480,0,.0260),(-.0640,0,.0260)],.0016,'RodS',10)
    for s in(-1,1): tube(p+'/bs%d'%(s+1),[(-.047,s*.0262,.0300),(.047,s*.0262,.0300)],.0010,'Brass',8)
def bulbs(p,z,x1=.046,n=10):
    for s in(-1,1): lights(p+'/bl%d'%(s+1),[(-x1+2*x1*t,s*.0285,z-.0020*abs(math.sin(math.pi*5*t))) for t in np.linspace(0,1,50)],2*x1/n,.0021,.0016,True,.00055)
car=[TN+'/C%d'%j for j in range(5)]
for j,p in enumerate(car): xf(p,Gf.Matrix4d().SetTranslate(V3(CX(j),0,0)))
p=car[0]; chassis(p,'TrainG','NutRed')   # tender, heaped with coal
for s in(-1,1): rbox(p+'/w%d'%(s+1),(0,s*.0240,.0480),(.092,.0028,.0300),'TrainG',.0010); pin(p+'/pn%d'%(s+1),-.0430,.0430,.0365,.0595,s*.0257); uvquad(p+'/sg%d'%(s+1),[(s*.0395,s*.0258,.0385),(-s*.0395,s*.0258,.0385),(-s*.0395,s*.0258,.0575),(s*.0395,s*.0258,.0575)],'SignNPE'); rbox(p+'/e%d'%(s+1),(s*.0450,0,.0480),(.0028,.0480,.0300),'TrainG',.0010)
n=420; x_=rng.uniform(-.042,.042,n); y_=rng.uniform(-.0215,.0215,n); z_=.0570+.0135*(1-(x_/.045)**2)*(1-(y_/.025)**2)+rng.uniform(-.004,.001,n)
def lump(p_): q=ell((0,0,0),(1,1,1),1)[0]; a=np.array([(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)],float)*rng.uniform(.75,1.2,(6,1))+rng.normal(size=(6,3))*.18; mesh(p_,a,[(0,2,4),(2,1,4),(1,3,4),(3,0,4),(2,0,5),(1,2,5),(3,1,5),(0,3,5)],'CoalL',3); return Sdf.Path(p_)
inst(p+'/coal',[lump]*5,np.c_[x_,y_,z_],np.arange(n)%5,rng.uniform(.0026,.0052,n),rq(n)); inst(p+'/cs',[sph('SnowPlain',28,.04)],np.c_[x_,y_,z_+.0040][:90],np.zeros(90),rng.uniform(.0010,.0026,90)); bulbs(p,.0345)
def slats(p,m,h0,nz,posts=5):   # open wagon sides
    for s in(-1,1):
        for i in range(nz): rbox(p+'/sl%d_%d'%(s+1,i),(0,s*.0240,h0+.0085*i),(.0960,.0022,.0068),m,.0008); rbox(p+'/se%d_%d'%(s+1,i),(s*.0470,0,h0+.0085*i),(.0022,.0480,.0068),m,.0008)
        for i in range(posts): rbox(p+'/po%d_%d'%(s+1,i),(-.0455+.0910*i/(posts-1),s*.0256,h0+.0085*(nz-1)/2),(.0038,.0018,.0085*nz+.001),'Brass',.0006)
        tube(p+'/rt%d'%(s+1),[(-.048,s*.0243,h0+.0085*nz-.003),(.048,s*.0243,h0+.0085*nz-.003)],.0015,'Brass',10)
p=car[1]; chassis(p,'NutRed'); slats(p,'NutRed',.0385,3); bulbs(p,.0345)   # presents
for i,(x,y,z,g_,rz_,s_) in enumerate(((-.030,.006,.0340,4,12,.46),(-.002,-.004,.0340,0,-14,.50),(.028,.003,.0340,3,8,.44),(-.016,.002,.0640,5,32,.30),(.016,.000,.0630,2,-20,.30))): prop(p+'/g%d'%i,'gift%d'%g_,trs((x,y,z),rz_,s_),{'Paper':col[(i*2+1)%5],'Ribbon':rib[(i*2+1)%5]})
p=car[2]; chassis(p,'NutBlue'); slats(p,'NutBlue',.0385,2); bulbs(p,.0345)   # sweets
n=150; x_=rng.uniform(-.041,.041,n); y_=rng.uniform(-.020,.020,n); z_=.0420+.0150*(1-(x_/.046)**2)*(1-(y_/.026)**2)+rng.uniform(-.005,.0015,n); inst(p+'/gm',[sph(m_,20) for m_ in('WafP','CandyRed','WafG','WafY','CandyWhite','WafB')],np.c_[x_,y_,z_],np.arange(n)%6,rng.uniform(.0042,.0056,n))
for i,(x,y,rz_,ry_,s_) in enumerate(((-.030,.006,20,-14,.215),(-.010,-.007,200,10,.235),(.012,.008,-30,12,.225),(.032,-.004,160,-8,.215))): prop(p+'/cn%d'%i,'cane',trs((x,y,.0480),rz_,s_,ry_))
for i,(x,y,m_) in enumerate(((-.020,-.010,'LolP'),(.022,-.010,'LolG'),(.002,.010,'LolY'))): xf(p+'/lo%d'%i,trs((x,y,.0480),rz=i*25-20,rx=(i-1)*9)); tube(p+'/lo%d/s'%i,[(0,0,0),(0,0,.030)],.0010,'CandyWhite',8); one(p+'/lo%d/d'%i,m_,(0,0,.0370),(.0090,.0032,.0090),36); tube(p+'/lo%d/w'%i,[((.0080-.0074*t)*math.cos(t*13),-.0033*math.sqrt(max(0,1-((.0080-.0074*t)/.0090)**2))-.0002,.0370+(.0080-.0074*t)*math.sin(t*13)) for t in np.linspace(0,1,100)],.0008,'Icing',8)
p=car[3]; chassis(p,'TrainG'); bulbs(p,.0345)   # a decorated tree on a flat wagon, with parcels
lathe(p+'/pot',[(1e-4,0),(.0110,0),(.0135,.0110),(.0145,.0115),(.0145,.0140),(1e-4,.0140)],'NutRed',(0,0,.0340)); ring(p+'/potr',(0,0,.0410),.0126,.0010,'Brass'); n=15000; t=1-np.sqrt(rng.random(n)); t=np.clip(t,0,.97); a_=rng.uniform(0,2*math.pi,n); tier=.72+.28*(1-((t*5)%1)); R0=.0285*(1-t)**.9*tier*np.sqrt(rng.uniform(.35,1,n)); hair(p+'/tr',np.c_[R0*np.cos(a_),R0*np.sin(a_),.0490+.0820*t],np.c_[np.cos(a_),np.sin(a_),rng.uniform(-.55,.25,n)],rng.uniform(.0035,.0060,n),'Garland',.00085); n=12
lights(p+'/trl',[((.0320*(1-t)**.9+.002)*math.cos(t*30),(.0320*(1-t)**.9+.002)*math.sin(t*30),.0500+.0780*t) for t in np.linspace(.02,.94,300)],.0110,.0019,.0004,True,.00055); n=22; t=np.linspace(.05,.85,n); a_=np.arange(n)*2.4; inst(p+'/trb',[sph('BaubleR',18),sph('BaubleG',18),sph('BaubleS',18)],np.c_[.0325*(1-t)**.9*np.cos(a_),.0325*(1-t)**.9*np.sin(a_),.0500+.0780*t],np.arange(n)%3,np.full(n,.0026)); xf(p+'/trs',trs((0,0,.1350),rz=20,s=.135)); mesh(p+'/trs/m',v_star,f_star,'StarGold',3)
for i,(x,y,g_,rz_,s_) in enumerate(((-.036,.004,1,15,.34),(.036,-.003,5,-18,.36),(-.029,-.014,3,40,.22),(.029,.014,2,10,.22))): prop(p+'/g%d'%i,'gift%d'%g_,trs((x,y,.0340),rz_,s_),{'Paper':col[(i*3)%5],'Ribbon':rib[(i*3)%5]})
p=car[4]; chassis(p,'NutRed')   # guard's van with lit windows
for s in(-1,1):
    rbox(p+'/w%d'%(s+1),(0,s*.0215,.0580),(.0760,.0030,.0480),'NutRed',.0010); rbox(p+'/e%d'%(s+1),(s*.0370,0,.0580),(.0030,.0440,.0480),'NutRed',.0010)
    for i,x in enumerate((-.0240,0,.0240)): rbox(p+'/wi%d_%d'%(s+1,i),(x,s*.0232,.0630),(.0130,.0010,.0170),'CabGlow',.0003); pin(p+'/wp%d_%d'%(s+1,i),x-.0070,x+.0070,.0540,.0720,s*.0240); tube(p+'/wq%d_%d'%(s+1,i),[(x,s*.0240,.0540),(x,s*.0240,.0720)],.0006,'Brass',8); one(p+'/wn%d_%d'%(s+1,i),'SnowCap',(x,s*.0242,.0536),(.0078,.0020,.0014),20)
    uvquad(p+'/sg%d'%(s+1),[(s*.0300,s*.0233,.0380),(-s*.0300,s*.0233,.0380),(-s*.0300,s*.0233,.0500),(s*.0300,s*.0233,.0500)],'SignNOEL')
    for k in(-1,1): tube(p+'/pl%d%d'%(s+1,k+1),[(k*.0470,s*.0240,.0340),(k*.0470,s*.0240,.0500)],.0010,'Brass',8)
for k in(-1,1): tube(p+'/pr%d'%(k+1),[(k*.0470,-.0240,.0500),(k*.0470,.0240,.0500)],.0010,'Brass',8); one(p+'/tl%d'%(k+1),'BulbRed',(-.0490,k*.0180,.0330),.0030,20)
arch(p+'/roof',.0380,.0820,-.0480,.0480,.0026,'TrainG'); arch(p+'/rsn',.0395,.0838,-.0460,.0460,.0036,'SnowCap'); rbox(p+'/cup',(0,0,.1030),(.0300,.0260,.0130),'NutRed',.0012); [rbox(p+'/cug%d'%(s+1),(0,s*.0132,.1040),(.0200,.0008,.0070),'CabGlow',.0002) for s in(-1,1)]; rbox(p+'/cur',(0,0,.1110),(.0360,.0320,.0030),'TrainG',.0012); one(p+'/cus','SnowCap',(0,0,.1125),(.0165,.0145,.0040),36)
for s in(-1,1): lights(p+'/rl%d'%(s+1),[(-.0480+.0960*t,s*.0308,.0812) for t in np.linspace(0,1,12)],.0098,.0020,.0018,True,.00055)
print('train ok',flush=True)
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
def fringe(path,c,m,r_=.0105,L=.017,n=110):   # tassels on the end of a scarf
    a=rng.uniform(0,2*math.pi,n); q=r_*np.sqrt(rng.random(n)); hair(path,np.array(c)+np.c_[q*np.cos(a),q*np.sin(a),np.full(n,.004)],np.c_[.25*np.cos(a),.25*np.sin(a),np.full(n,-1.)],L,m,.0022)
hound('/World/Dog0','black',.94,.67,-122,1.22,'NoseB','Red','hat'); hound('/World/Dog1','red',1.23,.70,-116,1.16,'NoseP','Green','antlers')
for p in list(S.GetPrimAtPath('/World').GetChildren()):   # clear presents and the candy cane out of the dogs' way
    if p.GetName().startswith('Deco') or p.GetName()=='Cane1':
        q_=UsdGeom.XformCache().GetLocalToWorldTransform(p).ExtractTranslation()
        if min(math.hypot(q_[0]-x,q_[1]-y) for x,y in((.94,.67),(1.23,.70),(1.15,.60)))<.22: p.SetActive(False); print('moved aside',p.GetName())
for d_,k_ in((0,'Red'),(1,'Green')):
    for j_,c_ in enumerate(((.083,.028,.101),(.081,.004,.119))): fringe('/World/Dog%d/fr%d'%(d_,j_),(c_[0],c_[1],c_[2]-.011),'Knit'+k_)
gl_=rng.uniform([-2.8,-1.9],[3.6,1.1],(7000,2)); gl_=gl_[np.abs(gl_[:,1])>.25]; np.save(R+r'\glitter.npy',np.c_[gl_,H(gl_[:,0],gl_[:,1],False)+.0012])   # where the snow glints
print('over the top ok',flush=True)
