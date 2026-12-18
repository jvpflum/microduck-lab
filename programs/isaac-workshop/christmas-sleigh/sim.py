# Sleigh run physics: five policy-driven ducks haul a sleigh of loose presents by slack-only traces. MuJoCo 3.10, 200 Hz physics, 50 Hz policy.
import sys,math,numpy as np,mujoco,onnxruntime as ort
from arena.constants import *; from arena.actuator import Servos,FORCE_LIMIT,ARMATURE,SOLREF_FRICTION,SOLIMP_FRICTION
a=dict(x.split('=',1) for x in sys.argv[1:]); VMAX=float(a.get('v',.35)); T=float(a.get('T',30)); STOP=float(a.get('stop',24)); SEED=int(a.get('seed',1)); BUMP=float(a.get('bump',.012)); BX=[float(q) for q in a.get('bx','2.0').split(',')]; out=a.get('out','sim.npz')
XML='arena/assets/robot/legs/robot_allcollisions.xml'; POL='arena/assets/policies/BEST_alpha_walking.onnx'
LEASH=float(a.get('leash',.10)); GY0=float(a.get('gy',-.07)); GX=float(a.get('gx',-.30)); GZ=float(a.get('gz',.345)); GF=float(a.get('gf',.3)); PX=[(.62,.105),(.62,-.105),(.92,.105),(.92,-.105),(1.23,0.)]
S=mujoco.MjSpec(); S.option.timestep=TIMESTEP; S.option.integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST; S.option.iterations=int(a.get('it',40)); S.option.ls_iterations=20; W=S.worldbody; B=mujoco.mjtGeom.mjGEOM_BOX
W.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE,size=[40,40,.1],contype=1,conaffinity=1,friction=[1,.005,.0001])
for x in BX:
    for s in(-1,1): W.add_geom(type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,pos=[x,s*.1,0],size=[.085,.012,BUMP],contype=8,conaffinity=8,friction=[.02,.005,.0001])
for k,(x,y) in enumerate(PX):
    c=mujoco.MjSpec.from_file(XML); fr=W.add_frame(pos=[x,y,0]); tr=c.body('trunk_base')
    for s in(-1,1): tr.add_site(name='ring%d'%s,pos=[-.032,s*.041,.016],size=[.003]*3)
    S.attach(c,prefix='d%d_'%k,frame=fr)
sl=W.add_body(name='sleigh',pos=[0,0,0])
for n,t,ax in(('sx',mujoco.mjtJoint.mjJNT_SLIDE,[1,0,0]),('sz',mujoco.mjtJoint.mjJNT_SLIDE,[0,0,1]),('sp',mujoco.mjtJoint.mjJNT_HINGE,[0,1,0]),('sr',mujoco.mjtJoint.mjJNT_HINGE,[1,0,0])): sl.add_joint(name=n,type=t,axis=ax,damping=[.02,0,0] if t==mujoco.mjtJoint.mjJNT_SLIDE else [.002,0,0])
sl.explicitinertial=True; sl.mass=.9; sl.ipos=[0,0,.10]; sl.inertia=[.006,.022,.024]
for s in(-1,1): sl.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE,fromto=[-.32,s*.1,.0072,.31,s*.1,.0072],size=[.0072,0,0],contype=9,conaffinity=9,friction=[.03,.005,.0001],priority=2)
tub=[(-.318,.325),(-.315,.22),(-.28,.13),(-.235,.082),(-.12,.066),(.06,.066),(.19,.078),(.265,.125),(.305,.195),(.287,.255)]; G=dict(contype=2,conaffinity=2,friction=[.45,.005,.0001])
for (x0,z0),(x1,z1) in zip(tub[:-1],tub[1:]):
    L=math.hypot(x1-x0,z1-z0); th=-math.atan2(z1-z0,x1-x0); nx,nz=(z1-z0)/L,-(x1-x0)/L; o=.026; sl.add_geom(type=B,pos=[(x0+x1)/2+nx*o,0,(z0+z1)/2+nz*o],size=[L/2+.003,.115,.030],quat=[math.cos(th/2),0,math.sin(th/2),0],**G)
for s in(-1,1):
    for x0,x1,h in((-.32,-.22,.31),(-.22,-.13,.245),(-.13,-.06,.18),(-.06,.17,.148),(.17,.23,.20),(.23,.30,.25)): sl.add_geom(type=B,pos=[(x0+x1)/2,s*.1385,(h+.06)/2],size=[(x1-x0)/2,.03,(h-.06)/2],**G)
    sl.add_site(name='hitch%d'%s,pos=[.437,s*.1,.125],size=[.003]*3)
sl.add_geom(type=B,pos=[-.165,0,.10],size=[.125,.105,float(a.get('fl',.175))-.10],**G)   # raised cargo floor so the presents pile above the rim
# seat back holds the presents behind Santa
sl.add_geom(type=B,pos=[-.037,0,.15],size=[.012,.105,.11],**G)
c=mujoco.MjSpec.from_file(XML); c.delete(c.joint('trunk_base_freejoint')) if hasattr(c,'delete') else c.joint('trunk_base_freejoint').delete(); c.body('trunk_base').pos=[0,0,0]
th=math.radians(-7); S.attach(c,prefix='santa_',frame=sl.add_frame(pos=[.055,0,.176],quat=[math.cos(th/2),0,math.sin(th/2),0]))
for b in S.geoms:
    n=b.parent
    while n is not None and n.name!='world' and not n.name.startswith('santa_'): n=n.parent
    if n is not None and n.name.startswith('santa_') and (b.contype or b.conaffinity): b.contype=4; b.conaffinity=4
GS=[(.085,.085,.075),(.11,.075,.05),(.07,.07,.10),(.065,.095,.045),(.055,.055,.055),(.13,.09,.04)]
fl=float(a.get('fl',.175)); GP=[(5,(-.115,.0,fl+.005),90),(0,(-.225,.05,fl+.005),10),(2,(-.215,-.052,fl+.005),-8),(1,(-.115,.02,fl+.055),85),(3,(-.215,.04,fl+.12),20),(4,(-.115,-.055,fl+.12),25),(0,(-.125,.045,fl+.13),60),(4,(-.235,.07,fl+.19),5),(4,(-.21,-.05,fl+.16),35),(3,(-.12,-.02,fl+.24),75),(1,(GX,GY0,GZ),80),(4,(-.16,.03,fl+.31),10)]
for k,(g,p,rz) in enumerate(GP):
    sx,sy,sz=GS[g]; r=math.radians(rz)/2; b=W.add_body(name='gift%d'%k,pos=p,quat=[math.cos(r),0,0,math.sin(r)]); b.add_freejoint(); gg=dict(contype=7,conaffinity=7,friction=[GF,.005,.0002])
    b.add_geom(type=B,pos=[0,0,sz/2],size=[sx/2,sy/2,sz/2],mass=.030,**gg); b.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE,fromto=[-.012,0,sz+.008,.012,0,sz+.008],size=[.010,0,0],mass=.001,**gg)
for k in range(5):
    for s in(-1,1):
        t=S.add_tendon(name='t%d_%d'%(k,s)); t.wrap_site('d%d_ring%d'%(k,s)); t.wrap_site('hitch%d'%(1 if PX[k][1]>0 else -1 if PX[k][1]<0 else s)); t.width=.001
        L=math.dist((PX[k][0]-.03,PX[k][1]+s*.041,.13),(.437,(.1 if PX[k][1]>0 else -.1 if PX[k][1]<0 else s*.1),.125)); t.springlength=[0,L]; t.stiffness=[25,0,0]; t.damping=[.15,0,0]
for q in S.actuators: q.set_to_motor(); q.forcelimited=True; q.forcerange=(-FORCE_LIMIT,FORCE_LIMIT); q.ctrllimited=False; q.gear=[1.,0,0,0,0,0]
for j in S.joints:
    if j.name.endswith(JOINT_NAMES): j.armature=ARMATURE; j.damping=np.zeros((3,1)); j.frictionloss=0.; j.solref_friction=SOLREF_FRICTION; j.solimp_friction=SOLIMP_FRICTION
m=S.compile(); d=mujoco.MjData(m); print('bodies',m.nbody,'geoms',m.ngeom,'mass sleigh',m.body('sleigh').subtreemass,flush=True)
pre=['d%d_'%k for k in range(5)]; rng=np.random.default_rng(SEED)
class Duck:
    def __init__(s,p,walk):
        s.q=np.array([m.joint(p+n).qposadr[0] for n in JOINT_NAMES]); s.v=np.array([m.joint(p+n).dofadr[0] for n in JOINT_NAMES]); s.act=np.array([m.actuator(p+n).id for n in JOINT_NAMES]); s.tr=m.body(p+'trunk_base').id; s.servo=Servos(m,s.v,s.act,np.random.default_rng([SEED,hash(p)%1 ,len(p)])); s.gy=m.sensor(p+'imu_ang_vel').adr[0]; s.last=np.zeros(14,np.float32); s.pv=np.zeros(14); s.walk=walk
        if walk: s.f=m.joint(p+'trunk_base_freejoint').qposadr[0]
        s.off=rng.uniform(-.04,.04,14) if walk else np.zeros(14)
D=[Duck(p,True) for p in pre]; SA=Duck('santa_',False)
HIP=np.array([.004,-.0175]); V1=np.array([-.0358,-.022]); V2=np.array([0,-.042])
def ik(tx,tz,foot=0):
    l1,l2=np.hypot(*V1),np.hypot(*V2); dd=min(math.hypot(tx,tz),(l1+l2)*.995); base=math.atan2(tx,-tz); c=math.acos((l1*l1+dd*dd-l2*l2)/(2*l1*dd)); th=base-c; kx,kz=l1*math.sin(th),-l1*math.cos(th); x,z=dd*math.sin(base),-dd*math.cos(base); t2=math.atan2(x-kx,-(z-kz)); r1=math.atan2(V1[0],-V1[1]); a1=th-r1; a2=t2-a1; return a1,a2,-(a1+a2)+foot
# which sign of each joint pitches up / yaws left, read from the model itself
mujoco.mj_forward(m,d); ax={n:d.xaxis[m.joint('santa_'+n).id].copy() for n in JOINT_NAMES}
sg={n:(1 if (ax[n][2] if n.endswith('yaw') else ax[n][0] if n.endswith('roll') else -ax[n][1])>0 else -1) for n in JOINT_NAMES}
h=ik(.066,-.030,.55); SIT=np.zeros(14)
for s in('left','right'):
    for n,v in(('_hip_pitch',h[0]),('_knee',h[1]),('_ankle',h[2]),('_hip_yaw',.18 if s=='left' else -.18)): SIT[JOINT_NAMES.index(s+n)]=v*sg[s+n]
def santa(t,back,wave):
    q=SIT.copy(); H=dict(neck_pitch=-.12+.03*math.sin(2.1*t),head_pitch=.12+.10*wave*math.sin(9*t)+.05*math.sin(1.3*t),head_yaw=-.30+.22*math.sin(.9*t)+back*2.0,head_roll=.10*math.sin(1.7*t)+.16*wave*math.sin(4.5*t))
    for n,v in H.items(): q[JOINT_NAMES.index(n)]=v*sg[n]
    return q
o=ort.SessionOptions(); o.intra_op_num_threads=1; net=ort.InferenceSession(POL,o,providers=['CPUExecutionProvider']); inp=net.get_inputs()[0].name
key=m.qpos0.copy(); d.qpos[:]=key
for k,u in enumerate(D): d.qpos[u.f+2]=.125; d.qpos[u.q]=DEFAULT_POSE+u.off
d.qpos[SA.q]=santa(0,0,0); mujoco.mj_forward(m,d)
GY=[m.body('gift%d'%k).id for k in range(len(GP))]; sb=m.body('sleigh').id; R={k:[] for k in('t','duck','santa','sleigh','gift','sx','cmd')}; xs=PX; yawof=lambda q:math.atan2(2*(q[0]*q[3]+q[1]*q[2]),1-2*(q[2]**2+q[3]**2)); xr=0.; vr=0.; fell=[None]*5; phase=rng.uniform(0,6.28,5)
for i in range(round(T/CTRL_DT)):
    t=i*CTRL_DT; goal=0 if t<2. or t>STOP else VMAX; vr+=np.clip(goal-vr,-.5*CTRL_DT,.30*CTRL_DT); xr=min(xr+vr*CTRL_DT,max(xr,d.xpos[sb][0]+LEASH)) if t<STOP else xr; tg=[]
    for k,u in enumerate(D):
        q=d.qpos[u.f:u.f+7]; yw=yawof(q[3:]); ex=PX[k][0]+xr-q[0]; ey=PX[k][1]-q[1]; mv=min(1,vr/.1)
        if vr<.02 and abs(ex)<.05: c3=[0,0,0]
        else: c3=[np.clip(vr+1.5*ex,-.1,VMAX+.15),np.clip(1.6*ey,-.2,.2),np.clip(-2.2*yw,-1.,1.)]
        hd=[0,0,0,0]; look=.5*math.sin(.55*t+phase[k])
        if 4<t<STOP: hd=[0,.12*math.sin(.8*t+phase[k]),.45*look,.12*math.sin(1.1*t+phase[k]*2)]
        if t>STOP+2.2: w=min(1,(t-STOP-2.2)/.5); hd=[0,-.15*w+.1*w*math.sin(7*t+k),-.85*w,.22*w*math.sin(3.2*t+k*1.3)]
        cmd=np.r_[c3,hd,np.zeros(6)]; ob=np.empty(61,np.float32); ob[0:3]=d.sensordata[u.gy:u.gy+3]; ob[3:6]=d.xmat[u.tr].reshape(3,3).T@[0,0,-1]; ob[6:20]=d.qpos[u.q]-DEFAULT_POSE; ob[20:34]=u.pv; ob[34:48]=u.last; ob[48:]=cmd; u.pv=d.qvel[u.v].copy(); u.last=net.run(None,{inp:ob[None]})[0].reshape(-1)[:14]; tg.append(DEFAULT_POSE+u.last)
        if fell[k] is None and ob[5]>-.5: fell[k]=t
    back=1 if t-2>(BX[0]/.21)+.3 and t-2<BX[0]/.21+2.6 else 0; SA.back=getattr(SA,'back',0.)+np.clip(back-getattr(SA,'back',0.),-.05,.05); st=santa(t,SA.back,1. if t>STOP+2.2 else 0.)
    if abs(t-float(a.get('nt',9.3)))<CTRL_DT/2: j=m.body('gift%d'%int(a.get('ng',10))).dofadr[0]; d.qvel[j:j+6]+=[float(q) for q in a.get('nv','-.25,-.55,.95,3,-4,1').split(',')]
    for _ in range(DECIMATION):
        for u,g in zip(D,tg): u.servo.drive(d,g)
        SA.servo.drive(d,st); mujoco.mj_step(m,d)
    for u,g in zip(D,tg): u.servo.drive(d,g)
    SA.servo.drive(d,st); mujoco.mj_forward(m,d)
    R['t'].append(t); R['duck'].append([np.r_[d.qpos[u.f:u.f+7],d.qpos[u.q]] for u in D]); R['santa'].append(np.r_[d.xpos[SA.tr],d.xquat[SA.tr],d.qpos[SA.q]]); R['sleigh'].append(np.r_[d.xpos[sb],d.xquat[sb]]); R['gift'].append([np.r_[d.xpos[g],d.xquat[g]] for g in GY]); R.setdefault('foot',[]).append([[np.r_[d.site(p+f).xpos,math.atan2(d.site(p+f).xmat[3],d.site(p+f).xmat[0])] for f in('left_foot','right_foot')] for p in pre]); R['sx'].append(d.qvel[m.joint('sx').dofadr[0]])
A={k:np.array(v) for k,v in R.items() if v}; names=[]; np.savez(out,**A,gid=np.array([g[0] for g in GP]),bx=np.array(BX),bump=BUMP)
for s in range(0,int(T)+1,3):
    i=min(len(A['t'])-1,int(s/CTRL_DT)); print('t%2d sleigh x %.2f v %.2f pitch %.1f | ducks dx'%(s,A['sleigh'][i][0],A['sx'][i],math.degrees(2*math.asin(np.clip(A['sleigh'][i][5],-1,1)))),np.round(A['duck'][i][:,0]-A['sleigh'][i][0],2),'y',np.round(A['duck'][i][:,1],2),'z',np.round(A['duck'][i][:,2],3),'| gifts z',np.round(A['gift'][i][:,2],2),flush=True)
print('fell',fell,'gift offs',[(k,float(A['t'][np.argmax(A['gift'][:,k,2]<.05)])) for k in range(len(GP)) if (A['gift'][:,k,2]<.05).any()],flush=True)
