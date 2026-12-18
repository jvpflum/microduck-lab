# Blender 5.x headless: models every custom prop, one USD per prop (metres, Z up, +X forward).
import bpy, math, os, random
from mathutils import Vector
OUT=os.path.join(os.environ['XMAS_ROOT'],'props'); os.makedirs(OUT,exist_ok=True)
random.seed(7)
def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
def mat(n):
    return bpy.data.materials.get(n) or bpy.data.materials.new(n)
def link(name,data,m=None):
    o=bpy.data.objects.new(name,data); bpy.context.scene.collection.objects.link(o)
    if m: data.materials.append(mat(m))
    return o
def mesh(name,v,f,m=None,smooth=True):
    d=bpy.data.meshes.new(name); d.from_pydata(v,[],f); d.update()
    if smooth: d.polygons.foreach_set('use_smooth',[True]*len(d.polygons))
    return link(name,d,m)
def mod(o,t,**k):
    x=o.modifiers.new(t,t)
    for a,b in k.items(): setattr(x,a,b)
    return x
def catmull(P,n=10,closed=False):
    P=[Vector(p) for p in P]; N=len(P); out=[]
    for i in range(N if closed else N-1):
        g=lambda j:P[j%N] if closed else P[max(0,min(N-1,j))]
        a,b,c,d=g(i-1),g(i),g(i+1),g(i+2)
        for k in range(n):
            t=k/n; out.append(.5*((2*b)+(c-a)*t+(2*a-5*b+4*c-d)*t*t+(3*b-a-3*c+d)*t**3))
    if not closed: out.append(P[-1])
    return out
def tube(name,P,r,m,closed=False,taper=None,res=6):
    c=bpy.data.curves.new(name,'CURVE'); c.dimensions='3D'; c.bevel_depth=r; c.bevel_resolution=res; c.use_fill_caps=True
    s=c.splines.new('POLY'); s.points.add(len(P)-1); s.use_cyclic_u=closed
    for i,p in enumerate(P):
        s.points[i].co=(*p,1); s.points[i].radius=taper(i/(len(P)-1)) if taper else 1
    return link(name,c,m)
def ball(name,c,r,m,seg=32,scale=(1,1,1)):
    v=[];f=[]
    for i in range(seg//2+1):
        a=math.pi*i/(seg//2)
        for j in range(seg):
            b=2*math.pi*j/seg; v.append((c[0]+r*scale[0]*math.sin(a)*math.cos(b),c[1]+r*scale[1]*math.sin(a)*math.sin(b),c[2]+r*scale[2]*math.cos(a)))
    for i in range(seg//2):
        for j in range(seg): f.append((i*seg+j,(i+1)*seg+j,(i+1)*seg+(j+1)%seg,i*seg+(j+1)%seg))
    return mesh(name,v,f,m)
def box(name,c,s,m,bev=.003,seg=4):
    x,y,z=(k/2 for k in s); v=[(c[0]+a*x,c[1]+b*y,c[2]+d*z) for a in(-1,1) for b in(-1,1) for d in(-1,1)]
    o=mesh(name,v,[(0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3)],m)
    if bev: mod(o,'BEVEL',width=bev,segments=seg)
    uv=o.data.uv_layers.new(name='st')
    for p in o.data.polygons:
        ax=max(range(3),key=lambda i:abs(p.normal[i]))
        for li in p.loop_indices:
            w=o.data.vertices[o.data.loops[li].vertex_index].co; q=[w[i] for i in range(3) if i!=ax]; uv.data[li].uv=(q[0]/.1,q[1]/.1)
    return o
def save(n):
    bpy.ops.object.select_all(action='DESELECT')
    cs=[o for o in bpy.data.objects if o.type=='CURVE']
    if cs:
        for o in cs: o.select_set(True)
        bpy.context.view_layer.objects.active=cs[0]; bpy.ops.object.convert(target='MESH')
        for o in cs:
            if o.type=='MESH': o.data.polygons.foreach_set('use_smooth',[True]*len(o.data.polygons))
    bpy.ops.wm.usd_export(filepath=os.path.join(OUT,n+'.usdc'),export_materials=True,export_uvmaps=True,export_normals=True,evaluation_mode='RENDER',root_prim_path='/Prop',convert_orientation=False)
    print('PROP',n,sum(len(o.data.polygons) for o in bpy.data.objects if o.type=='MESH'),flush=True)

# ---- sleigh
reset()
W=.115
top=[(.285,.262),(.245,.235),(.19,.175),(.11,.148),(.01,.150),(-.08,.178),(-.17,.245),(-.25,.315),(-.315,.335)]
bot=[(-.335,.30),(-.315,.22),(-.28,.13),(-.235,.082),(-.12,.066),(.06,.066),(.19,.078),(.265,.125),(.305,.195),(.305,.25)]
P2=[(p.x,p.y) for p in catmull([(a,b,0) for a,b in top+bot],10,True)]
NAME=os.path.join(os.path.dirname(OUT),'name.txt'); NAME=open(NAME).read().strip() if os.path.exists(NAME) else 'Merry Christmas'
def engrave(side,s):   # cut the name into the panel with a boolean, then lay gold in the bottom of the cut
    def text(n,ext,bev,off,y):
        c=bpy.data.curves.new(n,'FONT'); c.body=NAME; c.font=bpy.data.fonts.load(r'C:\Windows\Fonts\Taviraj-BoldItalic.ttf'); c.align_x='CENTER'; c.align_y='CENTER'; c.size=.05; c.resolution_u=10; c.extrude=ext; c.bevel_depth=bev; c.bevel_resolution=2; c.offset=off
        o=bpy.data.objects.new(n,c); bpy.context.scene.collection.objects.link(o); bpy.context.view_layer.update(); k=min(.205/o.dimensions.x,.034/o.dimensions.y); c.size*=k; c.extrude=ext; o.rotation_euler=(math.pi/2,0,0 if s<0 else math.pi); o.location=(.048,s*y,.108)
        bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); bpy.context.view_layer.objects.active=o; bpy.ops.object.convert(target='MESH'); return bpy.context.view_layer.objects.active
    face=W+.0055; cut=text('cut',.0026,0,0,face); m=side.modifiers.new('name','BOOLEAN'); m.object=cut; m.operation='DIFFERENCE'; m.solver='EXACT'
    bpy.ops.object.select_all(action='DESELECT'); side.select_set(True); bpy.context.view_layer.objects.active=side
    n0=len(side.data.polygons)
    for q in list(side.modifiers): bpy.ops.object.modifier_apply(modifier=q.name)
    t=side.modifiers.new('tri','TRIANGULATE'); t.ngon_method='BEAUTY'; bpy.ops.object.modifier_apply(modifier='tri')   # the renderer fills concave n-gons
    print('ENGRAVED',NAME,n0,len(side.data.polygons),flush=True); bpy.data.objects.remove(cut)
    g=text('inlay',.0004,.0003,-.0003,face-.0017); g.data.materials.clear(); g.data.materials.append(mat('NameGold'))
for s in(-1,1):
    n=len(P2); v=[(a,s*W,b) for a,b in P2]
    o=o_side=mesh('side',v,[tuple(range(n)) if s<0 else tuple(reversed(range(n)))],'SleighRed',False); mod(o,'SOLIDIFY',thickness=.011,offset=0); mod(o,'BEVEL',width=.0025,segments=4,limit_method='ANGLE')
    tube('trim',[(a,s*W,b) for a,b in P2],.0062,'Gold',True)
    tube('inset',[(.004+a*.86,s*(W+.0065),.022+b*.86) for a,b in P2],.0016,'Gold',True)
    def spiral(cx,cz,r,turns,dirn,ph):
        return [(cx+dirn*r*(1-.82*t/60)*math.cos(ph+turns*2*math.pi*t/60),s*(W+.0075),cz+r*(1-.82*t/60)*math.sin(ph+turns*2*math.pi*t/60)) for t in range(61)]
    for a in((-.20,.20,.045,1.6,1,-1.2),(-.115,.125,.030,1.5,-1,-.6),(.215,.15,.030,1.5,-1,-1.0)): tube('scroll',spiral(*a),.0026,'Gold',taper=lambda t:1-.45*t)
    engrave(o_side,s)
    run=catmull([(-.37,s*.1,.020),(-.33,s*.1,.009),(-.1,s*.1,.007),(.15,s*.1,.007),(.31,s*.1,.010),(.40,s*.1,.045),(.445,s*.1,.115),(.43,s*.1,.185),(.375,s*.1,.205),(.345,s*.1,.170),(.368,s*.1,.142),(.392,s*.1,.158)],12)
    tube('runner',run,.0072,'Gold',taper=lambda t:1-.35*max(0,t-.6)/.4)
    for x in(-.2,0,.17):
        tube('strut',catmull([(x-.03,s*.1,.010),(x-.012,s*.1,.035),(x,s*.1,.072)],8),.0052,'Gold'); tube('strut',catmull([(x+.03,s*.1,.010),(x+.012,s*.1,.035),(x,s*.1,.072)],8),.0052,'Gold')
tub=catmull([(a,0,b) for a,b in [(-.318,.322)]+bot[1:]+[(.287,.255)]],8)
nw=2; v=[(p.x,y,p.z) for p in tub for y in(-W,W)]; f=[(2*i,2*i+2,2*i+3,2*i+1) for i in range(len(tub)-1)]
o=mesh('tub',v,f,'SleighRed'); mod(o,'SOLIDIFY',thickness=.008,offset=0)
box('cross',(-.2,0,.036),(.012,.2,.008),'Gold',.002); box('cross',(.17,0,.036),(.012,.2,.008),'Gold',.002)
def cushion(c,s,n=20):
    v=[];f=[]
    for i in range(n+1):
        for j in range(n+1):
            a,b=i/n*2-1,j/n*2-1; puff=(1-a**6)*(1-b**6); tuft=.006*(math.cos(a*2*math.pi)*math.cos(b*3*math.pi))
            v.append((c[0]+a*s[0]/2,c[1]+b*s[1]/2,c[2]+s[2]*puff**.4+tuft*puff))
    for i in range(n):
        for j in range(n): f.append((i*(n+1)+j,(i+1)*(n+1)+j,(i+1)*(n+1)+j+1,i*(n+1)+j+1))
    o=mesh('cushion',v,f,'VelvetGreen'); mod(o,'SOLIDIFY',thickness=.004); mod(o,'SUBSURF',levels=2,render_levels=2)
cushion((.085,0,.100),(.17,.205,.02))
save('sleigh')

# ---- presents: papers are chosen at assembly, ribbon separate
def bow(c,r,m):
    for k in range(6):
        a=k*math.pi/3+.2; d=Vector((math.cos(a),math.sin(a),0)); side=Vector((-d.y,d.x,0)); v=[];f=[];n=20; w=r*.42
        for i in range(n+1):
            t=i/n*2*math.pi; q=d*(r*.62*(1-math.cos(t))*.8)+Vector((0,0,r*.5*math.sin(t)*(.6+.4*math.sin(t/2))+r*.28)); ww=w*(.35+.65*math.sin(t/2))
            v+=[tuple(Vector(c)+q-side*ww/2),tuple(Vector(c)+q+side*ww/2)]
        f=[(2*i,2*i+1,2*i+3,2*i+2) for i in range(n)]; o=mesh('bow',v,f,m); mod(o,'SOLIDIFY',thickness=.0006); mod(o,'SUBSURF',levels=1,render_levels=2)
    ball('knot',(c[0],c[1],c[2]+r*.28),r*.2,m,20)
for i,(a,b,h) in enumerate([(.085,.085,.075),(.11,.075,.05),(.07,.07,.10),(.065,.095,.045),(.055,.055,.055),(.13,.09,.04)]):
    reset(); box('paper',(0,0,h/2),(a,b,h),'Paper',.0016); w=.011
    box('rib',(0,0,h/2),(a+.0012,w,h+.0012),'Ribbon',.0008); box('rib',(0,0,h/2),(w,b+.0012,h+.0012),'Ribbon',.0008)
    bow((0,0,h),.030 if h<.1 else .026,'Ribbon'); save('gift%d'%i)

# ---- Santa hat (origin = centre of brim)
reset()
axis=catmull([(0,0,0),(-.006,0,.024),(-.018,.003,.047),(-.040,.009,.062),(-.062,.017,.058),(-.076,.024,.040)],8); n=40; v=[];f=[]
for i,p in enumerate(axis):
    t=i/(len(axis)-1); d=(axis[min(i+1,len(axis)-1)]-axis[max(i-1,0)]).normalized(); u=Vector((0,1,0)); e=u.cross(d).normalized(); u=d.cross(e)
    r=.037*(1-t)**.8+.004; r*=1+.06*math.sin(t*34)*t
    for j in range(n):
        a=2*math.pi*j/n; q=p+e*(r*1.02*math.cos(a))+u*(r*(1+.05*math.sin(3*a+9*t)*t)*math.sin(a)); v.append(tuple(q))
for i in range(len(axis)-1):
    for j in range(n): f.append((i*n+j,i*n+(j+1)%n,(i+1)*n+(j+1)%n,(i+1)*n+j))
o=mesh('cone',v,f,'VelvetRed'); mod(o,'SOLIDIFY',thickness=.0012); mod(o,'SUBSURF',levels=1,render_levels=2)
tube('brim',[(.038*math.cos(a*math.pi/24),.037*math.sin(a*math.pi/24),.002) for a in range(48)],.0085,'Fur',True)
ball('pom',tuple(axis[-1]+Vector((-.004,0,-.006))),.0125,'Fur'); save('hat')

# ---- antlers (origin = head top centre)
reset()
for s in(-1,1):
    M=catmull([(0,s*.018,-.004),(-.006,s*.028,.020),(-.018,s*.045,.040),(-.022,s*.058,.064),(-.010,s*.062,.086)],10); tube('beam',M,.0046,'Antler',taper=lambda t:1-.6*t)
    for a,q in((8,(.026,s*.034,.034)),(20,(.016,s*.058,.060)),(30,(-.044,s*.066,.078))):
        b=M[a]; e=Vector(q); tube('tine',catmull([tuple(b),tuple((b+e)/2+Vector((0,s*.003,-.003))),tuple(e)],8),.0034,'Antler',taper=lambda t:1-.65*t)
    ear=mesh('ear',*(lambda n:([((.004*math.cos(2*math.pi*j/n)*math.sin(math.pi*i/10)),s*(.030+.026*i/10),.004+.0085*math.sin(2*math.pi*j/n)*math.sin(math.pi*i/10)-.006*i/10) for i in range(11) for j in range(n)],[(i*n+j,i*n+(j+1)%n,(i+1)*n+(j+1)%n,(i+1)*n+j) for i in range(10) for j in range(n)]))(16),'Antler')
band=[(-.002,.049*math.sin(a),-.048+.051*math.cos(a)) for a in [math.radians(x) for x in range(-95,96,5)]]
tube('band',band,.0028,'VelvetRed'); save('antlers')

# ---- scarf (origin = neck centre): knit tube, two tails streaming back
reset()
def ring(name,P,r,m,n=22,tile=.036):   # closed knitted loop, stitches run along it
    N=len(P); v=[];f=[];uv=[]; L=sum((Vector(P[(i+1)%N])-Vector(P[i])).length for i in range(N)); U=max(4,round(L/(tile/8)))/8; W=max(4,round(2*math.pi*r/(tile/8)))/8
    for i in range(N):
        d=(Vector(P[(i+1)%N])-Vector(P[i-1])).normalized(); a=Vector((0,0,1)).cross(d).normalized(); b=d.cross(a); v+=[tuple(Vector(P[i])+a*r*math.cos(2*math.pi*j/n)+b*r*math.sin(2*math.pi*j/n)) for j in range(n)]
    for i in range(N):
        for j in range(n): f.append((i*n+j,((i+1)%N)*n+j,((i+1)%N)*n+(j+1)%n,i*n+(j+1)%n)); uv+=[(i/N*U,j/n*W),((i+1)/N*U,j/n*W),((i+1)/N*U,(j+1)/n*W),(i/N*U,(j+1)/n*W)]
    o=mesh(name,v,f,m); l=o.data.uv_layers.new(name='st')
    for i,q in enumerate(uv): l.data[i].uv=q
    return o
o=ring('loop',[(.027*math.cos(a*math.pi/20),.025*math.sin(a*math.pi/20),.003*math.sin(a*math.pi/10)) for a in range(40)],.0078,'Knit'); o2=ring('loop2',[(.029*math.cos(a*math.pi/20)-.001,.027*math.sin(a*math.pi/20),-.010+.003*math.cos(a*math.pi/10)) for a in range(40)],.0072,'Knit')
for k,(y,l,h) in enumerate(((.012,.115,.020),(.022,.09,-.004))):
    v=[];f=[];n=26;w=.024; uv=[]
    for i in range(n+1):
        t=i/n; c=Vector((-.024-l*t,y+.012*math.sin(t*5+k),-.004+h*t+.012*math.sin(t*7+k*1.4)*t)); tw=.5*math.sin(t*4+k)
        for j in range(5):
            q=(j/4-.5)*w; v.append((c.x,c.y+q*math.sin(tw),c.z+q*math.cos(tw)))
    f=[(5*i+j,5*i+j+1,5*i+j+6,5*i+j+5) for i in range(n) for j in range(4)]
    o=mesh('tail',v,f,'Knit'); L=o.data.uv_layers.new(name='st')
    for p in o.data.polygons:
        for li in p.loop_indices:
            i,j=divmod(o.data.loops[li].vertex_index,5); L.data[li].uv=(i/n*l/.036,j/4*w/.036)
    mod(o,'SOLIDIFY',thickness=.004,offset=0); mod(o,'SUBSURF',levels=1,render_levels=2)
    for j in range(9):
        b=Vector(v[5*n]).lerp(Vector(v[5*n+4]),j/8); tube('fringe',catmull([tuple(b),tuple(b+Vector((-.008,.001*math.sin(j*2),-.002))),tuple(b+Vector((-.016,.003*math.sin(j*3),-.005)))],4),.0011,'Knit',res=3)
save('scarf')

# ---- harness around trunk (trunk frame): girth strap, breast strap, bells
reset()
def strap(P,w,th,m,closed,nrm):
    n=len(P); v=[];f=[]
    for i,p in enumerate(P):
        p=Vector(p); a=Vector(nrm)*w/2; v+=[tuple(p-a),tuple(p+a)]
    for i in range(n if closed else n-1): j=(i+1)%n; f.append((2*i,2*j,2*j+1,2*i+1))
    o=mesh('strap',v,f,m); mod(o,'SOLIDIFY',thickness=th,offset=1); return o
def sup(a,rx,ry,e=.45): c,s=math.cos(a),math.sin(a); return math.copysign(abs(c)**e,c)*rx,math.copysign(abs(s)**e,s)*ry
strap([(lambda q:(-.006+q[0],q[1],.016))(sup(2*math.pi*i/64,.0465,.0365)) for i in range(64)],.011,.0018,'Leather',True,(0,0,1))
for i in range(-5,6):
    a=i*.2; q=sup(a,.0495,.0395); c=(-.006+q[0],q[1],.0125 if i%2 else .0165); ball('bell',c,.0048,'Gold',24); box('slot',(c[0]+.0046*math.cos(a),c[1]+.0046*math.sin(a),c[2]-.001),(.0012,.0012,.005),'Dark',0)
for s in(-1,1): tube('ring',[(-.030+.0055*math.cos(a*math.pi/12),s*.0398,.016+.0055*math.sin(a*math.pi/12)) for a in range(24)],.0012,'Gold',True)
save('harness')

# ---- candy cane: stripes are real geometry subsets
reset()
P=catmull([(0,0,-.05),(0,0,.10),(0,0,.20),(0,0,.262),(.010,0,.292),(.037,0,.312),(.066,0,.298),(.076,0,.268)],30); n=48; r=.0125; v=[];f=[];mi=[]; L=0
for i,p in enumerate(P):
    d=(P[min(i+1,len(P)-1)]-P[max(i-1,0)]).normalized(); u=Vector((0,1,0)); e=u.cross(d).normalized(); L+=(p-P[i-1]).length if i else 0
    for j in range(n): a=2*math.pi*j/n; v.append(tuple(p+(e*math.cos(a)+u*math.sin(a))*r))
    if i:
        for j in range(n): f.append(((i-1)*n+j,(i-1)*n+(j+1)%n,i*n+(j+1)%n,i*n+j)); mi.append(1 if ((L/.042+j/n)%1)<.46 else 0)
o=mesh('cane',v,f,'CandyWhite'); o.data.materials.append(mat('CandyRed')); o.data.polygons.foreach_set('material_index',mi); ball('tip',tuple(P[-1]),r,'CandyWhite'); save('cane')

# ---- cabin, 5 m wide, glowing windows
reset()
for k in range(13):
    z=.14+k*.2
    for s in(-1,1):
        tube('log',[(-2.7,s*2,z),(2.7,s*2,z)],.11,'Log'); tube('log',[(s*2.5,-2.2,z+.1),(s*2.5,2.2,z+.1)],.11,'Log')
for s in(-1,1):
    v=[(-3.1,s*2.7,2.35),(3.1,s*2.7,2.35),(3.1,0,4.35),(-3.1,0,4.35)]; o=mesh('roof',v,[(0,1,2,3)],'Log',False); mod(o,'SOLIDIFY',thickness=.1)
    g=14; v=[(-3.2+6.4*i/g,s*(2.85-2.85*j/g),2.42+2.1*j/g+.16+.05*math.sin(i*1.7)*math.cos(j*1.3)-(.16 if j==0 else 0)) for i in range(g+1) for j in range(g+1)]
    o=mesh('snowroof',v,[(i*(g+1)+j,(i+1)*(g+1)+j,(i+1)*(g+1)+j+1,i*(g+1)+j+1) for i in range(g) for j in range(g)],'SnowPlain'); mod(o,'SOLIDIFY',thickness=.24); mod(o,'SUBSURF',levels=2,render_levels=2)
    o=mesh('gable',[(s*2.5,-2.2,2.6),(s*2.5,2.2,2.6),(s*2.5,0,4.25)],[(0,1,2)],'Log',False)
for x in(-1.5,1.5):
    for s in(-1,1): box('win',(x,s*2.12,1.45),(.95,.05,.9),'WindowGlow',0); box('bar',(x,s*2.15,1.45),(.05,.05,.95),'Log',0); box('bar',(x,s*2.15,1.45),(1.0,.05,.05),'Log',0)
for s in(-1,1): box('win',(s*2.62,0,1.45),(.05,1.1,.9),'WindowGlow',0); box('bar',(s*2.66,0,1.45),(.05,.05,.95),'Log',0)
box('door',(0,-2.14,1.05),(.95,.08,2.0),'SleighRed',.01); box('chim',(1.6,.9,4.2),(.6,.6,1.5),'Log',.02); save('cabin')
print('ALL PROPS DONE')
