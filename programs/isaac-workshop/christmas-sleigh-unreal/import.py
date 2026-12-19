# Runs inside the Unreal editor: textures, materials, meshes, sounds and the (empty) map the game builds itself into.
import unreal,json,glob,os
R=os.environ.get('SLEIGH_ROOT','C:/Projects/MicroduckSleigh').replace('\\','/').rstrip('/')+'/'; I=R+'Import/'; A='/Game/Sleigh/'; AT=unreal.AssetToolsHelpers.get_asset_tools(); EL=unreal.EditorAssetLibrary; ME=unreal.MaterialEditingLibrary; LC=unreal.LinearColor
M=json.load(open(I+'mats.json')); S=json.load(open(I+'stats.json')); log=lambda *a:unreal.log('SLEIGH '+' '.join(map(str,a)))
def task(f,d,n=None,opt=None):
    t=unreal.AssetImportTask(); t.filename=f; t.destination_path=A+d; t.destination_name=n or ''; t.automated=True; t.replace_existing=True; t.save=False
    if opt: t.options=opt
    return t
# ---- textures
TX={}
def tex(p,normal=False,linear=False):
    p=p.replace('\\','/'); n='_'.join(p.rsplit('.',1)[0].split('/')[-2:]).replace(' ','_')
    if n in TX: return TX[n]
    if not os.path.exists(p): log('NO TEXTURE',p); return None
    AT.import_asset_tasks([task(p,'Textures',n)]); t=EL.load_asset(A+'Textures/'+n)
    if not t: log('TEXTURE FAILED',p); return None
    if normal: t.set_editor_property('compression_settings',unreal.TextureCompressionSettings.TC_NORMALMAP); t.set_editor_property('srgb',False); t.set_editor_property('flip_green_channel',True)
    if linear: t.set_editor_property('srgb',False); t.set_editor_property('compression_settings',unreal.TextureCompressionSettings.TC_MASKS)
    TX[n]=t; return t
AT.import_asset_tasks([task(R+'Source-art/tex/night.hdr','Textures','night')]); night=EL.load_asset(A+'Textures/night'); log('night sky is',type(night).__name__)
# ---- master materials
P=unreal.MaterialProperty
def mat(n):
    if EL.does_asset_exist(A+'Materials/'+n): EL.delete_asset(A+'Materials/'+n)
    return AT.create_asset(n,A+'Materials',unreal.Material,unreal.MaterialFactoryNew())
def ex(m,c,x,y,**k):
    e=ME.create_material_expression(m,getattr(unreal,'MaterialExpression'+c),x,y); [e.set_editor_property(a,b) for a,b in k.items()]; return e
con=lambda a,ao,b,bi: ME.connect_material_expressions(a,ao,b,bi)
WHITE=unreal.load_object(None,'/Engine/EngineResources/WhiteSquareTexture.WhiteSquareTexture'); FLAT=unreal.load_object(None,'/Engine/EngineMaterials/DefaultNormal.DefaultNormal'); assert WHITE and FLAT
def master(n,coat=False,world=False):
    m=mat(n); m.set_editor_property('two_sided',False); m.set_editor_property('used_with_instanced_static_meshes',True); m.set_editor_property('used_with_nanite',True)
    mk=None
    if coat: m.set_editor_property('shading_model',unreal.MaterialShadingModel.MSM_CLEAR_COAT); m.set_editor_property('use_material_attributes',True); mk=ex(m,'MakeMaterialAttributes',100,300)
    NM={P.MP_BASE_COLOR:'BaseColor',P.MP_NORMAL:'Normal',P.MP_EMISSIVE_COLOR:'EmissiveColor',P.MP_ROUGHNESS:'Roughness',P.MP_METALLIC:'Metallic'}
    def out(e,prop):
        ok=con(e,'',mk,NM[prop]) if coat else ME.connect_material_property(e,'',prop); assert ok,(n,str(prop))
    c=ex(m,'VectorParameter',-900,-200,parameter_name='Color',default_value=LC(1,1,1,1)); t=ex(m,'TextureSampleParameter2D',-900,50,parameter_name='Diffuse',texture=WHITE); u=ex(m,'Multiply',-600,-100); con(c,'',u,'A'); con(t,'RGB',u,'B'); out(u,P.MP_BASE_COLOR)
    q=ex(m,'TextureSampleParameter2D',-900,350,parameter_name='Normal',texture=FLAT,sampler_type=unreal.MaterialSamplerType.SAMPLERTYPE_NORMAL); s=ex(m,'ScalarParameter',-900,600,parameter_name='Bump',default_value=1.); f=ex(m,'Constant3Vector',-900,700,constant=LC(0,0,1,0)); l=ex(m,'LinearInterpolate',-550,400); con(f,'',l,'A'); con(q,'RGB',l,'B'); con(s,'',l,'Alpha'); out(l,P.MP_NORMAL)
    if world:   # snow lies in world space so the tiles share one pattern
        w=ex(m,'WorldPosition',-1500,350); k=ex(m,'ComponentMask',-1300,350,r=True,g=True,b=False,a=False); con(w,'',k,''); d=ex(m,'Multiply',-1150,350,const_b=.008); con(k,'',d,'A'); con(d,'',q,'UVs')
        g=ex(m,'Custom',-900,900,code='float3 c=floor(P/1.1); float h=frac(sin(dot(c,float3(12.9898,78.233,37.719)))*43758.5453); float3 a=normalize(frac(sin(float3(dot(c,float3(1.3,7.1,3.7)),dot(c,float3(8.3,2.8,4.6)),dot(c,float3(5.2,1.9,9.1))))*43758.5453)*2-1); float s=pow(saturate(abs(dot(a,V))),60.)*step(.965,h); return s;',output_type=unreal.CustomMaterialOutputType.CMOT_FLOAT1)
        i1=unreal.CustomInput(); i1.set_editor_property('input_name','P'); i2=unreal.CustomInput(); i2.set_editor_property('input_name','V'); g.set_editor_property('inputs',[i1,i2]); v=ex(m,'CameraVectorWS',-1200,1000); con(w,'',g,'P'); con(v,'',g,'V'); z=ex(m,'Multiply',-600,900); con(g,'',z,'A'); zc=ex(m,'Constant3Vector',-900,1050,constant=LC(1.6,1.9,2.6,0)); con(zc,'',z,'B'); out(z,P.MP_EMISSIVE_COLOR)
    else:
        e=ex(m,'VectorParameter',-900,900,parameter_name='Emissive',default_value=LC(0,0,0,1)); i=ex(m,'ScalarParameter',-900,1100,parameter_name='Glow',default_value=0.); z=ex(m,'Multiply',-600,950); con(e,'',z,'A'); con(i,'',z,'B'); et=ex(m,'TextureSampleParameter2D',-900,1200,parameter_name='EmissiveTex',texture=WHITE); z2=ex(m,'Multiply',-400,950); con(z,'',z2,'A'); con(et,'RGB',z2,'B'); out(z2,P.MP_EMISSIVE_COLOR)
    r=ex(m,'ScalarParameter',-300,200,parameter_name='Rough',default_value=.5); out(r,P.MP_ROUGHNESS); b=ex(m,'ScalarParameter',-300,300,parameter_name='Metal',default_value=0.); out(b,P.MP_METALLIC)
    if coat: c1=ex(m,'Constant',-300,500,r=.8); assert con(c1,'',mk,'ClearCoat'); c2=ex(m,'Constant',-300,600,r=.07); assert con(c2,'',mk,'ClearCoatRoughness'); assert ME.connect_material_property(mk,'',P.MP_MATERIAL_ATTRIBUTES)
    ME.recompile_material(m); return m
MP,MC,MS=master('M_Prop'),master('M_Coat',coat=True),master('M_Snow',world=True)
m=mat('M_Sky'); m.set_editor_property('shading_model',unreal.MaterialShadingModel.MSM_UNLIT); m.set_editor_property('two_sided',True); m.set_editor_property('is_sky',True)
v=ex(m,'CameraVectorWS',-800,0); g=ex(m,'Multiply',-600,0,const_b=-1.); con(v,'',g,'A'); t=ex(m,'TextureSampleParameterCube',-400,0,parameter_name='Sky',texture=night); con(g,'',t,'UVs'); k=ex(m,'Multiply',-200,0,const_b=1.4); con(t,'RGB',k,'A'); ME.connect_material_property(k,'',P.MP_EMISSIVE_COLOR); ME.recompile_material(m)
m=mat('M_Flake'); m.set_editor_property('shading_model',unreal.MaterialShadingModel.MSM_UNLIT); c=ex(m,'Constant3Vector',-300,-200,constant=LC(.42,.52,.72,0)); ME.connect_material_property(c,'',P.MP_EMISSIVE_COLOR)
g=ex(m,'Custom',-400,200,code='float B=1200.; float2 s=UV; float3 r=frac(float3(s.x*91.7+s.y*13.1,s.x*27.3+s.y*71.9,s.x*57.1+s.y*39.7)*float3(3.1,5.7,7.3)); float3 w=float3(70+30*r.x,-45+40*r.y,-(95+90*r.z)); float3 q=r*B+w*T+18*float3(sin(T*(.6+r.y)+r.x*40),cos(T*(.5+r.x)+r.y*40),0); float3 t=(frac((q-C)/B)-.5)*B+C; float3 p=float3((s.x-.5)*B,(s.y-.5)*B*-1,0); float3 d=W-O-p; return t+d*smoothstep(70.,260.,distance(t,C))-W;',output_type=unreal.CustomMaterialOutputType.CMOT_FLOAT3); L=[]
for nm in('UV','T','C','O','W'): q=unreal.CustomInput(); q.set_editor_property('input_name',nm); L.append(q)
g.set_editor_property('inputs',L); con(ex(m,'TextureCoordinate',-800,100),'',g,'UV'); con(ex(m,'Time',-800,200),'',g,'T'); con(ex(m,'CameraPositionWS',-800,300),'',g,'C'); con(ex(m,'ObjectPositionWS',-800,400),'',g,'O'); con(ex(m,'WorldPosition',-800,500,world_position_shader_offset=unreal.WorldPositionIncludedOffsets.WPT_EXCLUDE_ALL_SHADER_OFFSETS),'',g,'W'); ME.connect_material_property(g,'',P.MP_WORLD_POSITION_OFFSET); ME.recompile_material(m); MF=m
# ---- one instance per named material in the scene
RAW=dict(xl330_material=(.015,.015,.017,.45,0),leg_material=(.75,.75,.73,.4,0),trunk_base_material=(.75,.75,.73,.4,0),neck_material=(.75,.75,.73,.4,0),lens_material=(.01,.01,.015,.05,0),m12_lens_holder_material=(.015,.015,.015,.4,0),np_f970_material=(.03,.03,.035,.5,0),speaker_material=(.02,.02,.02,.6,0),OmniGlass=(.9,.85,.75,.05,0),Wax=(.95,.82,.6,.6,0),Default=(.6,.6,.6,.5,0),Flake=(1,1,1,1,0),SnowTree=(.84,.89,.96,.75,0))
MI={}
def mi(n):
    if n in MI: return MI[n]
    if n=='Flake': MI[n]=MF; return MF
    q=M.get(n,{}); pn='MI_'+n; par=MC if 'clearcoat_weight' in q else MP
    if n=='Snow': par=MS
    if EL.does_asset_exist(A+'Materials/'+pn): EL.delete_asset(A+'Materials/'+pn)
    a=AT.create_asset(pn,A+'Materials',unreal.MaterialInstanceConstant,unreal.MaterialInstanceConstantFactoryNew()); ME.set_material_instance_parent(a,par); V=lambda k,c:ME.set_material_instance_vector_parameter_value(a,k,LC(*[float(x) for x in c[:3]],1)); F=lambda k,v:ME.set_material_instance_scalar_parameter_value(a,k,float(v)); T=lambda k,t:t and ME.set_material_instance_texture_parameter_value(a,k,t)
    if n in RAW: r=RAW[n]; V('Color',r); F('Rough',r[3]); F('Metal',r[4])
    elif 'bearing' in n: V('Color',(.6,.6,.62)); F('Rough',.3); F('Metal',.9)
    elif 'pcb' in n: V('Color',(.01,.12,.05)); F('Rough',.45)
    elif n.endswith('_material'): V('Color',(.72,.72,.70)); F('Rough',.45)
    elif n=='Bronze':
        d=R+'Source-art/assets/nv/Assets/ArchVis/Residential/Decor/CandleHolders/Textures/BronzeLantern_Bronze_'; T('Diffuse',tex(d+'A.png')); T('Normal',tex(d+'N.png',True)); F('Rough',.38); F('Metal',.85); F('Bump',.4)
    elif 'needles' in n.lower(): V('Color',(.030,.095,.045)); F('Rough',.62)
    elif n=='Rut': V('Color',(.52,.60,.74)); F('Rough',.35)
    else:
        col=q.get('diffuse_color_constant',(.5,.5,.5)); d=q.get('diffuse_texture'); tn=q.get('diffuse_tint',(1,1,1)); col=[x*y for x,y in zip(col,tn)]
        if d: T('Diffuse',tex(d))
        if q.get('normalmap_texture'): T('Normal',tex(q['normalmap_texture'],True)); F('Bump',min(1.,q.get('bump_factor',1.)))
        V('Color',col); F('Rough',q.get('reflection_roughness_constant',.5)); F('Metal',q.get('metallic_constant',0))
        if q.get('enable_emission'):
            e=q['emissive_intensity']; V('Emissive',q['emissive_color']); g_={'Flame':26,'StarGold':9,'RedNose':14,'WindowGlow':5,'NameGold':1.6,'RackFace':.9,'RedGlow':5}.get(n,12 if n[:4]=='Bulb' or n[:3]=='Led' else 1.5 if n[:3]=='Gum' else 3); F('Glow',g_)
            if q.get('emissive_color_texture'): T('EmissiveTex',tex(q['emissive_color_texture']))
    MI[n]=a; return a
mi('Leather'); mi('Rut')
# ---- sound and map
for f in glob.glob(I+'wav/*.wav'):
    n=os.path.basename(f)[:-4]; AT.import_asset_tasks([task(f,'Audio',n)])
    if n=='Music': EL.load_asset(A+'Audio/Music').set_editor_property('looping',True)
if not EL.does_asset_exist(A+'Sleigh'):
    w=AT.create_asset('Sleigh','/Game/Sleigh',unreal.World,unreal.WorldFactory()); assert w,'map not created'
    assert EL.save_asset(A+'Sleigh',False)
assert all(EL.does_asset_exist(A+'Audio/'+n) for n in('Music','Chime','Whoosh','Quack0','Quack4')); log('sound and map ok')
if EL.does_directory_exist(A+'Tmp'): EL.delete_directory(A+'Tmp')
# ---- meshes
fs=sorted(glob.glob(I+'glb/*.glb'),key=lambda f:(os.path.basename(f) not in('Snowfall.glb','Gift0.glb','Lamp0.glb'),os.path.getsize(f))); old=[]; log('meshes',len(fs))
NON={'Snowfall','Puff'}; bad=[]
def one(k,f):
    n=os.path.basename(f)[:-4]; d='Tmp/'+n
    AT.import_asset_tasks([task(f,d)]); got=[x for x in EL.list_assets(A+d,True) if isinstance(EL.load_asset(x),unreal.StaticMesh)]
    if not got: raise RuntimeError('nothing imported')
    if EL.does_asset_exist(A+'Meshes/'+n): EL.delete_asset(A+'Meshes/'+n)
    EL.rename_asset(got[0],A+'Meshes/'+n); sm=EL.load_asset(A+'Meshes/'+n); sl=sm.get_editor_property('static_materials')
    for i,s in enumerate(sl): nm=str(s.get_editor_property('material_slot_name')); sm.set_material(i,mi(nm)); assert sm.get_material(i)==mi(nm)
    ns=sm.get_editor_property('nanite_settings'); ns.set_editor_property('enabled',n not in NON); sm.set_editor_property('nanite_settings',ns); assert sm.get_editor_property('nanite_settings').get_editor_property('enabled')==(n not in NON)
    b=sm.get_bounding_box(); 
    if n in S and k%9==0: log(n,'bounds cm',[round(v) for v in(b.min.x,b.min.y,b.min.z,b.max.x,b.max.y,b.max.z)],'scene m',S[n]['lo'],S[n]['hi'],'slots',[str(s.get_editor_property('material_slot_name')) for s in sl][:5])
    EL.delete_directory(A+d)
    if k%25==24: EL.save_directory(A,True,True); log('imported',k+1); unreal.SystemLibrary.collect_garbage()
import traceback
for k,f in enumerate(fs):
    try: one(k,f)
    except Exception:
        bad.append(os.path.basename(f)); unreal.log_error('SLEIGH mesh failed '+f+' '+traceback.format_exc())
        if k==0 or len(bad)>5: raise
log('FAILED MESHES',bad)
if EL.does_directory_exist(A+'Tmp'): EL.delete_directory(A+'Tmp')
EL.save_directory(A,False,True); log('IMPORT OK',len(EL.list_assets(A+'Meshes')),'meshes',len(MI),'materials',len(TX),'textures')
