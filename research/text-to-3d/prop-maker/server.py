"""Prop Maker: idea -> pictures -> 3D model -> NAS. One job at a time; the 3D engine only runs while there is work."""
import asyncio,hashlib,io,json,os,re,secrets,shutil,signal,sys,time
from pathlib import Path
from aiohttp import web,ClientSession,ClientTimeout
from PIL import Image
W=Path(__file__).resolve().parent; DATA=W/'data'; ITEMS=DATA/'items'; NAS=Path(os.environ.get('PROP_MAKER_NAS','/mnt/3d-models')); STATIC=W/'static'
PY=sys.executable; CU=Path(os.environ.get('COMFYUI_DIR',Path.home()/'ComfyUI')); CPY=os.environ.get('COMFYUI_PYTHON',str(CU.parent/'venv/bin/python')); PORT=8198; U=f'http://127.0.0.1:{PORT}'
NEED,FLOOR,IDLE=30000,8000,600          # MB free to start, MB free that stops our engine, seconds idle before it stops
OWNER=(W/'owner').read_text().strip()   # the one Tailscale login that may use the page; see the README
LOOKS={'christmas':' Handcrafted Christmas decoration.','realistic':' Realistic real-world object, true-to-life materials.','toy':' Charming collectible toy, smooth clean shapes, painted finish.','stylized':' Stylized game asset, bold clean shapes, hand-painted textures.'}
STY=' Product photo of one single object, three-quarter front view, full object visible and centered with space around it, plain light gray studio background, soft even lighting, no harsh shadows, highly detailed realistic materials.'
items={}; queue=[]; now=None; engine=None; cancelled=False; last_work=0.; waiting=''; wake=asyncio.Event()

def free_mb():
    with open('/proc/meminfo') as f:
        for l in f:
            if l.startswith('MemAvailable'): return int(l.split()[1])//1024
def nas_on():
    """True only when the real NAS share is mounted, so nothing is ever written to the empty folder under it."""
    try: os.listdir(NAS)
    except OSError: return False
    return any(l.split()[1]==str(NAS) and l.split()[2]=='cifs' for l in open('/proc/mounts'))
def save(it):
    d=ITEMS/it['id']; d.mkdir(parents=True,exist_ok=True); t=d/'item.json.tmp'; t.write_text(json.dumps(it,indent=1)); t.replace(d/'item.json')
def saveq(): (DATA/'queue.json').write_text(json.dumps(([now] if now else [])+queue))
def slug(s): return re.sub(r'[^A-Za-z0-9]+','_',s).strip('_')[:40] or 'prop'
def new(name,prompt,look):
    i=time.strftime('%Y%m%d-%H%M%S-')+secrets.token_hex(2); it=dict(id=i,name=name[:60],prompt=prompt,look=look,created=time.time(),pictures=[],model=None,nas=None,error='')
    items[i]=it; save(it); return it
def push(kind,it,**a): queue.append(dict(kind=kind,id=it['id'],added=time.time(),**a)); it['error']=''; save(it); saveq(); wake.set()

class Stop(Exception): pass
async def comfy(path,data=None,raw=False):
    async with ClientSession(timeout=ClientTimeout(total=120)) as s:
        async with (s.post(U+path,json=data) if data is not None else s.get(U+path)) as r:
            b=await r.read()
            if r.status>=400: raise RuntimeError(f'engine said {r.status}: '+b.decode(errors='replace')[:300])
            return b if raw else (json.loads(b) if b.strip() else {})
async def engine_up():
    global engine,waiting
    if engine and engine.returncode is None: return
    while free_mb()<NEED:
        waiting=f'Waiting for memory: {free_mb()//1000} GB free on the Spark, {NEED//1000} GB needed.'
        if cancelled: raise Stop
        await asyncio.sleep(3)
    waiting=''
    for d in ('out','in','tmp','user'): (W/'engine'/d).mkdir(parents=True,exist_ok=True)
    E=W/'engine'; log=open(E/'log','wb')
    engine=await asyncio.create_subprocess_exec('nice','-n','10',CPY,'main.py','--listen','127.0.0.1','--port',str(PORT),'--output-directory',str(E/'out'),'--input-directory',str(E/'in'),'--temp-directory',str(E/'tmp'),'--user-directory',str(E/'user'),'--database-url',f'sqlite:///{E}/user/comfy.db','--disable-all-custom-nodes','--disable-smart-memory','--cache-none',cwd=CU,stdout=log,stderr=log,start_new_session=True)
    asyncio.create_task(guard(engine))
    for _ in range(180):
        if cancelled: raise Stop
        if engine.returncode is not None: raise RuntimeError('The 3D engine did not start. See engine/log on the Spark.')
        try: await comfy('/system_stats'); return
        except Exception: await asyncio.sleep(1)
    raise RuntimeError('The 3D engine took more than 3 minutes to start.')
async def engine_down():
    global engine
    if engine and engine.returncode is None:
        engine.terminate()
        try: await asyncio.wait_for(engine.wait(),20)
        except asyncio.TimeoutError: engine.kill(); await engine.wait()
    engine=None
async def guard(p):
    while p.returncode is None:
        if free_mb()<FLOOR:
            p.low=True; p.terminate(); return
        await asyncio.sleep(1)

async def paint(job,it):
    n=lambda c,**a:{'class_type':c,'inputs':a}; seed=secrets.randbelow(2**31)
    g={'1':n('UNETLoader',unet_name='qwen_image_2512_fp8_e4m3fn.safetensors',weight_dtype='default'),'2':n('CLIPLoader',clip_name='qwen_2.5_vl_7b_fp8_scaled.safetensors',type='qwen_image',device='default'),'3':n('VAELoader',vae_name='qwen_image_vae.safetensors'),
    '4':n('CLIPTextEncode',clip=['2',0],text=it['prompt'].rstrip('. ')+'.'+STY+LOOKS.get(it['look'],'')),'5':n('CLIPTextEncode',clip=['2',0],text='blurry, cropped, multiple objects, text, watermark, people, cluttered background, low quality'),
    '6':n('ModelSamplingAuraFlow',model=['1',0],shift=3.1),'7':n('EmptySD3LatentImage',width=1024,height=1024,batch_size=1),
    '8':n('KSampler',model=['6',0],seed=seed,steps=30,cfg=4.0,sampler_name='euler',scheduler='simple',positive=['4',0],negative=['5',0],latent_image=['7',0],denoise=1),'9':n('VAEDecode',samples=['8',0],vae=['3',0]),'10':n('SaveImage',images=['9',0],filename_prefix='p/'+it['id'])}
    p=(await comfy('/prompt',{'prompt':g}))['prompt_id']
    while True:
        if cancelled: await comfy('/interrupt',{}); raise Stop
        if engine.returncode is not None: raise RuntimeError('engine stopped')
        h=await comfy('/history/'+p)
        if p in h: break
        await asyncio.sleep(1)
    if h[p]['status']['status_str']!='success': raise RuntimeError('The picture failed: '+json.dumps(h[p]['status']['messages'])[-300:])
    o=h[p]['outputs']['10']['images'][0]; src=W/'engine/out'/o['subfolder']/o['filename']; add_picture(it,Image.open(src),seed); src.unlink()
def add_picture(it,im,seed=None):
    k=max([p['n'] for p in it['pictures']],default=0)+1; d=ITEMS/it['id']; im=im.convert('RGB'); im.thumbnail((2048,2048),Image.LANCZOS); im.save(d/f'picture{k}.png'); t=im.copy(); t.thumbnail((800,800),Image.LANCZOS); t.save(d/f'picture{k}.jpg',quality=88)
    it['pictures'].append(dict(n=k,seed=seed)); save(it)

async def run(*a,env=None,log=None,timeout=3600):
    p=await asyncio.create_subprocess_exec(*a,stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.STDOUT,env={**os.environ,**(env or {})},start_new_session=True); t=asyncio.create_task(p.communicate()); t0=time.monotonic()
    while not t.done():
        await asyncio.wait({t},timeout=1)
        if t.done(): break
        dead=env and engine.returncode is not None
        if cancelled or dead or time.monotonic()-t0>timeout:
            os.killpg(p.pid,signal.SIGTERM); await t
            if cancelled: raise Stop
            raise RuntimeError('engine stopped' if dead else 'It took too long and was stopped.')
    o=t.result()[0].decode(errors='replace')
    if log: log.write_text(o)
    if p.returncode: raise RuntimeError((o.strip().splitlines() or ['unknown error'])[-1][:300])
    return o
async def build(job,it):
    d=ITEMS/it['id']; r=d/'raw'; shutil.rmtree(r,ignore_errors=True); r.mkdir()
    await run(PY,str(W/'gen3d.py'),'--model','pixal3d','--image',str(d/f"picture{job['picture']}.png"),'--seed',str(secrets.randbelow(2**31)),'--res','1024','--tex','4096','--faces-hi','200000','--faces-lo','50000','--out',str(r),'--csv',str(DATA/'runs.csv'),env={'COMFY_URL':U},log=d/'build.log')
    shutil.rmtree(W/'engine/out/image-to-3d',ignore_errors=True)
    hi=next(r.glob('*_hi_*.glb')); lo=next(r.glob('*_lo_*.glb'))
    await export(it,hi,lo,dict(metal=job['metal'],level=None,height_cm=job['height_cm']),job['picture'])
    shutil.rmtree(r)
async def export(it,hi,lo,s,picture):
    d=ITEMS/it['id']; tmp=d/'files.new'; shutil.rmtree(tmp,ignore_errors=True)
    o=json.loads((await run(PY,str(W/'export.py'),str(hi),str(lo),str(tmp),json.dumps(dict(s,name=it['name'])))).strip().splitlines()[-1])
    shutil.copy(d/f'picture{picture}.png',tmp/f"{o['name']}_picture.png")
    (tmp/'about.json').write_text(json.dumps(dict(name=it['name'],idea=it['prompt'],look=it['look'],made=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),models='Qwen-Image 2512, Pixal3D',**{k:v for k,v in o.items() if k!='name'}),indent=1))
    shutil.rmtree(d/'files',ignore_errors=True); tmp.rename(d/'files'); it['model']=dict(o,file=o['name'],picture=picture,v=int(time.time())); it['nas']=dict(state='pending',folder=(it['nas'] or {}).get('folder')); save(it)
async def restyle(job,it):
    f=await asyncio.to_thread(fetch,it)
    await export(it,f/f"{it['model']['file']}.glb",f/f"{it['model']['file']}_light.glb",dict(metal=job['metal'],level=job['level'],height_cm=job['height_cm']),it['model']['picture'])

# --- NAS: copy, compare checksums, then drop the big local files (the light model and picture stay for the page)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        while b:=f.read(1<<20): h.update(b)
    return h.hexdigest()
def big(f,it): return not (f.name.endswith('_light.glb') or f.name=='about.json')
def to_nas(it):
    src=ITEMS/it['id']/'files'
    if not nas_on(): return False
    folder=it['nas'].get('folder') or f"{slug(it['name'])} {it['id']}"; dst=NAS/folder; part=NAS/f".{folder}.part"
    if part.exists(): shutil.rmtree(part)
    part.mkdir(); fs=[f for f in src.rglob('*') if f.is_file()]
    if not fs: raise RuntimeError('nothing to save')
    for f in fs:
        t=part/f.relative_to(src); t.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(f,t)
        if t.stat().st_size!=f.stat().st_size or sha(t)!=sha(f): raise RuntimeError('a file did not match after copying to the NAS')
    old=NAS/f".{folder}.old"
    if old.exists(): shutil.rmtree(old)
    if dst.exists(): dst.rename(old)
    part.rename(dst)
    if old.exists(): shutil.rmtree(old)
    it['nas']=dict(state='saved',folder=folder,mb=round(sum(f.stat().st_size for f in fs)/1e6)); save(it)
    for f in fs:
        if big(f,it): f.unlink()
    return True
def find(it,rel):
    p=ITEMS/it['id']/'files'/rel
    if p.is_file(): return p
    if it.get('nas') and it['nas'].get('folder') and nas_on():
        p=NAS/it['nas']['folder']/rel
        if p.is_file(): return p
def fetch(it):
    """full files back from the NAS into a scratch folder, so an export can be redone"""
    t=ITEMS/it['id']/'again'; shutil.rmtree(t,ignore_errors=True); t.mkdir()
    for s in ('.glb','_light.glb'):
        n=it['model']['file']+s; p=find(it,n)
        if not p: raise RuntimeError('The NAS is not reachable, so the full model could not be read.')
        shutil.copyfile(p,t/n)
    return t
async def nas_loop():
    while True:
        for it in list(items.values()):
            if (it.get('nas') or {}).get('state')=='pending' and not (now and now['id']==it['id']):
                try:
                    if not await asyncio.to_thread(to_nas,it): break
                except Exception as e: it['nas']['why']=str(e)[:200]; save(it)
        await asyncio.sleep(5)

async def worker():
    global now,cancelled,last_work,waiting
    while True:
        if not queue:
            if engine and time.monotonic()-last_work>IDLE: await engine_down()
            wake.clear()
            try: await asyncio.wait_for(wake.wait(),5)
            except asyncio.TimeoutError: pass
            continue
        now=queue.pop(0); now['started']=time.time(); cancelled=False; saveq(); it=items.get(now['id'])
        try:
            if it:
                if now['kind']!='restyle': await engine_up()
                now['started']=time.time(); await dict(paint=paint,build=build,restyle=restyle)[now['kind']](now,it)
        except Stop: pass
        except Exception as e:
            it['error']='The Spark ran low on memory, so I stopped this job to protect the other services. Try again later.' if getattr(engine,'low',False) else (str(e) or type(e).__name__)
            print('JOB FAILED',now,repr(e),flush=True); save(it)
        if it: [shutil.rmtree(ITEMS/it['id']/x,ignore_errors=True) for x in ('raw','again','files.new')]
        waiting=''; now=None; last_work=time.monotonic(); saveq()

# --- web
@web.middleware
async def door(q,handler):
    if q.headers.get('Tailscale-User-Login')!=OWNER: raise web.HTTPForbidden(text='Open this page from one of your own Tailscale devices.')
    if q.method=='POST' and q.headers.get('X-Prop-Maker')!='1': raise web.HTTPForbidden(text='no')
    r=await handler(q); r.headers.update({'Content-Security-Policy':"default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; script-src 'self' 'wasm-unsafe-eval'; connect-src 'self' blob: data:; worker-src blob:; frame-ancestors 'none'",'X-Content-Type-Options':'nosniff','Referrer-Policy':'no-referrer'}); return r
def item(q):
    it=items.get(q.match_info['id'])
    if not it: raise web.HTTPNotFound(text='That prop is gone.')
    return it
def busy(it): return any(j['id']==it['id'] for j in queue+([now] if now else []))
def height(b):
    try: h=float(b.get('height_cm',30))
    except (TypeError,ValueError): h=0
    if not 0.5<=h<=2000: raise web.HTTPBadRequest(text='Height must be between 0.5 and 2000 cm.')
    return h
async def state(q):
    js=[dict(j,now=True) for j in [now] if j]+queue
    return web.json_response(dict(items=sorted(items.values(),key=lambda i:-i['created']),jobs=js,time=time.time(),waiting=waiting,free_gb=round(free_mb()/1000),engine=bool(engine and engine.returncode is None),nas=await asyncio.to_thread(nas_on)))
def count(b):
    n=b.get('count',2)
    if n not in (1,2,4): raise web.HTTPBadRequest(text='Pick 1, 2 or 4 pictures.')
    return n
async def ideas(q):
    b=await q.json(); p=str(b.get('prompt','')).strip()[:1000]; n=count(b)
    if not p: raise web.HTTPBadRequest(text='Describe the prop first.')
    nm=str(b.get('name','')).strip() or ' '.join(re.sub(r'^(an?|the)\s+','',p,flags=re.I).split()[:5]).strip(' ,.')
    it=new(nm,p,b.get('look') if b.get('look') in LOOKS else 'realistic')
    for _ in range(n): push('paint',it)
    return web.json_response(it)
async def more(q):
    it=item(q); n=count(await q.json())
    if not it['prompt']: raise web.HTTPBadRequest(text='This one came from your own picture.')
    for _ in range(n): push('paint',it)
    return web.json_response({})
async def upload(q):
    f=(await q.post()).get('picture')
    if not hasattr(f,'file'): raise web.HTTPBadRequest(text='Choose a picture.')
    try: im=await asyncio.to_thread(lambda:Image.open(f.file).convert('RGB'))
    except Exception: raise web.HTTPBadRequest(text='That file is not a picture I can read. Use JPG, PNG or WebP.')
    it=new(Path(f.filename).stem,'','') ; add_picture(it,im); return web.json_response(it)
async def do_build(q):
    it=item(q); b=await q.json()
    if b.get('picture') not in [p['n'] for p in it['pictures']]: raise web.HTTPBadRequest(text='Pick a picture first.')
    if any(j['id']==it['id'] and j['kind']!='paint' for j in queue+([now] if now else [])): raise web.HTTPConflict(text='This prop is already being built.')
    push('build',it,picture=b['picture'],metal=bool(b.get('metal')),height_cm=height(b)); return web.json_response({})
async def do_restyle(q):
    it=item(q); b=await q.json()
    if not it['model'] or busy(it): raise web.HTTPConflict(text='Wait for the current job on this prop to finish.')
    push('restyle',it,metal=bool(b.get('metal')),level=bool(b.get('level')),height_cm=height(b)); return web.json_response({})
async def cancel(q):
    global cancelled
    it=item(q); queue[:]=[j for j in queue if j['id']!=it['id']]
    if now and now['id']==it['id']: cancelled=True
    saveq(); return web.json_response({})
async def rename(q):
    it=item(q); n=str((await q.json()).get('name','')).strip()[:60]
    if n: it['name']=n; save(it)
    return web.json_response({})
async def remove(q):
    it=item(q)
    if busy(it) or (it.get('nas') or {}).get('state')=='pending': raise web.HTTPConflict(text='Wait until this prop has finished and saved.')
    def mv():
        if it.get('nas'):
            if not nas_on(): raise web.HTTPConflict(text='The NAS is not reachable right now.')
            s=NAS/it['nas']['folder']; (NAS/'_removed').mkdir(exist_ok=True)
            if s.exists(): s.rename(NAS/'_removed'/s.name)
        (DATA/'removed').mkdir(exist_ok=True); (ITEMS/it['id']).rename(DATA/'removed'/it['id'])
    await asyncio.to_thread(mv); items.pop(it['id']); return web.json_response({})
async def files(q):
    it=item(q); n=q.match_info['name']; m=it['model']
    if re.fullmatch(r'picture\d+\.(jpg|png)',n): p=ITEMS/it['id']/n
    elif m and n in (m['file']+'.glb',m['file']+'_light.glb',m['file']+'.usdz'): p=await asyncio.to_thread(find,it,n)
    elif m and n==m['file']+'_usd.zip':
        def z():
            import zipfile; names=[f"usd/{m['file']}.usd"]; base=None
            p=find(it,names[0])
            if not p: return None
            o=DATA/'zip'; o.mkdir(exist_ok=True); [x.unlink() for x in o.iterdir() if time.time()-x.stat().st_mtime>3600]; f=o/f"{it['id']}-{m['v']}.zip"
            if not f.exists():
                t=f.with_suffix('.tmp')
                with zipfile.ZipFile(t,'w',zipfile.ZIP_STORED) as a:
                    for x in sorted(p.parent.rglob('*')):
                        if x.is_file(): a.write(x,Path(m['file'])/x.relative_to(p.parent))
                t.replace(f)
            return f
        p=await asyncio.to_thread(z)
    else: raise web.HTTPNotFound()
    if not p or not p.is_file(): raise web.HTTPNotFound(text='That file is on the NAS, which is not reachable right now.')
    h={'Cache-Control':'private, max-age=86400'}
    if n.endswith('.usdz'): h['Content-Type']='model/vnd.usdz+zip'
    if n.endswith('.glb'): h['Content-Type']='model/gltf-binary'
    if 'dl' in q.query: h['Content-Disposition']=f'attachment; filename="{n}"'
    return web.FileResponse(p,headers=h)
async def index(q): return web.FileResponse(STATIC/'index.html',headers={'Cache-Control':'no-cache'})
async def start(app):
    ITEMS.mkdir(parents=True,exist_ok=True)
    for f in ITEMS.glob('*/item.json'): it=json.loads(f.read_text()); items[it['id']]=it
    try: queue[:]=[j for j in json.loads((DATA/'queue.json').read_text()) if j['id'] in items]
    except FileNotFoundError: pass
    app['t']=[asyncio.create_task(worker()),asyncio.create_task(nas_loop())]
async def stop(app):
    [t.cancel() for t in app['t']]; await engine_down()
app=web.Application(middlewares=[door],client_max_size=30<<20); app.on_startup.append(start); app.on_cleanup.append(stop)
app.add_routes([web.get('/',index),web.get('/api/state',state),web.post('/api/ideas',ideas),web.post('/api/upload',upload)]+[web.post('/api/items/{id}/'+n,f) for n,f in dict(more=more,build=do_build,restyle=do_restyle,cancel=cancel,rename=rename,remove=remove).items()]+[web.get('/files/{id}/{name}',files),web.static('/static',STATIC)])
if __name__=='__main__':
    os.umask(0o077); s=W/'http.sock'; s.unlink(missing_ok=True); web.run_app(app,path=str(s),access_log=None)
