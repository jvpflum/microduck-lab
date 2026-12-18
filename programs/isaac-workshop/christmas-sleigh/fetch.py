import json,os,sys,urllib.request,urllib.parse,hashlib,concurrent.futures as cf,xml.etree.ElementTree as E
R=os.path.join(os.environ['XMAS_ROOT'],'assets')
UA={'User-Agent':'asset-fetch/1.0'}
def get(u,p,md5=None):
    if os.path.exists(p) and (md5 is None or hashlib.md5(open(p,'rb').read()).hexdigest()==md5): return 'have '+p
    os.makedirs(os.path.dirname(p),exist_ok=True)
    for a in range(4):
        try:
            d=urllib.request.urlopen(urllib.request.Request(u,headers=UA),timeout=120).read()
            if md5 and hashlib.md5(d).hexdigest()!=md5: raise ValueError('md5')
            open(p+'.part','wb').write(d); os.replace(p+'.part',p); return 'ok %d %s'%(len(d),p)
        except Exception as e: err=e
    return 'FAIL %s %s'%(u,err)
jobs=[]
B='https://omniverse-content-production.s3.us-west-2.amazonaws.com/'
n='{http://s3.amazonaws.com/doc/2006-03-01/}'
def ls(p):
    t=None
    while 1:
        q={'list-type':2,'prefix':p}
        if t:q['continuation-token']=t
        x=E.fromstring(urllib.request.urlopen(B+'?'+urllib.parse.urlencode(q),timeout=60).read())
        for e in x.iter(n+'Contents'): yield e.find(n+'Key').text
        t=x.findtext(n+'NextContinuationToken')
        if not t:return
keep=[k for k in ls('Assets/Vegetation/Trees/') if '.thumbs' not in k and not k.endswith('/') and (('/materials/' in k and any(s in k.lower() for s in('spruce','pine','fir','needle'))) or k.rsplit('/',1)[-1] in('Norway_Spruce.usd','Colorado_Spruce.usd','Douglas_Fir.usd'))]
keep+=[k for k in ls('Assets/ArchVis/Residential/Decor/CandleHolders/') if '.thumbs' not in k and ('BronzeLantern' in k or '/materials' in k.lower() or '/textures' in k.lower())]
for k in keep: jobs.append((B+urllib.parse.quote(k),os.path.join(R,'nv',*k.split('/')),None))
def ph(a): return json.loads(urllib.request.urlopen(urllib.request.Request('https://api.polyhaven.com/files/'+a,headers=UA),timeout=60).read())
for a in ['fir_sapling_medium','wooden_lantern_01']:
    u=ph(a)['usd']['2k']['usd']; d=os.path.join(R,'ph',a)
    jobs.append((u['url'],os.path.join(d,u['url'].rsplit('/',1)[-1]),u['md5']))
    for k,v in u.get('include',{}).items(): jobs.append((v['url'],os.path.join(d,*k.split('/')),v['md5']))
for a,maps in {'snow_02':['Diffuse','nor_gl','Rough','Displacement'],'velour_velvet':None,'knitted_fleece':None,'wood_table':None}.items():
    f=ph(a)
    for m,v in f.items():
        if (maps and m not in maps) or m not in('Diffuse','nor_gl','Rough','Displacement') : continue
        r='4k' if a=='snow_02' else '2k'
        x=v[r].get('jpg') or v[r].get('png'); jobs.append((x['url'],os.path.join(R,'ph',a,m+os.path.splitext(x['url'])[1]),x['md5']))
for a in ['winter_evening','snowy_forest','snowy_hillside','snow_field_2']:
    x=ph(a)['hdri']['4k']['hdr']; jobs.append((x['url'],os.path.join(R,'ph','hdri',a+'.hdr'),x['md5']))
with cf.ThreadPoolExecutor(6) as ex:
    res=list(ex.map(lambda j:get(*j),jobs))
print('\n'.join(res)); print('jobs',len(jobs),'fail',sum(r.startswith('FAIL') for r in res))
