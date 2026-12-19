# Pictures of a plain horse with no tack, for the mixed method. Needs serve.sh running from this folder.
import json,time,urllib.request as u,shutil,pathlib
B='http://127.0.0.1:8199'; W=pathlib.Path.cwd()
def call(p,d=None): return json.load(u.urlopen(u.Request(B+p,json.dumps(d).encode() if d is not None else None,{'Content-Type':'application/json'}),timeout=30))
n=lambda c,**a:{'class_type':c,'inputs':a}
T=('A single hand-carved wooden carousel-style toy horse, standing on four straight separate legs, bare body with no saddle, no bridle, no straps, no harness, no rockers and no base. Smooth plain cream painted body, deeply carved flowing dark brown mane and tail, dark brown hooves, glossy black bead eyes, crisp chiseled wood carving detail in the muscles, ears, nostrils and mouth.'
 ' Product photo of one single object, three-quarter front view, full object visible and centered with space around it, plain light gray studio background, soft even lighting, no harsh shadows, highly detailed realistic materials.')
N='saddle, bridle, reins, straps, harness, blanket, rocker, stand, base, blurry, cropped, multiple objects, text, watermark, people, cluttered background, low quality'
ids=[]
for sd in (11,42,97):
    g={'1':n('UNETLoader',unet_name='qwen_image_2512_fp8_e4m3fn.safetensors',weight_dtype='default'),'2':n('CLIPLoader',clip_name='qwen_2.5_vl_7b_fp8_scaled.safetensors',type='qwen_image',device='default'),'3':n('VAELoader',vae_name='qwen_image_vae.safetensors'),
    '4':n('CLIPTextEncode',clip=['2',0],text=T),'5':n('CLIPTextEncode',clip=['2',0],text=N),'6':n('ModelSamplingAuraFlow',model=['1',0],shift=3.1),'7':n('EmptySD3LatentImage',width=1024,height=1024,batch_size=1),
    '8':n('KSampler',model=['6',0],seed=sd,steps=30,cfg=4.0,sampler_name='euler',scheduler='simple',positive=['4',0],negative=['5',0],latent_image=['7',0],denoise=1),'9':n('VAEDecode',samples=['8',0],vae=['3',0]),'10':n('SaveImage',images=['9',0],filename_prefix='bare%d'%sd)}
    ids.append((sd,call('/prompt',{'prompt':g})['prompt_id']))
for sd,p in ids:
    while p not in (h:=call('/history/'+p)): time.sleep(1)
    assert h[p]['status']['status_str']=='success',h[p]['status']
    o=h[p]['outputs']['10']['images'][0]; (W/'concepts').mkdir(exist_ok=True); shutil.copy(W/'out'/o['subfolder']/o['filename'],W/('concepts/bare_horse_%d.png'%sd)); print(sd,'ok',time.strftime('%H:%M:%S'),flush=True)
