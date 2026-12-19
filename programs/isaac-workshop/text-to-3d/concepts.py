# Concept pictures for a list of props. Needs serve.sh running.
import json,time,urllib.request,sys
U="http://127.0.0.1:8199"
STY=" Product photo of one single object, three-quarter front view, full object visible and centered with space around it, plain light gray studio background, soft even lighting, no harsh shadows, highly detailed realistic materials, handcrafted Christmas decoration."
P={
"fox":"A sitting red fox figurine wearing a chunky knitted green scarf, fluffy tail curled around its feet, friendly face.",
"owl":"A plump snowy owl figurine with detailed white and gray feathers, wearing a small red Santa hat, perched on a short birch log.",
"teddy":"A vintage brown mohair teddy bear sitting upright, with a red satin bow tie, stitched nose and visible seams.",
"rocking_horse":"An antique painted wooden rocking horse, cream body with red saddle, gold trim, brown mane, on curved red wooden rockers.",
"cocoa_cart":"A small red wooden hot cocoa cart with two spoked wheels, a striped red and white awning, a copper kettle and four white mugs on the counter.",
"fawn":"A small sitting reindeer fawn figurine with short fuzzy antlers, spotted brown coat, a red collar with one gold bell.",
}
def post(g):
    r=urllib.request.Request(U+"/prompt",json.dumps({"prompt":g}).encode(),{"Content-Type":"application/json"})
    try: return json.load(urllib.request.urlopen(r))["prompt_id"]
    except urllib.error.HTTPError as e: sys.exit(e.read().decode()[:3000])
for i,(k,t) in enumerate(P.items()):
    n=lambda c,**a:{"class_type":c,"inputs":a}
    g={"1":n("UNETLoader",unet_name="qwen_image_2512_fp8_e4m3fn.safetensors",weight_dtype="default"),
    "2":n("CLIPLoader",clip_name="qwen_2.5_vl_7b_fp8_scaled.safetensors",type="qwen_image",device="default"),
    "3":n("VAELoader",vae_name="qwen_image_vae.safetensors"),
    "4":n("CLIPTextEncode",clip=["2",0],text=t+STY),
    "5":n("CLIPTextEncode",clip=["2",0],text="blurry, cropped, multiple objects, text, watermark, people, cluttered background, low quality"),
    "6":n("ModelSamplingAuraFlow",model=["1",0],shift=3.1),
    "7":n("EmptySD3LatentImage",width=1024,height=1024,batch_size=1),
    "8":n("KSampler",model=["6",0],seed=1225+i,steps=30,cfg=4.0,sampler_name="euler",scheduler="simple",positive=["4",0],negative=["5",0],latent_image=["7",0],denoise=1),
    "9":n("VAEDecode",samples=["8",0],vae=["3",0]),
    "10":n("SaveImage",images=["9",0],filename_prefix="concept/"+k)}
    t0=time.monotonic(); p=post(g)
    while True:
        h=json.load(urllib.request.urlopen(U+"/history/"+p))
        if p in h: break
        time.sleep(1)
    s=h[p]["status"]; print(k,s["status_str"],round(time.monotonic()-t0,1),"s",flush=True)
    if s["status_str"]!="success": sys.exit(json.dumps(s["messages"])[-2500:])
print("PAINT DONE")
