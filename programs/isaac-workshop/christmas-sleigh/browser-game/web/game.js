import * as T from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {EffectComposer} from 'three/addons/postprocessing/EffectComposer.js';
import {RenderPass} from 'three/addons/postprocessing/RenderPass.js';
import {UnrealBloomPass} from 'three/addons/postprocessing/UnrealBloomPass.js';
import {OutputPass} from 'three/addons/postprocessing/OutputPass.js';
import * as snd from './sound.js';

// Real size in metres, Z up, like the Omniverse scene. A duck is about 25 cm tall.
const $=i=>document.getElementById(i),V=(x=0,y=0,z=0)=>new T.Vector3(x,y,z),{sin,cos,PI,hypot,min,max,abs,floor}=Math,clamp=(x,a,b)=>min(b,max(a,x)),sm=(a,b,x)=>{x=clamp((x-a)/(b-a),0,1);return x*x*(3-2*x)};
let seed=7;const rnd=()=>{seed=(seed*1664525+1013904223)>>>0;return seed/4294967296},rr=(a,b)=>a+(b-a)*rnd();
T.Object3D.DEFAULT_UP.set(0,0,1);
const touch=matchMedia('(pointer:coarse)').matches;if(touch)document.documentElement.classList.add('touch');
const R=new T.WebGLRenderer({canvas:$('view'),antialias:false,powerPreference:'high-performance'});
R.toneMapping=T.ACESFilmicToneMapping;R.toneMappingExposure=.98;R.shadowMap.enabled=true;R.shadowMap.type=T.PCFSoftShadowMap;
const scene=new T.Scene(),cam=new T.PerspectiveCamera(50,1,.03,140);cam.up.set(0,0,1);
scene.fog=new T.FogExp2(0x16244f,.042);

// ---------------------------------------------------------------- the trail: one loop, starting on the film's straight
const CP=[[-4,0],[0,0],[4.2,0],[8,1],[10.2,4],[9,7.6],[5.4,8.6],[3,10.4],[1.6,13.2],[-2,14.2],[-5.6,12.6],[-6.6,9.4],[-9.6,7.4],[-10.6,3.8],[-8,.8]];
const curve=new T.CatmullRomCurve3(CP.map(p=>V(p[0],p[1],0)),true,'centripetal'),LEN=curve.getLength(),NS=420,TR=curve.getSpacedPoints(NS).slice(0,NS);
const near=(x,y)=>{let b=1e9,k=0;for(let i=0;i<NS;i++){const p=TR[i],d=(p.x-x)**2+(p.y-y)**2;if(d<b){b=d;k=i}}return[Math.sqrt(b),k]};
const at=(s,off=0)=>{const i=floor(((s%1)+1)%1*NS),p=TR[i],q=TR[(i+1)%NS],a=Math.atan2(q.y-p.y,q.x-p.x);return{x:p.x-sin(a)*off,y:p.y+cos(a)*off,a}};
const HALF=.72,START=at(0);
function ground(x,y,d=near(x,y)[0]){const v=1-sm(0,1.6,hypot(max(0,abs(x-.4)-3.6),max(0,abs(y-1.2)-1.2))),k=sm(.75,2.6,d)*(1-.8*v),far=sm(6,22,hypot(x,y-6)-4);
  return .03*sm(.6,.95,d)+k*(.10+.09*sin(x*.9+1)*cos(y*.8)+.05*sin(x*2.1+y*1.7)+.02*sin(x*5+y*3.1))+far*(1.1+.9*sin(x*.21)*cos(y*.24))}

// ---------------------------------------------------------------- load
const tl=new T.TextureLoader(),tex=(n,srgb=true)=>{const t=tl.load(n);t.wrapS=t.wrapT=T.RepeatWrapping;t.anisotropy=8;if(srgb)t.colorSpace=T.SRGBColorSpace;return t};
async function getGLB(){const r=await fetch('scene.json');if(!r.ok)throw Error('scene '+r.status);const rd=r.body.getReader(),b=[];let n=0;for(;;){const{done,value}=await rd.read();if(done)break;b.push(value);n+=value.length;$('go').textContent='Loading the forest, '+(n/1e6).toFixed(1)+' MB'}const d=JSON.parse(await new Blob(b).text()),raw=atob(d.bin),pad=x=>x+(-x&3);      // put the GLB back together from JSON + base64
  const j=new TextEncoder().encode(JSON.stringify(d.gltf)),J=pad(j.length),B=pad(raw.length),u=new Uint8Array(28+J+B).fill(32,20,20+J),v=new DataView(u.buffer);
  [0x46546C67,2,u.length,J,0x4E4F534A].forEach((x,i)=>v.setUint32(i*4,x,true));u.set(j,20);v.setUint32(20+J,B,true);v.setUint32(24+J,0x004E4942,true);for(let i=0;i<raw.length;i++)u[28+J+i]=raw.charCodeAt(i);
  return new GLTFLoader().parseAsync(u.buffer,'')}
const MAPS={RackFace:tex('rack.jpg'),Ginger:tex('ginger.jpg'),Knit:tex('knit.jpg'),PaperRed:tex('pR.jpg'),PaperGreen:tex('pG.jpg'),PaperWhite:tex('pW.jpg'),PaperBlue:tex('pB.jpg'),PaperGold:tex('pY.jpg')};
MAPS.RackFace.wrapS=MAPS.RackFace.wrapT=T.ClampToEdgeWrapping;MAPS.RackFace.flipY=false;
const MAT={},C3=(r,g,b)=>new T.Color(r,g,b);
function fix(m){                                  // one shared material per name
  if(MAT[m.name])return MAT[m.name];const n=m.name,o=new T.MeshStandardMaterial({name:n,color:m.color,roughness:m.clearcoat?m.roughness*.75:m.roughness,metalness:m.metalness,emissive:m.emissive,emissiveIntensity:m.emissiveIntensity,vertexColors:n==='Coat'});
  const k=n.startsWith('Knit')?'Knit':n;if(MAPS[k])o.map=MAPS[k];if(n==='RackFace'){o.emissive=C3(1,1,1);o.emissiveMap=o.map;o.emissiveIntensity=.5}
  if(/^Bulb|^Gum|^Star|Glow|^Led|RedNose|NameGold|Flame/.test(n)){o.userData.glow=true;if(/^Bulb/.test(n))o.emissiveIntensity=3.2;if(/^Gum/.test(n))o.emissiveIntensity=.9;if(n==='StarGold')o.emissiveIntensity=1.6;if(n==='NameGold')o.emissiveIntensity=.7;if(n==='WindowGlow')o.emissiveIntensity=2;if(n==='RedNose')o.emissiveIntensity=5}
  return MAT[n]=o}
const named=(n,c,o={})=>MAT[n]||(MAT[n]=new T.MeshStandardMaterial({name:n,color:C3(...c),...o}));
const BK={gloss:new T.MeshStandardMaterial({vertexColors:true,roughness:.28}),matte:new T.MeshStandardMaterial({vertexColors:true,roughness:.8}),metal:new T.MeshStandardMaterial({vertexColors:true,roughness:.26,metalness:1})};
const nm=o=>o.userData.name||o.name;
function bake(root,swap={}){                      // fewer draw calls: plain colours of one moving part become one mesh
  root.traverse(o=>{if(o.isMesh)o.material=swap[o.material.name]||fix(o.material)});
  const parts=[];root.traverse(o=>{const ms=o.isMesh?[o]:o.children.filter(c=>c.isMesh&&!c.children.length&&c.matrix.equals(new T.Matrix4())&&!nm(c).includes(':'));if(ms.length&&!parts.some(p=>p[1].includes(o)))parts.push([o,ms])});
  for(const[o,ms]of parts){const b={};for(const m of ms){const t=m.material;if(t.map||t.userData.glow||t.vertexColors)continue;(b[t.metalness>.5?'metal':t.roughness<.5?'gloss':'matte']??=[]).push(m)}
    for(const k in b){const L=b[k];let nv=0,ni=0;for(const m of L){nv+=m.geometry.attributes.position.count;ni+=m.geometry.index.count}const P=new Float32Array(nv*3),N=new Float32Array(nv*3),C=new Float32Array(nv*3),I=new Uint32Array(ni);let a=0,i=0;
      for(const m of L){const g=m.geometry,p=g.attributes.position,n=g.attributes.normal,c=m.material.color;for(let q=0;q<p.count;q++){const z=(a+q)*3;P[z]=p.getX(q);P[z+1]=p.getY(q);P[z+2]=p.getZ(q);N[z]=n.getX(q);N[z+1]=n.getY(q);N[z+2]=n.getZ(q);C[z]=c.r;C[z+1]=c.g;C[z+2]=c.b}for(let q=0;q<g.index.count;q++)I[i++]=g.index.getX(q)+a;a+=p.count}
      const g=new T.BufferGeometry();g.setAttribute('position',new T.BufferAttribute(P,3));g.setAttribute('normal',new T.BufferAttribute(N,3));g.setAttribute('color',new T.BufferAttribute(C,3));g.setIndex(new T.BufferAttribute(I,1));
      if(L.includes(o)){o.geometry=g;o.material=BK[k]}else{for(const m of L)m.removeFromParent();o.add(new T.Mesh(g,BK[k]))}}}
  root.traverse(o=>{if(o.isMesh){o.castShadow=!o.material.userData.glow;o.receiveShadow=true}});return root}

const [gltf,gait]=await Promise.all([getGLB(),fetch('gait.json').then(r=>r.json())]).catch(e=>{$('go').textContent='The forest did not load. Reload to try again.';throw e});
const PROTO={};for(const c of[...gltf.scene.children[0].children])PROTO[nm(c)]=c;
const get=n=>PROTO[n].clone(true);

// ---------------------------------------------------------------- sky and light
const sky=tl.load('sky.jpg',t=>{t.mapping=T.EquirectangularReflectionMapping;t.colorSpace=T.SRGBColorSpace;scene.background=t;const p=new T.PMREMGenerator(R);scene.environment=p.fromEquirectangular(t).texture;p.dispose()});
scene.backgroundRotation.set(PI/2,0,0);scene.environmentRotation.set(PI/2,0,0);scene.backgroundIntensity=.9;scene.environmentIntensity=1.25;
const hemi=new T.HemisphereLight(0x8fa9ff,0x2a3566,.75);hemi.position.set(0,0,1);scene.add(hemi);
const moon=new T.DirectionalLight(0xb4c8ff,1.9);moon.castShadow=true;moon.shadow.mapSize.set(2048,2048);Object.assign(moon.shadow.camera,{left:-3.6,right:3.6,top:3.6,bottom:-3.6,near:.5,far:14});moon.shadow.bias=-.0006;moon.shadow.normalBias=.006;scene.add(moon,moon.target);
const lamp=new T.PointLight(0xffb066,.7,2.8,1.6);scene.add(lamp);
for(const[x,y,z,c,i,d]of[[-.3,.75,.9,0xff3a30,.9,3],[1.7,.9,.8,0xffb060,.8,3],[8.6,9.4,1,0xff9c48,5,6],[-1.2,6.4,1.6,0xffc27a,5,6]]){const l=new T.PointLight(c,i,d,1.6);l.position.set(x,y,z);scene.add(l)}

// ---------------------------------------------------------------- snow ground
const clock={value:0};{
  const X0=-19,X1=19,Y0=-9,Y1=23,nx=270,ny=230,P=new Float32Array(nx*ny*3),U=new Float32Array(nx*ny*2),C=new Float32Array(nx*ny*3),I=[];
  for(let i=0;i<nx;i++)for(let j=0;j<ny;j++){const k=i*ny+j,x=X0+(X1-X0)*i/(nx-1),y=Y0+(Y1-Y0)*j/(ny-1),d=near(x,y)[0],t=1-sm(.5,.8,d);P.set([x,y,ground(x,y,d)],k*3);U.set([x*.9,y*.9],k*2);C.set([.86-.13*t,.91-.10*t,.98-.05*t],k*3);if(i<nx-1&&j<ny-1)I.push(k,k+ny,k+ny+1,k,k+ny+1,k+1)}
  const g=new T.BufferGeometry();g.setAttribute('position',new T.BufferAttribute(P,3));g.setAttribute('uv',new T.BufferAttribute(U,2));g.setAttribute('color',new T.BufferAttribute(C,3));g.setIndex(I);g.computeVertexNormals();
  const m=new T.MeshStandardMaterial({vertexColors:true,roughness:.82,normalMap:tex('lumps.jpg',false),normalScale:new T.Vector2(.55,.55)});
  m.onBeforeCompile=s=>{s.uniforms.uT=clock;s.vertexShader=s.vertexShader.replace('#include <common>','#include <common>\nvarying vec3 vW;').replace('#include <project_vertex>','#include <project_vertex>\nvW=(modelMatrix*vec4(transformed,1.)).xyz;');
    s.fragmentShader=s.fragmentShader.replace('#include <common>','#include <common>\nuniform float uT;varying vec3 vW;float h1(vec2 p){p=fract(p*vec2(123.34,456.21));p+=dot(p,p+45.32);return fract(p.x*p.y);}').replace('#include <emissivemap_fragment>','#include <emissivemap_fragment>\n{vec2 c=floor(vW.xy*150.);float r=h1(c),d=distance(cameraPosition,vW);float tw=pow(max(0.,sin(r*900.+uT*(1.+r*3.)+dot(normalize(cameraPosition-vW),vec3(31.,17.,23.)))),24.);totalEmissiveRadiance+=vec3(.85,.93,1.)*step(.988,r)*tw*2.2*smoothstep(4.5,.8,d);}')};
  const G=new T.Mesh(g,m);G.receiveShadow=true;scene.add(G);const far=new T.Mesh(new T.CircleGeometry(130,48),new T.MeshStandardMaterial({color:0xc9d6f2,roughness:1}));far.position.set(0,6,-.35);scene.add(far)}

// ---------------------------------------------------------------- instancing helpers
const inst=(g,m,L,shadow=false)=>{const o=new T.InstancedMesh(g,m,L.length),d=new T.Object3D();d.rotation.order='ZYX';L.forEach((p,i)=>{d.position.set(p[0],p[1],p[2]);const s=p[3]??1;Array.isArray(s)?d.scale.set(...s):d.scale.setScalar(s);d.rotation.set(p[5]||0,p[6]||0,p[4]||0);d.updateMatrix();o.setMatrixAt(i,d.matrix)});o.castShadow=shadow;o.receiveShadow=shadow;o.computeBoundingSphere();scene.add(o);return o};
const BC=[[1,.06,.03],[1,.55,.12],[.05,1,.16],[1,.55,.12],[.08,.28,1]],bulbs=BC.map(()=>[]),glowM=BC.map((c,i)=>new T.MeshStandardMaterial({color:C3(...c),emissive:C3(...c),emissiveIntensity:3.2}));
let bi=0;const bulb=(x,y,z,s)=>bulbs[bi++%5].push([x,y,z,s]);
const strand=(a,b,sag,gap,s)=>{const n=max(2,floor(a.distanceTo(b)/gap));for(let i=0;i<=n;i++){const t=i/n;bulb(a.x+(b.x-a.x)*t,a.y+(b.y-a.y)*t,a.z+(b.z-a.z)*t-sag*4*t*(1-t),s)}};
const circ=[];                                    // things you can hit: x, y, radius
const solid=(x,y,r)=>circ.push([x,y,r]);

// ---------------------------------------------------------------- trees: drooping branch cards with snow on top
function branchTex(){const c=document.createElement('canvas');c.width=c.height=256;const g=c.getContext('2d',{willReadFrequently:true});g.lineCap='round';
  const twig=(x,y,a,l,w)=>{g.strokeStyle='#3a2a1c';g.lineWidth=w;g.beginPath();g.moveTo(x,y);const X=x+cos(a)*l,Y=y+sin(a)*l;g.lineTo(X,Y);g.stroke();for(let i=0;i<l*1.15;i++){const t=i/(l*1.15),px=x+(X-x)*t,py=y+(Y-y)*t;for(const s of[-1,1]){const b=a+s*(.75+rnd()*.35),n=(13+rnd()*8)*(1-t*.45);g.strokeStyle=`hsl(${140+rnd()*22} ${38+rnd()*20}% ${13+rnd()*17}%)`;g.lineWidth=1.6;g.beginPath();g.moveTo(px,py);g.lineTo(px+cos(b)*n,py+sin(b)*n);g.stroke()}}};
  twig(128,8,PI/2,238,6);for(let i=0;i<8;i++){const y=26+i*25,l=100*(1-i/9.5);twig(128,y,PI/2-.95,l,3);twig(128,y,PI/2+.95,l,3)}
  for(let i=0;i<150;i++){const t=rnd(),y=14+t*222,w=(1-t)*86+10,x=128+(rnd()*2-1)*w;const q=g.getImageData(x|0,y|0,1,1).data[3];if(!q)continue;g.fillStyle=`rgba(${222+rnd()*30|0},${232+rnd()*20|0},250,.92)`;g.beginPath();g.ellipse(x,y,4+rnd()*9,3+rnd()*6,rnd()*3,0,7);g.fill()}
  const t=new T.CanvasTexture(c);t.colorSpace=T.SRGBColorSpace;t.anisotropy=8;return t}
function treeGeo(){const P=[],N=[],U=[],I=[];for(let k=0;k<13;k++){const t=.07+.90*k/13,Rr=.44*(1-t)**.86+.03,n=max(4,round(11*(1-t)+2)),z=t;for(let i=0;i<n;i++){const a=2*PI*(i+rnd()*.5)/n+k*1.3,w=Rr*.62,dr=.10+.16*(1-t);let b=P.length/3;for(let q=0;q<4;q++){const u=q/3,r=u*Rr*(1+.12*sin(i*7+k)),zz=z+.05*(1-t)-dr*u*u*Rr*2.2+(q===3?.012:0);for(const s of[-1,1]){const ww=w*(.5+.5*sin(PI*(u*.75+.2)));P.push(cos(a)*r-sin(a)*s*ww*.8,sin(a)*r+cos(a)*s*ww*.8,zz-.018*abs(s));N.push(cos(a)*.55,sin(a)*.55,.85);U.push(.5+s*.5,1-u)}}for(let q=0;q<3;q++){const o=b+q*2;I.push(o,o+2,o+1,o+1,o+2,o+3)}}}
  const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(P,3));g.setAttribute('normal',new T.Float32BufferAttribute(N,3));g.setAttribute('uv',new T.Float32BufferAttribute(U,2));g.setIndex(I);return g}
const round=Math.round,TREES=[],LIT=[];
const lit=(x,y,h)=>{const z=ground(x,y);TREES.push([x,y,z-.03,h,rr(0,6)]);solid(x,y,.13*h+.05);LIT.push([x,y,z,h]);const n=round(54*h+16);for(let i=0;i<n;i++){const t=.06+.88*i/n,a=t*(6+h)*2*PI,r=h*(.44*(1-t)**.86+.035);bulb(x+r*cos(a),y+r*sin(a),z+h*(t-.02),.011+.0022*h)}};

// ---------------------------------------------------------------- props from the scene
const PEN=[],DOG=[],NUT=[],SNOWMEN=[];let SNOWM;
function put(n,x,y,deg=0,s=1,r=0,swap={},dz=-.008){const o=bake(get(n),swap);o.position.set(x,y,ground(x,y)+dz);o.rotation.set(0,0,deg*PI/180);o.scale.multiplyScalar(s);scene.add(o);if(r)solid(x,y,r*s);if(n==='snowman')SNOWMEN.push(o);return o}
const sub=(o,k)=>{let f;o.traverse(q=>{if(nm(q).endsWith(':'+k))f=q});return f};
const DY=.50;
put('rack',-.46,1.02+DY,-20,1,0);for(const[a,b]of[[-.2,.1],[.2,.1],[-.2,.5],[.2,.5]]){const t=-20*PI/180;solid(-.46+a*cos(t)-b*sin(t),1.02+DY+a*sin(t)+b*cos(t),.24)}
SNOWM=put('snowman',.72,.84+DY,-118,1,.20);put('ginger',1.55,1.05+DY,-38,1.1,.22);
fix({name:'NutBlue',color:C3(.015,.05,.28),roughness:.25,metalness:0,emissive:C3(0,0,0),emissiveIntensity:0});
const nut=(x,y,d,blue,s=1)=>{const o=put('nut',x,y,d,s,.11,blue?{NutRed:MAT.NutBlue}:{});NUT.push(o)};
nut(-1.12,1.10+DY,-110,0);nut(.22,1.2+DY,-105,1);nut(2.42,1.15+DY,-130,0);
for(const[k,x,y,d]of[[0,1.02,.64+DY,-135],[1,1.36,.66+DY,-128]]){const o=put('dog'+k,x,y,d,1.2,.10);DOG.push({o,h:sub(o,'head'),t:sub(o,'tail'),rz:d*PI/180,k})}
const KN={Red:[.74,.027,.027],Green:[.027,.38,.12],Cream:[1,.97,.74],Blue:[.04,.19,.57],Gold:[1,.51,.054],Plum:[.4,.04,.3]};const knit=k=>named('Knit'+k,KN[k],{map:MAPS.Knit,roughness:.92});
const peng=(x,y,d,s,k)=>{const o=put('peng',x,y,d,s,.06,{KnitGreen:knit(k)});PEN.push({o,z:o.position.z,a:sub(o,'a0'),b:sub(o,'a2'),ax:sub(o,'a0').rotation.x,bx:sub(o,'a2').rotation.x})};
for(const p of[[-.70,.60+DY,-110,1.1,'Green'],[-.28,.58+DY,-105,.95,'Gold'],[1.86,.78+DY,-130,.95,'Blue'],[-1.75,.55+DY,-100,.85,'Plum'],[2.02,.60+DY,-140,1.15,'Green'],[-1.95,.62+DY,-95,1.1,'Red'],[2.85,.62+DY,-140,1,'Gold']])peng(...p);
const orn=(k,x,y,s=1)=>{const r=[.085,.06,.095][k]*s,z=ground(x,y)+r*.8;for(const n of['orn'+k,'ornc'+k]){const o=bake(get(n));o.position.set(x,y,z);o.scale.multiplyScalar(s);scene.add(o)}solid(x,y,r)};
orn(0,-1.35,-1.0,1.2);orn(1,-1.1,-1.18,1.3);orn(2,-2.3,-1.05,1.3);orn(0,2.9,-1.0,1.4);orn(1,3.2,-.92,1.3);orn(2,3.35,1.05,1.5);
// later on the loop
const cabin=put('cabin',9.6,10.6,-130,.62,0);solid(9.6,10.6,1.25);
for(const[s,o,d]of[[.50,1.15,0],[.515,1.25,1],[.53,1.1,2],[.505,-1.2,3],[.525,-1.15,4],[.54,1.3,0],[.545,-1.3,1]]){const p=at(s,o);peng(p.x,p.y,p.a*180/PI+(o>0?-120:120),rr(.9,1.35),Object.keys(KN)[d])}
for(const s of[.335,.80])for(const o of[-1.02,1.02]){const p=at(s,o);nut(p.x,p.y,p.a*180/PI+180-o*35,o>0,1.35)}
{const p=at(.66,1.25);put('snowman',p.x,p.y,p.a*180/PI-130,1.25,.2);const q=at(.67,1.5);put('snowman',q.x,q.y,q.a*180/PI-130,.8,.2);const g=at(.905,-1.35);put('ginger',g.x,g.y,g.a*180/PI+150,1.7,.22)}
for(let i=0;i<9;i++){const p=at(.40+i*.006+rr(0,.004),(i%2?1:-1)*rr(1,1.5));orn(i%3,p.x,p.y,rr(1.4,2.6))}
const CANES=[];for(const[a,b,n]of[[.20,.29,7],[.585,.645,5],[.84,.885,4]])for(let i=0;i<n;i++)for(const o of[-.9,.9]){const p=at(a+(b-a)*i/(n-1),o);put('cane',p.x,p.y,p.a*180/PI+(o>0?-90:90),1.15,.035)}
// big tree with the toy train round it
const TC=V(-1.2,6.4,0);TC.z=ground(TC.x,TC.y);lit(TC.x,TC.y,3.5);const RAIL=1.55,train=bake(get('train'));train.position.set(TC.x,TC.y,TC.z+.05);scene.add(train);const CARS=['L','C0','C1','C2','C3'].map((k,i)=>({o:sub(train,k),d:i?.125+.112*(i-1):0}));CARS.forEach(c=>c.o.scale.setScalar(1.9));
for(const r of[-.038,.038]){const m=new T.Mesh(new T.TorusGeometry(RAIL+r,.005,6,120),named('Steel',[.55,.56,.6],{metalness:.9,roughness:.3}));m.position.copy(train.position);scene.add(m)}
inst(new T.BoxGeometry(1,1,1),named('Log',[.1,.055,.03],{roughness:.8}),Array.from({length:110},(_,i)=>{const a=i/110*2*PI;return[TC.x+RAIL*cos(a),TC.y+RAIL*sin(a),TC.z+.038,[.13,.022,.014],a]}));
{const m=new T.Mesh(new T.CylinderGeometry(RAIL+.18,RAIL+.5,.5,64),new T.MeshStandardMaterial({color:0xdde6f7,roughness:.9}));m.rotation.x=PI/2;m.position.set(TC.x,TC.y,TC.z-.212);m.receiveShadow=true;scene.add(m);solid(TC.x,TC.y,RAIL+.12)}
// lit trees along the way, then the dark forest
for(const[x,y,h]of[[-1.3,3.1,1.5],[.1,3.6,1.7],[1.1,3.1,1.3],[2.9,2.7,1.8],[-2.9,2.3,1.6],[-3.3,-1.5,1.4],[2.5,-1.9,1.6],[4.9,-1.4,1.9],[11.6,2.2,2.2],[7.2,5.6,1.8],[4.2,7.0,1.5],[3.8,12.9,2.1],[-2.2,11.9,1.7],[-5,15.0,2.2],[-8.4,9.8,1.9],[-8.6,4.2,1.6],[-12,2.2,2.1]])lit(x,y,h);
for(let k=0;TREES.length<(touch?190:300)&&k<9000;k++){const x=rr(-18,18),y=rr(-8,22),d=near(x,y)[0],h=rr(1.3,3.6);if(d<1.15+h*.28||hypot(x-TC.x,y-TC.y)<3||hypot(x-9.6,y-10.6)<3||hypot(x+.2,y+2)<1.7||(x>-4&&x<4.5&&y>-.5&&y<3.2)||TREES.some(t=>hypot(t[0]-x,t[1]-y)<.55+.16*(t[3]+h)))continue;TREES.push([x,y,ground(x,y)-.04,h,rr(0,6)]);solid(x,y,.11*h+.04)}
const treeM=new T.MeshStandardMaterial({map:branchTex(),alphaTest:.42,side:T.DoubleSide,roughness:.9,color:0xd5e2ee}),eye={value:V()};
const clearView=m=>{m.onBeforeCompile=s=>{s.uniforms.uS=eye;s.vertexShader=s.vertexShader.replace('#include <common>','#include <common>\nvarying vec3 vW;').replace('#include <project_vertex>','#include <project_vertex>\nvW=(modelMatrix*instanceMatrix*vec4(transformed,1.)).xyz;');
  s.fragmentShader=s.fragmentShader.replace('#include <common>','#include <common>\nuniform vec3 uS;varying vec3 vW;').replace('#include <clipping_planes_fragment>','#include <clipping_planes_fragment>\n{vec3 a=uS-cameraPosition;float t=clamp(dot(vW-cameraPosition,a)/dot(a,a),0.,1.),d=distance(vW,cameraPosition+a*t);if(smoothstep(.34,.85,d)*1.2-.2<fract(52.9829*fract(dot(floor(gl_FragCoord.xy),vec2(.06711,.00584))))+.001)discard;}')};return m};clearView(treeM);
{const g=treeGeo();inst(g,treeM,TREES,true);const c=new T.ConeGeometry(.15,.84,9);c.rotateX(PI/2);c.translate(0,0,.47);inst(c,clearView(new T.MeshStandardMaterial({color:0x10291c,roughness:1})),TREES)}
const starS=new T.Shape();for(let i=0;i<10;i++){const r=i%2?.031:.075,a=PI/2+i*PI/5;starS[i?'lineTo':'moveTo'](r*cos(a),r*sin(a))}const starG=new T.ExtrudeGeometry(starS,{depth:.012,bevelEnabled:true,bevelSize:.006,bevelThickness:.012,bevelSegments:1});starG.translate(0,0,-.006);starG.rotateX(PI/2);const starM=new T.MeshStandardMaterial({color:0xffc04a,emissive:0xff9a2a,emissiveIntensity:2,metalness:.6,roughness:.3});
for(const a of[-.3,-.3+PI/2])inst(starG,starM,LIT.map(([x,y,z,h])=>[x,y,z+h*1.0,.9+.45*h,a]));

// ---------------------------------------------------------------- arches, party lights, gumdrops
const garl=new T.MeshStandardMaterial({color:0x0d4a22,roughness:.8}),tuft=[];
function arch(s,star=1){const p=at(s),W2=.98,H0=.55,z=ground(p.x,p.y),pts=[];for(let i=0;i<=8;i++)pts.push([-W2,H0*i/8]);for(let i=1;i<40;i++){const a=PI*(1-i/40);pts.push([W2*cos(a),H0+.62*sin(a)])}for(let i=0;i<=8;i++)pts.push([W2,H0*(1-i/8)]);
  const L=pts.map(([u,h])=>V(p.x-sin(p.a)*u,p.y+cos(p.a)*u,z+h)),cv=new T.CatmullRomCurve3(L),m=new T.Mesh(new T.TubeGeometry(cv,90,.03,8),garl);m.castShadow=true;scene.add(m);
  for(let i=0;i<520;i++){const q=cv.getPoint(rnd()),a=rr(0,6.28),b=rr(-1.4,1.4);tuft.push([q.x+.03*cos(a)*cos(b),q.y+.03*sin(a)*cos(b),q.z+.03*sin(b),[.05,.006,.006],a,0,-b])}
  for(let i=0;i<=64;i++){const q=cv.getPoint(i/64),w=i*1.7;bulb(q.x+.055*cos(p.a)*cos(w),q.y+.055*sin(p.a)*cos(w),q.z+.05*sin(w),.0135)}
  for(const o of[-W2,W2])solid(p.x-sin(p.a)*o,p.y+cos(p.a)*o,.05);if(star){const m=new T.Mesh(starG,starM);m.position.set(p.x,p.y,z+H0+.62+.12);m.rotation.z=p.a+PI/2;m.scale.setScalar(1.7);scene.add(m)}}
const GATE=near(3.1,0)[1]/NS;[GATE,near(-2.6,0)[1]/NS,.335,.46,.585,.72,.80].forEach(s=>arch(s));
inst(new T.BoxGeometry(1,1,1),garl,tuft);
const stripe=(()=>{const c=document.createElement('canvas');c.width=64;c.height=64;const g=c.getContext('2d');g.fillStyle='#f4efe8';g.fillRect(0,0,64,64);g.fillStyle='#c4121b';for(let i=-1;i<2;i++){g.beginPath();g.moveTo(0,i*64);g.lineTo(64,i*64+64);g.lineTo(64,i*64+96);g.lineTo(0,i*64+32);g.fill()}const t=new T.CanvasTexture(c);t.wrapS=t.wrapT=T.RepeatWrapping;t.repeat.set(1,9);t.colorSpace=T.SRGBColorSpace;return t})();
const poleG=new T.CylinderGeometry(.014,.014,1.3,10);poleG.rotateX(PI/2);poleG.translate(0,0,.65);const poles=[];
const party=(L)=>{let q;for(const[x,y]of L){const z=ground(x,y),v=V(x,y,z+1.28);poles.push([x,y,z-.02]);if(q)strand(q,v,.15,.085,.016);q=v}};
party([[-3.6,1.2],[-2.2,1.6],[-1.0,2.2],[.3,2.2],[1.9,2.1],[3.3,1.5]]);party([.15,.165,.18,.195].map(s=>{const p=at(s,-1.1);return[p.x,p.y]}));party([.60,.615,.63,.645].map(s=>{const p=at(s,1.15);return[p.x,p.y]}));
inst(poleG,new T.MeshStandardMaterial({map:stripe,roughness:.3}),poles,true);
const ball=new T.SphereGeometry(1,8,6);bulbs.forEach((L,i)=>inst(ball,glowM[i],L));
const gumC=[[1,.03,.04],[.03,1,.14],[1,.55,.04],[1,.06,.62],[.05,.3,1]],gumM=gumC.map(c=>new T.MeshStandardMaterial({color:C3(...c.map(q=>q*.75)),emissive:C3(...c),emissiveIntensity:.8,roughness:.25}));
{const pr=[];for(let i=0;i<=9;i++){const z=1.38*sin(i/9*PI/2);pr.push(new T.Vector2(max(.001,(1-(z/1.38)**2.5)**(1/2.2)),z))}const g=new T.LatheGeometry(pr,14);g.rotateX(PI/2);const L=gumC.map(()=>[]),n=floor(LEN/.17);for(let i=0;i<n;i++)for(const o of[-1,1]){const p=at(i/n,o*HALF);L[(i+(o>0?2:0))%5].push([p.x,p.y,ground(p.x,p.y)-.004,.026])}L.forEach((l,i)=>inst(g,gumM[i],l))}

// ---------------------------------------------------------------- the team
const SPEC=[['teal',[.02,.45,.45],[1,.25,.02],'Red'],['purple',[.32,.14,.60],[1,.5,.02],'Cream'],['green',[.02,.30,.16],[1,.5,.02],'Red'],['navy',[.02,.05,.17],[1,.5,.02],'Gold'],['yellow',[.95,.6,.05],[1,.22,.02],'Green']];
const J=gait.joints,joints=o=>J.map(n=>sub(o,n)),DUCKS=SPEC.map(([n,b,a,k],i)=>{const o=get('duck');const kill=[];o.traverse(q=>{if(q.isMesh&&q.material.name==='RedNose'&&i<4)kill.push(q)});kill.forEach(q=>q.removeFromParent());bake(o,{Body_yellow:named('Body_'+n,b,{roughness:.22}),Acc_yellow:named('Acc_'+n,a,{roughness:.25}),KnitGreen:knit(k)});o.rotation.order='ZYX';scene.add(o);return{o,j:joints(o),f:rnd()*50,w:gait.walk[i],back:[.609,.609,.309,.309,0][i],side:[.105,-.105,.105,-.105,0][i],hop:0}});
const sleigh=bake(get('sleigh'));sleigh.rotation.order='ZYX';scene.add(sleigh);
const santa=bake(get('santa')),SJ=joints(santa);santa.position.set(...gait.santa.p);santa.quaternion.set(...gait.santa.q);gait.santa.j.forEach((v,i)=>SJ[i].rotation.z=v);sleigh.add(santa);
const GT=[5,0,2,1,3,4,0,4,4,3,1,4],GC=[0,3,1,4,0,2,1,4,0,3,2,1],PN=['PaperRed','PaperGreen','PaperWhite','PaperBlue','PaperGold'];fix({name:'Gold',color:C3(1,.62,.2),roughness:.22,metalness:1,emissive:C3(0,0,0),emissiveIntensity:0});const ribR=named('RibbonRed',[.42,.008,.012],{roughness:.3});
PN.forEach(n=>named(n,[1,1,1],{map:MAPS[n],roughness:.3,metalness:.08}));
function gift(k){const o=get('gift'+GT[k]),s={},c=GC[k];PN.forEach(n=>s[n]=MAT[PN[c]]);s.Gold=s.SleighRed=c===2||c===4?ribR:MAT.Gold;return bake(o,s)}
const slot=gait.gifts.map(g=>g);slot[5]={p:[-.215,.005,.365],q:[0,0,.2,.98]};slot[6]={p:[-.135,-.02,.335],q:[0,0,-.3,.95]};
const order=[0,1,2,3,9,8,4,10,11,7,6,5],ON=order.map(k=>{const o=gift(k);o.position.set(...slot[k].p);o.quaternion.set(...slot[k].q).normalize();o.visible=false;sleigh.add(o);return o});
const leather=new T.MeshStandardMaterial({color:0x7a2d1c,roughness:.5}),rope=new T.CylinderGeometry(.0024,.0024,1,6);rope.rotateX(PI/2);const ROPES=Array.from({length:12},()=>{const m=new T.Mesh(rope,leather);scene.add(m);return m});
const tie=(m,a,b)=>{m.position.copy(a).lerp(b,.5);m.up.set(0,1,.2);m.lookAt(b);m.scale.z=a.distanceTo(b)};

// ---------------------------------------------------------------- presents in the snow
const ON_TRACK=.46,SPOT=[[.115,.25],[.185,-.3],[.245,0],[.31,-.4],[.375,.35],[.43,-.2],[.50,-.42],[.565,.3],[.625,-.1],[.70,0],[.77,.4],[.87,-.3]],beamG=new T.CylinderGeometry(.07,.10,1.7,20,1,true);beamG.rotateX(PI/2);beamG.translate(0,0,.75);
const beamT=(()=>{const c=document.createElement('canvas');c.width=4;c.height=64;const g=c.getContext('2d'),l=g.createLinearGradient(0,0,0,64);l.addColorStop(0,'#000');l.addColorStop(1,'#fff');g.fillStyle=l;g.fillRect(0,0,4,64);return new T.CanvasTexture(c)})();
const GIFTS=SPOT.map((_,i)=>{const o=new T.Group(),g=gift(order[i]);g.scale.multiplyScalar(1.7);const b=new T.Mesh(beamG,new T.MeshBasicMaterial({color:0xffc860,map:beamT,transparent:true,opacity:.2,blending:T.AdditiveBlending,depthWrite:false,side:T.DoubleSide,fog:false}));o.add(g,b);o.g=g;scene.add(o);return o});
function drop(i,x,y){const o=GIFTS[i];o.position.set(x,y,ground(x,y));o.visible=true;o.taken=false}

// ---------------------------------------------------------------- jumps, rolling snowballs, crossing penguins, stars
const free=(s,sg,pad,lim)=>{let o=0;for(;o<lim;o+=.05){const q=at(s,o*sg);if(circ.some(c=>hypot(c[0]-q.x,c[1]-q.y)<c[2]+pad))break}return o-.05};
const RL=.95,RH=.17,RW=.46,RAMPS=[.150,.385,.752,.955].map(s=>{const p=at(s),a=p.a,P=[],I=[],n=10,u0=[cos(a),sin(a)],lip=new T.Group();
  for(let i=0;i<=n;i++){const t=i/n,h=RH*t*t*(3-2*t)*.55+RH*t*.45;for(const w of[-RW,RW])for(const k of[1,0]){const x=p.x+u0[0]*RL*t-u0[1]*(w+(k?0:Math.sign(w)*.12)),y=p.y+u0[1]*RL*t+u0[0]*(w+(k?0:Math.sign(w)*.12)),z=ground(x,y);P.push(x,y,k?ground(p.x+u0[0]*RL*t,p.y+u0[1]*RL*t)+h+.004:z-.02)}}
  for(let i=0;i<n;i++){const b=i*4,c=b+4;I.push(b,c,c+2,b,c+2,b+2,b+1,c+1,c,b+1,c,b,b+2,c+2,c+3,b+2,c+3,b+3)}const e=n*4;I.push(e,e+1,e+3,e,e+3,e+2);
  const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(P,3));g.setIndex(I);const f=g.toNonIndexed();f.computeVertexNormals();const m=new T.Mesh(f,new T.MeshStandardMaterial({color:0xe4ecfb,roughness:.7,side:T.DoubleSide}));m.castShadow=m.receiveShadow=true;scene.add(m);
  const bar=new T.Mesh(new T.CylinderGeometry(.018,.018,RW*2+.1,10),new T.MeshStandardMaterial({map:stripe,roughness:.3,emissive:0x551014}));bar.rotation.z=a;bar.position.set(p.x+u0[0]*RL,p.y+u0[1]*RL,ground(p.x+u0[0]*RL,p.y+u0[1]*RL)+RH+.012);scene.add(bar);
  for(const t of[.3,.6]){const v=new T.Shape();v.moveTo(-.10,-.13);v.lineTo(.08,0);v.lineTo(-.10,.13);v.lineTo(-.02,0);const c=new T.Mesh(new T.ShapeGeometry(v),new T.MeshStandardMaterial({color:0xff3a30,emissive:0xff2a20,emissiveIntensity:.9,side:T.DoubleSide}));c.rotation.order='ZYX';c.rotation.set(0,-Math.atan2(RH*1.15,RL),a);const h=RH*t*t*(3-2*t)*.55+RH*t*.45;c.position.set(p.x+u0[0]*RL*t,p.y+u0[1]*RL*t,ground(p.x+u0[0]*RL*t,p.y+u0[1]*RL*t)+h+.035);scene.add(c)}
  return{x:p.x,y:p.y,c:u0[0],s:u0[1],f:s}});
const lift=(x,y)=>{for(const r of RAMPS){const dx=x-r.x,dy=y-r.y,u=(dx*r.c+dy*r.s)/RL;if(u>0&&u<1&&abs(dy*r.c-dx*r.s)<RW)return RH*u*u*(3-2*u)*.55+RH*u*.45}return 0};
const mov=[],ballG=new T.IcosahedronGeometry(1,3);{const p=ballG.attributes.position;for(let i=0;i<p.count;i++){const v=V().fromBufferAttribute(p,i),k=1+.045*sin(v.x*7+1)*cos(v.y*6)+.03*sin(v.z*11+v.x*5);p.setXYZ(i,v.x*k,v.y*k,v.z*k)}ballG.computeVertexNormals()}
const ballM=new T.MeshStandardMaterial({color:0xeaf1ff,roughness:.85,normalMap:MAPS.lumps=tex('lumps.jpg',false)});
const BALLS=[[.30,2],[.558,2],[.70,2],[.93,2],[.49,3],[.82,3],[.975,3]].map(([s,trip],i)=>{const r=.17+.02*(i%3),a=free(s,1,r+.03,1.5),b=free(s,-1,r+.03,1.5),o=new T.Mesh(ballG,ballM);o.castShadow=o.receiveShadow=true;o.scale.setScalar(r);scene.add(o);const p=at(s);return{o,r,trip,a,b,p,ph:i*1.7,last:0,c:[0,0,r,1]}});
const WALK=[[.37,1],[.68,1],[.90,2],[.515,3]].flatMap(([s,trip],j)=>[0,1,2].map(i=>{const k=['Red','Gold','Blue','Green','Plum'][(i+j)%5],o=bake(get('peng'),{KnitGreen:knit(k)}),q=s+i*.0042;scene.add(o);return{o,trip,p:at(q),lo:-min(.95,free(q,-1,.09,1)),hi:min(.95,free(q,1,.09,1)),off:.45-.35*i,dir:1,flee:0,a:sub(o,'a0'),b:sub(o,'a2'),ax:sub(o,'a0').rotation.x,bx:sub(o,'a2').rotation.x,f:i*.8}}));
const STARS=[[.06,.1],[.215,.3],[.275,-.3],[.35,0],[.45,0],[.54,.25],[.61,-.2],[.735,0],[.84,.15],[.89,-.2],...RAMPS.map(r=>[r.f+.030,0,.30])].map(([s,o,z=0])=>{const p=at(s,o),m=new T.Mesh(starG,starM);m.scale.setScalar(z?1.5:1.15);m.position.set(p.x,p.y,ground(p.x,p.y)+.13+z);m.z0=m.position.z;m.x0=p.x;m.y0=p.y;m.air=z;scene.add(m);return m});
const orb=(c,k)=>{const o=new T.Group(),m=new T.Mesh(new T.SphereGeometry(.085,20,14),new T.MeshStandardMaterial({color:c,emissive:c,emissiveIntensity:1.3,roughness:.2})),q=new T.Mesh(new T.TorusGeometry(.13,.011,8,36),new T.MeshStandardMaterial({color:0xffd27a,emissive:0xffa030,emissiveIntensity:1.2}));o.add(m,q);o.ring=q;o.k=k;scene.add(o);return o};
// [track, side, kind] for each trip
const POWER=[[[.275,.05,'mag'],[.665,0,'shield']],[[.22,0,'shield'],[.60,.1,'mag']],[[.25,0,'mag'],[.47,0,'shield'],[.79,0,'mag']]],ORBS=[0,1,2].map(i=>{const g={mag:orb(0xff2a3a,'mag'),shield:orb(0x2f9bff,'shield')};g.mag.visible=g.shield.visible=false;return g});
const bubble=new T.Mesh(new T.SphereGeometry(1,28,18),new T.MeshBasicMaterial({color:0x58b4ff,transparent:true,opacity:.13,blending:T.AdditiveBlending,depthWrite:false}));bubble.scale.set(.30,.24,.24);scene.add(bubble);
const arrow=(()=>{const v=new T.Shape();v.moveTo(.10,0);v.lineTo(-.05,.065);v.lineTo(-.022,0);v.lineTo(-.05,-.065);const g=new T.ExtrudeGeometry(v,{depth:.014,bevelEnabled:false});const m=new T.Mesh(g,new T.MeshStandardMaterial({color:0xffc65c,emissive:0xffa030,emissiveIntensity:1.1}));m.scale.setScalar(1.5);const t=new T.Group();t.rotation.order='ZYX';t.add(m);scene.add(t);t.m=m;return t})();
function placeOrbs(){ORBS.forEach((g,i)=>{const d=POWER[S.trip-1][i];for(const k of['mag','shield']){const o=g[k];o.visible=!!d&&d[2]===k;if(o.visible){const p=at(d[0],d[1]);o.position.set(p.x,p.y,ground(p.x,p.y)+.17)}}})}
function powers(dt,C){for(const g of ORBS)for(const k of['mag','shield']){const o=g[k];if(!o.visible)continue;o.ring.rotation.set(C*1.7,C*1.1,0);if(S.on&&hypot(o.position.x-S.x,o.position.y-S.y)<.32){o.visible=false;burst(o.position.x,o.position.y,o.position.z,50,k==='mag'?[1,.2,.25]:[.25,.6,1]);snd.ding();if(k==='mag'){S.mag=10;say('Magnet: presents and stars come to you')}else{S.shield=1;say('Shield: your next crash is free')}pts(50,'','Stars')}}
  const gz=ground(S.x,S.y)+S.z;bubble.visible=!!S.shield;bubble.position.set(S.x,S.y,gz+.14);bubble.material.opacity=.13+.05*sin(C*5);if(S.on&&S.mag>0&&rnd()<dt*30){const a=rr(0,6.28);spark.add(S.x+.7*cos(a),S.y+.7*sin(a),gz+.1,-1.1*cos(a),-1.1*sin(a),.1,.55,[1,.25,.3])}
  let q=null,b=1e9;if(S.homing)q=at(GATE);else for(const o of GIFTS)if(!o.taken){const d=hypot(o.position.x-S.x,o.position.y-S.y);if(d<b){b=d;q=o.position}}arrow.visible=S.on&&!!q;if(q){arrow.position.set(S.x,S.y,gz+.50+.015*sin(C*4));arrow.rotation.set(0,-.85,S.h);const w=Math.atan2(q.y-S.y,q.x-S.x)-S.h-arrow.m.rotation.z;arrow.m.rotation.z+=Math.atan2(sin(w),cos(w))*min(1,dt*9)}
  $('pow').textContent=[S.shield?'Shield':'',S.mag>0?'Magnet '+Math.ceil(S.mag)+'s':''].filter(Boolean).join('   ')}
const goldM=new T.MeshStandardMaterial({color:0xffb52e,metalness:1,roughness:.2,emissive:0x5a3200,emissiveIntensity:.5}),lostM=Object.assign(goldM.clone(),{emissive:new T.Color(0xffa020),emissiveIntensity:.9}),LOST=(()=>{let b=[0,0,1];for(let s=.43;s<.93;s+=.005)for(const sg of[-1,1]){const f=free(s,sg,.17,3);if(f>b[0])b=[f,s,sg]}const off=min(2.4,b[0]-.1)*b[2],p=at(b[1],off),o=bake(get('duck'));o.traverse(q=>{if(q.isMesh)q.material=lostM});o.scale.multiplyScalar(1.25);o.position.set(p.x,p.y,ground(p.x,p.y)+.2);o.z0=o.position.z;scene.add(o);return o})();
const FX2={rack:0,dogs:0,snowman:0,cabin:0,train:0};let rackQ=0,qs=[],trainA=0;
const SPOTS=[['rack',-.46,1.02+DY,1.25],['dogs',1.2,.65+DY,.85],['snowman',.72,.84+DY,.95],['cabin',9.6,10.6,2.35],['train',TC.x,TC.y,2.5]];for(const[s,o]of[[.66,1.25],[.67,1.5]]){const p=at(s,o);SPOTS.push(['snowman',p.x,p.y,.95])}
function listen(){if(!S.on)return;let k=null,b=1;for(const[n,x,y,d]of SPOTS){const q=hypot(x-S.x,y-S.y)/d;if(q<b){b=q;k=n}}
  if(k==='rack'&&++rackQ<3)say(['One more time','The rack is listening'][rackQ%2],900);else if(k){if(k==='rack')rackQ=0;FX2[k]=k==='rack'||k==='train'?14:4;({dogs:snd.bark,train:snd.toot,cabin:snd.knock,rack:snd.ding,snowman:snd.ding})[k]();secret(k)}
  const t=clock.value;qs=qs.filter(q=>t-q<5);qs.push(t);if(qs.length>=8){qs=[];snd.choir();DUCKS.forEach((d,i)=>d.hop=1+.25*i);secret('choir')}}
let midas=false;function goldTeam(on=!midas){midas=on;DUCKS.forEach(d=>d.o.traverse(q=>{if(q.isMesh&&(q.material===BK.gloss||q.wasGloss)){q.wasGloss=true;q.material=on?goldM:BK.gloss}}));if(on&&S.on)secret('midas')}
function eggs(dt,C){for(const k in FX2)FX2[k]=max(0,FX2[k]-dt);LOST.rotation.z=C*1.4;LOST.position.z=LOST.z0+.03*sin(C*2);LOST.visible=!S.eggs.has('gold');if(rnd()<dt*5&&LOST.visible)spark.add(LOST.position.x+rr(-.12,.12),LOST.position.y+rr(-.12,.12),LOST.position.z+rr(0,.3),0,0,.1,.9,[1,.75,.25]);
  if(S.on&&LOST.visible&&hypot(LOST.position.x-S.x,LOST.position.y-S.y)<.34){burst(LOST.position.x,LOST.position.y,LOST.position.z+.1,120,[1,.75,.2]);secret('gold');pts(500,'golden duck','Secrets',null,true)}
  const f=MAT.RackFace;if(f){if(FX2.rack){f.emissive.setHSL((C*.6)%1,.9,.6);f.emissiveIntensity=1.1;glowM.forEach((m,k)=>m.emissiveIntensity=2+4*(sin(C*16+k*1.3)>0))}else{f.emissive.setRGB(1,1,1);f.emissiveIntensity=.5}}
  for(const d of DOG){d.z0??=d.o.position.z;d.o.position.z=d.z0+(FX2.dogs?.09*abs(sin(C*9+d.k)):0);if(FX2.dogs&&rnd()<dt*10)spark.add(d.o.position.x+rr(-.1,.1),d.o.position.y+rr(-.1,.1),d.z0+.35,rr(-.1,.1),rr(-.1,.1),.35,1,[1,.2,.45])}
  for(const o of SNOWMEN){o.r0??=o.rotation.z;o.rotation.z=o.r0+(FX2.snowman?(4-FX2.snowman)/4*PI*4:0)}
  const w=MAT.WindowGlow;if(w)w.emissiveIntensity=FX2.cabin?(sin(C*14)>0?5:.3):2;trainA+=dt*(FX2.train?1.5:.34)}
const scare=(d=1.7)=>{let n=0;for(const w of WALK)if(w.o.visible&&!w.flee&&hypot(w.x-S.x,w.y-S.y)<d){w.flee=3.2;w.dir=w.off>=0?1:-1;if(once('p'+WALK.indexOf(w)))n++}return n};
function movers(dt,C){mov.length=0;for(const b of BALLS){b.o.visible=S.trip>=b.trip;if(!b.o.visible)continue;const w=(S.trip===3?.95:.75),mid=(b.a-b.b)/2,h=(b.a+b.b)/2,off=mid+h*sin(C*w+b.ph),x=b.p.x-sin(b.p.a)*off,y=b.p.y+cos(b.p.a)*off;b.o.position.set(x,y,ground(x,y)+b.r*.93);b.o.rotateOnWorldAxis(tmp.set(cos(b.p.a),sin(b.p.a),0),-(off-b.last)/b.r);b.last=off;b.c[0]=x;b.c[1]=y;mov.push(b.c);if(S.on){const d=hypot(x-S.x,y-S.y);if(S.hit>0)b.near=0;else if(d<b.r+.14&&S.z>.16)b.near=2;else if(d<b.r+.34&&!b.near)b.near=1;if(b.near&&d>b.r+.5){if(once('b'+b.near+b.ph))b.near===2?pts(250,'snowball hop','Tricks'):pts(75,'close call','Tricks');b.near=0}}if(rnd()<dt*9)powder.add(x,y,ground(x,y)+.01,rr(-.2,.2),rr(-.2,.2),rr(.1,.4),rr(.25,.5))}
  for(const w of WALK){w.o.visible=S.trip>=w.trip;if(!w.o.visible)continue;w.flee=max(0,w.flee-dt);const v=w.flee?1.1:.2;w.off+=w.dir*v*dt;if(w.off>w.hi){w.off=w.hi;if(!w.flee)w.dir=-1}if(w.off<w.lo){w.off=w.lo;if(!w.flee)w.dir=1}w.x=w.p.x-sin(w.p.a)*w.off;w.y=w.p.y+cos(w.p.a)*w.off;const run=w.flee>2,h=abs(sin(C*(run?16:7)+w.f));w.o.position.set(w.x,w.y,ground(w.x,w.y)-.008+(run?.07:.012)*h);w.o.rotation.set(0,.09*sin(C*(run?16:7)+w.f),w.p.a+(w.dir>0?PI/2:-PI/2));w.a.rotation.x=w.ax-(run?.9:.15)*(.4+h);w.b.rotation.x=w.bx+(run?.9:.15)*(.4+h);
    if(S.on&&!w.flee&&S.z<.12&&hypot(w.x-S.x,w.y-S.y)<.2){scare(.7);S.v*=.3;S.hit=.8;snd.quack(1.6,.4);say('Quack to clear the penguins')}}
  for(const m of STARS){if(!m.visible)continue;m.rotation.z=C*2+m.z0*40;m.position.z=m.z0+.02*sin(C*3+m.id);if(S.on&&hypot(m.position.x-S.x,m.position.y-S.y)<.27&&(!m.air||S.z>.05)){m.visible=false;S.dash=min(1,S.dash+.35);S.stars++;pts(m.air?75:25,m.air?'air star':'','Stars',m.position);burst(m.position.x,m.position.y,m.position.z,24,[1,.75,.25]);snd.ding()}}}

// ---------------------------------------------------------------- particles: falling snow, kicked powder, sparkles
const dot=(()=>{const c=document.createElement('canvas');c.width=c.height=32;const g=c.getContext('2d'),r=g.createRadialGradient(16,16,0,16,16,16);r.addColorStop(0,'#fff');r.addColorStop(.45,'#fffc');r.addColorStop(1,'#fff0');g.fillStyle=r;g.fillRect(0,0,32,32);return new T.CanvasTexture(c)})();
const NF=touch?2200:4500,FP=new Float32Array(NF*3),FB=Array.from({length:NF},()=>[rr(0,7),rr(0,7),rr(0,3),rr(.24,.5),rr(0,6)]),fg=new T.BufferGeometry();fg.setAttribute('position',new T.BufferAttribute(FP,3));const flakes=new T.Points(fg,new T.PointsMaterial({map:dot,size:.013,transparent:true,depthWrite:false,color:0xdfe9ff,opacity:.9}));flakes.frustumCulled=false;scene.add(flakes);
class Puff{constructor(n,size,color,blend,g){this.n=n;this.i=0;this.P=new Float32Array(n*3).fill(-9);this.C=new Float32Array(n*3);this.v=Array.from({length:n},()=>[0,0,0,0,1,1,1]);this.g=g;const q=new T.BufferGeometry();q.setAttribute('position',new T.BufferAttribute(this.P,3));q.setAttribute('color',new T.BufferAttribute(this.C,3));this.o=new T.Points(q,new T.PointsMaterial({map:dot,size,color,vertexColors:true,transparent:true,depthWrite:false,blending:blend}));this.o.frustumCulled=false;scene.add(this.o)}
  add(x,y,z,vx,vy,vz,life,c=[1,1,1]){const i=this.i++%this.n;this.P.set([x,y,z],i*3);this.v[i]=[vx,vy,vz,life,...c];this.v[i].L=life}
  step(dt){for(let i=0;i<this.n;i++){const v=this.v[i];if(v[3]<=0)continue;v[3]-=dt;v[2]-=this.g*dt;const k=i*3;this.P[k]+=v[0]*dt;this.P[k+1]+=v[1]*dt;this.P[k+2]+=v[2]*dt;const f=v[3]>0?min(1,v[3]/v.L*1.6):0;this.C[k]=v[4]*f;this.C[k+1]=v[5]*f;this.C[k+2]=v[6]*f;if(f<=0)this.P[k+2]=-9}this.o.geometry.attributes.position.needsUpdate=this.o.geometry.attributes.color.needsUpdate=true}}
const powder=new Puff(700,.016,0xe8f0ff,T.NormalBlending,3.4),spark=new Puff(900,.022,0xffffff,T.AdditiveBlending,.5);
const burst=(x,y,z,n,c)=>{for(let i=0;i<n;i++){const a=rr(0,6.28),b=rr(-.3,1.5),v=rr(.25,1);spark.add(x,y,z,v*cos(a)*cos(b),v*sin(a)*cos(b),v*sin(b),rr(.5,1.2),c||[[1,.7,.25],[1,.2,.15],[.2,1,.35],[.8,.9,1]][i%4])}};
// runner grooves behind the sleigh
const NG=700,grooves=[-1,1].map(s=>{const g=new T.BufferGeometry(),P=new Float32Array(NG*6),N=new Float32Array(NG*6),I=[];for(let i=0;i<NG*2;i++)N[i*3+2]=1;for(let i=0;i<NG-1;i++)I.push(i*2,i*2+1,i*2+2,i*2+1,i*2+3,i*2+2);g.setAttribute('position',new T.BufferAttribute(P,3));g.setAttribute('normal',new T.BufferAttribute(N,3));g.setIndex(I);const m=new T.Mesh(g,new T.MeshStandardMaterial({color:0xd3dcf0,roughness:.6,side:T.DoubleSide,polygonOffset:true,polygonOffsetFactor:-4,polygonOffsetUnits:-4}));m.frustumCulled=false;m.receiveShadow=true;scene.add(m);return{s,P,g}});let GP=[];

// ---------------------------------------------------------------- state and driving
const TRIPS=3,S={mag:0,shield:0,paid:new Set(),ramp:0,score:0,combo:0,ct:0,maxM:1,tally:{},eggs:new Set(),crash:0,t0:0,z:0,vz:0,trip:1,stars:0,pause:false,on:false,done:false,x:0,y:0,h:0,v:0,n:0,t:0,dash:1,dashing:0,steer:0,hit:0,cam:0,trail:[],have:[]};
const K={left:0,right:0,up:0,down:0,dash:0};
let best=null;try{best=+localStorage.getItem('sleigh-best-3')||null}catch{}
const mmss=t=>floor(t/60)+':'+String(floor(t%60)).padStart(2,'0');
function reset(){Object.assign(S,{mag:0,shield:0,score:0,combo:0,ct:0,maxM:1,tally:{},eggs:new Set(),crash:0,t0:0,z:0,vz:0,trip:1,stars:0,air:0,done:false,x:-.9,y:0,h:0,v:0,n:0,t:0,dash:1,dashing:0,steer:0,hit:0,have:[],homing:false});S.trail=[];for(let d=3.2;d>=0;d-=.02)S.trail.push([S.x-d,0,0]);GP=[];load();camP=null;hud()}
function load(){S.paid.clear();placeOrbs();STARS.forEach(m=>{m.position.x=m.x0;m.position.y=m.y0});S.n=0;S.have=[];S.homing=false;const t=S.trip-1;SPOT.forEach(([s,o],i)=>{s+=t*.014;o=[o,-o,(i%3-1)*.44][t];let p;for(const[q,e]of[0,.02,-.02].flatMap(e=>[o,-o,o*.5,0,.3,-.3].map(q=>clamp(q,-ON_TRACK,ON_TRACK)).map(q=>[q,e]))){p=at(s+e,q);if(!circ.some(c=>hypot(c[0]-p.x,c[1]-p.y)<c[2]+.16)&&lift(p.x,p.y)===0)break}drop(i,p.x,p.y)});ON.forEach(o=>o.visible=false);STARS.forEach(m=>m.visible=true)}
// points: a base value times the combo. Every scoring move feeds the combo; a crash or seven quiet seconds ends it.
const load1=(k,d)=>{try{return JSON.parse(localStorage.getItem(k))??d}catch{return d}},save1=(k,v)=>{try{localStorage.setItem(k,JSON.stringify(v))}catch{}};
const once=k=>!S.paid.has(k)&&!!S.paid.add(k);
let top=load1('sleigh-score',0);const FOUND=new Set(load1('sleigh-secrets',[])),num=n=>round(n).toLocaleString('en-US'),mult=()=>1+min(4,floor(S.combo/4));
const pops=Array.from({length:8},()=>{const e=document.createElement('div');e.className='pop';document.body.append(e);return e});let popI=0;
function pts(base,label,kind,at3,flat){const m=flat?1:mult(),v=base*m;S.score+=v;S.tally[kind]=(S.tally[kind]||0)+v;if(!flat){S.combo++;S.ct=7;S.maxM=max(S.maxM,mult())}hud();
  const e=pops[popI++%8],q=(at3||V(S.x,S.y,ground(S.x,S.y)+S.z+.4)).clone().project(cam),n=popI%3;e.textContent=`+${num(v)}${label?' '+label:''}`;e.style.left=clamp((q.x+1)/2*innerWidth,90,innerWidth-90)+'px';e.style.top=clamp((1-q.y)/2*innerHeight-n*26,120,innerHeight-120)+'px';e.classList.remove('go');void e.offsetWidth;e.classList.add('go')}
const endCombo=()=>{S.combo=0;S.ct=0;hud()};
const SECRETS={rack:['Server party','The red rack likes a lot of quacking'],dogs:['Good dogs','Quack hello to the two dogs, up close'],snowman:['Dancing snowman','Quack right beside a snowman'],cabin:['Somebody is home','Quack outside the log cabin'],train:['All aboard','Find the toy train deep in the forest and quack'],choir:['Duck choir','Quack, quack, quack and keep going'],gold:['Golden duck','One duck is lost in the trees'],midas:['Midas touch','An old cheat code, or keep tapping the title']};
function secret(k){if(S.done)return;const fresh=!FOUND.has(k);if(fresh){FOUND.add(k);save1('sleigh-secrets',[...FOUND])}if(!S.eggs.has(k)){S.eggs.add(k);pts(500,'','Secrets',null,true);say(`${fresh?'Secret found':'Secret'}: ${SECRETS[k][0]}  (${FOUND.size}/8)`,2800);snd.chime(2)}}
const say=(t,ms=1700)=>{$('say').textContent=t;$('say').style.opacity=1;clearTimeout(say.t);say.t=setTimeout(()=>$('say').style.opacity=0,ms)};
function hud(){$('score').textContent=num(S.score);$('mult').textContent='x'+mult();$('mult').style.opacity=S.combo?1:.35;$('n').textContent=S.n+' / 12';$('trip').textContent=`presents, trip ${S.trip}/${TRIPS}`;$('best').textContent=best?'best '+mmss(best):'time'}
function back(d){const L=S.trail;let i=L.length-1,px=S.x,py=S.y,pz=S.z;for(;i>=0;i--){const q=L[i],s=hypot(q[0]-px,q[1]-py);if(s>=d||i===0){const t=s?d/s:0;return[px+(q[0]-px)*t,py+(q[1]-py)*t,pz+((q[2]||0)-pz)*t]}d-=s;px=q[0];py=q[1];pz=q[2]||0}return[px,py,pz]}
function pose(d){const a=back(max(0,d-.07)),b=back(d+.07),c=back(d);return[c[0],c[1],Math.atan2(a[1]-b[1],a[0]-b[0]),c[2]]}
function lose(){if(!S.have.length)return;const i=S.have.pop();S.n--;ON[S.n].visible=false;const k=near(S.x,S.y)[1]/NS;let p;for(const e of[2,2.4,2.8,3.2,1.6]){p=at(k+e/LEN,rr(-.35,.35));if(!circ.some(c=>hypot(c[0]-p.x,c[1]-p.y)<c[2]+.18)&&!lift(p.x,p.y))break}const{x,y}=p;burst(x,y,ground(x,y)+.15,20);drop(i,x,y);GIFTS[i].wait=1;S.homing=false;hud();say('A present flew off ahead!')}
function bump(px,py,rad,head){for(const[cx,cy,r,roll]of S.z>.16?circ:circ.concat(mov)){const dx=px-cx,dy=py-cy,d=hypot(dx,dy),o=r+rad-d;if(o<=0||d<1e-6)continue;const nx=dx/d,ny=dy/d;if(head){S.x+=nx*o;S.y+=ny*o;const into=-(cos(S.h)*nx+sin(S.h)*ny);if(into>0){const side=Math.sign(cos(S.h)*ny-sin(S.h)*nx)||1;S.h+=side*into*.22;if(S.hit<=0&&S.v*into>.55){S.hit=1.1;snd.thump();snd.quack(1.3,.5);burst(px,py,.15,26,[.8,.9,1]);if(S.shield){S.shield=0;say('Shield used')}else{S.crash++;endCombo();if(S.v*into>.8||roll)lose()}}S.v*=1-.55*into}}return true}return false}
function drive(dt){
  const want=(K.left?1:0)-(K.right?1:0);S.steer+=(want-S.steer)*min(1,dt*9);S.hit-=dt;
  const off=near(S.x,S.y)[0],soft=sm(HALF,HALF+.35,off);if(K.dash&&S.dash>.25&&!S.dashing){S.dashing=1;snd.whoosh()}if(S.dashing){S.dash-=dt*.5;if(S.dash<=0||!K.dash){S.dashing=0;S.dash=max(0,S.dash)}}else S.dash=min(1,S.dash+dt*.16);
  const top=(S.dashing?2.35:K.down?.35:1.45)*(1-.45*soft);S.v+=(top-S.v)*min(1,dt*(K.down?4:S.dashing?3:1.5));
  S.h+=S.steer*dt*(S.air?.6:1)*(1.15+.55*min(1.45,S.v))*min(1,S.v/.4);S.x+=cos(S.h)*S.v*dt;S.y+=sin(S.h)*S.v*dt;
  bump(S.x+.03*cos(S.h),S.y+.03*sin(S.h),.085,true);const r=hypot(S.x/17,(S.y-7)/14);if(r>1){S.x/=r;S.y=7+(S.y-7)/r;S.h+=dt*2.4}
  const gz=lift(S.x,S.y);if(S.air){S.air+=dt;S.vz-=2.3*dt;S.z+=S.vz*dt;if(S.z<=gz){if(S.air>.35){const big=S.air>1;if(once('r'+S.ramp))pts(big?200:100,big?'big air':'jump','Jumps');snd.thump();for(let i=0;i<40;i++)powder.add(S.x,S.y,ground(S.x,S.y)+.01,rr(-.7,.7),rr(-.7,.7),rr(.2,.8),rr(.3,.6));}S.z=gz;S.air=0;S.vz=0}}else if(S.z>RH*.8&&gz<S.z-.08&&S.v>.8){S.air=.001;S.ramp=near(S.x,S.y)[1]/NS*25|0;S.vz=.25+.36*S.v;snd.whoosh();DUCKS.forEach(d=>d.hop=0);}else S.z+=(gz-S.z)*min(1,dt*(gz>S.z?30:12));
  const q=S.trail[S.trail.length-1];if(hypot(S.x-q[0],S.y-q[1])>.02){S.trail.push([S.x,S.y,S.z]);if(S.trail.length>400)S.trail.splice(0,150)}
  S.t+=dt;if(S.ct>0&&(S.ct-=dt)<=0)endCombo();const sl=pose(1.24);
  if(S.mag>0)S.mag-=dt;const pull=o=>{if(S.mag<=0)return;const dx=S.x-o.position.x,dy=S.y-o.position.y,d=hypot(dx,dy);if(d<1.3&&d>.05){const k=min(1,dt*5);o.position.x+=dx*k;o.position.y+=dy*k}};STARS.forEach(m=>{if(m.visible&&!m.air)pull(m)});
  GIFTS.forEach((o,i)=>{if(o.taken)return;if(!(o.wait>0))pull(o);o.wait=max(0,(o.wait||0)-dt);if(o.wait)return;if(min(hypot(o.position.x-S.x,o.position.y-S.y),hypot(o.position.x-sl[0],o.position.y-sl[1]))<.34){o.taken=true;o.visible=false;S.have.push(i);const g=ON[S.n];g.visible=true;g.pop=1;if(once('g'+i))pts(100,'','Presents',o.position);S.n++;burst(o.position.x,o.position.y,o.position.z+.12,60);snd.chime(S.n);DUCKS[S.n%5].hop=1;hud();if(S.n===12){S.homing=true;say(S.trip<TRIPS?'All twelve! Drop them at the arch':'That is all of them! Back to the arch',3200)}else if(S.n%4===0)say(12-S.n+' to go')}});
  if(S.homing){const g=at(GATE);if(hypot(S.x-g.x,S.y-g.y)<1.0)S.trip<TRIPS?nextTrip():win()}}
function tripBonus(){const t=S.t-S.t0,b=max(0,round(75-t))*40;S.t0=S.t;if(b)pts(b,'speed bonus','Speed bonus',null,true);if(!S.crash)pts(500,'clean trip','Clean trips',null,true);S.crash=0}
function nextTrip(){tripBonus();S.trip++;for(let i=0;i<4;i++)setTimeout(()=>burst(S.x+rr(-.6,.6),S.y+rr(-.6,.6),rr(.4,.9),60),i*120);snd.chime(0);DUCKS.forEach((d,i)=>d.hop=1-.1*i);S.dash=1;load();hud();say(S.trip===2?'Trip 2: watch for rolling snowballs':'Last trip: a storm is coming in',3400)}
const RANK=[[45000,'Legend of the North Pole'],[36000,'Head elf'],[26000,'Sleigh captain'],[14000,'Reindeer in training'],[0,'Lost in the snow']];
function results(rows){const d=$('res');d.replaceChildren(...rows.map(([k,v])=>{const e=document.createElement('div'),a=document.createElement('span'),b=document.createElement('b');a.textContent=k;b.textContent=v;e.append(a,b);return e}));d.hidden=!rows.length;eggList()}
function eggList(){$('eggs').firstElementChild.textContent=`Secrets found: ${FOUND.size} of 8`;$('eggs').lastElementChild.replaceChildren(...Object.entries(SECRETS).map(([k,[n,h]])=>{const li=document.createElement('li');if(FOUND.has(k)){li.className='on';li.textContent=n}else li.textContent='? '+h;return li}))}
function win(){tripBonus();S.done=true;S.on=false;S.homing=false;const p=!best||S.t<best;if(p){best=S.t;try{localStorage.setItem('sleigh-best-3',best)}catch{}}for(let i=0;i<8;i++)setTimeout(()=>{burst(S.x+rr(-.7,.7),S.y+rr(-.7,.7),rr(.5,1.1),80);snd.quack(rr(.8,1.4),.35)},i*260);snd.chime(0);
  setTimeout(()=>{$('say').style.opacity=0;$('eggs').hidden=false;$('h').textContent='Happy Holidays!';const rec=S.score>top;if(rec){top=S.score;save1('sleigh-score',top)}const i=RANK.findIndex(q=>S.score>=q[0]);$('p').textContent=`${num(S.score)} points: ${RANK[i][1]}. `+(rec?'That is your high score.':`Your high score is ${num(top)}.`)+(i?` ${RANK[i-1][1]} starts at ${num(RANK[i-1][0])}.`:'');
    results([...Object.entries(S.tally).sort((a,b)=>b[1]-a[1]).map(([k,v])=>[k,num(v)]),['Best combo','x'+S.maxM],['Time',mmss(S.t)+(p?', your fastest':'')]]);$('go').textContent='Ride again';$('keys').hidden=true;$('card').hidden=false;$('pad').classList.remove('on');$('go').focus()},2300)}

// ---------------------------------------------------------------- draw the team
const tmp=V(),HV=V(),q4=new T.Quaternion();
function team(dt,C){
  const still=S.v<.05;
  DUCKS.forEach((d,i)=>{const p=pose(d.back),x=p[0]-sin(p[2])*d.side,y=p[1]+cos(p[2])*d.side,F=d.w.f,n=F.length;d.f=(d.f+(still?0:50*dt*(S.v/d.w.v)**.66))%n;const a=floor(d.f),b=(a+1)%n,t=d.f-a,A=F[a],B=F[b],g=k=>A[k]+(B[k]-A[k])*t;for(let k=0;k<14;k++)d.j[k].rotation.z=g(k);d.j[7].rotation.z+=.25*S.steer;d.hop=max(0,d.hop-dt*2.2);
    d.o.position.set(x,y,ground(x,y)+p[3]+g(14)+.14*sin(PI*d.hop)-(near(x,y)[0]>.8?.008:0));d.o.rotation.set(g(15),g(16),p[2]+clamp(g(17),-.3,.3));d.o.updateMatrixWorld();
    if(S.v>.5&&p[3]<.02&&rnd()<dt*16*S.v)powder.add(x-.04*cos(p[2]),y-.04*sin(p[2]),ground(x,y)+.008,-.25*cos(p[2])*S.v+rr(-.1,.1),-.25*sin(p[2])*S.v+rr(-.1,.1),rr(.2,.6),rr(.25,.5))});
  const p=pose(1.24),gz=ground(p[0],p[1])+p[3],fz=ground(p[0]+.3*cos(p[2]),p[1]+.3*sin(p[2]))+back(.94)[2],bz=ground(p[0]-.3*cos(p[2]),p[1]-.3*sin(p[2]))+back(1.54)[2];sleigh.position.set(p[0],p[1],(gz+max(gz,(fz+bz)/2))/2+gait.sleigh_z+.0025*sin(C*21)*min(1,S.v));sleigh.rotation.set(.05*S.steer*min(1,S.v)+.006*sin(C*17)*S.v,-Math.atan2(fz-bz,.6)+.006*sin(C*13)*S.v,p[2]);sleigh.updateMatrixWorld();
  ON.forEach((o,i)=>{o.pop=max(0,(o.pop||0)-dt*2.5);const k=1+.5*sin(PI*o.pop);o.scale.setScalar(k)});SJ[7].rotation.z=gait.santa.j[7]+.45*S.steer+.12*sin(C*1.3);SJ[8].rotation.z=gait.santa.j[8]+.09*sin(C*4.2);SJ[6].rotation.z=gait.santa.j[6]+.05*sin(C*8.4);
  const L=(o,x,y,z)=>o.localToWorld(V(x,y,z));let r=0;DUCKS.forEach((d,k)=>{for(const q of[-1,1]){const e=L(d.o,-.032,q*.041,.016),side=k===0||k===2?1:k===4?q:-1,b=k<2?L(sleigh,.437,side*.1,.125+.004*q):k<4?L(DUCKS[k-2].o,.030,q*.041,.018):L(DUCKS[q>0?2:3].o,.030,-q*.041,.018);tie(ROPES[r++],e,b)}});for(const q of[-1,1])tie(ROPES[r++],L(santa,.088,q*.018,.112),L(DUCKS[4].o,-.01,q*.042,.022));
  if(S.v>.3&&p[3]<.02)for(const s of[-.1,.1])if(rnd()<dt*40*S.v){const x=p[0]+.28*cos(p[2])-s*sin(p[2]),y=p[1]+.28*sin(p[2])+s*cos(p[2]);powder.add(x,y,gz+.006,S.v*.3*cos(p[2])-sin(p[2])*s*rr(1,3),S.v*.3*sin(p[2])+cos(p[2])*s*rr(1,3),rr(.1,.5),rr(.25,.5))}
  if(S.dashing)for(let i=0;i<3;i++)spark.add(p[0]-.3*cos(p[2])+rr(-.08,.08),p[1]-.3*sin(p[2])+rr(-.08,.08),gz+rr(.05,.35),rr(-.1,.1),rr(-.1,.1),rr(0,.25),rr(.5,1),[1,.7,.3]);
  const l=GP[GP.length-1];if(p[3]<.02&&(!l||hypot(l[0]-p[0],l[1]-p[1])>.06)){const b=pose(1.5);GP.push([b[0],b[1],b[2]]);if(GP.length>NG)GP.shift();for(const{s,P,g}of grooves){for(let i=0;i<NG;i++){const q=GP[min(i,GP.length-1)],c=-sin(q[2]),d=cos(q[2]);for(const e of[0,1]){const o=s*.1+(e?.011:-.011),x=q[0]+c*o,y=q[1]+d*o;if(i>=GP.length-2||!P[(i*2+e)*3+2]||GP.length>=NG){const k=(i*2+e)*3;P[k]=x;P[k+1]=y;P[k+2]=ground(x,y)+.0035}}}g.attributes.position.needsUpdate=true}}
  lamp.position.set(p[0]+.1*cos(p[2]),p[1]+.1*sin(p[2]),gz+.62);return p}
function world(dt,C,p){const bt=C*2.1;PEN.forEach(({o,z,a,b,ax,bx},k)=>{const h=abs(sin(PI*(bt+k%2)/2));o.position.z=z+.03*h;a.rotation.x=ax-(.25+.45*h);b.rotation.x=bx+(.25+.45*h)});NUT.forEach((o,k)=>{o.rotation.y=.035*sin(PI*bt/2+k)});SNOWM.rotation.y=.04*sin(PI*bt/2);
  for(const d of DOG){let w=Math.atan2(p[1]-d.o.position.y,p[0]-d.o.position.x)-d.rz;w=Math.atan2(sin(w),cos(w));d.h.rotation.set(.1*sin(C*.9+d.k*2),-.05,clamp(w*.7,-.85,.85));d.t.rotation.z=.56*sin(C*13+d.k*1.7)}
  const a0=-trainA;CARS.forEach(({o,d})=>{const a=a0+d*1.9/RAIL;o.position.set(RAIL*cos(a),RAIL*sin(a),0);o.rotation.set(0,0,a-PI/2)});if(rnd()<dt*14){const a=a0;powder.add(TC.x+RAIL*cos(a)+.06*sin(a),TC.y+RAIL*sin(a)-.06*cos(a),TC.z+.24,rr(-.03,.03),rr(-.03,.03),rr(.75,1),rr(.5,.9))}
  glowM.forEach((m,k)=>m.emissiveIntensity=1.5+3*(.5+.5*sin(2*PI*(C*.55+k/4)))**1.5);['Red','Gold','Green','Blue'].forEach((n,k)=>{if(MAT['Bulb'+n])MAT['Bulb'+n].emissiveIntensity=1.5+3*(.5+.5*sin(2*PI*(C*.55+k/4)))**1.5});gumM.forEach((m,k)=>m.emissiveIntensity=.35+1.0*(.5+.5*sin(2*PI*(C*.5-k/5)))**2);starM.emissiveIntensity=1.5+.8*sin(C*3)**2;
  GIFTS.forEach((o,i)=>{o.g.position.z=.05+.02*sin(C*2.6+i);o.g.rotation.z=C*.9+i});
  const st=S.trip===3&&(S.on||S.done)?1:0;storm+=(st-storm)*min(1,dt*.5);scene.fog.density=.042+.05*storm;scene.backgroundIntensity=.9-.45*storm;flakes.material.size=.013+.007*storm;FX+=dt*(.16+1.5*storm);FZ+=dt*(1+1.1*storm);
  eye.value.set(p[0],p[1],ground(p[0],p[1])+p[3]+.18);movers(dt,C);eggs(dt,C);powers(dt,C);const cx=cam.position.x,cy=cam.position.y,m=(a,n)=>((a%n)+n)%n;for(let i=0;i<NF;i++){const f=FB[i];FP[i*3]=cx-3.5+m(f[0]-FX+.1*sin(C*.9+f[4])-cx,7);FP[i*3+1]=cy-3.5+m(f[1]+.08*cos(C*.7+f[4])-cy,7);FP[i*3+2]=m(f[2]-FZ*f[3],3);if(hypot(FP[i*3]-cx,FP[i*3+1]-cy,FP[i*3+2]-cam.position.z)<.45)FP[i*3+2]=-9}fg.attributes.position.needsUpdate=true;powder.step(dt);spark.step(dt);
  tmp.set(p[0]+.9*cos(p[2]),p[1]+.9*sin(p[2]),0);moon.target.position.copy(tmp);moon.position.set(tmp.x-2.6,tmp.y+3.4,5.2)}
let camP=null,camL=V(),storm=0,FX=0,FZ=0;
function camera(dt,C,p){const tall=cam.aspect<.8,want=V(),look=V();
  if(!S.on&&!S.done&&!S.pause){const a=.35*sin(C*.12),k=tall?1.3:1;want.set(p[0]+1.75*k+.15*a,p[1]-1.5*k+a,.40);look.set(p[0]+.35,p[1]+.22,tall?.16:.17)}
  else if(S.done){const a=C*.35;want.set(p[0]+.5+1.6*cos(a),p[1]+1.3*sin(a),.62);look.set(p[0]+.4,p[1],.2)}
  else if(S.cam===1){want.set(p[0]+.35*cos(p[2])+1.5*sin(p[2]),p[1]+.35*sin(p[2])-1.5*cos(p[2]),.5+ground(p[0],p[1]));look.set(p[0]+.65*cos(p[2]),p[1]+.65*sin(p[2]),.14)}
  else{const b=tall?1.65:1.28;want.set(p[0]-b*cos(p[2]),p[1]-b*sin(p[2]),ground(p[0],p[1])+(tall?.95:.74));look.set(S.x+.35*cos(S.h),S.y+.35*sin(S.h),ground(S.x,S.y)+.12)}
  want.z=max(want.z,ground(want.x,want.y)+.16);if(!camP){camP=want.clone();camL.copy(look)}const k=1-Math.exp(-dt*(S.on?6:1.8));camP.lerp(want,k);camL.lerp(look,1-Math.exp(-dt*9));cam.position.copy(camP);cam.lookAt(camL);const f=(tall?62:50)+(S.dashing?7:0);cam.fov+=(f-cam.fov)*min(1,dt*4);cam.updateProjectionMatrix()}

// ---------------------------------------------------------------- map
const mc=$('map').getContext('2d'),MX=x=>(x+13)/26*250+7,MY=y=>257-(y+4)/22*212-18;
function map(){mc.clearRect(0,0,264,264);mc.lineWidth=13;mc.lineJoin='round';mc.strokeStyle='#0a1330a0';const path=()=>{mc.beginPath();TR.forEach((p,i)=>i%6||mc[i?'lineTo':'moveTo'](MX(p.x),MY(p.y)));mc.closePath();mc.stroke()};path();mc.lineWidth=7;mc.strokeStyle='#dfe8ff';path();const d=(x,y,r,c)=>{mc.fillStyle=c;mc.beginPath();mc.arc(MX(x),MY(y),r,0,7);mc.fill()};const g=at(GATE);d(g.x,g.y,S.homing?9+3*sin(clock.value*6):6,S.homing?'#ffc65c':'#b3131b');for(const o of GIFTS)if(!o.taken)d(o.position.x,o.position.y,6.5,'#ffc65c');for(const b of BALLS)if(b.o.visible)d(b.o.position.x,b.o.position.y,5,'#ff5a4d');mc.save();mc.translate(MX(S.x),MY(S.y));mc.rotate(-S.h);mc.fillStyle='#e0202b';mc.strokeStyle='#fff';mc.lineWidth=2.5;mc.beginPath();mc.moveTo(14,0);mc.lineTo(-9,9);mc.lineTo(-5,0);mc.lineTo(-9,-9);mc.closePath();mc.fill();mc.stroke();mc.restore()}

// ---------------------------------------------------------------- input
const KEY={ArrowLeft:'left',KeyA:'left',ArrowRight:'right',KeyD:'right',ArrowUp:'up',KeyW:'up',ArrowDown:'down',KeyS:'down',Space:'dash'};
const quack=()=>{const n=S.on?scare():0;if(n)pts(20*n,'shoo','Tricks');listen();snd.quack(rr(.8,1.35),.5);DUCKS[floor(rr(0,5))].hop=1;};
const CODE=['ArrowUp','ArrowUp','ArrowDown','ArrowDown','ArrowLeft','ArrowRight','ArrowLeft','ArrowRight','KeyB','KeyA'];let ci=0,taps=0;
const cheat=()=>{goldTeam();snd.start();snd.chime(4);if(midas&&!FOUND.has('midas')){FOUND.add('midas');save1('sleigh-secrets',[...FOUND]);eggList()}};$('h').addEventListener('click',()=>{if(++taps%5===0)cheat()});
addEventListener('keydown',e=>{ci=e.code===CODE[ci]?ci+1:e.code===CODE[0]?(ci===2?2:1):0;if(ci===CODE.length){ci=0;cheat()}if(e.metaKey||e.ctrlKey||e.altKey)return;const k=KEY[e.code];if(k&&S.on){K[k]=1;e.preventDefault()}if(!S.on||e.repeat)return;if(e.code==='KeyQ')quack();if(e.code==='KeyC'){S.cam=1-S.cam}if(e.code==='KeyR')reset();if(e.code==='KeyP'||e.code==='Escape')hold(true)});
function hold(p){if(p&&!S.on)return;S.pause=p;S.on=!p;clear();$('card').hidden=!p;$('hud').hidden=false;$('pad').classList.toggle('on',!p);$('eggs').hidden=!p;eggList();$('res').hidden=true;$('h').textContent='Paused';$('p').textContent='The ducks are having a rest. The clock is stopped.';$('go').textContent='Keep riding';$('keys').hidden=false;if(p)$('go').focus();else $('go').blur()}
// game controller: stick or d-pad steers, A or right trigger dashes, B or left trigger brakes, X quacks, Start pauses or begins
let pad0={};function gamepad(){const g=navigator.getGamepads?.();const p=g&&[...g].find(q=>q&&q.mapping==='standard');if(!p)return;const b=i=>p.buttons[i]?.pressed?1:0,now={left:b(14)||(p.axes[0]<-.3?1:0),right:b(15)||(p.axes[0]>.3?1:0),dash:b(0)||b(7),down:b(1)||b(6),q:b(2),c:b(3),s:b(9),a:b(0)};for(const k of['left','right','dash','down'])if(now[k]!==(pad0[k]||0)&&S.on)K[k]=now[k];const hit=k=>now[k]&&!pad0[k];if(S.on){if(hit('q'))quack();if(hit('c'))S.cam=1-S.cam;if(hit('s'))hold(true)}else if((hit('s')||hit('a'))&&!$('card').hidden&&!$('go').disabled)$('go').click();pad0=now}
addEventListener('keyup',e=>{const k=KEY[e.code];if(k)K[k]=0});const clear=()=>{for(const k in K)K[k]=0};addEventListener('blur',clear);
document.addEventListener('visibilitychange',()=>{clear();if(document.hidden&&S.on)hold(true);snd.pause(document.hidden)});
for(const b of document.querySelectorAll('#pad button')){const k=b.dataset.k;b.addEventListener('pointerdown',e=>{e.preventDefault();b.setPointerCapture(e.pointerId);k==='quack'?quack():K[k]=1});for(const n of['pointerup','pointercancel','lostpointercapture'])b.addEventListener(n,()=>{if(k in K)K[k]=0})}
$('mute').onclick=()=>{$('mute').textContent=snd.toggle()?'Sound off':'Sound on';$('mute').blur()};
$('go').onclick=()=>{snd.start();if(S.pause)return hold(false);reset();S.on=true;S.v=.6;$('card').hidden=true;$('hud').hidden=$('mute').hidden=$('pts').hidden=false;$('res').hidden=$('eggs').hidden=true;if(midas)secret('midas');$('pad').classList.add('on');$('go').blur();say('Follow the gumdrops')};

// ---------------------------------------------------------------- picture pipeline and loop
let PR=min(devicePixelRatio||1,touch?1.5:2);const rt=new T.WebGLRenderTarget(4,4,{type:T.HalfFloatType,samples:4}),comp=new EffectComposer(R,rt),bloom=new UnrealBloomPass(new T.Vector2(4,4),.42,.55,.92);comp.addPass(new RenderPass(scene,cam));comp.addPass(bloom);comp.addPass(new OutputPass());
function size(){const w=innerWidth,h=innerHeight;R.setPixelRatio(PR);R.setSize(w,h,false);comp.setPixelRatio(PR);comp.setSize(w,h);cam.aspect=w/h;cam.updateProjectionMatrix()}addEventListener('resize',size);size();
let last=0,slow=0,cnt=0;
function frame(dt){gamepad();if(S.pause)dt=1e-6;clock.value+=dt;const C=clock.value;if(S.on)drive(dt);else if(!S.pause)S.v=max(0,S.v-dt*1.6);if(S.done){S.z=S.z>.002?S.z*.85:0;S.x+=cos(S.h)*S.v*dt;S.y+=sin(S.h)*S.v*dt;S.trail.push([S.x,S.y,S.z])}const p=team(dt,C);world(dt,C,p);camera(dt,C,p);if(S.on){$('combo').firstElementChild.style.transform=`scaleX(${clamp(S.ct/7,0,1)})`;$('t').textContent=mmss(S.t);$('dash').firstElementChild.style.transform=`scaleX(${S.dash})`;if(cnt%4===0)map()}cnt++}
function loop(now){requestAnimationFrame(loop);const raw=(now-last)/1000;last=now;const dt=min(.05,max(.001,raw));frame(dt);comp.render();if(raw<.25&&cnt>60){slow=slow*.97+raw*.03;if(slow>.03&&PR>.8&&cnt%90===0){PR=max(.75,PR*.82);size();slow=.018}}}
reset();frame(.016);$('go').disabled=false;$('go').textContent='Start the sleigh';eggList();$('eggs').hidden=false;if(top){$('hi').hidden=false;$('hi').textContent='High score '+num(top)}window.__g={S,K,R,reset,frame,comp,cam,GIFTS,at,near,GATE,circ,DUCKS,scene,pr:()=>PR,mov,BALLS,WALK,STARS,RAMPS,lift,quack,load,ORBS,LOST,SPOTS,FOUND,FX2,TC,pts,ground,NS,TR};requestAnimationFrame(t=>{last=t;loop(t)});
