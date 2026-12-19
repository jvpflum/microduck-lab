const $=s=>document.querySelector(s),esc=s=>String(s).replace(/[&<>"']/g,c=>'&#'+c.charCodeAt(0)+';');let S=null,sel=location.hash.slice(1),pick={},drawn='',skew=0;
const USUAL={paint:130,build:290,restyle:25},DOING={paint:'Painting a picture',build:'Building the 3D model',restyle:'Updating the files'};
async function post(u,b){const o={method:'POST',headers:{'X-Prop-Maker':'1'}};if(b instanceof FormData)o.body=b;else{o.headers['Content-Type']='application/json';o.body=JSON.stringify(b||{})}
 const r=await fetch(u,o);if(!r.ok)throw Error(await r.text());return r.json()}
const say=e=>{$('#msg').textContent=e?e.message||e:''};const mins=s=>s<90?Math.max(5,Math.round(s/5)*5)+' seconds':Math.round(s/60)+' minutes';
const jobs=i=>S.jobs.filter(j=>j.id===i.id),thumb=i=>{const p=i.model?i.model.picture:(i.pictures[0]||{}).n;return p?`/files/${i.id}/picture${p}.jpg`:''};
const nasText=i=>!i.nas?'':i.nas.state==='saved'?`Saved on the NAS: ${i.nas.folder}`:S.nas?'Copying to the NAS now.':'The NAS is not reachable. The files are safe on the Spark and will copy over by themselves.';
function word(i){const j=jobs(i);if(j.length)return j[0].now?DOING[j[0].kind]:'Waiting its turn';if(i.error)return'Did not finish';if(i.model)return i.nas&&i.nas.state==='saved'?'3D model, on the NAS':'3D model, copying';return i.pictures.length?'Pick a picture':'Empty'}
async function load(){try{const r=await fetch('/api/state');if(!r.ok)throw Error(await r.text());S=await r.json();skew=S.time-Date.now()/1000;draw()}catch(e){$('#status').textContent='Cannot reach the Spark. Trying again.'}}
function draw(){
 $('#status').textContent=(S.waiting||(S.jobs.length?`${S.jobs.length} job${S.jobs.length>1?'s':''} in line`:'Ready'))+` · ${S.free_gb} GB memory free · NAS ${S.nas?'connected':'not reachable'}`;
 const g=S.items.map(i=>`<button class="card" data-id="${i.id}" aria-current="${i.id===sel}"><span class="im">${thumb(i)?`<img src="${thumb(i)}" alt="" loading="lazy">`:'No picture yet'}</span><b>${esc(i.name)}</b><small>${word(i)}</small></button>`).join('')||'<p class="empty">Nothing here yet. Describe a prop above, or use your own picture.</p>';
 if($('#grid')._h!==g){$('#grid')._h=g;$('#grid').innerHTML=g}
 const i=S.items.find(x=>x.id===sel),o=$('#open');if(!i){o.hidden=true;drawn='';return}
 const j=jobs(i),key=JSON.stringify([i.id,i.pictures.length,i.model,i.nas,i.error,j.map(x=>x.kind+!!x.now),S.nas,pick[i.id]]);o.hidden=false;
 if(key!==drawn&&!(o.contains(document.activeElement)&&document.activeElement.matches('input[type=text],input[type=number]')&&drawn.startsWith('["'+i.id))){drawn=key;panel(i,j)}tick()}
function panel(i,j){
 const o=$('#open'),m=i.model,p=pick[i.id]||(m&&m.picture)||(i.pictures[0]||{}).n,busy=j.some(x=>x.kind!=='paint'),old=o.querySelector('model-viewer'),src=m&&`/files/${i.id}/${m.file}_light.glb?v=${m.v}`;
 const keep=old&&old.getAttribute('src')===src?old:null;if(keep)keep.remove();
 o.innerHTML=`<div class="head"><input type="text" aria-label="Name" value="${esc(i.name)}" maxlength="60"><button data-a="close">Close</button></div>
 ${j.length?`<div class="job"><span id="jt"></span><button data-a="cancel">Cancel</button><div class="bar"><i id="jb" style="width:0"></i></div></div>`:''}${i.error?`<p class="err">${esc(i.error)}</p>`:''}
 ${m?`<div class="duo"><div id="mv"></div><div class="side"><div><h3>Adjust</h3><label class="opt"><input type="checkbox" id="metal" ${m.metal?'checked':''}> Shiny metal parts</label><label class="opt"><input type="checkbox" id="level" ${m.level?'checked':''}> Stand it flat on its base</label><label class="opt">Height <input type="number" id="h" min="0.5" max="2000" step="0.5" value="${m.height_cm}"> cm</label><button data-a="restyle" ${j.length?'disabled':''}>Apply to the files</button><p>Too dark? Turn metal off. Leaning over? Try the other setting for standing flat.</p></div>
 <div><h3>Download</h3><div class="get"><a class="btn" href="/files/${i.id}/${m.file}_usd.zip?dl&v=${m.v}">USD</a><a class="btn" href="/files/${i.id}/${m.file}.glb?dl&v=${m.v}">GLB</a><a class="btn" href="/files/${i.id}/${m.file}.usdz?dl&v=${m.v}">USDZ</a></div><p>USD for Omniverse and Blender. GLB for Unreal and the web. USDZ for iPhone.</p></div>
 <p class="${i.nas&&i.nas.state==='saved'?'ok':''}">${esc(nasText(i))}</p><p>${m.tris.toLocaleString()} triangles, ${m.size_cm.join(' × ')} cm</p>${m.problems.length?`<p class="err">USD check: ${esc(m.problems.join(' '))}</p>`:''}</div></div><h3 style="margin:18px 0 8px">${i.pictures.length>1||i.prompt?'Pictures':'Picture'}</h3>`:''}
 ${i.prompt?`<p style="margin:0 0 10px;color:var(--dim)">${esc(i.prompt)}</p>`:''}
 <div class="pics">${i.pictures.map(x=>`<button data-p="${x.n}" aria-pressed="${x.n===p}" aria-label="Picture ${x.n}"><img src="/files/${i.id}/picture${x.n}.jpg" alt=""></button>`).join('')}</div>
 <div class="row">${i.pictures.length?`<label class="opt">Height <input type="number" id="h0" min="0.5" max="2000" step="0.5" value="${m?m.height_cm:30}"> cm</label><label class="opt"><input type="checkbox" id="metal0" ${m&&m.metal?'checked':''}> Has shiny metal parts</label>`:''}
 ${i.prompt?`<button data-a="more">Two more pictures</button>`:''}<button data-a="remove" ${j.length||(i.nas&&i.nas.state==='pending')?'disabled':''}>Remove</button>${i.pictures.length?`<button class="go" data-a="build" ${busy?'disabled':''}>${m?'Build again from this picture':'Build 3D model'}</button>`:''}</div>`;
 if(m){let v=keep;if(!v){v=document.createElement('model-viewer');v.setAttribute('src',src);v.setAttribute('alt',i.name+' 3D model');for(const[a,b]of Object.entries({'camera-controls':'','touch-action':'pan-y','shadow-intensity':'1','exposure':'1.05','environment-image':'neutral','camera-orbit':'30deg 75deg auto'}))v.setAttribute(a,b);v.addEventListener('error',()=>say('The 3D preview did not load. Reload the page to try again.'))}$('#mv').append(v)}}
function tick(){if(!S||!$('#jt'))return;const i=S.items.find(x=>x.id===sel);if(!i)return;const j=jobs(i)[0];if(!j)return;const left=jobs(i).length-1;
 if(!j.now){$('#jt').textContent=`Waiting its turn (${S.jobs.indexOf(j)} ahead).`;return}if(S.waiting){$('#jt').textContent=S.waiting;return}
 const e=Date.now()/1000+skew-j.started,u=USUAL[j.kind];$('#jt').textContent=`${DOING[j.kind]}. `+(e<u?`About ${mins(u-e)} left.`:`Taking longer than usual (${mins(e)} so far).`)+(left?` ${left} more after this.`:'');$('#jb').style.width=Math.min(97,e/u*100)+'%'}
function choose(id){sel=id;drawn='';history.replaceState(0,'','#'+id);draw();if(id)$('#open').scrollIntoView({block:'start'})}
$('#form').onsubmit=async e=>{e.preventDefault();say('');const b=$('#form .go');b.disabled=true;try{const i=await post('/api/ideas',{prompt:$('#prompt').value,look:$('#look').value,count:+$('#count').value});$('#prompt').value='';await load();choose(i.id)}catch(x){say(x)}b.disabled=false};
$('#file').onchange=async e=>{const f=e.target.files[0];if(!f)return;say('');const d=new FormData;d.append('picture',f);try{const i=await post('/api/upload',d);await load();choose(i.id)}catch(x){say(x)}e.target.value=''};
$('#grid').onclick=e=>{const c=e.target.closest('.card');if(c)choose(c.dataset.id)};
$('#open').addEventListener('change',e=>{if(e.target.matches('.head input'))post(`/api/items/${sel}/rename`,{name:e.target.value}).then(load,say);
 if(e.target.id==='metal'){const v=$('#open model-viewer');if(v&&v.model)v.model.materials.forEach(m=>m.pbrMetallicRoughness.setMetallicFactor(e.target.checked?1:0))}});
$('#open').onclick=async e=>{const p=e.target.closest('[data-p]'),a=e.target.closest('[data-a]');if(p){pick[sel]=+p.dataset.p;$('#open').querySelectorAll('[data-p]').forEach(x=>x.setAttribute('aria-pressed',x===p));return}if(!a)return;say('');const k=a.dataset.a,u=`/api/items/${sel}/`;if(k==='close')return choose('');
 const i=S.items.find(x=>x.id===sel);try{if(k==='cancel')await post(u+'cancel');if(k==='more')await post(u+'more',{count:2});
 if(k==='build')await post(u+'build',{picture:pick[sel]||(i.model&&i.model.picture)||i.pictures[0].n,metal:$('#metal0').checked,height_cm:+$('#h0').value});
 if(k==='restyle')await post(u+'restyle',{metal:$('#metal').checked,level:$('#level').checked,height_cm:+$('#h').value});
 if(k==='remove'){if(!confirm(`Remove "${i.name}" from this page? Its files move to the _removed folder on the NAS.`))return;await post(u+'remove');sel='';history.replaceState(0,'','#')}await load()}catch(x){say(x);$('#msg').scrollIntoView({block:'center'})}};
setInterval(tick,1000);(async function loop(){await load();setTimeout(loop,document.hidden?10000:2500)})();
