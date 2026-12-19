// All sound is synthesised here: a "Jingle Bells" chorus (Pierpont, 1857, public domain), sleigh bells and quacks.
let A,out,music,timer,next=0,step=0;export let muted=false;
const hz=m=>440*2**((m-69)/12),E=76,F=77,G=79,C=72,D=74;
const M=[[[0,E],[1,E],[2,E]],[[0,E],[1,E],[2,E]],[[0,E],[1,G],[2,C],[3.5,D]],[[0,E]],[[0,F],[1,F],[2,F],[3.5,F]],[[0,F],[1,E],[2,E],[3,E],[3.5,E]],[[0,E],[1,D],[2,D],[3,E]],[[0,D],[2,G]],
 [[0,E],[1,E],[2,E]],[[0,E],[1,E],[2,E]],[[0,E],[1,G],[2,C],[3.5,D]],[[0,E]],[[0,F],[1,F],[2,F],[3.5,F]],[[0,F],[1,E],[2,E],[3,E],[3.5,E]],[[0,G],[1,G],[2,F],[3,D]],[[0,C],[2,84]]];
const c=[0,4,7],f=[5,9,12],g=[7,11,14],d=[2,6,9],H=[c,c,c,c,f,c,d,g,c,c,c,c,f,c,g,c],Q=60/126;
function tone(fr,t,len,gain,type='sine',to=out){const o=A.createOscillator(),v=A.createGain();o.type=type;o.frequency.value=fr;v.gain.setValueAtTime(0,t);v.gain.linearRampToValueAtTime(gain,t+.004);v.gain.exponentialRampToValueAtTime(1e-4,t+len);o.connect(v).connect(to);o.start(t);o.stop(t+len+.02)}
const bell=(m,t,g,to=music)=>[[1,1,1.5],[2,.45,1],[3.01,.28,.6],[4.2,.14,.4]].forEach(([r,a,l])=>tone(hz(m)*r,t,l,g*a,'sine',to));
function jingle(t,v){for(const q of[4300,5900,7400,9100])tone(q*(1+Math.random()*.03),t,.11,v/4,'sine',music)}
function schedule(){while(next<A.currentTime+.4){const b=step%16;for(const[o,m]of M[b])bell(m,next+o*Q,.075);for(let e=0;e<4;e++)tone(hz(36+(e%2?H[b][0]+(H[b][0]<5?7:-5):H[b][0])),next+e*Q,.45,.16,'triangle',music);for(const e of[1,3])for(const k of H[b])tone(hz(60+k),next+e*Q,.2,.035,'triangle',music);for(let e=0;e<8;e++)jingle(next+e*Q/2,e%2?.04:.08);next+=4*Q;step++}}
export function start(){if(!A){A=new(window.AudioContext||window.webkitAudioContext)();out=A.createGain();const c=A.createDynamicsCompressor();out.connect(c).connect(A.destination);music=A.createGain();music.gain.value=.55;music.connect(out);next=A.currentTime+.15;timer=setInterval(()=>{if(A.state==='running')schedule()},120)}A.resume();out.gain.value=muted?0:.8}
export function pause(p){if(A)p?A.suspend():A.resume()}
export function toggle(){muted=!muted;if(out)out.gain.value=muted?0:.8;return muted}
export function quack(p=1,v=.5){if(!A)return;const t=A.currentTime,o=A.createOscillator(),g=A.createGain();o.type='sawtooth';o.frequency.setValueAtTime(290*p,t);o.frequency.linearRampToValueAtTime(330*p,t+.05);o.frequency.linearRampToValueAtTime(205*p,t+.17);g.gain.setValueAtTime(0,t);g.gain.linearRampToValueAtTime(v,t+.015);g.gain.linearRampToValueAtTime(0,t+.18);for(const[a,b,q,k]of[[1050,1250,6,1],[1900,2150,8,.8],[3000,3200,8,.35]]){const x=A.createBiquadFilter(),y=A.createGain();x.type='bandpass';x.Q.value=q;x.frequency.setValueAtTime(a,t);x.frequency.linearRampToValueAtTime(b,t+.17);y.gain.value=k*1.6;o.connect(x).connect(y).connect(g)}g.connect(out);o.start(t);o.stop(t+.2)}
export function chime(n){if(A)[0,4,7,12].forEach((k,i)=>bell(72+(n%5)*2+k,A.currentTime+i*.06,.13,out))}
export function thump(){if(!A)return;const t=A.currentTime,o=A.createOscillator(),g=A.createGain();o.frequency.setValueAtTime(130,t);o.frequency.exponentialRampToValueAtTime(52,t+.2);g.gain.setValueAtTime(.7,t);g.gain.exponentialRampToValueAtTime(1e-3,t+.28);o.connect(g).connect(out);o.start(t);o.stop(t+.3)}
export function whoosh(){if(A)for(let i=0;i<7;i++)jingleAt(A.currentTime+i*.05)}
function jingleAt(t){for(const q of[5200,6900,8400])tone(q*(1+Math.random()*.05),t,.14,.05)}
export function ding(){if(A)[84,91].forEach((m,i)=>bell(m,A.currentTime+i*.05,.1,out))}
export function bark(){if(A)for(const d of[0,.22,.6]){const t=A.currentTime+d,o=A.createOscillator(),g=A.createGain(),f=A.createBiquadFilter();o.type='sawtooth';o.frequency.setValueAtTime(330,t);o.frequency.exponentialRampToValueAtTime(130,t+.13);f.type='lowpass';f.frequency.value=1300;g.gain.setValueAtTime(0,t);g.gain.linearRampToValueAtTime(.5,t+.012);g.gain.exponentialRampToValueAtTime(1e-3,t+.15);o.connect(f).connect(g).connect(out);o.start(t);o.stop(t+.17)}}
export function toot(){if(A)for(const[d,l]of[[0,.3],[.42,.8]])for(const q of[523,659,784])tone(q,A.currentTime+d,l,.12,'triangle')}
export function knock(){if(A)for(const d of[0,.16,.32])tone(170,A.currentTime+d,.09,.6,'triangle')}
export function choir(){if(A)[[0,E],[1,E],[2,E],[4,E],[5,E],[6,E],[8,E],[9,G],[10,C],[11.5,D],[12,E]].forEach(([b,m],i)=>setTimeout(()=>quack(2**((m-E)/12)*1.25,.45),b*230))}
