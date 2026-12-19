import {open,end} from './shot.mjs';
// Same stretch of trail each time, so trips can be compared. Run this on its own.
const p=await open({viewport:{width:1512,height:860},deviceScaleFactor:2});await p.click('#go');
for(const trip of[1,3,1,3]){
 await p.evaluate(t=>{__g.reset();__g.S.trip=t},trip);
 await p.waitForFunction(t=>t===3?__g.scene.fog.density>.088:__g.scene.fog.density<.046,trip,{timeout:20000});
 await p.evaluate(t=>{__g.reset();__g.S.trip=t;__g.S.v=1.4},trip);
 console.log('retina laptop size, trip',trip,JSON.stringify(await p.evaluate(async()=>{const d=[];let l=performance.now();await new Promise(r=>{const f=t=>{d.push(t-l);l=t;d.length>360?r():requestAnimationFrame(f)};requestAnimationFrame(f)});d.splice(0,20);d.sort((a,b)=>a-b);return{fps:+(1000/(d.reduce((a,b)=>a+b)/d.length)).toFixed(1),p95ms:+d[Math.floor(d.length*.95)].toFixed(1),worst:+d.at(-1).toFixed(1),pixelRatio:__g.pr()}})))}
await end();
