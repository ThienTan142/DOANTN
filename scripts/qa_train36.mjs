// Local demo QA. Real M3 WASM, Greedy decoder, speech rules and UI handlers.
// Virtual clock, DOM, storage and speech sink for playback checks. No audio capture.
import {readFile,writeFile,mkdir} from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import assert from 'node:assert/strict';
import {Worker as NodeWorker} from 'node:worker_threads';
import {pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';
const site=path.resolve(process.argv[2]), samples=path.resolve(process.argv[3]), dist=path.join(site,'dist');
const out=path.resolve(process.argv[4]);
const here=p=>pathToFileURL(path.join(site,p));
const ram=()=>Math.floor(os.freemem()/2**20);
let minimum=ram();
const guard=()=>{minimum=Math.min(minimum,ram());if(minimum<512){console.error('RAM_STOP', minimum);process.exit(77)}};
if(minimum<768)throw Error('Need 768 MiB free to start demo QA');
const monitor=setInterval(guard,100);
const urlRoot='http://127.0.0.1:8624/';
const originalFetch=globalThis.fetch;
globalThis.fetch=(url,opts)=>{const u=new URL(url,urlRoot);assert.equal(u.origin,new URL(urlRoot).origin);return originalFetch(u,opts)};
const storage=new Map();globalThis.localStorage={getItem:k=>storage.get(k)??null,setItem:(k,v)=>storage.set(k,v)};
class WorkerBridge{
  constructor(){
    this.worker=new NodeWorker(new URL('../web/tools/node_worker_bridge.mjs',import.meta.url),{workerData:{dist}});
    this.ready=new Promise((resolve,reject)=>{this.worker.on('error',error=>{console.error(error.message);reject(error);this.onerror?.(error);});this.worker.on('message',data=>{if(data.ready)resolve();else this.onmessage?.({data});});});
  }
  postMessage(data){this.ready.then(()=>this.worker.postMessage(data));}
  terminate(){this.worker.terminate();}
}
globalThis.Worker=WorkerBridge;

const {siteApi}=await import(here('dist/static/site-api.mjs'));
const {glossToVietnamese,parseGlossInput}=await import(here('dist/static/sentence.mjs'));
const sys=await siteApi('/models');
const model3=sys.items.find(m=>m.id==='model3');
assert.equal(model3.selectedEpoch,42);
const html=await (await fetch('/')).text();
assert.equal(html,await readFile(here('dist/index.html'),'utf8'));
class Node {
  constructor(){Object.assign(this,{value:'',textContent:'',disabled:false,hidden:false,checked:false,dataset:{},listeners:{},children:[],attributes:{},classList:{toggle(){},add(){},remove(){}}});}
  addEventListener(name,fn){(this.listeners[name] ||= []).push(fn);}
  dispatch(name){return Promise.all((this.listeners[name]||[]).map(fn=>fn({target:this})));}
  replaceChildren(...nodes){this.children=nodes;if(nodes[0]?.value!==undefined)this.value=nodes[0].value;}
  append(...nodes){this.children.push(...nodes);}
  setAttribute(k,v){this.attributes[k]=v;} removeAttribute(k){delete this.attributes[k];}
  scrollIntoView(){}
}
const settle=()=>new Promise(resolve=>setImmediate(resolve));

const frames=1,voices=true;
  const nodes=new Map([...html.matchAll(/\bid="([^"]+)"/gu)].map(m=>[m[1],new Node()]));
  for(const id of ['autoRecognize','autoRead']){assert.ok(nodes.has(id),`Missing ${id}`);nodes.get(id).checked=true;}
  nodes.get('modelSelect').value='model3';nodes.get('checkpointKind').value='best';nodes.get('decoder').value='greedy';nodes.get('speechRate').value='1';
  nodes.get('skeleton').getBoundingClientRect=()=>({width:0});
  nodes.get('skeleton').getContext=()=>({clearRect(){}});
  const spoken=[],events={},documentEvents={},animations=new Map();let clock=0,nextAnimation=0;

  const engine={paused:false,getVoices:()=>voices?[{name:'An',voiceURI:'an',lang:'vi-VN',localService:true}]:[],addEventListener(){},removeEventListener(){},cancel(){},resume(){},speak:u=>spoken.push(u)};
  const saved=new Map(['document','window','speechSynthesis','SpeechSynthesisUtterance','setInterval','requestAnimationFrame','cancelAnimationFrame','performance','__demoTestApi'].map(k=>[k,Object.getOwnPropertyDescriptor(globalThis,k)]));
  Object.assign(globalThis,{document:{hidden:false,getElementById:id=>{assert.ok(nodes.has(id),`Unknown DOM ID ${id}`);return nodes.get(id);},createElement:()=>new Node(),querySelectorAll:()=>[],addEventListener:(k,v)=>documentEvents[k]=v},window:{addEventListener:(k,v)=>events[k]=v},speechSynthesis:engine,SpeechSynthesisUtterance:class{constructor(text){this.text=text;}},setInterval:()=>0,requestAnimationFrame:fn=>{animations.set(++nextAnimation,fn);return nextAnimation;},cancelAnimationFrame:id=>animations.delete(id)});

await import(here('dist/static/app.js'));
const sleep=ms=>new Promise(resolve=>setTimeout(resolve,ms));
const field=k=>nodes.get(k);
const {sentenceForResult,canAutoRead}=await import(here('dist/static/lookup.mjs'));
const hash=b=>createHash('sha256').update(b).digest('hex');
const rows=[];
await mkdir(out,{recursive:true});
for(let i=1;i<=36;i++){
 guard();
 const id='D'+String(i).padStart(2,'0'), name=id+'_train.npz';
 const bytes=await readFile(path.join(samples,'MAU_DAU_VAO',name));

 assert.ok(bytes.length>0);
 const f=new File([bytes],i===4?'renamed_D01_train.npz':name);
 const {sample,preview}=await siteApi('/samples/inspect',{body:f});
 assert.equal(Math.min(sample.frames,180),preview.frames.length);
 assert.ok(preview.frames.every(frame=>frame.length===137 && frame.some(pt=>pt[2]>0)));
 const count=spoken.length;
 field('sampleFile').files=[f];
 await field('sampleFile').dispatch('change');
 const last=(await siteApi('/history?page=1')).items[0];
 if(!last||last.filename!==f.name)throw Error('Failed '+name+' '+field('alertText').textContent);
 assert.equal(last.modelId,'model3'); assert.equal(last.checkpointEpochs,42);
 assert.equal(last.sampleSha256,hash(bytes));
 assert.equal(spoken.length,count);
 const sentence=sentenceForResult(last.tokens);
 assert.equal(field('speechText').value,sentence.text);
 assert.deepEqual(field('glosses').children.map(n=>n.textContent),last.tokens);
 assert.equal(field('sentenceStatus').dataset.state,sentence.method);
 assert.equal(sentence.text,field('translatedText').textContent);
 const start=performance.now();
 for(let n=0;n<=sample.frames+1;n++){
   const cbs=[...animations.values()];animations.clear();
   for(const fn of cbs)fn(start+1000*n/(sample.fps||15));
   if(spoken.length>count) assert.equal(field('frameCounter').textContent,sample.frames+' / '+sample.frames);
 }
 assert.equal(field('frameCounter').textContent,sample.frames+' / '+sample.frames);
 const speech=spoken.slice(count).map(u=>u.text);
 assert.deepEqual(speech,canAutoRead(sentence)?[sentence.text]:[]);
 if(spoken.length>count) spoken.at(-1).onend?.();
 const row={id,filename:name,inferenceFilename:f.name,frames:sample.frames,fps:sample.fps,gloss:last.glossText,vi:sentence.text,review:sentence.requiresReview,route:sentence.method,rule:sentence.ruleId,simulatedSpeechAfterPlayback:speech,inferenceMs:Math.round(last.inferenceMs),sha256:last.sampleSha256};
 rows.push(row);
 await writeFile(path.join(out,id+'.json'),JSON.stringify(row,null,2));
 console.log(id,last.glossText,'=>',sentence.text,'review',sentence.requiresReview,'TTS',speech.length,'ms',row.inferenceMs,'RAM',ram());
 await sleep(50);
 guard();
}
const refs=JSON.parse(await readFile(path.join(samples,'MANIFEST.json'),'utf8')).records;
for(const row of rows){
 const r=refs.find(x=>x.id===row.id);
 assert.equal(r.split,'train');assert.equal(r.npz_sha256,row.sha256);assert.equal(row.frames,r.frames);
 row.reference=r.reference_sentence;row.glossReference=r.reference_glosses.join(' | ');
 row.glossMatch=row.gloss===row.glossReference;row.textMatch=row.vi===row.reference;
 row.demoReady=row.glossMatch&&row.textMatch&&row.route==='original'&&row.simulatedSpeechAfterPlayback[0]===row.reference;
}
const report={model:'M3',epoch:42,onnxSha256:model3.asset.sha256,split:'train',decoder:'greedy',host:'Node WASM using local site worker',ui:'simulated DOM, replay clock and speech output',audioVerified:false,minimumAvailableMiB:minimum,rows};
await writeFile(path.join(out,'M3_36.json'),JSON.stringify(report,null,2));
console.log('DONE',rows.filter(r=>r.glossMatch).length,rows.filter(r=>r.textMatch).length,'ready',rows.filter(r=>r.demoReady).length,'min MiB',minimum);
process.exit(0);
