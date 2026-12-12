/** App wiring fixtures; real conversion/speech controller, no inference or audible QA claim. */
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';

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
async function mount(tag,{tokens=['TÔI','HỌC SINH'],defer=false,voices=true,frames=3,fps=30,indices=null}={}){
  const html=await readFile(new URL('../dist/index.html',import.meta.url),'utf8');
  const nodes=new Map([...html.matchAll(/\bid="([^"]+)"/gu)].map(m=>[m[1],new Node()]));
  for(const id of ['autoRecognize','autoRead']){assert.ok(nodes.has(id),`Missing ${id}`);nodes.get(id).checked=true;}
  nodes.get('modelSelect').value='model3';nodes.get('checkpointKind').value='best';nodes.get('decoder').value='greedy';nodes.get('speechRate').value='1';
  nodes.get('skeleton').getBoundingClientRect=()=>({width:0});
  nodes.get('skeleton').getContext=()=>({clearRect(){}});
  const calls=[],spoken=[],pending=[],events={},documentEvents={},animations=new Map();let clock=0,nextAnimation=0;
  const model={id:'model3',alias:'M3',name:'fixture',detail:'',parameters:1,selectedEpoch:42,checkpointSha256:'a'.repeat(64),checkpoints:{best:{present:true}}};
  const engine={paused:false,getVoices:()=>voices?[{name:'An',voiceURI:'an',lang:'vi-VN',localService:true}]:[],addEventListener(){},removeEventListener(){},cancel(){},resume(){},speak:u=>spoken.push(u)};
  const saved=new Map(['document','window','speechSynthesis','SpeechSynthesisUtterance','setInterval','requestAnimationFrame','cancelAnimationFrame','performance','__demoTestApi'].map(k=>[k,Object.getOwnPropertyDescriptor(globalThis,k)]));
  Object.assign(globalThis,{document:{hidden:false,getElementById:id=>{assert.ok(nodes.has(id),`Unknown DOM ID ${id}`);return nodes.get(id);},createElement:()=>new Node(),querySelectorAll:()=>[],addEventListener:(k,v)=>documentEvents[k]=v},window:{addEventListener:(k,v)=>events[k]=v},speechSynthesis:engine,SpeechSynthesisUtterance:class{constructor(text){this.text=text;}},setInterval:()=>0,performance:{now:()=>clock},requestAnimationFrame:fn=>{animations.set(++nextAnimation,fn);return nextAnimation;},cancelAnimationFrame:id=>animations.delete(id)});
  globalThis.__demoTestApi={downloadMetrics(){},async siteApi(path,options={}){
    calls.push(path);
    if(path==='/system')return {vocabularySize:12205,splitRows:{train:22385,validation:2799}};
    if(path==='/models')return {items:[model]};
    if(path.startsWith('/samples/inspect')){const frameIndices=indices||Array.from({length:frames},(_,i)=>i);return {sample:{filename:options.body.name,frames,fps,validRatio:0,warnings:[]},preview:{frames:frameIndices.map(()=>[[0,0,0]]),frameIndices}};}
    if(path.startsWith('/predictions')){
      const result={modelId:'model3',decoder:'greedy',tokens,emptyPrediction:!tokens.length,inferenceMs:1,frames,historySaved:true};
      if(defer)return new Promise(resolve=>pending.push(()=>resolve(result)));
      return result;
    }
    throw new Error(`Unexpected API ${path}`);
  }};
  let js=await readFile(new URL('../dist/static/app.js',import.meta.url),'utf8');
  js=js.replace("import {siteApi, downloadMetrics} from './site-api.mjs';","const {siteApi,downloadMetrics}=globalThis.__demoTestApi;");
  for(const module of ['core','speech','sentence']){
    const url=JSON.stringify(new URL(`../dist/static/${module}.mjs`,import.meta.url).href);
    js=js.replace(new RegExp(`'\\./${module}\\.mjs(?:\\?[^']*)?'`,'u'),url);
  }
  await import(`data:text/javascript;base64,${Buffer.from(js+'\n//'+tag).toString('base64')}`);await settle();
  return {nodes,calls,spoken,pending,animations,documentEvents,async advance(ms){clock+=ms;const callbacks=[...animations.values()];animations.clear();for(const fn of callbacks)fn(clock);await settle();},async finishPlayback(){await this.advance(frames*1000/(fps||15)+1);},async choose(name='sample.npz'){nodes.get('sampleFile').files=[{name,size:100}];const p=nodes.get('sampleFile').dispatch('change');await settle();return defer?undefined:p;},restore(){for(const[k,v]of saved){if(v)Object.defineProperty(globalThis,k,v);else delete globalThis[k];}}};
}
test('inline Vietnamese preview stays in sync when the editor opens and the sample is cleared',async()=>{
  const ui=await mount('inline-result');
  const field=id=>ui.nodes.get(id);
  try{
    await ui.choose();
    assert.equal(field('translation').hidden,false);
    assert.equal(field('translatedText').textContent,'Tôi là học sinh.');
    assert.equal(field('predict').textContent,'Nhận diện lại');
    await field('createSentence').dispatch('click');
    assert.equal(field('speechPanel').open,true);
    assert.equal(field('sentenceText').textContent,field('translatedText').textContent);
    await field('clearFile').dispatch('click');
    assert.equal(field('translation').hidden,true);
    assert.equal(field('translatedText').textContent,'');
    assert.equal(field('predict').disabled,true);
    assert.equal(field('predict').textContent,'Nhận diện');
  }finally{ui.restore();}
});
test('review flag and missing voice are visible alongside the result',async()=>{
  const ui=await mount('review-note',{tokens:['Tôi','nghĩ','bạn','Dũng','thích'],voices:false});
  try{
    await ui.choose();
    await ui.finishPlayback();
    assert.match(ui.nodes.get('translationNote').textContent,/kiểm tra nghĩa/u);
    assert.match(ui.nodes.get('voiceInfo').textContent,/giọng Việt/u);
    assert.equal(ui.spoken.length,0);
  }finally{ui.restore();}
});
test('one file selection starts skeleton replay and reads only after replay ends',async()=>{
  const ui=await mount('one-action');try{
    await ui.choose();
    assert.equal(ui.calls.filter(p=>p.startsWith('/predictions')).length,1);
    assert.deepEqual(ui.nodes.get('glosses').children.map(n=>n.textContent),['TÔI','HỌC SINH']);
    assert.equal(ui.nodes.get('sentenceText').textContent,'Tôi là học sinh.');
    assert.equal(ui.nodes.get('speechText').value,'Tôi là học sinh.');
    assert.equal(ui.spoken.length,0);assert.equal(ui.nodes.get('playPause').attributes['aria-label'],'Dừng skeleton');
    await ui.advance(30);assert.equal(ui.spoken.length,0);
    await ui.finishPlayback();
    assert.deepEqual(ui.spoken.map(u=>u.text),['Tôi là học sinh.']);
  }finally{ui.restore();}
});
test('reordered prediction reaches automatic TTS while visible gloss stays unchanged',async()=>{
  const tokens=['tôi','mua','thịt','một ít','muốn'];
  const ui=await mount('general-word-order',{tokens});try{
    await ui.choose();
    assert.deepEqual(ui.nodes.get('glosses').children.map(n=>n.textContent),tokens);
    assert.equal(ui.nodes.get('sentenceOriginal').textContent,tokens.join(' | '));
    assert.equal(ui.nodes.get('sentenceText').textContent,'Tôi muốn mua một ít thịt.');
    assert.equal(ui.spoken.length,0);await ui.finishPlayback();
    assert.deepEqual(ui.spoken.map(u=>u.text),['Tôi muốn mua một ít thịt.']);
    assert.equal(ui.calls.filter(p=>p.startsWith('/predictions')).length,1);
  }finally{ui.restore();}
});
test('ambiguous prediction is shown for review and is not spoken automatically',async()=>{
  const tokens=['Tôi','nghĩ','bạn','Dũng','thích'];
  const ui=await mount('ambiguous-review',{tokens});try{
    await ui.choose();await ui.finishPlayback();assert.deepEqual(ui.nodes.get('glosses').children.map(n=>n.textContent),tokens);
    assert.equal(ui.nodes.get('sentenceStatus').dataset.state,'joined');assert.equal(ui.spoken.length,0);
    assert.match(ui.nodes.get('sentenceStatus').textContent,/kiểm tra|sửa/u);
    await ui.nodes.get('speechRead').dispatch('click');assert.equal(ui.spoken.length,1);
  }finally{ui.restore();}
});
test('empty predictions clear the old sentence and never speak an invented sentence',async()=>{
  const ui=await mount('empty',{tokens:[]});try{await ui.choose();assert.equal(ui.spoken.length,0);assert.equal(ui.nodes.get('sentenceText').textContent,'');assert.equal(ui.nodes.get('speechText').value,'');}finally{ui.restore();}
});
test('manual controls remain available when automatic inference or audio is disabled',async()=>{
  const ui=await mount('manual');try{ui.nodes.get('autoRecognize').checked=false;ui.nodes.get('autoRead').checked=false;await ui.choose();assert.equal(ui.calls.filter(p=>p.startsWith('/predictions')).length,0);await ui.nodes.get('predict').dispatch('click');assert.equal(ui.spoken.length,0);assert.equal(ui.nodes.get('speechText').value,'Tôi là học sinh.');await ui.nodes.get('speechRead').dispatch('click');assert.equal(ui.spoken.length,1);}finally{ui.restore();}
});
test('a replaced file cannot publish or speak a stale pending prediction',async()=>{
  const ui=await mount('replace',{defer:true});try{await ui.choose('old.npz');await ui.choose('new.npz');assert.equal(ui.pending.length,2);ui.pending[0]();await settle();assert.equal(ui.spoken.length,0);ui.pending[1]();await settle();assert.equal(ui.spoken.length,0);await ui.finishPlayback();assert.equal(ui.spoken.length,1);assert.equal(ui.nodes.get('fileName').textContent,'new.npz');}finally{ui.restore();}
});
test('missing local Vietnamese voice still presents gloss and the generated sentence',async()=>{
  const ui=await mount('no-voice',{voices:false});try{await ui.choose();await ui.finishPlayback();assert.equal(ui.spoken.length,0);assert.equal(ui.nodes.get('speechText').value,'Tôi là học sinh.');assert.match(ui.nodes.get('speechStatus').textContent,/giọng Việt|Giọng Việt/u);}finally{ui.restore();}
});
test('invalid input never starts inference',async()=>{
  const ui=await mount('invalid');try{await ui.choose('video.mp4');assert.equal(ui.calls.filter(p=>p.startsWith('/predictions')).length,0);assert.equal(ui.spoken.length,0);}finally{ui.restore();}
});
test('blocked automatic audio preserves the result and enables a one-click read retry',async()=>{
  const ui=await mount('blocked-audio');try{await ui.choose();await ui.finishPlayback();ui.spoken[0].onerror({error:'not-allowed'});assert.match(ui.nodes.get('speechStatus').textContent,/chặn âm thanh/u);assert.equal(ui.nodes.get('speechRead').disabled,false);assert.equal(ui.nodes.get('speechText').value,'Tôi là học sinh.');await ui.nodes.get('speechRead').dispatch('click');assert.equal(ui.spoken.length,2);assert.equal(ui.calls.filter(p=>p.startsWith('/predictions')).length,1);}finally{ui.restore();}
});

test('replay finishing first waits for the current inference result',async()=>{
  const ui=await mount('inference-later',{defer:true});try{await ui.choose();await ui.finishPlayback();assert.equal(ui.spoken.length,0);ui.pending[0]();await settle();assert.equal(ui.spoken.length,1);}finally{ui.restore();}
});
test('pausing skeleton replay postpones automatic speech until playback resumes and finishes',async()=>{
  const ui=await mount('pause-resume');try{await ui.choose();await ui.advance(35);await ui.nodes.get('playPause').dispatch('click');await ui.advance(5000);assert.equal(ui.spoken.length,0);await ui.nodes.get('playPause').dispatch('click');await ui.finishPlayback();assert.equal(ui.spoken.length,1);}finally{ui.restore();}
});
test('seeking to the last frame does not count as a completed replay',async()=>{
  const ui=await mount('seek-end');try{await ui.choose();ui.nodes.get('frameSlider').value='2';await ui.nodes.get('frameSlider').dispatch('input');await ui.advance(5000);assert.equal(ui.spoken.length,0);await ui.nodes.get('playPause').dispatch('click');await ui.advance(10);assert.equal(ui.spoken.length,0);await ui.finishPlayback();assert.equal(ui.spoken.length,1);}finally{ui.restore();}
});
test('turning off automatic reading cancels the queued utterance',async()=>{
  const ui=await mount('cancel-read');try{await ui.choose();ui.nodes.get('autoRead').checked=false;await ui.nodes.get('autoRead').dispatch('change');await ui.finishPlayback();assert.equal(ui.spoken.length,0);}finally{ui.restore();}
});
test('editing speech text cancels an automatic reading queued for the prediction',async()=>{
  const ui=await mount('edit-read');try{await ui.choose();ui.nodes.get('speechText').value='Nội dung tự sửa.';await ui.nodes.get('speechText').dispatch('input');await ui.finishPlayback();assert.equal(ui.spoken.length,0);await ui.nodes.get('speechRead').dispatch('click');assert.equal(ui.spoken[0].text,'Nội dung tự sửa.');}finally{ui.restore();}
});
test('clearing the file cancels replay and any queued automatic reading',async()=>{
  const ui=await mount('clear-replay');try{await ui.choose();await ui.nodes.get('clearFile').dispatch('click');await ui.finishPlayback();assert.equal(ui.spoken.length,0);assert.equal(ui.animations.size,0);}finally{ui.restore();}
});
test('a canceled animation callback cannot finish a new file prematurely',async()=>{
  const ui=await mount('stale-replay');try{await ui.choose('old.npz');const stale=[...ui.animations.values()][0];assert.ok(stale);await ui.choose('new.npz');stale(5000);assert.equal(ui.spoken.length,0);await ui.finishPlayback();assert.equal(ui.spoken.length,1);}finally{ui.restore();}
});
test('replaying the same skeleton does not repeat automatic speech',async()=>{
  const ui=await mount('read-once');try{await ui.choose();await ui.finishPlayback();assert.equal(ui.spoken.length,1);await ui.nodes.get('playPause').dispatch('click');await ui.finishPlayback();assert.equal(ui.spoken.length,1);}finally{ui.restore();}
});
test('source frame indices and the 15 FPS fallback determine replay duration',async()=>{
  const ui=await mount('sparse-preview',{frames:10,fps:null,indices:[0,4,9]});try{await ui.choose();await ui.advance(300);assert.equal(ui.spoken.length,0);assert.equal(ui.nodes.get('frameCounter').textContent,'5 / 10');await ui.finishPlayback();assert.equal(ui.nodes.get('frameCounter').textContent,'10 / 10');assert.equal(ui.spoken.length,1);}finally{ui.restore();}
});
test('single-frame input still waits for its replay completion callback',async()=>{
  const ui=await mount('one-frame',{frames:1});try{await ui.choose();assert.equal(ui.spoken.length,0);await ui.finishPlayback();assert.equal(ui.spoken.length,1);}finally{ui.restore();}
});
test('hiding the document pauses replay and prevents background speech',async()=>{
  const ui=await mount('hide-replay');try{await ui.choose();document.hidden=true;ui.documentEvents.visibilitychange();await ui.finishPlayback();assert.equal(ui.spoken.length,0);document.hidden=false;await ui.nodes.get('playPause').dispatch('click');await ui.finishPlayback();assert.equal(ui.spoken.length,1);}finally{ui.restore();}
});

for(const [tokens,text] of [
 [['Bạn','đọc','gì?'],'Bạn đọc gì?'],
 [['bà','tôi','xoài','ăn','thích'],'Bà tôi thích ăn xoài.'],
 [['tôi','phòng 215','ở'],'Tôi ở phòng 215.'],
])test(`new sentence family still waits for replay before TTS: ${tokens.join('|')}`,async()=>{
 const ui=await mount('v4-'+tokens.join('|'),{tokens});try{
  await ui.choose();assert.equal(ui.spoken.length,0);assert.equal(ui.nodes.get('sentenceText').textContent,text);
  assert.deepEqual(ui.nodes.get('glosses').children.map(n=>n.textContent),tokens);
  await ui.finishPlayback();assert.deepEqual(ui.spoken.map(x=>x.text),[text]);
 }finally{ui.restore();}
});
