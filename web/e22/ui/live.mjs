import {fromIds,lookup} from './match.mjs?epoch=22';
let lastResult=null;
import {withoutDictionary,proposeRepair} from './sentence.mjs?epoch=22';
const $=id=>document.getElementById(id);
const drawing=$('skeleton'),ctx=drawing.getContext('2d'),v=$('video');
const note='Chỉ câu khớp chính xác và đã duyệt mới được tự đọc. Bạn có thể chọn và chỉnh sửa gợi ý trước khi đọc.';
let mode='file',current=null,tracker=null,map=null;
const state=(s,bad=false)=>{$('state').textContent=s;$('state').parentNode.classList.toggle('error',bad)};
const quiet=()=>{window.speechSynthesis?.cancel();$('mute').disabled=true};
function read(){
  quiet();
  const synth=window.speechSynthesis,voice=synth?.getVoices().find(x=>x.localService&&/^vi(-|$)/i.test(x.lang));
  if(!voice){state('Máy chưa có giọng Việt ngoại tuyến.',true);return}
  const u=new SpeechSynthesisUtterance($('sentence').value.trim());
  u.lang='vi-VN';u.voice=voice;u.onend=()=>{$('mute').disabled=true};
  u.onerror=()=>{state('Chưa phát được giọng Việt.',true);$('mute').disabled=true};
  $('mute').disabled=false;synth.speak(u);
}
window.speechSynthesis?.getVoices();
$('speak').onclick=read;$('mute').onclick=quiet;
$('sentence').oninput=()=>{$('speak').disabled=!$('sentence').value.trim()||!!current};
function close(a){
  if(!a)return;
  a.media?.getTracks().forEach(t=>t.stop());a.stream?.release();a.cancel?.();
  if(a===current){current=null;v.srcObject=null;v.hidden=true;$('start').disabled=false;$('end').disabled=true;$('sentence').disabled=false}
}
function reset(next=mode){
  close(current);quiet();mode=next;lastResult=null;
  $('matchState').hidden=true;
  const camera=mode==='cam';
  $('fileIcon').hidden=camera;$('camIcon').toggleAttribute('hidden',!camera);
  $('cam').setAttribute('aria-pressed',camera);$('kp').setAttribute('aria-pressed',!camera);
  $('stage').classList.toggle('camera',camera);$('stage').style.removeProperty('aspect-ratio');
  $('start').textContent=camera?'Bật camera':'Chọn tệp';
  $('hint').textContent=camera?'Camera đang tắt':'Chọn một chuỗi điểm mốc';
  $('guide').textContent=camera?'Đặt mặt, hai vai và hai bàn tay trong khung hình.':'NPY hoặc NPZ • Tối đa 1.200 khung hình';
  $('privacy').textContent=camera?'Video chỉ xử lý trong trình duyệt. Nhấn Kết thúc câu khi ký xong.':'Nhận tọa độ gốc 137 × 4 hoặc NPZ có đủ 553 điểm. Chỉ dùng tệp demo, train hoặc validation.';
  $('placeholder').hidden=false;$('words').textContent='Ký hiệu sẽ xuất hiện tại đây.';
  $('choices').replaceChildren();$('sentence').value='';$('speak').disabled=true;$('notice').textContent=note;
  $('badge').textContent='Chờ đầu vào';$('count').textContent='0 khung hình';$('hand').textContent='Tay —';$('fps').textContent='FPS —';
  ctx.clearRect(0,0,drawing.width,drawing.height);state('Sẵn sàng nhận đầu vào');
}
$('cam').onclick=()=>reset('cam');$('kp').onclick=()=>reset('kp');$('reset').onclick=()=>reset();
$('end').onclick=()=>{if(current){current.done=true;$('end').disabled=true}};
$('start').onclick=()=>mode==='cam'?begin():$('file').click();
$('file').onchange=()=>{const f=$('file').files[0];$('file').value='';if(f)begin(f)};
window.addEventListener('pagehide',()=>close(current));
document.addEventListener('visibilitychange',()=>{if(document.hidden&&current&&mode==='cam')reset()});
const bones=[[43,44,46,48],[43,45,47],[42,43],[42,44]];
for (const base of [0,21])for (const j of [1,5,9,13,17]) bones.push([base,...[0,1,2,3].map(k=>base+j+k)]);
function draw(x,number,fps){
  const w=drawing.width,h=drawing.height;ctx.clearRect(0,0,w,h);
  const pt=i=>[x[4*i]*w,x[4*i+1]*h],valid=i=>x[4*i+3]>0;
  ctx.lineWidth=3;
  for(const path of bones){
    ctx.strokeStyle=path[0]===0?'#4adebf':path[0]===21?'#ffb56d':'#83bff4';
    ctx.beginPath();for(const [j,i] of path.entries())if(valid(i)){
      if(j&&valid(path[j-1]))ctx.lineTo(...pt(i));else ctx.moveTo(...pt(i));
    }ctx.stroke();
  }
  for(let i=0;i<137;i++)if(valid(i)){
    ctx.fillStyle=i<21?'#84ffe7':i<42?'#ffcd86':i<55?'#c2e4ff':'#cce6e8';
    ctx.beginPath();ctx.arc(...pt(i),i>=55?1.5:3,0,2*Math.PI);ctx.fill();
  }
  $('hand').textContent='Tay '+[0,21].filter(valid).length+'/2';
  $('count').textContent=number+' khung hình';$('fps').textContent=(mode==='file'?'Xử lý ':'FPS ')+fps.toFixed(1)+(mode==='file'?' khung/s':'');
}
function landmarks(res){
  const x=new Float32Array(548);let i=0;
  for(const [key,src] of [['left_hand','leftHand'],['right_hand','rightHand'],['body','pose'],['face','face']]){
    const points=res[src+'Landmarks']?.[0]||[];
    for(const idx of map[key]){
      const p=points[idx],c=key==='body'?(p?.visibility??1):1;
      if(p&&c>0&&[p.x,p.y,p.z,c].every(Number.isFinite))x.set([p.x,p.y,p.z,Math.min(c,1)],4*i);
      i++;
    }
  }return x;
}
function show(r){
  $('words').replaceChildren();
  for(const word of r.words){const t=document.createElement('span');t.textContent=word;$('words').append(t)}
  if(!r.words.length)$('words').textContent=r.final?'Không nhận được gloss.':'Đang chờ ký hiệu hoàn chỉnh…';
}
import {parseKeypointFile} from '../static/data.mjs';
import {createModel,Stream,joinParts,sha256} from './stream.mjs?epoch=22';
let loading,dict=null;
const assets=async url=>{const r=await fetch(url);if(!r.ok)throw Error('Không tải được tài nguyên. Hãy thử tải lại trang.');return r};
async function verifiedJSON(url,expected){
 const bytes=await (await assets(url)).arrayBuffer();
 if(await sha256(bytes)!==expected)throw Error('Sai mã kiểm tra dữ liệu E22. Hãy tải lại trang.');
 return JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(bytes));
}
let catalog;
function loadCatalog(){
 if(!catalog) catalog=(async()=>{
  const meta=await verifiedJSON('/ui/direct22.json','ac2572ffc851b295f4013f67819bdc2ab955e59a8a0e1cb61009248a08422ea5');
  const rows=await verifiedJSON('/ui/sentences22.json',meta.table);
  dict=fromIds(rows,meta.vocab);
  $('dictState').textContent='Đã nạp 9.222 nhóm câu tiếng Việt · 6.747 nhóm đã duyệt';
  return meta;
 })().catch(e=>{catalog=null;$('dictState').textContent='Chưa tải được bảng câu E22. Chọn tệp để thử lại.';throw e});
 return catalog;
}
loadCatalog().catch(()=>{});
async function load(){
 const [meta,first,second,mapping]=await Promise.all([loadCatalog(),assets('/ui/e22-0.bin'),assets('/ui/e22-1.bin'),assets('/ui/mapping.json')]);
 map=await mapping.json();
 const bytes=joinParts(new Uint8Array(await first.arrayBuffer()),new Uint8Array(await second.arrayBuffer()));
 return {net:await createModel(bytes,meta),vocab:meta.vocab};
}
$('placeholder').onclick=()=>{if(!current)$('start').click()};
function exchange(a,msg){
 if(msg==='end'){
  const r=a.stream.result(true);
  r.vocab=a.stream.decoder.vocab;
  return r;
 }
 return a.stream.push(msg.slice());
}
async function begin(file){
  reset();const a=current={};$('start').disabled=true;$('sentence').disabled=true;
  const active=()=>current===a;
  try{
    let raw,fps=30;
    state('Đang nạp DirectGloss E22…');
    const {net,vocab}=await (loading??=load().catch(e=>{loading=null;throw e}));
    if(!active())return;
    if(file){
      state('Đang kiểm tra tệp…');
      ({raw,fps}=await parseKeypointFile(file,map));
    }
    if(!active())return;
    a.stream=new Stream(net,vocab);
    if(!file){
      state('Đang chuẩn bị camera…');
      if(!tracker){

        const {FilesetResolver,HolisticLandmarker}=await import('/vision/vision_bundle.mjs');
        tracker=await HolisticLandmarker.createFromOptions(await FilesetResolver.forVisionTasks('/vision/wasm'),{baseOptions:{modelAssetPath:'/vision/holistic.task',delegate:'CPU'},runningMode:'VIDEO'});
      }
      if(!active())return;
      a.media=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:640},height:{ideal:480},frameRate:{ideal:30}},audio:false});
      if(!active()){close(a);return}
      v.srcObject=a.media;v.hidden=false;await v.play();
      a.media.getVideoTracks()[0].onended=()=>{if(active())a.done=true};
      $('stage').style.aspectRatio=v.videoWidth+'/'+v.videoHeight;
    }
    if(!active())return;
    $('placeholder').hidden=true;$('end').disabled=!!file;
    state(file?'Đang nhận diện từ tệp':'Đang nhận diện từ camera');
    $('badge').textContent=file?file.name:'Trực tiếp';
    let frames=0,buf=new Float32Array(548*15),t0=performance.now(),last=-1;
    if(file){
      // Schedule by source time. Delayed paints can skip a drawing, never an inference frame.
      const total=raw.length/548;
      let sent=0;
      while(active()&&frames<total){
        await new Promise(requestAnimationFrame);
        if(!active())return;
        const elapsed=performance.now()-t0;
        const due=Math.min(total,1+Math.floor(elapsed*fps/1000),frames+15);
        if(due<=frames)continue;
        frames=due;
        draw(raw.subarray((frames-1)*548,frames*548),frames,frames*1000/(elapsed+1000/fps));
        while(sent+15<=frames){
          const r=await exchange(a,raw.subarray(sent*548,(sent+15)*548));
          if(!active())return;
          sent+=15;show(r);
        }
      }
      if(!active())return;
      if(sent<total)buf.set(raw.subarray(sent*548));
      // Let the browser present the final pose before dispatching any speech.
      await new Promise(requestAnimationFrame);
    }else{
      while(active()&&!a.done&&frames<1200){
        await new Promise(requestAnimationFrame);
        if(!active()||a.done)break;
        if(v.currentTime===last||v.readyState<2)continue;
        last=v.currentTime;
        const t=performance.now(),x=landmarks(tracker.detectForVideo(v,t));
        buf.set(x,(frames%15)*548);frames++;
        draw(x,frames,frames*1000/Math.max(1,t-t0+1000/fps));
        if(frames%15===0){const r=await exchange(a,buf);if(!active())return;show(r)}
      }
    }
    if(!active())return;
    a.media?.getTracks().forEach(t=>t.stop());
    if(frames%15)await exchange(a,buf.slice(0,(frames%15)*548));
    if(!active())return;
    if(a.stream.frames!==frames)throw Error('Số khung đã nhận diện chưa khớp với đầu vào.');
    const r=await exchange(a,'end');if(!active())return;
    show(r);close(a);
    $('badge').textContent=file?file.name:'Đã tắt camera';
    state(r.hands?'Đã kết thúc câu':'Chưa thấy bàn tay',!r.hands);
    lastResult=r;present(r,true);
  }catch(e){if(active()){close(a);state(e.name==='NotAllowedError'?'Quyền camera bị từ chối. Bạn có thể chọn tệp keypoint.':e.name==='NotFoundError'?'Không tìm thấy camera.':e.message||'Trình duyệt chưa chạy được mô hình. Hãy tải lại trang.',true);$('badge').textContent='Đã dừng';$('notice').textContent='Bạn có thể chọn lại nguồn hoặc thử lại.'}}
  finally{if(!file&&tracker&&!current){tracker.close();tracker=null}}
}
function present(r,allowAuto){
  const result=lookup(dict,r.words,r.vocab);
  const {status,choices}=result;
  const badge=$('matchState'),panel=$('choices'),field=$('sentence'),msg=$('notice');
  const setText=text=>{field.value=text;$('speak').disabled=!text.trim()};
  panel.replaceChildren();setText('');
  badge.hidden=false;
  badge.dataset.kind=status;
  badge.textContent=({
    approved:'Khớp chính xác · Đã duyệt',review:'Khớp chính xác · Cần kiểm tra',
    suggested:'Gợi ý gần đúng · Chờ xác nhận',ambiguous:'Khớp nhiều câu · Cần lựa chọn',
    invalid:'Chưa đủ gloss hợp lệ',unavailable:'Chưa nạp bảng câu',unmatched:'Chưa có gợi ý phù hợp'
  })[status];
  // Preserve verified lookup priority. All additional repairs need a user action.
  const repair=['unavailable','unmatched','invalid'].includes(status) && proposeRepair(r.words,r.vocab);
  if(repair){
    badge.dataset.kind='repair';
    {
      badge.textContent='Gợi ý theo quy tắc · Cần xác nhận';
      const confirm=document.createElement('button'),text=document.createElement('strong'),reason=document.createElement('em');
      confirm.type='button';confirm.setAttribute('aria-pressed','false');
      text.textContent=repair.text;reason.textContent=repair.reason;
      confirm.append(text,reason);panel.append(confirm);
      msg.textContent='Chọn gợi ý nếu đúng ý bạn. Bạn có thể chỉnh lại câu trước khi đọc.';
      confirm.onclick=()=>{
        quiet();confirm.setAttribute('aria-pressed','true');
        setText(repair.text);badge.textContent='Đã chọn gợi ý · Chưa đối chiếu với câu gốc';
        msg.textContent='Kiểm tra lại nội dung rồi bấm “Đọc tiếng Việt”.';
      };
    }
    return;
  }
  if(status==='invalid'){
    msg.textContent='Không thể đối chiếu chuỗi này. Bạn có thể tự nhập câu để đọc.';return;
  }
  if(status==='suggested'||status==='ambiguous'){
    const options=result.suggestions||choices.map(text=>({text}));
    msg.textContent='Chọn câu đúng ý bạn, kiểm tra nội dung rồi bấm “Đọc tiếng Việt”.';
    for(const opt of options){
      const button=document.createElement('button');
      button.type='button';button.setAttribute('aria-pressed','false');
      const label=document.createElement('strong');label.textContent=opt.text;button.append(label);
      const flags=[];

      if(opt.numberChange)flags.push('Kiểm tra lại số');
      if(opt.words){
        const detail=document.createElement('span');
        detail.textContent='Gloss gốc · '+opt.words.join(' | ');
        button.append(detail);
      }
      if(flags.length){
        const warning=document.createElement('em');warning.textContent=flags.join(' · ');button.append(warning);
      }
      button.onclick=()=>{
        quiet();
        for(const other of panel.children)other.setAttribute('aria-pressed',String(other===button));
        setText(opt.text);
        badge.textContent=status==='suggested'?'Đã chọn gợi ý gần đúng':'Đã chọn câu gốc';
        msg.textContent=(flags.length?flags.join(' · ')+'. ':'')+'Kiểm tra câu đã chọn rồi bấm “Đọc tiếng Việt”.';
      };
      panel.append(button);
    }
    return;
  }
  if(choices.length===1){
    setText(choices[0]);
    msg.textContent=result.auto?'Đã đối chiếu toàn bộ gloss với câu tiếng Việt gốc.':'Hãy kiểm tra nghĩa trước khi đọc câu này.';
    if(allowAuto && result.auto && $('auto').checked)read();
    return;
  }
  const numericGap=r.words.filter(w=>/^\d+[.,]?$/u.test(w)).length>=2;
  if(r.words.length>256||r.words.join(' | ').length>2000){msg.textContent='Chuỗi quá dài để ghép câu. Hãy thử câu ngắn hơn.';return}
  const fallback=withoutDictionary(r.words);
  if(fallback.text){
    setText(fallback.text);
    badge.textContent='Gợi ý theo quy tắc · Chưa khớp câu gốc';
    msg.textContent='Kiểm tra câu trước khi đọc. ViSign không tự đọc gợi ý.';
  }else{
    badge.textContent='Chưa khớp câu gốc';
    msg.textContent=numericGap?'Chưa đủ thông tin để diễn giải các số. Hãy nhập câu hoặc thử lại.':'Hãy kiểm tra các gloss và nhập câu tiếng Việt hoặc thử ký lại.';
  }
}
reset();
