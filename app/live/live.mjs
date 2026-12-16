import {glossToVietnamese} from './sentence.mjs';
const $=id=>document.getElementById(id);
const drawing=$('skeleton'),ctx=drawing.getContext('2d'),v=$('video');
const note='Câu gợi ý được tạo sau khi kết thúc lượt nhận diện.';
let mode='cam',current=null,tracker=null,map=null;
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
  a.media?.getTracks().forEach(t=>t.stop());a.socket?.close();a.cancel?.();
  if(a===current){current=null;v.srcObject=null;v.hidden=true;$('start').disabled=false;$('end').disabled=true;$('sentence').disabled=false}
}
function reset(next=mode){
  close(current);quiet();mode=next;
  const camera=mode==='cam';
  $('cam').setAttribute('aria-pressed',camera);$('kp').setAttribute('aria-pressed',!camera);
  $('stage').classList.toggle('camera',camera);$('stage').style.removeProperty('aspect-ratio');
  $('start').textContent=camera?'Bật camera':'Chọn tệp';
  $('hint').textContent=camera?'Camera đang tắt':'Chọn một chuỗi điểm mốc';
  $('guide').textContent=camera?'Đặt mặt, hai vai và hai bàn tay trong khung hình.':'NPY hoặc NPZ • Tối đa 1.200 khung hình';
  $('privacy').textContent=camera?'Video chỉ xử lý trong trình duyệt. Máy chủ cục bộ nhận điểm mốc, không nhận hình ảnh.':'Nhận tọa độ gốc 137 × 4 hoặc NPZ có đủ 553 điểm. Chỉ dùng tệp demo, train hoặc validation.';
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
  $('count').textContent=number+' khung hình';$('fps').textContent='FPS '+fps.toFixed(1);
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
function exchange(a,msg){
 return new Promise((resolve,reject)=>{
   const s=a.socket;let timer;
   const fail=(e)=>{clearTimeout(timer);reject(new Error(e))};
   timer=setTimeout(()=>fail('Quá thời gian chờ phản hồi.'),60000);
   a.cancel=()=>fail('Đã hủy.');
   s.onclose=s.onerror=()=>fail('Đã ngắt kết nối máy chủ.');
   s.onmessage=e=>{clearTimeout(timer);const r=JSON.parse(e.data);if(r.error)fail(r.error);else resolve(r)};
   if(msg!==undefined)s.send(msg);
 });
}
async function begin(file){
  reset();const a=current={};$('start').disabled=true;$('sentence').disabled=true;
  const active=()=>current===a;
  try{
    let raw,fps=30;
    if(file){
      state('Đang kiểm tra tệp…');
      const r=await fetch('/file?name='+encodeURIComponent(file.name),{method:'POST',body:file});
      if(!r.ok)throw Error((await r.json()).error);
      raw=new Float32Array(await r.arrayBuffer());fps=+r.headers.get('X-FPS')||30;
    }
    if(!active())return;
    state('Đang nạp mô hình…');a.socket=new WebSocket('ws://'+location.host+'/stream');
    const init=await exchange(a);if(!active())return;
    if(!init.ready||init.model!=='model'||init.epoch!==22||init.target!=='direct_gloss'||init.classes!==9366||init.chunk!==15)
      throw Error('Sai phiên bản máy chủ. Cần model DirectGloss E22.');
    if(!file){
      state('Đang chuẩn bị camera…');
      if(!tracker){
        map=await (await fetch('/mapping')).json();
        const {FilesetResolver,HolisticLandmarker}=await import('/vision/vision_bundle.mjs');
        tracker=await HolisticLandmarker.createFromOptions(await FilesetResolver.forVisionTasks('/vision/wasm'),{baseOptions:{modelAssetPath:'/asset/holistic.task',delegate:'CPU'},runningMode:'VIDEO'});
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
    while(active()&&!a.done&&frames<(file?raw.length/548:1200)){
      await new Promise(requestAnimationFrame);if(!active()||a.done)break;
      const t=performance.now();
      if(file&&t-t0<frames*1000/fps)continue;
      if(!file&&(v.currentTime===last||v.readyState<2))continue;
      last=v.currentTime;
      const x=file?raw.subarray(frames*548,(frames+1)*548):landmarks(tracker.detectForVideo(v,t));
      buf.set(x,(frames%15)*548);frames++;
      draw(x,frames,frames*1000/Math.max(1,t-t0+1000/fps));
      if(frames%15===0){const r=await exchange(a,buf);if(!active())return;show(r)}
    }
    if(!active())return;
    a.media?.getTracks().forEach(t=>t.stop());
    if(frames%15)await exchange(a,buf.slice(0,(frames%15)*548));
    const r=await exchange(a,'end');if(!active())return;
    show(r);close(a);
    $('badge').textContent=file?file.name:'Đã tắt camera';
    state(r.hands?'Đã kết thúc câu':'Chưa thấy bàn tay',!r.hands);
    if(!r.words.length){
      $('notice').textContent='Chưa có chuỗi hợp lệ để tự đọc. Hãy kiểm tra lại hoặc nhập câu.';return;
    }
    const {status,choices}=r.sentence;
    if(status==='ambiguous'){
      $('notice').textContent='Có nhiều câu gốc cho cùng chuỗi gloss. Chọn câu phù hợp rồi bấm đọc.';
      for(const text of choices){
        const button=document.createElement('button');button.textContent=text;
        button.onclick=()=>{$('sentence').value=text;$('speak').disabled=false};
        $('choices').append(button);
      }
      return;
    }
    const exact=['approved','review'].includes(status)&&choices.length===1;
    const safe=exact&&status==='approved';
    const text=exact?choices[0]:glossToVietnamese(r.words).text;
    $('sentence').value=text;$('speak').disabled=!text;
    $('notice').textContent=safe?'Khớp toàn bộ gloss với một câu tiếng Việt gốc đã duyệt trong tập train.':
      exact?'Câu gốc khớp nhưng cần kiểm tra nghĩa trước khi đọc.':
      status==='unavailable'?'Thiếu bảng tra cứu. Chỉ hiển thị gợi ý, cần kiểm tra trước khi đọc.':
      'Không khớp trọn chuỗi gloss trong tập train. Hãy kiểm tra câu gợi ý trước khi đọc.';
    if($('auto').checked&&safe)read();
  }catch(e){if(active()){close(a);state(e.name==='NotAllowedError'?'Quyền camera bị từ chối. Bạn có thể chọn tệp keypoint.':e.name==='NotFoundError'?'Không tìm thấy camera.':e.message,true);$('badge').textContent='Đã dừng';$('notice').textContent='Bạn có thể chọn lại nguồn hoặc thử lại.'}}
  finally{if(!file&&tracker&&!current){tracker.close();tracker=null}}
}
reset();
