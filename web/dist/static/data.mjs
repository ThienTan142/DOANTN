import { unzipSync } from './vendor/fflate.mjs';

const F=Math.fround, LIMIT=64*1024*1024;
const fail=message=>{ throw new Error(message); };
export function parseNpy(input) {
  const b=input instanceof Uint8Array?input:new Uint8Array(input);
  if(b.length<10 || [147,78,85,77,80,89].some((v,i)=>b[i]!==v)) fail('Không phải tệp NPY.');
  const view=new DataView(b.buffer,b.byteOffset,b.byteLength),major=b[6];
  if(![1,2].includes(major)) fail('Chỉ hỗ trợ NPY v1/v2.');
  const start=major===1?10:12;
  if(b.length<start) fail('Header NPY thiếu dữ liệu.');
  const size=major===1?view.getUint16(8,true):view.getUint32(8,true);
  if(size>4096 || start+size>b.length) fail('Header NPY không hợp lệ.');
  const h=new TextDecoder('latin1').decode(b.subarray(start,start+size));
  const descr=/'descr'\s*:\s*'([^']+)'/u.exec(h)?.[1],shapeText=/'shape'\s*:\s*\(([^)]*)\)/u.exec(h)?.[1];
  if(!descr || shapeText===undefined || !/'fortran_order'\s*:\s*False/u.test(h)) fail('NPY cần dữ liệu C-contiguous, không dùng object arrays.');
  if(!/^[\d,\s]*$/u.test(shapeText)) fail('Shape NPY không hợp lệ.');
  const shape=shapeText.split(',').map(v=>v.trim()).filter(Boolean).map(Number);
  if(shape.length>3 || shape.some(v=>!Number.isSafeInteger(v)||v<0)) fail('Shape NPY vượt giới hạn.');
  const n=shape.reduce((a,v)=>a*v,1),dtype=/^([<|=])([fiuUS])(\d+)$/u.exec(descr);
  if(!dtype) fail('Dtype NPY không được hỗ trợ.');
  const kind=dtype[2],width=Number(dtype[3]),bytes=kind==='U'?width*4:width;
  if(!Number.isSafeInteger(n) || n*bytes>LIMIT || bytes>1024 || start+size+n*bytes!==b.length) fail('Kích thước NPY không khớp hoặc vượt giới hạn.');
  const offset=start+size;
  if(kind==='U' || kind==='S') {
    if(n!==1) fail('Chỉ nhận chuỗi metadata scalar.');
    let data='';for(let i=0;i<width;i++){const c=kind==='U'?view.getUint32(offset+i*4,true):view.getUint8(offset+i);if(c)data+=String.fromCodePoint(c);}
    return {shape,data,kind};
  }
  const data=new Float64Array(n);
  for(let i=0;i<n;i++) {
    const at=offset+i*bytes;
    if(kind==='f' && bytes===4) data[i]=view.getFloat32(at,true);
    else if(kind==='f' && bytes===8) data[i]=view.getFloat64(at,true);
    else if(kind==='i' && bytes===4) data[i]=view.getInt32(at,true);
    else if(kind==='i' && bytes===8) data[i]=Number(view.getBigInt64(at,true));
    else if(kind==='u' && bytes===4) data[i]=view.getUint32(at,true);
    else if(kind==='u' && bytes===1) data[i]=view.getUint8(at);
    else fail('Dtype số không được hỗ trợ.');
  }
  return {shape,data,kind};
}

const median=values=>{
  values.sort((a,b)=>a-b);const k=values.length>>1;
  return values.length%2?values[k]:F(F(values[k-1]+values[k])*.5);
};
export function normalizeRaw137(input,t) {
  const raw=Float32Array.from(input),valid=new Uint8Array(t*137),shoulder=new Uint8Array(t);
  for(let i=0;i<valid.length;i++){const k=i*4;valid[i]=Number.isFinite(raw[k])&&Number.isFinite(raw[k+1])&&Number.isFinite(raw[k+2])&&Number.isFinite(raw[k+3])&&raw[k+3]>0?1:0;}
  const centersX=[],centersY=[],widths=[],zs=[];
  for(let j=0;j<t;j++) {
    const a=(j*137+43)*4,b=(j*137+44)*4,dx=F(raw[a]-raw[b]),dy=F(raw[a+1]-raw[b+1]);
    const w=F(Math.sqrt(F(F(dx*dx)+F(dy*dy))));
    if(valid[j*137+43]&&valid[j*137+44]&&Number.isFinite(w)&&w>1e-4){shoulder[j]=1;centersX.push(F(F(raw[a]+raw[b])*.5));centersY.push(F(F(raw[a+1]+raw[b+1])*.5));widths.push(w);zs.push(F(F(raw[a+2]+raw[b+2])*.5));}
  }
  const cx=widths.length?median(centersX):.5,cy=widths.length?median(centersY):.5,scale=widths.length?median(widths):1,bodyFallback=zs.length?median(zs):0;
  const result=new Float32Array(t*137*7),parts=[[0,21],[21,42],[42,55],[55,137]];
  for(let part=0;part<parts.length;part++) {
    const [begin,end]=parts[part],anchors=[];
    if(part!==2)for(let j=0;j<t;j++)if(valid[j*137+begin])anchors.push(raw[(j*137+begin)*4+2]);
    const fallback=part===2?bodyFallback:anchors.length?median(anchors):0;
    for(let j=0;j<t;j++) {
      const a=(j*137+43)*4,b=(j*137+44)*4;
      const anchor=part===2?(shoulder[j]?F(F(raw[a+2]+raw[b+2])*.5):fallback):(valid[j*137+begin]?raw[(j*137+begin)*4+2]:fallback);
      for(let p=begin;p<end;p++) {
        const i=j*137+p,k=i*4,o=i*7;if(!valid[i])continue;
        result[o]=F(F(raw[k]-cx)/scale);result[o+1]=F(F(raw[k+1]-cy)/scale);result[o+2]=F(raw[k+2]-anchor);result[o+3]=Math.min(1,raw[k+3]);
        if(j>0&&valid[i-137])for(let c=0;c<3;c++)result[o+4+c]=F(result[o+c]-result[o-137*7+c]);
      }
    }
  }
  return result;
}

export function checkFeatures(f,t) {
  if(f.length!==t*137*7 || !f.every(Number.isFinite))fail('Features chứa giá trị không hữu hạn hoặc sai kích thước.');
  for(let j=0;j<t;j++)for(let p=0;p<137;p++){
    const k=(j*137+p)*7,c=f[k+3];if(c<0||c>1)fail('Confidence ngoài [0,1].');
    if(c===0&&[0,1,2].some(a=>Math.abs(f[k+a])>1e-6))fail('Tọa độ điểm thiếu phải bằng 0.');
    for(let a=0;a<3;a++){
      const expected=j>0&&c>0&&f[k-137*7+3]>0?F(f[k+a]-f[k-137*7+a]):0;
      if(Math.abs(f[k+4+a]-expected)>(j?1e-5+1e-4*Math.abs(expected):1e-6))fail('Motion không khớp chênh lệch frame có mask.');
    }
  }
}

export function greedyIds(logits,t,classes) {
  if(logits.length<t*classes)fail('Logits thiếu dữ liệu.');
  const result=[];let previous=-1;
  for(let j=0;j<t;j++) {
    let best=0;for(let c=0;c<classes;c++){const v=logits[j*classes+c];if(!Number.isFinite(v))fail('Model trả về giá trị không hữu hạn.');if(v>logits[j*classes+best])best=c;}
    if(best!==0&&best!==previous)result.push(best);previous=best;
  }
  return result;
}

export async function parseKeypointFile(file,mapping) {
  if(!file.size||file.size>24*1024*1024)fail('Tệp cần có dữ liệu và không vượt 24 MiB.');
  const bytes=new Uint8Array(await file.arrayBuffer());let arrays={},value,format,fps=null;
  if(file.name.toLowerCase().endsWith('.npz')) {
    let total=0,count=0;const names=new Set();
    const allowed=new Set(['features','compact','fps','split',...['left_hand','right_hand','pose','face'].flatMap(p=>[p+'_pts',p+'_conf'])].map(k=>k+'.npy'));
    const members=unzipSync(bytes,{filter:entry=>{
      total+=entry.originalSize;count++;
      if(count>12||total>LIMIT||names.has(entry.name)||!allowed.has(entry.name))fail('NPZ có member không hợp lệ hoặc vượt giới hạn.');
      names.add(entry.name);return true;
    }});
    for(const [name,b]of Object.entries(members))arrays[name.slice(0,-4)]=parseNpy(b);
    if(String(arrays.split?.data||'').toLowerCase()==='test')fail('Không xử lý mẫu được đánh dấu test.');
    if(arrays.fps){fps=arrays.fps.data[0];if(!Number.isFinite(fps)||fps<1||fps>240)fail('FPS không hợp lệ.');}
    const rawKeys=['left_hand','right_hand','pose','face'].flatMap(p=>[p+'_pts',p+'_conf']);
    const hasRaw=rawKeys.every(k=>arrays[k]);
    if(Number(Boolean(arrays.features))+Number(Boolean(arrays.compact))+Number(hasRaw)!==1)fail('NPZ cần đúng một dạng features, compact hoặc tám mảng raw.');
    if(arrays.features){value=arrays.features;format='features137';}
    else if(arrays.compact){value=arrays.compact;format='raw137';}
    else {
      if(!mapping)fail('Thiếu cấu hình 553→137.');
      const t=arrays.pose_pts.shape[0];
      if(!Number.isInteger(t)||t<1||t>1200)fail('Raw553 cần T từ 1–1200.');
      if(['left_hand','right_hand','body','face'].reduce((n,p)=>n+(mapping[p]?.length||0),0)!==137)fail('Mapping cần đúng 137 điểm.');
      const raw=new Float32Array(t*137*4);let offset=0;
      for(const [part,size]of [['left_hand',21],['right_hand',21],['body',33],['face',478]]){
        const source=part==='body'?'pose':part,a=arrays[source+'_pts'],c=arrays[source+'_conf'];
        if(a.shape.join(',')!==[t,size,3].join(',')||c.shape.join(',')!==[t,size].join(','))fail('Shape raw không khớp giữa các bộ phận.');
        if(mapping[part].some(i=>!Number.isInteger(i)||i<0||i>=size))fail('Chỉ số landmark không hợp lệ.');
        for(let j=0;j<t;j++)for(let i=0;i<mapping[part].length;i++){
          const at=j*size+mapping[part][i],out=(j*137+offset+i)*4;
          const xyz=Array.from(a.data.subarray(at*3,at*3+3),F),confidence=F(c.data[at]);
          if(xyz.every(Number.isFinite)&&Number.isFinite(confidence)&&confidence>0){raw.set(xyz,out);raw[out+3]=Math.min(1,confidence);}
        }
        offset+=mapping[part].length;
      }
      value={shape:[t,137,4],data:raw};format='raw553';
    }
  } else if(file.name.toLowerCase().endsWith('.npy'))value=parseNpy(bytes);
  else fail('Chọn tệp .npy hoặc .npz.');
  const [t,points,channels]=value.shape;
  if(value.shape.length!==3||!Number.isInteger(t)||t<1||t>1200||points!==137||![4,7].includes(channels)||typeof value.data==='string')fail('Cần [T,137,4], [T,137,7] hoặc NPZ tám mảng Raw553, với T từ 1–1200.');
  const features=channels===4?normalizeRaw137(value.data,t):Float32Array.from(value.data);
  checkFeatures(features,t);format ||= channels===4?'raw137':'features137';
  const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),v=>v.toString(16).padStart(2,'0')).join('');
  const n=Math.min(180,t),frameIndices=Array.from({length:n},(_,i)=>n===1?0:Math.floor(i*(t-1)/(n-1)));
  const preview=frameIndices.map(j=>Array.from({length:137},(_,p)=>{const k=(j*137+p)*7;return features[k+3]>0?[features[k],features[k+1],features[k+3]]:[0,0,0];}));
  const coverage={};for(const [part,a,b]of [['left_hand',0,21],['right_hand',21,42],['body',42,55],['face',55,137]]){
    let count=0;for(let j=0;j<t;j++)for(let p=a;p<b;p++)if(features[(j*137+p)*7+3]>0)count++;
    coverage[part]=count/(t*(b-a));
  }
  let observed=0;for(let i=3;i<features.length;i+=7)if(features[i]>0)observed++;
  return {features,summary:{filename:file.name,sha256:hash,format,sourceSplit:String(arrays.split?.data||'demo'),frames:t,landmarks:137,channels:7,fps,validRatio:observed/(t*137),partCoverage:coverage,warnings:coverage.left_hand+coverage.right_hand<.8?['Tỷ lệ điểm tay thấp; cần kiểm tra mẫu.']:[]},preview:{frameIndices,frames:preview}};
}
