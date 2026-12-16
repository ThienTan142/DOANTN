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
  if(channels!==4)fail('Hãy chọn tọa độ gốc 137 × 4. Tệp đã chuẩn hóa 7 kênh không phù hợp với ModelV1.');
  const raw=Float32Array.from(value.data);
  for(let i=0;i<raw.length;i+=4){
    for(let j=0;j<4;j++)if(!Number.isFinite(raw[i+j])||Math.abs(raw[i+j])>10000)fail('Tọa độ không hợp lệ.');
    if(raw[i+3]<0||raw[i+3]>1)fail('Độ tin cậy cần nằm trong khoảng từ 0 đến 1.');
    if(raw[i+3]===0)raw.fill(0,i,i+4);
  }
  return {raw,fps:fps||25};
}
