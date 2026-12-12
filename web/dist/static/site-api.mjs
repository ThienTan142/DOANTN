import {parseKeypointFile} from './data.mjs';
import {fetchVerified,idToGloss} from './site-runtime.mjs';
const HISTORY='doantn.sites.v1.history', METRICS='doantn.sites.v1.metrics';
let metadata,training,vocabulary,worker,active=false,inspection;
function read(key,fallback){try{return JSON.parse(localStorage.getItem(key))??fallback;}catch{return fallback;}}
function write(key,value){try{localStorage.setItem(key,JSON.stringify(value));return true;}catch{return false;}}
async function config(){return metadata ||= fetch('/model-manifest.json',{credentials:'same-origin'}).then(r=>{if(!r.ok)throw new Error('Không tải được danh mục model.');return r.json();}).catch(e=>{metadata=null;throw e;});}
async function getTraining(){
  if(!training){const c=await config();training=JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(await fetchVerified(c.training.url,c.training)));}
  const overrides=read(METRICS,{});
  return {models:training.models.map(m=>overrides[m.modelId]||m),liveKaggle:false,testLocked:true,maxTotalEpochs:50};
}
export const METRIC_COLUMNS=['epoch','train_loss','train_wer','val_wer','val_ctc_loss_valid_only','lr','seconds','peak_gpu_mib'];
export function parseMetrics(text){
  const lines=text.replace(/^\uFEFF/u,'').trim().split(/\r?\n/u),head=lines.shift().split(',');
  if(head.length!==8||new Set(head).size!==8||!METRIC_COLUMNS.every(c=>head.includes(c)))throw new Error('CSV cần đúng tám cột history.csv.');
  const seen=new Set(),rows=lines.map(line=>{
    const values=line.split(',');if(values.length!==8)throw new Error('CSV sai số cột.');
    const row=Object.fromEntries(head.map((k,i)=>[k,values[i].trim()===''&&k==='val_ctc_loss_valid_only'?null:/^(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/iu.test(values[i].trim())?Number(values[i]):NaN]));
    if(!Number.isInteger(row.epoch)||row.epoch<1||row.epoch>50||seen.has(row.epoch)||Object.values(row).some(n=>n!==null&&(!Number.isFinite(n)||n<0)))throw new Error('CSV cần epoch duy nhất 1–50 và số hữu hạn không âm.');
    seen.add(row.epoch);return row;
  });
  if(!rows.length||rows.length>50)throw new Error('CSV cần 1–50 epoch.');
  return rows.sort((a,b)=>a.epoch-b.epoch);
}
export async function downloadMetrics(modelId){
  const snapshot=(await getTraining()).models.find(m=>m.modelId===modelId);
  const csv=[METRIC_COLUMNS.join(','),...snapshot.rows.map(r=>METRIC_COLUMNS.map(k=>r[k]??'').join(','))].join('\r\n');
  const url=URL.createObjectURL(new Blob(['\uFEFF',csv],{type:'text/csv;charset=utf-8'}));
  const a=document.createElement('a');a.href=url;a.download=`${modelId}-history50.csv`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
async function inspect(file){
  if(inspection?.file===file)return inspection.value;
  const c=await config(),value=await parseKeypointFile(file,c.mapping);inspection={file,value};return value;
}
async function inference(model,parsed,signal){
  if(signal?.aborted)throw new DOMException('Đã hủy','AbortError');
  worker ||= new Worker(new URL('./model-worker.mjs',import.meta.url),{type:'module'});
  const current=worker,id=crypto.randomUUID();
  return new Promise((resolve,reject)=>{
    const clear=()=>{current.onmessage=null;current.onerror=null;signal?.removeEventListener('abort',abort);};
    const abort=()=>{clear();current.terminate();worker=null;reject(new DOMException('Đã hủy','AbortError'));};
    current.onmessage=({data})=>{if(data.id!==id)return;clear();if(data.error)reject(new Error(data.error));else resolve(data.result);};
    current.onerror=()=>{clear();current.terminate();worker=null;reject(new Error('Không khởi tạo được worker ONNX. Kiểm tra trình duyệt và tải lại trang.'));};
    signal?.addEventListener('abort',abort,{once:true});
    current.postMessage({id,model,features:parsed.features,frames:parsed.summary.frames});
  });
}
export async function siteApi(path,options={}){
  const u=new URL(path,'https://site.invalid'),c=await config();
  if(u.pathname==='/system')return {...c.system,device:'browser-wasm',inferenceBusy:active};
  if(u.pathname==='/models')return {items:c.models};
  if(u.pathname==='/samples/inspect'){const p=await inspect(options.body);if(options.signal?.aborted)throw new DOMException('Đã hủy','AbortError');return {sample:p.summary,preview:p.preview};}
  if(u.pathname==='/training')return getTraining();
  if(u.pathname.startsWith('/training/')&&u.pathname.endsWith('/imports')){
    const id=u.pathname.split('/')[2];if(!c.models.some(m=>m.id===id)||options.body.size>1024**2)throw new Error('CSV hoặc model không hợp lệ.');
    const rows=parseMetrics(new TextDecoder('utf-8',{fatal:true}).decode(await options.body.arrayBuffer()));
    const all=read(METRICS,{});all[id]={modelId:id,source:'imported',sourceLabel:'CSV riêng trên trình duyệt',updatedAt:new Date().toISOString(),rows};
    if(!write(METRICS,all))throw new Error('Trình duyệt chưa cho phép lưu metrics.');return all[id];
  }
  if(u.pathname==='/history'){
    if(options.method==='DELETE'){write(HISTORY,[]);return {deleted:true};}
    const all=read(HISTORY,[]),page=Math.max(1,Number(u.searchParams.get('page'))||1),pageSize=10;
    return {items:all.slice((page-1)*pageSize,page*pageSize),pagination:{page,pageSize,totalItems:all.length}};
  }
  if(u.pathname==='/predictions'){
    if(active)throw new Error('Chỉ xử lý một mẫu mỗi lượt.');
    const model=c.models.find(m=>m.id===u.searchParams.get('modelId'));
    if(!model||u.searchParams.get('decoder')!=='greedy'||u.searchParams.get('checkpointKind')!=='best')throw new Error('Bản hosted chỉ dùng frozen best và greedy decoder.');
    active=true;const start=performance.now();
    try{
      const p=await inspect(options.body);
      if(!vocabulary)vocabulary=idToGloss(JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(await fetchVerified(c.vocabulary.url,c.vocabulary))));
      const output=await inference(model,p,options.signal);
      const tokens=output.ids.map(id=>{const token=vocabulary[id];if(typeof token!=='string')throw new Error('Gloss ID không thuộc vocabulary đã khóa.');return token;});
      const result={id:crypto.randomUUID(),createdAt:new Date().toISOString(),modelId:model.id,checkpointKind:'best',decoder:'greedy',filename:p.summary.filename,sampleSha256:p.summary.sha256,frames:p.summary.frames,tokens,glossText:tokens.join(' | '),emptyPrediction:!tokens.length,inferenceMs:output.inferenceMs,totalMs:performance.now()-start,checkpointSha256:model.checkpointSha256,checkpointEpochs:model.selectedEpoch,onnxSha256:model.asset.sha256,device:'browser-wasm-fp32',researchCheckpoint:true};
      const saved=write(HISTORY,[result,...read(HISTORY,[])].slice(0,100));return {...result,historySaved:saved};
    }finally{active=false;}
  }
  throw new Error('Thao tác chưa được hỗ trợ trên Sites.');
}
