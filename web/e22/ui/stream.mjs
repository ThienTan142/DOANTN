import * as ort from '../static/vendor/ort.wasm.min.mjs';
ort.env.wasm.numThreads=1;
ort.env.wasm.wasmPaths=new URL('../static/vendor/',import.meta.url).href;
const f=Math.fround;
export class Features {
  stats=[]; prev=null;
  push(raw){
    const T=raw.length/548;
    if(!Number.isInteger(T)||T<1||T>15) throw Error('Số khung không hợp lệ.');
    const y=new Float32Array(T*959);
    for(let t=0;t<T;t++){
      const x=raw.subarray(t*548,(t+1)*548), a=43*4,b=a+4;
      const dx=f(x[a]-x[b]),dy=f(x[a+1]-x[b+1]),w=f(Math.sqrt(f(f(dx*dx)+f(dy*dy))));
      const mid=[0,1,2].map(i=>f(f(x[a+i]+x[b+i])*.5));
      const ok=x[a+3]>0&&x[b+3]>0&&w>1e-4;
      this.stats.push(ok?[...mid,w]:null);
      if(this.stats.length>30)this.stats.shift();
      const valid=this.stats.filter(Boolean);
      const [cx,cy,cz,scale]=valid.length?[0,1,2,3].map(i=>f(valid.reduce((s,v)=>s+v[i],0)/valid.length)):[.5,.5,0,1];
      const frame=y.subarray(t*959,(t+1)*959);
      for(let j=0;j<137;j++){
        const k=j*4,o=j*7;if(!(x[k+3]>0))continue;
        const root=j<21?0:j<42?84:j<55?-1:220;
        const anchor=root<0?(ok?mid[2]:cz):x[root+3]>0?x[root+2]:0;
        frame[o]=f(x[k]-cx)/scale;frame[o+1]=f(x[k+1]-cy)/scale;frame[o+2]=x[k+2]-anchor;frame[o+3]=x[k+3];
        if(this.prev?.[o+3]>0)for(let c=0;c<3;c++)frame[o+4+c]=frame[o+c]-this.prev[o+c];
      }
      this.prev=frame;
    }
    return y;
  }
}
export class Decoder {
  last=0; words=[];
  constructor(vocab){this.vocab=vocab;}
  step(id){
    if(!Number.isInteger(id)||id<0||id>this.vocab.length)throw Error('Mã gloss ngoài từ điển.');
    // Keep last across chunk boundaries. A blank separates two distinct occurrences.
    if(id!==0 && id!==this.last)this.words.push(this.vocab[id-1]);
    this.last=id;
  }
}
export async function sha256(bytes){
  return Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),b=>b.toString(16).padStart(2,'0')).join('');
}
export function joinParts(first,second){
  const bytes=new Uint8Array(first.length+second.length);
  bytes.set(first);bytes.set(second,first.length);return bytes;
}
export async function createModel(bytes,metadata){
  if(metadata.epoch!==22||metadata.classes!==9366||metadata.vocab.length!==9365||
     new Set(metadata.vocab).size!==9365||metadata.bytes!==bytes.length||metadata.sha256!=='31cd4a53c93fd73be3d4ef86832ceb0fdcef14fafba610bff6ea7f430fca8e40')
     throw Error('Sai phiên bản DirectGloss E22.');
  const hash=await sha256(bytes);
  if(hash!==metadata.sha256)throw Error('Mô hình tải chưa đầy đủ. Hãy tải lại trang.');
  return ort.InferenceSession.create(bytes,{executionProviders:['wasm']});
}
const tensor=(shape)=>new ort.Tensor('float32',new Float32Array(shape.reduce((a,b)=>a*b,1)),shape);
export class Stream{
  frames=0;hands=false;features=new Features();
  constructor(net,vocab){
    this.net=net;this.decoder=new Decoder(vocab);
    this.cache={tail:tensor([1,256,6]),kvs:tensor([8,1,4,0,64]),conv:tensor([4,1,256,14])};
  }
  result(final=false){

    return {frames:this.frames,final,hands:this.hands,words:this.hands?[...this.decoder.words]:[]};
  }
  async push(raw,verify){
    if(this.frames%15||this.frames+raw.length/548>1200)throw Error('Chuỗi vượt giới hạn hoặc sai ranh giới cụm.');
    const y=this.features.push(raw),T=raw.length/548;
    for(let i=0;i<T;i++)for(let j=0;j<42;j++)this.hands||=raw[i*548+4*j+3]>0;
    const x=new ort.Tensor('float32',y,[1,T,137,7]),position=new ort.Tensor('int64',BigInt64Array.of(BigInt(this.frames)),[]);
    const {logits,nextTail,nextKvs,nextConv}=await this.net.run({x,position,...this.cache});
    if(logits.dims.join(',')!=='1,'+T+',9366'||nextKvs.dims[3]!==Math.min(120,this.frames+T))throw Error('Sai kích thước đầu ra.');
    const scores=logits.data;
    if(verify)verify(this.frames,y,scores);
    for(let t=0;t<T;t++){
      const k=t*9366;let best=0;
      for(let j=0;j<9366;j++){
        if(!Number.isFinite(scores[k+j]))throw Error('Đầu ra không hữu hạn.');
        if(scores[k+j]>scores[k+best])best=j;
      }
      this.decoder.step(best);
    }
    this.frames+=T;
    for(const v of [x,position,logits,...Object.values(this.cache)])v.dispose();
    this.cache={tail:nextTail,kvs:nextKvs,conv:nextConv};
    return this.result();
  }
  release(){for(const v of Object.values(this.cache))v.dispose();this.cache={}}
}
