import {greedyIds} from './data.mjs';

export function idToGloss(vocabulary){
  const values=Object.entries(vocabulary.gloss_to_id||{}),out=[];
  if(vocabulary.blank_id!==0||values.length!==12205)throw new Error('Vocabulary không khớp 12.205 gloss, blank0.');
  for(const [gloss,id]of values){
    if(!Number.isInteger(id)||id<1||id>12205||out[id]!==undefined)throw new Error('Gloss ID bị trùng hoặc ngoài phạm vi.');
    out[id]=gloss;
  }
  return out;
}

export async function fetchVerified(url,expected,fetcher=fetch){
  const response=await fetcher(url,{credentials:'same-origin'});
  if(!response.ok)throw new Error(`Không tải được asset (${response.status}).`);
  const bytes=new Uint8Array(await response.arrayBuffer());
  const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),v=>v.toString(16).padStart(2,'0')).join('');
  if(bytes.length!==expected.bytes||hash!==expected.sha256)throw new Error('Checksum asset không khớp. Chưa chạy model.');
  return bytes;
}

export function createRuntime(ort,load=fetchVerified){
  let session=null,loaded=null;
  return {
    async run(model,features,frames){
      if(model.parityStatus!=='PASS'||model.classes!==12206||model.precision!=='FP32')throw new Error('Model chưa qua cổng kiểm chứng.');
      if(!Number.isInteger(frames)||frames<1||frames>1200||features.length!==frames*137*7)throw new Error('Shape đầu vào không hợp lệ.');
      if(loaded!==model.id){
        if(session)await session.release();session=null;loaded=null;
        const bytes=await load(model.asset.url,model.asset);
        const externalData=[];
        for(const file of model.externalFiles)externalData.push({path:file.name,data:await load(file.url,file)});
        session=await ort.InferenceSession.create(bytes,{executionProviders:['wasm'],externalData});loaded=model.id;
      }
      const inputs={features:new ort.Tensor('float32',features,[1,frames,137,7]),lengths:new ort.Tensor('int64',BigInt64Array.of(BigInt(frames)),[1])};
      let output;const start=performance.now();
      try{
        output=await session.run(inputs);
        const length=Number(output.output_lengths.data[0]);
        if(length!==frames||output.logits.dims.join(',')!==[1,frames,12206].join(','))throw new Error('Model trả sai output shape/length.');
        return {ids:greedyIds(output.logits.data,length,12206),inferenceMs:performance.now()-start};
      }finally{
        for(const value of Object.values(inputs))value.dispose?.();
        if(output)for(const value of Object.values(output))value.dispose?.();
      }
    },
    async release(){if(session)await session.release();session=null;loaded=null;},
  };
}
