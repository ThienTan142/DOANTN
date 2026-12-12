import fs from 'node:fs/promises';
import path from 'node:path';
import * as ort from 'onnxruntime-web/wasm';
import {parseNpy,greedyIds} from '../dist/static/data.mjs';

const privateRoot=process.argv[2];
if(!privateRoot)throw new Error('Pass the private validation directory.');
ort.env.wasm.numThreads=1;
const results=[];
for(const id of process.argv.slice(3).length?process.argv.slice(3):['model1','model2','model3']){
  const record=JSON.parse(await fs.readFile(path.join(privateRoot,id,'export.json'),'utf8'));
  const folder=path.resolve('dist/models',id);
  const externalData=await Promise.all(record.external_files.map(async f=>({path:f.name,data:new Uint8Array(await fs.readFile(path.join(folder,f.name)))})));
  const session=await ort.InferenceSession.create(new Uint8Array(await fs.readFile(path.join(folder,'model.onnx'))),{executionProviders:['wasm'],externalData});
  const checks=[];
  for(const sample of record.reference){
    const x=parseNpy(await fs.readFile(path.join(privateRoot,sample.sample)));
    const reference=parseNpy(await fs.readFile(path.join(privateRoot,id,sample.sample.replace('.npy','_logits.npy'))));
    const started=performance.now();
    const output=await session.run({features:new ort.Tensor('float32',Float32Array.from(x.data),[1,...x.shape]),lengths:new ort.Tensor('int64',BigInt64Array.of(BigInt(x.shape[0])),[1])});
    const logits=output.logits, length=Number(output.output_lengths.data[0]);
    if(logits.dims.join(',')!==reference.shape.join(',')||length!==x.shape[0])throw new Error('Wrong output shapes or lengths.');
    let maxAbs=0,violations=0;
    for(let i=0;i<reference.data.length;i++){
      if(!Number.isFinite(logits.data[i]))throw new Error('Non-finite output.');
      const difference=Math.abs(logits.data[i]-reference.data[i]);
      maxAbs=Math.max(maxAbs,difference);
      if(difference>1e-4+1e-3*Math.abs(reference.data[i]))violations++;
    }
    const ids=greedyIds(logits.data,length,12206);
    const sameGreedy=JSON.stringify(ids)===JSON.stringify(sample.greedy_ids);
    const check={sample:sample.sample,frames:length,max_absolute_difference:maxAbs,tolerance_violations:violations,greedy_ids_equal:sameGreedy,inference_seconds:(performance.now()-started)/1000,passed:violations===0&&sameGreedy};
    checks.push(check);console.log(id,JSON.stringify(check));
    for(const tensor of Object.values(output))tensor.dispose();
  }
  await session.release();
  const result={model:id,status:checks.every(c=>c.passed)?'PASS':'FAIL',runtime:'onnxruntime-web 1.22.0 WASM FP32 single-thread in Node',tolerance:'abs <= 1e-4 + 1e-3 * abs(reference)',checks,test_used:false,optimizer_updates:0};
  await fs.writeFile(path.join(privateRoot,id,'wasm_parity.json'),JSON.stringify(result,null,2));results.push(result);
}
await fs.writeFile(path.join(privateRoot,'ONNX_WASM_PARITY.json'),JSON.stringify(results,null,2));
if(results.some(r=>r.status!=='PASS'))process.exitCode=1;
