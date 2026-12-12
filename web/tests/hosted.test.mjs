import test from 'node:test';
import assert from 'node:assert/strict';
import {parseMetrics} from '../dist/static/site-api.mjs';
import {fetchVerified,createRuntime,idToGloss} from '../dist/static/site-runtime.mjs';

test('vocabulary reverse mapping keeps exact Unicode, punctuation and repeated strings',()=>{
  const gloss_to_id=Object.fromEntries(Array.from({length:12205},(_,i)=>[`gloss ${i}`,i+1]));
  delete gloss_to_id['gloss 0'];gloss_to_id['Tôi, bạn – tiếng Việt']=1;
  assert.equal(idToGloss({blank_id:0,gloss_to_id})[1],'Tôi, bạn – tiếng Việt');
  assert.throws(()=>idToGloss({blank_id:1,gloss_to_id}));
  gloss_to_id['gloss 2']=1;assert.throws(()=>idToGloss({blank_id:0,gloss_to_id}));
});

test('history CSV keeps 50-epoch bounds, preserves WER above 100%, rejects duplicates',()=>{
  const head='epoch,train_loss,train_wer,val_wer,val_ctc_loss_valid_only,lr,seconds,peak_gpu_mib\n';
  assert.equal(parseMetrics(head+'1,2,1.2,0.8,,0.0003,60,700')[0].train_wer,1.2);
  assert.throws(()=>parseMetrics(head+'51,2,1,0.8,3,0.0003,60,700'));
  assert.throws(()=>parseMetrics(head+'1,2,1,0.8,3,0.0003,60,700\n1,2,1,0.8,3,0.0003,60,700'));
  assert.throws(()=>parseMetrics(head+'1,NaN,1,0.8,3,0.0003,60,700'));
});

test('asset checksum mismatch fails before session creation',async()=>{
  const bytes=Uint8Array.of(1,2,3),fetcher=async()=>new Response(bytes);
  await assert.rejects(fetchVerified('/model.onnx',{bytes:3,sha256:'0'.repeat(64)},fetcher),/Checksum/u);
});

test('runtime gates unverified models and releases session on model switch',async()=>{
  let created=0,released=0,disposed=0;
  class Tensor{constructor(type,data,dims){Object.assign(this,{type,data,dims});}dispose(){disposed++;}}
  const ort={Tensor,InferenceSession:{create:async()=>{created++;return {release:async()=>{released++;},run:async()=>{
    const logits=new Float32Array(12206).fill(-9);logits[5]=9;
    return {logits:new Tensor('float32',logits,[1,1,12206]),output_lengths:new Tensor('int64',BigInt64Array.of(1n),[1])};
  }};}}};
  const runtime=createRuntime(ort,async()=>new Uint8Array(1));
  const model={id:'model1',parityStatus:'PASS',classes:12206,precision:'FP32',asset:{},externalFiles:[]};
  await assert.rejects(runtime.run({...model,parityStatus:'FAIL'},new Float32Array(959),1));
  assert.equal(created,0);
  assert.deepEqual((await runtime.run(model,new Float32Array(959),1)).ids,[5]);
  await runtime.run({...model,id:'model2'},new Float32Array(959),1);
  assert.equal(created,2);assert.equal(released,1);assert.equal(disposed,8);
  await runtime.release();assert.equal(released,2);
});
