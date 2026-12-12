import test from 'node:test';
import assert from 'node:assert/strict';
import { parseNpy, normalizeRaw137, greedyIds, checkFeatures, parseKeypointFile } from '../dist/static/data.mjs';
import {zipSync,strToU8} from '../dist/static/vendor/fflate.mjs';

test('CTC keeps repetitions separated by blank and excludes padding', () => {
  const paths = [1, 1, 0, 1, 2, 2, 0, 3];
  const logits = new Float32Array(paths.length * 4).fill(-9);
  paths.forEach((v, t) => { logits[t * 4 + v] = 9; });
  assert.deepEqual(greedyIds(logits, 7, 4), [1, 1, 2]);
});

test('NPZ refuses unexpected labels or paths without processing their payload', async()=>{
  for(const name of ['targets.npy','../features.npy']){
    const file=new Blob([zipSync({[name]:strToU8('invalid')})]);Object.defineProperty(file,'name',{value:'sample.npz'});
    await assert.rejects(parseKeypointFile(file),/NPZ/u);
  }
});

test('normalization uses a sequence-fixed shoulder scale and mask-aware deltas', () => {
  const raw = new Float32Array(3 * 137 * 4);
  const put = (t,p,x,y,z,c=1) => raw.set([x,y,z,c], (t*137+p)*4);
  for (let t=0;t<3;t++) { put(t,43,0,0,5); put(t,44,2,0,7); }
  put(0,0,1,2,3); put(0,1,2,2,4);
  put(2,0,2,2,4); put(2,1,3,2,5);
  const f = normalizeRaw137(raw,3);
  assert.deepEqual(Array.from(f.slice(0,7)), [0,1,0,1,0,0,0]);
  assert.equal(f[7], .5); assert.equal(f[9],1);
  assert.deepEqual(Array.from(f.slice(137*7,137*7+7)), [0,0,0,0,0,0,0]);
  assert.deepEqual(Array.from(f.slice(2*137*7+4,2*137*7+7)), [0,0,0]);
  assert.equal(f[(43)*7+2], -1);
});

test('features reject nonfinite values, invalid masks and fabricated motion', () => {
  const f = new Float32Array(2*137*7); f[3]=1;
  assert.doesNotThrow(()=>checkFeatures(f,2));
  f[0]=NaN; assert.throws(()=>checkFeatures(f,2)); f[0]=0;
  f[4]=1; assert.throws(()=>checkFeatures(f,2)); f[4]=0;
  f[137*7+4]=2; assert.throws(()=>checkFeatures(f,2));
});

test('NPY header is parsed as data and rejects unsafe dtype and truncated payloads', () => {
  const npy=(descr,shape,payload)=>{
    let h=`{'descr': '${descr}', 'fortran_order': False, 'shape': (${shape}), }`;
    h += ' '.repeat((64-(10+h.length+1)%64)%64)+'\n';
    const b=new Uint8Array(10+h.length+payload.length);b.set([147,78,85,77,80,89,1,0]);
    new DataView(b.buffer).setUint16(8,h.length,true);b.set(new TextEncoder().encode(h),10);b.set(payload,10+h.length);return b;
  };
  assert.deepEqual(Array.from(parseNpy(npy('<f4','2,',new Uint8Array(new Float32Array([1,2]).buffer))).data),[1,2]);
  assert.throws(()=>parseNpy(npy('|O','1,',new Uint8Array(8))));
  assert.throws(()=>parseNpy(npy('<f4','2,',new Uint8Array(4))));
});
