// Node verification of the staged local bundle; read only the train split via stdin.
import fs from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import readline from 'node:readline';
import {pathToFileURL} from 'node:url';
import assert from 'node:assert/strict';
const dist=path.resolve(process.argv[2]);
const mod=name=>import(pathToFileURL(path.join(dist,'static',name+'.mjs')));
const {sentenceForResult:lookup,canAutoRead}=await mod('lookup');
const {glossToVietnamese}=await mod('sentence');
const ctr={},groups=new Map();
for await (const line of readline.createInterface({input:process.stdin})){
  const [tokens,target]=JSON.parse(line), k=JSON.stringify(tokens);
  if (!groups.has(k)) groups.set(k, new Map());
  const group=groups.get(k); group.set(target,(group.get(target)||0)+1);
}
assert.equal(groups.size,9515);
for(const [key,labels] of groups){
  assert.ok(os.freemem()>512*2**20);
  const tokens=JSON.parse(key), d=lookup(tokens);
  assert.deepEqual(d.sourceTokens,tokens);
  const state=d.method==='original'?(d.requiresReview?'review':'unique'):d.method;
  const rows=[...labels.values()].reduce((a,b)=>a+b,0);
  ctr[state]=(ctr[state]||0)+rows;
  if(labels.size>1) assert.equal(d.method,'ambiguous');
  if(d.method==='original'){
    assert.equal(labels.size,1);assert.ok(labels.has(d.text));
    assert.equal(canAutoRead(d),!d.requiresReview);
  }else{
    assert.ok(['held','ambiguous'].includes(d.method));assert.equal(d.text,'');assert.ok(!canAutoRead(d));
    if(d.method==='ambiguous')assert.deepEqual(d.choices,[...labels.keys()].sort());
    else assert.equal(d.choices.length,0);
  }
}
assert.deepEqual(ctr,{unique:20351,review:1967,ambiguous:62,held:5});
const demo=lookup(['Bạn','khỏe không?']);
assert.equal(demo.text,'Bạn khỏe không?');
assert.deepEqual(demo.choices,lookup(['Bạn'.normalize('NFD'),'khỏe không?']).choices);
for(const parts of [[],['TÔI','HỌC SINH'],['Không biết','<unk>'],['Tôi','mèo','thích.','thích.'],['Bạn','khỏe','không?','<unk>']]){
  const d=lookup(parts);assert.deepEqual(d,glossToVietnamese(parts));assert.equal(canAutoRead(d),d.method==='rule');
}
assert.equal(lookup(['Bạn','làm','gì?']).choices.length,2);
const html=await fs.readFile(path.join(dist,'index.html'),'utf8'), js=await fs.readFile(path.join(dist,'static/app.js'),'utf8');
const ids=[...html.matchAll(/\bid="([^"]+)"/gu)].map(m=>m[1]);
assert.equal(ids.length,new Set(ids).size);
for(const [,id]of js.matchAll(/\$\('([^']+)'\)/gu))assert.ok(ids.includes(id),id);
console.log(JSON.stringify({train_rows:ctr,exactGlossSequences:groups.size,validation:false,test:false,lookup:'PASS',fallback:'PASS',domIds:ids.length}));
