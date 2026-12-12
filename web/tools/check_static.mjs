import fs from 'node:fs/promises';
import path from 'node:path';
const html=await fs.readFile('dist/index.html','utf8'),js=await fs.readFile('dist/static/app.js','utf8');
const ids=[...html.matchAll(/\bid="([^"]+)"/gu)].map(m=>m[1]);
if(ids.length!==new Set(ids).size)throw new Error('Duplicate DOM IDs');
for(const [,id]of js.matchAll(/\$\('([^']+)'\)/gu))if(!ids.includes(id))throw new Error(`Missing element ${id}`);
for(const [,asset]of html.matchAll(/(?:src|href)="(\/(?!\/)[^"#]+)"/gu)){
  const p=asset==='/'?'dist/index.html':'dist'+asset.split('?')[0];await fs.access(p);
}
const manifest=JSON.parse(await fs.readFile('dist/model-manifest.json','utf8'));
for(const m of manifest.models){
  if(m.parityStatus!=='PASS')throw new Error('Model gate failed');
  for(const a of [m.asset,...m.externalFiles]){
    const f=await fs.readFile('dist'+a.url);
    const hash=Buffer.from(await crypto.subtle.digest('SHA-256',f)).toString('hex');
    if(f.length!==a.bytes||hash!==a.sha256||f.length>=25*2**20)throw new Error(`Invalid asset ${a.url}`);
  }
}
const files=[];
async function walk(dir){for(const entry of await fs.readdir(dir,{withFileTypes:true})){const p=path.join(dir,entry.name);if(entry.isDirectory())await walk(p);else files.push(p);}}
await walk('dist');
if(files.some(f=>/\.(?:pt|pth|npy|npz|zip|pem|key)$/iu.test(f)))throw new Error('Prohibited checkpoint/data/secret file in dist');
console.log('STATIC_CONTRACT_PASS',ids.length,'DOM IDs;',files.length,'assets; no dataset/checkpoints in dist.');
