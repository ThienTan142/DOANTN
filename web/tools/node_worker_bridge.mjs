// QA bridge only: execute the unmodified browser worker on Node's WASM host.
import {parentPort,workerData} from 'node:worker_threads';
import fs from 'node:fs/promises';
import path from 'node:path';
const root=workerData.dist;
globalThis.fetch=async url=>{
  const pathname=new URL(url,'https://site.invalid').pathname;
  const file=path.resolve(root,'.'+pathname);
  if(!file.startsWith(root+path.sep))throw new Error('Asset path escapes dist');
  try{return new Response(await fs.readFile(file));}catch{return new Response('',{status:404});}
};
globalThis.self={postMessage:data=>parentPort.postMessage(data)};
await import('../dist/static/model-worker.mjs');
parentPort.on('message',data=>self.onmessage({data}));
parentPort.postMessage({ready:true});
