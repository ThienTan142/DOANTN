import * as ort from './vendor/ort.wasm.min.mjs';
import {createRuntime} from './site-runtime.mjs';
ort.env.wasm.numThreads=1;
ort.env.wasm.wasmPaths=new URL('./vendor/',import.meta.url).href;
const runtime=createRuntime(ort);
self.onmessage=async({data})=>{
  try{self.postMessage({id:data.id,result:await runtime.run(data.model,data.features,data.frames)});}
  catch(error){self.postMessage({id:data.id,error:typeof error==='number'?'ONNX/WASM chưa thực thi được model. Hãy tải lại trang.':String(error?.message||error)});}
};
