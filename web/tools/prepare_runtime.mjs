// Copy runtime dependencies from npm into the static web tree.
import {mkdir,copyFile} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
import path from 'node:path';
const web=fileURLToPath(new URL('../',import.meta.url));
const out=path.join(web,'dist/static/vendor');
await mkdir(out,{recursive:true});
await copyFile(path.join(web,'node_modules/fflate/esm/browser.js'),path.join(out,'fflate.mjs'));
for (const f of ['ort.wasm.min.mjs','ort-wasm-simd-threaded.mjs','ort-wasm-simd-threaded.wasm']){
 await copyFile(path.join(web,'node_modules/onnxruntime-web/dist',f),path.join(out,f));
}
