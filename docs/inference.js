/* GPL-3.0-only — CoinLM browser inference, fixed one-block GGUF architecture. */
"use strict";
const ASSETS = {
  "Original-F32": {
    "file": "CoinLM-Genesis-Original-F32.gguf",
    "size": 12224,
    "digest": "0d940331db80017e5370278d9bfdf60621dc74f48e00e2dea5b2af5b9be58c9c"
  },
  "Tied-F32": {
    "file": "CoinLM-Genesis-Tied-F32.gguf",
    "size": 10080,
    "digest": "f4275399a799cfba91789e9eaa36f2f1ba61ef1653320bc041dcb939baad27a5"
  },
  "Tied-F16": {
    "file": "CoinLM-Genesis-Tied-F16.gguf",
    "size": 9024,
    "digest": "22fcb15f7d75d0d1aa255478dbb9ee733f76c5826f799ab851c917b7bcb33113"
  },
  "Compact-F16": {
    "file": "CoinLM-Genesis-Compact-F16.gguf",
    "size": 8928,
    "digest": "a0ea3c38e2f9d0d1996577f430f706bfa553e718dc4dd99734865d924067854b"
  }
};
const SHADER = "@group(0) @binding(0) var<storage, read> w: array<f32>;\n@group(0) @binding(1) var<storage, read> input_ids: array<u32>;\n@group(0) @binding(2) var<storage, read_write> logits: array<f32>;\nfn v(o: u32) -> vec2<f32> { return vec2<f32>(w[o], w[o+1u]); }\nfn norm(x: vec2<f32>, o: u32) -> vec2<f32> { return (x / sqrt(dot(x,x)*0.5+0.00001))*v(o); }\nfn mat(o: u32,x: vec2<f32>) -> vec2<f32> { return vec2<f32>(dot(v(o),x),dot(v(o+2u),x)); }\nfn rotary(x: vec2<f32>,i:u32) -> vec2<f32> { let c=cos(f32(i)); let s=sin(f32(i)); return vec2<f32>(c*x.x-s*x.y,s*x.x+c*x.y); }\nfn score(q:vec2<f32>,j:u32) -> f32 {let a=norm(v(2u*input_ids[j+1u]),1054u);return dot(q,rotary(mat(1060u,a),j))*0.7071067811865476;}\n@compute @workgroup_size(1)\nfn forward() {\n let n=input_ids[0];let last=n-1u;let x=v(2u*input_ids[n]);\n let q=rotary(mat(1056u,norm(x,1054u)),last);\n var largest:f32=-1e30;\n for(var j=0u;j<n;j=j+1u){largest=max(largest,score(q,j));}\n var total:f32=0.0;var agg=vec2<f32>(0.0);\n for(var j=0u;j<n;j=j+1u){let a=norm(v(2u*input_ids[j+1u]),1054u);let e=exp(score(q,j)-largest);total=total+e;agg=agg+e*mat(1064u,a);}\n let u=x+mat(1068u,agg/total);let b=norm(u,1072u);\n let gate=dot(v(1074u),b);let up=dot(v(1076u),b);\n let h=u+v(1078u)*(gate/(1.0+exp(-gate)))*up;\n let z=norm(h,1052u);\n for(var j=0u;j<263u;j=j+1u){logits[j]=dot(v(526u+2u*j),z);}\n}";
function parseGGUF(buffer,decode = bytes=>new TextDecoder("utf-8",{fatal:true}).decode(bytes)){
 const d=new DataView(buffer);let p=0;
 function need(n){if(!Number.isSafeInteger(n)||n<0||p+n>d.byteLength)throw Error("Truncated GGUF");}
 function u32(){need(4);const v=d.getUint32(p,true);p+=4;return v}
 function i32(){need(4);const v=d.getInt32(p,true);p+=4;return v}
 function f32(){need(4);const v=d.getFloat32(p,true);p+=4;return v}
 function u64(){need(8);const v=Number(d.getBigUint64(p,true));p+=8;if(!Number.isSafeInteger(v))throw Error("Unsafe GGUF integer");return v}
 function str(){const n=u64();need(n);const v=decode(new Uint8Array(buffer,p,n));p+=n;return v}
 function value(t){switch(t){case 4:return u32();case 5:return i32();case 6:return f32();case 7:need(1);return d.getUint8(p++)!==0;case 8:return str();case 9:{const s=u32(),n=u64();if(n>2048||s===9)throw Error("Unsupported GGUF array");return Array.from({length:n},()=>value(s))}default:throw Error("Unsupported metadata type "+t)}}
 if(u32()!==0x46554747||u32()!==3)throw Error("Not a GGUF v3 file");
 const nt=u64(),nk=u64(),meta=Object.create(null),infos=[],tensors=Object.create(null);
 if(nt>20||nk>80)throw Error("Unsupported GGUF structure");
 for(let i=0;i<nk;i++){const k=str();meta[k]=value(u32())}
 for(let i=0;i<nt;i++){const name=str(),n=u32();if(n<1||n>2)throw Error("Unexpected tensor rank");const dims=Array.from({length:n},u64),type=u32(),offset=u64();infos.push({name,dims,type,offset})}
 const align=meta["general.alignment"];if(align!==32)throw Error("Unsupported alignment");
 const start=Math.ceil(p/align)*align;
 function f16(bits){const sign=(bits&0x8000)?-1:1,e=(bits>>>10)&31,m=bits&1023;return e===0?sign*m*2**-24:e===31?NaN:sign*(1+m/1024)*2**(e-15)}
 for(const x of infos){const n=x.dims.reduce((a,b)=>a*b,1),step=x.type===0?4:x.type===1?2:0,off=start+x.offset;if(!step||!Number.isSafeInteger(n)||n>526||x.offset%align||off+n*step>d.byteLength)throw Error("Invalid tensor "+x.name);const v=Float32Array.from({length:n},(_,i)=>step===4?d.getFloat32(off+i*4,true):f16(d.getUint16(off+i*2,true)));if(!v.every(Number.isFinite))throw Error("Invalid weights");tensors[x.name]=v}
 if(meta["general.architecture"]!=="llama"||meta["llama.embedding_length"]!==2||meta["llama.block_count"]!==1||meta["llama.feed_forward_length"]!==1||meta["llama.attention.head_count"]!==1||meta["llama.attention.head_count_kv"]!==1||meta["llama.rope.dimension_count"]!==2||Math.abs(meta["llama.attention.layer_norm_rms_epsilon"]-1e-5)>1e-10||meta["tokenizer.ggml.tokens"]?.length!==263)throw Error("Not a supported CoinLM architecture");
 const keys=[["token_embd.weight",526],["output.weight",526],["output_norm.weight",2],["blk.0.attn_norm.weight",2],["blk.0.attn_q.weight",4],["blk.0.attn_k.weight",4],["blk.0.attn_v.weight",4],["blk.0.attn_output.weight",4],["blk.0.ffn_norm.weight",2],["blk.0.ffn_gate.weight",2],["blk.0.ffn_up.weight",2],["blk.0.ffn_down.weight",2]];
 const weights=new Float32Array(1080);let offset=0;
 for(const [name,n] of keys){const v=tensors[name]||(name==="output.weight"?tensors["token_embd.weight"]:null);if(!v||v.length!==n)throw Error("Missing tensor "+name);weights.set(v,offset);offset+=n}
 return {weights,tokens:meta["tokenizer.ggml.tokens"],bos:meta["tokenizer.ggml.bos_token_id"],eos:meta["tokenizer.ggml.eos_token_id"],params:Object.values(tensors).reduce((n,a)=>n+a.length,0)};
}

function forwardCPU(w,ids){
 const vec=o=>[w[o],w[o+1]], add=(a,b)=>[a[0]+b[0],a[1]+b[1]],mul=(v,s)=>[v[0]*s,v[1]*s],dot=(a,b)=>a[0]*b[0]+a[1]*b[1], rms=(x,o)=>{const den=Math.sqrt(dot(x,x)/2+1e-5);return [x[0]*w[o]/den,x[1]*w[o+1]/den]},mat=(o,v)=>[dot(vec(o),v),dot(vec(o+2),v)],rope=(x,i)=>[x[0]*Math.cos(i)-x[1]*Math.sin(i),x[0]*Math.sin(i)+x[1]*Math.cos(i)];
 const last=ids.length-1,x=vec(ids[last]*2),q=rope(mat(1056,rms(x,1054)),last),scores=[],values=[];
 for(let j=0;j<ids.length;j++){const a=rms(vec(ids[j]*2),1054);scores.push(dot(q,rope(mat(1060,a),j))/Math.sqrt(2));values.push(mat(1064,a))}
 const max=Math.max(...scores),exp=scores.map(s=>Math.exp(s-max)),sum=exp.reduce((a,b)=>a+b,0);
 let v=[0,0];for(let j=0;j<ids.length;j++)v=add(v,mul(values[j],exp[j]/sum));
 const u=add(x,mat(1068,v)),b=rms(u,1072),g=dot(vec(1074),b),up=dot(vec(1076),b),h=add(u,mul(vec(1078),(g/(1+Math.exp(-g)))*up)),z=rms(h,1052);
 return Float64Array.from({length:263},(_,i)=>dot(vec(526+i*2),z))
}

async function createGPU(weights,shader){
 if(!navigator.gpu)throw Error("WebGPU is unavailable in this browser");
 const adapter=await navigator.gpu.requestAdapter();if(!adapter)throw Error("No WebGPU adapter");
 const device=await adapter.requestDevice();const resources=[];
 try{
 const module=device.createShaderModule({code:shader,label:"CoinLM one-block forward"});
 const info=await module.getCompilationInfo();const errors=info.messages.filter(x=>x.type==="error");if(errors.length)throw Error(errors.map(x=>x.message).join("; "));
 const pipeline=await device.createComputePipelineAsync({layout:"auto",compute:{module,entryPoint:"forward"}});
 const make=(size,usage)=>{const b=device.createBuffer({size,usage});resources.push(b);return b};
 const weightsBuf=make(weights.byteLength,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST);
 const input=make(4*513,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST);
 const output=make(4*263,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC);
 const read=make(4*263,GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST);
 device.queue.writeBuffer(weightsBuf,0,weights);
 const bind=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[weightsBuf,input,output].map((buffer,binding)=>({binding,resource:{buffer}}))});
 let lost=false;device.lost.then(()=>{lost=true});
 return {async forward(ids){if(lost)throw Error("WebGPU device lost");const data=new Uint32Array(ids.length+1);data[0]=ids.length;data.set(ids,1);device.queue.writeBuffer(input,0,data);const enc=device.createCommandEncoder();const pass=enc.beginComputePass();pass.setPipeline(pipeline);pass.setBindGroup(0,bind);pass.dispatchWorkgroups(1);pass.end();enc.copyBufferToBuffer(output,0,read,0,4*263);device.queue.submit([enc.finish()]);await read.mapAsync(GPUMapMode.READ);try{return new Float32Array(read.getMappedRange().slice(0))}finally{read.unmap()}},destroy(){for(const b of resources)b.destroy();device.destroy()}};
 }catch(e){for(const b of resources)b.destroy();device.destroy();throw e}
}

function sample(logits){
 if(!logits.every(Number.isFinite))throw Error("Nonfinite logits");
 const max=Math.max(...logits),p=Array.from(logits,x=>Math.exp(x-max)),sum=p.reduce((a,b)=>a+b,0);
 const bits=crypto.getRandomValues(new Uint32Array(1))[0];let t=(bits/4294967296)*sum;for(let i=0;i<p.length;i++){t-=p[i];if(t<0)return i}return p.length-1
}

async function main(){
 const form=document.getElementById("demo-form");if(!form)return;
 const status=document.getElementById("demo-status"),answer=document.getElementById("demo-answer"),detail=document.getElementById("demo-detail"),button=document.getElementById("demo-run");
 const cache=new Map();let gpu=null,gpuKey=null;
 async function load(key){if(cache.has(key))return cache.get(key);const a=ASSETS[key];const res=await fetch("models/"+a.file);if(!res.ok)throw Error("GGUF download failed: "+res.status);const b=await res.arrayBuffer();if(b.byteLength!==a.size)throw Error("GGUF size mismatch");const hash=Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",b)),x=>x.toString(16).padStart(2,"0")).join("");if(hash!==a.digest)throw Error("GGUF SHA-256 mismatch");const model=parseGGUF(b);cache.set(key,model);return model}
 function tokenize(question,model){const bytes=new TextEncoder().encode("user: "+question+"\n");const lookup=new Map(model.tokens.map((t,i)=>[t,i]));const ids=[model.bos,...Array.from(bytes,x=>lookup.get("<0x"+x.toString(16).toUpperCase().padStart(2,"0")+">")),lookup.get("<answer>")];if(ids.length>504||ids.some(x=>!Number.isInteger(x)))throw Error("Prompt too long (max 504 UTF-8 tokens including framing) or unsupported token");return ids}
 async function runForward(fn,model,ids){const tokens=[];let stopped=false;for(let i=0;i<8;i++){const log=await fn(ids);const id=sample(log);if(id===model.eos){stopped=true;break}tokens.push(id);ids.push(id)}const text=tokens.map(x=>model.tokens[x]).join("");if(!stopped||!["YES","NO"].includes(text))throw Error("Unexpected output or missing EOS");return text}
 form.addEventListener("submit",async e=>{e.preventDefault();button.disabled=true;answer.textContent="—";detail.textContent="";status.textContent="Loading verified GGUF…";let start=performance.now();
 try{const key=form.elements.model.value,mode=form.elements.backend.value,model=await load(key),ids=tokenize(form.elements.question.value,model);let text,used="JavaScript CPU reference",reason="";
 if(mode!=="cpu"){
 try{status.textContent="Initializing WebGPU…";if(!gpu||gpuKey!==key){if(gpu)gpu.destroy();gpu=null;gpuKey=null;gpu=await createGPU(model.weights,SHADER);gpuKey=key}
 // Compare GPU logits to CPU reference on the actual input and both answer branches before sampling.
 for(const test of [ids,[...ids,model.tokens.indexOf("YES")],[...ids,model.tokens.indexOf("NO")]]){const g=await gpu.forward(test),c=forwardCPU(model.weights,test);if(g.length!==263||!g.every((x,i)=>Number.isFinite(x)&&Math.abs(x-c[i])<0.02))throw Error("WebGPU/reference logit check failed")}
 text=await runForward(seq=>gpu.forward(seq),model,[...ids]);used="WebGPU · WGSL compute (reference checked)";
 }catch(err){if(gpu)gpu.destroy();gpu=null;gpuKey=null;if(mode==="gpu")throw err;reason=" · WebGPU unavailable or failed: "+err.message}}
 if(text===undefined){status.textContent="Running CPU reference…";text=await runForward(seq=>forwardCPU(model.weights,seq),model,[...ids])}
 answer.textContent=text;status.textContent=used;detail.textContent=model.params.toLocaleString()+" parameters · SHA-256 verified · EOS observed · "+Math.round(performance.now()-start)+" ms including setup/checks"+reason;
 }catch(err){status.textContent="Inference failed";detail.textContent=err.message}finally{button.disabled=false}
 });
 status.textContent=navigator.gpu?"Ready · WebGPU API detected":"Ready · CPU reference available (WebGPU API unavailable)";
}
main();
