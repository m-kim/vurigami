// Transport/UI only. GEMM, selection, parsing, allocation and validation are C++.
window.origami = {};
async function exchange(module, name, input, asynchronous) {
  const wire=typeof input==='string'?input:JSON.stringify(input);
  const size=module.lengthBytesUTF8(wire)+1;
  const pointer=module._malloc(size);
  try {
    module.stringToUTF8(wire,pointer,size);
    const result=asynchronous
      ? await module.ccall(name,'number',['number'],[pointer],{async:true})
      : module.ccall(name,'number',['number'],[pointer]);
    return module.UTF8ToString(result);
  } finally {module._free(pointer);}
}
window.origami.ready = Promise.all([
  typeof createOrigamiTests==='function'
    ? createOrigamiTests({noInitialRun:true,locateFile:path=>'tests/webgpu/'+path})
    : Promise.resolve(null),
  createOrigamiGPU({noInitialRun:true,locateFile:path=>'backends/webgpu/examples/'+path})
]).then(([cpu,gpu])=>{
  window.origami.cpu=cpu
    ? wire=>exchange(cpu,'origami_request',wire,false)
    : ()=>Promise.reject(new Error('CPU conformance adapter was not built'));
  let queue=Promise.resolve();
  window.origami.gpu=wire=>{const result=queue.then(()=>exchange(gpu,'origami_gpu_request',wire,true));queue=result.catch(()=>{});return result;};
  document.querySelector('#result').textContent='C++ / WebAssembly ready. GPU features are checked when you run a test.';
});
window.origami.ready.catch(error=>document.querySelector('#result').textContent=String(error));
document.querySelector('#run').onclick=async()=>{
  const button=document.querySelector('#run');button.disabled=true;
  const output=document.querySelector('#result');output.textContent='Running C++ GPU checks…';
  try {await window.origami.ready;output.textContent=JSON.stringify(JSON.parse(await window.origami.gpu({protocol:1,id:'demo',op:'demo'})),null,2);}
  catch(error){output.textContent=String(error);}
  finally{button.disabled=false;}
};
