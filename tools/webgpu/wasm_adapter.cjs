#!/usr/bin/env node
// JSON Lines transport only; all parsing, selection and API behavior execute in C++ Wasm.
const fs=require('node:fs');
const path=require('node:path');
const createModule=require(path.resolve(process.argv[2]));
createModule({noInitialRun:true,printErr:s=>process.stderr.write(s+'\n')}).then(module=>{
  for(const line of fs.readFileSync(0,'utf8').split(/\r?\n/)){
    if(line.length){const size=module.lengthBytesUTF8(line)+1;const pointer=module._malloc(size);try{module.stringToUTF8(line,pointer,size);const result=module.ccall('vurigami_request','number',['number'],[pointer]);process.stdout.write(module.UTF8ToString(result)+'\n');}finally{module._free(pointer);}}
  }
}).catch(error=>{process.stderr.write(String(error)+'\n');process.exitCode=1;});
