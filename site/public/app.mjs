import {casesFor,inspectAdapter,summarizeCase,summarizeRun,parseRunnerResponse} from './benchmark-core.mjs';
const $=id=>document.getElementById(id);
let manifest,config={submissionsEnabled:false},capabilities,run,running=false,stop=false,hidden=false,runner,token=null,widget;
let apiOrigin='',submitting=false,submittedId=null,refreshId=0;
const endpoint=path=>apiOrigin+'/api/'+path;
function recordLink(id){
  const link=document.createElement('a');
  link.href=endpoint('runs/'+encodeURIComponent(id));link.textContent='Download JSON';
  return link;
}
const fields=()=>({gpu:$('gpu').value.trim(),browser:$('browser').value.trim(),os:$('os').value.trim(),driver:$('driver').value.trim(),deviceType:$('device-type').value,powerSource:$('power').value});
const cell=(row,text,cls='')=>{const c=document.createElement('td');c.textContent=text;c.className=cls;row.append(c);return c;};
function status(text,error=false){$('phase').textContent=text;$('phase').classList.toggle('error',error);}
function controls(){
  $('run').disabled=running||submitting||!manifest||!capabilities?.supported||!$('extrapolate').checked;
  $('stop').disabled=!running||stop;$('download').disabled=!run||running;
  let complete=false;try{complete=summarizeRun(run,manifest).complete;}catch{}
  $('submit').disabled=running||submitting||submittedId===run?.id||!config.submissionsEnabled||!complete||!token||!$('consent').checked;
  $('refresh').disabled=running;
}
function save(){if(run){run.hardware=fields();try{localStorage.setItem('vurigami:last-run',JSON.stringify(run));}catch{}}}
function submatrixLabel(type){
  return (type==='4x4x16'?'Portable WGSL':'Subgroup matrix')+' · '+type.replaceAll('x','×');
}
function completedResult(summary){
  const host=summary.timing==='host';
  const details=host?'Unranked. Host timing includes submission and completion overhead.':'Self-reported WebGPU performance on this build.';
  return `Complete · ${submatrixLabel(summary.submatrixType)} · ${host?'Host':'GPU'} timing · Geometric mean ${summary.score.toFixed(3)} TFLOP/s · ${summary.profile} profile. ${details}`;
}
function render(){
  const rows=[];let measured=0;
  for(const item of casesFor(manifest.suite)){
    const entry=run?.cases?.find(c=>c.id===item.id),row=document.createElement('tr');
    cell(row,item.label);cell(row,`${item.problem.m} × ${item.problem.n} × ${item.problem.k}`,'number');cell(row,item.problem.orientation);
    let summary;try{summary=entry&&summarizeCase(entry);}catch{}
    if(summary){
      measured++;cell(row,`${summary.p50_us.toFixed(3)} µs`,'number');cell(row,summary.tflops.toFixed(3),'number');cell(row,`${(summary.cv*100).toFixed(2)}%`,'number');
      const c=cell(row,'Passed samples + guards','good'),s=document.createElement('small');s.textContent=summary.kernel;c.append(s);
    }else{
      cell(row,'—');cell(row,'—');cell(row,'—');cell(row,entry?(entry.response?.message||entry.response?.result?.reason||entry.response?.status||'Not measured'):'Waiting',entry?'error':'');
    }
    rows.push(row);
  }
  $('case-rows').replaceChildren(...rows);$('measured-count').textContent=measured;$('case-count').textContent=rows.length;$('progress').max=rows.length;$('progress').value=run?.cases?.length||0;
  if(run){
    let summary;try{summary=summarizeRun(run,manifest);}catch{}
    $('run-state').textContent=running?'Running':run.status;
    $('result-note').textContent=summary?.complete?completedResult(summary):
      run.visibilityInterrupted?'The tab became hidden during this run. Results are downloadable, but cannot be ranked.':
      run.status==='unsupported'?'This device cannot run the current kernel family. Download its capability report.':
      run.status==='stopped'?'Stopped between cases. Partial results are downloadable and are not ranked.':
      run.status==='failed'?'The run did not complete successfully. The JSON contains the failure details.':'Measurements remain local. Partial runs are not ranked.';
  }
  controls();
}
async function probe(){
  const report={secureContext:window.isSecureContext,webgpu:!!navigator.gpu};
  let adapter;
  try{for(let attempt=0;attempt<5&&!adapter&&navigator.gpu;attempt++){
    adapter=await navigator.gpu.requestAdapter({powerPreference:'high-performance'});
    if(!adapter)await new Promise(resolve=>setTimeout(resolve,200));
  }}catch(e){report.error=String(e);}
  if(adapter){
    const info=adapter.info||{};
    report.adapter=Object.fromEntries(['vendor','architecture','device','description','subgroupMinSize','subgroupMaxSize','isFallbackAdapter'].map(k=>[k,info[k]??null]));
    report.matrixConfigs=Array.from(info.subgroupMatrixConfigs??[],c=>({
      M:c.M,N:c.N,K:c.K,componentType:c.componentType,resultComponentType:c.resultComponentType,
      minSubgroupSize:c.minSubgroupSize,maxSubgroupSize:c.maxSubgroupSize
    }));
    report.features=[...adapter.features].sort();report.limits={};
    for(const k of ['maxBufferSize','maxStorageBufferBindingSize','maxComputeWorkgroupStorageSize','maxComputeInvocationsPerWorkgroup','maxComputeWorkgroupSizeX'])report.limits[k]=adapter.limits[k];
  }
  capabilities={...report,...inspectAdapter(adapter)};
  $('adapter-label').textContent=report.adapter?.description||[report.adapter?.vendor,report.adapter?.architecture].filter(Boolean).join(' ')||'Adapter identity unavailable';
  $('gpu').value=report.adapter?.description||'';
  $('capability').textContent=capabilities.supported?(capabilities.gpuTimestamps?'GPU timing available. WebGPU will select a compatible kernel.':'Host timing includes browser submission and completion overhead. These results cannot be ranked.'):capabilities.reasons.join(' ');
  $('capability-details').textContent=JSON.stringify(capabilities,null,2);
  if(!capabilities.supported){run=newRun('unsupported');save();render();status('The current accelerated kernel family is unavailable. You can download a capability report.');}
  controls();
}
function newRun(state){return {schemaVersion:1,id:crypto.randomUUID(),createdAt:new Date().toISOString(),status:state,
  benchmark:{suiteId:manifest.suite.id,suiteSha256:manifest.suiteSha256,buildId:manifest.buildId,kernelFamily:manifest.suite.kernelFamily,precision:manifest.suite.precision},
  capabilities,hardware:fields(),visibilityInterrupted:false,allowExtrapolatedProfile:$('extrapolate').checked,cases:[]};}
async function getRunner(){
  if(runner)return runner;
  // Verify the actual Wasm bytes and the glue script against this deployment.
  const path='runtime/vurigami_webgpu_bench.wasm',bytes=await fetch(path,{cache:'no-cache'}).then(r=>{if(!r.ok)throw Error('Wasm download failed');return r.arrayBuffer();});
  const digest=[...new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))].map(x=>x.toString(16).padStart(2,'0')).join('');
  if(digest!==manifest.artifacts['vurigami_webgpu_bench.wasm'])throw Error('Wasm build fingerprint mismatch. Refresh the page.');
  if(!window.createVurigamiBench){
    const sha=manifest.artifacts['vurigami_webgpu_bench.js'];
    await new Promise((resolve,reject)=>{const script=document.createElement('script');script.src=`runtime/vurigami_webgpu_bench.js?v=${sha}`;
      script.integrity='sha256-'+btoa(String.fromCharCode(...sha.match(/../g).map(x=>parseInt(x,16))));script.onload=resolve;script.onerror=()=>reject(Error('Runtime download or fingerprint check failed'));document.head.append(script);});
  }
  const module=await window.createVurigamiBench({noInitialRun:true,wasmBinary:bytes,locateFile:p=>'runtime/'+p,printErr:message=>console.error(message)});
  runner=async request=>{
    const wire=JSON.stringify(request),size=module.lengthBytesUTF8(wire)+1,ptr=module._malloc(size);
    try{module.stringToUTF8(wire,ptr,size);const result=await module.ccall('vurigami_bench_request','number',['number'],[ptr],{async:true});return parseRunnerResponse(module.UTF8ToString(result));}
    finally{module._free(ptr);}
  };
  return runner;
}
$('run').onclick=async()=>{
  if(running||!capabilities.supported||!$('extrapolate').checked)return;
  $('consent').checked=false;
  if(config.submissionsEnabled)$('submit-status').textContent='Review your hardware details and complete the challenge to share this run.';
  running=true;stop=false;hidden=document.hidden;run=newRun('failed');render();status('Loading and checking the C++ WebAssembly runtime…');
  try{
    const call=await getRunner();
    if(!stop){
      status('Validating the device and checking timing support…');const actual=await call({op:'capabilities',allow_host_timing:true});run.runtimeCapabilities=actual;
      if(actual.status!=='ok')throw Error(actual.message||actual.status);
      if(actual.result.family==='portable-wgsl')run.benchmark.kernelFamily=manifest.suite.portableKernelFamily;
      if(actual.result.family==='matrix8-wgsl')run.benchmark.kernelFamily=manifest.suite.matrix8KernelFamily;
      const path=actual.result.subgroup_matrix?'Experimental subgroup matrix':'Portable WGSL';
      $('capability').textContent=`${path} · ${actual.result.selection_reason}. ${actual.result.timestamp_query?'GPU timing available.':'Host timing includes browser overhead.'}`;
      $('capability-details').textContent=JSON.stringify({...capabilities,runtime:actual.result},null,2);
      if(actual.result.description&&!$('gpu').value)$('gpu').value=actual.result.description;
      run.timing=actual.result.timestamp_query?'gpu':'host';
      const items=casesFor(manifest.suite);
      while(!stop && run.cases.length<items.length){
        const i=run.cases.length,item=items[i];
        status(`${i+1}/${items.length}: ${item.problem.orientation} ${item.problem.m} × ${item.problem.n} × ${item.problem.k}. Preparing, checking and timing…`);
        await new Promise(resolve=>requestAnimationFrame(()=>resolve()));
        if(stop)break;
        const response=await call({id:item.id,op:'benchmark',problem:item.problem,...manifest.suite.protocol,host_timing:run.timing==='host'});
        if(response.status==='timer_unavailable' && run.timing==='gpu' && !stop){
          run.timing='host';
          run.timingFallback={caseId:item.id,reason:response.message};
          run.cases=[];
          $('capability').textContent='GPU timestamps repeatedly returned zero. Restarting with host timing, including submission and completion overhead. These results cannot be ranked.';
          render();
          continue;
        }
        run.cases.push({...item,response});render();
        if(response.status!=='ok')throw Error(response.message||response.status);
      }
    }
    run.status=stop?'stopped':run.cases.every(c=>c.response.result?.status==='measured')?'complete':'failed';
    status(stop?'Stopped. You can download the partial run.':run.status==='complete'?'Finished. Inspect the timings or download the complete measurement record.':'Some cases could not be measured; see the result JSON.');
  }catch(e){run.error=String(e);run.status='failed';status(String(e),true);}
  finally{run.visibilityInterrupted=hidden;running=false;save();render();await leaderboard();}
};
$('stop').onclick=()=>{stop=true;status('Stopping after the current case completes.');controls();};
document.addEventListener('visibilitychange',()=>{if(running&&document.hidden)hidden=true;});
$('extrapolate').onchange=controls;$('consent').onchange=controls;
$('download').onclick=()=>{save();const blob=new Blob([JSON.stringify(run,null,2)+'\n'],{type:'application/json'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=`vurigami-${run.id}.json`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
const boardFilters={timing:$('timing-filter'),submatrix_type:$('submatrix-filter'),build_id:$('build-filter')};
const sortButtons=document.querySelectorAll('#board-scroll [data-sort]');
const textOrder=new Intl.Collator(undefined,{numeric:true,sensitivity:'base'});
const browserLabel=r=>[r.browser,r.os].filter(Boolean).join(' / ');
let boardRuns=null,sortKey=null,sortDirection=1;

function renderBoard(){
  const filters=Object.entries(boardFilters).filter(([,select])=>select.value!=='all');
  $('reset-board').disabled=!filters.length && !sortKey;
  for(const button of sortButtons){
    if(button.dataset.sort===sortKey)button.parentElement.setAttribute('aria-sort',sortDirection===1?'ascending':'descending');
    else button.parentElement.removeAttribute('aria-sort');
  }
  if(!boardRuns)return;
  // Preserve the server's per-family ranking and host order until a heading is selected.
  const visible=boardRuns.filter(r=>filters.every(([key,select])=>r[key]===select.value));
  if(sortKey)visible.sort((a,b)=>{
    let order;
    if(sortKey==='score')order=Number(a.score)-Number(b.score);
    else if(sortKey==='received_at')order=Date.parse(a.received_at)-Date.parse(b.received_at);
    else if(sortKey==='browser')order=textOrder.compare(browserLabel(a),browserLabel(b));
    else order=textOrder.compare(a[sortKey],b[sortKey]);
    return sortDirection*order;
  });
  const rows=visible.map(r=>{
    const row=document.createElement('tr');
    cell(row,r.gpu);
    cell(row,Number(r.score).toFixed(3),'number');
    cell(row,r.timing==='host'?'Host':'GPU');
    cell(row,r.submatrix_type.replaceAll('x','×'),'number').title=submatrixLabel(r.submatrix_type);
    cell(row,r.build_id.slice(0,12),'number').title=r.build_id;
    cell(row,browserLabel(r));cell(row,r.profile);
    cell(row,new Date(r.received_at).toLocaleDateString());cell(row,'').append(recordLink(r.id));
    return row;
  });
  $('leaderboard-rows').replaceChildren(...rows);
  $('board-scroll').scrollTop=0;
  const gpu=visible.filter(r=>r.timing==='gpu').length;
  $('leaderboard-status').textContent=rows.length
    ? `Showing ${rows.length} of ${boardRuns.length} · ${gpu} GPU · ${rows.length-gpu} host`
    : boardRuns.length?'No matching results. Change a filter or reset the view.':'No results for this suite yet.';
}
for(const select of Object.values(boardFilters))select.onchange=renderBoard;
for(const button of sortButtons)button.onclick=()=>{
  const key=button.dataset.sort;
  sortDirection=sortKey===key?-sortDirection:['score','received_at'].includes(key)?-1:1;
  sortKey=key;
  renderBoard();
};
$('reset-board').onclick=()=>{
  for(const select of Object.values(boardFilters))select.value='all';
  sortKey=null;
  $('board-scroll').scrollLeft=0;
  renderBoard();
};
async function leaderboard(){
  const current=++refreshId;
  if(!config.leaderboardEnabled){$('leaderboard-status').textContent='Community results are not connected.';return;}
  $('leaderboard-status').textContent='Loading community results…';
  try{
    const response=await fetch(endpoint('leaderboard?family=all&timing=all'));
    if(!response.ok)throw Error('Could not load community results');
    const data=await response.json();
    if(current!==refreshId)return;
    if(data.suiteId!==manifest.suite.id)throw Error('The results API returned a different benchmark suite.');
    boardRuns=data.runs;
    const builds=[...new Set(boardRuns.map(r=>r.build_id))].sort();
    const selected=boardFilters.build_id.value;
    boardFilters.build_id.replaceChildren(new Option('All','all'),...builds.map(id=>{
      const option=new Option(id.slice(0,12),id);
      option.title=id;
      return option;
    }));
    if(builds.includes(selected))boardFilters.build_id.value=selected;
    renderBoard();
  }catch(e){if(current===refreshId)$('leaderboard-status').textContent=String(e);}
}
$('refresh').onclick=leaderboard;
$('submission').addEventListener('toggle',async()=>{
  if(!$('submission').open||!config.submissionsEnabled||widget!==undefined)return;
  try{
    if(!window.turnstile)await new Promise((resolve,reject)=>{const s=document.createElement('script');s.src='https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit';s.onload=resolve;s.onerror=()=>reject(Error('Submission challenge could not load'));document.head.append(s);});
    widget=window.turnstile.render($('challenge'),{sitekey:config.turnstileSiteKey,action:'benchmark-submit',callback:t=>{token=t;controls();},'expired-callback':()=>{token=null;controls();},'error-callback':()=>{token=null;controls();}});
  }catch(e){$('submit-status').textContent=String(e);}
});
$('submit-form').onsubmit=async event=>{
  event.preventDefault();if($('submit').disabled)return;save();submitting=true;controls();$('submit-status').textContent='Submitting the anonymous measurement record…';
  try{
    const response=await fetch(endpoint('submit'),{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({run,turnstileToken:token})});
    const data=await response.json();
    if(!response.ok)throw Error(data.error||'Submission failed');
    submittedId=data.id;
    $('submit-status').textContent=data.ranked?'Submitted to the GPU leaderboard. ':'Submitted to the unranked host results. ';
    $('submit-status').append(recordLink(data.id));
    await leaderboard();
  }
  catch(e){$('submit-status').textContent=String(e);}
  finally{submitting=false;token=null;if(widget!==undefined)window.turnstile.reset(widget);controls();}
};
async function init(){
  manifest=await fetch('manifest.json',{cache:'no-cache'}).then(r=>{if(!r.ok)throw Error('Build manifest is unavailable');return r.json();});
  try{
    const settings=await (await fetch('config.json',{cache:'no-cache'})).json();
    if(settings.apiUrl){
      const api=new URL(settings.apiUrl);
      if(api.protocol!=='https:' && !['localhost','127.0.0.1'].includes(api.hostname))throw Error('Invalid API origin');
      apiOrigin=api.origin;
    }
    const response=await fetch(endpoint('config'));
    if(response.ok){
      const remote=await response.json();
      if(remote.buildId===manifest.buildId)config=remote;
      else {
        // Reads are checked against the suite ID. Submissions require the exact build.
        config={leaderboardEnabled:remote.leaderboardEnabled===true,submissionsEnabled:false};
        $('submit-status').textContent='Submissions are paused because the site and results API use different builds. Refresh after deployment.';
      }
    }
  }catch{ /* A standalone static build still supports local runs. */ }
  $('build-label').textContent=`${manifest.suite.id} · build ${manifest.buildId.slice(0,12)}`;
  const ua=navigator.userAgentData;
  $('browser').value=ua?.brands?.filter(x=>!/not.?a.?brand/i.test(x.brand)).map(x=>`${x.brand} ${x.version}`).join(', ')||navigator.userAgent.slice(0,120);
  $('os').value=ua?.platform||navigator.platform||'';
  try{const saved=JSON.parse(localStorage.getItem('vurigami:last-run'));if(saved){run=saved;for(const [key,id] of [['gpu','gpu'],['browser','browser'],['os','os'],['driver','driver'],['deviceType','device-type'],['powerSource','power']])if(saved.hardware?.[key])$(id).value=saved.hardware[key];}}catch{}
  render();await probe();render();
  if(config.submissionsEnabled)$('submit-status').textContent='Complete an uninterrupted run, review the public hardware details, and complete the submission challenge.';
  await leaderboard();
}
init().catch(e=>{status(`Initialization failed: ${e}`,true);$('capability').textContent='The benchmark could not initialize. Refresh the page or check that the Wasm site was packaged.';});
