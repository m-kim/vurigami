import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {casesFor,inspectAdapter,parseRunnerResponse,summarizeRun,validateSubmission,median} from '../../site/public/benchmark-core.mjs';
const fixture=JSON.parse(readFileSync(new URL('fixtures.json',import.meta.url))),{manifest,validRun}=fixture;

test('language-neutral fixture: fixed numerical expectations',()=>{
  const summary=validateSubmission(validRun,manifest);
  for(const key of ['eligible','measured','profile'])assert.equal(summary[key],fixture.expected[key]);
  assert.ok(Math.abs(summary.score-fixture.expected.score)<1e-14);
  for(const c of summary.cases){assert.equal(c.p50_us,80);assert.equal(c.cv,0);}
  assert.equal(casesFor(manifest.suite).length,2);
});
for(const mutation of fixture.reject)test('reject fixture: '+mutation.name,()=>{
  const run=structuredClone(validRun);let at=run;for(const key of mutation.path.slice(0,-1))at=at[key];at[mutation.path.at(-1)]=mutation.value;
  assert.throws(()=>validateSubmission(run,manifest));
});
test('raw C++ uint64 JSON timestamps survive JavaScript without rounding',()=>{
  const raw='{"result":{"timestamp_ticks_ns":[[1798297728577600512,1798297728577601512,1798297728657599512,1798297728657600512]],"samples_us":[80]},"text":"escaped \\" 1798297728577600512"}';
  const parsed=parseRunnerResponse(raw);
  assert.equal(parsed.result.timestamp_ticks_ns[0][3],'1798297728657600512');
  assert.equal(BigInt(parsed.result.timestamp_ticks_ns[0][3])-BigInt(parsed.result.timestamp_ticks_ns[0][0]),80000000n);
  assert.equal(parsed.result.samples_us[0],80);assert.equal(parsed.text,'escaped " 1798297728577600512');
});
test('small timestamp integers are normalized to decimal strings',()=>assert.deepEqual(parseRunnerResponse('{"result":{"timestamp_ticks_ns":[[1,2,3,4]]}}').result.timestamp_ticks_ns,[['1','2','3','4']]));
test('median does not mutate raw samples and handles even counts',()=>{const values=[4,1,2,3];assert.equal(median(values),2.5);assert.deepEqual(values,[4,1,2,3]);assert.throws(()=>median([]));});
test('incomplete, duplicate, skipped and unknown cases cannot rank',()=>{
  let run=structuredClone(validRun);run.cases.pop();assert.equal(summarizeRun(run,manifest).eligible,false);
  run=structuredClone(validRun);run.cases[1]=structuredClone(run.cases[0]);assert.throws(()=>summarizeRun(run,manifest));
  run=structuredClone(validRun);run.cases[0].id='other';assert.throws(()=>summarizeRun(run,manifest));
  run=structuredClone(validRun);run.cases[0].response={status:'ok',result:{status:'excluded',reason:'memory budget'}};assert.equal(summarizeRun(run,manifest).eligible,false);
});
test('minimum duration is computed from raw windows, not client duration claim',()=>{
  const run=structuredClone(validRun),r=run.cases[0].response.result;
  r.repetitions=1;r.samples_us.fill(1);r.window_ns.fill(1000);r.measured_gpu_ns=7000;
  r.timestamp_ticks_ns=r.timestamp_ticks_ns.map(t=>[t[0],t[0],t[0],String(BigInt(t[0])+1000n)]);
  assert.throws(()=>validateSubmission(run,manifest),/duration/);
});
test('invalid and nonmonotonic timing windows are rejected',()=>{
  for(const value of [NaN,Infinity,0,-1]){const run=structuredClone(validRun);run.cases[0].response.result.samples_us[0]=value;assert.throws(()=>validateSubmission(run,manifest));}
  const run=structuredClone(validRun);run.cases[0].response.result.timestamp_ticks_ns[0][1]='0';assert.throws(()=>validateSubmission(run,manifest));
});
test('baseline WebGPU runs locally without subgroup features or timestamps',()=>{
  assert.equal(inspectAdapter(null).supported,false);
  const adapter={features:new Set(),info:{}};
  assert.deepEqual(inspectAdapter(adapter),{supported:true,reasons:[],gpuTimestamps:false});
  adapter.info.subgroupMaxSize=64;
  adapter.features.add('timestamp-query');
  assert.deepEqual(inspectAdapter(adapter),{supported:true,reasons:[],gpuTimestamps:true});
});
test('host measurements are inspectable but cannot be ranked',()=>{
  const run=structuredClone(validRun);
  run.runtimeCapabilities={result:{timestamp_query:false}};
  for(const entry of run.cases){
    const r=entry.response.result;
    r.timing='host';r.timestamp_ticks_ns=[];r.measured_host_ns=r.measured_gpu_ns;
    delete r.measured_gpu_ns;
  }
  const summary=summarizeRun(run,manifest);
  assert.equal(summary.measured,2);
  assert.equal(summary.eligible,false);
  assert.equal(validateSubmission(run,manifest).timing,'host');
  // An adapter can expose timestamp-query yet return zero for completed work.
  run.runtimeCapabilities.result.timestamp_query=true;
  run.timing='host';
  assert.equal(summarizeRun(run,manifest).eligible,false);
  assert.equal(validateSubmission(run,manifest).timing,'host');
  run.cases[0].response.result.timing='gpu';
  assert.throws(()=>summarizeRun(run,manifest),/Inconsistent timing source/);
});
