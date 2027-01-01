import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync,readdirSync} from 'node:fs';
import {DatabaseSync} from 'node:sqlite';
import {createHandler} from '../../site/worker.mjs';
import {MAX_BODY_BYTES} from '../../site/public/benchmark-core.mjs';
const fixture=JSON.parse(readFileSync(new URL('fixtures.json',import.meta.url))),{manifest,validRun}=fixture;
function environment(){
  const sqlite=new DatabaseSync(':memory:'),migrations=new URL('../../site/migrations/',import.meta.url);
  for(const file of readdirSync(migrations).filter(f=>f.endsWith('.sql')).sort())sqlite.exec(readFileSync(new URL(file,migrations),'utf8'));
  const db={prepare(sql){const s=sqlite.prepare(sql);return {bind(...args){return {first:async()=>s.get(...args)||null,all:async()=>({results:s.all(...args)}),run:()=>s.run(...args)};}};},
    async batch(statements){sqlite.exec('BEGIN');try{for(const s of statements)s.run();sqlite.exec('COMMIT');}catch(e){sqlite.exec('ROLLBACK');throw e;}}};
  const objects=new Map(),env={DB:db,RAW_RESULTS:{async put(k,v){objects.set(k,v);},async get(k){return objects.has(k)?{body:objects.get(k)}:null;},async delete(k){objects.delete(k);}},
    SUBMISSIONS_ENABLED:'true',TURNSTILE_SITE_KEY:'public-key',TURNSTILE_SECRET_KEY:'private-test-key',SUBMIT_LIMITER:{async limit(){return {success:true};}},ASSETS:{async fetch(){return new Response('static asset');}}};
  return {env,sqlite,objects};
}
const challenge=async()=>Response.json({success:true,action:'benchmark-submit',hostname:'benchmark.example'});
function request(run=validRun,opts={}){
  return new Request('https://benchmark.example/api/submit',{method:'POST',headers:{Origin:'https://benchmark.example','Content-Type':'application/json',...opts.headers},body:opts.body??JSON.stringify({run,turnstileToken:'one-use-token'})});
}
test('complete submission persists raw JSON plus transactional SQL summaries, then lists and downloads',async()=>{
  const {env,sqlite,objects}=environment();let verification;
  const handler=createHandler(manifest,async(u,o)=>{verification={u,body:JSON.parse(o.body)};return challenge();});
  const response=await handler(request(),env);assert.equal(response.status,201);const result=await response.json();assert.ok(Math.abs(result.score-fixture.expected.score)<1e-14);
  assert.equal(verification.body.secret,'private-test-key');assert.equal(objects.size,1);
  assert.equal(sqlite.prepare('SELECT COUNT(*) AS n FROM runs').get().n,1);assert.equal(sqlite.prepare('SELECT COUNT(*) AS n FROM case_results').get().n,2);
  const raw=JSON.parse([...objects.values()][0]);assert.equal(raw.cases[0].response.result.timestamp_ticks_ns[0][0],validRun.cases[0].response.result.timestamp_ticks_ns[0][0]);assert.equal(raw.turnstileToken,undefined);
  const list=await (await handler(new Request('https://benchmark.example/api/leaderboard'),env)).json();assert.equal(list.runs.length,1);assert.equal(list.selfReported,true);
  const download=await handler(new Request(`https://benchmark.example/api/runs/${validRun.id}`),env);assert.equal(download.status,200);assert.equal((await download.json()).id,validRun.id);
  sqlite.close();
});
test('leaderboard groups builds by suite version and precision while submissions require the live build',async()=>{
  const {env,sqlite}=environment(),handler=createHandler(manifest,challenge),run=structuredClone(validRun);run.score=1e9;
  assert.equal((await handler(request(run),env)).status,201);
  const row=sqlite.prepare('SELECT score FROM runs').get();assert.ok(Math.abs(row.score-fixture.expected.score)<1e-14);
  const other=createHandler({...manifest,buildId:'c'.repeat(64)},challenge);
  const list=async handler=>(await (await handler(new Request('https://benchmark.example/api/leaderboard'),env)).json()).runs;
  assert.deepEqual((await list(other)).map(r=>[r.id,r.build_id]),[[run.id,manifest.buildId]]);
  for(const change of [{id:'another-version'},{precision:'another-precision'}]){
    const different=createHandler({...manifest,suite:{...manifest.suite,...change}},challenge);
    assert.deepEqual(await list(different),[]);
  }
  assert.equal((await other(request(run),env)).status,400);
  sqlite.close();
});
test('duplicate run IDs cannot overwrite accepted raw records',async()=>{
  const {env,sqlite,objects}=environment(),handler=createHandler(manifest,challenge);
  assert.equal((await handler(request(),env)).status,201);const original=[...objects.entries()];
  const run=structuredClone(validRun);run.hardware.gpu='changed';assert.equal((await handler(request(run),env)).status,409);assert.deepEqual([...objects.entries()],original);sqlite.close();
});
test('database failure rolls back all summaries and removes only the new raw object',async()=>{
  const {env,sqlite,objects}=environment(),handler=createHandler(manifest,challenge);objects.set('existing','keep');
  sqlite.exec("CREATE TRIGGER fail_case BEFORE INSERT ON case_results BEGIN SELECT RAISE(ABORT, 'forced failure'); END;");
  assert.equal((await handler(request(),env)).status,503);assert.deepEqual([...objects.entries()],[['existing','keep']]);assert.equal(sqlite.prepare('SELECT COUNT(*) AS n FROM runs').get().n,0);sqlite.close();
});
test('server fails closed without deployment bindings or submission opt-in',async()=>{
  const handler=createHandler(manifest,challenge);
  for(const key of ['DB','SUBMIT_LIMITER','TURNSTILE_SITE_KEY','TURNSTILE_SECRET_KEY','SUBMISSIONS_ENABLED']){
    const {env,sqlite}=environment();delete env[key];assert.equal((await handler(request(),env)).status,503);
    const config=await (await handler(new Request('https://benchmark.example/api/config'),env)).json();assert.equal(config.submissionsEnabled,false);assert.equal(config.turnstileSiteKey,null);sqlite.close();
  }
});
test('challenge is checked server-side for success, hostname and action',async()=>{
  for(const answer of [{success:false},{success:true,hostname:'elsewhere',action:'benchmark-submit'},{success:true,hostname:'benchmark.example',action:'other'}]){
    const {env,sqlite,objects}=environment(),handler=createHandler(manifest,async()=>Response.json(answer));assert.equal((await handler(request(),env)).status,403);assert.equal(objects.size,0);sqlite.close();
  }
});
test('reject cross-origin, oversized, invalid, missing and rate-limited requests',async()=>{
  const {env,sqlite,objects}=environment(),handler=createHandler(manifest,challenge);
  assert.equal((await handler(request(validRun,{headers:{Origin:'https://other.example'}}),env)).status,403);
  assert.equal((await handler(request(validRun,{body:'x'.repeat(MAX_BODY_BYTES+1)}),env)).status,413);
  assert.equal((await handler(request(validRun,{headers:{'Content-Length':String(MAX_BODY_BYTES+1)}}),env)).status,413);
  assert.equal((await handler(request(validRun,{body:'{'}),env)).status,400);
  assert.equal((await handler(request(validRun,{headers:{'Content-Type':'text/plain'}}),env)).status,415);
  const run=structuredClone(validRun);run.visibilityInterrupted=true;assert.equal((await handler(request(run),env)).status,400);
  env.SUBMIT_LIMITER.limit=async()=>({success:false});assert.equal((await handler(request(),env)).status,429);assert.equal(objects.size,0);sqlite.close();
});
test('GPU labels are bound SQL parameters, not SQL source',async()=>{
  const {env,sqlite}=environment(),handler=createHandler(manifest,challenge),run=structuredClone(validRun);run.hardware.gpu="GPU'); DROP TABLE runs;--";
  assert.equal((await handler(request(run),env)).status,201);assert.equal(sqlite.prepare('SELECT gpu FROM runs').get().gpu,run.hardware.gpu);sqlite.close();
});
test('API errors do not disclose database or credential details',async()=>{
  const {env,sqlite}=environment();env.DB.prepare=()=>{throw Error('private-test-key internal SQL failure');};
  const response=await createHandler(manifest,challenge)(new Request('https://benchmark.example/api/leaderboard'),env);assert.equal(response.status,503);assert.doesNotMatch(await response.text(),/private-test-key|SQL/);sqlite.close();
});

test('8x8x8 submissions have a distinct family and require matching kernels',async()=>{
  const {env,sqlite}=environment(),deployment=structuredClone(manifest),run=structuredClone(validRun);
  deployment.suite.matrix8KernelFamily='matrix8-v1';
  const handler=createHandler(deployment,challenge);
  run.benchmark.kernelFamily=deployment.suite.matrix8KernelFamily;
  assert.equal((await handler(request(run),env)).status,400);
  for(const entry of run.cases){
    const r=entry.response.result;
    r.family='matrix8-wgsl';r.kernel='matrix8_'+r.kernel;
  }
  const wrong=structuredClone(run);
  wrong.benchmark.kernelFamily=manifest.suite.kernelFamily;
  assert.equal((await handler(request(wrong),env)).status,400);
  const receipt=await handler(request(run),env);
  assert.equal(receipt.status,201);
  assert.equal((await receipt.json()).submatrixType,'8x8x8');
  const list=async family=>(await (await handler(new Request('https://benchmark.example/api/leaderboard?family='+family),env)).json()).runs;
  assert.deepEqual(await list(manifest.suite.kernelFamily),[]);
  for(const filter of ['matrix8-v1','all']){
    const rows=await list(filter);
    assert.deepEqual(rows.map(r=>[r.id,r.submatrix_type]),[[run.id,'8x8x8']]);
  }
  sqlite.close();
});

test('portable GPU timings have a separate leaderboard',async()=>{
  const {env,sqlite}=environment(),deployment=structuredClone(manifest),run=structuredClone(validRun);
  deployment.suite.portableKernelFamily='portable-v1';
  const handler=createHandler(deployment,challenge);
  for(const entry of run.cases){
    const r=entry.response.result;
    r.family='portable-wgsl';r.kernel='portable_'+r.kernel;
  }
  assert.equal((await handler(request(run),env)).status,400);
  run.benchmark.kernelFamily='portable-v1';
  assert.equal((await handler(request(run),env)).status,201);
  const list=async suffix=>(await (await handler(new Request('https://benchmark.example/api/leaderboard'+suffix),env)).json()).runs;
  assert.equal((await list('')).length,0);
  assert.equal((await list('?family=portable-v1')).length,1);
  const matrix={...validRun,id:crypto.randomUUID()};
  assert.equal((await handler(request(matrix),env)).status,201);
  assert.deepEqual((await list('')).map(r=>r.id),[matrix.id]);
  assert.deepEqual((await list('?family=portable-v1')).map(r=>r.id),[run.id]);
  const all=await list('?family=all&timing=all');
  assert.deepEqual(new Set(all.map(r=>r.id)),new Set([run.id,matrix.id]));
  sqlite.close();
});

test('separate frontend origin gets CORS and Turnstile verification for the site hostname',async()=>{
  const {env,sqlite}=environment();
  env.SITE_ORIGIN='https://frontend.example';
  const handler=createHandler(manifest,async()=>Response.json({success:true,action:'benchmark-submit',hostname:'frontend.example'}));
  const preflight=await handler(new Request('https://benchmark.example/api/submit',{method:'OPTIONS',headers:{Origin:env.SITE_ORIGIN}}),env);
  assert.equal(preflight.status,204);
  assert.equal(preflight.headers.get('Access-Control-Allow-Origin'),env.SITE_ORIGIN);
  assert.equal((await handler(request(),env)).status,403);
  const accepted=await handler(request(validRun,{headers:{Origin:env.SITE_ORIGIN}}),env);
  assert.equal(accepted.status,201);
  assert.equal(accepted.headers.get('Access-Control-Allow-Origin'),env.SITE_ORIGIN);
  sqlite.close();
});
test('D1-only mode rolls back the JSON and all summaries on a failed case',async()=>{
  const {env,sqlite}=environment();delete env.RAW_RESULTS;
  sqlite.exec("CREATE TRIGGER fail_case BEFORE INSERT ON case_results BEGIN SELECT RAISE(ABORT, 'forced failure'); END;");
  assert.equal((await createHandler(manifest,challenge)(request(),env)).status,503);
  for(const table of ['runs','case_results','run_records'])assert.equal(sqlite.prepare('SELECT count(*) AS n FROM '+table).get().n,0);
  sqlite.close();
});

test('combined leaderboard includes unranked host results after GPU results across build changes',async()=>{
  const {env,sqlite}=environment(),handler=createHandler(manifest,challenge);
  const host=structuredClone(validRun);
  host.id=crypto.randomUUID();
  host.timing='host';
  for(const {response:{result:r}} of host.cases){
    r.timing='host';r.timestamp_ticks_ns=[];r.measured_host_ns=r.measured_gpu_ns;
    delete r.measured_gpu_ns;
  }
  assert.equal((await handler(request(host),env)).status,201);
  assert.equal((await handler(request(),env)).status,201);
  const other=createHandler({...manifest,buildId:'c'.repeat(64)},challenge);
  const list=async query=>(await (await other(new Request('https://benchmark.example/api/leaderboard?'+query),env)).json());
  const newer=structuredClone(validRun);
  newer.id=crypto.randomUUID();
  newer.benchmark.buildId='c'.repeat(64);
  assert.equal((await other(request(newer),env)).status,201);
  const combined=await list('timing=all&family=all');
  assert.deepEqual(combined.runs.map(r=>r.timing),['gpu','gpu','host']);
  assert.deepEqual(new Set(combined.runs.map(r=>r.build_id)),new Set([manifest.buildId,newer.benchmark.buildId]));
  assert.equal(combined.ranked,false);
  assert.deepEqual((await list('timing=host')).runs.map(r=>r.id),[host.id]);
  sqlite.close();
});
