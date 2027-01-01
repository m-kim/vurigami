// Exercise the dashboard bundle in workerd. Only the external Turnstile service is stubbed.
import assert from 'node:assert/strict';
import {readFileSync,readdirSync} from 'node:fs';
import {createRequire} from 'node:module';
import {resolve} from 'node:path';
import {test} from 'node:test';
import {casesFor} from '../../site/public/benchmark-core.mjs';

const {Miniflare,convertV4MiniflareOptions}=createRequire(resolve('package.json'))('miniflare');
const read=path=>JSON.parse(readFileSync(path,'utf8'));
const config=read('wrangler.production.example.jsonc');
const manifest=read('dist/manifest.json');
const fixture=read('../tests/site/fixtures.json').validRun;
const origin=config.vars.SITE_ORIGIN,apiOrigin='https://worker.example';

function sample(){
  const run=structuredClone(fixture);
  run.id=crypto.randomUUID();
  Object.assign(run.benchmark,{buildId:manifest.buildId,suiteId:manifest.suite.id,suiteSha256:manifest.suiteSha256,
    kernelFamily:manifest.suite.portableKernelFamily,precision:manifest.suite.precision});
  run.cases=casesFor(manifest.suite).map(item=>{
    const response=structuredClone(fixture.cases[0].response);
    Object.assign(response.result,{timing:'gpu',family:'portable-wgsl',kernel:'portable_'+item.problem.orientation+'_m32n32k16_w1x1'});
    return {...item,response};
  });
  return run;
}

test('packaged Worker stores a complete suite, lists it and returns its exact JSON', async t=>{
  const mf=new Miniflare(convertV4MiniflareOptions({
    modules:true,script:readFileSync('../build/vurigami-cloudflare/worker.js','utf8'),compatibilityDate:config.compatibility_date,
    bindings:{...config.vars,TURNSTILE_SITE_KEY:'test-site',TURNSTILE_SECRET_KEY:'test-secret'},
    d1Databases:config.d1_databases.map(b=>b.binding),
    outboundService:async request=>{
      assert.equal(request.url,'https://challenges.cloudflare.com/turnstile/v0/siteverify');
      assert.deepEqual(await request.json(),{secret:'test-secret',response:'test-response'});
      return Response.json({success:true,action:'benchmark-submit',hostname:new URL(origin).hostname});
    }
  }));
  t.after(()=>mf.dispose());
  const db=await mf.getD1Database('DB');
  for(const file of readdirSync('migrations').filter(f=>f.endsWith('.sql')).sort()){
    const sql=readFileSync('migrations/'+file,'utf8');
    await db.batch(sql.split(';').map(q=>q.trim()).filter(Boolean).map(q=>db.prepare(q)));
  }
  const api=path=>mf.dispatchFetch(apiOrigin+'/api/'+path);
  const settings=await (await api('config')).json();
  assert.equal(settings.submissionsEnabled,true);
  assert.equal(settings.buildId,manifest.buildId);
  const submit=run=>mf.dispatchFetch(apiOrigin+'/api/submit',{method:'POST',headers:{origin,'Content-Type':'application/json'},
    body:JSON.stringify({run,turnstileToken:'test-response'})});
  const run=sample();
  const response=await submit(run);
  const receipt=await response.json();
  assert.equal(response.status,201,JSON.stringify(receipt));
  assert.equal(receipt.id,run.id);
  assert.equal((await submit(run)).status,409);
  const rows=await (await api('leaderboard?family='+run.benchmark.kernelFamily)).json();
  assert.deepEqual(rows.runs.map(r=>r.id),[run.id]);
  assert.equal(rows.runs[0].score,receipt.score);
  assert.deepEqual(await (await api('runs/'+run.id)).json(),run);
  const count=await db.prepare('SELECT COUNT(*) AS n FROM case_results WHERE run_id=?').bind(run.id).first('n');
  assert.equal(count,run.cases.length);
  const local=sample();
  local.timing='host';
  for(const entry of local.cases){
    const r=entry.response.result;
    r.timing='host';r.measured_host_ns=r.measured_gpu_ns;delete r.measured_gpu_ns;
    r.timestamp_ticks_ns=[];
  }
  const unranked=await submit(local);
  assert.equal(unranked.status,201);
  assert.equal(unranked.headers.get('Access-Control-Allow-Origin'),origin);
  assert.equal((await unranked.json()).ranked,false);
  const list=async timing=>(await (await api('leaderboard?family='+run.benchmark.kernelFamily+'&timing='+timing)).json()).runs;
  assert.deepEqual((await list('gpu')).map(r=>r.id),[run.id]);
  const hosts=await list('host');
  assert.deepEqual(hosts.map(r=>r.id),[local.id]);
  assert.equal(hosts[0].submatrix_type,'4x4x16');
  assert.deepEqual(await (await api('runs/'+local.id)).json(),local);
  assert.equal(await db.prepare('SELECT COUNT(*) AS n FROM run_records').first('n'),2);
  const eight=sample();
  eight.benchmark.kernelFamily=manifest.suite.matrix8KernelFamily;
  for(const {response:{result:r}} of eight.cases){
    r.family='matrix8-wgsl';r.kernel=r.kernel.replace('portable_','matrix8_');
  }
  const accepted=await submit(eight);
  assert.equal(accepted.status,201);
  assert.equal((await accepted.json()).submatrixType,'8x8x8');
  const view=await (await api('leaderboard?family='+eight.benchmark.kernelFamily+'&timing=all')).json();
  assert.deepEqual(view.runs.map(r=>[r.id,r.submatrix_type]),[[eight.id,'8x8x8']]);
  assert.equal((await (await api('leaderboard?family=all&timing=all')).json()).runs.length,3);
  // Cross a possible minute boundary without relying on a particular start time.
  let status;
  for(let i=0;i<13 && status!==429;i++)status=(await submit(local)).status;
  assert.equal(status,429);
});
