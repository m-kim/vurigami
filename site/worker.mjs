import manifest from './generated/manifest.json' with {type:'json'};
import {MAX_BODY_BYTES,validateSubmission} from './public/benchmark-core.mjs';

const json=(value,status=200)=>Response.json(value,{status,headers:{'Cache-Control':'no-store','X-Content-Type-Options':'nosniff'}});
const enabled=env=>env.SUBMISSIONS_ENABLED==='true'&&!!(env.DB&&(env.SUBMIT_LIMITER||env.SITE_ORIGIN)&&env.TURNSTILE_SECRET_KEY&&env.TURNSTILE_SITE_KEY);
class HttpError extends Error {constructor(status,message){super(message);this.status=status;}}
async function allowAttempt(request,env){
  const ip=request.headers.get('CF-Connecting-IP')||'local';
  if(env.SUBMIT_LIMITER)return (await env.SUBMIT_LIMITER.limit({key:ip})).success;
  // Dashboard-only deployments use a fixed minute window in D1. Store a
  // rotating keyed identifier so the counter does not contain the address.
  const minute=Math.floor(Date.now()/60000),encoder=new TextEncoder();
  const key=await crypto.subtle.importKey('raw',encoder.encode(env.TURNSTILE_SECRET_KEY),
    {name:'HMAC',hash:'SHA-256'},false,['sign']);
  const tag=await crypto.subtle.sign('HMAC',key,encoder.encode(`vurigami-limit/${minute}/${ip}`));
  const client=btoa(String.fromCharCode(...new Uint8Array(tag)));
  const [,counter]=await env.DB.batch([
    env.DB.prepare('DELETE FROM submission_limits WHERE minute < ?').bind(minute-1),
    env.DB.prepare(`INSERT INTO submission_limits(minute,client,attempts) VALUES(?,?,1)
      ON CONFLICT(minute,client) DO UPDATE SET attempts=attempts+1 WHERE attempts<6
      RETURNING attempts`).bind(minute,client)
  ]);
  return counter.results.length===1;
}
async function readBody(request){
  if(!request.headers.get('Content-Type')?.toLowerCase().startsWith('application/json'))throw new HttpError(415,'Expected application/json');
  if(Number(request.headers.get('Content-Length'))>MAX_BODY_BYTES)throw new HttpError(413,'Result is too large');
  if(!request.body)throw new HttpError(400,'Missing result');
  const reader=request.body.getReader();const chunks=[];let length=0;
  try{while(true){const {value,done}=await reader.read();if(done)break;length+=value.length;if(length>MAX_BODY_BYTES){await reader.cancel();throw new HttpError(413,'Result is too large');}chunks.push(value);}}
  finally{reader.releaseLock();}
  const bytes=new Uint8Array(length);let offset=0;for(const chunk of chunks){bytes.set(chunk,offset);offset+=chunk.length;}
  try{return JSON.parse(new TextDecoder().decode(bytes));}catch{throw new HttpError(400,'Invalid JSON');}
}
// Dependency injection is only for offline tests. Production always uses the
// platform fetch and the bundled, build-generated workload manifest.
export function createHandler(deployment=manifest,verifyFetch=fetch){
  async function handle(request,env,siteOrigin){
    const url=new URL(request.url),path=url.pathname;
    try{
      if(path==='/api/config'&&request.method==='GET')return json({submissionsEnabled:enabled(env),leaderboardEnabled:!!env.DB,turnstileSiteKey:enabled(env)?env.TURNSTILE_SITE_KEY:null,buildId:deployment.buildId});
      if(path==='/api/leaderboard'&&request.method==='GET'){
        if(!env.DB)return json({runs:[]});
        const {id:suiteId,precision,kernelFamily,portableKernelFamily,matrix8KernelFamily}=deployment.suite;
        const requested=url.searchParams.get('family');
        const families=[kernelFamily,portableKernelFamily??kernelFamily,matrix8KernelFamily??kernelFamily];
        const family=requested==='all'||families.includes(requested)?requested:kernelFamily;
        const source=url.searchParams.get('timing');
        const timing=['host','all'].includes(source)?source:'gpu';
        // Rank within each family across builds of the same suite version.
        // Apply the limit independently so GPU runs cannot crowd out host runs.
        const {results:runs}=await env.DB.prepare(`WITH grouped AS (
          SELECT id, build_id, kernel_family, gpu, browser, os, device_type, power_source,
                 score, profile, received_at, timing, submatrix_type,
                 ROW_NUMBER() OVER (PARTITION BY timing, kernel_family ORDER BY
                   CASE WHEN timing='gpu' THEN score END DESC,
                   CASE WHEN timing='gpu' THEN received_at END ASC, received_at DESC, id) AS position
          FROM runs WHERE suite_id = ? AND precision = ?
            AND kernel_family IN (?, ?, ?) AND (? = 'all' OR kernel_family = ?)
            AND (? = 'all' OR timing = ?)
        )
        SELECT id, build_id, kernel_family, gpu, browser, os, device_type, power_source,
               score, profile, received_at, timing, submatrix_type
        FROM grouped WHERE position <= 100
        ORDER BY timing, CASE WHEN timing='gpu' THEN kernel_family END,
                 CASE WHEN timing='gpu' THEN position END, received_at DESC, id`)
          .bind(suiteId,precision,...families,family,family,timing,timing).all();
        return json({suiteId,kernelFamily:family,timing,ranked:timing==='gpu',selfReported:true,runs});
      }
      if(/^\/api\/runs\/[0-9a-f-]{36}$/i.test(path)&&request.method==='GET'){
        if(!env.DB)throw new HttpError(503,'Result storage is not connected');
        const row=await env.DB.prepare('SELECT raw_key, payload FROM runs LEFT JOIN run_records ON run_id=id WHERE id = ?').bind(path.split('/').pop()).first();
        if(!row)throw new HttpError(404,'Result not found');
        const payload=row.payload??(await env.RAW_RESULTS?.get(row.raw_key))?.body;
        if(!payload)throw new HttpError(404,'Result record not found');
        return new Response(payload,{headers:{'Content-Type':'application/json','Content-Disposition':'attachment; filename="vurigami-result.json"','Cache-Control':'no-store','X-Content-Type-Options':'nosniff'}});
      }
      if(path==='/api/submit'&&request.method==='POST'){
        if(!enabled(env))throw new HttpError(503,'Public submissions are not configured');
        if(request.headers.get('Origin')!==siteOrigin)throw new HttpError(403,'Submit from the benchmark website');
        if(!await allowAttempt(request,env))throw new HttpError(429,'Too many submissions. Please try again later.');
        const body=await readBody(request);let summary;
        try{summary=validateSubmission(body?.run,deployment);}catch(e){throw new HttpError(400,e.message);}
        if(typeof body.turnstileToken!=='string'||body.turnstileToken.length<1||body.turnstileToken.length>2048)throw new HttpError(400,'Complete the submission challenge');
        let verification;
        try{
          const response=await verifyFetch('https://challenges.cloudflare.com/turnstile/v0/siteverify',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({secret:env.TURNSTILE_SECRET_KEY,response:body.turnstileToken}),signal:AbortSignal.timeout(10000)});
          if(!response.ok)throw Error('Challenge service unavailable');verification=await response.json();
        }catch{throw new HttpError(503,'Submission challenge could not be verified. Please try again.');}
        if(!verification.success||verification.action!=='benchmark-submit'||verification.hostname!==new URL(siteOrigin).hostname)throw new HttpError(403,'Submission challenge failed');
        const run=body.run,h=run.hardware;
        if(await env.DB.prepare('SELECT id FROM runs WHERE id = ?').bind(run.id).first())throw new HttpError(409,'This run has already been submitted');
        // Every attempt has its own object key, so a failed or concurrent insert
        // can remove only its own object, never an already accepted run's data.
        const rawKey=`runs/${run.id}/${crypto.randomUUID()}.json`,received=new Date().toISOString();
        const payload=JSON.stringify(run);
        if(env.RAW_RESULTS)await env.RAW_RESULTS.put(rawKey,payload,{httpMetadata:{contentType:'application/json'}});
        try{
          const statements=[env.DB.prepare('INSERT INTO runs (id, received_at, build_id, suite_id, kernel_family, precision, gpu, browser, os, driver, device_type, power_source, profile, score, raw_key, timing, submatrix_type) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)')
            .bind(run.id,received,deployment.buildId,deployment.suite.id,run.benchmark.kernelFamily,deployment.suite.precision,h.gpu,h.browser,h.os,h.driver,h.deviceType,h.powerSource,summary.profile,summary.score,rawKey,summary.timing,summary.submatrixType)];
          if(!env.RAW_RESULTS)statements.push(env.DB.prepare('INSERT INTO run_records (run_id, payload) VALUES (?, ?)').bind(run.id,payload));
          for(const c of summary.cases)statements.push(env.DB.prepare('INSERT INTO case_results (run_id, case_id, median_us, tflops, cv, kernel, extrapolated) VALUES (?, ?, ?, ?, ?, ?, ?)').bind(run.id,c.id,c.p50_us,c.tflops,c.cv,c.kernel,c.extrapolated?1:0));
          await env.DB.batch(statements);
        }catch{
          await env.RAW_RESULTS?.delete(rawKey);
          if(await env.DB.prepare('SELECT id FROM runs WHERE id = ?').bind(run.id).first())throw new HttpError(409,'This run has already been submitted');
          throw new HttpError(503,'Result storage failed. You can download your result and retry later.');
        }
        return json({id:run.id,score:summary.score,timing:summary.timing,ranked:summary.eligible,submatrixType:summary.submatrixType,selfReported:true},201);
      }
      if(path.startsWith('/api/'))throw new HttpError(404,'Unknown API route or method');
      return env.ASSETS?await env.ASSETS.fetch(request):json({error:'Unknown route'},404);
    }catch(e){return json({error:e instanceof HttpError?e.message:'The service is temporarily unavailable'},e instanceof HttpError?e.status:503);}
  }
  return async (request,env)=>{
    const url=new URL(request.url);
    const siteOrigin=env.SITE_ORIGIN||url.origin;
    const origin=request.headers.get('Origin');
    if(!url.pathname.startsWith('/api/'))return handle(request,env,siteOrigin);
    if(origin && origin!==siteOrigin)return json({error:'Submit from the benchmark website'},403);
    const response=request.method==='OPTIONS'?new Response(null,{status:204}):await handle(request,env,siteOrigin);
    response.headers.set('Vary','Origin');
    if(origin===siteOrigin){
      response.headers.set('Access-Control-Allow-Origin',siteOrigin);
      response.headers.set('Access-Control-Allow-Methods','GET, POST, OPTIONS');
      response.headers.set('Access-Control-Allow-Headers','Content-Type');
    }
    return response;
  };
}
export default {fetch:createHandler()};
