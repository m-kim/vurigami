// Shared, dependency-free result contract used by the browser, Worker and tests.
// Validation checks internal consistency, not authenticity of client GPU timings.
export const RESULT_VERSION = 1;
export const MAX_BODY_BYTES = 262144;
const fail = message => { throw new Error(message); };
const positive = x => typeof x === 'number' && Number.isFinite(x) && x > 0;
const integer = x => Number.isSafeInteger(x) && x >= 0;
export function parseRunnerResponse(wire) {
  // The C++ protocol emits uint64 timestamps as JSON integer tokens. Preserve
  // them before JSON.parse can round them to JavaScript's 53-bit integer range.
  const safe=wire.replace(/"(?:\\.|[^"\\])*"|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?/g, token=>{
    if (/^-?\d+$/.test(token) && (BigInt(token)>9007199254740991n || BigInt(token)<-9007199254740991n)) return JSON.stringify(token);
    return token;
  });
  const result=JSON.parse(safe);
  if(result.result?.timestamp_ticks_ns)result.result.timestamp_ticks_ns=result.result.timestamp_ticks_ns.map(t=>t.map(String));
  return result;
}
export function median(values) {
  const a = [...values].sort((a,b) => a-b), n = a.length;
  if (!n || !a.every(positive)) fail('Invalid timing samples');
  return n % 2 ? a[(n-1)/2] : (a[n/2-1]+a[n/2])/2;
}
export function casesFor(suite) {
  return suite.shapes.flatMap(shape => suite.orientations.map(orientation => ({
    id: `${orientation}_m${shape.m}n${shape.n}k${shape.k}`,
    problem: {m: shape.m, n: shape.n, k: shape.k, orientation}, label: shape.label
  })));
}
export function inspectAdapter(adapter) {
  if (!adapter) return {supported:false, reasons:['No WebGPU adapter is available.']};
  const required = ['shader-f16','subgroups','chromium-experimental-subgroup-matrix','timestamp-query'];
  const reasons = required.filter(f => !adapter.features.has(f)).map(f => `Missing ${f}.`);
  const info = adapter.info || {};
  if (info.subgroupMinSize !== 32 || info.subgroupMaxSize !== 32)
    reasons.push('This kernel family requires fixed 32-lane subgroups.');
  return {supported: reasons.length===0, reasons};
}
export function summarizeCase(entry) {
  const r=entry.response?.result;
  if (entry.response?.status !== 'ok' || r?.status !== 'measured') return null;
  const p=entry.problem, p50=median(r.samples_us), mean=r.samples_us.reduce((a,b)=>a+b,0)/r.samples_us.length;
  return {id:entry.id, p50_us:p50, tflops:2*p.m*p.n*p.k/(p50*1e6),
    cv:Math.sqrt(r.samples_us.reduce((s,x)=>s+(x-mean)**2,0)/r.samples_us.length)/mean,
    kernel:r.kernel, extrapolated:!!r.extrapolated_profile};
}
export function summarizeRun(run, manifest) {
  if (run.schemaVersion !== RESULT_VERSION || !['complete','stopped','failed','unsupported'].includes(run.status)) fail('Unknown result contract');
  if (!run.benchmark || run.benchmark.suiteId!==manifest.suite.id || run.benchmark.buildId!==manifest.buildId ||
      run.benchmark.suiteSha256!==manifest.suiteSha256 || run.benchmark.kernelFamily!==manifest.suite.kernelFamily ||
      run.benchmark.precision!==manifest.suite.precision) fail('Workload or build does not match this deployment');
  if (!Array.isArray(run.cases) || run.cases.length>casesFor(manifest.suite).length) fail('Invalid case count');
  const expected=new Map(casesFor(manifest.suite).map(c=>[c.id,c])), seen=new Set(), summaries=[];
  for (const entry of run.cases) {
    const item=expected.get(entry.id);
    if (!item || seen.has(entry.id)) fail('Unknown or duplicate case');
    seen.add(entry.id);
    if (['m','n','k','orientation'].some(k=>entry.problem?.[k]!==item.problem[k])) fail('Case geometry mismatch');
    const s=summarizeCase(entry);
    if (!s) continue;
    const r=entry.response.result, protocol=manifest.suite.protocol;
    if (r.samples_us.length<protocol.samples || r.samples_us.length>64 || !r.samples_us.every(positive) ||
        !integer(r.repetitions) || r.repetitions<1 || r.repetitions>protocol.max_repetitions ||
        !Array.isArray(r.window_ns) || r.window_ns.length!==r.samples_us.length ||
        !Array.isArray(r.timestamp_ticks_ns) || r.timestamp_ticks_ns.length!==r.samples_us.length) fail('Invalid timing protocol');
    let total=0;
    r.samples_us.forEach((sample,i)=>{
      const window=r.window_ns[i], ticks=r.timestamp_ticks_ns[i];
      if (!integer(window) || window===0 || !Array.isArray(ticks) || ticks.length!==4) fail('Invalid GPU window');
      let t;
      try { t=ticks.map(x=>{if(typeof x!=='string'||!/^\d{1,20}$/.test(x))fail('Invalid timestamp');return BigInt(x);}); }
      catch { fail('Invalid timestamp'); }
      if(t.some((x,j)=>j&&x<t[j-1]) || t[3]-t[0]!==BigInt(window)) fail('GPU timestamp window mismatch');
      if (Math.abs(sample-window/(1000*r.repetitions))>Math.max(1e-8,sample*1e-8)) fail('Timing samples disagree with GPU windows');
      total+=window;
    });
    if (total<protocol.minimum_total_us*1000 || r.measured_gpu_ns!==total) fail('Minimum GPU measurement duration not reached');
    for (const key of ['correctness_before','correctness_after']) {
      const c=r[key];
      if (c?.guards_ok!==true || c.checked_elements!==2048 || !Number.isFinite(c.max_scaled_error) || c.max_scaled_error<0 || c.max_scaled_error>0.011 ||
          !Number.isFinite(c.max_absolute_error) || c.max_absolute_error<0) fail('Correctness checks failed');
    }
    if (typeof r.kernel!=='string' || r.kernel.length>100 || typeof r.extrapolated_profile!=='boolean') fail('Invalid kernel metadata');
    summaries.push(s);
  }
  const eligible=run.status==='complete' && run.visibilityInterrupted===false && seen.size===expected.size && summaries.length===expected.size;
  return {eligible, measured:summaries.length, total:expected.size, cases:summaries,
    score:eligible ? Math.exp(summaries.reduce((s,c)=>s+Math.log(c.tflops),0)/summaries.length) : null,
    profile:summaries.some(c=>c.extrapolated)?'extrapolated':'validated'};
}
export function validateSubmission(run, manifest) {
  if (!run || typeof run!=='object' || !/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(run.id||'')) fail('Invalid run ID');
  if (!Number.isFinite(Date.parse(run.createdAt))) fail('Invalid creation time');
  const summary=summarizeRun(run,manifest);
  if (!summary.eligible) fail('Only complete, uninterrupted, checked runs can be ranked');
  for(const [key,max] of [['gpu',120],['browser',120],['os',80],['driver',120],['deviceType',30],['powerSource',30]])
    if(typeof run.hardware?.[key]!=='string'||run.hardware[key].length>max||/[\x00-\x1f\x7f]/.test(run.hardware[key])) fail('Invalid hardware details');
  if (!run.hardware.gpu.trim()) fail('GPU description is required');
  if (typeof run.hardware.browser!=='string'||!run.hardware.browser.trim()) fail('Browser description is required');
  return summary;
}
