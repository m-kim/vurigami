#!/usr/bin/env python3
"""Benchmark saved model GEMMs through direct Vulkan, C++ Dawn or browser WebAssembly."""
import argparse
from collections import Counter
from contextlib import contextmanager
import csv
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import threading
import time
from browser_session import Browser
ROOT=Path(__file__).resolve().parents[2]

def csv_read(path):return list(csv.DictReader(path.open()))
def csv_write(path,rows):
    if not rows:return
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),extrasaction='ignore');w.writeheader();w.writerows(rows)
def corpus():
    memberships=[];excluded=[];sources=[]
    def add(model,row,weight,kind,path):
        m,n,k=(int(row[x]) for x in ['M','N','K']);phase=row.get('phase','tokens_'+str(m))
        if m==1 or int(row.get('batch',1))!=1:
            excluded.append(dict(model=model,phase=phase,M=m,N=n,K=k,reason='decode/GEMV or batched operation outside aligned GEMM prototype',source=str(path)));return
        for orientation in ['TN','NT']:
            memberships.append(dict(model=model,phase=phase,id=f'{orientation}_m{n}n{m}k{k}',orientation=orientation,m=n,n=m,k=k,weight=weight,weight_kind=kind,source=str(path),source_id=row.get('id','')))
    original=Path('workloads/canonical/problems.csv');sources.append(original)
    for row in csv_read(ROOT/original):add('smollm2-135m',row,int(row['frequency']),'traced_calls',original)
    for extra in ['workloads/prototype/holdout.csv','workloads/vulkan-v2/holdout.csv']:
        path=Path(extra);sources.append(path)
        for row in csv_read(ROOT/path):add('smollm2-135m',row,int(row['frequency']),'traced_calls_holdout',path)
    for name in ['cross-model','model-suite']:
        path=Path('workloads')/name/('membership_audited.csv' if name=='model-suite' else 'membership.csv');sources.append(path)
        for row in csv_read(ROOT/path):add(row['model'],row,int(row['frequency']),'traced_calls',path)
    path=Path('workloads/larger-gemm/membership.csv');sources.append(path)
    for row in csv_read(ROOT/path):add(row['model'],row,int(row['weight_tensor_count']),'architectural_projection_count',path)
    path=Path('workloads/tile256/membership.json');sources.append(path)
    for row in json.loads((ROOT/path).read_text()):
        add(row['model'],dict(M=row['M'],N=row['N'],K=row['K'],phase='tokens_'+str(row['M']),id=row['problem_id']),1,'representative_layer_tensor',path)
    for file in ['workloads/tile256/excluded.json','workloads/tile256/models.json']:
        sources.append(Path(file))
    for item in json.loads((ROOT/'workloads/tile256/excluded.json').read_text()):excluded.append(dict(item,source='workloads/tile256/excluded.json'))
    for item in json.loads((ROOT/'workloads/tile256/models.json').read_text()):
        if item.get('status')=='metadata_unavailable':excluded.append(dict(model=item['id'],reason='metadata unavailable; no matrix dimensions',source='workloads/tile256/models.json'))
    sources.extend(Path(p) for p in ['workloads/cross-model/models.json','workloads/model-suite/models.json','workloads/larger-models/models.json','workloads/canonical/summary.json'])
    requests={m['id']:dict(id=m['id'],op='benchmark',problem={k:m[k] for k in ['m','n','k','orientation']}) for m in memberships}
    return memberships,requests,excluded,sources

@contextmanager
def native(adapter,out,engine='dawn'):
    env=dict(os.environ);env['VURIGAMI_ALLOW_NVIDIA_F16_WORKAROUND']='1'
    with (out/(engine+'.stderr.log')).open('w') as log:
        process=subprocess.Popen([str(adapter.resolve())],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,env=env,bufsize=1)
        def call(request):
            process.stdin.write(json.dumps(request)+'\n');process.stdin.flush();line=process.stdout.readline()
            if not line:raise RuntimeError(engine+' adapter exited '+str(process.poll()))
            return json.loads(line)
        try:yield call
        finally:
            process.stdin.close()
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:process.terminate();process.wait(timeout=10)

def telemetry(stop,path):
    with path.open('w') as f:
        f.write('utc, pstate, temperature_c, power_w, sm_mhz, memory_used_mib, utilization_pct\n')
        while not stop.is_set():
            p=subprocess.run(['nvidia-smi','--query-gpu=pstate,temperature.gpu,power.draw,clocks.sm,memory.used,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True)
            f.write(datetime.now(timezone.utc).isoformat()+', '+(p.stdout.strip() if p.returncode==0 else 'unavailable')+'\n');f.flush();stop.wait(2)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--engine',choices=['browser','dawn','vulkan'],required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--build',type=Path,default=ROOT/'build/wasm');parser.add_argument('--adapter',type=Path,default=None);parser.add_argument('--samples',type=int,default=7);parser.add_argument('--max-repetitions',type=int,default=4096);parser.add_argument('--target-us',type=int,default=20000);parser.add_argument('--smoke',action='store_true');parser.add_argument('--case-list',type=Path,help='File with one existing case ID per line');parser.add_argument('--minimum-total-us',type=int,default=0,help='Minimum accumulated measured GPU time per case');args=parser.parse_args()
    if args.adapter is None:args.adapter=ROOT/('build/combined/tools/vulkan/vurigami_vulkan_bench' if args.engine=='vulkan' else 'build/webgpu-native/tools/webgpu/vurigami_webgpu_bench')
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    members,requests,excluded,sources=([],{},[],[]) if args.smoke else corpus();models=sorted({x['model'] for x in members})
    if args.smoke:
        requests={}
        for o in ['TN','NT']:
            for m,n,k in [(96,32,640),(32,32,8192),(8192,128,2048)]:
                ident=f'{o}_m{m}n{n}k{k}';requests[ident]=dict(id=ident,op='benchmark',problem=dict(m=m,n=n,k=k,orientation=o))
    if args.case_list:
        chosen=args.case_list.read_text().splitlines();assert len(chosen)==len(set(chosen)) and chosen and set(chosen)<=set(requests)
        requests={k:requests[k] for k in chosen};members=[m for m in members if m['id'] in requests];models=sorted({x['model'] for x in members})
        (out/'case_list.txt').write_text(''.join(k+'\n' for k in chosen))
    order=sorted(requests);random.Random(20261225).shuffle(order)
    for request in requests.values():request.update(samples=args.samples,max_repetitions=args.max_repetitions,target_us=args.target_us,minimum_total_us=args.minimum_total_us)
    (out/'requests.jsonl').write_text(''.join(json.dumps(requests[k])+'\n' for k in order));csv_write(out/'memberships.csv',members);(out/'exclusions.json').write_text(json.dumps(excluded,indent=2)+'\n')
    hashes={str(p):hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources}
    source_files=[Path(p) for p in ['CMakeLists.txt','backends/webgpu/CMakeLists.txt','backends/webgpu/examples/app.hpp','backends/webgpu/src/webgpu.cpp','backends/webgpu/include/vurigami/webgpu.hpp','tools/webgpu/CMakeLists.txt','tools/webgpu/model_bench.py','tools/webgpu/browser_session.py','tools/webgpu/bench.cpp','tools/webgpu/timing.hpp','tools/webgpu/bench.html']]+[p.relative_to(ROOT) for p in sorted((ROOT/'backends/webgpu/shaders').glob('*.wgsl'))]+[p.relative_to(ROOT) for p in sorted((ROOT/'core').rglob('*')) if p.is_file() and p.suffix in ['.hpp','.cpp','.inc']]
    source_files += [Path(p) for p in ['tools/vulkan/CMakeLists.txt','tools/vulkan/bench.cpp','tools/vulkan/initialize.comp','backends/vulkan/CMakeLists.txt','backends/vulkan/examples/support/vulkan_app.hpp','backends/vulkan/include/vurigami/vulkan.hpp']]
    source_files += [p.relative_to(ROOT) for p in sorted((ROOT/'backends/vulkan/src').iterdir()) if p.suffix in ('.cpp','.hpp','.inc')]
    source_files += [p.relative_to(ROOT) for p in sorted((ROOT/'backends/vulkan/shaders').glob('*.comp'))]
    source_files += [p.relative_to(ROOT) for p in sorted((ROOT/'backends/webgpu/src').glob('*.hpp'))]
    source_files += [Path('backends/webgpu/src/shaders.hpp.in')]
    manifest=dict(started_utc=datetime.now(timezone.utc).isoformat(),engine=args.engine,smoke=args.smoke,models=models,unique_shapes=len(requests),memberships=len(members),samples=args.samples,max_repetitions=args.max_repetitions,target_batch_us=args.target_us,minimum_total_us=args.minimum_total_us,case_list_sha256=hashlib.sha256(args.case_list.read_bytes()).hexdigest() if args.case_list else None,cache='warm, one buffer bank',selection='public Context.prepare defaults; 32MiB workspace; warm_cache=false; no retuning',timing='GPU timestamp window from first marker pass BEGIN to final marker pass END brackets repeated public invocations; marker overhead retained and amortized, not subtracted',correctness='structured nonconstant FP16 rank-two inputs, independent double-precision CPU dot-product sums, 2048 output samples and all A/B/C/workspace guards before and after timing',checkpoint_types='small checkpoints FP16; larger checkpoints BF16 represented by synthetic FP16 controls',inference=False,input_sha256=hashes,source_sha256={str(p):hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in source_files if (ROOT/p).is_file()},git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    artifact=args.adapter if args.engine!='browser' else args.build/'tools/webgpu/vurigami_webgpu_bench.wasm';manifest['artifact_sha256']=hashlib.sha256(artifact.read_bytes()).hexdigest()
    manifest['artifact_path']=str(artifact.resolve().relative_to(ROOT))
    if args.engine=='vulkan':manifest['timing']='TOP_OF_PIPE start to BOTTOM_OF_PIPE end timestamps bracket repeated public invocations and compute memory dependencies; no overhead subtraction; 1 ns timestampPeriod and 64 valid bits required'
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    stop=threading.Event();thread=threading.Thread(target=telemetry,args=(stop,out/'telemetry.csv'),daemon=True);thread.start();started=time.monotonic();results=[]
    transport=Browser(args.build,out/'chromedriver.log') if args.engine=='browser' else native(args.adapter,out,args.engine)
    try:
        with transport as session:
            call=session.call if args.engine=='browser' else session
            if args.engine=='browser':manifest['browser_version']=session.version
            capability=call(dict(id='capabilities',op='capabilities'));assert capability['status']=='ok',capability;manifest['capabilities']=capability['result']
            (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(capability),flush=True)
            with (out/'responses.jsonl').open('w') as raw:
                for index,ident in enumerate(order):
                    begin=time.monotonic();response=call(requests[ident]);response['id']=ident;response['elapsed_seconds']=round(time.monotonic()-begin,4);raw.write(json.dumps(response)+'\n');raw.flush();results.append(response)
                    status=response.get('result',{}).get('status',response['status']);samples=response.get('result',{}).get('samples_us',[])
                    print(f'{index+1}/{len(order)} {ident} {status}'+(f' {statistics.median(samples):.3f} us' if samples else ' '+response.get('message',response.get('result',{}).get('reason',''))),flush=True)
    finally:stop.set();thread.join(timeout=5)
    assert len(results)==len(requests)
    for p,expected in hashes.items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==expected,('input mutated',p)
    for p,expected in manifest['source_sha256'].items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==expected,('benchmark source mutated',p)
    rows=[]
    for response in results:
        ident=response['id'];p=requests[ident]['problem'];r=response.get('result',{});status=r.get('status',response['status'])
        row=dict(id=ident,**p,status=status,reason=response.get('message',r.get('reason','')))
        if status=='measured':
            times=r['samples_us'];assert args.samples<=len(times)<=64 and sum(r['window_ns'])>=args.minimum_total_us*1000 and all(math.isfinite(t) and t>0 for t in times)
            for c in ['correctness_before','correctness_after']:assert r[c]['guards_ok'] and r[c]['checked_elements']==2048
            median=statistics.median(times);q=statistics.quantiles(times,n=4,method='inclusive')
            row.update(p50_us=median,p90_us=sorted(times)[math.ceil(.9*len(times))-1],min_us=min(times),max_us=max(times),iqr_us=q[2]-q[0],cv=statistics.pstdev(times)/statistics.mean(times),tflops=2*p['m']*p['n']*p['k']/(median*1e6),**{k:r[k] for k in ['kernel','tile_m','tile_n','depth_u','groups','split_tiles','workspace_bytes','allocated_bytes','prepare_us','repetitions','extrapolated_profile']})
        rows.append(row)
    fields=list(dict.fromkeys(k for row in rows for k in row));rows=[{k:row.get(k,'') for k in fields} for row in rows];csv_write(out/'per_shape.csv',rows)
    summary=dict(status='PASS' if all(r['status'] in ['measured','unsupported_operation','excluded'] for r in rows) else 'FAIL',engine=args.engine,models=0 if args.smoke else len(models),requests=len(requests),measured=sum(r['status']=='measured' for r in rows),status_counts=dict(Counter(r['status'] for r in rows)),seconds=round(time.monotonic()-started,3))
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
    return summary['status']!='PASS'
if __name__=='__main__':raise SystemExit(main())
