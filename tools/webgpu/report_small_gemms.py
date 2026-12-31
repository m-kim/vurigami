#!/usr/bin/env python3
"""Validate minimum-duration small-GEMM runs and compare to the original samples."""
import argparse
from collections import Counter
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics
from report_models import ROOT,read_csv,write_csv

ENGINES=('vulkan','browser','dawn')
CHOICE=('kernel','tile_m','tile_n','depth_u','groups','split_tiles','workspace_bytes')
def load(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stats(samples):
    median=statistics.median(samples);q=statistics.quantiles(samples,n=4,method='inclusive')
    return dict(p50_us=median,cv=statistics.pstdev(samples)/statistics.fmean(samples),relative_iqr=(q[2]-q[0])/median)
def raw(directory,minimum_us,manifest,expected_ids=None):
    requests={r['id']:r for r in map(json.loads,(directory/'requests.jsonl').read_text().splitlines())}
    results={};csv_rows={r['id']:r for r in read_csv(directory/'per_shape.csv')}
    for response in map(json.loads,(directory/'responses.jsonl').read_text().splitlines()):
        ident=response['id'];assert ident not in results and response['status']=='ok'
        r=response['result'];assert r['status']=='measured';times=r['samples_us'];windows=r['window_ns'];ticks=r['timestamp_ticks_ns']
        assert manifest['samples']<=len(times)<=64 and len(times)==len(windows)==len(ticks)
        assert 1<=r['repetitions']<=manifest['max_repetitions']
        for t,w,ts in zip(times,windows,ticks):
            assert len(ts)==4 and ts==sorted(ts) and w==ts[3]-ts[0] and w>0
            assert math.isclose(t,w/(1000*r['repetitions']),rel_tol=1e-14)
        total=sum(windows);assert total>=minimum_us*1000
        if minimum_us:assert r['measured_gpu_ns']==total
        for key in ['correctness_before','correctness_after']:assert r[key]['guards_ok'] and r[key]['checked_elements']==2048 and r[key]['max_scaled_error']<=.011
        values=stats(times);assert math.isclose(values['p50_us'],float(csv_rows[ident]['p50_us']),rel_tol=1e-14)
        p=requests[ident]['problem'];assert p['m']%r['tile_m']==p['n']%r['tile_n']==p['k']%r['depth_u']==0
        results[ident]=dict(r,problem=p,measured_gpu_ns=total,**values)
    assert set(results)==set(requests)==set(csv_rows)
    assert load(directory/'summary.json')['status']=='PASS'
    if expected_ids is not None:assert set(results)==expected_ids
    return results,requests

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--before',type=Path,default=ROOT/'results/webgpu-optimization/final')
    p.add_argument('--results',type=Path,default=ROOT/'results/small-gemm-500ms')
    a=p.parse_args();before=a.before.resolve();out=a.results.resolve()
    old_snapshot=load(before/'snapshot.json')['overlay_sha256']
    for path,h in old_snapshot.items():assert digest(before/'source-snapshot'/path)==h
    old={};new={};om={};nm={};checks=[];long_stats=[]
    for engine in ENGINES:
        om[engine]=load(before/engine/'manifest.json');nm[engine]=load(out/engine/'manifest.json')
        assert nm[engine]['engine']==engine and nm[engine]['minimum_total_us']==500000 and nm[engine]['target_batch_us']==71429
        assert nm[engine]['input_sha256']==om[engine]['input_sha256']
        for path,h in nm[engine]['source_sha256'].items():assert digest(ROOT/path)==h,('current source changed',path)
        for path,h in nm[engine]['input_sha256'].items():assert digest(ROOT/path)==h,('input changed',path)
        for path,h in om[engine]['source_sha256'].items():
            assert old_snapshot[path]==h
            if path.startswith(('core/','backends/')):assert nm[engine]['source_sha256'][path]==h,('library changed',path)
        assert digest(ROOT/nm[engine]['artifact_path'])==nm[engine]['artifact_sha256']
        old[engine],_=raw(before/engine,0,om[engine])
    ids={ident for ident,row in old['vulkan'].items() if row['p50_us']<=100}
    assert len(ids)==160 and set((out/'cases.txt').read_text().splitlines())==ids
    for engine in ENGINES:
        d=out/engine;new[engine],requests=raw(d,500000,nm[engine],ids)
        assert nm[engine]['case_list_sha256']==digest(out/'cases.txt')==digest(d/'case_list.txt')
        if engine=='vulkan':baseline_requests=requests
        else:
            assert requests==baseline_requests
            for key in ['input_sha256','source_sha256','case_list_sha256','samples','max_repetitions','minimum_total_us','target_batch_us','cache','selection','correctness']:assert nm[engine][key]==nm['vulkan'][key]
        for ident in ids:
            r=new[engine][ident];b=old[engine][ident]
            assert r['problem']==b['problem']
            assert all(r[k]==b[k]==new['vulkan'][ident][k] for k in CHOICE)
            long_stats.append(dict(engine=engine,id=ident,old_us=b['p50_us'],new_us=r['p50_us'],latency_change_pct=100*(r['p50_us']/b['p50_us']-1),old_cv=b['cv'],new_cv=r['cv'],old_relative_iqr=b['relative_iqr'],new_relative_iqr=r['relative_iqr'],old_gpu_seconds=b['measured_gpu_ns']/1e9,new_gpu_seconds=r['measured_gpu_ns']/1e9,new_batches=len(r['samples_us']),new_repetitions=r['repetitions']))
        rows=[r for r in long_stats if r['engine']==engine]
        checks.append(dict(engine=engine,cases=len(rows),old_median_cv=statistics.median(r['old_cv'] for r in rows),new_median_cv=statistics.median(r['new_cv'] for r in rows),old_median_relative_iqr=statistics.median(r['old_relative_iqr'] for r in rows),new_median_relative_iqr=statistics.median(r['new_relative_iqr'] for r in rows),median_latency_change_pct=statistics.median(r['latency_change_pct'] for r in rows),minimum_gpu_seconds=min(r['new_gpu_seconds'] for r in rows),maximum_gpu_seconds=max(r['new_gpu_seconds'] for r in rows),batch_count_histogram=dict(Counter(r['new_batches'] for r in rows))))
    comparisons=[]
    for ident in sorted(ids):
        row=dict(id=ident,**new['vulkan'][ident]['problem'],kernel=new['vulkan'][ident]['kernel'],groups=new['vulkan'][ident]['groups'],split_tiles=new['vulkan'][ident]['split_tiles'])
        for engine in ENGINES:
            row[engine+'_old_us']=old[engine][ident]['p50_us'];row[engine+'_new_us']=new[engine][ident]['p50_us']
        for engine in ['browser','dawn']:
            b=old['vulkan'][ident]['p50_us']/old[engine][ident]['p50_us'];n=new['vulkan'][ident]['p50_us']/new[engine][ident]['p50_us']
            row[engine+'_old_fraction']=b;row[engine+'_new_fraction']=n;row[engine+'_ratio_change_pp']=100*(n-b)
        comparisons.append(row)
    write_csv(out/'per_engine_changes.csv',long_stats);write_csv(out/'comparison.csv',comparisons)
    cohorts=[]
    for name,rows in [('all_small',comparisons),('previously_below_80pct',[r for r in comparisons if r['browser_old_fraction']<.8])]:
        for engine in ['browser','dawn']:
            cohorts.append(dict(cohort=name,engine=engine,cases=len(rows),old_median_fraction=statistics.median(r[engine+'_old_fraction'] for r in rows),new_median_fraction=statistics.median(r[engine+'_new_fraction'] for r in rows),old_cases_at_least_80pct=sum(r[engine+'_old_fraction']>=.8 for r in rows),new_cases_at_least_80pct=sum(r[engine+'_new_fraction']>=.8 for r in rows),median_absolute_ratio_change_pp=statistics.median(abs(r[engine+'_ratio_change_pp']) for r in rows)))
    write_csv(out/'cohorts.csv',cohorts)
    snapshot={}
    paths={**nm['vulkan']['source_sha256'],**nm['vulkan']['input_sha256']}
    for path in ['tools/webgpu/report_small_gemms.py','tools/webgpu/report_models.py','tools/webgpu/dependencies.json','tools/webgpu/README.md']:paths[path]=digest(ROOT/path)
    for path,h in paths.items():
        src=ROOT/path;assert digest(src)==h;dest=out/'source-snapshot'/path;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dest);snapshot[path]=h
    (out/'snapshot.json').write_text(json.dumps(dict(base_git_commit=nm['vulkan']['git_commit'],overlay_sha256=snapshot),indent=2)+'\n')
    summary=dict(status='PASS',created_utc=datetime.now(timezone.utc).isoformat(),cases_per_engine=160,total_cases=480,selection_criterion='previous direct Vulkan median <=100 us',minimum_measured_gpu_seconds=.5,unchanged_library_and_selections=True,engines=checks,cohorts=cohorts)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');(out/'validation.json').write_text(json.dumps(dict(status='PASS',cases=480,every_case_at_least_500ms=True,all_timestamp_arithmetic_verified=True,all_samples_and_guards_pass=True,library_sources_unchanged=True,all_selections_unchanged=True,snapshot_files=len(snapshot)),indent=2)+'\n')
    lines=['# Small GEMMs: at least 0.5 seconds of measured GPU work','',
        'Reran all **160 cases with a previous direct Vulkan median ≤100 µs**, including all 40 browser cases below 80% of Vulkan. The same cases ran sequentially through direct Vulkan, Chromium WebAssembly/WebGPU and native Dawn: **480 measured cases**. Every case accumulated **at least 0.5 seconds of actual GPU timestamp intervals**, in seven or more batches. All CPU sample and buffer-guard checks pass. Production library/shader/core hashes and every chosen kernel/schedule are unchanged.','',
        '## Throughput ratios before and after','',
        '| Cohort | WebGPU path | Cases | Previous median fraction of Vulkan | ≥0.5 s median fraction | Previous cases ≥80% | New cases ≥80% |','|---|---|---:|---:|---:|---:|---:|']
    for r in cohorts:lines.append(f"| {r['cohort']} | {r['engine']} | {r['cases']} | {r['old_median_fraction']:.1%} | {r['new_median_fraction']:.1%} | {r['old_cases_at_least_80pct']} | {r['new_cases_at_least_80pct']} |")
    lines+=['','Ratios compare each WebGPU path with Vulkan measured using the same duration protocol. The previous data used seven batches targeting 20 ms each, about 0.14 s total. The new target is 71.429 ms per batch; additional batches run until measured GPU time reaches 0.5 s. Calibration, allocation, initialization, preparation, verification, CPU submission/mapping and gaps between batches do not count toward that minimum. Repetition capacity increases from 4,096 to 65,536 for these requests.','',
        '## Sample variation and absolute latency changes','',
        '| Engine | Previous median CV | New median CV | Previous median IQR / median | New median IQR / median | Median latency change | Actual GPU seconds per case |','|---|---:|---:|---:|---:|---:|---:|']
    for r in checks:lines.append(f"| {r['engine']} | {r['old_median_cv']:.2%} | {r['new_median_cv']:.2%} | {r['old_median_relative_iqr']:.2%} | {r['new_median_relative_iqr']:.2%} | {r['median_latency_change_pct']:+.2f}% | {r['minimum_gpu_seconds']:.3f}–{r['maximum_gpu_seconds']:.3f} |")
    lines+=['','CV is within-case standard deviation divided by mean; IQR is normalized by that case’s median. Table entries are medians across the 160 cases. These describe local batch variation, not confidence intervals across sessions/devices. The before/after sessions are sequential, with telemetry retained and no clock/power adjustments. Longer batches also change command-buffer length and sustained load; this is a duration-protocol comparison, not a controlled proof assigning a particular cause to any latency change.','',
        '## Previously weakest browser ratios','',
        '| Public orientation M×N×K | Vulkan old → new µs | Browser old → new µs | Browser/Vulkan old → new |','|---|---:|---:|---:|']
    for r in sorted(comparisons,key=lambda r:r['browser_old_fraction'])[:12]:lines.append(f"| {r['orientation']} {r['m']}×{r['n']}×{r['k']} | {r['vulkan_old_us']:.3f} → {r['vulkan_new_us']:.3f} | {r['browser_old_us']:.3f} → {r['browser_new_us']:.3f} | {r['browser_old_fraction']:.1%} → {r['browser_new_fraction']:.1%} |")
    lines+=['','## Reproduce','',
        'The case list is frozen from the earlier suite. Choose a fresh output directory for each engine:','',
        '```sh','python3 tools/webgpu/model_bench.py --engine vulkan \\','  --case-list results/small-gemm-500ms/cases.txt --samples 7 \\','  --target-us 71429 --minimum-total-us 500000 --max-repetitions 65536 \\','  --output results/new-small-run/vulkan','# Repeat sequentially with --engine browser and --engine dawn.','python3 tools/webgpu/report_small_gemms.py --results results/new-small-run','```','',
        'Copy `cases.txt` into the new result root before report generation. Native binaries and browser Wasm must be built from the current benchmark sources. Kernel sources are unchanged from the optimized baseline. Source/input/binary hashes, the exact case list, raw timestamps, all batch samples, repetitions, correctness checks and GPU telemetry are in each engine directory.','',
        'Artifacts: [per-shape before/after comparison](comparison.csv), [per-engine latency and variation](per_engine_changes.csv), [cohorts](cohorts.csv), [summary](summary.json), [validation](validation.json), [case list](cases.txt), [source snapshot](snapshot.json). The baseline is `results/webgpu-optimization/final`; its archived source hashes and raw timings are verified before comparison.','']
    (out/'report.md').write_text('\n'.join(lines));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
