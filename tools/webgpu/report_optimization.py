#!/usr/bin/env python3
"""Compare validated before/after WebGPU sweeps without hiding slower cases."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
from report_models import ROOT,NAMES,read_csv,write_csv

def load(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def checked(directory):
    # Historical source and binary hashes describe that run, not today's build.
    snapshot=load(directory/'snapshot.json')
    for path,expected in snapshot['overlay_sha256'].items():
        assert digest(directory/'source-snapshot'/path)==expected,('snapshot changed',path)
    summary=load(directory/'summary.json');assert summary['status']=='PASS'
    assert load(directory/'validation.json')['status']=='PASS'
    manifests={};data={}
    for engine in ['vulkan','browser','dawn']:
        d=directory/engine;manifest=load(d/'manifest.json');manifests[engine]=manifest
        assert manifest['samples']==7 and not manifest['smoke']
        for field in ['input_sha256','source_sha256']:
            for path,expected in manifest[field].items():assert snapshot['overlay_sha256'][path]==expected
        requests={r['id']:r for r in map(json.loads,(d/'requests.jsonl').read_text().splitlines())}
        responses=[json.loads(x) for x in (d/'responses.jsonl').read_text().splitlines()];assert len(responses)==len(requests)==348
        csv_rows={r['id']:r for r in read_csv(d/'per_shape.csv')};rows={}
        for r in responses:
            assert r['status']=='ok' and r['result']['status']=='measured';v=r['result'];ident=r['id'];p=requests[ident]['problem']
            assert len(v['samples_us'])==len(v['window_ns'])==len(v['timestamp_ticks_ns'])==7
            for t,window,ticks in zip(v['samples_us'],v['window_ns'],v['timestamp_ticks_ns']):
                assert window==ticks[3]-ticks[0] and window>0 and math.isclose(t,window/(1000*v['repetitions']),rel_tol=1e-14)
            for field in ['correctness_before','correctness_after']:assert v[field]['guards_ok'] and v[field]['checked_elements']==2048
            median=statistics.median(v['samples_us']);assert math.isclose(median,float(csv_rows[ident]['p50_us']),rel_tol=1e-14)
            rows[ident]=dict(v,problem=p,p50_us=median)
        assert len(rows)==348;data[engine]=rows
    return summary,manifests,data

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--before',type=Path,default=ROOT/'results/vulkan-webgpu-comparison')
    p.add_argument('--after',type=Path,default=ROOT/'results/webgpu-optimization/final')
    p.add_argument('--output',type=Path,default=ROOT/'results/webgpu-optimization')
    a=p.parse_args();before=a.before.resolve();after=a.after.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    old,om,od=checked(before);new,nm,nd=checked(after)
    assert new['performance_gate']['minimum_median_fraction']==.8
    assert set(od['vulkan'])==set(nd['vulkan'])
    for e in om:
        assert om[e]['input_sha256']==nm[e]['input_sha256']
        for key in ['cache','selection','correctness','samples','target_batch_us','max_repetitions']:assert om[e][key]==nm[e][key]
    # Confirm the baseline/reference, catalogue and selector were not retuned.
    for path,h in om['vulkan']['source_sha256'].items():
        if path.startswith(('core/','backends/vulkan/','tools/vulkan/')):assert nm['vulkan']['source_sha256'][path]==h,('reference or selector changed',path)
    choices=['kernel','tile_m','tile_n','depth_u','groups','split_tiles','workspace_bytes']
    comparisons=[]
    for ident in sorted(od['vulkan']):
        for e in ['vulkan','browser','dawn']:
            assert od[e][ident]['problem']==nd[e][ident]['problem']
            assert all(od[e][ident][k]==nd[e][ident][k] for k in choices)
        v=nd['vulkan'][ident];row=dict(id=ident,**v['problem'],kernel=v['kernel'])
        for e in ['browser','dawn']:
            old_ratio=od['vulkan'][ident]['p50_us']/od[e][ident]['p50_us'];new_ratio=v['p50_us']/nd[e][ident]['p50_us']
            row.update({e+'_before_fraction':old_ratio,e+'_after_fraction':new_ratio,e+'_raw_speedup':od[e][ident]['p50_us']/nd[e][ident]['p50_us'],e+'_normalized_gain':new_ratio/old_ratio})
        comparisons.append(row)
    write_csv(out/'before_after.csv',comparisons)
    key_models=['smollm2-135m','smollm2-360m','qwen3.6-27b','bloom-176b']
    primary={r['model']:r for r in read_csv(after/'primary_models.csv')}
    lines=['# WebGPU performance improvement','',
        f"Fresh matched sweeps cover **13 models, 348 cases per engine, 1,044 measured cases total**. Every case passes sampled numerical/guard checks. All selected configurations and schedules match before/after and across backends. The Vulkan implementation, core selector and catalogue source hashes are unchanged.",'',
        '| WebGPU path | Previous median fraction of Vulkan | New median fraction | Cases ≥80% now | Cases ≥100% now |','|---|---:|---:|---:|---:|']
    engines={}
    for e in ['browser','dawn']:
        b=old['performance_fractions'][e];n=new['performance_fractions'][e]
        engines[e]=dict(before=b,after=n,median_raw_speedup=statistics.median(r[e+'_raw_speedup'] for r in comparisons),median_normalized_gain=statistics.median(r[e+'_normalized_gain'] for r in comparisons))
        lines.append(f"| {e} | {b['median']:.1%} | {n['median']:.1%} | {n['at_least_80pct']}/348 | {n['at_least_100pct']}/348 |")
    gate=new['performance_gate']
    lines+=['',f"**80% median target: {'PASS' if gate['passed'] else 'FAIL'}. 100% median stretch target: {'PASS' if gate['stretch_parity'] else 'not reached'}.** The gate applies separately to browser and native Dawn over this shape inventory. It does not promise 80% for every shape; all deficits remain in the per-case CSV. Ratios refer to the current Vurigami Vulkan prototype, not cuBLASLt/CUTLASS or physical peak.",'',
        '## Representative model-weighted TN results','',
        '| Model | Tokens | Vulkan TFLOP/s | Browser TFLOP/s | Browser / Vulkan |','|---|---:|---:|---:|---:|']
    for model in key_models:
        r=primary[model];lines.append(f"| {NAMES[model]} | {r['tokens']} | {float(r['vulkan_tflops']):.3f} | {float(r['browser_tflops']):.3f} | {float(r['browser_fraction_of_vulkan']):.1%} |")
    lines+=['','## Changes and validation','',
        'The existing WGSL kernel now uses packed eight-FP16 vector loads, named register prefetch and explicit fixed matrix operations/accumulators generated from the existing catalogue dimensions. An explicit redundant subgroup-row bound lets Tint retain constant matrix-load strides. Bounds robustness remains enabled. No kernel configurations, selector coefficients or per-shape overrides were added.',
        'Both native Dawn and Chromium pass 110 full-output GPU cases across all 46 specializations, checking 4,966,400 output elements per suite. Native/Wasm contract tests pass; Chromium also passes 1,114 contract cases. The performance suite retains the original seven timed batches, 20 ms target, warm bank, 32 MiB workspace cap, CPU samples, guards, telemetry and source/input/binary hashes.',
        'The first specialization-only and packed-load probes are diagnostic ablations under this directory. Official before/after statistics use the complete validated sweeps. Firefox is outside this target; the fast path requires Chromium/Dawn experimental subgroup matrices.','',
        '## Remaining slower cases','',
        '| Public orientation M×N×K | Browser / Vulkan | Browser speedup over previous port |','|---|---:|---:|']
    for r in sorted(comparisons,key=lambda r:r['browser_after_fraction'])[:12]:lines.append(f"| {r['orientation']} {r['m']}×{r['n']}×{r['k']} | {r['browser_after_fraction']:.1%} | {r['browser_raw_speedup']:.2f}× |")
    lines+=['','These are isolated FP16-input/FP32-output GEMMs, not model inference latencies. Wide-model dimensions originate from BF16 checkpoint metadata but run as synthetic FP16 controls. Hardware, clock/temperature observations, all token batches/orientations, raw timestamps, variation, selections and reproduction commands are in the [fresh comparison](final/report.md). See [before/after cases](before_after.csv), [full native GPU checks](final-native-gpu-conformance.json), [full browser checks](final-browser-conformance.json), [native CPU tests](native-cpu-tests.log), [Wasm CPU tests](wasm-cpu-tests.log), and [implementation notes](../../docs/webgpu-performance.md).','']
    (out/'report.md').write_text('\n'.join(lines))
    summary=dict(status='PASS',performance_gate=gate,engines=engines,unchanged_selector_catalogue_and_vulkan=True,all_selections_unchanged=True,before=str(before),after=str(after))
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
