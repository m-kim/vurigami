#!/usr/bin/env python3
"""Independently validate and summarize the C++ WebGPU model benchmark artifacts."""
import argparse
from collections import Counter,defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
ROOT=Path(__file__).resolve().parents[2]
NAMES={'smollm2-135m':'SmolLM2-135M','smollm2-360m':'SmolLM2-360M','qwen2.5-0.5b':'Qwen2.5-0.5B','pythia-160m':'Pythia-160M','mobilellm-125m':'MobileLLM-125M','tinyllama-1.1b':'TinyLlama-1.1B','qwen2.5-1.5b':'Qwen2.5-1.5B','smollm2-1.7b':'SmolLM2-1.7B','qwen3.6-27b':'Qwen3.6-27B','qwen3-32b':'Qwen3-32B','mistral-small-24b':'Mistral Small 24B','bloom-176b':'BLOOM-176B, FFN layer 0','nemotron-253b':'Nemotron-253B, FFN layer 16'}
def load(path):return json.loads(path.read_text())
def read_csv(path):return list(csv.DictReader(path.open()))
def write_csv(path,rows):
    if not rows:return
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def validate(directory):
    manifest=load(directory/'manifest.json');summary=load(directory/'summary.json');assert not manifest['smoke']
    requests={r['id']:r for r in map(json.loads,(directory/'requests.jsonl').read_text().splitlines())}
    responses=list(map(json.loads,(directory/'responses.jsonl').read_text().splitlines()));assert len(responses)==len(requests)==summary['requests']
    assert len({r['id'] for r in responses})==len(requests)
    csv_rows={r['id']:r for r in read_csv(directory/'per_shape.csv')};validated={};all_ticks=list(manifest['capabilities']['empty_window_ns'])
    for response in responses:
        ident=response['id'];assert ident in requests;p=requests[ident]['problem'];row=csv_rows[ident]
        for k in ['m','n','k']:assert int(row[k])==p[k]
        assert row['orientation']==p['orientation']
        status=response.get('result',{}).get('status',response['status']);assert row['status']==status
        if status!='measured':continue
        r=response['result'];times=r['samples_us'];n=r['repetitions'];assert len(times)==len(r['window_ns'])==manifest['samples'];assert 1<=n<=manifest['max_repetitions']
        for t,raw,ticks in zip(times,r['window_ns'],r['timestamp_ticks_ns']):assert raw==ticks[3]-ticks[0] and raw>0 and math.isclose(t,raw/(1000*n),rel_tol=1e-14)
        median=statistics.median(times);ops=2*p['m']*p['n']*p['k'];assert math.isclose(float(row['p50_us']),median,rel_tol=1e-14)
        assert math.isclose(float(row['tflops']),ops/(median*1e6),rel_tol=1e-14)
        assert p['m']%r['tile_m']==0 and p['n']%r['tile_n']==0 and p['k']%r['depth_u']==0
        assert r['workspace_bytes']<=33554432 and r['allocated_bytes']<=3.5*1024**3
        for name in ['correctness_before','correctness_after']:assert r[name]['checked_elements']==2048 and r[name]['guards_ok'] and r[name]['max_scaled_error']<=.011
        assert (r['workspace_bytes']>0)==(r['split_tiles']>0)
        validated[ident]=dict(problem=p,**r,p50_us=median,tflops=ops/(median*1e6),ops=ops)
        all_ticks+=r['window_ns']
    for path,expected in manifest['input_sha256'].items():assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==expected,('input changed',path)
    for path,expected in manifest['source_sha256'].items():assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==expected,('source changed',path)
    artifact=ROOT/manifest['artifact_path'] if 'artifact_path' in manifest else ROOT/('build/webgpu-native/tools/webgpu/vurigami_webgpu_bench' if manifest['engine']=='dawn' else 'build/wasm/tools/webgpu/vurigami_webgpu_bench.wasm')
    assert hashlib.sha256(artifact.read_bytes()).hexdigest()==manifest['artifact_sha256']
    quantum=math.gcd(*(int(t) for t in all_ticks))
    telemetry=[]
    for row in read_csv(directory/'telemetry.csv'):
        try:
            values={k.strip():v.strip() for k,v in row.items() if k and v is not None}
            if float(values['utilization_pct'])>10:telemetry.append(values)
        except (KeyError,ValueError):pass
    numeric=lambda field:[float(r[field]) for r in telemetry]
    check=dict(engine=manifest['engine'],status='PASS',requested=len(requests),measured=len(validated),source_files_verified=len(manifest['source_sha256']),input_files_verified=len(manifest['input_sha256']),sampled_output_checks=4096*len(validated),observed_timestamp_step_ns=quantum,split_tile_cases=sum(v['split_tiles']>0 for v in validated.values()),max_workspace_bytes=max(v['workspace_bytes'] for v in validated.values()),max_allocated_bytes=max(v['allocated_bytes'] for v in validated.values()),min_tflops=min(v['tflops'] for v in validated.values()),max_tflops=max(v['tflops'] for v in validated.values()),max_sample_scaled_error=max(v[k]['max_scaled_error'] for v in validated.values() for k in ['correctness_before','correctness_after']),active_temperature_max_c=max(numeric('temperature_c'),default=0),active_sm_clock_median_mhz=statistics.median(numeric('sm_mhz')) if telemetry else 0,active_power_median_w=statistics.median(numeric('power_w')) if telemetry else 0,memory_peak_mib=max(numeric('memory_used_mib'),default=0))
    return manifest,validated,check

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--results',type=Path,default=ROOT/'results/webgpu-models');args=parser.parse_args();out=args.results.resolve()
    engines={};checks=[];manifests={}
    for engine in ['browser','dawn']:
        m,rows,check=validate(out/engine);manifests[engine]=m;engines[engine]=rows;checks.append(check)
    assert manifests['browser']['input_sha256']==manifests['dawn']['input_sha256']
    assert manifests['browser']['source_sha256']==manifests['dawn']['source_sha256']
    assert manifests['browser']['samples']==manifests['dawn']['samples']
    assert (out/'browser/memberships.csv').read_bytes()==(out/'dawn/memberships.csv').read_bytes()
    members=read_csv(out/'browser/memberships.csv');groups=defaultdict(list)
    for member in members:groups[member['model'],member['orientation'],int(member['n'])].append(member)
    aggregates=[]
    for engine,rows in engines.items():
        for (model,orientation,tokens),items in sorted(groups.items()):
            valid=[x for x in items if x['id'] in rows];complete=len(valid)==len(items)
            total_us=math.fsum(int(x['weight'])*rows[x['id']]['p50_us'] for x in valid)
            total_ops=sum(int(x['weight'])*rows[x['id']]['ops'] for x in valid)
            aggregates.append(dict(engine=engine,model=model,orientation=orientation,tokens=tokens,unique_shapes=len({x['id'] for x in items}),measured_shapes=len({x['id'] for x in valid}),weight_kind=items[0]['weight_kind'],weighted_operations=sum(int(x['weight']) for x in valid),status='complete' if complete else 'partial',weighted_gemm_us=total_us,weighted_flops=total_ops,tflops=total_ops/(total_us*1e6) if total_us else 0))
    write_csv(out/'per_model_phase.csv',aggregates)
    comparisons=[];mismatches=[]
    for ident in sorted(set(engines['browser'])&set(engines['dawn'])):
        b,d=engines['browser'][ident],engines['dawn'][ident];fields=['kernel','groups','split_tiles','workspace_bytes'];same=all(b[k]==d[k] for k in fields)
        if not same:mismatches.append(ident)
        comparisons.append(dict(id=ident,**b['problem'],browser_us=b['p50_us'],dawn_us=d['p50_us'],browser_tflops=b['tflops'],dawn_tflops=d['tflops'],browser_speed_over_dawn=d['p50_us']/b['p50_us'],same_selection=same,kernel=b['kernel'],tile_m=b['tile_m'],tile_n=b['tile_n'],depth_u=b['depth_u'],groups=b['groups'],split_tiles=b['split_tiles'],workspace_bytes=b['workspace_bytes']))
    write_csv(out/'engine_comparison.csv',comparisons);assert not mismatches,mismatches
    cpu={r['id']:r for r in map(json.loads,(out/'cpu_selection_audit.jsonl').read_text().splitlines())}
    for engine,rows in engines.items():
        for ident,row in rows.items():
            prediction=cpu[ident];assert prediction['status']=='ok'
            assert prediction['audit']['live']==0 and prediction['audit']['created']==prediction['audit']['destroyed']
            assert all(prediction['result'][k]==row[k] for k in ['kernel','groups','split_tiles','workspace_bytes'])
    kernel_rows=[]
    for engine,rows in engines.items():
        counts=Counter(v['kernel'] for v in rows.values())
        first={v['kernel']:v for v in rows.values()}
        for kernel,count in sorted(counts.items()):
            v=first[kernel];wave_m,wave_n=map(int,kernel.rsplit('_w',1)[1].split('x'))
            kernel_rows.append(dict(engine=engine,kernel=kernel,orientation=v['problem']['orientation'],tile_m=v['tile_m'],tile_n=v['tile_n'],depth_u=v['depth_u'],wave_m=wave_m,wave_n=wave_n,cases=count))
    write_csv(out/'selected_kernels.csv',kernel_rows)
    histogram=[]
    for engine,rows in engines.items():
        counts=Counter((v['problem']['orientation'],v['tile_m'],v['tile_n'],v['depth_u']) for v in rows.values())
        histogram.extend(dict(engine=engine,orientation=k[0],tile_m=k[1],tile_n=k[2],depth_u=k[3],cases=v) for k,v in sorted(counts.items()))
    write_csv(out/'selected_tiles.csv',histogram)
    lookup={(r['engine'],r['model'],r['orientation'],r['tokens']):r for r in aggregates}
    primary=[]
    for model in NAMES:
        tokens=1024 if model in ['bloom-176b','nemotron-253b'] else 128
        b=lookup['browser',model,'TN',tokens];d=lookup['dawn',model,'TN',tokens];assert b['status']==d['status']=='complete'
        primary.append(dict(model=model,tokens=tokens,shapes=b['unique_shapes'],weight_kind=b['weight_kind'],browser_tflops=b['tflops'],dawn_tflops=d['tflops'],browser_weighted_gemm_ms=b['weighted_gemm_us']/1000,dawn_weighted_gemm_ms=d['weighted_gemm_us']/1000,browser_speed_over_dawn=d['weighted_gemm_us']/b['weighted_gemm_us']))
    write_csv(out/'primary_models.csv',primary)
    ratio=statistics.median(r['browser_speed_over_dawn'] for r in comparisons)
    summary=dict(status='PASS',models=len(NAMES),unique_shape_orientation_cases=len(comparisons),cases_per_engine={c['engine']:c['measured'] for c in checks},gpu_correctness='all sampled outputs and guards passed before and after timing',same_selection_cases=len(comparisons),selection_mismatches=mismatches,median_browser_speed_over_native_dawn=ratio,engines=checks,primary_models=primary)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');(out/'validation.json').write_text(json.dumps(dict(status='PASS',checks=checks,selectors_identical=True,cpu_selector_audit_cases=len(cpu),input_and_benchmark_source_hashes_identical=True),indent=2)+'\n')
    lines=['# WebGPU model GEMM measurements','',f"Measured **{len(NAMES)} model workloads**, **{len(comparisons)} unique shape/orientation cases per engine**, using the same C++ library as native Dawn and as WebAssembly in Chromium. All timed cases passed 2,048 CPU sample checks and A/B/C/workspace guard checks both before and after measurement.",'',
        'These are isolated GEMMs with synthetic, nonconstant FP16 inputs and FP32 accumulation/output. Small-model dimensions and call counts come from executed traces. Larger Qwen/Mistral dimensions come from pinned BF16 checkpoint metadata and hypothetical token batches. BLOOM/Nemotron cover representative FFN layers only. Model weights and complete inference graphs are not loaded.','',
        '## Comparable 128-token scenarios and wider-model samples','',
        'TN uses the established Vurigami column-major convention: public M is projection width, public N is the token batch. Rows below use 128 tokens for the small/Qwen/Mistral suites and 1,024 for the two representative wider FFNs. All other registered token counts and both orientations are in the CSV artifacts.','',
        '| Model / scope | Tokens | Shapes | Browser TFLOP/s | Native Dawn TFLOP/s | Browser / Dawn speed | Browser weighted GEMM sum, ms |',
        '|---|---:|---:|---:|---:|---:|---:|']
    lines.insert(3,'Hardware: '+manifests['dawn']['capabilities']['device']+' (SM75, `10de:1f15`); '+manifests['dawn']['capabilities']['description']+'. Chromium '+manifests['browser']['browser_version']+'; dependency/toolchain versions are preserved in `environment.json`.')
    for r in primary:lines.append(f"| {NAMES[r['model']]} | {r['tokens']:,} | {r['shapes']} | {r['browser_tflops']:.3f} | {r['dawn_tflops']:.3f} | {r['browser_speed_over_dawn']:.2f}× | {r['browser_weighted_gemm_ms']:.3f} |")
    small=[r for r in primary if r['weight_kind'].startswith('traced_calls')]
    large=[r for r in primary if r['weight_kind']=='architectural_projection_count']
    lines+=['',f"At 128 tokens, the small-model browser aggregates span **{min(r['browser_tflops'] for r in small):.2f}–{max(r['browser_tflops'] for r in small):.2f} TFLOP/s**; the larger Qwen/Mistral projections deliver **{min(r['browser_tflops'] for r in large):.2f}–{max(r['browser_tflops'] for r in large):.2f} TFLOP/s**. The current WGSL implementation has substantial performance work ahead; this run preserves its existing kernels and transferred profile.", '', 'Duplicate geometry is timed once and joined to every model membership. SmolLM2-135M and MobileLLM-125M share the measured projection geometries and weights at 128 tokens, explaining their identical GEMM figures. The different checkpoint parameter totals also include tensors outside this aligned projection benchmark.']
    lines+=['','TFLOP/s is Σ(weight × 2MNK) / Σ(weight × median GPU time), with microseconds converted to seconds. Weights are captured call counts for small models, projection tensor counts for Qwen/Mistral, and representative tensor counts for BLOOM/Nemotron. Weighted GEMM sums omit attention, normalization, packing, quantization, transfers and framework scheduling. They are not inference latencies. “Native Dawn” is C++ WebGPU using Dawn/Vulkan, not cuBLASLt, CUTLASS or a CUDA optimized reference. No percentage of physical peak or optimized native performance is inferred.','',
        '## Protocol and measurement limits','',
        '* Public `Context.prepare()` selects every plan using the existing profile, default `warm_cache=false`, and a 32 MiB workspace cap. There is no tuning, per-shape fallback or kernel oracle.',
        '* Both TN and NT run with one warm buffer bank. Each case uses seven measured rounds after untimed initialization, correctness and adaptive calibration. Repetitions target a 20 ms GPU batch, capped at 4,096; large operations use one repetition.',
        '* The first marker pass beginning and final marker pass end timestamps bracket all repeated public invocations, including every Stream-K producer and reduction pass. Four explicit timestamp indices avoid an Emdawn/browser optional-index incompatibility. Marker-transition overhead is retained and amortized. Empty-window raw timestamps are saved; no subtraction is applied. Per-buffer binding/buffer limits are enabled up to the adapter-supported 2 GiB cap; tensor/workspace allocation figures exclude driver/context overhead.',
        '* Input buffers are initialized on the GPU to avoid uploading multi-gigabyte JSON payloads. Structured rank-two binary inputs permit independent double-precision CPU dot-product checks. Verification samples 2,048 output positions, including boundaries, before and after timing; it does not compare every element of the large outputs.',
        '* Host batch measurements include command encoding, submission, readback and callback polling, and are retained separately from GPU time. Pipeline preparation, allocation, initialization and output verification are excluded from GPU samples.',
        '* Timestamp quantization is recorded below. Seven rounds describe local variation; they do not establish cross-device or long-term confidence intervals. The two engines run sequentially with telemetry and no clock/power changes.',
        '* Browser adapter identities are privacy-redacted, so browser plans explicitly permit and report the transferred SM75 profile. NT remains extrapolated. The shared coefficients have not been retuned for WGSL.',
        '* Decode/GEMV, oversized Nemotron exceptional layers and unavailable Falcon metadata remain explicit source exclusions. Synthetic square stress tests are outside this model-only sweep.','',
        '| Engine | Measured | Split/reduction cases | Observed timestamp step, ns | Max A+B+C+workspace, GiB | Active median SM MHz | Max temperature °C |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for c in checks:lines.append(f"| {c['engine']} | {c['measured']} | {c['split_tile_cases']} | {c['observed_timestamp_step_ns']:,} | {c['max_allocated_bytes']/1024**3:.3f} | {c['active_sm_clock_median_mhz']:.0f} | {c['active_temperature_max_c']:.0f} |")
    lines+=['',f"CPU, browser and native Dawn selection matches on all **{len(comparisons)}** cases. The median per-shape browser/Dawn speed ratio is **{ratio:.3f}×**. This compares the two WebGPU execution environments, not optimized library efficiency.",'',
        '## Selected macrotiles','',
        '| Orientation | Public tile M×N | DepthU | Cases per engine |','|---|---:|---:|---:|']
    for r in histogram:
        if r['engine']=='browser':lines.append(f"| {r['orientation']} | {r['tile_m']}×{r['tile_n']} | {r['depth_u']} | {r['cases']} |")
    worst=sorted(comparisons,key=lambda r:r['browser_speed_over_dawn'])[:8]
    lines+=['','## Slowest browser/Dawn ratios','', '| Public orientation and M×N×K | Browser µs | Dawn µs | Browser / Dawn speed |','|---|---:|---:|---:|']
    for r in worst:lines.append(f"| {r['orientation']} {r['m']}×{r['n']}×{r['k']} | {r['browser_us']:.2f} | {r['dawn_us']:.2f} | {r['browser_speed_over_dawn']:.3f}× |")
    lines+=['','## Reproduce and inspect','',
        '```sh','cmake --preset webgpu-native -DVURIGAMI_BUILD_BENCHMARKS=ON','cmake --build --preset webgpu-native --target vurigami_webgpu_bench -j 4','source .deps/webgpu/emsdk/emsdk_env.sh','cmake --preset wasm -DVURIGAMI_BUILD_BENCHMARKS=ON','cmake --build --preset wasm --target vurigami_webgpu_bench -j 4','python3 tools/webgpu/model_bench.py --engine browser --output results/another-run/browser','python3 tools/webgpu/model_bench.py --engine dawn --output results/another-run/dawn','python3 tools/webgpu/report_models.py --results results/another-run','```','',
        'Choose a fresh output directory. The runner refuses overwrite and freezes input/source/binary hashes before measurement. GPU access and Chromium/ChromeDriver are required; the recorded driver uses the same process-local NVIDIA FP16 workaround as the conformance suite. No downloads occur during measurement. The model shape corpora are local experiment data, not bundled checkpoints.','',
        'Artifacts: [all model/token/orientation aggregates](per_model_phase.csv), [128-token/representative summary](primary_models.csv), [per-shape engine comparison](engine_comparison.csv), [tile histogram](selected_tiles.csv), [exact selected kernel/warp configurations](selected_kernels.csv), [validation](validation.json), [summary](summary.json), [browser per-shape statistics](browser/per_shape.csv), [Dawn per-shape statistics](dawn/per_shape.csv), [browser raw samples](browser/responses.jsonl), [Dawn raw samples](dawn/responses.jsonl), [source exclusions](browser/exclusions.json), [browser manifest](browser/manifest.json), [Dawn manifest](dawn/manifest.json), [browser telemetry](browser/telemetry.csv), [Dawn telemetry](dawn/telemetry.csv), [environment](environment.json), [reproducible source/input snapshot](snapshot.json), and [independent CPU selection audit](cpu_selection_audit.jsonl).','']
    (out/'report.md').write_text('\n'.join(lines));print(json.dumps({k:v for k,v in summary.items() if k not in ['primary_models']},indent=2))
if __name__=='__main__':main()
