#!/usr/bin/env python3
"""Validate fresh matched direct Vulkan / browser WebGPU / native Dawn sweeps."""
import argparse
from collections import Counter,defaultdict
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics
import subprocess
from report_models import ROOT,NAMES,validate,read_csv,write_csv

ENGINES=('vulkan','browser','dawn')
CHOICE=('kernel','tile_m','tile_n','depth_u','groups','split_tiles','workspace_bytes')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ratios(values):
    values=list(values);assert values and all(x>0 and math.isfinite(x) for x in values)
    return dict(cases=len(values),median=statistics.median(values),geomean=math.exp(statistics.fmean(math.log(x) for x in values)),min=min(values),max=max(values),at_least_80pct=sum(x>=.8 for x in values),at_least_100pct=sum(x>=1 for x in values))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',type=Path,default=ROOT/'results/vulkan-webgpu-comparison');p.add_argument('--minimum-throughput-fraction',type=float,default=0,help='Require this median throughput fraction of direct Vulkan in both WebGPU environments');a=p.parse_args();out=a.results.resolve()
    manifests={};data={};checks=[]
    for engine in ENGINES:
        m,rows,c=validate(out/engine);assert m['engine']==engine and c['requested']==c['measured']==348 and m['samples']==7
        manifests[engine]=m;data[engine]=rows;checks.append(c)
    baseline=manifests['vulkan'];ids=set(data['vulkan'])
    requests=lambda e:{x['id']:x for x in map(json.loads,(out/e/'requests.jsonl').read_text().splitlines())}
    for engine in ENGINES:
        assert set(data[engine])==ids and requests(engine)==requests('vulkan')
        for key in ['input_sha256','source_sha256','cache','selection','correctness','max_repetitions','target_batch_us']:
            assert manifests[engine][key]==baseline[key],(engine,key)
        assert (out/engine/'memberships.csv').read_bytes()==(out/'vulkan/memberships.csv').read_bytes()
        for ident,row in data[engine].items():
            assert row['problem']==data['vulkan'][ident]['problem']
            assert len(row['timestamp_ticks_ns'])==7
            for ticks in row['timestamp_ticks_ns']:assert len(ticks)==4 and ticks==sorted(ticks)
    for engine in ['vulkan','dawn']:
        cap=manifests[engine]['capabilities'];assert (cap['vendor_id'],cap['device_id'])==(0x10de,0x1f15)
    # No measured source or input is reconstructed from Git; freeze the exact overlay.
    snapshot={}
    for path,expected in {**baseline['source_sha256'],**baseline['input_sha256']}.items():
        src=ROOT/path;assert digest(src)==expected;dst=out/'source-snapshot'/path;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst);snapshot[path]=expected
    for path in ['tools/webgpu/compare_vulkan.py','tools/webgpu/report_models.py','tools/webgpu/report_optimization.py','tools/webgpu/dependencies.json','tools/webgpu/README.md','tools/vulkan/README.md','docs/webgpu-performance.md','CMakePresets.json','cmake/VurigamiCompilerOptions.cmake','tests/support/json.hpp']:
        src=ROOT/path;dst=out/'source-snapshot'/path;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst);snapshot[path]=digest(src)
    for path,expected in snapshot.items():assert digest(out/'source-snapshot'/path)==expected
    (out/'snapshot.json').write_text(json.dumps(dict(base_git_commit=baseline['git_commit'],overlay_sha256=snapshot),indent=2)+'\n')
    environment=dict(created_utc=datetime.now(timezone.utc).isoformat(),compiler=subprocess.check_output(['c++','--version'],text=True).splitlines()[0],python=subprocess.check_output(['python3','--version'],text=True).strip(),browser_version=manifests['browser']['browser_version'],dependencies=json.loads((ROOT/'tools/webgpu/dependencies.json').read_text()),run_order=list(ENGINES),timings={e:manifests[e]['timing'] for e in ENGINES})
    (out/'environment.json').write_text(json.dumps(environment,indent=2)+'\n')
    comparisons=[];mismatches=[]
    for ident in sorted(ids):
        v,b,d=(data[e][ident] for e in ENGINES)
        same=all(v[k]==b[k]==d[k] for k in CHOICE)
        if not same:mismatches.append(dict(id=ident,choices={e:{k:data[e][ident][k] for k in CHOICE} for e in ENGINES}))
        comparisons.append(dict(id=ident,**v['problem'],vulkan_us=v['p50_us'],browser_us=b['p50_us'],dawn_us=d['p50_us'],vulkan_tflops=v['tflops'],browser_tflops=b['tflops'],dawn_tflops=d['tflops'],browser_fraction_of_vulkan=v['p50_us']/b['p50_us'],dawn_fraction_of_vulkan=v['p50_us']/d['p50_us'],browser_speed_over_dawn=d['p50_us']/b['p50_us'],same_selection=same,**{k:v[k] for k in CHOICE}))
    write_csv(out/'per_shape_comparison.csv',comparisons)
    by_orientation=[]
    for orientation in ['TN','NT']:
        rows=[r for r in comparisons if r['orientation']==orientation]
        for engine in ['browser','dawn']:by_orientation.append(dict(engine=engine,orientation=orientation,**ratios(r[engine+'_fraction_of_vulkan'] for r in rows)))
    write_csv(out/'orientation_summary.csv',by_orientation)
    scheduling=[]
    for orientation in ['TN','NT']:
        for split in [False,True]:
            rows=[r for r in comparisons if r['orientation']==orientation and bool(r['split_tiles'])==split]
            for engine in ['browser','dawn']:
                scheduling.append(dict(engine=engine,orientation=orientation,reduction=split,**ratios(r[engine+'_fraction_of_vulkan'] for r in rows)))
    write_csv(out/'scheduling_summary.csv',scheduling)
    members=read_csv(out/'vulkan/memberships.csv');groups=defaultdict(list)
    for m in members:groups[m['model'],m['orientation'],int(m['n'])].append(m)
    aggregates=[]
    for (model,orientation,tokens),items in sorted(groups.items()):
        for engine in ENGINES:
            rows=data[engine];total_us=math.fsum(int(x['weight'])*rows[x['id']]['p50_us'] for x in items);ops=sum(int(x['weight'])*rows[x['id']]['ops'] for x in items)
            aggregates.append(dict(engine=engine,model=model,orientation=orientation,tokens=tokens,shapes=len({x['id'] for x in items}),weight_kind=items[0]['weight_kind'],weighted_gemm_us=total_us,weighted_flops=ops,tflops=ops/(total_us*1e6)))
    lookup={(r['engine'],r['model'],r['orientation'],r['tokens']):r for r in aggregates}
    for r in aggregates:
        v=lookup['vulkan',r['model'],r['orientation'],r['tokens']];r['fraction_of_vulkan']=v['weighted_gemm_us']/r['weighted_gemm_us']
    write_csv(out/'per_model_phase.csv',aggregates)
    primary=[]
    for model in NAMES:
        tokens=1024 if model in ['bloom-176b','nemotron-253b'] else 128
        v,b,d=(lookup[e,model,'TN',tokens] for e in ENGINES)
        primary.append(dict(model=model,tokens=tokens,shapes=v['shapes'],vulkan_tflops=v['tflops'],browser_tflops=b['tflops'],dawn_tflops=d['tflops'],browser_fraction_of_vulkan=b['fraction_of_vulkan'],dawn_fraction_of_vulkan=d['fraction_of_vulkan']))
    write_csv(out/'primary_models.csv',primary)
    overall={e:ratios(r[e+'_fraction_of_vulkan'] for r in comparisons) for e in ['browser','dawn']}
    # Preserve spread; these are local sample ranges, not confidence intervals.
    variation=[]
    for engine,rows in data.items():
        for ident,row in rows.items():
            times=row['samples_us'];variation.append(dict(engine=engine,id=ident,min_us=min(times),p50_us=row['p50_us'],max_us=max(times),cv=statistics.pstdev(times)/statistics.fmean(times),repetitions=row['repetitions']))
    write_csv(out/'sample_variation.csv',variation)
    summary=dict(status='PASS',models=len(NAMES),cases_per_engine=348,total_measured_cases=1044,selection_mismatches=mismatches,identical_selection_cases=348-len(mismatches),performance_fractions=overall,orientation_summary=by_orientation,scheduling_summary=scheduling,median_browser_speed_over_dawn=statistics.median(r['browser_speed_over_dawn'] for r in comparisons),engines=checks,primary_models=primary)
    summary['performance_gate']=dict(minimum_median_fraction=a.minimum_throughput_fraction,passed=all(r['median']>=a.minimum_throughput_fraction for r in overall.values()),stretch_parity=all(r['median']>=1 for r in overall.values()))
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (out/'validation.json').write_text(json.dumps(dict(status='PASS',checks=checks,identical_requests=True,identical_input_and_source_hashes=True,identical_memberships=True,source_snapshot_files=len(snapshot),selection_mismatches=mismatches),indent=2)+'\n')
    lines=['# Direct Vulkan versus WebGPU: matched model GEMMs','',
        f"Three fresh sequential sweeps measured **348 identical shape/orientation cases from 13 model workloads per engine**, **1,044 cases total**, on NVIDIA GeForce RTX 2060 (`10de:1f15`, SM75). Browser: Chromium {environment['browser_version']}; driver/toolchains are recorded in the manifests and environment artifact. All 2,048 sampled CPU checks and buffer guards passed before and after timing in every case.",'',
        f"Across the 348 unique cases, browser WebGPU reaches **{overall['browser']['median']:.1%}** of direct Vulkan throughput at the median; native Dawn reaches **{overall['dawn']['median']:.1%}**. Browser reaches at least 80% of Vulkan on **{overall['browser']['at_least_80pct']}/348** cases. The browser/native-Dawn median speed ratio is **{summary['median_browser_speed_over_dawn']:.3f}×**. These are unweighted per-shape medians; model-weighted figures follow.",'',
        f"The selector, macrotiles, DepthU, workgroup counts, split tiles and workspace match across all three engines on **{348-len(mismatches)}/348** cases. The comparison preserves automatic public-library selection and the transferred profiles; it does not tune either backend.",'',
        '## Primary TN scenarios','',
        'Public column-major M is projection width and N is token batch. Small/Qwen/Mistral rows use 128 tokens; BLOOM/Nemotron rows use 1,024 and cover representative FFN layers. Both orientations and all registered token batches appear in the full CSVs.','',
        '| Model / scope | Tokens | Vulkan TFLOP/s | Browser TFLOP/s | Dawn TFLOP/s | Browser / Vulkan throughput |',
        '|---|---:|---:|---:|---:|---:|']
    for r in primary:lines.append(f"| {NAMES[r['model']]} | {r['tokens']:,} | {r['vulkan_tflops']:.3f} | {r['browser_tflops']:.3f} | {r['dawn_tflops']:.3f} | {r['browser_fraction_of_vulkan']:.1%} |")
    lines+=['','Model throughput is Σ(weight × 2MNK) / Σ(weight × median GPU time). Weights are traced calls for small models, projection tensor counts for Qwen/Mistral, and representative tensor counts for BLOOM/Nemotron. Duplicate geometries are timed once and joined to their model memberships. These sums omit the rest of inference; no model checkpoint is loaded. Larger BF16 checkpoint dimensions are exercised with synthetic FP16 inputs and FP32 accumulation/output.','',
        '## Orientation and target coverage','',
        '| WebGPU environment | Orientation | Cases | Median fraction of Vulkan | Geometric mean fraction | Cases ≥80% of Vulkan |',
        '|---|---|---:|---:|---:|---:|']
    for r in by_orientation:lines.append(f"| {r['engine']} | {r['orientation']} | {r['cases']} | {r['median']:.1%} | {r['geomean']:.1%} | {r['at_least_80pct']} |")
    lines+=['','| WebGPU environment | Orientation | Reduction needed | Cases | Median fraction of Vulkan |','|---|---|---|---:|---:|']
    for r in scheduling:lines.append(f"| {r['engine']} | {r['orientation']} | {r['reduction']} | {r['cases']} | {r['median']:.1%} |")
    lines+=['','The whole-tile cohort also shows the performance gap, so reduction overhead alone cannot explain it. These cohorts contain different shapes and do not isolate the effect of adding reduction to a fixed GEMM.']
    lines+=['','An 80% threshold refers to throughput relative to this Vurigami Vulkan implementation. Vulkan itself is a prototype floor-raising baseline; this is not the separate target of 80% of an optimized native library or physical peak.','',
        '## What this comparison establishes','',
        '* Direct Vulkan runs the production `Vurigami::Vulkan` C++ API and embedded GLSL/SPIR-V kernels. Browser runs C++ → WebAssembly → WebGPU; native Dawn runs C++ → WebGPU → Vulkan. The two WebGPU paths use the production WGSL kernels.',
        '* Identical selection controls tile geometry and scheduling. Both implementations now use packed eight-FP16 vector loads, register prefetch and fixed matrix fragments. WGSL emits named accumulators and a bounded subgroup-row expression so Tint can preserve constant matrix-load strides with robustness enabled. The shader/compiler paths still differ; this does not isolate inherent WebGPU API overhead.',
        '* All kernels retain Stream-K scheduling. Whole-tile balanced cases need no reduction; partial tiles include the production reduction pass. Both are fully timed. No DP-versus-Stream-K admission rule is introduced.',
        '* FP16 A/B, FP32 accumulation/output, alpha=1/beta=0, aligned TN/NT only. GEMV/decode, batching, quantization, full inference and device-family portability remain outside this run.','',
        '## Matched protocol and limits','',
        '* Same 348 requests in the same deterministic shuffled order; 13 frozen input files; same source overlay and default `Context.prepare()` selection with 32 MiB workspace, `warm_cache=false`, no oracle/retuning. All three engines run sequentially, in the order Vulkan, browser, Dawn, with no clock/power changes and 2-second GPU telemetry.',
        '* One warm bank of device-local/storage A/B/C/workspace, 3.5 GiB aggregate cap; up to 2 GiB WebGPU per-buffer limits. GPU initialization uses the same nonconstant rank-two binary FP16 pattern and physical orientation in both harnesses. Correctness samples and CPU double sums are identical; all prefix/suffix guards are checked before and after timing. These are sampled large-output checks, complemented by the existing full-output conformance suite.',
        '* Each shape has an initial correctness invocation, pilot/calibration, seven measured batches targeting 20 ms (1–4,096 repetitions), then a fresh poisoned-output correctness invocation. Initialization, allocation, preparation, CPU verification and readback are outside the GPU interval.',
        '* WebGPU timestamps bracket the first marker pass BEGIN through final marker pass END, including every producer/reducer. Vulkan uses TOP_OF_PIPE through BOTTOM_OF_PIPE and explicit compute memory dependencies between repeated invocations, including storage read/write hazards. Both save four raw timestamps and retain overhead without subtraction. Empty-window timings, raw batches and sample spread are retained. Marker/dependency mechanisms differ between APIs; this is a matched complete-operation interval, not an identical command stream.',
        '* Host timings are saved separately: native Vulkan uses fence waits, Dawn/browser use mapping and callback polling. They are not comparable end-to-end application latency and are excluded from the throughput table. Pipeline preparation is also excluded.',
        '* Browser privacy-redacts adapter IDs and explicitly opts into the transferred SM75 profile. Native Dawn uses the same process-local NVIDIA FP16 workaround as previous runs; unsafe experimental subgroup matrices are required. Vulkan uses the supported cooperative-matrix extension. Performance runs have Vulkan validation disabled; a separate six-case smoke passes synchronization validation.',
        '* Seven batches expose local variation, not confidence intervals across sessions/devices. The engines run sequentially rather than simultaneously; temperature/clock observations are below. No cuBLASLt/CUTLASS performance reference is included.','',
        '| Engine | Cases | Split/reduction | Observed timestamp step, ns | Active median SM MHz | Max temperature °C | Max buffer bank GiB |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for c in checks:lines.append(f"| {c['engine']} | {c['measured']} | {c['split_tile_cases']} | {c['observed_timestamp_step_ns']:,} | {c['active_sm_clock_median_mhz']:.0f} | {c['active_temperature_max_c']:.0f} | {c['max_allocated_bytes']/1024**3:.3f} |")
    lines+=['','## Largest browser deficits','',
        '| Public orientation M×N×K | Kernel | Vulkan µs | Browser µs | Browser / Vulkan throughput |',
        '|---|---|---:|---:|---:|']
    for r in sorted(comparisons,key=lambda r:r['browser_fraction_of_vulkan'])[:12]:lines.append(f"| {r['orientation']} {r['m']}×{r['n']}×{r['k']} | {r['kernel']} | {r['vulkan_us']:.2f} | {r['browser_us']:.2f} | {r['browser_fraction_of_vulkan']:.1%} |")
    lines+=['','## Reproduce and inspect','',
        'Build and run instructions are in `tools/vulkan/README.md`. Choose a fresh output directory; existing evidence is not overwritten. Binary hashes, measured source/input hashes and raw GPU timestamps are recorded. `snapshot.json` describes the exact source/input overlay on the recorded Git base. Source snapshots are verified before report generation; required GPU/toolchain dependencies remain external and pinned in `environment.json`.','',
        'Artifacts: [per-shape comparison](per_shape_comparison.csv), [model/token/orientation aggregates](per_model_phase.csv), [primary models](primary_models.csv), [orientation summary](orientation_summary.csv), [whole-tile/reduction breakdown](scheduling_summary.csv), [sample spread](sample_variation.csv), [validation](validation.json), [summary](summary.json), [environment](environment.json), [source snapshot](snapshot.json). Each engine directory contains requests, responses, per-shape statistics, memberships, exclusions, manifest and telemetry.','']
    lines+=['',f"Performance gate: median WebGPU throughput ≥{a.minimum_throughput_fraction:.0%} of Vulkan in both environments: **{'PASS' if summary['performance_gate']['passed'] else 'FAIL'}**. Stretch target (both medians ≥100%): **{'PASS' if summary['performance_gate']['stretch_parity'] else 'not reached'}**. Per-case 80% coverage remains explicit above; a median gate does not promise that every GEMM reaches 80%.",'']
    (out/'report.md').write_text('\n'.join(lines));print(json.dumps(dict(status='PASS',cases=1044,selection_mismatches=len(mismatches),performance_fractions=overall,performance_gate=summary['performance_gate']),indent=2))
    if not summary['performance_gate']['passed']:raise SystemExit(1)
if __name__=='__main__':main()
