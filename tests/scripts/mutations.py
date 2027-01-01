#!/usr/bin/env python3
"""Prove conformance detects semantic regressions in isolated source copies."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[2]
VULKAN_MUTATIONS=[
 ('workspace-budget','backends/vulkan/src/vulkan.cpp','candidate.workspace>options.workspace_limit','false'),
 ('operand-bindings','backends/vulkan/src/vulkan.cpp','views{bindings.b,bindings.a,bindings.c,bindings.workspace}','views{bindings.a,bindings.b,bindings.c,bindings.workspace}'),
 ('output-alias','backends/vulkan/src/vulkan.cpp','require(!overlaps(0,2)&&!overlaps(1,2),','require(true,'),
 ('streamk-reduction','backends/vulkan/src/vulkan.cpp','if(s.split_tiles){','if(false){'),
 ('full-subgroups','backends/vulkan/src/vulkan.cpp','if(plan && !portable)ci.stage.flags=VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;','if(false)ci.stage.flags=VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;'),
 ('push-dimensions','backends/vulkan/src/vulkan.cpp','uint32_t push[]{g.n,g.m,g.k,','uint32_t push[]{g.m,g.n,g.k,'),
 ('descriptor-lifetime','backends/vulkan/src/vulkan.cpp','~Invocation(){if(pool)vkDestroyDescriptorPool','~Invocation(){if(false)vkDestroyDescriptorPool'),
 ('streamk-boundary','core/src/tn/model.cpp','const auto pos=W*i/g;','const auto pos=(W*i+1)/g;'),
]

WEBGPU_MUTATIONS=[
 ('workspace-budget','backends/webgpu/src/webgpu.cpp','p.workspace>options.workspace_limit','false'),
 ('operand-bindings','backends/webgpu/src/webgpu.cpp','views{bindings.b,bindings.a,bindings.c,bindings.workspace}','views{bindings.a,bindings.b,bindings.c,bindings.workspace}'),
 ('output-alias','backends/webgpu/src/webgpu.cpp','require(!overlaps(0,2)&&!overlaps(1,2),','require(true,'),
 ('omitted-reduction','backends/webgpu/src/webgpu.cpp','if(p.selection.split_tiles)pass','if(false)pass'),
 ('public-axes','backends/webgpu/src/webgpu.cpp','uint32_t params[]{g.n,g.m,g.k,','uint32_t params[]{g.m,g.n,g.k,'),
 # Simulate trusting adapter support when the device did not enable the feature.
 ('enabled-features','backends/webgpu/src/webgpu.cpp','wgpuDeviceHasFeature(attach.device,f)','wgpuAdapterHasFeature(attach.adapter,f)'),
 ('writable-dummy-alias','backends/webgpu/src/webgpu.cpp','views[3]={ctx.dummy,0,1024};','views[3]=bindings.c;views[3].bytes=1024;'),
 ('bind-group-leak','backends/webgpu/src/webgpu.cpp','if(group)wgpuBindGroupRelease(group);','if(false)wgpuBindGroupRelease(group);'),
 ('uniform-values','backends/webgpu/src/webgpu.cpp','std::memcpy(mapped,params,64);','std::memset(mapped,0,64);'),
 ('streamk-boundary','core/src/tn/model.cpp','const auto pos=W*i/g;','const auto pos=(W*i+1)/g;'),
]
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cmake-arg',action='append',default=[]);p.add_argument('--report',type=Path,required=True);p.add_argument('--jobs',type=int,default=2);p.add_argument('--backend',choices=['vulkan','webgpu'],default='vulkan');args=p.parse_args()
    mutations=VULKAN_MUTATIONS if args.backend=='vulkan' else WEBGPU_MUTATIONS
    adapter='vurigami_test_adapter' if args.backend=='vulkan' else 'vurigami_webgpu_test_adapter'
    subdir='tests' if args.backend=='vulkan' else 'tests/webgpu'
    runner='tests/conformance/run.py' if args.backend=='vulkan' else 'tests/webgpu/conformance/run.py'
    def run(mutation):
        name,file,before,after=mutation
        with tempfile.TemporaryDirectory(prefix='vurigami-mutant-') as folder:
            root=Path(folder);source=root/'source';build=root/'build';source.mkdir()
            for directory in ['backends','core','tests','cmake']:
                shutil.copytree(ROOT/directory,source/directory,ignore=shutil.ignore_patterns('__pycache__'))
            shutil.copyfile(ROOT/'CMakeLists.txt',source/'CMakeLists.txt')
            target=source/file;code=target.read_text();assert code.count(before)==1,(name,'mutation anchor changed');target.write_text(code.replace(before,after))
            with (root/'build.log').open('w') as log:
                subprocess.run(['cmake','-S',str(source),'-B',str(build),'-DCMAKE_BUILD_TYPE=Release','-DVURIGAMI_BUILD_EXAMPLES=OFF','-DVURIGAMI_ENABLE_INSTALL=OFF','-DVURIGAMI_BUILD_VULKAN='+('ON' if args.backend=='vulkan' else 'OFF'),'-DVURIGAMI_BUILD_WEBGPU='+('ON' if args.backend=='webgpu' else 'OFF')]+(['-DDawn_DIR='+str(ROOT/'.deps/webgpu/dawn/lib64/cmake/Dawn')] if args.backend=='webgpu' else [])+args.cmake_arg,stdout=log,stderr=subprocess.STDOUT,check=True)
                subprocess.run(['cmake','--build',str(build),'--target',adapter,'-j','2'],stdout=log,stderr=subprocess.STDOUT,check=True)
            result=subprocess.run([sys.executable,str(source/runner),'--adapter',str(build/subdir/adapter),'--report',str(root/'result.json')],text=True,capture_output=True,timeout=180)
            report=json.loads((root/'result.json').read_text()) if (root/'result.json').exists() else {}
            killed=result.returncode!=0 and (report.get('failures') or result.returncode<0)
            return dict(name=name,killed=bool(killed),failed_cases=len(report.get('failures',[])),first_failure=(report.get('failures') or [None])[0])
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:results=list(pool.map(run,mutations))
    report=dict(status='PASS' if all(x['killed'] for x in results) else 'FAIL',mutations=len(results),killed=sum(x['killed'] for x in results),results=results)
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2));return report['status']!='PASS'
if __name__=='__main__':raise SystemExit(main())
