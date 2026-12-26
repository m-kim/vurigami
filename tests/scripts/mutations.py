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
MUTATIONS=[
 ('workspace-budget','src/vulkan.cpp','candidate.workspace>options.workspace_limit','false'),
 ('operand-bindings','src/vulkan.cpp','views{bindings.b,bindings.a,bindings.c,bindings.workspace}','views{bindings.a,bindings.b,bindings.c,bindings.workspace}'),
 ('output-alias','src/vulkan.cpp','require(!overlaps(0,2)&&!overlaps(1,2),','require(true,'),
 ('streamk-reduction','src/vulkan.cpp','if(s.split_tiles){','if(false){'),
 ('full-subgroups','src/vulkan.cpp','if(plan)ci.stage.flags=VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;','if(false)ci.stage.flags=VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;'),
 ('push-dimensions','src/vulkan.cpp','uint32_t push[]{g.n,g.m,g.k,','uint32_t push[]{g.m,g.n,g.k,'),
 ('descriptor-lifetime','src/vulkan.cpp','~Invocation(){if(pool)vkDestroyDescriptorPool','~Invocation(){if(false)vkDestroyDescriptorPool'),
 ('streamk-boundary','../core/src/tn/model.cpp','const auto pos=W*i/g;','const auto pos=(W*i+1)/g;'),
]

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cmake-arg',action='append',default=[]);p.add_argument('--report',type=Path,required=True);p.add_argument('--jobs',type=int,default=2);args=p.parse_args()
    def run(mutation):
        name,file,before,after=mutation
        with tempfile.TemporaryDirectory(prefix='vurigami-mutant-') as folder:
            root=Path(folder);source=root/'source';build=root/'build';source.mkdir()
            for directory in ['library','core','tests','cmake']:
                shutil.copytree(ROOT/directory,source/directory,ignore=shutil.ignore_patterns('__pycache__'))
            shutil.copyfile(ROOT/'CMakeLists.txt',source/'CMakeLists.txt')
            target=source/'library'/file;code=target.read_text();assert code.count(before)==1,(name,'mutation anchor changed');target.write_text(code.replace(before,after))
            with (root/'build.log').open('w') as log:
                subprocess.run(['cmake','-S',str(source),'-B',str(build),'-DCMAKE_BUILD_TYPE=Release','-DVURIGAMI_BUILD_EXAMPLES=OFF','-DVURIGAMI_ENABLE_INSTALL=OFF']+args.cmake_arg,stdout=log,stderr=subprocess.STDOUT,check=True)
                subprocess.run(['cmake','--build',str(build),'--target','vurigami_test_adapter','-j','2'],stdout=log,stderr=subprocess.STDOUT,check=True)
            result=subprocess.run([sys.executable,str(source/'tests/conformance/run.py'),'--adapter',str(build/'tests/vurigami_test_adapter'),'--report',str(root/'result.json')],text=True,capture_output=True,timeout=180)
            report=json.loads((root/'result.json').read_text()) if (root/'result.json').exists() else {}
            killed=result.returncode!=0 and (report.get('failures') or result.returncode<0)
            return dict(name=name,killed=bool(killed),failed_cases=len(report.get('failures',[])),first_failure=(report.get('failures') or [None])[0])
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:results=list(pool.map(run,MUTATIONS))
    report=dict(status='PASS' if all(x['killed'] for x in results) else 'FAIL',mutations=len(results),killed=sum(x['killed'] for x in results),results=results)
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2));return report['status']!='PASS'
if __name__=='__main__':raise SystemExit(main())
