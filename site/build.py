#!/usr/bin/env python3
"""Package the existing C++ Wasm runner and the static benchmark site. No JS build step."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT=Path(__file__).resolve().parents[1]
SITE=ROOT/'site'
def digest(data):return hashlib.sha256(data).hexdigest()
def build(build_dir,output):
    output=output.resolve();build_dir=build_dir.resolve()
    # Never allow cleanup to remove sources or build inputs.
    if output!=SITE/'dist':raise ValueError('Output must be site/dist')
    assets={name:build_dir/'tools/webgpu'/name for name in ['vurigami_webgpu_bench.js','vurigami_webgpu_bench.wasm']}
    for p in assets.values():
        if not p.is_file():raise FileNotFoundError(f'{p}: build vurigami_webgpu_bench with the wasm preset first')
    licenses=[ROOT/'LICENSE',ROOT/'backends/webgpu/LICENSE.NVIDIA',SITE/'licenses/DAWN.txt',SITE/'licenses/EMSCRIPTEN.txt']
    source_paths=[ROOT/'CMakeLists.txt',ROOT/'CMakePresets.json',SITE/'build.py',SITE/'suite.json',SITE/'worker.mjs',SITE/'package.json',SITE/'package-lock.json',*licenses]
    source_paths.extend((SITE/'migrations').glob('*.sql'))
    for folder in ['core','backends/webgpu','tools/webgpu','tests/support','cmake','site/public']:
        source_paths.extend(p for p in (ROOT/folder).rglob('*') if p.is_file())
    source_paths=sorted(set(p for p in source_paths if '__pycache__' not in p.parts and p.suffix!='.pyc'))
    sources={str(p.relative_to(ROOT)):digest(p.read_bytes()) for p in source_paths}
    suite_bytes=(SITE/'suite.json').read_bytes();suite=json.loads(suite_bytes)
    provenance=dict(schemaVersion=1,gitCommit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                    suiteSha256=digest(suite_bytes),sourceSha256=sources,
                    artifacts={name:digest(p.read_bytes()) for name,p in assets.items()})
    build_id=digest(json.dumps(provenance,sort_keys=True,separators=(',',':')).encode())
    manifest={**provenance,'buildId':build_id,'suite':suite,
              'timing':'GPU timestamps or local host timing with completion overhead; >=0.5s accumulated per case; compilation, allocation, warm-up and correctness excluded; warm buffers',
              'correctness':'2048 sampled CPU oracle comparisons plus all buffer guards before and after timing; separate full-output conformance suite'}
    if output.exists():shutil.rmtree(output)
    shutil.copytree(SITE/'public',output)
    (output/'.nojekyll').touch()
    runtime=output/'runtime';runtime.mkdir()
    for name,p in assets.items():shutil.copy2(p,runtime/name)
    (output/'NOTICE.txt').write_text('\n\n'.join(str(p.relative_to(ROOT))+'\n\n'+p.read_text() for p in licenses)+'\n')
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    # Worker uses a bundled manifest, rather than trusting a client-submitted one.
    (SITE/'generated').mkdir(exist_ok=True)
    (SITE/'generated/manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'Built {output}\nBuild {build_id}\n{len(suite["shapes"])*len(suite["orientations"])} cases')
    return manifest
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--build',type=Path,default=ROOT/'build/wasm');args=parser.parse_args()
    build(args.build,SITE/'dist')
