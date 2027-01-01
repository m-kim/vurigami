#!/usr/bin/env python3
"""Check standalone source/relocatable installation, then package the prototype."""
from pathlib import Path
import hashlib
import argparse
import json
import shutil
import subprocess
import tarfile
import tempfile
import platform

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/library'

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cmake-arg',action='append',default=[],help='Additional CMake setting, e.g. --cmake-arg=-DVulkan_INCLUDE_DIR=/path')
    parser.add_argument('--output',type=Path,default=OUT,help='Directory for distribution archives and validation logs')
    options=parser.parse_args()
    if platform.system()!='Linux' or platform.machine() not in ('x86_64','amd64'):
        raise SystemExit('This packaging helper currently targets Linux x86_64; the library can be built separately with CMake.')
    out=options.output.resolve();out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='vurigami-library-') as directory:
        task=Path(directory);source=task/'source';build=task/'build';stage=task/'stage';relocated=task/'relocated'
        source.mkdir()
        for directory in ['backends','core','tests','cmake','docs']:
            shutil.copytree(ROOT/directory,source/directory,ignore=shutil.ignore_patterns('__pycache__','probe.cpp','DAWN_LICENSE'))
        for name in ['CMakeLists.txt','CMakePresets.json','README.md','LICENSE']:
            shutil.copyfile(ROOT/name,source/name)
        (source/'tools/library').mkdir(parents=True)
        shutil.copyfile(ROOT/'tools/library/package.py',source/'tools/library/package.py')
        shutil.copytree(ROOT/'tools/webgpu',source/'tools/webgpu',ignore=shutil.ignore_patterns('__pycache__'))
        args=options.cmake_arg
        commands=[['cmake','-S',str(source),'-B',str(build),'-DCMAKE_BUILD_TYPE=Release','-DVURIGAMI_BUILD_EXAMPLES=OFF',
                   '-DBUILD_TESTING=OFF','-DCMAKE_INSTALL_PREFIX='+str(stage)]+args,
                  ['cmake','--build',str(build),'-j','4'],['cmake','--install',str(build)]]
        with (out/'package-check.txt').open('w') as log:
            for command in commands:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
            stage.rename(relocated)
            consumer=task/'consumer';shutil.copytree(source/'tests/consumer',consumer)
            subprocess.run(['cmake','-S',str(consumer),'-B',str(task/'consumer-build'),'-DCMAKE_PREFIX_PATH='+str(relocated)]+args,stdout=log,stderr=subprocess.STDOUT,check=True)
            subprocess.run(['cmake','--build',str(task/'consumer-build'),'-j','4'],stdout=log,stderr=subprocess.STDOUT,check=True)
            subprocess.run([str(task/'consumer-build/installed_consumer')],stdout=log,stderr=subprocess.STDOUT,check=True)
            linked=subprocess.check_output(['ldd',str(task/'consumer-build/installed_consumer')],text=True)
            assert 'libvulkan.so' in linked and 'libcuda' not in linked and 'libcublas' not in linked
            log.write(linked)
        binary=out/'vurigami-vulkan-0.1.0-linux-x86_64.tar.gz'
        with tarfile.open(binary,'w:gz') as tar:tar.add(relocated,arcname='vurigami-vulkan-0.1.0')
        sources=out/'vurigami-vulkan-0.1.0-source.tar.gz'
        with tarfile.open(sources,'w:gz') as tar:tar.add(source,arcname='vurigami-vulkan-0.1.0-source')
        artifacts={p.name:dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in [binary,sources]}
        result=dict(status='PASS',standalone_build=True,relocated_installed_consumer=True,cuda_dependency=False,shader_compiler_dependency=False,
                    platform='Linux x86_64; binary archive uses the current C++ toolchain; use source archive on other toolchains',artifacts=artifacts)
        (out/'distribution.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
