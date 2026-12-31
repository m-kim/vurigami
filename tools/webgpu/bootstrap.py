#!/usr/bin/env python3
"""Install pinned build dependencies locally under .deps; never modifies system packages."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
import zipfile
ROOT=Path(__file__).resolve().parents[2]

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--native',action='store_true',help='Also fetch the Linux x86_64 native Dawn SDK');parser.add_argument('--native-only',action='store_true',help='Fetch only native Dawn, without Emscripten');args=parser.parse_args()
    lock=json.loads((ROOT/'tools/webgpu/dependencies.json').read_text());deps=ROOT/'.deps/webgpu';deps.mkdir(parents=True,exist_ok=True)
    if not args.native_only:
        sdk=deps/'emsdk'
        if not sdk.exists():
            subprocess.run(['git','init',str(sdk)],check=True)
            subprocess.run(['git','-C',str(sdk),'remote','add','origin','https://github.com/emscripten-core/emsdk.git'],check=True)
            subprocess.run(['git','-C',str(sdk),'fetch','--depth','1','origin',lock['emsdk_commit']],check=True)
            subprocess.run(['git','-C',str(sdk),'checkout','--detach','FETCH_HEAD'],check=True)
        revision=subprocess.check_output(['git','-C',str(sdk),'rev-parse','HEAD'],text=True).strip()
        if revision!=lock['emsdk_commit']:raise SystemExit('Existing .deps/emsdk differs from dependencies.json; use a separate SDK or restore the pinned revision.')
        subprocess.run([str(sdk/'emsdk'),'install',lock['emscripten']],check=True)
        subprocess.run([str(sdk/'emsdk'),'activate',lock['emscripten']],check=True)
    def download(item):
        path=deps/item['url'].rsplit('/',1)[1]
        if not path.exists():urllib.request.urlretrieve(item['url'],path)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:raise SystemExit('Dependency checksum mismatch: '+str(path))
        return path
    if not args.native_only:
        with zipfile.ZipFile(download(lock['emdawn'])) as archive:archive.extractall(deps/'emdawnwebgpu')
    if (args.native or args.native_only) and not (deps/'dawn').exists():
        archive=download(lock['native_dawn'])
        with tempfile.TemporaryDirectory(dir=deps,prefix='dawn-extract-') as temp:
            with tarfile.open(archive) as tar:
                for member in tar.getmembers():
                    destination=(Path(temp)/member.name).resolve()
                    if not destination.is_relative_to(Path(temp).resolve()) or member.issym() or member.islnk():raise SystemExit('Unsafe archive entry')
                tar.extractall(temp)
            config=next(Path(temp).rglob('DawnConfig.cmake'))
            prefix=config.parents[3]
            shutil.move(str(prefix),deps/'dawn')
    print('Native Dawn ready.' if args.native_only else 'Dependencies ready. In your shell: source .deps/webgpu/emsdk/emsdk_env.sh')

if __name__=='__main__':main()
