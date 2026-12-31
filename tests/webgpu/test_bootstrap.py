#!/usr/bin/env python3
"""Exercise SDK installation from an empty checkout without network access."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT=Path(__file__).resolve().parents[2]
SPEC=importlib.util.spec_from_file_location('webgpu_bootstrap',ROOT/'tools/webgpu/bootstrap.py')
bootstrap=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bootstrap)

class BootstrapTests(unittest.TestCase):
    def test_webgpu_install_without_deps_parent_and_cached_rerun(self):
        data=io.BytesIO()
        with zipfile.ZipFile(data,'w') as archive:
            archive.writestr('emdawnwebgpu_pkg/emdawnwebgpu.port.py','# test port\n')
        content=data.getvalue()
        with tempfile.TemporaryDirectory(prefix='vurigami-bootstrap-') as directory:
            root=Path(directory)
            lock={'emscripten':'test-version','emsdk_commit':'pinned-revision',
                  'emdawn':{'url':'https://example.invalid/emdawn.zip','sha256':hashlib.sha256(content).hexdigest()}}
            source=root/'tools/webgpu';source.mkdir(parents=True)
            (source/'dependencies.json').write_text(json.dumps(lock))
            self.assertFalse((root/'.deps').exists())
            def download(url,destination):
                self.assertEqual(url,lock['emdawn']['url'])
                Path(destination).write_bytes(content)
            def command(args,**kwargs):
                if args[:2]==['git','init']:Path(args[2]).mkdir()
            with patch.object(bootstrap,'ROOT',root),patch('sys.argv',['bootstrap.py']),\
                 patch.object(bootstrap.subprocess,'run',side_effect=command) as run,\
                 patch.object(bootstrap.subprocess,'check_output',return_value='pinned-revision\n'),\
                 patch.object(bootstrap.urllib.request,'urlretrieve',side_effect=download) as retrieve:
                bootstrap.main()
                self.assertEqual((root/'.deps/webgpu/emdawnwebgpu/emdawnwebgpu_pkg/emdawnwebgpu.port.py').read_text(),'# test port\n')
                self.assertTrue((root/'.deps/webgpu/emsdk').is_dir())
                bootstrap.main()
                self.assertEqual(retrieve.call_count,1)
                self.assertEqual(sum(call.args[0][:2]==['git','init'] for call in run.call_args_list),1)

    def test_native_only_install_without_deps_parent(self):
        data=io.BytesIO()
        with tarfile.open(fileobj=data,mode='w:gz') as archive:
            for name,content in [('lib64/cmake/Dawn/DawnConfig.cmake',b'# test SDK\n'),('include/dawn/webgpu.h',b'// test header\n')]:
                entry=tarfile.TarInfo('sdk/'+name);entry.size=len(content)
                archive.addfile(entry,io.BytesIO(content))
        content=data.getvalue()
        with tempfile.TemporaryDirectory(prefix='vurigami-bootstrap-native-') as directory:
            root=Path(directory);source=root/'tools/webgpu';source.mkdir(parents=True)
            lock={'native_dawn':{'url':'https://example.invalid/dawn.tar.gz','sha256':hashlib.sha256(content).hexdigest()}}
            (source/'dependencies.json').write_text(json.dumps(lock))
            self.assertFalse((root/'.deps').exists())
            with patch.object(bootstrap,'ROOT',root),patch('sys.argv',['bootstrap.py','--native-only']),\
                 patch.object(bootstrap.subprocess,'run') as run,\
                 patch.object(bootstrap.urllib.request,'urlretrieve',side_effect=lambda url,path:Path(path).write_bytes(content)):
                bootstrap.main()
                run.assert_not_called()
            self.assertEqual((root/'.deps/webgpu/dawn/include/dawn/webgpu.h').read_bytes(),b'// test header\n')
            self.assertFalse((root/'.deps/webgpu/emsdk').exists())

if __name__=='__main__':unittest.main(verbosity=2)
