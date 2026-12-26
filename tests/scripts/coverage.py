#!/usr/bin/env python3
"""Report production-source line/branch coverage; excludes tests and system headers."""
import argparse
import gzip
import json
from pathlib import Path
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[2]
SOURCES=[ROOT/'core/src',ROOT/'backends/vulkan/src',ROOT/'backends/webgpu/src']
def main():
    p=argparse.ArgumentParser();p.add_argument('--build',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--minimum-lines',type=float,default=95)
    args=p.parse_args();build=args.build.resolve();files=[]
    with tempfile.TemporaryDirectory(prefix='vurigami-gcov-') as directory:
        notes=sorted(note for directory in build.rglob('CMakeFiles') for directory in directory.iterdir() if directory.name in ['origami_vulkan.dir','origami_webgpu.dir','origami_core.dir'] for note in directory.rglob('*.gcno'))
        for index,note in enumerate(notes):
            destination=Path(directory)/str(index);destination.mkdir()
            subprocess.run(['gcov','--json-format','--branch-probabilities','--branch-counts',str(note)],cwd=destination,check=True,stdout=subprocess.DEVNULL)
        for report in Path(directory).rglob('*.gcov.json.gz'):
            for entry in json.loads(gzip.decompress(report.read_bytes()))['files']:
                path=Path(entry['file'])
                if not any(path.is_relative_to(source) for source in SOURCES) or path.suffix!='.cpp':continue
                lines=entry['lines'];branches=[b for line in lines for b in line.get('branches',[])]
                files.append(dict(file=str(path.relative_to(ROOT)),lines=len(lines),covered_lines=sum(x['count']>0 for x in lines),
                                  branches=len(branches),covered_branches=sum(x['count']>0 for x in branches),
                                  uncovered_lines=[x['line_number'] for x in lines if not x['count']]))
    cache=(build/'CMakeCache.txt').read_text()
    expected=2+sum(f'VURIGAMI_BUILD_{backend}:BOOL=ON' in cache for backend in ['VULKAN','WEBGPU'])
    assert len(files)==expected,(expected,files)
    lines=sum(x['lines'] for x in files);covered=sum(x['covered_lines'] for x in files)
    branches=sum(x['branches'] for x in files);taken=sum(x['covered_branches'] for x in files)
    result=dict(status='PASS' if covered/lines*100>=args.minimum_lines else 'FAIL',line_percent=100*covered/lines,
                branch_percent=100*taken/branches,lines=lines,covered_lines=covered,branches=branches,covered_branches=taken,
                minimum_lines=args.minimum_lines,scope='Instrumented CPU conformance; branch denominator includes compiler-generated exception paths.',files=files)
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
    return result['status']!='PASS'
if __name__=='__main__':raise SystemExit(main())
