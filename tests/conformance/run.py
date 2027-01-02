#!/usr/bin/env python3
"""Language-independent JSONL conformance runner. Python standard library only."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import traceback
from fixtures import generated
import spec

HERE=Path(__file__).resolve().parent

def subset(expected,actual,path=''):
    if isinstance(expected,dict):
        assert isinstance(actual,dict),(path,'object expected',actual)
        for key,value in expected.items():assert key in actual,(path,'missing',key);subset(value,actual[key],path+'/'+key)
    elif isinstance(expected,list):
        assert isinstance(actual,list) and len(expected)==len(actual),(path,'array length',expected,actual)
        for i,(a,b) in enumerate(zip(expected,actual)):subset(a,b,path+'/'+str(i))
    elif isinstance(expected,float):assert math.isclose(expected,actual,rel_tol=1e-11,abs_tol=1e-8),(path,expected,actual)
    else:assert type(expected)==type(actual) and expected==actual,(path,expected,actual)

def pointer(value,path):
    for key in path.split('/')[1:]:value=value[int(key)] if isinstance(value,list) else value[key.replace('~1','/').replace('~0','~')]
    return value

def verify(case,response):
    request=case['request'];subset(case['expect'],response)
    assert response['protocol']==1 and response['id']==case['name']
    audit=response['audit'];assert audit['live']==0,('resource leak',audit)
    assert audit['created']==audit['destroyed'],('unbalanced resource ownership',audit)
    for check in case.get('checks',[]):
        value=pointer(response,check['path'])
        if 'equals' in check:subset(check['equals'],value,check['path'])
        if check.get('catalog'):assert value==spec.catalog(), 'kernel inventory drift'
        if check.get('sorted_scores'):assert all(math.isfinite(x['score']) for x in value) and all(a['score']<=b['score'] for a,b in zip(value,value[1:]))
        if check.get('all_equal'):assert len(value)>1 and len(set(value))==1
    if response['status']!='ok':return
    result=response['result'];kind=case.get('property')
    if kind=='enumeration':
        assert len(result)<=128 and len({p['id'] for p in result})==len(result)
        catalog={p['id']:p for p in spec.enumeration_catalog()}
        for p in result:
            assert p['kernel']==catalog[p['kernel']['id']]
            spec.check_plan(request['problem'],p)
    elif kind=='edge':
        subset(spec.extents(request['problem']),result)
        assert result['kernel'].startswith('portable_edge_'+request['problem']['orientation']+'_')
        assert result['groups']>0
    elif kind=='partition' and result['legal']:spec.check_plan(request['problem'],result['plan'])
    elif kind in ['selection','record']:
        p=result['plan'] if kind=='record' else result
        subset(spec.extents(request['problem']),p)
        assert p['workspace_bytes']<=request.get('workspace_limit',33554432)
        assert p['extrapolated']==(request['problem'].get('orientation','TN')=='NT')
        catalog={k['id']:k for k in spec.catalog()};k=catalog[p['kernel']]
        subset({x:k[x] for x in ['m','n','depth_u']},p)
        events=response['audit']['events'];pipelines=[x for x in events if x['kind']=='pipeline']
        assert [x['shader'] for x in pipelines]==['reduce',request['problem'].get('orientation','TN')]
        assert pipelines[1]['full_subgroups'], 'full-subgroup requirement omitted'
        assert pipelines[1]['specialization']==[k['n'],k['m'],k['depth_u'],k['wave_n'],k['wave_m'],8,k['threads'],0,16]
        if kind=='record':check_record(request,response,k)

def check_record(request,response,kernel):
    result=response['result'];p=result['plan'];g=request['problem'];tn=g.get('orientation','TN')=='TN'
    operations=result['invocations']*request.get('record_repeats',1)
    events=response['audit']['events'];commands=[e for e in events if e['kind'] not in ['pipeline','pipeline_layout','descriptor_layout']]
    kinds=['bind_pipeline','bind_descriptors','push','dispatch']+(['barrier','bind_pipeline','dispatch'] if p['split_tiles'] else [])
    assert [e['kind'] for e in commands]==kinds*operations,'recording/reduction/barrier order'
    assert response['audit']['calls']['update_sets']==result['invocations'],'record updated immutable descriptors'
    if request.get('release_owners'):assert result['retained_live']>0
    pushes=[e['values'] for e in commands if e['kind']=='push']
    expected=[g['n'],g['m'],g['k'],g.get('ldb',g['k'] if tn else g['n']),g.get('lda',g['k'] if tn else g['m']),g.get('ldc',g['m']),p['n'],p['m'],p['depth_u'],2,0,p['groups']]
    assert all(push[:12]==expected for push in pushes),'transpose/stride/push-constant mapping'
    grids=[e['grid'] for e in commands if e['kind']=='dispatch']
    expected_grids=[[p['groups'],1,1]]+([[(g['m']*g['n']+255)//256,1,1]] if p['split_tiles'] else [])
    assert grids==expected_grids*operations
    for barrier in [e for e in commands if e['kind']=='barrier']:
        assert barrier['src_stage']==barrier['dst_stage']==2048 and barrier['src_access']&64 and barrier['dst_access']&32
    binding_events=[e['bindings'] for e in commands if e['kind']=='bind_descriptors']
    for i,source in enumerate(request.get('bindings',[{}])):
        def operand(name,default,required):
            value=dict(buffer=default,offset=256,bytes=required);value.update(source.get(name,{}));value['bytes']=required;return value
        a=operand('a',11,p['a_bytes']);b=operand('b',12,p['b_bytes']);c=operand('c',13,p['c_bytes'])
        scratch=operand('workspace',14,p['workspace_bytes']) if p['workspace_bytes'] else dict(c,bytes=4)
        assert all(binds=={'0':b,'1':a,'2':c,'3':scratch} for binds in binding_events[i*request.get('record_repeats',1):(i+1)*request.get('record_repeats',1)]),'descriptor order, ranges or binding isolation'

def cases():
    data=json.loads((HERE.parent/'fixtures/api-v1.json').read_text());assert data['protocol']==1
    goldens=HERE.parent/'fixtures/selector-v1.json'
    snapshots=json.loads(goldens.read_text())['cases']
    return data['cases']+snapshots+list(generated())

def main():
    if not __debug__:raise SystemExit('Run conformance without Python -O/PYTHONOPTIMIZE; assertions are test checks.')
    parser=argparse.ArgumentParser(description=__doc__)
    input_mode=parser.add_mutually_exclusive_group()
    input_mode.add_argument('--adapter',help='Executable implementing tests/PROTOCOL.md')
    input_mode.add_argument('--responses',type=Path,help='Verify previously collected JSONL responses')
    parser.add_argument('--export-requests',type=Path,help='Export exact requests for another implementation')
    parser.add_argument('--report',type=Path)
    parser.add_argument('--core',action='store_true',help='Run SDK-independent catalogue, ranking and scheduling cases')
    parser.add_argument('--only',help='Run case names containing this text')
    args=parser.parse_args();suite=[c for c in cases() if not args.only or args.only in c['name']]
    if args.core:suite=[c for c in suite if c['request']['op'] in ['catalog','enumerate','make_plan','rank']]
    assert suite and len({c['name'] for c in suite})==len(suite)
    requests=[dict(c['request'],protocol=1,id=c['name']) for c in suite]
    wire=''.join(json.dumps(r,ensure_ascii=True)+'\n' for r in requests)
    if args.export_requests:
        args.export_requests.parent.mkdir(parents=True,exist_ok=True);args.export_requests.write_text(wire)
        if not args.adapter and not args.responses:
            print(f'Exported {len(requests)} requests to {args.export_requests}');return 0
    if not args.adapter and not args.responses:parser.error('--adapter, --responses or --export-requests is required')
    started=time.monotonic()
    if args.adapter:
        completed=subprocess.run([args.adapter],input=wire,text=True,capture_output=True,timeout=150)
        if completed.returncode:sys.stderr.write(completed.stderr);raise SystemExit(f'adapter exited {completed.returncode}')
        lines=completed.stdout.splitlines()
    else:lines=args.responses.read_text().splitlines()
    assert len(lines)==len(suite),f'expected {len(suite)} JSONL responses, got {len(lines)}'
    failures=[]
    for case,line in zip(suite,lines):
        try:verify(case,json.loads(line))
        except Exception as error:failures.append(dict(name=case['name'],error=str(error)));print('FAIL',case['name'],str(error),file=sys.stderr)
    report=dict(protocol=1,status='FAIL' if failures else 'PASS',cases=len(suite),passed=len(suite)-len(failures),failures=failures,seconds=round(time.monotonic()-started,3))
    if args.report:args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2));return bool(failures)

if __name__=='__main__':raise SystemExit(main())
