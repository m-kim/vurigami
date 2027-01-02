#!/usr/bin/env python3
"""Execute every shipped shader configuration using language-neutral GEMM requests."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import threading
import time
import spec

HERE=Path(__file__).resolve().parent
CONFIG=json.loads((HERE.parent/'fixtures/numerics-v1.json').read_text())
def h(x):return struct.unpack('<H',struct.pack('<e',x))[0]
def f(bits):return struct.unpack('<f',struct.pack('<I',bits))[0]

def plan(problem,kernel,groups):
    tiles=problem['m']//kernel['m']*(problem['n']//kernel['n']);iterations=problem['k']//kernel['depth_u']
    counts=spec.fragments(tiles,iterations,groups);splits=sum(x>1 for x in counts)
    # Minimal sufficient allocation is an independent oracle for shader slot addressing.
    slots=max(counts)
    return dict(groups=groups,slots=slots,split_tiles=splits,workspace_bytes=tiles*slots*kernel['m']*kernel['n']*4 if splits else 0)

def problem(kernel,multiplier=2,k=None):
    m,n=kernel['m']*multiplier,kernel['n']*multiplier;k=k or kernel['depth_u']*5;orientation=kernel['id'][:2]
    return dict(m=m,n=n,k=k,orientation=orientation,lda=(k if orientation=='TN' else m)+8,
                ldb=(k if orientation=='TN' else n)+16,ldc=m+7)

def buffers(p,fill_a,fill_b):
    m,n,k=(p[x] for x in ['m','n','k']);tn=p['orientation']=='TN'
    a=[0x7e00]*((m if tn else k)*p['lda']);b=[0x7e00]*((n if tn else k)*p['ldb'])
    for row in range(m):
        for q in range(k):a[row*p['lda']+q if tn else q*p['lda']+row]=fill_a(row,q)
    for col in range(n):
        for q in range(k):b[col*p['ldb']+q if tn else q*p['ldb']+col]=fill_b(col,q)
    return a,b

def requests(portable=False):
    catalog=spec.catalog()
    if portable:
        catalog=[dict(id=f'{o}_m{m}n{n}k16_w1x1',m=m,n=n,depth_u=16,wave_m=1,wave_n=1,threads=m*n//16)
                 for o in ('TN','NT') for m in (16,32,64) for n in (16,32,64)]
    for kernel in catalog:
        p=problem(kernel);m,n,k=(p[x] for x in ['m','n','k'])
        row=[(i%7-3)/8 for i in range(m)];col=[(i%5-2)/4 for i in range(n)]
        aq=[(q%11-5)/16 for q in range(k)];bq=[((q*3)%13-6)/32 for q in range(k)]
        a,b=buffers(p,lambda r,q:h(row[r]*aq[q]),lambda c,q:h(col[c]*bq[q]))
        dot=math.fsum(x*y for x,y in zip(aq,bq));expected=[row[r]*col[c]*dot for c in range(n) for r in range(m)]
        for mode in CONFIG['all_kernel_modes']:
            groups=4 if mode=='whole_tiles' else 3
            yield dict(id=f'{kernel["id"]}/{mode}',problem=p,kernel=kernel,plan=plan(p,kernel,groups),a_f16_bits=a,b_f16_bits=b,repeats=CONFIG['repeats']),expected
    for orientation in ['TN','NT']:
        if portable:
            kernel=next(k for k in catalog if k['id']==f'{orientation}_m32n32k16_w1x1')
            p=problem(kernel,multiplier=1,k=576)
            p['m']=192
            p['ldc']=199
            if orientation=='NT':p['lda']=200
            # Group 5 owns blocks [33,40) and crosses into a zero tile at 36.
            a,b=buffers(p,lambda r,q:h(float(r<32)),lambda c,q:h(1))
            expected=[576.0 if r<32 else 0.0 for c in range(p['n']) for r in range(p['m'])]
            yield dict(id=f'{orientation}/tile_boundary',problem=p,kernel=kernel,plan=plan(p,kernel,32),
                       a_f16_bits=a,b_f16_bits=b,repeats=2),expected
        depth=16 if portable else 64
        kernel=next(k for k in catalog if k['id']==f'{orientation}_m32n16k{depth}_w1x1')
        p=problem(kernel,multiplier=1,k=128);p['n']=32
        if orientation=='NT':p['ldb']=48
        for seed in CONFIG['dense_seeds']:
            rng=random.Random(seed)
            a,b=buffers(p,lambda r,q:h(rng.uniform(-1,1)/3),lambda c,q:h(rng.uniform(-1,1)/7))
            yield dict(id=f'{orientation}/dense/{seed}',problem=p,kernel=kernel,plan=plan(p,kernel,3),a_f16_bits=a,b_f16_bits=b,repeats=2),spec.dense_reference(p,a,b)
        for special in CONFIG['special_values']:
            av,bv={'zero':(0,1),'maximum_finite':(65504,1/1024),'nan':(math.nan,1),'positive_infinity':(math.inf,1),'subnormal':(2**-24,1)}[special]
            a,b=buffers(p,lambda r,q:h(av),lambda c,q:h(bv));value=av*bv*p['k']
            yield dict(id=f'{orientation}/special/{special}',problem=p,kernel=kernel,plan=plan(p,kernel,3),a_f16_bits=a,b_f16_bits=b,repeats=2),[value]*(p['m']*p['n'])

def verify(response,request,expected):
    assert response['protocol']==1 and response['id']==request['id'] and response['status']=='ok',response
    result=response['result']
    assert result['guards_ok'] and result['padding_ok'] and result['inputs_unchanged'],'buffer integrity failed'
    actual=result['c_f32_bits'];assert len(actual)==len(expected)
    atol,rtol=(CONFIG['finite_tolerance'][key] for key in ['absolute','relative'])
    for i,(bits,reference) in enumerate(zip(actual,expected)):
        value=f(bits)
        if math.isnan(reference):assert math.isnan(value),(i,value,'expected NaN')
        elif math.isinf(reference):assert value==reference,(i,value,'expected infinity')
        else:assert math.isfinite(value) and abs(value-reference)<=atol+rtol*abs(reference),(i,value,reference)

def main():
    if not __debug__:raise SystemExit('Run conformance without Python -O/PYTHONOPTIMIZE; assertions are test checks.')
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--vulkan',action='store_true');parser.add_argument('--adapter',required=True);parser.add_argument('--report',type=Path);args=parser.parse_args()
    log=args.report.with_suffix('.stderr.txt') if args.report else Path('gpu-adapter.stderr.txt')
    log.parent.mkdir(parents=True,exist_ok=True)
    results=[];started=time.monotonic()
    with log.open('w') as stderr:
        process=subprocess.Popen([args.adapter],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=stderr,text=True)
        try:
            process.stdin.write(json.dumps(dict(protocol=1,id='caps',op='capabilities'))+'\n')
            process.stdin.flush()
            caps=json.loads(process.stdout.readline())
            assert caps['status']=='ok',caps
            size=caps['result']['matrix_size']
            assert size in (8,16,4 if args.vulkan else 0),caps
            portable=size in (0,4)
            for request,expected in requests(portable):
                timer=threading.Timer(180,process.kill);timer.start()
                try:
                    request.update(protocol=1,op='gemm')
                    process.stdin.write(json.dumps(request,allow_nan=False)+'\n');process.stdin.flush()
                    line=process.stdout.readline();assert line,'GPU adapter terminated; see '+str(log)
                    response=json.loads(line);verify(response,request,expected)
                    results.append(dict(id=request['id'],kernel=request['kernel']['id'],status='PASS',elements=len(expected)))
                    print('PASS',request['id'],flush=True)
                finally:timer.cancel()
            process.stdin.close();extra=process.stdout.read();returncode=process.wait(timeout=30)
            assert returncode==0 and not extra.strip(),(returncode,extra[:500])
        finally:
            if process.poll() is None:process.kill();process.wait()
    diagnostics=log.read_text();assert not any(x in diagnostics for x in ['Validation Error','VUID-','SYNC-HAZARD']),diagnostics[-3000:]
    configurations=18 if portable else 46
    assert len({x['kernel'] for x in results})==configurations
    report=dict(protocol=1,status='PASS',cases=len(results),shader_configurations=configurations,repeats=2,
                checked_output_elements=sum(x['elements'] for x in results),seconds=round(time.monotonic()-started,3),
                validation_layer=os.environ.get('VK_INSTANCE_LAYERS',''),synchronization_validation=os.environ.get('VK_LAYER_VALIDATE_SYNC')=='1',cases_detail=results)
    if args.report:args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='cases_detail'},indent=2))

if __name__=='__main__':main()
