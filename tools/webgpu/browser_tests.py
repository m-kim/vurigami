#!/usr/bin/env python3
"""Run the C++ Wasm contract and independent GPU oracles in isolated Chromium."""
import argparse
import functools
import http.server
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tests/webgpu/conformance'))
import run as contract
sys.path.insert(0,str(ROOT/'tests/conformance'))
import gpu as numerical

def portable_requests():
    """Exercise every portable tile via public selection with padded strides."""
    for orientation in ('TN','NT'):
        for m in (16,32,64):
            for n in (16,32,64):
                kernel=dict(id=orientation,m=m,n=n,depth_u=16)
                p=numerical.problem(kernel,multiplier=5,k=16)
                a,b=numerical.buffers(p,lambda r,q:numerical.h((r%13-6)*(q-4)/64),
                                       lambda c,q:numerical.h((c%7-3)*(q%5-1)/32))
                dot=sum((q-4)*(q%5-1) for q in range(16))/2048
                expected=[(r%13-6)*(c%7-3)*dot for c in range(p['n']) for r in range(p['m'])]
                yield dict(id=f'{orientation}/{m}x{n}',problem=p,use_selector=True,workspace_limit=0,
                           a_f16_bits=a,b_f16_bits=b,repeats=2),expected
        # Snapdragon report. Exercise both pipelines on the same input.
        p=numerical.problem(dict(id=orientation,m=192,n=32,depth_u=16),multiplier=1,k=576)
        a,b=numerical.buffers(p,lambda r,q:numerical.h((r%3-q%7)/8),
                               lambda c,q:numerical.h((c%5+q%11)/16))
        expected=numerical.spec.dense_reference(p,a,b)
        for direct in (False,True):
            yield dict(id=f'{orientation}/192x32x576/direct={direct}',problem=p,use_selector=True,
                       portable_direct=direct,workspace_limit=33554432,a_f16_bits=a,b_f16_bits=b,repeats=2),expected
        # Six 32x32 tiles, 36 K blocks each, 32 groups. Group 5 spans
        # [33,40), crossing from a nonzero tile into an all-zero tile at 36.
        a,b=numerical.buffers(p,lambda r,q:numerical.h(float(r<32)),
                               lambda c,q:numerical.h(1))
        expected=[576.0 if r<32 else 0.0 for c in range(p['n']) for r in range(p['m'])]
        yield dict(id=f'{orientation}/tile_boundary',problem=p,use_selector=True,
                   workspace_limit=33554432,a_f16_bits=a,b_f16_bits=b,repeats=2),expected
        for budget in (0,33554432):
            p=numerical.problem(dict(id=orientation,m=32,n=32,depth_u=16),multiplier=1,k=1024)
            a,b=numerical.buffers(p,lambda r,q:numerical.h((r%3-q%7)/8),
                                   lambda c,q:numerical.h((c%5+q%11)/16))
            yield dict(id=f'{orientation}/long/{budget}',problem=p,use_selector=True,workspace_limit=budget,
                       a_f16_bits=a,b_f16_bits=b,repeats=2),numerical.spec.dense_reference(p,a,b)

def port():
    with socket.socket() as s:s.bind(('127.0.0.1',0));return s.getsockname()[1]

def main():
    if not __debug__:raise SystemExit("Run tests without Python optimization")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build',type=Path,required=True)
    parser.add_argument('--chrome',default='/snap/chromium/current/usr/lib/chromium-browser/chrome')
    parser.add_argument('--chromedriver',default='/snap/chromium/current/usr/lib/chromium-browser/chromedriver')
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--allow-nvidia-f16-workaround',action='store_true')
    parser.add_argument('--cpu-only',action='store_true')
    parser.add_argument('--expect-unsupported',action='store_true',help='Require the explicit unsupported-device gate instead of running GEMMs')
    parser.add_argument('--smoke-only',action='store_true')
    args=parser.parse_args();args.report.parent.mkdir(parents=True,exist_ok=True)
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self,*args):pass
    server=http.server.ThreadingHTTPServer(('127.0.0.1',0),functools.partial(Quiet,directory=str(args.build.resolve())))
    threading.Thread(target=server.serve_forever,daemon=True).start()
    driver_port=port();endpoint=f'http://127.0.0.1:{driver_port}'
    def request(method,path,data=None):
        req=urllib.request.Request(endpoint+path,data=None if data is None else json.dumps(data).encode(),headers={'Content-Type':'application/json'},method=method)
        try:
            with urllib.request.urlopen(req,timeout=180) as response:body=json.load(response)
        except urllib.error.HTTPError as error:raise RuntimeError(error.read().decode()) from error
        if isinstance(body.get('value'),dict) and body['value'].get('error'):raise RuntimeError(body['value'])
        return body.get('value')
    report=dict(status='FAIL',mode='C++ WebAssembly via Emdawnwebgpu in Chromium',cpu_cases=0,gpu_cases=0,workaround=args.allow_nvidia_f16_workaround)
    started=time.monotonic();session=None
    with tempfile.TemporaryDirectory(prefix='vurigami-chromium-') as profile,args.report.with_suffix('.driver.log').open('w') as log:
        environment=dict(os.environ);environment.update(__NV_PRIME_RENDER_OFFLOAD='1',__GLX_VENDOR_LIBRARY_NAME='nvidia',__VK_LAYER_NV_optimus='NVIDIA_only')
        driver=subprocess.Popen([args.chromedriver,f'--port={driver_port}','--allowed-ips=127.0.0.1'],env=environment,stdout=log,stderr=subprocess.STDOUT)
        try:
            deadline=time.monotonic()+20
            while True:
                try:request('GET','/status');break
                except Exception:
                    if driver.poll() is not None or time.monotonic()>deadline:raise
                    time.sleep(.1)
            flags=['--headless=new','--no-sandbox','--disable-gpu-sandbox','--ozone-platform=x11','--enable-logging=stderr','--disable-dev-shm-usage','--no-first-run','--enable-unsafe-webgpu','--ignore-gpu-blocklist','--enable-features=Vulkan','--use-angle=vulkan','--use-vulkan=native','--disable-vulkan-surface','--disable-software-rasterizer','--enable-blink-features=WebGPUExperimentalFeatures',f'--user-data-dir={profile}']
            if sys.platform=='darwin':
                flags=['--headless=new','--no-first-run',f'--user-data-dir={profile}']
            if args.allow_nvidia_f16_workaround:flags.append('--enable-dawn-features=allow_unsafe_apis,vulkan_enable_f16_on_nvidia')
            data=request('POST','/session',{'capabilities':{'alwaysMatch':{'browserName':'chrome','goog:loggingPrefs':{'browser':'ALL'},'goog:chromeOptions':{'binary':args.chrome,'args':flags}}}});session=data['sessionId'];base=f'/session/{session}'
            report['browser_version']=data['capabilities']['browserVersion']
            request('POST',base+'/timeouts',{'script':180000,'pageLoad':180000})
            request('POST',base+'/url',{'url':f'http://127.0.0.1:{server.server_port}/index.html'})
            def execute(script,arguments=None):return request('POST',base+'/execute/async',{'script':script,'args':arguments or []})
            ready=execute("const done=arguments[arguments.length-1];window.vurigami.ready.then(()=>done('ready')).catch(e=>done({error:String(e)}));")
            assert ready=='ready',ready
            if not args.smoke_only:
                suite=contract.cases()
                for case in suite:
                    if case['request']['op']=='parallel_prepare':case['expect']=dict(status='unsupported_operation');case.pop('checks',None)
                wire=[json.dumps(dict(c['request'],protocol=1,id=c['name'])) for c in suite]
                responses=execute("const done=arguments[arguments.length-1];(async()=>{try{const result=[];for(const line of arguments[0])result.push(await window.vurigami.cpu(line));done(result);}catch(e){done({error:String(e)});}})();",[wire])
                assert isinstance(responses,list),responses
                assert len(responses)==len(suite)
                for case,line in zip(suite,responses):contract.verify(case,json.loads(line))
                report['cpu_cases']=len(suite)
                print(f'PASS browser C++ Wasm CPU contract: {len(suite)} cases',flush=True)
            def gpu_call(wire):
                result=execute("const done=arguments[arguments.length-1];window.vurigami.gpu(arguments[0]).then(done).catch(e=>done(JSON.stringify({status:'transport_error',message:String(e)})));",[json.dumps(wire)])
                return json.loads(result)
            if not args.cpu_only:

                capability=gpu_call(dict(protocol=1,id='capabilities',op='capabilities'));report['capabilities']=capability
                if args.expect_unsupported:
                    assert capability['status']=='unsupported_device',capability
                    report['expected_unsupported']=True
                else:
                    assert capability['status']=='ok',capability
                    print('GPU capabilities',json.dumps(capability),flush=True)
                    demo=gpu_call(dict(protocol=1,id='demo',op='demo'));assert demo['status']=='ok',demo;report['demo']=demo;print('PASS browser C++ selector demo',flush=True)
                    if not args.smoke_only:
                        checked=0;seen=set()
                        portable=capability['result']['family']=='portable-wgsl'
                        for request_case,expected in (portable_requests() if portable else numerical.requests()):
                            request_case.update(protocol=1,op='gemm');response=gpu_call(request_case);numerical.verify(response,request_case,expected)
                            report['gpu_cases']+=1;checked+=len(expected);seen.add(response['result']['kernel'])
                            if portable:
                                assert response['result']['kernel'].startswith('portable_')
                                if request_case['id'].endswith('/tile_boundary'):
                                    result=response['result']
                                    assert (result['groups'],result['split_tiles'])==(32,6)
                                    assert '_m32n32k16_' in result['kernel']
                                direct=request_case.get('portable_direct',False)
                                assert response['result']['kernel'].startswith('portable_direct_')==direct
                                assert bool(response['result']['split_tiles'])==(bool(request_case['workspace_limit']) and not direct)
                            print('PASS browser',request_case['id'],flush=True)
                        assert len(seen)==(20 if portable else 46)
                        report.update(shader_configurations=len(seen),checked_output_elements=checked)
            report.update(status='PASS',seconds=round(time.monotonic()-started,3))
        except Exception as error:
            report['error']=str(error)
            if session:
                try:report['browser_log']=request('POST',base+'/log',{'type':'browser'})
                except Exception:pass
            raise
        finally:
            if session:
                try:request('DELETE',f'/session/{session}')
                except Exception:pass
            driver.terminate()
            try:driver.wait(timeout=10)
            except subprocess.TimeoutExpired:driver.kill();driver.wait()
            server.shutdown();server.server_close();args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
