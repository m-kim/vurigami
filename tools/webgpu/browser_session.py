"""Isolated loopback WebDriver transport for the C++ Wasm benchmark."""
import functools
import http.server
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request

class Browser:
    def __init__(self,build,log,workaround=True,page='bench.html',ready_script=None):
        self.build=Path(build).resolve();self.log_path=Path(log);self.workaround=workaround;self.session=None;self.page=page;self.ready_script=ready_script
    def request(self,method,path,data=None):
        req=urllib.request.Request(self.endpoint+path,data=None if data is None else json.dumps(data).encode(),headers={'Content-Type':'application/json'},method=method)
        try:
            with urllib.request.urlopen(req,timeout=360) as response:body=json.load(response)
        except urllib.error.HTTPError as error:raise RuntimeError(error.read().decode()) from error
        value=body.get('value')
        if isinstance(value,dict) and value.get('error'):raise RuntimeError(value)
        return value
    def __enter__(self):
        class Quiet(http.server.SimpleHTTPRequestHandler):
            def log_message(self,*args):pass
        self.server=http.server.ThreadingHTTPServer(('127.0.0.1',0),functools.partial(Quiet,directory=str(self.build)))
        threading.Thread(target=self.server.serve_forever,daemon=True).start()
        self.profile=tempfile.TemporaryDirectory(prefix='vurigami-model-bench-');self.log=self.log_path.open('w')
        with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
        self.endpoint=f'http://127.0.0.1:{port}'
        env=dict(os.environ);env.update(__NV_PRIME_RENDER_OFFLOAD='1',__GLX_VENDOR_LIBRARY_NAME='nvidia',__VK_LAYER_NV_optimus='NVIDIA_only')
        driver='/snap/chromium/current/usr/lib/chromium-browser/chromedriver';chrome='/snap/chromium/current/usr/lib/chromium-browser/chrome'
        self.driver=subprocess.Popen([driver,f'--port={port}','--allowed-ips=127.0.0.1'],stdout=self.log,stderr=subprocess.STDOUT,env=env)
        try:
            deadline=time.monotonic()+20
            while True:
                try:self.request('GET','/status');break
                except Exception:
                    if self.driver.poll() is not None or time.monotonic()>deadline:raise
                    time.sleep(.1)
            flags=['--headless=new','--no-sandbox','--disable-gpu-sandbox','--ozone-platform=x11','--disable-dev-shm-usage','--no-first-run','--enable-unsafe-webgpu','--ignore-gpu-blocklist','--enable-features=Vulkan','--use-angle=vulkan','--use-vulkan=native','--disable-vulkan-surface','--disable-software-rasterizer','--enable-blink-features=WebGPUExperimentalFeatures',f'--user-data-dir={self.profile.name}']
            if self.workaround:flags.append('--enable-dawn-features=allow_unsafe_apis,vulkan_enable_f16_on_nvidia')
            result=self.request('POST','/session',{'capabilities':{'alwaysMatch':{'browserName':'chrome','goog:chromeOptions':{'binary':chrome,'args':flags}}}})
            self.session=result['sessionId'];self.base='/session/'+self.session;self.version=result['capabilities']['browserVersion']
            self.request('POST',self.base+'/timeouts',{'script':300000,'pageLoad':180000})
            page_url=self.page if self.page.startswith(('http://','https://')) else f'http://127.0.0.1:{self.server.server_port}/{self.page}'
            self.request('POST',self.base+'/url',{'url':page_url})
            result=self.execute(self.ready_script or "const done=arguments[arguments.length-1];window.benchReady.then(()=>done('ready')).catch(e=>done({error:String(e)}));")
            if result!='ready':raise RuntimeError(result)
            return self
        except BaseException:self.__exit__(None,None,None);raise
    def execute(self,script,args=None):return self.request('POST',self.base+'/execute/async',{'script':script,'args':args or []})
    def call(self,request):
        result=self.execute("const done=arguments[arguments.length-1];window.bench(arguments[0]).then(done).catch(e=>done(JSON.stringify({status:'transport_error',message:String(e)})));",[json.dumps(request)])
        return json.loads(result)
    def __exit__(self,*args):
        if self.session:
            try:self.request('DELETE',self.base)
            except Exception:pass
        self.driver.terminate()
        try:self.driver.wait(timeout=10)
        except subprocess.TimeoutExpired:self.driver.kill();self.driver.wait()
        self.log.close();self.profile.cleanup();self.server.shutdown();self.server.server_close()
