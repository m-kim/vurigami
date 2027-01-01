#!/usr/bin/env python3
"""Serve the compiled C++ Wasm demo in a separate, temporary Chromium profile."""
import argparse
import functools
import http.server
import os
from pathlib import Path
import subprocess
import tempfile
import threading

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--build',type=Path,default=Path('build/wasm'));p.add_argument('--chrome',default='/snap/chromium/current/usr/lib/chromium-browser/chrome');p.add_argument('--allow-nvidia-f16-workaround',action='store_true');args=p.parse_args()
    server=http.server.ThreadingHTTPServer(('127.0.0.1',0),functools.partial(http.server.SimpleHTTPRequestHandler,directory=str(args.build.resolve())))
    threading.Thread(target=server.serve_forever,daemon=True).start()
    with tempfile.TemporaryDirectory(prefix='vurigami-demo-profile-') as profile:
        flags=['--no-sandbox','--disable-gpu-sandbox','--no-first-run','--ozone-platform=x11','--enable-unsafe-webgpu','--ignore-gpu-blocklist','--enable-features=Vulkan','--use-angle=vulkan','--use-vulkan=native','--disable-vulkan-surface','--disable-software-rasterizer','--enable-blink-features=WebGPUExperimentalFeatures',f'--user-data-dir={profile}']
        if args.allow_nvidia_f16_workaround:flags.append('--enable-dawn-features=allow_unsafe_apis,vulkan_enable_f16_on_nvidia')
        env=dict(os.environ);env.update(__NV_PRIME_RENDER_OFFLOAD='1',__GLX_VENDOR_LIBRARY_NAME='nvidia',__VK_LAYER_NV_optimus='NVIDIA_only')
        url=f'http://127.0.0.1:{server.server_port}/index.html';print(url,flush=True)
        process=subprocess.Popen([args.chrome,*flags,url],env=env)
        try:process.wait()
        except KeyboardInterrupt:pass
        finally:
            if process.poll() is None:process.terminate();process.wait(timeout=10)
            server.shutdown();server.server_close()

if __name__=='__main__':main()
