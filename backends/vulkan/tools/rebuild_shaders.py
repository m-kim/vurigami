#!/usr/bin/env python3
"""Maintainer-only shader rebuild. Normal library builds use embedded SPIR-V."""
import argparse
from pathlib import Path
import struct
import subprocess
import tempfile

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--glslang',default='glslangValidator')
    p.add_argument('--spirv-val',default='spirv-val')
    args=p.parse_args();root=Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as folder:
        for name in ['tn','nt','portable','edge','reduce']:
            for suffix,flags in [('',[]),('_bda',['-DVURIGAMI_BDA=1'])]:
                binary=Path(folder)/(name+suffix+'.spv')
                subprocess.run([args.glslang,'-V','--target-env','vulkan1.2',*flags,
                                str(root/'shaders'/(name+'.comp')),'-o',str(binary)],check=True)
                subprocess.run([args.spirv_val,'--target-env','vulkan1.2',str(binary)],check=True)
                data=binary.read_bytes();words=struct.unpack('<%dI'%(len(data)//4),data)
                out=root/'src'/(name+suffix+'_spv.inc')
                out.write_text('\n'.join(','.join(f'0x{x:08x}u' for x in words[i:i+8])+',' for i in range(0,len(words),8))+'\n')

if __name__=='__main__':main()
