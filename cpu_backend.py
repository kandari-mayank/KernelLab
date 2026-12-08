"""Offline build and safe tensor wrapper for the standalone x86 backend."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter
import torch

ROOT=Path(__file__).resolve().parent
BUILD=ROOT/'cpu_build'
FLAGS=['-O3','-std=c++17','-march=x86-64-v3','-fopenmp','-ffp-contract=fast']

def hardware():
    info=Path('/proc/cpuinfo').read_text()
    fields={line.split(':',1)[0].strip():line.split(':',1)[1].strip()
            for line in info.split('\n\n')[0].splitlines() if ':' in line}
    return dict(model=fields['model name'],flags=fields['flags'].split(),
                logical_cpus=os.cpu_count(),allowed_cpus=sorted(os.sched_getaffinity(0)),
                lscpu=subprocess.check_output(['lscpu'],text=True))

def build():
    hw=hardware()
    if not {'avx2','fma'}.issubset(hw['flags']):
        raise RuntimeError('This build requires AVX2/FMA; do not copy it to older CPUs')
    BUILD.mkdir(exist_ok=True)
    source=ROOT/'cpu_native.cpp'
    commands=[['g++',*FLAGS,'-shared','-fPIC',f'-fopt-info-vec-optimized={BUILD}/vectorization.txt',str(source),'-o',str(BUILD/'libkernellab.so')],
              ['g++',*FLAGS,'-DKERNELLAB_MAIN',str(source),'-o',str(BUILD/'cpu_selftest')]]
    start=perf_counter()
    for cmd in commands: subprocess.run(cmd,check=True)
    meta=dict(hardware=hw,commands=commands,build_ms=(perf_counter()-start)*1000,
              compiler=subprocess.check_output(['g++','--version'],text=True),
              source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
              torch_config=torch.__config__.show())
    (BUILD/'build.json').write_text(json.dumps(meta,indent=2))
    subprocess.run([str(BUILD/'cpu_selftest')],check=True)
    return meta

class Backend:
    def __init__(self):
        self.lib=ctypes.CDLL(str(BUILD/'libkernellab.so'))
        args=[ctypes.c_void_p]*3+[ctypes.c_int]*6
        self.lib.kl_gemm.argtypes=args
        self.lib.kl_gemm.restype=ctypes.c_int
        self.lib.kl_time.argtypes=args+[ctypes.c_int]
        self.lib.kl_time.restype=ctypes.c_double
        self.max_threads=min(self.lib.kl_threads(),len(os.sched_getaffinity(0)))

    def args(self,a,b,out,tile,threads,naive):
        if any(t.device.type!='cpu' or t.dtype!=torch.float32 or t.ndim!=2 or not t.is_contiguous() for t in (a,b,out)):
            raise ValueError('Expected contiguous 2D CPU FP32 tensors')
        m,k=a.shape; kb,n=b.shape
        if k!=kb or tuple(out.shape)!=(m,n) or min(m,n,k,tile,threads)<=0 or threads>self.max_threads:
            raise ValueError('Invalid shape, tile or thread count')
        spans=[(t.data_ptr(),t.data_ptr()+t.numel()*t.element_size()) for t in (a,b,out)]
        if any(max(lo,spans[2][0])<min(hi,spans[2][1]) for lo,hi in spans[:2]):
            raise ValueError('Output must not overlap input storage')
        return [a.data_ptr(),b.data_ptr(),out.data_ptr(),m,n,k,tile,threads,int(naive)]

    def run(self,a,b,out,tile=64,threads=1,naive=False):
        if self.lib.kl_gemm(*self.args(a,b,out,tile,threads,naive)):
            raise RuntimeError('Native GEMM rejected arguments')
        return out

    def time(self,a,b,out,tile=64,threads=1,naive=False,repeats=1):
        value=self.lib.kl_time(*self.args(a,b,out,tile,threads,naive),repeats)
        if value<=0: raise ValueError('Invalid timing call')
        return value

if __name__=='__main__': build()
