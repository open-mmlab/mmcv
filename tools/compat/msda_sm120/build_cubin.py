"""Build the FP32 MSDA SM120 specialization without the CUDA driver."""
import argparse
import ctypes as C
import hashlib
import json
import os
import pathlib
import re
import sys
import time

REPO = pathlib.Path(__file__).resolve().parents[3]
ARCH = 'sm_120'
BASE = 'd2111bda571f3b3eb53954af6f9cff25f34e626f'
DEVICE = REPO / 'mmcv/ops/csrc/common/cuda'
HOST = REPO / 'mmcv/ops/csrc/pytorch/cuda'
EXPECTED = {
    'ms_deform_attn_cuda_kernel.cuh':
    (DEVICE,
     '4ca3b6d22e90ad9d11ebddff8c9f0ea76af9582fdc99066ac87847ea77e2f90a'),
    'common_cuda_helper.hpp':
    (DEVICE,
     '2851c7a7580a2bb1cd61d3275ab79e323364c82122781dbc217adcf8d18a5fec'),
    'ms_deform_attn_cuda.cu':
    (HOST, '5cb973adf1326bbe9852a0d60b389abcc22d1a601a45f4fbe78835a431179729'),
}


def source_identity():
    for n, (directory, digest) in EXPECTED.items():
        if sha(directory / n) != digest:
            raise RuntimeError(f'Unexpected upstream source: {n}')


def sha(p):
    h = hashlib.sha256()
    with pathlib.Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def save(p, b):
    p = pathlib.Path(p)
    q = p.with_name(p.name + '.tmp')
    q.write_bytes(b)
    q.replace(p)


def compile_file(libpath, directory):
    if not sys.platform.startswith('linux'):
        raise RuntimeError('the offline builder in this draft is Linux-only')
    assert os.environ.get(
        'CUDA_VISIBLE_DEVICES') == '', 'build must hide all devices'
    assert 'torch' not in sys.modules
    t = time.monotonic()
    source_identity()
    D = pathlib.Path(directory)
    D.mkdir(parents=True, exist_ok=True)
    d = (DEVICE / 'common_cuda_helper.hpp').read_text()
    # Extract the only device macro the official MSDA header uses. The
    # PyTorch helper's atomics/includes are unnecessary for float atomicAdd.
    loop = re.search(
        r'^#define CUDA_1D_KERNEL_LOOP.*?(?=^#define CUDA_2D_KERNEL_LOOP)', d,
        re.M | re.S).group(0)
    assert len(loop.splitlines()) == 4 and 'gridDim.x' in loop
    names = [
        b'ms_deform_attn_cuda_kernel.cuh', b'common_cuda_helper.hpp',
        b'pytorch_cuda_helper.hpp'
    ]
    headers = [
        (DEVICE / names[0].decode()).read_bytes(),
        loop.encode(),
        b'// Only CUDA float atomicAdd is used in this specialization.\n'
    ]
    src = (b'using int64_t = long long;\n'
           b'#include "ms_deform_attn_cuda_kernel.cuh"\n')
    fwd = b'&ms_deformable_im2col_gpu_kernel<float>'
    bwd = (b'&ms_deformable_col2im_gpu_kernel_'
           b'shm_blocksize_aware_reduce_v1<float,32>')
    assert pathlib.Path(libpath).is_file()
    rt = C.CDLL(str(libpath))
    rt.nvrtcGetErrorString.argtypes = [C.c_int]
    rt.nvrtcGetErrorString.restype = C.c_char_p

    def call(fn, *a):
        rc = getattr(rt, fn)(*a)
        if rc:
            raise RuntimeError((fn, rc, rt.nvrtcGetErrorString(rc).decode()))

    from ctypes import byref
    from ctypes import c_char_p as S
    from ctypes import c_int as Int
    from ctypes import c_size_t as Z
    from ctypes import c_void_p as P

    def bind(name, *args):
        f = getattr(rt, name)
        f.argtypes = list(args)
        f.restype = Int

    bind('nvrtcVersion', C.POINTER(Int), C.POINTER(Int))
    bind('nvrtcCreateProgram', C.POINTER(P), S, S, Int, C.POINTER(S),
         C.POINTER(S))
    bind('nvrtcAddNameExpression', P, S)
    bind('nvrtcCompileProgram', P, Int, C.POINTER(S))
    bind('nvrtcGetProgramLogSize', P, C.POINTER(Z))
    bind('nvrtcGetProgramLog', P, P)
    bind('nvrtcGetLoweredName', P, S, C.POINTER(S))
    bind('nvrtcGetCUBINSize', P, C.POINTER(Z))
    bind('nvrtcGetCUBIN', P, P)
    bind('nvrtcDestroyProgram', C.POINTER(P))
    ma, mi = Int(), Int()
    call('nvrtcVersion', byref(ma), byref(mi))
    assert (ma.value, mi.value) == (12, 8), (ma.value, mi.value)
    p = P()
    call('nvrtcCreateProgram', byref(p), src, b'codino_msda_fp32.cu', 3,
         (S * 3)(*headers), (S * 3)(*names))
    opts = (b'--gpu-architecture=sm_120', b'--std=c++17')
    try:
        for e in (fwd, bwd):
            call('nvrtcAddNameExpression', p, e)
        rc = rt.nvrtcCompileProgram(p, len(opts), (S * len(opts))(*opts))
        logn = Z()
        call('nvrtcGetProgramLogSize', p, byref(logn))
        log = C.create_string_buffer(logn.value)
        call('nvrtcGetProgramLog', p, log)
        save(D / 'native-build.log', log.value)
        if rc:
            raise RuntimeError(
                ('nvrtcCompileProgram', rc,
                 rt.nvrtcGetErrorString(rc).decode(), log.value.decode()))
        k = {}
        for label, e in [('forward', fwd), ('backward_c32', bwd)]:
            text = S()
            call('nvrtcGetLoweredName', p, e, byref(text))
            k[label] = text.value.decode()
        size = Z()
        call('nvrtcGetCUBINSize', p, byref(size))
        assert size.value > 1024
        buf = C.create_string_buffer(size.value)
        call('nvrtcGetCUBIN', p, buf)
        assert bytes(buf)[:4] == b'\x7fELF'
        assert int.from_bytes(bytes(buf)[18:20],
                              'little') == 190, 'not a CUDA ELF'
        pth = D / 'msda-sm120.cubin'
        save(pth, bytes(buf))
    finally:
        call('nvrtcDestroyProgram', byref(p))
    # Proof the offline compiler did not load a CUDA driver or runtime.
    maps = pathlib.Path('/proc/self/maps').read_text().splitlines()
    cuda_runtime_seen = any('/libcuda.so' in s or '/libcudart.so' in s
                            for s in maps)
    assert not cuda_runtime_seen
    r = dict(
        status='BUILT_OFFLINE_NOT_CUDA_TESTED',
        public_mmcv_base=BASE,
        upstream_kernel_sha256={n: h
                                for n, (_, h) in EXPECTED.items()},
        nvrtc=[ma.value, mi.value],
        nvrtc_lib_sha256=sha(libpath),
        nvrtc_builtins_sha256={
            x.name: sha(x)
            for x in pathlib.Path(libpath).parent.glob('libnvrtc-builtins.so*')
            if x.is_file()
        },
        architecture=ARCH,
        kernels=k,
        options=[o.decode() for o in opts],
        cubin_bytes=pth.stat().st_size,
        cubin_sha256=sha(pth),
        cuda_driver_or_runtime_loaded=cuda_runtime_seen,
        cuda_executed=False,
        torch_abi_target='2.7.1+cu128, CXX11 ABI (CUDA driver launch only)',
        compiler_cpu_wall_s=time.monotonic() - t)
    save(D / 'native-build.json', (json.dumps(r, indent=2) + '\n').encode())
    print(json.dumps(r, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--check-source',
        action='store_true',
        help='check source identity without importing Torch or loading CUDA')
    parser.add_argument('--nvrtc-lib', type=pathlib.Path)
    parser.add_argument('--out-dir', type=pathlib.Path)
    args = parser.parse_args()
    if args.check_source:
        source_identity()
        print(
            json.dumps(
                dict(
                    public_mmcv_base=BASE,
                    upstream_kernel_sha256={
                        n: h
                        for n, (_, h) in EXPECTED.items()
                    }),
                indent=2))
    elif args.nvrtc_lib and args.out_dir:
        compile_file(args.nvrtc_lib, args.out_dir)
    else:
        parser.error(
            'provide both --nvrtc-lib and --out-dir, or --check-source')
