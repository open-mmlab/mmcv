"""Opt-in CUDA12.8 / SM120 MSDA. No implicit build or fallback."""
import collections
import ctypes as C
import hashlib
import json
import pathlib
import threading

import torch
from torch.autograd.function import once_differentiable
from torch.nn import functional as F

LAYOUT_LIMIT = 8
LAYOUTS = collections.OrderedDict()
LAYOUT_BY_ID = {}
COUNTS = collections.Counter()


def _key(device, shape):
    d = torch.device(device)
    hw = tuple(tuple(p) for p in shape)
    if not hw or any(
            len(p) != 2 or any(
                not isinstance(x, int) or isinstance(x, bool) or x <= 0
                for x in p) for p in hw):
        raise ValueError('expected ordered positive integral (h,w) levels')
    if d.type == 'cuda' and d.index is None:
        raise ValueError('give the features exact CUDA device')
    if d.type not in ('cuda', 'cpu'):
        raise ValueError(d)
    return d, hw


def layout(shape, device):
    """Cache metadata only from actual feature sizes (no device readback)."""
    key = _key(device, shape)
    entry = LAYOUTS.get(key)
    if entry is not None:
        s, loc, *_ = entry
        validate_layout(s, loc, entry[3], key[0])
        LAYOUTS.move_to_end(key)
        COUNTS['layout_hits'] += 1
        return s, loc
    d, hw = key
    st = []
    n = 0
    for h, w in hw:
        st.append(n)
        n += h * w
    assert n < 2**31
    with torch.inference_mode(False):
        s = torch.tensor(hw, dtype=torch.int64, device=d)
        loc = torch.tensor(st, dtype=torch.int64, device=d)
    entry = (s, loc, hw, n, s._version, loc._version)
    LAYOUTS[key] = entry
    LAYOUT_BY_ID[(id(s), id(loc))] = entry
    COUNTS['layout_new'] += 1
    if len(LAYOUTS) > LAYOUT_LIMIT:
        _, old = LAYOUTS.popitem(last=False)
        LAYOUT_BY_ID.pop((id(old[0]), id(old[1])))
    return s, loc


def validate_layout(shapes, starts, ns, device):
    entry = LAYOUT_BY_ID.get((id(shapes), id(starts)))
    if (entry is None or entry[0] is not shapes or entry[1] is not starts
            or shapes._version != entry[4] or starts._version != entry[5]
            or shapes.device != device or starts.device != device
            or shapes.dtype != torch.int64 or starts.dtype != torch.int64
            or shapes.shape != (len(entry[2]), 2) or starts.shape !=
        (len(entry[2]), ) or not shapes.is_contiguous()
            or not starts.is_contiguous() or entry[3] != ns):
        raise ValueError(
            'MSDA metadata unknown, stale, mutated or inconsistent')
    return entry[2]


def _validate(value, s, loc, locations, attention, step):
    if value.ndim != 4 or locations.ndim != 6 or attention.ndim != 5:
        raise ValueError('MSDA uses [B,S,H,C], [B,Q,H,L,P,2] and [B,Q,H,L,P]')
    b, ns, heads, c = value.shape
    bb, q, hh, levels, points, xy = locations.shape
    if min(b, ns, heads, c, q, levels, points) <= 0 or (b, heads) != (
            bb, hh) or xy != 2 or attention.shape != (b, q, heads, levels,
                                                      points):
        raise ValueError('MSDA shape mismatch')
    if locations.device != value.device or attention.device != value.device:
        raise ValueError('MSDA input devices differ')
    if any(
            x.dtype not in (torch.float32, torch.bfloat16, torch.float16)
            for x in (value, locations, attention)):
        raise TypeError(
            'expected floating FP32/BF16/FP16 at precision boundary')
    if type(step) is not int or step < 1 or b % min(b, step):
        raise ValueError(
            'im2col step does not divide batch in canonical MMCV contract')
    if max(value.numel(), locations.numel(), attention.numel(),
           b * q * heads * c) >= 2**31:
        raise ValueError(
            'operator offsets exceed the official kernel int32 bound')
    hw = validate_layout(s, loc, ns, value.device)
    if len(hw) != levels:
        raise ValueError('wrong level count/order')
    return hw


def reference(value, hw, locations, attention, chunk=512):
    """Differentiable PyTorch oracle for the same FP32 internal math."""
    b, _, heads, c = value.shape
    nq = locations.size(1)
    p = locations.size(4)
    v = [
        v.permute(0, 2, 3, 1).reshape(b * heads, c, h, w)
        for v, (h, w) in zip(value.split([h * w for h, w in hw], dim=1), hw)
    ]
    outs = []
    for lo in range(0, nq, chunk):
        hi = min(nq, lo + chunk)
        n = hi - lo
        a = 0
        for i, V in enumerate(v):
            g = (locations[:, lo:hi, :, i] * 2 - 1).permute(
                0, 2, 1, 3, 4).reshape(b * heads, n, p, 2)
            w = attention[:, lo:hi, :,
                          i].permute(0, 2, 1, 3).reshape(b * heads, 1, n, p)
            a = a + (F.grid_sample(
                V,
                g,
                mode='bilinear',
                padding_mode='zeros',
                align_corners=False) * w).sum(-1)
        outs.append(a.reshape(b, heads * c, n).transpose(1, 2))
    return torch.cat(outs, 1).contiguous()


class CUDAKernel:
    """Native sm_120 cubin loaded/queued only in an actual future CUDA call."""

    def __init__(self, build_dir):
        # Import does not load the CUDA driver. Construction is explicit.
        build_dir = pathlib.Path(build_dir)
        bump = json.loads((build_dir / 'native-build.json').read_text())
        binary = (build_dir / 'msda-sm120.cubin').read_bytes()
        if (bump['status'] != 'BUILT_OFFLINE_NOT_CUDA_TESTED'
                or bump['architecture'] != 'sm_120'
                or bump['nvrtc'] != [12, 8]
                or hashlib.sha256(binary).hexdigest() != bump['cubin_sha256']):
            raise RuntimeError(
                'fused MSDA cubin does not match trusted offline build')
        compatible = (
            torch.__version__ == '2.7.1+cu128' and torch.version.cuda == '12.8'
            and torch.compiled_with_cxx11_abi())
        if not compatible:
            raise RuntimeError('not the pinned torch 2.7.1 CUDA12.8 ABI')
        self.binary = C.create_string_buffer(binary)
        self.names = bump['kernels']
        self.driver = C.CDLL('libcuda.so.1')
        self.contexts = {}
        self.lock = threading.Lock()
        P = C.c_void_p
        Int = C.c_int
        U = C.c_uint
        S = C.c_char_p

        def bind(name, *args):
            f = getattr(self.driver, name)
            f.argtypes = list(args)
            f.restype = Int

        bind('cuCtxGetCurrent', C.POINTER(P))
        bind('cuModuleLoadData', C.POINTER(P), P)
        bind('cuModuleGetFunction', C.POINTER(P), P, S)
        bind('cuLaunchKernel', P, U, U, U, U, U, U, U, P, C.POINTER(P),
             C.POINTER(P))
        bind('cuGetErrorName', Int, C.POINTER(S))

    def _call(self, name, *a):
        rc = getattr(self.driver, name)(*a)
        if rc:
            msg = C.c_char_p()
            self.driver.cuGetErrorName(rc, C.byref(msg))
            raise RuntimeError((name, rc, msg.value))

    def _functions(self, device):
        if torch.cuda.get_device_capability(device) != (12, 0):
            raise RuntimeError('fused MSDA was built only for SM120')
        ctx = C.c_void_p()
        self._call('cuCtxGetCurrent', C.byref(ctx))
        if not ctx.value:
            raise RuntimeError('torch did not establish a device context')
        with self.lock:
            if ctx.value not in self.contexts:
                m = C.c_void_p()
                self._call('cuModuleLoadData', C.byref(m), self.binary)
                funcs = {}
                for k, s in self.names.items():
                    f = C.c_void_p()
                    self._call('cuModuleGetFunction', C.byref(f), m,
                               s.encode())
                    funcs[k] = f
                self.contexts[ctx.value] = (m, funcs)
            return self.contexts[ctx.value][1]

    def _launch(self, f, n, threads, stream, args):
        params = []
        for a in args:
            if isinstance(a, torch.Tensor):
                if not a.is_cuda or not a.is_contiguous():
                    raise ValueError('expected contiguous CUDA argument')
                a.record_stream(stream)
                params.append(C.c_void_p(a.data_ptr()))
            else:
                assert type(a) is int and -(2**31) <= a < 2**31
                params.append(C.c_int(a))
        ptrs = (C.c_void_p * len(params))(*(C.addressof(a) for a in params))
        blocks = min((n + threads - 1) // threads, 4096)
        self._call('cuLaunchKernel', f, blocks, 1, 1, threads, 1, 1, 0,
                   stream.cuda_stream, ptrs, None)

    def forward(self, v, s, i, loc, w, step):
        b, ns, heads, c = v.shape
        _, q, _, levels, points, _ = loc.shape
        if c != 32:
            raise ValueError(
                'only official C=32 backward specialization was built')
        step = min(b, step)
        out = torch.empty((b, q, heads, c), device=v.device, dtype=v.dtype)
        with torch.cuda.device(v.device):
            stream = torch.cuda.current_stream(v.device)
            f = self._functions(v.device)['forward']
            n = step * q * heads * c
            for j in range(0, b, step):
                self._launch(
                    f, n, 512, stream,
                    (n, v[j:j + step], s, i, loc[j:j + step], w[j:j + step],
                     step, ns, heads, c, levels, q, points, out[j:j + step]))
        return out.view(b, q, heads * c)

    def backward(self, v, s, i, loc, w, g, step):
        b, ns, heads, c = v.shape
        _, q, _, levels, points, _ = loc.shape
        if c != 32:
            raise ValueError(
                'only official C=32 backward specialization was built')
        step = min(b, step)
        dv, dl, dw = tuple(torch.zeros_like(t) for t in (v, loc, w))
        with torch.cuda.device(v.device):
            stream = torch.cuda.current_stream(v.device)
            f = self._functions(v.device)['backward_c32']
            n = step * q * heads * c
            for j in range(0, b, step):
                self._launch(
                    f, n, 32, stream,
                    (n, g[j:j + step], v[j:j + step], s, i, loc[j:j + step],
                     w[j:j + step], step, ns, heads, c, levels, q, points,
                     dv[j:j + step], dl[j:j + step], dw[j:j + step]))
        return dv, dl, dw


class _Fused(torch.autograd.Function):

    @staticmethod
    def forward(ctx, v, s, i, loc, w, step, backend):
        ctx.save_for_backward(v, s, i, loc, w)
        ctx.step = step
        ctx.backend = backend
        COUNTS['fused_forward'] += 1
        return backend.forward(v, s, i, loc, w, step)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        v, s, i, loc, w = ctx.saved_tensors
        COUNTS['fused_backward'] += 1
        dv, dl, dw = ctx.backend.backward(v, s, i, loc, w,
                                          grad.float().contiguous(), ctx.step)
        return dv, None, None, dl, dw, None, None


def apply(value,
          spatial_shapes,
          level_start_index,
          sampling_locations,
          attention_weights,
          im2col_step=64,
          *,
          backend=None):
    """Run the example on finite inputs. CUDA requires an explicit backend."""
    hw = _validate(value, spatial_shapes, level_start_index,
                   sampling_locations, attention_weights, im2col_step)
    with torch.autocast(value.device.type, enabled=False):
        v, loc, w = (
            t.float().contiguous()
            for t in (value, sampling_locations, attention_weights))
        if value.is_cuda:
            if not isinstance(backend, CUDAKernel):
                raise ValueError(
                    'CUDA takes an explicitly constructed SM120 backend')
            if v.size(3) != 32:
                raise ValueError('unsupported CUDA head dimension')
            out = _Fused.apply(v, spatial_shapes, level_start_index, loc, w,
                               im2col_step, backend)
        else:
            if backend is not None:
                raise ValueError('CUDA backend given for CPU inputs')
            COUNTS['cpu_reference'] += 1
            out = reference(v, hw, loc, w)
        return out.to(value.dtype)
