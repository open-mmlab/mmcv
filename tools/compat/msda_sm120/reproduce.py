"""Data-free forward/VJP parity checks for the opt-in SM120 example."""
import argparse
import contextlib
import json

import sm120_msda as msda
import torch


def make_inputs(hw, device, batch, dtypes, q=9):
    heads, channels, points = 8, 32, 4
    length = sum(h * w for h, w in hw)
    levels = len(hw)
    v = torch.randn(
        batch, heads, length, channels * 2, dtype=dtypes[0],
        device=device).transpose(1, 2)[..., ::2]
    xy = torch.empty(
        batch, q, heads, levels, points, 4, dtype=dtypes[1],
        device=device)[..., ::2]
    xy.uniform_(0.051, 0.947)
    weight = torch.randn(
        batch, heads, q, levels, points * 2, dtype=dtypes[2],
        device=device).transpose(1, 2)[..., ::2]
    # Partial and complete exterior sampling, not invalid tensor geometry.
    xy[0, 0, 0, 0, 0] = torch.tensor([-.083, .37],
                                     dtype=xy.dtype,
                                     device=device)
    xy[0, 0, 0, 1, 0] = torch.tensor([1.077, .63],
                                     dtype=xy.dtype,
                                     device=device)
    xy[0, 0, 0, 2, 0] = torch.tensor([-2., 3.], dtype=xy.dtype, device=device)
    assert not any(t.is_contiguous() for t in (v, xy, weight))
    return v, xy, weight


def independent_cpu(v, hw, xy, weight):
    """Independent direct four-neighbor bilinear sum (not grid_sample)."""
    v, xy, weight = (x.float() for x in (v, xy, weight))
    batch, _, heads, _ = v.shape
    Q, P = xy.shape[1], xy.shape[4]
    out = []
    for b in range(batch):
        qs = []
        for q in range(Q):
            hs = []
            for i in range(heads):
                a = v[b, 0,
                      i] * 0 + (xy[b, q, i].sum() + weight[b, q, i].sum()) * 0
                start = 0
                for level, (height, width) in enumerate(hw):
                    for sample in range(P):
                        x, y = xy[b, q, i, level, sample]
                        X, Y = x * width - .5, y * height - .5
                        col, row = int(X.detach().floor()), int(
                            Y.detach().floor())
                        dx, dy = X - col, Y - row
                        for r, ry in ((row, 1 - dy), (row + 1, dy)):
                            for c, cx in ((col, 1 - dx), (col + 1, dx)):
                                if 0 <= r < height and 0 <= c < width:
                                    a = a + ry * cx * weight[
                                        b, q, i, level, sample] * v[
                                            b, start + r * width + c, i]
                    start += height * width
                hs.append(a)
            qs.append(torch.cat(hs))
        out.append(torch.stack(qs))
    return torch.stack(out)


def parity(device, build_dir):
    native = device.type == 'cuda'
    backend = msda.CUDAKernel(build_dir) if native else None
    f, bf = torch.float32, torch.bfloat16
    four = ((5, 8), (3, 4), (2, 3), (1, 2))
    five = ((7, 11), (4, 6), (2, 3), (1, 2), (1, 1))
    cases = [(four, 2, (f, f, f), 1), (five, 1, (f, f, f), 64),
             (five, 1, (bf, f, bf), 1), (four, 1, (bf, bf, bf), 1)]
    reports = []
    for j, (hw, batch, dtypes, step) in enumerate(cases):
        stream = torch.cuda.Stream(
            device=device) if native and j == 1 else None
        with torch.cuda.stream(stream) if stream else contextlib.nullcontext():
            example = make_inputs(hw, device, batch, dtypes)
            a = [t.detach().requires_grad_() for t in example]
            b = [t.detach().requires_grad_() for t in example]
            shapes, starts = msda.layout(hw, a[0].device)
            assert msda.layout(hw, a[0].device)[0] is shapes
            with torch.autocast(device.type, dtype=bf):
                out = msda.apply(
                    a[0], shapes, starts, a[1], a[2], step, backend=backend)
            if native:
                with torch.autocast('cuda', enabled=False):
                    ref = msda.reference(b[0].float(), hw, b[1].float(),
                                         b[2].float()).to(b[0].dtype)
            else:
                ref = independent_cpu(b[0], hw, b[1], b[2]).to(b[0].dtype)
            incoming = torch.randn_like(out)
            dnew = torch.autograd.grad(out, a, incoming)
            dref = torch.autograd.grad(ref, b, incoming)
            record = {}
            names = ('output', 'value', 'sampling_locations',
                     'attention_weights')
            for n, x, y in zip(names, (out, *dnew), (ref, *dref)):
                if x.dtype == bf:
                    tol = dict(rtol=.016, atol=.002)
                else:
                    tol = dict(
                        rtol=2e-4, atol=3e-5) if n == 'output' else dict(
                            rtol=8e-4, atol=1e-4)
                assert x.dtype == y.dtype and torch.isfinite(
                    x).all() and torch.isfinite(y).all()
                torch.testing.assert_close(x.float(), y.float(), **tol)
                record[n] = {
                    'max_abs':
                    float(
                        (x.detach().float() - y.detach().float()).abs().max()),
                    'dtype':
                    str(x.dtype)
                }
            assert all(float(x.abs().sum()) > 0 for x in dnew)
            assert float(dnew[1][0, 0, 0, 2, 0].abs().sum()) == 0
            reports.append(record)
        if stream:
            stream.synchronize()
    counters = dict(msda.COUNTS)
    if native:
        assert counters.get('fused_forward') == counters.get(
            'fused_backward') == len(cases)
        assert not counters.get('cpu_reference')
    else:
        assert counters.get('cpu_reference') == len(cases)
        assert not counters.get('fused_forward') and not counters.get(
            'fused_backward')
        assert not torch.cuda.is_initialized()
    return dict(
        status='PASS',
        backend='native-sm120' if native else 'cpu-reference',
        torch=str(torch.__version__),
        cuda_initialized=torch.cuda.is_initialized(),
        cases=reports,
        counters=counters)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    p.add_argument('--build-dir')
    args = p.parse_args()
    if args.device == 'cuda' and not args.build_dir:
        p.error('--device cuda requires an explicit --build-dir')
    torch.set_num_threads(1)
    torch.manual_seed(17123)
    print(
        json.dumps(
            parity(
                torch.device('cpu' if args.device == 'cpu' else 'cuda:0'),
                args.build_dir),
            indent=2))


if __name__ == '__main__':
    main()
