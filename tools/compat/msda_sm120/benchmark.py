"""Synthetic timing; keep separate from historical integration timings."""
import argparse
import json
import statistics

import sm120_msda as msda
import torch
from reproduce import make_inputs


def historical():
    # Aggregate integration results only; no datasets, output tensors or IDs.
    return {
        'comparison':
        'Fused integration versus its own Torch grid_sample decomposition',
        'paired_same_inputs_speedup':
        10.35,
        'different_timing_windows_speedup':
        16.10,
        'integrated_fused_forward':
        360,
        'integrated_fused_backward':
        288,
        'integrated_cpu_fallbacks':
        0,
        'limits': ('Model-level integration only, not a stock MMCV wheel or '
                   'a synthetic or kernel-only measurement.'),
    }


def bench(build_dir, warmup, timed):
    torch.set_num_threads(1)
    torch.manual_seed(41922)
    d = torch.device('cuda:0')
    backend = msda.CUDAKernel(build_dir)
    hw = ((27, 33), (14, 17), (7, 9), (4, 5), (2, 3))
    p = make_inputs(
        hw, d, 1, (torch.bfloat16, torch.float32, torch.bfloat16), q=121)
    p = tuple(x.detach().requires_grad_() for x in p)
    shape, start = msda.layout(hw, d)
    vector = torch.randn(1, 121, 256, dtype=torch.bfloat16, device=d)
    result = {}
    for candidate in (False, True):
        times = []
        torch.cuda.synchronize(d)
        for i in range(warmup + timed):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True)
            a.record()
            with torch.autocast('cuda', enabled=False):
                if candidate:
                    out = msda.apply(
                        p[0], shape, start, p[1], p[2], backend=backend)
                else:
                    out = msda.reference(p[0].float(), hw, p[1].float(),
                                         p[2].float()).to(p[0].dtype)
                torch.autograd.grad(out, p, vector)
            b.record()
            b.synchronize()
            if i >= warmup:
                times.append(a.elapsed_time(b))
        result['fused' if candidate else 'torch_reference'] = {
            'operator_forward_plus_backward_event_ms': times,
            'median_event_ms': statistics.median(times),
        }
    c = dict(msda.COUNTS)
    assert c.get('fused_forward') == c.get('fused_backward') == warmup + timed
    assert not c.get('cpu_reference')
    return dict(
        synthetic_only=True,
        warmup=warmup,
        timed=timed,
        timings=result,
        counters=c)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build-dir')
    p.add_argument('--warmup', type=int, default=3)
    p.add_argument('--timed', type=int, default=8)
    p.add_argument('--historical', action='store_true')
    a = p.parse_args()
    if a.historical:
        print(json.dumps(historical(), indent=2))
    elif a.build_dir and 1 <= a.warmup <= 20 and 1 <= a.timed <= 50:
        print(json.dumps(bench(a.build_dir, a.warmup, a.timed), indent=2))
    else:
        p.error('use --historical or --build-dir with bounded iterations')


if __name__ == '__main__':
    main()
