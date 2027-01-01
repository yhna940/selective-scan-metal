"""Kernel benchmark on MPS: the Metal selective scan vs the PyTorch path it replaces.

The baseline is what transformers runs on a Mac without kernels: the recurrent
loop (same math as selective_scan_ref). For decode, selective_state_update vs
its PyTorch reference.

    python benchmarks/bench_mps.py                  # quick set
    python benchmarks/bench_mps.py --full --json bench.json

Backend as in tests/kernel_loader.py (SELECTIVE_SCAN_BACKEND, default dev).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
from kernel_loader import DEVICE, ss  # noqa: E402


def sync():
    if DEVICE.type == "mps":
        torch.mps.synchronize()


def bench(fn, warmup=3, iters=10):
    for _ in range(warmup):
        fn()
    sync()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    sync()
    return (time.perf_counter() - t) / iters * 1e3


def scan_inputs(batch, dim, dstate, seqlen, dtype, grad):
    g = dict(device=DEVICE)
    u = torch.randn(batch, dim, seqlen, dtype=dtype, **g)
    delta = torch.randn(batch, dim, seqlen, dtype=dtype, **g) * 0.5
    A = -torch.exp(torch.randn(dim, dstate, **g))
    # transformers layout: B, C are (batch, dstate, seqlen) views of a (batch, seqlen, 2*dstate) tensor
    bc = torch.randn(batch, seqlen, 2 * dstate, dtype=dtype, **g)
    B, C = (t.transpose(1, 2) for t in torch.split(bc, [dstate, dstate], dim=-1))
    D = torch.randn(dim, **g)
    z = torch.randn(batch, dim, seqlen, dtype=dtype, **g)
    db = torch.randn(dim, **g)
    ins = [u, delta, A, B, C, D, z, db]
    if grad:
        ins = [t.detach().clone().requires_grad_() for t in ins]
    return ins


def run_scan(fn, ins, backward):
    out = fn(*ins[:6], z=ins[6], delta_bias=ins[7], delta_softplus=True)
    if backward:
        out.float().sum().backward()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--json")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--smoke", action="store_true", help="tiny shapes, to check the script runs")
    args = ap.parse_args()

    dim, dstate = 1536, 16  # mamba-130m
    if args.smoke:
        dim, shapes, dtypes, args.iters = 32, [(1, 40)], [torch.float32], 1
    elif args.full:
        shapes = [(b, L) for b in (1, 4, 8) for L in (128, 512, 1024, 2048)]
        dtypes = [torch.float32, torch.float16, torch.bfloat16]
    else:
        shapes = [(1, 512), (4, 1024), (8, 2048)]
        dtypes = [torch.float32, torch.bfloat16]
    rows = []
    for dtype in dtypes:
        for batch, L in shapes:
            for backward in (False, True):
                ins = scan_inputs(batch, dim, dstate, L, dtype, backward)
                ctx = torch.enable_grad() if backward else torch.no_grad()
                with ctx:
                    t_k = bench(lambda: run_scan(ss.selective_scan_fn, ins, backward), iters=args.iters)
                    # The reference backward is slow (over a minute at 4x2048) and runs out of
                    # memory at 8x2048 on a 16 GB Mac: time it once, record None on OOM.
                    iters_ref = 1 if backward else max(1, args.iters // 5)
                    try:
                        t_r = bench(lambda: run_scan(ss.selective_scan_ref, ins, backward),
                                    warmup=0 if backward else 1, iters=iters_ref)
                    except torch.OutOfMemoryError:
                        t_r = None
                del ins
                if DEVICE.type == "mps":
                    torch.mps.empty_cache()
                row = dict(op="scan_fwd_bwd" if backward else "scan_fwd", dtype=str(dtype)[6:],
                           batch=batch, seqlen=L, dim=dim, dstate=dstate, metal_ms=round(t_k, 3),
                           torch_ms=None if t_r is None else round(t_r, 3),
                           speedup=None if t_r is None else round(t_r / t_k, 2))
                rows.append(row)
                print(row, flush=True)
                if args.json:
                    Path(args.json).write_text(json.dumps(rows, indent=1))
    for dtype in dtypes:
        for batch in ((1,) if args.smoke else (1, 8, 32)):
            g = dict(device=DEVICE)
            state = torch.randn(batch, dim, dstate, **g)
            x = torch.randn(batch, dim, dtype=dtype, **g)
            dt = torch.randn(batch, dim, dtype=dtype, **g)
            A = -torch.exp(torch.randn(dim, dstate, **g))
            B = torch.randn(batch, dstate, **g)
            C = torch.randn(batch, dstate, **g)
            D = torch.randn(dim, **g)
            z = torch.randn(batch, dim, dtype=dtype, **g)
            dtb = torch.randn(dim, **g)
            f = lambda fn: fn(state, x, dt, A, B, C, D=D, z=z, dt_bias=dtb, dt_softplus=True)
            t_k = bench(lambda: f(ss.selective_state_update), iters=args.iters * 10)
            t_r = bench(lambda: f(ss.selective_state_update_ref), iters=args.iters * 10)
            row = dict(op="state_update", dtype=str(dtype)[6:], batch=batch, dim=dim, dstate=dstate,
                       metal_ms=round(t_k, 4), torch_ms=round(t_r, 4), speedup=round(t_r / t_k, 2))
            rows.append(row)
            print(row, flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
