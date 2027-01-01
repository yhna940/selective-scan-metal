"""Checks beyond the upstream tests.

- The full parameter grid that the upstream test file keeps commented out (every
  flag, fp16 / bf16, all upstream sequence lengths), plus dstate values that take
  each kernel instantiation (NPER = 1, 2, 4, 8), B/C groups, and the strided B/C
  layout that transformers passes. The grid compares against the reference run in
  fp64 with the upstream tolerances. SS_FULL=1 runs the whole grid; by default a
  fixed sample of it runs (the CPU backend is slow).
- mamba_inner_fn against an fp64 reference. The upstream test compares against
  the fp32 reference with a fixed atol, but its random, unscaled weights give
  outputs up to ~1e8, where the fp32 reference itself is off by more than that
  atol; here the kernel must be about as close to fp64 as the fp32 reference is.
- selective_state_update against the math of the upstream Triton kernel (fp32
  state for the output), and padding entries (negative state index).
- torch.compile without graph breaks (Metal backends only).
"""

import itertools
import math
import os
import random

import pytest
import torch
import torch.nn.functional as F
from einops import rearrange

from kernel_loader import DEVICE, ss

FULL = os.environ.get("SS_FULL", "0") == "1"
SAMPLE = int(os.environ.get("SS_SAMPLE", "120"))


def _as_f64(fn, *args, **kwargs):
    """Run a reference with every .float() promoted to fp64 (the references cast to fp32 inside)."""
    orig = torch.Tensor.float
    torch.Tensor.float = lambda self: self.double()
    try:
        return fn(*args, **kwargs)
    finally:
        torch.Tensor.float = orig


def _tols(itype):
    rtol, atol = (6e-4, 2e-3) if itype == torch.float32 else (3e-3, 5e-3)
    if itype == torch.bfloat16:
        rtol, atol = 3e-2, 5e-2
    return rtol, atol


def _grid():
    itypes = [torch.float32, torch.float16, torch.bfloat16]
    seqlens = [1, 8, 16, 32, 64, 128, 256, 372, 512, 784, 1024, 1134, 2048, 4096]
    flags = [False, True]
    cases = []
    for itype, seqlen, rls, hdb, sp, hz, hD, groups, vC, vB in itertools.product(
            itypes, seqlens, flags, flags, flags, flags, flags, [1, 2], flags, flags):
        if groups > 1 and not (vB and vC):
            continue
        cases.append((itype, seqlen, rls, hdb, sp, hz, hD, groups, vC, vB, 8))
    for itype, dstate, vB in itertools.product(itypes, [1, 3, 16, 33, 64, 100, 256], flags):
        cases.append((itype, 300, True, True, True, True, True, 1, True, vB, dstate))
    if FULL:
        # SS_RANGE="a:b" runs cases[a:b] of the full grid (to split it across processes).
        lo, _, hi = os.environ.get("SS_RANGE", ":").partition(":")
        return cases[int(lo) if lo else None:int(hi) if hi else None]
    rng = random.Random(0)
    return rng.sample(cases, min(SAMPLE, len(cases)))


def _ids(c):
    itype, seqlen, rls, hdb, sp, hz, hD, groups, vC, vB, dstate = c
    return (f"{str(itype)[6:]}-L{seqlen}-N{dstate}-last{int(rls)}-db{int(hdb)}-sp{int(sp)}-z{int(hz)}"
            f"-D{int(hD)}-g{groups}-vB{int(vB)}-vC{int(vC)}")


@pytest.mark.parametrize("case", _grid(), ids=_ids)
def test_selective_scan_grid(case):
    itype, seqlen, return_last_state, has_delta_bias, delta_softplus, has_z, has_D, varBC_groups, \
        is_variable_C, is_variable_B, dstate = case
    device = DEVICE
    rtol, atol = _tols(itype)
    rtolw, atolw = (1e-3, 1e-3)
    if has_z:
        rtolw = max(rtolw, rtol)
        atolw = max(atolw, atol)
    torch.random.manual_seed(0)
    batch_size, dim = 2, 4
    wtype = torch.float32
    A = (-0.5 * torch.rand(dim, dstate, device=device, dtype=wtype)).requires_grad_()
    if not is_variable_B:
        B_shape = (dim, dstate)
    elif varBC_groups == 1:
        B_shape = (batch_size, dstate, seqlen)
    else:
        B_shape = (batch_size, varBC_groups, dstate, seqlen)
    B = torch.randn(*B_shape, device=device, dtype=wtype if not is_variable_B else itype, requires_grad=True)
    if not is_variable_C:
        C_shape = (dim, dstate)
    elif varBC_groups == 1:
        C_shape = (batch_size, dstate, seqlen)
    else:
        C_shape = (batch_size, varBC_groups, dstate, seqlen)
    C = torch.randn(*C_shape, device=device, dtype=wtype if not is_variable_C else itype, requires_grad=True)
    D = torch.randn(dim, device=device, dtype=torch.float32, requires_grad=True) if has_D else None
    z = torch.randn(batch_size, dim, seqlen, device=device, dtype=itype, requires_grad=True) if has_z else None
    delta_bias = ((0.5 * torch.rand(dim, device=device, dtype=torch.float32)).requires_grad_()
                  if has_delta_bias else None)
    u = torch.randn(batch_size, dim, seqlen, device=device, dtype=itype, requires_grad=True)
    delta = (0.5 * torch.rand(batch_size, dim, seqlen, device=device, dtype=itype)).requires_grad_()
    ins = [u, delta, A, B, C, D, z, delta_bias]
    # fp64 reference on the same (rounded) inputs: the fp32 reference computes SiLU(z) in the input
    # dtype, which for fp16 / bf16 makes it less accurate than the kernel.
    refs = [t.detach().cpu().double().requires_grad_() if t is not None else None for t in ins]
    out, *rest = ss.selective_scan_fn(*ins[:5], ins[5], z=ins[6], delta_bias=ins[7],
                                      delta_softplus=delta_softplus, return_last_state=return_last_state)
    out_ref, *rest_ref = _as_f64(ss.selective_scan_ref, *refs[:5], refs[5], z=refs[6],
                                 delta_bias=refs[7], delta_softplus=delta_softplus,
                                 return_last_state=return_last_state)

    def close(a, b, rtol, atol):
        return torch.allclose(a.detach().cpu().double(), b.detach().cpu(), rtol=rtol, atol=atol)

    assert close(out, out_ref, rtol, atol)
    if return_last_state:
        assert close(rest[0], rest_ref[0], rtol, atol)
    g = torch.randn_like(out)
    out_ref.backward(g.cpu().double())
    out.backward(g)
    assert close(u.grad, refs[0].grad, rtol * 2, atol * 2)
    assert close(delta.grad, refs[1].grad, rtol * 5, atol * 10)
    assert close(A.grad, refs[2].grad, rtolw, atolw * 5)
    assert close(B.grad, refs[3].grad, rtolw if not is_variable_B else rtol, atolw if not is_variable_B else atol)
    assert close(C.grad, refs[4].grad, rtolw if not is_variable_C else rtol, atolw if not is_variable_C else atol)
    if has_D:
        assert close(D.grad, refs[5].grad, rtolw, atolw)
    if has_z:
        assert close(z.grad, refs[6].grad, rtolw, atolw)
    if has_delta_bias:
        assert close(delta_bias.grad, refs[7].grad, rtolw, atolw)


@pytest.mark.parametrize("itype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("dim,dstate,seqlen", [(64, 16, 200), (96, 16, 33)])
def test_transformers_layout(itype, dim, dstate, seqlen):
    """B and C as transformers passes them: (batch, dstate, seqlen) views with stride(-1) == dstate,
    D and delta_bias fp32, softplus on, z on, last state returned."""
    device = DEVICE
    rtol, atol = _tols(itype)
    torch.random.manual_seed(0)
    batch = 2
    u = torch.randn(batch, dim, seqlen, device=device, dtype=itype, requires_grad=True)
    delta = torch.randn(batch, dim, seqlen, device=device, dtype=itype).mul(0.5).requires_grad_()
    bc = torch.randn(batch, seqlen, 2 * dstate, device=device, dtype=itype)
    Bv, Cv = torch.split(bc, [dstate, dstate], dim=-1)
    B = Bv.transpose(1, 2).detach().requires_grad_()
    C = Cv.transpose(1, 2).detach().requires_grad_()
    assert B.stride(-1) != 1
    A = (-torch.exp(torch.randn(dim, dstate, device=device))).requires_grad_()
    D = torch.randn(dim, device=device, requires_grad=True)
    z = torch.randn(batch, dim, seqlen, device=device, dtype=itype, requires_grad=True)
    db = torch.randn(dim, device=device, requires_grad=True)
    ins = [u, delta, A, B, C, D, z, db]
    refs = [t.detach().clone().requires_grad_() for t in ins]
    out, last = ss.selective_scan_fn(*ins[:6], z=ins[6], delta_bias=ins[7], delta_softplus=True,
                                     return_last_state=True)
    out_ref, last_ref = ss.selective_scan_ref(*refs[:6], z=refs[6], delta_bias=refs[7],
                                              delta_softplus=True, return_last_state=True)
    assert torch.allclose(out, out_ref, rtol=rtol, atol=atol)
    assert torch.allclose(last, last_ref, rtol=rtol, atol=atol)
    g = torch.randn_like(out)
    out.backward(g)
    out_ref.backward(g)
    for t, r in zip(ins, refs):
        s = max(1.0, r.grad.abs().max().item())
        assert torch.allclose(t.grad.float(), r.grad.float(), rtol=rtol * 5, atol=atol * 10 * s / 10)


def _inner_inputs(is_variable_B, is_variable_C, device):
    torch.random.manual_seed(0)
    batch_size, dim, dstate, dt_rank, seqlen = 2, 768, 8, 48, 128
    f = dict(device=device, dtype=torch.float32)
    xz = torch.randn(batch_size, 2 * dim, seqlen, **f)
    conv1d_weight = torch.randn(dim, 1, 3, **f)
    conv1d_bias = torch.randn(dim, **f)
    x_proj_weight = torch.randn(dt_rank + (bool(is_variable_B) + bool(is_variable_C)) * dstate, dim, **f)
    delta_proj_weight = torch.randn(dim, dt_rank, **f)
    out_proj_weight = torch.randn(dim // 2, dim, **f)
    A = -0.5 * torch.rand(dim, dstate, **f)
    B = torch.randn(dim, dstate, **f) if not is_variable_B else None
    C = torch.randn(dim, dstate, **f) if not is_variable_C else None
    D = torch.randn(dim, **f)
    delta_bias = 0.5 * torch.rand(dim, **f)
    return (xz, conv1d_weight, conv1d_bias, x_proj_weight, delta_proj_weight, out_proj_weight, None,
            A, B, C, D), delta_bias


@pytest.mark.parametrize("is_variable_C", [False, True])
@pytest.mark.parametrize("is_variable_B", [False, True])
def test_mamba_inner_fn_vs_fp64(is_variable_B, is_variable_C):
    args, delta_bias = _inner_inputs(is_variable_B, is_variable_C, DEVICE)
    out = ss.mamba_inner_fn(*args, delta_bias=delta_bias, delta_softplus=True)
    ref32 = ss.mamba_inner_ref(*args, delta_bias=delta_bias, delta_softplus=True)
    a64 = tuple(t.cpu().double() if t is not None else None for t in args)
    ref64 = _as_f64(ss.mamba_inner_ref, *a64, delta_bias=delta_bias.cpu().double(), delta_softplus=True)
    err = (out.cpu().double() - ref64).abs()
    err32 = (ref32.cpu().double() - ref64).abs()
    assert err.mean() <= 1.1 * err32.mean() + 1e-6
    assert err.max() <= 1.5 * err32.max() + 1e-6


@pytest.mark.parametrize("is_variable_C", [False, True])
@pytest.mark.parametrize("is_variable_B", [False, True])
def test_mamba_inner_fn_grads_small(is_variable_B, is_variable_C):
    """mamba_inner_fn with well-scaled weights, where the fp32 reference is a fair bar, gradients included."""
    device = DEVICE
    torch.random.manual_seed(0)
    batch, dim, dstate, dt_rank, seqlen = 2, 64, 16, 4, 100
    f = dict(device=device, dtype=torch.float32)
    xz = torch.randn(batch, 2 * dim, seqlen, **f)
    ws = [
        torch.randn(dim, 1, 4, **f) * 0.5,
        torch.randn(dim, **f) * 0.1,
        torch.randn(dt_rank + (int(is_variable_B) + int(is_variable_C)) * dstate, dim, **f) / math.sqrt(dim),
        torch.randn(dim, dt_rank, **f) / math.sqrt(dt_rank),
        torch.randn(dim // 2, dim, **f) / math.sqrt(dim),
    ]
    A = -torch.exp(torch.randn(dim, dstate, **f) * 0.5)
    B = torch.randn(dim, dstate, **f) if not is_variable_B else None
    C = torch.randn(dim, dstate, **f) if not is_variable_C else None
    D = torch.randn(dim, **f)
    db = torch.randn(dim, **f) * 0.1
    leaves = [xz] + ws + [A, B, C, D, db]
    a = [t.clone().requires_grad_() if t is not None else None for t in leaves]
    r = [t.clone().requires_grad_() if t is not None else None for t in leaves]

    def call(fn, t):
        return fn(t[0], t[1], t[2], t[3], t[4], t[5], None, t[6], t[7], t[8], t[9], delta_bias=t[10],
                  delta_softplus=True)

    out = call(ss.mamba_inner_fn, a)
    ref = call(ss.mamba_inner_ref, r)
    assert torch.allclose(out, ref, rtol=1e-3, atol=1e-3)
    g = torch.randn_like(out)
    out.backward(g)
    ref.backward(g)
    for x, y in zip(a, r):
        if x is None:
            continue
        s = max(1.0, y.grad.abs().max().item())
        assert torch.allclose(x.grad, y.grad, rtol=2e-3, atol=2e-3 * s), (x.grad - y.grad).abs().max()


def _update_triton_math(state, x, dt, A, B, C, D, z, dt_bias):
    """What mamba_ssm's Triton kernel computes: the output uses the fp32 state, before it is stored."""
    nheads = state.shape[1]
    ngroups = B.shape[1]
    Bh = B.repeat_interleave(nheads // ngroups, dim=1)
    Ch = C.repeat_interleave(nheads // ngroups, dim=1)
    dtf = F.softplus(dt.float() + dt_bias)
    s = state.float() * torch.exp(A * dtf[..., None]) + Bh[:, :, None, :] * dtf[..., None] * x.float()[..., None]
    out = (s * Ch[:, :, None, :]).sum(-1) + x.float() * D
    if z is not None:
        out = out * F.silu(z.float())
    return s.to(state.dtype), out.to(x.dtype)


@pytest.mark.parametrize("itype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("stype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("dstate", [16, 64, 100, 256])
@pytest.mark.parametrize("ngroups", [1, 2])
def test_state_update_triton_math(itype, stype, dstate, ngroups):
    device = DEVICE
    torch.random.manual_seed(0)
    batch, nheads, dim = 3, 4, 96
    state = torch.randn(batch, nheads, dim, dstate, device=device, dtype=stype)
    x = torch.randn(batch, nheads, dim, device=device, dtype=itype)
    dt = torch.randn(batch, nheads, dim, device=device, dtype=itype)
    dt_bias = torch.rand(nheads, dim, device=device) - 4.0
    A = -torch.rand(nheads, dim, dstate, device=device) - 1.0
    B = torch.randn(batch, ngroups, dstate, device=device)
    C = torch.randn(batch, ngroups, dstate, device=device)
    D = torch.randn(nheads, dim, device=device)
    z = torch.randn_like(x)
    s_exp, out_exp = _update_triton_math(state, x, dt, A, B, C, D, z, dt_bias)
    out = ss.selective_state_update(state, x, dt, A, B, C, D=D, z=z, dt_bias=dt_bias, dt_softplus=True)
    # Same math in fp32 on both sides; allow a couple of output ulps for accumulation order.
    ulp = {torch.float32: 1e-5, torch.float16: 2e-3, torch.bfloat16: 1.6e-2}
    assert torch.allclose(out.float(), out_exp.float(), rtol=2 * ulp[itype], atol=2 * ulp[itype])
    assert torch.allclose(state.float(), s_exp.float(), rtol=2 * ulp[stype], atol=2 * ulp[stype])


def test_state_update_padding_index():
    device = DEVICE
    torch.random.manual_seed(0)
    state = torch.randn(8, 32, 16, device=device)
    og = state.clone()
    idx = torch.tensor([3, -1, 5], device=device, dtype=torch.int32)
    x = torch.randn(3, 32, device=device)
    dt = torch.randn(3, 32, device=device)
    A = -torch.rand(32, 16, device=device) - 1.0
    B = torch.randn(3, 16, device=device)
    C = torch.randn(3, 16, device=device)
    out = ss.selective_state_update(state, x, dt, A, B, C, dt_softplus=True, state_batch_indices=idx)
    assert torch.all(out[1] == 0)
    keep = [i for i in range(8) if i not in (3, 5)]
    assert torch.equal(state[keep], og[keep])
    ref_state = og[[3, 5]].clone()
    ref = ss.selective_state_update_ref(ref_state, x[[0, 2]], dt[[0, 2]], A, B[[0, 2]], C[[0, 2]], dt_softplus=True)
    assert torch.allclose(out[[0, 2]], ref, rtol=3e-4, atol=1e-3)
    assert torch.allclose(state[[3, 5]], ref_state, rtol=3e-4, atol=1e-3)


def test_inference_no_checkpoints():
    """Without gradients the forward keeps only the final state (and returns it)."""
    device = DEVICE
    torch.random.manual_seed(0)
    u = torch.randn(2, 8, 300, device=device)
    delta = torch.rand(2, 8, 300, device=device) * 0.5
    A = -torch.rand(8, 16, device=device)
    B = torch.randn(2, 16, 300, device=device)
    C = torch.randn(2, 16, 300, device=device)
    with torch.no_grad():
        out, last = ss.selective_scan_fn(u, delta, A, B, C, return_last_state=True)
    out_ref, last_ref = ss.selective_scan_ref(u, delta, A, B, C, return_last_state=True)
    assert torch.allclose(out, out_ref, rtol=6e-4, atol=2e-3)
    assert torch.allclose(last, last_ref, rtol=6e-4, atol=2e-3)


@pytest.mark.skipif(DEVICE.type != "mps", reason="torch.compile check needs the Metal build")
def test_torch_compile_fullgraph():
    torch.random.manual_seed(0)
    dim, dstate, L = 32, 16, 64
    u = torch.randn(2, dim, L, device=DEVICE, requires_grad=True)
    delta = torch.rand(2, dim, L, device=DEVICE, requires_grad=True)
    A = -torch.rand(dim, dstate, device=DEVICE)
    B = torch.randn(2, dstate, L, device=DEVICE)
    C = torch.randn(2, dstate, L, device=DEVICE)
    D = torch.randn(dim, device=DEVICE)

    def f(u, delta):
        return ss.selective_scan_fn(u, delta, A, B, C, D, delta_softplus=True).square().sum()

    cf = torch.compile(f, fullgraph=True)
    loss = cf(u, delta)
    loss.backward()
    g1 = u.grad.clone()
    u.grad = None
    f(u, delta).backward()
    assert torch.allclose(g1, u.grad, rtol=1e-4, atol=1e-4)
