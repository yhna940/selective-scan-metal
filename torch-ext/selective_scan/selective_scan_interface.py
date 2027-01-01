# Copyright (c) 2023, Tri Dao, Albert Gu.
# Metal port: the Python API of mamba_ssm.ops.selective_scan_interface on top of
# the ops in selective_scan_metal.mm.

import math

import torch
import torch.nn.functional as F
from einops import rearrange, repeat

from ._config import scan_config
from ._ops import ops

# Optional causal-conv1d kernel for mamba_inner_fn (any module with the
# causal_conv1d_fn API, e.g. the Metal build loaded with kernels.get_kernel).
_causal_conv1d = None


def use_causal_conv1d(module) -> None:
    """Make mamba_inner_fn run its depthwise conv with `module.causal_conv1d_fn`
    (pass None to go back to torch's conv1d)."""
    global _causal_conv1d
    _causal_conv1d = module


def _conv1d_silu(x, weight, bias):
    """SiLU(causal depthwise conv1d). x: (batch, dim, seqlen), weight: (dim, width)."""
    if _causal_conv1d is not None:
        return _causal_conv1d.causal_conv1d_fn(x, weight, bias, activation="silu")
    width = weight.shape[-1]
    out = F.conv1d(x, weight.unsqueeze(1).to(x.dtype), bias.to(x.dtype) if bias is not None else None,
                   padding=width - 1, groups=x.shape[1])
    return F.silu(out[..., : x.shape[-1]])


def _bc_dtype(u, B, C):
    """The kernels read B and C in the input dtype or in fp32 (one dtype for both)."""
    ok = (u.dtype, torch.float32)
    if B.dtype == C.dtype and B.dtype in ok:
        return B.dtype
    return torch.float32


class SelectiveScanFn(torch.autograd.Function):

    @staticmethod
    def forward(ctx, u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False,
                return_last_state=False):
        if A.is_complex():
            raise NotImplementedError("selective_scan (Metal): complex A is not supported")
        batch, dim, seqlen = u.shape
        dstate = A.shape[1]
        if delta.dtype != u.dtype:
            delta = delta.to(u.dtype)
        if z is not None and z.dtype != u.dtype:
            z = z.to(u.dtype)
        A = A.float()
        if D is not None:
            D = D.float().contiguous()
        if delta_bias is not None:
            delta_bias = delta_bias.float().contiguous()
        ctx.squeeze_B = B.dim() == 3
        ctx.squeeze_C = C.dim() == 3
        if B.dim() == 3:
            B = B.unsqueeze(1)
        if C.dim() == 3:
            C = C.unsqueeze(1)
        bc = _bc_dtype(u, B, C)
        B = B.to(bc)
        C = C.to(bc)
        ngroups = B.shape[1] if B.dim() == 4 else (C.shape[1] if C.dim() == 4 else 1)
        cfg = scan_config(dim, dstate, ngroups)

        need_grad = any(ctx.needs_input_grad[:8])
        chunk_len = cfg["tl"] if need_grad else max(seqlen, 1)
        n_chunks = max(1, math.ceil(seqlen / chunk_len))
        out = torch.empty((batch, dim, seqlen), device=u.device, dtype=u.dtype)
        x = torch.empty((batch, dim, n_chunks, dstate), device=u.device, dtype=torch.float32)
        out_z = torch.empty_like(out) if z is not None else None
        ops.selective_scan_fwd(u, delta, A, B, C, D, z, delta_bias, delta_softplus, chunk_len,
                               out, x, out_z)
        last_state = x[:, :, -1]  # (batch, dim, dstate)
        ctx.delta_softplus = delta_softplus
        ctx.has_z = z is not None
        ctx.ngroups = ngroups
        if not ctx.has_z:
            ctx.save_for_backward(u, delta, A, B, C, D, delta_bias, x)
            return out if not return_last_state else (out, last_state)
        ctx.save_for_backward(u, delta, A, B, C, D, z, delta_bias, x, out)
        return out_z if not return_last_state else (out_z, last_state)

    @staticmethod
    def backward(ctx, dout, *args):
        if not ctx.has_z:
            u, delta, A, B, C, D, delta_bias, x = ctx.saved_tensors
            z = None
            out = None
        else:
            u, delta, A, B, C, D, z, delta_bias, x, out = ctx.saved_tensors
        batch, dim, seqlen = u.shape
        dstate = A.shape[1]
        cfg = scan_config(dim, dstate, ctx.ngroups)
        nblk = cfg["n_dblocks"]
        f32 = dict(device=u.device, dtype=torch.float32)
        du = torch.empty((batch, dim, seqlen), device=u.device, dtype=u.dtype)
        ddelta = torch.empty_like(du)
        dA_part = torch.empty((batch, dim, dstate), **f32)
        var_B, var_C = B.dim() == 4, C.dim() == 4
        dB_part = torch.empty((batch, nblk, dstate, seqlen) if var_B else (batch, dim, dstate), **f32)
        dC_part = torch.empty((batch, nblk, dstate, seqlen) if var_C else (batch, dim, dstate), **f32)
        dD_part = torch.empty((batch, dim), **f32) if D is not None else None
        dz = torch.empty_like(du) if z is not None else None
        ddb_part = torch.empty((batch, dim), **f32) if delta_bias is not None else None
        ops.selective_scan_bwd(u, delta, A, B, C, D, z, delta_bias, dout, x, out,
                               ctx.delta_softplus, du, ddelta, dA_part, dB_part, dC_part,
                               dD_part, dz, ddb_part)

        def per_group(part):
            # (batch, n_dblocks, dstate, seqlen) -> (batch, ngroups, dstate, seqlen); the blocks of a
            # group are consecutive (with one group, every block belongs to it).
            g = ctx.ngroups
            return part.view(batch, g, nblk // g, dstate, seqlen).sum(2)

        dA = dA_part.sum(0)
        dB = per_group(dB_part) if var_B else dB_part.sum(0)
        dC = per_group(dC_part) if var_C else dC_part.sum(0)
        dB = dB.squeeze(1) if ctx.squeeze_B else dB
        dC = dC.squeeze(1) if ctx.squeeze_C else dC
        dD = dD_part.sum(0) if D is not None else None
        ddelta_bias = ddb_part.sum(0) if delta_bias is not None else None
        return (du, ddelta, dA, dB, dC, dD, dz, ddelta_bias, None, None)


def selective_scan_fn(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False,
                      return_last_state=False):
    """if return_last_state is True, returns (out, last_state)
    last_state has shape (batch, dim, dstate). Note that the gradient of the last state is
    not considered in the backward pass.
    """
    return SelectiveScanFn.apply(u, delta, A, B, C, D, z, delta_bias, delta_softplus, return_last_state)


def selective_scan_ref(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False,
                       return_last_state=False):
    """
    u: r(B D L)
    delta: r(B D L)
    A: c(D N) or r(D N)
    B: c(D N) or r(B N L) or r(B N 2L) or r(B G N L) or (B G N L)
    C: c(D N) or r(B N L) or r(B N 2L) or r(B G N L) or (B G N L)
    D: r(D)
    z: r(B D L)
    delta_bias: r(D), fp32

    out: r(B D L)
    last_state (optional): r(B D dstate) or c(B D dstate)
    """
    dtype_in = u.dtype
    u = u.float()
    delta = delta.float()
    if delta_bias is not None:
        delta = delta + delta_bias[..., None].float()
    if delta_softplus:
        delta = F.softplus(delta)
    batch, dim, dstate = u.shape[0], A.shape[0], A.shape[1]
    is_variable_B = B.dim() >= 3
    is_variable_C = C.dim() >= 3
    if A.is_complex():
        if is_variable_B:
            B = torch.view_as_complex(rearrange(B.float(), "... (L two) -> ... L two", two=2))
        if is_variable_C:
            C = torch.view_as_complex(rearrange(C.float(), "... (L two) -> ... L two", two=2))
    else:
        B = B.float()
        C = C.float()
    x = A.new_zeros((batch, dim, dstate))
    ys = []
    deltaA = torch.exp(torch.einsum('bdl,dn->bdln', delta, A))
    if not is_variable_B:
        deltaB_u = torch.einsum('bdl,dn,bdl->bdln', delta, B, u)
    else:
        if B.dim() == 3:
            deltaB_u = torch.einsum('bdl,bnl,bdl->bdln', delta, B, u)
        else:
            B = repeat(B, "B G N L -> B (G H) N L", H=dim // B.shape[1])
            deltaB_u = torch.einsum('bdl,bdnl,bdl->bdln', delta, B, u)
    if is_variable_C and C.dim() == 4:
        C = repeat(C, "B G N L -> B (G H) N L", H=dim // C.shape[1])
    last_state = None
    for i in range(u.shape[2]):
        x = deltaA[:, :, i] * x + deltaB_u[:, :, i]
        if not is_variable_C:
            y = torch.einsum('bdn,dn->bd', x, C)
        else:
            if C.dim() == 3:
                y = torch.einsum('bdn,bn->bd', x, C[:, :, i])
            else:
                y = torch.einsum('bdn,bdn->bd', x, C[:, :, :, i])
        if i == u.shape[2] - 1:
            last_state = x
        if y.is_complex():
            y = y.real * 2
        ys.append(y)
    y = torch.stack(ys, dim=2)  # (batch dim L)
    out = y if D is None else y + u * rearrange(D, "d -> d 1")
    if z is not None:
        out = out * F.silu(z)
    out = out.to(dtype=dtype_in)
    return out if not return_last_state else (out, last_state)


def _rms_norm(x, weight, eps):
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (y * weight.float()).to(x.dtype)


def mamba_inner_fn(
    xz, conv1d_weight, conv1d_bias, x_proj_weight, delta_proj_weight,
    out_proj_weight, out_proj_bias,
    A, B=None, C=None, D=None, delta_bias=None, B_proj_bias=None,
    C_proj_bias=None, delta_softplus=True, checkpoint_lvl=1, b_rms_weight=None, c_rms_weight=None,
    dt_rms_weight=None, b_c_dt_rms_eps=1e-6
):
    """Same API and math as mamba_ssm's fused mamba_inner_fn. On Metal it is a composition
    (conv1d + SiLU, projections, selective_scan_fn, out projection) differentiated by autograd;
    `checkpoint_lvl` is accepted for compatibility and ignored (nothing is recomputed)."""
    if A.is_complex():
        raise NotImplementedError("selective_scan (Metal): complex A is not supported")
    L = xz.shape[-1]
    delta_rank = delta_proj_weight.shape[1]
    d_state = A.shape[-1]
    if torch.is_autocast_enabled(xz.device.type):
        dt = torch.get_autocast_dtype(xz.device.type)
        x_proj_weight = x_proj_weight.to(dt)
        delta_proj_weight = delta_proj_weight.to(dt)
        out_proj_weight = out_proj_weight.to(dt)
        out_proj_bias = out_proj_bias.to(dt) if out_proj_bias is not None else None
    x, z = xz.chunk(2, dim=1)
    x = _conv1d_silu(x, rearrange(conv1d_weight, "d 1 w -> d w"), conv1d_bias)
    x_dbl = F.linear(rearrange(x, 'b d l -> (b l) d'), x_proj_weight)  # (bl d)
    delta = rearrange(delta_proj_weight @ x_dbl[:, :delta_rank].t(), "d (b l) -> b d l", l=L)
    if B is None:  # variable B
        B = x_dbl[:, delta_rank:delta_rank + d_state]
        if B_proj_bias is not None:
            B = B + B_proj_bias.to(dtype=B.dtype)
        if b_rms_weight is not None:
            B = _rms_norm(B, b_rms_weight, b_c_dt_rms_eps)
        B = rearrange(B, "(b l) dstate -> b dstate l", l=L)
    if C is None:  # variable C
        C = x_dbl[:, -d_state:]
        if C_proj_bias is not None:
            C = C + C_proj_bias.to(dtype=C.dtype)
        if c_rms_weight is not None:
            C = _rms_norm(C, c_rms_weight, b_c_dt_rms_eps)
        C = rearrange(C, "(b l) dstate -> b dstate l", l=L)
    if dt_rms_weight is not None:
        delta = rearrange(_rms_norm(rearrange(delta, "b d l -> (b l) d"), dt_rms_weight, b_c_dt_rms_eps),
                          "(b l) d -> b d l", l=L)
    y = selective_scan_fn(x, delta, A, B, C, D, z=z, delta_bias=delta_bias,
                          delta_softplus=delta_softplus)
    return F.linear(rearrange(y, "b d l -> b l d"), out_proj_weight, out_proj_bias)


def mamba_inner_ref(
    xz, conv1d_weight, conv1d_bias, x_proj_weight, delta_proj_weight,
    out_proj_weight, out_proj_bias,
    A, B=None, C=None, D=None, delta_bias=None, B_proj_bias=None,
    C_proj_bias=None, delta_softplus=True
):
    L = xz.shape[-1]
    delta_rank = delta_proj_weight.shape[1]
    d_state = A.shape[-1] * (1 if not A.is_complex() else 2)
    x, z = xz.chunk(2, dim=1)
    width = conv1d_weight.shape[-1]
    x = F.silu(F.conv1d(x, conv1d_weight.to(x.dtype),
                        conv1d_bias.to(x.dtype) if conv1d_bias is not None else None,
                        padding=width - 1, groups=x.shape[1])[..., :L])
    x_dbl = F.linear(rearrange(x, 'b d l -> (b l) d'), x_proj_weight)  # (bl d)
    delta = delta_proj_weight @ x_dbl[:, :delta_rank].t()
    delta = rearrange(delta, "d (b l) -> b d l", l=L)
    if B is None:  # variable B
        B = x_dbl[:, delta_rank:delta_rank + d_state]  # (bl d)
        if B_proj_bias is not None:
            B = B + B_proj_bias.to(dtype=B.dtype)
        if not A.is_complex():
            B = rearrange(B, "(b l) dstate -> b dstate l", l=L).contiguous()
        else:
            B = rearrange(B, "(b l) (dstate two) -> b dstate (l two)", l=L, two=2).contiguous()
    if C is None:  # variable B
        C = x_dbl[:, -d_state:]  # (bl d)
        if C_proj_bias is not None:
            C = C + C_proj_bias.to(dtype=C.dtype)
        if not A.is_complex():
            C = rearrange(C, "(b l) dstate -> b dstate l", l=L).contiguous()
        else:
            C = rearrange(C, "(b l) (dstate two) -> b dstate (l two)", l=L, two=2).contiguous()
    y = selective_scan_ref(x, delta, A, B, C, D, z=z, delta_bias=delta_bias, delta_softplus=True)
    return F.linear(rearrange(y, "b d l -> b l d"), out_proj_weight, out_proj_bias)
