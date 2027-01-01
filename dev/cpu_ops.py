"""The three ops, run on a CPU by executing the Metal kernels through dev/msl_shim.

This is the CPU twin of selective_scan_metal.mm: it does the same argument
checks, fills the same params structs, picks the same kernel instantiation,
grid, threadgroup size and threadgroup-memory size, and then runs the actual
shader code (compiled as C++ by `build()`) instead of encoding a Metal
dispatch. `load()` returns the torch-ext package wired to these ops, so the
unchanged Python interface runs on top of them, on CPU tensors.

What it checks: the kernel code paths and indexing, the backward formulas,
the host-side bookkeeping, and the Python glue. What it cannot check: the Metal
compiler, Metal-specific semantics the shim does not model, and speed.
"""

import ctypes
import hashlib
import importlib.util
import math
import os
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "dev" / "_build_cpu"
SHADER = ROOT / "selective-scan-metal" / "selective_scan.metal"

_CODES = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 2}

_SCAN_FIELDS = """
batch dim seqlen dstate ngroups dims_per_group dims_per_tg lanes lanes_log2 chunk_len n_chunks n_dblocks
u_b u_d u_l delta_b delta_d delta_l A_d A_n B_b B_g B_n B_l C_b C_g C_n C_l Bc_d Bc_n Cc_d Cc_n
z_b z_d z_l out_b out_d out_l outz_b outz_d outz_l x_b x_d x_c x_n
dout_b dout_d dout_l du_b du_d du_l ddelta_b ddelta_d ddelta_l dz_b dz_d dz_l
""".split()

_UPD_FIELDS = """
batch nheads dim dstate ngroups heads_per_group lanes lanes_log2 total_groups
s_b s_h s_d s_n x_b x_h x_d dt_b dt_h dt_d A_h A_d A_n B_b B_g B_n C_b C_g C_n D_h D_d
z_b z_h z_d dtb_h dtb_d out_b out_h out_d
""".split()


class ScanParams(ctypes.Structure):
    _fields_ = [(f, ctypes.c_int64) for f in _SCAN_FIELDS]


class StateUpdateParams(ctypes.Structure):
    _fields_ = [(f, ctypes.c_int64) for f in _UPD_FIELDS]


def _check_struct_matches_shader():
    """The field lists above must match the structs in the shader, in order."""
    src = SHADER.read_text()
    for name, fields in (("ScanParams", _SCAN_FIELDS), ("StateUpdateParams", _UPD_FIELDS)):
        body = re.search(r"struct %s \{(.*?)\n\};" % name, src, re.S).group(1)
        body = re.sub(r"//[^\n]*", "", body)
        got = [f.strip() for decl in body.split(";") if decl.strip()
               for f in decl.replace("long", "", 1).split(",")]
        assert got == fields, f"{name} fields differ from the shader:\n{got}\n{fields}"


def build() -> Path:
    _check_struct_matches_shader()
    src = SHADER.read_text()
    runner = (ROOT / "dev" / "cpu_kernels.cpp").read_text()
    shim = (ROOT / "dev" / "msl_shim" / "metal_stdlib").read_text()
    key = hashlib.sha256((src + runner + shim).encode()).hexdigest()[:16]
    BUILD.mkdir(parents=True, exist_ok=True)
    lib = BUILD / f"libss_cpu_{key}.so"
    if lib.exists():
        return lib
    # Plain C++ rejects [[host_name]] on explicit instantiations and the
    # [[threadgroup(0)]] argument attribute (after the shim's macros).
    cpp = re.sub(r"\[\[host_name\([^]]*\)\]\]", "", src)
    cpp = cpp.replace("[[threadgroup(0)]]", "")
    (BUILD / "selective_scan_shim.cpp").write_text(cpp)
    cxx = os.environ.get("CXX", "clang++")
    cmd = [cxx, "-std=c++20", "-O2", "-shared", "-fPIC", "-Wall", "-Wno-unknown-attributes",
           "-Wno-unused-variable", "-I", str(ROOT / "dev" / "msl_shim"), "-I", str(BUILD),
           str(ROOT / "dev" / "cpu_kernels.cpp"), "-o", str(lib) + ".tmp"]
    subprocess.run(cmd, check=True)
    os.replace(str(lib) + ".tmp", lib)
    return lib


_lib = None


def _L():
    global _lib
    if _lib is None:
        _lib = ctypes.CDLL(str(build()))
        _lib.ss_last_error.restype = ctypes.c_char_p
        assert _lib.ss_sizeof_scan_params() == ctypes.sizeof(ScanParams)
        assert _lib.ss_sizeof_update_params() == ctypes.sizeof(StateUpdateParams)
    return _lib


def _call(fn, *args):
    if fn(*args) != 0:
        raise RuntimeError("selective_scan (cpu): " + _L().ss_last_error().decode())


def _ptr(t, fallback):
    t = t if t is not None else fallback
    return ctypes.c_void_p(t.data_ptr())


def _bufs(*ptrs):
    return (ctypes.c_void_p * len(ptrs))(*ptrs)


def _flags(*fs):
    return (ctypes.c_int * 7)(*[int(bool(f)) for f in fs])


def _check(cond, msg):
    if not cond:
        raise RuntimeError("selective_scan: " + msg)


# ---------------------------------------------------------------------------
# Same as scan_config() in selective_scan_metal.mm / torch-ext/.../_config.py
# ---------------------------------------------------------------------------

def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


def _scan_config(dim, dstate, ngroups):
    _check(1 <= dstate <= 256, "dstate must be between 1 and 256")
    _check(ngroups >= 1 and dim % ngroups == 0, "dim must be divisible by the number of groups")
    lanes = min(32, max(4, _next_pow2(dstate)))
    nper = _next_pow2(-(-dstate // lanes))
    tl = 32 // nper
    max_dpt = 128 // lanes
    if ngroups == 1:
        dpt = min(max_dpt, _next_pow2(dim))
    else:
        dpt = max_dpt
        while (dim // ngroups) % dpt:
            dpt //= 2
    return lanes, nper, tl, dpt, -(-dim // dpt)


def _scan_common(u, delta, A, B, C, D, z, delta_bias):
    _check(u.dim() == 3, "u must be (batch, dim, seqlen)")
    batch, dim, seqlen = u.shape
    _check(u.dtype in _CODES, "u must be fp32, fp16 or bf16")
    _check(delta.shape == u.shape and delta.dtype == u.dtype, "delta must match u")
    _check(A.dtype == torch.float32 and A.dim() == 2 and A.shape[0] == dim, "A must be fp32 (dim, dstate)")
    dstate = A.shape[1]
    var_B, var_C = B.dim() == 4, C.dim() == 4
    _check(B.dtype == C.dtype and B.dtype in (u.dtype, torch.float32), "B and C must share a dtype: u's or fp32")
    if var_B:
        _check(B.shape[0] == batch and B.shape[2] == dstate and B.shape[3] == seqlen, "bad B shape")
    else:
        _check(tuple(B.shape) == (dim, dstate), "bad B shape")
    if var_C:
        _check(C.shape[0] == batch and C.shape[2] == dstate and C.shape[3] == seqlen, "bad C shape")
    else:
        _check(tuple(C.shape) == (dim, dstate), "bad C shape")
    ngroups = B.shape[1] if var_B else (C.shape[1] if var_C else 1)
    if var_B and var_C:
        _check(B.shape[1] == C.shape[1], "B and C must have the same number of groups")
    if D is not None:
        _check(D.dtype == torch.float32 and tuple(D.shape) == (dim,) and D.stride(0) == 1, "D must be fp32 (dim,)")
    if delta_bias is not None:
        _check(delta_bias.dtype == torch.float32 and tuple(delta_bias.shape) == (dim,)
               and delta_bias.stride(0) == 1, "delta_bias must be fp32 (dim,)")
    if z is not None:
        _check(z.shape == u.shape and z.dtype == u.dtype, "z must match u")
    lanes, nper, tl, dpt, nblk = _scan_config(dim, dstate, ngroups)
    p = ScanParams()
    p.batch, p.dim, p.seqlen, p.dstate, p.ngroups = batch, dim, seqlen, dstate, ngroups
    p.dims_per_group = dim // ngroups
    p.dims_per_tg = dpt
    p.lanes = lanes
    p.lanes_log2 = lanes.bit_length() - 1
    p.n_dblocks = nblk
    p.u_b, p.u_d, p.u_l = u.stride()
    p.delta_b, p.delta_d, p.delta_l = delta.stride()
    p.A_d, p.A_n = A.stride()
    if var_B:
        p.B_b, p.B_g, p.B_n, p.B_l = B.stride()
    else:
        p.Bc_d, p.Bc_n = B.stride()
    if var_C:
        p.C_b, p.C_g, p.C_n, p.C_l = C.stride()
    else:
        p.Cc_d, p.Cc_n = C.stride()
    if z is not None:
        p.z_b, p.z_d, p.z_l = z.stride()
    cfg = dict(lanes=lanes, nper=nper, tl=tl, dpt=dpt, nblk=nblk, var_B=var_B, var_C=var_C,
               batch=batch, dim=dim, seqlen=seqlen, dstate=dstate)
    return p, cfg


def selective_scan_fwd(u, delta, A, B, C, D, z, delta_bias, delta_softplus, chunk_len, out, x, out_z):
    p, c = _scan_common(u, delta, A, B, C, D, z, delta_bias)
    batch, dim, seqlen, dstate = c["batch"], c["dim"], c["seqlen"], c["dstate"]
    _check(chunk_len >= 1, "chunk_len must be >= 1")
    n_chunks = max(1, -(-seqlen // chunk_len))
    _check(out.shape == u.shape and out.dtype == u.dtype, "bad out")
    _check(tuple(x.shape) == (batch, dim, n_chunks, dstate) and x.dtype == torch.float32, "bad x")
    _check((z is None) == (out_z is None), "out_z must be given exactly when z is")
    if out_z is not None:
        _check(out_z.shape == u.shape and out_z.dtype == u.dtype, "bad out_z")
        p.outz_b, p.outz_d, p.outz_l = out_z.stride()
    p.out_b, p.out_d, p.out_l = out.stride()
    p.x_b, p.x_d, p.x_c, p.x_n = x.stride()
    p.chunk_len, p.n_chunks = chunk_len, n_chunks
    if batch == 0 or dim == 0 or seqlen == 0:
        return
    lanes, nper, tl, dpt = c["lanes"], c["nper"], c["tl"], c["dpt"]
    npad = lanes * nper
    smem = 2 * npad * (tl + 1) + 3 * dpt * tl
    bufs = _bufs(_ptr(u, None), _ptr(delta, None), _ptr(A, None), _ptr(B, None), _ptr(C, None),
                 _ptr(D, A), _ptr(z, u), _ptr(delta_bias, A), _ptr(out, None), _ptr(x, None),
                 _ptr(out_z, out))
    flags = _flags(D is not None, z is not None, delta_bias is not None, delta_softplus,
                   c["var_B"], c["var_C"], False)
    _call(_L().ss_fwd, _CODES[u.dtype], _CODES[B.dtype], nper, flags, bufs, ctypes.byref(p),
          c["nblk"], batch, dpt * lanes, smem)


def selective_scan_bwd(u, delta, A, B, C, D, z, delta_bias, dout, x, out, delta_softplus,
                       du, ddelta, dA_part, dB_part, dC_part, dD_part, dz, ddb_part):
    p, c = _scan_common(u, delta, A, B, C, D, z, delta_bias)
    batch, dim, seqlen, dstate = c["batch"], c["dim"], c["seqlen"], c["dstate"]
    lanes, nper, tl, dpt, nblk = c["lanes"], c["nper"], c["tl"], c["dpt"], c["nblk"]
    n_chunks = max(1, -(-seqlen // tl))
    _check(tuple(x.shape) == (batch, dim, n_chunks, dstate) and x.dtype == torch.float32,
           "x must hold a checkpoint every tile (forward with chunk_len = tile length)")
    _check(dout.shape == u.shape and dout.dtype == u.dtype, "bad dout")
    for t, name in ((du, "du"), (ddelta, "ddelta")):
        _check(t.shape == u.shape and t.dtype == u.dtype, f"bad {name}")
    f32 = torch.float32
    _check(tuple(dA_part.shape) == (batch, dim, dstate) and dA_part.dtype == f32 and dA_part.is_contiguous(), "bad dA_part")
    for t, var, name in ((dB_part, c["var_B"], "dB_part"), (dC_part, c["var_C"], "dC_part")):
        shape = (batch, nblk, dstate, seqlen) if var else (batch, dim, dstate)
        _check(tuple(t.shape) == shape and t.dtype == f32 and t.is_contiguous(), f"bad {name}")
    if D is not None:
        _check(dD_part is not None and tuple(dD_part.shape) == (batch, dim) and dD_part.is_contiguous(), "bad dD_part")
    if delta_bias is not None:
        _check(ddb_part is not None and tuple(ddb_part.shape) == (batch, dim) and ddb_part.is_contiguous(), "bad ddb_part")
    if z is not None:
        _check(out is not None and out.shape == u.shape and out.dtype == u.dtype, "out is needed with z")
        _check(dz is not None and dz.shape == u.shape and dz.dtype == u.dtype, "bad dz")
        p.out_b, p.out_d, p.out_l = out.stride()
        p.dz_b, p.dz_d, p.dz_l = dz.stride()
    p.x_b, p.x_d, p.x_c, p.x_n = x.stride()
    p.chunk_len, p.n_chunks = tl, n_chunks
    p.dout_b, p.dout_d, p.dout_l = dout.stride()
    p.du_b, p.du_d, p.du_l = du.stride()
    p.ddelta_b, p.ddelta_d, p.ddelta_l = ddelta.stride()
    if batch == 0 or dim == 0 or seqlen == 0:
        return
    npad = lanes * nper
    nthreads = dpt * lanes
    S = max(1, nthreads // 32)
    smem = 2 * npad * (tl + 1) + 6 * dpt * tl + S * npad * tl
    bufs = _bufs(_ptr(u, None), _ptr(delta, None), _ptr(A, None), _ptr(B, None), _ptr(C, None),
                 _ptr(D, A), _ptr(z, u), _ptr(delta_bias, A), _ptr(dout, None), _ptr(x, None),
                 _ptr(out, u), _ptr(du, None), _ptr(ddelta, None), _ptr(dA_part, None),
                 _ptr(dB_part, None), _ptr(dC_part, None), _ptr(dD_part, dA_part), _ptr(dz, du),
                 _ptr(ddb_part, dA_part))
    flags = _flags(D is not None, z is not None, delta_bias is not None, delta_softplus,
                   c["var_B"], c["var_C"], False)
    _call(_L().ss_bwd, _CODES[u.dtype], _CODES[B.dtype], nper, flags, bufs, ctypes.byref(p),
          nblk, batch, nthreads, smem)


def selective_state_update(state, x, dt, A, B, C, D, z, dt_bias, dt_softplus, state_batch_indices, out):
    _check(state.dim() == 4 and x.dim() == 3, "state must be (batch, nheads, dim, dstate), x (batch, nheads, dim)")
    _, nheads, dim, dstate = state.shape
    batch = x.shape[0]
    _check(tuple(x.shape) == (batch, nheads, dim) and x.dtype in _CODES, "bad x")
    _check(state.dtype in _CODES, "state must be fp32, fp16 or bf16")
    _check(dt.shape == x.shape and dt.dtype == x.dtype, "dt must match x")
    _check(tuple(A.shape) == (nheads, dim, dstate) and A.dtype == torch.float32, "bad A")
    ngroups = B.shape[1]
    _check(B.dim() == 3 and tuple(B.shape) == (batch, ngroups, dstate) and B.dtype == torch.float32, "bad B")
    _check(C.shape == B.shape and C.dtype == torch.float32, "bad C")
    _check(nheads % ngroups == 0, "nheads must be divisible by ngroups")
    _check(1 <= dstate <= 256, "dstate must be between 1 and 256")
    if D is not None:
        _check(tuple(D.shape) == (nheads, dim) and D.dtype == torch.float32, "bad D")
    if z is not None:
        _check(z.shape == x.shape and z.dtype == x.dtype, "z must match x")
    if dt_bias is not None:
        _check(tuple(dt_bias.shape) == (nheads, dim) and dt_bias.dtype == torch.float32, "bad dt_bias")
    if state_batch_indices is not None:
        _check(tuple(state_batch_indices.shape) == (batch,) and state_batch_indices.dtype == torch.int32
               and state_batch_indices.is_contiguous(), "state_batch_indices must be int32 (batch,)")
    else:
        _check(state.shape[0] >= batch, "state has fewer rows than the batch")
    _check(out.shape == x.shape and out.dtype == x.dtype, "bad out")
    lanes = min(32, max(4, _next_pow2(dstate)))
    nper = _next_pow2(-(-dstate // lanes))
    p = StateUpdateParams()
    p.batch, p.nheads, p.dim, p.dstate, p.ngroups = batch, nheads, dim, dstate, ngroups
    p.heads_per_group = nheads // ngroups
    p.lanes, p.lanes_log2 = lanes, lanes.bit_length() - 1
    p.total_groups = batch * nheads * dim
    p.s_b, p.s_h, p.s_d, p.s_n = state.stride()
    p.x_b, p.x_h, p.x_d = x.stride()
    p.dt_b, p.dt_h, p.dt_d = dt.stride()
    p.A_h, p.A_d, p.A_n = A.stride()
    p.B_b, p.B_g, p.B_n = B.stride()
    p.C_b, p.C_g, p.C_n = C.stride()
    if D is not None:
        p.D_h, p.D_d = D.stride()
    if z is not None:
        p.z_b, p.z_h, p.z_d = z.stride()
    if dt_bias is not None:
        p.dtb_h, p.dtb_d = dt_bias.stride()
    p.out_b, p.out_h, p.out_d = out.stride()
    if p.total_groups == 0:
        return
    _check(p.total_groups * lanes < 2**32, "too many channels for one dispatch")
    tg = 128
    ntg = -(-(p.total_groups * lanes) // tg)
    bufs = _bufs(_ptr(state, None), _ptr(x, None), _ptr(dt, None), _ptr(A, None), _ptr(B, None),
                 _ptr(C, None), _ptr(D, A), _ptr(z, x), _ptr(dt_bias, A), _ptr(state_batch_indices, A),
                 _ptr(out, None))
    flags = _flags(D is not None, z is not None, dt_bias is not None, dt_softplus, False, False,
                   state_batch_indices is not None)
    _call(_L().ss_update, _CODES[x.dtype], _CODES[state.dtype], nper, flags, bufs, ctypes.byref(p),
          ntg, tg)


def load():
    """The torch-ext package with its ops running the kernels on the CPU."""
    build()
    pkg_src = ROOT / "torch-ext" / "selective_scan"
    # One copy per process, so several test processes can run side by side.
    pkg = BUILD / f"pkg_{os.getpid()}" / "selective_scan"
    if pkg.exists():
        shutil.rmtree(pkg)
    shutil.copytree(pkg_src, pkg, ignore=shutil.ignore_patterns("__pycache__"))
    (pkg / "_ops.py").write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(ROOT / 'dev')!r})\n"
        "import cpu_ops as ops\n\n"
        "def add_op_namespace_prefix(op_name: str) -> str:\n"
        "    return 'selective_scan_cpu::' + op_name\n"
    )
    spec = importlib.util.spec_from_file_location(
        "selective_scan", pkg / "__init__.py", submodule_search_locations=[str(pkg)]
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["selective_scan"] = mod
    spec.loader.exec_module(mod)
    return mod
