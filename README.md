---
license: apache-2.0
tags:
  - kernel
  - metal
---

## selective-scan (Metal)

Apple Metal (MPS) port of the Mamba selective scan from
[state-spaces/mamba](https://github.com/state-spaces/mamba) (Tri Dao, Albert Gu). On a Mac,
transformers' Mamba otherwise runs the scan as a PyTorch loop over the sequence, which is most of
the training step.

Same Python API as `mamba_ssm` / [kernels-community/mamba-ssm](https://huggingface.co/kernels-community/mamba-ssm)
for the Mamba-1 functions that transformers calls:

- `selective_scan_fn(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False, return_last_state=False)`, with a backward kernel
- `mamba_inner_fn(...)` (the fused training path of a Mamba block; here conv1d + projections + `selective_scan_fn`, differentiated by autograd, `checkpoint_lvl` ignored); `falcon_mamba_inner_fn` is the same function
- `selective_state_update(state, x, dt, A, B, C, D=None, z=None, dt_bias=None, dt_softplus=False, state_batch_indices=None)` for decode, with heads / groups and negative (padding) state indices
- references: `selective_scan_ref`, `mamba_inner_ref`, `selective_state_update_ref`

Supported: u / delta / z in fp32, fp16 or bf16; B and C time-varying `(batch, [groups,] dstate, seqlen)`
(any strides, e.g. the transposed views transformers passes) or constant `(dim, dstate)`; D,
z, delta_bias, softplus each optional; dstate 1 to 256. All math is fp32. The backward pass is
deterministic (partial sums reduced in a fixed order). Not supported: complex A.

`use_causal_conv1d(module)` makes `mamba_inner_fn` use a causal-conv1d kernel (e.g. the Metal
one) instead of `F.conv1d`.

## How it works

A run of G lanes (G = next power of two of dstate, 4 to 32) owns one (batch, channel); each lane
keeps dstate / G states in registers and the output sum over the state is a SIMD shuffle
reduction. A threadgroup holds up to 128 / G channels of one batch row and one B/C group, so B
and C are loaded into threadgroup memory once per time tile and shared by all channels. The
forward writes the state at the end of every tile when gradients are needed; the backward
recomputes each tile's states from that checkpoint and runs the adjoint recurrence backwards.

## Usage

```python
import torch
from kernels import get_kernel

ss = get_kernel("yhna/selective-scan-metal", version=0, trust_remote_code=True)

b, d, n, L = 2, 1536, 16, 1024
u = torch.randn(b, d, L, device="mps", dtype=torch.bfloat16)
delta = torch.randn(b, d, L, device="mps", dtype=torch.bfloat16)
A = -torch.rand(d, n, device="mps")
B = torch.randn(b, n, L, device="mps", dtype=torch.bfloat16)
C = torch.randn(b, n, L, device="mps", dtype=torch.bfloat16)
out = ss.selective_scan_fn(u, delta, A, B, C, D=torch.randn(d, device="mps"), delta_softplus=True)
```

## Development

Local build from a checkout, without Nix or the Metal toolchain (macOS on Apple silicon, PyTorch with
MPS, Xcode command line tools):

```bash
pip install torch pytest einops numpy
python dev/build_local.py                          # JIT build + smoke test
python -m pytest -q tests                          # upstream tests + extra checks on MPS
SS_FULL=1 python -m pytest -q tests/test_extra.py  # the full upstream parameter grid
python benchmarks/bench_mps.py --json bench.json   # kernel vs the PyTorch path
python dev/e2e_mamba.py --conv1d-dir ../causal-conv1d-metal --json e2e.json  # mamba-130m
```

Without a Mac, `SELECTIVE_SCAN_BACKEND=cpu python -m pytest -q tests` runs the same tests with the
kernels executed on the CPU: `dev/cpu_ops.py` compiles `selective_scan.metal` as C++ against
`dev/msl_shim` (threadgroup barriers and SIMD shuffles emulated with one fiber per GPU thread) and
does the host-side work of `selective_scan_metal.mm`. It runs the real kernel code, but not the
Metal compiler or GPU. `dev/check_msl_linux.sh` is the quicker syntax-only check.

Hub build: `kernel-builder build` (needs Nix, Xcode 26 and the Metal toolchain, see the
[kernels docs](https://huggingface.co/docs/kernels)); then
`SELECTIVE_SCAN_BACKEND=local python -m pytest -q tests`.

### About the upstream tests

`tests/test_selective_scan.py` and `tests/test_selective_state_update.py` are the upstream files
with only the imports and device changed. On the CPU backend, 8 of their cases fail `allclose`
against the fp32 reference while the kernel is at least as close to an fp64 reference as the fp32
reference is:

- `test_mamba_inner_fn` (4 real-A cases): random unscaled weights give outputs up to ~1e8; the few
  failing elements are near-zero results of large cancellations where the fp32 reference itself
  is off by more than the test's atol. `tests/test_extra.py::test_mamba_inner_fn_vs_fp64` checks
  this case against fp64 instead, and `test_mamba_inner_fn_grads_small` with sane scales.
- `test_selective_state_update*` (4 cases, dstate 64 in fp16 / bf16): the reference computes the
  output from the state after rounding it to fp16 / bf16; the kernel, like the upstream Triton
  kernel, uses the fp32 state. `test_state_update_triton_math` checks against the Triton math.

## License

Apache-2.0, same as upstream mamba. The Python interface, references and tests are adapted from
`state-spaces/mamba`.
