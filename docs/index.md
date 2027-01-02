# selective-scan-metal

The Mamba selective scan from [state-spaces/mamba](https://github.com/state-spaces/mamba) (Tri Dao, Albert Gu),
ported to Apple silicon. It runs on PyTorch's MPS stream and has the same Python API as `mamba_ssm` and
[kernels-community/mamba-ssm](https://huggingface.co/kernels-community/mamba-ssm) for the Mamba-1 functions that
transformers calls.

On a Mac without it, transformers runs the scan as a PyTorch loop over the sequence. That loop is slow, and its
backward pass keeps every step's state: a 2048-token training step of mamba-130m does not fit in 16 GB. With this
kernel and [causal-conv1d-metal](https://yhna940.github.io/causal-conv1d-metal/) the same step takes about one
second.

- Forward, backward and single-step decode kernels
- u, delta and z in fp32, fp16 or bf16; all math in fp32
- B and C time-varying (any strides, including the transposed views transformers passes) or constant;
  grouped B / C; dstate 1 to 256
- Deterministic backward pass

| mamba-130m, M4, fp32 | PyTorch | This kernel + causal-conv1d-metal |
|---|---|---|
| Training step, 2048 tokens | out of memory | 0.98 s |
| Training step, 1x512 | 49.2 s | 0.26 s (192x) |
| Prefill, 1x2048 | 1.92 s | 0.28 s (6.8x) |
| Greedy decode | 138 tokens/s | 158 tokens/s |

## Mamba on a Mac

Mamba blocks need two kernels: this scan and the depthwise causal convolution in front of it. Both are published
as a pair:

| | Replaces in transformers | Docs |
|---|---|---|
| `yhna/selective-scan-metal` | `mamba_inner_fn`, `selective_scan_fn`, `selective_state_update` | this site |
| `yhna/causal-conv1d-metal` | `causal_conv1d_fn`, `causal_conv1d_update` | [causal-conv1d-metal](https://yhna940.github.io/causal-conv1d-metal/) |

## The Mac kernel set

Each of these replaces one CUDA-only kernel that transformers loads from the Hub, or a layer it runs as PyTorch ops:

| Kernel | Replaces | Models |
|---|---|---|
| [selective-scan-metal](https://yhna940.github.io/selective-scan-metal/) | mamba_ssm `selective_scan_fn`, `mamba_inner_fn` | Mamba |
| [gated-delta-metal](https://yhna940.github.io/gated-delta-metal/) | fla `chunk_gated_delta_rule`, `fused_recurrent_gated_delta_rule` | Qwen3.5, Qwen3-Next |
| [rmsnormgated-metal](https://yhna940.github.io/rmsnormgated-metal/) | fla `FusedRMSNormGated`, Mamba2's gated norm | Qwen3.5, Qwen3-Next, Mamba2 |
| [causal-conv1d-metal](https://yhna940.github.io/causal-conv1d-metal/) | `causal_conv1d_fn`, `causal_conv1d_update` | Mamba, Mamba2, Qwen3.5 |
| [mamba2-scan-metal](https://yhna940.github.io/mamba2-scan-metal/) | mamba_ssm `mamba_chunk_scan_combined`, `selective_state_update` | Mamba2 |
| [rmsnorm-metal](https://yhna940.github.io/rmsnorm-metal/) | RMSNorm layers | Llama, Qwen3, ... |
| [rotary-metal](https://yhna940.github.io/rotary-metal/) | rotary embedding | Llama, Qwen3, ... |
| [flash-attn-metal](https://yhna940.github.io/flash-attn-metal/) | flash-attn `flash_attn_func`, `flash_attn_varlen_func` (training) | Llama, Qwen3, Mistral, ... |

## Install

```bash
pip install torch kernels einops
```

See the [support matrix](support.md) for the macOS and torch versions.

## Call the functions

```python
import torch
from kernels import get_kernel

ss = get_kernel("yhna/selective-scan-metal", version=0, trust_remote_code=True)

b, d, n, L = 2, 1536, 16, 1024
u = torch.randn(b, d, L, device="mps", dtype=torch.bfloat16)
delta = torch.rand(b, d, L, device="mps", dtype=torch.bfloat16)
A = -torch.rand(d, n, device="mps")
B = torch.randn(b, n, L, device="mps", dtype=torch.bfloat16)
C = torch.randn(b, n, L, device="mps", dtype=torch.bfloat16)
D = torch.randn(d, device="mps")

out = ss.selective_scan_fn(u, delta, A, B, C, D, delta_softplus=True)
```

`trust_remote_code=True` is needed because `yhna` is not a trusted kernel publisher on the Hub.

## Use it in a transformers Mamba model

transformers' Mamba code calls module-level functions for the scan, the fused training path, decode and the
convolution. Pointing them at the two kernels is enough:

```python
import transformers.models.mamba.modeling_mamba as mm
from kernels import get_kernel

ss = get_kernel("yhna/selective-scan-metal", version=0, trust_remote_code=True)
cc = get_kernel("yhna/causal-conv1d-metal", version=0, trust_remote_code=True)


def scan(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False,
         return_last_state=False, **kwargs):
    return ss.selective_scan_fn(u, delta, A, B, C, D, z, delta_bias, delta_softplus, return_last_state)


def update(state, x, dt, A, B, C, D=None, dt_bias=None, dt_softplus=False, z=None, **kwargs):
    return ss.selective_state_update(state, x, dt, A, B, C, D=D, z=z, dt_bias=dt_bias,
                                     dt_softplus=dt_softplus)


def conv(x, weight, bias=None, activation=None, **kwargs):
    return cc.causal_conv1d_fn(x, weight, bias, activation=activation)


def conv_update(x, conv_state, weight, bias=None, activation=None, **kwargs):
    return cc.causal_conv1d_update(x, conv_state, weight, bias, activation=activation)


mm.mamba_selective_scan = scan
mm.mamba_inner_fn = ss.mamba_inner_fn
mm.mamba_selective_state_update = update
mm.causal_conv1d_fn = conv
mm.causal_conv1d_update = conv_update
ss.use_causal_conv1d(cc)  # mamba_inner_fn's convolution
```

Do this before running the model. `model.train()` uses `mamba_inner_fn`; inference uses the scan, and
`generate` uses the decode functions.

## API

| Name | Description |
|---|---|
| `selective_scan_fn(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False, return_last_state=False)` | The scan, differentiable in every tensor input. |
| `mamba_inner_fn(xz, conv1d_weight, conv1d_bias, x_proj_weight, delta_proj_weight, out_proj_weight, out_proj_bias, A, B=None, C=None, D=None, delta_bias=None, B_proj_bias=None, C_proj_bias=None, delta_softplus=True, ...)` | The training path of a Mamba block: convolution, projections and the scan, differentiated by autograd. `falcon_mamba_inner_fn` is the same function. |
| `selective_state_update(state, x, dt, A, B, C, D=None, z=None, dt_bias=None, dt_softplus=False, state_batch_indices=None)` | One decode step; updates `state` in place. Supports heads and groups, and negative (padding) state indices. |
| `use_causal_conv1d(module)` | Makes `mamba_inner_fn` use a causal-conv1d kernel instead of `F.conv1d`. |
| `selective_scan_ref`, `mamba_inner_ref`, `selective_state_update_ref` | The pure PyTorch references. |

## Build from source

```bash
pip install torch pytest einops numpy
python dev/build_local.py                          # JIT build + smoke test
python -m pytest -q tests                          # upstream tests + extra checks on MPS
SS_FULL=1 python -m pytest -q tests/test_extra.py  # the full upstream parameter grid
python benchmarks/bench_mps.py --full --json bench.json
python dev/e2e_mamba.py --conv1d-dir ../causal-conv1d-metal --json e2e.json
```

Release builds come from `kernel-builder build --variant torch216-metal-aarch64-darwin .`, and
`SELECTIVE_SCAN_BACKEND=local python -m pytest -q tests` tests an existing `./build`.

Without a Mac, `SELECTIVE_SCAN_BACKEND=cpu python -m pytest -q tests` runs the same tests with the Metal kernel
source compiled as C++ against `dev/msl_shim`, one fiber per GPU thread. It runs the real kernel code, but not the
Metal compiler or the GPU, and not the Objective-C++ host code: see [Profiling](profiling.md#a-bug-the-cpu-backend-could-not-see).
