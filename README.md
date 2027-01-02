# selective-scan-metal

The Mamba selective scan from [state-spaces/mamba](https://github.com/state-spaces/mamba) (Tri Dao, Albert Gu)
for Apple silicon (PyTorch MPS): forward, backward and decode kernels with the `mamba_ssm` Python API. Together
with [causal-conv1d-metal](https://github.com/yhna940/causal-conv1d-metal) it makes Mamba training and inference
practical on a Mac.

## Install and use

```bash
pip install torch kernels einops
```

```python
import torch
from kernels import get_kernel

# trust_remote_code: yhna is not a trusted kernel publisher on the Hub.
ss = get_kernel("yhna/selective-scan-metal", version=0, trust_remote_code=True)

b, d, n, L = 2, 1536, 16, 1024
u = torch.randn(b, d, L, device="mps", dtype=torch.bfloat16)
delta = torch.rand(b, d, L, device="mps", dtype=torch.bfloat16)
A = -torch.rand(d, n, device="mps")
B = torch.randn(b, n, L, device="mps", dtype=torch.bfloat16)
C = torch.randn(b, n, L, device="mps", dtype=torch.bfloat16)
out = ss.selective_scan_fn(u, delta, A, B, C, D=torch.randn(d, device="mps"), delta_softplus=True)
```

Needs macOS 26 or later. Use in a transformers Mamba model, and building from source:
**[yhna940.github.io/selective-scan-metal](https://yhna940.github.io/selective-scan-metal/)**

## Numbers

mamba-130m (transformers, real weights), M4 16 GB, torch 2.16, fp32, with causal-conv1d-metal:

| | PyTorch on MPS | With the kernels |
|---|---|---|
| Training step, 2048 tokens | out of memory | 0.98 s |
| Training step, 1x512 | 49.2 s | 0.26 s (192x) |
| Prefill, 1x2048 | 1.92 s | 0.28 s (6.8x) |
| Greedy decode | 138 tokens/s | 158 tokens/s, same tokens |

The scan alone is 14 to 32 times faster than the PyTorch loop in the forward pass.
[All benchmarks](https://yhna940.github.io/selective-scan-metal/benchmarks/).

Part of a set of Mac kernels for models that transformers runs with CUDA-only kernels:
[gated-delta-metal](https://github.com/yhna940/gated-delta-metal),
[rmsnormgated-metal](https://github.com/yhna940/rmsnormgated-metal),
[causal-conv1d-metal](https://github.com/yhna940/causal-conv1d-metal),
[mamba2-scan-metal](https://github.com/yhna940/mamba2-scan-metal),
[rmsnorm-metal](https://github.com/yhna940/rmsnorm-metal),
[rotary-metal](https://github.com/yhna940/rotary-metal),
[flash-attn-metal](https://github.com/yhna940/flash-attn-metal).

## License

Apache-2.0, same as upstream mamba (see `LICENSE` and `AUTHORS`). The Python interface, references and tests are
adapted from `state-spaces/mamba`.
