---
library_name: kernels
license: apache-2.0
tags:
  - kernel
  - metal
  - mamba
---

# selective-scan-metal

The Mamba selective scan from [state-spaces/mamba](https://github.com/state-spaces/mamba) (Tri Dao, Albert Gu)
for Apple silicon (PyTorch MPS): forward, backward and decode kernels with the `mamba_ssm` Python API, as used by
transformers' Mamba models. Pair it with
[yhna/causal-conv1d-metal](https://huggingface.co/kernels/yhna/causal-conv1d-metal).

## How to use

```python
# pip install -U kernels einops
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

Builds are available for torch 2.10, 2.15 and 2.16, and need macOS 26 or later.

On mamba-130m (M4, fp32) with causal-conv1d-metal: a 2048-token training step that runs out of memory with
PyTorch takes 0.98 s, a 1x512 step is 192 times faster, and prefill is 4 to 7 times faster.

## Available functions

- `selective_scan_fn`
- `mamba_inner_fn`, `falcon_mamba_inner_fn`
- `selective_state_update`
- `selective_scan_ref`, `mamba_inner_ref`, `selective_state_update_ref`
- `use_causal_conv1d`

## Links

- [Documentation and benchmarks](https://yhna940.github.io/selective-scan-metal/)
- [Source](https://github.com/yhna940/selective-scan-metal)

Apache-2.0, adapted from state-spaces/mamba.
