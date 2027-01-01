# Version history

## v0

First version.

- Forward, backward and decode Metal kernels for fp32, fp16 and bf16
- `selective_scan_fn`, `mamba_inner_fn` / `falcon_mamba_inner_fn`, `selective_state_update`, the PyTorch
  references, and `use_causal_conv1d`
- Grouped and constant B / C, dstate up to 256, deterministic backward pass
