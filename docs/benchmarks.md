# Benchmarks

Measured on an M4 with 16 GB, macOS 27.2, torch 2.16, transformers 5.27.1. The raw data is in
[`bench/`](https://github.com/yhna940/selective-scan-metal/tree/main/bench).

## End to end: mamba-130m

transformers' `MambaForCausalLM` with the `state-spaces/mamba-130m-hf` weights (`dev/e2e_mamba.py`). Three
variants, each in a fresh copy of the model:

- **PyTorch**: transformers as it runs on a Mac today (PyTorch scan loop, `F.conv1d`)
- **scan**: this kernel (`mamba_inner_fn` for training, `selective_scan_fn` for prefill,
  `selective_state_update` for decode), convolution still `F.conv1d`
- **scan + conv**: also [causal-conv1d-metal](https://yhna940.github.io/causal-conv1d-metal/)

Training step is forward and backward with the loss on random tokens. MPS memory was capped at the recommended
11.8 GB (`PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0`) so that no run swaps. Times are means of 5 runs after 2 warm-up
runs.

### fp32, 2048 tokens

| | 4x512 | 2x1024 | 1x2048 |
|---|---|---|---|
| Training step, PyTorch | out of memory | out of memory | out of memory |
| Training step, scan | 1.053 s | 1.069 s | 1.045 s |
| Training step, scan + conv | 0.989 s | 1.002 s | 0.978 s |
| Prefill, PyTorch | 1.041 s | 1.363 s | 1.917 s |
| Prefill, scan | 0.284 s (3.7x) | 0.289 s (4.7x) | 0.291 s (6.6x) |
| Prefill, scan + conv | 0.272 s (3.8x) | 0.278 s (4.9x) | 0.282 s (6.8x) |

Greedy decoding of 64 tokens: 138.5 tokens/s with PyTorch, 152.5 with the scan (1.10x), 157.5 with scan + conv
(1.14x). All three generate the same tokens. Prefill logits differ from PyTorch by at most 0.18, for logits up to
about 86 in magnitude.

### fp32, shapes where PyTorch training fits

2 runs after 2 warm-up runs.

| | 1x256 | 1x512 | 2x512 |
|---|---|---|---|
| Training step, PyTorch | 12.67 s | 49.22 s | out of memory |
| Training step, scan | 0.148 s (85x) | 0.275 s (179x) | 0.544 s |
| Training step, scan + conv | 0.138 s (92x) | 0.256 s (192x) | 0.508 s |
| Prefill, PyTorch | 0.230 s | 0.442 s | 0.672 s |
| Prefill, scan + conv | 0.048 s (4.8x) | 0.081 s (5.4x) | 0.153 s (4.4x) |

The loss matches PyTorch to 4e-6 and the gradient norm to a relative 2e-6.

### bf16, 2048 tokens

| | 4x512 | 2x1024 | 1x2048 |
|---|---|---|---|
| Training step, PyTorch | out of memory | out of memory | out of memory |
| Training step, scan + conv | 0.913 s | 0.923 s | 0.917 s |
| Prefill, PyTorch | 1.124 s | 1.418 s | 2.003 s |
| Prefill, scan + conv | 0.251 s (4.5x) | 0.254 s (5.6x) | 0.257 s (7.8x) |

Decoding: 173 tokens/s with PyTorch, 250 with scan + conv (1.44x).

In bf16 the kernels and PyTorch disagree by up to 88 in the logits, and greedy decoding picks different tokens.
That is bf16, not the kernel: against the fp32 model on a 512-token prefill, the PyTorch bf16 model is off by up
to 71 (mean 1.89, argmax agrees on 72% of positions) and the kernel's by up to 72 (mean 1.61, 71%). Both are
equally far from fp32; this model needs fp32 for exact results.

## Micro benchmarks

mamba-130m's shape: dim 1536, dstate 16, with D, z, delta_bias and softplus, and B and C as transposed views of
one `(batch, seqlen, 2 * dstate)` tensor as transformers passes them. The baseline is the PyTorch reference loop,
the same math as transformers' fallback. Times in ms; speedups for the three input dtypes.

### Forward

| Shape | fp32 kernel | fp32 PyTorch | fp32 | fp16 | bf16 |
|---|---|---|---|---|---|
| 1x128 | 0.33 | 5.40 | 16x | 15x | 16x |
| 1x512 | 0.61 | 17.6 | 29x | 28x | 28x |
| 1x1024 | 1.17 | 34.4 | 29x | 30x | 32x |
| 1x2048 | 2.31 | 71.5 | 31x | 32x | 31x |
| 4x128 | 0.56 | 8.96 | 16x | 15x | 15x |
| 4x512 | 2.11 | 34.1 | 16x | 17x | 16x |
| 4x1024 | 4.17 | 69.7 | 17x | 17x | 17x |
| 4x2048 | 8.26 | 166.5 | 20x | 20x | 20x |
| 8x128 | 1.08 | 14.8 | 14x | 14x | 13x |
| 8x512 | 4.11 | 60.3 | 15x | 15x | 15x |
| 8x1024 | 8.12 | 125.4 | 15x | 16x | 16x |
| 8x2048 | 16.2 | 316.2 | 19x | 19x | 19x |

### Forward and backward

| Shape | fp32 kernel | fp32 PyTorch | fp32 | fp16 | bf16 |
|---|---|---|---|---|---|
| 1x128 | 1.70 | 164.1 | 97x | 109x | 86x |
| 1x512 | 3.83 | 2,084.4 | 545x | 630x | 589x |
| 1x1024 | 7.49 | 8,114.2 | 1,084x | 1,112x | 1,120x |
| 1x2048 | 15.0 | 32,675.3 | 2,185x | 2,250x | 2,245x |
| 4x128 | 3.58 | 555.5 | 155x | 159x | 158x |
| 4x512 | 14.0 | 8,231.2 | 588x | 598x | 593x |
| 4x1024 | 27.9 | 32,214.8 | 1,153x | 1,191x | 1,188x |
| 4x2048 | 55.7 | 129,813.4 | 2,332x | 2,400x | 2,382x |
| 8x128 | 7.04 | 1,057.6 | 150x | 158x | 156x |
| 8x512 | 27.6 | 16,224.6 | 587x | 603x | 601x |
| 8x1024 | 55.2 | 65,273.5 | 1,183x | 1,218x | 1,206x |
| 8x2048 | 110.8 | 270,936.9 | 2,446x | 2,503x | 2,490x |

The PyTorch backward grows with the square of the sequence length (see [Profiling](profiling.md)), so these
ratios say more about the baseline than about the kernel. It was timed once per shape.

### Decode step

`selective_state_update` for one token.

| Batch | fp32 kernel | fp32 PyTorch | fp32 | fp16 | bf16 |
|---|---|---|---|---|---|
| 1 | 23 µs | 79 µs | 3.44x | 3.62x | 3.61x |
| 8 | 76 µs | 92 µs | 1.21x | 1.35x | 1.35x |
| 32 | 257 µs | 475 µs | 1.84x | 1.91x | 1.9x |
