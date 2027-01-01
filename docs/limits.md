# Limits

## Known test failures

`tests/test_selective_scan.py` and `tests/test_selective_state_update.py` are the upstream test files with only
the imports and device changed. On MPS, 8 of their cases fail `allclose` against the fp32 PyTorch reference (6 on
torch 2.10, where the random inputs differ). In each of them the kernel is at least as close to an fp64 reference
as the fp32 reference is:

- `test_mamba_inner_fn` (4 cases): random unscaled weights give outputs up to about 1e8. The few failing elements
  are near-zero results of large cancellations, where the fp32 reference itself is off by more than the test's
  tolerance. `tests/test_extra.py::test_mamba_inner_fn_vs_fp64` checks this case against fp64 instead.
- `test_selective_state_update*` (4 cases, dstate 64 in fp16 / bf16): the reference computes the output from the
  state after rounding it to fp16 or bf16. The kernel, like the upstream Triton kernel, uses the fp32 state.
  `test_state_update_triton_math` checks against the Triton math.

## Not supported

- Complex `A`
- `checkpoint_lvl` in `mamba_inner_fn`: accepted and ignored, since autograd saves what it needs
- dstate above 256
- Sequences of 2^31 steps or more
- Mamba-2 (`mamba_chunk_scan_combined` and the SSD kernels)
- Devices other than `mps`

## Memory

With gradients, the forward pass saves a fp32 checkpoint of the state every 32 steps (at dstate 16): `batch * dim *
seqlen * dstate / 32 * 4` bytes, the size of one bf16 activation at dstate 16. It is freed after the backward pass.

## Decode gains are small

`generate` spends most of its time outside the scan: the projections, the convolution update, sampling and the
Python overhead of 24 layers. The decode kernel is 1.2 to 3.6 times faster than the PyTorch step, but decoding
overall gets 1.1 to 1.4 times faster.

## bf16 models

mamba-130m in bf16 is far from its fp32 results with or without this kernel (see
[Benchmarks](benchmarks.md#bf16-2048-tokens)). The kernel computes in fp32, but the rest of the model does not.

## Needs trust_remote_code

`kernels` loads without extra flags only from publishers that the Hub marks as trusted, such as
`kernels-community`. This repository is not one, so pass `trust_remote_code=True`, or a list with its name.

## Only one machine measured

All tests and benchmarks ran on a single M4 with 16 GB, and the end-to-end numbers only with torch 2.16.
