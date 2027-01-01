# Support matrix

| | Supported |
|---|---|
| Device | Apple silicon GPU through PyTorch `mps` |
| macOS | 26 or later, which `kernels` requires for Metal. Tested on 27.2. |
| dtypes | u, delta, z, out: fp32, fp16 or bf16. B and C: the input dtype or fp32. A, D, delta_bias: fp32 (converted if needed). |
| dstate | 1 to 256. Benchmarked at 16 (Mamba-1 models). |
| B and C | Time-varying `(batch, [groups,] dstate, seqlen)` with any strides, or constant `(dim, dstate)` |
| Python dependency | `einops` |

## torch versions

| torch | Release build | Test suite (769 tests) | Full parameter grid (6762 cases) | Benchmarks |
|---|---|---|---|---|
| 2.16 | yes | 757 pass, 8 known failures | pass | yes |
| 2.15 | yes | 757 pass, 8 known failures | not run | no |
| 2.11 to 2.14 | not built | not run | not run | no |
| 2.10 | yes | 759 pass, 6 known failures | not run | no |

The known failures are upstream test cases where the fp32 PyTorch reference, not the kernel, is the less accurate
side; see [Limits](limits.md#known-test-failures). Which of them fail depends on the random inputs, which differ
between torch versions. 4 tests are skipped upstream. The test suite ran against both the release build and the
source build for each of the three versions. Python was 3.14 for torch 2.16 and 3.13 for the others.

## Chips

| Chip | Tested |
|---|---|
| M4, 16 GB | yes |
| Everything else | no |
