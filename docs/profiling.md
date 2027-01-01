# Profiling and bottlenecks

## Why the PyTorch path is so slow

The PyTorch scan in transformers, like the reference in this repository, computes `exp(dt * A)` and `dt * B * u`
for the whole sequence as `(batch, dim, seqlen, dstate)` tensors, then loops over the sequence:

```python
for i in range(seqlen):
    h = deltaA[:, :, i] * h + deltaB_u[:, :, i]
    ys.append(h @ C[:, i])
```

The forward launches a few small kernels per step, which already makes it 14 to 32 times slower than this kernel.
The backward is worse. Autograd saves every step's state, and the backward of each `deltaA[:, :, i]` slice writes
a gradient the size of the whole `deltaA` tensor. The time grows with the square of the sequence length: 2 s for
one layer at 1x512, 33 s at 1x2048, and 270 s at 8x2048. For mamba-130m, a training step of 2048 tokens needs more
than the 11.8 GB that MPS allows on a 16 GB Mac.

## Where the time goes in the kernel

**The forward is bound by `exp`.** At 8x2048 (dim 1536, dstate 16) the forward takes 16.2 ms in fp32, fp16 and bf16
alike. Halving the bytes does not make it faster, so memory traffic is not the limit. Each of the
400 million state updates needs one `exp`, and the fp32 math is the same for every input dtype.

**The backward costs about 6 forward passes.** It recomputes the forward states from the checkpoints and runs the
adjoint recurrence, with one more `exp` per state and the reductions for dB and dC.

**Decode is launch-bound.** One step for batch 1 takes 20 to 23 µs against 72 to 79 µs for the PyTorch version. At batch 8 the
gap is smaller (1.2 to 1.35 times).

**In the model.** With both kernels, a 2048-token training step of mamba-130m takes about 1 s, and the scan
backward and forward are about a third of it (24 layers at roughly 14 ms). The rest is the projections, the
normalization and the loss.

## A bug the CPU backend could not see

The kernels were written and tested first without a Mac: `dev/cpu_ops.py` compiles the Metal source as C++ and
runs it on the CPU, and the whole test grid passed that way. On a real M4, the first build compiled and ran but
the smoke test was off by 95.

Narrowing it down showed that results were right without `D` and `z` and wrong with either. Inside the kernel
`D` always read as 0, and `out_z` was never written. The host code bound every optional input with

```cpp
bind(enc, D_, A, 5);   // D_ is a std::optional<at::Tensor>
```

Because one argument is a `std::optional`, argument-dependent lookup also finds `std::bind`. It is a template, so
it matches all arguments exactly, while our overload needs a conversion from `int` to `NSUInteger` for the
index. `std::bind` wins, the call builds a bind object and throws it away, and the buffer is never bound. D,
delta_bias, z, out_z and the optional gradient buffers were all affected. The only sign at build time is a compiler warning about a discarded
`nodiscard` result, easy to miss in the build log.

The CPU backend does the host-side work in Python, so it never ran this code. Renaming the function to `bind_buf`
fixed it. [causal-conv1d-metal](https://yhna940.github.io/causal-conv1d-metal/) had the same bug, found the same
way.
