# Design

## The recurrence

For each batch row `b`, channel `d` and state index `n`, with `dt = softplus(delta + delta_bias)`:

```
h[n] = exp(dt * A[d, n]) * h[n] + dt * u * B[n]      # for every step l, in order
y    = sum over n of h[n] * C[n]  +  D[d] * u
out  = y * silu(z)                                   # when z is given
```

All math is in fp32, whatever the input dtype. The kernels read u, delta and z in their own dtype and write the
output in that dtype.

## Forward

A run of G lanes (G is the next power of two of dstate, between 4 and 32) owns one (batch, channel) pair. Each lane
keeps dstate / G states in registers, and the sum over the state dimension is a `simd_shuffle_xor` reduction
across those lanes. For Mamba-1 models (dstate 16), 16 lanes hold one state each.

A threadgroup holds up to 128 / G channels of one batch row and one B / C group. Time is walked in tiles of 32
steps (fewer when each lane holds more than one state). At the start of a tile the threadgroup loads that tile's
B and C into threadgroup memory once, and every channel reads them from there. u and delta for the tile are
staged the same way, so global memory is read in contiguous runs even for the transposed B and C views that
transformers passes.

## Backward

The forward pass writes the state at the end of every tile when gradients are needed: a
`(batch, dim, seqlen / 32, dstate)` fp32 tensor, about the size of one bf16 activation at dstate 16. The backward
pass walks the tiles from the last to the first. For each tile it recomputes the forward states from the previous
checkpoint, then runs the adjoint recurrence backwards through the tile.

Gradients that sum over channels (dB and dC when they vary with time) are reduced inside the threadgroup, first
across a simdgroup with shuffles, then across simdgroups in threadgroup memory, and written once per threadgroup.
Sums over the batch (dA, dD, d delta_bias, and dB / dC when constant) are written once per batch row. The host adds
these partial sums in a fixed order. There are no atomics, so gradients are the same on every run.

## Decode

`selective_state_update` runs one step of the recurrence per call and updates the state in place, with one run of
lanes per (batch, head, channel). It supports multi-head states `(batch, nheads, dim, dstate)`, grouped B and C,
and `state_batch_indices` for continuous batching; a negative index marks a padding slot, which is skipped.

## Specialization

Whether D, z, delta_bias, softplus, time-varying B and C, and state indices are present are Metal function
constants, so each combination compiles to its own pipeline without dead branches. The pipelines are built on
first use and cached.

## PyTorch integration

The three operators write into caller-allocated outputs and return nothing, so `torch.compile` traces them
without graph breaks. `selective_scan_fn` and `mamba_inner_fn` are `torch.autograd.Function`s in Python on top of
them. Kernels are encoded on torch's current MPS stream and run in order with the rest of the model.

`mamba_inner_fn` is the convolution, the projections and `selective_scan_fn`, differentiated by autograd.
Upstream's `checkpoint_lvl` is accepted and ignored. By default the convolution is `F.conv1d`;
`use_causal_conv1d(module)` switches it to a causal-conv1d kernel such as
[causal-conv1d-metal](https://yhna940.github.io/causal-conv1d-metal/).
