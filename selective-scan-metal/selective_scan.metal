// Metal port of the Mamba selective scan (state-spaces/mamba, Apache-2.0).
//
// Three kernels:
//   selective_scan_fwd      out = scan(u, delta, A, B, C) (+ D * u), optional SiLU(z) gate,
//                           and the scan state at the end of every `chunk_len` steps
//   selective_scan_bwd      gradients for u, delta, A, B, C, D, z and delta_bias
//   selective_state_update  one decode step that updates the state in place
//
// Layout of the scan kernels. A run of G lanes (G = lanes, a power of two <= 32)
// owns one (batch, channel) pair; lane `l` keeps the states n = l, l + G, ...
// (NPER of them) in registers, and the sum over the state dimension is a
// simd_shuffle_xor reduction across those G lanes. A threadgroup holds
// `dims_per_tg` channels of one batch row and of one B/C group, so the B and C
// values of a time tile are loaded into threadgroup memory once and shared by
// every channel. Time is walked in tiles of TL = 32 / NPER steps.
//
// The backward pass recomputes the forward states of each tile from the
// checkpoint that the forward wrote at the end of the previous tile
// (chunk_len == TL when gradients are needed), then runs the adjoint
// recurrence backwards. Sums over channels (dB, dC when B and C vary with time)
// are reduced inside the threadgroup and written per threadgroup; sums over the
// batch (dA, dD, d delta_bias, and dB / dC when they are constant) are written
// per batch row. The host sums those partials in a fixed order, so the
// backward pass is deterministic.
//
// All math is fp32. u / delta / z / out may be fp32, fp16 or bf16; B and C are
// either that type or fp32; A, D and delta_bias are fp32.
//
// This file is self-contained so that it can be compiled from source at run
// time for local development builds, and compiled as C++ against dev/msl_shim
// to run the kernels on a CPU (dev/cpu_kernels.cpp).

#include <metal_stdlib>
using namespace metal;

constant bool kHasD [[function_constant(0)]];
constant bool kHasZ [[function_constant(1)]];
constant bool kHasDeltaBias [[function_constant(2)]];
constant bool kSoftplus [[function_constant(3)]];
constant bool kVarB [[function_constant(4)]];
constant bool kVarC [[function_constant(5)]];
constant bool kHasStateIdx [[function_constant(6)]];

// Must match ScanParams in selective_scan_metal.mm (and dev/cpu_ops.py) field
// for field. Every field is 64-bit so the layouts agree trivially.
struct ScanParams {
  long batch, dim, seqlen, dstate, ngroups;
  long dims_per_group;  // dim / ngroups
  long dims_per_tg;     // channels per threadgroup (power of two)
  long lanes, lanes_log2;
  long chunk_len;       // forward: checkpoint every chunk_len steps
  long n_chunks;
  long n_dblocks;       // threadgroups along the channel axis

  long u_b, u_d, u_l;
  long delta_b, delta_d, delta_l;
  long A_d, A_n;
  long B_b, B_g, B_n, B_l;  // time-varying B: (batch, group, dstate, seqlen)
  long C_b, C_g, C_n, C_l;
  long Bc_d, Bc_n;          // constant B: (dim, dstate)
  long Cc_d, Cc_n;
  long z_b, z_d, z_l;
  long out_b, out_d, out_l;
  long outz_b, outz_d, outz_l;
  long x_b, x_d, x_c, x_n;  // checkpoints (batch, dim, n_chunks, dstate), fp32

  long dout_b, dout_d, dout_l;
  long du_b, du_d, du_l;
  long ddelta_b, ddelta_d, ddelta_l;
  long dz_b, dz_d, dz_l;
};

// Must match StateUpdateParams in selective_scan_metal.mm and dev/cpu_ops.py.
struct StateUpdateParams {
  long batch, nheads, dim, dstate, ngroups;
  long heads_per_group;
  long lanes, lanes_log2;
  long total_groups;  // batch * nheads * dim
  long s_b, s_h, s_d, s_n;
  long x_b, x_h, x_d;
  long dt_b, dt_h, dt_d;
  long A_h, A_d, A_n;
  long B_b, B_g, B_n;
  long C_b, C_g, C_n;
  long D_h, D_d;
  long z_b, z_h, z_d;
  long dtb_h, dtb_d;
  long out_b, out_h, out_d;
};

inline float sigmoid_f(float v) { return 1.0f / (1.0f + exp(-v)); }

// torch.nn.functional.softplus with beta = 1, threshold = 20.
inline float softplus_f(float v) { return v <= 20.0f ? log(1.0f + exp(v)) : v; }

inline float softplus_grad_f(float v) { return v <= 20.0f ? sigmoid_f(v) : 1.0f; }

// Sum over the G lanes of one channel (aligned runs of G lanes in a simdgroup).
inline float lanes_sum(float v, int G) {
  for (int off = G >> 1; off > 0; off >>= 1) {
    v += simd_shuffle_xor(v, (ushort)off);
  }
  return v;
}

// ---------------------------------------------------------------------------
// Forward
// ---------------------------------------------------------------------------
//
// Grid: (n_dblocks, batch) threadgroups of dims_per_tg * lanes threads.
// Threadgroup memory (floats): 2 * Npad * (TL + 1) + 3 * dims_per_tg * TL.

template <typename in_t, typename bc_t, int NPER>
kernel void selective_scan_fwd(device const in_t *u [[buffer(0)]],
                               device const in_t *delta [[buffer(1)]],
                               device const float *A [[buffer(2)]],
                               device const bc_t *Bm [[buffer(3)]],
                               device const bc_t *Cm [[buffer(4)]],
                               device const float *Dv [[buffer(5)]],
                               device const in_t *z [[buffer(6)]],
                               device const float *dbias [[buffer(7)]],
                               device in_t *out [[buffer(8)]],
                               device float *xck [[buffer(9)]],
                               device in_t *outz [[buffer(10)]],
                               constant ScanParams &p [[buffer(11)]],
                               threadgroup float *smem [[threadgroup(0)]],
                               uint2 tgpos [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
  constexpr int TL = 32 / NPER;
  constexpr int TLP = TL + 1;
  const int G = (int)p.lanes;
  const int Gl = (int)p.lanes_log2;
  const int Npad = G * NPER;
  const int N = (int)p.dstate;
  const int DPT = (int)p.dims_per_tg;
  const int nthreads = DPT * G;
  const int L = (int)p.seqlen;
  const int lane = (int)tid & (G - 1);
  const int j = (int)tid >> Gl;
  const long b = tgpos.y;
  const long d0 = (long)tgpos.x * DPT;
  const long d = d0 + j;
  const bool dvalid = d < p.dim;
  const long g = d0 / p.dims_per_group;

  threadgroup float *sB = smem;
  threadgroup float *sC = sB + Npad * TLP;
  threadgroup float *sU = sC + Npad * TLP;
  threadgroup float *sD = sU + DPT * TL;
  threadgroup float *sY = sD + DPT * TL;

  float Ar[NPER], h[NPER], Bc[NPER], Cc[NPER];
  for (int k = 0; k < NPER; ++k) {
    const int n = lane + k * G;
    const bool nv = dvalid && n < N;
    Ar[k] = nv ? A[d * p.A_d + n * p.A_n] : 0.0f;
    Bc[k] = (!kVarB && nv) ? float(Bm[d * p.Bc_d + n * p.Bc_n]) : 0.0f;
    Cc[k] = (!kVarC && nv) ? float(Cm[d * p.Cc_d + n * p.Cc_n]) : 0.0f;
    h[k] = 0.0f;
  }

  const long Bbase = b * p.B_b + g * p.B_g;
  const long Cbase = b * p.C_b + g * p.C_g;
  const long xbase = b * p.x_b + (dvalid ? d : 0) * p.x_d;
  long next_ck = p.chunk_len;  // checkpoint after step l when l + 1 == next_ck
  long slot = 0;

  for (int l0 = 0; l0 < L; l0 += TL) {
    const int tlen = min(TL, L - l0);

    if (kVarB || kVarC) {
      for (int idx = (int)tid; idx < Npad * TL; idx += nthreads) {
        const int n = idx / TL;
        const int t = idx % TL;
        const bool v = n < N && t < tlen;
        if (kVarB) {
          sB[n * TLP + t] = v ? float(Bm[Bbase + n * p.B_n + (long)(l0 + t) * p.B_l]) : 0.0f;
        }
        if (kVarC) {
          sC[n * TLP + t] = v ? float(Cm[Cbase + n * p.C_n + (long)(l0 + t) * p.C_l]) : 0.0f;
        }
      }
    }
    for (int idx = (int)tid; idx < DPT * TL; idx += nthreads) {
      const int jj = idx / TL;
      const int t = idx % TL;
      const long dd = d0 + jj;
      const bool v = dd < p.dim && t < tlen;
      float uu = 0.0f, dl = 0.0f;
      if (v) {
        const long l = l0 + t;
        uu = float(u[b * p.u_b + dd * p.u_d + l * p.u_l]);
        dl = float(delta[b * p.delta_b + dd * p.delta_d + l * p.delta_l]);
        if (kHasDeltaBias) dl += dbias[dd];
        if (kSoftplus) dl = softplus_f(dl);
      }
      sU[idx] = uu;
      sD[idx] = dl;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t = 0; t < tlen; ++t) {
      const float dl = sD[j * TL + t];
      const float dlu = dl * sU[j * TL + t];
      float part = 0.0f;
      for (int k = 0; k < NPER; ++k) {
        const int n = lane + k * G;
        const float bn = kVarB ? sB[n * TLP + t] : Bc[k];
        const float cn = kVarC ? sC[n * TLP + t] : Cc[k];
        h[k] = exp(dl * Ar[k]) * h[k] + dlu * bn;
        part += h[k] * cn;
      }
      part = lanes_sum(part, G);
      if (lane == 0) sY[j * TL + t] = part;

      const long l = l0 + t;
      if (l + 1 == next_ck || l + 1 == L) {
        if (dvalid) {
          for (int k = 0; k < NPER; ++k) {
            const int n = lane + k * G;
            if (n < N) xck[xbase + slot * p.x_c + n * p.x_n] = h[k];
          }
        }
        next_ck += p.chunk_len;
        slot += 1;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = (int)tid; idx < DPT * TL; idx += nthreads) {
      const int jj = idx / TL;
      const int t = idx % TL;
      const long dd = d0 + jj;
      if (dd < p.dim && t < tlen) {
        const long l = l0 + t;
        float y = sY[idx];
        if (kHasD) y += Dv[dd] * sU[idx];
        out[b * p.out_b + dd * p.out_d + l * p.out_l] = in_t(y);
        if (kHasZ) {
          const float zz = float(z[b * p.z_b + dd * p.z_d + l * p.z_l]);
          outz[b * p.outz_b + dd * p.outz_d + l * p.outz_l] = in_t(y * zz * sigmoid_f(zz));
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ---------------------------------------------------------------------------
// Backward
// ---------------------------------------------------------------------------
//
// Grid and threads as the forward. Threadgroup memory (floats):
//   2 * Npad * (TL + 1) + 6 * dims_per_tg * TL + S * Npad * TL,  S = max(1, threads / 32).
//
// Outputs:
//   du, ddelta, dz          (batch, dim, seqlen) in the input dtype
//   dA_part                 (batch, dim, dstate) fp32, summed over batch by the host
//   dB_part / dC_part       time-varying: (batch, n_dblocks, dstate, seqlen) fp32, summed over
//                           the blocks of each group by the host; constant: (batch, dim, dstate)
//   dD_part, ddb_part       (batch, dim) fp32

template <int NPER>
inline void reduce_dims_tile(thread float *r, threadgroup float *sRed,
                             device float *dst, long dst_base, int l0, int tlen, int N, int Npad,
                             int G, int lane, int nthreads, uint tid, long seqlen) {
  constexpr int TL = 32 / NPER;
  const int sg_lanes = min(32, nthreads);
  const int S = max(1, nthreads / 32);
  const int sg = (int)tid / 32;
  const int sl = (int)tid % 32;
  // Sum over the channels of one simdgroup (lanes with the same lane-in-channel).
  for (int t = 0; t < TL; ++t) {
    for (int k = 0; k < NPER; ++k) {
      float v = r[t * NPER + k];
      for (int off = G; off < sg_lanes; off <<= 1) {
        v += simd_shuffle_xor(v, (ushort)off);
      }
      r[t * NPER + k] = v;
    }
  }
  if (sl < G) {
    for (int t = 0; t < tlen; ++t) {
      for (int k = 0; k < NPER; ++k) {
        sRed[sg * Npad * TL + (lane + k * G) * TL + t] = r[t * NPER + k];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Sum over simdgroups and write this threadgroup's partial.
  for (int idx = (int)tid; idx < Npad * TL; idx += nthreads) {
    const int n = idx / TL;
    const int t = idx % TL;
    if (n < N && t < tlen) {
      float s = 0.0f;
      for (int q = 0; q < S; ++q) s += sRed[q * Npad * TL + n * TL + t];
      dst[dst_base + (long)n * seqlen + l0 + t] = s;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <typename in_t, typename bc_t, int NPER>
kernel void selective_scan_bwd(device const in_t *u [[buffer(0)]],
                               device const in_t *delta [[buffer(1)]],
                               device const float *A [[buffer(2)]],
                               device const bc_t *Bm [[buffer(3)]],
                               device const bc_t *Cm [[buffer(4)]],
                               device const float *Dv [[buffer(5)]],
                               device const in_t *z [[buffer(6)]],
                               device const float *dbias [[buffer(7)]],
                               device const in_t *dout [[buffer(8)]],
                               device const float *xck [[buffer(9)]],
                               device const in_t *outp [[buffer(10)]],
                               device in_t *du [[buffer(11)]],
                               device in_t *ddelta [[buffer(12)]],
                               device float *dA_part [[buffer(13)]],
                               device float *dB_part [[buffer(14)]],
                               device float *dC_part [[buffer(15)]],
                               device float *dD_part [[buffer(16)]],
                               device in_t *dz [[buffer(17)]],
                               device float *ddb_part [[buffer(18)]],
                               constant ScanParams &p [[buffer(19)]],
                               threadgroup float *smem [[threadgroup(0)]],
                               uint2 tgpos [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
  constexpr int TL = 32 / NPER;
  constexpr int TLP = TL + 1;
  const int G = (int)p.lanes;
  const int Gl = (int)p.lanes_log2;
  const int Npad = G * NPER;
  const int N = (int)p.dstate;
  const int DPT = (int)p.dims_per_tg;
  const int nthreads = DPT * G;
  const int L = (int)p.seqlen;
  const int lane = (int)tid & (G - 1);
  const int j = (int)tid >> Gl;
  const long b = tgpos.y;
  const long blk = tgpos.x;
  const long d0 = blk * DPT;
  const long d = d0 + j;
  const bool dvalid = d < p.dim;
  const long g = d0 / p.dims_per_group;

  threadgroup float *sB = smem;
  threadgroup float *sC = sB + Npad * TLP;
  threadgroup float *sU = sC + Npad * TLP;
  threadgroup float *sD = sU + DPT * TL;    // delta after bias and softplus
  threadgroup float *sDsp = sD + DPT * TL;  // d softplus / d raw delta
  threadgroup float *sDy = sDsp + DPT * TL; // dL / dy (y = scan output + D u, before the gate)
  threadgroup float *sDu = sDy + DPT * TL;
  threadgroup float *sDd = sDu + DPT * TL;
  threadgroup float *sRed = sDd + DPT * TL;

  float Ar[NPER], Bc[NPER], Cc[NPER];
  float gcar[NPER], dAacc[NPER], dBacc[NPER], dCacc[NPER];
  for (int k = 0; k < NPER; ++k) {
    const int n = lane + k * G;
    const bool nv = dvalid && n < N;
    Ar[k] = nv ? A[d * p.A_d + n * p.A_n] : 0.0f;
    Bc[k] = (!kVarB && nv) ? float(Bm[d * p.Bc_d + n * p.Bc_n]) : 0.0f;
    Cc[k] = (!kVarC && nv) ? float(Cm[d * p.Cc_d + n * p.Cc_n]) : 0.0f;
    gcar[k] = 0.0f;
    dAacc[k] = 0.0f;
    dBacc[k] = 0.0f;
    dCacc[k] = 0.0f;
  }
  const float Dd = (kHasD && dvalid) ? Dv[d] : 0.0f;
  float dDacc = 0.0f, ddbacc = 0.0f;

  const long Bbase = b * p.B_b + g * p.B_g;
  const long Cbase = b * p.C_b + g * p.C_g;
  const long xbase = b * p.x_b + (dvalid ? d : 0) * p.x_d;
  const long red_base = (b * p.n_dblocks + blk) * (long)N * p.seqlen;
  const int ntiles = (L + TL - 1) / TL;

  float hs[TL * NPER];
  float rdB[TL * NPER];
  float rdC[TL * NPER];

  for (int c = ntiles - 1; c >= 0; --c) {
    const int l0 = c * TL;
    const int tlen = min(TL, L - l0);

    if (kVarB || kVarC) {
      for (int idx = (int)tid; idx < Npad * TL; idx += nthreads) {
        const int n = idx / TL;
        const int t = idx % TL;
        const bool v = n < N && t < tlen;
        if (kVarB) {
          sB[n * TLP + t] = v ? float(Bm[Bbase + n * p.B_n + (long)(l0 + t) * p.B_l]) : 0.0f;
        }
        if (kVarC) {
          sC[n * TLP + t] = v ? float(Cm[Cbase + n * p.C_n + (long)(l0 + t) * p.C_l]) : 0.0f;
        }
      }
    }
    for (int idx = (int)tid; idx < DPT * TL; idx += nthreads) {
      const int jj = idx / TL;
      const int t = idx % TL;
      const long dd = d0 + jj;
      const bool v = dd < p.dim && t < tlen;
      float uu = 0.0f, dl = 0.0f, dsp = 0.0f, dy = 0.0f;
      if (v) {
        const long l = l0 + t;
        uu = float(u[b * p.u_b + dd * p.u_d + l * p.u_l]);
        dl = float(delta[b * p.delta_b + dd * p.delta_d + l * p.delta_l]);
        if (kHasDeltaBias) dl += dbias[dd];
        dsp = 1.0f;
        if (kSoftplus) {
          dsp = softplus_grad_f(dl);
          dl = softplus_f(dl);
        }
        const float go = float(dout[b * p.dout_b + dd * p.dout_d + l * p.dout_l]);
        if (kHasZ) {
          const float zz = float(z[b * p.z_b + dd * p.z_d + l * p.z_l]);
          const float yv = float(outp[b * p.out_b + dd * p.out_d + l * p.out_l]);
          const float sz = sigmoid_f(zz);
          dy = go * zz * sz;
          dz[b * p.dz_b + dd * p.dz_d + l * p.dz_l] = in_t(go * yv * sz * (1.0f + zz * (1.0f - sz)));
        } else {
          dy = go;
        }
      }
      sU[idx] = uu;
      sD[idx] = dl;
      sDsp[idx] = dsp;
      sDy[idx] = dy;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Recompute the forward states of this tile from the previous checkpoint.
    float h0[NPER];
    for (int k = 0; k < NPER; ++k) {
      const int n = lane + k * G;
      h0[k] = (c > 0 && dvalid && n < N) ? xck[xbase + (long)(c - 1) * p.x_c + n * p.x_n] : 0.0f;
    }
    {
      float hc[NPER];
      for (int k = 0; k < NPER; ++k) hc[k] = h0[k];
      for (int t = 0; t < tlen; ++t) {
        const float dl = sD[j * TL + t];
        const float dlu = dl * sU[j * TL + t];
        for (int k = 0; k < NPER; ++k) {
          const int n = lane + k * G;
          const float bn = kVarB ? sB[n * TLP + t] : Bc[k];
          hc[k] = exp(dl * Ar[k]) * hc[k] + dlu * bn;
          hs[t * NPER + k] = hc[k];
        }
      }
    }
    for (int t = 0; t < TL; ++t) {
      for (int k = 0; k < NPER; ++k) {
        rdB[t * NPER + k] = 0.0f;
        rdC[t * NPER + k] = 0.0f;
      }
    }

    // Adjoint recurrence, last step first. gcar carries a_{t+1} * dh_{t+1}.
    for (int t = tlen - 1; t >= 0; --t) {
      const float dy = sDy[j * TL + t];
      const float dl = sD[j * TL + t];
      const float uu = sU[j * TL + t];
      float dupart = 0.0f, ddpart = 0.0f;
      for (int k = 0; k < NPER; ++k) {
        const int n = lane + k * G;
        const float bn = kVarB ? sB[n * TLP + t] : Bc[k];
        const float cn = kVarC ? sC[n * TLP + t] : Cc[k];
        const float dh = gcar[k] + cn * dy;
        const float hprev = t > 0 ? hs[(t - 1) * NPER + k] : h0[k];
        const float a = exp(dl * Ar[k]);
        if (kVarC) {
          rdC[t * NPER + k] = dy * hs[t * NPER + k];
        } else {
          dCacc[k] += dy * hs[t * NPER + k];
        }
        if (kVarB) {
          rdB[t * NPER + k] = dh * dl * uu;
        } else {
          dBacc[k] += dh * dl * uu;
        }
        dupart += dh * dl * bn;
        const float ha = hprev * a;
        ddpart += dh * (bn * uu + ha * Ar[k]);
        dAacc[k] += dh * ha * dl;
        gcar[k] = a * dh;
      }
      dupart = lanes_sum(dupart, G);
      ddpart = lanes_sum(ddpart, G);
      if (lane == 0) {
        const float ddr = ddpart * sDsp[j * TL + t];
        sDu[j * TL + t] = dupart + dy * Dd;
        sDd[j * TL + t] = ddr;
        ddbacc += ddr;
        dDacc += dy * uu;
      }
    }

    if (kVarB) {
      reduce_dims_tile<NPER>(rdB, sRed, dB_part, red_base, l0, tlen, N, Npad, G, lane, nthreads,
                             tid, p.seqlen);
    }
    if (kVarC) {
      reduce_dims_tile<NPER>(rdC, sRed, dC_part, red_base, l0, tlen, N, Npad, G, lane, nthreads,
                             tid, p.seqlen);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = (int)tid; idx < DPT * TL; idx += nthreads) {
      const int jj = idx / TL;
      const int t = idx % TL;
      const long dd = d0 + jj;
      if (dd < p.dim && t < tlen) {
        const long l = l0 + t;
        du[b * p.du_b + dd * p.du_d + l * p.du_l] = in_t(sDu[idx]);
        ddelta[b * p.ddelta_b + dd * p.ddelta_d + l * p.ddelta_l] = in_t(sDd[idx]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (dvalid) {
    const long pbase = (b * p.dim + d) * (long)N;
    for (int k = 0; k < NPER; ++k) {
      const int n = lane + k * G;
      if (n < N) {
        dA_part[pbase + n] = dAacc[k];
        if (!kVarB) dB_part[pbase + n] = dBacc[k];
        if (!kVarC) dC_part[pbase + n] = dCacc[k];
      }
    }
    if (lane == 0) {
      if (kHasD) dD_part[b * p.dim + d] = dDacc;
      if (kHasDeltaBias) ddb_part[b * p.dim + d] = ddbacc;
    }
  }
}

// ---------------------------------------------------------------------------
// Decode: one step of the recurrence, state updated in place.
// ---------------------------------------------------------------------------
//
// One run of G lanes per (batch, head, channel); 1-D grid of total_groups * G threads.

template <typename in_t, typename st_t, int NPER>
kernel void selective_state_update(device st_t *state [[buffer(0)]],
                                   device const in_t *x [[buffer(1)]],
                                   device const in_t *dt [[buffer(2)]],
                                   device const float *A [[buffer(3)]],
                                   device const float *Bm [[buffer(4)]],
                                   device const float *Cm [[buffer(5)]],
                                   device const float *Dv [[buffer(6)]],
                                   device const in_t *z [[buffer(7)]],
                                   device const float *dtb [[buffer(8)]],
                                   device const int *sidx [[buffer(9)]],
                                   device in_t *out [[buffer(10)]],
                                   constant StateUpdateParams &p [[buffer(11)]],
                                   uint gid [[thread_position_in_grid]]) {
  const int G = (int)p.lanes;
  const int N = (int)p.dstate;
  const int lane = (int)gid & (G - 1);
  const uint grp = gid >> (uint)p.lanes_log2;
  const bool valid = grp < (uint)p.total_groups;
  const uint gi = valid ? grp : 0u;
  const uint dim = (uint)p.dim;
  const uint nh = (uint)p.nheads;
  const long dd = gi % dim;
  const long hh = (gi / dim) % nh;
  const long bb = gi / (dim * nh);
  const long gg = hh / p.heads_per_group;
  const long sb = kHasStateIdx ? (long)sidx[bb] : bb;
  const bool pad = sb < 0;  // padding entry (negative state index): output 0, state untouched

  float part = 0.0f;
  float xv = 0.0f;
  if (valid && !pad) {
    xv = float(x[bb * p.x_b + hh * p.x_h + dd * p.x_d]);
    float dtv = float(dt[bb * p.dt_b + hh * p.dt_h + dd * p.dt_d]);
    if (kHasDeltaBias) dtv += dtb[hh * p.dtb_h + dd * p.dtb_d];
    if (kSoftplus) dtv = softplus_f(dtv);
    for (int k = 0; k < NPER; ++k) {
      const int n = lane + k * G;
      if (n < N) {
        const long si = sb * p.s_b + hh * p.s_h + dd * p.s_d + n * p.s_n;
        const float a = exp(dtv * A[hh * p.A_h + dd * p.A_d + n * p.A_n]);
        const float bn = Bm[bb * p.B_b + gg * p.B_g + n * p.B_n];
        const float cn = Cm[bb * p.C_b + gg * p.C_g + n * p.C_n];
        const float s = float(state[si]) * a + dtv * bn * xv;
        state[si] = st_t(s);
        part += s * cn;
      }
    }
  }
  part = lanes_sum(part, G);
  if (valid && lane == 0 && pad) {
    out[bb * p.out_b + hh * p.out_h + dd * p.out_d] = in_t(0.0f);
  } else if (valid && lane == 0) {
    float o = part;
    if (kHasD) o += Dv[hh * p.D_h + dd * p.D_d] * xv;
    if (kHasZ) {
      const float zz = float(z[bb * p.z_b + hh * p.z_h + dd * p.z_d]);
      o *= zz * sigmoid_f(zz);
    }
    out[bb * p.out_b + hh * p.out_h + dd * p.out_d] = in_t(o);
  }
}

// ---------------------------------------------------------------------------
// Instantiations. Names: <kernel>_<in>_<bc or state>_<nper>.
// ---------------------------------------------------------------------------

#define SS_FWD(IN, BC, NP, NAME)                                                              \
  template [[host_name(NAME)]] kernel void selective_scan_fwd<IN, BC, NP>(                    \
      device const IN *, device const IN *, device const float *, device const BC *,          \
      device const BC *, device const float *, device const IN *, device const float *,       \
      device IN *, device float *, device IN *, constant ScanParams &, threadgroup float *,   \
      uint2, uint);

#define SS_BWD(IN, BC, NP, NAME)                                                              \
  template [[host_name(NAME)]] kernel void selective_scan_bwd<IN, BC, NP>(                    \
      device const IN *, device const IN *, device const float *, device const BC *,          \
      device const BC *, device const float *, device const IN *, device const float *,       \
      device const IN *, device const float *, device const IN *, device IN *, device IN *,   \
      device float *, device float *, device float *, device float *, device IN *,            \
      device float *, constant ScanParams &, threadgroup float *, uint2, uint);

#define SS_UPD(IN, ST, NP, NAME)                                                              \
  template [[host_name(NAME)]] kernel void selective_state_update<IN, ST, NP>(                \
      device ST *, device const IN *, device const IN *, device const float *,                \
      device const float *, device const float *, device const float *, device const IN *,    \
      device const float *, device const int *, device IN *, constant StateUpdateParams &,    \
      uint);

#define SS_SCAN_NP(IN, BC, TIN, TBC)                                                          \
  SS_FWD(IN, BC, 1, "selective_scan_fwd_" TIN "_" TBC "_1")                                  \
  SS_FWD(IN, BC, 2, "selective_scan_fwd_" TIN "_" TBC "_2")                                  \
  SS_FWD(IN, BC, 4, "selective_scan_fwd_" TIN "_" TBC "_4")                                  \
  SS_FWD(IN, BC, 8, "selective_scan_fwd_" TIN "_" TBC "_8")                                  \
  SS_BWD(IN, BC, 1, "selective_scan_bwd_" TIN "_" TBC "_1")                                  \
  SS_BWD(IN, BC, 2, "selective_scan_bwd_" TIN "_" TBC "_2")                                  \
  SS_BWD(IN, BC, 4, "selective_scan_bwd_" TIN "_" TBC "_4")                                  \
  SS_BWD(IN, BC, 8, "selective_scan_bwd_" TIN "_" TBC "_8")

SS_SCAN_NP(float, float, "f32", "f32")
SS_SCAN_NP(half, half, "f16", "f16")
SS_SCAN_NP(half, float, "f16", "f32")
SS_SCAN_NP(bfloat, bfloat, "bf16", "bf16")
SS_SCAN_NP(bfloat, float, "bf16", "f32")

#define SS_UPD_NP(IN, ST, TIN, TST)                                                           \
  SS_UPD(IN, ST, 1, "selective_state_update_" TIN "_" TST "_1")                              \
  SS_UPD(IN, ST, 2, "selective_state_update_" TIN "_" TST "_2")                              \
  SS_UPD(IN, ST, 4, "selective_state_update_" TIN "_" TST "_4")                              \
  SS_UPD(IN, ST, 8, "selective_state_update_" TIN "_" TST "_8")

SS_UPD_NP(float, float, "f32", "f32")
SS_UPD_NP(float, half, "f32", "f16")
SS_UPD_NP(float, bfloat, "f32", "bf16")
SS_UPD_NP(half, float, "f16", "f32")
SS_UPD_NP(half, half, "f16", "f16")
SS_UPD_NP(half, bfloat, "f16", "bf16")
SS_UPD_NP(bfloat, float, "bf16", "f32")
SS_UPD_NP(bfloat, half, "bf16", "f16")
SS_UPD_NP(bfloat, bfloat, "bf16", "bf16")
