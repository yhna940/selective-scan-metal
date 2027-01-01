// Metal (MPS) host side of the Mamba selective scan.
//
// Ops (schemas in torch-ext/torch_binding.cpp):
//   selective_scan_fwd      forward scan, optional SiLU(z) gate, state checkpoints
//   selective_scan_bwd      gradients (partial sums reduced by the Python side)
//   selective_state_update  one decode step, state updated in place
//
// Every op writes into caller-allocated outputs and returns nothing. Kernels are
// encoded on torch's current MPS stream, so they are ordered with the rest of the
// model's work and need no extra synchronisation.
//
// dev/cpu_ops.py is the CPU twin of this file (same checks, params, grid and
// threadgroup memory); keep the two in sync.
//
// Compiled with manual reference counting (no ARC), like the other Hub Metal kernels.

#include <torch/torch.h>

#include <ATen/mps/MPSDevice.h>
#include <ATen/mps/MPSStream.h>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>

#include "torch_binding.h"

#if defined(EMBEDDED_METALLIB_HEADER)
// kernel-builder: the compiled metallib is embedded in the shared library.
#include EMBEDDED_METALLIB_HEADER
#elif defined(SS_DEV_SOURCE)
// Local development build (dev/build_local.py): the shader source is embedded
// as a string and compiled at runtime, which needs no Metal toolchain.
#include "ss_metal_source.h"
#endif

namespace {

// Must match ScanParams in selective_scan.metal field for field.
struct ScanParams {
  int64_t batch, dim, seqlen, dstate, ngroups;
  int64_t dims_per_group;
  int64_t dims_per_tg;
  int64_t lanes, lanes_log2;
  int64_t chunk_len;
  int64_t n_chunks;
  int64_t n_dblocks;

  int64_t u_b, u_d, u_l;
  int64_t delta_b, delta_d, delta_l;
  int64_t A_d, A_n;
  int64_t B_b, B_g, B_n, B_l;
  int64_t C_b, C_g, C_n, C_l;
  int64_t Bc_d, Bc_n;
  int64_t Cc_d, Cc_n;
  int64_t z_b, z_d, z_l;
  int64_t out_b, out_d, out_l;
  int64_t outz_b, outz_d, outz_l;
  int64_t x_b, x_d, x_c, x_n;

  int64_t dout_b, dout_d, dout_l;
  int64_t du_b, du_d, du_l;
  int64_t ddelta_b, ddelta_d, ddelta_l;
  int64_t dz_b, dz_d, dz_l;
};

// Must match StateUpdateParams in selective_scan.metal field for field.
struct StateUpdateParams {
  int64_t batch, nheads, dim, dstate, ngroups;
  int64_t heads_per_group;
  int64_t lanes, lanes_log2;
  int64_t total_groups;
  int64_t s_b, s_h, s_d, s_n;
  int64_t x_b, x_h, x_d;
  int64_t dt_b, dt_h, dt_d;
  int64_t A_h, A_d, A_n;
  int64_t B_b, B_g, B_n;
  int64_t C_b, C_g, C_n;
  int64_t D_h, D_d;
  int64_t z_b, z_h, z_d;
  int64_t dtb_h, dtb_d;
  int64_t out_b, out_h, out_d;
};

constexpr int64_t kMaxDstate = 256;
constexpr int64_t kThreadsPerTg = 128;   // scan kernels: dims_per_tg * lanes <= 128
constexpr NSUInteger kUpdateTg = 128;

// Function constant indices, see selective_scan.metal.
struct Spec {
  bool has_D = false, has_z = false, has_delta_bias = false, softplus = false;
  bool var_B = false, var_C = false, has_state_idx = false;
  std::string key() const {
    std::string k;
    for (bool b : {has_D, has_z, has_delta_bias, softplus, var_B, var_C, has_state_idx}) {
      k += b ? '1' : '0';
    }
    return k;
  }
};

id<MTLDevice> mtl_device() { return at::mps::MPSDevice::getInstance()->device(); }

id<MTLLibrary> library() {
  static id<MTLLibrary> lib = nil;
  static std::once_flag once;
  std::call_once(once, [] {
    NSError *error = nil;
#if defined(EMBEDDED_METALLIB_HEADER)
    lib = EMBEDDED_METALLIB_NAMESPACE::createLibrary(mtl_device(), &error);
#else
    const char *path = std::getenv("SELECTIVE_SCAN_METALLIB");
    if (path != nullptr) {
      NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
      lib = [mtl_device() newLibraryWithURL:url error:&error];
    }
#if defined(SS_DEV_SOURCE)
    else {
      MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
      opts.languageVersion = MTLLanguageVersion3_1;  // bfloat
      opts.mathMode = MTLMathModeSafe;
      NSString *src = [NSString stringWithUTF8String:ss_metal_source];
      lib = [mtl_device() newLibraryWithSource:src options:opts error:&error];
      [opts release];
    }
#endif
#endif
    if (lib == nil) {
      NSLog(@"selective_scan: could not load the Metal library: %@", error);
    }
  });
  TORCH_CHECK(lib != nil, "selective_scan: Metal library unavailable (see log)");
  return lib;
}

id<MTLComputePipelineState> pipeline(const std::string &name, const Spec &s) {
  static std::unordered_map<std::string, id<MTLComputePipelineState>> cache;
  static std::mutex mu;
  const std::string key = name + "/" + s.key();
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;

  MTLFunctionConstantValues *cv = [[MTLFunctionConstantValues alloc] init];
  bool flags[7] = {s.has_D, s.has_z, s.has_delta_bias, s.softplus,
                   s.var_B, s.var_C, s.has_state_idx};
  for (int i = 0; i < 7; ++i) {
    [cv setConstantValue:&flags[i] type:MTLDataTypeBool atIndex:i];
  }
  NSError *error = nil;
  id<MTLFunction> fn = [library() newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]
                                       constantValues:cv
                                                error:&error];
  [cv release];
  TORCH_CHECK(fn != nil, "selective_scan: no Metal function ", name, ": ",
              error ? error.localizedDescription.UTF8String : "");
  id<MTLComputePipelineState> pso = [mtl_device() newComputePipelineStateWithFunction:fn
                                                                                error:&error];
  [fn release];
  TORCH_CHECK(pso != nil, "selective_scan: pipeline for ", name, " failed: ",
              error ? error.localizedDescription.UTF8String : "");
  cache[key] = pso;
  return pso;
}

const char *dtype_tag(at::ScalarType t) {
  switch (t) {
    case at::kFloat: return "f32";
    case at::kHalf: return "f16";
    case at::kBFloat16: return "bf16";
    default: TORCH_CHECK(false, "selective_scan: unsupported dtype ", t);
  }
  return "";
}

bool is_float_type(at::ScalarType t) {
  return t == at::kFloat || t == at::kHalf || t == at::kBFloat16;
}

id<MTLBuffer> buf(const at::Tensor &t) {
  return __builtin_bit_cast(id<MTLBuffer>, t.storage().data());
}

NSUInteger off(const at::Tensor &t) {
  return static_cast<NSUInteger>(t.storage_offset() * t.element_size());
}

// Binds `t` at `index`, or `fallback` when the optional input is absent (the
// shader never reads it then, but every buffer slot gets a valid binding).
void bind_buf(id<MTLComputeCommandEncoder> enc, const std::optional<at::Tensor> &t,
          const at::Tensor &fallback, NSUInteger index) {
  const at::Tensor &u = t.has_value() ? *t : fallback;
  [enc setBuffer:buf(u) offset:off(u) atIndex:index];
}

void bind_buf(id<MTLComputeCommandEncoder> enc, const at::Tensor &t, NSUInteger index) {
  [enc setBuffer:buf(t) offset:off(t) atIndex:index];
}

void check_mps(const at::Tensor &t, const char *name) {
  TORCH_CHECK(t.device().is_mps(), "selective_scan: ", name, " must be on the mps device");
}

void check(bool cond, const char *msg) { TORCH_CHECK(cond, "selective_scan: ", msg); }

int64_t next_pow2(int64_t n) {
  int64_t p = 1;
  while (p < n) p *= 2;
  return p;
}

int64_t log2i(int64_t n) {
  int64_t l = 0;
  while ((int64_t(1) << l) < n) ++l;
  return l;
}

// Same as scan_config() in torch-ext/selective_scan/_config.py and dev/cpu_ops.py.
struct ScanConfig {
  int64_t lanes, nper, tl, dpt, nblk;
};

ScanConfig scan_config(int64_t dim, int64_t dstate, int64_t ngroups) {
  check(dstate >= 1 && dstate <= kMaxDstate, "dstate must be between 1 and 256");
  check(ngroups >= 1 && dim % ngroups == 0, "dim must be divisible by the number of groups");
  ScanConfig c;
  c.lanes = std::min<int64_t>(32, std::max<int64_t>(4, next_pow2(dstate)));
  c.nper = next_pow2((dstate + c.lanes - 1) / c.lanes);
  c.tl = 32 / c.nper;
  const int64_t max_dpt = kThreadsPerTg / c.lanes;
  if (ngroups == 1) {
    c.dpt = std::min(max_dpt, next_pow2(dim));
  } else {
    c.dpt = max_dpt;
    while ((dim / ngroups) % c.dpt) c.dpt /= 2;
  }
  c.nblk = (dim + c.dpt - 1) / c.dpt;
  return c;
}

struct ScanSetup {
  ScanParams p{};
  ScanConfig c{};
  Spec s;
};

ScanSetup scan_common(const at::Tensor &u, const at::Tensor &delta, const at::Tensor &A,
                      const at::Tensor &B, const at::Tensor &C,
                      const std::optional<at::Tensor> &D, const std::optional<at::Tensor> &z,
                      const std::optional<at::Tensor> &delta_bias, bool delta_softplus) {
  check_mps(u, "u");
  check(u.dim() == 3, "u must be (batch, dim, seqlen)");
  const int64_t batch = u.size(0), dim = u.size(1), seqlen = u.size(2);
  check(is_float_type(u.scalar_type()), "u must be fp32, fp16 or bf16");
  check_mps(delta, "delta");
  check(delta.sizes() == u.sizes() && delta.scalar_type() == u.scalar_type(), "delta must match u");
  check_mps(A, "A");
  check(A.scalar_type() == at::kFloat && A.dim() == 2 && A.size(0) == dim,
        "A must be fp32 (dim, dstate); complex A is not supported");
  const int64_t dstate = A.size(1);
  check_mps(B, "B");
  check_mps(C, "C");
  const bool var_B = B.dim() == 4, var_C = C.dim() == 4;
  check(B.scalar_type() == C.scalar_type() &&
            (B.scalar_type() == u.scalar_type() || B.scalar_type() == at::kFloat),
        "B and C must share a dtype: u's or fp32");
  if (var_B) {
    check(B.size(0) == batch && B.size(2) == dstate && B.size(3) == seqlen, "bad B shape");
  } else {
    check(B.dim() == 2 && B.size(0) == dim && B.size(1) == dstate, "bad B shape");
  }
  if (var_C) {
    check(C.size(0) == batch && C.size(2) == dstate && C.size(3) == seqlen, "bad C shape");
  } else {
    check(C.dim() == 2 && C.size(0) == dim && C.size(1) == dstate, "bad C shape");
  }
  const int64_t ngroups = var_B ? B.size(1) : (var_C ? C.size(1) : 1);
  if (var_B && var_C) check(B.size(1) == C.size(1), "B and C must have the same number of groups");
  if (D.has_value()) {
    check_mps(*D, "D");
    check(D->scalar_type() == at::kFloat && D->dim() == 1 && D->size(0) == dim && D->stride(0) == 1,
          "D must be fp32 (dim,)");
  }
  if (delta_bias.has_value()) {
    check_mps(*delta_bias, "delta_bias");
    check(delta_bias->scalar_type() == at::kFloat && delta_bias->dim() == 1 &&
              delta_bias->size(0) == dim && delta_bias->stride(0) == 1,
          "delta_bias must be fp32 (dim,)");
  }
  if (z.has_value()) {
    check_mps(*z, "z");
    check(z->sizes() == u.sizes() && z->scalar_type() == u.scalar_type(), "z must match u");
  }
  check(seqlen < (int64_t(1) << 31), "seqlen too large");

  ScanSetup st;
  st.c = scan_config(dim, dstate, ngroups);
  ScanParams &p = st.p;
  p.batch = batch;
  p.dim = dim;
  p.seqlen = seqlen;
  p.dstate = dstate;
  p.ngroups = ngroups;
  p.dims_per_group = dim / ngroups;
  p.dims_per_tg = st.c.dpt;
  p.lanes = st.c.lanes;
  p.lanes_log2 = log2i(st.c.lanes);
  p.n_dblocks = st.c.nblk;
  p.u_b = u.stride(0); p.u_d = u.stride(1); p.u_l = u.stride(2);
  p.delta_b = delta.stride(0); p.delta_d = delta.stride(1); p.delta_l = delta.stride(2);
  p.A_d = A.stride(0); p.A_n = A.stride(1);
  if (var_B) {
    p.B_b = B.stride(0); p.B_g = B.stride(1); p.B_n = B.stride(2); p.B_l = B.stride(3);
  } else {
    p.Bc_d = B.stride(0); p.Bc_n = B.stride(1);
  }
  if (var_C) {
    p.C_b = C.stride(0); p.C_g = C.stride(1); p.C_n = C.stride(2); p.C_l = C.stride(3);
  } else {
    p.Cc_d = C.stride(0); p.Cc_n = C.stride(1);
  }
  if (z.has_value()) {
    p.z_b = z->stride(0); p.z_d = z->stride(1); p.z_l = z->stride(2);
  }
  st.s.has_D = D.has_value();
  st.s.has_z = z.has_value();
  st.s.has_delta_bias = delta_bias.has_value();
  st.s.softplus = delta_softplus;
  st.s.var_B = var_B;
  st.s.var_C = var_C;
  return st;
}

// setThreadgroupMemoryLength needs a multiple of 16 bytes.
NSUInteger smem_bytes(int64_t floats) {
  return (NSUInteger)(((floats * (int64_t)sizeof(float)) + 15) / 16 * 16);
}

std::string scan_kname(const char *base, const at::Tensor &u, const at::Tensor &B, int64_t nper) {
  return std::string(base) + "_" + dtype_tag(u.scalar_type()) + "_" + dtype_tag(B.scalar_type()) +
         "_" + std::to_string(nper);
}

}  // namespace

void selective_scan_fwd(const at::Tensor &u, const at::Tensor &delta, const at::Tensor &A,
                        const at::Tensor &B, const at::Tensor &C,
                        const std::optional<at::Tensor> &D_, const std::optional<at::Tensor> &z_,
                        const std::optional<at::Tensor> &delta_bias_, bool delta_softplus,
                        int64_t chunk_len, at::Tensor &out, at::Tensor &x,
                        const std::optional<at::Tensor> &out_z_) {
  ScanSetup st = scan_common(u, delta, A, B, C, D_, z_, delta_bias_, delta_softplus);
  ScanParams &p = st.p;
  const ScanConfig &c = st.c;
  check(chunk_len >= 1, "chunk_len must be >= 1");
  const int64_t n_chunks = std::max<int64_t>(1, (p.seqlen + chunk_len - 1) / chunk_len);
  check_mps(out, "out");
  check(out.sizes() == u.sizes() && out.scalar_type() == u.scalar_type(), "bad out");
  check_mps(x, "x");
  check(x.dim() == 4 && x.size(0) == p.batch && x.size(1) == p.dim && x.size(2) == n_chunks &&
            x.size(3) == p.dstate && x.scalar_type() == at::kFloat,
        "bad x (batch, dim, n_chunks, dstate) fp32");
  check(z_.has_value() == out_z_.has_value(), "out_z must be given exactly when z is");
  if (out_z_.has_value()) {
    check_mps(*out_z_, "out_z");
    check(out_z_->sizes() == u.sizes() && out_z_->scalar_type() == u.scalar_type(), "bad out_z");
    p.outz_b = out_z_->stride(0); p.outz_d = out_z_->stride(1); p.outz_l = out_z_->stride(2);
  }
  p.out_b = out.stride(0); p.out_d = out.stride(1); p.out_l = out.stride(2);
  p.x_b = x.stride(0); p.x_d = x.stride(1); p.x_c = x.stride(2); p.x_n = x.stride(3);
  p.chunk_len = chunk_len;
  p.n_chunks = n_chunks;
  if (p.batch == 0 || p.dim == 0 || p.seqlen == 0) return;

  const int64_t npad = c.lanes * c.nper;
  const NSUInteger smem = smem_bytes(2 * npad * (c.tl + 1) + 3 * c.dpt * c.tl);
  const NSUInteger nthreads = (NSUInteger)(c.dpt * c.lanes);
  id<MTLComputePipelineState> pso = pipeline(scan_kname("selective_scan_fwd", u, B, c.nper), st.s);
  TORCH_CHECK(pso.maxTotalThreadsPerThreadgroup >= nthreads,
              "selective_scan: pipeline allows only ", pso.maxTotalThreadsPerThreadgroup,
              " threads per threadgroup, needs ", nthreads);
  const MTLSize grid = MTLSizeMake((NSUInteger)c.nblk, (NSUInteger)p.batch, 1);
  at::mps::MPSStream *stream = at::mps::getCurrentMPSStream();
  dispatch_sync(stream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      bind_buf(enc, u, 0);
      bind_buf(enc, delta, 1);
      bind_buf(enc, A, 2);
      bind_buf(enc, B, 3);
      bind_buf(enc, C, 4);
      bind_buf(enc, D_, A, 5);
      bind_buf(enc, z_, u, 6);
      bind_buf(enc, delta_bias_, A, 7);
      bind_buf(enc, out, 8);
      bind_buf(enc, x, 9);
      bind_buf(enc, out_z_, out, 10);
      [enc setBytes:&p length:sizeof(p) atIndex:11];
      [enc setThreadgroupMemoryLength:smem atIndex:0];
      [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(nthreads, 1, 1)];
    }
  });
}

void selective_scan_bwd(const at::Tensor &u, const at::Tensor &delta, const at::Tensor &A,
                        const at::Tensor &B, const at::Tensor &C,
                        const std::optional<at::Tensor> &D_, const std::optional<at::Tensor> &z_,
                        const std::optional<at::Tensor> &delta_bias_, const at::Tensor &dout,
                        const at::Tensor &x, const std::optional<at::Tensor> &out_,
                        bool delta_softplus, at::Tensor &du, at::Tensor &ddelta,
                        at::Tensor &dA_part, at::Tensor &dB_part, at::Tensor &dC_part,
                        const std::optional<at::Tensor> &dD_part_,
                        const std::optional<at::Tensor> &dz_,
                        const std::optional<at::Tensor> &ddb_part_) {
  ScanSetup st = scan_common(u, delta, A, B, C, D_, z_, delta_bias_, delta_softplus);
  ScanParams &p = st.p;
  const ScanConfig &c = st.c;
  const int64_t n_chunks = std::max<int64_t>(1, (p.seqlen + c.tl - 1) / c.tl);
  check_mps(x, "x");
  check(x.dim() == 4 && x.size(0) == p.batch && x.size(1) == p.dim && x.size(2) == n_chunks &&
            x.size(3) == p.dstate && x.scalar_type() == at::kFloat,
        "x must hold a checkpoint every tile (forward with chunk_len = tile length)");
  check_mps(dout, "dout");
  check(dout.sizes() == u.sizes() && dout.scalar_type() == u.scalar_type(), "bad dout");
  check_mps(du, "du");
  check(du.sizes() == u.sizes() && du.scalar_type() == u.scalar_type(), "bad du");
  check_mps(ddelta, "ddelta");
  check(ddelta.sizes() == u.sizes() && ddelta.scalar_type() == u.scalar_type(), "bad ddelta");
  const auto f32 = at::kFloat;
  check_mps(dA_part, "dA_part");
  check(dA_part.sizes() == at::IntArrayRef({p.batch, p.dim, p.dstate}) &&
            dA_part.scalar_type() == f32 && dA_part.is_contiguous(),
        "bad dA_part");
  for (int i = 0; i < 2; ++i) {
    const at::Tensor &t = i == 0 ? dB_part : dC_part;
    const bool var = i == 0 ? st.s.var_B : st.s.var_C;
    check_mps(t, i == 0 ? "dB_part" : "dC_part");
    const bool ok = var ? t.sizes() == at::IntArrayRef({p.batch, c.nblk, p.dstate, p.seqlen})
                        : t.sizes() == at::IntArrayRef({p.batch, p.dim, p.dstate});
    check(ok && t.scalar_type() == f32 && t.is_contiguous(), "bad dB_part / dC_part");
  }
  if (D_.has_value()) {
    check(dD_part_.has_value() && dD_part_->sizes() == at::IntArrayRef({p.batch, p.dim}) &&
              dD_part_->scalar_type() == f32 && dD_part_->is_contiguous(),
          "bad dD_part");
    check_mps(*dD_part_, "dD_part");
  }
  if (delta_bias_.has_value()) {
    check(ddb_part_.has_value() && ddb_part_->sizes() == at::IntArrayRef({p.batch, p.dim}) &&
              ddb_part_->scalar_type() == f32 && ddb_part_->is_contiguous(),
          "bad ddelta_bias_part");
    check_mps(*ddb_part_, "ddelta_bias_part");
  }
  if (z_.has_value()) {
    check(out_.has_value() && out_->sizes() == u.sizes() && out_->scalar_type() == u.scalar_type(),
          "out is needed with z");
    check(dz_.has_value() && dz_->sizes() == u.sizes() && dz_->scalar_type() == u.scalar_type(),
          "bad dz");
    check_mps(*out_, "out");
    check_mps(*dz_, "dz");
    p.out_b = out_->stride(0); p.out_d = out_->stride(1); p.out_l = out_->stride(2);
    p.dz_b = dz_->stride(0); p.dz_d = dz_->stride(1); p.dz_l = dz_->stride(2);
  }
  p.x_b = x.stride(0); p.x_d = x.stride(1); p.x_c = x.stride(2); p.x_n = x.stride(3);
  p.chunk_len = c.tl;
  p.n_chunks = n_chunks;
  p.dout_b = dout.stride(0); p.dout_d = dout.stride(1); p.dout_l = dout.stride(2);
  p.du_b = du.stride(0); p.du_d = du.stride(1); p.du_l = du.stride(2);
  p.ddelta_b = ddelta.stride(0); p.ddelta_d = ddelta.stride(1); p.ddelta_l = ddelta.stride(2);
  if (p.batch == 0 || p.dim == 0 || p.seqlen == 0) return;

  const int64_t npad = c.lanes * c.nper;
  const int64_t nthreads = c.dpt * c.lanes;
  const int64_t S = std::max<int64_t>(1, nthreads / 32);
  const NSUInteger smem = smem_bytes(2 * npad * (c.tl + 1) + 6 * c.dpt * c.tl + S * npad * c.tl);
  id<MTLComputePipelineState> pso = pipeline(scan_kname("selective_scan_bwd", u, B, c.nper), st.s);
  TORCH_CHECK(pso.maxTotalThreadsPerThreadgroup >= (NSUInteger)nthreads,
              "selective_scan: pipeline allows only ", pso.maxTotalThreadsPerThreadgroup,
              " threads per threadgroup, needs ", nthreads);
  const MTLSize grid = MTLSizeMake((NSUInteger)c.nblk, (NSUInteger)p.batch, 1);
  const std::optional<at::Tensor> &out_opt = out_;
  at::mps::MPSStream *stream = at::mps::getCurrentMPSStream();
  dispatch_sync(stream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      bind_buf(enc, u, 0);
      bind_buf(enc, delta, 1);
      bind_buf(enc, A, 2);
      bind_buf(enc, B, 3);
      bind_buf(enc, C, 4);
      bind_buf(enc, D_, A, 5);
      bind_buf(enc, z_, u, 6);
      bind_buf(enc, delta_bias_, A, 7);
      bind_buf(enc, dout, 8);
      bind_buf(enc, x, 9);
      bind_buf(enc, out_opt, u, 10);
      bind_buf(enc, du, 11);
      bind_buf(enc, ddelta, 12);
      bind_buf(enc, dA_part, 13);
      bind_buf(enc, dB_part, 14);
      bind_buf(enc, dC_part, 15);
      bind_buf(enc, dD_part_, dA_part, 16);
      bind_buf(enc, dz_, du, 17);
      bind_buf(enc, ddb_part_, dA_part, 18);
      [enc setBytes:&p length:sizeof(p) atIndex:19];
      [enc setThreadgroupMemoryLength:smem atIndex:0];
      [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake((NSUInteger)nthreads, 1, 1)];
    }
  });
}

void selective_state_update(at::Tensor &state, const at::Tensor &x, const at::Tensor &dt,
                            const at::Tensor &A, const at::Tensor &B, const at::Tensor &C,
                            const std::optional<at::Tensor> &D_,
                            const std::optional<at::Tensor> &z_,
                            const std::optional<at::Tensor> &dt_bias_, bool dt_softplus,
                            const std::optional<at::Tensor> &state_batch_indices_,
                            at::Tensor &out) {
  check_mps(state, "state");
  check_mps(x, "x");
  check(state.dim() == 4 && x.dim() == 3,
        "state must be (batch, nheads, dim, dstate), x (batch, nheads, dim)");
  const int64_t nheads = state.size(1), dim = state.size(2), dstate = state.size(3);
  const int64_t batch = x.size(0);
  check(x.size(1) == nheads && x.size(2) == dim && is_float_type(x.scalar_type()), "bad x");
  check(is_float_type(state.scalar_type()), "state must be fp32, fp16 or bf16");
  check_mps(dt, "dt");
  check(dt.sizes() == x.sizes() && dt.scalar_type() == x.scalar_type(), "dt must match x");
  check_mps(A, "A");
  check(A.dim() == 3 && A.size(0) == nheads && A.size(1) == dim && A.size(2) == dstate &&
            A.scalar_type() == at::kFloat,
        "bad A");
  check_mps(B, "B");
  check_mps(C, "C");
  check(B.dim() == 3 && B.size(0) == batch && B.size(2) == dstate && B.scalar_type() == at::kFloat,
        "bad B");
  const int64_t ngroups = B.size(1);
  check(C.sizes() == B.sizes() && C.scalar_type() == at::kFloat, "bad C");
  check(ngroups >= 1 && nheads % ngroups == 0, "nheads must be divisible by ngroups");
  check(dstate >= 1 && dstate <= kMaxDstate, "dstate must be between 1 and 256");
  if (D_.has_value()) {
    check_mps(*D_, "D");
    check(D_->dim() == 2 && D_->size(0) == nheads && D_->size(1) == dim &&
              D_->scalar_type() == at::kFloat,
          "bad D");
  }
  if (z_.has_value()) {
    check_mps(*z_, "z");
    check(z_->sizes() == x.sizes() && z_->scalar_type() == x.scalar_type(), "z must match x");
  }
  if (dt_bias_.has_value()) {
    check_mps(*dt_bias_, "dt_bias");
    check(dt_bias_->dim() == 2 && dt_bias_->size(0) == nheads && dt_bias_->size(1) == dim &&
              dt_bias_->scalar_type() == at::kFloat,
          "bad dt_bias");
  }
  if (state_batch_indices_.has_value()) {
    check_mps(*state_batch_indices_, "state_batch_indices");
    check(state_batch_indices_->dim() == 1 && state_batch_indices_->size(0) == batch &&
              state_batch_indices_->scalar_type() == at::kInt &&
              state_batch_indices_->is_contiguous(),
          "state_batch_indices must be int32 (batch,)");
  } else {
    check(state.size(0) >= batch, "state has fewer rows than the batch");
  }
  check_mps(out, "out");
  check(out.sizes() == x.sizes() && out.scalar_type() == x.scalar_type(), "bad out");

  const int64_t lanes = std::min<int64_t>(32, std::max<int64_t>(4, next_pow2(dstate)));
  const int64_t nper = next_pow2((dstate + lanes - 1) / lanes);
  StateUpdateParams p{};
  p.batch = batch; p.nheads = nheads; p.dim = dim; p.dstate = dstate; p.ngroups = ngroups;
  p.heads_per_group = nheads / ngroups;
  p.lanes = lanes;
  p.lanes_log2 = log2i(lanes);
  p.total_groups = batch * nheads * dim;
  p.s_b = state.stride(0); p.s_h = state.stride(1); p.s_d = state.stride(2); p.s_n = state.stride(3);
  p.x_b = x.stride(0); p.x_h = x.stride(1); p.x_d = x.stride(2);
  p.dt_b = dt.stride(0); p.dt_h = dt.stride(1); p.dt_d = dt.stride(2);
  p.A_h = A.stride(0); p.A_d = A.stride(1); p.A_n = A.stride(2);
  p.B_b = B.stride(0); p.B_g = B.stride(1); p.B_n = B.stride(2);
  p.C_b = C.stride(0); p.C_g = C.stride(1); p.C_n = C.stride(2);
  if (D_.has_value()) { p.D_h = D_->stride(0); p.D_d = D_->stride(1); }
  if (z_.has_value()) { p.z_b = z_->stride(0); p.z_h = z_->stride(1); p.z_d = z_->stride(2); }
  if (dt_bias_.has_value()) { p.dtb_h = dt_bias_->stride(0); p.dtb_d = dt_bias_->stride(1); }
  p.out_b = out.stride(0); p.out_h = out.stride(1); p.out_d = out.stride(2);
  if (p.total_groups == 0) return;
  check(p.total_groups * lanes < (int64_t(1) << 32), "too many channels for one dispatch");

  Spec s;
  s.has_D = D_.has_value();
  s.has_z = z_.has_value();
  s.has_delta_bias = dt_bias_.has_value();
  s.softplus = dt_softplus;
  s.has_state_idx = state_batch_indices_.has_value();
  const std::string name = std::string("selective_state_update_") + dtype_tag(x.scalar_type()) +
                           "_" + dtype_tag(state.scalar_type()) + "_" + std::to_string(nper);
  id<MTLComputePipelineState> pso = pipeline(name, s);
  TORCH_CHECK(pso.maxTotalThreadsPerThreadgroup >= kUpdateTg,
              "selective_scan: pipeline allows only ", pso.maxTotalThreadsPerThreadgroup,
              " threads per threadgroup");
  const NSUInteger ntg = (NSUInteger)((p.total_groups * lanes + kUpdateTg - 1) / kUpdateTg);
  at::mps::MPSStream *stream = at::mps::getCurrentMPSStream();
  dispatch_sync(stream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      bind_buf(enc, state, 0);
      bind_buf(enc, x, 1);
      bind_buf(enc, dt, 2);
      bind_buf(enc, A, 3);
      bind_buf(enc, B, 4);
      bind_buf(enc, C, 5);
      bind_buf(enc, D_, A, 6);
      bind_buf(enc, z_, x, 7);
      bind_buf(enc, dt_bias_, A, 8);
      bind_buf(enc, state_batch_indices_, A, 9);
      bind_buf(enc, out, 10);
      [enc setBytes:&p length:sizeof(p) atIndex:11];
      [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(kUpdateTg, 1, 1)];
    }
  });
}
