#include <torch/library.h>

#include "registration.h"
#include "torch_binding.h"

// Every op writes into caller-allocated outputs (the Tensor! arguments) and returns
// nothing, so torch.compile traces them without a graph break.
TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
  ops.def(
      "selective_scan_fwd("
      "    Tensor u, Tensor delta, Tensor A, Tensor B, Tensor C, Tensor? D, Tensor? z,"
      "    Tensor? delta_bias, bool delta_softplus, int chunk_len,"
      "    Tensor! out, Tensor! x, Tensor!? out_z) -> ()");

  ops.def(
      "selective_scan_bwd("
      "    Tensor u, Tensor delta, Tensor A, Tensor B, Tensor C, Tensor? D, Tensor? z,"
      "    Tensor? delta_bias, Tensor dout, Tensor x, Tensor? out, bool delta_softplus,"
      "    Tensor! du, Tensor! ddelta, Tensor! dA_part, Tensor! dB_part, Tensor! dC_part,"
      "    Tensor!? dD_part, Tensor!? dz, Tensor!? ddelta_bias_part) -> ()");

  ops.def(
      "selective_state_update("
      "    Tensor! state, Tensor x, Tensor dt, Tensor A, Tensor B, Tensor C, Tensor? D,"
      "    Tensor? z, Tensor? dt_bias, bool dt_softplus, Tensor? state_batch_indices,"
      "    Tensor! out) -> ()");

#if defined(METAL_KERNEL)
  ops.impl("selective_scan_fwd", torch::kMPS, &selective_scan_fwd);
  ops.impl("selective_scan_bwd", torch::kMPS, &selective_scan_bwd);
  ops.impl("selective_state_update", torch::kMPS, &selective_state_update);
#endif
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
