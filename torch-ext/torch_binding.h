#pragma once

#include <optional>

#include <torch/torch.h>

void selective_scan_fwd(const at::Tensor &u, const at::Tensor &delta, const at::Tensor &A,
                        const at::Tensor &B, const at::Tensor &C,
                        const std::optional<at::Tensor> &D_, const std::optional<at::Tensor> &z_,
                        const std::optional<at::Tensor> &delta_bias_, bool delta_softplus,
                        int64_t chunk_len, at::Tensor &out, at::Tensor &x,
                        const std::optional<at::Tensor> &out_z_);

void selective_scan_bwd(const at::Tensor &u, const at::Tensor &delta, const at::Tensor &A,
                        const at::Tensor &B, const at::Tensor &C,
                        const std::optional<at::Tensor> &D_, const std::optional<at::Tensor> &z_,
                        const std::optional<at::Tensor> &delta_bias_, const at::Tensor &dout,
                        const at::Tensor &x, const std::optional<at::Tensor> &out_,
                        bool delta_softplus, at::Tensor &du, at::Tensor &ddelta,
                        at::Tensor &dA_part, at::Tensor &dB_part, at::Tensor &dC_part,
                        const std::optional<at::Tensor> &dD_part_,
                        const std::optional<at::Tensor> &dz_,
                        const std::optional<at::Tensor> &ddb_part_);

void selective_state_update(at::Tensor &state, const at::Tensor &x, const at::Tensor &dt,
                            const at::Tensor &A, const at::Tensor &B, const at::Tensor &C,
                            const std::optional<at::Tensor> &D_,
                            const std::optional<at::Tensor> &z_,
                            const std::optional<at::Tensor> &dt_bias_, bool dt_softplus,
                            const std::optional<at::Tensor> &state_batch_indices_,
                            at::Tensor &out);
