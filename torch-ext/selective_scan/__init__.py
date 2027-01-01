from .selective_scan_interface import (
    mamba_inner_fn,
    mamba_inner_ref,
    selective_scan_fn,
    selective_scan_ref,
    use_causal_conv1d,
)
from .selective_state_update import selective_state_update, selective_state_update_ref
from . import _fake  # noqa: F401  (torch.compile support)

falcon_mamba_inner_fn = mamba_inner_fn

__all__ = [
    # same names as mamba_ssm / kernels-community/mamba-ssm
    "selective_scan_fn",
    "mamba_inner_fn",
    "falcon_mamba_inner_fn",
    "selective_state_update",
    # references (pure PyTorch)
    "selective_scan_ref",
    "mamba_inner_ref",
    "selective_state_update_ref",
    # Metal extra
    "use_causal_conv1d",
]
