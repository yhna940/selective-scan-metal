"""Fake (meta) implementations so torch.compile can trace the ops without a graph break.

Every op writes into caller-allocated outputs and returns nothing, so the fake
implementations do nothing.
"""

import torch

from ._ops import add_op_namespace_prefix

_OPS = ("selective_scan_fwd", "selective_scan_bwd", "selective_state_update")


def _noop(*args, **kwargs):
    return None


for _name in _OPS:
    try:
        torch.library.register_fake(add_op_namespace_prefix(_name))(_noop)
    except Exception:  # already registered, or the op library is not a torch library (CPU emulation)
        pass
