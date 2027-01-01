"""Launch configuration shared by the Python interface and the Metal host code.

selective_scan_metal.mm computes the same numbers (see `scan_config` there);
the Python side needs them to size the partial-sum buffers of the backward
pass. Keep the two in sync.
"""

MAX_DSTATE = 256
THREADS_PER_TG = 128


def scan_config(dim: int, dstate: int, ngroups: int) -> dict:
    if not 1 <= dstate <= MAX_DSTATE:
        raise ValueError(f"selective_scan (Metal) supports dstate between 1 and {MAX_DSTATE}, got {dstate}")
    if ngroups < 1 or dim % ngroups != 0:
        raise ValueError(f"dim ({dim}) must be divisible by the number of B/C groups ({ngroups})")
    lanes = 4
    while lanes < dstate and lanes < 32:
        lanes *= 2
    nper = 1
    while lanes * nper < dstate:
        nper *= 2
    tl = 32 // nper
    max_dpt = THREADS_PER_TG // lanes
    if ngroups == 1:
        dpt = 1
        while dpt < max_dpt and dpt < dim:
            dpt *= 2
    else:
        dims_per_group = dim // ngroups
        dpt = max_dpt
        while dims_per_group % dpt:
            dpt //= 2
    n_dblocks = (dim + dpt - 1) // dpt
    return {
        "lanes": lanes,
        "nper": nper,
        "tl": tl,
        "dims_per_tg": dpt,
        "n_dblocks": n_dblocks,
    }
