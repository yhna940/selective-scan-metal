"""End-to-end check on a real Mamba model: transformers' MambaForCausalLM with and without
the Metal kernels.

Variants (each in a fresh model copy):
  torch        transformers as it runs on a Mac today (PyTorch scan loop, F.conv1d)
  scan         Metal selective scan: mamba_inner_fn for training, selective_scan_fn for prefill,
               selective_state_update for decode (conv stays F.conv1d)
  scan+conv    the above plus the causal-conv1d Metal kernel (--conv1d-dir)

Measures: one training step (forward + backward, loss on random tokens), prefill, greedy
decode tokens/s; checks loss / logits against the torch variant and that greedy decoding gives
the same tokens.

    python dev/e2e_mamba.py --conv1d-dir ~/causal-conv1d-metal --json e2e.json
    python dev/e2e_mamba.py --random   # random weights from the config (no checkpoint download)

The kernels are installed by replacing the module-level functions that
transformers' Mamba code calls (the same names kernels' hub mapping replaces).
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent


def sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()


def load_scan(backend):
    import os

    os.environ["SELECTIVE_SCAN_BACKEND"] = backend
    sys.path.insert(0, str(ROOT / "tests"))
    from kernel_loader import DEVICE, ss

    return ss, DEVICE


def load_conv1d(path):
    """causal-conv1d-metal's dev/build_local.py, under its own module name (this repo's
    dev/build_local.py is already imported as `build_local`)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("cc1d_build_local", Path(path) / "dev" / "build_local.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.load()


def install(mm, originals, ss=None, cc=None):
    """Point transformers' Mamba module at the Metal kernels (None restores the originals)."""
    for name, fn in originals.items():
        setattr(mm, name, fn)
    if ss is not None:
        def scan(hidden_states, dt, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False,
                 return_last_state=False, **kwargs):
            return ss.selective_scan_fn(hidden_states, dt, A, B, C, D, z, delta_bias, delta_softplus,
                                        return_last_state)

        def inner(*args, **kwargs):
            return ss.mamba_inner_fn(*args, **kwargs)

        def update(state, hidden_states, dt, A, B, C, D=None, dt_bias=None, dt_softplus=False, z=None,
                   **kwargs):
            return ss.selective_state_update(state, hidden_states, dt, A, B, C, D=D, z=z,
                                             dt_bias=dt_bias, dt_softplus=dt_softplus)

        mm.mamba_selective_scan = scan
        mm.mamba_inner_fn = inner
        mm.mamba_selective_state_update = update
        ss.use_causal_conv1d(cc)
    if cc is not None:
        def conv_fn(x, weight, bias=None, activation=None, **kwargs):
            return cc.causal_conv1d_fn(x, weight, bias, activation=activation)

        def conv_update(x, conv_state, weight, bias=None, activation=None, **kwargs):
            return cc.causal_conv1d_update(x, conv_state, weight, bias, activation=activation)

        mm.causal_conv1d_fn = conv_fn
        mm.causal_conv1d_update = conv_update


def is_oom(e):
    return isinstance(e, torch.OutOfMemoryError) or "out of memory" in str(e).lower()


def free(dev):
    import gc

    gc.collect()
    if dev.type == "mps":
        torch.mps.empty_cache()


def timeit(fn, dev, warmup=2, iters=5):
    for _ in range(warmup):
        fn()
    sync(dev)
    t = time.perf_counter()
    for _ in range(iters):
        r = fn()
    sync(dev)
    return (time.perf_counter() - t) / iters, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="state-spaces/mamba-130m-hf")
    ap.add_argument("--random", action="store_true", help="random weights from the config")
    ap.add_argument("--backend", default="dev", help="SELECTIVE_SCAN_BACKEND (dev / local / cpu)")
    ap.add_argument("--conv1d-dir", help="checkout of causal-conv1d-metal, for the scan+conv variant")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--train-shapes", default="4x512,2x1024,1x2048")
    ap.add_argument("--decode-tokens", type=int, default=64)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--tiny", action="store_true", help="2-layer, dim 64 model (script smoke test)")
    ap.add_argument("--json")
    args = ap.parse_args()

    from transformers import AutoConfig, MambaForCausalLM
    import transformers.models.mamba.modeling_mamba as mm

    ss, dev = load_scan(args.backend)
    cc = load_conv1d(args.conv1d_dir) if args.conv1d_dir else None
    dtype = getattr(torch, args.dtype)
    torch.manual_seed(0)
    if args.tiny:
        from transformers import MambaConfig

        cfg = MambaConfig(vocab_size=256, hidden_size=64, num_hidden_layers=2, state_size=16,
                          expand=2, conv_kernel=4)
        base = MambaForCausalLM(cfg)
    elif args.random:
        base = MambaForCausalLM(AutoConfig.from_pretrained(args.model))
    else:
        base = MambaForCausalLM.from_pretrained(args.model)
    base = base.to(dev, dtype)
    vocab = base.config.vocab_size
    originals = {n: getattr(mm, n) for n in ("mamba_selective_scan", "mamba_inner_fn",
                                              "mamba_selective_state_update", "causal_conv1d_fn",
                                              "causal_conv1d_update")}
    variants = [("torch", None, None), ("scan", ss, None)]
    if cc is not None:
        variants.append(("scan+conv", ss, cc))

    shapes = [tuple(int(v) for v in s.split("x")) for s in args.train_shapes.split(",")]
    results = {"model": args.model, "dtype": args.dtype, "device": str(dev), "rows": []}
    ref = {}
    for name, s_mod, c_mod in variants:
        install(mm, originals, s_mod, c_mod)
        model = copy.deepcopy(base)
        for b, L in shapes:
            g = torch.Generator().manual_seed(b * 100003 + L)
            ids = torch.randint(0, vocab, (b, L), generator=g).to(dev)
            model.train()

            def step():
                model.zero_grad(set_to_none=True)
                out = model(ids, labels=ids)
                out.loss.backward()
                return out.loss.detach()

            t = loss = grad_norm = logits = None
            try:
                t, loss = timeit(step, dev, iters=args.iters)
                loss = loss.item()
                grad_norm = torch.sqrt(sum((p.grad.float() ** 2).sum() for p in model.parameters()
                                           if p.grad is not None)).item()
            except RuntimeError as e:  # the torch variant keeps every step's state for backward
                if not is_oom(e):
                    raise
            model.zero_grad(set_to_none=True)
            free(dev)
            model.eval()
            try:
                with torch.no_grad():
                    tp, logits = timeit(lambda: model(ids).logits, dev, iters=args.iters)
                logits = logits.float().cpu()
            except RuntimeError as e:
                if not is_oom(e):
                    raise
                tp = None
            free(dev)
            key = (b, L)
            row = dict(variant=name, batch=b, seqlen=L,
                       train_step_s=None if t is None else round(t, 4),
                       prefill_s=None if tp is None else round(tp, 4), loss=loss, grad_norm=grad_norm)
            if name == "torch":
                ref[key] = (loss, logits, grad_norm)
            else:
                l0, lg0, gn0 = ref[key]
                if loss is not None and l0 is not None:
                    row["loss_diff"] = abs(loss - l0)
                    row["grad_norm_rel_diff"] = abs(grad_norm - gn0) / max(gn0, 1e-12)
                if logits is not None and lg0 is not None:
                    row["logits_max_diff"] = (logits - lg0).abs().max().item()
            results["rows"].append(row)
            print(row, flush=True)
        # Greedy decode.
        model.eval()
        prompt = torch.randint(0, vocab, (1, 16), generator=torch.Generator().manual_seed(7)).to(dev)
        with torch.no_grad():
            gen = lambda: model.generate(prompt, max_new_tokens=args.decode_tokens, do_sample=False,
                                         min_new_tokens=args.decode_tokens)
            td, toks = timeit(gen, dev, warmup=1, iters=max(1, args.iters // 2))
        row = dict(variant=name, op="decode", tokens=args.decode_tokens,
                   tokens_per_s=round(args.decode_tokens / td, 2))
        if name == "torch":
            ref["decode"] = toks.cpu()
        else:
            row["same_tokens"] = bool(torch.equal(toks.cpu(), ref["decode"]))
        results["rows"].append(row)
        print(row, flush=True)
        del model
    install(mm, originals)
    # Speedups vs torch.
    by = {(r["variant"], r.get("batch"), r.get("seqlen"), r.get("op")): r for r in results["rows"]}
    for r in results["rows"]:
        if r["variant"] == "torch":
            continue
        base_row = by[("torch", r.get("batch"), r.get("seqlen"), r.get("op"))]
        for k, s in (("train_step_s", "train_speedup"), ("prefill_s", "prefill_speedup")):
            if r.get(k) and base_row.get(k):
                r[s] = round(base_row[k] / r[k], 3)
        if "tokens_per_s" in r:
            r["decode_speedup"] = round(r["tokens_per_s"] / base_row["tokens_per_s"], 3)
    print(json.dumps([r for r in results["rows"] if r["variant"] != "torch"], indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
