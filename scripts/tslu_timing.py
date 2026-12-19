"""
tslu_timing.py -- forward + backward cost per element of TsLU members against ReLU / GELU / ELU

============================================================================
  Microbenchmark in the manner of Section 4.6 of the pSigLU paper: a tensor of N elements
  (default 2^24) is pushed through the activation, the gradient is back-propagated, and the
  median wall-clock time over --iters repetitions (after --warmup warm-up repetitions) is
  reported in nanoseconds per element, forward only and forward + backward, together with
  the ratio to ReLU. Every activation is measured twice: in eager PyTorch (one kernel launch
  per elementwise operation of the formula) and after torch.compile (the formula fused into
  one kernel by TorchInductor, when a compiler back end is available on the machine), so
  that the cost of the arithmetic can be separated from the cost of the eager composition.

  Default activations: relu gelu elu tslu_2d3 (cubic spline) tslu_1 (exp) tslu_3d2 (rational)
  tslu_7d4 (fractional power) tslu_3d2_s0.5 (pSigLU_2) tslu_learn (smooth kernel, q learnable)

  Output: --outdir/timing.csv (activation, device, n_elements, fwd_ns_per_elem, fwdbwd_ns_per_elem,
          fwd_rel_relu, fwdbwd_rel_relu, and the same four columns with the suffix _compiled)
          and the same table on stdout. --no-compile skips the compiled measurement.
  USAGE:
      python tslu_timing.py
      python tslu_timing.py --n 1000000 --iters 5 --warmup 1 --outdir smoke     (CPU smoke test)
============================================================================
"""
import argparse, os, sys, time
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tslu import make_activation

DEFAULT_ACTS = ["relu", "gelu", "elu", "tslu_2d3", "tslu_1", "tslu_3d2", "tslu_7d4", "tslu_3d2_s0.5", "tslu_learn"]


def _sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def bench(act, x, iters, warmup, device, backward):
    times = []
    for i in range(warmup + iters):
        xx = x.detach().requires_grad_(backward)
        _sync(device); t0 = time.perf_counter()
        y = act(xx)
        if backward:
            y.backward(torch.ones_like(y))
        _sync(device); t1 = time.perf_counter()
        if i >= warmup:
            times.append(t1 - t0)
        if backward:
            for p in act.parameters():
                p.grad = None
    return float(np.median(times))


def try_compile(act, x, device):
    """torch.compile(act) if a back end is available, else None (the reason is printed once)."""
    try:
        c = torch.compile(act)
        xx = x[:4096].detach().requires_grad_(True)
        y = c(xx); y.backward(torch.ones_like(y))
        for p in act.parameters():
            p.grad = None
        _sync(device)
        return c
    except Exception as e:                       # no Triton / no C++ compiler on this machine
        print("  (torch.compile unavailable for %s: %s)" % (type(act).__name__, str(e).splitlines()[0][:120]))
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--activations", nargs="+", default=DEFAULT_ACTS)
    ap.add_argument("--n", type=int, default=2 ** 24)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--outdir", default="./results_timing")
    ap.add_argument("--no-compile", action="store_true", help="skip the torch.compile measurement")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.outdir, exist_ok=True)
    torch.manual_seed(0)
    x = torch.randn(args.n, device=device) * 2.0
    print("device = %s (%s) | n = %d | iters = %d (+%d warm-up)"
          % (device, torch.cuda.get_device_name(0) if device == "cuda" else "cpu", args.n, args.iters, args.warmup))
    rows = []
    for name in args.activations:
        act = make_activation(name).to(device)
        f = bench(act, x, args.iters, args.warmup, device, backward=False)
        fb = bench(act, x, args.iters, args.warmup, device, backward=True)
        row = dict(activation=name, device=device, n_elements=args.n,
                   fwd_ns_per_elem=1e9 * f / args.n, fwdbwd_ns_per_elem=1e9 * fb / args.n,
                   fwd_ns_per_elem_compiled=np.nan, fwdbwd_ns_per_elem_compiled=np.nan)
        msg = "  %-16s eager    fwd %7.3f ns/elem   fwd+bwd %7.3f ns/elem" % (name, row["fwd_ns_per_elem"], row["fwdbwd_ns_per_elem"])
        if not args.no_compile:
            c = try_compile(act, x, device)
            if c is not None:
                fc = bench(c, x, args.iters, args.warmup, device, backward=False)
                fbc = bench(c, x, args.iters, args.warmup, device, backward=True)
                row["fwd_ns_per_elem_compiled"] = 1e9 * fc / args.n
                row["fwdbwd_ns_per_elem_compiled"] = 1e9 * fbc / args.n
                msg += "   compiled fwd %7.3f   fwd+bwd %7.3f" % (row["fwd_ns_per_elem_compiled"], row["fwdbwd_ns_per_elem_compiled"])
        rows.append(row); print(msg)
    df = pd.DataFrame(rows)
    ref = df[df.activation == "relu"]
    if len(ref):
        df["fwd_rel_relu"] = df.fwd_ns_per_elem / float(ref.fwd_ns_per_elem.iloc[0])
        df["fwdbwd_rel_relu"] = df.fwdbwd_ns_per_elem / float(ref.fwdbwd_ns_per_elem.iloc[0])
        # compiled members are compared with the eager (already fused) ReLU kernel, the natural reference
        df["fwd_rel_relu_compiled"] = df.fwd_ns_per_elem_compiled / float(ref.fwd_ns_per_elem.iloc[0])
        df["fwdbwd_rel_relu_compiled"] = df.fwdbwd_ns_per_elem_compiled / float(ref.fwdbwd_ns_per_elem.iloc[0])
    df.to_csv(os.path.join(args.outdir, "timing.csv"), index=False)
    print("\n" + df.round(3).to_string(index=False))
    print("\nwrote %s" % os.path.join(args.outdir, "timing.csv"))


if __name__ == "__main__":
    main()
