"""
tslu_eikonal.py -- TsLU on the Eikonal equation (signed-distance PINN), unit circle, rounded box and L-shape

============================================================================
  Same formulation, model and loop as the Eikonal experiment of the pSigLU protocol:
  a 3 x 64 MLP u is trained with
        L(u) = (1/N_G) sum u(y_j)^2 + lam_E (1/N_D) sum (||grad u(x_i)|| - 1)^2 + lam_n (1/N_G) sum ||grad u(y_j) - n_j||^2,
  N_D = 2048 domain points resampled every step, N_G = 512 boundary points, lam_E = lam_n = 1,
  Adam lr 1e-3 with cosine annealing, 5000 steps, 10 seeds. The first-order residual
  differentiates through the activation's second derivative exactly once.
  Metrics: sdf_mae (mean |u - u_true| on a 200 x 200 grid), eikonal_res (mean (||grad u|| - 1)^2
  on the grid), surface_err (mean |u| on 4096 boundary points).

  Default activations (--preset paper):
      q-sweep tslu_2d3 tslu_3d4 tslu_7d8 tslu_1 tslu_5d4 tslu_3d2 tslu_7d4, references relu gelu elu,
      the two s = 1/2 points of the (q, s) grid tslu_1_s0.5 tslu_3d2_s0.5 (= LapLU_1/2, pSigLU_2),
      and tslu_learn.   2 shapes x 13 activations x 10 seeds = 260 runs (about 50 s each on the RTX 4050).
  A third shape, lshape (an L-shaped polygon with one concave corner, exact polygon signed distance),
  is available with --shapes lshape; it is not in the default list.

  Outputs in --outdir (default ./results_eikonal):
      checkpoint.jsonl, raw_results.csv (shape, activation, seed, sdf_mae, sdf_mae_signfree, flipped,
      eikonal_res, surface_err, seconds, q_final), summary_<shape>.csv

  USAGE:
      python tslu_eikonal.py
      python tslu_eikonal.py --preset quick --steps 50 --seeds 2 --outdir smoke
============================================================================
"""
import argparse, os, sys, time, json, math, functools
from datetime import datetime, timedelta
import pandas as pd
import torch
import torch.nn as nn

print = functools.partial(print, flush=True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tslu import make_activation, learnable_q_values

PRESETS = {
    "paper": ["tslu_2d3", "tslu_3d4", "tslu_7d8", "tslu_1", "tslu_5d4", "tslu_3d2", "tslu_7d4",
              "relu", "gelu", "elu", "tslu_1_s0.5", "tslu_3d2_s0.5", "tslu_learn"],
    "quick": ["tslu_2d3", "tslu_1", "tslu_learn", "relu"],
}


# ---------------------------------------------------------------------------
# 1.  Shapes (exact signed distance functions)
# ---------------------------------------------------------------------------
def sdf_circle(p, radius=1.0):
    return p.norm(dim=-1) - radius


def sdf_roundedbox(p, half=(0.9, 0.6), r=0.2):
    q = p.abs() - torch.tensor(half, device=p.device, dtype=p.dtype)
    outside = torch.clamp(q, min=0.0).norm(dim=-1)
    inside = torch.clamp(q.max(dim=-1).values, max=0.0)
    return outside + inside - r


# L-shape: a square of side 2.4 centred at the origin with its upper-right quadrant removed,
# vertices counter-clockwise; one concave (re-entrant) corner at the origin.
LSHAPE = [(-1.2, -1.2), (1.2, -1.2), (1.2, 0.0), (0.0, 0.0), (0.0, 1.2), (-1.2, 1.2)]


def _polygon_tensors(p):
    v = torch.tensor(LSHAPE, device=p.device, dtype=p.dtype)
    a = v; b = torch.roll(v, -1, dims=0)                       # edges a_i -> b_i
    return a, b


def polygon_nearest(p):
    """For points p (n, 2): (unsigned distance to the L-shape boundary, inside mask, index of the nearest edge)."""
    a, b = _polygon_tensors(p)
    e = b - a                                                   # (m, 2)
    w = p.unsqueeze(1) - a.unsqueeze(0)                         # (n, m, 2)
    t = ((w * e.unsqueeze(0)).sum(-1) / (e * e).sum(-1).unsqueeze(0)).clamp(0.0, 1.0)
    proj = a.unsqueeze(0) + t.unsqueeze(-1) * e.unsqueeze(0)   # (n, m, 2)
    d2 = ((p.unsqueeze(1) - proj) ** 2).sum(-1)                 # (n, m)
    dmin, imin = d2.min(dim=1)
    # inside test by the even-odd rule (ray to +x); the boundary itself has measure zero
    px, py = p[:, 0:1], p[:, 1:2]
    ax, ay, bx, by = a[:, 0].unsqueeze(0), a[:, 1].unsqueeze(0), b[:, 0].unsqueeze(0), b[:, 1].unsqueeze(0)
    cond = (ay > py) != (by > py)
    xint = ax + (py - ay) * (bx - ax) / (by - ay + 1e-30)
    crossings = (cond & (px < xint)).sum(dim=1)
    inside = (crossings % 2) == 1
    return dmin.clamp(min=0.0).sqrt(), inside, imin


def sdf_lshape(p):
    d, inside, _ = polygon_nearest(p)
    return torch.where(inside, -d, d)


def lshape_normals(p):
    """Outward unit normal of the nearest edge (counter-clockwise polygon: normal = (dy, -dx) / |e|)."""
    a, b = _polygon_tensors(p)
    e = b - a
    n = torch.stack([e[:, 1], -e[:, 0]], dim=-1)
    n = n / n.norm(dim=-1, keepdim=True)
    _, _, imin = polygon_nearest(p)
    return n[imin]


def exact_sdf(shape, p):
    if shape == "circle":
        return sdf_circle(p)
    if shape == "roundedbox":
        return sdf_roundedbox(p)
    if shape == "lshape":
        return sdf_lshape(p)
    raise ValueError(shape)


def sample_surface(shape, n, device, generator):
    if shape == "circle":
        t = torch.rand(n, 1, device=device, generator=generator) * (2 * math.pi)
        return torch.cat([torch.cos(t), torch.sin(t)], dim=-1)
    if shape == "roundedbox":
        p = (torch.rand(n, 2, device=device, generator=generator) * 4.0) - 2.0
        for _ in range(50):                       # Newton projection onto the zero level set
            p = p.detach().requires_grad_(True)
            d = sdf_roundedbox(p)
            g = torch.autograd.grad(d.sum(), p)[0]
            with torch.no_grad():
                p = p - d.unsqueeze(-1) * g / (g.norm(dim=-1, keepdim=True) + 1e-12)
        return p.detach()
    if shape == "lshape":                         # uniform on the perimeter, proportional to edge length
        a, b = _polygon_tensors(torch.zeros(1, 2, device=device))
        e = b - a; L = e.norm(dim=-1); cum = torch.cumsum(L, 0)
        u = torch.rand(n, device=device, generator=generator) * cum[-1]
        i = torch.searchsorted(cum, u).clamp(max=len(L) - 1)
        start = cum[i] - L[i]
        frac = ((u - start) / L[i]).unsqueeze(-1)
        return (a[i] + frac * e[i]).detach()
    raise ValueError(shape)


def surface_normal(shape, p):
    if shape == "lshape":                         # the gradient of a polygon distance is undefined on the boundary itself
        return lshape_normals(p.detach()).detach()
    p = p.detach().requires_grad_(True)
    n = torch.autograd.grad(exact_sdf(shape, p).sum(), p)[0]
    return (n / (n.norm(dim=-1, keepdim=True) + 1e-12)).detach()


# ---------------------------------------------------------------------------
# 2.  Model and one run
# ---------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, act_name, width=64, depth=3):
        super().__init__()
        layers, d_in = [], 2
        for _ in range(depth):
            layers += [nn.Linear(d_in, width), make_activation(act_name)]
            d_in = width
        layers += [nn.Linear(d_in, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def grad_u(model, x, create_graph=True):
    x = x.detach().requires_grad_(True)
    u = model(x)
    g = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u), create_graph=create_graph)[0]
    return (u, g) if create_graph else (u.detach(), g.detach())


def run_one(shape, act_name, seed, steps, lam_eik, lam_nrm, n_dom, n_surf, lr, device):
    torch.manual_seed(seed)
    gen = torch.Generator(device=device); gen.manual_seed(seed)
    model = MLP(act_name).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    surf_pool = sample_surface(shape, max(8192, n_surf), device, gen).detach()
    norm_pool = surface_normal(shape, surf_pool)

    t0 = time.time()
    for _ in range(steps):
        x_dom = (torch.rand(n_dom, 2, device=device, generator=gen) * 4.0) - 2.0
        idx = torch.randint(0, surf_pool.shape[0], (n_surf,), device=device, generator=gen)
        x_srf, n_srf = surf_pool[idx], norm_pool[idx]
        _, g = grad_u(model, x_dom)
        eik = ((g.norm(dim=-1) - 1.0) ** 2).mean()
        u_srf, g_srf = grad_u(model, x_srf)
        surf = (u_srf ** 2).mean()
        nrm = ((g_srf - n_srf) ** 2).sum(dim=-1).mean()
        loss = surf + lam_eik * eik + lam_nrm * nrm
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    seconds = time.time() - t0

    model.eval()
    lin = torch.linspace(-2.0, 2.0, 200, device=device)
    gx, gy = torch.meshgrid(lin, lin, indexing="ij")
    grid = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
    u_pred, g_pred = grad_u(model, grid, create_graph=False)
    u_true = exact_sdf(shape, grid)
    sdf_mae = (u_pred - u_true).abs().mean().item()
    sdf_mae_flipped = (u_pred + u_true).abs().mean().item()
    eik_res = ((g_pred.norm(dim=-1) - 1.0) ** 2).mean().item()
    eval_gen = torch.Generator(device=device); eval_gen.manual_seed(12345)
    x_srf_eval = sample_surface(shape, 4096, device, eval_gen)
    with torch.no_grad():
        surface_err = model(x_srf_eval).abs().mean().item()
    return {"shape": shape, "activation": act_name, "seed": seed, "sdf_mae": sdf_mae,
            "sdf_mae_signfree": min(sdf_mae, sdf_mae_flipped), "flipped": int(sdf_mae_flipped < sdf_mae),
            "eikonal_res": eik_res, "surface_err": surface_err, "seconds": round(seconds, 1),
            "q_final": learnable_q_values(model)}


# ---------------------------------------------------------------------------
# 3.  Checkpoint / output
# ---------------------------------------------------------------------------
FIELDS = ["shape", "activation", "seed", "sdf_mae", "sdf_mae_signfree", "flipped", "eikonal_res", "surface_err", "seconds", "q_final"]


def _key(shape, act, seed):
    return "%s|%s|%d" % (shape, act, seed)


def _hms(s):
    s = int(round(s)); h, m, sec = s // 3600, (s % 3600) // 60, s % 60
    return ("%dh %dm %ds" % (h, m, sec)) if h else (("%dm %ds" % (m, sec)) if m else ("%ds" % sec))


def write_outputs(outdir, rows, shapes, verbose=True):
    df = pd.DataFrame(rows)
    df["q_final"] = df["q_final"].map(lambda d: json.dumps(d) if d else "")
    df.to_csv(os.path.join(outdir, "raw_results.csv"), index=False)
    for sh in shapes:
        d = df[df["shape"] == sh]
        if len(d) == 0:
            continue
        summ = d.groupby("activation").agg(n=("seed", "count"), sdf_mae_mean=("sdf_mae", "mean"), sdf_mae_std=("sdf_mae", "std"),
                                           eik_mean=("eikonal_res", "mean"), eik_std=("eikonal_res", "std"),
                                           surf_mean=("surface_err", "mean"), flipped=("flipped", "sum")).reset_index()
        summ.to_csv(os.path.join(outdir, "summary_%s.csv" % sh), index=False)
        if verbose:
            print("\n=== %s: SDF error x1e-3 (mean +/- std), Eikonal residual x1e-4, surface error x1e-4 ===" % sh)
            for r in summ.sort_values("sdf_mae_mean").itertuples():
                print("  %-16s n=%2d  sdf %6.2f +/- %5.2f   eik %6.2f +/- %5.2f   surf %6.2f   flipped %d"
                      % (r.activation, r.n, 1e3 * r.sdf_mae_mean, 1e3 * r.sdf_mae_std, 1e4 * r.eik_mean, 1e4 * r.eik_std,
                         1e4 * r.surf_mean, r.flipped))


# ---------------------------------------------------------------------------
# 4.  Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="paper", choices=sorted(PRESETS.keys()))
    ap.add_argument("--activations", nargs="+", default=None, help="overrides --preset")
    ap.add_argument("--shapes", nargs="+", default=["circle", "roundedbox"], choices=["circle", "roundedbox", "lshape"])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--lam-eik", type=float, default=1.0)
    ap.add_argument("--lam-nrm", type=float, default=1.0)
    ap.add_argument("--n-dom", type=int, default=2048)
    ap.add_argument("--n-surf", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--outdir", default="./results_eikonal")
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()

    acts = args.activations or PRESETS[args.preset]
    for a in acts:
        make_activation(a)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.outdir, exist_ok=True)
    ckpt = os.path.join(args.outdir, "checkpoint.jsonl")
    if args.fresh and os.path.exists(ckpt):
        os.remove(ckpt); print("(--fresh) removed existing checkpoint")
    print("device = %s | outdir = %s | started %s" % (device, args.outdir, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    print("activations (%d): %s | shapes %s | steps %d" % (len(acts), " ".join(acts), " ".join(args.shapes), args.steps))

    jobs = [(sh, a, s) for s in range(args.seed_start, args.seed_start + args.seeds) for sh in args.shapes for a in acts]
    done, rows = {}, []
    if os.path.exists(ckpt):
        for line in open(ckpt):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if set(r.keys()) != set(FIELDS):
                continue
            done[_key(r["shape"], r["activation"], r["seed"])] = r; rows.append(r)
    total = len(jobs); completed = sum(1 for sh, a, s in jobs if _key(sh, a, s) in done)
    print(("Resuming: %d/%d runs already completed." % (completed, total)) if completed
          else ("Starting fresh: %d runs (about %s at 50 s per run)." % (total, _hms(50 * total))))
    durations = [r["seconds"] for r in rows]
    with open(ckpt, "a") as ck:
        for sh, a, s in jobs:
            k = _key(sh, a, s)
            if k in done:
                continue
            r = run_one(sh, a, s, args.steps, args.lam_eik, args.lam_nrm, args.n_dom, args.n_surf, args.lr, device)
            ck.write(json.dumps(r) + "\n"); ck.flush(); os.fsync(ck.fileno())
            rows.append(r); done[k] = r; completed += 1; durations.append(r["seconds"])
            now = datetime.now(); left = (total - completed) * sum(durations) / len(durations)
            extra = ("  q = " + " ".join("%.3f" % v for _, v in sorted(r["q_final"].items()))) if r["q_final"] else ""
            print("[%s] DONE %s/%s/seed%d: sdf_mae %.5f eik %.5f (%.0f s)%s   progress %d/%d, time left ~%s (est. finish %s)"
                  % (now.strftime("%H:%M:%S"), sh, a, s, r["sdf_mae"], r["eikonal_res"], r["seconds"], extra, completed, total,
                     _hms(left), (now + timedelta(seconds=left)).strftime("%a %H:%M")))
            if completed % len(acts) == 0:
                write_outputs(args.outdir, rows, args.shapes, verbose=False)
    write_outputs(args.outdir, rows, args.shapes)
    print("\nAll done at %s. Results in: %s/" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), args.outdir))


if __name__ == "__main__":
    main()
