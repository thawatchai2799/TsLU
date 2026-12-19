"""
tslu_sobolev.py -- TsLU on the Sobolev gradient-matching task (double backpropagation)

============================================================================
  Same task, model and loop as the Sobolev experiment of the LapLU / pSigLU protocol:
  a 3 x 64 MLP fits a smooth target g with the loss
        L = MSE(f, g) + lambda * MSE(df/dx, dg/dx),
  whose gradient term differentiates through the second derivative of the activation.
  Targets: sin1d (sin 3x), gauss1d (exp(-x^2)), sincos2d (sin 2x cos 2y); Adam lr 1e-3,
  8000 steps, 512 training points, 2048 evaluation points, 20 seeds.

  Default activations (--preset paper):
      the q-sweep tslu_2d3 tslu_3d4 tslu_7d8 tslu_1 tslu_5d4 tslu_3d2 tslu_7d4,
      the references relu gelu elu,
      and the support-edge check tslu_0.5 tslu_0.4 (Section 4.4: C^2 is lost at the edge for q <= 1/2).
  Default lambda: 1.0 (use --lams 0.1 0.3 1 3 10 for the full ladder of the earlier papers).
  3 tasks x 12 activations x 20 seeds = 720 short runs (a few hours on a laptop GPU).

  Outputs in --outdir (default ./results_sobolev):
      checkpoint.jsonl, raw_results.csv (task, lam, activation, seed, val_mse, grad_mse, total_loss, seconds),
      history_long.csv, summary_<task>.csv

  USAGE:
      python tslu_sobolev.py
      python tslu_sobolev.py --preset quick --steps 50 --seeds 2 --outdir smoke
============================================================================
"""
import argparse, os, sys, time, json, csv, functools
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

print = functools.partial(print, flush=True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tslu import make_activation, learnable_q_values

PRESETS = {
    "paper": ["tslu_2d3", "tslu_3d4", "tslu_7d8", "tslu_1", "tslu_5d4", "tslu_3d2", "tslu_7d4",
              "relu", "gelu", "elu", "tslu_0.5", "tslu_0.4"],
    "quick": ["tslu_2d3", "tslu_1", "tslu_0.4", "relu"],
}


# ---------------------------------------------------------------------------
# 1.  TARGETS (value + analytic gradient), identical to the earlier scripts
# ---------------------------------------------------------------------------
class Task:
    def __init__(self, name, dim, lo, hi, g, grad):
        self.name, self.dim, self.lo, self.hi, self.g, self.grad = name, dim, lo, hi, g, grad

    def sample(self, n, device, gen):
        return (torch.rand(n, self.dim, generator=gen) * (self.hi - self.lo) + self.lo).to(device)


def build_tasks():
    def g2(x):
        return torch.sin(2.0 * x[:, 0:1]) * torch.cos(2.0 * x[:, 1:2])

    def grad2(x):
        gx = 2.0 * torch.cos(2.0 * x[:, 0:1]) * torch.cos(2.0 * x[:, 1:2])
        gy = -2.0 * torch.sin(2.0 * x[:, 0:1]) * torch.sin(2.0 * x[:, 1:2])
        return torch.cat([gx, gy], dim=1)
    return {
        "sin1d": Task("sin1d", 1, -2.0, 2.0, lambda x: torch.sin(3.0 * x), lambda x: 3.0 * torch.cos(3.0 * x)),
        "gauss1d": Task("gauss1d", 1, -3.0, 3.0, lambda x: torch.exp(-(x ** 2)), lambda x: (-2.0 * x) * torch.exp(-(x ** 2))),
        "sincos2d": Task("sincos2d", 2, -2.0, 2.0, g2, grad2),
    }


class MLP(nn.Module):
    def __init__(self, act_name, in_dim, hidden=64, depth=3):
        super().__init__()
        layers, d = [], in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), make_activation(act_name)]
            d = hidden
        layers += [nn.Linear(d, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------------------
# 2.  TRAIN ONE RUN
# ---------------------------------------------------------------------------
def set_seed(seed):
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model, task, x_eval):
    x = x_eval.clone().requires_grad_(True)
    f = model(x)
    gf = torch.autograd.grad(f.sum(), x, create_graph=False)[0]
    with torch.no_grad():
        val_mse = torch.mean((f.detach() - task.g(x_eval)) ** 2).item()
        grad_mse = torch.mean(torch.sum((gf.detach() - task.grad(x_eval)) ** 2, dim=1)).item()
    return val_mse, grad_mse


def train_one(task, act_name, seed, steps, lam, lr, n_train, n_eval, device, log_every, step_ckpt_dir=None):
    set_seed(seed)
    gen = torch.Generator().manual_seed(seed + 12345)
    model = MLP(act_name, in_dim=task.dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    x_train = task.sample(n_train, device, gen)
    x_eval = task.sample(n_eval, device, torch.Generator().manual_seed(seed + 999))
    g_train, gradg_train = task.g(x_train).detach(), task.grad(x_train).detach()

    start_step, history, ck_path = 1, [], None
    if step_ckpt_dir is not None:
        os.makedirs(step_ckpt_dir, exist_ok=True)
        ck_path = os.path.join(step_ckpt_dir, "step_%s_lam%g_%s_seed%d.pt" % (task.name, lam, act_name, seed))
        if os.path.exists(ck_path):
            try:
                ck = torch.load(ck_path, map_location=device, weights_only=True)
                model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
                start_step, history = ck["step"] + 1, ck.get("history", [])
                print("      (resumed %s/%s/seed%d from step %d/%d)" % (task.name, act_name, seed, start_step, steps))
            except Exception as e:
                print("      (could not load step checkpoint, starting run over: %s)" % e)
                start_step, history = 1, []

    mse = nn.MSELoss()
    for step in range(start_step, steps + 1):
        x = x_train.clone().requires_grad_(True)
        f = model(x)
        gf = torch.autograd.grad(f.sum(), x, create_graph=True)[0]
        loss = mse(f, g_train) + lam * mse(gf, gradg_train)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % log_every == 0 or step == 1:
            v, gm = evaluate(model, task, x_eval)
            history.append({"step": step, "train_loss": round(loss.item(), 6), "val_mse": round(v, 6), "grad_mse": round(gm, 6)})
        if ck_path is not None and (step % log_every == 0 or step == steps):
            tmp = ck_path + ".tmp"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "history": history}, tmp)
            os.replace(tmp, ck_path)
    v, gm = evaluate(model, task, x_eval)
    if ck_path is not None and os.path.exists(ck_path):
        os.remove(ck_path)
    return {"val_mse": v, "grad_mse": gm, "total_loss": v + lam * gm, "history": history,
            "q_final": learnable_q_values(model)}


# ---------------------------------------------------------------------------
# 3.  CHECKPOINT / OUTPUT
# ---------------------------------------------------------------------------
def _job_key(task, lam, act, seed):
    return "%s|%g|%s|%d" % (task, lam, act, seed)


def load_checkpoint(path):
    done, rows = {}, []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not all(k in rec for k in ("task", "lam", "activation", "seed", "grad_mse", "seconds")):
                    continue
                done[_job_key(rec["task"], rec["lam"], rec["activation"], rec["seed"])] = rec; rows.append(rec)
    return done, rows


def append_checkpoint(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n"); f.flush(); os.fsync(f.fileno())


def _fmt_hms(s):
    s = int(round(s)); h, m, sec = s // 3600, (s % 3600) // 60, s % 60
    return ("%dh %dm %ds" % (h, m, sec)) if h else (("%dm %ds" % (m, sec)) if m else ("%ds" % sec))


def write_outputs(outdir, all_rows, verbose=True):
    cols = ("task", "lam", "activation", "seed", "val_mse", "grad_mse", "total_loss", "seconds")
    df = pd.DataFrame([{k: r[k] for k in cols} for r in all_rows])
    df.to_csv(os.path.join(outdir, "raw_results.csv"), index=False)
    for tname in sorted(df["task"].unique()):
        sub = df[df["task"] == tname]
        g = sub.groupby(["lam", "activation"])[["val_mse", "grad_mse"]].agg(["mean", "std", "count"])
        g.to_csv(os.path.join(outdir, "summary_%s.csv" % tname))
        if verbose:
            print("\n=== %s: gradient-matching MSE (mean over seeds) ===" % tname)
            print(sub.groupby(["lam", "activation"])["grad_mse"].mean().map(lambda v: "%.3e" % v).to_string())
    with open(os.path.join(outdir, "history_long.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "lam", "activation", "seed", "step", "train_loss", "val_mse", "grad_mse"])
        for r in all_rows:
            for h in r.get("history", []):
                w.writerow([r["task"], r["lam"], r["activation"], r["seed"], h["step"], h["train_loss"], h["val_mse"], h["grad_mse"]])


# ---------------------------------------------------------------------------
# 4.  MAIN
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="paper", choices=sorted(PRESETS.keys()))
    ap.add_argument("--activations", nargs="+", default=None, help="overrides --preset")
    ap.add_argument("--tasks", nargs="+", default=["sin1d", "gauss1d", "sincos2d"])
    ap.add_argument("--lams", nargs="+", type=float, default=[1.0])
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n-train", type=int, default=512)
    ap.add_argument("--n-eval", type=int, default=2048)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--outdir", default="./results_sobolev")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()

    acts = args.activations or PRESETS[args.preset]
    for a in acts:
        make_activation(a)
    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    os.makedirs(args.outdir, exist_ok=True)
    ckpt_path = os.path.join(args.outdir, "checkpoint.jsonl")
    if args.fresh and os.path.exists(ckpt_path):
        os.remove(ckpt_path); print("(--fresh) removed existing checkpoint")
    print("device = %s | outdir = %s | started %s" % (device, args.outdir, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    print("activations (%d): %s | tasks %s | lambda %s | steps %d" % (len(acts), " ".join(acts), " ".join(args.tasks),
                                                                     " ".join("%g" % l for l in args.lams), args.steps))
    all_tasks = build_tasks()
    jobs = [(t, lam, a, s) for lam in args.lams for s in range(args.seed_start, args.seed_start + args.seeds)
            for t in args.tasks for a in acts]
    done, all_rows = load_checkpoint(ckpt_path)
    total = len(jobs); completed = sum(1 for j in jobs if _job_key(*j) in done)
    print(("Resuming: %d/%d runs already completed." % (completed, total)) if completed else ("Starting fresh: %d runs." % total))

    durations = [r["seconds"] for r in all_rows]
    for (tname, lam, act, seed) in jobs:
        key = _job_key(tname, lam, act, seed)
        if key in done:
            continue
        t0 = time.time()
        r = train_one(all_tasks[tname], act, seed, args.steps, lam, args.lr, args.n_train, args.n_eval, device,
                      args.log_every, step_ckpt_dir=os.path.join(args.outdir, "step_ckpt"))
        dt = time.time() - t0; durations.append(dt)
        rec = {"task": tname, "lam": lam, "activation": act, "seed": seed, "val_mse": r["val_mse"], "grad_mse": r["grad_mse"],
               "total_loss": r["total_loss"], "seconds": round(dt, 2), "history": r["history"], "q_final": r["q_final"]}
        append_checkpoint(ckpt_path, rec); all_rows.append(rec); done[key] = rec; completed += 1
        now = datetime.now(); eta = (total - completed) * sum(durations) / len(durations)
        print("[%s] DONE %s/lam%g/%s/seed%d: val_mse=%.3e grad_mse=%.3e (%s)   progress %d/%d, time left ~%s (est. finish %s)"
              % (now.strftime("%H:%M:%S"), tname, lam, act, seed, r["val_mse"], r["grad_mse"], _fmt_hms(dt), completed, total,
                 _fmt_hms(eta), (now + timedelta(seconds=eta)).strftime("%a %H:%M")))
        if completed % len(acts) == 0:
            write_outputs(args.outdir, all_rows, verbose=False)

    write_outputs(args.outdir, all_rows)
    print("\nAll done at %s. Results in: %s/" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), args.outdir))


if __name__ == "__main__":
    main()
