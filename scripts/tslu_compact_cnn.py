"""
tslu_compact_cnn.py -- TsLU q-sweep, (q, s) grid and learnable q on the compact CNN (CIFAR-10 / CIFAR-100)

============================================================================
  Model, optimiser, data pipeline, batch size, epochs and seeds are those of the pSigLU
  protocol (compact six-convolution CNN with BatchNorm, Adam lr 1e-3, cosine schedule,
  batch 128, 100 epochs, 15 seeds), so that every number is comparable with LapLU (IEEE
  Access 2026) and pSigLU (Symmetry 2026).

  Presets (--preset):
      sweep   the q-sweep at fixed curvature (s = 1):
              tslu_2d3 tslu_3d4 tslu_7d8 tslu_1 tslu_5d4 tslu_3d2 tslu_7d4 + relu gelu elu
      grid    the remaining points of the (q, s) grid {1, 3/2} x {1/2, 1, 2}:
              tslu_1_s0.5 tslu_1_s2 tslu_3d2_s0.5 tslu_3d2_s2     (the s = 1 points are in "sweep")
      learn   one learnable q per layer, initialised at q = 1:  tslu_learn
      paper   sweep + grid + learn in ONE job (default; 15 activations)
      quick   tslu_2d3 tslu_1 tslu_3d2 relu  (for a smoke test; combine with --epochs 1 --seeds 1)

  Job order is seed -> dataset -> activation, so that after any interruption the finished
  seeds form a balanced block (every activation on both datasets) and paired tests remain
  valid on whatever has finished. Every run is checkpointed per epoch and per job;
  re-running the same command resumes.

  For every finished run the script also records (Section 4.5 of the manuscript), on the
  test set and per activation layer, the fraction of pre-activations in the exact dead
  zone z <= -s/(1-q), in the exact identity zone z >= s/(1-q), below zero, and with
  |f'(z)| < 1e-6; and for learnable q the value of q per layer after every epoch.

  Outputs in --outdir (default ./results_compact):
      checkpoint.jsonl        one line per finished run (resume support; includes the history)
      raw_results.csv         dataset, activation, seed, final_acc, best_acc, seconds
      history_long.csv        dataset, activation, seed, epoch, train_loss, test_acc
      activation_stats.csv    dataset, activation, seed, layer, module, n, q, s, frac_dead, frac_identity,
                              frac_negative, frac_grad_tiny
      q_history.csv           dataset, activation, seed, epoch, layer, module, q     (learnable q only)
      summary_<dataset>.csv   mean / std / n of final_acc per activation

  Cost: one run (100 epochs) takes about 29 min on an RTX 4050 Laptop GPU for a TsLU member
  (23 min for ReLU/GELU/ELU). The full default job (15 activations x 2 datasets x 15 seeds)
  is therefore about 200 GPU-hours; use --seeds, --datasets, --activations or --preset to
  cut it, or simply stop the job after enough complete seed blocks.

  USAGE:
      python tslu_compact_cnn.py                                   # paper preset, resumable
      python tslu_compact_cnn.py --preset sweep --seeds 5
      python tslu_compact_cnn.py --preset quick --epochs 1 --seeds 1 --outdir smoke   # smoke test
============================================================================
"""
import argparse, os, sys, time, json, csv, functools
from datetime import datetime, timedelta
import numpy as np
import pandas as pd   # imported up front so a missing package fails before training, not after

print = functools.partial(print, flush=True)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as T

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tslu import make_activation, ActivationStats, learnable_q_values

PRESETS = {
    "sweep": ["tslu_2d3", "tslu_3d4", "tslu_7d8", "tslu_1", "tslu_5d4", "tslu_3d2", "tslu_7d4", "relu", "gelu", "elu"],
    "grid": ["tslu_1_s0.5", "tslu_1_s2", "tslu_3d2_s0.5", "tslu_3d2_s2"],
    "learn": ["tslu_learn"],
    "quick": ["tslu_2d3", "tslu_1", "tslu_3d2", "relu"],
}
PRESETS["paper"] = PRESETS["sweep"] + PRESETS["grid"] + PRESETS["learn"]


# ---------------------------------------------------------------------------
# 1.  MODEL (compact CNN of the LapLU / pSigLU protocol)
# ---------------------------------------------------------------------------
class SmallCNN(nn.Module):
    def __init__(self, act_name, n_classes=10):
        super().__init__()
        def act():
            return make_activation(act_name)
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),    nn.BatchNorm2d(32),  act(),
            nn.Conv2d(32, 32, 3, padding=1),   nn.BatchNorm2d(32),  act(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),   nn.BatchNorm2d(64),  act(),
            nn.Conv2d(64, 64, 3, padding=1),   nn.BatchNorm2d(64),  act(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),  nn.BatchNorm2d(128), act(),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), act(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256), act(),
            nn.Dropout(0.3),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ---------------------------------------------------------------------------
# 2.  DATA (identical to the pSigLU scripts)
# ---------------------------------------------------------------------------
FAKE_DATA = None   # set by --fake-data N: N random images per split instead of CIFAR (smoke tests only)


def get_loaders(dataset, batch_size=128, data_root="./data"):
    if FAKE_DATA:
        n_classes = 100 if dataset == "cifar100" else 10
        g = torch.Generator().manual_seed(0)
        x = torch.randn(FAKE_DATA, 3, 32, 32, generator=g); y = torch.randint(0, n_classes, (FAKE_DATA,), generator=g)
        ds = torch.utils.data.TensorDataset(x, y)
        return (DataLoader(ds, batch_size=batch_size, shuffle=True), DataLoader(ds, batch_size=128), n_classes)
    if dataset == "cifar10":
        mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
        cls, n_classes = torchvision.datasets.CIFAR10, 10
    elif dataset == "cifar100":
        mean, std = (0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)
        cls, n_classes = torchvision.datasets.CIFAR100, 100
    else:
        raise ValueError(dataset)
    tf_train = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(),
                          T.ToTensor(), T.Normalize(mean, std)])
    tf_test = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    train = cls(data_root, train=True, download=True, transform=tf_train)
    test = cls(data_root, train=False, download=True, transform=tf_test)
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=False)
    test_loader = DataLoader(test, batch_size=128, shuffle=False, num_workers=0, pin_memory=False)
    return train_loader, test_loader, n_classes


# ---------------------------------------------------------------------------
# 3.  TRAIN / EVAL
# ---------------------------------------------------------------------------
def set_seed(seed):
    np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item(); total += y.numel()
    return correct / total


@torch.no_grad()
def record_stats(model, loader, device, max_batches=None):
    """Exact-sparsity statistics of every activation layer on the test set (eval mode)."""
    model.eval()
    st = ActivationStats(model)
    with st:
        for bi, (x, y) in enumerate(loader):
            if max_batches is not None and bi >= max_batches:
                break
            model(x.to(device))
    return st.rows()


def train_one(dataset, act_name, seed, epochs, lr, device, epoch_ckpt_dir=None, data_root="./data",
              stats=True, stats_batches=None):
    set_seed(seed)
    train_loader, test_loader, n_classes = get_loaders(dataset, data_root=data_root)
    model = SmallCNN(act_name, n_classes=n_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()

    start_ep, best_acc, ep_ckpt, history, q_hist = 0, 0.0, None, [], []
    if epoch_ckpt_dir is not None:
        os.makedirs(epoch_ckpt_dir, exist_ok=True)
        ep_ckpt = os.path.join(epoch_ckpt_dir, "epoch_%s_%s_seed%d.pt" % (dataset, act_name, seed))
        if os.path.exists(ep_ckpt):
            try:
                state = torch.load(ep_ckpt, map_location=device, weights_only=True)
                model.load_state_dict(state["model"]); opt.load_state_dict(state["opt"])
                sched.load_state_dict(state["sched"])
                start_ep, best_acc = state["epoch"] + 1, state["best_acc"]
                history, q_hist = state.get("history", []), state.get("q_hist", [])
                print("      (resumed %s/%s/seed%d from epoch %d/%d)" % (dataset, act_name, seed, start_ep, epochs))
            except Exception as e:
                print("      (could not load epoch checkpoint, starting run over: %s)" % e)
                start_ep, best_acc, history, q_hist = 0, 0.0, [], []

    for ep in range(start_ep, epochs):
        model.train()
        loss_sum, n_batches = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            loss_sum += loss.item(); n_batches += 1
        sched.step()
        acc = evaluate(model, test_loader, device)
        best_acc = max(best_acc, acc)
        history.append({"epoch": ep, "train_loss": round(loss_sum / max(n_batches, 1), 5), "test_acc": round(acc, 5)})
        qv = learnable_q_values(model)
        if qv:
            q_hist.append({"epoch": ep, "q": {k: round(v, 6) for k, v in qv.items()}})
        if ep_ckpt is not None:
            tmp = ep_ckpt + ".tmp"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "epoch": ep, "best_acc": best_acc, "history": history, "q_hist": q_hist}, tmp)
            os.replace(tmp, ep_ckpt)
    final_acc = evaluate(model, test_loader, device)
    stat_rows = record_stats(model, test_loader, device, stats_batches) if stats else []
    if ep_ckpt is not None and os.path.exists(ep_ckpt):
        os.remove(ep_ckpt)
    return {"final_acc": final_acc, "best_acc": best_acc, "history": history, "q_hist": q_hist,
            "stats": stat_rows, "q_final": learnable_q_values(model)}


# ---------------------------------------------------------------------------
# 4.  CHECKPOINTING
# ---------------------------------------------------------------------------
def _job_key(dataset, act, seed):
    return "%s|%s|%d" % (dataset, act, seed)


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
                if not all(k in rec for k in ("dataset", "activation", "seed", "final_acc", "seconds")):
                    continue
                done[_job_key(rec["dataset"], rec["activation"], rec["seed"])] = rec
                rows.append(rec)
    return done, rows


def append_checkpoint(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n"); f.flush(); os.fsync(f.fileno())


def _fmt_hms(seconds):
    seconds = int(round(seconds)); h = seconds // 3600; m = (seconds % 3600) // 60; s = seconds % 60
    return ("%dh %dm %ds" % (h, m, s)) if h else (("%dm %ds" % (m, s)) if m else ("%ds" % s))


def write_outputs(outdir, all_rows, datasets, verbose=True):
    df = pd.DataFrame([{k: r[k] for k in ("dataset", "activation", "seed", "final_acc", "best_acc", "seconds")} for r in all_rows])
    df.to_csv(os.path.join(outdir, "raw_results.csv"), index=False)
    for dataset in datasets:
        sub = df[df.dataset == dataset]
        if len(sub) == 0:
            continue
        summ = sub.groupby("activation")["final_acc"].agg(["mean", "std", "count"]).reset_index()
        summ["mean"] = 100 * summ["mean"]; summ["std"] = 100 * summ["std"]
        summ = summ.sort_values("mean", ascending=False)
        summ.to_csv(os.path.join(outdir, "summary_%s.csv" % dataset), index=False)
        if verbose:
            print("\n=== %s: test accuracy (%%), mean +/- std over seeds ===" % dataset)
            print(summ.round(2).to_string(index=False))
    with open(os.path.join(outdir, "history_long.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "activation", "seed", "epoch", "train_loss", "test_acc"])
        for r in all_rows:
            for h in r.get("history", []):
                w.writerow([r["dataset"], r["activation"], r["seed"], h["epoch"], h["train_loss"], h["test_acc"]])
    srows = []
    for r in all_rows:
        for s in r.get("stats", []):
            d = dict(dataset=r["dataset"], activation=r["activation"], seed=r["seed"]); d.update(s); srows.append(d)
    if srows:
        pd.DataFrame(srows).to_csv(os.path.join(outdir, "activation_stats.csv"), index=False)
    qrows = []
    for r in all_rows:
        for h in r.get("q_hist", []):
            for li, (mod, q) in enumerate(sorted(h["q"].items(), key=lambda kv: _layer_order(kv[0]))):
                qrows.append(dict(dataset=r["dataset"], activation=r["activation"], seed=r["seed"], epoch=h["epoch"],
                                  layer=li + 1, module=mod, q=q))
    if qrows:
        pd.DataFrame(qrows).to_csv(os.path.join(outdir, "q_history.csv"), index=False)
        qf = pd.DataFrame(qrows)
        last = qf[qf.epoch == qf.epoch.max()]
        if verbose:
            print("\n=== learnable q: final value per layer (median over seeds) ===")
            print(last.groupby(["dataset", "activation", "layer"])["q"].median().round(3).to_string())


def _layer_order(module_name):
    """sort key for module names like 'features.2' / 'classifier.1' (features first, then index)."""
    head, _, idx = module_name.rpartition(".")
    return (0 if head.startswith("features") else 1, int(idx) if idx.isdigit() else 0)


# ---------------------------------------------------------------------------
# 5.  MAIN
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="paper", choices=sorted(PRESETS.keys()))
    ap.add_argument("--activations", nargs="+", default=None, help="overrides --preset")
    ap.add_argument("--datasets", nargs="+", default=["cifar100", "cifar10"])
    ap.add_argument("--seeds", type=int, default=15)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--outdir", default="./results_compact")
    ap.add_argument("--no-stats", action="store_true", help="skip the exact-sparsity statistics")
    ap.add_argument("--stats-batches", type=int, default=None, help="limit the test batches used for the statistics")
    ap.add_argument("--fresh", action="store_true", help="ignore any existing checkpoint")
    ap.add_argument("--fake-data", type=int, default=0, help="smoke test only: N random images instead of CIFAR")
    args = ap.parse_args()

    global FAKE_DATA
    FAKE_DATA = args.fake_data or None
    acts = args.activations or PRESETS[args.preset]
    for a in acts:
        make_activation(a)   # validate every name before the first run
    outdir = args.outdir
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(outdir, exist_ok=True)
    ckpt_path = os.path.join(outdir, "checkpoint.jsonl")
    if args.fresh and os.path.exists(ckpt_path):
        os.remove(ckpt_path); print("(--fresh) removed existing checkpoint")
    print("device = %s | outdir = %s | started %s" % (device, outdir, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    print("activations (%d): %s" % (len(acts), " ".join(acts)))
    if device == "cpu":
        print("WARNING: no CUDA GPU found; the full grid on CPU would take weeks. Check the PyTorch install.")

    jobs = [(dataset, act, seed) for seed in range(args.seed_start, args.seed_start + args.seeds)
            for dataset in args.datasets for act in acts]
    total_jobs = len(jobs)
    done, all_rows = load_checkpoint(ckpt_path)
    n_already = sum(1 for (d, a, s) in jobs if _job_key(d, a, s) in done)
    print(("Resuming: %d/%d runs already completed." % (n_already, total_jobs)) if n_already
          else ("Starting fresh: %d runs to perform (about %s at 29 min per run)." % (total_jobs, _fmt_hms(total_jobs * 29 * 60))))

    durations = [rec["seconds"] for rec in all_rows if "seconds" in rec]
    completed = n_already
    for (dataset, act, seed) in jobs:
        key = _job_key(dataset, act, seed)
        if key in done:
            continue
        t0 = time.time()
        r = train_one(dataset, act, seed, args.epochs, args.lr, device,
                      epoch_ckpt_dir=os.path.join(outdir, "epoch_ckpt"), data_root=args.data_root,
                      stats=not args.no_stats, stats_batches=args.stats_batches)
        dt = time.time() - t0
        durations.append(dt)
        rec = {"dataset": dataset, "activation": act, "seed": seed,
               "final_acc": r["final_acc"], "best_acc": r["best_acc"], "seconds": round(dt, 1),
               "history": r["history"], "q_hist": r["q_hist"], "stats": r["stats"], "q_final": r["q_final"]}
        append_checkpoint(ckpt_path, rec); all_rows.append(rec); done[key] = rec; completed += 1

        now = datetime.now(); avg = sum(durations) / len(durations)
        eta = (total_jobs - completed) * avg
        extra = ""
        if r["q_final"]:
            extra = "  q = " + " ".join("%.3f" % v for _, v in sorted(r["q_final"].items(), key=lambda kv: _layer_order(kv[0])))
        if r["stats"]:
            dead = [s["frac_dead"] for s in r["stats"]]
            if max(dead) > 0:
                extra += "  dead-zone %.1f%%-%.1f%%" % (100 * min(dead), 100 * max(dead))
        print("[%s] DONE %s/%s/seed%d: final=%.4f best=%.4f (took %s)%s"
              % (now.strftime("%Y-%m-%d %H:%M:%S"), dataset, act, seed, r["final_acc"], r["best_acc"], _fmt_hms(dt), extra))
        print("    progress : %d/%d runs (%.1f%%)   time left: ~%s (est. finish %s)"
              % (completed, total_jobs, 100.0 * completed / total_jobs, _fmt_hms(eta),
                 (now + timedelta(seconds=eta)).strftime("%a %Y-%m-%d %H:%M")))
        if completed % len(acts) == 0:      # one (seed, dataset) block finished: refresh the CSV files
            write_outputs(outdir, all_rows, args.datasets, verbose=False)

    write_outputs(outdir, all_rows, args.datasets)
    print("\nAll done at %s. Results in: %s/" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), outdir))
    print("Files: checkpoint.jsonl, raw_results.csv, summary_<dataset>.csv, history_long.csv, activation_stats.csv, q_history.csv")


if __name__ == "__main__":
    main()
