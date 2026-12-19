"""
tslu_resnet18.py -- TsLU on ResNet-18 (CIFAR variant), SGD + cosine, 60 epochs

============================================================================
  Same architecture and recipe as the ResNet-18 experiment of the pSigLU protocol:
  CIFAR stem (3x3 conv, no max-pool), BasicBlocks, every nonlinearity replaced by the
  chosen activation; SGD (momentum 0.9, Nesterov, weight decay 5e-4), lr 0.1, cosine
  annealing, batch 128, standard augmentation, 60 epochs.
  The theta parameters of learnable-q layers are excluded from weight decay.

  Default grid (--preset paper): cifar100, activations
      tslu_2d3 tslu_1 tslu_3d2 relu gelu tslu_learn        (15 seeds)
  One run takes roughly 40 min on an RTX 4050 Laptop GPU, i.e. about 60 GPU-hours for the
  default grid; --seeds 5 gives a 20-hour exploratory version. Job order is seed -> dataset
  -> activation (balanced blocks); everything is resumable.

  Outputs (same files as tslu_compact_cnn.py) in --outdir, default ./results_resnet18.

  USAGE:
      python tslu_resnet18.py
      python tslu_resnet18.py --seeds 5
      python tslu_resnet18.py --activations tslu_2d3 tslu_1 --datasets cifar10 --epochs 1 --seeds 1 --fake-data 256 --outdir smoke
============================================================================
"""
import argparse, os, sys, time, functools
from datetime import datetime, timedelta
import numpy as np

print = functools.partial(print, flush=True)

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tslu import make_activation, learnable_q_values, no_decay_param_ids
import tslu_compact_cnn as C

PRESETS = {
    "paper": ["tslu_2d3", "tslu_1", "tslu_3d2", "relu", "gelu", "tslu_learn"],
    "quick": ["tslu_2d3", "tslu_1", "relu"],
}


# ---------------------------------------------------------------------------
# 1.  ResNet-18 (CIFAR variant) with injectable activation (as in the pSigLU repository)
# ---------------------------------------------------------------------------
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride, act_name):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.act1 = make_activation(act_name)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.act2 = make_activation(act_name)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes * self.expansion, 1, stride, bias=False),
                nn.BatchNorm2d(planes * self.expansion),
            )

    def forward(self, x):
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return self.act2(out)


class ResNet18(nn.Module):
    def __init__(self, act_name, n_classes=10):
        super().__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)   # CIFAR stem (3x3, no maxpool)
        self.bn1 = nn.BatchNorm2d(64)
        self.act1 = make_activation(act_name)
        self.layer1 = self._make_layer(64, 2, 1, act_name)
        self.layer2 = self._make_layer(128, 2, 2, act_name)
        self.layer3 = self._make_layer(256, 2, 2, act_name)
        self.layer4 = self._make_layer(512, 2, 2, act_name)
        self.fc = nn.Linear(512, n_classes)

    def _make_layer(self, planes, n_blocks, stride, act_name):
        strides = [stride] + [1] * (n_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock(self.in_planes, planes, s, act_name))
            self.in_planes = planes * BasicBlock.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.layer1(out); out = self.layer2(out)
        out = self.layer3(out); out = self.layer4(out)
        out = F.adaptive_avg_pool2d(out, 1).flatten(1)
        return self.fc(out)


# ---------------------------------------------------------------------------
# 2.  DATA (torchvision CIFAR with the standard augmentation; --fake-data for smoke tests)
# ---------------------------------------------------------------------------
def get_loaders(dataset, batch_size, data_root, num_workers):
    if C.FAKE_DATA:
        return C.get_loaders(dataset, batch_size, data_root)
    import torchvision
    import torchvision.transforms as T
    if dataset == "cifar10":
        mean, std, n_classes, DS = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616), 10, torchvision.datasets.CIFAR10
    elif dataset == "cifar100":
        mean, std, n_classes, DS = (0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762), 100, torchvision.datasets.CIFAR100
    else:
        raise ValueError(dataset)
    train_tf = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize(mean, std)])
    test_tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    tr = DS(root=data_root, train=True, download=True, transform=train_tf)
    te = DS(root=data_root, train=False, download=True, transform=test_tf)
    pin = torch.cuda.is_available()
    tl = torch.utils.data.DataLoader(tr, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin)
    vl = torch.utils.data.DataLoader(te, batch_size=256, shuffle=False, num_workers=num_workers, pin_memory=pin)
    return tl, vl, n_classes


# ---------------------------------------------------------------------------
# 3.  TRAIN ONE RUN
# ---------------------------------------------------------------------------
def train_one(dataset, act_name, seed, epochs, lr, device, data_root, batch_size, num_workers, epoch_ckpt_dir,
              stats=True, stats_batches=None, log_epochs=True):
    C.set_seed(seed)
    tl, vl, n_classes = get_loaders(dataset, batch_size, data_root, num_workers)
    model = ResNet18(act_name, n_classes=n_classes).to(device)
    skip = no_decay_param_ids(model)
    groups = [{"params": [p for p in model.parameters() if id(p) not in skip], "weight_decay": 5e-4}]
    if skip:
        groups.append({"params": [p for p in model.parameters() if id(p) in skip], "weight_decay": 0.0})
    opt = torch.optim.SGD(groups, lr=lr, momentum=0.9, nesterov=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()

    start_ep, best_acc, history, q_hist, ep_ckpt = 0, 0.0, [], [], None
    if epoch_ckpt_dir is not None:
        os.makedirs(epoch_ckpt_dir, exist_ok=True)
        ep_ckpt = os.path.join(epoch_ckpt_dir, "epoch_%s_%s_seed%d.pt" % (dataset, act_name, seed))
        if os.path.exists(ep_ckpt):
            try:
                ck = torch.load(ep_ckpt, map_location=device, weights_only=True)
                model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
                start_ep, best_acc = ck["epoch"] + 1, ck["best_acc"]
                history, q_hist = ck.get("history", []), ck.get("q_hist", [])
                print("      (resumed %s/%s/seed%d from epoch %d/%d)" % (dataset, act_name, seed, start_ep, epochs))
            except Exception as e:
                print("      (could not load epoch checkpoint, starting run over: %s)" % e)
                start_ep, best_acc, history, q_hist = 0, 0.0, [], []

    for ep in range(start_ep, epochs):
        model.train(); loss_sum = nb = 0
        for x, y in tl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(x), y)
            loss.backward(); opt.step()
            loss_sum += loss.item(); nb += 1
        sched.step()
        acc = C.evaluate(model, vl, device)
        best_acc = max(best_acc, acc)
        history.append({"epoch": ep, "train_loss": round(loss_sum / max(nb, 1), 5), "test_acc": round(acc, 5)})
        qv = learnable_q_values(model)
        if qv:
            q_hist.append({"epoch": ep, "q": {k: round(v, 6) for k, v in qv.items()}})
        if log_epochs:
            print("        epoch %d/%d  loss=%.4f  test_acc=%.4f" % (ep + 1, epochs, loss_sum / max(nb, 1), acc))
        if ep_ckpt is not None:
            tmp = ep_ckpt + ".tmp"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "epoch": ep, "best_acc": best_acc, "history": history, "q_hist": q_hist}, tmp)
            os.replace(tmp, ep_ckpt)

    final_acc = C.evaluate(model, vl, device)
    stat_rows = C.record_stats(model, vl, device, stats_batches) if stats else []
    if ep_ckpt is not None and os.path.exists(ep_ckpt):
        os.remove(ep_ckpt)
    return {"final_acc": final_acc, "best_acc": best_acc, "history": history, "q_hist": q_hist,
            "stats": stat_rows, "q_final": learnable_q_values(model)}


def _resnet_layer_order(name):
    """sort key for module names of ResNet18: act1 first, then layer1.0.act1, layer1.0.act2, ..."""
    if name == "act1":
        return (0, 0, 0, 0)
    parts = name.split(".")            # layerK.B.actJ
    return (1, int(parts[0][5:]), int(parts[1]), int(parts[2][3:]))


# ---------------------------------------------------------------------------
# 4.  MAIN
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="paper", choices=sorted(PRESETS.keys()))
    ap.add_argument("--activations", nargs="+", default=None, help="overrides --preset")
    ap.add_argument("--datasets", nargs="+", default=["cifar100"])
    ap.add_argument("--seeds", type=int, default=15)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--outdir", default="./results_resnet18")
    ap.add_argument("--no-stats", action="store_true")
    ap.add_argument("--stats-batches", type=int, default=None)
    ap.add_argument("--quiet-epochs", action="store_true", help="do not print a line per epoch")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--fake-data", type=int, default=0, help="smoke test only: N random images instead of CIFAR")
    args = ap.parse_args()

    C.FAKE_DATA = args.fake_data or None
    C._layer_order = _resnet_layer_order          # module-name ordering used by write_outputs for q_history
    acts = args.activations or PRESETS[args.preset]
    for a in acts:
        make_activation(a)
    outdir = args.outdir
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(outdir, exist_ok=True)
    ckpt_path = os.path.join(outdir, "checkpoint.jsonl")
    if args.fresh and os.path.exists(ckpt_path):
        os.remove(ckpt_path); print("(--fresh) removed existing checkpoint")
    print("device = %s | outdir = %s | started %s" % (device, outdir, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    print("activations (%d): %s | epochs %d | SGD lr %g" % (len(acts), " ".join(acts), args.epochs, args.lr))
    if device == "cpu":
        print("WARNING: no CUDA GPU found; ResNet-18 on CPU is impractically slow.")

    jobs = [(ds, a, s) for s in range(args.seed_start, args.seed_start + args.seeds) for ds in args.datasets for a in acts]
    total_jobs = len(jobs)
    done, all_rows = C.load_checkpoint(ckpt_path)
    n_already = sum(1 for (d, a, s) in jobs if C._job_key(d, a, s) in done)
    print(("Resuming: %d/%d runs already completed." % (n_already, total_jobs)) if n_already
          else ("Starting fresh: %d runs to perform (about %s at 40 min per run)." % (total_jobs, C._fmt_hms(total_jobs * 40 * 60))))

    durations = [r["seconds"] for r in all_rows]
    completed = n_already
    for (ds, act, seed) in jobs:
        key = C._job_key(ds, act, seed)
        if key in done:
            continue
        t0 = time.time()
        r = train_one(ds, act, seed, args.epochs, args.lr, device, args.data_root, args.batch_size, args.workers,
                      os.path.join(outdir, "epoch_ckpt"), stats=not args.no_stats, stats_batches=args.stats_batches,
                      log_epochs=not args.quiet_epochs)
        dt = time.time() - t0
        durations.append(dt)
        rec = {"dataset": ds, "activation": act, "seed": seed, "final_acc": r["final_acc"], "best_acc": r["best_acc"],
               "seconds": round(dt, 1), "history": r["history"], "q_hist": r["q_hist"], "stats": r["stats"], "q_final": r["q_final"]}
        C.append_checkpoint(ckpt_path, rec); all_rows.append(rec); done[key] = rec; completed += 1
        now = datetime.now(); avg = sum(durations) / len(durations); eta = (total_jobs - completed) * avg
        extra = ""
        if r["q_final"]:
            qs = [v for _, v in sorted(r["q_final"].items(), key=lambda kv: _resnet_layer_order(kv[0]))]
            extra = "  q: min %.3f median %.3f max %.3f" % (min(qs), float(np.median(qs)), max(qs))
        print("[%s] DONE %s/%s/seed%d: final=%.4f best=%.4f (took %s)%s"
              % (now.strftime("%Y-%m-%d %H:%M:%S"), ds, act, seed, r["final_acc"], r["best_acc"], C._fmt_hms(dt), extra))
        print("    progress : %d/%d runs (%.1f%%)   time left: ~%s (est. finish %s)"
              % (completed, total_jobs, 100.0 * completed / total_jobs, C._fmt_hms(eta),
                 (now + timedelta(seconds=eta)).strftime("%a %Y-%m-%d %H:%M")))
        if completed % len(acts) == 0:
            C.write_outputs(outdir, all_rows, args.datasets, verbose=False)

    C.write_outputs(outdir, all_rows, args.datasets)
    print("\nAll done at %s. Results in: %s/" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), outdir))


if __name__ == "__main__":
    main()
