"""
run_extra4_tslu.py -- the ResNet-18 reference and the two heavy-tailed members trained together in one job,
                      in one resumable command with a progress line

  Stage (resumable; finished runs are never repeated; results_resnet18 of the earlier jobs is NOT touched):
      1. resnet_repeat  tslu_resnet18.py, q = 1 (LapLU), 5/4 and 7/4 (tslu_1, tslu_5d4, tslu_7d4), CIFAR-100,
                        seeds 0-4, 60 epochs, written to a separate folder results_resnet18_repeat, so that
                        (a) the comparison of q = 5/4 and 7/4 with LapLU is available within one job and
                        (b) each of the three members has a cross-job repeat, seed by seed           (15 runs, ~20 h)
      2. stats          stats_tslu.py on the whole results folder (adds table3b_resnet18_repeat.csv and
                        table3c_resnet18_repeat_per_seed.csv; every other table unchanged)              (~2 min)

  usage:  python run_extra4_tslu.py                  (from any folder; results go to <repo>/results)
          python run_extra4_tslu.py --smoke          (CPU check with fake data, a few minutes; writes to results/smoke_extra4)
          python run_extra4_tslu.py --plan           (show what is left, run nothing)
  Stop with Ctrl-C at any time and re-run the same command to continue.  ASCII-only source.
"""
import argparse, os, sys, subprocess, time, json, re
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
EST_SEC = 83 * 60.0
DONE_RE = re.compile(r"\] DONE ")
DUR_RE = re.compile(r"\((?:took )?(?:(\d+)h )?(?:(\d+)m )?(\d+) ?s\)")


def parse_secs(line):
    m = DUR_RE.findall(line)
    if not m:
        return None
    h, mi, se = m[-1]
    return int(h or 0) * 3600 + int(mi or 0) * 60 + int(se)


def ckpt_records(path):
    if not os.path.exists(path):
        return []
    out = []
    for line in open(path, encoding="utf-8", errors="replace"):
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def fmt(sec):
    sec = int(round(sec)); h = sec // 3600; m = (sec % 3600) // 60
    return ("%dh %02dm" % (h, m)) if h else ("%dm" % m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", default=os.path.join(HERE, "..", "results"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--skip-stats", action="store_true")
    ap.add_argument("--data-root", default=os.path.join(HERE, "..", "data"))
    args = ap.parse_args()
    root = os.path.abspath(args.results_root)
    if args.smoke:
        root = os.path.join(root, "smoke_extra4")
    os.makedirs(root, exist_ok=True)
    out = os.path.join(root, "results_resnet18_repeat"); log_path = os.path.join(root, "run_extra4_log.txt")
    py = [sys.executable, "-u"]; S = os.path.join(HERE, "tslu_resnet18.py"); ST = os.path.join(HERE, "stats_tslu.py")
    NEW = ["tslu_1", "tslu_5d4", "tslu_7d4"]
    if args.smoke:
        cmd = py + [S, "--outdir", out, "--activations"] + NEW + ["--epochs", "1", "--seeds", "1", "--fake-data", "64", "--batch-size", "32", "--quiet-epochs"]; total = 3
    else:
        cmd = py + [S, "--outdir", out, "--activations"] + NEW + ["--seeds", "5", "--data-root", args.data_root]; total = 15
    done = min(sum(1 for r in ckpt_records(os.path.join(out, "checkpoint.jsonl")) if r.get("activation") in NEW and r.get("dataset", "cifar100") == "cifar100"), total)
    measured = []

    def overall():
        per = (sum(measured) / len(measured)) if measured else EST_SEC
        left = max(total - done, 0) * per
        return "OVERALL %5.1f%% of %d runs done | time left ~%s | est. finish %s" % (
            100.0 * done / total, total, fmt(left), (datetime.now() + timedelta(seconds=left)).strftime("%a %Y-%m-%d %H:%M"))

    print("run_extra4_tslu.py started %s | results in %s" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), root))
    print("  resnet_repeat %3d runs, %3d already done" % (total, done)); print(overall())
    if args.plan:
        return
    env = dict(os.environ); env["PYTHONIOENCODING"] = "utf-8"
    t0 = time.time()
    stages = [("resnet_repeat", cmd)] + ([] if args.skip_stats else [("stats", py + [ST, root])])
    for st, c in stages:
        print("\n" + "=" * 78 + "\n[%s] stage %s: %s\n" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), st, " ".join(c)) + "=" * 78, flush=True)
        with open(log_path, "a", encoding="utf-8") as log:
            log.write("\n# %s\n# %s\n" % (datetime.now().isoformat(), " ".join(c)))
            p = subprocess.Popen(c, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, encoding="utf-8", errors="replace", env=env)
            for line in p.stdout:
                sys.stdout.write(line); sys.stdout.flush(); log.write(line)
                if st == "resnet_repeat" and DONE_RE.search(line):
                    done += 1; sec = parse_secs(line)
                    if sec is not None:
                        measured.append(sec)
                    msg = "    " + overall() + "\n"; sys.stdout.write(msg); sys.stdout.flush(); log.write(msg)
            p.wait()
        if p.returncode != 0:
            print("\nstage %s failed with exit code %d -- fix the problem and re-run run_extra4_tslu.py (finished runs are kept)" % (st, p.returncode))
            sys.exit(p.returncode)
    print("\nrun_extra4_tslu.py finished in %.1f h at %s." % ((time.time() - t0) / 3600.0, datetime.now().strftime("%Y-%m-%d %H:%M")))
    print("Next: zip results_resnet18_repeat, tables, stats_tslu_output.txt and run_extra4_log.txt (or the whole results folder) and send it.")


if __name__ == "__main__":
    main()
