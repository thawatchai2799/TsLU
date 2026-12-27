"""
run_extra5_tslu.py -- exact sparsity where it matters: a compact-support member with a smaller dead-zone threshold,
                      trained with its curvature-matched reference in one job, in one resumable command with a progress line

  Stage (resumable; finished runs are never repeated; results_compact of the earlier jobs is NOT touched):
      1. sparse    tslu_compact_cnn.py, TsLU_{2/3, s = 1/2} (tslu_2d3_s0.5: dead zone z <= -1.5 instead of z <= -3,
                   origin curvature 2) and its curvature-matched reference TsLU_{1, s = 1/2} (tslu_1_s0.5, LapLU with
                   b = 1/2, already in the main job and trained again here), CIFAR-10 seeds 0-4 and CIFAR-100 seeds 0-9,
                   100 epochs, with the per-layer exact-sparsity statistics, written to the separate folder
                   results_compact_sparse                                                      (30 runs, ~14 h)
                   --member-only trains only tslu_2d3_s0.5 (15 runs, ~7 h; the comparison then crosses jobs)
      2. stats     stats_tslu.py on the whole results folder (adds table2b_compact_sparse.csv and
                   table_deadzone_compact_sparse.csv; every other table unchanged)                    (~2 min)

  usage:  python run_extra5_tslu.py                  (from any folder; results go to <repo>/results)
          python run_extra5_tslu.py --member-only
          python run_extra5_tslu.py --smoke          (CPU check with fake data, a few minutes; writes to results/smoke_extra5)
          python run_extra5_tslu.py --plan           (show what is left, run nothing)
"""
import argparse, os, sys, subprocess, time, json, re
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
EST_SEC = 29 * 60.0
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
    ap.add_argument("--member-only", action="store_true", help="train only tslu_2d3_s0.5 (15 runs); default trains the reference tslu_1_s0.5 too (30 runs)")
    ap.add_argument("--data-root", default=os.path.join(HERE, "..", "data"))
    args = ap.parse_args()
    root = os.path.abspath(args.results_root)
    if args.smoke:
        root = os.path.join(root, "smoke_extra5")
    os.makedirs(root, exist_ok=True)
    out = os.path.join(root, "results_compact_sparse"); log_path = os.path.join(root, "run_extra5_log.txt")
    py = [sys.executable, "-u"]; S = os.path.join(HERE, "tslu_compact_cnn.py"); ST = os.path.join(HERE, "stats_tslu.py")
    NEW = ["tslu_2d3_s0.5"] if args.member_only else ["tslu_2d3_s0.5", "tslu_1_s0.5"]
    if args.smoke:
        cmds = [py + [S, "--outdir", out, "--activations"] + NEW + ["--datasets", "cifar100", "cifar10", "--epochs", "1", "--seeds", "1", "--fake-data", "64", "--stats-batches", "1"]]
        total = 2 * len(NEW)
    else:
        cmds = [py + [S, "--outdir", out, "--activations"] + NEW + ["--datasets", "cifar100", "cifar10", "--seeds", "5", "--data-root", args.data_root],
                py + [S, "--outdir", out, "--activations"] + NEW + ["--datasets", "cifar100", "--seed-start", "5", "--seeds", "5", "--data-root", args.data_root]]
        total = 15 * len(NEW)
    done = min(sum(1 for r in ckpt_records(os.path.join(out, "checkpoint.jsonl")) if r.get("activation") in NEW and r.get("dataset") in ("cifar100", "cifar10")), total)
    measured = []

    def overall():
        per = (sum(measured) / len(measured)) if measured else EST_SEC
        left = max(total - done, 0) * per
        return "OVERALL %5.1f%% of %d runs done | time left ~%s | est. finish %s" % (
            100.0 * done / total, total, fmt(left), (datetime.now() + timedelta(seconds=left)).strftime("%a %Y-%m-%d %H:%M"))

    print("run_extra5_tslu.py started %s | results in %s" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), root))
    print("  sparse %3d runs, %3d already done" % (total, done)); print(overall())
    if args.plan:
        return
    env = dict(os.environ); env["PYTHONIOENCODING"] = "utf-8"
    t0 = time.time()
    stages = [("sparse", c) for c in cmds] + ([] if args.skip_stats else [("stats", py + [ST, root])])
    for st, c in stages:
        print("\n" + "=" * 78 + "\n[%s] stage %s: %s\n" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), st, " ".join(c)) + "=" * 78, flush=True)
        with open(log_path, "a", encoding="utf-8") as log:
            log.write("\n# %s\n# %s\n" % (datetime.now().isoformat(), " ".join(c)))
            p = subprocess.Popen(c, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, encoding="utf-8", errors="replace", env=env)
            for line in p.stdout:
                sys.stdout.write(line); sys.stdout.flush(); log.write(line)
                if st == "sparse" and DONE_RE.search(line):
                    done += 1; sec = parse_secs(line)
                    if sec is not None:
                        measured.append(sec)
                    msg = "    " + overall() + "\n"; sys.stdout.write(msg); sys.stdout.flush(); log.write(msg)
            p.wait()
        if p.returncode != 0:
            print("\nstage %s failed with exit code %d -- fix the problem and re-run run_extra5_tslu.py (finished runs are kept)" % (st, p.returncode))
            sys.exit(p.returncode)
    print("\nrun_extra5_tslu.py finished in %.1f h at %s." % ((time.time() - t0) / 3600.0, datetime.now().strftime("%Y-%m-%d %H:%M")))
    print("Next: zip results_compact_sparse, tables, stats_tslu_output.txt and run_extra5_log.txt (or the whole results folder) and send it.")


if __name__ == "__main__":
    main()
