"""
run_extra_tslu.py -- the additional experiments of the revision, in one resumable command with an overall progress line

  Stages, in order (each resumable; finished runs are never repeated; the main results are only appended to):
      1. repeat     tslu_compact_cnn.py, LapLU (tslu_1) seed 0 on CIFAR-100 and CIFAR-10 in a fresh job,
                    to measure the run-to-run reproducibility across jobs                           (2 runs,   ~1 h)
      2. sobolev    tslu_sobolev.py, five more members around the C^2 threshold, q = 0.45, 0.52, 0.58, 0.65, 0.7,
                    three targets x 20 seeds, appended to results_sobolev                              (300 runs, ~4 h)
      3. eikonal    tslu_eikonal.py, the third shape (lshape: an L-shaped polygon with a concave corner), the 13
                    activations of the paper preset x 10 seeds, appended to results_eikonal          (130 runs, ~2 h)
      4. learnwide  tslu_compact_cnn.py, learnable q on the wide window 0.3 < q < 2 (tslu_learnw), CIFAR-100 and
                    CIFAR-10, 5 seeds, in results_learnq_wide                                        (10 runs,  ~9 h)
      5. seeds      tslu_compact_cnn.py, seeds 5-9 on CIFAR-100 for all 16 activations of Table 3 (the paper preset
                    plus swish), appended to results_compact                                          (80 runs,  ~39 h)
      6. stats      stats_tslu.py on the whole results folder (tables, figures, report)                            (~2 min)
  The overall line printed after every finished run gives the percentage of the whole programme and the estimated
  date and time of completion. Stop with Ctrl-C at any time and re-run the same command to continue.

  usage:  python run_extra_tslu.py                       (from any folder; results go to <repo>/results)
          python run_extra_tslu.py --smoke               (CPU check of every stage with fake data, a few minutes)
          python run_extra_tslu.py --only seeds          python run_extra_tslu.py --skip seeds
          python run_extra_tslu.py --plan                (show what is left and the time estimate, run nothing)
  ASCII-only source.
"""
import argparse, os, sys, subprocess, time, json, re
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
STAGES = ["repeat", "sobolev", "eikonal", "learnwide", "seeds", "stats"]
EST_SEC = {"repeat": 29 * 60.0, "sobolev": 48.0, "eikonal": 55.0, "learnwide": 57 * 60.0, "seeds": 29 * 60.0, "stats": 120.0}
PAPER_COMPACT = ["tslu_2d3", "tslu_3d4", "tslu_7d8", "tslu_1", "tslu_5d4", "tslu_3d2", "tslu_7d4", "relu", "gelu", "elu",
                 "tslu_1_s0.5", "tslu_1_s2", "tslu_3d2_s0.5", "tslu_3d2_s2", "tslu_learn", "swish"]       # the 16 rows of Table 3
PAPER_EIKONAL = ["tslu_2d3", "tslu_3d4", "tslu_7d8", "tslu_1", "tslu_5d4", "tslu_3d2", "tslu_7d4",
                 "relu", "gelu", "elu", "tslu_1_s0.5", "tslu_3d2_s0.5", "tslu_learn"]                     # the 13 rows of Table 6
NEW_QS = ["tslu_0.45", "tslu_0.52", "tslu_0.58", "tslu_0.65", "tslu_0.7"]
DONE_RE = re.compile(r"\] DONE ")
DUR_RE = re.compile(r"\((?:took )?(?:(\d+)h )?(?:(\d+)m )?(\d+) ?s\)")   # "(took 29m 12s)", "(48s)", "(50 s)", "(1h 2m 3s)"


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
        if not line:
            continue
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
    ap.add_argument("--skip", nargs="*", default=[], choices=STAGES)
    ap.add_argument("--only", nargs="*", default=None, choices=STAGES)
    ap.add_argument("--results-root", default=os.path.join(HERE, "..", "results"), help="parent folder of every results_* directory")
    ap.add_argument("--data-root", default=os.path.join(HERE, "..", "data"))
    ap.add_argument("--smoke", action="store_true", help="tiny CPU run of every stage with fake data (a few minutes)")
    ap.add_argument("--plan", action="store_true", help="print the stages, the runs already done and the time estimate, then exit")
    args = ap.parse_args()
    root = os.path.abspath(args.results_root)
    if args.smoke:
        root = os.path.join(root, "smoke_extra")
    os.makedirs(root, exist_ok=True)
    log_path = os.path.join(root, "run_extra_log.txt")
    py = [sys.executable, "-u"]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    stages = [s for s in (args.only or STAGES) if s not in args.skip]
    C = os.path.join(HERE, "tslu_compact_cnn.py"); S = os.path.join(HERE, "tslu_sobolev.py")
    E = os.path.join(HERE, "tslu_eikonal.py"); ST = os.path.join(HERE, "stats_tslu.py")
    R = lambda sub: os.path.join(root, sub)
    dr = ["--data-root", args.data_root]

    if args.smoke:
        fake = ["--epochs", "1", "--fake-data", "256"]
        plan = {
            "repeat":    [(py + [C, "--outdir", R("results_repeat"), "--activations", "tslu_1", "--seeds", "1", "--datasets", "cifar100", "cifar10"] + fake, 2)],
            "sobolev":   [(py + [S, "--outdir", R("results_sobolev"), "--activations"] + NEW_QS + ["--steps", "20", "--log-every", "10", "--seeds", "1", "--tasks", "sin1d", "sincos2d"], 10)],
            "eikonal":   [(py + [E, "--outdir", R("results_eikonal"), "--shapes", "lshape", "--activations", "tslu_2d3", "tslu_1", "tslu_learn", "--steps", "20", "--seeds", "2"], 6)],
            "learnwide": [(py + [C, "--outdir", R("results_learnq_wide"), "--activations", "tslu_learnw", "--seeds", "2", "--datasets", "cifar100", "cifar10"] + fake, 4)],
            "seeds":     [(py + [C, "--outdir", R("results_compact"), "--activations", "tslu_1", "relu", "tslu_learn", "--seed-start", "5", "--seeds", "2", "--datasets", "cifar100"] + fake, 6)],
            "stats":     [(py + [ST, root], 1)],
        }
    else:
        plan = {
            "repeat":    [(py + [C, "--outdir", R("results_repeat"), "--activations", "tslu_1", "--seeds", "1", "--datasets", "cifar100", "cifar10"] + dr, 2)],
            "sobolev":   [(py + [S, "--outdir", R("results_sobolev"), "--activations"] + NEW_QS + ["--seeds", "20"], 5 * 3 * 20)],
            "eikonal":   [(py + [E, "--outdir", R("results_eikonal"), "--shapes", "lshape", "--activations"] + PAPER_EIKONAL + ["--seeds", "10"], 13 * 10)],
            "learnwide": [(py + [C, "--outdir", R("results_learnq_wide"), "--activations", "tslu_learnw", "--seeds", "5", "--datasets", "cifar100", "cifar10"] + dr, 10)],
            "seeds":     [(py + [C, "--outdir", R("results_compact"), "--activations"] + PAPER_COMPACT + ["--seed-start", "5", "--seeds", "5", "--datasets", "cifar100"] + dr, 16 * 5)],
            "stats":     [(py + [ST, root], 1)],
        }

    # which checkpoint records belong to each stage (so that runs finished by an earlier invocation count as done)
    def belongs(st, r):
        if st == "repeat":
            return r.get("activation") == "tslu_1" and r.get("seed") == 0
        if st == "sobolev":
            return r.get("activation") in NEW_QS
        if st == "eikonal":
            return r.get("shape") == "lshape"
        if st == "learnwide":
            return r.get("activation") == "tslu_learnw"
        if st == "seeds":
            return r.get("dataset") == "cifar100" and r.get("seed", 0) >= 5
        return False
    ckpt_of = {"repeat": R("results_repeat"), "sobolev": R("results_sobolev"), "eikonal": R("results_eikonal"),
               "learnwide": R("results_learnq_wide"), "seeds": R("results_compact")}
    todo = {st: sum(n for _, n in plan[st]) for st in stages}

    def already(st):
        if st == "stats":
            return 0
        recs = ckpt_records(os.path.join(ckpt_of[st], "checkpoint.jsonl"))
        return min(sum(1 for r in recs if belongs(st, r)), todo[st])
    finished = {st: already(st) for st in stages}; measured = {st: [] for st in stages}

    def overall():
        total = sum(todo.values()); done_all = 0; left = 0.0
        for st in stages:
            d = min(finished[st], todo[st]); done_all += d
            per = (sum(measured[st]) / len(measured[st])) if measured[st] else EST_SEC[st]
            left += max(todo[st] - d, 0) * per
        pct = 100.0 * done_all / max(total, 1); now = datetime.now()
        return "OVERALL %5.1f%% of all %d runs done | time left ~%s | est. finish %s" % (
            pct, total, fmt(left), (now + timedelta(seconds=left)).strftime("%a %Y-%m-%d %H:%M"))

    print("run_extra_tslu.py started %s | stages: %s | results in %s" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), " ".join(stages), root))
    for st in stages:
        print("  %-9s %3d runs, %3d already done" % (st, todo[st], finished[st]))
    print(overall())
    if args.plan:
        return
    t_all = time.time()
    for st in stages:
        finished[st] = already(st)
        for cmd, n_runs in plan[st]:
            print("\n" + "=" * 78 + "\n[%s] stage %s: %s\n" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), st, " ".join(cmd)) + "=" * 78, flush=True)
            with open(log_path, "a", encoding="utf-8") as log:
                log.write("\n# %s\n# %s\n" % (datetime.now().isoformat(), " ".join(cmd)))
                p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                     encoding="utf-8", errors="replace", env=env)
                for line in p.stdout:
                    sys.stdout.write(line); sys.stdout.flush(); log.write(line)
                    if DONE_RE.search(line):
                        finished[st] += 1
                        sec = parse_secs(line)
                        if sec is not None:
                            measured[st].append(sec)
                        msg = "    " + overall() + "\n"; sys.stdout.write(msg); sys.stdout.flush(); log.write(msg)
                p.wait()
            if p.returncode != 0:
                print("\nstage %s failed with exit code %d -- fix the problem and re-run run_extra_tslu.py (finished runs are kept)" % (st, p.returncode))
                sys.exit(p.returncode)
        if st == "stats":
            finished[st] = 1
    print("\nrun_extra_tslu.py finished in %.1f h at %s." % ((time.time() - t_all) / 3600.0, datetime.now().strftime("%Y-%m-%d %H:%M")))
    print("Next: zip the whole results folder (results_compact, results_sobolev, results_eikonal, results_learnq_wide, results_repeat,"
          " tables, figures, stats_tslu_output.txt, run_extra_log.txt) and send it.")


if __name__ == "__main__":
    main()
