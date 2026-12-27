"""
run_extra2_tslu.py -- one more additional experiment, in one resumable command with a progress line

  Stage (resumable; finished runs are never repeated; nothing in the existing results folders is touched):
      1. sobolev_repeat   tslu_sobolev.py, LapLU (tslu_1) on the three Sobolev targets x 20 seeds, trained again in a
                          fresh job, written to results_sobolev_repeat (a new folder), to measure the cross-job
                          spread of the Sobolev reference and to re-test every member of the sweep against it   (60 runs, ~50 min)
      2. stats            stats_tslu.py on the whole results folder (adds table11_sobolev_repeat.csv and
                          table11b_sobolev_vs_repeated_laplu.csv; every other table is regenerated unchanged)      (~2 min)

  usage:  python run_extra2_tslu.py                  (from any folder; results go to <repo>/results)
          python run_extra2_tslu.py --smoke          (CPU check with a tiny run, about a minute; writes to results/smoke_extra2)
          python run_extra2_tslu.py --plan           (show what is left, run nothing)
  Stop with Ctrl-C at any time and re-run the same command to continue.  ASCII-only source.
"""
import argparse, os, sys, subprocess, time, json, re
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
EST_SEC = 48.0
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
    args = ap.parse_args()
    root = os.path.abspath(args.results_root)
    if args.smoke:
        root = os.path.join(root, "smoke_extra2")
    os.makedirs(root, exist_ok=True)
    out = os.path.join(root, "results_sobolev_repeat"); log_path = os.path.join(root, "run_extra2_log.txt")
    py = [sys.executable, "-u"]; S = os.path.join(HERE, "tslu_sobolev.py"); ST = os.path.join(HERE, "stats_tslu.py")
    if args.smoke:
        cmd = py + [S, "--outdir", out, "--activations", "tslu_1", "--steps", "20", "--log-every", "10", "--seeds", "2"]; total = 6
    else:
        cmd = py + [S, "--outdir", out, "--activations", "tslu_1", "--seeds", "20"]; total = 60
    done = min(sum(1 for r in ckpt_records(os.path.join(out, "checkpoint.jsonl")) if r.get("activation") == "tslu_1"), total)
    measured = []

    def overall():
        per = (sum(measured) / len(measured)) if measured else EST_SEC
        left = max(total - done, 0) * per
        return "OVERALL %5.1f%% of %d runs done | time left ~%s | est. finish %s" % (
            100.0 * done / total, total, fmt(left), (datetime.now() + timedelta(seconds=left)).strftime("%a %Y-%m-%d %H:%M"))

    print("run_extra2_tslu.py started %s | results in %s" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), root))
    print("  sobolev_repeat %3d runs, %3d already done" % (total, done)); print(overall())
    if args.plan:
        return
    env = dict(os.environ); env["PYTHONIOENCODING"] = "utf-8"
    t0 = time.time()
    stages = [("sobolev_repeat", cmd)] + ([] if args.skip_stats else [("stats", py + [ST, root])])
    for st, c in stages:
        print("\n" + "=" * 78 + "\n[%s] stage %s: %s\n" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), st, " ".join(c)) + "=" * 78, flush=True)
        with open(log_path, "a", encoding="utf-8") as log:
            log.write("\n# %s\n# %s\n" % (datetime.now().isoformat(), " ".join(c)))
            p = subprocess.Popen(c, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, encoding="utf-8", errors="replace", env=env)
            for line in p.stdout:
                sys.stdout.write(line); sys.stdout.flush(); log.write(line)
                if st == "sobolev_repeat" and DONE_RE.search(line):
                    done += 1; sec = parse_secs(line)
                    if sec is not None:
                        measured.append(sec)
                    msg = "    " + overall() + "\n"; sys.stdout.write(msg); sys.stdout.flush(); log.write(msg)
            p.wait()
        if p.returncode != 0:
            print("\nstage %s failed with exit code %d -- fix the problem and re-run run_extra2_tslu.py (finished runs are kept)" % (st, p.returncode))
            sys.exit(p.returncode)
    print("\nrun_extra2_tslu.py finished in %.1f min at %s." % ((time.time() - t0) / 60.0, datetime.now().strftime("%Y-%m-%d %H:%M")))
    print("Next: zip results_sobolev_repeat, tables, stats_tslu_output.txt and run_extra2_log.txt (or the whole results folder) and send it.")


if __name__ == "__main__":
    main()
