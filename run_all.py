"""
run_all.py -- the whole TsLU experimental programme in one resumable command

============================================================================
  Runs, in this order (cheap and informative first):
      1. verify_tslu.py        symbolic / numerical check of every closed form        (seconds)
      2. tslu_timing.py        forward + backward cost per element                    (minutes)
      3. tslu_sobolev.py       Sobolev gradient matching, 12 activations x 3 tasks     (hours)
      4. tslu_eikonal.py       Eikonal PINN, 13 activations x 2 shapes                  (hours)
      5. tslu_compact_cnn.py   compact CNN on CIFAR-10/100, 15 activations            (days)
      6. tslu_resnet18.py      ResNet-18 on CIFAR-100, 6 activations                  (days)
  Every stage is resumable: re-running this command skips finished runs. The CNN stages
  work seed by seed (every activation on every dataset before the next seed), so the job
  can be stopped at any time and the finished seeds form a balanced, paired data set.

  Seeds (defaults are those of the manuscript protocol; reduce them to fit the time):
      --seeds-sobolev 20  --seeds-eikonal 10  --seeds-compact 15  --seeds-resnet 15
  Rough cost on an RTX 4050 Laptop GPU with the defaults:
      Sobolev ~4 h, Eikonal ~4 h, compact CNN ~200 h (15 seeds) / ~70 h (5 seeds),
      ResNet-18 ~60 h (15 seeds) / ~20 h (5 seeds).
  Skip a stage with --skip <name> (names: verify timing sobolev eikonal compact resnet);
  pass extra arguments to one stage with e.g. --compact-args "--preset sweep --datasets cifar100".

  USAGE (from the scripts/ folder, with the PyTorch environment active):
      python run_all.py
      python run_all.py --seeds-compact 5 --seeds-resnet 5
      python run_all.py --skip resnet --compact-args "--preset sweep"
      python run_all.py --smoke          # 2-minute CPU smoke test of every stage (fake data)
============================================================================
"""
import argparse, os, sys, subprocess, shlex, time
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
STAGES = ["verify", "timing", "sobolev", "eikonal", "compact", "resnet"]


def run(cmd, log_path):
    print("\n" + "=" * 78 + "\n[%s] %s\n" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), " ".join(cmd)) + "=" * 78, flush=True)
    with open(log_path, "a") as log:
        log.write("\n# %s\n# %s\n" % (datetime.now().isoformat(), " ".join(cmd)))
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            sys.stdout.write(line); sys.stdout.flush(); log.write(line)
        p.wait()
    if p.returncode != 0:
        print("\nstage failed with exit code %d -- fix the problem and re-run run_all.py (finished runs are kept)" % p.returncode)
        sys.exit(p.returncode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip", nargs="*", default=[], choices=STAGES)
    ap.add_argument("--only", nargs="*", default=None, choices=STAGES, help="run only these stages")
    ap.add_argument("--seeds-sobolev", type=int, default=20)
    ap.add_argument("--seeds-eikonal", type=int, default=10)
    ap.add_argument("--seeds-compact", type=int, default=15)
    ap.add_argument("--seeds-resnet", type=int, default=15)
    ap.add_argument("--results-root", default=os.path.join(HERE, "..", "results"), help="parent folder of every results_* directory")
    ap.add_argument("--data-root", default=os.path.join(HERE, "..", "data"))
    for st in STAGES:
        ap.add_argument("--%s-args" % st, default="", help="extra arguments for the %s stage" % st)
    ap.add_argument("--smoke", action="store_true", help="tiny CPU run of every stage with fake data (about 2 minutes)")
    args = ap.parse_args()

    root = os.path.abspath(args.results_root)
    if args.smoke:
        root = os.path.join(root, "smoke")
    os.makedirs(root, exist_ok=True)
    log_path = os.path.join(root, "run_all_log.txt")
    py = sys.executable
    stages = [s for s in (args.only or STAGES) if s not in args.skip]
    print("run_all.py started %s | python %s | stages: %s | results in %s" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), py, " ".join(stages), root))

    S = {}
    if args.smoke:
        S["timing"] = ["--n", "200000", "--iters", "3", "--warmup", "1"]
        S["sobolev"] = ["--preset", "quick", "--steps", "40", "--log-every", "20", "--seeds", "2"]
        S["eikonal"] = ["--preset", "quick", "--steps", "30", "--seeds", "2"]
        S["compact"] = ["--preset", "quick", "--epochs", "1", "--seeds", "1", "--fake-data", "256"]
        S["resnet"] = ["--preset", "quick", "--epochs", "1", "--seeds", "1", "--fake-data", "64", "--batch-size", "32", "--quiet-epochs"]
    else:
        S["timing"] = []
        S["sobolev"] = ["--seeds", str(args.seeds_sobolev)]
        S["eikonal"] = ["--seeds", str(args.seeds_eikonal)]
        S["compact"] = ["--seeds", str(args.seeds_compact), "--data-root", args.data_root]
        S["resnet"] = ["--seeds", str(args.seeds_resnet), "--data-root", args.data_root]
    script = {"verify": "verify_tslu.py", "timing": "tslu_timing.py", "sobolev": "tslu_sobolev.py",
              "eikonal": "tslu_eikonal.py", "compact": "tslu_compact_cnn.py", "resnet": "tslu_resnet18.py"}
    outdir = {"timing": "results_timing", "sobolev": "results_sobolev", "eikonal": "results_eikonal",
              "compact": "results_compact", "resnet": "results_resnet18"}

    t0 = time.time()
    for st in stages:
        cmd = [py, os.path.join(HERE, script[st])]
        if st in outdir:
            cmd += ["--outdir", os.path.join(root, outdir[st])]
        elif st == "verify":
            cmd += ["--out", os.path.join(root, "verify_tslu_output.txt")]
        cmd += S.get(st, [])
        cmd += shlex.split(getattr(args, "%s_args" % st))
        run(cmd, log_path)
    print("\nrun_all.py finished all requested stages in %.1f h (%s). Next: python stats_tslu.py %s"
          % ((time.time() - t0) / 3600.0, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), root))


if __name__ == "__main__":
    main()
