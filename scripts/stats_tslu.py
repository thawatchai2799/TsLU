"""
stats_tslu.py -- every table and figure of the TsLU manuscript from the raw per-seed results

============================================================================
  usage:  python stats_tslu.py [results_root]        (default: ../results, i.e. the folder run_all.py writes to)

  Reads whatever is present among
      results_compact/   raw_results.csv, activation_stats.csv, q_history.csv
      results_resnet18/  raw_results.csv, activation_stats.csv, q_history.csv
      results_sobolev/   raw_results.csv
      results_eikonal/   raw_results.csv
      results_timing/    timing.csv
  and writes
      stats_tslu_output.txt         the report (also printed)
      tables/table_*.csv            one CSV per table of the manuscript
      figures/fig_*.png / .pdf      error / accuracy against q, learnable-q trajectories, dead-zone fractions

  Tests, as stated in Section 4 of the manuscript: activations trained in the same job are compared with
  two-sided paired tests matched by seed (paired t for accuracies, Wilcoxon signed-rank for error metrics),
  with Holm-Bonferroni correction within each table. The reference of every sweep table is q = 1 (LapLU);
  the (q, s) grid is analysed through its main effects with the seed as the blocking factor.
  Partial result files (fewer seeds, missing activations) are handled: each pair uses the seeds that both
  members have. ASCII-only source.
============================================================================
"""
import os, sys, json
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tslu import parse_name, pretty_name, q_label

R = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"))
TAB = os.path.join(R, "tables"); FIG = os.path.join(R, "figures")
os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)
OUT = []
REF = "tslu_1"                                      # LapLU, the reference of every sweep table
SWEEP = ["tslu_2d3", "tslu_3d4", "tslu_7d8", "tslu_1", "tslu_5d4", "tslu_3d2", "tslu_7d4"]
BASE = ["relu", "gelu", "elu"]
COL = {"sweep": "#534AB7", "ref": "#1D9E75", "base": "#BA7517", "grey": "#777777"}


def say(s=""):
    print(s); OUT.append(s)


def holm(p):
    p = np.asarray(p, float); m = len(p); order = np.argsort(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i]); adj[i] = min(run, 1.0)
    return adj


def fmt_p(p):
    return "<0.001" if p < 0.001 else "%.3f" % p


def load(sub, name):
    path = os.path.join(R, sub, name)
    return pd.read_csv(path) if os.path.exists(path) else None


def q_of(name):
    kind, q, s, learn = parse_name(name)
    return q if (kind == "tslu" and not learn) else None


def s_of(name):
    kind, q, s, learn = parse_name(name)
    return s if kind == "tslu" else None


def paired(P, a, b, kind):
    """paired test between columns a and b of a seed x activation pivot; returns (n, mean diff, ratio of means, p)."""
    if a not in P or b not in P:
        return (0, np.nan, np.nan, np.nan)
    d = P[[a, b]].dropna()
    if len(d) < 2:
        return (len(d), np.nan, np.nan, np.nan)
    if kind == "t":
        p = stats.ttest_rel(d[a], d[b]).pvalue
    else:
        p = stats.wilcoxon(d[a], d[b]).pvalue if (d[a] - d[b]).abs().sum() > 0 else 1.0
    return (len(d), float((d[a] - d[b]).mean()), float(d[b].mean() / d[a].mean()) if d[a].mean() != 0 else np.nan, float(p))


def paired_ci(P, a, b, level=0.95):
    """95% t confidence interval of the mean paired difference a - b (half-width), or nan."""
    if a not in P or b not in P:
        return np.nan
    d = (P[[a, b]].dropna()); d = d[a] - d[b]
    if len(d) < 2:
        return np.nan
    return float(stats.t.ppf(0.5 + level / 2, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))


def activation_order(names):
    def key(n):
        kind, q, s, learn = parse_name(n)
        if kind == "tslu":
            return (0 if s == 1 else 1, s, 2.0 if learn else q)
        return (2, 0, ["relu", "gelu", "elu", "swish"].index(kind))
    return sorted(names, key=key)


# ----------------------------------------------------------------------------- figures
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "figure.dpi": 300, "savefig.dpi": 300, "pdf.fonttype": 42})
    return plt


def fig_vs_q(df, group_col, group, metric, ylabel, fname, title, lower_better):
    """metric against q for the s = 1 members (mean +/- s.d. over seeds), with the references as horizontal lines."""
    plt = _plt()
    d = df[df[group_col] == group]
    rows = []
    for act in SWEEP:
        v = d[d.activation == act][metric]
        if len(v):
            rows.append((q_of(act), v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0, act))
    if len(rows) < 2:
        return
    rows.sort()
    qs = [r[0] for r in rows]; ms = [r[1] for r in rows]; es = [r[2] for r in rows]
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    ax.errorbar(qs, ms, yerr=es, color=COL["sweep"], marker="o", ms=3.5, lw=1.2, capsize=2, label="TsLU$_q$ (s = 1)")
    for qq, mm, _, act in rows:
        if act == "tslu_1":
            ax.plot([qq], [mm], marker="s", ms=6, color=COL["ref"], ls="none", label="q = 1 (LapLU)")
        if act == "tslu_3d2":
            ax.plot([qq], [mm], marker="D", ms=5, color=COL["ref"], ls="none", label="q = 3/2 (pSigLU$_{2,2}$)")
    for act, ls in zip(BASE, ("--", "-.", ":")):
        v = d[d.activation == act][metric]
        if len(v):
            ax.axhline(v.mean(), color=COL["base"], ls=ls, lw=0.9, label=pretty_name(act))
    ax.axvline(1.0, color=COL["grey"], lw=0.5, ls=":")
    ax.set_xlabel("q"); ax.set_ylabel(ylabel); ax.set_title(title, fontsize=9)
    if lower_better:
        ax.set_yscale("log")
    ax.legend(fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname + ".png"), bbox_inches="tight"); fig.savefig(os.path.join(FIG, fname + ".pdf"), bbox_inches="tight")
    plt.close(fig)
    say("  figure written: figures/%s.png" % fname)


# ----------------------------------------------------------------------------- Table 2 / 3: classification sweeps
def classification_table(sub, label, tabname, datasets):
    df = load(sub, "raw_results.csv")
    if df is None:
        say("(%s: no results yet)" % sub); return
    st = load(sub, "activation_stats.csv")
    say("=" * 100); say("%s  test accuracy (%%), mean +/- std over seeds; paired t-test against q = 1 (LapLU), Holm within the table" % label)
    rows = []
    for ds in datasets:
        d = df[df.dataset == ds]
        if len(d) == 0:
            continue
        P = d.pivot(index="seed", columns="activation", values="final_acc") * 100
        for act in activation_order(d.activation.unique()):
            v = P[act].dropna()
            n, delta, _, p = paired(P, act, REF, "t") if act != REF else (len(v), 0.0, 1.0, np.nan)
            ci = paired_ci(P, act, REF) if act != REF else np.nan
            dead = np.nan
            if st is not None:
                s2 = st[(st.dataset == ds) & (st.activation == act)]
                if len(s2):
                    dead = 100 * s2.frac_dead.mean()
            rows.append(dict(dataset=ds, activation=act, label=pretty_name(act), q=q_of(act), s=s_of(act), n=len(v),
                             mean=v.mean(), std=v.std(ddof=1), delta_vs_laplu=delta, ci95_halfwidth=ci, n_paired=n, p=p, dead_zone_pct=dead))
    t = pd.DataFrame(rows)
    mask = t.p.notna()
    t.loc[mask, "p_holm"] = holm(t.loc[mask, "p"])
    t["sig"] = np.where((t.p_holm < 0.05) & mask, "*", "")
    t.to_csv(os.path.join(TAB, tabname), index=False)
    for ds in datasets:
        s = t[t.dataset == ds]
        if len(s) == 0:
            continue
        say("  %s" % ds)
        for r in s.itertuples():
            say("    %-26s n=%2d  %6.2f +/- %4.2f   delta %+5.2f pp  p %-7s Holm %-7s %-2s  dead-zone %s"
                % (r.label, r.n, r.mean, r.std, r.delta_vs_laplu, fmt_p(r.p) if not np.isnan(r.p) else "-",
                   fmt_p(r.p_holm) if not np.isnan(r.p_holm) else "-", r.sig, ("%.2f%%" % r.dead_zone_pct) if not np.isnan(r.dead_zone_pct) else "-"))
        fig_vs_q(df, "dataset", ds, "final_acc", "test accuracy", "fig_%s_%s_vs_q" % (sub.replace("results_", ""), ds),
                 "%s, %s" % (label.split(":")[1].strip() if ":" in label else label, ds), lower_better=False)
    return t


def grid_table(sub, label, datasets):
    """(q, s) grid: q in {1, 3/2} x s in {1/2, 1, 2}; main effects with the seed as block, paired t, Holm."""
    df = load(sub, "raw_results.csv")
    if df is None:
        return
    say("=" * 100); say("%s  (q, s) grid: cell means (%%) and main effects (paired t, Holm within the table)" % label)
    grid = {(1.0, 0.5): "tslu_1_s0.5", (1.0, 1.0): "tslu_1", (1.0, 2.0): "tslu_1_s2",
            (1.5, 0.5): "tslu_3d2_s0.5", (1.5, 1.0): "tslu_3d2", (1.5, 2.0): "tslu_3d2_s2"}
    rows, cells = [], []
    for ds in datasets:
        d = df[df.dataset == ds]
        P = d.pivot(index="seed", columns="activation", values="final_acc") * 100
        present = {k: v for k, v in grid.items() if v in P}
        if len(present) < 4:
            continue
        for (qq, ss), act in sorted(present.items()):
            cells.append(dict(dataset=ds, q=qq, s=ss, activation=act, n=P[act].notna().sum(), mean=P[act].mean(), std=P[act].std(ddof=1)))
        # q effect at each s (3/2 minus 1), s effects at each q (1/2 vs 1, 2 vs 1)
        for ss in (0.5, 1.0, 2.0):
            a, b = grid[(1.5, ss)], grid[(1.0, ss)]
            if a in P and b in P:
                n, delta, _, p = paired(P, a, b, "t")
                rows.append(dict(dataset=ds, effect="q: 3/2 - 1 at s = %g" % ss, n=n, delta=delta, p=p))
        for qq in (1.0, 1.5):
            for ss in (0.5, 2.0):
                a, b = grid[(qq, ss)], grid[(qq, 1.0)]
                if a in P and b in P:
                    n, delta, _, p = paired(P, a, b, "t")
                    rows.append(dict(dataset=ds, effect="s: %g - 1 at q = %s" % (ss, q_label(qq)), n=n, delta=delta, p=p))
        # main effects averaged over the other factor (per seed, then paired t against zero)
        qd = [P[grid[(1.5, ss)]] - P[grid[(1.0, ss)]] for ss in (0.5, 1.0, 2.0) if grid[(1.5, ss)] in P and grid[(1.0, ss)] in P]
        if len(qd) >= 2:
            m = pd.concat(qd, axis=1).dropna().mean(axis=1)
            rows.append(dict(dataset=ds, effect="main effect of q (3/2 - 1, averaged over s)", n=len(m), delta=m.mean(), p=stats.ttest_1samp(m, 0).pvalue if len(m) > 1 else np.nan))
        for ss in (0.5, 2.0):
            sd = [P[grid[(qq, ss)]] - P[grid[(qq, 1.0)]] for qq in (1.0, 1.5) if grid[(qq, ss)] in P and grid[(qq, 1.0)] in P]
            if len(sd) == 2:
                m = pd.concat(sd, axis=1).dropna().mean(axis=1)
                rows.append(dict(dataset=ds, effect="main effect of s (%g - 1, averaged over q)" % ss, n=len(m), delta=m.mean(), p=stats.ttest_1samp(m, 0).pvalue if len(m) > 1 else np.nan))
    if not rows:
        say("  (grid incomplete)"); return
    c = pd.DataFrame(cells); c.to_csv(os.path.join(TAB, "table6_grid_cells_%s.csv" % sub.replace("results_", "")), index=False)
    for ds in c.dataset.unique():
        say("  %s cell means:" % ds)
        say("    " + c[c.dataset == ds].pivot(index="q", columns="s", values="mean").round(2).to_string().replace("\n", "\n    "))
    t = pd.DataFrame(rows); mask = t.p.notna(); t.loc[mask, "p_holm"] = holm(t.loc[mask, "p"]); t["sig"] = np.where((t.p_holm < 0.05) & mask, "*", "")
    t.to_csv(os.path.join(TAB, "table6_grid_effects_%s.csv" % sub.replace("results_", "")), index=False)
    for r in t.itertuples():
        say("    %-9s %-46s n=%2d  delta %+5.2f pp  p %-7s Holm %-7s %s" % (r.dataset, r.effect, r.n, r.delta, fmt_p(r.p), fmt_p(r.p_holm), r.sig))


def learnable_table(sub, label, group_col, metric, kind, higher_better):
    df = load(sub, "raw_results.csv")
    if df is None or "tslu_learn" not in set(df.activation):
        return
    say("=" * 100); say("%s  learnable q: final q per layer (median over seeds) and %s against LapLU and the best fixed q" % (label, metric))
    qh = load(sub, "q_history.csv")
    if qh is not None and len(qh):
        last = qh[qh.epoch == qh.epoch.max()]
        med = last.groupby([group_col, "layer"])["q"].median().unstack("layer")
        med.to_csv(os.path.join(TAB, "table7_learnable_q_%s.csv" % sub.replace("results_", "")))
        say("  final q per layer (median over seeds):")
        say("    " + med.round(3).to_string().replace("\n", "\n    "))
        say("  range over layers: %.3f - %.3f; fraction of layers with q < 1: %.0f%%"
            % (last.q.min(), last.q.max(), 100 * (last.q < 1).mean()))
        fig_q_trajectory(qh, group_col, sub)
    elif "q_final" in df.columns:
        qs = [json.loads(v) for v in df[df.activation == "tslu_learn"].q_final if isinstance(v, str) and v]
        if qs:
            arr = np.array([[d[k] for k in sorted(d)] for d in qs])
            say("  final q per layer (median over seeds): " + " ".join("%.3f" % v for v in np.median(arr, axis=0)))
    rows = []
    for g in df[group_col].unique():
        d = df[df[group_col] == g]
        P = d.pivot(index="seed", columns="activation", values=metric)
        if "tslu_learn" not in P:
            continue
        scale = 100 if metric == "final_acc" else 1
        fixed = [a for a in SWEEP if a in P]
        if not fixed:
            continue
        means = {a: P[a].mean() for a in fixed}
        best = (max if higher_better else min)(means, key=means.get)
        for other, lab in ((REF, "LapLU (q = 1)"), (best, "best fixed q (%s)" % pretty_name(best))):
            n, delta, ratio, p = paired(P, "tslu_learn", other, kind)
            rows.append(dict(group=g, comparison=lab, n=n, learn_mean=P["tslu_learn"].mean() * scale, other_mean=P[other].mean() * scale,
                             delta=delta * scale, ratio=ratio, p=p))
    if rows:
        t = pd.DataFrame(rows); t["p_holm"] = holm(t.p.fillna(1.0)); t["sig"] = np.where(t.p_holm < 0.05, "*", "")
        t.to_csv(os.path.join(TAB, "table7_learnable_vs_fixed_%s.csv" % sub.replace("results_", "")), index=False)
        for r in t.itertuples():
            say("    %-10s learnable %.4g vs %-28s %.4g  (n=%d, delta %+.3g, ratio %.3f, p %s, Holm %s) %s"
                % (r.group, r.learn_mean, r.comparison, r.other_mean, r.n, r.delta, r.ratio, fmt_p(r.p), fmt_p(r.p_holm), r.sig))


def fig_q_trajectory(qh, group_col, sub):
    plt = _plt()
    for g in qh[group_col].unique():
        d = qh[qh[group_col] == g]
        med = d.groupby(["layer", "epoch"])["q"].median().unstack("layer")
        fig, ax = plt.subplots(figsize=(3.6, 2.6))
        cmap = plt.get_cmap("viridis")
        for i, layer in enumerate(med.columns):
            ax.plot(med.index + 1, med[layer], color=cmap(i / max(len(med.columns) - 1, 1)), lw=1.0, label="layer %d" % layer)
        ax.axhline(1.0, color=COL["grey"], lw=0.6, ls=":")
        ax.set_xlabel("epoch"); ax.set_ylabel("q (median over seeds)"); ax.set_title("learnable q, %s" % g, fontsize=9)
        if len(med.columns) <= 8:
            ax.legend(fontsize=6, frameon=False, ncol=2)
        fig.tight_layout()
        fname = "fig_q_trajectory_%s_%s" % (sub.replace("results_", ""), g)
        fig.savefig(os.path.join(FIG, fname + ".png"), bbox_inches="tight"); fig.savefig(os.path.join(FIG, fname + ".pdf"), bbox_inches="tight")
        plt.close(fig)
        say("  figure written: figures/%s.png" % fname)


def deadzone_figure(sub, label):
    st = load(sub, "activation_stats.csv")
    if st is None:
        return
    d = st[st.frac_dead > 0]
    if len(d) == 0:
        return
    say("=" * 100); say("%s  exact dead-zone / identity-zone fractions per layer (%%, mean over seeds), compact-support members" % label)
    g = d.groupby(["dataset", "activation", "layer"])[["frac_dead", "frac_identity", "frac_negative", "frac_grad_tiny"]].mean() * 100
    g.to_csv(os.path.join(TAB, "table_deadzone_%s.csv" % sub.replace("results_", "")))
    say("    " + g.round(2).to_string().replace("\n", "\n    "))
    plt = _plt()
    for ds in d.dataset.unique():
        fig, ax = plt.subplots(figsize=(3.6, 2.6))
        acts = activation_order(d[d.dataset == ds].activation.unique())
        for i, act in enumerate(acts):
            s = g.loc[(ds, act)]
            ax.plot(s.index, s.frac_dead, marker="o", ms=3, lw=1.0, label="%s dead zone" % pretty_name(act), color=plt.get_cmap("viridis")(i / max(len(acts) - 1, 1)))
        ax.set_xlabel("layer"); ax.set_ylabel("pre-activations in the exact dead zone (%)"); ax.set_title(ds, fontsize=9)
        ax.legend(fontsize=6, frameon=False); fig.tight_layout()
        fname = "fig_deadzone_%s_%s" % (sub.replace("results_", ""), ds)
        fig.savefig(os.path.join(FIG, fname + ".png"), bbox_inches="tight"); fig.savefig(os.path.join(FIG, fname + ".pdf"), bbox_inches="tight")
        plt.close(fig)
        say("  figure written: figures/%s.png" % fname)


# ----------------------------------------------------------------------------- Table 4: Sobolev
def sobolev_table():
    df = load("results_sobolev", "raw_results.csv")
    if df is None:
        say("(Sobolev: no results yet)"); return
    say("=" * 100); say("TABLE 4  Sobolev gradient-matching MSE (mean over seeds); ratio to LapLU and Wilcoxon signed-rank against q = 1, Holm within the table")
    rows = []
    for lam in sorted(df.lam.unique()):
        for task in ["sin1d", "gauss1d", "sincos2d"]:
            d = df[(df.task == task) & (df.lam == lam)]
            if len(d) == 0:
                continue
            P = d.pivot(index="seed", columns="activation", values="grad_mse")
            for act in activation_order(d.activation.unique()):
                n, _, ratio, p = paired(P, REF, act, "w") if act != REF else (P[act].notna().sum(), 0, 1.0, np.nan)
                rows.append(dict(lam=lam, task=task, activation=act, label=pretty_name(act), q=q_of(act), n=P[act].notna().sum(),
                                 grad_mse=P[act].mean(), grad_mse_std=P[act].std(ddof=1), val_mse=d[d.activation == act].val_mse.mean(),
                                 ratio_to_laplu=ratio, p=p))
    t = pd.DataFrame(rows); mask = t.p.notna(); t.loc[mask, "p_holm"] = holm(t.loc[mask, "p"]); t["sig"] = np.where((t.p_holm < 0.05) & mask, "*", "")
    t.to_csv(os.path.join(TAB, "table4_sobolev.csv"), index=False)
    for (lam, task), s in t.groupby(["lam", "task"], sort=False):
        say("  lambda = %g, %s" % (lam, task))
        for r in s.itertuples():
            say("    %-26s n=%2d  grad-MSE %.3e +/- %.1e   x%.2f of LapLU  p %-7s Holm %-7s %s"
                % (r.label, r.n, r.grad_mse, r.grad_mse_std, r.ratio_to_laplu, fmt_p(r.p) if not np.isnan(r.p) else "-", fmt_p(r.p_holm) if not np.isnan(r.p_holm) else "-", r.sig))
        if lam == 1.0:
            fig_vs_q(df[df.lam == lam], "task", task, "grad_mse", "gradient-matching MSE", "fig_sobolev_%s_vs_q" % task, "Sobolev, %s" % task, lower_better=True)


# ----------------------------------------------------------------------------- Table 5: Eikonal
def eikonal_table():
    df = load("results_eikonal", "raw_results.csv")
    if df is None:
        say("(Eikonal: no results yet)"); return
    say("=" * 100); say("TABLE 5  Eikonal: SDF error (x1e-3) and residual (x1e-4), mean over seeds; ratio to LapLU, Wilcoxon against q = 1, Holm within each shape x metric (12 tests)")
    rows = []
    for shape in ["circle", "roundedbox"]:
        d = df[df["shape"] == shape]
        if len(d) == 0:
            continue
        for met, scale in (("sdf_mae", 1e3), ("eikonal_res", 1e4)):
            P = d.pivot(index="seed", columns="activation", values=met)
            for act in activation_order(d.activation.unique()):
                n, _, ratio, p = paired(P, REF, act, "w") if act != REF else (P[act].notna().sum(), 0, 1.0, np.nan)
                rows.append(dict(shape=shape, metric=met, activation=act, label=pretty_name(act), q=q_of(act), s=s_of(act), n=P[act].notna().sum(),
                                 mean=P[act].mean() * scale, std=P[act].std(ddof=1) * scale, ratio_to_laplu=ratio, p=p,
                                 flipped=int(d[d.activation == act].flipped.sum())))
    t = pd.DataFrame(rows); mask = t.p.notna()
    # Holm family = one shape x one metric (12 tests): with 10 seeds the smallest attainable two-sided
    # Wilcoxon p is 2/2^10 = 0.00195, so a family of 48 tests could never reach 0.05 (floor 0.094)
    for (shape, met), idx in t[mask].groupby(["shape", "metric"]).groups.items():
        t.loc[idx, "p_holm"] = holm(t.loc[idx, "p"])
    t["sig"] = np.where((t.p_holm < 0.05) & mask, "*", "")
    t.to_csv(os.path.join(TAB, "table5_eikonal.csv"), index=False)
    for (shape, met), s in t.groupby(["shape", "metric"], sort=False):
        say("  %s, %s" % (shape, met))
        for r in s.itertuples():
            say("    %-26s n=%2d  %7.3f +/- %6.3f   x%.2f of LapLU  p %-7s Holm %-7s %-2s flipped %d"
                % (r.label, r.n, r.mean, r.std, r.ratio_to_laplu, fmt_p(r.p) if not np.isnan(r.p) else "-", fmt_p(r.p_holm) if not np.isnan(r.p_holm) else "-", r.sig, r.flipped))
    for shape in ["circle", "roundedbox"]:
        fig_vs_q(df, "shape", shape, "sdf_mae", "SDF error (MAE)", "fig_eikonal_%s_vs_q" % shape, "Eikonal, %s" % shape, lower_better=True)
    # the s = 1/2 points: curvature effect inside the family (q = 1: LapLU_1/2 vs LapLU; q = 3/2: pSigLU_2 vs pSigLU_2,2)
    rows = []
    for shape in ["circle", "roundedbox"]:
        d = df[df["shape"] == shape]
        for met in ("sdf_mae", "eikonal_res"):
            P = d.pivot(index="seed", columns="activation", values=met)
            for a, b, lab in (("tslu_1_s0.5", "tslu_1", "s = 1/2 vs 1 at q = 1"), ("tslu_3d2_s0.5", "tslu_3d2", "s = 1/2 vs 1 at q = 3/2"),
                              ("tslu_3d2_s0.5", "tslu_1_s0.5", "q = 3/2 vs 1 at s = 1/2"), ("tslu_3d2", "tslu_1", "q = 3/2 vs 1 at s = 1")):
                n, _, ratio, p = paired(P, a, b, "w")
                if n:
                    rows.append(dict(shape=shape, metric=met, contrast=lab, n=n, ratio_b_over_a=ratio, p=p))
    if rows:
        t = pd.DataFrame(rows); t["p_holm"] = holm(t.p); t["sig"] = np.where(t.p_holm < 0.05, "*", "")
        t.to_csv(os.path.join(TAB, "table6_eikonal_grid.csv"), index=False)
        say("  (q, s) contrasts on the Eikonal task (ratio second/first, Wilcoxon, Holm across these %d tests):" % len(t))
        for r in t.itertuples():
            say("    %-10s %-12s %-26s n=%2d  ratio %.3f  p %-7s Holm %-7s %s" % (r.shape, r.metric, r.contrast, r.n, r.ratio_b_over_a, fmt_p(r.p), fmt_p(r.p_holm), r.sig))


# ----------------------------------------------------------------------------- Table 8: timing
def timing_table():
    df = load("results_timing", "timing.csv")
    if df is None:
        say("(timing: no results yet)"); return
    say("=" * 100); say("TABLE 8  forward + backward time per element (ns) and ratio to ReLU (%s); eager PyTorch and, when measured, torch.compile" % df.device.iloc[0])
    df["label"] = df.activation.map(pretty_name)
    cols = ["label", "activation", "fwd_ns_per_elem", "fwdbwd_ns_per_elem", "fwd_rel_relu", "fwdbwd_rel_relu"]
    has_c = "fwdbwd_ns_per_elem_compiled" in df.columns and df.fwdbwd_ns_per_elem_compiled.notna().any()
    if has_c:
        cols += ["fwd_ns_per_elem_compiled", "fwdbwd_ns_per_elem_compiled", "fwd_rel_relu_compiled", "fwdbwd_rel_relu_compiled"]
    df[cols].to_csv(os.path.join(TAB, "table8_timing.csv"), index=False)
    for r in df.itertuples():
        line = "    %-26s eager: fwd %6.3f ns (x%.2f)   fwd+bwd %6.3f ns (x%.2f)" % (r.label, r.fwd_ns_per_elem, r.fwd_rel_relu, r.fwdbwd_ns_per_elem, r.fwdbwd_rel_relu)
        if has_c and not np.isnan(r.fwdbwd_ns_per_elem_compiled):
            line += "   compiled: fwd %6.3f ns (x%.2f)   fwd+bwd %6.3f ns (x%.2f)" % (r.fwd_ns_per_elem_compiled, r.fwd_rel_relu_compiled, r.fwdbwd_ns_per_elem_compiled, r.fwdbwd_rel_relu_compiled)
        say(line)


# ----------------------------------------------------------------------------- main
def main():
    say("stats_tslu.py  results root: %s" % R)
    classification_table("results_compact", "TABLE 2: compact CNN", "table2_compact.csv", ["cifar10", "cifar100"])
    classification_table("results_resnet18", "TABLE 3: ResNet-18", "table3_resnet18.csv", ["cifar10", "cifar100"])
    sobolev_table()
    eikonal_table()
    grid_table("results_compact", "TABLE 6: compact CNN", ["cifar10", "cifar100"])
    learnable_table("results_compact", "TABLE 7: compact CNN", "dataset", "final_acc", "t", True)
    learnable_table("results_resnet18", "TABLE 7: ResNet-18", "dataset", "final_acc", "t", True)
    learnable_table("results_eikonal", "TABLE 7: Eikonal", "shape", "sdf_mae", "w", False)
    deadzone_figure("results_compact", "SECTION 4.5: compact CNN")
    deadzone_figure("results_resnet18", "SECTION 4.5: ResNet-18")
    timing_table()
    with open(os.path.join(R, "stats_tslu_output.txt"), "w") as f:
        f.write("\n".join(OUT) + "\n")
    print("\nreport written to %s; tables in %s; figures in %s" % (os.path.join(R, "stats_tslu_output.txt"), TAB, FIG))


if __name__ == "__main__":
    main()
