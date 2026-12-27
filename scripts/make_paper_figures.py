"""Result figures (Figures 4-8 of the manuscript) from the tables and histories written by stats_tslu.py.

Usage:  python make_paper_figures.py [results_dir]      (default ../results; output in <results_dir>/figures/paper/)
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
TAB = os.path.join(RES, "tables"); OUT = os.path.join(RES, "figures", "paper"); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 8, "savefig.dpi": 600, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
PUR, GRN, ORG, GREY = "#534AB7", "#1D9E75", "#8A4B08", "#777777"
SWEEP = ["tslu_2d3", "tslu_3d4", "tslu_7d8", "tslu_1", "tslu_5d4", "tslu_3d2", "tslu_7d4"]
FINE = ["tslu_0.4", "tslu_0.45", "tslu_0.5", "tslu_0.52", "tslu_0.55", "tslu_0.58", "tslu_0.6", "tslu_0.65", "tslu_0.7"]
QS = {"tslu_2d3": 2 / 3, "tslu_3d4": 0.75, "tslu_7d8": 0.875, "tslu_1": 1.0, "tslu_5d4": 1.25, "tslu_3d2": 1.5, "tslu_7d4": 1.75}
QS.update({m: float(m.split("_")[1]) for m in FINE})
REFS = [("relu", "ReLU", "--"), ("gelu", "GELU", "-."), ("elu", "ELU", ":"), ("swish", "SiLU", (0, (5, 1.5, 1, 1.5, 1, 1.5)))]
LAB_SWEEP = "TsLU$_q$ (s = 1), mean $\\pm$ s.d."; LAB_FINE = "q = 0.4-0.7 around the C$^2$ threshold (Section IV-D)"

def refline(ax, y, ls, lab): ax.axhline(y, color=ORG, lw=1.1, ls=ls, label=lab)

def path(ax, df, col, err, members, open_markers=()):
    d = df.set_index("activation")
    qs = [QS[m] for m in members]; ys = [d.loc[m, col] for m in members]; es = [d.loc[m, err] for m in members]
    ax.errorbar(qs, ys, yerr=es, color=PUR, lw=1.1, marker="o", ms=3.5, capsize=2, elinewidth=0.8, ls="-", label=LAB_SWEEP)
    if "tslu_1" in members:
        ax.plot([1.0], [d.loc["tslu_1", col]], marker="s", ms=6.5, color=GRN, ls="none", label="q = 1 (LapLU)", zorder=4)
    if "tslu_3d2" in members:
        ax.plot([1.5], [d.loc["tslu_3d2", col]], marker="D", ms=5.5, color=GRN, ls="none", label="q = 3/2 (pSigLU$_{2,2}$)", zorder=4)
    om = [m for m in open_markers if m in d.index]
    if om:
        qs = [QS[m] for m in om]; ys = [d.loc[m, col] for m in om]; es = [d.loc[m, err] for m in om]
        ax.errorbar(qs, ys, yerr=es, color=PUR, marker="o", ms=4, mfc="white", capsize=2, elinewidth=0.8, ls=":", lw=0.8, label=LAB_FINE)

def legend_below(fig, axes, order, ncol=4):
    h, l = {}, []
    for ax in axes:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in h: h[ll] = hh; l.append(ll)
    l = [x for x in order if x in h]
    fig.legend([h[x] for x in l], l, loc="lower center", ncol=ncol, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.02),
               handletextpad=0.5, columnspacing=1.4)

# ------------------------------------------------------------------ Figure 4: accuracy vs q
c = pd.read_csv(TAB + "/table2_compact.csv"); r = pd.read_csv(TAB + "/table3_resnet18.csv")
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.55))
for ax, (df, title, members) in zip(axes, [(c[c.dataset == "cifar10"], "compact network, CIFAR-10 (5 seeds)", SWEEP),
                                           (c[c.dataset == "cifar100"], "compact network, CIFAR-100 (10 seeds)", SWEEP),
                                           (r, "ResNet-18, CIFAR-100 (5 seeds)", [m for m in SWEEP if m in set(r.activation)])]):
    path(ax, df, "mean", "std", members)
    d = df.set_index("activation")
    for key, lab, ls in REFS:
        if key in d.index: refline(ax, d.loc[key, "mean"], ls, lab)
    ax.set_title(title, fontsize=8); ax.set_xlabel("q"); ax.set_ylabel("test accuracy (%)")
    ax.axvline(1, color=GREY, lw=0.5, ls=":")
    ax.set_xticks([0.75, 1.0, 1.25, 1.5, 1.75] if len(members) >= 5 else [0.8, 1.0, 1.2, 1.4])
legend_below(fig, axes, [LAB_SWEEP, "q = 1 (LapLU)", "q = 3/2 (pSigLU$_{2,2}$)", "ReLU", "GELU", "ELU", "SiLU"])
fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=1.2); fig.savefig(os.path.join(OUT, "fig4.png"), bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ Figure 5: Sobolev vs q
s = pd.read_csv(TAB + "/table4_sobolev.csv")
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.75))
for ax, task in zip(axes, ["sin1d", "gauss1d", "sincos2d"]):
    df = s[s.task == task]
    path(ax, df, "grad_mse", "grad_mse_std", SWEEP, open_markers=FINE)
    d = df.set_index("activation")
    for key, lab, ls in REFS:
        if key in d.index: refline(ax, d.loc[key, "grad_mse"], ls, lab)
    ax.set_yscale("log"); ax.set_title("Sobolev, " + task, fontsize=8); ax.set_xlabel("q"); ax.set_ylabel("gradient-matching MSE")
    ax.axvline(0.5, color=GREY, lw=0.8, ls="--", label="C$^2$ threshold q = 1/2 (Theorem 1)"); ax.axvline(1, color=GREY, lw=0.5, ls=":")
    ax.set_xlim(0.3, 1.85); ax.set_xticks([0.5, 0.75, 1.0, 1.25, 1.5, 1.75])
    lo = df.grad_mse.min() / 6; hi = max(df.grad_mse.max(), d.loc["relu", "grad_mse"]) * 4
    ax.set_ylim(lo, hi)
legend_below(fig, axes, [LAB_SWEEP, LAB_FINE, "C$^2$ threshold q = 1/2 (Theorem 1)", "q = 1 (LapLU)", "q = 3/2 (pSigLU$_{2,2}$)", "ReLU", "GELU", "ELU"], ncol=3)
fig.tight_layout(rect=(0, 0.2, 1, 1), w_pad=1.2); fig.savefig(os.path.join(OUT, "fig5.png"), bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ Figure 6: Eikonal SDF error vs q, three shapes
e = pd.read_csv(TAB + "/table5_eikonal.csv")
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.55))
for ax, (shape, title) in zip(axes, [("circle", "unit circle"), ("roundedbox", "rounded box"), ("lshape", "L-shaped polygon")]):
    df = e[(e["shape"] == shape) & (e.metric == "sdf_mae")]
    path(ax, df, "mean", "std", SWEEP)
    d = df.set_index("activation")
    for key, lab, ls in REFS:
        if key in d.index: refline(ax, d.loc[key, "mean"], ls, lab)
    ax.set_yscale("log"); ax.set_title("Eikonal, " + title, fontsize=8); ax.set_xlabel("q"); ax.set_ylabel("SDF error ($\\times$ 10$^{-3}$)")
    ax.axvline(1, color=GREY, lw=0.5, ls=":"); ax.set_xticks([0.75, 1.0, 1.25, 1.5, 1.75])
    lo = df.loc[df.activation.isin(SWEEP), "mean"].min() / 1.8
    hi = max(df.loc[df.activation.isin(SWEEP), "mean"].max(), d.loc["relu", "mean"]) * 1.8
    ax.set_ylim(lo, hi)
    from matplotlib.ticker import LogLocator, ScalarFormatter, NullFormatter
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0))); ax.yaxis.set_major_formatter(ScalarFormatter()); ax.yaxis.set_minor_formatter(NullFormatter())
legend_below(fig, axes, [LAB_SWEEP, "q = 1 (LapLU)", "q = 3/2 (pSigLU$_{2,2}$)", "ReLU", "GELU", "ELU"])
fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=1.2); fig.savefig(os.path.join(OUT, "fig6.png"), bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ Figure 7: learnable-q trajectories
def traj(ax, qh, title, cmap_layers, label_layers=True):
    med = qh.groupby(["epoch", "layer"]).q.median().unstack("layer")
    L = med.shape[1]
    for j, layer in enumerate(med.columns):
        col = plt.cm.viridis(0.78 * j / max(L - 1, 1))   # stop short of the yellow end of viridis
        ax.plot(med.index + 1, med[layer], color=col, lw=1.2 if layer != L or L > 10 else 1.8,
                label=("layer %d" % layer) if (label_layers and L <= 7) else None)
    ax.axhline(1, color=GREY, lw=0.6, ls=":"); ax.set_title(title, fontsize=8); ax.set_xlabel("epoch"); ax.set_ylabel("q (median over seeds)")
qc = pd.read_csv(RES + "/results_compact/q_history.csv"); qw = pd.read_csv(RES + "/results_learnq_wide/q_history.csv"); qr = pd.read_csv(RES + "/results_resnet18/q_history.csv")
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.55))
traj(axes[0], qc[qc.dataset == "cifar100"], "compact, CIFAR-100, window (1/2, 2)", None)
traj(axes[1], qw[qw.dataset == "cifar100"], "compact, CIFAR-100, window (0.3, 2)", None, label_layers=False)
traj(axes[2], qr, "ResNet-18, CIFAR-100, window (1/2, 2)", None, label_layers=False)
axes[0].axhline(0.5, color=GREY, lw=0.8, ls="--"); axes[2].axhline(0.5, color=GREY, lw=0.8, ls="--")
axes[1].axhline(0.5, color=GREY, lw=0.8, ls="--"); axes[1].axhline(0.3, color=GREY, lw=0.8, ls="-.")
axes[0].legend(fontsize=6, frameon=False, ncol=2, loc="center right")
axes[1].text(0.97, 0.78, "same colours as the left panel", fontsize=6, color=GREY, ha="right", va="top", transform=axes[1].transAxes)
axes[2].text(0.97, 0.85, "layers 1 (dark) to 17 (light)", fontsize=6, color=GREY, ha="right", transform=axes[2].transAxes)
for ax in axes: ax.set_ylim(0.25, 1.55)
fig.tight_layout(w_pad=1.2); fig.savefig(os.path.join(OUT, "fig7.png"), bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ Figure 8: exact dead-zone fraction per layer
dz = pd.read_csv(TAB + "/table_deadzone_compact.csv"); dr = pd.read_csv(TAB + "/table_deadzone_resnet18.csv")
MEM = [("tslu_2d3", "TsLU$_{2/3}$", "o"), ("tslu_3d4", "TsLU$_{3/4}$", "s"), ("tslu_7d8", "TsLU$_{7/8}$", "^"), ("tslu_learn", "learnable q", "D")]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4), gridspec_kw={"width_ratios": [1, 1.3]})
for ax, (df, title) in zip(axes, [(dz[dz.dataset == "cifar100"], "compact network, CIFAR-100 (7 layers)"), (dr, "ResNet-18, CIFAR-100 (17 layers)")]):
    for j, (act, lab, mk) in enumerate(MEM):
        g = df[df.activation == act].sort_values("layer")
        if len(g): ax.plot(g.layer, g.frac_dead, marker=mk, ms=3.5, lw=1, label=lab, color=[PUR, GRN, ORG, GREY][j])
    ax.set_title(title, fontsize=8); ax.set_xlabel("layer"); ax.set_ylabel("exact dead zone (% of units)")
    ax.set_xticks(sorted(df.layer.unique()) if df.layer.max() <= 7 else [1, 5, 9, 13, 17])
axes[0].legend(fontsize=6.5, frameon=False, loc="upper left"); axes[1].legend(fontsize=6.5, frameon=False, loc="upper left")
fig.tight_layout(w_pad=1.5); fig.savefig(os.path.join(OUT, "fig8.png"), bbox_inches="tight"); plt.close(fig)
print("ok")
