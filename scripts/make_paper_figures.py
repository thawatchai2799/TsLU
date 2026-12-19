#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
============================================================================
 make_paper_figures.py -- the multi-panel result figures of the manuscript (Figures 4-8)
----------------------------------------------------------------------------
  usage:  python make_paper_figures.py [results_dir]        (default: ../results)

  Reads the raw per-seed files written by run_all.py and writes
      results/figures/paper/fig4_classification.{png,pdf}
      results/figures/paper/fig5_sobolev.{png,pdf}
      results/figures/paper/fig6_eikonal.{png,pdf}
      results/figures/paper/fig7_learnable_q.{png,pdf}
      results/figures/paper/fig8_deadzone.{png,pdf}
  Error bars are one standard deviation across seeds (the same quantity as the +/- of the tables).
  Each figure has a single legend below the panels, so that no legend covers a curve.
  ASCII-only source.
============================================================================
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tslu import parse_name, q_label

R = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"))
OUT = os.path.join(R, "figures", "paper")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "figure.dpi": 300, "savefig.dpi": 300, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
COL = {"sweep": "#534AB7", "ref": "#1D9E75", "base": "#BA7517", "grey": "#777777"}
SWEEP = ["tslu_2d3", "tslu_3d4", "tslu_7d8", "tslu_1", "tslu_5d4", "tslu_3d2", "tslu_7d4"]
BASE = [("relu", "ReLU", "--"), ("gelu", "GELU", "-."), ("elu", "ELU", ":")]
DS = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100"}
NET = {"compact": "compact network", "resnet18": "ResNet-18"}


def load(sub, name):
    p = os.path.join(R, sub, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def q_of(name):
    kind, q, s, learn = parse_name(name)
    return q if (kind == "tslu" and not learn and s == 1.0) else None


def member_label(name):
    kind, q, s, learn = parse_name(name)
    if learn:
        return "TsLU, learnable q"
    return "TsLU$_{%s}$" % q_label(q)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.join(OUT, name + ".png"))


def panel_vs_q(ax, d, metric, scale=1.0, log=False):
    """metric against q for the s = 1 members (mean +/- s.d. over seeds), references as horizontal lines."""
    rows = []
    for act in SWEEP:
        v = d[d.activation == act][metric] * scale
        if len(v):
            rows.append((q_of(act), v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0, act))
    rows.sort()
    qs = [r[0] for r in rows]; ms = [r[1] for r in rows]; es = [r[2] for r in rows]
    handles = {}
    handles["sweep"] = ax.errorbar(qs, ms, yerr=es, color=COL["sweep"], marker="o", ms=3, lw=1.1, capsize=2, label="TsLU$_q$ (s = 1), mean $\\pm$ s.d.")
    for qq, mm, _, act in rows:
        if act == "tslu_1":
            handles["laplu"], = ax.plot([qq], [mm], marker="s", ms=6, color=COL["ref"], ls="none", label="q = 1 (LapLU)")
        if act == "tslu_3d2":
            handles["psiglu"], = ax.plot([qq], [mm], marker="D", ms=5, color=COL["ref"], ls="none", label="q = 3/2 (pSigLU$_{2,2}$)")
    for act, lab, ls in BASE:
        v = d[d.activation == act][metric] * scale
        if len(v):
            handles[act] = ax.axhline(v.mean(), color=COL["base"], ls=ls, lw=0.9, label=lab)
    ax.axvline(1.0, color=COL["grey"], lw=0.5, ls=":")
    ax.set_xlabel("q")
    if log:
        ax.set_yscale("log")
    return handles


def shared_legend(fig, handles, ncol):
    order = ["sweep", "laplu", "psiglu", "relu", "gelu", "elu"]
    hs = [handles[k] for k in order if k in handles]
    fig.legend(hs, [h.get_label() for h in hs], loc="lower center", ncol=ncol, frameon=False, bbox_to_anchor=(0.5, -0.02))


# ------------------------------------------------------------------ Figure 4: classification against q
def figure4():
    comp = load("results_compact", "raw_results.csv"); res = load("results_resnet18", "raw_results.csv")
    if comp is None:
        return
    panels = [(comp[comp.dataset == "cifar10"], "compact network, CIFAR-10"), (comp[comp.dataset == "cifar100"], "compact network, CIFAR-100")]
    if res is not None:
        panels.append((res[res.dataset == "cifar100"], "ResNet-18, CIFAR-100"))
    fig, axes = plt.subplots(1, len(panels), figsize=(7.2, 2.5))
    handles = {}
    for ax, (d, title) in zip(np.atleast_1d(axes), panels):
        handles.update(panel_vs_q(ax, d, "final_acc", scale=100.0))
        ax.set_title(title); ax.set_ylabel("test accuracy (%)")
    fig.tight_layout(w_pad=1.2, rect=(0, 0.08, 1, 1))
    shared_legend(fig, handles, ncol=6)
    save(fig, "fig4_classification")


# ------------------------------------------------------------------ Figure 5: Sobolev against q
def figure5():
    df = load("results_sobolev", "raw_results.csv")
    if df is None:
        return
    df = df[df.lam == 1.0]
    tasks = [("sin1d", "Sobolev, sin1d"), ("gauss1d", "Sobolev, gauss1d"), ("sincos2d", "Sobolev, sincos2d")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
    handles = {}
    for ax, (task, title) in zip(axes, tasks):
        handles.update(panel_vs_q(ax, df[df.task == task], "grad_mse", log=True))
        ax.set_title(title); ax.set_ylabel("gradient-matching MSE")
    fig.tight_layout(w_pad=1.2, rect=(0, 0.08, 1, 1))
    shared_legend(fig, handles, ncol=6)
    save(fig, "fig5_sobolev")


# ------------------------------------------------------------------ Figure 6: Eikonal against q
def figure6():
    df = load("results_eikonal", "raw_results.csv")
    if df is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.5))
    handles = {}
    for ax, (shape, title) in zip(axes, (("circle", "Eikonal, unit circle"), ("roundedbox", "Eikonal, rounded box"))):
        handles.update(panel_vs_q(ax, df[df["shape"] == shape], "sdf_mae", log=True))
        ax.set_title(title); ax.set_ylabel("SDF error (MAE)")
    fig.tight_layout(w_pad=1.2, rect=(0, 0.12, 1, 1))
    shared_legend(fig, handles, ncol=3)
    save(fig, "fig6_eikonal")


# ------------------------------------------------------------------ Figure 7: learnable-q trajectories
def figure7():
    panels = []
    for sub in ("results_compact", "results_resnet18"):
        qh = load(sub, "q_history.csv")
        if qh is not None and len(qh[qh.dataset == "cifar100"]):
            panels.append((sub.replace("results_", ""), qh[qh.dataset == "cifar100"]))
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2, 2.5))
    for ax, (net, d) in zip(np.atleast_1d(axes), panels):
        med = d.groupby(["layer", "epoch"])["q"].median().unstack("layer")
        n = len(med.columns)
        if n <= 8:
            # seven distinct dark colours; the un-normalised fully connected layer (last) in dark red and thicker
            palette = ["#1f3b73", "#2a7f62", "#7b4ea3", "#b5651d", "#00707a", "#5c5c5c", "#a01c1c"]
            for i, layer in enumerate(med.columns):
                last = (i == n - 1)
                ax.plot(med.index + 1, med[layer], color=palette[i % len(palette)], lw=1.6 if last else 1.0, label="layer %d" % layer)
        else:
            cmap = plt.get_cmap("viridis")          # truncated at 0.75: no yellow
            for i, layer in enumerate(med.columns):
                ax.plot(med.index + 1, med[layer], color=cmap(0.75 * i / max(n - 1, 1)), lw=1.0, label="layer %d" % layer)
        ax.axhline(1.0, color=COL["grey"], lw=0.6, ls=":")
        ax.axhline(0.5, color=COL["grey"], lw=0.6, ls="--")
        ax.set_xlabel("epoch"); ax.set_ylabel("q (median over seeds)")
        ax.set_title("%s, CIFAR-100 (%d layers)" % (NET[net], n))
        if n <= 8:
            ax.legend(frameon=False, ncol=2, fontsize=6, loc="upper right", bbox_to_anchor=(1.0, 0.93))
        else:
            ax.text(0.98, 0.95, "layers 1 (dark blue) to %d (green)" % n, transform=ax.transAxes, ha="right", va="top", fontsize=6.5, color=COL["grey"])
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig7_learnable_q")


# ------------------------------------------------------------------ Figure 8: exact dead zone per layer
def figure8():
    panels = []
    for sub in ("results_compact", "results_resnet18"):
        st = load(sub, "activation_stats.csv")
        if st is None:
            continue
        d = st[(st.dataset == "cifar100") & (st.frac_dead > 0)]
        if len(d):
            panels.append((sub.replace("results_", ""), d))
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2, 2.5))
    for ax, (net, d) in zip(np.atleast_1d(axes), panels):
        g = d.groupby(["activation", "layer"])["frac_dead"].mean() * 100
        acts = [a for a in SWEEP if a in g.index.get_level_values(0)] + [a for a in g.index.get_level_values(0).unique() if a not in SWEEP]
        palette = {"tslu_2d3": ("#1f3b73", "o"), "tslu_3d4": ("#2a7f62", "s"), "tslu_7d8": ("#7b4ea3", "^"), "tslu_learn": ("#a01c1c", "D")}
        extra = ["#b5651d", "#00707a", "#5c5c5c"]
        for i, act in enumerate(acts):
            s = g.loc[act]
            col, mk = palette.get(act, (extra[i % len(extra)], "v"))
            ax.plot(s.index, s.values, marker=mk, ms=3, lw=1.0, label=member_label(act), color=col)
        ax.set_xlabel("layer"); ax.set_ylabel("pre-activations in the\nexact dead zone (%)")
        from matplotlib.ticker import MaxNLocator
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_title("%s, CIFAR-100" % NET[net])
        ax.set_ylim(0, 1.3 * g.max())
        ax.legend(frameon=False, fontsize=6.5, loc="upper left", ncol=1 if len(acts) > 2 else 2)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig8_deadzone")


if __name__ == "__main__":
    figure4(); figure5(); figure6(); figure7(); figure8()
