"""
make_figures.py -- the data-free figures of the TsLU manuscript (Figures 1-3)

  Figure 1  TsLU_q for q in {2/3, 1, 3/2, 7/4} with ReLU, GELU: (a) the activation, (b) first derivative, (c) second derivative
  Figure 2  shape constants along the fixed-curvature path s = 1 as functions of q: minimiser, depth, inflection point,
            Lipschitz constant, support edge (q < 1) -- Propositions 4, 6, 7
  Figure 3  exact dead zone: |f'| of TsLU_{2/3}, LapLU, pSigLU_{2,2} and ReLU on a logarithmic scale
  Output: <outdir>/fig1_members.png/.pdf, fig2_shape_constants.png/.pdf, fig3_dead_zone.png/.pdf  (600 dpi)
  usage: python make_figures.py [outdir]      (default ../figures)
"""
import os, sys, math
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tslu import TsLU, q_label

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 9, "figure.dpi": 150, "savefig.dpi": 600, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
PAL = {2 / 3: "#1D9E75", 1.0: "#534AB7", 1.5: "#8A4B08", 1.75: "#C0392B"}
GREY = "#777777"


def derivs(act, x):
    xx = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    y = act(xx)
    g1 = torch.autograd.grad(y.sum(), xx, create_graph=True)[0]
    g2 = torch.autograd.grad(g1.sum(), xx)[0]
    return y.detach().numpy(), g1.detach().numpy(), g2.detach().numpy()


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.join(OUT, name + ".png"))


# ------------------------------------------------------------------ Figure 1
x = np.linspace(-6, 4, 2001)
x = x[x != 0]
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
relu = np.maximum(x, 0)
gelu_y, gelu_1, gelu_2 = derivs(torch.nn.GELU(), x)
for q in (2 / 3, 1.0, 1.5, 1.75):
    y, g1, g2 = derivs(TsLU(q=q), x)
    lab = "q = %s" % q_label(q) + {2 / 3: " (cubic spline)", 1.0: " (LapLU)", 1.5: " (pSigLU$_{2,2}$)", 1.75: ""}[q]
    axes[0].plot(x, y, color=PAL[q], lw=1.1, label=lab)
    axes[1].plot(x, g1, color=PAL[q], lw=1.1)
    axes[2].plot(x, g2, color=PAL[q], lw=1.1)
axes[0].plot(x, relu, color=GREY, lw=0.8, ls="--", label="ReLU")
axes[0].plot(x, gelu_y, color="k", lw=0.8, ls=":", label="GELU")
axes[1].plot(x, (x > 0).astype(float), color=GREY, lw=0.8, ls="--")
axes[1].plot(x, gelu_1, color="k", lw=0.8, ls=":")
axes[2].plot(x, gelu_2, color="k", lw=0.8, ls=":")
axes[0].set_ylim(-0.45, 2.2); axes[0].set_xlim(-6, 2.2)
axes[1].set_ylim(-0.2, 1.25); axes[2].set_ylim(-0.4, 1.1)
for ax, t in zip(axes, ("(a) TsLU$_q$(x)", "(b) first derivative", "(c) second derivative")):
    ax.set_title(t, fontsize=9); ax.set_xlabel("x"); ax.axhline(0, color=GREY, lw=0.4); ax.axvline(0, color=GREY, lw=0.4)
axes[0].legend(fontsize=6.5, frameon=False, loc="upper left")
axes[2].annotate("f''(0) = 1\nfor every q", xy=(0, 1), xytext=(1.2, 0.8), fontsize=6.5, arrowprops=dict(arrowstyle="-", lw=0.5, color=GREY))
axes[2].annotate("exactly 0 for x <= -3\n(q = 2/3)", xy=(-3, 0), xytext=(-5.9, -0.36), fontsize=6.5, arrowprops=dict(arrowstyle="-", lw=0.5, color=GREY))
fig.tight_layout(w_pad=1.0)
save(fig, "fig1_members")

# ------------------------------------------------------------------ Figure 2
qs = np.linspace(0.05, 1.95, 381)
xstar = -1 / (2 - qs)
depth = np.where(np.isclose(qs, 1), 1 / (2 * math.e), 0.5 * (2 - qs) ** ((2 - qs) / np.where(np.isclose(qs, 1), 1, qs - 1)))
inflect = 2 / (2 - qs)
Lq = np.where(np.isclose(qs, 1), 1 + math.exp(-2) / 2, 1 + 0.5 * ((2 - qs) / qs) ** (qs / np.where(np.isclose(qs, 1), 1, qs - 1)))
qc = qs[qs < 1]; edge = 1 / (1 - qc)
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
ax = axes[0]
ax.plot(qs, -xstar, color="#534AB7", lw=1.1, label="|x*| = 1/(2 - q)  (minimiser)")
ax.plot(qs, inflect, color="#8A4B08", lw=1.1, label="inflection point 2/(2 - q)")
ax.plot(qc, edge, color="#1D9E75", lw=1.1, label="support edge 1/(1 - q)  (q < 1)")
ax.set_ylim(0, 8); ax.set_xlabel("q"); ax.set_ylabel("length (units of s)"); ax.set_title("(a) positions", fontsize=9)
ax.axvline(1, color=GREY, lw=0.5, ls=":"); ax.axvline(0.5, color=GREY, lw=0.5, ls=":")
ax.legend(fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=1)
ax = axes[1]
ax.plot(qs, depth, color="#534AB7", lw=1.1, label="depth  (1/2)(2 - q)^((2 - q)/(q - 1))")
ax.plot(qs, Lq - 1, color="#8A4B08", lw=1.1, label="$K_q$ - 1  (Lipschitz constant minus 1)")
ax.plot(qs, 3 * qs / 10, color="#1D9E75", lw=1.1, label="|f''' jump| / 10 = 0.3 q")
ax.set_xlabel("q"); ax.set_title("(b) values", fontsize=9); ax.set_ylim(0, 0.65)
ax.axvline(1, color=GREY, lw=0.5, ls=":"); ax.axvline(0.5, color=GREY, lw=0.5, ls=":")
for a in axes:
    a.axvspan(0.5, 2.0, color="#534AB7", alpha=0.05, lw=0)
axes[0].text(1.5, 0.3, "window 1/2 < q < 2 (C$^2$ for q > 1/2)", fontsize=6.5, color=GREY, ha="center")
axes[1].text(1.45, 0.61, "window 1/2 < q < 2 (C$^2$ for q > 1/2)", fontsize=6.5, color=GREY, ha="center")
ax.legend(fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=1)
fig.tight_layout(w_pad=1.5)
save(fig, "fig2_shape_constants")

# ------------------------------------------------------------------ Figure 3
x = np.linspace(-8, 0.5, 4001); x = x[x != 0]
fig, ax = plt.subplots(figsize=(3.6, 2.4))
for q, lab in ((2 / 3, "TsLU$_{2/3}$"), (1.0, "LapLU (q = 1)"), (1.5, "pSigLU$_{2,2}$ (q = 3/2)")):
    _, g1, _ = derivs(TsLU(q=q), x)
    v = np.abs(g1); v = np.where(v > 0, v, np.nan)
    ax.plot(x, v, color=PAL[q], lw=1.1, label=lab)
xr = x[x < 0]
ax.plot(xr, np.full_like(xr, np.nan), color=GREY, lw=0.8, ls="--", label="ReLU")
ax.text(-2.85, 3e-8, "TsLU$_{2/3}$: exactly 0 for x <= -3\nReLU: exactly 0 for x < 0", fontsize=6.5, color=GREY, ha="left", va="bottom")
ax.set_yscale("log"); ax.set_ylim(1e-10, 2); ax.set_xlim(-8, 0.5)
ax.axvline(-3, color="#1D9E75", lw=0.5, ls=":")
ax.set_xlabel("pre-activation x"); ax.set_ylabel("|f'(x)|  (log scale)")
ax.legend(fontsize=6.5, frameon=False, loc="lower left")
fig.tight_layout()
save(fig, "fig3_dead_zone")
