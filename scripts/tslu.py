"""
tslu.py -- the Tsallis linear unit (TsLU) and the helpers shared by every script

============================================================================
  TsLU_q(x)     = x * G_q(x) = relu(x) - 0.5 * |x| * e_q(-|x|)
  e_q(-t)       = [1 - (1 - q) t]_+ ** (1 / (1 - q))      (q != 1),   e_1(-t) = exp(-t)
  TsLU_{q,s}(x) = s * TsLU_q(x / s) = relu(x) - 0.5 * |x| * e_q(-|x| / s)

  Members:
      q = 1              LapLU with b = s                     (exponential kernel)
      q = 1 + 1/p        p-dilated pSigLU_p:  TsLU_{1+1/p, 1/p} = pSigLU_p
                         e.g. TsLU_{3/2, 1/2} = pSigLU_2,  TsLU_{3/2, 1} = pSigLU_{2,2}
      q = 1 - 1/m        piecewise polynomial of degree m + 1, equal to ReLU for |x| >= m s
                         e.g. q = 2/3: cubic spline gate, exactly ReLU for |x| >= 3 s
  Smoothness (Theorem 1 of the manuscript): C^2 on the whole line exactly for 1/2 < q < 2.
  Learnable q: q = q_min + (q_max - q_min) * sigmoid(theta), default (1/2, 2), one theta per module;
               tslu_learnw uses the wider window (0.3, 2), which reaches below the C^2 threshold.

  Activation names accepted by every script (make_activation):
      tslu_<q>            q as a fraction "2d3" (= 2/3) or a decimal "0.4";  s = 1
      tslu_<q>_s<s>       with dilation s, e.g. tslu_3d2_s0.5 (= pSigLU_2), tslu_1_s2
      tslu_learn          learnable q (init q = 1), s = 1;  tslu_learn_s0.5 etc.
      tslu_learnw         learnable q with the wide window 0.3 < q < 2 (init q = 1)
      laplu, laplub05     aliases of tslu_1, tslu_1_s0.5
      psiglu, psiglus2    aliases of tslu_3d2_s0.5 (pSigLU_2) and tslu_3d2 (pSigLU_{2,2})
      relu, gelu, elu, swish (= silu)
  ASCII-only source.
============================================================================
"""
import math
import re

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# 1.  The q-exponential kernel  g_q(t) = e_q(-t),  t >= 0
# ---------------------------------------------------------------------------
def q_exp_neg(t, q):
    """e_q(-t) for a tensor t >= 0 and a fixed float q (exact closed forms).

    q > 1 : (1 + (q - 1) t) ** (-1 / (q - 1))          (power-law tail)
    q = 1 : exp(-t)
    q < 1 : (1 - (1 - q) t) ** (1 / (1 - q)) on 0 <= t < 1 / (1 - q), and exactly 0 beyond,
            computed as relu(1 - (1 - q) t) ** alpha with alpha = 1 / (1 - q). For alpha >= 2
            (q >= 1/2) the first and second derivatives of this expression are finite
            everywhere; for alpha < 2 (q < 1/2, outside the C^2 window) the power is evaluated
            only where its base is positive (torch.where with a safe base) so that autograd
            never meets 0 ** (alpha - 2).
    """
    q = float(q)
    if q == 1.0:
        return torch.exp(-t)
    a = q - 1.0
    u = 1.0 + a * t
    if a > 0.0:
        return u.pow(-1.0 / a)
    alpha = -1.0 / a
    if alpha >= 2.0:
        return torch.relu(u).pow(alpha)
    mask = u > 0.0
    u_safe = torch.where(mask, u, torch.ones_like(u))
    return torch.where(mask, u_safe.pow(alpha), torch.zeros_like(u))


def q_exp_neg_smooth(t, q):
    """e_q(-t) for a tensor t >= 0 and a 0-dim TENSOR q (used when q is learnable).

    Written as exp(-t * r(v)) with v = (q - 1) t and r(v) = log1p(v) / v, so that the
    expression and its gradient in q are finite and continuous through q = 1
    (r is replaced by its Taylor series 1 - v/2 + v^2/3 - v^3/4 for |v| < 1e-3).
    For q < 1 the kernel is exactly 0 where v <= -1 (outside the support).
    """
    a = q - 1.0
    v = a * t
    mask = v > -1.0                                   # inside the support
    v_m = torch.where(mask, v, torch.zeros_like(v))   # safe argument for log1p
    small = v_m.abs() < 1e-3
    v_den = torch.where(small, torch.ones_like(v_m), v_m)
    r_exact = torch.log1p(v_m) / v_den
    r_series = 1.0 - v_m / 2.0 + v_m * v_m / 3.0 - v_m * v_m * v_m / 4.0
    r = torch.where(small, r_series, r_exact)
    return torch.where(mask, torch.exp(-t * r), torch.zeros_like(t))


# ---------------------------------------------------------------------------
# 2.  The activation
# ---------------------------------------------------------------------------
class TsLU(nn.Module):
    """TsLU_{q,s}(x) = relu(x) - 0.5 * |x| * e_q(-|x| / s).

    q         : real; the C^2 window is 1/2 < q < 2 (q = 1 is LapLU_b=s, q = 3/2 with s = 1/2 is pSigLU_2)
    s         : dilation > 0 (origin curvature f''(0) = 1 / s)
    learnable : if True, q = q_min + (q_max - q_min) * sigmoid(theta) with theta a parameter
                initialised so that q equals the given value
    """

    def __init__(self, q=1.0, s=1.0, learnable=False, q_min=0.5, q_max=2.0):
        super().__init__()
        q, s = float(q), float(s)
        if s <= 0.0:
            raise ValueError("TsLU requires s > 0 (got %r)" % s)
        self.s = s
        self.learnable = bool(learnable)
        self.q_min, self.q_max = float(q_min), float(q_max)
        if self.learnable:
            if not (self.q_min < q < self.q_max):
                raise ValueError("learnable TsLU needs q_min < q < q_max (got q=%r)" % q)
            frac = (q - self.q_min) / (self.q_max - self.q_min)
            self.theta = nn.Parameter(torch.tensor(math.log(frac / (1.0 - frac))))
            self.q = None
        else:
            self.q = q

    def current_q(self):
        """q as a python float (fixed) or a 0-dim tensor (learnable)."""
        if self.learnable:
            return self.q_min + (self.q_max - self.q_min) * torch.sigmoid(self.theta)
        return self.q

    def q_value(self):
        """q as a python float, for logging."""
        qq = self.current_q()
        return float(qq.item()) if torch.is_tensor(qq) else float(qq)

    def dead_zone_threshold(self):
        """L = s / (1 - q) for q < 1 (TsLU is exactly 0 for x <= -L and exactly x for x >= L); None otherwise."""
        qq = self.q_value()
        return self.s / (1.0 - qq) if qq < 1.0 else None

    def forward(self, x):
        ax = x.abs()
        t = ax if self.s == 1.0 else ax / self.s
        if self.learnable:
            g = q_exp_neg_smooth(t, self.current_q())
        else:
            g = q_exp_neg(t, self.q)
        return torch.relu(x) - 0.5 * ax * g

    def extra_repr(self):
        return "q=%s, s=%g%s" % ("learnable(init %.4g)" % self.q_value() if self.learnable else "%g" % self.q,
                                 self.s, ", learnable" if self.learnable else "")


# ---------------------------------------------------------------------------
# 3.  Names
# ---------------------------------------------------------------------------
_ALIASES = {
    "laplu": "tslu_1", "laplub1": "tslu_1", "laplub05": "tslu_1_s0.5", "laplub0p5": "tslu_1_s0.5",
    "laplub2": "tslu_1_s2",
    "psiglu": "tslu_3d2_s0.5", "psiglup2": "tslu_3d2_s0.5", "psiglus2": "tslu_3d2",
    "silu": "swish",
}
_TSLU_RE = re.compile(r"^tslu_(learnw|learn|\d+(?:d\d+)?|\d*\.\d+)(?:_s(\d*\.?\d+))?$")
WIDE_Q_MIN = 0.3   # lower limit of the wide learnable window (tslu_learnw); the default window starts at 1/2


def _parse_q(token):
    if "d" in token:
        num, den = token.split("d")
        return float(num) / float(den)
    return float(token)


def parse_name(name):
    """Return ("tslu", q, s, learnable) or ("relu"/"gelu"/"elu"/"swish", None, None, False)."""
    name = name.lower().strip()
    name = _ALIASES.get(name, name)
    if name in ("relu", "gelu", "elu", "swish"):
        return (name, None, None, False)
    m = _TSLU_RE.match(name)
    if not m:
        raise ValueError("unknown activation name: %r (expected tslu_<q>[_s<s>], tslu_learn[_s<s>], "
                         "laplu, laplub05, psiglu, psiglus2, relu, gelu, elu, swish)" % name)
    qtok, stok = m.group(1), m.group(2)
    s = float(stok) if stok else 1.0
    if qtok in ("learn", "learnw"):
        return ("tslu", 1.0, s, True)
    return ("tslu", _parse_q(qtok), s, False)


def is_wide_learnable(name):
    """True for tslu_learnw[_s<s>] (learnable q on the wide window WIDE_Q_MIN < q < 2)."""
    name = name.lower().strip()
    return name.startswith("tslu_learnw")


def make_activation(name):
    kind, q, s, learnable = parse_name(name)
    if kind == "tslu":
        if learnable and is_wide_learnable(name):
            return TsLU(q=q, s=s, learnable=True, q_min=WIDE_Q_MIN, q_max=2.0)
        return TsLU(q=q, s=s, learnable=learnable)
    if kind == "relu":
        return nn.ReLU()
    if kind == "gelu":
        return nn.GELU()
    if kind == "elu":
        return nn.ELU()
    if kind == "swish":
        return nn.SiLU()
    raise ValueError(name)


def q_label(q):
    """Short label of a q value: '2/3', '1', '3/2', '0.4'."""
    for den in (1, 2, 3, 4, 8):
        num = q * den
        if abs(num - round(num)) < 1e-9:
            num = int(round(num))
            return "%d" % num if den == 1 else "%d/%d" % (num, den)
    return "%g" % q


def pretty_name(name):
    """Human-readable label used in tables and figures."""
    kind, q, s, learnable = parse_name(name)
    if kind != "tslu":
        return {"relu": "ReLU", "gelu": "GELU", "elu": "ELU", "swish": "Swish"}[kind]
    if learnable:
        return ("TsLU_learn(wide)" if is_wide_learnable(name) else "TsLU_learn") + ("" if s == 1.0 else ",s=%g" % s)
    base = "TsLU_%s" % q_label(q)
    if s != 1.0:
        base += ",s=%g" % s
    if q == 1.0 and s == 1.0:
        base += " (LapLU)"
    elif q == 1.5 and s == 0.5:
        base += " (pSigLU_2)"
    elif q == 1.5 and s == 1.0:
        base += " (pSigLU_2,2)"
    elif q == 1.0 and s == 0.5:
        base += " (LapLU_1/2)"
    return base


# ---------------------------------------------------------------------------
# 4.  Learnable-q bookkeeping and exact-sparsity statistics
# ---------------------------------------------------------------------------
ACT_TYPES = (TsLU, nn.ReLU, nn.GELU, nn.ELU, nn.SiLU)


def activation_modules(model):
    """(name, module) of every activation layer, in forward order of registration."""
    return [(n, m) for n, m in model.named_modules() if isinstance(m, ACT_TYPES)]


def learnable_q_values(model):
    """{module name: q} for every learnable TsLU in the model (empty dict if none)."""
    return {n: m.q_value() for n, m in activation_modules(model) if isinstance(m, TsLU) and m.learnable}


def no_decay_param_ids(model):
    """ids of the theta parameters of learnable TsLU layers (to be excluded from weight decay)."""
    return {id(m.theta) for _, m in activation_modules(model) if isinstance(m, TsLU) and m.learnable}


class ActivationStats:
    """Records, for every activation layer, the fraction of pre-activations that fall in
    the exact dead zone (z <= -L), in the exact identity zone (z >= L), below zero, and
    with |f'(z)| < grad_eps (the derivative is obtained by autograd, so the same rule is
    applied to every activation). L = s / (1 - q) for TsLU with q < 1; for every other
    activation the exact zones are empty by definition (Proposition 7) and the first two
    fractions are reported as 0.

    usage:
        st = ActivationStats(model)
        with st: for x, y in test_loader: model(x)     # forward passes only
        rows = st.rows(extra=dict(dataset=..., activation=..., seed=...))
    """

    def __init__(self, model, grad_eps=1e-6):
        self.model = model
        self.grad_eps = float(grad_eps)
        self.mods = activation_modules(model)
        self.count = {n: dict(n=0, dead=0, ident=0, neg=0, gtiny=0) for n, _ in self.mods}
        self.handles = []

    def _hook(self, name, mod):
        def fn(module, inputs):
            z = inputs[0].detach()
            c = self.count[name]
            zf = z.reshape(-1)
            c["n"] += zf.numel()
            c["neg"] += int((zf < 0).sum().item())
            L = mod.dead_zone_threshold() if isinstance(mod, TsLU) else None
            if L is not None:
                c["dead"] += int((zf <= -L).sum().item())
                c["ident"] += int((zf >= L).sum().item())
            with torch.enable_grad():
                zz = zf.clone().requires_grad_(True)
                g = torch.autograd.grad(module.forward(zz).sum(), zz)[0]   # .forward: do not re-enter this hook
            c["gtiny"] += int((g.abs() < self.grad_eps).sum().item())
        return fn

    def __enter__(self):
        for n, m in self.mods:
            self.handles.append(m.register_forward_pre_hook(self._hook(n, m)))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles = []
        return False

    def rows(self, extra=None):
        out = []
        for li, (n, m) in enumerate(self.mods):
            c = self.count[n]
            N = max(c["n"], 1)
            row = dict(extra or {})
            row.update(layer=li + 1, module=n, n=c["n"],
                       q=m.q_value() if isinstance(m, TsLU) else "", s=m.s if isinstance(m, TsLU) else "",
                       frac_dead=c["dead"] / N, frac_identity=c["ident"] / N,
                       frac_negative=c["neg"] / N, frac_grad_tiny=c["gtiny"] / N)
            out.append(row)
        return out


# ---------------------------------------------------------------------------
# 5.  Self-check (python tslu.py)
# ---------------------------------------------------------------------------
def _selfcheck():
    torch.manual_seed(0)
    x = torch.linspace(-6, 6, 4001, dtype=torch.float64)
    # (i) members: q = 1 is LapLU, q = 3/2 with s = 1/2 is pSigLU_2, q = 3/2 with s = 1 is pSigLU_{2,2}
    laplu = torch.relu(x) - 0.5 * x.abs() * torch.exp(-x.abs())
    psiglu = torch.relu(x) - 0.5 * x.abs() * (1 + x.abs()) ** (-2.0)
    psiglus2 = torch.relu(x) - 0.5 * x.abs() * (1 + x.abs() / 2) ** (-2.0)
    assert (make_activation("laplu")(x) - laplu).abs().max() < 1e-12
    assert (make_activation("psiglu")(x) - psiglu).abs().max() < 1e-12
    assert (make_activation("psiglus2")(x) - psiglus2).abs().max() < 1e-12
    assert (make_activation("tslu_1")(x) - laplu).abs().max() < 1e-12
    # (ii) polynomial member q = 2/3: 0 for x <= -3, x for x >= 3, cubic-spline gate in between
    f = make_activation("tslu_2d3")(x)
    assert (f[x <= -3].abs().max() == 0.0) and ((f[x >= 3] - x[x >= 3]).abs().max() == 0.0)
    g23 = (1 - x.abs() / 3).clamp(min=0) ** 3
    assert (f - (torch.relu(x) - 0.5 * x.abs() * g23)).abs().max() < 1e-12
    # (iii) smooth (learnable) kernel agrees with the exact one, including at q = 1 and q < 1
    t = torch.linspace(0, 12, 2001, dtype=torch.float64)
    for q in (0.4, 0.5, 2.0 / 3.0, 0.999, 1.0, 1.001, 1.25, 1.5, 1.75):
        d = (q_exp_neg_smooth(t, torch.tensor(q, dtype=torch.float64)) - q_exp_neg(t, q)).abs().max()
        assert d < 1e-10, (q, d)
    # (iv) gradient in q of the smooth kernel matches Proposition 5 (finite differences)
    qq = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    tt = torch.tensor([0.5, 1.0, 3.0, 5.0], dtype=torch.float64)
    gq = torch.autograd.grad(q_exp_neg_smooth(tt, qq).sum(), qq)[0]
    assert abs(gq.item() - (0.5 * tt ** 2 * torch.exp(-tt)).sum().item()) < 1e-8
    # (v) finite first and second derivatives everywhere for q = 0.4 (alpha = 5/3 < 2), including the dead zone
    for name in ("tslu_0.4", "tslu_2d3", "tslu_learn"):
        act = make_activation(name).double()
        xx = torch.linspace(-8, 8, 3201, dtype=torch.float64, requires_grad=True)
        y = act(xx)
        g1 = torch.autograd.grad(y.sum(), xx, create_graph=True)[0]
        g2 = torch.autograd.grad(g1.sum(), xx, create_graph=True)[0]
        assert torch.isfinite(g1).all() and torch.isfinite(g2).all(), name
        if act.learnable:
            gth = torch.autograd.grad(g2.sum(), act.theta)[0]
            assert torch.isfinite(gth).all()
    # (vi) names
    assert parse_name("tslu_7d8") == ("tslu", 0.875, 1.0, False)
    assert parse_name("tslu_3d2_s0.5") == ("tslu", 1.5, 0.5, False)
    assert parse_name("tslu_learn_s2") == ("tslu", 1.0, 2.0, True)
    assert parse_name("tslu_learnw") == ("tslu", 1.0, 1.0, True) and is_wide_learnable("tslu_learnw") and not is_wide_learnable("tslu_learn")
    mw = make_activation("tslu_learnw")
    assert abs(mw.q_value() - 1.0) < 1e-6 and mw.q_min == WIDE_Q_MIN and mw.q_max == 2.0
    # (viii) the wide window: finite forward and gradients (in x and in theta) at a q below 1/2
    with torch.no_grad():
        mw.theta.fill_(math.log(0.1 / 0.9))          # q = 0.3 + 1.7 * 0.1 = 0.47 < 1/2
    assert abs(mw.q_value() - 0.47) < 1e-6
    xx = torch.linspace(-8, 8, 3201, requires_grad=True)
    y = mw(xx); g1 = torch.autograd.grad(y.sum(), xx, create_graph=True)[0]
    gth = torch.autograd.grad(g1.sum(), mw.theta)[0]
    assert torch.isfinite(y).all() and torch.isfinite(g1).all() and torch.isfinite(gth).all()
    assert (y[xx <= -mw.dead_zone_threshold() - 1e-3] == 0).all()
    assert pretty_name("tslu_3d2") == "TsLU_3/2 (pSigLU_2,2)" and pretty_name("laplub05") == "TsLU_1,s=0.5 (LapLU_1/2)"
    # (vii) dead-zone bookkeeping
    m = make_activation("tslu_2d3")
    assert abs(m.dead_zone_threshold() - 3.0) < 1e-12 and make_activation("tslu_1").dead_zone_threshold() is None
    print("tslu.py self-check passed")


if __name__ == "__main__":
    _selfcheck()
