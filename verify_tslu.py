"""
verify_tslu.py -- symbolic and numerical verification of every closed form of the TsLU manuscript

============================================================================
  Checks (sympy where a formula is claimed, numpy/torch where a value or an inequality is):
    Proposition 1   G_q is a CDF with density rho_q = (1/2) e_q(-|x|)^q; total mass 1; finite mean iff q < 2
    Proposition 2   TsLU_1 = LapLU;  TsLU_{1+1/p, 1/p} = pSigLU_p;  q = 1 - 1/m polynomial members; limits q -> 1
    Theorem 1       f'(0) = 1/2, f''(0) = 1, third-derivative jump -3q; smoothness at the support edge
    Proposition 3   behaviour at infinity
    Proposition 4   x* = -1/(2-q), depth (1/2)(2-q)^((2-q)/(q-1)), inflection +-2/(2-q), monotonicity in q
    Proposition 5   d g_q / d q closed form and its limit (1/2) t^2 e^(-t) at q = 1
    Proposition 6   |TsLU_q - ReLU| <= depth; Lipschitz constant L_q = 1 + (1/2)((2-q)/q)^(q/(q-1))
    Proposition 7   exact dead zone / identity zone of the compact-support members (float32, exact zeros)
    Proposition 8   sup (1/2) t |d g_q/d q| = 27/(4 e^3) at q = 1 (t = 3); C = 0.54 on q in [1/2, 3/2]
    Table 1         shape constants of the members used in the experiments
  Prints a report (and writes it to --out if given); exits with status 1 if any check fails.
  USAGE:  python verify_tslu.py [--out verify_tslu_output.txt]
============================================================================
"""
import argparse, os, sys, math
import numpy as np
import sympy as sp
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tslu import make_activation, q_exp_neg, q_label, TsLU

OUT = []
FAILS = []


def say(s=""):
    print(s, flush=True); OUT.append(s)


def check(cond, label, detail=""):
    ok = bool(cond)
    say("  [%s] %s%s" % ("ok" if ok else "FAIL", label, ("  (%s)" % detail) if detail else ""))
    if not ok:
        FAILS.append(label)


# ---------------------------------------------------------------------------
t, q, x, p, m, a, u = sp.symbols("t q x p m a u", real=True)
tp = sp.symbols("t", positive=True)


def g_sym(qq, tt=tp):
    """kernel g_q(t) on its support, symbolic (q != 1)."""
    return (1 + (qq - 1) * tt) ** (-1 / (qq - 1))


def h_sym(qq, tt=tp):
    """bump h(t) = (1/2) t g_q(t); TsLU_q(x) = -h(|x|) for x < 0 and x - h(x) for x > 0."""
    return sp.Rational(1, 2) * tt * g_sym(qq, tt)


def f_right(qq, xx):
    return xx - h_sym(qq, xx)


def f_left(qq, xx):
    return -h_sym(qq, -xx)


def sym_zero(expr, points, tol=1e-18):
    """expr (sympy) vanishes at every point of `points` (list of substitution dicts), evaluated with 40 digits."""
    return all(abs(sp.N(expr.subs(pt), 40)) < tol for pt in points)


def q_points(n=6, with_t=True):
    rng = np.random.RandomState(7)
    pts = []
    for _ in range(n):
        qq = sp.Rational(int(rng.randint(21, 199)), 100)         # q in (0.2, 2)
        if qq == 1:
            qq = sp.Rational(101, 100)
        pt = {q: qq}
        if with_t:
            tt = sp.Rational(int(rng.randint(1, 60)), 20)         # t in (0, 3]
            if qq < 1:
                tt = min(tt, sp.Rational(1, 2) / (1 - qq))      # inside the support
            pt[tp] = tt
        pts.append(pt)
    return pts


def tslu_np(xx, qq, ss=1.0):
    return TsLU(q=qq, s=ss)(torch.tensor(xx, dtype=torch.float64)).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    # ----------------------------------------------------------------- Proposition 1
    say("Proposition 1  (the gate is a CDF)")
    G_right = 1 - sp.Rational(1, 2) * g_sym(q)                      # x = t > 0
    dens = sp.diff(G_right, tp) - sp.Rational(1, 2) * g_sym(q) ** q
    check(sym_zero(dens, q_points()), "G_q'(x) = (1/2) e_q(-|x|)^q for x > 0 (symbolic expression at 6 random (q, t) points, 40 digits)")
    check(sym_zero(sp.diff(g_sym(q), tp) + g_sym(q) ** q, q_points()), "g_q' = -g_q^q (the identity d e_q(u)/du = e_q(u)^q)")
    from scipy.integrate import quad
    for qq in (0.4, 2.0 / 3.0, 1.0, 1.5, 1.9, 2.5):
        rho = lambda tt, qq=qq: 0.5 * float(q_exp_neg(torch.tensor([tt], dtype=torch.float64), qq)[0]) ** qq
        upper = np.inf if qq >= 1 else 1 / (1 - qq)
        mass = 2 * quad(rho, 0, upper, limit=400)[0]
        check(abs(mass - 1.0) < 1e-7, "total mass 1 at q = %s (numerical integration)" % q_label(qq), "mass = %.9f" % mass)
    for qq in (sp.Rational(3, 2), sp.Rational(19, 10)):
        mean_abs = sp.integrate(tp * sp.Rational(1, 2) * g_sym(qq) ** qq, (tp, 0, sp.oo))
        check(mean_abs.is_finite, "E|X| finite at q = %s" % qq, "E|X| = %s" % mean_abs)
    for qq in (sp.Integer(2), sp.Rational(5, 2)):
        mean_abs = sp.integrate(tp * sp.Rational(1, 2) * g_sym(qq) ** qq, (tp, 0, sp.oo))
        check(mean_abs == sp.oo, "E|X| infinite at q = %s" % qq, "E|X| = %s" % mean_abs)

    # ----------------------------------------------------------------- Proposition 2
    say("Proposition 2  (members and limits)")
    xs = np.linspace(-8, 8, 3201)
    laplu = np.maximum(xs, 0) - 0.5 * np.abs(xs) * np.exp(-np.abs(xs))
    check(np.max(np.abs(tslu_np(xs, 1.0) - laplu)) < 1e-14, "TsLU_1 = LapLU (b = 1)")
    for pp in (2, 3, 4):
        psig = np.maximum(xs, 0) - 0.5 * np.abs(xs) * (1 + np.abs(xs)) ** (-pp)
        check(np.max(np.abs(tslu_np(xs, 1 + 1.0 / pp, 1.0 / pp) - psig)) < 1e-13, "TsLU_{1+1/p, 1/p} = pSigLU_p for p = %d" % pp)
    psig22 = np.maximum(xs, 0) - 0.5 * np.abs(xs) * (1 + np.abs(xs) / 2) ** (-2.0)
    check(np.max(np.abs(tslu_np(xs, 1.5) - psig22)) < 1e-13, "TsLU_{3/2} = pSigLU_{2,2} = 2 pSigLU_2(x/2)")
    for mm in (1, 2, 3, 4):
        qq = 1 - 1.0 / mm
        poly = np.maximum(xs, 0) - 0.5 * np.abs(xs) * np.clip(1 - np.abs(xs) / mm, 0, None) ** mm
        f = tslu_np(xs, qq)
        check(np.max(np.abs(f - poly)) < 1e-13 and np.all(f[xs < -mm] == 0) and np.all(f[xs > mm] == xs[xs > mm]),
              "q = 1 - 1/%d: polynomial member (1 - t/%d)_+^%d, exactly ReLU for |x| > %d" % (mm, mm, mm, mm))
    ts = np.linspace(0, 10, 1001)
    for qq in (0.999, 1.001):
        d = np.max(np.abs(q_exp_neg(torch.tensor(ts), qq).numpy() - np.exp(-ts)))
        check(d < 1e-3, "g_q -> e^(-t) as q -> 1 (q = %g)" % qq, "max |g_q - e^-t| = %.2e" % d)
    d = np.max(np.abs(tslu_np(xs, -200.0) - np.maximum(xs, 0)))
    check(d < 0.003, "TsLU_q -> ReLU as q -> -inf (q = -200)", "sup |TsLU_q - ReLU| = %.4f <= 1/(2(1-q)) = %.4f" % (d, 0.5 / 201))

    # ----------------------------------------------------------------- Theorem 1
    say("Theorem 1  (smoothness class)")
    fr, fl = f_right(q, x), f_left(q, x)
    d1r, d1l = sp.diff(fr, x), sp.diff(fl, x)
    d2r, d2l = sp.diff(fr, x, 2), sp.diff(fl, x, 2)
    d3r, d3l = sp.diff(fr, x, 3), sp.diff(fl, x, 3)
    v = lambda e: sp.simplify(e.subs(x, 0))          # the one-sided formulas are smooth up to the origin
    check(v(d1r) == sp.Rational(1, 2) and v(d1l) == sp.Rational(1, 2), "f'(0+) = f'(0-) = 1/2 (symbolic, generic q)", "%s, %s" % (v(d1r), v(d1l)))
    check(v(d2r) == 1 and v(d2l) == 1, "f''(0+) = f''(0-) = 1 (symbolic, generic q)", "%s, %s" % (v(d2r), v(d2l)))
    jump = sp.simplify(v(d3r) - v(d3l))
    check(sp.simplify(jump + 3 * q) == 0, "f'''(0+) - f'''(0-) = -3q (symbolic, generic q)", "jump = %s" % jump)
    # edge: q = 2/3 (alpha = 3): f'' continuous at x = -3; q = 1/2 (alpha = 2): f'' jumps; q = 2/5 (alpha = 5/3): f'' unbounded
    for qq, alpha_ok in ((sp.Rational(2, 3), True), (sp.Rational(1, 2), False)):
        L = 1 / (1 - qq)
        inner = f_left(qq, x)                     # valid for -L < x < 0
        d2_edge = sp.limit(sp.diff(inner, x, 2), x, -L, "+")
        check((d2_edge == 0) == alpha_ok, "q = %s: f'' at the support edge x = -%s is %s (right limit %s)"
              % (qq, L, "continuous (= 0)" if alpha_ok else "discontinuous", d2_edge))
    inner = f_left(sp.Rational(2, 5), x); L = sp.Rational(5, 3)
    d2_edge = sp.limit(sp.diff(inner, x, 2), x, -L, "+")
    check(d2_edge in (sp.oo, -sp.oo, sp.zoo), "q = 2/5 (alpha = 5/3): f'' unbounded at the edge", "limit = %s" % d2_edge)
    d1_edge = sp.limit(sp.diff(inner, x), x, -L, "+")
    check(d1_edge == 0, "q = 2/5: f' continuous at the edge (C^1)", "f'(-L+) = %s" % d1_edge)

    # ----------------------------------------------------------------- Proposition 3
    say("Proposition 3  (behaviour at infinity)")
    for qq in (1.5, 1.75):
        X = 1e4
        asym = 0.5 * (qq - 1) ** (-1 / (qq - 1)) * X ** ((qq - 2) / (qq - 1))
        val = -tslu_np(np.array([-X]), qq)[0]
        check(abs(val / asym - 1) < 2e-3, "q = %s: TsLU_q(-x) ~ -(1/2)(q-1)^(-1/(q-1)) x^((q-2)/(q-1))" % q_label(qq), "ratio %.5f" % (val / asym))
    val = tslu_np(np.array([-1e6]), 2.0)[0]
    check(abs(val + 0.5) < 1e-5, "q = 2: TsLU_2(x) -> -1/2", "value at -1e6: %.6f" % val)
    val = tslu_np(np.array([-1e6]), 2.5)[0]
    check(val < -10, "q = 5/2: unbounded below", "value at -1e6: %.3g" % val)

    # ----------------------------------------------------------------- Proposition 4
    say("Proposition 4  (shape constants)")
    hp = sp.diff(h_sym(q), tp)
    hpp = sp.diff(h_sym(q), tp, 2)
    xstar = 1 / (2 - q); xinf = 2 / (2 - q)
    pq = q_points(with_t=False)
    check(sym_zero(hp.subs(tp, xstar), pq), "h'(1/(2-q)) = 0 (minimiser x* = -1/(2-q); 6 random q, 40 digits)")
    check(sym_zero(hpp.subs(tp, xinf), pq), "h''(2/(2-q)) = 0 (inflection points +-2/(2-q))")
    depth = h_sym(q).subs(tp, xstar) - sp.Rational(1, 2) * (2 - q) ** ((2 - q) / (q - 1))
    check(sym_zero(depth, pq), "depth = (1/2)(2-q)^((2-q)/(q-1))")
    check(abs(float(sp.limit(sp.Rational(1, 2) * (2 - q) ** ((2 - q) / (q - 1)), q, 1)) - 1 / (2 * math.e)) < 1e-12, "depth -> 1/(2e) at q = 1")
    # uniqueness of the zero of h' on the support: factor 1 + (q-2) t
    hp_claim = sp.Rational(1, 2) * g_sym(q) * (1 + (q - 2) * tp) / (1 + (q - 1) * tp)
    check(sym_zero(hp - hp_claim, q_points()), "h'(t) = (1/2) g_q(t) (1 + (q-2)t) / (1 + (q-1)t)")
    phi = u * sp.log(u) / (1 - u)
    dphi = sp.simplify(sp.diff(phi, u) - (sp.log(u) + 1 - u) / (1 - u) ** 2)
    check(dphi == 0, "phi'(u) = (ln u + 1 - u)/(1-u)^2 for phi(u) = u ln u/(1-u)")
    qs = np.linspace(0.05, 1.95, 381)
    dep = 0.5 * (2 - qs) ** ((2 - qs) / (qs - 1 + 1e-300 * (qs == 1)))
    dep[np.isclose(qs, 1.0)] = 1 / (2 * math.e)
    check(np.all(np.diff(dep) > 0), "depth strictly increasing in q on (0, 2) (numeric, 381 points)")

    # ----------------------------------------------------------------- Proposition 5
    say("Proposition 5  (derivative in q)")
    dg = sp.diff(g_sym(q), q)
    claimed = g_sym(q) * (sp.log(1 - (1 - q) * tp) + (1 - q) * tp / (1 - (1 - q) * tp)) / (1 - q) ** 2
    check(sym_zero(dg - claimed, q_points()), "d g_q/d q closed form (6 random (q, t) points, 40 digits)")
    lim = sp.limit(claimed.subs(tp, 3), q, 1)
    check(sp.simplify(lim - sp.Rational(9, 2) * sp.exp(-3)) == 0, "limit at q = 1 equals (1/2) t^2 e^(-t) (checked at t = 3)", "limit = %s" % lim)

    # ----------------------------------------------------------------- Proposition 6
    say("Proposition 6  (distance to ReLU, Lipschitz constant)")
    xs = np.linspace(-40, 40, 160001)
    for qq in (0.6, 2.0 / 3.0, 1.0, 1.5, 1.9):
        f = tslu_np(xs, qq)
        dmax = np.max(np.abs(f - np.maximum(xs, 0)))
        dep = 0.5 * (2 - qq) ** ((2 - qq) / (qq - 1)) if qq != 1 else 1 / (2 * math.e)
        check(abs(dmax - dep) < 1e-6, "sup |TsLU_q - ReLU| = depth at q = %s" % q_label(qq), "%.6f vs %.6f" % (dmax, dep))
        xx = torch.tensor(xs, dtype=torch.float64, requires_grad=True)
        g1 = torch.autograd.grad(TsLU(q=qq)(xx).sum(), xx)[0].numpy()
        Lq = 1 + 0.5 * ((2 - qq) / qq) ** (qq / (qq - 1)) if qq != 1 else 1 + math.exp(-2) / 2
        check(abs(np.max(np.abs(g1)) - Lq) < 1e-5 and abs(np.min(g1) - (1 - Lq)) < 1e-5,
              "Lipschitz constant L_q = 1 + (1/2)((2-q)/q)^(q/(q-1)) at q = %s" % q_label(qq), "max f' = %.6f, L_q = %.6f" % (np.max(np.abs(g1)), Lq))
    check(abs(1 + math.exp(-2) / 2 - 1.068) < 5e-4 and abs(1 + 1 / 54 - 1.019) < 5e-4, "L_1 = 1.068, L_{3/2} = 1 + 1/54 = 1.019")
    Lq_num = lambda qq: 1 + 0.5 * ((2 - qq) / qq) ** (qq / (qq - 1))
    qs6 = np.linspace(0.01, 1.99, 199)
    check(abs(Lq_num(1e-4) - 1.5) < 1e-2 and abs(Lq_num(2 - 1e-4) - 1) < 1e-2 and np.all(np.diff([Lq_num(v) for v in qs6 if abs(v - 1) > 1e-9]) < 0),
          "L_q -> 3/2 as q -> 0+, -> 1 as q -> 2-, strictly decreasing (numeric)", "L(1e-4) = %.4f, L(2-1e-4) = %.4f" % (Lq_num(1e-4), Lq_num(2 - 1e-4)))

    # ----------------------------------------------------------------- Proposition 7
    say("Proposition 7  (exact dead zone, float32)")
    for name, L in (("tslu_2d3", 3.0), ("tslu_3d4", 4.0), ("tslu_7d8", 8.0), ("tslu_2d3_s0.5", 1.5)):
        act = make_activation(name)
        xx = torch.linspace(-12, 12, 24001, requires_grad=True)
        y = act(xx); g1 = torch.autograd.grad(y.sum(), xx)[0]
        xd = xx.detach()
        dead = (y.detach()[xd < -L] == 0).all().item() and (g1[xd < -L] == 0).all().item()
        ident = (y.detach()[xd > L] == xd[xd > L]).all().item() and (g1[xd > L] == 1).all().item()
        inside = ((g1[(xd > -L) & (xd < 0)] != 0).float().mean().item())
        check(dead and ident, "%s: f = 0, f' = 0 exactly for x < -%g; f = x, f' = 1 exactly for x > %g (float32 grid, step 1e-3)" % (name, L, L),
              "inside the support f' != 0 on %.1f%% of the grid; at the edge itself rounding of q can leave a value of order 1e-40" % (100 * inside))
    for name, xstar in (("tslu_1", -1.0), ("tslu_3d2", -2.0)):
        act = make_activation(name)
        xx = torch.linspace(-12, 12, 24001, dtype=torch.float64)
        xx = xx[xx != 0].clone().requires_grad_(True)      # autograd returns 0 at x = 0 exactly (sign(0) = 0 convention)
        g1 = torch.autograd.grad(act(xx).sum(), xx)[0]
        zeros = xx.detach()[g1.abs() < 1e-12]
        near = bool(((zeros - xstar).abs() < 2e-3).all().item()) if len(zeros) else True
        check(near, "%s: f' vanishes only at x* = %g (x = 0 excluded from the grid)" % (name, xstar),
              "grid points with |f'| < 1e-12: %s" % ", ".join("%.4f" % v for v in zeros.tolist()))

    # ----------------------------------------------------------------- Proposition 8
    say("Proposition 8  (distance to LapLU)")
    expr1 = sp.Rational(1, 4) * tp ** 3 * sp.exp(-tp)                 # (1/2) t * (1/2) t^2 e^-t at q = 1
    crit = sp.solve(sp.diff(expr1, tp), tp)
    check(crit == [3] and sp.simplify(expr1.subs(tp, 3) - sp.Rational(27, 4) * sp.exp(-3)) == 0,
          "sup_t (1/2) t |d g/d q| at q = 1 is 27/(4 e^3) = %.4f, attained at t = 3" % (27 / (4 * math.e ** 3)))
    dgq = sp.lambdify((tp, q), sp.Rational(1, 2) * tp * sp.Abs(claimed), "numpy")
    tt = np.linspace(1e-6, 60, 60001)
    sup_q = []
    for qq in np.linspace(0.5, 1.5, 201):
        if abs(qq - 1) < 1e-9:
            sup_q.append(27 / (4 * math.e ** 3)); continue
        with np.errstate(all="ignore"):
            vals = np.asarray(dgq(tt, qq), dtype=float)
        if qq < 1:
            vals = np.where(tt < 1 / (1 - qq), vals, 0.0)
        sup_q.append(np.nanmax(vals))
    sup_q = np.array(sup_q)
    check(sup_q.max() <= 0.54, "sup over q in [1/2, 3/2] of (1/2) t |d g_q/d q| <= 0.54", "numeric sup = %.4f at q = %.3f" % (sup_q.max(), np.linspace(0.5, 1.5, 201)[sup_q.argmax()]))
    xs = np.linspace(-30, 30, 60001)
    laplu = np.maximum(xs, 0) - 0.5 * np.abs(xs) * np.exp(-np.abs(xs))
    worst = 0.0
    for qq in np.linspace(0.5, 1.5, 41):
        if abs(qq - 1) < 1e-9:
            continue
        worst = max(worst, np.max(np.abs(tslu_np(xs, qq) - laplu)) / abs(qq - 1))
    check(worst <= 0.54, "|TsLU_q - LapLU| <= 0.54 |q - 1| on q in [1/2, 3/2] (grid)", "max ratio = %.4f" % worst)

    # ----------------------------------------------------------------- Appendix B
    say("Appendix B  (sharp constant C* on q in [1/2, 3/2])")
    U = sp.symbols("u", positive=True); Lam = sp.symbols("L", positive=True)
    psiU = sp.log(1 + U) - U / (1 + U); H = 4 * U * (1 + U) ** -2 * psiU
    kU = (U ** 2 - 1) * sp.log(1 + U) - U * (2 * U - 1)
    check(sp.simplify(sp.diff(H, U) + 4 * kU / (1 + U) ** 4) == 0, "H'(u) = -4 k(u)/(1+u)^4 with k = (u^2-1) ln(1+u) - u(2u-1)")
    check(sp.simplify(sp.diff(kU, U) - U * (2 * sp.log(1 + U) - 3)) == 0, "k'(u) = u (2 ln(1+u) - 3)")
    ser = sp.series(Lam * sp.exp(Lam) - sp.exp(Lam) - Lam + 2 - sp.exp(-Lam), Lam, 0, 10).removeO()
    ok = all(ser.coeff(Lam, k) == (sp.Rational(1, math.factorial(k - 1)) if k % 2 else sp.Rational(k - 2, math.factorial(k))) for k in range(3, 10)) \
        and all(ser.coeff(Lam, k) == 0 for k in range(0, 3))
    check(ok, "(B3): u psi(u) = L e^L - e^L - L + 2 - e^-L = sum c_k L^k, c_k = 1/(k-1)! (k odd), (k-2)/k! (k even)")
    check(sp.simplify((sp.exp(Lam) - 1) * (Lam - 1 + sp.exp(-Lam)) - (Lam * sp.exp(Lam) - sp.exp(Lam) - Lam + 2 - sp.exp(-Lam))) == 0,
          "(B3) identity with u = e^L - 1, psi(u) = L - 1 + e^-L")
    ser2 = sp.series(sp.exp(Lam) + sp.exp(-Lam) - 2 - Lam + Lam * sp.exp(-Lam), Lam, 0, 10).removeO()
    ok2 = all(ser2.coeff(Lam, k) == (sp.Rational(1, math.factorial(k - 1)) if k % 2 else sp.Rational(2 - k, math.factorial(k))) for k in range(3, 10)) \
        and all(ser2.coeff(Lam, k) == 0 for k in range(0, 3))
    check(ok2, "(B5): w psi(-w) = e^L + e^-L - 2 - L + L e^-L = sum c'_k L^k, c'_k = 1/(k-1)! (k odd), (2-k)/k! (k even)")
    check(sp.simplify((1 - sp.exp(-Lam)) * (sp.exp(Lam) - 1 - Lam) - (sp.exp(Lam) + sp.exp(-Lam) - 2 - Lam + Lam * sp.exp(-Lam))) == 0,
          "(B5) identity with w = 1 - e^-L, psi(-w) = e^L - 1 - L")
    ustar = float(sp.nsolve(kU, U, 5.5)); Cstar = float(H.subs(U, ustar))
    check(abs(ustar - 5.5600) < 5e-5 and abs(Cstar - 0.53408) < 5e-6, "u* = 5.5600 (root of k), C* = H(u*) = 0.53408", "u* = %.6f, C* = %.6f" % (ustar, Cstar))
    uu = np.linspace(1e-4, 200, 2000001)
    Hn = 4 * uu * (1 + uu) ** -2 * (np.log1p(uu) - uu / (1 + uu))
    check(abs(Hn.max() - Cstar) < 1e-6 and np.all(np.diff(Hn[uu < ustar - 1e-3]) > 0) and np.all(np.diff(Hn[uu > ustar + 1e-3]) < 0),
          "H increases on (0, u*) and decreases on (u*, inf) (numeric, 2e6 points)")
    check(abs(sup_q.max() - Cstar) < 1e-3, "numeric sup of D over [1/2, 3/2] x [0, 60] equals C*", "%.5f vs %.5f" % (sup_q.max(), Cstar))
    check(abs(math.exp(1.5) - 1 - 3.4817) < 5e-5 and abs(27 / (4 * math.e ** 3) - 0.3361) < 5e-5 and abs(27 / 64 - 0.4219) < 5e-5,
          "constants u0 = e^(3/2) - 1 = 3.4817, 27/(4e^3) = 0.3361, 27/64 = 0.4219")

    # ----------------------------------------------------------------- Table 1
    say("Table 1  (shape constants: q, s, f''(0), x*, depth, inflection, f''' jump)")
    rows = [("TsLU_2/3", 2 / 3, 1), ("TsLU_3/4", 0.75, 1), ("LapLU", 1.0, 1), ("TsLU_5/4", 1.25, 1), ("TsLU_3/2 = pSigLU_2,2", 1.5, 1),
            ("TsLU_7/4", 1.75, 1), ("pSigLU_2", 1.5, 0.5), ("LapLU_1/2", 1.0, 0.5)]
    for lab, qq, ss in rows:
        dep = (1 / (2 * math.e)) if qq == 1 else 0.5 * (2 - qq) ** ((2 - qq) / (qq - 1))
        say("  %-24s q=%-5s s=%-4g f''(0)=%-5g x*=%-8.3f depth=%-7.3f inflection=+-%-6.2f jump=%-7.3g"
            % (lab, q_label(qq), ss, 1 / ss, -ss / (2 - qq), ss * dep, 2 * ss / (2 - qq), -3 * qq / ss ** 2))
        # numeric confirmation of x* and depth with the torch implementation
        xx = np.linspace(-12, 0, 240001)
        f = tslu_np(xx, qq, ss)
        i = np.argmin(f)
        check(abs(xx[i] + ss / (2 - qq)) < 1e-3 and abs(-f[i] - ss * dep) < 1e-6, "    numeric minimiser / depth agree for %s" % lab)

    # ----------------------------------------------------------------- Table A1
    say("Table A1  (closed forms of h, h', h'')")
    T = sp.symbols("t", nonnegative=True)
    A1 = {"q = 2/3": ((1 - T / 3) ** 3, T * (3 - T) ** 3 / 54, (3 - T) ** 2 * (3 - 4 * T) / 54, (3 - T) * (2 * T - 3) / 9),
          "q = 3/4": ((1 - T / 4) ** 4, T * (4 - T) ** 4 / 512, (4 - T) ** 3 * (4 - 5 * T) / 512, (4 - T) ** 2 * (5 * T - 8) / 128),
          "q = 1": (sp.exp(-T), T * sp.exp(-T) / 2, (1 - T) * sp.exp(-T) / 2, (T - 2) * sp.exp(-T) / 2),
          "q = 5/4": ((1 + T / 4) ** -4, 128 * T / (T + 4) ** 4, 128 * (4 - 3 * T) / (T + 4) ** 5, 512 * (3 * T - 8) / (T + 4) ** 6),
          "q = 3/2": ((1 + T / 2) ** -2, 2 * T / (T + 2) ** 2, 2 * (2 - T) / (T + 2) ** 3, 4 * (T - 4) / (T + 2) ** 4)}
    for lab, (g, h, h1, h2) in A1.items():
        hh = sp.Rational(1, 2) * T * g
        ok = sp.simplify(hh - h) == 0 and sp.simplify(sp.diff(hh, T) - h1) == 0 and sp.simplify(sp.diff(hh, T, 2) - h2) == 0
        check(ok, "%s: h, h', h'' as in Table A1 (inside the support)" % lab)

    say("")
    say("verify_tslu.py: %d check(s) failed" % len(FAILS) if FAILS else "verify_tslu.py: all checks passed")
    if args.out:
        with open(args.out, "w") as fh:
            fh.write("\n".join(OUT) + "\n")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
