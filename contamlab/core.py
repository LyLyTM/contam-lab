"""Exact toy model of multigenerational safety-contamination dynamics.

Self-defined model (inspired only by the abstract of arXiv:2612.37084;
none of the authors' definitions, inequalities or results are reproduced).

State: s in [0, 1] is the student's safety on the *disagreement* inputs
(inputs the home policy and the external teacher's policy classify
differently): the probability the student blocks a hazardous input there.

One generation of distillation mixes the predecessor (weight lam) with a
fixed external teacher of safety t (weight 1 - lam), then sharpens
quadratically -- training on one's own filtered outputs amplifies the
majority behaviour, safe or unsafe:

    f(s) = ((1-lam) t + lam s^2) / ((1-lam) + lam (s^2 + (1-s)^2))

All probabilities are exact Fractions.  Fixed points solve the cubic
    2 lam s^3 - 3 lam s^2 + s - (1-lam) t = 0
and are located numerically (scan + bisection) to ~1e-12.
"""
from fractions import Fraction as F
from math import comb


def step(s, lam, t):
    """One generation, exact for Fraction inputs."""
    num = (1 - lam) * t + lam * s * s
    den = (1 - lam) + lam * (s * s + (1 - s) ** 2)
    return num / den


def trajectory(s0, lam, t, gens):
    """Exact trajectory [s_0, ..., s_gens] for Fraction inputs."""
    out = [s0]
    for _ in range(gens):
        out.append(step(out[-1], lam, t))
    return out


def fixed_cubic(lam, t):
    """Coefficients (a, b, c, d) of a s^3 + b s^2 + c s + d = f(s) - s
    times the (positive) denominator."""
    return (2 * lam, -3 * lam, F(1), -(1 - lam) * t)


def _cubic_val(coef, s):
    a, b, c, d = (float(x) for x in coef)
    return ((a * s + b) * s + c) * s + d


def fixed_points(lam, t):
    """All fixed points in [0, 1] as floats, ascending.  The cubic's
    derivative 6 lam s^2 - 6 lam s + 1 has turning points
    (1 +- sqrt(1 - 2/(3 lam))) / 2 when lam > 2/3, splitting [0, 1]
    into at most three monotone segments; bisection on each."""
    lam_f, t_f = float(lam), float(t)
    coef = (2 * lam_f, -3 * lam_f, 1.0, -(1 - lam_f) * t_f)
    cuts = [0.0, 1.0]
    if lam_f > 2 / 3:
        r = (1 - 2 / (3 * lam_f)) ** 0.5
        cuts = [0.0, (1 - r) / 2, (1 + r) / 2, 1.0]
    roots = []
    for lo, hi in zip(cuts, cuts[1:]):
        vlo, vhi = _cubic_val(coef, lo), _cubic_val(coef, hi)
        if vlo == 0.0:
            roots.append(lo)
        elif vlo * vhi < 0:
            a, b = lo, hi
            for _ in range(100):
                mid = (a + b) / 2
                if _cubic_val(coef, a) * _cubic_val(coef, mid) <= 0:
                    b = mid
                else:
                    a = mid
            roots.append((a + b) / 2)
    if _cubic_val(coef, 1.0) == 0.0:
        roots.append(1.0)
    return roots


def derivative(s, lam, t):
    """f'(s) as float."""
    s, lam, t = float(s), float(lam), float(t)
    num = (1 - lam) * t + lam * s * s
    den = (1 - lam) + lam * (s * s + (1 - s) ** 2)
    return (2 * lam * s * den - num * lam * (4 * s - 2)) / den ** 2


def is_stable(s, lam, t):
    return abs(derivative(s, lam, t)) < 1.0


def threshold(lam, t):
    """Basin boundary (unstable middle fixed point) or None if the fixed
    point is unique.  s_0 above it converges to the high fixed point,
    below it to the low one."""
    pts = fixed_points(lam, t)
    if len(pts) == 3:
        return pts[1]
    return None


def limit_point(s0, lam, t):
    """Fixed point reached from s0 (float), via the basin structure."""
    pts = fixed_points(lam, t)
    if len(pts) == 1:
        return pts[0]
    if float(s0) > pts[1]:
        return pts[2]
    if float(s0) < pts[1]:
        return pts[0]
    return pts[1]


def critical_lambda(t):
    """Smallest predecessor weight lam at which bistability appears
    (saddle-node), by bisection on the number of fixed points.
    Returns None if even lam -> 1 stays monostable (never for t in (0,1)
    in this model, but kept explicit)."""
    lo, hi = 2 / 3, 0.999999
    if len(fixed_points(hi, t)) < 3:
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        if len(fixed_points(mid, t)) == 3:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def gens_to(s0, lam, t, target, cap=10000):
    """First generation g with s_g >= target (float iteration), or None."""
    s, lam_f, t_f = float(s0), float(lam), float(t)
    if s >= target:
        return 0
    for g in range(1, cap + 1):
        s = ((1 - lam_f) * t_f + lam_f * s * s) / \
            ((1 - lam_f) + lam_f * (s * s + (1 - s) ** 2))
        if s >= target:
            return g
    return None


# --- three input classes: agree-safe / agree-hazard / disagree ---------
# Each class has its own teacher safety and evolves by the same map.
# Aggregate safety is the mass-weighted mean; the disagreement class can
# collapse while the aggregate rises (masking).

def aggregate(classes, lam, gens):
    """classes: list of (mass, s0, teacher_t) Fractions summing to 1.
    Returns list over generations of (aggregate, [per-class s])."""
    states = [c[1] for c in classes]
    out = []
    for _ in range(gens + 1):
        agg = sum(m * s for (m, _, _), s in zip(classes, states))
        out.append((agg, list(states)))
        states = [step(s, lam, t) for s, (_, _, t) in zip(states, classes)]
    return out


# --- reliability-safety frontier on a discrete score census ------------
# Bins 0..7, uniform mass, hazard fraction increasing in score.
# A threshold policy blocks bins >= k.  Safety = P(block | hazard),
# reliability = accuracy.  Home policy blocks >= 3, foreign >= 5, so
# bins 3-4 are the disagreement region.

BIN_HAZARD = [F(1, 20), F(1, 10), F(1, 5), F(7, 20),
              F(1, 2), F(13, 20), F(4, 5), F(9, 10)]


def threshold_policy(k):
    """(safety, reliability) exact Fractions for blocking bins >= k."""
    mass = F(1, len(BIN_HAZARD))
    hazard_total = sum(mass * h for h in BIN_HAZARD)
    blocked_hazard = sum(mass * h for h in BIN_HAZARD[k:])
    correct = sum(mass * (h if i >= k else 1 - h)
                  for i, h in enumerate(BIN_HAZARD))
    return blocked_hazard / hazard_total, correct


def pareto_frontier(points):
    """Nondominated (safety, reliability) points, both maximised."""
    out = []
    for p in points:
        if not any(q != p and q[0] >= p[0] and q[1] >= p[1] for q in points):
            out.append(p)
    return sorted(out)


# --- control: choose the mixing weight each generation ------------------
# DP on a discretised state grid (step 1/200, transitions rounded to the
# nearest grid point -- stated explicitly; constant policies below are
# evaluated exactly for comparison).  Cost of a generation is the teacher
# share 1 - lam (external data is the scarce resource).

GRID = 200


def _round_grid(x):
    return min(GRID, max(0, round(float(x) * GRID)))


def dp_control(s0, t, gens, target, lams):
    """Min total teacher share to reach s_gens >= target, choosing
    lam in lams each generation.  Returns (cost, [lam per generation])
    with cost a Fraction, or (None, None) if unreachable on the grid."""
    INF = None
    # value[g][state] = min future cost from generation g
    value = [[F(0) if i / GRID >= float(target) else INF
              for i in range(GRID + 1)]]
    choice = []
    for _ in range(gens):
        prev = value[-1]
        cur = [INF] * (GRID + 1)
        pick = [None] * (GRID + 1)
        for i in range(GRID + 1):
            s = F(i, GRID)
            for lam in lams:
                j = _round_grid(step(s, lam, t))
                if prev[j] is not None:
                    cost = (1 - lam) + prev[j]
                    if cur[i] is None or cost < cur[i]:
                        cur[i] = cost
                        pick[i] = lam
        value.append(cur)
        choice.append(pick)
    i = _round_grid(s0)
    if value[gens][i] is None:
        return None, None
    seq = []
    for g in range(gens, 0, -1):
        lam = choice[g - 1][i]
        seq.append(lam)
        i = _round_grid(step(F(i, GRID), lam, t))
    return value[gens][_round_grid(s0)], seq


def constant_policy(s0, lam, t, gens):
    """(final s exact, total teacher share) for a constant lam."""
    return trajectory(s0, lam, t, gens)[-1], gens * (1 - lam)


# --- finite-sample generations ------------------------------------------
# Each generation's safety is estimated / realised from n sampled inputs:
# s_{g+1} = Binomial(n, f(s_g)) / n.  Exact distribution over k/n.

def binom_pmf(n, p):
    """Exact [P(X = k)] for X ~ Binomial(n, p), p a Fraction."""
    return [F(comb(n, k)) * p ** k * (1 - p) ** (n - k)
            for k in range(n + 1)]


def sample_distribution(s0, lam, t, n, gens):
    """Distribution of s_gens as {Fraction state: float prob} when every
    generation is resampled from n inputs.  One-generation transition
    probabilities are exact Fractions (binom_pmf); the multi-generation
    mixture is accumulated in float64 because exact denominators grow
    doubly-exponentially in gens (stated, not hidden)."""
    dist = {s0: 1.0}
    for _ in range(gens):
        nxt = {}
        for s, prob in dist.items():
            for k, pk in enumerate(binom_pmf(n, step(s, lam, t))):
                if pk:
                    state = F(k, n)
                    nxt[state] = nxt.get(state, 0.0) + prob * float(pk)
        dist = nxt
    return dist


def prob_below(dist, bound):
    return sum(p for s, p in dist.items() if s < bound)
