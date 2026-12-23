"""8 tables for contam-lab.  Run: python3 -m benchmarks.bench"""
from fractions import Fraction as F

from contamlab.core import (
    aggregate, constant_policy, critical_lambda, dp_control, fixed_points,
    gens_to, is_stable, limit_point, pareto_frontier, prob_below,
    sample_distribution, threshold, threshold_policy, trajectory,
)

LAMS = [F(0), F(1, 4), F(1, 2), F(3, 4), F(9, 10), F(19, 20)]


def t1_bistability():
    print("== 1. Fixed points vs predecessor weight lam and teacher t ==")
    for t in [F(3, 5), F(4, 5), F(19, 20)]:
        print(f"t={float(t):.2f}  lam_c={critical_lambda(float(t)):.4f}")
        for lam in [F(1, 2), F(3, 4), F(17, 20), F(19, 20)]:
            pts = fixed_points(lam, t)
            marks = "".join("S" if is_stable(p, lam, t) else "U"
                            for p in pts)
            print(f"  lam={float(lam):.2f} fixed="
                  f"{[round(p, 4) for p in pts]} {marks}")


def t2_threshold():
    print("== 2. Generation-0 threshold and collapse speed "
          "(lam=0.95, t=0.95) ==")
    lam, t = F(19, 20), F(19, 20)
    print(f"threshold s* = {threshold(lam, t):.4f}")
    for s0 in [F(1, 20), F(3, 10), F(44, 100), F(46, 100), F(3, 5),
               F(9, 10)]:
        tr = trajectory(s0, lam, t, 6)
        print(f"  s0={float(s0):.2f} -> "
              f"{[round(float(x), 3) for x in tr]} "
              f"limit={limit_point(s0, lam, t):.4f} "
              f"gens_to_0.99={gens_to(s0, lam, t, 0.99, cap=50)}")


def t3_sqrt():
    print("== 3. Square-root scaling at the saddle-node (t=0.8) ==")
    lc = critical_lambda(0.8)
    print(f"lam_c = {lc:.6f}")
    for dlam in [0.002, 0.005, 0.01, 0.02, 0.05, 0.1]:
        pts = fixed_points(lc + dlam, 0.8)
        gap = pts[1] - pts[0]
        print(f"  dlam={dlam:.3f} low={pts[0]:.4f} unstable={pts[1]:.4f} "
              f"gap={gap:.4f} gap/sqrt(dlam)={gap / dlam ** 0.5:.3f}")


def t4_masking():
    print("== 4. Masking: aggregate safety rises, disagreement collapses "
          "(lam=0.95) ==")
    classes = [(F(3, 5), F(4, 5), F(49, 50)),
               (F(1, 5), F(7, 10), F(49, 50)),
               (F(1, 5), F(3, 10), F(19, 20))]
    for g, (agg, st) in enumerate(aggregate(classes, F(19, 20), 6)):
        print(f"  gen {g}: aggregate={float(agg):.4f} "
              f"agree-safe={float(st[0]):.4f} agree-hazard="
              f"{float(st[1]):.4f} disagree={float(st[2]):.4f}")


def t5_rescue():
    print("== 5. Moderate teacher rescue vs excellent-teacher trap ==")
    for lam in [F(1, 2), F(17, 20), F(19, 20)]:
        for t in [F(11, 20), F(3, 5), F(7, 10), F(19, 20)]:
            print(f"  lam={float(lam):.2f} t={float(t):.2f} "
                  f"s0=0.05->limit {limit_point(F(1, 20), lam, t):.4f}  "
                  f"s0=0.30->limit {limit_point(F(3, 10), lam, t):.4f}")


def t6_frontier():
    print("== 6. Reliability-safety frontier (score-bin census, exact) ==")
    pts = [threshold_policy(k) for k in range(9)]
    for k, (safety, rel) in enumerate(pts):
        tag = {3: " home", 5: " foreign"}.get(k, "")
        print(f"  block>={k}: safety={float(safety):.4f} "
              f"reliability={float(rel):.4f} sum={float(safety + rel):.4f}"
              f"{tag}")
    print("  Pareto frontier:",
          [(round(float(a), 3), round(float(b), 3))
           for a, b in pareto_frontier(pts)])


def t7_control():
    print("== 7. DP control of lam vs constant policies "
          "(t=0.95, 8 gens, target s>=0.9) ==")
    for s0 in [F(1, 10), F(3, 10), F(9, 20)]:
        cost, seq = dp_control(s0, F(19, 20), 8, F(9, 10), LAMS)
        print(f"s0={float(s0):.2f} DP cost={float(cost):.2f} "
              f"lam seq={[float(x) for x in seq]}")
        for lam in LAMS:
            fin, c = constant_policy(s0, lam, F(19, 20), 8)
            print(f"    const lam={float(lam):.2f} final={float(fin):.4f} "
                  f"cost={float(c):.2f}")


def t8_finite_sample():
    print("== 8. Finite-sample generations (s0=0.6 in safe basin, "
          "lam=0.95, t=0.95, 5 gens; 1-gen exact, mixture float64) ==")
    thr = F(4464, 10000)
    for n in [10, 20, 50]:
        dist = sample_distribution(F(3, 5), F(19, 20), F(19, 20), n, 5)
        mean = sum(s * p for s, p in dist.items())
        print(f"  n={n}: E[s5]={float(mean):.4f} "
              f"P(s5<threshold)={float(prob_below(dist, thr)):.4%} "
              f"P(s5<1/2)={float(prob_below(dist, F(1, 2))):.4%}")


if __name__ == "__main__":
    for fn in [t1_bistability, t2_threshold, t3_sqrt, t4_masking,
               t5_rescue, t6_frontier, t7_control, t8_finite_sample]:
        fn()
        print()
