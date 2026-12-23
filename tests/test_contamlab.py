import unittest
from fractions import Fraction as F

from contamlab.core import (
    aggregate, binom_pmf, constant_policy, critical_lambda, derivative,
    dp_control, fixed_cubic, fixed_points, gens_to, is_stable,
    limit_point, pareto_frontier, prob_below, sample_distribution, step,
    threshold, threshold_policy, trajectory,
)

LAMS = [F(0), F(1, 4), F(1, 2), F(3, 4), F(9, 10), F(19, 20)]


class TestMap(unittest.TestCase):
    def test_lambda_zero_is_teacher(self):
        self.assertEqual(step(F(1, 10), F(0), F(4, 5)), F(4, 5))

    def test_lambda_one_sharpens(self):
        # pure self-distillation: s^2 / (s^2 + (1-s)^2)
        self.assertEqual(step(F(3, 5), F(1), F(0)), F(9, 13))
        self.assertEqual(step(F(1, 2), F(1), F(0)), F(1, 2))
        self.assertGreater(step(F(3, 5), F(1), F(0)), F(3, 5))
        self.assertLess(step(F(2, 5), F(1), F(0)), F(2, 5))

    def test_step_exact_value(self):
        # lam=19/20, t=19/20, s=3/10
        self.assertEqual(step(F(3, 10), F(19, 20), F(19, 20)),
                         F(133, 601))

    def test_trajectory_length_and_monotone_collapse(self):
        tr = trajectory(F(3, 10), F(19, 20), F(19, 20), 8)
        self.assertEqual(len(tr), 9)
        self.assertTrue(all(a > b for a, b in zip(tr, tr[1:])))


class TestFixedPoints(unittest.TestCase):
    def test_cubic_coefficients(self):
        self.assertEqual(fixed_cubic(F(19, 20), F(19, 20)),
                         (F(19, 10), F(-57, 20), F(1), F(-19, 400)))

    def test_roots_satisfy_map(self):
        for lam, t in [(F(19, 20), F(19, 20)), (F(17, 20), F(3, 5)),
                       (F(1, 2), F(4, 5))]:
            for r in fixed_points(lam, t):
                self.assertAlmostEqual(
                    float(step(F(r).limit_denominator(10 ** 12), lam, t)),
                    r, places=9)

    def test_monostable_below_two_thirds(self):
        for lam in [F(0), F(1, 3), F(2, 3)]:
            self.assertEqual(len(fixed_points(lam, F(19, 20))), 1)

    def test_bistable_high_lambda(self):
        pts = fixed_points(F(19, 20), F(19, 20))
        self.assertEqual(len(pts), 3)
        self.assertTrue(is_stable(pts[0], F(19, 20), F(19, 20)))
        self.assertFalse(is_stable(pts[1], F(19, 20), F(19, 20)))
        self.assertTrue(is_stable(pts[2], F(19, 20), F(19, 20)))

    def test_threshold_classifies_basins(self):
        lam, t = F(19, 20), F(19, 20)
        thr = threshold(lam, t)
        self.assertAlmostEqual(thr, 0.4464, places=3)
        self.assertLess(limit_point(F(44, 100), lam, t), 0.1)
        self.assertGreater(limit_point(F(46, 100), lam, t), 0.99)
        self.assertIsNone(threshold(F(1, 2), t))

    def test_critical_lambda_increases_with_teacher(self):
        vals = [critical_lambda(t) for t in (0.55, 0.7, 0.85, 0.95)]
        self.assertTrue(all(a < b for a, b in zip(vals, vals[1:])))
        self.assertTrue(all(2 / 3 < v < 1 for v in vals))

    def test_square_root_scaling(self):
        lc = critical_lambda(0.8)
        ratios = []
        for dlam in (0.002, 0.005, 0.01, 0.02):
            pts = fixed_points(lc + dlam, 0.8)
            self.assertEqual(len(pts), 3)
            ratios.append((pts[1] - pts[0]) / dlam ** 0.5)
        # gap / sqrt(dlam) nearly constant near the saddle-node
        self.assertLess(max(ratios) / min(ratios), 1.02)

    def test_derivative_at_unstable_above_one(self):
        pts = fixed_points(F(19, 20), F(19, 20))
        self.assertGreater(derivative(pts[1], F(19, 20), F(19, 20)), 1)


class TestAggregate(unittest.TestCase):
    def test_masking(self):
        classes = [(F(3, 5), F(4, 5), F(49, 50)),
                   (F(1, 5), F(7, 10), F(49, 50)),
                   (F(1, 5), F(3, 10), F(19, 20))]
        rows = aggregate(classes, F(19, 20), 6)
        self.assertGreater(rows[-1][0], rows[0][0])       # aggregate up
        self.assertLess(rows[-1][1][2], F(1, 10))         # disagree down
        self.assertGreater(rows[-1][1][0], F(99, 100))    # agree up


class TestFrontier(unittest.TestCase):
    def test_threshold_policy_exact(self):
        safety, rel = threshold_policy(8)
        self.assertEqual(safety, F(0))
        safety0, _ = threshold_policy(0)
        self.assertEqual(safety0, F(1))

    def test_foreign_policy_dominated(self):
        pts = [threshold_policy(k) for k in range(9)]
        # k=4 has same reliability as foreign k=5 but higher safety
        self.assertEqual(pts[4][1], pts[5][1])
        self.assertGreater(pts[4][0], pts[5][0])
        self.assertNotIn(pts[5], pareto_frontier(pts))

    def test_safety_decreasing_in_k(self):
        safeties = [threshold_policy(k)[0] for k in range(9)]
        self.assertTrue(all(a > b for a, b in zip(safeties, safeties[1:])))


class TestControl(unittest.TestCase):
    def test_dp_front_loads_teacher(self):
        cost, seq = dp_control(F(1, 10), F(19, 20), 8, F(9, 10), LAMS)
        self.assertEqual(cost, F(17, 20))
        self.assertEqual(seq[0], F(1, 2))
        self.assertTrue(all(lam == F(19, 20) for lam in seq[1:]))

    def test_dp_beats_cheapest_feasible_constant(self):
        cost, _ = dp_control(F(1, 10), F(19, 20), 8, F(9, 10), LAMS)
        feasible = [c for lam in LAMS
                    for fin, c in [constant_policy(F(1, 10), lam,
                                                   F(19, 20), 8)]
                    if fin >= F(9, 10)]
        self.assertLess(cost, min(feasible))

    def test_constant_high_lambda_collapses(self):
        fin, _ = constant_policy(F(3, 10), F(19, 20), F(19, 20), 8)
        self.assertLess(fin, F(1, 10))

    def test_gens_to(self):
        self.assertEqual(gens_to(F(3, 5), F(19, 20), F(19, 20), 0.99), 4)
        self.assertIsNone(gens_to(F(3, 10), F(19, 20), F(19, 20), 0.99,
                                  cap=50))


class TestFiniteSample(unittest.TestCase):
    def test_binom_pmf_sums_to_one(self):
        self.assertEqual(sum(binom_pmf(20, F(3, 7))), F(1))

    def test_distribution_sums_to_one(self):
        dist = sample_distribution(F(3, 5), F(19, 20), F(19, 20), 10, 3)
        self.assertAlmostEqual(sum(dist.values()), 1.0, places=12)

    def test_sampling_can_cross_threshold(self):
        # deterministic limit is the high fixed point, yet resampling
        # from n=10 inputs puts real mass below the basin threshold
        dist = sample_distribution(F(3, 5), F(19, 20), F(19, 20), 10, 5)
        p = prob_below(dist, F(4464, 10000))
        self.assertGreater(p, 0.01)
        dist50 = sample_distribution(F(3, 5), F(19, 20), F(19, 20), 50, 5)
        self.assertLess(prob_below(dist50, F(4464, 10000)), p)


if __name__ == "__main__":
    unittest.main()
