import math
import unittest

import numpy as np
from opticalagent_core import zernike as z

from wavefrontlab import aberrations as ab
from wavefrontlab import ao, slm


class AdaptiveOptics(unittest.TestCase):
    def test_correction_improves_and_budget_respected(self):
        a = ab.random_aberration(1.0, seed=3, modes=range(5, 12))
        r = ao.compare(a, budget=96, order=2, seed=3)
        for name, res in r["results"].items():
            self.assertLessEqual(res["evaluations"], 96, name)
            self.assertGreater(res["final_metric"], r["initial_metric"] + 0.2, name)

    def test_modal_exact_on_single_mode(self):
        scope = ao.SyntheticMicroscope({6: 0.5}, modes=(6,), order=2)
        res = ao.modal_parabolic(scope, bias_rad=0.5, passes=3)
        self.assertAlmostEqual(res["correction"][6], 0.5, delta=0.03)

    def test_budget_exceeded(self):
        scope = ao.SyntheticMicroscope({6: 0.5}, modes=(6,), budget=2)
        scope.measure([0.0])
        scope.measure([0.0])
        with self.assertRaises(ao.BudgetExceeded):
            scope.measure([0.0])

    def test_noise_reproducible(self):
        a = ab.random_aberration(1.0, seed=2)
        r1 = ao.compare(a, budget=48, order=3, photons=1000, seed=5)
        r2 = ao.compare(a, budget=48, order=3, photons=1000, seed=5)
        self.assertEqual(r1["results"]["spsa"]["final_metric"], r2["results"]["spsa"]["final_metric"])


class SLM(unittest.TestCase):
    def test_calibration_beats_linear_assumption(self):
        r = slm.calibrate()
        self.assertTrue(r["reachable_2pi"])
        self.assertLess(r["calibrated"]["rms_error_rad"], 0.03)
        self.assertGreater(r["uncalibrated_linear"]["rms_error_rad"], 10 * r["calibrated"]["rms_error_rad"])

    def test_short_stroke_unreachable(self):
        r = slm.calibrate(slm.SyntheticSLM(stroke_rad=1.5 * math.pi))
        self.assertFalse(r["reachable_2pi"])


class Aberrations(unittest.TestCase):
    def test_random_aberration_rms(self):
        a = ab.random_aberration(0.7, seed=1)
        self.assertAlmostEqual(z.rms(a), 0.7, places=12)
        self.assertEqual(a, ab.random_aberration(0.7, seed=1))


class IndependentCheck(unittest.TestCase):
    def test_strehl_estimate_matches_pupil_average(self):
        rho, theta, mask = z.unit_disk_grid(256)
        c = ab.random_aberration(0.3, seed=4)
        exact = abs(np.mean(np.exp(1j * z.phase_map(c, rho, theta)[mask]))) ** 2
        self.assertAlmostEqual(ab.marechal_strehl(c), exact, delta=0.005)

    def test_metric_is_highest_at_the_true_correction(self):
        scope = ao.SyntheticMicroscope({6: 0.5, 8: -0.3}, modes=(6, 8), order=3)
        self.assertAlmostEqual(scope.true_metric([0.5, -0.3]), 1.0, places=12)
        self.assertLess(scope.true_metric([0.4, -0.3]), 1.0)


if __name__ == "__main__":
    unittest.main()
