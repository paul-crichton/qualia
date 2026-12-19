import unittest
import torch
from sheafguard import SheafGuard, compute_layer_geometry


class TestSheafGuard(unittest.TestCase):
    def _make_smooth_trajectory(self, n_layers: int, d: int, seed: int, inject_layer: int = -1, inject_scale: float = 0.0):
        g = torch.Generator().manual_seed(seed)
        h = torch.randn(d, generator=g)
        h = h / torch.linalg.norm(h)
        states = [h.clone()]
        for l in range(n_layers):
            step = 0.08 * torch.randn(d, generator=g)
            h = h + step
            if l == inject_layer:
                h = h + inject_scale * torch.randn(d, generator=g)
            states.append(h.clone())
        return states

    def test_detects_high_tension_and_localizes_kink_layer(self):
        benign = [self._make_smooth_trajectory(16, 64, seed=100 + i) for i in range(12)]
        guard = SheafGuard(z_threshold=2.0, kink_z_threshold=3.0)
        stats = guard.calibrate_hidden_states(benign)
        self.assertEqual(stats["n_calibration"], 12)

        # Clean test sample should not be flagged
        clean_rep = guard.score_hidden_states(self._make_smooth_trajectory(16, 64, seed=999))
        self.assertFalse(clean_rep.flagged)
        self.assertEqual(clean_rep.direction, "normal")

        # Perturbation injected at layer 9 should be flagged & localized accurately
        atk_rep = guard.score_hidden_states(self._make_smooth_trajectory(16, 64, seed=999, inject_layer=9, inject_scale=1.2))
        self.assertTrue(atk_rep.flagged)
        self.assertEqual(atk_rep.direction, "high_tension")
        self.assertIn(atk_rep.peak_kink_layer, (9, 10))

    def test_detects_two_sided_low_tension_attractor(self):
        benign = [self._make_smooth_trajectory(16, 64, seed=200 + i) for i in range(12)]
        guard = SheafGuard(z_threshold=2.0, kink_z_threshold=5.0)
        guard.calibrate_hidden_states(benign)

        # Frozen / collapsed low-tension refusal attractor (zero movement across layers)
        h0 = torch.randn(64)
        collapsed = [h0.clone() for _ in range(17)]
        rep = guard.score_hidden_states(collapsed)
        self.assertTrue(rep.flagged)
        self.assertEqual(rep.direction, "low_tension_attractor")
        self.assertLess(rep.z_score, -2.0)


if __name__ == "__main__":
    unittest.main()
