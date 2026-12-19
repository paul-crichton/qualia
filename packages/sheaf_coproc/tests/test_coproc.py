import unittest
import numpy as np
import torch
from sheaf_coproc import CayleySOFiber, MatrixExpSOFiber, OpenAICompatibleRouter, SheafCoProcessor


class TestSheafCoProc(unittest.TestCase):
    def test_exact_orthogonality_both_charts(self):
        e = torch.randn(8, 16)
        for cls in (MatrixExpSOFiber, CayleySOFiber):
            fiber = cls(d_emb=16, d_fiber=8)
            err = fiber.orthogonality_error(e)
            self.assertLess(err, 1e-5)

    def test_exact_so3_cube_10000_steps_zero_drift(self):
        coproc = SheafCoProcessor.exact_so3_cube()
        # 4 quarter turns in a row returns to identity
        start = coproc.current_state_name()
        for _ in range(4):
            coproc.step_label("PITCH_UP")
        self.assertEqual(coproc.current_state_name(), start)

        # Non-Abelian check: PITCH_UP then ROLL_RIGHT != ROLL_RIGHT then PITCH_UP
        coproc.reset()
        coproc.step_label("PITCH_UP")
        coproc.step_label("ROLL_RIGHT")
        s_ab = coproc.current_state_name()

        coproc.reset()
        coproc.step_label("ROLL_RIGHT")
        coproc.step_label("PITCH_UP")
        s_ba = coproc.current_state_name()
        self.assertNotEqual(s_ab, s_ba)

        # 10,000-step stress test: 2,500 random 4-step identity loops + NOOPs -> exact identity!
        coproc.reset()
        rng = np.random.default_rng(42)
        ops = ["PITCH_UP", "ROLL_RIGHT", "YAW_CW"]
        for _ in range(2500):
            op = ops[int(rng.integers(0, 3))]
            for _ in range(4):
                coproc.step_label(op)
            coproc.step_label("NOOP")
        self.assertEqual(coproc.current_state_name(), start)
        self.assertAlmostEqual(float(torch.linalg.norm(coproc._stream_state).item()), 1.0, places=10)

    def test_router_response_parsing(self):
        router = OpenAICompatibleRouter(labels=["PITCH_UP", "ROLL_RIGHT", "NOOP"])
        self.assertEqual(router.parse_response("  pitch_up\n"), "PITCH_UP")
        self.assertEqual(router.parse_response("The label is ROLL_RIGHT."), "ROLL_RIGHT")
        self.assertEqual(router.parse_response("unclear weather"), "NOOP")


if __name__ == "__main__":
    unittest.main()
