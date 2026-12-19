"""
Exact-SO(d) Parallel-Transport Fibers & Streaming State Co-Processor.

Implements:
  - MatrixExpSOFiber: Surjective Lie-exponential SO(d) parallel transport (Exp. 67, 69, 70).
  - CayleySOFiber: Strictly monotone Cayley-chart SO(d) parallel transport (Exp. 64, 65).
  - SheafCoProcessor: Streaming O(1)-memory co-processor with Stage-2 geometric polish,
    exact float64 rollout, Holonomy Grokking certificate (RMS path spread), and built-in
    exact 3D rigid-body SO(3) cube orientation mode.
"""

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class MatrixExpSOFiber(nn.Module):
    """Surjective exact-SO(d) fiber via torch.linalg.matrix_exp(A), A = -A^T."""

    def __init__(self, d_emb: int, d_fiber: int):
        super().__init__()
        self.d_fiber = d_fiber
        self.gen = nn.Linear(d_emb, d_fiber * d_fiber)
        self.h0 = nn.Parameter(torch.randn(1, d_fiber))
        nn.init.normal_(self.gen.weight, std=0.15)
        nn.init.zeros_(self.gen.bias)

    def token_matrices(self, e: torch.Tensor) -> torch.Tensor:
        B, T, _ = e.shape
        d = self.d_fiber
        G = self.gen(e).view(B, T, d, d)
        A = 0.5 * (G - G.transpose(-1, -2))
        return torch.linalg.matrix_exp(A.reshape(B * T, d, d)).view(B, T, d, d)

    def forward(self, e: torch.Tensor, eval_fp64: bool = True) -> torch.Tensor:
        B, T, _ = e.shape
        M = self.token_matrices(e)
        h = F.normalize(self.h0, dim=-1).expand(B, -1)
        if (not self.training) and eval_fp64:
            M64, h64 = M.double(), h.double()
            for t in range(T):
                h64 = torch.bmm(M64[:, t], h64.unsqueeze(-1)).squeeze(-1)
            return h64.to(e.dtype)
        for t in range(T):
            h = torch.bmm(M[:, t], h.unsqueeze(-1)).squeeze(-1)
        return h

    @torch.no_grad()
    def orthogonality_error(self, e_tokens: torch.Tensor) -> float:
        M = self.token_matrices(e_tokens.unsqueeze(0)).squeeze(0).double()
        I = torch.eye(self.d_fiber, device=M.device, dtype=torch.float64)
        return float(max(torch.linalg.norm(M[k].T @ M[k] - I).item() for k in range(M.shape[0])))


class CayleySOFiber(nn.Module):
    """Strictly monotone Cayley-chart exact-SO(d) fiber (I - 0.5A)^{-1}(I + 0.5A)."""

    def __init__(self, d_emb: int, d_fiber: int):
        super().__init__()
        self.d_fiber = d_fiber
        self.gen = nn.Linear(d_emb, d_fiber * d_fiber)
        self.h0 = nn.Parameter(torch.randn(1, d_fiber))
        nn.init.normal_(self.gen.weight, std=0.06)
        nn.init.zeros_(self.gen.bias)

    def token_matrices(self, e: torch.Tensor) -> torch.Tensor:
        B, T, _ = e.shape
        d = self.d_fiber
        I = torch.eye(d, device=e.device, dtype=e.dtype).view(1, 1, d, d)
        G = self.gen(e).view(B, T, d, d)
        A = 0.5 * (G - G.transpose(-1, -2))
        return torch.linalg.solve(
            (I - 0.5 * A).reshape(B * T, d, d),
            (I + 0.5 * A).reshape(B * T, d, d),
        ).view(B, T, d, d)

    def forward(self, e: torch.Tensor, eval_fp64: bool = True) -> torch.Tensor:
        B, T, _ = e.shape
        M = self.token_matrices(e)
        h = F.normalize(self.h0, dim=-1).expand(B, -1)
        if (not self.training) and eval_fp64:
            M64, h64 = M.double(), h.double()
            for t in range(T):
                h64 = torch.bmm(M64[:, t], h64.unsqueeze(-1)).squeeze(-1)
            return h64.to(e.dtype)
        for t in range(T):
            h = torch.bmm(M[:, t], h.unsqueeze(-1)).squeeze(-1)
        return h

    @torch.no_grad()
    def orthogonality_error(self, e_tokens: torch.Tensor) -> float:
        M = self.token_matrices(e_tokens.unsqueeze(0)).squeeze(0).double()
        I = torch.eye(self.d_fiber, device=M.device, dtype=torch.float64)
        return float(max(torch.linalg.norm(M[k].T @ M[k] - I).item() for k in range(M.shape[0])))


class SheafCoProcessor(nn.Module):
    """
    Streaming O(1)-memory Exact-SO(d) Geometric State Co-Processor.
    Supports both:
      1. Learned discrete-codebook fibers (trained via Stage-2 Geometric Precision Polish)
      2. Analytic exact-SO(3) 3D rigid-body orientation mode (`SheafCoProcessor.exact_so3_cube()`)
    """

    def __init__(
        self,
        op_names: Sequence[str],
        n_states: int,
        d_emb: int = 48,
        d_fiber: int = 10,
        chart: str = "matrix_exp",
        state_names: Optional[Sequence[str]] = None,
    ):
        super().__init__()
        self.op_names = list(op_names)
        self.op_to_id: Dict[str, int] = {name: i for i, name in enumerate(self.op_names)}
        self.n_states = n_states
        self.d_fiber = d_fiber
        self.state_names = list(state_names) if state_names is not None else [f"state_{i}" for i in range(n_states)]
        self.tok_emb = nn.Embedding(len(self.op_names), d_emb)
        self.fiber = MatrixExpSOFiber(d_emb, d_fiber) if chart == "matrix_exp" else CayleySOFiber(d_emb, d_fiber)
        self.prototypes = nn.Parameter(torch.randn(n_states, d_fiber))
        self.logit_scale = nn.Parameter(torch.tensor(12.0))

        # Optional analytic matrix table for exact_so3_cube() zero-training mode
        self._analytic_mats: Optional[torch.Tensor] = None
        self._analytic_protos: Optional[torch.Tensor] = None
        self._stream_state: Optional[torch.Tensor] = None
        self._step_count: int = 0

    @classmethod
    def exact_so3_cube(cls) -> "SheafCoProcessor":
        """Instantiate an exact zero-training 3D rigid-body SO(3) orientation co-processor (24 orientations)."""
        op_names = ["PITCH_UP", "PITCH_DOWN", "ROLL_RIGHT", "ROLL_LEFT", "YAW_CW", "YAW_CCW", "NOOP"]
        Rx = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)
        Ry = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=np.float64)
        Rz = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float64)
        I3 = np.eye(3, dtype=np.float64)
        gens3 = [Rx, Rx.T, Ry, Ry.T, Rz, Rz.T, I3]

        # Embed 3x3 rotation matrix R as 6x6 block-diagonal diag(R, R) acting on [e_z; e_x] in R^6
        # so all 24 3D orientations have distinct unit-norm states in S^5!
        def embed6(R: np.ndarray) -> np.ndarray:
            M = np.zeros((6, 6), dtype=np.float64)
            M[:3, :3] = R
            M[3:, 3:] = R
            return M

        h0 = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0], dtype=np.float64) / np.sqrt(2.0)
        face_lbl = {(0, 0, 1): "TOP", (0, 0, -1): "BOTTOM", (0, 1, 0): "BACK", (0, -1, 0): "FRONT", (1, 0, 0): "RIGHT", (-1, 0, 0): "LEFT"}

        # BFS all 24 orientations
        states_R = [I3]
        seen = {tuple(np.round(I3).astype(int).flatten())}
        queue = [I3]
        while queue:
            cur = queue.pop(0)
            for G in gens3[:6]:
                nxt = G @ cur
                k = tuple(np.round(nxt).astype(int).flatten())
                if k not in seen:
                    seen.add(k)
                    states_R.append(nxt)
                    queue.append(nxt)

        protos = []
        state_names = []
        for R in states_R:
            v = embed6(R) @ h0
            protos.append(v)
            top_v = tuple(np.round(R @ np.array([0, 0, 1])).astype(int).tolist())
            right_v = tuple(np.round(R @ np.array([1, 0, 0])).astype(int).tolist())
            state_names.append(f"TOP={face_lbl[top_v]},RIGHT={face_lbl[right_v]}")

        obj = cls(op_names=op_names, n_states=24, d_emb=8, d_fiber=6, state_names=state_names)
        obj._analytic_mats = torch.tensor(np.stack([embed6(G) for G in gens3], axis=0), dtype=torch.float64)
        obj._analytic_protos = torch.tensor(np.stack(protos, axis=0), dtype=torch.float64)
        obj._analytic_h0 = torch.tensor(h0, dtype=torch.float64)
        obj.reset()
        return obj

    def forward_with_geo(self, idx: torch.Tensor, y: Optional[torch.Tensor] = None):
        e = self.tok_emb(idx)
        h = self.fiber(e, eval_fp64=(not self.training))
        C = F.normalize(self.prototypes, dim=-1)
        logits = self.logit_scale.clamp(2.0, 30.0) * (h @ C.T)
        if y is None:
            return logits
        geo = ((h - C[y]) ** 2).sum(dim=-1).mean()
        return logits, geo

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.forward_with_geo(idx, y=None)

    @torch.no_grad()
    def reset(self) -> None:
        """Reset streaming state to identity h_0 (float64)."""
        if self._analytic_mats is not None:
            self._stream_state = self._analytic_h0.clone()
        else:
            self._stream_state = F.normalize(self.fiber.h0, dim=-1).squeeze(0).double().clone()
        self._step_count = 0

    @torch.no_grad()
    def step_id(self, op_id: int) -> int:
        """Advance streaming state by 1 operator in O(d^2) time and O(1) memory."""
        if self._stream_state is None:
            self.reset()
        if self._analytic_mats is not None:
            M = self._analytic_mats[op_id]
        else:
            device = self.tok_emb.weight.device
            e = self.tok_emb(torch.tensor([[op_id]], device=device))
            M = self.fiber.token_matrices(e).squeeze(0).squeeze(0).double().to(self._stream_state.device)
        self._stream_state = M @ self._stream_state
        self._step_count += 1
        return self.current_state_id()

    @torch.no_grad()
    def step_label(self, op_name: str) -> int:
        if op_name not in self.op_to_id:
            raise KeyError(f"Unknown operator '{op_name}'. Valid: {self.op_names}")
        return self.step_id(self.op_to_id[op_name])

    @torch.no_grad()
    def current_state_id(self) -> int:
        if self._stream_state is None:
            self.reset()
        if self._analytic_protos is not None:
            sims = self._analytic_protos @ self._stream_state
        else:
            C = F.normalize(self.prototypes, dim=-1).double().to(self._stream_state.device)
            sims = C @ self._stream_state
        return int(torch.argmax(sims).item())

    def current_state_name(self) -> str:
        return self.state_names[self.current_state_id()]

    @torch.no_grad()
    def measure_rms_spread(self, x_eval: torch.Tensor, y_eval: torch.Tensor) -> float:
        """Zero-OOD-data Holonomy Grokking certificate: RMS_spread < 0.02 predicts exact long-horizon OOD."""
        self.eval()
        e = self.tok_emb(x_eval)
        h = self.fiber(e, eval_fp64=True)
        C = F.normalize(self.prototypes, dim=-1)
        return float(torch.sqrt(((h - C[y_eval]) ** 2).sum(dim=-1).mean()).item())
