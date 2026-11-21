"""MoMuSAM (arXiv:2610.37225, Algorithm 2) vs a literal transcription, on a deterministic oracle."""
import torch

from synthetic_ablations.algorithms import SPEC_BY_NAME, Engine, OptimizerState
from synthetic_ablations.linalg import newton_schulz5


class QuadOracle:
    """f(W) = 0.5 * ||A W - B||^2 per seed; gradient A^T (A W - B). Deterministic, so no sampling."""
    def __init__(self, A, B):
        self.A, self.B = A, B

    def gradients(self, Ws, sample):
        return [self.A.T @ (self.A @ w - self.B) for w in Ws]


def reference(W0, oracle, eta, mu, rho, T):
    W, M, delta = W0.clone(), torch.zeros_like(W0), torch.zeros_like(W0)       # M_0 = 0, delta_1 = 0
    for _ in range(T):
        g = oracle.gradients([W + delta], None)[0]                             # grad at W_{t-1}+delta_t
        M = mu * M + (1 - mu) * g                                              # EMA momentum
        O = newton_schulz5(M, 5)                                               # Polar(M_t)
        W = W - eta * O                                                        # no shape scale, no Nesterov
        delta = rho * M / (M.flatten(1).norm(dim=1).view(-1, 1, 1) + 1e-12)    # delta_{t+1}
    return W


def test_momusam_matches_algorithm_2():
    torch.manual_seed(0)
    m, n, T, eta, mu, rho = 8, 3, 25, 0.02, 0.9, 0.1       # tall matrix: shape scale would differ
    A, B = torch.randn(6, m, dtype=torch.float64), torch.randn(6, n, dtype=torch.float64)
    W0 = torch.randn(2, m, n, dtype=torch.float64)
    oracle = QuadOracle(A, B)
    cfg = {"sam": {}, "optim": {"muon_momentum": mu}}
    engine = Engine(SPEC_BY_NAME["momusam"], "per-layer", rho, cfg)
    Ws = [W0.clone()]
    state = OptimizerState(Ws)
    for _ in range(T):
        engine.step(Ws, state, oracle, None, eta)
    assert torch.allclose(Ws[0], reference(W0, oracle, eta, mu, rho, T), atol=1e-9)
