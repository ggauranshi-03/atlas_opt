"""Checks of momusam.MoMuSAM (CPU, deterministic).

1. Exact trajectory of Algorithm 2 of the paper: the optimizer is compared, step by step, with an independent
   re-implementation that keeps its own W, M, delta (blockwise Frobenius norm, +rho ascent along M, delta_1 = 0, gradient at W+delta,
   update applied to the unperturbed W) and only borrows the repository's Muon matrix update (muon_update).
2. Geometry in the real wrapper (Muon matrices + auxiliary AdamW block, as built by utils.helpers._muon_with_aux_adam):
   the weights seen by the gradient call differ from the true weights by exactly rho (Frobenius, per matrix) along +M_{t-1},
   by rho_vector (one joint norm) along +exp_avg for the auxiliary block, by 0 in step 1; and no state leaks between steps.
3. rho = 0  =>  identical trajectory to the plain base optimizer;  perturb_aux=False leaves the auxiliary block unperturbed.
"""
import copy, sys
import torch, torch.nn as nn

import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "momusam"))
from momusam import MoMuSAM                                         # noqa: E402  (puts /home/anant/atlas_opt on sys.path)
from optimizers.muon import SingleDeviceMuonWithAuxAdam, muon_update  # noqa: E402
from utils.helpers import _muon_with_aux_adam                       # noqa: E402

torch.manual_seed(0)


# ---------------------------------------------------------------- 1. exact trajectory
def fwd(P, X):
    h = torch.tanh(X @ P[0].T)
    h = torch.tanh(h @ P[1].T)
    return h @ P[2].T


def test_algorithm2_trajectory():
    X, Y = torch.randn(64, 16), torch.randn(64, 4)
    shapes = [(32, 16), (32, 32), (4, 32)]
    init = [torch.randn(*s) * 0.3 for s in shapes]
    lr, beta, wd, rho, steps = 0.02, 0.9, 0.01, 0.05, 12

    params = nn.ParameterList([nn.Parameter(w.clone()) for w in init])
    opt = MoMuSAM(SingleDeviceMuonWithAuxAdam([dict(params=list(params), lr=lr, momentum=beta, weight_decay=wd, use_muon=True)]), rho=rho)
    seen = []

    def closure():
        opt.zero_grad()
        loss = ((fwd(list(params), X) - Y) ** 2).mean()
        loss.backward()
        seen.append([p.detach().clone() for p in params])           # the point at which the gradient was taken
        return loss

    for _ in range(steps):
        opt.step(closure)

    # independent reference of Algorithm 2
    W = [w.clone() for w in init]
    M = [torch.zeros_like(w) for w in W]
    delta = [torch.zeros_like(w) for w in W]                         # delta_1 = 0
    for t in range(steps):
        at = [(w + d).requires_grad_() for w, d in zip(W, delta)]    # W_{t-1} + delta_t
        g = torch.autograd.grad(((fwd(at, X) - Y) ** 2).mean(), at)
        for i in range(3):
            # the two implementations write the perturbation scale in a different order (M*(rho/|M|) vs rho*(M/|M|)), which differs by float32 rounding only
            assert torch.allclose(seen[t][i], at[i].detach(), rtol=0, atol=1e-6), f"step {t + 1}, matrix {i}: gradient not taken at W + delta"
            upd = muon_update(g[i].clone(), M[i], beta=beta)         # M_t = beta M_{t-1} + (1-beta) g ; orthogonalised (Nesterov) update
            W[i].mul_(1 - lr * wd).add_(upd.reshape(W[i].shape), alpha=-lr)   # applied to the UNPERTURBED W_{t-1}
        delta = [rho * (m * (1.0 / m.norm())) for m in M]            # delta_{t+1} = +rho M_t / ||M_t||_F, per matrix
    for i in range(3):
        err = (params[i].detach() - W[i]).abs().max().item()
        assert err < 1e-5, f"matrix {i}: max |difference to the reference| = {err:.2e}"
    assert all(float(d.norm()) > 0 for d in delta)
    print(f"[1] Algorithm 2 trajectory matches the independent reference over {steps} steps (max diff {max((params[i].detach() - W[i]).abs().max().item() for i in range(3)):.1e})")


# ---------------------------------------------------------------- 2./3. real wrapper with auxiliary AdamW block
class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.wte = nn.Embedding(40, 16)          # routed to the auxiliary AdamW (name contains "wte")
        self.fc1 = nn.Linear(16, 24, bias=False) # Muon
        self.fc2 = nn.Linear(24, 16, bias=False) # Muon
        self.ln = nn.LayerNorm(16)               # 1-D -> auxiliary AdamW

    def forward(self, ids):
        return self.ln(self.fc2(torch.tanh(self.fc1(self.wte(ids)))))


HP = dict(lr=0.02, momentum=0.9, weight_decay=0.01, adam_lr=0.002, adam_weight_decay=0.1)


def build(rho, rho_vector=None, perturb_aux=True, momusam=True):
    torch.manual_seed(1)
    m = Tiny()
    base = _muon_with_aux_adam(m, HP["lr"], HP["weight_decay"], HP)
    return m, (MoMuSAM(base, rho=rho, rho_vector=rho_vector, perturb_aux=perturb_aux) if momusam else base)


def run(m, opt, steps, spy=None):
    ids = torch.randint(0, 40, (8, 12), generator=torch.Generator().manual_seed(3))
    def closure():
        opt.zero_grad()
        loss = (m(ids) ** 2).mean()
        loss.backward()
        if spy is not None:
            spy()
        return loss
    for _ in range(steps):
        if isinstance(opt, MoMuSAM):
            opt.step(closure)
        else:
            closure(); opt.step()


def test_geometry():
    rho, rho_v = 0.03, 0.07
    m, opt = build(rho, rho_v)
    named = dict(m.named_parameters())
    muon_p = [p for g in opt.param_groups if g["use_muon"] for p in g["params"]]
    aux_p = [(n, p) for n, p in named.items() if not any(p is q for q in muon_p)]
    ids = torch.randint(0, 40, (8, 12), generator=torch.Generator().manual_seed(3))
    n_checked = 0
    for t in range(5):
        true = {n: p.detach().clone() for n, p in named.items()}
        moms = {id(p): (opt.base_optimizer.state[p].get("momentum_buffer") if any(p is q for q in muon_p) else opt.base_optimizer.state[p].get("exp_avg")) for p in named.values()}
        moms = {k: (v.clone() if v is not None else None) for k, v in moms.items()}
        rec = {}
        def closure():
            opt.zero_grad(); loss = (m(ids) ** 2).mean(); loss.backward()
            rec.update({n: p.detach() - true[n] for n, p in named.items()}); return loss
        opt.step(closure)
        for n, p in named.items():
            assert "old_p" not in opt.state[p], f"old_p leaked for {n}"
        if t == 0:
            assert all(float(d.norm()) == 0.0 for d in rec.values()), "step 1 must be unperturbed (M_0 = 0)"
            continue
        for n, p in named.items():
            d, mom = rec[n], moms[id(p)]
            if any(p is q for q in muon_p):
                assert abs(float(d.norm()) - rho) < 1e-6, f"{n}: |delta|_F = {float(d.norm()):.6f}, expected rho = {rho}"
                cos = float((d * mom).sum() / (d.norm() * mom.norm()))
                assert cos > 1 - 1e-5, f"{n}: delta not along +M (cos {cos})"
                n_checked += 1
        tot = torch.stack([rec[n].norm() for n, _ in aux_p]).norm()
        assert abs(float(tot) - rho_v) < 1e-6, f"aux block: joint norm {float(tot):.6f}, expected rho_vector = {rho_v}"
        for n, p in aux_p:
            mom = moms[id(p)]
            if float(rec[n].norm()) > 0:
                assert float((rec[n] * mom).sum()) > 0, f"{n}: aux delta not ascent along +exp_avg"
    print(f"[2] geometry ok: {n_checked} matrix perturbations with |delta|_F = rho along +M; aux block joint norm = rho_vector; no state leak; step 1 unperturbed")


def test_rho_zero_equals_base_and_aux_flag():
    m0, base = build(0.0, momusam=False)
    m1, mo = build(0.0, 0.0)
    run(m0, base, 6); run(m1, mo, 6)
    for (n, a), (_, b) in zip(m0.named_parameters(), m1.named_parameters()):
        assert torch.equal(a, b), f"rho = 0: {n} differs from the plain base optimizer"
    # perturb_aux=False: the gradient is taken at the true weights for the auxiliary block
    m, opt = build(0.03, 0.07, perturb_aux=False)
    named = dict(m.named_parameters()); muon_ids = {id(p) for g in opt.param_groups if g["use_muon"] for p in g["params"]}
    ids = torch.randint(0, 40, (8, 12), generator=torch.Generator().manual_seed(3))
    for t in range(4):
        true = {n: p.detach().clone() for n, p in named.items()}; rec = {}
        def closure():
            opt.zero_grad(); loss = (m(ids) ** 2).mean(); loss.backward()
            rec.update({n: (p.detach() - true[n]).norm().item() for n, p in named.items()}); return loss
        opt.step(closure)
        for n, p in named.items():
            if id(p) not in muon_ids:
                assert rec[n] == 0.0, f"perturb_aux=False but {n} was perturbed"
            elif t > 0:
                assert rec[n] > 0
    print("[3] rho = 0 reproduces the plain Muon+AdamW trajectory bit for bit; perturb_aux=False leaves the auxiliary block unperturbed")


if __name__ == "__main__":
    test_algorithm2_trajectory()
    test_geometry()
    test_rho_zero_equals_base_and_aux_flag()
    print("ALL MoMuSAM TESTS PASSED")
