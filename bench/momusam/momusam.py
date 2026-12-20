import torch

import sys
import os
sys.path.insert(0, os.environ.get("ATLAS_REPO", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
from optimizers.msoma import MSOMA   # noqa: E402  (only used as a base class, see below)


class MoMuSAM(MSOMA):
    """
    MoMuSAM: Momentum-guided Sharpness-Aware Muon (Zhai, Yan & Zhang, "Sharpness-Aware Muon: Matrix-Aware Optimization
    with Momentum-Guided Perturbations", arXiv:2610.37225, Algorithm 2), wrapped around the repository's Muon + auxiliary
    AdamW optimizer (utils.helpers._muon_with_aux_adam), in the same wrapper structure as MSOMA / RandSAMMuon.

    Algorithm 2 of the paper (M_0 = 0, delta_1 = 0):

        g_t     = grad L(W_{t-1} + delta_t; B_t)          the single oracle call per step
        M_t     = mu * M_{t-1} + (1 - mu) * g_t           Muon's momentum buffer (EMA of the perturbed gradients)
        O_t     = Orthogonalize(M_t)                      Newton-Schulz
        W_t     = W_{t-1} - eta * O_t                     applied to the UNPERTURBED W_{t-1}
        delta_{t+1} = + rho * M_t / ||M_t||_F             ascent along the momentum, ONE Frobenius norm PER MATRIX

    Here the Muon momentum, Newton-Schulz step, learning rate, decoupled weight decay (and the Nesterov interpolation of the
    repository's Muon) are done by the wrapped base optimizer; this class only chooses where the gradient is evaluated:
    perturb() moves every parameter to W + delta, closure() leaves grad L(W + delta) in p.grad, and restore_and_update()
    puts the true weights back and calls base_optimizer.step(), which updates the momentum with that perturbed gradient. The
    next step's perturbation then uses the freshly updated M_t, exactly as in line 7 of Algorithm 2. In the first step no
    momentum exists (M_0 = 0) so delta_1 = 0.

    Differences to MSOMA (Momentum-SAM + Muon), which this class subclasses ONLY so that utils.helpers.train_epoch treats it as
    a closure optimizer (its isinstance check lists MSOMA):
      * sign:          MoMuSAM perturbs by +rho*M (ascent along the gradient momentum, Eq. (8) of the paper); MSOMA by -rho*v
                       (Momentum-SAM's look-ahead along the descent direction);
      * normalisation: MoMuSAM normalises each parameter matrix with its own Frobenius norm (the paper applies the construction
                       "blockwise" to every matrix-valued parameter, so each matrix gets radius rho); MSOMA uses one global L2 norm.

    Parameters that Muon does not handle (embeddings / tied LM head / 1-D parameters, routed to the auxiliary AdamW) are not
    covered by the paper. With perturb_aux=True (default, as every other sharpness-aware optimizer of the comparison perturbs
    them too) they form ONE Euclidean block with radius rho_vector and the direction +AdamW's exp_avg, the same convention as
    SpecSAM-Muon's vector block; with perturb_aux=False they are left unperturbed.

    p.data is the true, unperturbed weight between step() calls. The reported loss is the loss at the perturbed point.
    """
    def __init__(self, base_optimizer, rho=0.01, rho_vector=None, perturb_aux=True):
        assert rho >= 0.0, f"Invalid rho, should be non-negative: {rho}"
        rho_vector = rho if rho_vector is None else rho_vector
        assert rho_vector >= 0.0, f"Invalid rho_vector, should be non-negative: {rho_vector}"
        super().__init__(base_optimizer, rho=rho)
        self.defaults.update({"rho_vector": rho_vector, "perturb_aux": perturb_aux})
        self.rho, self.rho_vector, self.perturb_aux = rho, rho_vector, perturb_aux

    @torch.no_grad()
    def perturb(self):
        """W <- W + rho * M / ||M||_F for every Muon matrix (own norm each); the auxiliary-AdamW block is shifted by
        rho_vector * exp_avg / ||exp_avg|| with one joint Euclidean norm. No-op while no momentum exists (delta_1 = 0)."""
        aux = []
        for group in self.param_groups:
            if group.get("use_muon", False):
                for p in group["params"]:
                    buf = self._momentum(group, p)
                    if buf is None:
                        continue
                    norm = buf.float().norm()
                    # zero momentum -> zero perturbation (the paper's convention n(0) = 0); the clamp only avoids 0/0
                    scale = (self.rho / norm.clamp_min(1e-12)).to(p.dtype)
                    self.state[p]["old_p"] = p.data.clone()
                    p.add_(buf.to(p.dtype) * scale)
            elif self.perturb_aux and self.rho_vector > 0.0:
                for p in group["params"]:
                    buf = self._momentum(group, p)
                    if buf is not None:
                        aux.append((p, buf))
        if aux:
            norm = torch.stack([buf.float().norm() for _, buf in aux]).norm()
            scale = self.rho_vector / norm.clamp_min(1e-12)
            for p, buf in aux:
                self.state[p]["old_p"] = p.data.clone()
                p.add_(buf.to(p.dtype) * scale.to(p.dtype))

    @torch.no_grad()
    def step(self, closure=None):
        assert closure is not None, "MoMuSAM requires a closure that sets p.grad"
        closure = torch.enable_grad()(closure)
        self.perturb()            # W_{t-1} + delta_t   (delta_1 = 0)
        loss = closure()          # grad L(W_{t-1} + delta_t; B_t) is left in p.grad
        self.restore_and_update() # back to W_{t-1}; Muon / AdamW update with that gradient (also updates the momentum -> delta_{t+1})
        return loss
