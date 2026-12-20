"""Helpers of the re-measured runtime benchmark (new folder; /home/anant/atlas_opt and /home/anant/atlas_opt_runtime are only read).
Same protocol as /home/anant/atlas_opt_runtime/bench_pretrain.py, plus MoMuSAM (Zhai et al., arXiv:2610.37225) as a 16th optimizer."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runtime")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "momusam"))
import common as C                      # chdir to the repository, sys.path, load_cfg, gpu_state, save
import utils.helpers as H
from momusam import MoMuSAM

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results") + ""
OPTS16 = C.OPTS + ["momusam"]
load_cfg, gpu_state, save = C.load_cfg, C.gpu_state, C.save


def params_for(name, opts_cfg, task_type):
    # MoMuSAM wraps the same Muon + auxiliary-AdamW base as MSOMA, so it takes the same hyper-parameter dictionary (rho does not affect the cost)
    return C.params_for("msoma" if name == "momusam" else name, opts_cfg, task_type)


def make_optimizer(name, model, params, epochs=5, steps_per_epoch=100):
    if name != "momusam":
        return H.make_optimizer(name, model, params, epochs=epochs, steps_per_epoch=steps_per_epoch)
    base_opt, sched = H.make_optimizer("muon", model, params, epochs=epochs, steps_per_epoch=steps_per_epoch)
    return MoMuSAM(base_opt, rho=params["rho"], rho_vector=params.get("rho_vector", params["rho"])), sched
REPO = C.REPO
