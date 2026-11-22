"""Shared helpers of the controlled runtime benchmark (new folder; nothing in atlas_opt / atlas_opt_v2 is modified).
Uses the REAL training code (utils.helpers.make_optimizer / train_epoch, the fine-tuning function of ft_optimizer_study/ft_study.py), the tuned
hyper-parameters of configs/tuned (+ configs/tuned_extra for the entries that were added later), synthetic fixed batches (so data loading / network streaming
is NOT part of the measured time) and CUDA synchronisation. Run on GPUs that no other job uses."""
import json, os, subprocess, sys, time
import yaml

REPO = os.environ.get("ATLAS_REPO", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
REPO = os.path.abspath(REPO)
sys.path.insert(0, REPO)
os.chdir(REPO)
OPTS = ["muon", "muon_sam", "fsam_ortho_muon", "fsam_ortho_muon_stale_momentum", "randsam_muon", "soma_prens5", "op_soma_postns5", "msoma",
        "adam", "sam_adam", "fsam_adam", "sgd", "sam", "fsam", "msam"]
CONFIG = {"nanogpt": "configs/tuned_extra/nanogpt_v2_extra.yaml", "pythia70m": "configs/tuned/pythia70m_v2.yaml", "cifar10": "configs/tuned_extra/cifar10_v2_extra.yaml"}


def load_cfg(model):
    return yaml.safe_load(open(os.path.join(REPO, CONFIG[model])))


def params_for(name, opts_cfg, task_type):
    """Exactly the parameter dictionaries that main_experiment.py builds for each optimizer."""
    cnn = task_type == "image_classification"
    d = opts_cfg.get(name, {})
    if name == "muon":
        return {"lr": d.get("lr", 0.035), "momentum": d.get("momentum", 0.9665), "weight_decay": d.get("weight_decay", 0.0001),
                "adam_lr": d.get("adam_lr", 0.001 if cnn else 0.003), "adam_weight_decay": d.get("adam_weight_decay", opts_cfg.get("adam", {}).get("weight_decay", 0.1))}
    if name in ["muon_sam", "fsam_ortho_muon", "fsam_ortho_muon_stale_momentum", "randsam_muon", "soma_prens5", "op_soma_postns5", "msoma", "op_soma_postns5_frob"]:
        return {"lr": d.get("lr", 0.035), "momentum": d.get("momentum", 0.9665), "weight_decay": d.get("weight_decay", 0.0001), "rho": d.get("rho", 0.015),
                "rho_vector": d.get("rho_vector", d.get("rho", 0.015)), "ns_steps": d.get("ns_steps", 5), "fsam_lambda": d.get("fsam_lambda", 0.9), "fsam_sigma": d.get("fsam_sigma", 1.0),
                "adam_lr": d.get("adam_lr", 0.001 if cnn else 0.003), "adam_weight_decay": d.get("adam_weight_decay", opts_cfg.get("adam", {}).get("weight_decay", 0.1))}
    if name in ["fsam", "sam", "msam", "sam_adam", "fsam_adam"]:
        return {"lr": d.get("lr", 0.01), "rho": d.get("rho", 0.05), "rho_vector": d.get("rho_vector", d.get("rho", 0.05)), "fsam_lambda": d.get("fsam_lambda", 0.9),
                "fsam_sigma": d.get("fsam_sigma", 1.0), "ns_steps": d.get("ns_steps", 5), "momentum": d.get("momentum", 0.9), "nesterov": d.get("nesterov", True),
                "weight_decay": d.get("weight_decay", 0.0)}
    if name == "adam":
        return {"lr": d.get("lr", 0.0018), "weight_decay": d.get("weight_decay", 0.01)}
    if name == "sgd":
        return {"lr": d.get("lr", 0.1 if cnn else 0.05), "momentum": d.get("momentum", 0.9 if cnn else 0.95), "weight_decay": d.get("weight_decay", 0.001 if cnn else 0.01), "nesterov": d.get("nesterov", True)}
    raise ValueError(name)


def gpu_state():
    """memory used (MiB) and utilisation (%) of the physical GPU this process runs on, recorded before/after each measurement (to detect foreign load)."""
    idx = os.environ.get("BENCH_GPU_PHYS", "")
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits", "-i", idx], text=True, timeout=20).strip().split(",")
        return {"mem_used_mib": int(out[0]), "util_pct": int(out[1])}
    except Exception:
        return None


def save(path, obj):
    tmp = path + ".tmp"
    json.dump(obj, open(tmp, "w"), indent=1); os.replace(tmp, path)
