"""Creates main_experiment_momusam.py = a copy of /home/anant/atlas_opt/main_experiment.py (which is NOT modified) that also knows the
optimizer name "momusam". Every edit is an exact string replacement that must apply exactly once; the unified diff is saved next to the copy.

Why a copy and not a plain `-o momusam`: main_experiment.py chooses the hyper-parameter dictionary by optimizer NAME and falls back to
lr = 0.01 for names it does not know, which would silently train MoMuSAM with the wrong hyper-parameters.
"""
import difflib

SRC = "/home/anant/atlas_opt/main_experiment.py"
DST = "/home/anant/atlas_opt_momusam/main_experiment_momusam.py"
s = open(SRC).read()


def sub(old, new):
    global s
    assert s.count(old) == 1, f"expected exactly one occurrence of: {old[:70]!r} (found {s.count(old)})"
    s = s.replace(old, new)


# 1. import path: the repository's utils/ and data/ are used as they are
sub("import os\nimport sys\nimport fcntl\n",
    "import os\nimport sys\nsys.path.insert(0, \"/home/anant/atlas_opt\")   # MoMuSAM experiment: use the repository's utils/, data/, optimizers/ unchanged\nimport fcntl\n")

# 2. make_optimizer that also builds "momusam": Muon + auxiliary AdamW base (exactly utils.helpers' "muon" branch, same WSD schedule), wrapped by MoMuSAM
sub("from utils.helpers import build_model, make_optimizer, train_epoch, evaluate_model, run_noise_analysis, device\n",
    "import utils.helpers as _H\n"
    "from utils.helpers import build_model, train_epoch, evaluate_model, run_noise_analysis, device\n"
    "from momusam import MoMuSAM\n"
    "\n\n"
    "def make_optimizer(name, model, params, epochs=5, steps_per_epoch=100):\n"
    "    if name != \"momusam\":\n"
    "        return _H.make_optimizer(name, model, params, epochs=epochs, steps_per_epoch=steps_per_epoch)\n"
    "    base_opt, scheduler = _H.make_optimizer(\"muon\", model, params, epochs=epochs, steps_per_epoch=steps_per_epoch)   # same base optimizer and schedule as every Muon-family method\n"
    "    opt = MoMuSAM(base_opt, rho=params[\"rho\"], rho_vector=params.get(\"rho_vector\", params[\"rho\"]), perturb_aux=params.get(\"perturb_aux\", True))\n"
    "    return opt, scheduler\n\n\n")

# 3. display name
sub('    "msoma": "MSOMA",\n}', '    "msoma": "MSOMA",\n    "momusam": "MoMuSAM",\n}')

# 4. hyper-parameters of "momusam" are read from the config like those of the other Muon-family optimizers (and rho must be explicit)
sub('"soma_prens5", "op_soma_postns5", "msoma", "op_soma_postns5_frob"]:\n            # Atlas/atlas_raw',
    '"soma_prens5", "op_soma_postns5", "msoma", "op_soma_postns5_frob", "momusam"]:\n            # Atlas/atlas_raw')
sub("        criterion = nn.CrossEntropyLoss()\n        steps_per_epoch = 100 \n",
    "        if opt_name == \"momusam\":\n"
    "            assert \"rho\" in opts_cfg.get(\"momusam\", {}), \"momusam: rho must be set explicitly in the config\"\n"
    "            best_params[\"perturb_aux\"] = opts_cfg[\"momusam\"].get(\"perturb_aux\", True)\n"
    "            print(f\"  MoMuSAM hyper-parameters: {best_params}\")\n"
    "        criterion = nn.CrossEntropyLoss()\n        steps_per_epoch = 100 \n")

open(DST, "w").write(s)
orig = open(SRC).read().splitlines(keepends=True)
open("/home/anant/atlas_opt_momusam/main_experiment_momusam.diff", "w").write("".join(difflib.unified_diff(orig, s.splitlines(keepends=True), "main_experiment.py", "main_experiment_momusam.py")))
print("written", DST)
