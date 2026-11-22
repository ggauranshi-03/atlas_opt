import contextlib
import torch
import torch.nn as nn
import time
import math
import os
import csv
from transformers import (
    AutoTokenizer, AutoConfig, AutoModelForCausalLM
)
from optimizers.atlas_baseline import AtlasOptimizer
from optimizers.atlas_raw_grad import AtlasOptimizerRaw
from optimizers.atlas_random import AtlasOptimizerRandom
from optimizers.muon_sam import MuonSAM
from optimizers.muon_sam_frob import MuonSAMFrob
from optimizers.muon_sam_stale import MuonSAMStale
from optimizers.fsam_muon import FSAMMuon
from optimizers.fsam_ortho_muon import FSAMOrthoMuon
from optimizers.fsam_ortho_muon_stale import FSAMOrthoMuonStale
from optimizers.fsam_ortho_muon_stale_momentum import FSAMOrthoMuonStaleMomentum
from optimizers.fsam_frob_muon_stale import FSAMFrobMuonStale
from optimizers.fsam_frob_muon_stale_momentum import FSAMFrobMuonStaleMomentum
from optimizers.muon_sam_gfrob import MuonSAMGFrob
from optimizers.randsam_muon import RandSAMMuon
from optimizers.msoma import MSOMA
from optimizers.soma_projected import SOMAPreNS5, OPSOMAPostNS5
from optimizers.soma_projected_frob import OPSOMAPostNS5Frob
from optimizers.fsam_gfrob_muon_stale import FSAMGFrobMuonStale
from optimizers.fsam_gfrob_muon_stale_momentum import FSAMGFrobMuonStaleMomentum
from optimizers.fsam_ortho import FSAMOrtho
from optimizers.fsam import FSAM
from optimizers.sam import SAM
from optimizers.sam_ortho import SAMOrtho
from optimizers.msam import MSAM
from optimizers.sam_adam import SAMAdam
from optimizers.fsam_adam import FSAMAdam
from utils.models import AirbenchCNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def amp_context(model):
    """bf16 autocast, except for GPT-NeoX/Pythia: its released weights lose most of their quality under bf16
    (Pythia-70M FineWeb-Edu perplexity 35.3 in fp32 vs 195 under bf16 autocast), so it runs in fp32 (TF32 matmuls)."""
    if getattr(getattr(model, "config", None), "model_type", "") == "gpt_neox":
        return contextlib.nullcontext()
    return torch.amp.autocast("cuda", dtype=torch.bfloat16)

def build_model(config_dict, device):
    exp = config_dict.get("experiment", {})
    task_type = exp.get("task_type", "causal_lm")
    model_name = exp.get("model_name", config_dict.get("model_name", "gpt2"))
    
    if task_type == "image_classification" or model_name == "airbench_cnn":
        print(f"  Instantiating Airbench CNN (num_classes=10)...")
        model = AirbenchCNN(num_classes=exp.get("num_classes", 10)).to(device)
        return model, "image_classification", None

    # Continued pretraining starts from the released weights. Loading is strict: if the weights are not
    # available the run fails (an earlier version silently fell back to a random init).
    # fp32 master weights; forward/backward under bf16 autocast (fp32 for Pythia, see amp_context).
    print(f"  Loading pretrained {model_name} (fp32 master weights)...")
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32, local_files_only=True)
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_name)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"
    
    model = model.to(device)
    return model, task_type, tokenizer

def split_muon_params(model):
    """Hidden matrices -> Muon; embeddings, LM head (tied to wte in GPT-2) and 1D params -> AdamW.
    Same routing as AtlasOptimizer, so every Muon-based optimizer treats each parameter identically."""
    muon_params, adam_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad: continue
        if p.ndim >= 2 and "embed" not in n and "wte" not in n and "wpe" not in n:
            muon_params.append(p)
        else:
            adam_params.append(p)
    return muon_params, adam_params


def _muon_with_aux_adam(model, lr, wd, params):
    # The embeddings/head (routed to the auxiliary AdamW here, not Muon) get their own
    # adam_weight_decay, not the Muon group's `wd`. Muon's own weight_decay is conventionally 0 in
    # this codebase (configs/*.yaml), but reusing that 0 for the aux-Adam group too would silently
    # under-regularize embeddings whenever a Muon-family optimizer is running, compared to the
    # plain "adam" baseline's embeddings (which get the real, task-tuned AdamW weight decay, e.g.
    # 0.1 for the LM configs / 0.0005 for CIFAR) -- a confound unrelated to the hidden-matrix
    # optimizer actually being compared.
    from optimizers.muon import SingleDeviceMuonWithAuxAdam
    muon_params, adam_params = split_muon_params(model)
    adam_wd = params.get("adam_weight_decay", wd)
    adam_groups = [dict(params=adam_params, lr=params.get("adam_lr", 0.002), betas=(0.9, 0.95), eps=1e-10, weight_decay=adam_wd, use_muon=False)]
    muon_group = dict(params=muon_params, lr=lr, momentum=params.get("momentum", 0.95), weight_decay=wd, use_muon=True)
    return SingleDeviceMuonWithAuxAdam([*adam_groups, muon_group])


def make_optimizer(name, model, params, epochs=5, steps_per_epoch=100):
    lr = params.get("lr", 0.02)
    wd = params.get("weight_decay", 1e-4)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    
    # WSD schedule shape (5% warmup, 20% cooldown, floor 0) is fixed here, not read from any
    # config's `lr_schedule:` block -- it's the same for every optimizer and every model, so there
    # is nothing to configure per-run. An `lr_schedule:` block used to sit in the Pythia-70M
    # configs describing these exact numbers without actually driving them; removed as dead/
    # misleading config rather than wired up, since nothing currently needs it to vary.
    total_steps = epochs * (steps_per_epoch or 100)
    warmup_steps = int(0.05 * total_steps)
    decay_steps = int(0.20 * total_steps)
    
    def get_wsd_schedule(optimizer):
        def lr_lambda(current_step):
            if current_step < warmup_steps: return float(current_step) / float(max(1, warmup_steps))
            stable_steps = total_steps - decay_steps
            if current_step < stable_steps: return 1.0
            return max(0.0, 1.0 - float(current_step - stable_steps) / float(max(1, decay_steps)))
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


    if name == "atlas":
        opt = AtlasOptimizer(model, lr=lr, weight_decay=wd,
                             rho=params.get("rho", 0.015),
                             rho_vector=params.get("rho_vector", 0.015),
                             momentum=params.get("momentum", 0.9665),
                             adam_lr=params.get("adam_lr", 0.002),
                             adam_weight_decay=params.get("adam_weight_decay", wd))
        return opt, get_wsd_schedule(opt)
    elif name == "atlas_raw":
        opt = AtlasOptimizerRaw(model, lr=lr, weight_decay=wd,
                                rho=params.get("rho", 0.015),
                                rho_vector=params.get("rho_vector", 0.015),
                                momentum=params.get("momentum", 0.9665),
                                adam_lr=params.get("adam_lr", 0.002),
                                adam_weight_decay=params.get("adam_weight_decay", wd))
        return opt, get_wsd_schedule(opt)
    elif name == "atlas_random":
        opt = AtlasOptimizerRandom(model, lr=lr, weight_decay=wd,
                                   rho=params.get("rho", 0.015),
                                   rho_vector=params.get("rho_vector", 0.015),
                                   momentum=params.get("momentum", 0.9665),
                                   adam_lr=params.get("adam_lr", 0.002),
                                   adam_weight_decay=params.get("adam_weight_decay", wd))
        return opt, get_wsd_schedule(opt)
    elif name in ["muon", "muon_nesterov", "muon_polyak"]:
        opt = _muon_with_aux_adam(model, lr, wd, params)
        return opt, get_wsd_schedule(opt)
    elif name in ["muon_sam", "muon_sam_frob", "muon_sam_stale", "fsam_muon", "fsam_ortho_muon",
                  "fsam_ortho_muon_stale", "fsam_ortho_muon_stale_momentum",
                  "fsam_frob_muon_stale", "fsam_frob_muon_stale_momentum",
                  "muon_sam_gfrob", "fsam_gfrob_muon_stale", "fsam_gfrob_muon_stale_momentum", "randsam_muon",
                  "soma_prens5", "op_soma_postns5", "msoma", "op_soma_postns5_frob"]:
        base_opt = _muon_with_aux_adam(model, lr, wd, params)
        if name == "muon_sam":
            opt = MuonSAM(base_opt, rho=params.get("rho", 0.0015),
                          rho_vector=params.get("rho_vector", 0.01),
                          ns_steps=params.get("ns_steps", 5))
        elif name == "muon_sam_frob":
            opt = MuonSAMFrob(base_opt, rho=params.get("rho", 0.0015),
                              rho_vector=params.get("rho_vector", 0.01))
        elif name == "muon_sam_stale":
            opt = MuonSAMStale(base_opt, rho=params.get("rho", 0.0015),
                               rho_vector=params.get("rho_vector", 0.01))
        elif name == "fsam_muon":
            opt = FSAMMuon(base_opt, rho=params.get("rho", 0.0015),
                           fsam_lambda=params.get("fsam_lambda", 0.9),
                           fsam_sigma=params.get("fsam_sigma", 1.0))
        elif name == "fsam_ortho_muon":
            opt = FSAMOrthoMuon(base_opt, rho=params.get("rho", 0.0015),
                                rho_vector=params.get("rho_vector", params.get("rho", 0.0015)),
                                ns_steps=params.get("ns_steps", 5),
                                fsam_lambda=params.get("fsam_lambda", 0.9),
                                fsam_sigma=params.get("fsam_sigma", 1.0))
        elif name == "fsam_ortho_muon_stale":
            opt = FSAMOrthoMuonStale(base_opt, rho=params.get("rho", 0.0015),
                                     rho_vector=params.get("rho_vector", params.get("rho", 0.0015)),
                                     ns_steps=params.get("ns_steps", 5),
                                     fsam_lambda=params.get("fsam_lambda", 0.9),
                                     fsam_sigma=params.get("fsam_sigma", 1.0))
        elif name == "fsam_ortho_muon_stale_momentum":
            opt = FSAMOrthoMuonStaleMomentum(base_opt, rho=params.get("rho", 0.0015),
                                             rho_vector=params.get("rho_vector", params.get("rho", 0.0015)),
                                             ns_steps=params.get("ns_steps", 5),
                                             fsam_lambda=params.get("fsam_lambda", 0.9),
                                             fsam_sigma=params.get("fsam_sigma", 1.0))
        elif name == "fsam_frob_muon_stale":
            opt = FSAMFrobMuonStale(base_opt, rho=params.get("rho", 0.0015),
                                    rho_vector=params.get("rho_vector", params.get("rho", 0.0015)),
                                    fsam_lambda=params.get("fsam_lambda", 0.9),
                                    fsam_sigma=params.get("fsam_sigma", 1.0))
        elif name == "fsam_frob_muon_stale_momentum":
            opt = FSAMFrobMuonStaleMomentum(base_opt, rho=params.get("rho", 0.0015),
                                            rho_vector=params.get("rho_vector", params.get("rho", 0.0015)),
                                            fsam_lambda=params.get("fsam_lambda", 0.9),
                                            fsam_sigma=params.get("fsam_sigma", 1.0))
        elif name == "soma_prens5":
            opt = SOMAPreNS5(base_opt, rho=params["rho"], fsam_lambda=params["fsam_lambda"], fsam_sigma=params["fsam_sigma"])
        elif name == "op_soma_postns5_frob":
            opt = OPSOMAPostNS5Frob(base_opt, rho=params["rho"], fsam_lambda=params["fsam_lambda"], fsam_sigma=params["fsam_sigma"])
        elif name == "op_soma_postns5":
            opt = OPSOMAPostNS5(base_opt, rho=params["rho"], fsam_lambda=params["fsam_lambda"], fsam_sigma=params["fsam_sigma"])
        elif name == "randsam_muon":
            opt = RandSAMMuon(base_opt, rho=params.get("rho", 0.01))
        elif name == "msoma":
            opt = MSOMA(base_opt, rho=params.get("rho", 0.01))
        elif name == "muon_sam_gfrob":
            opt = MuonSAMGFrob(base_opt, rho=params.get("rho", 0.0015))
        elif name == "fsam_gfrob_muon_stale":
            opt = FSAMGFrobMuonStale(base_opt, rho=params.get("rho", 0.0015),
                                     fsam_lambda=params.get("fsam_lambda", 0.9),
                                     fsam_sigma=params.get("fsam_sigma", 1.0))
        elif name == "fsam_gfrob_muon_stale_momentum":
            opt = FSAMGFrobMuonStaleMomentum(base_opt, rho=params.get("rho", 0.0015),
                                             fsam_lambda=params.get("fsam_lambda", 0.9),
                                             fsam_sigma=params.get("fsam_sigma", 1.0))

        return opt, get_wsd_schedule(opt)
    elif name == "fsam_ortho":
        opt = FSAMOrtho(
            trainable_params,
            lr=lr,
            rho=params.get("rho", 0.05),
            rho_vector=params.get("rho_vector", params.get("rho", 0.05)),
            lam=params.get("fsam_lambda", 0.9),
            sigma=params.get("fsam_sigma", 1.0),
            ns_steps=params.get("ns_steps", 5),
            momentum=params.get("momentum", 0.9),
            nesterov=params.get("nesterov", True),
            weight_decay=wd,
        )
        return opt, get_wsd_schedule(opt)
    elif name == "fsam":
        opt = FSAM(
            trainable_params,
            lr=lr,
            rho=params.get("rho", 0.05),
            lam=params.get("fsam_lambda", 0.9),
            sigma=params.get("fsam_sigma", 1.0),
            momentum=params.get("momentum", 0.9),
            nesterov=params.get("nesterov", True),
            weight_decay=wd,
        )
        return opt, get_wsd_schedule(opt)
    elif name == "sam":
        opt = SAM(
            trainable_params,
            lr=lr,
            rho=params.get("rho", 0.05),
            momentum=params.get("momentum", 0.9),
            nesterov=params.get("nesterov", True),
            weight_decay=wd,
        )
        return opt, get_wsd_schedule(opt)
    elif name == "sam_ortho":
        opt = SAMOrtho(
            trainable_params,
            lr=lr,
            rho=params.get("rho", 0.05),
            rho_vector=params.get("rho_vector", params.get("rho", 0.05)),
            ns_steps=params.get("ns_steps", 5),
            momentum=params.get("momentum", 0.9),
            nesterov=params.get("nesterov", True),
            weight_decay=wd,
        )
        return opt, get_wsd_schedule(opt)
    elif name == "msam":
        opt = MSAM(
            trainable_params,
            lr=lr,
            rho=params.get("rho", 0.05),
            momentum=params.get("momentum", 0.9),
            weight_decay=wd,
        )
        return opt, get_wsd_schedule(opt)
    elif name in ["sam_adam", "fsam_adam"]:
        # Same AdamW construction as the plain "adam" baseline below, so SAM+AdamW/FSAM+AdamW is a
        # clean "swap the outer optimizer" ablation against the SGD-outer sam/fsam, not confounded
        # by also using different AdamW hyperparameters.
        base_opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=wd, betas=(0.9, 0.95), eps=1e-8)
        if name == "sam_adam":
            opt = SAMAdam(base_opt, rho=params.get("rho", 0.05))
        else:
            opt = FSAMAdam(base_opt, rho=params.get("rho", 0.05),
                           fsam_lambda=params.get("fsam_lambda", 0.9),
                           fsam_sigma=params.get("fsam_sigma", 1.0))
        return opt, get_wsd_schedule(opt)
    elif name == "adam":
        opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=wd, betas=(0.9, 0.95), eps=1e-8)
        return opt, get_wsd_schedule(opt)
    elif name == "sgd":
        opt = torch.optim.SGD(trainable_params, lr=lr, momentum=params.get("momentum", 0.9), weight_decay=wd, nesterov=params.get("nesterov", True))
        return opt, get_wsd_schedule(opt)

    raise ValueError(f"Unknown optimizer: {name}")

def train_epoch(model, optimizer, criterion, batch_iter, task_type, grad_acc=1, steps_per_epoch=100, scheduler=None):
    """Run `steps_per_epoch` optimizer updates, pulling micro-batches from a persistent iterator so the
    data stream continues across epochs. The LR scheduler is defined in optimizer steps and advanced here."""
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    micro_batches = []
    t0 = time.time()
    
    is_closure_opt = isinstance(optimizer, (AtlasOptimizer, AtlasOptimizerRaw, AtlasOptimizerRandom, MuonSAM,
                                            MuonSAMFrob, MuonSAMStale, FSAMMuon, FSAMOrthoMuon, FSAMOrthoMuonStale,
                                            FSAMOrthoMuonStaleMomentum, FSAMFrobMuonStale,
                                            FSAMFrobMuonStaleMomentum, MuonSAMGFrob, RandSAMMuon, MSOMA, SOMAPreNS5, OPSOMAPostNS5, OPSOMAPostNS5Frob, FSAMGFrobMuonStale,
                                            FSAMGFrobMuonStaleMomentum, FSAMOrtho, FSAM, SAM, SAMOrtho, MSAM,
                                            SAMAdam, FSAMAdam))
    steps = 0
    
    while steps < steps_per_epoch:
        micro_batches.append(next(batch_iter))
        if len(micro_batches) == grad_acc:
            curr_acc = len(micro_batches)
            
            if is_closure_opt:
                cls_correct, cls_total = 0, 0
                closure_calls = 0
                
                def closure():
                    nonlocal cls_correct, cls_total, closure_calls
                    optimizer.zero_grad()
                    c_loss = torch.tensor(0.0, device=device)
                    temp_correct, temp_total = 0, 0
                    
                    for mb in micro_batches:
                        with amp_context(model):
                            if task_type == "image_classification":
                                imgs = mb["image"].to(device)
                                targets = mb["label"].to(device)
                                logits = model(imgs)
                                loss = criterion(logits, targets) / curr_acc
                                preds = logits.argmax(dim=-1)
                                temp_correct += preds.eq(targets).sum().item()
                                temp_total += targets.size(0)
                            else:
                                ids = mb["input_ids"].to(device)
                                lbls = mb["labels"].to(device)
                                out = model(input_ids=ids, labels=lbls)
                                loss = out.loss / curr_acc
                                preds = out.logits.argmax(dim=-1)[..., :-1]
                                shifted_labels = lbls[..., 1:]
                                mask = (shifted_labels != -100)
                                temp_correct += (preds[mask] == shifted_labels[mask]).sum().item()
                                temp_total += mask.sum().item()
                        loss.backward()
                        c_loss = c_loss + loss.detach()
                    # Same clipping as the non-closure path, applied to every gradient the optimizer consumes.
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)

                    if closure_calls == 0:
                        cls_correct = temp_correct
                        cls_total = temp_total
                    closure_calls += 1
                    
                    return c_loss
                
                loss_step = optimizer.step(closure)
                loss_val = float(loss_step) if isinstance(loss_step, (int, float)) else loss_step.item()
                correct += cls_correct
                total += cls_total
            else:
                optimizer.zero_grad()
                loss_val = 0.0
                for mb in micro_batches:
                    with amp_context(model):
                        if task_type == "image_classification":
                            imgs = mb["image"].to(device)
                            targets = mb["label"].to(device)
                            logits = model(imgs)
                            loss = criterion(logits, targets) / curr_acc
                            preds = logits.argmax(dim=-1)
                            correct += preds.eq(targets).sum().item()
                        else:
                            ids = mb["input_ids"].to(device)
                            lbls = mb["labels"].to(device)
                            out = model(input_ids=ids, labels=lbls)
                            loss = out.loss / curr_acc
                            preds = out.logits.argmax(dim=-1)[..., :-1]
                            shifted_labels = lbls[..., 1:]
                            mask = (shifted_labels != -100)
                            correct += (preds[mask] == shifted_labels[mask]).sum().item()
                            total += mask.sum().item()
                    loss.backward()
                    loss_val += loss.item()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            if not is_closure_opt and task_type == "image_classification":
                total += sum(mb["label"].size(0) for mb in micro_batches)
            total_loss += loss_val
            micro_batches.clear()
            steps += 1
            if scheduler is not None:
                scheduler.step()

    epoch_time = time.time() - t0
    num_updates = max(1, steps)
    mean_loss = total_loss / num_updates
    acc_val = (100.0 * correct / max(1, total))
    perplexity = math.exp(min(10.0, mean_loss)) if task_type != "image_classification" else 0.0
    return mean_loss, acc_val, perplexity, epoch_time

def evaluate_model(model, criterion, dataloader, task_type, max_steps=50):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    steps = 0
    with torch.no_grad():
        for batch in dataloader:
            if steps >= max_steps: break
            with amp_context(model):
                if task_type == "image_classification":
                    imgs = batch["image"].to(device)
                    targets = batch["label"].to(device)
                    logits = model(imgs)
                    loss = criterion(logits, targets)
                    preds = logits.argmax(dim=-1)
                    correct += preds.eq(targets).sum().item()
                    total += targets.size(0)
                else:
                    ids = batch["input_ids"].to(device)
                    lbls = batch["labels"].to(device)
                    out = model(input_ids=ids, labels=lbls)
                    loss = out.loss
                    preds = out.logits.argmax(dim=-1)[..., :-1]
                    shifted_labels = lbls[..., 1:]
                    mask = (shifted_labels != -100)
                    correct += (preds[mask] == shifted_labels[mask]).sum().item()
                    total += mask.sum().item()
            total_loss += loss.item()
            steps += 1

    mean_loss = total_loss / max(1, steps)
    metric = (100.0 * correct / max(1, total))
    perplexity = math.exp(min(10.0, mean_loss)) if task_type != "image_classification" else 0.0
    return mean_loss, metric, perplexity

def run_noise_analysis(model, dataloader, config_id):
    print(f"\n[Running Heavy-Tailed Noise Analysis for {config_id}]")
    model.train()
    grad_samples = []
    p_exponent = 1.5
    
    for idx, batch in enumerate(dataloader):
        if idx >= 20: break
        model.zero_grad()
        with amp_context(model):
            ids = batch["input_ids"].to(device)
            lbls = batch["labels"].to(device)
            out = model(input_ids=ids, labels=lbls)
            out.loss.backward()
        
        for n, p in model.named_parameters():
            if "dense" in n or "proj" in n or "mlp" in n:
                if p.grad is not None and p.ndim == 2:
                    grad_samples.append(p.grad.float().detach())
                    break

    if len(grad_samples) > 1:
        mean_g = torch.stack(grad_samples).mean(dim=0)
        frob_noise = [(g - mean_g).norm(p="fro").pow(p_exponent).item() for g in grad_samples]
        s1_noise   = [(g - mean_g).svd().S.sum().pow(p_exponent).item() for g in grad_samples]
        
        sigma_f = (sum(frob_noise) / len(frob_noise)) ** (1.0 / p_exponent)
        sigma_s1 = (sum(s1_noise) / len(s1_noise)) ** (1.0 / p_exponent)
        ratio = sigma_s1 / max(1e-8, sigma_f)
        print(f"  sigma_S1,p: {sigma_s1:.4f} | sigma_F,p: {sigma_f:.4f} | Ratio sigma_S1/sigma_F: {ratio:.2f}")
        
        os.makedirs("logs", exist_ok=True)
        csv_file = f"logs/{config_id}_logs.csv"
        with open(csv_file, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["step", "sigma_s1", "sigma_f", "noise_ratio"])
            writer.writerow([1, sigma_s1, sigma_f, ratio])
        print(f"  Noise analysis saved to {csv_file}")
    return
