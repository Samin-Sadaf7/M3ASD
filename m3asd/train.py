"""Generic PyTorch trainer with early stopping on validation AUC, site-adversarial and KD losses."""
import copy
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from .models import kd_loss


def _batches(n, bs, rng, shuffle=True):
    idx = rng.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


def predict(model, X, P, device, bs=256):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.as_tensor(X[i:i + bs], device=device)
            pb = None if P is None else torch.as_tensor(P[i:i + bs], device=device)
            logit, _ = model(xb, pb)
            out.append(torch.sigmoid(logit).float().cpu().numpy())
    return np.concatenate(out) if out else np.array([])


def fit(model, X, P, y, cfg, device, X_val=None, P_val=None, y_val=None, sites=None,
        teacher_prob=None, epochs=None, seed=0):
    """X: inputs (np.float32), P: phenotype/demographics or None, y: {0,1}.
    sites: int site labels for the adversarial head (or None). teacher_prob: soft targets for KD."""
    rng = np.random.default_rng(seed)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    epochs = epochs or cfg.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    pos_w = torch.tensor((1 - y.mean()) / max(y.mean(), 1e-6), device=device, dtype=torch.float32)
    best, best_auc, bad = None, -np.inf, 0
    for ep in range(epochs):
        model.train()
        # GRL strength ramps up (Ganin & Lempitsky, 2015)
        prog = ep / max(epochs - 1, 1)
        lam = cfg.grl_lambda * (2 / (1 + np.exp(-10 * prog)) - 1)
        for b in _batches(len(X), cfg.batch_size, rng):
            if len(b) < 2:
                continue
            xb = torch.as_tensor(X[b], device=device)
            pb = None if P is None else torch.as_tensor(P[b], device=device)
            yb = torch.as_tensor(y[b], device=device, dtype=torch.float32)
            logit, site_logit = model(xb, pb, grl_lambda=lam)
            loss = F.binary_cross_entropy_with_logits(logit, yb, pos_weight=pos_w)
            if teacher_prob is not None:
                tb = torch.as_tensor(teacher_prob[b], device=device, dtype=torch.float32)
                loss = (1 - cfg.kd_alpha) * loss + cfg.kd_alpha * kd_loss(logit, tb, cfg.kd_T)
            if site_logit is not None and sites is not None:
                loss = loss + F.cross_entropy(site_logit, torch.as_tensor(sites[b], device=device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if X_val is not None and len(np.unique(y_val)) > 1:
            auc = roc_auc_score(y_val, predict(model, X_val, P_val, device))
            if auc > best_auc + 1e-4:
                best_auc, best, bad = auc, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                if bad >= cfg.patience:
                    break
    if best is not None:
        model.load_state_dict(best)
    return model
