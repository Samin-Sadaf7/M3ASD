"""Track A experiments on ABIDE I: baselines, confound probes, PPA-Net ablations,
teacher -> student distillation, under 10-fold CV and leave-one-site-out (LOSO)."""
import warnings
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, LeaveOneGroupOut, train_test_split, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import roc_auc_score

from .utils import set_seed, get_device, Timer
from .data_abide import (correlation_matrices, tangent_matrices, upper_tri, vec_to_mat,
                         within_site_z, phenotype_matrix)
from .models import PPANet, StudentMLP
from .train import fit, predict

VARIANTS = {
    "ppa_full":        dict(use_pheno=True,  use_prompts=True,  use_grl=True),
    "ppa_no_prompt":   dict(use_pheno=True,  use_prompts=False, use_grl=True),   # late gated fusion only
    "ppa_no_grl":      dict(use_pheno=True,  use_prompts=True,  use_grl=False),
    "connectome_only": dict(use_pheno=False, use_prompts=False, use_grl=True),
}


def make_folds(meta, protocol, n_folds, seed):
    y = meta["y"].values
    if protocol == "kfold":
        strata = (meta["site"].astype(str) + "_" + meta["y"].astype(str)).values
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return list(StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(y, strata))
    if protocol == "loso":
        return list(LeaveOneGroupOut().split(y, y, groups=meta["site"].values))
    raise ValueError(protocol)


def _lr(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))


def fit_lr_edges(vec, y, tr, te, tr_in, va, C_grid, seed):
    """L2 logistic regression on all edges; C picked on the inner validation split."""
    scores = {}
    for C in C_grid:
        m = _lr(C).fit(vec[tr_in], y[tr_in])
        scores[C] = roc_auc_score(y[va], m.predict_proba(vec[va])[:, 1])
    C = max(scores, key=scores.get)
    model = _lr(C).fit(vec[tr], y[tr])
    prob_te = model.predict_proba(vec[te])[:, 1]
    # cross-fitted (out-of-fold) teacher probabilities on training subjects -> honest soft targets for KD
    oof = cross_val_predict(_lr(C), vec[tr], y[tr], cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                            method="predict_proba")[:, 1]
    return prob_te, oof, C, model


def roi_importance(model, A, P, device):
    """|gradient x input| on the connectivity matrix, summed per ROI row (test subjects)."""
    model.eval()
    A_t = torch.as_tensor(A, device=device).requires_grad_(True)
    P_t = None if P is None else torch.as_tensor(P, device=device)
    logit, _ = model(A_t, P_t)
    logit.sum().backward()
    return (A_t.grad * A_t).abs().sum(-1).detach().cpu().numpy()   # (n, R)


def top_k_edges(vec, y, k):
    a, b = vec[y == 1], vec[y == 0]
    t = (a.mean(0) - b.mean(0)) / np.sqrt(a.var(0) / len(a) + b.var(0) / len(b) + 1e-8)
    return np.argsort(-np.abs(t))[:k]


def run_abide(cfg, ts_list, meta, log=print):
    device = get_device(cfg.device)
    y = meta["y"].values.astype(np.float32)
    yi = y.astype(int)
    sites_all = meta["site"].values
    R = ts_list[0].shape[1]
    corr = correlation_matrices(ts_list) if cfg.connectivity == "correlation" else None
    rows, roi_imp, lr_imp, extras = [], [], [], []
    lr_cache = {}
    student_artifact = None

    def add(protocol, seed, fold, model, idx, prob):
        for i, p in zip(idx, prob):
            rows.append((protocol, seed, fold, model, meta.index[i], int(yi[i]), float(p)))

    for protocol in cfg.protocols:
        variants = cfg.abide_variants if protocol == "kfold" else cfg.loso_variants
        for s in range(cfg.n_seeds):
            seed = cfg.seed + s
            folds = make_folds(meta, protocol, cfg.n_folds, seed)
            for k, (tr, te) in enumerate(folds):
                with Timer() as tm:
                    set_seed(seed * 1000 + k)
                    mats = corr if corr is not None else tangent_matrices(ts_list, tr)
                    vec, iu = upper_tri(mats)
                    if cfg.site_norm == "within_site_z":
                        vec = within_site_z(vec, sites_all)
                        mats = vec_to_mat(vec, iu, R)
                    P = phenotype_matrix(meta, tr, cfg.use_fiq)
                    tr_in, va = train_test_split(tr, test_size=cfg.val_frac, stratify=yi[tr], random_state=seed)

                    # ---------- classical baselines (deterministic for a fixed LOSO fold) ----------
                    key = (protocol, k) if protocol == "loso" else (protocol, seed, k)
                    if key not in lr_cache:
                        lr_cache[key] = fit_lr_edges(vec, yi, tr, te, tr_in, va, cfg.lr_C_grid, seed)
                    prob_lr, oof_lr, C, lr_model = lr_cache[key]
                    add(protocol, s, k, "lr_edges", te, prob_lr)
                    if protocol == "kfold" and s == 0:
                        coef = vec_to_mat(lr_model[-1].coef_.astype(np.float32), iu, R)[0]
                        lr_imp.append(np.abs(coef).sum(1))

                    m = LogisticRegression(max_iter=1000).fit(P[tr], yi[tr])
                    add(protocol, s, k, "pheno_only", te, m.predict_proba(P[te])[:, 1])

                    # confound probes: if these beat chance, the "biomarker" may be a nuisance signal
                    fd = meta["mean_fd"].fillna(meta["mean_fd"].iloc[tr].median()).values[:, None]
                    m = make_pipeline(StandardScaler(), LogisticRegression()).fit(fd[tr], yi[tr])
                    add(protocol, s, k, "probe_motion", te, m.predict_proba(fd[te])[:, 1])
                    if protocol == "kfold":
                        oh = OneHotEncoder(handle_unknown="ignore").fit(sites_all[tr, None])
                        m = LogisticRegression(max_iter=1000).fit(oh.transform(sites_all[tr, None]), yi[tr])
                        add(protocol, s, k, "probe_site", te, m.predict_proba(oh.transform(sites_all[te, None]))[:, 1])

                    # ---------- PPA-Net variants ----------
                    site_codes = {st: j for j, st in enumerate(np.unique(sites_all[tr_in]))}
                    site_lab = np.array([site_codes[st] for st in sites_all[tr_in]])
                    prob_full = None
                    for v in variants:
                        kw = VARIANTS[v]
                        net = PPANet(R, P.shape[1], len(site_codes), d=cfg.d_model, heads=cfg.n_heads,
                                     layers=cfg.n_layers, n_prompts=cfg.n_prompts, dropout=cfg.dropout, **kw)
                        Pin = P if kw["use_pheno"] else None
                        net = fit(net, mats[tr_in], None if Pin is None else Pin[tr_in], y[tr_in], cfg, device,
                                  mats[va], None if Pin is None else Pin[va], yi[va],
                                  sites=site_lab if kw["use_grl"] else None, seed=seed + k)
                        prob = predict(net, mats[te], None if Pin is None else Pin[te], device)
                        add(protocol, s, k, v, te, prob)
                        if v == "ppa_full":
                            prob_full = prob
                            if protocol == "kfold" and s == 0:
                                roi_imp.append(roi_importance(net, mats[te], P[te], device).mean(0))
                    if prob_full is not None:
                        add(protocol, s, k, "ensemble_lr+ppa", te, (prob_full + prob_lr) / 2)

                    # ---------- distillation: LR on 19,900 edges (teacher) -> tiny MLP on top-k edges ----------
                    sel = top_k_edges(vec[tr], yi[tr], cfg.student_top_k)
                    sc = StandardScaler().fit(vec[tr][:, sel])
                    Xs = sc.transform(vec[:, sel]).astype(np.float32)
                    oof_map = dict(zip(tr, oof_lr))
                    t_in = np.array([oof_map[i] for i in tr_in], dtype=np.float32)
                    for name, tp in [("student_kd", t_in), ("student_ce", None)]:
                        set_seed(seed * 1000 + k)
                        st = StudentMLP(Xs.shape[1] + P.shape[1], cfg.student_hidden, cfg.dropout)
                        st = fit(st, Xs[tr_in], P[tr_in], y[tr_in], cfg, device, Xs[va], P[va], yi[va],
                                 teacher_prob=tp, seed=seed + k)
                        add(protocol, s, k, name, te, predict(st, Xs[te], P[te], device))
                        if name == "student_kd":
                            student_artifact = dict(model=st.cpu(), edges=sel, scaler=sc, n_pheno=P.shape[1])
                extras.append(dict(protocol=protocol, seed=s, fold=k, n_train=len(tr), n_test=len(te),
                                   lr_C=C, seconds=round(tm.dt, 1),
                                   test_site=sites_all[te][0] if protocol == "loso" else ""))
                log(f"[{protocol}] seed {s} fold {k + 1}/{len(folds)}  n_test={len(te)}  {tm.dt:.1f}s")

    pred = pd.DataFrame(rows, columns=["protocol", "seed", "fold", "model", "subject", "y", "prob"])
    out = dict(pred=pred, extras=pd.DataFrame(extras), student=student_artifact, n_roi=R)
    if roi_imp:
        out["roi_importance_ppa"] = pd.Series(np.mean(roi_imp, 0), name="ppa_gradxinput")
    if lr_imp:
        out["roi_importance_lr"] = pd.Series(np.mean(lr_imp, 0), name="lr_abs_coef")
    return out


def per_site_table(pred, meta):
    from .utils import compute_metrics
    d = pred[pred.protocol == "loso"].groupby(["model", "subject"]).agg(y=("y", "first"), prob=("prob", "mean"))
    d = d.reset_index().merge(meta[["site"]], left_on="subject", right_index=True)
    rows = []
    for (model, site), g in d.groupby(["model", "site"]):
        rows.append(dict(model=model, site=site, **compute_metrics(g["y"], g["prob"])))
    return pd.DataFrame(rows)
