"""Track B experiments: participant-level ASD vs TD classification from raw gaze.
All splits are by participant (no window of a test child is ever seen in training)."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .utils import set_seed, get_device, Timer
from .models import GazeNet
from .train import fit, predict


def _demo(meta, pids, train_pids):
    tr = meta.loc[train_pids]
    mu, sd = tr["age"].mean(), tr["age"].std() + 1e-6
    d = meta.loc[pids]
    return np.stack([((d["age"] - mu) / sd).fillna(0).values, d["female"].values], 1).astype(np.float32)


def _stack_windows(windows, pids, y_map, demo_map, cap, rng):
    X, Y, D = [], [], []
    for p in pids:
        w = windows[p]
        if cap and len(w) > cap:
            w = w[rng.choice(len(w), cap, replace=False)]
        X.append(w); Y.append(np.full(len(w), y_map[p], np.float32)); D.append(np.repeat(demo_map[p][None], len(w), 0))
    return np.concatenate(X), np.concatenate(Y), np.concatenate(D)


def run_eyetrack(cfg, meta, feats, probe, windows, log=print):
    device = get_device(cfg.device)
    pids = sorted(set(meta.index) & set(feats.index) & set(windows.keys()))
    log(f"participants with metadata + features + windows: {len(pids)} "
        f"(ASD={int(meta.loc[pids, 'y'].sum())}, TD={len(pids) - int(meta.loc[pids, 'y'].sum())})")
    y = meta.loc[pids, "y"].values.astype(int)
    y_map = dict(zip(pids, y))
    F = feats.loc[pids]
    PR = np.log1p(probe.loc[pids].values.astype(float))
    pids = np.array(pids)
    rows = []

    def add(r, k, model, idx, prob):
        for i, p in zip(idx, prob):
            rows.append(("cv", r, k, model, pids[i], int(y[i]), float(p)))

    for r in range(cfg.et_repeats):
        seed = cfg.seed + r
        skf = StratifiedKFold(cfg.et_folds, shuffle=True, random_state=seed)
        for k, (tr, te) in enumerate(skf.split(pids, y)):
            with Timer() as tm:
                set_seed(seed * 100 + k)
                rng = np.random.default_rng(seed * 100 + k)
                D = _demo(meta, pids, pids[tr])
                demo_map = dict(zip(pids, D))

                m = LogisticRegression(max_iter=1000).fit(D[tr], y[tr])
                add(r, k, "demo_only", te, m.predict_proba(D[te])[:, 1])
                m = make_pipeline(StandardScaler(), LogisticRegression()).fit(PR[tr], y[tr])
                add(r, k, "probe_protocol", te, m.predict_proba(PR[te])[:, 1])

                lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                   LogisticRegression(C=0.5, max_iter=2000)).fit(F.values[tr], y[tr])
                add(r, k, "gaze_feat_lr", te, lr.predict_proba(F.values[te])[:, 1])
                rf = make_pipeline(SimpleImputer(strategy="median"),
                                   RandomForestClassifier(500, min_samples_leaf=2, class_weight="balanced",
                                                          random_state=seed, n_jobs=-1)).fit(F.values[tr], y[tr])
                p_rf = rf.predict_proba(F.values[te])[:, 1]
                add(r, k, "gaze_feat_rf", te, p_rf)

                tr_in, va = train_test_split(tr, test_size=0.2, stratify=y[tr], random_state=seed)
                Xtr, Ytr, Dtr = _stack_windows(windows, pids[tr_in], y_map, demo_map, cfg.et_max_windows, rng)
                Xva, Yva, Dva = _stack_windows(windows, pids[va], y_map, demo_map, cfg.et_max_windows, rng)
                for name, film in [("gaze_cnn_film", True), ("gaze_cnn", False)]:
                    set_seed(seed * 100 + k)
                    net = GazeNet(Xtr.shape[1], Dtr.shape[1], d=cfg.d_model, dropout=cfg.dropout, use_film=film)
                    net = fit(net, Xtr, Dtr, Ytr, cfg, device, Xva, Dva, Yva.astype(int),
                              epochs=cfg.et_epochs, seed=seed + k)
                    probs = []
                    for i in te:
                        w = windows[pids[i]][:600]
                        probs.append(predict(net, w, np.repeat(D[i][None], len(w), 0), device).mean())
                    add(r, k, name, te, np.array(probs))
                    if film:
                        add(r, k, "fusion_rf+cnn", te, (np.array(probs) + p_rf) / 2)
            log(f"[eyetrack] repeat {r} fold {k + 1}/{cfg.et_folds}  {tm.dt:.1f}s")

    pred = pd.DataFrame(rows, columns=["protocol", "seed", "fold", "model", "subject", "y", "prob"])
    rf_all = make_pipeline(SimpleImputer(strategy="median"),
                           RandomForestClassifier(500, min_samples_leaf=2, class_weight="balanced",
                                                  random_state=cfg.seed, n_jobs=-1)).fit(F.values, y)
    imp = pd.Series(rf_all[-1].feature_importances_, index=F.columns).sort_values(ascending=False)
    return dict(pred=pred, rf_importance=imp)
