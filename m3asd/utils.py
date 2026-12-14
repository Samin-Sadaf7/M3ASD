"""Seeding, device selection and evaluation metrics."""
import os, random, time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, confusion_matrix, f1_score, brier_score_loss


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device(pref="auto"):
    import torch
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)


def ece_score(y, p, n_bins=10):
    """Expected calibration error with equal-width bins."""
    y, p = np.asarray(y), np.asarray(p)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def compute_metrics(y, p, thr=0.5):
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else np.nan
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    return {
        "n": int(len(y)),
        "auc": roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan,
        "bacc": np.nanmean([sens, spec]),
        "sens": sens,
        "spec": spec,
        "f1": f1_score(y, yhat, zero_division=0),
        "brier": brier_score_loss(y, p),
        "ece": ece_score(y, p),
    }


def bootstrap_ci(y, p, metric="auc", n=1000, seed=0, alpha=0.05):
    """Percentile bootstrap CI over subjects."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        vals.append(compute_metrics(y[i], p[i])[metric])
    if not vals:
        return (np.nan, np.nan)
    return (float(np.nanpercentile(vals, 100 * alpha / 2)), float(np.nanpercentile(vals, 100 * (1 - alpha / 2))))


def summarize_predictions(pred_df, group_cols=("protocol", "model"), n_boot=1000):
    """pred_df columns: protocol, model, seed, subject, y, prob.
    Metrics are computed on pooled out-of-fold predictions per seed, then mean +- sd over seeds.
    The 95% CI is a subject-level bootstrap on seed-averaged probabilities."""
    rows = []
    for keys, g in pred_df.groupby(list(group_cols)):
        per_seed = [compute_metrics(gs["y"], gs["prob"]) for _, gs in g.groupby("seed")]
        ms = pd.DataFrame(per_seed)
        avg = g.groupby("subject").agg(y=("y", "first"), prob=("prob", "mean"))
        lo, hi = bootstrap_ci(avg["y"], avg["prob"], "auc", n=n_boot)
        row = dict(zip(group_cols, keys if isinstance(keys, tuple) else (keys,)))
        for c in ["auc", "bacc", "sens", "spec", "f1", "ece"]:
            row[c] = ms[c].mean()
            row[c + "_sd"] = ms[c].std(ddof=0)
        row["auc_ci95"] = f"[{lo:.3f}, {hi:.3f}]"
        row["n_subjects"] = avg.shape[0]
        row["n_seeds"] = len(per_seed)
        rows.append(row)
    return pd.DataFrame(rows).sort_values(list(group_cols)).reset_index(drop=True)


def subgroup_table(pred_df, meta, group_col, models=None):
    """Metrics per subgroup (e.g. sex, age band) on seed-averaged predictions."""
    rows = []
    df = pred_df if models is None else pred_df[pred_df.model.isin(models)]
    for (proto, model), g in df.groupby(["protocol", "model"]):
        avg = g.groupby("subject").agg(y=("y", "first"), prob=("prob", "mean")).join(meta[[group_col]], how="left")
        for val, gg in avg.groupby(group_col):
            m = compute_metrics(gg["y"], gg["prob"])
            rows.append({"protocol": proto, "model": model, group_col: val, **m})
    return pd.DataFrame(rows)


class Timer:
    def __enter__(self):
        self.t = time.time(); return self
    def __exit__(self, *a):
        self.dt = time.time() - self.t
