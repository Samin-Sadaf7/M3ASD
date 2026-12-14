"""Figures, tables and the CPU/edge benchmark."""
import os, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
from sklearn.calibration import calibration_curve

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MUTED, INK, INK2 = "#b5b5b5", "#1f1f1f", "#6b6b6b"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8,
                     "figure.dpi": 110, "font.size": 10})


def _save(fig, path):
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.show()


def plot_auc_bars(summary, protocol, path=None, title=None):
    d = summary[summary.protocol == protocol].sort_values("auc")
    ci = d["auc_ci95"].str.strip("[]").str.split(",")
    lo, hi = ci.str[0].astype(float), ci.str[1].astype(float)
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(d) + 1.2))
    colors = [MUTED if m.startswith("probe") else SERIES[0] for m in d["model"]]
    ax.barh(d["model"], d["auc"], color=colors, height=0.55)
    ax.errorbar(d["auc"], d["model"], xerr=[(d["auc"] - lo).clip(lower=0), (hi - d["auc"]).clip(lower=0)],
                fmt="none", ecolor=INK2, lw=1, capsize=2)
    for yv, (a, h) in enumerate(zip(d["auc"], hi)):
        ax.text(max(a, h) + 0.01, yv, f"{a:.3f}", va="center", color=INK, fontsize=9)
    ax.axvline(0.5, color=INK2, ls="--", lw=1)
    ax.set_xlim(0.3, 1.05)
    ax.set_xlabel("ROC AUC (bar: mean over seeds; whisker: subject-bootstrap 95% CI)")
    ax.set_title(title or f"{protocol}: grey bars are confound probes", loc="left", color=INK)
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def _avg(pred, protocol, model):
    g = pred[(pred.protocol == protocol) & (pred.model == model)]
    return g.groupby("subject").agg(y=("y", "first"), prob=("prob", "mean"))


def plot_roc_calibration(pred, protocol, models, path=None):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for c, m in zip(SERIES, models):
        a = _avg(pred, protocol, m)
        if a.empty:
            continue
        fpr, tpr, _ = roc_curve(a["y"], a["prob"])
        axes[0].plot(fpr, tpr, color=c, lw=2, label=m)
        fp, mp = calibration_curve(a["y"], a["prob"], n_bins=8, strategy="quantile")
        axes[1].plot(mp, fp, color=c, lw=2, marker="o", ms=5, label=m)
    for ax, t, xl, yl in [(axes[0], "ROC", "False positive rate", "True positive rate"),
                          (axes[1], "Calibration", "Mean predicted probability", "Observed ASD fraction")]:
        ax.plot([0, 1], [0, 1], color=INK2, ls="--", lw=1)
        ax.set_title(f"{t} - {protocol}", loc="left", color=INK)
        ax.set_xlabel(xl); ax.set_ylabel(yl)
    axes[0].legend(frameon=False, fontsize=8)
    _save(fig, path)


def plot_per_site(site_df, model, path=None):
    d = site_df[site_df.model == model].sort_values("auc")
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(d) + 1.2))
    ax.barh(d["site"] + "  (n=" + d["n"].astype(str) + ")", d["auc"], color=SERIES[0], height=0.6)
    ax.axvline(0.5, color=INK2, ls="--", lw=1)
    ax.set_xlim(0, 1); ax.set_xlabel("ROC AUC on the held-out site")
    ax.set_title(f"Leave-one-site-out: {model}", loc="left", color=INK)
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def plot_importance(series, top=20, title="", path=None):
    s = series.sort_values(ascending=False).head(top)[::-1]
    names = [f"ROI {i + 1}" if isinstance(i, (int, np.integer)) else str(i) for i in s.index]
    fig, ax = plt.subplots(figsize=(7, 0.3 * len(s) + 1.2))
    ax.barh(names, s.values, color=SERIES[0], height=0.6)
    ax.set_title(title, loc="left", color=INK)
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def edge_benchmark(student_artifact, n_roi, n_pheno, cfg, out_dir, n_runs=300):
    """Batch-1 CPU latency: trained student (ONNX Runtime) vs PPA-Net (PyTorch). Measured, not assumed."""
    import torch
    from .models import PPANet
    rows = []
    st = student_artifact["model"].eval().cpu()
    k = st.net[0].in_features - n_pheno
    onnx_path = os.path.join(out_dir, "student_kd.onnx")
    os.makedirs(out_dir, exist_ok=True)
    x, p = torch.zeros(1, k), torch.zeros(1, n_pheno)

    class Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__(); self.m = m
        def forward(self, x, p):
            return torch.sigmoid(self.m(x, p)[0])

    try:
        try:
            torch.onnx.export(Wrap(st), (x, p), onnx_path, input_names=["edges", "pheno"],
                              output_names=["asd_prob"], opset_version=17, dynamo=False)
        except TypeError:  # older torch without the dynamo kwarg
            torch.onnx.export(Wrap(st), (x, p), onnx_path, input_names=["edges", "pheno"],
                              output_names=["asd_prob"], opset_version=17)
        import onnxruntime as ort
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        feed = {"edges": x.numpy(), "pheno": p.numpy()}
        for _ in range(20):
            sess.run(None, feed)
        t = []
        for _ in range(n_runs):
            t0 = time.perf_counter(); sess.run(None, feed); t.append((time.perf_counter() - t0) * 1000)
        rows.append(dict(model="student_kd (ONNX Runtime, CPU)", params=count_params(st),
                         size_MB=os.path.getsize(onnx_path) / 1e6, median_ms=np.median(t), p95_ms=np.percentile(t, 95)))
    except Exception as e:  # noqa: BLE001
        print("ONNX export/runtime skipped:", e)

    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    net = PPANet(n_roi, n_pheno, 2, d=cfg.d_model, heads=cfg.n_heads, layers=cfg.n_layers,
                 n_prompts=cfg.n_prompts).eval()
    A, P = torch.zeros(1, n_roi, n_roi), torch.zeros(1, n_pheno)
    with torch.no_grad():
        for _ in range(10):
            net(A, P)
        t = []
        for _ in range(min(n_runs, 100)):
            t0 = time.perf_counter(); net(A, P); t.append((time.perf_counter() - t0) * 1000)
    torch.set_num_threads(n_threads)
    rows.append(dict(model="ppa_full (PyTorch, CPU, 1 thread)", params=count_params(net),
                     size_MB=count_params(net) * 4 / 1e6, median_ms=np.median(t), p95_ms=np.percentile(t, 95)))
    note = ("Latency covers the classifier only. fMRI preprocessing and ROI extraction dominate real-world cost. "
            "A Colab CPU is not a Raspberry Pi: measure on the target device before claiming edge readiness.")
    return pd.DataFrame(rows), note
