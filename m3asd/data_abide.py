"""Track A data: ABIDE I, Preprocessed Connectomes Project release.

Real data only. Downloaded with nilearn.datasets.fetch_abide_pcp from the public
FCP-INDI bucket. Cite:
  Di Martino et al. (2014) Mol Psychiatry 19:659-667  (ABIDE I)
  Craddock et al. (2013) Front Neuroinform, Neuro Bureau Preprocessing Initiative (PCP derivatives)
"""
import numpy as np
import pandas as pd

# Phenotypic columns that would leak the label (only collected / meaningful for ASD).
LEAKY_COLUMNS = [c for c in [
    "ADOS_TOTAL", "ADOS_COMM", "ADOS_SOCIAL", "ADOS_STEREO_BEHAV", "ADOS_RSRCH_RELIABLE",
    "ADOS_GOTHAM_SOCAFFECT", "ADOS_GOTHAM_RRB", "ADOS_GOTHAM_TOTAL", "ADOS_GOTHAM_SEVERITY",
    "ADI_R_SOCIAL_TOTAL_A", "ADI_R_VERBAL_TOTAL_BV", "ADI_RRB_TOTAL_C", "ADI_R_ONSET_TOTAL_D",
    "ADI_R_RSRCH_RELIABLE", "SRS_RAW_TOTAL", "SRS_AWARENESS", "SRS_COGNITION", "SRS_COMMUNICATION",
    "SRS_MOTIVATION", "SRS_MANNERISMS", "SCQ_TOTAL", "AQ_TOTAL", "DSM_IV_TR", "CURRENT_MED_STATUS",
    "MEDICATION_NAME", "COMORBIDITY", "OFF_STIMULANTS_AT_SCAN", "DX_GROUP"]]


def _decode(df):
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].apply(lambda v: v.decode() if isinstance(v, bytes) else v)
    return df


def fetch_abide(cfg, verbose=1):
    """Returns (list of (T, R) time-series arrays, meta DataFrame aligned row-by-row)."""
    from nilearn.datasets import fetch_abide_pcp
    ds = fetch_abide_pcp(
        data_dir=cfg.data_dir,
        n_subjects=cfg.abide_n_subjects,
        pipeline=cfg.abide_pipeline,
        band_pass_filtering=cfg.abide_bandpass,
        global_signal_regression=cfg.abide_gsr,
        derivatives=[cfg.abide_atlas],
        quality_checked=cfg.abide_quality_checked,
        verbose=verbose,
    )
    ts_list = [np.asarray(t, dtype=np.float32) for t in ds[cfg.abide_atlas]]
    ph = _decode(pd.DataFrame(ds.phenotypic).reset_index(drop=True))
    assert len(ts_list) == len(ph), "time series and phenotype rows are misaligned"

    meta = pd.DataFrame({
        "subject": ph["SUB_ID"].astype(int).astype(str),
        "site": ph["SITE_ID"].astype(str),
        "y": (ph["DX_GROUP"].astype(int) == 1).astype(int),         # 1 = ASD, 0 = typical control
        "age": pd.to_numeric(ph["AGE_AT_SCAN"], errors="coerce"),
        "sex": (pd.to_numeric(ph["SEX"], errors="coerce") == 2).astype(int),  # 1 = female
        "fiq": pd.to_numeric(ph.get("FIQ"), errors="coerce").replace(-9999, np.nan),
        "mean_fd": pd.to_numeric(ph.get("func_mean_fd"), errors="coerce"),
        "n_timepoints": [t.shape[0] for t in ts_list],
    })
    keep = (meta["n_timepoints"] >= cfg.min_timepoints).values
    ts_list = [t for t, k in zip(ts_list, keep) if k]
    meta = meta[keep].reset_index(drop=True)
    meta.index = meta["subject"].values
    return ts_list, meta


def correlation_matrices(ts_list):
    """Pearson correlation -> Fisher z, diagonal zeroed. ROIs with zero variance give 0 rows."""
    mats = []
    for ts in ts_list:
        x = ts - ts.mean(0, keepdims=True)
        sd = x.std(0, keepdims=True)
        sd[sd == 0] = np.inf
        x = x / sd
        r = (x.T @ x) / x.shape[0]
        r = np.clip(np.nan_to_num(r), -0.999999, 0.999999)
        z = np.arctanh(r).astype(np.float32)
        np.fill_diagonal(z, 0.0)
        mats.append(z)
    return np.stack(mats)


def tangent_matrices(ts_list, train_idx):
    """Tangent-space connectivity (Varoquaux et al. 2010; Dadi et al. 2019). Reference mean
    is estimated on training subjects only, so no information flows from the test fold."""
    from nilearn.connectome import ConnectivityMeasure
    cm = ConnectivityMeasure(kind="tangent")
    cm.fit([ts_list[i] for i in train_idx])
    mats = np.stack(cm.transform(ts_list)).astype(np.float32)
    for m in mats:
        np.fill_diagonal(m, 0.0)
    return np.nan_to_num(mats)


def upper_tri(mats):
    r = mats.shape[1]
    iu = np.triu_indices(r, k=1)
    return mats[:, iu[0], iu[1]], iu


def vec_to_mat(vec, iu, r):
    m = np.zeros((vec.shape[0], r, r), dtype=np.float32)
    m[:, iu[0], iu[1]] = vec
    m[:, iu[1], iu[0]] = vec
    return m


def within_site_z(vec, sites):
    """Unsupervised per-site standardization. Uses unlabeled features of each site
    (including the held-out site in LOSO), so report it as transductive."""
    out = np.empty_like(vec)
    for s in np.unique(sites):
        m = sites == s
        mu, sd = vec[m].mean(0), vec[m].std(0) + 1e-6
        out[m] = (vec[m] - mu) / sd
    return out


def phenotype_matrix(meta, train_idx, use_fiq=False):
    """Age (z-scored with training stats) + sex; optional FIQ with missing indicator.
    Never uses diagnostic instruments (ADOS/ADI/SRS), which only exist for ASD."""
    tr = meta.iloc[train_idx]
    age_mu, age_sd = tr["age"].mean(), tr["age"].std() + 1e-6
    cols = [((meta["age"] - age_mu) / age_sd).fillna(0).values, meta["sex"].values]
    if use_fiq:
        fiq_mu, fiq_sd = tr["fiq"].mean(), tr["fiq"].std() + 1e-6
        cols += [((meta["fiq"] - fiq_mu) / fiq_sd).fillna(0).values, meta["fiq"].isna().astype(float).values]
    return np.stack(cols, 1).astype(np.float32)
