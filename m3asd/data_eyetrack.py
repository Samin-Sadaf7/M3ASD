"""Track B data: raw eye-tracking recordings of 59 children (29 ASD, 30 TD), SMI RED-m 60 Hz.

Real data only. Source (please cite):
  Cilia F., Carette R., Elbattah M., Guerin J.-L., Dequen G. (2022). Eye-Tracking Dataset to Support
  the Research on Autism Spectrum Disorder. IJCAI-ECAI Workshop on Scarce Data in AI for Healthcare
  (SDAIH). figshare: https://figshare.com/articles/dataset/20113592

The 25 CSVs are exports from SMI BeGaze. Column names are matched with regular expressions and the
resolved mapping is printed, so check it once in the notebook before trusting the results.
"""
import glob, os, re, zipfile, subprocess
import numpy as np
import pandas as pd

ET_PATTERNS = {
    "participant": [r"^participant$", r"participant"],
    "time":        [r"recordingtime", r"^time\b", r"timestamp"],
    "stimulus":    [r"^stimulus$", r"stimulus"],
    "x":           [r"point of regard binocular x", r"point of regard right x", r"point of regard left x",
                    r"gaze.*x", r"\bpor.*x"],
    "y":           [r"point of regard binocular y", r"point of regard right y", r"point of regard left y",
                    r"gaze.*y", r"\bpor.*y"],
    "category":    [r"category binocular", r"category right", r"category left", r"^category"],
    "pupil":       [r"pupil diameter right", r"pupil diameter left", r"pupil size right", r"pupil"],
}
META_PATTERNS = {
    "participant": [r"^participant", r"^id$", r"\bid\b"],
    "class":       [r"^class", r"group", r"diagnos"],
    "gender":      [r"gender", r"^sex"],
    "age":         [r"^age"],
    "cars":        [r"cars"],
}


def match_columns(columns, patterns):
    low = {c: c.strip().lower() for c in columns}
    out = {}
    for key, pats in patterns.items():
        for pat in pats:
            hit = [c for c in columns if re.search(pat, low[c])]
            if hit:
                out[key] = hit[0]
                break
    return out


def download(cfg, log=print):
    """figshare (primary) -> Kaggle mirror (fallback). Returns the folder holding the CSVs."""
    root = os.path.join(cfg.data_dir, "eyetracking_cilia2022")
    os.makedirs(root, exist_ok=True)
    if len(glob.glob(os.path.join(root, "**", "*.csv"), recursive=True)) >= 20:
        return root
    zpath = os.path.join(root, "dataset.zip")
    try:
        log("Downloading from figshare (~700 MB) ...")
        subprocess.run(["wget", "-q", "-O", zpath, cfg.et_url], check=True)
        _extract_all(zpath, root)
    except Exception as e:  # noqa: BLE001
        log(f"figshare download failed ({e}); trying Kaggle mirror via kagglehub")
        import kagglehub
        path = kagglehub.dataset_download(cfg.et_kaggle_slug)
        return path
    return root


def _extract_all(zpath, root):
    with zipfile.ZipFile(zpath) as z:
        z.extractall(root)
    for inner in glob.glob(os.path.join(root, "**", "*.zip"), recursive=True):
        if inner != zpath:
            with zipfile.ZipFile(inner) as z:
                z.extractall(os.path.dirname(inner))


def find_files(root):
    csvs = sorted(glob.glob(os.path.join(root, "**", "*.csv"), recursive=True))
    meta = [f for f in csvs if "participant" in os.path.basename(f).lower() or "metadata" in os.path.basename(f).lower()]
    recs = [f for f in csvs if f not in meta]
    return recs, meta


def _sep(path):
    line = open(path, encoding="utf-8", errors="ignore").readline()
    return max([",", ";", "\t"], key=line.count)


def _norm_id(v):
    try:
        return str(int(float(v)))
    except (TypeError, ValueError):
        return str(v).strip()


def load_metadata(meta_files, log=print):
    df = pd.read_csv(meta_files[0], sep=_sep(meta_files[0]))
    cols = match_columns(df.columns, META_PATTERNS)
    log(f"metadata file: {os.path.basename(meta_files[0])}  columns -> {cols}")
    out = pd.DataFrame({"participant": df[cols["participant"]].map(_norm_id)})
    cls = df[cols["class"]].astype(str).str.upper().str.strip()
    out["y"] = cls.str.contains("ASD").astype(int)
    out["female"] = df[cols["gender"]].astype(str).str.upper().str.startswith("F").astype(int) if "gender" in cols else 0
    out["age"] = pd.to_numeric(df[cols["age"]], errors="coerce") if "age" in cols else np.nan
    # CARS is recorded only for ASD children (NA for TD) -> label leakage; kept for description only.
    out["cars_do_not_use"] = pd.to_numeric(df[cols["cars"]], errors="coerce") if "cars" in cols else np.nan
    return out.drop_duplicates("participant").set_index("participant")


def load_recordings(rec_files, log=print):
    """Reads only the needed columns from each export. Returns one long DataFrame."""
    frames, maps = [], {}
    for f in rec_files:
        head = pd.read_csv(f, nrows=0, sep=_sep(f))
        cmap = match_columns(head.columns, ET_PATTERNS)
        maps[os.path.basename(f)] = cmap
        need = [k for k in ("participant", "x", "y") if k not in cmap]
        if need:
            log(f"  skip {os.path.basename(f)} (missing {need}); columns: {list(head.columns)[:12]} ...")
            continue
        sep = _sep(f)
        df = pd.read_csv(f, usecols=list(set(cmap.values())), sep=sep, low_memory=False)
        df = df.rename(columns={v: k for k, v in cmap.items()})
        df["participant"] = df["participant"].map(_norm_id)
        df["file"] = os.path.basename(f)
        for c in ("x", "y", "pupil", "time"):
            if c in df:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        frames.append(df)
        log(f"  {os.path.basename(f)}: {len(df):,} rows, {df['participant'].nunique()} participants")
    first = next(iter(maps.values())) if maps else {}
    log(f"column mapping (first file): {first}")
    return pd.concat(frames, ignore_index=True), maps


def clean(df):
    """Invalid samples (0/negative coordinates, blinks) -> NaN; coordinates normalised per file with a
    label-agnostic robust range so different screen resolutions are comparable."""
    df = df.copy()
    bad = (df["x"] <= 0) | (df["y"] <= 0)
    if "category" in df:
        cat = df["category"].astype(str).str.lower()
        df["is_fix"] = cat.str.contains("fix").astype(np.float32)
        df["is_sac"] = cat.str.contains("sacc").astype(np.float32)
        df["is_blink"] = cat.str.contains("blink").astype(np.float32)
        bad |= df["is_blink"] == 1
    df.loc[bad, ["x", "y"]] = np.nan
    for c in ("x", "y"):
        hi = df.groupby("file")[c].transform(lambda s: np.nanpercentile(s, 99.5) if s.notna().any() else 1.0)
        df[c] = df[c] / hi
    if "pupil" in df:
        df.loc[df["pupil"] <= 0, "pupil"] = np.nan
    sort_cols = ["file", "participant"] + (["time"] if "time" in df else [])
    return df.sort_values(sort_cols, kind="stable").reset_index(drop=True)


def _runs(mask):
    """Lengths of consecutive True runs."""
    m = np.concatenate([[0], mask.astype(np.int8), [0]])
    d = np.diff(m)
    return np.where(d == -1)[0] - np.where(d == 1)[0]


def participant_features(df, hz=60.0):
    """Hand-crafted, interpretable gaze features per participant (aggregated over all recordings).
    Excludes protocol variables such as number of stimuli seen (reported separately as a probe)."""
    feats = {}
    for pid, g in df.groupby("participant"):
        x, y = g["x"].values, g["y"].values
        valid = ~np.isnan(x) & ~np.isnan(y)
        dx, dy = np.diff(x), np.diff(y)
        sp = np.sqrt(dx ** 2 + dy ** 2) * hz
        sp = sp[~np.isnan(sp)]
        f = {
            "valid_ratio": valid.mean(),
            "x_mean": np.nanmean(x), "y_mean": np.nanmean(y),
            "x_std": np.nanstd(x), "y_std": np.nanstd(y),
            "center_dist_mean": np.nanmean(np.sqrt((x - 0.5) ** 2 + (y - 0.5) ** 2)),
            "speed_median": np.median(sp) if sp.size else np.nan,
            "speed_p90": np.percentile(sp, 90) if sp.size else np.nan,
            "speed_std": np.std(sp) if sp.size else np.nan,
        }
        if "is_fix" in g:
            fx, sc, bl = g["is_fix"].values > 0, g["is_sac"].values > 0, g["is_blink"].values > 0
            fr, sr, br = _runs(fx), _runs(sc), _runs(bl)
            dur_s = len(g) / hz
            f.update({
                "fix_ratio": fx.mean(), "sac_ratio": sc.mean(), "blink_ratio": bl.mean(),
                "fix_dur_mean_ms": fr.mean() / hz * 1000 if fr.size else np.nan,
                "fix_dur_median_ms": np.median(fr) / hz * 1000 if fr.size else np.nan,
                "fix_rate_hz": fr.size / dur_s, "sac_rate_hz": sr.size / dur_s,
                "blink_rate_hz": br.size / dur_s,
                "sac_dur_mean_ms": sr.mean() / hz * 1000 if sr.size else np.nan,
            })
        if "pupil" in g:
            f.update({"pupil_mean": np.nanmean(g["pupil"]), "pupil_std": np.nanstd(g["pupil"])})
        feats[pid] = f
    return pd.DataFrame.from_dict(feats, orient="index")


def protocol_probe(df):
    """Recording-protocol variables. If these predict the label, groups were recorded differently."""
    g = df.groupby("participant")
    return pd.DataFrame({"n_files": g["file"].nunique(), "n_samples": g.size()})


SEQ_CHANNELS = ["x", "y", "dx", "dy", "speed", "valid", "pupil_z", "is_fix", "is_sac", "is_blink"]


def build_windows(df, win=180, stride=90):
    """Per-participant windows (C, win). NaNs -> 0 with a validity channel. Pupil is z-scored per file
    (label-agnostic). Returns dict participant -> array (n_windows, C, win)."""
    df = df.copy()
    if "pupil" in df:
        df["pupil_z"] = df.groupby("file")["pupil"].transform(lambda s: (s - s.mean()) / (s.std() + 1e-6))
    else:
        df["pupil_z"] = 0.0
    for c in ("is_fix", "is_sac", "is_blink"):
        if c not in df:
            df[c] = 0.0
    out = {}
    for (pid, _), g in df.groupby(["participant", "file"], sort=False):
        x, y = g["x"].values.astype(np.float32), g["y"].values.astype(np.float32)
        valid = (~np.isnan(x) & ~np.isnan(y)).astype(np.float32)
        dx = np.diff(x, prepend=x[:1]); dy = np.diff(y, prepend=y[:1])
        speed = np.sqrt(dx ** 2 + dy ** 2)
        arr = np.stack([x, y, dx, dy, speed, valid, g["pupil_z"].values.astype(np.float32),
                        g["is_fix"].values, g["is_sac"].values, g["is_blink"].values]).astype(np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        arr[2:5] = np.clip(arr[2:5], -1, 1)
        if arr.shape[1] < win:
            continue
        starts = range(0, arr.shape[1] - win + 1, stride)
        w = np.stack([arr[:, s:s + win] for s in starts])
        out.setdefault(pid, []).append(w)
    return {p: np.concatenate(v) for p, v in out.items()}
