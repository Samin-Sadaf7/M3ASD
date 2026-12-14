"""Central configuration. Edit values here or override fields in the notebook."""
from dataclasses import dataclass, field, asdict
import json, os


@dataclass
class Config:
    # ---------------- paths ----------------
    data_dir: str = "/content/data"
    out_dir: str = "/content/results"
    seed: int = 42
    n_seeds: int = 3                     # repeats with different seeds (NN init + k-fold shuffles)
    device: str = "auto"                 # "auto" | "cuda" | "cpu"

    # ---------------- Track A: ABIDE I (rs-fMRI connectome + phenotype) ----------------
    abide_pipeline: str = "cpac"         # cpac | css | dparsf | niak
    abide_atlas: str = "rois_cc200"      # rois_cc200 | rois_aal | rois_ho | rois_cc400 ...
    abide_bandpass: bool = True
    abide_gsr: bool = False
    abide_quality_checked: bool = True
    abide_n_subjects: int | None = None  # None = all subjects passing QC
    min_timepoints: int = 50
    connectivity: str = "correlation"    # "correlation" (Fisher-z) | "tangent" (fit per training fold)
    use_fiq: bool = False                # FIQ is a known group-level confound; off by default
    site_norm: str = "none"              # "none" | "within_site_z" (unsupervised, transductive per site)
    protocols: tuple = ("kfold", "loso") # 10-fold stratified CV and leave-one-site-out
    n_folds: int = 10
    abide_variants: tuple = ("ppa_full", "ppa_no_prompt", "ppa_no_grl", "connectome_only")
    loso_variants: tuple = ("ppa_full", "connectome_only")
    lr_C_grid: tuple = (0.001, 0.01, 0.1)

    # ---------------- neural model (PPA-Net) ----------------
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    n_prompts: int = 4
    dropout: float = 0.3
    lr: float = 5e-4
    weight_decay: float = 1e-2
    epochs: int = 80
    batch_size: int = 64
    patience: int = 15
    val_frac: float = 0.15
    grl_lambda: float = 0.1

    # ---------------- distillation (teacher -> compact student) ----------------
    kd_alpha: float = 0.7
    kd_T: float = 2.0
    student_top_k: int = 1000
    student_hidden: int = 64

    # ---------------- Track B: eye-tracking (Cilia et al., 2022) ----------------
    et_url: str = "https://figshare.com/ndownloader/articles/20113592"
    et_kaggle_slug: str = "amirjdai/eye-tracking-autism"   # mirror; fallback only
    et_window: int = 180                 # 3 s at 60 Hz
    et_stride: int = 90
    et_max_windows: int = 150            # per participant per training epoch pool
    et_folds: int = 5
    et_repeats: int = 5
    et_epochs: int = 40

    # ---------------- misc ----------------
    n_bootstrap: int = 1000
    quick: bool = False                  # fast smoke run

    def apply_quick(self):
        """Cheaper settings so the whole notebook finishes fast (for checking the pipeline)."""
        self.n_seeds = 1
        self.n_folds = 5
        self.epochs = 30
        self.patience = 8
        self.et_repeats = 1
        self.et_epochs = 15
        self.n_bootstrap = 200
        self.abide_variants = ("ppa_full", "connectome_only")
        self.loso_variants = ("ppa_full",)
        return self

    def save(self, path=None):
        path = path or os.path.join(self.out_dir, "config.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2, default=str)
        return path
