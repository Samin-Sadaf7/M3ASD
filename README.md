# M3-ASD (revised)

Leakage-audited multimodal autism screening research on **real public data only**, runnable on free Google Colab.

> Research decision-support only. Not a diagnostic device.

## Quick start (Colab)
1. Upload `M3ASD_Colab.ipynb` to Colab (File > Upload notebook).
2. Runtime > Change runtime type > **T4 GPU**.
3. Run all. Leave `QUICK = True` for the first pass, then set `QUICK = False` for full runs.
4. Optional: set `USE_DRIVE = True` so downloads and results survive a disconnect.

The notebook writes the `m3asd/` package itself, so no GitHub clone is needed. The same code is in this folder.

## Data (downloaded by the notebook, never generated)
| Track | Dataset | How it is fetched |
|---|---|---|
| A | ABIDE I, Preprocessed Connectomes Project (C-PAC, band-pass, no GSR, CC200 ROI time series), QC-passed subjects | `nilearn.datasets.fetch_abide_pcp` from the public FCP-INDI bucket |
| B | Cilia et al. 2022 eye-tracking dataset (59 children, SMI RED-m 60 Hz) | figshare article 20113592; Kaggle mirror `amirjdai/eye-tracking-autism` as fallback |

Cite both datasets in any write-up (full references in `docs/RESEARCH_PLAN.md`).

## Layout
```
M3ASD_Colab.ipynb        end-to-end notebook
m3asd/
  config.py              all settings (QUICK mode included)
  data_abide.py          ABIDE download, Fisher-z / tangent connectomes, leakage-safe phenotype
  data_eyetrack.py       figshare download, column matching, cleaning, features, windows
  models.py              PPA-Net, StudentMLP, GazeNet (FiLM), KD loss, gradient reversal
  train.py               trainer: early stopping, site-adversarial loss, distillation
  experiments_abide.py   10-fold CV + leave-one-site-out, baselines, probes, ablations, KD
  experiments_eyetrack.py participant-level repeated CV
  report.py              figures, CPU/ONNX benchmark
  utils.py               metrics (AUC, balanced acc, sens/spec, ECE), bootstrap CIs, subgroups
docs/RESEARCH_PLAN.md    critique of the original blueprint + revised plan + references
```

## Outputs (`results/`)
Per-subject out-of-fold predictions, summary tables with 95% CIs, per-site LOSO table, subgroup table, ROI importance, edge benchmark, ONNX student model, and all figures.

## Safeguards built into the code
* ADOS/ADI/SRS and other diagnosis-only instruments are never used as features. CARS in the eye-tracking data is likewise excluded.
* Train/test splits are by subject (Track A) and by child (Track B).
* Scalers, edge selection, tangent reference, C selection and teacher soft labels are all fit on training folds only.
* Confound probes (site, head motion, recording protocol) are reported next to the real models.
