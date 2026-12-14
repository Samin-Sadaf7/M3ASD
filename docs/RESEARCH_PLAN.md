# M3-ASD, revised: what changed from the "Council" blueprint, and why

## 1. Verdict on the original blueprint

The engineering ambition is good. The data design would not survive peer review, and parts of it break your own rule of never generating data.

| # | Original idea | Problem | Fix in this version |
|---|---|---|---|
| 1 | "Stratified proxy alignment": pair a video subject with an unrelated tabular subject of the same age/sex/label to make "synthetic subjects" | These are fabricated people. Both halves share the label by construction, so any "fusion gain" is just the label agreeing with itself. Calling it population screening doesn't fix that, because the model is still evaluated per fake subject. | Fuse modalities only where they were measured **on the same person**: ABIDE (fMRI + phenotype) and Cilia 2022 (gaze + demographics). |
| 2 | LLM-generated clinical notes conditioned on AQ-10, AU stats and DSM-5 text | Generated data (against your rule). The note is written from label-correlated inputs, so the text encoder reads the label back. DSM-5 text is APA-copyrighted. | Removed. The "clinical prompt" idea now uses **measured phenotype** to make prompt tokens (PPA-Net). |
| 3 | UCI AQ-10 screening data as the tabular modality | The class label comes from a cut-off on the same ten AQ items, so 95 to 100% accuracy is circular. A 2026 preprint tests exactly this ("Hidden Circularity in AQ-10 Autism Screening Datasets"). | Dropped as a predictive modality. It is still usable as a teaching example of leakage. |
| 4 | "AV-ASD (ICCV 2023 Workshop, GitHub avi-society/AV-ASD), ~200 subjects, ASD/TD labels" | Wrong citation. AV-ASD is Deng et al., *IEEE Trans. Multimedia* 27 (2025), repo `ShijianDeng/AV-ASD`. It has 928 clips from 569 YouTube/Facebook videos labelled with **10 behaviour categories**, not subject-level ASD vs TD. Videos must be scraped and some are gone. | Not used for diagnosis. It is a good fit for a separate behaviour-recognition paper. |
| 5 | SSBD as a backup | Self-stimulatory behaviour clips of autistic children only, with no TD controls, and YouTube links decay. | Not used for ASD vs TD. |
| 6 | Llama-3-70B teacher via the Groq free tier | Sends health-derived data to a third-party API, rate limits make it non-reproducible, and the teacher's "reasoning traces" aren't validated. | Teacher = strong linear model on all 19,900 edges, **cross-fitted** so its soft labels are out-of-sample. Student = 1,000-edge MLP. Fully local. |
| 7 | "< 200 ms on Raspberry Pi 4", "< 500 MB" | Asserted, not measured. Ignores fMRI preprocessing cost. | Latency is **measured** on the Colab CPU and reported with that caveat. |
| 8 | ABIDE phenotype used freely | ADOS/ADI/SRS exist mostly for ASD (leak). FIQ and head motion differ by group. Site effects are huge. | Leaky columns blocked in code. FIQ is off by default. **Confound probes** (site-only, motion-only, protocol-only) are reported. Leave-one-site-out is a headline protocol. |

## 2. Revised research question

> *When autism-related signal is measured on the same individuals in two modalities, how much of it survives (a) removal of nuisance shortcuts, (b) transfer to unseen acquisition sites, and (c) compression to a deployable model? Does conditioning a connectome transformer on phenotype prompts help beyond late fusion?*

The honest framing doubles as the contribution. A lot of published ASD-ML work reports inflated numbers from leakage, site mixing or circular labels. A paper that shows *exactly* how much signal is left under strict protocols, with released code, is publishable and useful.

## 3. Contributions (what is actually new)

1. **PPA-Net (Phenotype-Prompted Attention).** ROI connectivity profiles are tokens. Age/sex are encoded into *k* prompt tokens that every ROI token attends to, plus a learned gate and a gradient-reversal site adversary. Ablations: no prompts (late gated fusion), no site adversary, connectome only.
2. **Leakage-audited benchmark protocol** for ABIDE + eye-tracking: confound probes, leave-one-site-out, subject-level bootstrap CIs, calibration (ECE), subgroup (sex, age band) metrics.
3. **Cross-fitted distillation** from a 19,900-feature teacher to a 1,000-edge student, with measured size and latency.
4. **Participant-level gaze modelling** (hand-crafted features + 1D-CNN with demographic FiLM), split strictly by child.

## 4. Hypotheses and the result that would refute each

| H | Claim | Refuted if |
|---|---|---|
| H1 | Connectome carries ASD signal beyond confounds | LOSO AUC of `lr_edges` / `ppa_full` is not above `probe_motion` and `pheno_only` by a margin outside the CIs |
| H2 | Phenotype prompts help | `ppa_full` − `ppa_no_prompt` ≤ 0 in a seed-paired test (≥5 seeds) |
| H3 | Site adversary helps under LOSO | `ppa_full` ≤ `ppa_no_grl` in LOSO (add `ppa_no_grl` to `loso_variants`) |
| H4 | Distillation preserves accuracy | `student_kd` is not better than `student_ce`, or falls clearly below the teacher |
| H5 | Gaze discriminates ASD vs TD | `gaze_feat_rf` / `gaze_cnn_film` CIs overlap `demo_only` and `probe_protocol` |

Negative results on H2 to H4 are still reportable: the protocol is the contribution.

## 5. Next upgrades (in priority order)

1. Run `QUICK = False` with `n_seeds = 5`. Add DeLong tests (paired) for H2 to H4.
2. Swap `connectivity = "tangent"` (fitted per fold), a known strong choice for ABIDE (Dadi et al., 2019).
3. ComBat harmonisation fitted on training sites only (`neuroHarmonize`), compared against the GRL adversary.
4. Map CC200 indices to anatomy/networks and test whether top ROIs agree across folds (stability, not just importance).
5. External validation: ABIDE II (needs a free NITRC account) as a true held-out cohort.
6. Eye-tracking: per-stimulus features (social vs non-social scenes), and the Saliency4ASD / Duan et al. 2019 dataset (14 ASD, 14 TD) as an external test.

## 6. Timeline (14 weeks, solo, free compute)

| Weeks | Work |
|---|---|
| 1 | Run notebook in QUICK mode; confirm eye-tracking column mapping; read the confound table |
| 2–3 | Full runs (5 seeds), tangent vs correlation, write the probe/confound section |
| 4–6 | ComBat vs GRL; ablations with paired tests; ABIDE II external test |
| 7–8 | Eye-tracking per-stimulus features; Duan 2019 external test |
| 9–10 | Explainability stability, subgroup analysis, calibration |
| 11–12 | Write paper; release code + exact splits (no data redistribution, only download scripts) |
| 13–14 | Internal review, submit (IEEE JBHI, CMPB, or a MICCAI / ML4H workshop) |

## 7. Ethics

* Screening support only: never "diagnosis".
* No raw data is redistributed. Users download from the original hosts and accept their terms (ABIDE: data usage agreement on FCP-INDI; Cilia 2022: figshare licence).
* Report subgroup metrics. ABIDE is ~85% male, so female results have wide CIs.
* Check with your institution whether secondary analysis of public de-identified data needs an IRB exemption.

## 8. References (datasets and methods used)

* Di Martino A. et al. (2014). The autism brain imaging data exchange: towards a large-scale evaluation of the intrinsic brain architecture in autism. *Molecular Psychiatry* 19, 659–667.
* Craddock C. et al. (2013). The Neuro Bureau Preprocessing Initiative: open sharing of preprocessed neuroimaging data and derivatives. *Frontiers in Neuroinformatics* (conference abstract). Data: http://preprocessed-connectomes-project.org/abide/
* Cilia F., Carette R., Elbattah M., Guérin J.-L., Dequen G. (2022). Eye-Tracking Dataset to Support the Research on Autism Spectrum Disorder. *Proc. IJCAI–ECAI Workshop on Scarce Data in AI for Healthcare (SDAIH)*, 59–64. doi:10.5220/0011540900003523. Data: https://figshare.com/articles/dataset/20113592
* Carette R. et al. (2019). Learning to predict autism spectrum disorder based on the visual patterns of eye-tracking scanpaths. *HEALTHINF 2019*.
* Deng S. et al. (2025). Hear Me, See Me, Understand Me: Audio-Visual Autism Behavior Recognition. *IEEE Trans. Multimedia* 27, 2335–2346. doi:10.1109/TMM.2024.3521838
* Thabtah F. (2017). Autism Screening Adult [Dataset]. UCI ML Repository. doi:10.24432/C5F019
* Duan H. et al. (2019). A Dataset of Eye Movements for the Children with Autism Spectrum Disorder. *ACM MMSys'19*. Zenodo 2647418.
* Abraham A. et al. (2017). Deriving reproducible biomarkers from multi-site resting-state data: an autism-based example. *NeuroImage* 147, 736–745.
* Heinsfeld A. S. et al. (2018). Identification of autism spectrum disorder using deep learning and the ABIDE dataset. *NeuroImage: Clinical* 17, 16–23.
* Dadi K. et al. (2019). Benchmarking functional connectome-based predictive models for resting-state fMRI. *NeuroImage* 192, 115–134.
* Ganin Y., Lempitsky V. (2015). Unsupervised domain adaptation by backpropagation. *ICML*.
* Hinton G., Vinyals O., Dean J. (2015). Distilling the knowledge in a neural network. *arXiv:1503.02531*.
