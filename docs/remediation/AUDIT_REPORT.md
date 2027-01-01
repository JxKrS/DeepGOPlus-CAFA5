# Forensic Scientific & Provenance Audit Report — `DeepGOPlus-CAFA5`

- **Repository Audited:** `/home/luumi/projects/DeepGOPlus-CAFA5` (Git `HEAD` commit `33bf23f`, plus untracked `thesis_paper/` and `tier3_controls/valid_preds_fp16_*.npz`)
- **Thesis Directory Audited (`THESIS_PAPER_DIR`):** [thesis_paper/](file:///home/luumi/projects/DeepGOPlus-CAFA5/thesis_paper) (4 physical Markdown files spanning Chapters 1–6 & Appendices A–B, plus [generate_thesis_figures.py](file:///home/luumi/projects/DeepGOPlus-CAFA5/thesis_paper/generate_thesis_figures.py) and [build_thesis_docx.py](file:///home/luumi/projects/DeepGOPlus-CAFA5/thesis_paper/build_thesis_docx.py))
- **Isolated Audit Scratch & Evidence Directory (`ISOLATED_TMP_DIR`):** `/tmp/audit_eval_run`
- **Audit Execution Mode:** Strictly read-only repository forensics + isolated Tier 1 CPU metric re-verification (`CUDA_VISIBLE_DEVICES=""`, `PYTHONDONTWRITEBYTECODE=1`)

---

## 1. Executive Verdict & Risk Summary

- **Overall Scientific Validity Status:** `FAIL_CRITICAL_DEFECTS` — Assigned strictly per Priority 1 Rule 4 because $\ge 1$ `CRITICAL` defect was verified on primary ground truth: (1) direct held-out test-set (`data/test_data.pkl`, 100% overlap) leakage during `SemLap50` hyperparameter selection ($\gamma = 0.85, \lambda_{\text{lap}} = 50.0$), and (2) train–validation split and DIAMOND homology database boundary leakage (`544` exact-duplicate sequences across `560` validation proteins shared with the 90% training split, plus `1,693` validation-split targets included in the test-time DIAMOND database `data/train_data.dmnd` in direct contradiction to Chapter 4).

- **Finding Counts by Severity:**
  - `CRITICAL`: **2** (`CRIT-01`, `CRIT-02`)
  - `HIGH`: **4** (`HIGH-01`, `HIGH-02`, `HIGH-03`, `HIGH-04`)
  - `MEDIUM`: **4** (`MED-01`, `MED-02`, `MED-03`, `MED-04`)
  - `LOW`: **3** (`LOW-01`, `LOW-02`, `LOW-03`)
  - **Separate Count of `UNVERIFIABLE_*` Claims:**
    - **Headline Test Benchmark Metrics (Tables 5.1–5.6 & Appendix A):** **`0`** `UNVERIFIABLE_*` (`466 / 466` numerical cells across Tables 3.1, 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, A.1, and B.2 verified within exact rounding tolerance from raw artifacts and Tier 1 CPU re-computation).
    - **Pre-Training Hyperparameter Ablation Claims (Table 4.4 & Section 4.2 Stage 2 Prose):** **`18`** `UNVERIFIABLE_MISSING_ARTIFACT` cells/claims (`14` numeric cells/ranges in Table 4.4 + `4` Stage 2 pilot numbers in `chapter3_methodology_and_setup.md:199-210`) whose scripts (`probe_heads5b.py`, `pilot_e2e.py`), frozen feature cache (`/tmp/probe_cache_10k.npz`), checkpoints, and raw logs do not exist anywhere in the repository.

- **Top Thesis-Impacting Risks:**
  1. **Axis A — Held-Out Test-Set Leakage in `SemLap50` Design (`CRIT-01`):** Both core `SemLap50` hyperparameters ($\gamma = 0.85$ and $\lambda_{\text{lap}} = 50.0$) were screened and selected using metrics evaluated directly on `data/test_data.pkl` (`1,673` proteins, 100% identical to the final benchmark test set). In Stage 1 (`Table 4.4`), $\gamma \in \{0, 0.5\}$ lacked logged validation BCE and were rejected based on `Diag. Test MF Fmax`, while $\lambda_{\text{lap}} = 50.0$ overrode $\lambda_{\text{lap}} = 40.0$ (which had strictly better 3k-validation BCE across all 3 semantic embeddings) specifically to capture higher test-set `Class AUROC` and `Rare AUROC`.
  2. **Axis A & B — Train–Validation Exact-Sequence Overlap & False 90%-Split DIAMOND DB Claim (`CRIT-02`):** Random 90/10 row splitting in `deepgoplus.py:379-390` and `prepare_valid.py:29-37` left **`544` identical amino acid sequences (`560 / 14,225` validation proteins, `3.94%`)** in both 90% training (`data/train_part.pkl`) and 10% validation (`data/valid_data.pkl`), producing `555` exact-duplicate validation DIAMOND queries during $\alpha_o$ tuning. Furthermore, contradicting `chapter3_methodology_and_setup.md:147` and `Table 4.1` (which claim the DIAMOND database was built strictly from the 90% training split), test-time DIAMOND (`data/train_data.dmnd` $\to$ `data/test_diamond.res` + `evaluate_deepgoplus.py:23,60`) includes all `14,225` validation proteins (`142,246` total), hitting **`1,693` validation targets across `1,054 / 1,541` (`68.4%`) homology-matched test queries** and giving `DIAMOND-Only` (`MF Fmax = 0.619`) `+11.1%` more annotated reference proteins than any 90%-trained CNN model.
  3. **Axis A & B — Uncontrolled Cross-Phase Training Confounders & Contradicted `patience = 4` / Bias-"Alone" Claims (`HIGH-01`):** Primary Tables 5.1–5.4 compare local RTX 4060 runs (`Dense Baseline` and 5 `Subspace` heads: `TF 2.15.1`, `float32`, `batch_size=16` = `8,002` Adam steps/epoch at `lr=3e-4`, `patience=6`, static unshuffled 16-protein batch slices) against Colab Pro runs (`Dense+Prior` and 4 `SemLap50` heads: `TF 2.21.0`, `mixed_float16`, `batch_size=64` = `2,001` steps/epoch at unscaled `lr=3e-4`, `patience=4`, per-epoch sample permutation, split across L4 and A100 GPUs). This contradicts `chapter3:5,184` (`patience = 4` claimed for all models) and confounds the thesis's causal claim (`chapter5:41,99`, `chapter6:217`) that prior-logit bias initialization *"alone"* explains `Dense+Prior` vs. `Dense (Baseline)` differences (where `Dense (Baseline)` actually beats `Dense+Prior` and every `SemLap50` model on CNN-only MF $F_{\max}$ `0.433`, Hybrid BP $F_{\max}$ `0.406`, Macro AUPR `0.1759`, and Rare AUPR `0.1886`).
  4. **Axis B — Missing Ablation/Supplementary Scripts (`HIGH-02`), Hardcoded Figure Arrays + Missing Figure PNGs (`HIGH-03`), and Broken Default `.docx` Build Script (`HIGH-04`):** Stage 1/2 ablation artifacts (`Table 4.4`) and scripts generating `Tables 5.4–5.6` & paired bootstraps are absent from the repository (contradicting `Appendix B`, `chapter5:265`); `generate_thesis_figures.py` hardcodes literal Python metric lists (contradicting figure captions claiming dynamic CSV loading) and none of the 5 `figures/*.png` files exist on disk; and `build_thesis_docx.py` lacks `Draft thesis.docx`, silently substitutes italic warning text for missing PNGs, and under default CLI flags (`--update-abstract` omitted) compiles `# ABSTRACT` into the main body as `Chapter 1`, shifting Chapters 1–6 to Chapters 2–7.
  5. **Axis A — Non-Standard CAFA5 Ontology Closure, Metric Definitions & Rare-Term Binning Drift (`MED-01`–`MED-04`):** Primary training and scoring traverse regulatory GO edges (`with_rels=True`, inflating BP $F_{\max}$ by `+0.016` to `+0.023`), evaluate unweighted $F_{\max}$ and dynamic training-pool $\log_2$ IC rather than official CAFA5 IA-weighted $F_{\max}$ (`data/cafa5_eval/IA_t0.tsv`), truncate protein-centric AUPR at threshold `t=0.01`, include the 3 trivial GO root nodes in `Class_AUC_All(1,148)` while excluding them in per-subontology AUROC (`1,145` terms), and define `Rare < 100` (`27` terms) on the `142,246` train+val pool rather than the actual 90% training split (`30` terms with $n_i < 100$, where `Cooc Subspace` `0.8108` surpasses primary unmasked `Anc2Vec SemLap50` `0.8083`, contradicting Figure 5.3b's `$n_i < 100$` axis label).

---

## 2. Discovered Environment, Pipeline Triage & Artifact Inventory

### 2.1 Local Runtime, External Binaries & Colab Pre-Flight Status
- **WSL2 Repository Path:** `/home/luumi/projects/DeepGOPlus-CAFA5`
- **Conda Environment (`deepgoplus-cafa5`) Python Binary:** `/home/luumi/miniconda3/envs/deepgoplus-cafa5/bin/python` (`Python 3.10.22 [GCC 14.3.0]`)
- **Installed Key Libraries (`deepgoplus-cafa5`):** `tensorflow==2.15.1`, `keras==2.15.0`, `numpy==1.23.5`, `pandas==1.5.3`, `scipy==1.15.3`, `scikit-learn==1.7.2`, `h5py==3.16.0`, `matplotlib==3.10.9`. Not installed in `deepgoplus-cafa5`: `torch`, `transformers`, `tf_keras`, `cafaeval` / `cafa-evaluator`, `python-docx`, `lxml` (the temporary `textembed` PyTorch environment created by `overnight.sh` is no longer present under `/home/luumi/miniconda3/envs/`).
- **External Binaries:**
  - `diamond`: `/home/luumi/miniconda3/envs/deepgoplus-cafa5/bin/diamond` (`diamond version 2.1.11`)
  - `pandoc` (WSL2 Linux): `NOT_FOUND`
  - `pandoc.exe` (Windows 11 host on `PATH`): `/mnt/c/Users/lmc/AppData/Local/Pandoc/pandoc.exe` (`pandoc 3.14`)
- **Colab Offload Pre-Flight Status:** **`COLAB_UNCONFIGURED`** — `/home/luumi/.local/bin/colab` (`Version: 0.8.0`) is installed, no Colab MCP Server is registered, `/home/luumi/.colab-cli-oauth-config.json` is absent, and non-interactive `colab sessions` / `colab usage` blocks on stdin prompting `Please enter password for encrypted keyring:` (timing out after 15 s). Because all 14 neural variants already possess saved test prediction files (`data/predictions*.pkl` and `tier3_controls/predictions_*.pkl`) and `.h5` checkpoints on disk, 100% of test benchmark metrics were verified locally via Tier 1 CPU re-evaluation.

### 2.2 Implemented Active Pipeline Architecture (Verified Against Source Code)
1. **Data Ingestion & Vocabulary ([cafa5_to_pandas.py](file:///home/luumi/projects/DeepGOPlus-CAFA5/cafa5_to_pandas.py), [deepgoplus_data.py](file:///home/luumi/projects/DeepGOPlus-CAFA5/deepgoplus_data.py), [prepare_valid.py](file:///home/luumi/projects/DeepGOPlus-CAFA5/prepare_valid.py)):** Parses Kaggle CAFA5 `train_sequences.fasta` + `train_terms.tsv` (`142,246` proteins), propagates annotations upward across all 5 basic relations in `data/go.obo` (`with_rels=True` in [utils.py](file:///home/luumi/projects/DeepGOPlus-CAFA5/utils.py#L107-L110)), retains `6,748` sorted GO terms with $\ge 50$ positives in the `142,246` pool (`855` MF, `5,194` BP, `699` CC, including all 3 roots), filters Zenodo `eval_terms_no_knowledge_2025_03.tsv` (`1,717` proteins) against `train_data.pkl` by ID (`13`) and exact sequence (`44`) to form `data/test_data.pkl` (`1,673` proteins), and splits `train_data.pkl` 90/10 (`np.random.seed(0)`) into `train_part.pkl` (`128,021`) and `valid_data.pkl` (`14,225`).
2. **200-d GO Term Representations ([anc2vec_embed.py](file:///home/luumi/projects/DeepGOPlus-CAFA5/anc2vec_embed.py), [text_embed.py](file:///home/luumi/projects/DeepGOPlus-CAFA5/text_embed.py), [cooc_embed.py](file:///home/luumi/projects/DeepGOPlus-CAFA5/cooc_embed.py)):**
   - *Strategy 1 (`Anc2Vec`):* 3-head softmax autoencoder over `43,245` non-root GO terms in `data/go.obo` (`43,248` vocab; 3 roots excluded as inputs, remaining untrained near-origin vectors of norm `0.094–0.097`), aligned to `(6748, 200)` in `data/label_emb_anc2vec.npz` (plus matched-scale $\mathcal{N}(0, \sigma_{\text{anc}}^2)$ seed-0 `data/label_emb_random.npz` and row-permuted seed-0 `data/tier3_controls/label_emb_anc2vec_shuffled_seed0.npz`).
   - *Strategy 2 (`PubMedBERT Text`):* Frozen `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext` mean-pooled `768`-d encodings of `def` (fallback `name`) across `43,248` live terms (`data/text_raw.npz`), projected via full-SVD `PCA(200, random_state=0)` (`93.74%` variance explained) to `(6748, 200)` in `data/label_emb_text.npz`.
   - *Strategy 3 (`PPMI-SVD Cooc`):* Propagated binary co-annotation matrix strictly from `data/train_part.pkl` (`128,021` proteins), zero-diagonal PPMI, factorized via `randomized_svd(200, n_iter=7, random_state=0)` ($E = U \Sigma^{0.5}$, `83.18%` squared Frobenius energy) to `(6748, 200)` in `data/label_emb_cooc.npz`.
3. **1D-CNN Backbone & Output Heads ([deepgoplus.py](file:///home/luumi/projects/DeepGOPlus-CAFA5/deepgoplus.py), [label_emb_head.py](file:///home/luumi/projects/DeepGOPlus-CAFA5/label_emb_head.py)):** One-hot input `(2000, 21)` (channel `0` = unknown/padding via [aminoacids.py](file:///home/luumi/projects/DeepGOPlus-CAFA5/aminoacids.py#L33-L40)) $\to$ `16` parallel linear `Conv1D(512, k in 8..128 step 8)` + `MaxPooling1D` $\to$ `8,192`-d vector $\to$ one of three heads (`Dense`, rank-200 bilinear `LabelEmbeddingOutput`, or full-rank `SemanticLaplacianOutput` adding $\lambda_{\text{lap}} \cdot \text{mean}(\omega_i \|W_i - (S_{16}(E)W)_i\|_2^2)$ during `training=True` only).
4. **DIAMOND Blending & Scoring ([find_alphas.py](file:///home/luumi/projects/DeepGOPlus-CAFA5/find_alphas.py), [evaluate_deepgoplus.py](file:///home/luumi/projects/DeepGOPlus-CAFA5/evaluate_deepgoplus.py), [eval_class_auc.py](file:///home/luumi/projects/DeepGOPlus-CAFA5/eval_class_auc.py)):** Tunes $\alpha_o \in [0.45, 0.74]$ on a `2,000`-protein seed-0 validation subsample against `train_part.dmnd` (`valid_diamond.res`), then evaluates test CNN-only ($\alpha=0$), DIAMOND-only ($\alpha=1$), and Hybrid scores against `train_data.dmnd` (`test_diamond.res` + `train_data.pkl`) across 100 thresholds (`0.01..1.00`), alongside unpropagated per-class rank-AUROC over `1,148` test terms (`5 <= te_pos <= 1,668`).

### 2.3 Repository Triage & Cross-Contamination Summary
Full 720-entry classification is archived in `/tmp/audit_eval_run/pipeline_inventory.json` (`329` active pipeline files, `243` upstream/legacy/orphaned files, `7` AI-authored `.md` files under audit; zero active-to-legacy import contamination).

| Path / Artifact Group | Classification | Size | Format | Forensic Inspection Status |
| :--- | :--- | :---: | :---: | :--- |
| `aminoacids.py`, `utils.py`, `cafa5_to_pandas.py`, `deepgoplus_data.py`, `prepare_valid.py`, `diamond_data.py` | Active Thesis Pipeline | 1.1 KB–10.1 KB | Python | `STATIC_AUDITED` (0 legacy imports) |
| `anc2vec_embed.py`, `anc2vec_repo/anc2vec/train/onto.py`, `text_embed.py`, `cooc_embed.py` | Active Thesis Pipeline | 6.4 KB–14.7 KB | Python | `STATIC_AUDITED` (`onto.py` parser only; `anc2vec_repo/.../data/*` unused) |
| `deepgoplus.py`, `label_emb_head.py`, `predict_valid.py`, `find_alphas.py`, `evaluate_deepgoplus.py`, `collect_results.py`, `eval_class_auc.py` | Active Thesis Pipeline | 2.9 KB–18.1 KB | Python | `STATIC_AUDITED` (`runs/*/deepgoplus.py` historical diffs audited) |
| `thesis_paper/chapter{1,2,3,5}_*.md`, `generate_thesis_figures.py`, `build_thesis_docx.py` | Active Thesis Build / Untrusted Claims | 11.7 KB–97.4 KB | MD / Python | `STATIC_AUDITED` (4 `.md` files; `figures/*.png` & `Draft thesis.docx` missing) |
| `data/go.obo` & `data/cafa5_eval/go-basic.obo` | Active Ontology | 31.0 MB each | OBO text | `SHA256_IDENTICAL` (`0c0062efbb1b...`, release `2023-01-01`, `43,248` live terms) |
| `data/cafa5_eval/{IA_t0,toi_2025_03,eval_terms_*}.tsv` | CAFA5 Zenodo Reference | 434 KB–4.1 MB | TSV | `INSPECTED_READONLY` (`eval_terms_no_knowledge` used; `IA_t0.tsv` & `toi` unused by pipeline) |
| `data/{terms,swissprot,train_data,train_part,valid_data,test_data}.pkl` | Active Dataset Splits | 88 KB–143.5 MB | Pickle DF | `SAFE_UNPICKLED` (`pickletools.genops`: `builtins`/`numpy`/`pandas` only) |
| `data/{anc2vec_all,text_raw,label_emb_*}.npz`, `data/tier3_controls/label_emb_anc2vec_shuffled_seed0.npz` | Active GO Embeddings | 5.7 MB–170.3 MB | NumPy `.npz` | `NPZ_VERIFIED` (`0` NaN/Inf/zero rows; exact `6,748`-term ID match to `terms.pkl`) |
| `data/model*.h5` (11 files) & `tier3_controls/model_*.h5` (3 files) | Active Model Checkpoints | 58.9 MB–804.1 MB | Keras HDF5 | `H5PY_CONFIG_AND_WEIGHTS_VERIFIED` (16 `Conv1D` branches, `6,748` outputs, `0` NaN/Inf) |
| `data/predictions*.pkl` (11 files) & `tier3_controls/predictions_*.pkl` (3 files) | Active Test Predictions | 91.8 MB each | Pickle DF | `SAFE_UNPICKLED` + `TIER1_CPU_REVERIFIED` (`(1673, 6748)` `float32`, `0` NaN/Inf) |
| `data/valid_predictions*.pkl` (6 files) & `{data,tier3_controls}/valid_preds_fp16_*.npz` (8 files) | Active Val Predictions | 171.6 MB–399.4 MB | `.pkl` / `.npz` | `NPZ_AND_LOG_VERIFIED` (`(14225, 6748)`, `0` NaN/Inf) |
| `data/{train_data,train_part,valid_data,test_data}.fa`, `*.dmnd`, `valid_diamond.res`, `test_diamond.res` | Active DIAMOND Artifacts | 455 KB–82.3 MB | FASTA / TSV | `FORENSIC_AUDITED` (`0` self-hits; `1,693` val targets found in `test_diamond.res`) |
| `metadata/alphas_*.json` (14 files) & `tier3_controls/alphas_*.json` (3 files) | Active Blend Weights | 46–48 B each | JSON | `VERIFIED_EXACT` against Appendix A Table A.1 |
| `results_cafa5/{comparison,class_auc_comparison}.csv` & `results_cafa5/*.txt` (72 files) | Active Saved Metrics | 129 B–1.9 KB | CSV / TXT | `TIER1_CPU_REVERIFIED` (`0.000000` max discrepancy) |
| `audit_results_for_thesis.md`, `tier3_colab_results_for_thesis.md`, `Claude-DeepGOPlus pipeline-20261118-2353.md` | Leftover AI Repo Docs | 12.7 KB–522.6 KB | Markdown | `RECONCILED_AGAINST_GROUND_TRUTH` (see Sections 4 & 5) |
| `cafa3_*.py`, `cafa6_*.py`, `deepgoplus/` pkg, `evaluate_{cafa3,deepgo,naive,...}.py`, `backup_before_*/`, `pilot/`, `overnight/`, `count_output.txt`, `results.tsv`, `data/anc2vec_test.npz` | Upstream / Legacy / Orphaned | 25 B–36.3 MB | Mixed | `ISOLATED_UNUSED` (`count_output.txt` referenced only as optional CLI flag in `build_thesis_docx.py:2259`) |

---

## 3. Cross-Variant Experimental Fairness Matrix

| Variant / Strategy | Matches Active Code | Shared Splits Verified | Shared `go.obo` & IA/IC Verified | Shared GO Vocab & ID-Aligned | No Leakage (Split / DIAMOND / Rep) | Same Eval Script & Metric Variant | Active Gradients / Non-Stub Execution | Artifact Provenance Verified |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DeepGOPlus Dense (Baseline)** | **PARTIAL** (trained via legacy `runs/20261027_074753/deepgoplus.py`: `bs=16`, `float32`, `patience=6`, unseeded, static batch slices) | **YES** (`128,021` / `14,225` / `1,673`, seed 0) | **YES** (`go.obo` `2023-01-01`; dynamic 142k-pool $\log_2$ IC; `IA_t0.tsv` unused) | **YES** (`6,748` sorted IDs) | **FAIL (Train–Val):** `544` exact-dup seqs (`560` val prots) in train/val; `0` test overlap | **YES** (`evaluate_deepgoplus.py` & `eval_class_auc.py`) | **YES** (`66,992,732` params, Keras `2.15.0`) | **YES** (`data/model.h5`, `data/predictions.pkl`) |
| **DeepGOPlus Dense+Prior (Matched)** | **YES** (`deepgoplus.py`: Colab L4, `FP16`, `bs=64`, `patience=4`, `seed=1`, prior bias) | **YES** | **YES** | **YES** | **FAIL (Train–Val):** `544` exact-dup train/val seqs; prior logits use 90% train only | **YES** | **YES** (`66,992,732` params, Keras `2.21.0`) | **YES** (`data/model_dense_prior.h5`, `data/predictions_dense_prior.pkl`) |
| **Anc2Vec Subspace (Unnorm, Zero Bias v0)** | **PARTIAL** (local `float32`, `bs=16`, `patience=6`, `seed=1`, unnormalized *E*, zero bias) | **YES** | **YES** | **YES** | **FAIL (Train–Val):** `544` exact-dup train/val seqs; `E_anc2vec` uses `go.obo` only | **PARTIAL** (Tables 5.1–5.2 only; excluded from `eval_class_auc.py`) | **YES** (`1,645,148` trainable + `1,349,600` frozen head params) | **YES** (`data/model_anc2vec.h5`, `data/predictions_anc2vec.pkl`) |
| **Random Subspace (rank ≤ 200, local)** | **PARTIAL** (local `float32`, `bs=16`, `patience=6`, `seed=1`, unit-norm *E*, prior bias) | **YES** | **YES** | **YES** | **FAIL (Train–Val):** `544` exact-dup train/val seqs; Gaussian control label-free | **YES** | **YES** (`LabelEmbeddingOutput`, Keras `2.15.0`) | **YES** (`data/model_random_norm_prior.h5`, `data/predictions_random_norm_prior.pkl`) |
| **Anc2Vec Subspace (rank ≤ 200, local)** | **PARTIAL** (local `float32`, `bs=16`, `patience=6` [best ep 7/12], `seed=1`, unit-norm *E*, prior bias) | **YES** | **YES** | **YES** | **FAIL (Train–Val):** `544` exact-dup train/val seqs; `E_anc2vec` label-free | **YES** | **YES** (`LabelEmbeddingOutput`, Keras `2.15.0`) | **YES** (`data/model_anc2vec_norm_prior.h5`, `data/predictions_anc2vec_norm_prior.pkl`) |
| **Text Subspace (rank ≤ 200, local)** | **PARTIAL** (local `float32`, `bs=16`, `patience=6`, `seed=1`, unit-norm *E*, prior bias) | **YES** | **YES** | **YES** | **FAIL (Train–Val):** `544` exact-dup train/val seqs; BiomedBERT+PCA fit on `43,248` OBO defs only | **YES** | **YES** (verified real BiomedBERT, not `stub`; `pca_explained=0.9374`) | **YES** (`data/model_text_norm_prior.h5`, `data/predictions_text_norm_prior.pkl`) |
| **Cooc Subspace (rank ≤ 200, local)** | **PARTIAL** (local `float32`, `bs=16`, `patience=6`, `seed=1`, unit-norm *E*, prior bias) | **YES** | **YES** | **YES** | **FAIL (Train–Val):** `544` exact-dup train/val seqs; PPMI-SVD built from 90% `train_part.pkl` only | **YES** | **YES** (`svd_energy=0.8318`, `0` zero rows) | **YES** (`data/model_cooc_norm_prior.h5`, `data/predictions_cooc_norm_prior.pkl`) |
| **Random SemLap50 (L4)** | **YES** (`deepgoplus.py`: Colab L4, `FP16`, `bs=64`, `patience=4`, `seed=1`, $\lambda_{\text{lap}}=50, K=16$) | **YES** | **YES** | **YES** | **FAIL (Test Hyperparam & Train–Val):** $\gamma=0.85, \lambda_{\text{lap}}=50$ selected using `test_data.pkl`; `544` train/val dup seqs | **YES** | **YES** (`SemanticLaplacianOutput`, `66,992,732` params) | **YES** (`data/model_random_lap50_prior.h5`, `data/predictions_random_lap50_prior.pkl`) |
| **Anc2Vec SemLap50 (A100)** | **PARTIAL** (`deepgoplus.py`: `FP16`, `bs=64`, `patience=4`, `seed=1`, trained on **Colab A100** vs L4 for peers; 3 roots unmasked) | **YES** | **YES** | **YES** | **FAIL (Test Hyperparam & Train–Val):** $\gamma=0.85, \lambda_{\text{lap}}=50$ selected using `test_data.pkl`; `544` train/val dup seqs | **YES** | **YES** (`SemanticLaplacianOutput`; 3 root vectors untrained `0.094–0.097`) | **YES** (`data/model_anc2vec_lap50_prior.h5`, `data/predictions_anc2vec_lap50_prior.pkl`) |
| **Text SemLap50 (L4)** | **YES** (`deepgoplus.py`: Colab L4, `FP16`, `bs=64`, `patience=4`, `seed=1`, $\lambda_{\text{lap}}=50, K=16$) | **YES** | **YES** | **YES** | **FAIL (Test Hyperparam & Train–Val):** $\gamma=0.85, \lambda_{\text{lap}}=50$ selected using `test_data.pkl`; `544` train/val dup seqs | **YES** | **YES** (`SemanticLaplacianOutput`, real BiomedBERT+PCA) | **YES** (`data/model_text_lap50_prior.h5`, `data/predictions_text_lap50_prior.pkl`) |
| **Cooc SemLap50 (L4)** | **YES** (`deepgoplus.py`: Colab L4, `FP16`, `bs=64`, `patience=4`, `seed=1`, $\lambda_{\text{lap}}=50, K=16$) | **YES** | **YES** | **YES** | **FAIL (Test Hyperparam & Train–Val):** $\gamma=0.85, \lambda_{\text{lap}}=50$ selected using `test_data.pkl`; `544` train/val dup seqs | **YES** | **YES** (`SemanticLaplacianOutput`, 90%-train PPMI-SVD) | **YES** (`data/model_cooc_lap50_prior.h5`, `data/predictions_cooc_lap50_prior.pkl`) |
| **Anc2Vec Subspace (L4, FP16, bs=64 control)** | **YES** (`deepgoplus.py`: Colab L4, `FP16`, `bs=64`, `patience=4`, `seed=1`, `--head-mode subspace`) | **YES** | **YES** | **YES** | **FAIL (Train–Val):** `544` exact-dup train/val seqs | **PARTIAL** (omitted from `collect_results.py` & `eval_class_auc.py`; verified via Tier 1 CPU) | **YES** (`LabelEmbeddingOutput`, `tf.cast(x, tf.float32)`) | **YES** (`tier3_controls/model_anc2vec_subspace_l4_fp16.h5`, `predictions_*.pkl`) |
| **Shuffled Anc2Vec SemLap50 (L4 control)** | **YES** (`deepgoplus.py`: Colab L4, `FP16`, `bs=64`, `patience=4`, `seed=1`, row-permuted *E*) | **YES** | **YES** | **YES** | **FAIL (Test Hyperparam & Train–Val):** $\gamma, \lambda_{\text{lap}}$ tuned with `test_data.pkl` | **PARTIAL** (verified via Tier 1 CPU; script unarchived in repo) | **YES** (`SemanticLaplacianOutput`) | **YES** (`tier3_controls/model_anc2vec_shuffled_lap50_l4.h5`, `predictions_*.pkl`) |
| **Root-Masked Anc2Vec SemLap50 (L4 control)** | **YES** (`deepgoplus.py --mask-roots`: Colab L4, `FP16`, `bs=64`, `patience=4`, `seed=1`) | **YES** | **YES** | **YES** | **FAIL (Test Hyperparam & Train–Val):** $\gamma, \lambda_{\text{lap}}$ tuned with `test_data.pkl` | **PARTIAL** (verified via Tier 1 CPU; script unarchived in repo) | **YES** (`mask_cols=[526, 712, 1411]`, `0` root in-edges) | **YES** (`tier3_controls/model_anc2vec_maskroot_lap50_l4.h5`, `predictions_*.pkl`) |
| **DIAMOND-Only (Homology Baseline)** | **YES** (`evaluate_deepgoplus.py -mf metadata/alphas_diamond_only.json`) | **NO (100% Pool DB):** Searches `142,246` train+val DB (`train_data.dmnd`), vs `128,021` for CNNs | **YES** | **YES** (ID-keyed GO dict) | **FAIL (Asymmetric Val Pool):** `test_diamond.res` hits `1,693` validation proteins (`0` test self-hits) | **YES** | **N/A** (non-parametric BlastKNN bitscore transfer) | **YES** (`data/train_data.dmnd`, `data/test_diamond.res`, `results_cafa5/diamond_only_*.txt`) |
| **Hybrid Ensembles (14 CNN + DIAMOND blends)** | **YES** (`find_alphas.py -mp 2000` + `evaluate_deepgoplus.py`) | **PARTIAL** ($\alpha_o$ tuned vs 90%-train DB; test scored vs 100% train+val DB) | **YES** | **YES** (explicit `go_id = terms[j]` dict merge) | **FAIL (DIAMOND Val Drift):** `555` exact-dup val queries in `valid_diamond.res`; `1,693` val targets in `test_diamond.res` | **YES** | **YES** | **YES** (`metadata/alphas_validation*.json`, `tier3_controls/alphas_*.json`) |

---

## 4. Three-Way Reconciliation Matrix (Thesis Paper vs. Repo AI Docs vs. Ground Truth)

Verbose per-threshold logs and full 14-model float64 metric dumps are stored in `/tmp/audit_eval_run/phase4_forensics.json`, `/tmp/audit_eval_run/cpu_reverify/reverify_results.json`, and `/tmp/audit_eval_run/phase6_reconciliation.json`. Below is the complete three-way reconciliation covering dataset/ontology counts, training/DIAMOND hyperparameters, pre-training ablations, embedding diagnostics, and all headline CNN-only, DIAMOND-only, Hybrid, Class-Centric, Matched-Control, and Strict-Closure benchmarks.

| Variant / Strategy | Stage (CNN / DIAMOND / Hybrid) | Sub-Ontology | Metric / Claim | Thesis Paper (`file:line` & value) | Repo AI Doc (`file:line` & value) | Raw Artifact (`path/key` & value) | Re-Eval (Tier 1 CPU / Tier 2 Colab) | Thesis Verdict | Repo Doc Status |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| **Dataset / Ontology** | Prep | All | `go.obo` live / obsolete / 5-rel / 2-rel edges | `chapter3_methodology_and_setup.md:51,145` (`43,248` live, `4,169` obs, `84,805` 5-rel, `76,201` 2-rel) | `audit_results_for_thesis.md:65-75` (`43,248`, `84,805`, `76,201`) | `data/go.obo` (`2023-01-01`, sha256 `0c0062efbb1b`): `47,417` stanzas, `4,169` obs, `43,248` live, `84,805` / `76,201` edges | Tier 1 CPU exact match | `VERIFIED_OK` | `ALIGNED` |
| **Dataset / Splits** | Prep | All | Train / Val / Held-out Test protein counts | `chapter3_methodology_and_setup.md:143,150-152` (`128,021` / `14,225` / `1,673`; total `143,919`) | `audit_results_for_thesis.md:83-86` (`128,021` / `142,246` / `1,673`); `count_output.txt:1` (`70,454 / 7,829 / 4,121`) | `data/train_part.pkl` (`128,021`), `data/valid_data.pkl` (`14,225`), `data/test_data.pkl` (`1,673`) | Tier 1 CPU exact match (`0` train–test overlap; `544` train–val dup seqs) | `VERIFIED_OK` | `STALE_DRIFT` (`count_output.txt` is legacy CAFA6; `audit_results_for_thesis.md` `ALIGNED`) |
| **Dataset / Vocab** | Prep | MF / BP / CC | Target GO vocabulary ($\ge 50$ pre-split) | `chapter3_methodology_and_setup.md:147,161-164` (`6,748`: `855` MF, `5,194` BP, `699` CC; `408` `<50` in 90% train, min `41`, med `134.0`, max `83,640`) | `audit_results_for_thesis.md:240-245` (`408/6,748`, min `41`, med `134`); `count_output.txt:6` (`743 / 4,248 / 610`) | `data/terms.pkl` (`6,748` sorted IDs: `855` MF, `5,194` BP, `699` CC; `train_part.pkl` min `41`, med `134.0`, max `83,640`, `408` `<50`) | Tier 1 CPU exact match | `VERIFIED_OK` | `STALE_DRIFT` (`count_output.txt`); `ALIGNED` (`audit_results_for_thesis.md`) |
| **DIAMOND Homology DB** | DIAMOND | All | Source split of DIAMOND homology database | `chapter3_methodology_and_setup.md:147,150` (*"strictly from the 90% training split"*, `128,021` proteins) | `audit_results_for_thesis.md:202` (notes `valid_diamond.res` uses `train_part.pkl`; silent on `test_diamond.res` DB size) | `data/train_data.fa` (`142,246` seqs = 90% train + 10% val); `data/test_diamond.res` hits `1,693` validation targets across `1,054` test queries | Tier 1 CPU verified (`test_diamond.res` uses 100% train+val DB, NOT 90% train) | `DISCREPANCY` | `NOT_MENTIONED` |
| **Training Protocol** | CNN | All | `EarlyStopping` patience across all models | `chapter3_methodology_and_setup.md:5,184` (*"same early-stopping rule"*, `EarlyStopping (patience = 4)`) | `audit_results_for_thesis.md:223` (notes `-bs 64 --patience 4` for SemLap50/Dense+Prior) | `runs/20261027_074753/deepgoplus.py:124` & `runs/20261114_132348_anc2vec_norm_prior/deepgoplus.py:165` (`patience=6`); `data/training.csv` ran 6 epochs past best ep 3 | Static + CSV log verified (`patience=6` on 6 local models vs `patience=4` on 8 Colab models) | `DISCREPANCY` | `NOT_MENTIONED` |
| **SemLap50 Stage 1 & 2 Pilots** | CNN | All / MF | Hyperparameter ablation metrics (`Table 4.4` & Stage 2 prose) | `chapter3_methodology_and_setup.md:199-210` (Val BCE `0.02172–0.02181`, Test MF `0.383–0.388`, Stage 2 Test BCE `0.01635`, Pilot Rare `0.6930 vs 0.6336`) | `audit_results_for_thesis.md:12-60` (identical numbers citing external `.gemini/.../scratch/probe_heads5b.py` & `pilot_e2e.py`) | **MISSING IN REPO** (`pilot/` holds only legacy 3-epoch Subspace pilots; zero Stage 1/2 scripts, caches, or logs in repo) | Cannot re-evaluate without retraining (`UNVERIFIABLE_MISSING_ARTIFACT`) | `UNVERIFIABLE_MISSING_ARTIFACT` | `HALLUCINATION_SOURCE` (sole unarchived upstream text source for `Table 4.4`) |
| **Embeddings (`Table 3.1` & `Sec 3.4.1`)** | CNN | All | Mean row norm / mean vec norm / mean cos / $R^2(E)$ | `chapter3_methodology_and_setup.md:79-82,100` (Anc2Vec `4.32 / 1.08 / 0.257 / 18.87%`; Text `2.22 / 0.55 / 0.257 / 24.69%`; Cooc `2.94 / 0.76 / 0.249 / 39.86%`; Rand `4.13 / 0.05 / 0.012 / 2.94%`; SVD200 `55.84%`) | `Claude-DeepGOPlus pipeline-20261118-2353.md:8957-8958` (`4.32 / 1.08 / 0.257`, `2.22 / 0.548 / 0.257`, `2.943 / 0.758 / 0.249`, `4.13 / 0.05 / 0.012`) | `data/label_emb_{anc2vec,text,cooc,random}.npz` + `data/model.h5` (`4.3217/1.0840/0.2573/18.87%`; `2.2196/0.5479/0.2573/24.69%`; `2.9429/0.7581/0.2494/39.86%`; `4.1260/0.0480/0.0116/2.94%`; `55.84%`) | Tier 1 CPU exact match (`12/12` Table 3.1 cells + `5/5` $R^2$ values) | `VERIFIED_OK` | `ALIGNED` |
| **DIAMOND-Only** | DIAMOND | MF / BP / CC | $F_{\max}$ / $S_{\min}$ / AUPR | `chapter5_results_discussion_conclusion.md:49` (`0.619/7.728/0.490` MF; `0.379/27.713/0.245` BP; `0.628/7.995/0.492` CC) | `Claude-DeepGOPlus pipeline-20261118-2353.md:8504` (`0.619` MF) | `results_cafa5/comparison.csv:3` & `diamond_only_{mf,bp,cc}.txt` (exact match) | Tier 1 CPU: `0.619150/7.728230/0.489852` MF; `0.379304/27.712528/0.245382` BP; `0.627814/7.994825/0.491771` CC | `VERIFIED_OK` | `ALIGNED` |
| **DeepGOPlus Dense (Baseline)** | CNN | MF / BP / CC | $F_{\max}$ / $S_{\min}$ / AUPR | `chapter5_results_discussion_conclusion.md:15` (`0.433/10.985/0.350` MF; `0.329/29.574/0.242` BP; `0.618/8.786/0.613` CC) | `audit_results_for_thesis.md:100` (identical) | `results_cafa5/comparison.csv:4` & `data/predictions.pkl` | Tier 1 CPU: `0.432894/10.985489/0.349991` MF; `0.329260/29.573616/0.242405` BP; `0.618077/8.785747/0.612646` CC | `VERIFIED_OK` | `ALIGNED` |
| **DeepGOPlus Dense (Baseline)** | Hybrid | MF / BP / CC | $\alpha_o$ & $F_{\max}$ / $S_{\min}$ / AUPR | `chapter5_results_discussion_conclusion.md:50,246` ($\alpha$: `0.69/0.66/0.51`; `0.612/7.706/0.540` MF; `0.406/27.332/0.315` BP; `0.660/7.764/0.669` CC) | `audit_results_for_thesis.md:116,204` (identical) | `metadata/alphas_validation.json` & `results_cafa5/comparison.csv:5` | Tier 1 CPU: `0.611903/7.705859/0.540293` MF; `0.406042/27.332467/0.314724` BP; `0.660363/7.764431/0.669262` CC | `VERIFIED_OK` | `ALIGNED` |
| **DeepGOPlus Dense (Baseline)** | CNN | Class-Centric | Val BCE / AUROC All (1,148) / MF / BP / CC / Rare (27) / Macro AUPR / Rare AUPR | `chapter5_results_discussion_conclusion.md:80,123` (`0.02051` / `0.7769` / `0.8805` / `0.7521` / `0.8028` / `0.7873` / `0.1759` / `0.1886`) | `audit_results_for_thesis.md:171` (`0.7769 / 0.1759 / 0.7873 / 0.1886`) | `results_cafa5/class_auc_comparison.csv:2` & `data/training.csv` (`0.020506`) | Tier 1 CPU: `0.776904 / 0.880537 / 0.752051 / 0.802753 / 0.787341 / 0.175909 / 0.188621` | `VERIFIED_OK` | `ALIGNED` |
| **DeepGOPlus Dense+Prior (Matched)** | CNN | MF / BP / CC | $F_{\max}$ / $S_{\min}$ / AUPR | `chapter5_results_discussion_conclusion.md:16` (`0.425/10.892/0.327` MF; `0.341/29.157/0.255` BP; `0.622/8.892/0.624` CC) | `audit_results_for_thesis.md:102` (identical) | `results_cafa5/comparison.csv:6` & `data/predictions_dense_prior.pkl` | Tier 1 CPU: `0.425434/10.892114/0.326749` MF; `0.340924/29.156555/0.254558` BP; `0.621657/8.891539/0.623926` CC | `VERIFIED_OK` | `ALIGNED` |
| **DeepGOPlus Dense+Prior (Matched)** | Hybrid | MF / BP / CC | $\alpha_o$ & $F_{\max}$ / $S_{\min}$ / AUPR | `chapter5_results_discussion_conclusion.md:51,247` ($\alpha$: `0.54/0.66/0.48`; `0.598/7.726/0.523` MF; `0.401/27.584/0.312` BP; `0.657/7.926/0.674` CC) | `audit_results_for_thesis.md:118,205` (identical) | `metadata/alphas_validation_dense_prior.json` & `results_cafa5/comparison.csv:7` | Tier 1 CPU: `0.598179/7.726404/0.523354` MF; `0.401316/27.584033/0.312136` BP; `0.657250/7.926423/0.674269` CC | `VERIFIED_OK` | `ALIGNED` |
| **DeepGOPlus Dense+Prior (Matched)** | CNN | Class-Centric | Val BCE / AUROC All / MF / BP / CC / Rare / Macro AUPR / Rare AUPR | `chapter5_results_discussion_conclusion.md:81,124` (`0.02029` / `0.7963` / `0.8909` / `0.7725` / `0.8257` / `0.7974` / `0.1692` / `0.1350`) | `audit_results_for_thesis.md:172` (`ALIGNED`); **`tier3_colab_results_for_thesis.md:84`** (`MF 0.8892 / BP 0.7723 / CC 0.8243` w/ roots) | `results_cafa5/class_auc_comparison.csv:3` & `data/training_dense_prior.csv` (`0.020293`) | Tier 1 CPU: `0.796251 / 0.890859 / 0.772499 / 0.825686 / 0.797406 / 0.169234 / 0.135030` | `VERIFIED_OK` | `STALE_DRIFT` (`tier3_colab_results_for_thesis.md:84` included roots in MF/BP/CC) |
| **Anc2Vec Subspace (Unnorm, Zero Bias v0)** | CNN & Hybrid | MF / BP / CC | $\alpha_o$ & CNN / Hybrid $F_{\max}$ | `chapter5_results_discussion_conclusion.md:17,52,248` ($\alpha$: `0.74/0.71/0.73`; CNN `0.288/0.270/0.577`; Hyb `0.605/0.387/0.640`) | `Claude-DeepGOPlus pipeline-20261118-2353.md:8500` (`0.288/0.270/0.577`) | `results_cafa5/comparison.csv:24-25` & `data/predictions_anc2vec.pkl` | Tier 1 CPU: CNN `0.287776/0.269692/0.576790`; Hyb `0.605132/0.386868/0.639613` (`18/18` cells exact) | `VERIFIED_OK` | `ALIGNED` |
| **Random Subspace (rank ≤ 200)** | CNN & Hybrid | All | CNN $F_{\max}$, Hyb $F_{\max}$ ($\alpha$), Val BCE, AUROC All / Rare, Rare AUPR | `chapter5_results_discussion_conclusion.md:18,53,82,125,249` (CNN `0.310/0.285/0.607`; Hyb `0.594/0.400/0.664` [`0.61/0.71/0.55`]; BCE `0.02416`; AUROC `0.6183 / 0.5395`; Rare AUPR `0.0135`) | `audit_results_for_thesis.md:173,190` (`0.6183 / 0.5395 / 0.0135`) | `results_cafa5/comparison.csv:16-17`, `class_auc_comparison.csv:4`, `predictions_random_norm_prior.pkl` | Tier 1 CPU exact match across all `30/30` cells (`0.618279 / 0.539485 / 0.013495`) | `VERIFIED_OK` | `ALIGNED` |
| **Anc2Vec Subspace (rank ≤ 200, local)** | CNN & Hybrid | All | CNN $F_{\max}$, Hyb $F_{\max}$ ($\alpha$), Val BCE, AUROC All / Rare, Rare AUPR | `chapter5_results_discussion_conclusion.md:19,54,83,126,250` (CNN `0.339/0.308/0.585`; Hyb `0.610/0.389/0.650` [`0.72/0.74/0.63`]; BCE `0.02325`; AUROC `0.7113 / 0.7405`; Rare AUPR `0.0752`) | `audit_results_for_thesis.md:104,120,174`; `tier3_colab_results_for_thesis.md:85` (`MF 0.7930` w/ root vs `0.7943`) | `results_cafa5/comparison.csv:18-19`, `class_auc_comparison.csv:5`, `predictions_anc2vec_norm_prior.pkl` | Tier 1 CPU exact match across all `30/30` primary cells + `6/6` Table 5.6 strict cells | `VERIFIED_OK` | `STALE_DRIFT` (`tier3_colab_results_for_thesis.md:85` MF/BP/CC root offset) |
| **Text Subspace (rank ≤ 200)** | CNN & Hybrid | All | CNN $F_{\max}$, Hyb $F_{\max}$ ($\alpha$), Val BCE, AUROC All / Rare, Rare AUPR | `chapter5_results_discussion_conclusion.md:20,55,84,127,251` (CNN `0.341/0.306/0.607`; Hyb `0.609/0.394/0.663` [`0.67/0.74/0.55`]; BCE `0.02243`; AUROC `0.7432 / 0.7684`; Rare AUPR `0.0592`) | `audit_results_for_thesis.md:175,192` (`0.7432 / 0.7684 / 0.0592`) | `results_cafa5/comparison.csv:20-21`, `class_auc_comparison.csv:6`, `predictions_text_norm_prior.pkl` | Tier 1 CPU exact match across all `30/30` cells (`0.743246 / 0.768416 / 0.059166`) | `VERIFIED_OK` | `ALIGNED` |
| **Cooc Subspace (rank ≤ 200)** | CNN & Hybrid | All | CNN $F_{\max}$, Hyb $F_{\max}$ ($\alpha$), Val BCE, AUROC All / Rare, Rare AUPR | `chapter5_results_discussion_conclusion.md:21,56,85,128,252` (CNN `0.389/0.316/0.620`; Hyb `0.615/0.403/0.661` [`0.68/0.74/0.59`]; BCE `0.02121`; AUROC `0.7807 / 0.8081`; Rare AUPR `0.0964`) | `audit_results_for_thesis.md:176,193` (`0.7807 / 0.8081 / 0.0964`) | `results_cafa5/comparison.csv:22-23`, `class_auc_comparison.csv:7`, `predictions_cooc_norm_prior.pkl` | Tier 1 CPU exact match across all `30/30` cells (`0.780662 / 0.808085 / 0.096358`; 90%-train Rare-30 = `0.810772`) | `VERIFIED_OK` | `ALIGNED` |
| **Random SemLap50** | CNN & Hybrid | All | CNN $F_{\max}$, Hyb $F_{\max}$ ($\alpha$), Val BCE, AUROC All / Rare, Rare AUPR | `chapter5_results_discussion_conclusion.md:22,57,86,129,253` (CNN `0.396/0.337/0.625`; Hyb `0.602/0.394/0.664` [`0.58/0.68/0.52`]; BCE `0.02144`; AUROC `0.7718 / 0.6567`; Rare AUPR `0.0388`) | `audit_results_for_thesis.md:106,122,177`; `tier3_colab_results_for_thesis.md:87` (root offset on MF/BP/CC) | `results_cafa5/comparison.csv:8-9`, `class_auc_comparison.csv:8`, `predictions_random_lap50_prior.pkl` | Tier 1 CPU exact match across all `36/36` cells (Tables 5.1–5.6 & A.1) | `VERIFIED_OK` | `STALE_DRIFT` (`tier3_colab_results_for_thesis.md:87` MF/BP/CC) |
| **Anc2Vec SemLap50** | CNN & Hybrid | All | CNN $F_{\max}$, Hyb $F_{\max}$ ($\alpha$), Val BCE, AUROC All / Rare, Rare AUPR | `chapter5_results_discussion_conclusion.md:23,58,87,130,254` (CNN `0.406/0.338/0.625`; Hyb `0.596/0.401/0.667` [`0.55/0.69/0.56`]; BCE `0.02082`; AUROC `0.7878 / 0.8122`; Rare AUPR `0.0785`) | `audit_results_for_thesis.md:108,124,178`; `tier3_colab_results_for_thesis.md:89` (root offset on MF/BP/CC) | `results_cafa5/comparison.csv:10-11`, `class_auc_comparison.csv:9`, `predictions_anc2vec_lap50_prior.pkl` | Tier 1 CPU exact match across all `36/36` cells (`0.787792 / 0.812198 / 0.078487`; vs Dense+Prior rare *p*=`0.339` prot / `0.480` term) | `VERIFIED_OK` | `STALE_DRIFT` (`tier3_colab_results_for_thesis.md:89` MF/BP/CC) |
| **Text SemLap50** | CNN & Hybrid | All | CNN $F_{\max}$, Hyb $F_{\max}$ ($\alpha$), Val BCE, AUROC All / Rare, Rare AUPR | `chapter5_results_discussion_conclusion.md:24,59,88,131,255` (CNN `0.397/0.339/0.621`; Hyb `0.597/0.399/0.663` [`0.52/0.64/0.55`]; BCE `0.02094`; AUROC `0.7896 / 0.7946`; Rare AUPR `0.0627`) | `audit_results_for_thesis.md:110,126,179` (identical) | `results_cafa5/comparison.csv:12-13`, `class_auc_comparison.csv:10`, `predictions_text_lap50_prior.pkl` | Tier 1 CPU exact match across all `36/36` cells (`0.789597 / 0.794576 / 0.062734`) | `VERIFIED_OK` | `ALIGNED` |
| **Cooc SemLap50** | CNN & Hybrid | All | CNN $F_{\max}$, Hyb $F_{\max}$ ($\alpha$), Val BCE, AUROC All / Rare, Rare AUPR | `chapter5_results_discussion_conclusion.md:25,60,89,132,256` (CNN `0.397/0.340/0.618`, BP $S_{\min}$ `29.151`; Hyb `0.600/0.402/0.660` [`0.58/0.69/0.49`]; BCE `0.02065`; AUROC `0.7940 / 0.7809`; Rare AUPR `0.0836`) | `audit_results_for_thesis.md:112,128,180` (identical) | `results_cafa5/comparison.csv:14-15`, `class_auc_comparison.csv:11`, `predictions_cooc_lap50_prior.pkl` | Tier 1 CPU exact match across all `36/36` cells (`0.793955 / 0.780920 / 0.083619`; vs Dense+Prior all *p*=`0.348` prot / `0.044` term) | `VERIFIED_OK` | `ALIGNED` |
| **Anc2Vec Subspace (L4, FP16, bs=64 control)** | CNN & Hybrid | All | Val BCE, CNN MF/BP $F_{\max}$, All/Rare AUROC, Rare AUPR, $\alpha_o$ | `chapter5_results_discussion_conclusion.md:145,153,257` (BCE `0.02283`; CNN `0.334/0.298/0.588`; Hyb `0.603/0.392/0.659`; AUROC `0.7159 / 0.7487`; Rare AUPR `0.0690`; $\alpha$ `0.64/0.74/0.56`) | `tier3_colab_results_for_thesis.md:66-69,86` (identical) | `tier3_controls/predictions_anc2vec_subspace_l4_fp16.pkl`, `training_*.csv`, `alphas_*.json` | Tier 1 CPU exact match: BCE `0.022831`, CNN `0.333819/0.298453/0.587635`, Hyb `0.603491/0.391519/0.659035`, AUROC `0.715947/0.748668`, Rare AUPR `0.068959` | `VERIFIED_OK` | `ALIGNED` |
| **Shuffled Anc2Vec SemLap50 (L4 control)** | CNN & Hybrid | All | Val BCE, CNN MF/BP $F_{\max}$, All/Rare AUROC, Rare AUPR, $\alpha_o$ | `chapter5_results_discussion_conclusion.md:147,155,258` (BCE `0.02138`; CNN `0.426/0.329`; Hyb `0.608/0.394/0.664`; AUROC `0.7807 / 0.6896`; Rare AUPR `0.0433`; $\alpha$ `0.58/0.68/0.60`) | `tier3_colab_results_for_thesis.md:70-73,88` (identical) | `tier3_controls/predictions_anc2vec_shuffled_lap50_l4.pkl`, `training_*.csv`, `alphas_*.json` | Tier 1 CPU exact match: BCE `0.021382`, CNN `0.425724/0.329106/0.618228`, Hyb `0.607849/0.394199/0.663503`, AUROC `0.780671/0.689648`, Rare AUPR `0.043274` | `VERIFIED_OK` | `ALIGNED` |
| **Root-Masked Anc2Vec SemLap50 (L4 control)** | CNN & Hybrid | All | Val BCE, CNN MF/BP $F_{\max}$, All/Rare AUROC, Rare AUPR, $\alpha_o$ | `chapter5_results_discussion_conclusion.md:149,157,259` (BCE `0.02081`; CNN `0.400/0.340`; Hyb `0.603/0.403/0.667`; AUROC `0.7886 / 0.8163`; Rare AUPR `0.0761`; $\alpha$ `0.57/0.66/0.54`) | `tier3_colab_results_for_thesis.md:74-77,90` (identical) | `tier3_controls/predictions_anc2vec_maskroot_lap50_l4.pkl`, `training_*.csv`, `alphas_*.json` | Tier 1 CPU exact match: BCE `0.020806`, CNN `0.400479/0.339914/0.620374`, Hyb `0.603280/0.402837/0.667382`, AUROC `0.788577/0.816328`, Rare AUPR `0.076144` | `VERIFIED_OK` | `ALIGNED` |
| **Strict GO Closure (`is_a` + `part_of`, Table 5.6)** | CNN & Hybrid | BP & Class | Strict CNN BP $F_{\max}$, Strict Hyb BP $F_{\max}$, Strict Macro (1,080) & Rare (26 / 27) AUROC | `chapter5_results_discussion_conclusion.md:165-177` (`42` table cells + L4 control prose; MF & CC $\Delta = 0.000$) | `audit_results_for_thesis.md:98-140`; `tier3_colab_results_for_thesis.md:68-77` | Recomputed directly from `data/go.obo` (`is_a`+`part_of`), `data/train_data.pkl`, `data/test_data.pkl`, `predictions*.pkl` | Tier 1 CPU exact match across all `42/42` Table 5.6 cells + `6/6` L4 control values (`MF/CC` $\Delta = 0.000000$) | `VERIFIED_OK` | `ALIGNED` |
| **Artifact Checksums (Table B.2)** | Metadata | All | 12-char SHA-256 prefixes for 7 core artifacts | `chapter5_results_discussion_conclusion.md:285-293` (`0c0062efbb1b`, `79287b88c383`, `7cf13bbfb2e1`, `25449a8154a6`, `0667c8aeba35`, `42c05b2ea4c9`, `1a60391ea8cd`) | `audit_results_for_thesis.md:274-281` & `tier3_colab_results_for_thesis.md:102` | Raw file SHA-256 digests on disk | Tier 1 CPU exact match (`7/7` digests) | `VERIFIED_OK` | `ALIGNED` |

---

## 5. Codebase, Pipeline & Bioinformatics Integrity Findings

### `CRITICAL` Findings

#### `CRIT-01` — Direct Held-Out Test-Set Leakage (`data/test_data.pkl`) in `SemLap50` Hyperparameter Selection ($\gamma = 0.85, \lambda_{\text{lap}} = 50.0$)
- **Axis & Category:** `AXIS_A_SCIENTIFIC` + `DATA_LEAKAGE`
- **Location:** [thesis_paper/chapter3_methodology_and_setup.md:195-210](file:///home/luumi/projects/DeepGOPlus-CAFA5/thesis_paper/chapter3_methodology_and_setup.md#L195-L210), [thesis_paper/chapter5_results_discussion_conclusion.md:197](file:///home/luumi/projects/DeepGOPlus-CAFA5/thesis_paper/chapter5_results_discussion_conclusion.md#L197), [audit_results_for_thesis.md:12-60](file:///home/luumi/projects/DeepGOPlus-CAFA5/audit_results_for_thesis.md#L12-L60), and `data/test_data.pkl`
- **Evidence:**
  ```markdown
  # thesis_paper/chapter3_methodology_and_setup.md:197 & Table 4.4 (lines 199-206)
  The midpoint *λ*~lap~ = 50.0 balanced the slight validation BCE and MF *F*~max~ edge at
  *λ*~lap~ = 40 against the higher Class AUROC, Rare AUROC, and margin over Random at *λ*~lap~ = 60.
  ...
  | *γ* = 0 (*λ*~lap~ ∈ {10, 40}), 3 semantic embeddings | — | 0.366–0.370 | — | 0.7758–0.7795 | Rejected: uniform smoothing dips MF *F*~max~ |
  ...
  Because both Stage 1 and Stage 2 diagnostic checks inspected `test_data.pkl` metrics prior to
  launching full Colab Pro training at *λ*~lap~ = 50.0, hyperparameter selection was not strictly
  blind to the held-out test set...
  ```
  Cross-checking `audit_results_for_thesis.md:20,44-59` confirms `test_df` in both `probe_heads5b.py` (Stage 1) and `pilot_e2e.py` (Stage 2) was `100%` identical (`1,673 / 1,673` proteins) to `data/test_data.pkl`. On 3,000-protein validation BCE alone, $\lambda_{\text{lap}} = 40$ strictly beat $\lambda_{\text{lap}} = 60$ across all three semantic embeddings (`0.02173 < 0.02175` Anc2Vec, `0.02178 < 0.02181` Text, `0.02172 < 0.02173` Cooc), and in Stage 2 `dense_prior` beat `anc2vec` on validation BCE (`0.02408 < 0.02410`). Both rejecting $\gamma \in \{0, 0.5\}$ (where `Val BCE` was not even logged in Table 4.4) and shifting $\lambda_{\text{lap}}$ from `40` to `50` relied directly on `Diag. Test MF Fmax`, `Diag. Class AUROC`, and `Diag. Rare AUROC` evaluated on `data/test_data.pkl`.
- **Scientific & Thesis Impact:** Even when candidly disclosed in a limitations paragraph, selecting the proposed regularizer's functional exponent ($\gamma$) and penalty weight ($\lambda_{\text{lap}}$) using final test-set metrics violates train/validation/test isolation and optimistically biases `SemLap50` test performance on `data/test_data.pkl` (where `Anc2Vec SemLap50`'s `+0.0148` rare-term AUROC margin over `Dense+Prior` is already statistically non-significant at *p* = `0.339`).

---

#### `CRIT-02` — Train–Validation Exact-Sequence Leakage (`544` Shared Sequences / `560` Validation Proteins) and Asymmetric Validation-Split Inclusion in Test DIAMOND Database (`1,693` Validation Targets Hit in `test_diamond.res`, Contradicting Chapter 4)
- **Axis & Category:** `AXIS_A_SCIENTIFIC` + `DATA_LEAKAGE` (and `DIAMOND_OR_ENSEMBLE_BUG` / `AXIS_B_PROVENANCE`)
- **Location:** [deepgoplus.py:379-390](file:///home/luumi/projects/DeepGOPlus-CAFA5/deepgoplus.py#L379-L390), [prepare_valid.py:29-37](file:///home/luumi/projects/DeepGOPlus-CAFA5/prepare_valid.py#L29-L37), [evaluate_deepgoplus.py:22-33,60-112](file:///home/luumi/projects/DeepGOPlus-CAFA5/evaluate_deepgoplus.py#L22-L112), [eval_head.sh:53-57](file:///home/luumi/projects/DeepGOPlus-CAFA5/eval_head.sh#L53-L57), [thesis_paper/chapter3_methodology_and_setup.md:147,150](file:///home/luumi/projects/DeepGOPlus-CAFA5/thesis_paper/chapter3_methodology_and_setup.md#L147-L150), and artifacts `data/train_part.pkl`, `data/valid_data.pkl`, `data/train_data.fa`, `data/train_data.dmnd`, `data/valid_diamond.res`, `data/test_diamond.res`
- **Evidence:**
  1. *Train–Validation Exact-Sequence Leakage:* `cafa5_to_pandas.py:224-239` deduplicated `test_data.pkl` against `train_data.pkl` (`0` train–test ID or exact-sequence overlaps), but `load_data()` (`deepgoplus.py:379-390`) split `train_data.pkl` (`142,246` rows) 90/10 by uniform random index permutation (`seed=0`) without sequence deduplication:
     ```json
     // /tmp/audit_eval_run/phase6_extra_details.json
     "unique_shared_sequences_train90_val10": 544,
     "val_proteins_with_exact_train90_seq": 560,
     "val_pct_with_exact_train90_seq": 3.94,
     "valid_diamond_queries_hitting_exact_train90_dup": 555
     ```
  2. *Validation-Split Inclusion in Test DIAMOND DB Contradicting Chapter 4:* `chapter3_methodology_and_setup.md:147` asserts: *"All model-side statistics (prior-logit biases, adaptive smoothness weights, PPMI-SVD co-occurrence, and **the DIAMOND homology database**) are computed **strictly from the 90% training split**"* (repeated in `Table 4.1`, `chapter3:150`). In ground-truth artifacts and code, `eval_head.sh:55-56` invokes `evaluate_deepgoplus.py` with its default `--train-data-file data/train_data.pkl` (`142,246` proteins) and `--diamond-scores-file data/test_diamond.res` (searched against `data/train_data.dmnd` / `data/train_data.fa`, `80,072,889` B = `train_part.fa` $\cup$ `valid_data.fa`):
     ```json
     // /tmp/audit_eval_run/phase4_forensics.json & phase6_extra_details.json
     "fasta_counts": {"train_data.fa": 142246, "train_part.fa": 128021, "valid_data.fa": 14225,
                      "train_data_fa_equals_train_part_union_valid": true},
     "test_diamond_res": {"alignment_rows": 24455, "unique_queries_with_hits": 1541,
                          "self_hits": 0, "unique_targets_in_train_90": 15286,
                          "unique_targets_in_valid_10": 1693, "unique_targets_in_test": 0},
     "test_diamond_alignment_rows_hitting_val10": 2443,
     "test_diamond_unique_queries_hitting_val10": 1054
     ```
- **Scientific & Thesis Impact:** (1) `3.94%` of validation proteins (`560`) are exact sequence copies of 90%-training proteins, contaminating validation BCE checkpointing and `valid_diamond.res` $\alpha_o$ tuning with memorized 100%-identity hits. (2) At test time, `1,054 / 1,541` (`68.4%`) homology-matched test proteins transfer GO annotations from `1,693` validation-split targets that no CNN model was permitted to train on—giving `DIAMOND-Only` (`MF Fmax = 0.619`, ranked #1 in Table 5.2) an uncontrolled `+11.1%` (`+14,225`-protein) reference database advantage over every CNN head, creating a DB size mismatch between $\alpha_o$ tuning (`128,021` DB) and test scoring (`142,246` DB), and directly refuting Chapter 4's provenance claim.

---

### `HIGH` Findings

#### `HIGH-01` — Uncontrolled Multi-Factor Training-Regime Confounding Across Primary Comparison Tables 5.1–5.4 & Contradicted `patience = 4` / Bias-"Alone" Claims
- **Axis & Category:** `AXIS_A_SCIENTIFIC` + `UNFAIR_COMPARISON`
- **Location:** [runs/20261027_074753/deepgoplus.py:124,242-298](file:///home/luumi/projects/DeepGOPlus-CAFA5/runs/20261027_074753/deepgoplus.py#L124), [runs/20261114_132348_anc2vec_norm_prior/deepgoplus.py:165,320-377](file:///home/luumi/projects/DeepGOPlus-CAFA5/runs/20261114_132348_anc2vec_norm_prior/deepgoplus.py#L165), [deepgoplus.py:107-115,213-233,394-436](file:///home/luumi/projects/DeepGOPlus-CAFA5/deepgoplus.py#L107-L115), [thesis_paper/chapter3_methodology_and_setup.md:5,184](file:///home/luumi/projects/DeepGOPlus-CAFA5/thesis_paper/chapter3_methodology_and_setup.md#L5), and [thesis_paper/chapter5_results_discussion_conclusion.md:41,99,217](file:///home/luumi/projects/DeepGOPlus-CAFA5/thesis_paper/chapter5_results_discussion_conclusion.md#L41)
- **Evidence:**
  ```python
  # runs/20261027_074753/deepgoplus.py:124 & runs/20261114_132348_anc2vec_norm_prior/deepgoplus.py:165
  earlystopper = EarlyStopping(monitor='val_loss', patience=6, verbose=1)
  # DFGenerator (lines 242-276) has NO shuffle / on_epoch_end() -> static 16-protein batch slices
  ```
  Versus `deepgoplus.py` on Colab Pro (`--batch-size 64 --patience 4 --fp16 --seed 1`, `DFGenerator(..., shuffle=True)`), and `data/model*.h5` HDF5 attributes (`keras_version="2.15.0"`, `conv_dtype_policy="float32"` on all 6 local models vs. `keras_version="2.21.0"`, `mixed_float16` on all 8 Colab models; `Anc2Vec SemLap50` trained on NVIDIA A100 while `Dense+Prior` and `Random/Text/Cooc SemLap50` trained on NVIDIA L4). In `data/training.csv`, `Dense (Baseline)` peaked at epoch 3 (`0.02051`) and ran through epoch 9 (`+6` epochs); in `data/training_anc2vec_norm_prior.csv`, `Anc2Vec Subspace` dipped at epoch 3 (`0.02336`), rose for 3 epochs, and hit its saved minimum at epoch 7 (`0.02325`) across 12 epochs.
- **Scientific & Thesis Impact:** (1) Directly refutes `chapter3:5,184` (`EarlyStopping (patience = 4)` claimed uniformly). (2) At fixed `Adam(lr=3e-4)`, increasing batch size from `16` to `64` reduces optimizer gradient updates per epoch by **$4\times$ (`8,002` $\to$ `2,001` steps/epoch)**. `Dense (Baseline)` (`bs=16, float32`) beats `Dense+Prior` (`bs=64, FP16`) and all `SemLap50` models on CNN-only MF $F_{\max}$ (`0.433` vs `0.425`), MF AUPR (`0.350` vs `0.327`), Hybrid BP $F_{\max}$ (`0.406` vs `0.401`), Macro AUPR (`0.1759` vs `0.1692`), and Rare AUPR (`0.1886` vs `0.1350`). Attributing `Dense+Prior` vs `Dense (Baseline)` changes *"alone"* to prior-logit bias initialization (`chapter5:41,99`, `chapter6:217`) without a matched `L4, FP16, bs=64` zero-bias Dense control is methodologically invalid. (Note: within the Colab Pro `FP16, bs=64, seed=1, patience=4` cohort—`Dense+Prior`, `SemLap50`, and the 3 `tier3_controls/` L4 runs—hyperparameters are properly controlled.)

---

#### `HIGH-02` — Unarchived Stage 1/2 Ablation Artifacts (`Table 4.4`) and Supplementary Evaluation Scripts (`Tables 5.4–5.6` & Bootstraps) Contradicting Appendix B
- **Axis & Category:** `AXIS_B_PROVENANCE` + `PROVENANCE_BREAK` (and `REPORT_OR_THESIS_HALLUCINATION` inheritance)
- **Location:** [thesis_paper/chapter5_results_discussion_conclusion.md:265-281](file:///home/luumi/projects/DeepGOPlus-CAFA5/thesis_paper/chapter5_results_discussion_conclusion.md#L265-L281), [thesis_paper/chapter3_methodology_and_setup.md:195-210](file:///home/luumi/projects/DeepGOPlus-CAFA5/thesis_paper/chapter3_methodology_and_setup.md#L195-L210), [collect_results.py:16-43](file:///home/luumi/projects/DeepGOPlus-CAFA5/collect_results.py#L16-L43), [eval_class_auc.py:28-39](file:///home/luumi/projects/DeepGOPlus-CAFA5/eval_class_auc.py#L28-L39), [audit_results_for_thesis.md:14-15,42](file:///home/luumi/projects/DeepGOPlus-CAFA5/audit_results_for_thesis.md#L14-L15), and [tier3_colab_results_for_thesis.md:4-5](file:///home/luumi/projects/DeepGOPlus-CAFA5/tier3_colab_results_for_thesis.md#L4-L5)
- **Evidence:**
  `Appendix B` (`chapter5:265`) states: *"All code, training logs, evaluation summaries, and matched control scripts for this thesis are archived in the `DeepGOPlus-CAFA5` GitHub repository."* Full-tree manifest inspection (`manifest_pre.txt`) proves:
  - Stage 1 (`probe_heads5b.py`, `/tmp/probe_cache_10k.npz`) and Stage 2 (`pilot_e2e.py`) scripts, logs, and checkpoints cited in `audit_results_for_thesis.md:14-15,42` live outside the repository in ephemeral agent scratch paths; `Table 4.4` (`14` numeric cells/ranges) and Section 4.2 Stage 2 prose (`4` claims) have zero raw artifact backing inside the repository (`UNVERIFIABLE_MISSING_ARTIFACT`).
  - No script or saved result artifact in the repository computes `Table 5.4` (Macro/Rare AUPR & frequency bins), `Section 5.3.1` (paired bootstraps), `Table 5.5` (`tier3_controls/` evaluation, cited in `tier3_colab_results_for_thesis.md:4` as external `scratch/eval_tier3_controls.py`), or `Table 5.6` (strict `is_a`+`part_of` re-scoring).
- **Scientific & Thesis Impact:** Breaks self-contained repository reproducibility for Tables 4.4 and 5.4–5.6 (`Table 4.4` is completely unverifiable without retraining from scratch; Tables 5.4–5.6 were independently re-derived and verified by this audit from saved `predictions*.pkl` files).

---

#### `HIGH-03` — Hardcoded Literal Metric Arrays in `generate_thesis_figures.py` Contradicting Figure Captions, Plus All 5 Referenced Figure PNGs Missing on Disk
- **Axis & Category:** `AXIS_B_PROVENANCE` + `HARDCODED_FIGURE_DATA`
- **Location:** [thesis_paper/generate_thesis_figures.py:37-39,273-275,331-337,399-400](file:///home/luumi/projects/DeepGOPlus-CAFA5/thesis_paper/generate_thesis_figures.py#L273-L275) and [thesis_paper/chapter5_results_discussion_conclusion.md:29-33,64-68,93-97](file:///home/luumi/projects/DeepGOPlus-CAFA5/thesis_paper/chapter5_results_discussion_conclusion.md#L29-L33)
- **Evidence:**
  ```python
  # thesis_paper/generate_thesis_figures.py:273-275 (make_fig_5_1_cnn_fmax_recovery)
  mf = [0.433, 0.425, 0.310, 0.339, 0.341, 0.389, 0.396, 0.406, 0.397, 0.397]
  bp = [0.329, 0.341, 0.285, 0.308, 0.306, 0.316, 0.337, 0.338, 0.339, 0.340]
  cc = [0.618, 0.622, 0.607, 0.585, 0.607, 0.620, 0.625, 0.625, 0.621, 0.618]
  # Similarly hardcoded in lines 331-337 (Fig 5.2) and lines 399-400 (Fig 5.3)
  ```
  Neither `csv`, `pandas`, `results_cafa5/comparison.csv`, nor `results_cafa5/class_auc_comparison.csv` is ever read anywhere in `generate_thesis_figures.py`, directly contradicting `chapter5:33,68` (*"Source: Author's plot generated from `results_cafa5/comparison.csv`"*) and `chapter5:97` (*"Source: Author's plot generated from `results_cafa5/class_auc_comparison.csv`"*). Furthermore, `thesis_paper/figures/` does not exist in the workspace (`exists=False` for all 5 `figures/fig_*.png` references). (Cross-checking all `116` hardcoded float literals in `generate_thesis_figures.py` confirms `0` numerical mismatches against Tables 5.1–5.3 and raw artifacts.)
- **Scientific & Thesis Impact:** Severed automated artifact-to-figure provenance link (updating evaluation CSVs will never update thesis plots) and missing figure assets in the repository snapshot.

---

#### `HIGH-04` — Broken `.docx` Build Script (`Draft thesis.docx` Missing, Silent Missing-Figure Text Substitution, Default CLI Chapter-Shift Bug, and Windows-11 `pandoc.exe` vs. WSL2 Boundary)
- **Axis & Category:** `AXIS_B_PROVENANCE` + `BUILD_SCRIPT_DEFECT`
- **Location:** [thesis_paper/build_thesis_docx.py:944-953,1003-1025,1040-1071,2232,2248-2249,2285](file:///home/luumi/projects/DeepGOPlus-CAFA5/thesis_paper/build_thesis_docx.py#L1003-L1025)
- **Evidence:**
  ```python
  # thesis_paper/build_thesis_docx.py:1008-1017 & 2248-2249
  # --update-abstract and --update-acknowledgments both default to False (action="store_true")
  if ack_match:
      if extract_acknowledgments and ack_md is None:
          ack_md = clean_inline_code_for_thesis(ack_match.group(1).strip())
      raw = (raw[: ack_match.start()] + raw[ack_match.end() :]).strip()
  if extract_abstract and abstract_md is None:
      abs_match = re.search(r"^#\s+ABSTRACT\s*\n...", raw, ...)
      ...
  ```
  1. *Missing Template & WSL2 Dependencies:* Default `--template "Draft thesis.docx"` (`line 2232`) is absent from the repository (`sys.exit("ERROR: Template file not found...")`), and `python-docx`, `lxml`, and Linux `pandoc` are uninstalled in WSL2 (`deepgoplus-cafa5`).
  2. *Default CLI Chapter-Shift Corruption:* When run with default flags (`--update-abstract` not passed), `# ACKNOWLEDGMENTS` is stripped and discarded without updating the template front matter, while `abs_match` is skipped completely—leaving `# ABSTRACT` at the head of `chapters_md` as the first `Heading 1` in the main body (`Chapter 1 ABSTRACT` under auto-numbered UIT `Heading 1`), shifting Chapters 1–6 to Chapters 2–7!
  3. *Silent Missing-Image Corruption:* When `figures/*.png` are absent (current repo state), `filter_missing_images()` (`lines 944-953`) does not abort; it replaces all 5 figures inside the `.docx` with italic placeholder text `*[Missing figure image: ...]*`.
  4. *Windows-11 `pandoc.exe` vs. WSL2 `/tmp` Boundary:* Host Pandoc resides on Windows 11 (`/mnt/c/Users/lmc/AppData/Local/Pandoc/pandoc.exe`, `v3.14`), whereas `compile_markdown_with_pandoc` (`lines 1047-1063`) writes temporary Markdown inputs to WSL2 POSIX `/tmp/tmp*.md` and `/tmp/*/chapters.docx` without `wslpath -w` translation, failing if `--pandoc-bin` points to Windows `pandoc.exe` from WSL2.
- **Scientific & Thesis Impact:** The thesis `.docx` cannot be built from the repository as archived, and invoking `build_thesis_docx.py` without undocumented mandatory flags (`--update-abstract` + pre-running `generate_thesis_figures.py` + external `Draft thesis.docx`) corrupts chapter numbering and omits all figures.

---

### `MEDIUM` Findings

#### `MED-01` — Non-Standard 5-Relation Regulatory GO Propagation (`with_rels=True`) Inflating Biological Process Targets and BP $F_{\max}$ Relative to Official CAFA5
- **Axis & Category:** `AXIS_A_SCIENTIFIC` + `ONTOLOGY_OR_IA_DRIFT`
- **Location:** [utils.py:107-110](file:///home/luumi/projects/DeepGOPlus-CAFA5/utils.py#L107-L110), [cafa5_to_pandas.py:130,196](file:///home/luumi/projects/DeepGOPlus-CAFA5/cafa5_to_pandas.py#L130), [evaluate_deepgoplus.py:55](file:///home/luumi/projects/DeepGOPlus-CAFA5/evaluate_deepgoplus.py#L55)
- **Evidence:**
  ```python
  # utils.py:107-110
  elif with_rels and l[0] == 'relationship':
      it = l[1].split()
      # add all types of relationships
      obj['is_a'].append(it[1])
  ```
  Appends `regulates` (`3,157`), `negatively_regulates` (`2,729`), and `positively_regulates` (`2,718`) alongside `is_a` (`69,350`) and `part_of` (`6,851`), adding `609,952` (`11.23%`) propagated `(protein, GO)` pairs in 90% training and `3,568` (`8.02%`) pairs in held-out test BP annotations.
- **Scientific & Thesis Impact:** Violates GO Consortium True-Path rules and `CAFA-evaluator` (`is_a` + `part_of` only), inflating primary reported BP $F_{\max}$ by `+0.019` to `+0.023` (CNN-only) and `+0.016` to `+0.019` (Hybrid). Post-hoc strict 2-relation re-scoring (`Table 5.6`, verified by Tier 1 CPU) confirms within-study model rankings are preserved (`MF/CC` $\Delta = 0.000$), though model weights and `Cooc` embeddings remain trained on 5-relation targets.

---

#### `MED-02` — Unweighted Protein-Centric $F_{\max}$, Unused CAFA5 `IA_t0.tsv`, and Unanchored Truncated Trapezoidal AUPR
- **Axis & Category:** `AXIS_A_SCIENTIFIC` + `METRIC_BUG`
- **Location:** [evaluate_deepgoplus.py:67,210-217,249-280](file:///home/luumi/projects/DeepGOPlus-CAFA5/evaluate_deepgoplus.py#L210-L217), [utils.py:52-64](file:///home/luumi/projects/DeepGOPlus-CAFA5/utils.py#L52-L64), and `data/cafa5_eval/IA_t0.tsv`
- **Evidence:**
  ```python
  # evaluate_deepgoplus.py:210-217 & 269-275
  sorted_index = np.argsort(recalls)
  aupr = _trapz(precisions[sorted_index], recalls[sorted_index])  # unanchored: integrates [rec_min, rec_max] only
  ...
  recall = tpn / (1.0 * (tpn + fnn))       # unweighted term counts; data/cafa5_eval/IA_t0.tsv ignored
  precision = tpn / (1.0 * (tpn + fpn))
  ```
- **Scientific & Thesis Impact:** (1) Official CAFA5 ranks methods by Information-Accretion-weighted $F_{\max}$ (`wFmax` using `IA_t0.tsv`), whereas the repository evaluates unweighted $F_{\max}$ (without explicitly noting in `chapter2:49` or `chapter3:213` that official CAFA5 $F_{\max}$ is IA-weighted) and computes $S_{\min}$ IC dynamically over the `142,246` train+val pool. (2) Integrating `(recalls, precisions)` solely over `t = 0.01..1.00` without `(0, p_0)` or `(1, 0)` anchors truncates the PR curve at `recall(t=0.01)`, systematically favoring uncalibrated zero-bias models (`Dense Baseline` MF AUPR `0.350` at higher tail scores) over prior-logit-calibrated heads (`Dense+Prior` `0.327`, `SemLap50` `0.293–0.297`) whose rare-class probabilities sit `< 0.01`.

---

#### `MED-03` — Validation-Pool Leakage into Vocabulary Filter and `Rare < 100` Definition (`27` Pool-Rare vs. `30` True 90%-Train-Rare Terms, Contradicting Figure 5.3b `$n_i < 100$` Label)
- **Axis & Category:** `AXIS_A_SCIENTIFIC` + `ONTOLOGY_OR_IA_DRIFT` (and `AXIS_B_PROVENANCE`)
- **Location:** [deepgoplus_data.py:49-53](file:///home/luumi/projects/DeepGOPlus-CAFA5/deepgoplus_data.py#L49-L53), [eval_class_auc.py:15-20,50](file:///home/luumi/projects/DeepGOPlus-CAFA5/eval_class_auc.py#L15-L20), and [thesis_paper/generate_thesis_figures.py:243,442](file:///home/luumi/projects/DeepGOPlus-CAFA5/thesis_paper/generate_thesis_figures.py#L442)
- **Evidence:**
  `eval_class_auc.py:15,50` computes `tr_pos` on `data/train_data.pkl` (`142,246` train+val proteins, yielding `27` rare terms with `tr_pos < 100`), whereas neural models trained only on `data/train_part.pkl` (`128,021` proteins), where **`30` non-root evaluated test terms** satisfy $n_i < 100$ (`GO:0009664` [$n_i=99$, pool `115`], `GO:0044232` [$n_i=96$, pool `108`], `GO:0048467` [$n_i=94$, pool `102`] were excluded by validation positives). Meanwhile, `generate_thesis_figures.py:442` labels Figure 5.3b `Macro AUROC (27 Rare, $n_i < 100$)` despite $n_i$ denoting the 90%-training count throughout Chapter 3 (`chapter3:33,67,112`) and Figure 3.2 (`line 243`).
- **Scientific & Thesis Impact:** On the true 90%-training rare set ($n_i < 100$, `30` terms), Tier 1 CPU re-evaluation shows **`Cooc Subspace` (`0.8108`) slightly surpasses primary unmasked `Anc2Vec SemLap50` (`0.8083`)** (with `Root-Masked Anc2Vec SemLap50 L4` at `0.8139` and `Dense+Prior` at `0.7982`), softening the headline claim (`chapter5:101`) that primary `Anc2Vec SemLap50` achieves the highest single-run rare-term AUROC of any primary model.

---

#### `MED-04` — Trivial Subontology Root Terms Included in `Class_AUC_All(1,148)` While Excluded from Per-Subontology AUROC (`1,145`), Unpropagated Class Scores, and Repo-Doc Drift
- **Axis & Category:** `AXIS_A_SCIENTIFIC` + `METRIC_BUG` (and `AXIS_B_PROVENANCE`)
- **Location:** [eval_class_auc.py:21-25,45-65](file:///home/luumi/projects/DeepGOPlus-CAFA5/eval_class_auc.py#L21-L65) and [tier3_colab_results_for_thesis.md:82-90](file:///home/luumi/projects/DeepGOPlus-CAFA5/tier3_colab_results_for_thesis.md#L82-L90)
- **Evidence:**
  ```python
  # eval_class_auc.py:24, 49, 62-65
  gs.discard(FUNC_DICT[ont])                        # roots discarded in ont_masks['mf'|'bp'|'cc']
  ...
  mask = (te_pos >= 5) & (te_pos <= len(Y) - 5)     # roots NOT discarded in `mask` (528, 1036, 1007 <= 1668)!
  auc_all, n_all = mean_auc(mask)                   # 1,148 terms (includes 3 roots)
  auc_mf, _ = mean_auc(mask & ont_masks['mf'])      # 162 + 822 + 161 = 1,145 non-root terms
  ```
- **Scientific & Thesis Impact:** (1) Scoring root terms (`GO:0003674`, `GO:0008150`, `GO:0005575`) across all `1,673` multi-aspect test proteins treats proteins lacking experimental annotations in aspect $o$ as "true negatives" for aspect $o$'s root, shifting overall Macro AUROC by `~0.0004–0.0005` (`Dense+Prior` `0.7963` on `1,148` vs `0.7967` on `1,145` non-root) and causing `tier3_colab_results_for_thesis.md:84-90` (which forgot to strip roots from MF/BP/CC) to disagree with `Table 5.3` by `0.0001–0.0017`. (2) `eval_class_auc.py` scores raw unpropagated `df['preds']` without enforcing True-Path parent-child consistency.

---

### `LOW` Findings

#### `LOW-01` — Untrained Near-Origin `Anc2Vec` Root Vectors Acting as $15\times$ Hub Attractors in Unmasked `SemLap50`
- **Axis & Category:** `AXIS_A_SCIENTIFIC` + `ARCHITECTURE_OR_INTEGRATION_BUG`
- **Location:** [anc2vec_embed.py:72-77,118](file:///home/luumi/projects/DeepGOPlus-CAFA5/anc2vec_embed.py#L72-L77) and [label_emb_head.py:131-155](file:///home/luumi/projects/DeepGOPlus-CAFA5/label_emb_head.py#L131-L155)
- **Evidence:** Excluding the 3 GO roots as training inputs in `anc2vec_embed.py:74` leaves their rows in `data/label_emb_anc2vec.npz` at initial Glorot-uniform noise (`L2` norms `0.0940–0.0972` vs non-root mean `4.3236`). Mean-centering in `build_semantic_knn` (`E_c = E - E.mean(axis=0)`) maps all 3 near-zero rows onto $-\bar{e}$, creating `232–245` incoming kNN edges per root (`261` affected non-root terms, `1` rare term `GO:0052745`).
- **Scientific & Thesis Impact:** Localized graph artifact; verified via the matched `Root-Masked Anc2Vec SemLap50 (L4)` control (`--mask-roots`, `0` root edges) to have negligible impact (`0.7886 vs 0.7878` All AUROC, *p* = `0.660`; `0.8163 vs 0.8122` Rare AUROC, *p* = `0.439`).

---

#### `LOW-02` — Unserialized `S_sp` / `cw` in `SemanticLaplacianOutput.get_config()` and Hardcoded Repo Write Paths in Evaluation Scripts
- **Axis & Category:** `AXIS_A_SCIENTIFIC` + `ARCHITECTURE_OR_INTEGRATION_BUG`
- **Location:** [label_emb_head.py:177-189,220-223](file:///home/luumi/projects/DeepGOPlus-CAFA5/label_emb_head.py#L220-L223), [deepgoplus.py:215-218](file:///home/luumi/projects/DeepGOPlus-CAFA5/deepgoplus.py#L215-L218), [evaluate_deepgoplus.py:55,228-229](file:///home/luumi/projects/DeepGOPlus-CAFA5/evaluate_deepgoplus.py#L228-L229), and [eval_class_auc.py:12-15,89](file:///home/luumi/projects/DeepGOPlus-CAFA5/eval_class_auc.py#L89)
- **Evidence:** `SemanticLaplacianOutput.get_config()` serializes only `n_terms`, `topk`, and `lap_lambda` (omitting `embeddings` and `class_weights`), so `load_model()` reconstructs `self.S_sp = None`. Separately, `evaluate_deepgoplus.py:228-229` hardcodes `plt.savefig('results/aupr_...pdf')` / `df.to_pickle('results/PR_...pkl')` and `eval_class_auc.py:89` hardcodes `out_df.to_csv('results_cafa5/class_auc_comparison.csv')` without CLI output flags.
- **Scientific & Thesis Impact:** Inference (`training=False`) is unaffected because `W` and `b` restore cleanly from `.h5` weights, but resuming training via `deepgoplus.py --load` would silently disable Laplacian regularization (`lap_loss = 0`). Hardcoded output paths prevent non-mutating in-place CLI execution of the two evaluation scripts without working-directory isolation.

---

#### `LOW-03` — Dead `except KeyError` Unknown-Term Warning in `cafa5_to_pandas.py` and Legacy CAFA6 `count_output.txt` Hook in `build_thesis_docx.py`
- **Axis & Category:** `AXIS_A_SCIENTIFIC` + `STUB_OR_SILENT_FAILURE`
- **Location:** [cafa5_to_pandas.py:78-87,105-108](file:///home/luumi/projects/DeepGOPlus-CAFA5/cafa5_to_pandas.py#L78-L87), [utils.py:130-132](file:///home/luumi/projects/DeepGOPlus-CAFA5/utils.py#L130-L132), and [thesis_paper/build_thesis_docx.py:785-800,2259](file:///home/luumi/projects/DeepGOPlus-CAFA5/thesis_paper/build_thesis_docx.py#L785-L800)
- **Evidence:** `cafa5_to_pandas.py:82-85` wraps `go.get_anchestors(t)` in `try ... except KeyError: missing.add(t)`, but `utils.py:131` (`if term_id not in self.ont: return set()`) never raises `KeyError`, rendering `missing` permanently empty. Separately, `build_thesis_docx.py:2259` exposes `--count-file` pointing to `count_output.txt` (which holds stale CAFA6 counts `70,454 / 7,829 / 4,121`).
- **Scientific & Thesis Impact:** Benign on current CAFA5 files (our Phase 4 scan verified `0` unknown GO IDs in `train_terms.tsv` and `eval_terms_no_knowledge_2025_03.tsv`, and `[Insert from count_output.txt]` is no longer present in `thesis_paper/*.md`), but silently masks obsolete/unmapped GO IDs if reused on newer annotation releases.

---

## 6. Thesis Internal Consistency, Figure Script & Pandoc Build Audit

### 6.1 Cross-Chapter Internal Consistency (`thesis_paper/*.md`)
- **Physical File Structure vs. Logical Chapters:** `thesis_paper/` contains **4** physical Markdown files (not 5 separate `.md` files) covering 6 logical chapters plus front/back matter:
  1. [chapter1_abstract_and_intro.md](file:///home/luumi/projects/DeepGOPlus-CAFA5/thesis_paper/chapter1_abstract_and_intro.md) (`47` lines: Acknowledgments, Abstract, Chapter 1)
  2. [chapter2_overview_and_literature_review.md](file:///home/luumi/projects/DeepGOPlus-CAFA5/thesis_paper/chapter2_overview_and_literature_review.md) (`239` lines: Chapter 2 + IEEE References `[1]`–`[64]`)
  3. [chapter3_methodology_and_setup.md](file:///home/luumi/projects/DeepGOPlus-CAFA5/thesis_paper/chapter3_methodology_and_setup.md) (`219` lines: Chapter 3 Methodology **and** Chapter 4 Experimental Setup merged at line `139`)
  4. [chapter5_results_discussion_conclusion.md](file:///home/luumi/projects/DeepGOPlus-CAFA5/thesis_paper/chapter5_results_discussion_conclusion.md) (`295` lines: Chapter 5 Results & Discussion, Chapter 6 Conclusion & Future Work, Appendix A, Appendix B)
- **Verified Internal Consistencies:**
  - Zero conflicting numerical benchmark values across Abstract, Chapters 1–6, and Appendices A–B.
  - Apparent 4th-decimal differences between prose deltas and rounded table subtractions (`+0.0718` in `chapter5:153,215` vs `0.7878 - 0.7159 = 0.0719`; `+0.0221` in `chapter5:113` vs `0.7940 - 0.7718 = 0.0222`; `+0.0088` in `chapter5:155` vs `0.7807 - 0.7718 = 0.0089`) were verified to be exact 4-decimal roundings of unrounded raw deltas (`+0.07184`, `+0.02212`, `+0.00884`).
  - All 64 IEEE references `[1]`–`[64]` are cited in-text (`0` missing, `0` uncited; note `[64]` carries Zenodo date `May 2026` matching local file mtimes `Apr 2026` under system clock `2026`), and `100%` of bolded column winners across Tables 5.1–5.6 are mathematically accurate.
- **Internal / Notation Inconsistencies Found:**

| Location A | Location B | Contradiction / Inconsistency |
| :--- | :--- | :--- |
| `chapter3_methodology_and_setup.md:33,67,112` & `generate_thesis_figures.py:243` ($n_i$ defined as **90%-training-split** count in `128,021` proteins) | `chapter3_methodology_and_setup.md:217`, `chapter5:91`, & `generate_thesis_figures.py:442` (`27 Rare, $n_i < 100$`) | The `27` rare terms are defined by `< 100` positives in the **142,246 train+val pool** (`45–86` in 90% train), whereas `$n_i < 100$` in the 90% training split actually selects **`30` terms** (see `MED-03`). |
| `chapter3_methodology_and_setup.md:147,150` (*"DIAMOND homology database ... computed strictly from the 90% training split"*, `128,021`) | `chapter3_methodology_and_setup.md:215` (IC computed over `142,246` pool) & `evaluate_deepgoplus.py:23,32` | Only validation $\alpha_o$ tuning used the 90% DIAMOND DB (`train_part.dmnd`); test-set `DIAMOND-Only` and `Hybrid` used the `142,246` train+val DB (`train_data.dmnd`, see `CRIT-02`). |
| `chapter5_results_discussion_conclusion.md:33,68,97` (Figure 5.1–5.3 captions: *"plot generated from `results_cafa5/comparison.csv` / `class_auc_comparison.csv`"*) | `thesis_paper/generate_thesis_figures.py:273-275,331-337,399-400` | Figure script never reads any CSV/artifact; all plotted values are hardcoded Python lists (see `HIGH-03`). |

### 6.2 Figure Generation Script Audit (`thesis_paper/generate_thesis_figures.py`)

| Function & Target Asset | Asset Exists on Disk? | Data Loading Mechanism | Plotted vs. Raw Artifact / Thesis Table Discrepancies |
| :--- | :---: | :--- | :--- |
| `make_fig_3_1_architecture()` $\to$ `figures/fig_3_1_architecture.png` | **NO (`MISSING`)** | Conceptual architecture schematic (`lines 65-204`) | `0` (accurately depicts `(2000, 21)` channel-0 padding, 16-branch 1D-CNN, rank-200 Subspace, and SemLap50) |
| `make_fig_3_2_adaptive_weights()` $\to$ `figures/fig_3_2_adaptive_weights.png` | **NO (`MISSING`)** | **Hardcoded constants** (`CAFA5_GLOBAL_MEDIAN=134.0`, `MIN=41`, `MAX=83640`, `lines 37-39`) + analytical formula `(139/(n+139))**0.85` | `0` value discrepancies (`0.803`, `0.563`, `0.00433` match `train_part.pkl` exactly) |
| `make_fig_5_1_cnn_fmax_recovery()` $\to$ `figures/fig_5_1_cnn_fmax_recovery.png` | **NO (`MISSING`)** | **Hardcoded literal arrays** (`mf`, `bp`, `cc` across 10 models, `lines 273-275`); contradicts caption in `chapter5:33` | `0` value discrepancies (`30/30` values match Table 5.1 & `comparison.csv` exactly) |
| `make_fig_5_2_hybrid_comparison()` $\to$ `figures/fig_5_2_hybrid_comparison.png` | **NO (`MISSING`)** | **Hardcoded literal arrays** (`mf_f, bp_f, cc_f, mf_a, bp_a, cc_a` across 11 models, `lines 331-337`); contradicts caption in `chapter5:68` | `0` value discrepancies (`66/66` values match Table 5.2 & `comparison.csv` exactly) |
| `make_fig_5_3_macro_vs_rare_auroc()` $\to$ `figures/fig_5_3_macro_vs_rare_auroc.png` | **NO (`MISSING`)** | **Hardcoded literal arrays** (`macro`, `rare` across 10 models, `lines 399-400`); contradicts caption in `chapter5:97` | `0` value discrepancies (`20/20` values match Table 5.3 & `class_auc_comparison.csv`); x-axis label `$n_i < 100$` conflicts with 142k-pool definition (`MED-03`) |

### 6.3 Pandoc / `.docx` Conversion Script Audit (`thesis_paper/build_thesis_docx.py`)
- **Input `.md` Concatenation Order (`lines 2238-2243`):** `chapter1_abstract_and_intro.md` $\to$ `chapter2_overview_and_literature_review.md` $\to$ `chapter3_methodology_and_setup.md` $\to$ `chapter5_results_discussion_conclusion.md`. All 4 files exist, none are duplicated, and `## References (IEEE Format)` (from `chapter2`) and `# APPENDICES` (from `chapter5`) are extracted and spliced into dedicated template landmarks (`REFERENCES` and `APPENDICES`).
- **Critical Build & Flag Defects (`HIGH-04`):** (1) Template `Draft thesis.docx` is missing; (2) all 5 `figures/*.png` are missing and silently downgraded to italic warning strings by `filter_missing_images()`; (3) omitting `--update-abstract` (which defaults to `False`) leaves `# ABSTRACT` in `chapters_md` as an auto-numbered body chapter (`Chapter 1`), shifting Chapters 1–6 by `+1`.
- **Pandoc Markdown / Math / Table / Citation Parsing Check (`lines 1051-1062`):** Uses `-f markdown+tex_math_dollars+pipe_tables+superscript+subscript+strikeout+raw_attribute`. Automated regex verification across all 4 `.md` files confirmed: (a) zero unintended `~...~` subscript collisions from approximate tildes (`~5.8 GiB`, `~13 min`) because Pandoc `+subscript` rejects unescaped spaces inside `~...~`; (b) balanced `$...$` / `$$...$$` math delimiters; and (c) `--sort-refs-alpha` (`line 881`, `re.sub(r"\[(\d+)\]", ...)`) has `0` out-of-range `[integer]` false positives in prose/tables.
- **Windows-11 `pandoc.exe` vs. WSL2 Boundary:** WSL2 lacks Linux `pandoc`, `python-docx`, and `lxml`, while Windows 11 provides `/mnt/c/Users/lmc/AppData/Local/Pandoc/pandoc.exe` (`v3.14`). Because `build_thesis_docx.py:1047-1063` passes POSIX `/tmp/...` paths from `tempfile.NamedTemporaryFile` directly to `subprocess.run([pandoc_bin, ...])`, cross-boundary execution from WSL2 Python into Windows `pandoc.exe` fails path resolution; the build script can only execute natively inside a Windows Python environment (once `Draft thesis.docx`, `figures/*.png`, and `--update-abstract` are supplied).

---

## 7. Unverifiable Claims, Colab Offload Log & Audit Limitations

### 7.1 Complete Registry of Unverifiable Claims & Script Execution Blockers

| Claim / Script Target | Location | Blocker Code | Technical Root Cause |
| :--- | :--- | :---: | :--- |
| **Table 4.4 Stage 1 Frozen-Feature SemLap50 Sweep** (`14` numeric cells/ranges across Dense Ref, $\gamma \in \{0, 0.5, 0.85\}$, $\lambda_{\text{lap}} \in \{10, 20, 40, 60, 80\}$) | `thesis_paper/chapter3_methodology_and_setup.md:199-206` | `UNVERIFIABLE_MISSING_ARTIFACT` | Script (`probe_heads5b.py`), cached 10k frozen CNN features (`/tmp/probe_cache_10k.npz`), checkpoints, and raw sweep logs are absent from the repository (copied from `audit_results_for_thesis.md:41-58`). |
| **Section 4.2 Stage 2 End-to-End 10% CAFA5 Pilot** (`4` claims: Val BCE `0.02410 / 0.02420 / 0.02408`; Test BCE `0.01635 vs 0.01641 / 0.01642`; Pilot Rare-81 AUROC `0.6930 vs 0.6336`, `+0.0594`) | `thesis_paper/chapter3_methodology_and_setup.md:209` | `UNVERIFIABLE_MISSING_ARTIFACT` | Script (`pilot_e2e.py`), trained weights, predictions, and logs are absent from the repository (copied from `audit_results_for_thesis.md:14-38`). Re-verifying would require multi-epoch GPU training, prohibited under the audit's inference-only rule. |
| **Direct In-Place CLI Execution of `evaluate_deepgoplus.py` & `eval_class_auc.py`** | `evaluate_deepgoplus.py:55,228-229`; `eval_class_auc.py:12-15,89` | `UNVERIFIABLE_WRITE_RISK` *(CLI entrypoint only; metrics 100% verified via isolated Tier 1 CPU re-eval)* | Both scripts hardcode relative repo reads (`data/go.obo`) and hardcoded repo writes (`results/aupr_*.pdf`, `results/PR_*.pkl`, `results_cafa5/class_auc_comparison.csv`) with zero CLI redirection flags. Their exact algorithms were executed side-effect-free from `/tmp/audit_eval_run` (`phase5_cpu_reverify.py`), matching saved CSVs with `0.000000` discrepancy. |
| **Rendered Word Output (`LuuMinhChu_Capstone_Thesis_2026.docx`)** | `thesis_paper/build_thesis_docx.py:2232-2233` | `UNVERIFIABLE_MISSING_ARTIFACT` | Required input template `Draft thesis.docx`, generated `figures/*.png`, Linux `pandoc`, and `python-docx`/`lxml` are absent from the repository/WSL2 environment. |

### 7.2 Tier 2 Google Colab GPU Offload Log & Standalone Verification Commands
- **Tier 2 Execution Status:** **Not Triggered (`0` Colab sessions created; `0` GPU compute units consumed; no runtime teardown required).**
  - *Reason 1:* Every headline and control benchmark claim in Tables 5.1–5.6 and A.1 had saved prediction artifacts on disk and was 100% verified via Tier 1 local CPU re-evaluation (`448.0 s` total runtime, `< 600 s` gate). The only `UNVERIFIABLE_MISSING_ARTIFACT` claims (Table 4.4 / Stage 2 pilots) lack saved checkpoints altogether and would require training from scratch (barred by Tier 2 Pre-Flight Gate #2: Inference-Only Gate).
  - *Reason 2:* Phase 2 Pre-Flight Gate #1 recorded `COLAB_UNCONFIGURED` (`/home/luumi/.local/bin/colab` v0.8.0 requires interactive password entry for the encrypted OS keyring and lacks `/home/luumi/.colab-cli-oauth-config.json`).
- **Standalone End-to-End Checkpoint-to-Prediction Verification Command (Optional Manual GPU Check):**
  Although Phase 4 verified structural HDF5 layer/weight parity across all 14 `.h5` checkpoints, a user wishing to regenerate `predictions_*.pkl` directly from any saved `.h5` checkpoint on a local RTX 4060 or authenticated Colab GPU without touching repository files can run:
  ```bash
  mkdir -p /tmp/manual_gpu_verify
  conda run -n deepgoplus-cafa5 python -B deepgoplus.py \
    --load \
    --fp16 \
    --batch-size 64 \
    --head anc2vec \
    --head-mode laplacian \
    --lap-lambda 50 \
    --lap-topk 16 \
    --bias-init prior \
    --model-file data/model_anc2vec_lap50_prior.h5 \
    --out-file /tmp/manual_gpu_verify/predictions_anc2vec_lap50_prior.pkl
  ```

---

## 8. Workspace Read-Only Integrity Confirmation

### 8.1 Pre-Write Integrity Proof (`manifest_pre.txt` vs. `manifest_post_prewrite.txt`)
Captured immediately after completing Phases 1–6 and prior to creating `AUDIT_REPORT.md`:
```diff
$ diff -u /tmp/audit_eval_run/manifest_pre.txt /tmp/audit_eval_run/manifest_post_prewrite.txt
(empty output — 0 bytes, exit code 0: zero files created, modified, touched, or deleted across all 720 repository entries)

$ diff -u /tmp/audit_eval_run/git_pre.txt /tmp/audit_eval_run/git_post_prewrite.txt
(empty output — 0 bytes, exit code 0)
```

### 8.2 Post-Write Final Snapshot Proof (`manifest_pre.txt` vs. `manifest_post_final.txt` & `git status --porcelain`)
Captured after writing `AUDIT_REPORT.md` (`diff -u` confirms strictly the root directory `.` mtime and `+AUDIT_REPORT.md` changed across all 721 entries):
```diff
--- /tmp/audit_eval_run/manifest_pre.txt	2026-12-23 10:33:15.455480277 +0000
+++ /tmp/audit_eval_run/manifest_post_final.txt	2026-12-23 11:34:41.779025934 +0000
@@ -1,4 +1,4 @@
-	d	4096	1798021125.9331056420
+	d	4096	1798025615.6028779050
 .gitignore	f	212	1795132565.0000000000
 .idea	d	4096	1793083488.0000000000
 .idea/.gitignore	f	238	1792091633.0000000000
@@ -8,6 +8,7 @@
 .idea/misc.xml	f	221	1792091633.0000000000
 .idea/modules.xml	f	279	1792091633.0000000000
 .idea/workspace.xml	f	7558	1792091633.0000000000
+AUDIT_REPORT.md	f	86611	1798025615.6028779050
 Claude-DeepGOPlus pipeline-20261118-2353.md	f	522568	1795020804.0000000000
 LICENSE	f	1535	1792091633.0000000000
 README.md	f	2511	1792091633.0000000000
```

```text
$ git status --porcelain
 D old_cafa6/alpha_bp_cc.log
 D old_cafa6/alpha_mf.log
 D old_cafa6/eval_final.log
 D old_cafa6/metadata/last_release.json
 D old_cafa6/results/aupr_bp_0.70.pdf
 D old_cafa6/results/aupr_cc_0.50.pdf
 D old_cafa6/results/aupr_mf_0.57.pdf
 D old_cafa6/results/data_counts_per_ontology.csv
 D old_cafa6/results/deepgoplus_bp.txt
 D old_cafa6/results/deepgoplus_cc.txt
 D old_cafa6/results/deepgoplus_mf.txt
 D old_cafa6/results/diamondscore_bp.txt
 D old_cafa6/results/diamondscore_cc.txt
 D old_cafa6/results/diamondscore_mf.txt
 D old_cafa6/train.log
?? AUDIT_REPORT.md
?? thesis_paper/
?? tier3_controls/valid_preds_fp16_anc2vec_maskroot_lap50_l4.npz
?? tier3_controls/valid_preds_fp16_anc2vec_shuffled_lap50_l4.npz
?? tier3_controls/valid_preds_fp16_anc2vec_subspace_l4_fp16.npz

$ diff -u /tmp/audit_eval_run/git_pre.txt /tmp/audit_eval_run/git_post_final.txt
--- /tmp/audit_eval_run/git_pre.txt	2026-12-23 10:33:15.401482227 +0000
+++ /tmp/audit_eval_run/git_post_final.txt	2026-12-23 11:34:41.803962366 +0000
@@ -13,6 +13,7 @@
  D old_cafa6/results/diamondscore_cc.txt
  D old_cafa6/results/diamondscore_mf.txt
  D old_cafa6/train.log
+?? AUDIT_REPORT.md
 ?? thesis_paper/
 ?? tier3_controls/valid_preds_fp16_anc2vec_maskroot_lap50_l4.npz
 ?? tier3_controls/valid_preds_fp16_anc2vec_shuffled_lap50_l4.npz
```

### 8.3 Persisted Audit Evidence & Scratch Files Under `/tmp/audit_eval_run`
- `/tmp/audit_eval_run/manifest_pre.txt` (`45 KB`) & `git_pre.txt` (`761 B`): Pre-audit deterministic workspace baseline snapshot (`720` entries).
- `/tmp/audit_eval_run/manifest_post_prewrite.txt` (`45 KB`), `diff_prewrite.txt` (`0 B`), & `git_post_prewrite.txt` (`761 B`): Pre-write zero-mutation proof.
- `/tmp/audit_eval_run/manifest_post_final.txt` (`45 KB`), `diff_final.txt`, & `git_post_final.txt`: Post-write single-file (`AUDIT_REPORT.md`) mutation proof.
- `/tmp/audit_eval_run/thesis_claims.json` (`123 KB`, generated by `build_claim_ledger.py` + `check_thesis_consistency.py`): Structured line-indexed ledger of all 16 thesis tables, prose claims, figure script arrays, and Pandoc/build diagnostics.
- `/tmp/audit_eval_run/env_report.json` (`1.9 KB`, generated by `env_check.py`): Verified `deepgoplus-cafa5` package versions, `diamond 2.1.11`, Windows-11 `pandoc 3.14`, and `COLAB_UNCONFIGURED` pre-flight log.
- `/tmp/audit_eval_run/pipeline_inventory.json` (`73 KB`, generated by `build_pipeline_inventory.py`): Active (`329`) vs. Legacy/Orphaned (`243`) vs. AI-Report (`7`) file triage and AST import cross-contamination audit.
- `/tmp/audit_eval_run/phase4_forensics.json` (`48 KB`, generated by `phase4_safe_forensics.py`): Read-only `pickletools.genops` verification (`20/20` safe), `h5py` structure/weight verification (`14/14` `.h5` checkpoints), `.npz` embedding diagnostics, $R^2(E)$ Frobenius alignment, OBO edge counts, split overlap audit (`544` shared train/val sequences), and DIAMOND alignment target audit (`1,693` val targets in `test_diamond.res`).
- `/tmp/audit_eval_run/cpu_reverify/reverify_results.json` (`53 KB`) & `comparison_recollected.csv` (`1.9 KB`, generated by `phase5_cpu_reverify.py`): Tier 1 CPU metric re-evaluation across all 14 neural variants + DIAMOND-only (`5`-relation and strict `is_a`+`part_of` closures, paired bootstraps `B=2,000`, frequency bins, `30`-term 90%-train rare check, and $S_{16}(E)$ kNN topology).
- `/tmp/audit_eval_run/phase6_reconciliation.json` (`701 B`) & `phase6_extra_details.json` (`2.2 KB`, generated by `phase6_reconcile.py` & `phase6_extra_details.py`): Automated cell-by-cell rounding tolerance reconciliation (`466/466` table cells verified) and validation `.npz` / duplicate-sequence counts.
