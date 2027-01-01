# Structured Label-Space Priors and Semantic Graph Laplacian Regularization for Protein Function Prediction on CAFA5 (Clean-Room v2)

This repository provides the remediated **clean-room v2** codebase, blind hyperparameter selection records, evaluation suite, and verified Stage 2 metrics for a controlled empirical investigation of structured Gene Ontology (GO) label-embedding output heads within the **DeepGOPlus** 1D multi-scale convolutional architecture on the **CAFA5** temporal no-knowledge benchmark.

---

## 1. Study Objective & Clean-Room v2 Methodology

Standard multi-label neural protein function predictors map sequence features to $C$ independent logistic outputs, ignoring structural, textual, and statistical relationships among GO terms during representation learning. This study evaluates whether injecting 200-dimensional GO term representations improves generalization—particularly on data-scarce (`Rare [50, 100)`) functional classes—by comparing two distinct output-head mechanisms across three GO knowledge sources and two negative controls:

- **Unstructured Baselines:**
  1. `Dense (Baseline)` (`dense`): Standard full-rank $C$-output linear head with zero bias initialization.
  2. `Dense+Prior` (`dense_prior`): Full-rank $C$-output linear head initialized with empirical training-set log-odds class priors.
- **Head A — Low-Rank Subspace Projection (`LabelEmbeddingOutput`, `--head-mode subspace`):** Factorizes the classifier through fixed $L_2$-normalized 200-d GO term embeddings with a learnable temperature scalar and log-odds prior bias (`random_norm_prior`, `anc2vec_norm_prior`, `text_norm_prior`, `cooc_norm_prior`).
- **Head B — Full-Rank Semantic Graph Laplacian Regularization (`SemanticLaplacianOutput`, `--head-mode laplacian` / `SemLap50`):** Preserves full-rank $C = 6,019$ classifier capacity with log-odds prior bias while regularizing pairwise rows of the output weight matrix across a sparse, root-masked (`--mask-roots`) $K = 16$ cosine $k$-NN semantic graph during training (`random_lap50_prior`, `anc2vec_lap50_prior`, `text_lap50_prior`, `cooc_lap50_prior`, `anc2vec_shuffled_lap50_prior`), incurring **zero inference overhead**.
- **GO Term Representations ($d = 200$) & Negative Controls:**
  - **`Anc2Vec`:** Structural ontology embeddings trained for 100 epochs on `data/go.obo` under strict 2-relation (`is_a` + `part_of`) closure (`anc2vec_embed.py`).
  - **`Text` (`PubMedBERT + PCA`):** GO term definition sentences encoded with `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext` and reduced via 200-d PCA fitted strictly on non-obsolete GO terms (`text_embed.py`, zero protein annotations accessed).
  - **`Cooc` (`PPMI-SVD`):** Positive Pointwise Mutual Information factorized via 200-d truncated SVD ($E = U \Sigma^{0.5}$) computed strictly from `train_part.pkl` training annotations (`cooc_embed.py`).
  - **`Random` Control:** Matched-scale $\mathcal{N}(0, 0.29209^2)$ Gaussian matrix (seed `0`).
  - **`Shuffled Anc2Vec` Control:** Seed-`0` row-permuted `Anc2Vec` embeddings preserving the exact singular-value spectrum and $k$-NN degree distribution while destroying term-to-term semantic alignment.

### Clean-Room v2 Data & Protocol Invariants

| Protocol Dimension | Verified Clean-Room v2 Specification |
| :--- | :--- |
| **Ontology Closure** | Strict 2-relation (`is_a` + `part_of` ONLY) across data propagation, `Anc2Vec` training, and evaluation (`0` regulatory edge leaks) |
| **Sequence-Deduplicated Splits** | `128,021` train (`125,072` unique seqs) / `14,225` valid (`13,852` unique seqs) / `1,673` held-out test (`1,667` unique seqs); **`0` ID and `0` exact-sequence overlap** across all split pairs |
| **90%-Train GO Vocabulary** | `6,019` GO terms (`792` MF, `4,568` BP, `659` CC; `6,016` non-root) filtered strictly on `train_part.pkl` ($\ge 50$ positives; min `50`, median `142`, max `83,673`) |
| **90%-Train DIAMOND Isolation** | `train_part.dmnd` (`DIAMOND v2.1.11`, `--more-sensitive`) built strictly from `128,021` `train_part.pkl` proteins (`0` validation/test targets, `0` self-hits); hybrid mixing weights $\alpha_o \in [0.45, 0.75]$ tuned strictly on `valid_data.pkl` |
| **Blind `SemLap` Selection** | Frozen-feature validation sweep (`sweep_semlap_stage1.py`, `heldout_benchmark_accessed = false`) + 10% validation pilot (`pilot_semlap_stage2.py`) selected uniform **`gamma = 0.0`**, **`lap_lambda = 50.0`** (`K = 16`, `--mask-roots`) |
| **Uniform Training Regime** | All 11 models trained on **NVIDIA L4** (`23,034 MiB`, FP16 mixed precision, `batch_size = 64`, `lr = 3e-4`, `max_epochs = 12`, early-stopping `patience = 4`, `seed = 1`), evaluated identically on local CPU (`CUDA_VISIBLE_DEVICES=""`) |

> **Provenance Note:** `data/clean_data_stats.json` is the frozen Stage 1 split-hygiene snapshot (carrying pre-sweep default `gamma: 0.85` and pre-Step-0 `anc2vec_status`), whereas `results_cafa5/stage1_blind_val_sweep.json` and `results_cafa5/stage2_execution_summary.json` record the final Stage 2 blind-selected hyperparameters (`selected_gamma = 0.0`, `selected_lap_lambda = 50.0`) and completed Step 0 `Anc2Vec` SHA-256 digests.

---

## 2. Verified Clean-Room v2 Headline Results

### 2.1 Protein-Centric CAFA5 Evaluation (`results_cafa5/comparison.csv`, $N = 1,673$ Held-Out Test Proteins)

CAFA5 information-accretion-weighted `wFmax`, unweighted `Fmax`, and `(0, 1)`-anchored `AUPR` across Molecular Function (`MF`), Biological Process (`BP`), and Cellular Component (`CC`):

| Model Variant | MF `wFmax` | MF `Fmax` | MF `AUPR` | BP `wFmax` | BP `Fmax` | BP `AUPR` | CC `wFmax` | CC `Fmax` | CC `AUPR` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DIAMOND-Only** | **0.607** | **0.611** | 0.499 | 0.334 | 0.357 | 0.230 | 0.529 | 0.622 | 0.543 |
| Dense (Baseline), CNN-only | 0.430 | 0.446 | 0.370 | 0.281 | 0.316 | 0.234 | 0.491 | 0.624 | 0.634 |
| Dense+Prior, CNN-only | 0.417 | 0.437 | 0.391 | 0.272 | 0.312 | 0.232 | 0.487 | 0.632 | 0.635 |
| Random Subspace, CNN-only | 0.305 | 0.321 | 0.206 | 0.227 | 0.262 | 0.182 | 0.426 | 0.609 | 0.612 |
| Anc2Vec Subspace, CNN-only | 0.302 | 0.334 | 0.232 | 0.246 | 0.285 | 0.201 | 0.424 | 0.596 | 0.592 |
| Text Subspace, CNN-only | 0.357 | 0.374 | 0.272 | 0.255 | 0.294 | 0.208 | 0.449 | 0.608 | 0.612 |
| Cooc Subspace, CNN-only | 0.380 | 0.396 | 0.349 | 0.268 | 0.304 | 0.224 | 0.473 | 0.620 | 0.625 |
| Random SemLap50, CNN-only | 0.404 | 0.416 | 0.349 | 0.270 | 0.314 | 0.235 | 0.487 | 0.628 | 0.643 |
| Anc2Vec SemLap50, CNN-only | 0.406 | 0.415 | 0.339 | 0.272 | 0.311 | 0.230 | 0.485 | 0.625 | 0.639 |
| Text SemLap50, CNN-only | 0.397 | 0.407 | 0.326 | 0.269 | 0.309 | 0.228 | 0.473 | 0.624 | 0.632 |
| Cooc SemLap50, CNN-only | 0.381 | 0.398 | 0.346 | 0.270 | 0.308 | 0.226 | 0.467 | 0.622 | 0.628 |
| Shuffled Anc2Vec SemLap50, CNN-only | 0.414 | 0.429 | 0.365 | 0.274 | 0.315 | 0.237 | 0.483 | 0.625 | 0.647 |
| Dense (Baseline), hybrid | 0.598 | 0.590 | 0.542 | 0.355 | 0.377 | 0.290 | 0.558 | 0.655 | 0.673 |
| Dense+Prior, hybrid | 0.598 | 0.594 | **0.557** | 0.353 | 0.376 | 0.289 | 0.556 | 0.658 | 0.677 |
| Random Subspace, hybrid | 0.598 | 0.593 | 0.508 | 0.352 | 0.372 | 0.278 | 0.558 | 0.661 | 0.668 |
| Anc2Vec Subspace, hybrid | 0.599 | 0.589 | 0.516 | 0.344 | 0.364 | 0.280 | 0.549 | 0.652 | 0.664 |
| Text Subspace, hybrid | 0.601 | 0.596 | 0.516 | 0.345 | 0.366 | 0.282 | 0.551 | 0.654 | 0.667 |
| Cooc Subspace, hybrid | 0.604 | 0.604 | **0.557** | **0.356** | 0.378 | 0.289 | 0.553 | 0.655 | 0.672 |
| Random SemLap50, hybrid | 0.603 | 0.601 | 0.541 | 0.352 | 0.374 | 0.289 | 0.560 | 0.665 | **0.683** |
| Anc2Vec SemLap50, hybrid | 0.599 | 0.590 | 0.536 | 0.352 | 0.376 | 0.288 | **0.561** | 0.662 | 0.677 |
| Text SemLap50, hybrid | 0.598 | 0.590 | 0.532 | 0.352 | 0.374 | 0.287 | 0.560 | **0.666** | 0.679 |
| Cooc SemLap50, hybrid | 0.595 | 0.593 | 0.548 | 0.349 | 0.370 | 0.286 | 0.557 | 0.661 | 0.677 |
| Shuffled Anc2Vec SemLap50, hybrid | 0.605 | 0.603 | 0.548 | **0.356** | **0.379** | **0.293** | 0.549 | 0.655 | 0.680 |

### 2.2 Class-Centric True-Path-Propagated AUROC & AUPR (`results_cafa5/class_auc_comparison.csv`)

Evaluated across all `1,074` root-excluded non-empty test GO terms (`161` MF, `752` BP, `161` CC) and the `28` rare test GO terms with $[50, 100)$ positives in `train_part.pkl`:

| Model | `Best_Val_Loss` | `Prop_Class_AUC_All(1074)` | `Prop_Class_AUC_MF` | `Prop_Class_AUC_BP` | `Prop_Class_AUC_CC` | `Prop_Rare_lt100_AUC(28)` | `Prop_Macro_AUPR_All` | `Prop_Rare_lt100_AUPR` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense (Baseline) | 0.02045 | 0.7906 | 0.8874 | 0.7630 | 0.8230 | 0.7778 | **0.1825** | **0.1495** |
| **Dense+Prior** | **0.01984** | **0.8027** | 0.8915 | **0.7780** | **0.8294** | 0.7740 | 0.1745 | 0.0936 |
| Random Subspace | 0.02408 | 0.6213 | 0.6899 | 0.5975 | 0.6640 | 0.5506 | 0.0784 | 0.0185 |
| Anc2Vec Subspace | 0.02282 | 0.7231 | 0.7896 | 0.7103 | 0.7162 | 0.7293 | 0.1014 | 0.0476 |
| Text Subspace | 0.02208 | 0.7571 | 0.8468 | 0.7351 | 0.7702 | 0.7875 | 0.1365 | 0.0821 |
| Cooc Subspace | 0.02082 | 0.7978 | 0.8858 | 0.7753 | 0.8145 | 0.7920 | 0.1595 | 0.0988 |
| Random SemLap50 | 0.02067 | 0.7815 | 0.8863 | 0.7523 | 0.8131 | 0.7215 | 0.1538 | 0.0550 |
| **Anc2Vec SemLap50** | 0.02060 | 0.7968 | **0.8942** | 0.7712 | 0.8185 | 0.8029 | 0.1663 | 0.0952 |
| **Text SemLap50** | 0.02079 | 0.7922 | 0.8867 | 0.7676 | 0.8126 | **0.8032** | 0.1580 | 0.0848 |
| Cooc SemLap50 | 0.02050 | 0.7963 | 0.8873 | 0.7716 | 0.8209 | 0.7919 | 0.1503 | 0.0635 |
| Shuffled Anc2Vec SemLap50 | 0.02072 | 0.7839 | 0.8900 | 0.7531 | 0.8214 | 0.7050 | 0.1597 | 0.0549 |

Full unanchored/anchored `AUPR`, `wAUPR`, `Smin`, frequency-bin breakdowns (`[50, 100)`, `[100, 250)`, `[250, 1000)`, `>= 1000`), and `B = 2,000` paired term- and protein-level bootstrap confidence intervals are committed under `results_cafa5/supplementary/`.

---

## 3. Environment Setup & Reproducibility Guide

### Step 1: Create the Portable Conda Environment & Patch Upstream `Anc2Vec`

```bash
conda env create -f environment.yml
conda activate deepgoplus-cafa5

# Clones https://github.com/aedera/anc2vec at pinned commit d828ad7ce9606e98cd349a5c48d6fc825edcf4c1,
# applies patches/anc2vec_onto_2rel.patch, and verifies onto.py SHA-256 == bae9770a...
./setup_anc2vec.sh
```

### Step 2: Run Out-of-the-Box Code & Committed-Metrics Verification (Zero Binary Download Needed)

Because all 69 per-run CAFA5 summary files (`results_cafa5/*_{mf,bp,cc}.txt`) and CSV/JSON evaluation artifacts are tracked directly in Git, you can immediately verify repository integrity and regenerate `results_cafa5/comparison.csv` on a fresh clone:

```bash
python -B tests/verify_release_cleanroom.py
python -B collect_results.py --dir results_cafa5 --out-csv /tmp/comparison_repro.csv
diff -u results_cafa5/comparison.csv /tmp/comparison_repro.csv
```

### Step 3: Download & Extract External Binary Artifacts (`data/`)

Heavy binary checkpoints, predictions, embeddings, splits, and DIAMOND alignments are distributed outside Git in three modular SHA-256-verified archives at:

**Archive Bundle URL:** `https://drive.google.com/drive/folders/1pbySq578Gc7B86i19SpjmcIK--aIqREC?usp=sharing`

Download `SHA256SUMS.txt` and the required `.tar.gz` archives, verify cryptographic integrity, and extract directly into the repository root:

```bash
# Verify SHA-256 digests of all downloaded archives
sha256sum -c SHA256SUMS.txt

# Extract splits, ontology, CAFA5 IA weights, and 90%-train DIAMOND database/alignments -> data/
tar -xzf v2_splits_and_diamond.tar.gz -C /path/to/DeepGOPlus-CAFA5/

# Extract all 11 test/validation prediction DataFrames + 200-d GO embeddings -> data/
tar -xzf v2_predictions_and_embeddings.tar.gz -C /path/to/DeepGOPlus-CAFA5/

# (Optional) Extract all 11 trained Keras .h5 checkpoints + training_history .csv logs -> data/
tar -xzf v2_checkpoints_11models.tar.gz -C /path/to/DeepGOPlus-CAFA5/
```

### Step 4: Reproduce Full Local CPU Evaluation, Bootstraps & Clean-Room Smoke Suites

With `v2_splits_and_diamond.tar.gz`, `v2_predictions_and_embeddings.tar.gz`, and `v2_checkpoints_11models.tar.gz` extracted into `data/`:

```bash
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1

# 1. Re-evaluate DIAMOND-Only baseline across MF, BP, CC
for o in mf bp cc; do
  python -B evaluate_deepgoplus.py -o "$o" \
    -trdf data/train_part.pkl -tsdf data/test_data.pkl -tf data/terms.pkl \
    -dsf data/test_diamond.res -mf metadata/alphas_diamond_only.json \
    --out-dir results --out-txt "results_cafa5/diamond_only_${o}.txt"
done

# 2. Re-run validation alpha tuning + CNN-only and Hybrid test evaluation for any model tag
#    (tags: dense, dense_prior, random_norm_prior, anc2vec_norm_prior, text_norm_prior,
#     cooc_norm_prior, random_lap50_prior, anc2vec_lap50_prior, text_lap50_prior,
#     cooc_lap50_prior, anc2vec_shuffled_lap50_prior)
FORCE=1 ALLOW_PARALLEL=1 bash eval_head.sh anc2vec_lap50_prior

# 3. Aggregate protein-centric comparison table
python -B collect_results.py --dir results_cafa5 --out-csv results_cafa5/comparison.csv

# 4. Recompute root-excluded & True-Path-propagated class-centric AUROC and AUPR (1,074 all / 28 rare)
python -B eval_class_auc.py \
  --go-file data/go.obo --terms-file data/terms.pkl \
  --train-data-file data/train_part.pkl \
  --out-csv results_cafa5/class_auc_comparison.csv

# 5. Recompute frequency-bin breakdowns & B=2,000 paired term/protein bootstrap tests
python -B eval_supplementary.py \
  --go-file data/go.obo --ia-file data/cafa5_eval/IA_t0.tsv \
  --terms-file data/terms.pkl --train-data-file data/train_part.pkl \
  --test-diamond-file data/test_diamond.res --n-boot 2000 \
  --out-dir results_cafa5/supplementary

# 6. Run full Stage 1 clean-room split-leakage, 2-relation closure, DIAMOND, and training smoke suite
python -B tests/verify_stage1_cleanroom.py
```

---

## 4. Repository Directory Map

```text
DeepGOPlus-CAFA5/
├── README.md                        # Thesis repository guide & verified clean-room v2 results
├── STAGE2_EXECUTION_REPORT.md       # Complete Stage 2 NVIDIA L4 -> local CPU execution report
├── environment.yml                  # Cross-machine portable Conda specification (Python 3.10.22, DIAMOND 2.1.11)
├── requirements_lock.txt            # Exact PyPI runtime package lockfile (CPU-portable, valid pip syntax)
├── setup_anc2vec.sh                 # Clones pinned upstream Anc2Vec & applies strict 2-relation patch
├── patches/
│   └── anc2vec_onto_2rel.patch      # Strict `is_a` + `part_of` patch for anc2vec/train/onto.py
├── deepgoplus.py                    # 1D multi-scale CNN + Dense / Subspace / SemLap training & inference CLI
├── label_emb_head.py                # Keras layers: LabelEmbeddingOutput (Head A) & SemanticLaplacianOutput (Head B)
├── anc2vec_embed.py                 # Strict 2-relation Anc2Vec training, vocabulary alignment, random & shuffle controls
├── text_embed.py                    # PubMedBERT GO definition encoding & 200-d PCA alignment
├── cooc_embed.py                    # Training-only (90%-train) GO co-occurrence PPMI-SVD (200-d) builder
├── sweep_semlap_stage1.py           # Blind validation-only frozen-feature (gamma, lap_lambda) grid sweep
├── pilot_semlap_stage2.py           # Blind validation-only 10% end-to-end confirmation pilot
├── cafa5_to_pandas.py               # CAFA5 raw sequence/annotation parser with strict 2-relation propagation
├── prepare_valid.py                 # Exact-sequence-grouped 90/10 train/validation splitter & 90%-train vocab builder
├── find_alphas.py                   # Validation-only hybrid mixing-weight (alpha_o) grid search
├── evaluate_deepgoplus.py           # CAFA5 IA-weighted wFmax, Fmax, Smin, and anchored/unanchored AUPR evaluator
├── eval_head.sh                     # Per-model validation alpha tuning + CNN-only & Hybrid test evaluation runner
├── collect_results.py               # Summary parser building results_cafa5/comparison.csv
├── eval_class_auc.py                # Root-excluded & True-Path-propagated macro/rare class-centric AUROC & AUPR
├── eval_supplementary.py            # Frequency-bin class metrics & B=2,000 paired bootstrap significance tests
├── stage2_run_manifest.json         # Declarative Stage 2 clean-room execution specification
├── stage2_colab_web.ipynb           # Zero-CLI Google Colab NVIDIA L4 training notebook
├── pack_stage2_for_drive.py         # Clean-room input bundle packer for Google Drive
├── import_stage2_from_drive.py      # SHA-256 Drive output verifier, HDF5/DataFrame importer & local Step 3 runner
├── run_stage2_overnight.py          # Automated Stage 2 orchestrator & local CPU Step 3 runner
├── data/
│   └── clean_data_stats.json        # Frozen Stage 1 split, vocabulary, DIAMOND hygiene & SHA-256 snapshot
├── metadata/
│   ├── alphas_cnn_only.json         # Fixed alpha = 0.0 (CNN-only evaluation)
│   ├── alphas_diamond_only.json     # Fixed alpha = 1.0 (DIAMOND-only evaluation)
│   ├── alphas_start.json            # Initial seed alpha dictionary for validation tuning
│   └── alphas_validation_*.json     # Validation-tuned hybrid alphas for all 11 clean-room v2 models
├── results_cafa5/
│   ├── comparison.csv               # Headline protein-centric wFmax / Fmax / Smin / AUPR / wAUPR table
│   ├── class_auc_comparison.csv     # Headline unpropagated & True-Path-propagated class-centric AUROC / AUPR table
│   ├── *_{mf,bp,cc}.txt             # All 69 per-ontology evaluation summaries (DIAMOND-only + 11 models x 2 modes)
│   ├── stage1_blind_val_sweep.*     # Blind Stage 1a validation sweep records (CSV & JSON)
│   ├── stage2_blind_val_pilot.*     # Blind Stage 1b 10% validation pilot records (CSV & JSON)
│   ├── stage2_execution_summary.json# Complete hardware, timing, hyperparameter & SHA-256 provenance record
│   └── supplementary/               # Full 69-row protein table, 55-row frequency bins & 50-row B=2,000 bootstraps
├── docs/
│   └── remediation/                 # Historical Stage 1 audit, remediation report & Colab Web run instructions
└── tests/
    ├── verify_release_cleanroom.py  # Fast read-only public release & reproducibility verification suite
    └── verify_stage1_cleanroom.py   # Full clean-room split, 2-relation closure, DIAMOND & tiny-batch smoke suite
```

*(Note: `STAGE2_EXECUTION_REPORT.md` is retained at the repository root to preserve the output path contract of `import_stage2_from_drive.py` and `run_stage2_overnight.py`.)*

---

## 5. Attribution, Citations & License

This codebase extends upstream **DeepGOPlus** (Kulmanov & Hoehndorf, 2020) and integrates a strict 2-relation ontology patch against upstream **Anc2Vec** (Edera et al., 2022). See [`LICENSE`](LICENSE) for license terms.

- **DeepGOPlus:** Maxat Kulmanov and Robert Hoehndorf (2020). *DeepGOPlus: improved protein function prediction from sequence.* **Bioinformatics**, 36(2), 422–429. https://doi.org/10.1093/bioinformatics/btz595
- **Anc2Vec:** Alejandro A. Edera, Diego H. Milone, and Georgina Stegmayer (2022). *Anc2Vec: embedding Gene Ontology terms by preserving ancestors relationships.* **Briefings in Bioinformatics**, 23(2), bbac003. https://doi.org/10.1093/bib/bbac003 (`https://github.com/aedera/anc2vec`)
