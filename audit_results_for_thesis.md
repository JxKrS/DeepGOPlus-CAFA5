# DeepGOPlus-CAFA5 Thesis Verification Audit Report (Tier-1 Checks)

- **Repository Commit:** `33bf23f` ([origin](https://github.com/LMC1103/DeepGOPlus-CAFA5.git))
- **Audit Mode:** Strictly read-only CPU verification (`CUDA_VISIBLE_DEVICES=""`); zero existing `.h5`, `.pkl`, dataset, script, or thesis files modified; zero GPU/Colab runs.
- **Parity Verification:** Sparse CAFA5 protein-centric re-evaluation reproduces [comparison.csv](file:///home/luumi/projects/DeepGOPlus-CAFA5/results_cafa5/comparison.csv) across all 7 audited models (CNN-only & Hybrid, MF/BP/CC, Fmax/Smin/AUPR) with `0.000000` maximum rounding error. Class-centric AUROC reproduces [class_auc_comparison.csv](file:///home/luumi/projects/DeepGOPlus-CAFA5/results_cafa5/class_auc_comparison.csv) across all 10 neural models to `< 1e-4`.

---

## Check 1 [P0 — Issue 1]: Stage 2 Pilot Split Independence & Validation vs. Test Attribution

### 1.1 Exact Script, Log, and Split Provenance
- **Stage 2 script:** [pilot_e2e.py](file:///home/luumi/.gemini/antigravity/brain/bfbcc4a1-58c2-4f77-965c-e9cc7221c471/scratch/pilot_e2e.py#L16-L115)
- **Stage 2 output log:** [output.txt](file:///home/luumi/.gemini/antigravity/brain/bfbcc4a1-58c2-4f77-965c-e9cc7221c471/.system_generated/steps/518/output.txt#L40-L114) (`task-518`)
- **Stage 2 CLI invocation:**
  ```bash
  for h in dense_prior random anc2vec; do ~/miniconda3/envs/deepgoplus-cafa5/bin/python /home/luumi/.gemini/antigravity/brain/bfbcc4a1-58c2-4f77-965c-e9cc7221c471/scratch/pilot_e2e.py --head $h --lam 40 --batch-size 64 --epochs 8 --fp16; done
  ```
- **Stage 2 dataset splits (verified deterministically against [train_part.pkl](file:///home/luumi/projects/DeepGOPlus-CAFA5/data/train_part.pkl) & [valid_data.pkl](file:///home/luumi/projects/DeepGOPlus-CAFA5/data/valid_data.pkl)):**
  - `tr_df`: first `12,802` proteins (10% of `train_part`, i.e., `np.random.seed(0); np.random.shuffle` slice `[:128021]` of `data/train_data.pkl`).
  - `va_df`: first `3,000` proteins of the 10% validation split (`valid_data.pkl[:3000]`, slice `[128021:131021]`). `EarlyStopping(monitor='val_bce', patience=3, restore_best_weights=True)` monitored **`va_df` only**.
  - `test_df`: loaded directly from [test_data.pkl](file:///home/luumi/projects/DeepGOPlus-CAFA5/data/test_data.pkl) (`1,673` proteins — **`100%` identical to the final held-out CAFA5 test set**; `0` overlap with `train_data.pkl`).
  - Pilot rare-term subset: `tr_pos < 20` on the `12,802` pilot training split intersects **`81` terms** inside the `1,148`-term test mask (`(te_pos >= 5) & (te_pos <= 1668)`).

### 1.2 Stage 2 Pilot Results (Validation BCE & Test Metrics)

| Stage 2 Pilot Model (`bs=64, max_ep=8, fp16`) | Val BCE (`3,000` prot) | Test BCE (`1,673` prot) | CNN MF Fmax | CNN BP Fmax | CNN CC Fmax | Macro AUROC (`1,148`) | Pilot Rare `<20` AUROC (`81`) | Best Ep | Wall Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense_prior` | **0.02408** | 0.01641 | 0.315 | 0.292 | 0.597 | **0.7076** | **0.6953** | 8 | 710.8 |
| `random (gamma=0.85, lam=40)` | 0.02420 | 0.01642 | **0.318** | 0.292 | 0.599 | 0.7007 | 0.6336 | 8 | 843.5 |
| `anc2vec (gamma=0.85, lam=40)` | 0.02410 | **0.01635** | 0.315 | 0.292 | **0.601** | 0.7052 | 0.6930 | 8 | 835.6 |

- Notice `0.6930 - 0.6336 = +0.0594` (reported as `+0.059 Rare AUROC` in the pilot summary).

### 1.3 Stage 1 Frozen-Feature Probe Attribution
- **Stage 1 script & log:** [probe_heads5b.py](file:///home/luumi/.gemini/antigravity/brain/bfbcc4a1-58c2-4f77-965c-e9cc7221c471/scratch/probe_heads5b.py#L13-L208) and [output.txt](file:///home/luumi/.gemini/antigravity/brain/bfbcc4a1-58c2-4f77-965c-e9cc7221c471/.system_generated/steps/477/output.txt#L38-L162).
- Uses `/tmp/probe_cache_10k.npz` built from `sub_train = train_df.iloc[:10000]`, `sub_valid = valid_df.iloc[:3000]`, and `test_df = data/test_data.pkl` (`1,673` proteins — again `100%` overlap on test evaluation metrics), tuning `gamma=0.85, lambda in {40, 60}`:

| Stage 1 Frozen-Feature Model | Val BCE (`3,000` prot) | Test BCE (`1,673` prot) | CNN MF Fmax | CNN BP Fmax | CNN CC Fmax | Macro AUROC (`1,148`) | Pilot Rare AUROC | Ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Dense(6748) ep35` | 0.02175 | **0.01543** | 0.383 | 0.326 | **0.616** | 0.7575 | 0.7661 | 32 |
| `Random SteepLap (lam=40)` | 0.02197 | 0.01556 | 0.382 | 0.325 | 0.614 | 0.7560 | 0.7477 | 32 |
| `Anc2Vec SteepLap (lam=40)` | 0.02173 | 0.01548 | 0.384 | 0.326 | 0.615 | 0.7623 | 0.7932 | 35 |
| `Text SteepLap (lam=40)` | 0.02178 | 0.01551 | 0.387 | 0.326 | 0.615 | 0.7624 | 0.7935 | 35 |
| `Cooc SteepLap (lam=40)` | **0.02172** | 0.01548 | **0.388** | 0.326 | 0.615 | **0.7629** | 0.7927 | 35 |
| `Random SteepLap (lam=60)` | 0.02205 | 0.01566 | 0.383 | 0.324 | 0.615 | 0.7549 | 0.7365 | 35 |
| `Anc2Vec SteepLap (lam=60)` | 0.02175 | 0.01549 | 0.383 | 0.326 | **0.616** | 0.7627 | 0.7940 | 35 |
| `Text SteepLap (lam=60)` | 0.02181 | 0.01552 | 0.385 | 0.326 | 0.615 | 0.7628 | 0.7942 | 35 |
| `Cooc SteepLap (lam=60)` | 0.02173 | 0.01548 | 0.387 | 0.326 | 0.615 | **0.7637** | **0.7949** | 35 |

### 1.4 Verdict & Required Thesis Disclosure
- **Was there validation-vs-test mislabeling?** Both Stage 1 (`probe_heads5b.py`) and Stage 2 (`pilot_e2e.py`) logged `va` (`3,000` validation proteins) and `te` (`1,673` `data/test_data.pkl` proteins) separately, and `EarlyStopping` only observed `va`.
- **Is `test_df` independent from the final CAFA5 test set?** **No — 100% overlap (`1,673 / 1,673` proteins).** Because both Stage 1 hyperparameter screening (`gamma=0.85, lambda=40` vs `60`, plus Stage 2 gate checks reporting `test BCE (0.01635 vs. 0.01641 and 0.01642)` and `+0.059 Rare AUROC`) inspected `test_data.pkl` metrics prior to launching the full 100% SemLap50 runs (even though validation `va_df` alone could have supported `anc2vec` vs `random`: `0.02410 < 0.02420` in Stage 2 and `0.02173 < 0.02197` in Stage 1), **the thesis MUST explicitly label `"test BCE (0.01635 vs. 0.01641 and 0.01642)"` and `"+0.059 Rare AUROC"` as diagnostic checks evaluated on `data/test_data.pkl` and disclose this test-set reuse during pilot architecture selection** (never claiming that Stage 1/Stage 2 architectural choices were made strictly blind to `test_data.pkl`). Note also that in Stage 2 validation BCE, `dense_prior` (`0.02408`) was still slightly better than `anc2vec` (`0.02410`), whereas `anc2vec` only beat `dense_prior` on `test BCE` (`0.01635` vs `0.01641`) — a further reason to frame Stage 2 strictly as a sanity/gate check on `test_data.pkl`.

---

## Check 2 [P0 — Issue 2]: GO Closure (`with_rels=True` vs. Strict `is_a`+`part_of`) & Sensitivity Re-Scoring

- **`cafaeval` Package Check:** `importlib.util.find_spec("cafaeval")` is `False` (not installed in `deepgoplus-cafa5`).
- **GO OBO Edge Inventory ([go.obo](file:///home/luumi/projects/DeepGOPlus-CAFA5/data/go.obo)):**
  - Total `[Term]` stanzas: `47,417`; Active non-obsolete `[Term]` stanzas: `43,248`; Entries in `Ontology('data/go.obo', with_rels=True).ont` (including resolved `alt_id`s): `46,894`.
  - Edge lines inside `[Term]` stanzas (exact match between raw `[Term]` lines and active non-obsolete `[Term]` stanzas):

| GO Relation Type | Active `[Term]` Edge Count | Included in `with_rels=True` (Thesis Pipeline) | Included in Strict `is_a`+`part_of` (CAFA5 Official) |
|---|---:|---:|---:|
| `is_a` | 69,350 | Yes | Yes |
| `part_of` | 6,851 | Yes | Yes |
| `regulates` | 3,157 | Yes | No |
| `negatively_regulates` | 2,729 | Yes | No |
| `positively_regulates` | 2,718 | Yes | No |
| **Total `[Term]` edges** | **84,805** | **84,805** | **76,201** (`-8,604`, **`-10.15%`**) |

### 2.1 Propagated `(protein, GO)` Pair Counts & Term Impact
- Re-propagating `annotations` with `Ontology('data/go.obo', with_rels=True)` produces **0 mismatches** (`0 / 142,246` and `0 / 1,673`) against stored `prop_annotations` in [train_data.pkl](file:///home/luumi/projects/DeepGOPlus-CAFA5/data/train_data.pkl) and [test_data.pkl](file:///home/luumi/projects/DeepGOPlus-CAFA5/data/test_data.pkl).

| Dataset Split | Proteins | `with_rels=True` Pairs | Strict `is_a`+`part_of` Pairs | Difference | % Reduction |
|---|---:|---:|---:|---:|---:|
| Train 90% ([train_part.pkl](file:///home/luumi/projects/DeepGOPlus-CAFA5/data/train_part.pkl)) | 128,021 | 5,433,865 | 4,823,913 | -609,952 | -11.23% |
| Full Train+Val ([train_data.pkl](file:///home/luumi/projects/DeepGOPlus-CAFA5/data/train_data.pkl)) | 142,246 | 6,039,978 | 5,363,863 | -676,115 | -11.19% |
| Held-Out Test ([test_data.pkl](file:///home/luumi/projects/DeepGOPlus-CAFA5/data/test_data.pkl)) | 1,673 | 44,470 | 40,902 | -3,568 | -8.02% |

- **Affected target terms:**
  - Out of `6,748` vocabulary terms: **`2,902`** (`43.0%`) change positive count in Train+Val (`142,246`); **`765`** (`11.3%`) change positive count in Test (`1,673`).
  - Out of `1,148` evaluated test terms: **`467`** (`40.7%`) change test positive count (`1,080` remain in the strict `(>=5 & <=1668)` natural mask vs. `1,148` under `with_rels=True`).
  - Out of `27` rare terms (`< 100` in full train): **`2`** change test positives: `GO:0006907` (*pinocytosis*, `12 -> 8`) and `GO:0099068` (*postsynapse assembly*, `5 -> 0` — drops completely to `0` strict test positives, leaving **`26`** evaluable rare terms under matched strict test GT!). Under the strict natural mask `(te_strict_pos >= 5) & (tr_strict_pos < 100)`, there are **`27`** rare terms (1 drops out, 1 enters from `[100+]` dropping `< 100`).

### 2.2 CPU Sensitivity Re-Scoring (Protein-Centric CAFA5 Metrics)
- Exact [evaluate_deepgoplus.py](file:///home/luumi/projects/DeepGOPlus-CAFA5/evaluate_deepgoplus.py) protocol re-executed using (a) `with_rels=True` vs. (b) strict `is_a`+`part_of` for training IC, Diamond neighbor propagation, test ground-truth closure, and predicted threshold closure (`alphas` kept identical to validation-tuned JSONs in [metadata/](file:///home/luumi/projects/DeepGOPlus-CAFA5/metadata)).
- **Key finding on MF & CC:** Because GO `regulates` edges target Biological Process terms (0 edges crossing into MF or CC ancestors), **`MF` and `CC` metrics are identical to 6 decimal places under both closures**; only **`BP`** changes!

| Model (CNN-only) | Closure | MF Fmax | MF Smin | MF AUPR | **BP Fmax** | **BP Smin** | **BP AUPR** | CC Fmax | CC Smin | CC AUPR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense (Baseline) | `with_rels=True` | 0.433 | 10.985 | 0.350 | 0.329 | 29.574 | 0.242 | 0.618 | 8.786 | 0.613 |
| Dense (Baseline) | Strict `is_a`+`part_of` | 0.433 | 10.985 | 0.350 | **0.306** (-0.023) | **28.982** | **0.206** (-0.036) | 0.618 | 8.786 | 0.613 |
| Dense+Prior | `with_rels=True` | 0.425 | 10.892 | 0.327 | 0.341 | 29.157 | 0.255 | 0.622 | 8.892 | 0.624 |
| Dense+Prior | Strict `is_a`+`part_of` | 0.425 | 10.892 | 0.327 | **0.319** (-0.022) | **28.467** | **0.220** (-0.035) | 0.622 | 8.892 | 0.624 |
| Anc2Vec Subspace (`norm_prior`) | `with_rels=True` | 0.339 | 12.214 | 0.254 | 0.308 | 29.964 | 0.214 | 0.585 | 9.602 | 0.571 |
| Anc2Vec Subspace (`norm_prior`) | Strict `is_a`+`part_of` | 0.339 | 12.214 | 0.254 | **0.289** (-0.019) | **29.241** | **0.184** (-0.030) | 0.585 | 9.602 | 0.571 |
| Random SemLap50 | `with_rels=True` | 0.396 | 11.320 | 0.297 | 0.337 | 29.297 | 0.244 | 0.625 | 8.920 | 0.626 |
| Random SemLap50 | Strict `is_a`+`part_of` | 0.396 | 11.320 | 0.297 | **0.314** (-0.023) | **28.583** | **0.212** (-0.032) | 0.625 | 8.920 | 0.626 |
| Anc2Vec SemLap50 | `with_rels=True` | 0.406 | 11.319 | 0.293 | 0.338 | 29.271 | 0.250 | 0.625 | 8.927 | 0.623 |
| Anc2Vec SemLap50 | Strict `is_a`+`part_of` | 0.406 | 11.319 | 0.293 | **0.315** (-0.023) | **28.569** | **0.217** (-0.033) | 0.625 | 8.927 | 0.623 |
| Text SemLap50 | `with_rels=True` | 0.397 | 11.322 | 0.293 | 0.339 | 29.212 | 0.251 | 0.621 | 8.938 | 0.620 |
| Text SemLap50 | Strict `is_a`+`part_of` | 0.397 | 11.322 | 0.293 | **0.316** (-0.023) | **28.518** | **0.218** (-0.033) | 0.621 | 8.938 | 0.620 |
| Cooc SemLap50 | `with_rels=True` | 0.397 | 11.388 | 0.297 | 0.340 | 29.151 | 0.253 | 0.618 | 8.973 | 0.623 |
| Cooc SemLap50 | Strict `is_a`+`part_of` | 0.397 | 11.388 | 0.297 | **0.320** (-0.020) | **28.536** | **0.218** (-0.035) | 0.618 | 8.973 | 0.623 |

| Model (Hybrid CNN + Diamond) | Closure | MF Fmax | MF Smin | MF AUPR | **BP Fmax** | **BP Smin** | **BP AUPR** | CC Fmax | CC Smin | CC AUPR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense (Baseline) | `with_rels=True` | 0.612 | 7.706 | 0.540 | 0.406 | 27.332 | 0.315 | 0.660 | 7.764 | 0.669 |
| Dense (Baseline) | Strict `is_a`+`part_of` | 0.612 | 7.706 | 0.540 | **0.388** (-0.018) | **26.450** | **0.287** (-0.028) | 0.660 | 7.764 | 0.669 |
| Dense+Prior | `with_rels=True` | 0.598 | 7.726 | 0.523 | 0.401 | 27.584 | 0.312 | 0.657 | 7.926 | 0.674 |
| Dense+Prior | Strict `is_a`+`part_of` | 0.598 | 7.726 | 0.523 | **0.384** (-0.017) | **26.693** | **0.287** (-0.025) | 0.657 | 7.926 | 0.674 |
| Anc2Vec Subspace (`norm_prior`) | `with_rels=True` | 0.610 | 7.693 | 0.535 | 0.389 | 27.595 | 0.303 | 0.650 | 7.988 | 0.657 |
| Anc2Vec Subspace (`norm_prior`) | Strict `is_a`+`part_of` | 0.610 | 7.693 | 0.535 | **0.373** (-0.016) | **26.679** | **0.278** (-0.025) | 0.650 | 7.988 | 0.657 |
| Random SemLap50 | `with_rels=True` | 0.602 | 7.711 | 0.526 | 0.394 | 27.663 | 0.308 | 0.664 | 7.896 | 0.678 |
| Random SemLap50 | Strict `is_a`+`part_of` | 0.602 | 7.711 | 0.526 | **0.376** (-0.018) | **26.712** | **0.284** (-0.024) | 0.664 | 7.896 | 0.678 |
| Anc2Vec SemLap50 | `with_rels=True` | 0.596 | 7.719 | 0.519 | 0.401 | 27.618 | 0.309 | 0.667 | 7.893 | 0.674 |
| Anc2Vec SemLap50 | Strict `is_a`+`part_of` | 0.596 | 7.719 | 0.519 | **0.384** (-0.017) | **26.676** | **0.284** (-0.025) | 0.667 | 7.893 | 0.674 |
| Text SemLap50 | `with_rels=True` | 0.597 | 7.750 | 0.515 | 0.399 | 27.583 | 0.314 | 0.663 | 7.858 | 0.672 |
| Text SemLap50 | Strict `is_a`+`part_of` | 0.597 | 7.750 | 0.515 | **0.383** (-0.016) | **26.694** | **0.288** (-0.026) | 0.663 | 7.858 | 0.672 |
| Cooc SemLap50 | `with_rels=True` | 0.600 | 7.743 | 0.521 | 0.402 | 27.595 | 0.311 | 0.660 | 7.887 | 0.677 |
| Cooc SemLap50 | Strict `is_a`+`part_of` | 0.600 | 7.743 | 0.521 | **0.383** (-0.019) | **26.667** | **0.285** (-0.026) | 0.660 | 7.887 | 0.677 |

### 2.3 Class-Centric Sensitivity Re-Scoring (`with_rels=True` vs. Strict `is_a`+`part_of`)

| Model | Macro AUROC Full (`1,148`) | Macro AUROC Strict Matched (`1,144`) | Macro AUROC Strict Natural (`1,080`) | Rare AUROC Full (`27`) | Rare AUROC Strict Matched (`26`) | Rare AUROC Strict Natural (`27`) |
|---|---:|---:|---:|---:|---:|---:|
| Dense (Baseline) | 0.7769 | 0.7769 | 0.7771 | 0.7873 | 0.7834 | 0.7888 |
| Dense+Prior | **0.7963** | **0.7947** | **0.7971** | 0.7974 | 0.7957 | 0.7977 |
| Anc2Vec Subspace | 0.7113 | 0.7091 | 0.7112 | 0.7405 | 0.7445 | 0.7441 |
| Random SemLap50 | 0.7718 | 0.7699 | 0.7722 | 0.6567 | 0.6476 | 0.6513 |
| Anc2Vec SemLap50 | 0.7878 | 0.7867 | 0.7890 | **0.8122** | **0.8095** | **0.8102** |
| Text SemLap50 | 0.7896 | 0.7883 | 0.7904 | 0.7946 | 0.7899 | 0.7839 |
| Cooc SemLap50 | 0.7940 | 0.7924 | 0.7938 | 0.7809 | 0.7780 | 0.7808 |

### 2.4 Sensitivity Verdict
- **MF and CC** are completely invariant (`delta = 0.000`).
- **BP shifts systematically downward** (`-0.016` to `-0.023` Fmax; `-0.024` to `-0.036` AUPR) because regulatory ancestor paths are pruned.
- **Model conclusions are highly robust:** Every semantic SemLap50 model continues to beat `Random SemLap50` on BP `Fmax` and overall/rare AUROC (`Anc2Vec SemLap50` retains #1 Rare AUROC at `0.8095–0.8102` vs `Dense+Prior 0.7957–0.7977` and `Random SemLap50 0.6476–0.6513`; under strict CNN-only BP `Fmax`, `Cooc SemLap50` at `0.320` edges out `Dense+Prior` at `0.319`). Note that because the models themselves were trained on `train_data.pkl` targets propagated with `with_rels=True` (following the original `utils.py` DeepGOPlus parser), strict CAFA5 comparison would require re-propagating training targets and retraining, though post-hoc re-scoring shows virtually unchanged comparative conclusions.

---

## Check 3 [P1 — Issue 10]: Untrained GO Roots in `build_semantic_knn` $S_{16}(E)$

### 3.1 Root Term Diagnostics (`terms.pkl`, `N = 6,748`)
All 3 ontology roots reside in the `6,748`-term output vocabulary and receive tiny inverse-frequency adaptive weights (`gamma=0.85` on `train_part.pkl` median `134.0`, `nonroot class_w` min `0.0087`, median `1.1161`, mean `1.0004`, max `1.5903`):

| Root GO ID | Aspect | Vocab Index | `n_pos` (`142k` / `128k` / `1,673`) | In `1,148` Eval Mask? | Adaptive `class_w` | `Anc2Vec` L2 Norm | `Text` L2 Norm | `Cooc` L2 Norm | `Random` L2 Norm |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| `GO:0008150` | `BP` | 1411 | 92,210 / 82,918 / 1,036 | **Yes** | 0.00865 | **0.0940** (`max_abs=0.0117`) | 1.8974 | 0.7204 | 4.4412 |
| `GO:0003674` | `MF` | 526 | 78,637 / 70,767 / 528 | **Yes** | 0.00989 | **0.0948** (`max_abs=0.0117`) | 1.8470 | 0.8349 | 4.5755 |
| `GO:0005575` | `CC` | 712 | 92,912 / 83,640 / 1,007 | **Yes** | 0.00859 | **0.0972** (`max_abs=0.0117`) | 2.1905 | 0.5466 | 4.3250 |
| *Non-root mean* | — | — | — | `1,145` | `mean=1.0004` | **4.3236** | 2.2197 | 2.9439 | 4.1258 |

### 3.2 `S_16(E)` Root-Neighbor Audit Across the 4 Embeddings (`normalize=False`, `topk=16`)
In `Anc2Vec`, the 3 excluded roots retained small near-origin untrained weight vectors (`||e||_2 ~ 0.094–0.097` vs. non-root mean `4.324`; none are identically `0`). Inside [build_semantic_knn](file:///home/luumi/projects/DeepGOPlus-CAFA5/label_emb_head.py#L131-L151), mean-centering (`E_c = E - E.mean(axis=0)`) maps all three near-zero root rows onto `-E_mean` — causing them to cluster tightly together in `-E_mean` direction and attract any non-root term whose centered vector points toward `-E_mean`:

| Embedding (`S_16(E)`) | Non-root (`6,745`) w/ $\ge 1$ Root Neighbor | Per-Root Out-Hits (`BP / MF / CC`) | Mean Root Wt (All `6,745` / Affected) | Max Root Wt | Rare `27` Hits (Term & Wt) | Root In-Degree (`BP / MF / CC`, vs Non-root Mean ~`16`) | Cross-Ont Root In-Edges (`BP / MF / CC`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Anc2Vec** | **261 (`3.87%`)** | **243 / 242 / 230** | **0.00676 / 0.1748** | **0.2154** | **1 (`GO:0052745`, MF; sum wt `0.1825`: BP `0.0610`, MF `0.0609`, CC `0.0607`)** | **245 / 244 / 232** (`nonroot mean=15.90, max=120`) | **245 / 3 / 231** |
| **Text** | 20 (`0.30%`) | 11 / 6 / 6 | 0.00019 / 0.0655 | 0.1282 | 0 (`0.0`) | 13 / 8 / 8 (`mean=16.00`) | 3 / 6 / 5 |
| **Cooc** | 22 (`0.33%`) | 1 / 11 / 17 | 0.00027 / 0.0833 | 0.1672 | 0 (`0.0`) | 2 / 13 / 19 (`mean=16.00`) | 1 / 7 / 5 |
| **Random** | 39 (`0.58%`) | 17 / 10 / 14 | 0.00038 / 0.0659 | 0.1324 | 0 (`0.0`) | 17 / 10 / 14 (`mean=16.00`) | 3 / 9 / 10 |

- **Interpretation:** In `Anc2Vec`, the 3 roots act as `~15x` anomalous hub attractors (`in-degree 232–245`, total incoming weights `15.69 / 15.62 / 14.84`), affecting `261` non-root terms (`3.87%`) across ontologies (`245/245` BP root links and `231/232` CC root links come from other ontologies, nearly all `261` linking to all 3 roots simultaneously with ~0.18 total neighbor weight). Meanwhile, `1` rare term (`GO:0052745`) sits on those hubs. Because only `3.87%` of terms are touched, this explains a localized representation defect rather than a pipeline-breaking bug; filtering roots out of $S_k(E)$ is cleanly noted as future work.

---

## Check 4 [P1 — Issue 4]: Statistical Significance (Paired Bootstrap), Rare AUPR, Rare Counts, & Frequency-Bin AUROC

### 4.1 Paired Bootstrap Results (`B = 2,000`, `np.random.default_rng(0)`, Exact Tie-Aware Weighted AUROC)
Evaluated across both **protein resampling** (`1,673` proteins with replacement) and **GO-term resampling** (`1,148` all-eval terms / `27` rare terms with replacement). Standard two-sided $p$-values are reported both raw ($2 \cdot k_{\min} / B$) and exact continuity/plus-one ($2(k_{\min}+1)/(B+1)$, where `0/2000` crossings yields `p = 0.0010 < 0.001`). Note: across `1,148 x 2,000 = 2,296,000` protein-term evaluations, `2,779` (`0.121%`) pairs hit 0 positives in a single resample (`164 / 54,000 = 0.304%` in the `27` rare terms) and were skipped via `nanmean` without losing any of the `2,000` outer resamples.

#### (a) All Evaluated Test Terms (`1,148` Terms)

| Comparison (`Model A vs Model B`) | Point Delta | Protein Bootstrap 95% CI | Protein $p$ (`raw` / `+1`) | Term Bootstrap 95% CI | Term $p$ (`raw` / `+1`) |
|---|---:|:---:|---:|:---:|---:|
| **Anc2Vec SemLap50** vs **Dense+Prior** | -0.00846 | [-0.01297, -0.00383] | `0.000` / **`0.0010`** (`<0.001`, 0/2000) | [-0.01073, -0.00630] | `0.000` / **`0.0010`** (`<0.001`, 0/2000) |
| **Anc2Vec SemLap50** vs **Random SemLap50** | **+0.01596** | [+0.01156, +0.02019] | `0.000` / **`0.0010`** (`<0.001`, 0/2000) | [+0.01254, +0.01921] | `0.000` / **`0.0010`** (`<0.001`, 0/2000) |
| **Text SemLap50** vs **Random SemLap50** | **+0.01776** | [+0.01374, +0.02198] | `0.000` / **`0.0010`** (`<0.001`, 0/2000) | [+0.01460, +0.02093] | `0.000` / **`0.0010`** (`<0.001`, 0/2000) |
| **Cooc SemLap50** vs **Random SemLap50** | **+0.02212** | [+0.01753, +0.02676] | `0.000` / **`0.0010`** (`<0.001`, 0/2000) | [+0.01893, +0.02524] | `0.000` / **`0.0010`** (`<0.001`, 0/2000) |
| **Cooc SemLap50** vs **Dense+Prior** | -0.00230 | [-0.00714, +0.00243] | `0.348` / `0.3488` (`ns`, 348/2000) | [-0.00447, -0.00007] | `0.044` / `0.0450` (`44/2000`) |

#### (b) Rare GO Terms (`27` Terms with `n_pos_train_full < 100`)

| Comparison (`Model A vs Model B`) | Point Delta | Protein Bootstrap 95% CI | Protein $p$ (`raw` / `+1`) | Term Bootstrap 95% CI | Term $p$ (`raw` / `+1`) |
|---|---:|:---:|---:|:---:|---:|
| **Anc2Vec SemLap50** vs **Dense+Prior** | +0.01479 | [-0.01423, +0.04597] | **`0.339`** / `0.3398` (`ns`, 339/2000) | [-0.02209, +0.05632] | **`0.480`** / `0.4808` (`ns`, 480/2000) |
| **Anc2Vec SemLap50** vs **Random SemLap50** | **+0.15551** | [+0.11997, +0.19277] | `0.000` / **`0.0010`** (`<0.001`, 0/2000) | [+0.10510, +0.20424] | `0.000` / **`0.0010`** (`<0.001`, 0/2000) |
| **Text SemLap50** vs **Random SemLap50** | **+0.13789** | [+0.10457, +0.17373] | `0.000` / **`0.0010`** (`<0.001`, 0/2000) | [+0.09845, +0.17716] | `0.000` / **`0.0010`** (`<0.001`, 0/2000) |
| **Cooc SemLap50** vs **Random SemLap50** | **+0.12423** | [+0.08789, +0.16360] | `0.000` / **`0.0010`** (`<0.001`, 0/2000) | [+0.07173, +0.17675] | `0.000` / **`0.0010`** (`<0.001`, 0/2000) |
| **Cooc SemLap50** vs **Dense+Prior** | -0.01649 | [-0.04320, +0.01317] | `0.247` / `0.2479` (`ns`, 247/2000) | [-0.04624, +0.01359] | `0.273` / `0.2739` (`ns`, 273/2000) |

- **Critical Honest Conclusions from Bootstrap:**
  1. **Every semantic SemLap50 variant strongly and significantly outperforms `Random SemLap50`** across both all `1,148` terms (`p < 0.001`) and `27` rare terms (`+0.124` to `+0.156` Rare AUROC, `p < 0.001`). That confirms semantic neighbor structure—not the Laplacian prior alone—drives rare-term and global ranking gains.
  2. **`Cooc SemLap50` matches `Dense+Prior` on global Macro AUROC** (statistically indistinguishable over proteins: `p = 0.348`).
  3. **However, `Anc2Vec SemLap50`'s `+0.0148` Rare AUROC edge over `Dense+Prior` (`0.8122` vs `0.7974`) is NOT statistically significant** (`p = 0.339` protein bootstrap, `p = 0.480` term bootstrap), due to small rare sample size (`27` terms, `5–14` test positives each).

### 4.2 Rare-Term Macro AUPR & All-Term Macro AUPR (All 10 Models in [eval_class_auc.py](file:///home/luumi/projects/DeepGOPlus-CAFA5/eval_class_auc.py))

| Model | Macro AUROC (`1,148`) | Macro AUPR (`1,148`) | Rare AUROC (`27`) | Rare Macro AUPR (`27`) |
|---|---:|---:|---:|---:|
| `DeepGOPlus dense (orig)` | 0.7769 | **0.1759** | 0.7873 | **0.1886** |
| `DeepGOPlus dense+prior` | **0.7963** | 0.1692 | 0.7974 | **0.1350** |
| `Random subspace (old)` | 0.6183 | 0.0703 | 0.5395 | 0.0135 |
| `Anc2vec subspace (old)` | 0.7113 | 0.1086 | 0.7405 | 0.0752 |
| `Text subspace (old)` | 0.7432 | 0.1066 | 0.7684 | 0.0592 |
| `Cooc subspace (old)` | 0.7807 | 0.1451 | 0.8081 | 0.0964 |
| `Random SemLap50 (fixed)` | 0.7718 | 0.1319 | 0.6567 | 0.0388 |
| `Anc2vec SemLap50 (fixed)` | 0.7878 | 0.1462 | **0.8122** | **0.0785** |
| `Text SemLap50 (fixed)` | 0.7896 | 0.1416 | 0.7946 | 0.0627 |
| `Cooc SemLap50 (fixed)` | 0.7940 | 0.1490 | 0.7809 | **0.0836** |

- **Crucial finding:** While `Anc2Vec SemLap50` achieves the top **Rare AUROC** (`0.8122`), **Rare Macro AUPR drops substantially** (`0.0785` vs. `Dense (orig)` **`0.1886`** and `Dense+Prior` **`0.1350`**), and `Cooc SemLap50` / `Text SemLap50` also score `0.0836` / `0.0627`. With `0.3–0.8%` base rates (`5–14` positives among `1,673` proteins), AUPR is dominated by high-precision ordering in the extreme top tail, where strong Laplacian weight shrinkage (`gamma=0.85, lam=50`) improves overall rank separation (AUROC) while attenuating crisp high-confidence positive peaks (AUPR).

### 4.3 Distribution of `n_pos_train` & `n_pos_test` Across the `27` Rare Terms
- Summary statistics (`27` terms defined by `eval_class_auc.py`: `tr_pos_full < 100` & `5 <= te_pos <= 1668`):
  - **Train 90% (`128,021` proteins):** `min = 45`, `p25 = 59.0`, `median = 64.0`, `mean = 65.93`, `max = 86`
  - **Full Train+Val (`142,246` proteins):** `min = 54`, `p25 = 66.0`, `median = 72.0`, `mean = 74.56`, `max = 96`
  - **Test (`1,673` proteins, `with_rels=True`):** `min = 5`, `p25 = 5.0`, `median = 7.0`, `mean = 6.89`, `max = 14`

| GO ID | Term Name | Aspect | `n_pos` Train (`128k`) | `n_pos` Full (`142k`) | `n_pos` Test (Full) | `n_pos` Test (Strict) |
|---|---|---|---:|---:|---:|---:|
| `GO:0005242` | inward rectifier potassium channel activity | MF | 62 | 70 | 8 | 8 |
| `GO:0006743` | ubiquinone metabolic process | BP | 74 | 85 | 5 | 5 |
| `GO:0006744` | ubiquinone biosynthetic process | BP | 71 | 82 | 5 | 5 |
| `GO:0006907` | pinocytosis | BP | 84 | 96 | 12 | **8** |
| `GO:0006995` | cellular response to nitrogen starvation | BP | 56 | 66 | 5 | 5 |
| `GO:0008235` | metalloexopeptidase activity | MF | 84 | 91 | 5 | 5 |
| `GO:0009226` | nucleotide-sugar biosynthetic process | BP | 76 | 88 | 5 | 5 |
| `GO:0009435` | NAD biosynthetic process | BP | **45** | 54 | 6 | 6 |
| `GO:0009846` | pollen germination | BP | 56 | 69 | 5 | 5 |
| `GO:0010114` | response to red light | BP | 64 | 71 | 6 | 6 |
| `GO:0016755` | aminoacyltransferase activity | MF | 51 | 59 | 14 | 14 |
| `GO:0019336` | phenol-containing compound catabolic process | BP | 61 | 66 | 7 | 7 |
| `GO:0019359` | nicotinamide nucleotide biosynthetic process | BP | 65 | 76 | 8 | 8 |
| `GO:0019363` | pyridine nucleotide biosynthetic process | BP | 69 | 80 | 8 | 8 |
| `GO:0035670` | plant-type ovary development | BP | 60 | 65 | 7 | 7 |
| `GO:0042219` | cellular modified amino acid catabolic process | BP | 86 | 91 | 8 | 8 |
| `GO:0042403` | thyroid hormone metabolic process | BP | **49** | 54 | 7 | 7 |
| `GO:0042545` | cell wall modification | BP | 72 | 81 | 5 | 5 |
| `GO:0043562` | cellular response to nitrogen levels | BP | 68 | 79 | 5 | 5 |
| `GO:0048440` | carpel development | BP | 83 | 90 | 7 | 7 |
| `GO:0048481` | plant ovule development | BP | 59 | 63 | 7 | 7 |
| `GO:0052745` | inositol phosphate phosphatase activity | MF | 63 | 68 | 8 | 8 |
| `GO:0090406` | pollen tube | CC | 81 | 88 | 7 | 7 |
| `GO:0097009` | energy homeostasis | BP | 59 | 66 | 6 | 6 |
| `GO:0098576` | lumenal side of membrane | CC | 57 | 66 | 6 | 6 |
| `GO:0099068` | postsynapse assembly | BP | 60 | 72 | 5 | **0** |
| `GO:0120316` | sperm flagellum assembly | BP | 65 | 77 | 9 | 9 |

### 4.4 Macro AUROC by Training-Frequency Bin (`1,145` Non-Root Evaluated Test Terms)
Because all 3 GO roots (`GO:0008150`, `GO:0003674`, `GO:0005575`) fall inside the `1,148`-term mask (`1,036 / 528 / 1,007 <= 1,668` test positives), excluding roots yields exactly **`1,145`** non-root evaluated test terms. Bin counts using `n_pos` in [train_data.pkl](file:///home/luumi/projects/DeepGOPlus-CAFA5/data/train_data.pkl) (`142,246`, where the `>= 50` selection filter holds): `[50–99]: 27`, `[100–249]: 66`, `[250–999]: 361`, `[>=1,000]: 691` (sum = `1,145`).

| Model | `[50–99]` (`n=27`) | `[100–249]` (`n=66`) | `[250–999]` (`n=361`) | `[>=1,000]` (`n=691`) | Non-Root All (`n=1,145`) |
|---|---:|---:|---:|---:|---:|
| `DeepGOPlus dense (orig)` | 0.7873 | 0.8228 | 0.8213 | 0.7497 | 0.7774 |
| `DeepGOPlus dense+prior` | 0.7974 | **0.8414** | **0.8378** | 0.7710 | **0.7967** |
| `Random SemLap50` | 0.6567 | 0.7362 | 0.8007 | 0.7653 | 0.7722 |
| **`Anc2Vec SemLap50`** | **0.8122** | 0.8254 | 0.8219 | 0.7662 | 0.7882 |
| **`Text SemLap50`** | 0.7946 | 0.8263 | 0.8217 | 0.7699 | 0.7901 |
| **`Cooc SemLap50`** | 0.7809 | 0.8356 | 0.8316 | **0.7715** | 0.7944 |
| *Legacy Subspace (ref.)* | | | | | |
| `Random subspace` | 0.5395 | 0.5928 | 0.6007 | 0.6331 | 0.6184 |
| `Anc2Vec subspace` | 0.7405 | 0.7344 | 0.7336 | 0.6968 | 0.7116 |
| `Text subspace` | 0.7684 | 0.7738 | 0.7741 | 0.7240 | 0.7437 |
| `Cooc subspace` | 0.8081 | 0.8399 | 0.8166 | 0.7559 | 0.7811 |

*(Cross-check binning on 90% [train_part.pkl](file:///home/luumi/projects/DeepGOPlus-CAFA5/data/train_part.pkl): `<50` (`n=2`), `50–99` (`n=28`), `100–249` (`n=75`), `250–999` (`n=391`), `1,000+` (`n=649`), preserving the exact same crossover: `Anc2Vec SemLap50` leads `<100` while `Dense+Prior` leads `[100–999]` and `Cooc SemLap50` leads `[>=1,000]`.)*

---

## Check 5 [P1 — Issue 6]: Complete Evaluation Protocol Parameters & Test Aspect Counts

### 5.1 Protein-Centric Parameters ([evaluate_deepgoplus.py](file:///home/luumi/projects/DeepGOPlus-CAFA5/evaluate_deepgoplus.py) & [find_alphas.py](file:///home/luumi/projects/DeepGOPlus-CAFA5/find_alphas.py))
- **Threshold grid:** `100` evenly spaced thresholds `t / 100.0` for `t in range(1, 101)` (`0.01, 0.02, ..., 1.00`, step `0.01`).
- **Prediction propagation:** Binary **post-threshold propagation** — `score >= threshold` selects active predicted GO IDs, then `go_rels.get_anchestors(go_id)` adds all ancestors before intersecting with `go_set = NAMESPACES[ont] \ {FUNC_DICT[ont]}` (score-level `max` propagation prior to thresholding is commented out in lines 155–165). Note: mathematical equivalence holds between threshold-then-closure and max-propagate-then-threshold.
- **Information Content (IC / IA):** Dynamically computed as $\text{IC}(t) = \log_2 \left(\frac{\min_{p \in \text{parents}(t)} \text{cnt}(p)}{\text{cnt}(t)}\right)$ inside [utils.py](file:///home/luumi/projects/DeepGOPlus-CAFA5/utils.py#L52-L64) over `train_data.pkl['prop_annotations']` (`142,246` proteins) — **NOT** loaded from CAFA5 external [IA_t0.tsv](file:///home/luumi/projects/DeepGOPlus-CAFA5/data/cafa5_eval/IA_t0.tsv).
- **Protein-centric AUPR:** Trapezoidal rule (`np.trapezoid` / `np.trapz(precisions, recalls)`) sorted ascending by recall across the `100` threshold operating points.
- **Alpha tuning ([find_alphas.py](file:///home/luumi/projects/DeepGOPlus-CAFA5/find_alphas.py)):** Grid `0.45..0.74` (step `0.01`), seeded `2,000`-protein random validation subsample (`--max-proteins 2000`, `seed=0`), BlastKNN computed from [train_part.pkl](file:///home/luumi/projects/DeepGOPlus-CAFA5/data/train_part.pkl) via [valid_diamond.res](file:///home/luumi/projects/DeepGOPlus-CAFA5/data/valid_diamond.res), minimizing `smin / div - fmax - aupr` (`div = 15, 40, 10` for `mf, bp, cc`).
- **Tuned `alpha` values in [metadata/](file:///home/luumi/projects/DeepGOPlus-CAFA5/metadata):**
  - `Dense (Baseline)`: `{mf: 0.69, bp: 0.66, cc: 0.51}`
  - `Dense+Prior`: `{mf: 0.54, bp: 0.66, cc: 0.48}`
  - `Anc2Vec Subspace (norm_prior)`: `{mf: 0.72, bp: 0.74, cc: 0.63}` (`v0`: `{mf: 0.74, bp: 0.71, cc: 0.73}`)
  - `Random / Anc2Vec / Text / Cooc SemLap50`: `{0.58, 0.68, 0.52}` / `{0.55, 0.69, 0.56}` / `{0.52, 0.64, 0.55}` / `{0.58, 0.69, 0.49}`

### 5.2 Class-Centric Parameters ([eval_class_auc.py](file:///home/luumi/projects/DeepGOPlus-CAFA5/eval_class_auc.py))
- Raw unpropagated CNN scores `(1673, 6748)` directly vs. `test_data.pkl['prop_annotations']`.
- Evaluable term filter: `(te_pos >= 5) & (te_pos <= 1668)` -> **`1,148` terms** (`1,145` non-root + `3` roots).
- Aspect breakdown in `1,148` (`Class_AUC_MF/BP/CC`) vs. `Rare_lt100_AUC(27)` (`tr_pos < 100` measured on all `142,246` proteins in `train_data.pkl`).

### 5.3 Test Aspect Ground-Truth Coverage (`1,673` Held-Out Proteins in [test_data.pkl](file:///home/luumi/projects/DeepGOPlus-CAFA5/data/test_data.pkl))

| Aspect | Non-Root Ontology Size (`go.obo`) | Test Proteins w/ $\ge 1$ Non-Root GT | Unique Non-Root Test GT Terms (`with_rels=True`) | Unique Test GT Terms in `6,748` CNN Vocab (`with_rels=True`) | Strict `is_a`+`part_of` Unique Test GT Terms (In `6,748` Vocab) |
|---|---:|---:|---:|---:|---:|
| **MF** | 12,408 | **528** (`31.56%`) | **759** | 461 | 759 (461) |
| **BP** | 30,191 | **1,036** (`61.92%`) | **3,379** | 2,626 | **3,211** (**2,497**) |
| **CC** | 4,292 | **1,007** (`60.19%`) | **469** | 374 | 469 (374) |

---

## Check 6 [P2 — Issue 14]: Sequence Truncation (`> 2,000` aa) & Cloud Compute / Laplacian Runtime Overhead

### 6.1 Sequence Length & Truncation Audit (`MAXLEN = 2000`)

| Split File | Proteins | `> 2,000` aa (Truncated) | `%` Truncated | Min | Median | Mean | 95th Pct | Max Length |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [train_part.pkl](file:///home/luumi/projects/DeepGOPlus-CAFA5/data/train_part.pkl) (`90%` Train) | 128,021 | **2,893** | **2.26%** | 3 | 410.0 | 553.9 | 1,434.0 | **35,375** |
| [valid_data.pkl](file:///home/luumi/projects/DeepGOPlus-CAFA5/data/valid_data.pkl) (`10%` Val) | 14,225 | **326** | **2.29%** | 7 | 415.0 | 551.7 | 1,444.8 | **18,641** |
| [train_data.pkl](file:///home/luumi/projects/DeepGOPlus-CAFA5/data/train_data.pkl) (`100%`) | 142,246 | **3,219** | **2.26%** | 3 | 411.0 | 553.6 | 1,435.0 | **35,375** |
| [test_data.pkl](file:///home/luumi/projects/DeepGOPlus-CAFA5/data/test_data.pkl) (Held-Out Test) | 1,673 | **20** | **1.20%** | 25 | 382.0 | 483.6 | 1,211.2 | **5,005** |

### 6.2 Observed Wall-Clock Training Time & SemLap50 Overhead
All full-scale (`128,021` train / `14,225` val) SemLap50 and `Dense+Prior` runs used `-bs 64 -e 12 --patience 4 --fp16 --seed 1` (`2,000` steps/epoch):

| Model Run | Hardware & Precision | Epochs Run (Best Ep / Val Loss) | Observed Per-Epoch Times (s) | Steady Ep 2+ Mean (s/ep) | Step Time (ms/step) | Total Train Time | Steady Overhead vs `Dense+Prior` L4 |
|---|---|---|---:|---:|---:|---:|---:|
| `Dense+Prior` | Colab L4 (FP16, `bs=64`) | 8 (Ep 4, `0.02029`) | `[461, 445, 445, 444, 443, 443, 443, 443]` | **443.7 s** | 221–230 | 3,567 s (`59.5 min`) | `1.00x` (baseline) |
| `Text SemLap50` | Colab L4 (FP16, `bs=64`) | 8 (Ep 4, `0.02094`) | `[574, 558, 558, 558, 556, 556, 556, 556]` | **556.9 s** | 278–287 | 4,472 s (`74.5 min`) | **+25.5%** (+113 s/ep) |
| `Cooc SemLap50` | Colab L4 (FP16, `bs=64`) | 8 (Ep 4, `0.02065`) | `[571, 555, 555, 555, 553, 553, 553, 553]` | **553.9 s** | 276–285 | 4,448 s (`74.1 min`) | **+24.8%** (+110 s/ep) |
| `Random SemLap50` | Colab L4 (FP16, `bs=64`) | 8 (Ep 4, `0.02144`) | `[591, 576, 575, 575, 573, 574, 574, 574]` | **574.4 s** | 287–295 | 4,612 s (`76.9 min`) | **+29.5%** (+131 s/ep) |
| `Anc2Vec SemLap50` *(partial)* | Colab L4 (FP16, `bs=64`) | 3 *(disconnected)* | `[570, 554, 554]` | **554.0 s** | 277–285 | — | **+24.9%** (+110 s/ep) |
| `Anc2Vec SemLap50` *(final)* | Colab A100 (FP16, `bs=64`) | 8 (Ep 4, `0.02082`) | `[319, 301, 300, 299, 298, 297, 297, 297]` | **298.4 s** | 148–160 | 2,408 s (`40.1 min`) | `0.67x` of L4 Dense |
| `Dense (Baseline)` | Local RTX 4060 (FP32, `bs=16`) | 9 (Ep 3, `0.02051`) | `[2956, 3166, 3022, 2915, 3252, 3176, 2920, 2890, 2889]` | **3,020.7 s** | 361–406 | 27,186 s (`7.55 h`) | *(8,002 steps/ep)* |

- On Colab Pro L4, computing `tf.sparse.sparse_dense_matmul(S_16, W)` at every optimizer step adds **~25–29% (`+110–131 s/epoch`)** wall-clock training overhead, and **0% inference overhead** (validation/test executes standard `Dense + sigmoid`).

---

## Check 7 [P2 — Issues 11 & 12]: Pre-Split `>= 50` Filtering Drift & `S_16(E)` GO-DAG Edge Overlap

### 7.1 Pre-Split Filtering Drift ([deepgoplus_data.py](file:///home/luumi/projects/DeepGOPlus-CAFA5/deepgoplus_data.py) vs. 90% [train_part.pkl](file:///home/luumi/projects/DeepGOPlus-CAFA5/data/train_part.pkl))
Because `terms.pkl` (`6,748` terms) filtered `cnt >= 50` across all `142,246` proteins prior to the 90/10 split (`min = 50` in `train_data.pkl`):
- In the `90%` training split (`128,021` proteins), **`408 / 6,748` (`6.05%`)** target terms fall below `50` training positives (`min = 41`, `median = 134`).
- In the `1,148`-term evaluated test mask, **`2 / 1,148`** terms (and **`2 / 27`** rare terms) fall below `50` training positives in `train_part.pkl`:
  - `GO:0009435` (*NAD biosynthetic process*, `45` in `train_part`, `54` full, `6` test)
  - `GO:0042403` (*thyroid hormone metabolic process*, `49` in `train_part`, `54` full, `7` test)

### 7.2 Structural Alignment Between `S_16(E)` and the GO DAG (`6,748 x 16 = 107,968` Directed Positive Edges)
Every row of `S_16(E)` across all 4 embeddings has `16` strictly positive edges (`0` zero rows, `107,968` total directed edges, total row-normalized weight sum = `6,748.0`):

#### Under Strict GO DAG (`is_a` + `part_of`)

| Embedding | Ancestor % (Cnt / Wt) | Direct Parent % (Cnt / Wt) | Descendant % (Cnt / Wt) | Direct Child % (Cnt / Wt) | **Total Anc/Desc % (Cnt / Wt)** | **Same-Ont Non-Anc % (Cnt / Wt)** | **Same-Ont Total %** | **Cross-Ont % (Cnt / Wt)** | Cross Breakdown (`BP<->MF` / `BP<->CC` / `CC<->MF` %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Anc2Vec** | 15.32 / 16.15 | 7.84 / 8.76 | 15.39 / 16.44 | 7.80 / 8.76 | **30.70 / 32.59** | **68.80 / 66.90** | **99.50%** | **0.50 / 0.50** | 0.25 / 0.01 / 0.23 |
| **Text** | 7.59 / 8.15 | 4.62 / 5.17 | 7.40 / 7.97 | 4.52 / 5.06 | **14.98 / 16.12** | **75.68 / 74.82** | **90.66%** | **9.34 / 9.06** | 3.83 / 4.41 / 1.10 |
| **Cooc** | 13.68 / 15.29 | 7.04 / 8.56 | 11.43 / 12.88 | 6.39 / 7.69 | **25.11 / 28.17** | **56.64 / 54.66** | **81.76%** | **18.24 / 17.16** | 8.87 / 6.73 / 2.65 |
| **Random** | 0.16 / 0.16 | 0.03 / 0.03 | 0.17 / 0.16 | 0.03 / 0.03 | **0.33 / 0.32** | **61.53 / 61.52** | **61.86%** | **38.14 / 38.16** | 19.58 / 15.91 / 2.66 |

#### Under Full GO DAG (`with_rels=True`, including `regulates`)

| Embedding | Ancestor % (Cnt / Wt) | Direct Parent % (Cnt / Wt) | Descendant % (Cnt / Wt) | Direct Child % (Cnt / Wt) | **Total Anc/Desc % (Cnt / Wt)** | **Same-Ont Non-Anc % (Cnt / Wt)** | **Same-Ont Total %** | **Cross-Ont % (Cnt / Wt)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Anc2Vec** | 16.91 / 17.76 | 8.72 / 9.69 | 17.70 / 18.87 | 8.85 / 9.93 | **34.61 / 36.64** | 64.89 / 62.86 | **99.50%** | 0.50 / 0.50 |
| **Text** | 7.96 / 8.57 | 4.84 / 5.43 | 7.87 / 8.48 | 4.80 / 5.39 | **15.83 / 17.05** | 74.83 / 73.89 | **90.66%** | 9.34 / 9.06 |
| **Cooc** | 16.35 / 18.24 | 8.20 / 9.99 | 13.52 / 15.21 | 7.40 / 8.91 | **29.87 / 33.46** | 51.89 / 49.38 | **81.76%** | 18.24 / 17.16 |
| **Random** | 0.18 / 0.18 | 0.03 / 0.03 | 0.19 / 0.18 | 0.03 / 0.03 | **0.37 / 0.37** | 61.49 / 61.47 | **61.86%** | 38.14 / 38.16 |

- **Interpretation:** `Anc2Vec` places **`99.50%`** of neighbors within the same sub-ontology and **`30.7%–34.6%`** on direct/transitive ancestor-descendant pairs; `Cooc` captures **`18.24%`** cross-ontology biological coupling (`8.87% BP<->MF`, `6.73% BP<->CC`) alongside **`25.1%–29.9%`** ancestor-descendant links (explaining its strong overall AUROC); `Text` lies in between (`90.66%` same-ontology, `15–16%` ancestor-descendant); `Random` behaves as an ontology-blind baseline (`38.14%` cross-ontology, `0.3%` ancestor-descendant).

---

## Check 8 [P2 — Issue 13]: Reproducibility Metadata, Checksums, & Exact CLI Commands

### 8.1 Git, Runtime, and SHA-256 Registry
- **Git Commit / Remote:** `33bf23f` — `https://github.com/LMC1103/DeepGOPlus-CAFA5.git`
- **Conda Environment (`deepgoplus-cafa5`):**
  - `Python 3.10.22` | `TensorFlow 2.15.1` | `NumPy 1.23.5` | `pandas 1.5.3` | `SciPy 1.15.3` | `scikit-learn 1.7.2` | `h5py 3.16.0` | `cafaeval` installed: `False`
- **Artifact SHA-256 Checksums:**

| File | 12-Char Prefix | Full SHA-256 Digest |
|---|---|---|
| [go.obo](file:///home/luumi/projects/DeepGOPlus-CAFA5/data/go.obo) | `0c0062efbb1b` | `0c0062efbb1b199a6a54e62c0c48ff0038d39173aecc7edfab66a20090d5ec2d` |
| [terms.pkl](file:///home/luumi/projects/DeepGOPlus-CAFA5/data/terms.pkl) | `79287b88c383` | `79287b88c38381d98d0ae7648bf27e30cabebda6b20f42b5ed7174e943bbd35f` |
| [train_data.pkl](file:///home/luumi/projects/DeepGOPlus-CAFA5/data/train_data.pkl) | `7cf13bbfb2e1` | `7cf13bbfb2e1a3df4cdb1a3e7a6dd0e7a7467e5e1a18b0bdb58b5f73e1b0b3ad` |
| [test_data.pkl](file:///home/luumi/projects/DeepGOPlus-CAFA5/data/test_data.pkl) | `25449a8154a6` | `25449a8154a6ea5bf1e74b6d0c92a9b19fd2ff1ec88b8b62f3b61caa3364e76e` |
| [comparison.csv](file:///home/luumi/projects/DeepGOPlus-CAFA5/results_cafa5/comparison.csv) | `0667c8aeba35` | `0667c8aeba3505a9fe3f85d984383c97878baca3f449ad431ec2361813ed647b` |
| [class_auc_comparison.csv](file:///home/luumi/projects/DeepGOPlus-CAFA5/results_cafa5/class_auc_comparison.csv) | `42c05b2ea4c9` | `42c05b2ea4c9797d906d163cbfdb3a28c8fb02616bfd82886b5edc589f724e28` |

### 8.2 Exact CLI Commands to Reproduce Tables 5.1, 5.2, and 5.3

1. **Data preparation ([run_cafa5_training.sh](file:///home/luumi/projects/DeepGOPlus-CAFA5/run_cafa5_training.sh)):**
   ```bash
   python -u cafa5_to_pandas.py train && python -u deepgoplus_data.py && python -u cafa5_to_pandas.py test --eval-file data/cafa5_eval/eval_terms_no_knowledge_2025_03.tsv && python -u prepare_valid.py
   ```

2. **Model training (note: `--head-mode` now defaults to `laplacian`, so reproducing legacy subspace models on commit `33bf23f` requires `--head-mode subspace`):**
   - **Original Dense Baseline (`Table 5.1` / `5.3`):**
     ```bash
     python -u deepgoplus.py --batch-size 16
     ```
   - **Matched Dense+Prior (`Table 5.1–5.3`):**
     ```bash
     python -u deepgoplus.py --head dense --bias-init prior --seed 1 --batch-size 64 --epochs 12 --patience 4 --fp16
     ```
   - **SemLap50 Heads (`Random`, `Anc2Vec`, `Text`, `Cooc`, `Table 5.1–5.3`):**
     ```bash
     for H in random anc2vec text cooc; do python -u deepgoplus.py --head "$H" --head-mode laplacian --lap-lambda 50 --lap-topk 16 --bias-init prior --seed 1 --batch-size 64 --epochs 12 --patience 4 --fp16; done
     ```
   - **Legacy Low-Rank Subspace Heads (`_norm_prior`, `Table 5.1–5.3`):**
     ```bash
     for H in random anc2vec text cooc; do python -u deepgoplus.py --head "$H" --head-mode subspace --normalize-embeddings --bias-init prior --seed 1 --batch-size 16 --epochs 12; done
     ```
   - **Legacy `Anc2Vec head v0`:**
     ```bash
     python -u deepgoplus.py --head anc2vec --head-mode subspace --seed 1 --batch-size 16 --epochs 12
     ```

3. **Alpha tuning, Protein-Centric Evaluation (`Tables 5.1–5.2`), & Class-Centric Table (`Table 5.3`):**
   - Generate validation predictions and run alpha tuning + test evaluation for any trained head `<TAG>` via [eval_head.sh](file:///home/luumi/projects/DeepGOPlus-CAFA5/eval_head.sh) (`predict_valid.py` + `find_alphas.py -mp 2000` + `evaluate_deepgoplus.py`), plus `Diamond-only` / `CNN-only` baseline via `evaluate_deepgoplus.py`:
     ```bash
     for o in mf bp cc; do python evaluate_deepgoplus.py -o "$o" -tsdf data/predictions.pkl -mf metadata/alphas_diamond_only.json > "results_cafa5/diamond_only_${o}.txt"; python evaluate_deepgoplus.py -o "$o" -tsdf data/predictions.pkl -mf metadata/alphas_cnn_only.json > "results_cafa5/cnn_only_${o}.txt"; done
     ```
   - **Reproduce [comparison.csv](file:///home/luumi/projects/DeepGOPlus-CAFA5/results_cafa5/comparison.csv) (`Tables 5.1–5.2`):**
     ```bash
     python collect_results.py
     ```
   - **Reproduce [class_auc_comparison.csv](file:///home/luumi/projects/DeepGOPlus-CAFA5/results_cafa5/class_auc_comparison.csv) (`Table 5.3`):**
     ```bash
     python eval_class_auc.py
     ```
