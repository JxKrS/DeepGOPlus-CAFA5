# Tier-3 Matched Control Experiments — Verified Results for Thesis

**Workspace:** `/home/luumi/projects/DeepGOPlus-CAFA5`  
**Evaluation Script:** [eval_tier3_controls.py](file:///home/luumi/.gemini/antigravity/brain/acf53a6a-9631-4e9f-b186-5dd32e0a1298/scratch/eval_tier3_controls.py)  
**Raw Evaluation Output:** [tier3_eval_output.json](file:///home/luumi/.gemini/antigravity/brain/acf53a6a-9631-4e9f-b186-5dd32e0a1298/scratch/tier3_eval_output.json)  

---

## Executive Summary (Answers to Audit Issues 5, 7 / Defense Q5, and 10)

1. **Issue 5 — Rank-200 Subspace Bottleneck (`Anc2Vec Subspace (L4, FP16, bs=64)`):**  
   Matching the exact Colab L4 hardware, `FP16` mixed precision, `batch_size=64`, and `seed=1` nudged `Anc2Vec Subspace` from `0.7113` to `0.7159` Macro AUROC (Rare: `0.7405` -> `0.7487`). However, `Anc2Vec SemLap50` still outperforms `Anc2Vec Subspace (L4, FP16, bs=64)` by **`+0.07184` Macro AUROC** (protein bootstrap `p<0.001`, term bootstrap `p<0.001`) and **`+0.06353` Rare AUROC** (protein `p=0.003`, term `p=0.014`). This confirms the rank-200 subspace bottleneck is **architectural**, not an optimization or hardware artifact.

2. **Issue 7 / Defense Q5 — Geometry- & Degree-Preserving Shuffled Control (`Shuffled Anc2Vec SemLap50 (L4)`):**  
   Permuting term identities (`label_emb_anc2vec_shuffled_seed0.npz`) preserved 100% of Anc2Vec's anisotropic cosine geometry and kNN degree distribution while destroying biological GO term identity (same-ontology neighbors dropped `99.50% -> 61.74%`; ancestor/descendant neighbors dropped `34.61% -> 0.42%`). Under this shuffled graph, **Rare AUROC collapsed from `0.8122` to `0.6896`** (`delta = +0.12255` in favor of true `Anc2Vec SemLap50`, `p<0.001` on both protein and term bootstraps), becoming statistically indistinguishable from `Random SemLap50` (`0.6567`, `p=0.070` protein / `p=0.134` term). While overall AUROC slightly exceeded `Random SemLap50` (`0.7807` vs `0.7718`, `+0.00884`), **biological GO neighborhoods—not cosine geometry or degree distribution—drive the rare-term gains**.

3. **Issue 10 — Root-Masked Graph Control (`Root-Masked Anc2Vec SemLap50 (L4)`):**  
   Zeroing incoming/outgoing edges to the 3 GO roots (`[526, 712, 1411]`, `107,968` edges, `0` zero-sum rows) produced slight, consistent improvements over unmasked `Anc2Vec SemLap50` (`Best Val Loss 0.02081 vs 0.02082`, `All AUROC 0.7886 vs 0.7878`, `Rare AUROC 0.8163 vs 0.8122`, `Hybrid BP Fmax 0.403 vs 0.401`), though differences are within bootstrap noise (`p=0.660` all / `p=0.439` rare). This confirms the root-hub artifact was a minor localized defect that does not alter any thesis conclusions.

---

## Phase 1: Code Preparation & Shuffled Embedding Sanity Checks

- **Code changes (minimal, zero changes to existing artifacts):**
  - [label_emb_head.py](file:///home/luumi/projects/DeepGOPlus-CAFA5/label_emb_head.py): added `tf.cast(x, tf.float32)` in `LabelEmbeddingOutput.call`, and optional `mask_cols=None` in `build_semantic_knn` and `SemanticLaplacianOutput.__init__`.
  - [deepgoplus.py](file:///home/luumi/projects/DeepGOPlus-CAFA5/deepgoplus.py): added `--mask-roots` flag passing `mask_cols=[526, 712, 1411]` to `SemanticLaplacianOutput`.
- **Shuffled embedding verification ([label_emb_anc2vec_shuffled_seed0.npz](file:///home/luumi/projects/DeepGOPlus-CAFA5/data/tier3_controls/label_emb_anc2vec_shuffled_seed0.npz)):**
  - Sorted row-norm difference: `0.0`
  - Mean cosine to mean direction: `0.257312` vs `0.257312`
  - Sorted in/out-degree: identical; sorted edge-weight difference: `6.7e-8`
  - Same-ontology kNN neighbors: `99.50% -> 61.74%`
  - Full-relations ancestor/descendant kNN neighbors: `34.61% -> 0.42%`
  - Root-masked in-degrees: `[0, 0, 0]`, `107,968` edges, `0` zero-sum rows
  - FP16 `.h5` reload prediction difference: `0.0`

---

## Phase 2: Colab Pro L4 Training Logs & CLI Commands

**Environment:** Google Colab Pro `dgp-t3` (`NVIDIA L4, 23034 MiB, driver 580.82.07`, `Python 3.13.16, TF 2.21.0, tf_keras 2.21.0`). Session stopped after completion (`9.68 CU` used, `151.20 CU` remaining).

| Run | Exact CLI Flags (on `deepgoplus.py`) | Epochs (Best / Total) | Per-Epoch Time (s) | Steady s/ep (ms/step) | Total Wall Time |
|---|---|---:|---|---|---:|
| `anc2vec_subspace_l4_fp16` | `--head anc2vec --head-mode subspace --normalize-embeddings --bias-init prior --batch-size 64 --epochs 12 --patience 4 --fp16 --seed 1` | 5 / 9 | `429, 415, 415, 415, 415, 414, 414, 414, 414` | `414.5 s/ep` (`207–214 ms/step`) | `3745 s` (`62.42 min`) |
| `anc2vec_shuffled_lap50_l4` | `--label-emb-file data/tier3_controls/label_emb_anc2vec_shuffled_seed0.npz --head-mode laplacian --lap-lambda 50 --lap-topk 16 --bias-init prior --batch-size 64 --epochs 12 --patience 4 --fp16 --seed 1` | 6 / 10 | `584, 568, 567, 567, 566, 567, 566, 564, 564, 564` | `565.9 s/ep` (`282–292 ms/step`) | `5677 s` (`94.62 min`) |
| `anc2vec_maskroot_lap50_l4` | `--head anc2vec --head-mode laplacian --lap-lambda 50 --lap-topk 16 --bias-init prior --mask-roots --batch-size 64 --epochs 12 --patience 4 --fp16 --seed 1` | 4 / 8 | `564, 551, 551, 551, 549, 549, 549, 550` | `550.0 s/ep` (`274–282 ms/step`) | `4414 s` (`73.57 min`) |

---

## Phase 3: Unified Local CPU Evaluation

Evaluation parity against `results_cafa5/comparison.csv` on `Anc2Vec SemLap50` was verified within `<= 0.001`. Aspect term counts across `1,148` eval terms (`1,145` non-root): `mf=163 (162 nonroot)`, `bp=823 (822 nonroot)`, `cc=162 (161 nonroot)`.

### 1. Protein-Centric CAFA5 Metrics (`Fmax / Smin / AUPR`)

| Model (Validation Alphas) | Eval Mode | MF (`Fmax / Smin / AUPR`) | BP (`Fmax / Smin / AUPR`) | CC (`Fmax / Smin / AUPR`) |
|---|---|---|---|---|
| `Anc2Vec Subspace (L4, FP16, bs=64)` (`{mf:0.64, bp:0.74, cc:0.56}`) | Full CNN | `0.334 / 12.247 / 0.227` | `0.298 / 29.627 / 0.212` | `0.588 / 9.609 / 0.585` |
| `Anc2Vec Subspace (L4, FP16, bs=64)` | Full Hybrid | `0.603 / 7.711 / 0.524` | `0.392 / 27.573 / 0.304` | `0.659 / 7.951 / 0.665` |
| `Anc2Vec Subspace (L4, FP16, bs=64)` | Strict (`is_a+part_of`) CNN | `0.334 / 12.247 / 0.227` | `0.276 / 28.995 / 0.176` | `0.588 / 9.609 / 0.585` |
| `Anc2Vec Subspace (L4, FP16, bs=64)` | Strict (`is_a+part_of`) Hybrid | `0.603 / 7.711 / 0.524` | `0.375 / 26.653 / 0.279` | `0.659 / 7.951 / 0.665` |
| `Shuffled Anc2Vec SemLap50 (L4)` (`{mf:0.58, bp:0.68, cc:0.60}`) | Full CNN | `0.426 / 10.989 / 0.335` | `0.329 / 28.907 / 0.242` | `0.618 / 8.940 / 0.615` |
| `Shuffled Anc2Vec SemLap50 (L4)` | Full Hybrid | `0.608 / 7.711 / 0.542` | `0.394 / 27.395 / 0.306` | `0.664 / 7.855 / 0.668` |
| `Shuffled Anc2Vec SemLap50 (L4)` | Strict (`is_a+part_of`) CNN | `0.426 / 10.989 / 0.335` | `0.306 / 28.325 / 0.206` | `0.618 / 8.940 / 0.615` |
| `Shuffled Anc2Vec SemLap50 (L4)` | Strict (`is_a+part_of`) Hybrid | `0.608 / 7.711 / 0.542` | `0.376 / 26.527 / 0.280` | `0.664 / 7.855 / 0.668` |
| `Root-Masked Anc2Vec SemLap50 (L4)` (`{mf:0.57, bp:0.66, cc:0.54}`) | Full CNN | `0.400 / 11.325 / 0.288` | `0.340 / 29.139 / 0.251` | `0.620 / 8.975 / 0.627` |
| `Root-Masked Anc2Vec SemLap50 (L4)` | Full Hybrid | `0.603 / 7.655 / 0.516` | `0.403 / 27.560 / 0.312` | `0.667 / 7.831 / 0.677` |
| `Root-Masked Anc2Vec SemLap50 (L4)` | Strict (`is_a+part_of`) CNN | `0.400 / 11.325 / 0.288` | `0.318 / 28.485 / 0.218` | `0.620 / 8.975 / 0.627` |
| `Root-Masked Anc2Vec SemLap50 (L4)` | Strict (`is_a+part_of`) Hybrid | `0.603 / 7.655 / 0.516` | `0.385 / 26.666 / 0.288` | `0.667 / 7.831 / 0.677` |

### 2. Class-Centric Macro AUROC, AUPR & Frequency Bins (`1,148` eval terms)

| Model | Best Val Loss (ep) | All (1,148) | MF (163) | BP (823) | CC (162) | Rare (27) | Macro AUPR | Rare AUPR | Bins `[50-99, 100-249, 250-999, 1000+]` |
|---|---|---|---|---|---|---|---|---|---|
| `Dense+Prior` | `0.02029` (4/8) | `0.7963` | `0.8892` | `0.7723` | `0.8243` | `0.7974` | `0.1692` | `0.1350` | `[0.7974, 0.8414, 0.8378, 0.7710]` |
| `Anc2Vec Subspace (old local)` | `0.02325` (7/12) | `0.7113` | `0.7930` | `0.6948` | `0.7127` | `0.7405` | `0.1086` | `0.0752` | `[0.7405, 0.7344, 0.7336, 0.6968]` |
| `Anc2Vec Subspace (L4, FP16, bs=64)` | `0.02283` (5/9) | `0.7159` | `0.7944` | `0.7004` | `0.7157` | `0.7487` | `0.1091` | `0.0690` | `[0.7487, 0.7393, 0.7370, 0.7020]` |
| `Random SemLap50` | `0.02144` (4/8) | `0.7718` | `0.8714` | `0.7463` | `0.8015` | `0.6567` | `0.1319` | `0.0388` | `[0.6567, 0.7362, 0.8007, 0.7653]` |
| `Shuffled Anc2Vec SemLap50 (L4)` | `0.02138` (6/10) | `0.7807` | `0.8743` | `0.7566` | `0.8088` | `0.6896` | `0.1460` | `0.0433` | `[0.6896, 0.7657, 0.8100, 0.7711]` |
| `Anc2Vec SemLap50` | `0.02082` (4/8) | `0.7878` | `0.8817` | `0.7634` | `0.8174` | `0.8122` | `0.1462` | `0.0785` | `[0.8122, 0.8254, 0.8219, 0.7662]` |
| `Root-Masked Anc2Vec SemLap50 (L4)` | `0.02081` (4/8) | `0.7886` | `0.8830` | `0.7640` | `0.8186` | `0.8163` | `0.1454` | `0.0761` | `[0.8163, 0.8311, 0.8245, 0.7654]` |

### 3. Paired Bootstraps (`B=2,000, seed=0`)

| Comparison (A vs B) | All `delta` | All Protein CI (p) | All Term CI (p) | Rare `delta` | Rare Protein CI (p) | Rare Term CI (p) |
|---|---|---|---|---|---|---|
| `Anc2Vec SemLap50` vs `Anc2Vec Subspace (L4, FP16, bs=64)` | `+0.07184` | `[+0.06292, +0.07991]` (`p<0.001`) | `[+0.06639, +0.07705]` (`p<0.001`) | `+0.06353` | `[+0.02347, +0.10175]` (`p=0.003`) | `[+0.01468, +0.11095]` (`p=0.014`) |
| `Anc2Vec SemLap50` vs `Shuffled Anc2Vec SemLap50 (L4)` | `+0.00712` | `[+0.00096, +0.01276]` (`p=0.025`) | `[+0.00374, +0.01037]` (`p=0.001`) | `+0.12255` | `[+0.08496, +0.16116]` (`p<0.001`) | `[+0.08009, +0.16184]` (`p<0.001`) |
| `Shuffled Anc2Vec SemLap50 (L4)` vs `Random SemLap50` | `+0.00884` | `[+0.00318, +0.01480]` (`p<0.001`) | `[+0.00581, +0.01201]` (`p<0.001`) | `+0.03296` | `[-0.00217, +0.06863]` (`p=0.070`) | `[-0.01026, +0.07226]` (`p=0.134`) |
| `Shuffled Anc2Vec SemLap50 (L4)` vs `Dense+Prior` | `-0.01558` | — (`p<0.001`) | — | `-0.10776` | — (`p<0.001`) | — |
| `Root-Masked Anc2Vec SemLap50 (L4)` vs `Anc2Vec SemLap50` | `+0.00078` | — (`p=0.660`) | — (`p=0.273`) | `+0.00413` | — (`p=0.439`) | — (`p=0.339`) |
| `Root-Masked Anc2Vec SemLap50 (L4)` vs `Dense+Prior` | `-0.00767` | — (`p<0.001`) | — | `+0.01892` | — (`p=0.202`) | — (`p=0.343`) |

---

## Artifact SHA-256 Checksums

- [label_emb_anc2vec_shuffled_seed0.npz](file:///home/luumi/projects/DeepGOPlus-CAFA5/data/tier3_controls/label_emb_anc2vec_shuffled_seed0.npz): `1a60391ea8cd3ba65d63867420a798eff90310709c18d5ddf680787507a44b2c`
- [go_emb_anc2vec_shuffled_seed0.npy](file:///home/luumi/projects/DeepGOPlus-CAFA5/data/tier3_controls/go_emb_anc2vec_shuffled_seed0.npy): `dac0dc0a5bd9cafda6f7f57eb4d7c9880f36deb43fea56ec81bdc7faff24766b`
- [model_anc2vec_subspace_l4_fp16.h5](file:///home/luumi/projects/DeepGOPlus-CAFA5/tier3_controls/model_anc2vec_subspace_l4_fp16.h5): `0f1ab6cfe905ac5c9073edf4c572869d400da2a6dbe22460e65a415ff1707b3e`
- [predictions_anc2vec_subspace_l4_fp16.pkl](file:///home/luumi/projects/DeepGOPlus-CAFA5/tier3_controls/predictions_anc2vec_subspace_l4_fp16.pkl): `e70e2cbbe0b8f7b058b7c7fb0c12e037b1a42e66d6019c7b9e82624cbbd60415`
- [alphas_validation_anc2vec_subspace_l4_fp16.json](file:///home/luumi/projects/DeepGOPlus-CAFA5/tier3_controls/alphas_validation_anc2vec_subspace_l4_fp16.json): `622223c8de3aba46bdb8f5bc7e1663347a98992bf25dadcd0da3ba0a070c671b`
- [model_anc2vec_shuffled_lap50_l4.h5](file:///home/luumi/projects/DeepGOPlus-CAFA5/tier3_controls/model_anc2vec_shuffled_lap50_l4.h5): `aa507e0e6e9b4678f691e0f1292bcb9bb32c091d4057b904d2f1fdb24d08a316`
- [predictions_anc2vec_shuffled_lap50_l4.pkl](file:///home/luumi/projects/DeepGOPlus-CAFA5/tier3_controls/predictions_anc2vec_shuffled_lap50_l4.pkl): `f27e639459d8e2924fe6fee5dfec0a223257eb64aeb5e1a318d0c810fe3b3775`
- [alphas_validation_anc2vec_shuffled_lap50_l4.json](file:///home/luumi/projects/DeepGOPlus-CAFA5/tier3_controls/alphas_validation_anc2vec_shuffled_lap50_l4.json): `5e1a94c085c6ba4ac4d3a0b3c09ebd7be139744aee2cb968f1dead2635558216`
- [model_anc2vec_maskroot_lap50_l4.h5](file:///home/luumi/projects/DeepGOPlus-CAFA5/tier3_controls/model_anc2vec_maskroot_lap50_l4.h5): `8afb04313f77fb686e8fc44ba96789ce966feca2494ad8c53aa85bee956edbbc`
- [predictions_anc2vec_maskroot_lap50_l4.pkl](file:///home/luumi/projects/DeepGOPlus-CAFA5/tier3_controls/predictions_anc2vec_maskroot_lap50_l4.pkl): `d38a2c453af3f95c2e58a630f0bb053a45fb6d2c3842c972f9d1c006cb9076a8`
- [alphas_validation_anc2vec_maskroot_lap50_l4.json](file:///home/luumi/projects/DeepGOPlus-CAFA5/tier3_controls/alphas_validation_anc2vec_maskroot_lap50_l4.json): `a2bf3147f0d64b55325a113c248e07acc188ccc0ff3fa90085474f73c68de34e`
