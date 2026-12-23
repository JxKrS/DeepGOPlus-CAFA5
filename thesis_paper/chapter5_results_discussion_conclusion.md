# Chapter 5: Results and Discussion

This chapter presents the test results for all baseline, control, factorized subspace, and full-rank Semantic Graph Laplacian (SemLap50) models on the CAFA5-derived held-out test split (1,673 exact-duplicate-filtered proteins across 6,748 target GO terms). Section 5.1 covers protein-centric performance in CNN-only and Hybrid modes, Section 5.2 covers class-centric macro AUROC and rare-term transfer, Section 5.3 reports paired bootstrap significance, rare-term AUPR, matched Colab Pro L4 controls, and strict GO-closure sensitivity checks, and Section 5.4 synthesizes the representation trade-offs alongside the limitations of this study.

## 5.1 CAFA5-Derived Protein-Centric Results (CNN-Only and Hybrid)

### 5.1.1 CNN-Only Performance: Diagnosing the Rank-200 Bottleneck and SemLap50 Recovery

Table 5.1 lists the protein-centric metrics (*F*~max~, *S*~min~, and AUPR across MF, BP, and CC) for all 11 primary neural models evaluated without DIAMOND blending (CNN-only). Figure 5.1 plots the CNN-only *F*~max~ degradation under rank-200 factorization alongside the recovery achieved by SemLap50.

Table 5.1. CAFA5-derived protein-centric evaluation for CNN-only models across MF, BP, and CC.

| Model Variant (CNN-Only) | MF *F*~max~ | MF *S*~min~ | MF AUPR | BP *F*~max~ | BP *S*~min~ | BP AUPR | CC *F*~max~ | CC *S*~min~ | CC AUPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DeepGOPlus Dense (Baseline) | **0.433** | 10.985 | **0.350** | 0.329 | 29.574 | 0.242 | 0.618 | **8.786** | 0.613 |
| DeepGOPlus Dense+Prior (Matched) | 0.425 | **10.892** | 0.327 | **0.341** | 29.157 | **0.255** | 0.622 | 8.892 | 0.624 |
| Anc2Vec Subspace (Unnorm, Zero Bias) | 0.288 | 13.644 | 0.157 | 0.270 | 30.679 | 0.175 | 0.577 | 9.874 | 0.569 |
| Random Subspace (rank ≤ 200) | 0.310 | 12.450 | 0.166 | 0.285 | 29.834 | 0.204 | 0.607 | 9.389 | 0.601 |
| Anc2Vec Subspace (rank ≤ 200) | 0.339 | 12.214 | 0.254 | 0.308 | 29.964 | 0.214 | 0.585 | 9.602 | 0.571 |
| Text Subspace (rank ≤ 200) | 0.341 | 12.319 | 0.251 | 0.306 | 30.188 | 0.223 | 0.607 | 9.478 | 0.610 |
| Cooc Subspace (rank ≤ 200) | 0.389 | 11.582 | 0.321 | 0.316 | 29.475 | 0.239 | 0.620 | 9.075 | 0.612 |
| Random SemLap50 | 0.396 | 11.320 | 0.297 | 0.337 | 29.297 | 0.244 | **0.625** | 8.920 | **0.626** |
| Anc2Vec SemLap50 | 0.406 | 11.319 | 0.293 | 0.338 | 29.271 | 0.250 | **0.625** | 8.927 | 0.623 |
| Text SemLap50 | 0.397 | 11.322 | 0.293 | 0.339 | 29.212 | 0.251 | 0.621 | 8.938 | 0.620 |
| Cooc SemLap50 | 0.397 | 11.388 | 0.297 | 0.340 | **29.151** | 0.253 | 0.618 | 8.973 | 0.623 |

*Note: Bold indicates the best value in each column (higher is better for F~max~ and AUPR; lower is better for S~min~). Source: Author's CAFA5-derived test evaluation (`results_cafa5/comparison.csv`).*

![](figures/fig_5_1_cnn_fmax_recovery.png)

Figure 5.1. CNN-only CAFA5 *F*~max~ comparing Subspace degradation and SemLap50 recovery.

*Note: Bars show protein-centric F~max~ across MF, BP, and CC without DIAMOND blending (excludes the preliminary unnormalized zero-bias ablation reported in Table 5.1). Source: Author's plot generated from `results_cafa5/comparison.csv`.*

As shown in Table 5.1 and Figure 5.1, factorized subspace integration caused substantial drops across all three subontologies. Compared with DeepGOPlus Dense (Baseline) (MF *F*~max~ 0.433, BP *F*~max~ 0.329), CNN-only MF *F*~max~ dropped by 0.044 to 0.094 across the three semantic representations (Cooc 0.389, Text 0.341, Anc2Vec 0.339), while BP *F*~max~ dropped by 0.013 to 0.023 (Cooc 0.316, Anc2Vec 0.308, Text 0.306). Relative to the matched Dense+Prior baseline (MF *F*~max~ 0.425, BP *F*~max~ 0.341), the BP reduction widened to 0.025–0.035. Without unit row normalization and prior-logit bias initialization—the Anc2Vec Subspace (Unnorm, Zero Bias) ablation—scores declined further to MF *F*~max~ 0.288, BP *F*~max~ 0.270, and CC *F*~max~ 0.577. This degradation is consistent with the post-hoc alignment diagnostic in Section 3.4.1, where row-normalized embeddings capture only 18.9% (Anc2Vec), 24.7% (Text), and 39.9% (Cooc) of the baseline Dense weight matrix's squared Frobenius energy (versus 55.8% for an unconstrained rank-200 SVD). That same alignment ordering is consistent with why Cooc Subspace tolerated the rank-200 constraint better than Anc2Vec Subspace or Text Subspace (MF *F*~max~ 0.389 vs. 0.339 and 0.341): because PPMI-SVD is built from the top 200 singular vectors of label co-occurrence, its subspace aligns more closely with frequent training labels, though it still lagged behind both full-rank dense baselines on MF and BP.

Switching from low-rank factorization to the full-rank Semantic Graph Laplacian head (SemLap50) recovered most of this loss across all three semantic representations (and Section 5.3.2 confirms that this gap persists under strictly identical Colab Pro L4 training settings). Anc2Vec gained +0.067 on MF *F*~max~ (0.339 to 0.406), +0.030 on BP *F*~max~ (0.308 to 0.338), and +0.040 on CC *F*~max~ (0.585 to 0.625, slightly above both dense baselines). PubMedBERT Text gained +0.056 on MF *F*~max~ (0.341 to 0.397), +0.033 on BP *F*~max~ (0.306 to 0.339), and increased from 0.607 to 0.621 on CC *F*~max~. Cooc rose by +0.024 on BP *F*~max~ (0.316 to 0.340) and reached the lowest CNN-only BP *S*~min~ of any model in Table 5.1 (29.151), while its MF *F*~max~ recovered to 0.397 and its CC *F*~max~ closely matched Cooc Subspace (0.618 vs. 0.620). Notably, Random SemLap50 also tied for the highest CNN-only CC *F*~max~ (0.625) and achieved the highest CNN-only CC AUPR (0.626). This occurs because protein-centric CC metrics are dominated by broad, frequent localization terms where small normalized adaptive weights *ω*~*i*~ make even random smoothing act as mild weight regularization; as Sections 5.2 and 5.3 demonstrate, however, Random SemLap50 degrades sharply on class-centric and rare-term AUROC (0.6567).

Initializing output biases to training log-odds (Dense+Prior) alone raised CNN-only BP *F*~max~ from 0.329 to 0.341, BP AUPR from 0.242 to 0.255, and CC AUPR from 0.613 to 0.624, while slightly decreasing MF *F*~max~ (0.433 to 0.425). Across the matched Colab Pro runs, Dense+Prior remains the strongest single neural head on CNN-only MF *F*~max~ (0.425 vs. 0.397–0.406 for SemLap50) and BP *F*~max~ (0.341 vs. 0.338–0.340). The remaining CNN-only MF *F*~max~ gap behind Dense+Prior likely reflects mild over-smoothing on moderately frequent MF terms under a single uniform *λ*~lap~ = 50.

### 5.1.2 Hybrid Performance (CNN + DIAMOND Sequence Similarity)

Table 5.2 reports the hybrid CAFA5-derived results after blending each model's neural predictions with DiamondScore using validation-tuned weights *α*~*o*~, and Figure 5.2 compares hybrid *F*~max~ and AUPR across the 10 primary hybrid models against the DIAMOND-Only homology baseline (11 models total, excluding the preliminary unnormalized zero-bias ablation).

Table 5.2. CAFA5-derived protein-centric evaluation for Hybrid (CNN + DIAMOND) models.

| Model Variant (Hybrid: CNN + DIAMOND) | MF *F*~max~ | MF *S*~min~ | MF AUPR | BP *F*~max~ | BP *S*~min~ | BP AUPR | CC *F*~max~ | CC *S*~min~ | CC AUPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DIAMOND-Only (Homology Baseline) | **0.619** | 7.728 | 0.490 | 0.379 | 27.713 | 0.245 | 0.628 | 7.995 | 0.492 |
| DeepGOPlus Dense (Baseline) | 0.612 | 7.706 | 0.540 | **0.406** | **27.332** | **0.315** | 0.660 | **7.764** | 0.669 |
| DeepGOPlus Dense+Prior (Matched) | 0.598 | 7.726 | 0.523 | 0.401 | 27.584 | 0.312 | 0.657 | 7.926 | 0.674 |
| Anc2Vec Subspace (Unnorm, Zero Bias) | 0.605 | 8.055 | 0.515 | 0.387 | 27.634 | 0.294 | 0.640 | 7.956 | 0.652 |
| Random Subspace (rank ≤ 200) | 0.594 | 7.744 | 0.490 | 0.400 | 27.618 | 0.309 | 0.664 | 7.882 | 0.672 |
| Anc2Vec Subspace (rank ≤ 200) | 0.610 | **7.693** | 0.535 | 0.389 | 27.595 | 0.303 | 0.650 | 7.988 | 0.657 |
| Text Subspace (rank ≤ 200) | 0.609 | 7.730 | 0.527 | 0.394 | 27.680 | 0.307 | 0.663 | 7.954 | **0.678** |
| Cooc Subspace (rank ≤ 200) | 0.615 | 7.696 | **0.545** | 0.403 | 27.515 | 0.310 | 0.661 | 7.895 | 0.670 |
| Random SemLap50 | 0.602 | 7.711 | 0.526 | 0.394 | 27.663 | 0.308 | 0.664 | 7.896 | **0.678** |
| Anc2Vec SemLap50 | 0.596 | 7.719 | 0.519 | 0.401 | 27.618 | 0.309 | **0.667** | 7.893 | 0.674 |
| Text SemLap50 | 0.597 | 7.750 | 0.515 | 0.399 | 27.583 | 0.314 | 0.663 | 7.858 | 0.672 |
| Cooc SemLap50 | 0.600 | 7.743 | 0.521 | 0.402 | 27.595 | 0.311 | 0.660 | 7.887 | 0.677 |

*Note: Bold indicates the best value in each column. Hybrid predictions blend neural probabilities with DiamondScore using validation-tuned weights α~o~ (Appendix A). Source: Author's CAFA5-derived test evaluation (`results_cafa5/comparison.csv`).*

![](figures/fig_5_2_hybrid_comparison.png)

Figure 5.2. Hybrid (CNN + DIAMOND) CAFA5 *F*~max~ and AUPR across MF, BP, and CC.

*Note: Compares all 11 primary hybrid and homology baselines across MF, BP, and CC (excludes only the preliminary unnormalized zero-bias ablation reported in Table 5.2). Source: Author's plot generated from `results_cafa5/comparison.csv`.*

In the hybrid setting, DIAMOND-Only already achieves MF *F*~max~ 0.619 on its own. Because sequence homology dominates MF, validation tuning assigns substantial weight to DIAMOND. This compresses almost all hybrid MF models into a narrow range (0.594 to 0.615) and hides differences between neural heads, which makes CNN-only scores and class-centric AUROC necessary for comparing them. On BP and CC, blending with any neural head consistently outperforms DIAMOND-Only across all 11 hybrid variants: BP *F*~max~ increases by +0.008 to +0.027 (from 0.379 up to 0.387–0.406, with AUPR gains of +0.049 to +0.070), and CC *F*~max~ rises by +0.012 to +0.039 (from 0.628 up to 0.640–0.667, with AUPR gains of +0.160 to +0.186). Across all 12 models, Anc2Vec SemLap50 achieves the highest hybrid CC *F*~max~ (0.667), ahead of DeepGOPlus Dense (Baseline) (0.660), Dense+Prior (0.657), and Anc2Vec Subspace (0.650), while Text Subspace and Random SemLap50 tie for highest hybrid CC AUPR (0.678). On hybrid BP *F*~max~, all three semantic SemLap50 models (Cooc 0.402, Anc2Vec 0.401, Text 0.399) outperform Random SemLap50 (0.394) and closely match Dense+Prior (0.401). The validation-tuned *α*~MF~ weights in Appendix A explain why the baseline Dense and semantic Subspace heads (0.609–0.615, with Cooc Subspace reaching 0.545 MF AUPR) sit slightly closer to DIAMOND-Only on hybrid MF *F*~max~ than Dense+Prior (0.598) and SemLap50 (0.596–0.602). Those earlier models assigned greater weight to DIAMOND (*α*~MF~ = 0.67–0.72), whereas Dense+Prior and SemLap50 relied more heavily on the neural head (*α*~MF~ = 0.52–0.58).

## 5.2 Class-Centric Macro AUROC and Rare-Term Transfer

Because protein-centric *F*~max~ is heavily skewed toward frequent GO terms, Table 5.3 reports macro-averaged class AUROC across all 1,148 evaluated test GO terms (assigning equal weight to every class) and separately isolates the 27 rare test GO terms with fewer than 100 positives in the training pool (Rare < 100). Figure 5.3 presents all-term macro AUROC and rare-term AUROC side by side across all ten evaluated neural heads.

Table 5.3. Class-centric macro AUROC and rare-term AUROC on the CAFA5-derived test split.

| Model Variant | Best Val Loss (BCE) | Class AUROC All (1,148) | Class AUROC MF | Class AUROC BP | Class AUROC CC | Rare < 100 AUROC (27) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| DeepGOPlus Dense (Baseline) | 0.02051 | 0.7769 | 0.8805 | 0.7521 | 0.8028 | 0.7873 |
| DeepGOPlus Dense+Prior (Matched) | **0.02029** | **0.7963** | **0.8909** | **0.7725** | **0.8257** | 0.7974 |
| Random Subspace (rank ≤ 200) | 0.02416 | 0.6183 | 0.6831 | 0.5992 | 0.6512 | 0.5395 |
| Anc2Vec Subspace (rank ≤ 200) | 0.02325 | 0.7113 | 0.7943 | 0.6950 | 0.7135 | 0.7405 |
| Text Subspace (rank ≤ 200) | 0.02243 | 0.7432 | 0.8373 | 0.7248 | 0.7457 | 0.7684 |
| Cooc Subspace (rank ≤ 200) | 0.02121 | 0.7807 | 0.8668 | 0.7589 | 0.8086 | 0.8081 |
| Random SemLap50 | 0.02144 | 0.7718 | 0.8729 | 0.7464 | 0.8026 | 0.6567 |
| Anc2Vec SemLap50 | 0.02082 | 0.7878 | 0.8834 | 0.7635 | 0.8186 | **0.8122** |
| Text SemLap50 | 0.02094 | 0.7896 | 0.8840 | 0.7662 | 0.8173 | 0.7946 |
| Cooc SemLap50 | 0.02065 | 0.7940 | 0.8875 | 0.7714 | 0.8183 | 0.7809 |

*Note: Bold indicates the best value in each column (lower is better for Best Val Loss; higher is better for AUROC). Evaluated over test GO terms with 5 to 1,668 positive annotations in the 1,673-protein test set: Class AUROC All (1,148) comprises 163 MF, 823 BP, and 162 CC terms (including the three subontology roots GO:0003674, GO:0008150, and GO:0005575); per-subontology columns exclude the three roots (162 MF, 822 BP, and 161 CC; 1,145 non-root terms), accounting for the ~0.0004–0.0005 offset relative to their weighted average; Rare < 100 AUROC (27) covers 4 MF, 21 BP, and 2 CC non-root terms (54–96 positives in the 142,246-protein training pool; 45–86 in the 90% training split; 5–14 positive test proteins). The preliminary unnormalized zero-bias ablation, Anc2Vec Subspace (Unnorm, Zero Bias), was excluded from class-centric AUROC after being superseded by normalized prior-initialized heads. Source: Author's evaluation (`results_cafa5/class_auc_comparison.csv`).*

![](figures/fig_5_3_macro_vs_rare_auroc.png)

Figure 5.3. All-term macro AUROC (1,148 GO terms) versus rare-term AUROC (27 GO terms).

*Note: Vertical dotted reference lines mark the matched Dense+Prior baseline (0.7963 overall, 0.7974 rare); horizontal dashed lines separate baselines, subspace heads, and SemLap50 heads. Bar hatch patterns denote head families (solid = full-rank baselines/SemLap50; diagonal = rank-200 Subspace; cross-hatch = Random controls), while bar hues distinguish individual models. Source: Author's plot generated from `results_cafa5/class_auc_comparison.csv`.*

Across all 1,148 evaluated test GO terms, the matched Dense+Prior baseline is the strongest single head overall, achieving the lowest validation BCE (0.02029) and highest overall macro AUROC (0.7963, leading MF at 0.8909, BP at 0.7725, and CC at 0.8257). Initializing output biases to training log-odds alone accounts for a +0.0194 macro AUROC improvement over zero-bias Dense (Baseline) (0.7769 to 0.7963) by stabilizing early optimization under severe class imbalance. When a GO term has ample training proteins, an independent calibrated full-rank dense head already learns effective weights without label smoothing.

Comparing the three biological SemLap50 models against Random SemLap50 indicates that SemLap50's gains on scarce labels depend on biological label similarity rather than generic weight regularization. Under the exact same SemLap50 architecture (*λ*~lap~ = 50, *K* = 16, and identical normalized adaptive weights *ω*~*i*~), smoothing classifier weights toward random neighbors drops rare-term AUROC to 0.6567 (−0.1407 below Dense+Prior and −0.1306 below Dense (Baseline)). Replacing random vectors with biologically informed GO embeddings yields large improvements over Random SemLap50: Anc2Vec SemLap50 reaches 0.8122 (+0.1555), Text SemLap50 reaches 0.7946 (+0.1379), and Cooc SemLap50 reaches 0.7809 (+0.1242). On the 27 rare GO terms, Anc2Vec SemLap50 achieves the highest single-run AUROC of any primary model tested (0.8122), ahead of Dense (Baseline) (0.7873, +0.0249), Dense+Prior (0.7974, +0.0148), Text SemLap50 (0.7946), Cooc SemLap50 (0.7809), and its subspace predecessor Anc2Vec Subspace (0.7405, +0.0717). Section 5.3.1 evaluates the statistical stability and rare-term AUPR trade-off behind these differences.

The ordering of the three GO strategies under SemLap50 reverses completely between all-term macro AUROC and rare-term AUROC. Across all 1,148 test GO terms, Cooc SemLap50 leads the semantic models (0.7940, with the lowest semantic validation BCE of 0.02065, closely matching Dense+Prior), followed by Text SemLap50 (0.7896) and Anc2Vec SemLap50 (0.7878). All three outperform both Dense (Baseline) (0.7769) and Random SemLap50 (0.7718) across MF, BP, and CC. On the 27 rare terms, however, the order flips to Anc2Vec SemLap50 (0.8122) > Text SemLap50 (0.7946) > Cooc SemLap50 (0.7809). This ranking flip follows directly from how each embedding is constructed. PPMI-SVD relies on empirical training co-annotation counts, which are dense and informative for frequent and mid-frequency GO terms (benefiting the 1,148-term macro average), but become sparse and noisy when a term appears on fewer than 100 training proteins. By contrast, Anc2Vec (derived from the GO DAG in the GO ontology file) and PubMedBERT Text (derived from official GO definitions) do not depend on training sample counts at all, so their semantic neighborhoods remain reliable even for rarely annotated GO terms.

Table 5.3 also contains one notable edge case: Cooc Subspace reaches 0.8081 on Rare < 100 AUROC, the second-highest primary rare-term score overall (above Cooc SemLap50 at 0.7809 and Dense+Prior at 0.7974). Because upward annotation propagation copies every child annotation to all of its ancestors, a rare child term closely tracks its frequent parents in the top-200 SVD space. Restricting the classifier to that low-rank subspace therefore pulls rare-term predictions toward their well-annotated parents. However, that hard subspace constraint carries substantial penalties elsewhere: relative to Cooc SemLap50, Cooc Subspace worsens best validation BCE (0.02121 vs. 0.02065), lowers 1,148-term macro AUROC across all three subontologies (0.7807 vs. 0.7940; MF 0.8668 vs. 0.8875; BP 0.7589 vs. 0.7714), and reduces CNN-only BP *F*~max~ from 0.340 down to 0.316. Anc2Vec SemLap50 outperforms Cooc Subspace on both rare terms (0.8122 vs. 0.8081) and all-term macro AUROC (0.7878 vs. 0.7807) without suffering the rank-200 drop on frequent terms.

## 5.3 Statistical Validation, Matched Controls, and Robustness Analyses

To verify statistical stability on the 27 rare GO terms, separate architectural capacity from cross-phase execution differences, test whether cosine geometry alone drives SemLap50 behavior, and quantify sensitivity to GO relation propagation, three targeted analyses were conducted on the primary models and three additional matched Colab Pro L4 controls.

### 5.3.1 Paired Bootstrap Significance, Rare-Term AUPR, and Frequency-Bin Breakdown

Paired bootstrap tests (*B* = 2,000 resamples, seed 0) were computed over both the 1,673 test proteins and the evaluated GO terms (1,148 overall; 27 rare). Every semantic SemLap50 variant significantly outperforms Random SemLap50 on both all-term macro AUROC (`Anc2Vec +0.0160`, `Text +0.0178`, `Cooc +0.0221`; all *p* < 0.001 on protein and term bootstraps) and rare-term AUROC (`Anc2Vec +0.1555`, protein 95% CI [+0.1200, +0.1928], term CI [+0.1051, +0.2042]; `Text +0.1379`; `Cooc +0.1242`; all *p* < 0.001). Against the matched Dense+Prior baseline across all 1,148 terms, Cooc SemLap50 (−0.0023) is statistically indistinguishable over test proteins (95% CI [−0.0071, +0.0024], *p* = 0.348; term CI [−0.0045, −0.0001], *p* = 0.044), whereas Anc2Vec SemLap50 trails Dense+Prior overall (−0.0085, *p* < 0.001).

Crucially, on the 27 rare GO terms, Anc2Vec SemLap50's +0.0148 AUROC margin over Dense+Prior (0.8122 vs. 0.7974) is **not statistically significant** in this single-seed evaluation (protein 95% CI [−0.0142, +0.0460], *p* = 0.339; term 95% CI [−0.0221, +0.0563], *p* = 0.480). With only 27 rare terms carrying 5 to 14 positive test proteins each (median 7), variance is wide enough that the +0.0148 gain should be interpreted as a promising single-seed trend rather than definitive superiority over Dense+Prior.

Table 5.4 reports macro AUPR (all 1,148 terms and 27 rare terms) alongside macro AUROC stratified into four training-frequency bins across all 1,145 non-root evaluated test terms. Two patterns stand out. First, the frequency-bin breakdown confirms a clean crossover: Anc2Vec SemLap50 achieves the highest AUROC in the rare `[50–99]` bin (0.8122 vs. 0.7974), Dense+Prior leads the mid-frequency `[100–249]` (0.8414) and `[250–999]` (0.8378) bins, and Cooc SemLap50 (0.7715) matches Dense+Prior (0.7710) in the high-frequency `[≥ 1,000]` bin. Second, **Rare Macro AUPR drops substantially under SemLap50**: whereas Anc2Vec SemLap50 leads Rare AUROC (0.8122), its Rare Macro AUPR is 0.0785 (Cooc 0.0836, Text 0.0627, Random 0.0388), well below Dense+Prior (0.1350) and Dense (Baseline) (0.1886). At rare test base rates of 0.3%–0.8% (5–14 positives among 1,673 proteins), AUPR is dominated by high-precision ranking in the extreme top tail. Strong inverse-frequency Laplacian smoothing (*γ* = 0.85, *λ*~lap~ = 50) improves global rank separation across negative proteins (raising AUROC) while dampening sharp high-confidence positive weight peaks (lowering top-tail AUPR).

Table 5.4. Class-centric macro AUPR and frequency-stratified macro AUROC across the 1,145 non-root evaluated test GO terms.

| Model Variant | Macro AUPR (1,148) | Rare AUPR (27) | AUROC [50–99] (27) | AUROC [100–249] (66) | AUROC [250–999] (361) | AUROC [≥ 1,000] (691) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| DeepGOPlus Dense (Baseline) | **0.1759** | **0.1886** | 0.7873 | 0.8228 | 0.8213 | 0.7497 |
| DeepGOPlus Dense+Prior (Matched) | 0.1692 | 0.1350 | 0.7974 | **0.8414** | **0.8378** | 0.7710 |
| Random Subspace (rank ≤ 200) | 0.0703 | 0.0135 | 0.5395 | 0.5928 | 0.6007 | 0.6331 |
| Anc2Vec Subspace (rank ≤ 200) | 0.1086 | 0.0752 | 0.7405 | 0.7344 | 0.7336 | 0.6968 |
| Text Subspace (rank ≤ 200) | 0.1066 | 0.0592 | 0.7684 | 0.7738 | 0.7741 | 0.7240 |
| Cooc Subspace (rank ≤ 200) | 0.1451 | 0.0964 | 0.8081 | 0.8399 | 0.8166 | 0.7559 |
| Random SemLap50 | 0.1319 | 0.0388 | 0.6567 | 0.7362 | 0.8007 | 0.7653 |
| Anc2Vec SemLap50 | 0.1462 | 0.0785 | **0.8122** | 0.8254 | 0.8219 | 0.7662 |
| Text SemLap50 | 0.1416 | 0.0627 | 0.7946 | 0.8263 | 0.8217 | 0.7699 |
| Cooc SemLap50 | 0.1490 | 0.0836 | 0.7809 | 0.8356 | 0.8316 | **0.7715** |

*Note: Bold marks the best value in each column. Frequency bins group the 1,145 evaluated non-root test GO terms by their positive count in the 142,246-protein training pool (excluding the three subontology roots). Source: Author's local CPU evaluation of saved test predictions.*

### 5.3.2 Matched Colab Pro L4 Controls: Subspace Capacity, Shuffled-Graph Geometry, and Root Masking

Three additional control models were trained under the exact matched Colab Pro L4 configuration (Python 3.13, TensorFlow 2.21, FP16 mixed precision, batch size 64, seed 1, patience 4) to isolate three specific methodological questions. Table 5.5 compares them directly against Dense+Prior, Random SemLap50, and primary Anc2Vec SemLap50.

Table 5.5. Matched Colab Pro (FP16, batch size 64, seed 1) control experiments isolating rank capacity, graph geometry, and root masking.

| Model Variant (Colab Pro Matched Pipeline) | Best Val BCE | CNN MF *F*~max~ | CNN BP *F*~max~ | All AUROC (1,148) | Rare AUROC (27) | Rare AUPR (27) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| DeepGOPlus Dense+Prior (L4, *λ*~lap~ = 0) | **0.02029** | 0.425 | **0.341** | **0.7963** | 0.7974 | **0.1350** |
| Anc2Vec Subspace (L4, FP16, bs=64) | 0.02283 | 0.334 | 0.298 | 0.7159 | 0.7487 | 0.0690 |
| Random SemLap50 (L4, isotropic Gaussian) | 0.02144 | 0.396 | 0.337 | 0.7718 | 0.6567 | 0.0388 |
| Shuffled Anc2Vec SemLap50 (L4, geom.-matched) | 0.02138 | **0.426** | 0.329 | 0.7807 | 0.6896 | 0.0433 |
| Anc2Vec SemLap50 (A100, unmasked roots) | 0.02082 | 0.406 | 0.338 | 0.7878 | 0.8122 | 0.0785 |
| Root-Masked Anc2Vec SemLap50 (L4, 0 root edges) | 0.02081 | 0.400 | 0.340 | 0.7886 | **0.8163** | 0.0761 |

*Note: All six runs share identical Colab Pro software (TF 2.21), FP16 precision, batch size 64, vectorized loading, seed 1, and deterministic seed-0 90/10 splits. Source: Author's matched Colab Pro L4 control evaluation.*

First, **Anc2Vec Subspace (L4, FP16, bs=64)** rules out cross-phase confounding (local `float32` batch 16 vs. cloud FP16 batch 64) as the cause of the subspace drop. Moving Anc2Vec Subspace to the exact Colab Pro L4 pipeline nudged All AUROC slightly from 0.7113 to 0.7159 and Rare AUROC from 0.7405 to 0.7487, while CNN-only MF *F*~max~ (0.334 vs. 0.339) and BP *F*~max~ (0.298 vs. 0.308) remained severely degraded (CNN CC 0.588; Hybrid MF/BP/CC 0.603 / 0.392 / 0.659). Under matched cloud settings, Anc2Vec SemLap50 still outperforms Anc2Vec Subspace by **+0.0718 All AUROC** (protein 95% CI [+0.0629, +0.0799], *p* < 0.001; term *p* < 0.001), **+0.0635 Rare AUROC** (protein 95% CI [+0.0235, +0.1018], *p* = 0.003; term *p* = 0.014), and +0.072 CNN MF *F*~max~. This confirms that the rank-200 degradation is an architectural bottleneck rather than an optimization or hardware artifact.

Second, **Shuffled Anc2Vec SemLap50 (L4)** isolates biological GO neighborhoods from anisotropic cosine geometry and kNN degree distribution. Permuting the 6,748 rows of *E*~anc2vec~ preserved exact row norms, directional anisotropy (mean cosine 0.257), and sorted in/out-degree distributions while dropping same-subontology neighbors from 99.50% to 61.74% and 5-relation ancestor–descendant edges from 34.61% to 0.42%. Under this geometry-matched shuffled graph, **Rare AUROC collapsed from 0.8122 down to 0.6896** (Rare AUPR 0.0433), becoming statistically indistinguishable from isotropic Random SemLap50 (0.6567; protein *p* = 0.070, term *p* = 0.134) and trailing Dense+Prior by −0.1078 (*p* < 0.001). True Anc2Vec SemLap50 outperforms Shuffled Anc2Vec SemLap50 by **+0.1226 Rare AUROC** (protein 95% CI [+0.0850, +0.1612], *p* < 0.001; term *p* < 0.001) and **+0.0071 All AUROC** (protein *p* = 0.025; term *p* = 0.001). Interestingly, Shuffled Anc2Vec achieved slightly higher overall AUROC than Random SemLap50 (+0.0088, *p* < 0.001) and strong CNN MF *F*~max~ (0.426, matching Dense+Prior; Hybrid MF/BP/CC 0.608 / 0.394 / 0.664) because frequent MF terms receive near-zero *ω*~*i*~ weights, whereas rare classes suffer heavily whenever smoothed toward biologically unrelated neighbors. This confirms that biological GO neighborhood structure—not vector geometry or degree distribution—drives rare-term transfer.

Third, **Root-Masked Anc2Vec SemLap50 (L4)** tests the impact of the 3 untrained GO root vectors audited in Section 3.4.2. Masking root columns out of *S*~16~(*E*~anc2vec~) eliminated all 261 non-root and 1 rare-term root-hub edges (root in-degrees `[0, 0, 0]`) and produced slight, consistent improvements across almost every metric: validation BCE 0.02081 (vs. 0.02082), All AUROC 0.7886 (+0.0008, *p* = 0.660), Rare AUROC **0.8163** (+0.0041, *p* = 0.439), CNN BP *F*~max~ 0.340 (vs. 0.338), and Hybrid MF/BP/CC 0.603 / 0.403 / 0.667 (vs. 0.596 / 0.401 / 0.667). These small differences lie well within bootstrap noise, confirming that the root-hub artifact was minor, did not inflate primary results, and that A100 and L4 training yield consistent behavior. Relative to Dense+Prior, Root-Masked Anc2Vec SemLap50's +0.0189 rare AUROC lead remains statistically non-significant on 27 rare terms (protein *p* = 0.202, term *p* = 0.343).

### 5.3.3 Sensitivity to Strict Gene Ontology Closure (*is_a* + *part_of*)

Because the primary DeepGOPlus pipeline propagates annotations across all five relations in `go-basic.obo` (`with_rels=True`), saved test predictions were re-scored post-hoc on CPU under strict *is_a* + *part_of* closure (recomputing training IC, DIAMOND neighbor propagation, test ground truth, and predicted closure over the 76,201 *is_a*/*part_of* edges only). Table 5.6 summarizes the Biological Process and class-centric results.

Table 5.6. Post-hoc sensitivity re-scoring under strict GO closure (*is_a* + *part_of*) versus DeepGOPlus 5-relation closure.

| Model Variant | Strict CNN BP *F*~max~ | Δ CNN BP *F*~max~ | Strict Hyb. BP *F*~max~ | Strict Macro AUROC (1,080) | Strict Rare AUROC (26) | Strict Rare Nat. (27) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| DeepGOPlus Dense (Baseline) | 0.306 | −0.023 | **0.388** | 0.7771 | 0.7834 | 0.7888 |
| DeepGOPlus Dense+Prior (Matched) | 0.319 | −0.022 | 0.384 | **0.7971** | 0.7957 | 0.7977 |
| Anc2Vec Subspace (local) | 0.289 | −0.019 | 0.373 | 0.7112 | 0.7445 | 0.7441 |
| Random SemLap50 | 0.314 | −0.023 | 0.376 | 0.7722 | 0.6476 | 0.6513 |
| Anc2Vec SemLap50 | 0.315 | −0.023 | 0.384 | 0.7890 | **0.8095** | **0.8102** |
| Text SemLap50 | 0.316 | −0.023 | 0.383 | 0.7904 | 0.7899 | 0.7839 |
| Cooc SemLap50 | **0.320** | −0.020 | 0.383 | 0.7938 | 0.7780 | 0.7808 |

*Note: MF and CC metrics are 100% invariant (Δ = 0.000) because regulatory edges target BP exclusively. Strict Macro AUROC (1,080) covers all terms meeting the 5–1,668 positive test filter under strict closure; Strict Rare (26) evaluates the matched primary rare terms remaining after GO:0099068 drops to 0 strict test positives; Strict Rare Nat. (27) applies the strict natural rare mask. Source: Author's post-hoc CPU sensitivity evaluation of saved test predictions.*

Two conclusions follow directly from Table 5.6. First, **MF and CC metrics are 100% invariant** (0.000 change across all models) because GO regulatory edges connect Biological Process terms exclusively. Second, while BP *F*~max~ shifts uniformly downward by 0.016–0.023 (and BP AUPR by 0.024–0.036) when the 3,568 regulatory test pairs are pruned, **all comparative conclusions remain intact**: every semantic SemLap50 model still outperforms Random SemLap50 on strict CNN BP *F*~max~ (0.315–0.320 vs. 0.314), strict Hybrid BP *F*~max~ (0.383–0.384 vs. 0.376), strict Macro AUROC (0.7890–0.7938 vs. 0.7722), and strict Rare AUROC (Anc2Vec SemLap50 remains highest at 0.8095 matched / 0.8102 natural versus 0.7957 / 0.7977 for Dense+Prior and 0.6476 / 0.6513 for Random SemLap50). Under strict CNN BP *F*~max~, Cooc SemLap50 (0.320) slightly edges out Dense+Prior (0.319). The three matched L4 controls follow the exact same shift (strict CNN / Hybrid BP *F*~max~: Anc2Vec Subspace L4 0.276 / 0.375; Shuffled Anc2Vec 0.306 / 0.376; Root-Masked Anc2Vec 0.318 / 0.385). Because model weights were still trained on 5-relation targets, strict CAFA5 compliance would require re-propagating training targets and retraining from scratch; however, post-hoc re-scoring shows that the main head-architecture and GO-representation rankings do not depend on `regulates` propagation.

## 5.4 Synthesis of Representation Trade-Offs and Threats to Validity

### 5.4.1 Comparative Profile of the Three GO Representation Strategies

Table 5.7 summarizes the strengths, weaknesses, and practical use cases observed for each GO representation strategy under SemLap50.

Table 5.7. Comparative summary of the three GO representation strategies under SemLap50.

| Representation Strategy | Knowledge Source | Best Observed Strength | Main Weakness Observed | Best Practical Use Case |
| :--- | :--- | :--- | :--- | :--- |
| Anc2Vec (SemLap50) | GO DAG ancestry (5 basic relations) | Best single-run Rare AUROC (0.8122; 0.8163 root-masked); best Hybrid CC *F*~max~ (0.667); best CNN MF recovery (0.406) | Lower 1,148-term macro AUROC (0.7878) than Dense+Prior/Cooc; reduced Rare AUPR (0.0785); minor root-hub artifact if unmasked | Long-tail, specific, and rarely annotated GO terms |
| PubMedBERT Text (SemLap50) | GO textual definitions + PCA(200) | Balanced performance (0.7896 macro AUROC, 0.7946 rare AUROC); lowest SemLap50 Hybrid BP *S*~min~ (27.583) | Below Dense+Prior on rare AUROC (0.7946 vs. 0.7974) and Rare AUPR (0.0627); needs extra PyTorch step | Cross-ontology lexical similarity and text-rich settings |
| PPMI-SVD Cooc (SemLap50) | 90% training propagated co-annotations | Best semantic Macro AUROC (0.7940, matching Dense+Prior *p* = 0.348); lowest semantic val BCE (0.02065); best strict/full CNN BP *S*~min~ / *F*~max~ | Weakest semantic rare-term AUROC (0.7809); Rare AUPR 0.0836; 25%–30% ancestor–descendant overlap from propagation | Frequent and mid-frequency GO terms with dense co-annotations |

*Source: Author's synthesis of Tables 5.1–5.6.*

### 5.4.2 Threats to Validity and Limitations

Several methodological and empirical limitations should be considered when interpreting these results.

First, **pilot hyperparameter screening was not strictly blind to the held-out test set**. Although `EarlyStopping` during both Stage 1 and Stage 2 local ablations monitored validation BCE on the 3,000-protein validation split exclusively (Section 4.2), both pilot scripts also logged diagnostic metrics (`test BCE`, MF *F*~max~, and pilot Rare AUROC) on `test_data.pkl` (100% identical to the 1,673-protein final test set) before full Colab Pro training was launched at *λ*~lap~ = 50.0. While Stage 1 validation BCE alone favored the semantic embeddings over Random, consulting `test_data.pkl` during pilot design prevents treating the 1,673-protein split as a completely untouched blind benchmark and calls for future verification on an independent time-delayed test split.

Second, **statistical power on rare classes is limited and single-seed variance remains untested**. Only 27 evaluated non-root GO terms (4 MF, 21 BP, and 2 CC; 5 to 14 positive test proteins each) fall below 100 training-pool annotations. Paired bootstraps confirm that semantic SemLap50 strongly outperforms both Random SemLap50 and geometry-preserving Shuffled Anc2Vec SemLap50 (*p* < 0.001), yet Anc2Vec SemLap50's +0.0148 rare AUROC edge over Dense+Prior (+0.0189 with root masking) is not statistically significant (*p* = 0.339 and *p* = 0.202) and was measured on a single training seed (seed 1 on Colab Pro) due to finite cloud GPU quotas. Moreover, uniform smoothing at *λ*~lap~ = 50.0 reduced Rare Macro AUPR (0.0785 vs. 0.1350 for Dense+Prior) and left a small CNN-only MF *F*~max~ gap (0.406 vs. 0.425).

Third, **benchmark preprocessing differs from official Kaggle CAFA5 / `CAFA-evaluator` scoring**. Following upstream DeepGOPlus, training and primary evaluation propagated annotations across all five relations in `go-basic.obo` (`with_rels=True`), omitted `toi_2025_03.tsv` filtering, removed 44 exact-sequence duplicates, and computed conditional IC dynamically from training annotations rather than using external CAFA5 IA weights. Post-hoc strict *is_a* + *part_of* re-scoring confirms that MF/CC metrics are unchanged and BP/Rare rankings hold (Section 5.3.3), though strict CAFA5 leaderboard parity would require retraining on *is_a* + *part_of* targets. Similarly, applying the `>= 50` vocabulary filter before the 90/10 split uses validation label counts (causing 408 terms, 6.05%, to dip below 50 in the 90% training split, with zero test data used); exact-duplicate filtering does not eliminate non-identical homologous sequences across splits; and truncating sequences at 2,000 residues affects 2.26% of training and 1.20% of test proteins.

Finally, **scope and representation caveats remain**. While the matched Colab Pro L4 Subspace and Root-Masked controls resolve cross-phase hardware confounding and root-hub concerns for Anc2Vec, the earlier local Dense (Baseline) and other Subspace checkpoints ran in `float32` at batch size 16. On the representation side, PPMI-SVD computed from propagated annotations inherently mixes empirical cross-ontology coupling (18.24% of edges) with 25.1%–29.9% ancestor–descendant overlap (Section 3.4.2), and fixing DeepGOPlus's 1D-CNN backbone leaves open how SemLap50 interacts with stronger Protein Language Models such as ESM-2 [27].

---

# Chapter 6: Conclusion and Future Work

## 6.1 Summary of Findings

This thesis evaluated three 200-dimensional Gene Ontology term representation strategies—ontology structure (Anc2Vec), textual definitions (PubMedBERT Text), and propagated empirical co-annotations (PPMI-SVD Co-occurrence)—on a fixed DeepGOPlus 1D-CNN backbone using a CAFA5-derived held-out no-knowledge benchmark (143,919 annotated proteins and 6,748 target GO terms). Comparing these strategies against Dense (Baseline), matched prior-calibrated Dense+Prior, Random Gaussian, and matched-hardware L4 controls (Subspace, geometry-preserving Shuffled Anc2Vec, and Root-Masked Anc2Vec) supports four main conclusions.

First, **output-head rank capacity strongly limits naive embedding integration**. Factorizing DeepGOPlus's output layer through a frozen 200-dimensional embedding matrix imposes an architectural Rank-200 Subspace Bottleneck that degrades frequent-term and overall accuracy across Molecular Function and Biological Process. A matched-hardware Colab Pro L4 control of Anc2Vec Subspace confirms that this degradation is architectural rather than an environment artifact (trailing Anc2Vec SemLap50 by −0.0718 macro AUROC, *p* < 0.001, and −0.072 CNN-only MF *F*~max~).

Second, **prior-calibrated full-rank dense classification (Dense+Prior) is a strong primary baseline**. Initializing output biases to training log-odds alone raises class-centric macro AUROC from 0.7769 to 0.7963 (best validation BCE 0.02029) and maintains the highest overall macro AUROC (0.7963) and CNN-only MF *F*~max~ (0.425) across all matched cloud runs. Including this matched *λ*~lap~ = 0 baseline prevents routine optimization gains from being mistakenly attributed to GO term embeddings.

Third, **full-rank diffusion-residual regularization (SemLap50) removes the rank bottleneck with zero inference overhead, and its rare-term behavior is driven by biological GO neighborhoods**. Adding roughly 24%–30% training-time overhead on an L4 GPU and 0% latency at inference, SemLap50 recovers most of the subspace degradation. Both isotropic Random SemLap50 (0.6567 rare AUROC) and geometry- and degree-preserving Shuffled Anc2Vec SemLap50 (0.6896 rare AUROC) collapse on rare classes, confirming that genuine biological GO neighborhoods—not generic smoothing or anisotropic vector geometry—drive semantic transfer (*p* < 0.001).

Fourth, **representation trade-offs depend on class frequency and evaluation metric**. Under SemLap50, Cooc SemLap50 closely matches Dense+Prior across all 1,148 evaluated terms (0.7940 vs. 0.7963, *p* = 0.348), whereas ontology-driven Anc2Vec SemLap50 reaches the highest single-run rare-term AUROC (0.8122; 0.8163 with untrained roots masked) and hybrid CC *F*~max~ (0.667). At the same time, its +0.0148 rare-AUROC margin over Dense+Prior is not statistically significant in this single-seed 27-term evaluation (*p* = 0.339), and uniform Laplacian smoothing reduces Rare Macro AUPR (0.0785 vs. 0.1350). Thus, SemLap50's rare-term gains represent a promising signal for long-tail ranking that warrants multi-seed validation and top-tail calibration rather than a general claim of superiority over Dense+Prior.

## 6.2 Future Work

Several concrete extensions follow directly from these findings and limitations:

1. **Strict GO-closure retraining and blind multi-seed validation:** Re-propagating training targets strictly over *is_a* and *part_of* relations, evaluating directly with official `CAFA-evaluator` (external IA weights and TOI filtering), and repeating key comparisons across 3–5 random seeds on a strictly unseen time-delayed split would establish tight confidence intervals and direct CAFA benchmark comparability.
2. **Preserving top-tail rare-term AUPR alongside AUROC:** Because uniform *λ*~lap~ = 50.0 lowered Rare Macro AUPR (0.0785 vs. 0.1350) and left a small CNN-only MF *F*~max~ gap, future work should tune *λ*~lap~ separately per subontology (MF, BP, CC), test asymmetric or capped neighbor smoothing so strong positive weights are not shrunk toward low-confidence neighbors, and evaluate post-hoc logit calibration.
3. **Cleaner multi-view GO representations:** Building a pre-closure (direct-annotation) or ancestor-masked PPMI-SVD embedding would separate genuine cross-ontology co-annotation from DAG propagation overlap. Combining root-masked ontology neighborhoods (*S*~*K*~(*E*~anc2vec~)) and textual neighborhoods (*S*~*K*~(*E*~text~)) on rare terms with co-occurrence neighborhoods (*S*~*K*~(*E*~cooc~)) on frequent terms inside a multi-view diffusion-residual head is a natural zero-inference-overhead extension.
4. **Stronger sequence encoders and zero-shot extension:** Replacing DeepGOPlus's 1D-CNN with a Protein Language Model such as ESM-2 [27] or ProtT5 [26] while keeping the SemLap50 head unchanged would test whether graph-based output smoothing complements PLM sequence representations, and pairing it with text-matching or geometric $\mathcal{EL}^{++}$ methods [21], [61] could extend coverage to strict zero-shot GO terms (*n*~*i*~ = 0).

---

# APPENDICES

## Appendix A: Validation-Tuned Hybrid Blending Weights

In hybrid mode, each trained neural variant is blended with homology-based DiamondScore predictions using subontology-specific weights *α*~MF~, *α*~BP~, *α*~CC~ ∈ [0.45, 0.74] (step 0.01) selected on a deterministic 2,000-protein subsample (seed 0) of the 14,225-protein validation split (`-mp 2000`) to stay within WSL2 memory limits. After downloading the Colab Pro checkpoints and predictions (Dense+Prior, the four primary SemLap50 variants, and the three matched L4 controls), validation *α*~*o*~ grid search for all 14 neural models was executed locally on the CPU by minimizing $S_{\min} / d_o - F_{\max} - \text{AUPR}$ ($d_o \in \{15, 40, 10\}$ for MF, BP, CC). Table A.1 lists the tuned blending weights across all 14 neural variants.

The validation-tuned *α*~*o*~ weights are consistent with the Rank-200 Subspace Bottleneck analyzed in Chapter 5. The weakest subspace head, Anc2Vec Subspace (Unnorm, Zero Bias), shifted maximum weight onto DIAMOND (*α*~MF~ = 0.74, *α*~BP~ = 0.71, *α*~CC~ = 0.73), and both local and matched L4 normalized semantic subspace heads similarly kept high DIAMOND weight on BP (*α*~BP~ = 0.74) and MF (*α*~MF~ = 0.64–0.72). Restoring full rank under SemLap50 shifted weight back toward the neural head across all three subontologies (*α*~MF~ = 0.52–0.58, *α*~BP~ = 0.64–0.69, *α*~CC~ = 0.49–0.56), closely matching the calibrated Dense+Prior baseline (0.54 / 0.66 / 0.48) and the Root-Masked Anc2Vec SemLap50 control (0.57 / 0.66 / 0.54).

Table A.1. Validation-tuned DIAMOND blending weights across all 14 neural variants (11 primary models and 3 matched Colab Pro L4 controls).

| Model Variant | *α*~MF~ | *α*~BP~ | *α*~CC~ |
| :--- | :---: | :---: | :---: |
| DeepGOPlus Dense (Baseline) | 0.69 | 0.66 | 0.51 |
| DeepGOPlus Dense+Prior (Matched) | 0.54 | 0.66 | 0.48 |
| Anc2Vec Subspace (Unnorm, Zero Bias) | 0.74 | 0.71 | 0.73 |
| Random Subspace (rank ≤ 200) | 0.61 | 0.71 | 0.55 |
| Anc2Vec Subspace (rank ≤ 200) | 0.72 | 0.74 | 0.63 |
| Text Subspace (rank ≤ 200) | 0.67 | 0.74 | 0.55 |
| Cooc Subspace (rank ≤ 200) | 0.68 | 0.74 | 0.59 |
| Random SemLap50 | 0.58 | 0.68 | 0.52 |
| Anc2Vec SemLap50 | 0.55 | 0.69 | 0.56 |
| Text SemLap50 | 0.52 | 0.64 | 0.55 |
| Cooc SemLap50 | 0.58 | 0.69 | 0.49 |
| Anc2Vec Subspace (L4, FP16, bs=64 control) | 0.64 | 0.74 | 0.56 |
| Shuffled Anc2Vec SemLap50 (L4 control) | 0.58 | 0.68 | 0.60 |
| Root-Masked Anc2Vec SemLap50 (L4 control) | 0.57 | 0.66 | 0.54 |

*Note: Primary tuning outputs are archived in `metadata/alphas_validation.json` (Dense (Baseline)) and `metadata/alphas_validation_<variant>.json`; matched Colab Pro L4 control alphas are archived in `tier3_controls/alphas_validation_<tag>.json`. Fixed presets `alphas_cnn_only.json` (0.00 / 0.00 / 0.00) and `alphas_diamond_only.json` (1.00 / 1.00 / 1.00) evaluate pure CNN-only and DIAMOND-Only modes. Source: Author's local validation alpha-tuning logs (`find_alphas.py`).*

## Appendix B: Repository Organization, Reproducibility Metadata, and Scripts

All code, training logs, evaluation summaries, and matched control scripts for this thesis are archived in the `DeepGOPlus-CAFA5` GitHub repository (`https://github.com/LMC1103/DeepGOPlus-CAFA5`, base commit `33bf23f`, followed by the minimal backward-compatible `--mask-roots` and `LabelEmbeddingOutput` FP16-cast additions for the matched Colab Pro L4 controls). Local CPU/GPU preprocessing and evaluation ran in the `deepgoplus-cafa5` Conda environment (`Python 3.10.22`, `TensorFlow 2.15.1`, `NumPy 1.23.5`, `pandas 1.5.3`, `SciPy 1.15.3`, `scikit-learn 1.7.2`, `h5py 3.16.0`), while full-scale cloud training ran on Google Colab Pro (`Python 3.13.16`, `TensorFlow 2.21.0`, `tf_keras 2.21.0`). Table B.1 maps each experimental step to its primary script, and Table B.2 records SHA-256 verification digests for the core data and result artifacts.

Table B.1. Primary scripts in `DeepGOPlus-CAFA5` for reproducing thesis experiments.

| Script / Artifact | Role in Experimental Pipeline |
| :--- | :--- |
| `cafa5_to_pandas.py` & `deepgoplus_data.py` | Parse CAFA5 Kaggle training/test sequences and Zenodo `eval_terms_no_knowledge_2025_03.tsv`, propagate over `go.obo` (`with_rels=True`), apply pre-split `>= 50` filter (6,748 terms), remove 44 exact-sequence duplicates, and build deterministic seed-0 90/10 splits |
| `anc2vec_embed.py` | Batch-streaming Anc2Vec training over 43,248 non-obsolete GO terms (`train`, local RTX 4060 `float32`, ~13 min), CAFA5 alignment (`align`), and matched-scale Random Gaussian control |
| `text_embed.py` | Two-stage PubMedBERT encoding (`encode` in isolated PyTorch env, local CPU, ~15 min) and full-SVD PCA(768 → 200, 93.7% variance) projection (`align`) |
| `cooc_embed.py` | Training-only 90%-split PPMI matrix construction and truncated randomized SVD (*U*Σ^0.5^, 83.2% energy; local CPU, ~27 s) |
| `label_emb_head.py` | Custom Keras heads (`LabelEmbeddingOutput`, `SemanticLaplacianOutput`), `prior_logits`, `adaptive_class_weights`, and `build_semantic_knn` (with optional `mask_cols` root masking) |
| `deepgoplus.py` | Fixed 16-branch 1D-CNN backbone (using `aminoacids.py` channel-0 padding), deterministic 90/10 split, checkpointing, and prediction; supports `--head-mode subspace` and `--head-mode laplacian` (default on commit `33bf23f`), `--fp16`, `--seed 1`, `--label-emb-file`, and `--mask-roots` |
| `find_alphas.py` | Local CPU validation-set grid search (`-mp 2000` deterministic 2,000-protein validation subsample, seed 0; grid 0.45–0.74) tuning *α*~MF~, *α*~BP~, *α*~CC~ |
| `evaluate_deepgoplus.py` & `collect_results.py` | Local CPU protein-centric CAFA5-derived *F*~max~, *S*~min~, and AUPR evaluation (100 thresholds, dynamic log~2~ IC) producing `results_cafa5/comparison.csv` |
| `eval_class_auc.py` | Local CPU class-centric macro AUROC (1,148 test GO terms) and Rare < 100 AUROC (27 terms) producing `results_cafa5/class_auc_comparison.csv` |

*Note: Legacy `pilot_head.py` and `pilot_gate.py` scripts in the repository correspond strictly to the earlier 3-epoch rank-200 Subspace stability pilots; SemLap50 hyperparameters (λ~lap~ = 50.0, K = 16, γ = 0.85) were screened via the separate two-stage local pre-training ablation described in Section 4.2. Source: Author's capstone repository (`DeepGOPlus-CAFA5`).*

Table B.2. SHA-256 checksums of core dataset, result, and matched L4 control artifacts.

| Artifact Path | SHA-256 Prefix (12 Hex Chars) | Pipeline Role |
| :--- | :---: | :--- |
| `data/go.obo` | `0c0062efbb1b` | CAFA5 `go-basic.obo` release `2023-01-01` (43,248 non-obsolete terms) |
| `data/terms.pkl` | `79287b88c383` | Aligned 6,748 target GO term vocabulary |
| `data/train_data.pkl` | `7cf13bbfb2e1` | Full 142,246 Kaggle training pool (propagated) |
| `data/test_data.pkl` | `25449a8154a6` | 1,673 exact-duplicate-filtered held-out test proteins |
| `results_cafa5/comparison.csv` | `0667c8aeba35` | Primary protein-centric metrics (Tables 5.1 and 5.2) |
| `results_cafa5/class_auc_comparison.csv` | `42c05b2ea4c9` | Primary class-centric AUROC metrics (Table 5.3) |
| `data/tier3_controls/label_emb_anc2vec_shuffled_seed0.npz` | `1a60391ea8cd` | Geometry-preserving row-permuted Anc2Vec control (Table 5.5) |

*Note: Exact reproduction commands on commit `33bf23f`: (1) Dense+Prior: `python -u deepgoplus.py --head dense --bias-init prior --seed 1 --batch-size 64 --epochs 12 --patience 4 --fp16`; (2) SemLap50 (`H` ∈ {`random`, `anc2vec`, `text`, `cooc`}): `python -u deepgoplus.py --head $H --head-mode laplacian --lap-lambda 50 --lap-topk 16 --bias-init prior --seed 1 --batch-size 64 --epochs 12 --patience 4 --fp16` (add `--mask-roots` for Root-Masked Anc2Vec, or replace `--head $H` with `--label-emb-file data/tier3_controls/label_emb_anc2vec_shuffled_seed0.npz` for Shuffled Anc2Vec); (3) Subspace heads require `--head-mode subspace --normalize-embeddings --bias-init prior` (using `--batch-size 16` for local `float32` runs or `--batch-size 64 --fp16` for the matched L4 control); (4) aggregate Tables 5.1–5.3 via `python collect_results.py` and `python eval_class_auc.py`. Source: Author's local repository SHA-256 manifest and training logs.*