# Stage 2 Clean-Room Execution Report (Colab Web UI + Google Drive -> Local CPU)

- **Execution Status:** **`COMPLETE`**
- **Stage 3 Readiness:** **`READY_FOR_STAGE_3`**
- **Execution Mode:** `colab_web_drive_zero_cli` (`0` Colab CLI calls)
- **Halt Reason:** `None (clean completion)`
- **Git Branch / Commit:** `fix/clean-room-remediation` @ `b9ae67e`
- **Started (UTC):** `2026-12-30T16:12:39Z`
- **Imported (UTC):** `2026-12-31T21:09:45Z`
- **Finished (UTC):** `2027-01-01T05:57:27Z`
- **Colab Step 2 Training Wall Time:** `52581.9 s` (`14.61 hr`)
- **Colab GPU Provenance (Uniformity Lock Verified):** `NVIDIA L4` (`NVIDIA L4, 23034 MiB, 580.82.07`)
- **Remote Colab Software Stack:** Python `3.13.18`, TensorFlow `2.22.0`, `tf_keras` `2.22.0` (`TF_USE_LEGACY_KERAS=1`), NumPy `2.4.6`, Pandas `2.2.3`, SciPy `1.16.3`, h5py `3.14.0`
- **Local Step 3 Environment (`deepgoplus-cafa5`):** Python `3.10.22`, TensorFlow `2.15.1`, NumPy `1.23.5`, Pandas `1.5.3` (`CUDA_VISIBLE_DEVICES=""`)

---

## 1. Step 1 Blind Validation Hyperparameter Selection

- **`selected_gamma`:** `0.0`
- **`selected_lap_lambda`:** `50.0`
- **Canonical Tag Note:** Blind validation selected lap_lambda=50 (exact match to canonical *_lap50_prior file tags) and gamma=0.

---

## 2. Step 2 Uniform GPU Clean-Room Training Summary

| # | Model | Canonical Tag | GPU | Status | Wall (s) | Epochs | Best Ep | Best Val Loss |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Dense (Baseline) | `dense` | `NVIDIA L4` | `COMPLETED` | 4840.6 | 11 | 7 | 0.02045 |
| 2 | Dense+Prior | `dense_prior` | `NVIDIA L4` | `COMPLETED` | 3574.9 | 8 | 4 | 0.019844 |
| 3 | Random Subspace | `random_norm_prior` | `NVIDIA L4` | `COMPLETED` | 3378.2 | 8 | 4 | 0.024082 |
| 4 | Anc2Vec Subspace | `anc2vec_norm_prior` | `NVIDIA L4` | `COMPLETED` | 3384.2 | 8 | 4 | 0.022817 |
| 5 | Text Subspace | `text_norm_prior` | `NVIDIA L4` | `COMPLETED` | 4204.2 | 10 | 6 | 0.02208 |
| 6 | Cooc Subspace | `cooc_norm_prior` | `NVIDIA L4` | `COMPLETED` | 3374.1 | 8 | 4 | 0.02082 |
| 7 | Random SemLap | `random_lap50_prior` | `NVIDIA L4` | `COMPLETED` | 6676.7 | 12 | 10 | 0.020672 |
| 8 | Anc2Vec SemLap | `anc2vec_lap50_prior` | `NVIDIA L4` | `COMPLETED` | 6011.9 | 11 | 7 | 0.020598 |
| 9 | Text SemLap | `text_lap50_prior` | `NVIDIA L4` | `COMPLETED` | 6010.2 | 11 | 7 | 0.02079 |
| 10 | Cooc SemLap | `cooc_lap50_prior` | `NVIDIA L4` | `COMPLETED` | 4389.7 | 8 | 4 | 0.0205 |
| 11 | Shuffled Anc2Vec SemLap | `anc2vec_shuffled_lap50_prior` | `NVIDIA L4` | `COMPLETED` | 6737.2 | 12 | 11 | 0.020724 |

---

## 3. Step 3 Local CPU Evaluation & Headline Metrics Preview

- **Step 3 Status:** `COMPLETED` (mode: `direct_local_cpu_zero_cli`)
  - Command 1: `exit_code=0` (`0.0 s`)
  - Command 2: `exit_code=0` (`12902.7 s`)
  - Command 3: `exit_code=0` (`0.4 s`)
  - Command 4: `exit_code=0` (`59.6 s`)
  - Command 5: `exit_code=0` (`9643.2 s`)
  - Command 6: `exit_code=0` (`3.0 s`)

### Protein-Centric Headline Preview (`results_cafa5/comparison.csv`)

```text
                                     MF_wFmax  MF_Fmax  BP_wFmax  BP_Fmax  CC_wFmax  CC_Fmax  MF_AUPR  BP_AUPR  CC_AUPR
DIAMOND-Only                            0.607    0.611     0.334    0.357     0.529    0.622    0.499    0.230    0.543
Dense (Baseline), CNN-only              0.430    0.446     0.281    0.316     0.491    0.624    0.370    0.234    0.634
Dense (Baseline), hybrid                0.598    0.590     0.355    0.377     0.558    0.655    0.542    0.290    0.673
Dense+Prior, CNN-only                   0.417    0.437     0.272    0.312     0.487    0.632    0.391    0.232    0.635
Dense+Prior, hybrid                     0.598    0.594     0.353    0.376     0.556    0.658    0.557    0.289    0.677
Random Subspace, CNN-only               0.305    0.321     0.227    0.262     0.426    0.609    0.206    0.182    0.612
Random Subspace, hybrid                 0.598    0.593     0.352    0.372     0.558    0.661    0.508    0.278    0.668
Anc2Vec Subspace, CNN-only              0.302    0.334     0.246    0.285     0.424    0.596    0.232    0.201    0.592
Anc2Vec Subspace, hybrid                0.599    0.589     0.344    0.364     0.549    0.652    0.516    0.280    0.664
Text Subspace, CNN-only                 0.357    0.374     0.255    0.294     0.449    0.608    0.272    0.208    0.612
Text Subspace, hybrid                   0.601    0.596     0.345    0.366     0.551    0.654    0.516    0.282    0.667
Cooc Subspace, CNN-only                 0.380    0.396     0.268    0.304     0.473    0.620    0.349    0.224    0.625
Cooc Subspace, hybrid                   0.604    0.604     0.356    0.378     0.553    0.655    0.557    0.289    0.672
Random SemLap50, CNN-only               0.404    0.416     0.270    0.314     0.487    0.628    0.349    0.235    0.643
Random SemLap50, hybrid                 0.603    0.601     0.352    0.374     0.560    0.665    0.541    0.289    0.683
Anc2Vec SemLap50, CNN-only              0.406    0.415     0.272    0.311     0.485    0.625    0.339    0.230    0.639
Anc2Vec SemLap50, hybrid                0.599    0.590     0.352    0.376     0.561    0.662    0.536    0.288    0.677
Text SemLap50, CNN-only                 0.397    0.407     0.269    0.309     0.473    0.624    0.326    0.228    0.632
Text SemLap50, hybrid                   0.598    0.590     0.352    0.374     0.560    0.666    0.532    0.287    0.679
Cooc SemLap50, CNN-only                 0.381    0.398     0.270    0.308     0.467    0.622    0.346    0.226    0.628
Cooc SemLap50, hybrid                   0.595    0.593     0.349    0.370     0.557    0.661    0.548    0.286    0.677
Shuffled Anc2Vec SemLap50, CNN-only     0.414    0.429     0.274    0.315     0.483    0.625    0.365    0.237    0.647
Shuffled Anc2Vec SemLap50, hybrid       0.605    0.603     0.356    0.379     0.549    0.655    0.548    0.293    0.680
```

### Class-Centric Headline Preview (`results_cafa5/class_auc_comparison.csv`)

```text
                    Model  Best_Val_Loss  Class_AUC_All(1074)  Class_AUC_MF  Class_AUC_BP  Class_AUC_CC  Rare_lt100_AUC(28)  Macro_AUPR_All  Rare_lt100_AUPR  Prop_Class_AUC_All(1074)  Prop_Class_AUC_MF  Prop_Class_AUC_BP  Prop_Class_AUC_CC  Prop_Rare_lt100_AUC(28)  Prop_Macro_AUPR_All  Prop_Rare_lt100_AUPR
         Dense (Baseline)        0.02045               0.7902        0.8873        0.7631        0.8197              0.7761          0.1903           0.1499                    0.7906             0.8874             0.7630             0.8230                   0.7778               0.1825                0.1495
              Dense+Prior        0.01984               0.8029        0.8917        0.7788        0.8270              0.7770          0.1754           0.0913                    0.8027             0.8915             0.7780             0.8294                   0.7740               0.1745                0.0936
          Random Subspace        0.02408               0.6273        0.6887        0.6064        0.6636              0.5463          0.0800           0.0169                    0.6213             0.6899             0.5975             0.6640                   0.5506               0.0784                0.0185
         Anc2Vec Subspace        0.02282               0.7246        0.7897        0.7135        0.7112              0.7313          0.1006           0.0510                    0.7231             0.7896             0.7103             0.7162                   0.7293               0.1014                0.0476
            Text Subspace        0.02208               0.7575        0.8522        0.7358        0.7637              0.7809          0.1357           0.0811                    0.7571             0.8468             0.7351             0.7702                   0.7875               0.1365                0.0821
            Cooc Subspace        0.02082               0.7985        0.8870        0.7762        0.8142              0.7919          0.1613           0.0986                    0.7978             0.8858             0.7753             0.8145                   0.7920               0.1595                0.0988
          Random SemLap50        0.02067               0.7827        0.8877        0.7541        0.8115              0.7216          0.1553           0.0526                    0.7815             0.8863             0.7523             0.8131                   0.7215               0.1538                0.0550
         Anc2Vec SemLap50        0.02060               0.7970        0.8940        0.7720        0.8169              0.8026          0.1665           0.0968                    0.7968             0.8942             0.7712             0.8185                   0.8029               0.1663                0.0952
            Text SemLap50        0.02079               0.7918        0.8869        0.7678        0.8087              0.8032          0.1591           0.0853                    0.7922             0.8867             0.7676             0.8126                   0.8032               0.1580                0.0848
            Cooc SemLap50        0.02050               0.7958        0.8863        0.7714        0.8196              0.7908          0.1511           0.0631                    0.7963             0.8873             0.7716             0.8209                   0.7919               0.1503                0.0635
Shuffled Anc2Vec SemLap50        0.02072               0.7865        0.8923        0.7568        0.8196              0.7026          0.1616           0.0535                    0.7839             0.8900             0.7531             0.8214                   0.7050               0.1597                0.0549
```

---

## 4. Key Artifact SHA-256 Checksums

- `data/training_anc2vec_lap50_prior.csv`: `7134b247e0f21ecf7704485772ce4076949d1600299235a05cb5c0f90d49d746`
- `data/training_anc2vec_norm_prior.csv`: `7c22f7266153470d097cfefefbb6a71d9db3b3a34bd4acd6178370c415c69771`
- `data/training_anc2vec_shuffled_lap50_prior.csv`: `02ee7222dfa48ba0190ac370ad5ea2d5787cee3b39ef22a336aa0ee6503d34ae`
- `data/training_cooc_lap50_prior.csv`: `aa0f3c74557f6710b3c0643403a3927b9706856a2958c93121dc9fff953eecdc`
- `data/training_cooc_norm_prior.csv`: `dbe508e5d93588ce15cfbc17320cfb82e5a5336891dc4aea8c06e0754c64aa27`
- `data/training_dense.csv`: `37e341a16fd4a30d97cf601219d07e7a60f6d490f97fc3a4e33d0d51ea93a956`
- `data/training_dense_prior.csv`: `a164ed0e2c7ce21e92f82045da50177b1b05ca191d5945a10d97eb99258785a8`
- `data/training_random_lap50_prior.csv`: `3881abc6717a7e229537c26a2cc4a55044a2ab5755a43a9174d428456cb11baa`
- `data/training_random_norm_prior.csv`: `c60a52c350a4f97ca9b66d1e4c18b83e5a3516ad59f5934da57f2263e9abed5e`
- `data/training_text_lap50_prior.csv`: `e80f4337506eba6246c1a256bef9443d9eb4a8f4e793fe32dc5b7d804bbe4260`
- `data/training_text_norm_prior.csv`: `98a0dff892caf7fba01bc6a10e6bbf6f5787e04496419eed1874bc49d1d0e63c`
- `results_cafa5/class_auc_comparison.csv`: `feac2ff8b0b3c842d8df8843b98e50d15b4793c16ef7f8f991b8dffcf99473b0`
- `results_cafa5/comparison.csv`: `bbec9924d11bea2dddead556d8a512e87a4094eafe7d0897c277a7f989fb5822`
- `results_cafa5/stage1_blind_val_sweep.csv`: `b9cf35e05fed164d54ea1d4f2fd0e1765c57700ff81c6055255dda6d7fb8efe3`
- `results_cafa5/stage1_blind_val_sweep.json`: `fb7ce33f700dac4734af36ac3680685402ae8c313cb0b4bcf2601a41f6d3ab88`
- `results_cafa5/stage2_blind_val_pilot.csv`: `c9014913ec0419b4b746dd01a31fc0e3e6ccd180512a674d3d41445a93744d70`
- `results_cafa5/stage2_blind_val_pilot.json`: `940a48df77c34c0347029c68c6b3768c05c82a5f15e4e671ed5e712d9d04b071`
- `results_cafa5/supplementary/frequency_bins_class_metrics.csv`: `eb3be3bcc707f40baf6bebd0e9ec638770a24a5ce586b5641eca349b3cfddeed`
- `results_cafa5/supplementary/paired_bootstrap_tests.csv`: `9d163c6da6f48958398ffa27f4cab9d2988680d546616290b8a11c5cd40ad8b9`
- `results_cafa5/supplementary/protein_centric_full.csv`: `94fefd19a6ab41dfec9e34f0fc566a8448e2d7662bdb5e2b9db41151d29e000d`
- `results_cafa5/supplementary/supplementary_summary.json`: `40425e67fa02843f6ac13f365ae5109ee139d9bcf7ebe6f15209968c293aed70`
- `thesis_paper/figures/fig_3_1_architecture.png`: `5f9b9cf6d61e0ba5376c2356368d8521d1e3e66d8ce606f82ce723bbddeed30c`
- `thesis_paper/figures/fig_3_2_adaptive_weights.png`: `727b1de56977b27be3c89ad304929ea3fbd4cd0926d6def850fbd6812547e974`
- `thesis_paper/figures/fig_5_1_cnn_fmax_recovery.png`: `fe6721b2a407454cc382ed38a2cae2de016473f6a0179e31d92c1bcc9980cc8a`
- `thesis_paper/figures/fig_5_2_hybrid_comparison.png`: `6d991f702f8e8e617b549c9e574cb9ee22541db83f08b49d9ba0aeb9d2358cdb`
- `thesis_paper/figures/fig_5_3_macro_vs_rare_auroc.png`: `5ef10301b8768037ef764d71b72332fd50f1fa2411213792abf3ff5f57164bbd`
