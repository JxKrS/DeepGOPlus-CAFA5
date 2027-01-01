# Stage 2 Zero-CLI Colab Web UI + Google Drive Execution Runbook

This runbook executes **Stage 2 (Step 1 blind validation selection + all 11 Step 2 clean-room models)** inside the **Google Colab Web Browser UI** with crash-safe **Google Drive persistence**, followed by **100% local CPU Step 3 evaluation** in WSL2 (`deepgoplus-cafa5`).

> **Note:** Step 0 (`anc2vec_all.npz`, `label_emb_anc2vec.npz`, `label_emb_random.npz`, and `label_emb_anc2vec_shuffled_seed0.npz` under strict 2-relation `is_a` + `part_of` closure) is already completed and verified locally, so `pack_stage2_for_drive.py` bundles those 4 files directly and the notebook automatically starts at Step 1.

---

## 1. Prerequisites & Google Drive Space Check

- **Google Drive free space:** Ensure at least **`8–10 GB`** of free space in Google Drive (`outputs/` stores 11 model `.h5` checkpoints + compressed `.npz` prediction bridges + logs, totaling ~6.5–7.5 GB, plus ~115 MB for the input bundle).
- **WSL2 repository state:** Branch `fix/clean-room-remediation` in `/home/luumi/projects/DeepGOPlus-CAFA5`.

---

## 2. Pack Clean-Room Bundle in WSL2 & Copy to Windows

1. Build and SHA-256-verify the export bundle in WSL2:
   ```bash
   cd /home/luumi/projects/DeepGOPlus-CAFA5 && \
   /home/luumi/miniconda3/envs/deepgoplus-cafa5/bin/python -B pack_stage2_for_drive.py
   ```
   This writes three files to `/tmp/stage2_drive_export/`:
   - `stage2_drive_bundle.tar.gz` (scripts, `metadata/*.json`, patched `anc2vec_repo/`, clean-room `data/` splits, and all 4 Step 0 `.npz` files)
   - `stage2_colab_web.ipynb` (resumable 4-cell Colab Web UI notebook)
   - `bundle_manifest.json` (SHA-256 manifest)

2. Copy `/tmp/stage2_drive_export/*` to your Windows Desktop and open File Explorer:
   ```bash
   mkdir -p /mnt/c/Users/lmc/Desktop/stage2_colab_upload && \
   cp -v /tmp/stage2_drive_export/* /mnt/c/Users/lmc/Desktop/stage2_colab_upload/ && \
   explorer.exe "$(wslpath -w /mnt/c/Users/lmc/Desktop/stage2_colab_upload)"
   ```

---

## 3. Upload to Google Drive

1. Open [Google Drive](https://drive.google.com/) in your browser.
2. Create folder **`DeepGOPlus_Stage2`** at the root of **My Drive** (`/MyDrive/DeepGOPlus_Stage2/`).
3. Upload the files from `Desktop\stage2_colab_upload\` into `/MyDrive/DeepGOPlus_Stage2/`:
   - `stage2_drive_bundle.tar.gz` *(required)*
   - `stage2_colab_web.ipynb` *(required)*
   - `bundle_manifest.json` *(recommended — Cell 1 automatically cross-checks the tarball SHA-256 when present)*

---

## 4. Run `stage2_colab_web.ipynb` in Google Colab Web UI

1. In Google Drive (`/MyDrive/DeepGOPlus_Stage2/`), double-click **`stage2_colab_web.ipynb`** to open it in **Google Colab**.
2. **Select GPU Runtime (`HIGH-01` Uniform-GPU Rule):**
   - Click **Runtime -> Change runtime type -> Hardware accelerator**.
   - Select **`L4` GPU** first (preferred).
   - If `L4` is out of capacity in your region, select **`A100` GPU** and use **`A100` uniformly for all 11 models**.
   - **Never use `T4`, `G4`, or CPU**, and **never mix GPUs across models**. Cell 1 hard-blocks any non-`L4`/non-`A100` GPU before spending Compute Units and writes `outputs/stage2_gpu_lock.json` on Drive so any resumed session rejects a mismatched GPU automatically.
3. Click the **Resources / Compute Units** indicator in the top-right corner of Colab to verify your connected GPU (`NVIDIA L4` or `NVIDIA A100`) and live CU/hr burn rate.
4. Keep `AUTO_DISCONNECT_WHEN_DONE = True` at the top of Cell 1 and click **Runtime -> Run all**.
5. **What happens automatically:**
   - **Cell 1:** Enforces `TF_USE_LEGACY_KERAS=1` before importing TensorFlow, locks the GPU identity, mounts Drive, extracts `/content/work/`, verifies `onto.py` SHA-256 (`bae9770a...`) and all 4 Step 0 `.npz` files.
   - **Cell 2 (Step 1):** Runs `sweep_semlap_stage1.py` (deleting the temporary frozen feature cache afterward) and `pilot_semlap_stage2.py`, saving CSVs, JSONs, and logs atomically to Drive.
   - **Cell 3 (Step 2):** Trains Models `1..11` sequentially, converts predictions to portable `.npz` bridges (`preds_f32` + `labels_i32` on test; `preds_f32` on valid), copies `.h5` + `.npz` + `.csv` atomically to `outputs/models/<tag>/` (`model_manifest.json` written last), and immediately deletes heavy `.h5`/`.pkl`/`.npz` files from Colab VM disk.
   - **Cell 4 (Audit & Auto-Disconnect):** Audits SHA-256 checksums for Step 1 + all `11/11` models, writes `outputs/DOWNLOAD_READY_MANIFEST.json`, flushes Google Drive FUSE (`os.sync()` + `25 s` sleep), and calls `google.colab.runtime.unassign()` so zero idle Compute Units are burned after completion.
6. **If your browser tab disconnects mid-run:**
   - Reopen `stage2_colab_web.ipynb`, connect to the **exact same GPU type** (`L4` or `A100` matching `outputs/stage2_gpu_lock.json`), and click **Runtime -> Run all**.
   - Completed Step 1 files and every model with a verified `model_manifest.json` are skipped automatically; execution resumes at the first unfinished model.
7. **After completion:** Confirm in the top-right Colab runtime menu (**Runtime -> Manage sessions**) that no active GPU runtime remains assigned.

---

## 5. Download `outputs/` from Google Drive into a Dedicated Folder

1. Create a dedicated empty folder on Windows:
   `C:\Users\lmc\Downloads\stage2_outputs\`
2. In Google Drive, open `/MyDrive/DeepGOPlus_Stage2/`, right-click the **`outputs`** folder, and click **Download**.
3. Google Drive will package `outputs` into one or more split zip files (`outputs-2026...001.zip`, `outputs-2026...002.zip`, ...).
4. Save **all** downloaded `outputs-*.zip` parts into **`C:\Users\lmc\Downloads\stage2_outputs\`** (keeping them in a dedicated subfolder keeps downloads tidy; the importer also inspects zip contents and safely skips any unrelated `.zip` archives).

---

## 6. Local Verification, Artifact Import & Direct CPU Step 3 Evaluation (WSL2)

1. *(Optional dry-run verification)* Verify all SHA-256 checksums without modifying repo files:
   ```bash
   cd /home/luumi/projects/DeepGOPlus-CAFA5 && \
   /home/luumi/miniconda3/envs/deepgoplus-cafa5/bin/python -B import_stage2_from_drive.py \
     --drive-outputs-dir /mnt/c/Users/lmc/Downloads/stage2_outputs \
     --verify-only
   ```

2. Run full artifact import (`pandas 1.5.3` `.pkl` reconstruction + HDF5 `InputLayer` normalization for TF `2.15.1`) **and** execute all 6 Step 3 local CPU evaluation + dynamic thesis figure commands:
   ```bash
   cd /home/luumi/projects/DeepGOPlus-CAFA5 && \
   /home/luumi/miniconda3/envs/deepgoplus-cafa5/bin/python -B import_stage2_from_drive.py \
     --drive-outputs-dir /mnt/c/Users/lmc/Downloads/stage2_outputs \
     --run-step3
   ```

3. *(If Step 3 is ever interrupted mid-way after artifacts were already imported)* Resume local CPU Step 3 directly without re-extracting the Drive `.zip` archives or repeating already-evaluated models:
   ```bash
   cd /home/luumi/projects/DeepGOPlus-CAFA5 && \
   /home/luumi/miniconda3/envs/deepgoplus-cafa5/bin/python -B import_stage2_from_drive.py \
     --resume-step3
   ```

---

## 7. Stage 3 Handoff Checklist

Before starting Stage 3 (thesis tables, prose synthesis, and final manuscript compilation), confirm:
- `STAGE2_EXECUTION_REPORT.md` shows **`Execution Status: COMPLETE`** and **`Stage 3 Readiness: READY_FOR_STAGE_3`**.
- `results_cafa5/stage2_execution_summary.json` has `"status": "COMPLETE"` and all 6 Step 3 commands exited with `exit_code: 0`.
- Key evaluation outputs exist and are populated:
  - `results_cafa5/stage1_blind_val_sweep.{csv,json}` & `results_cafa5/stage2_blind_val_pilot.{csv,json}`
  - `results_cafa5/comparison.csv`
  - `results_cafa5/class_auc_comparison.csv`
  - `results_cafa5/supplementary/{protein_centric_full.csv,frequency_bins_class_metrics.csv,paired_bootstrap_tests.csv,supplementary_summary.json}`
  - Regenerated dynamic figures in `thesis_paper/figures/*.png`
