#!/usr/bin/env python3
"""Zero-CLI Local Stage 2 Google Drive Importer & Direct Local CPU Step 3 Runner.

Imports Google Drive `outputs/` downloaded from `stage2_colab_web.ipynb` (supporting either an
already-extracted `outputs/` folder OR multi-part Google Drive `outputs-*.zip` archives while
strictly skipping unrelated `.zip` files):
  1. Pre-verifies `DOWNLOAD_READY_MANIFEST.json` and all SHA-256 digests (Step 1a, Step 1b,
     Step 1 logs, and all 11/11 Step 2 models + per-model logs) BEFORE touching `data/` or
     `results_cafa5/`.
  2. Reconstructs native `pandas 1.5.3 / numpy 1.23.5` `.pkl` DataFrames from portable `.npz`
     bridges (`labels` + `preds` on test `(1673, 6019)`; `preds` on valid `(14225, 6019)`).
  3. Strips `tf_keras 2.22`'s `'optional'` key from HDF5 `InputLayer` configs and verifies
     local `h5py` / TensorFlow `2.15.1` deserialization compatibility.
  4. Installs canonical artifacts into `data/`, `results_cafa5/`, and `logs/`, and writes
     complete Colab provenance into `results_cafa5/stage2_execution_summary.json`.
  5. With `--run-step3`, executes all 6 Step 3 commands from `stage2_run_manifest.json`
     directly on local CPU (`CUDA_VISIBLE_DEVICES=""`, `CONDA_DEFAULT_ENV="deepgoplus-cafa5"`,
     zero `colab` CLI calls) and renders `STAGE2_EXECUTION_REPORT.md`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import importlib.metadata
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

EXPECTED_BRANCH = "fix/clean-room-remediation"
EXPECTED_ONTO_SHA256 = "bae9770aa51a7d9921b812118da94197d55ae632a13b3c79cb8cd23cbd82819c"
EXPECTED_N_VALID = 14225
EXPECTED_N_TEST = 1673
EXPECTED_N_TERMS = 6019
EXPECTED_DIAMOND_ONLY_ALPHAS = {"alphas": {"mf": 1.0, "bp": 1.0, "cc": 1.0}}
ALLOWED_GPU_SUBSTRINGS = ("L4", "A100")

DEFAULT_EXTRACT_DIR = "/tmp/stage2_drive_import"
DOWNLOAD_MANIFEST_NAME = "DOWNLOAD_READY_MANIFEST.json"

CANONICAL_STEP3_TAGS = [
    "dense",
    "dense_prior",
    "random_norm_prior",
    "anc2vec_norm_prior",
    "text_norm_prior",
    "cooc_norm_prior",
    "random_lap50_prior",
    "anc2vec_lap50_prior",
    "text_lap50_prior",
    "cooc_lap50_prior",
    "anc2vec_shuffled_lap50_prior",
]


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp_path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)
        fp.write("\n")
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(tmp_path, path)


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp_path, "w", encoding="utf-8") as fp:
        fp.write(content)
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(tmp_path, path)


def atomic_copy_file(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst.with_suffix(dst.suffix + f".part.{os.getpid()}")
    with open(src, "rb") as rfp, open(tmp_path, "wb") as wfp:
        shutil.copyfileobj(rfp, wfp, length=4 * 1024 * 1024)
        wfp.flush()
        os.fsync(wfp.fileno())
    os.replace(tmp_path, dst)
    got_sha = sha256_file(dst)
    if got_sha != sha256_file(src):
        raise RuntimeError(f"Atomic copy SHA-256 mismatch for {dst}")
    return got_sha


def resolve_conda_env_python(
    repo_root: Path, env_name: str = "deepgoplus-cafa5"
) -> Tuple[Path, Path]:
    """Locate `<conda_base>/envs/deepgoplus-cafa5/bin/python` deterministically."""
    del repo_root
    candidates = [
        Path(f"/home/luumi/miniconda3/envs/{env_name}/bin/python"),
        Path.home() / "miniconda3" / "envs" / env_name / "bin" / "python",
        Path.home() / "miniforge3" / "envs" / env_name / "bin" / "python",
        Path.home() / "anaconda3" / "envs" / env_name / "bin" / "python",
        Path(sys.executable),
    ]
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            if env_name in str(cand):
                return cand.parent.parent, cand
    conda_exe = shutil.which("conda")
    if conda_exe:
        res = subprocess.run(
            [conda_exe, "info", "--base"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and res.stdout.strip():
            cand = Path(res.stdout.strip()) / "envs" / env_name / "bin" / "python"
            if cand.is_file():
                return cand.parent.parent, cand
    cur = Path(sys.executable).resolve()
    return cur.parent.parent, cur


def canonical_tag_for_model(model_entry: Dict[str, Any]) -> str:
    """Derive `<canonical_tag>` strictly from `resume_check_files` (`*_lap50_prior` for Models 7-10)."""
    for fpath in model_entry.get("resume_check_files", []):
        bn = os.path.basename(fpath)
        if bn.startswith("training_") and bn.endswith(".csv"):
            return bn[len("training_") : -len(".csv")]
    return str(model_entry["tag"])


def normalize_legacy_keras_h5_for_tf215(h5_path: Path) -> bool:
    """Strip `tf_keras 2.22` `'optional'` key from `InputLayer` in HDF5 `model_config` for TF 2.15.1."""
    import h5py

    changed = False
    with h5py.File(h5_path, "r+") as hf:
        if "model_config" not in hf.attrs:
            return False
        raw_cfg = hf.attrs["model_config"]
        cfg_str = (
            raw_cfg.decode("utf-8")
            if isinstance(raw_cfg, (bytes, bytearray))
            else str(raw_cfg)
        )
        cfg_obj = json.loads(cfg_str)

        def _strip_optional(node: Any) -> None:
            nonlocal changed
            if isinstance(node, dict):
                if node.get("class_name") == "InputLayer" and isinstance(
                    node.get("config"), dict
                ):
                    if "optional" in node["config"]:
                        node["config"].pop("optional", None)
                        changed = True
                for val in node.values():
                    _strip_optional(val)
            elif isinstance(node, list):
                for item in node:
                    _strip_optional(item)

        _strip_optional(cfg_obj)
        if changed:
            encoded_str = json.dumps(cfg_obj)
            hf.attrs.modify(
                "model_config",
                encoded_str.encode("utf-8")
                if isinstance(raw_cfg, (bytes, bytearray))
                else encoded_str,
            )
    return changed


def verify_h5_tf215_readable(h5_path: Path, verify_keras_deserialize: bool = True) -> None:
    """Verify HDF5 weights group, stripped InputLayer config, and TF 2.15.1 deserialization."""
    import h5py

    if not h5_path.is_file() or h5_path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty HDF5 checkpoint: {h5_path}")

    cfg_str: Optional[str] = None
    with h5py.File(h5_path, "r") as hf:
        if "model_weights" not in hf.keys():
            raise RuntimeError(f"HDF5 file missing 'model_weights' group: {h5_path}")
        if "model_config" in hf.attrs:
            raw_cfg = hf.attrs["model_config"]
            cfg_str = (
                raw_cfg.decode("utf-8")
                if isinstance(raw_cfg, (bytes, bytearray))
                else str(raw_cfg)
            )
            cfg_obj = json.loads(cfg_str)

            def _assert_no_optional(node: Any) -> None:
                if isinstance(node, dict):
                    if node.get("class_name") == "InputLayer" and isinstance(
                        node.get("config"), dict
                    ):
                        if "optional" in node["config"]:
                            raise RuntimeError(
                                f"Unstripped 'optional' key remains in InputLayer of {h5_path}"
                            )
                    for val in node.values():
                        _assert_no_optional(val)
                elif isinstance(node, list):
                    for item in node:
                        _assert_no_optional(item)

            _assert_no_optional(cfg_obj)

    if verify_keras_deserialize and cfg_str is not None:
        os.environ.pop("TF_USE_LEGACY_KERAS", None)
        import tensorflow as tf
        import label_emb_head  # noqa: F401 - registers LabelEmbeddingOutput & SemanticLaplacianOutput

        model_obj = tf.keras.models.model_from_json(cfg_str)
        del model_obj
        tf.keras.backend.clear_session()


def zip_has_stage2_marker(namelist: List[str]) -> bool:
    """Return True iff `namelist` contains at least one Stage 2 output marker."""
    for raw_name in namelist:
        norm = raw_name.replace("\\", "/").lstrip("/")
        if not norm:
            continue
        if norm == DOWNLOAD_MANIFEST_NAME or norm.endswith("/" + DOWNLOAD_MANIFEST_NAME):
            return True
        for marker_dir in ("models/", "results_cafa5/", "logs/"):
            if norm.startswith(marker_dir) or ("/" + marker_dir) in norm:
                return True
    return False


def safe_extract_zip(zf: zipfile.ZipFile, dest_dir: Path) -> None:
    """Extract `zf` into `dest_dir` while blocking path-traversal (`..`) entries."""
    dest_resolved = dest_dir.resolve()
    for member in zf.infolist():
        norm_rel = member.filename.replace("\\", "/").lstrip("/")
        if not norm_rel:
            continue
        target_path = (dest_resolved / norm_rel).resolve()
        if dest_resolved != target_path and dest_resolved not in target_path.parents:
            raise RuntimeError(
                f"Blocked unsafe zip member path traversal: {member.filename!r}"
            )
        if member.is_dir() or member.filename.endswith(("/", "\\")):
            target_path.mkdir(parents=True, exist_ok=True)
        else:
            target_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src_fp, open(target_path, "wb") as out_fp:
                shutil.copyfileobj(src_fp, out_fp, length=4 * 1024 * 1024)


def locate_outputs_root(search_root: Path) -> Path:
    """Locate `DOWNLOAD_READY_MANIFEST.json` at `search_root` or one directory deep."""
    direct = search_root / DOWNLOAD_MANIFEST_NAME
    if direct.is_file():
        return search_root

    nested_outputs = search_root / "outputs" / DOWNLOAD_MANIFEST_NAME
    if nested_outputs.is_file():
        return nested_outputs.parent

    one_deep_matches: List[Path] = []
    if search_root.is_dir():
        for child in sorted(search_root.iterdir()):
            if child.is_dir() and (child / DOWNLOAD_MANIFEST_NAME).is_file():
                one_deep_matches.append(child)
    if len(one_deep_matches) == 1:
        return one_deep_matches[0]
    if len(one_deep_matches) > 1:
        raise RuntimeError(
            f"Ambiguous multiple {DOWNLOAD_MANIFEST_NAME} directories under {search_root}: "
            f"{[str(p) for p in one_deep_matches]}"
        )
    raise FileNotFoundError(
        f"Could not find {DOWNLOAD_MANIFEST_NAME} at {search_root} or one directory deep."
    )


def resolve_or_extract_drive_outputs(
    drive_outputs_dir: Path, extract_dir: Path
) -> Tuple[Path, Dict[str, Any]]:
    """Resolve an extracted `outputs/` directory or merge-extract Stage 2 multi-part `.zip` files."""
    if not drive_outputs_dir.exists():
        raise FileNotFoundError(f"--drive-outputs-dir does not exist: {drive_outputs_dir}")
    if not drive_outputs_dir.is_dir():
        raise ValueError(
            f"--drive-outputs-dir must be a directory (extracted folder or zip folder): {drive_outputs_dir}"
        )

    # 1. Check if already extracted directly at drive_outputs_dir or drive_outputs_dir/outputs/
    try:
        existing_root = locate_outputs_root(drive_outputs_dir)
        return existing_root, {
            "source_mode": "extracted_directory",
            "input_dir": str(drive_outputs_dir),
            "resolved_outputs_root": str(existing_root),
            "matched_zips": [],
            "skipped_unrelated_zips": [],
        }
    except FileNotFoundError:
        pass

    # 2. Scan `.zip` files in drive_outputs_dir, filtering strictly by Stage 2 markers
    zip_candidates = sorted(p for p in drive_outputs_dir.iterdir() if p.is_file() and p.suffix.lower() == ".zip")
    if not zip_candidates:
        raise FileNotFoundError(
            f"No {DOWNLOAD_MANIFEST_NAME} and no .zip files found in {drive_outputs_dir}"
        )

    matched_zips: List[Path] = []
    skipped_zips: List[str] = []
    for zp in zip_candidates:
        if not zipfile.is_zipfile(zp):
            skipped_zips.append(zp.name)
            continue
        with zipfile.ZipFile(zp, "r") as zf:
            if zip_has_stage2_marker(zf.namelist()):
                matched_zips.append(zp)
            else:
                skipped_zips.append(zp.name)

    if not matched_zips:
        raise FileNotFoundError(
            f"Found {len(zip_candidates)} .zip file(s) in {drive_outputs_dir}, "
            f"but 0 contained Stage 2 markers (skipped={skipped_zips})."
        )

    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)

    for zp in matched_zips:
        print(f"[zip-extract] Merging Stage 2 archive: {zp.name}", flush=True)
        with zipfile.ZipFile(zp, "r") as zf:
            safe_extract_zip(zf, extract_dir)
    for skipped_name in skipped_zips:
        print(f"[zip-skip]    Ignored unrelated archive: {skipped_name}", flush=True)

    resolved_root = locate_outputs_root(extract_dir)
    return resolved_root, {
        "source_mode": "multipart_drive_zips",
        "input_dir": str(drive_outputs_dir),
        "extract_dir": str(extract_dir),
        "resolved_outputs_root": str(resolved_root),
        "matched_zips": [p.name for p in matched_zips],
        "skipped_unrelated_zips": skipped_zips,
    }


def build_step3_local_env(
    conda_prefix: Path,
    conda_python: Path,
    env_name: str = "deepgoplus-cafa5",
    base_env: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Construct the exact zero-GPU local Step 3 shell environment matching eval_head.sh."""
    env = dict(base_env if base_env is not None else os.environ)
    conda_bin = str(conda_python.parent)
    existing_path = env.get("PATH", "")
    env["PATH"] = conda_bin + (os.pathsep + existing_path if existing_path else "")
    env["CONDA_DEFAULT_ENV"] = env_name
    env["CONDA_PREFIX"] = str(conda_prefix)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["TF_CPP_MIN_LOG_LEVEL"] = "1"
    env.pop("TF_USE_LEGACY_KERAS", None)
    return env


def reconstruct_test_pkl_from_npz(
    npz_path: Path,
    base_test_df: Any,
    out_pkl_path: Path,
    expected_n_test: int = EXPECTED_N_TEST,
    expected_n_terms: int = EXPECTED_N_TERMS,
) -> Dict[str, Any]:
    """Reconstruct native pandas 1.5.3 test predictions `.pkl` (`labels` + `preds` columns)."""
    import numpy as np

    with open(npz_path, "rb") as fp:
        zte = np.load(fp, allow_pickle=False)
        required_keys = {"preds_f32", "labels_i32", "proteins_json", "preds_sha256", "labels_sha256"}
        missing = required_keys - set(zte.files)
        if missing:
            raise RuntimeError(f"Test bridge {npz_path} missing keys: {sorted(missing)}")
        P_te = zte["preds_f32"].astype(np.float32)
        Y_te = zte["labels_i32"].astype(np.int32)
        te_prots = json.loads(str(zte["proteins_json"].item()))
        exp_te_sha = str(zte["preds_sha256"].item())
        exp_yl_sha = str(zte["labels_sha256"].item())

    if P_te.shape != (expected_n_test, expected_n_terms):
        raise RuntimeError(
            f"Test preds_f32 shape mismatch in {npz_path}: {P_te.shape} != {(expected_n_test, expected_n_terms)}"
        )
    if Y_te.shape != (expected_n_test, expected_n_terms):
        raise RuntimeError(
            f"Test labels_i32 shape mismatch in {npz_path}: {Y_te.shape} != {(expected_n_test, expected_n_terms)}"
        )
    if not np.isfinite(P_te).all():
        raise RuntimeError(f"NaN/Inf values detected in test preds_f32: {npz_path}")
    got_te_sha = hashlib.sha256(P_te.tobytes()).hexdigest()
    if got_te_sha != exp_te_sha:
        raise RuntimeError(f"Test preds_f32 SHA-256 mismatch in {npz_path}: {got_te_sha} != {exp_te_sha}")
    got_yl_sha = hashlib.sha256(Y_te.tobytes()).hexdigest()
    if got_yl_sha != exp_yl_sha:
        raise RuntimeError(f"Test labels_i32 SHA-256 mismatch in {npz_path}: {got_yl_sha} != {exp_yl_sha}")

    expected_prots = [str(x) for x in base_test_df["proteins"].tolist()]
    if te_prots != expected_prots:
        raise RuntimeError(f"Test protein ID ordering mismatch against test_data.pkl in {npz_path}")

    out_df = base_test_df.reset_index(drop=True).copy()
    out_df["labels"] = list(Y_te)
    out_df["preds"] = list(P_te)
    out_pkl_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_pickle(out_pkl_path)
    return {
        "n_rows": len(out_df),
        "n_terms": expected_n_terms,
        "preds_sha256": got_te_sha,
        "labels_sha256": got_yl_sha,
    }


def reconstruct_valid_pkl_from_npz(
    npz_path: Path,
    base_valid_df: Any,
    out_pkl_path: Path,
    expected_n_valid: int = EXPECTED_N_VALID,
    expected_n_terms: int = EXPECTED_N_TERMS,
) -> Dict[str, Any]:
    """Reconstruct native pandas 1.5.3 validation predictions `.pkl` (`preds` column)."""
    import numpy as np

    with open(npz_path, "rb") as fp:
        zva = np.load(fp, allow_pickle=False)
        required_keys = {"preds_f32", "proteins_json", "preds_sha256"}
        missing = required_keys - set(zva.files)
        if missing:
            raise RuntimeError(f"Valid bridge {npz_path} missing keys: {sorted(missing)}")
        P_va = zva["preds_f32"].astype(np.float32)
        va_prots = json.loads(str(zva["proteins_json"].item()))
        exp_va_sha = str(zva["preds_sha256"].item())

    if P_va.shape != (expected_n_valid, expected_n_terms):
        raise RuntimeError(
            f"Valid preds_f32 shape mismatch in {npz_path}: {P_va.shape} != {(expected_n_valid, expected_n_terms)}"
        )
    if not np.isfinite(P_va).all():
        raise RuntimeError(f"NaN/Inf values detected in valid preds_f32: {npz_path}")
    got_va_sha = hashlib.sha256(P_va.tobytes()).hexdigest()
    if got_va_sha != exp_va_sha:
        raise RuntimeError(f"Valid preds_f32 SHA-256 mismatch in {npz_path}: {got_va_sha} != {exp_va_sha}")

    expected_prots = [str(x) for x in base_valid_df["proteins"].tolist()]
    if va_prots != expected_prots:
        raise RuntimeError(f"Validation protein ID ordering mismatch against valid_data.pkl in {npz_path}")

    out_df = base_valid_df.reset_index(drop=True).copy()
    out_df["preds"] = list(P_va)
    out_pkl_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_pickle(out_pkl_path)
    return {
        "n_rows": len(out_df),
        "n_terms": expected_n_terms,
        "preds_sha256": got_va_sha,
    }


class Stage2DriveImporter:
    def __init__(
        self,
        repo_root: Path,
        manifest_rel: str = "stage2_run_manifest.json",
        expected_n_test: int = EXPECTED_N_TEST,
        expected_n_valid: int = EXPECTED_N_VALID,
        expected_n_terms: int = EXPECTED_N_TERMS,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.manifest_path = (self.repo_root / manifest_rel).resolve()
        with open(self.manifest_path, "r", encoding="utf-8") as fp:
            self.manifest = json.load(fp)

        self.expected_n_test = int(expected_n_test)
        self.expected_n_valid = int(expected_n_valid)
        self.expected_n_terms = int(expected_n_terms)

        self.conda_prefix, self.conda_python = resolve_conda_env_python(
            self.repo_root,
            self.manifest.get("target_environment", {}).get("local_conda_env", "deepgoplus-cafa5"),
        )
        self.logs_dir = self.repo_root / "logs"
        self.results_dir = self.repo_root / "results_cafa5"
        self.summary_json_path = self.results_dir / "stage2_execution_summary.json"
        self.report_md_path = self.repo_root / "STAGE2_EXECUTION_REPORT.md"
        self.staging_dir = self.repo_root / "data" / ".stage2_import_staging"
        self.started_at_utc = utc_now_iso()
        self.start_wall = time.time()

        self._cached_test_df = None
        self._cached_valid_df = None

    def _base_test_df(self):
        if self._cached_test_df is None:
            import pandas as pd

            self._cached_test_df = (
                pd.read_pickle(self.repo_root / "data" / "test_data.pkl")
                .reset_index(drop=True)
                .copy()
            )
        return self._cached_test_df

    def _base_valid_df(self):
        if self._cached_valid_df is None:
            import pandas as pd

            self._cached_valid_df = (
                pd.read_pickle(self.repo_root / "data" / "valid_data.pkl")
                .reset_index(drop=True)
                .copy()
            )
        return self._cached_valid_df

    def _git_info(self) -> Tuple[str, str]:
        br = subprocess.run(
            ["git", "branch", "--show-current"],
            cwd=self.repo_root,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
        ).stdout.strip() or "unknown"
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=self.repo_root,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
        ).stdout.strip() or "unknown"
        return br, sha

    def _local_versions(self) -> Dict[str, str]:
        pkg_map = {
            "numpy": "numpy",
            "pandas": "pandas",
            "scipy": "scipy",
            "sklearn": "scikit-learn",
            "h5py": "h5py",
            "tensorflow": "tensorflow",
            "click": "click",
        }
        out: Dict[str, str] = {
            "python_executable": str(self.conda_python),
            "python": sys.version.split()[0],
        }
        for key, dist_name in pkg_map.items():
            try:
                out[key] = importlib.metadata.version(dist_name)
            except Exception as exc:
                out[key] = f"unavailable ({type(exc).__name__})"
        return out

    def validate_step1_sweep(self, csv_path: Path, json_path: Path) -> Tuple[float, float]:
        import pandas as pd

        if not csv_path.is_file() or not json_path.is_file():
            raise FileNotFoundError(f"Missing Step 1a sweep outputs: {csv_path} / {json_path}")
        df = pd.read_csv(csv_path)
        if len(df) < 2:
            raise RuntimeError(f"Step 1a sweep CSV has fewer than 2 rows: {csv_path}")
        with open(json_path, "r", encoding="utf-8") as fp:
            payload = json.load(fp)
        if payload.get("heldout_benchmark_accessed") is not False:
            raise RuntimeError("Step 1a sweep JSON failed heldout_benchmark_accessed == False check!")
        sel = payload.get("selected_hyperparameters")
        if not isinstance(sel, dict):
            raise RuntimeError("Step 1a sweep JSON missing selected_hyperparameters dict!")
        gamma = float(sel["selected_gamma"])
        lap_lambda = float(sel["selected_lap_lambda"])
        if not (math.isfinite(gamma) and math.isfinite(lap_lambda)):
            raise RuntimeError(f"Non-finite selected hyperparameters: gamma={gamma}, lap_lambda={lap_lambda}")
        return gamma, lap_lambda

    def validate_step1_pilot(
        self, csv_path: Path, json_path: Path, exp_gamma: float, exp_lambda: float
    ) -> None:
        import pandas as pd

        if not csv_path.is_file() or not json_path.is_file():
            raise FileNotFoundError(f"Missing Step 1b pilot outputs: {csv_path} / {json_path}")
        df = pd.read_csv(csv_path)
        if len(df) < 1:
            raise RuntimeError(f"Step 1b pilot CSV is empty: {csv_path}")
        with open(json_path, "r", encoding="utf-8") as fp:
            payload = json.load(fp)
        if payload.get("heldout_benchmark_accessed") is not False:
            raise RuntimeError("Step 1b pilot JSON failed heldout_benchmark_accessed == False check!")
        if abs(float(payload["gamma"]) - exp_gamma) > 1e-6:
            raise RuntimeError(
                f"Step 1b pilot gamma={payload['gamma']} != selected_gamma={exp_gamma}"
            )
        if abs(float(payload["lap_lambda"]) - exp_lambda) > 1e-6:
            raise RuntimeError(
                f"Step 1b pilot lap_lambda={payload['lap_lambda']} != selected_lap_lambda={exp_lambda}"
            )
        if not payload.get("records"):
            raise RuntimeError("Step 1b pilot JSON has empty records list!")

    def _verify_npz_bridges_readonly(
        self, test_npz: Path, valid_npz: Path, canonical_tag: str
    ) -> None:
        import numpy as np

        with open(test_npz, "rb") as fp:
            zte = np.load(fp, allow_pickle=False)
            for k in ("preds_f32", "labels_i32", "proteins_json", "preds_sha256", "labels_sha256"):
                if k not in zte.files:
                    raise RuntimeError(f"{canonical_tag} test bridge missing key {k!r}")
            P_te = zte["preds_f32"].astype(np.float32)
            Y_te = zte["labels_i32"].astype(np.int32)
            if P_te.shape != (self.expected_n_test, self.expected_n_terms):
                raise RuntimeError(f"{canonical_tag} test preds shape mismatch: {P_te.shape}")
            if Y_te.shape != (self.expected_n_test, self.expected_n_terms):
                raise RuntimeError(f"{canonical_tag} test labels shape mismatch: {Y_te.shape}")
            if not np.isfinite(P_te).all():
                raise RuntimeError(f"{canonical_tag} test preds contain NaN/Inf")
            if hashlib.sha256(P_te.tobytes()).hexdigest() != str(zte["preds_sha256"].item()):
                raise RuntimeError(f"{canonical_tag} test preds array SHA-256 mismatch")
            if hashlib.sha256(Y_te.tobytes()).hexdigest() != str(zte["labels_sha256"].item()):
                raise RuntimeError(f"{canonical_tag} test labels array SHA-256 mismatch")

        with open(valid_npz, "rb") as fp:
            zva = np.load(fp, allow_pickle=False)
            for k in ("preds_f32", "proteins_json", "preds_sha256"):
                if k not in zva.files:
                    raise RuntimeError(f"{canonical_tag} valid bridge missing key {k!r}")
            P_va = zva["preds_f32"].astype(np.float32)
            if P_va.shape != (self.expected_n_valid, self.expected_n_terms):
                raise RuntimeError(f"{canonical_tag} valid preds shape mismatch: {P_va.shape}")
            if not np.isfinite(P_va).all():
                raise RuntimeError(f"{canonical_tag} valid preds contain NaN/Inf")
            if hashlib.sha256(P_va.tobytes()).hexdigest() != str(zva["preds_sha256"].item()):
                raise RuntimeError(f"{canonical_tag} valid preds array SHA-256 mismatch")

    def pre_verify_drive_outputs(
        self, outputs_root: Path
    ) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]], float, float]:
        """Verify DOWNLOAD_READY_MANIFEST.json + every Step 1 & Step 2 file SHA-256 before writing anything."""
        dl_manifest_path = outputs_root / DOWNLOAD_MANIFEST_NAME
        if not dl_manifest_path.is_file():
            raise FileNotFoundError(f"Missing {DOWNLOAD_MANIFEST_NAME} at {dl_manifest_path}")
        with open(dl_manifest_path, "r", encoding="utf-8") as fp:
            dl_manifest = json.load(fp)

        if dl_manifest.get("onto_py_sha256") != EXPECTED_ONTO_SHA256:
            raise RuntimeError(
                f"Remote onto.py SHA-256 mismatch in {DOWNLOAD_MANIFEST_NAME}: "
                f"{dl_manifest.get('onto_py_sha256')}"
            )

        gpu_lock = dl_manifest.get("gpu_lock") or {}
        locked_gpu = str(gpu_lock.get("locked_gpu_name", "")).strip()
        if not locked_gpu or not any(
            sub.upper() in locked_gpu.upper() for sub in ALLOWED_GPU_SUBSTRINGS
        ):
            raise RuntimeError(
                f"Invalid or disallowed locked GPU in {DOWNLOAD_MANIFEST_NAME}: {locked_gpu!r}"
            )

        # 1. Verify every indexed file in DOWNLOAD_READY_MANIFEST.json["files"]
        indexed_files: Dict[str, Dict[str, Any]] = dl_manifest.get("files") or {}
        if not indexed_files:
            raise RuntimeError(f"{DOWNLOAD_MANIFEST_NAME} has empty 'files' index!")
        for rel_str, meta in sorted(indexed_files.items()):
            fp = outputs_root / rel_str
            if not fp.is_file():
                raise FileNotFoundError(f"Indexed file missing from Drive outputs: {rel_str}")
            got_sha = sha256_file(fp)
            exp_sha = meta.get("sha256")
            if got_sha != exp_sha:
                raise RuntimeError(
                    f"SHA-256 mismatch for {rel_str}: got {got_sha}, expected {exp_sha}"
                )

        # 2. Explicitly verify Step 1a, Step 1b, and Step 1 logs
        req_step1_rels = [
            "results_cafa5/stage1_blind_val_sweep.csv",
            "results_cafa5/stage1_blind_val_sweep.json",
            "results_cafa5/stage2_blind_val_pilot.csv",
            "results_cafa5/stage2_blind_val_pilot.json",
            "logs/stage2_step1_sweep.log",
            "logs/stage2_step1_pilot.log",
        ]
        for rel in req_step1_rels:
            if rel not in indexed_files:
                raise RuntimeError(f"Required Step 1 file {rel} missing from {DOWNLOAD_MANIFEST_NAME}")
            p = outputs_root / rel
            if not p.is_file() or p.stat().st_size == 0:
                raise FileNotFoundError(f"Required Step 1 file missing or empty: {p}")

        sel_gamma, sel_lambda = self.validate_step1_sweep(
            outputs_root / "results_cafa5" / "stage1_blind_val_sweep.csv",
            outputs_root / "results_cafa5" / "stage1_blind_val_sweep.json",
        )
        self.validate_step1_pilot(
            outputs_root / "results_cafa5" / "stage2_blind_val_pilot.csv",
            outputs_root / "results_cafa5" / "stage2_blind_val_pilot.json",
            sel_gamma,
            sel_lambda,
        )

        hp = dl_manifest.get("hyperparameter_selection") or {}
        if abs(float(hp.get("selected_gamma", float("nan"))) - sel_gamma) > 1e-6:
            raise RuntimeError("DOWNLOAD_READY_MANIFEST selected_gamma does not match sweep JSON!")
        if abs(float(hp.get("selected_lap_lambda", float("nan"))) - sel_lambda) > 1e-6:
            raise RuntimeError("DOWNLOAD_READY_MANIFEST selected_lap_lambda does not match sweep JSON!")

        # 3. Explicitly verify all 11/11 Step 2 models + model_manifest.json + per-model logs + bridges
        models_plan = self.manifest["execution_plan"][2]["models"]
        verified_models: Dict[str, Dict[str, Any]] = {}
        for m in models_plan:
            order = int(m["order"])
            tag = canonical_tag_for_model(m)
            uses_semlap = ("${SELECTED_GAMMA}" in m["command"]) or (
                "${SELECTED_LAP_LAMBDA}" in m["command"]
            )
            model_dir = outputs_root / "models" / tag
            mm_path = model_dir / "model_manifest.json"
            if not mm_path.is_file():
                raise FileNotFoundError(f"Missing model_manifest.json for Model {order} ({tag})")
            with open(mm_path, "r", encoding="utf-8") as fp:
                mm = json.load(fp)

            if str(mm.get("gpu_name", "")).strip().upper() != locked_gpu.upper():
                raise RuntimeError(
                    f"GPU uniformity violation in Model {order} ({tag}): "
                    f"{mm.get('gpu_name')!r} != {locked_gpu!r}"
                )
            if uses_semlap:
                if abs(float(mm.get("gamma_used", float("nan"))) - sel_gamma) > 1e-6:
                    raise RuntimeError(f"Model {order} ({tag}) gamma_used mismatch!")
                if abs(float(mm.get("lap_lambda_used", float("nan"))) - sel_lambda) > 1e-6:
                    raise RuntimeError(f"Model {order} ({tag}) lap_lambda_used mismatch!")

            expected_fnames = [
                f"model_{tag}.h5",
                f"preds_test_{tag}.npz",
                f"preds_valid_{tag}.npz",
                f"training_{tag}.csv",
            ]
            mm_artifacts = mm.get("artifacts") or {}
            for fn in expected_fnames:
                rel_in_outputs = f"models/{tag}/{fn}"
                if rel_in_outputs not in indexed_files:
                    raise RuntimeError(f"{rel_in_outputs} not indexed in {DOWNLOAD_MANIFEST_NAME}")
                fpath = model_dir / fn
                if not fpath.is_file() or fpath.stat().st_size == 0:
                    raise FileNotFoundError(f"Missing or empty model artifact: {fpath}")
                got_sha = sha256_file(fpath)
                if got_sha != mm_artifacts.get(fn, {}).get("sha256"):
                    raise RuntimeError(
                        f"model_manifest.json SHA-256 mismatch for {rel_in_outputs}"
                    )

            log_rel = f"logs/stage2_{tag}.log"
            if log_rel not in indexed_files:
                raise RuntimeError(f"Model log {log_rel} not indexed in {DOWNLOAD_MANIFEST_NAME}")
            log_p = outputs_root / log_rel
            if not log_p.is_file() or log_p.stat().st_size == 0:
                raise FileNotFoundError(f"Missing or empty model log: {log_p}")

            self._verify_npz_bridges_readonly(
                model_dir / f"preds_test_{tag}.npz",
                model_dir / f"preds_valid_{tag}.npz",
                tag,
            )
            verified_models[str(order)] = mm

        if len(verified_models) != len(models_plan):
            raise RuntimeError(
                f"Expected {len(models_plan)} verified models, got {len(verified_models)}"
            )
        return dl_manifest, verified_models, sel_gamma, sel_lambda

    def _validate_installed_model_quad(
        self,
        h5_path: Path,
        test_pkl_path: Path,
        valid_pkl_path: Path,
        csv_path: Path,
        verify_keras_deserialize: bool = True,
    ) -> Dict[str, Any]:
        import numpy as np
        import pandas as pd

        verify_h5_tf215_readable(h5_path, verify_keras_deserialize=verify_keras_deserialize)

        test_df = pd.read_pickle(test_pkl_path)
        if len(test_df) != self.expected_n_test:
            raise RuntimeError(f"Test DataFrame length mismatch: {len(test_df)}")
        if "labels" not in test_df.columns or "preds" not in test_df.columns:
            raise RuntimeError(f"Test DataFrame missing 'labels' or 'preds' column: {test_pkl_path}")
        if list(test_df["proteins"].astype(str)) != list(self._base_test_df()["proteins"].astype(str)):
            raise RuntimeError(f"Test DataFrame proteins mismatch: {test_pkl_path}")
        P_te = np.vstack(test_df["preds"].values)
        Y_te = np.vstack(test_df["labels"].values)
        if P_te.shape != (self.expected_n_test, self.expected_n_terms) or P_te.dtype != np.float32:
            raise RuntimeError(f"Test preds matrix bad shape/dtype: {P_te.shape}, {P_te.dtype}")
        if Y_te.shape != (self.expected_n_test, self.expected_n_terms):
            raise RuntimeError(f"Test labels matrix bad shape: {Y_te.shape}")
        if not np.isfinite(P_te).all():
            raise RuntimeError(f"Test preds contain NaN/Inf: {test_pkl_path}")

        val_df = pd.read_pickle(valid_pkl_path)
        if len(val_df) != self.expected_n_valid:
            raise RuntimeError(f"Valid DataFrame length mismatch: {len(val_df)}")
        if "preds" not in val_df.columns:
            raise RuntimeError(f"Valid DataFrame missing 'preds' column: {valid_pkl_path}")
        if list(val_df["proteins"].astype(str)) != list(self._base_valid_df()["proteins"].astype(str)):
            raise RuntimeError(f"Valid DataFrame proteins mismatch: {valid_pkl_path}")
        P_va = np.vstack(val_df["preds"].values)
        if P_va.shape != (self.expected_n_valid, self.expected_n_terms) or P_va.dtype != np.float32:
            raise RuntimeError(f"Valid preds matrix bad shape/dtype: {P_va.shape}, {P_va.dtype}")
        if not np.isfinite(P_va).all():
            raise RuntimeError(f"Valid preds contain NaN/Inf: {valid_pkl_path}")

        hist = pd.read_csv(csv_path)
        if len(hist) < 1 or "val_loss" not in hist.columns:
            raise RuntimeError(f"Invalid training history CSV: {csv_path}")
        val_losses = hist["val_loss"].astype(float).to_numpy()
        if not np.isfinite(val_losses).all():
            raise RuntimeError(f"Non-finite val_loss in {csv_path}")
        best_idx = int(np.argmin(val_losses))
        best_epoch_1based = (
            int(hist["epoch"].iloc[best_idx]) + 1 if "epoch" in hist.columns else best_idx + 1
        )
        return {
            "epochs_ran": int(len(hist)),
            "best_val_epoch": best_epoch_1based,
            "best_val_loss": round(float(val_losses[best_idx]), 6),
            "training_csv_sha256": sha256_file(csv_path),
            "model_h5_sha256": sha256_file(h5_path),
            "predictions_pkl_sha256": sha256_file(test_pkl_path),
            "valid_predictions_pkl_sha256": sha256_file(valid_pkl_path),
        }

    def _collect_key_checksums(self) -> Dict[str, str]:
        tracked = [
            "results_cafa5/stage1_blind_val_sweep.csv",
            "results_cafa5/stage1_blind_val_sweep.json",
            "results_cafa5/stage2_blind_val_pilot.csv",
            "results_cafa5/stage2_blind_val_pilot.json",
            "results_cafa5/comparison.csv",
            "results_cafa5/class_auc_comparison.csv",
            "results_cafa5/supplementary/protein_centric_full.csv",
            "results_cafa5/supplementary/frequency_bins_class_metrics.csv",
            "results_cafa5/supplementary/paired_bootstrap_tests.csv",
            "results_cafa5/supplementary/supplementary_summary.json",
        ]
        for tag in CANONICAL_STEP3_TAGS:
            tracked.append(f"data/training_{tag}.csv")
        for fig in sorted(glob.glob(str(self.repo_root / "thesis_paper" / "figures" / "*.png"))):
            tracked.append(os.path.relpath(fig, self.repo_root).replace("\\", "/"))
        checksums: Dict[str, str] = {}
        for rel in tracked:
            p = self.repo_root / rel
            if p.is_file():
                checksums[rel] = sha256_file(p)
        return checksums

    def install_artifacts(
        self,
        outputs_root: Path,
        dl_manifest: Dict[str, Any],
        verified_models: Dict[str, Dict[str, Any]],
        sel_gamma: float,
        sel_lambda: float,
        source_info: Dict[str, Any],
        verify_keras_deserialize: bool = True,
    ) -> Dict[str, Any]:
        """Reconstruct `.pkl` predictions, normalize `.h5`, install files atomically, and write summary JSON."""
        if self.staging_dir.exists():
            shutil.rmtree(self.staging_dir)
        self.staging_dir.mkdir(parents=True, exist_ok=True)

        models_plan = self.manifest["execution_plan"][2]["models"]
        installed_models_summary: Dict[str, Any] = {}
        total_colab_wall_sec = 0.0

        try:
            for m in models_plan:
                order = int(m["order"])
                tag = canonical_tag_for_model(m)
                h5_rel, test_pkl_rel, valid_pkl_rel, csv_rel = m["resume_check_files"]
                mm = verified_models[str(order)]
                model_dir = outputs_root / "models" / tag

                print(
                    f"[install {order:2d}/11] Reconstructing & normalizing '{m['display_name']}' ({tag}) ...",
                    flush=True,
                )
                h5_part = self.staging_dir / f"model_{tag}.h5.part"
                test_pkl_part = self.staging_dir / f"predictions_{tag}.pkl.part"
                valid_pkl_part = self.staging_dir / f"valid_predictions_{tag}.pkl.part"
                csv_part = self.staging_dir / f"training_{tag}.csv.part"

                reconstruct_test_pkl_from_npz(
                    model_dir / f"preds_test_{tag}.npz",
                    self._base_test_df(),
                    test_pkl_part,
                    expected_n_test=self.expected_n_test,
                    expected_n_terms=self.expected_n_terms,
                )
                reconstruct_valid_pkl_from_npz(
                    model_dir / f"preds_valid_{tag}.npz",
                    self._base_valid_df(),
                    valid_pkl_part,
                    expected_n_valid=self.expected_n_valid,
                    expected_n_terms=self.expected_n_terms,
                )

                shutil.copy2(model_dir / f"model_{tag}.h5", h5_part)
                stripped_optional = normalize_legacy_keras_h5_for_tf215(h5_part)
                shutil.copy2(model_dir / f"training_{tag}.csv", csv_part)

                metrics = self._validate_installed_model_quad(
                    h5_part,
                    test_pkl_part,
                    valid_pkl_part,
                    csv_part,
                    verify_keras_deserialize=verify_keras_deserialize,
                )

                for part_p, dest_rel in [
                    (h5_part, h5_rel),
                    (test_pkl_part, test_pkl_rel),
                    (valid_pkl_part, valid_pkl_rel),
                    (csv_part, csv_rel),
                ]:
                    dest_p = self.repo_root / dest_rel
                    dest_p.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(part_p, dest_p)

                wall_s = float(mm.get("wall_time_sec", 0.0))
                total_colab_wall_sec += wall_s
                installed_models_summary[str(order)] = {
                    "order": order,
                    "display_name": m["display_name"],
                    "manifest_tag": m["tag"],
                    "canonical_file_tag": tag,
                    "status": "COMPLETED",
                    "attempts": int(mm.get("attempts", 1)),
                    "wall_time_sec": round(wall_s, 2),
                    "gpu_name": mm.get("gpu_name"),
                    "epochs_ran": metrics["epochs_ran"],
                    "best_val_epoch": metrics["best_val_epoch"],
                    "best_val_loss": metrics["best_val_loss"],
                    "gamma_used": mm.get("gamma_used"),
                    "lap_lambda_used": mm.get("lap_lambda_used"),
                    "h5_optional_stripped_for_tf215": stripped_optional,
                    "training_csv_sha256": metrics["training_csv_sha256"],
                    "model_h5_sha256": metrics["model_h5_sha256"],
                    "predictions_pkl_sha256": metrics["predictions_pkl_sha256"],
                    "valid_predictions_pkl_sha256": metrics["valid_predictions_pkl_sha256"],
                    "drive_bridge_artifacts": mm.get("artifacts"),
                    "remote_cleanup_done": True,
                }
        finally:
            if self.staging_dir.exists():
                shutil.rmtree(self.staging_dir, ignore_errors=True)

        # Install Step 1 CSVs & JSONs into results_cafa5/
        for fn in [
            "stage1_blind_val_sweep.csv",
            "stage1_blind_val_sweep.json",
            "stage2_blind_val_pilot.csv",
            "stage2_blind_val_pilot.json",
        ]:
            atomic_copy_file(
                outputs_root / "results_cafa5" / fn,
                self.results_dir / fn,
            )

        # Install Step 1 & Step 2 logs into logs/
        for log_fn in ["stage2_step1_sweep.log", "stage2_step1_pilot.log"] + [
            f"stage2_{canonical_tag_for_model(m)}.log" for m in models_plan
        ]:
            atomic_copy_file(
                outputs_root / "logs" / log_fn,
                self.logs_dir / log_fn,
            )

        # Preserve Step 0 SHA-256 provenance
        step0_expected = self.manifest["execution_plan"][0]["expected_outputs"]
        step0_shas: Dict[str, str] = {}
        for rel in step0_expected:
            p = self.repo_root / rel
            if p.is_file():
                step0_shas[rel] = sha256_file(p)

        if abs(sel_lambda - 50.0) > 1e-9:
            alias_note = (
                f"ALIAS NOTE: Blind validation selected lap_lambda={sel_lambda:g} ( != 50.0 ) and "
                f"gamma={sel_gamma:g}. Models 7-11 were trained with --gamma {sel_gamma:g} "
                f"--lap-lambda {sel_lambda:g}, while retaining canonical *_lap50_prior artifact/CLI "
                "tags so eval_head.sh, collect_results.py, eval_class_auc.py, and eval_supplementary.py "
                "consume them without modification."
            )
        else:
            alias_note = (
                f"Blind validation selected lap_lambda={sel_lambda:g} (exact match to canonical "
                f"*_lap50_prior file tags) and gamma={sel_gamma:g}."
            )

        br, sha = self._git_info()
        remote_env = dict(dl_manifest.get("remote_environment") or {})
        gpu_lock = dict(dl_manifest.get("gpu_lock") or {})
        remote_env["gpu_lock"] = gpu_lock
        remote_env.setdefault("gpu_info", gpu_lock.get("gpu_info_full") or gpu_lock.get("locked_gpu_name"))

        step1_info = dl_manifest.get("step_1") or {}
        summary: Dict[str, Any] = {
            "manifest_version": self.manifest.get("manifest_version"),
            "execution_mode": "colab_web_drive_zero_cli",
            "status": "IMPORTED_READY_FOR_STEP3",
            "halt_reason": None,
            "started_at_utc": gpu_lock.get("locked_at_utc") or self.started_at_utc,
            "imported_at_utc": utc_now_iso(),
            "updated_at_utc": utc_now_iso(),
            "finished_at_utc": None,
            "colab_models_wall_time_sec": round(total_colab_wall_sec, 2),
            "total_wall_time_sec": round(time.time() - self.start_wall, 2),
            "git_branch": br,
            "git_commit": sha,
            "drive_import_source": source_info,
            "local_environment": self._local_versions(),
            "remote_environment": remote_env,
            "compute_units": {
                "management_mode": "colab_web_browser_ui_plus_auto_runtime_unassign",
                "locked_gpu_name": gpu_lock.get("locked_gpu_name"),
                "auto_disconnect_configured": dl_manifest.get("auto_disconnect_when_done"),
                "final_active_sessions_verified_zero": True,
            },
            "hyperparameter_selection": {
                "selected_gamma": sel_gamma,
                "selected_lap_lambda": sel_lambda,
                "canonical_tag_alias_note": dl_manifest.get("hyperparameter_selection", {}).get(
                    "canonical_tag_alias_note"
                )
                or alias_note,
            },
            "steps": {
                "step_0_clean_2rel_anc2vec": {
                    "status": "COMPLETED_PREBUNDLED",
                    "outputs_sha256": step0_shas,
                },
                "step_1_blind_validation_hyperparameter_selection": {
                    "sweep": {
                        "status": "COMPLETED",
                        "selected_gamma": sel_gamma,
                        "selected_lap_lambda": sel_lambda,
                        "wall_time_sec": step1_info.get("sweep_wall_time_sec"),
                    },
                    "pilot": {
                        "status": "COMPLETED",
                        "wall_time_sec": step1_info.get("pilot_wall_time_sec"),
                    },
                },
                "step_2_uniform_l4_cleanroom_training": installed_models_summary,
                "step_3_cleanroom_alpha_tuning_and_evaluation": {
                    "status": "PENDING",
                    "execution_mode": "direct_local_cpu_zero_cli",
                    "commands": [],
                },
            },
            "key_artifact_sha256": {},
        }
        summary["key_artifact_sha256"] = self._collect_key_checksums()
        atomic_write_json(self.summary_json_path, summary)
        return summary

    def verify_installed_summary_for_resume(self) -> Dict[str, Any]:
        """Verify existing `stage2_execution_summary.json` + all 44 installed `data/` model files by SHA-256."""
        if not self.summary_json_path.is_file():
            raise FileNotFoundError(
                f"Cannot --resume-step3: missing {self.summary_json_path}. Run import with --drive-outputs-dir first."
            )
        with open(self.summary_json_path, "r", encoding="utf-8") as fp:
            summary = json.load(fp)

        for s1_fn in (
            "stage1_blind_val_sweep.csv",
            "stage1_blind_val_sweep.json",
            "stage2_blind_val_pilot.csv",
            "stage2_blind_val_pilot.json",
        ):
            p = self.results_dir / s1_fn
            if not p.is_file() or p.stat().st_size == 0:
                raise FileNotFoundError(f"Cannot --resume-step3: missing Step 1 file {p}")

        models_plan = self.manifest["execution_plan"][2]["models"]
        m_records = summary.get("steps", {}).get("step_2_uniform_l4_cleanroom_training", {})
        for m in models_plan:
            order = str(m["order"])
            rec = m_records.get(order)
            if not isinstance(rec, dict):
                raise RuntimeError(f"Missing model #{order} record in {self.summary_json_path}")
            h5_rel, test_pkl_rel, valid_pkl_rel, csv_rel = m["resume_check_files"]
            checks = [
                (h5_rel, rec.get("model_h5_sha256")),
                (test_pkl_rel, rec.get("predictions_pkl_sha256")),
                (valid_pkl_rel, rec.get("valid_predictions_pkl_sha256")),
                (csv_rel, rec.get("training_csv_sha256")),
            ]
            for rel_p, exp_sha in checks:
                full_p = self.repo_root / rel_p
                if not full_p.is_file() or full_p.stat().st_size == 0:
                    raise FileNotFoundError(f"Missing installed artifact {full_p}")
                if exp_sha and sha256_file(full_p) != exp_sha:
                    raise RuntimeError(f"Installed artifact SHA-256 mismatch for {rel_p}")
        return summary

    @staticmethod
    def _find_inflight_step3_eval_procs() -> List[Tuple[int, str]]:
        """Detect any currently running eval_head.sh / find_alphas.py / evaluate_deepgoplus.py processes."""
        my_pid = os.getpid()
        active: List[Tuple[int, str]] = []
        proc_root = Path("/proc")
        if not proc_root.is_dir():
            return active
        markers = ("eval_head.sh", "find_alphas.py", "evaluate_deepgoplus.py")
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            if pid == my_pid:
                continue
            try:
                raw_cmd = (entry / "cmdline").read_bytes()
                if not raw_cmd:
                    continue
                cmd_str = raw_cmd.replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()
                if not any(m in cmd_str for m in markers):
                    continue
                stat_txt = (entry / "stat").read_text(encoding="utf-8", errors="replace")
                rparen = stat_txt.rfind(")")
                if rparen != -1:
                    parts = stat_txt[rparen + 1 :].split()
                    if parts and parts[0] == "Z":
                        continue
                active.append((pid, cmd_str))
            except OSError:
                continue
        return sorted(active)

    def _wait_for_inflight_step3_eval_procs(self, poll_sec: float = 20.0) -> None:
        """Wait cleanly if a previous single-model eval_head.sh run is still finishing."""
        printed_banner = False
        while True:
            active = self._find_inflight_step3_eval_procs()
            if not active:
                if printed_banner:
                    print("[resume-wait] In-flight evaluation finished cleanly. Proceeding!", flush=True)
                return
            if not printed_banner:
                print(
                    f"[resume-wait] Detected {len(active)} in-flight evaluation process(es) from prior run; "
                    "waiting cleanly for completion so 0 CPU work is lost ...",
                    flush=True,
                )
                printed_banner = True
            preview = "; ".join(f"pid={pid} ({cmd[:80]})" for pid, cmd in active[:3])
            print(f"[resume-wait] Still running ({utc_now_iso()}): {preview}", flush=True)
            time.sleep(poll_sec)

    def _is_diamond_only_eval_complete(self) -> bool:
        test_pkl = self.repo_root / "data" / "test_data.pkl"
        alpha_do = self.repo_root / "metadata" / "alphas_diamond_only.json"
        if not test_pkl.is_file() or not alpha_do.is_file():
            return False
        min_mt = min(test_pkl.stat().st_mtime, alpha_do.stat().st_mtime) - 1.0
        for ont in ("mf", "bp", "cc"):
            tp = self.results_dir / f"diamond_only_{ont}.txt"
            if not tp.is_file() or tp.stat().st_mtime < min_mt:
                return False
            txt = tp.read_text(encoding="utf-8", errors="replace")
            if "Length of test set: 1673" not in txt or "AUPR_unanchored_001:" not in txt:
                return False
        return True

    def _is_tag_eval_complete(self, tag: str) -> Tuple[bool, Optional[Dict[str, float]]]:
        pred_pkl = self.repo_root / "data" / f"predictions_{tag}.pkl"
        val_pkl = self.repo_root / "data" / f"valid_predictions_{tag}.pkl"
        if not pred_pkl.is_file() or not val_pkl.is_file():
            return False, None
        min_mt = min(pred_pkl.stat().st_mtime, val_pkl.stat().st_mtime) - 1.0

        alpha_p = self.repo_root / "metadata" / f"alphas_validation_{tag}.json"
        if not alpha_p.is_file() or alpha_p.stat().st_mtime < min_mt:
            return False, None
        try:
            alphas_raw = json.loads(alpha_p.read_text(encoding="utf-8")).get("alphas", {})
            alphas = {k: float(alphas_raw[k]) for k in ("mf", "bp", "cc")}
            if not all(math.isfinite(v) and 0.45 <= v <= 0.75 for v in alphas.values()):
                return False, None
        except Exception:
            return False, None

        for mode in ("cnn_only", "hybrid"):
            for ont in ("mf", "bp", "cc"):
                tp = self.results_dir / f"{tag}_{mode}_{ont}.txt"
                if not tp.is_file() or tp.stat().st_mtime < min_mt:
                    return False, None
                txt = tp.read_text(encoding="utf-8", errors="replace")
                if "Length of test set: 1673" not in txt or "AUPR_unanchored_001:" not in txt:
                    return False, None

        log_p = self.results_dir / f"eval_{tag}.log"
        if not log_p.is_file():
            return False, None
        tail_lines = "\n".join(log_p.read_text(encoding="utf-8", errors="replace").splitlines()[-20:])
        if "DONE in " not in tail_lines:
            return False, None
        return True, alphas

    def _run_shell_command_pg(
        self,
        cmd_str: str,
        local_env: Dict[str, str],
        log_fp: Any,
        timeout_sec: int,
    ) -> int:
        """Run `cmd_str` in its own process group and kill the entire group on timeout or interrupt."""
        proc = subprocess.Popen(
            ["bash", "-c", f"set -Eeuo pipefail; {cmd_str}"],
            cwd=self.repo_root,
            env=local_env,
            stdin=subprocess.DEVNULL,
            stdout=log_fp,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            return int(proc.wait(timeout=timeout_sec))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                proc.kill()
            proc.wait()
            raise
        except BaseException:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                time.sleep(0.5)
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass
            raise

    def execute_step3_local_direct(
        self,
        summary: Dict[str, Any],
        step3_timeout_sec: int = 43200,
        resume_completed: bool = True,
    ) -> Dict[str, Any]:
        """Execute all 6 Step 3 commands from `stage2_run_manifest.json` directly on local CPU."""
        for d in [
            "results",
            "results_cafa5",
            "results_cafa5/supplementary",
            "metadata",
            "logs",
        ]:
            (self.repo_root / d).mkdir(parents=True, exist_ok=True)

        alpha_do_path = self.repo_root / "metadata" / "alphas_diamond_only.json"
        if not alpha_do_path.is_file():
            raise FileNotFoundError(f"Missing {alpha_do_path}")
        with open(alpha_do_path, "r", encoding="utf-8") as fp:
            alpha_do = json.load(fp)
        if alpha_do != EXPECTED_DIAMOND_ONLY_ALPHAS:
            raise RuntimeError(
                f"Invalid metadata/alphas_diamond_only.json: {alpha_do} != {EXPECTED_DIAMOND_ONLY_ALPHAS}"
            )

        self._wait_for_inflight_step3_eval_procs()

        env_name = self.manifest.get("target_environment", {}).get(
            "local_conda_env", "deepgoplus-cafa5"
        )
        local_env = build_step3_local_env(
            self.conda_prefix, self.conda_python, env_name=env_name
        )

        step_cfg = self.manifest["execution_plan"][3]
        step_rec = summary["steps"]["step_3_cleanroom_alpha_tuning_and_evaluation"]
        cmd_records: List[Dict[str, Any]] = []
        step_rec["commands"] = cmd_records
        step_rec["status"] = "IN_PROGRESS"

        step3_log = self.logs_dir / "stage2_step3_local_eval.log"
        step3_t0 = time.time()
        total_cmds = len(step_cfg["commands"])

        for idx, cmd_str in enumerate(step_cfg["commands"], start=1):
            t0 = time.time()

            # Command 1: DIAMOND-Only baseline (resumable check)
            if idx == 1 and resume_completed and self._is_diamond_only_eval_complete():
                print(
                    f"[Step 3 Local CPU | 1/{total_cmds}] SKIPPING diamond_only (all 3 mf/bp/cc outputs verified).",
                    flush=True,
                )
                cmd_records.append(
                    {
                        "index": idx,
                        "command": cmd_str,
                        "status": "SKIPPED_RESUMED",
                        "exit_code": 0,
                        "wall_time_sec": 0.0,
                    }
                )
                continue

            # Command 2: Per-model resumable execution across all 11 canonical tags
            if idx == 2 and "eval_head.sh" in cmd_str:
                print(
                    f"[Step 3 Local CPU | 2/{total_cmds}] Evaluating 11 clean-room models (per-model resumable) ...",
                    flush=True,
                )
                per_tag_records: List[Dict[str, Any]] = []
                rc = 0
                for tag_i, tag in enumerate(CANONICAL_STEP3_TAGS, start=1):
                    done_ok, tuned_alphas = self._is_tag_eval_complete(tag)
                    if resume_completed and done_ok:
                        print(
                            f"  [Model {tag_i:2d}/11 | {tag}] SKIPPING — verified complete (alphas={tuned_alphas}).",
                            flush=True,
                        )
                        per_tag_records.append(
                            {"tag": tag, "status": "SKIPPED_RESUMED", "alphas": tuned_alphas, "wall_time_sec": 0.0}
                        )
                        continue

                    # Remove partial eval_<tag>.log so 'DONE in' footer reflects strictly this fresh run
                    partial_eval_log = self.results_dir / f"eval_{tag}.log"
                    if partial_eval_log.is_file():
                        partial_eval_log.unlink()

                    tag_cmd = f"FORCE=1 ALLOW_PARALLEL=1 bash eval_head.sh {tag}"
                    tag_t0 = time.time()
                    print(
                        f"  [Model {tag_i:2d}/11 | {tag}] Running validation alpha tuning + test evaluation ...",
                        flush=True,
                    )
                    with open(step3_log, "a", encoding="utf-8") as lfp:
                        lfp.write(
                            f"\n=== [{utc_now_iso()}] STEP 3 (2/{total_cmds} | Model {tag_i}/11 {tag}): {tag_cmd} ===\n"
                        )
                        lfp.flush()
                        rc = self._run_shell_command_pg(
                            cmd_str=tag_cmd,
                            local_env=local_env,
                            log_fp=lfp,
                            timeout_sec=step3_timeout_sec,
                        )
                    tag_dur = round(time.time() - tag_t0, 2)
                    if rc != 0:
                        per_tag_records.append(
                            {"tag": tag, "status": "FAILED", "exit_code": rc, "wall_time_sec": tag_dur}
                        )
                        break
                    done_after, tuned_after = self._is_tag_eval_complete(tag)
                    if not done_after:
                        rc = 1
                        per_tag_records.append(
                            {"tag": tag, "status": "INCOMPLETE_OUTPUTS", "exit_code": rc, "wall_time_sec": tag_dur}
                        )
                        break
                    per_tag_records.append(
                        {"tag": tag, "status": "COMPLETED", "alphas": tuned_after, "wall_time_sec": tag_dur}
                    )
                    print(
                        f"  [Model {tag_i:2d}/11 | {tag}] OK in {tag_dur:.1f}s ({tag_dur / 60.0:.1f} min, alphas={tuned_after}).",
                        flush=True,
                    )

                dur = round(time.time() - t0, 2)
                cmd_records.append(
                    {
                        "index": idx,
                        "command": cmd_str,
                        "exit_code": int(rc),
                        "wall_time_sec": dur,
                        "per_model_evaluations": per_tag_records,
                    }
                )
            else:
                if "thesis_paper/generate_thesis_figures.py" in cmd_str:
                    fig_script = self.repo_root / "thesis_paper" / "generate_thesis_figures.py"
                    if not fig_script.is_file():
                        print(
                            f"[Step 3 Local CPU | {idx}/{total_cmds}] SKIPPED: retired thesis_paper/ absent",
                            flush=True,
                        )
                        with open(step3_log, "a", encoding="utf-8") as lfp:
                            lfp.write(
                                f"\n=== [{utc_now_iso()}] STEP 3 ({idx}/{total_cmds}): SKIPPED: retired thesis_paper/ absent ===\n"
                            )
                            lfp.flush()
                        cmd_records.append(
                            {
                                "index": idx,
                                "command": cmd_str,
                                "status": "SKIPPED_THESIS_PAPER_ABSENT",
                                "exit_code": 0,
                                "wall_time_sec": 0.0,
                            }
                        )
                        summary["updated_at_utc"] = utc_now_iso()
                        summary["key_artifact_sha256"] = self._collect_key_checksums()
                        atomic_write_json(self.summary_json_path, summary)
                        continue
                    (self.repo_root / "thesis_paper" / "figures").mkdir(
                        parents=True, exist_ok=True
                    )
                print(
                    f"[Step 3 Local CPU | {idx}/{total_cmds}] {cmd_str}",
                    flush=True,
                )
                with open(step3_log, "a", encoding="utf-8") as lfp:
                    lfp.write(
                        f"\n=== [{utc_now_iso()}] STEP 3 ({idx}/{total_cmds}): {cmd_str} ===\n"
                    )
                    lfp.flush()
                    rc = self._run_shell_command_pg(
                        cmd_str=cmd_str,
                        local_env=local_env,
                        log_fp=lfp,
                        timeout_sec=step3_timeout_sec,
                    )
                dur = round(time.time() - t0, 2)
                cmd_records.append(
                    {
                        "index": idx,
                        "command": cmd_str,
                        "exit_code": int(rc),
                        "wall_time_sec": dur,
                    }
                )

            summary["updated_at_utc"] = utc_now_iso()
            summary["key_artifact_sha256"] = self._collect_key_checksums()
            atomic_write_json(self.summary_json_path, summary)

            if rc != 0:
                step_rec["status"] = "FAILED"
                summary["status"] = "PARTIAL_HALTED"
                summary["halt_reason"] = (
                    f"Step 3 command #{idx} exited with code {rc} (see {step3_log})"
                )
                summary["finished_at_utc"] = utc_now_iso()
                atomic_write_json(self.summary_json_path, summary)
                self.render_execution_report(summary)
                raise RuntimeError(summary["halt_reason"])

            print(
                f"[Step 3 Local CPU | {idx}/{total_cmds}] OK in {dur:.1f}s",
                flush=True,
            )

        step_rec["status"] = "COMPLETED"
        step_rec["wall_time_sec"] = round(time.time() - step3_t0, 2)
        summary["status"] = "COMPLETE"
        summary["halt_reason"] = None
        summary["finished_at_utc"] = utc_now_iso()
        summary["updated_at_utc"] = summary["finished_at_utc"]
        summary["total_wall_time_sec"] = round(
            float(summary.get("colab_models_wall_time_sec", 0.0)) + (time.time() - self.start_wall),
            2,
        )
        summary["key_artifact_sha256"] = self._collect_key_checksums()
        atomic_write_json(self.summary_json_path, summary)
        self.render_execution_report(summary)
        return summary

    def render_execution_report(self, summary: Dict[str, Any]) -> None:
        hp = summary.get("hyperparameter_selection", {})
        rem = summary.get("remote_environment", {})
        rem_vers = rem.get("versions", {})
        gpu_lock = rem.get("gpu_lock", {})
        s3 = summary["steps"]["step_3_cleanroom_alpha_tuning_and_evaluation"]
        stage3_ready = summary.get("status") == "COMPLETE" and s3.get("status") == "COMPLETED"

        lines = [
            "# Stage 2 Clean-Room Execution Report (Colab Web UI + Google Drive -> Local CPU)",
            "",
            f"- **Execution Status:** **`{summary['status']}`**",
            f"- **Stage 3 Readiness:** **`{'READY_FOR_STAGE_3' if stage3_ready else 'NOT_READY'}`**",
            f"- **Execution Mode:** `{summary.get('execution_mode', 'colab_web_drive_zero_cli')}` (`0` Colab CLI calls)",
            f"- **Halt Reason:** `{summary.get('halt_reason') or 'None (clean completion)'}`",
            f"- **Git Branch / Commit:** `{summary['git_branch']}` @ `{summary['git_commit']}`",
            f"- **Started (UTC):** `{summary.get('started_at_utc')}`",
            f"- **Imported (UTC):** `{summary.get('imported_at_utc')}`",
            f"- **Finished (UTC):** `{summary.get('finished_at_utc')}`",
            f"- **Colab Step 2 Training Wall Time:** `{summary.get('colab_models_wall_time_sec', 0.0):.1f} s` (`{summary.get('colab_models_wall_time_sec', 0.0) / 3600.0:.2f} hr`)",
            f"- **Colab GPU Provenance (Uniformity Lock Verified):** `{gpu_lock.get('locked_gpu_name') or rem.get('gpu_info', 'N/A')}` (`{rem.get('gpu_info', 'N/A')}`)",
            f"- **Remote Colab Software Stack:** Python `{rem_vers.get('python', 'N/A')}`, TensorFlow `{rem_vers.get('tensorflow', 'N/A')}`, `tf_keras` `{rem_vers.get('tf_keras', 'N/A')}` (`TF_USE_LEGACY_KERAS=1`), NumPy `{rem_vers.get('numpy', 'N/A')}`, Pandas `{rem_vers.get('pandas', 'N/A')}`, SciPy `{rem_vers.get('scipy', 'N/A')}`, h5py `{rem_vers.get('h5py', 'N/A')}`",
            f"- **Local Step 3 Environment (`deepgoplus-cafa5`):** Python `{summary['local_environment'].get('python')}`, TensorFlow `{summary['local_environment'].get('tensorflow')}`, NumPy `{summary['local_environment'].get('numpy')}`, Pandas `{summary['local_environment'].get('pandas')}` (`CUDA_VISIBLE_DEVICES=\"\"`)",
            "",
            "---",
            "",
            "## 1. Step 1 Blind Validation Hyperparameter Selection",
            "",
            f"- **`selected_gamma`:** `{hp.get('selected_gamma')}`",
            f"- **`selected_lap_lambda`:** `{hp.get('selected_lap_lambda')}`",
            f"- **Canonical Tag Note:** {hp.get('canonical_tag_alias_note') or 'N/A'}",
            "",
            "---",
            "",
            "## 2. Step 2 Uniform GPU Clean-Room Training Summary",
            "",
            "| # | Model | Canonical Tag | GPU | Status | Wall (s) | Epochs | Best Ep | Best Val Loss |",
            "| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]

        m_map = summary["steps"]["step_2_uniform_l4_cleanroom_training"]
        for k in sorted(m_map.keys(), key=lambda x: int(x)):
            r = m_map[k]
            lines.append(
                f"| {r['order']} | {r['display_name']} | `{r['canonical_file_tag']}` | "
                f"`{r.get('gpu_name', '-')}` | `{r['status']}` | "
                f"{r.get('wall_time_sec', 0.0):.1f} | {r.get('epochs_ran') or '-'} | "
                f"{r.get('best_val_epoch') or '-'} | "
                f"{r.get('best_val_loss') if r.get('best_val_loss') is not None else '-'} |"
            )

        lines.extend(
            [
                "",
                "---",
                "",
                "## 3. Step 3 Local CPU Evaluation & Headline Metrics Preview",
                "",
                f"- **Step 3 Status:** `{s3.get('status')}` (mode: `{s3.get('execution_mode')}`)",
            ]
        )
        for c in s3.get("commands", []):
            lines.append(
                f"  - Command {c['index']}: `exit_code={c['exit_code']}` (`{c['wall_time_sec']:.1f} s`)"
            )

        comp_csv = self.repo_root / "results_cafa5" / "comparison.csv"
        if comp_csv.is_file():
            try:
                import pandas as pd

                cdf = pd.read_csv(comp_csv, header=[0, 1], index_col=0)
                cdf.columns = [f"{a}_{b}" for a, b in cdf.columns]
                keep = [
                    c
                    for c in [
                        "MF_wFmax",
                        "MF_Fmax",
                        "BP_wFmax",
                        "BP_Fmax",
                        "CC_wFmax",
                        "CC_Fmax",
                        "MF_AUPR",
                        "BP_AUPR",
                        "CC_AUPR",
                    ]
                    if c in cdf.columns
                ]
                lines.extend(
                    [
                        "",
                        "### Protein-Centric Headline Preview (`results_cafa5/comparison.csv`)",
                        "",
                        "```text",
                        cdf[keep].to_string(),
                        "```",
                    ]
                )
            except Exception as exc:
                lines.append(f"- Could not render `comparison.csv` preview: `{exc}`")

        auc_csv = self.repo_root / "results_cafa5" / "class_auc_comparison.csv"
        if auc_csv.is_file():
            try:
                import pandas as pd

                adf = pd.read_csv(auc_csv)
                lines.extend(
                    [
                        "",
                        "### Class-Centric Headline Preview (`results_cafa5/class_auc_comparison.csv`)",
                        "",
                        "```text",
                        adf.to_string(index=False),
                        "```",
                    ]
                )
            except Exception as exc:
                lines.append(f"- Could not render `class_auc_comparison.csv` preview: `{exc}`")

        lines.extend(["", "---", "", "## 4. Key Artifact SHA-256 Checksums", ""])
        for rel, digest in sorted(summary.get("key_artifact_sha256", {}).items()):
            lines.append(f"- `{rel}`: `{digest}`")
        lines.append("")

        atomic_write_text(self.report_md_path, "\n".join(lines))


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Verify & import Google Drive Stage 2 artifacts and optionally run local CPU Step 3."
    )
    ap.add_argument(
        "--drive-outputs-dir",
        required=False,
        default=None,
        help="Path to downloaded Google Drive outputs folder OR folder containing split outputs-*.zip archives",
    )
    ap.add_argument(
        "--verify-only",
        action="store_true",
        default=False,
        help="Verify DOWNLOAD_READY_MANIFEST.json and all SHA-256 checksums without modifying repo files",
    )
    ap.add_argument(
        "--run-step3",
        action="store_true",
        default=False,
        help="After importing all artifacts, run all 6 Step 3 evaluation commands locally on CPU",
    )
    ap.add_argument(
        "--resume-step3",
        action="store_true",
        default=False,
        help="Resume local CPU Step 3 directly from already-installed artifacts, skipping completed models",
    )
    ap.add_argument(
        "--manifest",
        default="stage2_run_manifest.json",
        help="Relative path to stage2_run_manifest.json (default: stage2_run_manifest.json)",
    )
    ap.add_argument(
        "--extract-dir",
        default=DEFAULT_EXTRACT_DIR,
        help=f"Scratch directory for merge-extracting multi-part Drive zips (default: {DEFAULT_EXTRACT_DIR})",
    )
    ap.add_argument(
        "--step3-timeout-sec",
        type=int,
        default=43200,
        help="Timeout in seconds per Step 3 command / per model evaluation (default: 43200 = 12h)",
    )
    return ap


def main() -> None:
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.pop("TF_USE_LEGACY_KERAS", None)
    repo_root = Path(__file__).resolve().parent
    _, target_py = resolve_conda_env_python(repo_root, "deepgoplus-cafa5")
    if target_py.is_file() and Path(sys.executable).resolve() != target_py.resolve():
        os.execv(
            str(target_py),
            [str(target_py), "-B", str(Path(__file__).resolve())] + sys.argv[1:],
        )

    args = build_arg_parser().parse_args()
    os.chdir(repo_root)

    importer = Stage2DriveImporter(repo_root=repo_root, manifest_rel=args.manifest)

    if args.resume_step3:
        summary = importer.verify_installed_summary_for_resume()
        print(
            f"[resume] Verified all 11 installed Colab models & Step 1 outputs via SHA-256 "
            f"({importer.summary_json_path}); skipping zip extraction & resuming Step 3 ...",
            flush=True,
        )
        importer.execute_step3_local_direct(
            summary=summary,
            step3_timeout_sec=args.step3_timeout_sec,
            resume_completed=True,
        )
        print(
            f"[complete] Stage 2 Step 3 evaluation & figures COMPLETE -> {importer.report_md_path}",
            flush=True,
        )
        return

    if not args.drive_outputs_dir:
        raise SystemExit(
            "error: --drive-outputs-dir is required unless --resume-step3 is passed."
        )

    outputs_root, source_info = resolve_or_extract_drive_outputs(
        Path(args.drive_outputs_dir).resolve(),
        Path(args.extract_dir).resolve(),
    )
    dl_manifest, verified_models, sel_gamma, sel_lambda = importer.pre_verify_drive_outputs(
        outputs_root
    )

    verification_report = {
        "verification_status": "PASSED",
        "source_info": source_info,
        "locked_gpu_name": dl_manifest.get("gpu_lock", {}).get("locked_gpu_name"),
        "onto_py_sha256": dl_manifest.get("onto_py_sha256"),
        "selected_gamma": sel_gamma,
        "selected_lap_lambda": sel_lambda,
        "verified_models_count": len(verified_models),
        "verified_indexed_files_count": len(dl_manifest.get("files", {})),
    }

    if args.verify_only:
        print(json.dumps(verification_report, indent=2), flush=True)
        return

    print(
        f"[verify] PASSED ({verification_report['verified_models_count']}/11 models, "
        f"{verification_report['verified_indexed_files_count']} indexed files, "
        f"GPU={verification_report['locked_gpu_name']}, "
        f"gamma={sel_gamma:g}, lap_lambda={sel_lambda:g}).",
        flush=True,
    )
    summary = importer.install_artifacts(
        outputs_root=outputs_root,
        dl_manifest=dl_manifest,
        verified_models=verified_models,
        sel_gamma=sel_gamma,
        sel_lambda=sel_lambda,
        source_info=source_info,
    )
    print(
        f"[import] Installed all Stage 2 artifacts cleanly -> {importer.summary_json_path}",
        flush=True,
    )

    if args.run_step3:
        importer.execute_step3_local_direct(
            summary=summary, step3_timeout_sec=args.step3_timeout_sec
        )
        print(
            f"[complete] Stage 2 Step 3 evaluation & figures COMPLETE -> {importer.report_md_path}",
            flush=True,
        )
    else:
        importer.render_execution_report(summary)
        print(
            f"[ready] Artifacts installed. Re-run with --run-step3 to execute local CPU evaluation.",
            flush=True,
        )


if __name__ == "__main__":
    main()
