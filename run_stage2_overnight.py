#!/usr/bin/env python3
"""Standalone Crash-Safe Stage 2 Overnight Orchestrator (Colab NVIDIA L4 -> Local CPU).

Executes the clean-room Stage 2 thesis pipeline from `stage2_run_manifest.json` unattended
from WSL2 with zero LLM quota burn:
  * Step 0 (Colab L4): Strict 2-relation (`is_a` + `part_of`) Anc2Vec training, alignment,
    matched-scale random control, and seed-0 row-shuffled Anc2Vec control.
  * Step 1 (Colab L4): Blind validation-only frozen-feature `(gamma, lap_lambda)` sweep
    (`sweep_semlap_stage1.py`) + 10% end-to-end validation pilot (`pilot_semlap_stage2.py`).
  * Step 2 (Colab L4): Uniform clean-room training of all 11 model variants (`deepgoplus.py`)
    with resumable per-model skipping, chunked SHA-256-verified downloads, portable `.npz` ->
    local `pandas 1.5.3` `.pkl` reconstruction, Keras 2 HDF5 `InputLayer` normalization for
    local `TF 2.15.1`, and immediate remote `.h5`/`.pkl` disk cleanup after local verification.
  * Mandatory Colab L4 Teardown: Verified `0` active server-side sessions BEFORE Step 3 starts,
    plus `try/finally`, `atexit`, `SIGINT`, and `SIGTERM` orphan-GPU prevention.
  * Step 3 (100% Local CPU in `deepgoplus-cafa5`): `CUDA_VISIBLE_DEVICES=""` clean-room hybrid
    alpha tuning, CAFA5 `wFmax`/`Fmax`/`Smin`/anchored-`AUPR` evaluation, root-excluded &
    True-Path class-centric AUROC/AUPR, `B=2,000` paired bootstraps, and dynamic thesis figures.
"""

from __future__ import annotations

import argparse
import atexit
import datetime as dt
import fcntl
import glob
import gzip
import hashlib
import importlib.metadata
import json
import logging
import math
import os
import queue
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

EXPECTED_BRANCH = "fix/clean-room-remediation"
EXPECTED_ONTO_SHA256 = "bae9770aa51a7d9921b812118da94197d55ae632a13b3c79cb8cd23cbd82819c"
EXPECTED_N_VALID = 14225
EXPECTED_N_TEST = 1673
EXPECTED_N_TERMS = 6019
EXPECTED_DIAMOND_ONLY_ALPHAS = {"alphas": {"mf": 1.0, "bp": 1.0, "cc": 1.0}}

UPLOAD_CHUNK_BYTES = 12 * 1024 * 1024    # 12 MiB raw (~16 MiB base64 JSON PUT body)
DOWNLOAD_CHUNK_BYTES = 16 * 1024 * 1024  # 16 MiB raw (~21.3 MiB base64 JSON GET body)

BUNDLE_DATA_INPUTS = [
    "data/go.obo",
    "data/train_part.pkl",
    "data/valid_data.pkl",
    "data/test_data.pkl",
    "data/terms.pkl",
    "data/label_emb_text.npz",
    "data/label_emb_cooc.npz",
    "data/label_emb_random.npz",
    "data/clean_data_stats.json",
]

STEP0_OPTIONAL_BUNDLE_OUTPUTS = [
    "data/anc2vec_all.npz",
    "data/label_emb_anc2vec.npz",
    "data/label_emb_anc2vec_shuffled_seed0.npz",
]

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


class OrchestratorHalt(Exception):
    """Controlled halt triggered by budget guard, failure ceiling, or dependency abort."""


class GracefulSignalInterrupt(BaseException):
    """Raised on SIGINT/SIGTERM so `finally` runs full Colab L4 teardown and summary flush."""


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


def resolve_conda_env_python(repo_root: Path, env_name: str = "deepgoplus-cafa5") -> Tuple[Path, Path]:
    """Locate `<conda_base>/envs/deepgoplus-cafa5/bin/python` deterministically."""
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
    # Fallback via `conda info --base`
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


def setup_orchestrator_logging(log_path: Path, dry_run: bool = False) -> logging.Logger:
    logger = logging.getLogger("stage2_overnight")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    if not dry_run:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        # Avoid duplicate lines when user runs `nohup ... > logs/stage2_overnight.log 2>&1 &`
        same_as_stdout = False
        try:
            if log_path.exists():
                same_as_stdout = os.fstat(sys.stdout.fileno()).st_ino == os.stat(log_path).st_ino
        except OSError:
            same_as_stdout = False
        if not same_as_stdout:
            fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
            fh.setFormatter(fmt)
            logger.addHandler(fh)

    return logger


def normalize_legacy_keras_h5_for_tf215(h5_path: Path) -> bool:
    """Strip `tf_keras 2.22` `'optional'` key from `InputLayer` in HDF5 `model_config` for TF 2.15.1."""
    import h5py

    changed = False
    with h5py.File(h5_path, "r+") as hf:
        if "model_config" not in hf.attrs:
            return False
        raw_cfg = hf.attrs["model_config"]
        cfg_str = raw_cfg.decode("utf-8") if isinstance(raw_cfg, (bytes, bytearray)) else str(raw_cfg)
        cfg_obj = json.loads(cfg_str)

        def _strip_optional(node: Any) -> None:
            nonlocal changed
            if isinstance(node, dict):
                if node.get("class_name") == "InputLayer" and isinstance(node.get("config"), dict):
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
            encoded = json.dumps(cfg_obj).encode("utf-8")
            hf.attrs.modify("model_config", encoded if isinstance(raw_cfg, (bytes, bytearray)) else json.dumps(cfg_obj))
    return changed


class Stage2OvernightOrchestrator:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.repo_root = Path(__file__).resolve().parent
        os.chdir(self.repo_root)

        self.manifest_path = (self.repo_root / args.manifest).resolve()
        with open(self.manifest_path, "r", encoding="utf-8") as fp:
            self.manifest = json.load(fp)

        self.colab_bin = Path(args.colab_bin)
        self.conda_prefix, self.conda_python = resolve_conda_env_python(
            self.repo_root, self.manifest["target_environment"]["local_conda_env"]
        )

        self.logs_dir = self.repo_root / "logs"
        self.results_dir = self.repo_root / "results_cafa5"
        self.summary_json_path = self.results_dir / "stage2_execution_summary.json"
        self.report_md_path = self.repo_root / "STAGE2_EXECUTION_REPORT.md"
        self.staging_dir = self.repo_root / "data" / ".stage2_staging"

        self.log = setup_orchestrator_logging(
            self.logs_dir / "stage2_overnight.log", dry_run=args.dry_run
        )

        self.start_wall = time.time()
        self.started_at_utc = utc_now_iso()
        self.session_name: Optional[str] = None
        self.created_sessions: set[str] = set()
        self.startup_endpoints: set[str] = set()
        self._teardown_lock = threading.Lock()
        self._lock_fp = None

        self.initial_balance_cu: Optional[float] = None
        self.current_balance_cu: Optional[float] = None
        self._cached_model_terms: Optional[List[str]] = None
        self._cached_test_df = None
        self._cached_valid_df = None

        self.summary: Dict[str, Any] = self._init_summary()

    # ------------------------------------------------------------------
    # Provenance & State Persistence
    # ------------------------------------------------------------------
    def _git_info(self) -> Tuple[str, str]:
        br = subprocess.run(
            ["git", "branch", "--show-current"],
            cwd=self.repo_root,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
        ).stdout.strip()
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=self.repo_root,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
        ).stdout.strip()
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

    def _init_summary(self) -> Dict[str, Any]:
        br, sha = self._git_info()
        models_plan = self.manifest["execution_plan"][2]["models"]
        return {
            "manifest_version": self.manifest.get("manifest_version"),
            "status": "DRY_RUN" if self.args.dry_run else "IN_PROGRESS",
            "halt_reason": None,
            "started_at_utc": self.started_at_utc,
            "updated_at_utc": self.started_at_utc,
            "finished_at_utc": None,
            "total_wall_time_sec": 0.0,
            "git_branch": br,
            "git_commit": sha,
            "guardrails": {
                "max_spent_cu": self.args.max_spent_cu,
                "min_balance_cu": self.args.min_balance_cu,
                "step0_timeout_sec": self.args.step0_timeout_sec,
                "step1_timeout_sec": self.args.step1_timeout_sec,
                "per_model_timeout_sec": self.args.per_model_timeout_sec,
                "step3_timeout_sec": self.args.step3_timeout_sec,
                "max_retries_per_job": self.args.max_retries_per_job,
                "max_consecutive_failures": self.args.max_consecutive_failures,
            },
            "local_environment": self._local_versions(),
            "remote_environment": {},
            "compute_units": {
                "initial_balance_cu": None,
                "current_balance_cu": None,
                "ending_balance_cu": None,
                "spent_cu": 0.0,
                "max_spent_cu_limit": self.args.max_spent_cu,
                "min_balance_cu_limit": self.args.min_balance_cu,
                "final_active_sessions_verified_zero": None,
                "snapshots": [],
            },
            "hyperparameter_selection": {
                "selected_gamma": None,
                "selected_lap_lambda": None,
                "canonical_tag_alias_note": None,
            },
            "steps": {
                "step_0_clean_2rel_anc2vec": {"status": "PENDING"},
                "step_1_blind_validation_hyperparameter_selection": {
                    "sweep": {"status": "PENDING"},
                    "pilot": {"status": "PENDING"},
                },
                "step_2_uniform_l4_cleanroom_training": {
                    str(m["order"]): {
                        "order": m["order"],
                        "display_name": m["display_name"],
                        "manifest_tag": m["tag"],
                        "canonical_file_tag": self._canonical_tag_for_model(m),
                        "status": "PENDING",
                        "attempts": 0,
                        "wall_time_sec": 0.0,
                        "epochs_ran": None,
                        "best_val_epoch": None,
                        "best_val_loss": None,
                        "gamma_used": None,
                        "lap_lambda_used": None,
                        "training_csv_sha256": None,
                        "remote_cleanup_done": False,
                    }
                    for m in models_plan
                },
                "step_3_cleanroom_alpha_tuning_and_evaluation": {
                    "status": "PENDING",
                    "l4_teardown_verified_before_step3": False,
                    "commands": [],
                },
            },
            "key_artifact_sha256": {},
        }

    @staticmethod
    def _canonical_tag_for_model(model_entry: Dict[str, Any]) -> str:
        for fpath in model_entry.get("resume_check_files", []):
            bn = os.path.basename(fpath)
            if bn.startswith("training_") and bn.endswith(".csv"):
                return bn[len("training_") : -len(".csv")]
        return str(model_entry["tag"])

    def save_progress(self) -> None:
        if self.args.dry_run:
            return
        self.summary["updated_at_utc"] = utc_now_iso()
        self.summary["total_wall_time_sec"] = round(time.time() - self.start_wall, 2)
        self.summary["key_artifact_sha256"] = self._collect_key_checksums()
        atomic_write_json(self.summary_json_path, self.summary)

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
            tracked.append(os.path.relpath(fig, self.repo_root))
        checksums: Dict[str, str] = {}
        for rel in tracked:
            p = self.repo_root / rel
            if p.is_file():
                checksums[rel] = sha256_file(p)
        return checksums

    # ------------------------------------------------------------------
    # Lockfile, Signal Handlers & Hard Colab L4 Teardown
    # ------------------------------------------------------------------
    def acquire_lock(self) -> None:
        if self.args.dry_run:
            return
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        lock_path = self.logs_dir / "stage2_overnight.lock"
        fp = open(lock_path, "w", encoding="utf-8")
        try:
            fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            fp.close()
            raise RuntimeError(
                f"Another instance of run_stage2_overnight.py is already holding {lock_path}!"
            ) from exc
        fp.write(f"pid={os.getpid()}\nstarted_at_utc={self.started_at_utc}\n")
        fp.flush()
        self._lock_fp = fp

    def release_lock(self) -> None:
        if self._lock_fp is not None:
            try:
                fcntl.flock(self._lock_fp.fileno(), fcntl.LOCK_UN)
                self._lock_fp.close()
            except Exception:
                pass
            self._lock_fp = None

    def register_lifecycle_handlers(self) -> None:
        if self.args.dry_run:
            return

        def _on_signal(signum: int, _frame: Any) -> None:
            sig_name = signal.Signals(signum).name
            self.log.error("Received %s — initiating mandatory Colab L4 teardown...", sig_name)
            raise GracefulSignalInterrupt(f"Interrupted by {sig_name}")

        signal.signal(signal.SIGINT, _on_signal)
        signal.signal(signal.SIGTERM, _on_signal)
        atexit.register(self._atexit_teardown)

    def _atexit_teardown(self) -> None:
        try:
            if self.session_name or self.created_sessions:
                self.teardown_colab_sessions(reason="atexit_safety_net")
        except Exception:
            pass
        finally:
            self.release_lock()

    def _run_colab_cli(
        self, sub_args: List[str], timeout_sec: int = 120, check: bool = True
    ) -> subprocess.CompletedProcess:
        cmd = [str(self.colab_bin), "--auth=adc"] + sub_args
        res = subprocess.run(
            cmd,
            cwd=self.repo_root,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        if check and res.returncode != 0:
            raise RuntimeError(
                f"colab {' '.join(sub_args)} failed (rc={res.returncode}): "
                f"stdout={res.stdout.strip()[-600:]} stderr={res.stderr.strip()[-600:]}"
            )
        return res

    def list_active_sessions(self, retries: int = 3) -> Tuple[List[Dict[str, str]], str]:
        """Query `colab --auth=adc sessions < /dev/null` and parse server-side assignments."""
        last_err: Optional[Exception] = None
        for attempt in range(1, retries + 1):
            try:
                res = self._run_colab_cli(["sessions"], timeout_sec=60, check=True)
                combined = (res.stdout or "") + "\n" + (res.stderr or "")
                sessions: List[Dict[str, str]] = []
                for line in combined.splitlines():
                    line_s = line.strip()
                    m = re.match(
                        r"^\[(?!colab\])([^\]]+)\]\s+(\S+)\s+\|\s+Hardware:\s*([^|]+)",
                        line_s,
                    )
                    if m:
                        sessions.append(
                            {
                                "name": m.group(1).strip(),
                                "endpoint": m.group(2).strip(),
                                "hardware": m.group(3).strip(),
                            }
                        )
                return sessions, combined
            except Exception as exc:
                last_err = exc
                if attempt < retries:
                    time.sleep(4 * attempt)
        raise RuntimeError(f"Failed to query Colab sessions after {retries} attempts: {last_err}")

    def _unassign_orphan_endpoint(self, endpoint: str) -> None:
        """Fallback unassign for an orphan `[?] <endpoint>` created after startup."""
        colab_tool_py = Path("/home/luumi/.local/share/uv/tools/google-colab-cli/bin/python")
        if not colab_tool_py.is_file():
            return
        code = (
            "from colab_cli.auth import AuthProvider; "
            "from colab_cli.common import state; "
            "state.auth_provider = AuthProvider.ADC; "
            f"state.client.unassign({endpoint!r}); "
            "print('UNASSIGNED_ORPHAN_OK')"
        )
        subprocess.run(
            [str(colab_tool_py), "-c", code],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def teardown_colab_sessions(self, reason: str = "scheduled") -> bool:
        """Terminate all orchestrator Colab sessions (up to 3 retries) and assert 0 active sessions."""
        with self._teardown_lock:
            targets = set(self.created_sessions)
            if self.session_name:
                targets.add(self.session_name)

            self.log.info(
                "Colab L4 teardown requested (reason=%s, tracked_sessions=%s)",
                reason,
                sorted(targets),
            )
            verified_zero = False
            for attempt in range(1, 4):
                for s_name in sorted(targets):
                    try:
                        self._run_colab_cli(["stop", "-s", s_name], timeout_sec=90, check=False)
                    except Exception as exc:
                        self.log.warning("stop -s %s attempt %d error: %s", s_name, attempt, exc)

                try:
                    active, raw_out = self.list_active_sessions(retries=2)
                except Exception as exc:
                    self.log.warning("sessions check attempt %d failed: %s", attempt, exc)
                    time.sleep(4 * attempt)
                    continue

                # Also clean up any server-side orphan created after orchestrator startup
                remaining_ours = [
                    s
                    for s in active
                    if s["name"] in targets
                    or (s["name"] == "?" and s["endpoint"] not in self.startup_endpoints)
                ]
                for s in remaining_ours:
                    if s["name"] == "?":
                        self.log.warning(
                            "Unassigning post-startup orphan endpoint %s...", s["endpoint"]
                        )
                        self._unassign_orphan_endpoint(s["endpoint"])
                    else:
                        self._run_colab_cli(["stop", "-s", s["name"]], timeout_sec=90, check=False)

                if not active and "No active sessions found" in raw_out:
                    verified_zero = True
                    break
                if not remaining_ours and not active:
                    verified_zero = True
                    break
                time.sleep(4 * attempt)

            # Final verification query
            try:
                active_final, raw_final = self.list_active_sessions(retries=2)
                verified_zero = (len(active_final) == 0) and (
                    "No active sessions found" in raw_final
                )
            except Exception as exc:
                self.log.error("Final 0-session verification error: %s", exc)
                verified_zero = False

            self.session_name = None
            self.created_sessions.clear()
            self.summary["compute_units"]["final_active_sessions_verified_zero"] = verified_zero
            try:
                bal, rate, active_cnt = self.query_usage_cu(record_label=f"teardown:{reason}")
                self.summary["compute_units"]["ending_balance_cu"] = bal
                self.log.info(
                    "Post-teardown Colab status: verified_zero_sessions=%s | balance=%.2f CU | rate=%.2f/hr | active=%d",
                    verified_zero,
                    bal,
                    rate,
                    active_cnt,
                )
            except Exception as exc:
                self.log.warning("Post-teardown usage check warning: %s", exc)

            self.save_progress()
            return verified_zero

    # ------------------------------------------------------------------
    # Compute-Unit Budget Guard
    # ------------------------------------------------------------------
    def query_usage_cu(self, record_label: str) -> Tuple[float, float, int]:
        """Parse `Current balance:` from `colab --auth=adc usage < /dev/null` with 3 retries."""
        last_err: Optional[Exception] = None
        for attempt in range(1, 4):
            try:
                res = self._run_colab_cli(["usage"], timeout_sec=60, check=True)
                combined = (res.stdout or "") + "\n" + (res.stderr or "")
                m_bal = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)", combined)
                if not m_bal:
                    raise RuntimeError(f"Could not parse 'Current balance:' from:\n{combined}")
                bal = float(m_bal.group(1))
                m_rate = re.search(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)", combined)
                rate = float(m_rate.group(1)) if m_rate else 0.0
                m_act = re.search(r"Active assignments:\s*(\d+)", combined)
                act = int(m_act.group(1)) if m_act else 0

                if self.initial_balance_cu is None:
                    self.initial_balance_cu = bal
                    self.summary["compute_units"]["initial_balance_cu"] = bal
                self.current_balance_cu = bal
                spent = round(max(0.0, self.initial_balance_cu - bal), 4)
                self.summary["compute_units"]["current_balance_cu"] = bal
                self.summary["compute_units"]["spent_cu"] = spent
                self.summary["compute_units"]["snapshots"].append(
                    {
                        "timestamp_utc": utc_now_iso(),
                        "label": record_label,
                        "balance_cu": bal,
                        "spent_cu": spent,
                        "usage_rate_per_hr": rate,
                        "active_assignments": act,
                    }
                )
                return bal, rate, act
            except Exception as exc:
                last_err = exc
                if attempt < 3:
                    time.sleep(4 * attempt)
        raise RuntimeError(f"Failed to query Colab usage after 3 attempts: {last_err}")

    def enforce_cu_budget(self, checkpoint_label: str) -> None:
        bal, rate, act = self.query_usage_cu(record_label=checkpoint_label)
        assert self.initial_balance_cu is not None
        spent = max(0.0, self.initial_balance_cu - bal)
        self.log.info(
            "[CU Guard @ %s] balance=%.2f CU | spent=%.2f/%.2f CU | min_floor=%.2f CU | rate=%.2f/hr | active=%d",
            checkpoint_label,
            bal,
            spent,
            self.args.max_spent_cu,
            self.args.min_balance_cu,
            rate,
            act,
        )
        if spent > self.args.max_spent_cu:
            raise OrchestratorHalt(
                f"Compute-unit spent ceiling exceeded at {checkpoint_label}: "
                f"spent {spent:.2f} CU > --max-spent-cu {self.args.max_spent_cu:.2f} CU"
            )
        if bal < self.args.min_balance_cu:
            raise OrchestratorHalt(
                f"Compute-unit minimum balance floor breached at {checkpoint_label}: "
                f"balance {bal:.2f} CU < --min-balance-cu {self.args.min_balance_cu:.2f} CU"
            )

    # ------------------------------------------------------------------
    # Local Pre-Flight & Artifact Validators
    # ------------------------------------------------------------------
    def _model_terms(self) -> List[str]:
        if self._cached_model_terms is None:
            import pandas as pd

            df = pd.read_pickle(self.repo_root / "data" / "terms.pkl")
            self._cached_model_terms = [str(t) for t in df["terms"].values.flatten()]
        return self._cached_model_terms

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

    def verify_local_prerequisites(self) -> Dict[str, Any]:
        """Verify git branch, onto.py SHA-256, cleanroom input SHA-256s, and metadata files."""
        br, sha = self._git_info()
        if br != EXPECTED_BRANCH:
            raise RuntimeError(f"Expected git branch {EXPECTED_BRANCH!r}, found {br!r}")
        if self.manifest.get("readiness_verdict") != "READY_FOR_STAGE_2":
            raise RuntimeError(f"Manifest readiness_verdict is not READY_FOR_STAGE_2")
        if not self.colab_bin.is_file():
            raise FileNotFoundError(f"Colab CLI binary not found at {self.colab_bin}")
        if not self.conda_python.is_file():
            raise FileNotFoundError(f"Conda python not found at {self.conda_python}")

        onto_path = self.repo_root / "anc2vec_repo" / "anc2vec" / "train" / "onto.py"
        if not onto_path.is_file():
            raise FileNotFoundError(f"Missing patched onto.py at {onto_path}")
        onto_sha = sha256_file(onto_path)
        if onto_sha != EXPECTED_ONTO_SHA256:
            raise RuntimeError(
                f"Local onto.py SHA-256 mismatch: got {onto_sha}, expected {EXPECTED_ONTO_SHA256}"
            )

        expected_shas: Dict[str, str] = self.manifest["cleanroom_input_artifacts"]["sha256"]
        step0_done = (self.repo_root / "data" / "anc2vec_all.npz").is_file()
        verified_inputs: Dict[str, str] = {}
        for rel_path, exp_sha in expected_shas.items():
            full_p = self.repo_root / rel_path
            if not full_p.is_file():
                raise FileNotFoundError(f"Missing clean-room input artifact: {rel_path}")
            got_sha = sha256_file(full_p)
            # Step 0 overwrites `data/label_emb_random.npz` with Anc2Vec-std-matched seed-0 Gaussian
            if rel_path == "data/label_emb_random.npz" and step0_done and got_sha != exp_sha:
                if not self._validate_aligned_embedding_npz(full_p):
                    raise RuntimeError(f"Post-Step-0 {rel_path} failed embedding validation!")
                verified_inputs[rel_path] = f"{got_sha} (post-Step-0 aligned random control)"
                continue
            if got_sha != exp_sha:
                raise RuntimeError(
                    f"SHA-256 mismatch for {rel_path}: got {got_sha}, expected {exp_sha}"
                )
            verified_inputs[rel_path] = got_sha

        for meta_rel in [
            "metadata/alphas_diamond_only.json",
            "metadata/alphas_cnn_only.json",
            "metadata/alphas_start.json",
        ]:
            mp = self.repo_root / meta_rel
            if not mp.is_file():
                raise FileNotFoundError(f"Missing required metadata file: {meta_rel}")
        with open(self.repo_root / "metadata" / "alphas_diamond_only.json", "r", encoding="utf-8") as fp:
            d_alphas = json.load(fp)
        if d_alphas != EXPECTED_DIAMOND_ONLY_ALPHAS:
            raise RuntimeError(
                f"metadata/alphas_diamond_only.json invalid: got {d_alphas}, expected {EXPECTED_DIAMOND_ONLY_ALPHAS}"
            )

        return {
            "git_branch": br,
            "git_commit": sha,
            "onto_py_sha256": onto_sha,
            "verified_input_count": len(verified_inputs),
        }

    def _validate_aligned_embedding_npz(self, path: Path) -> bool:
        import numpy as np

        if not path.is_file() or path.stat().st_size == 0:
            return False
        try:
            with open(path, "rb") as fp:
                z = np.load(fp, allow_pickle=False)
                terms = [str(t) for t in z["terms"]]
                emb = z["emb"]
            if terms != self._model_terms():
                return False
            if emb.ndim != 2 or emb.shape != (EXPECTED_N_TERMS, 200):
                return False
            if not np.isfinite(emb).all():
                return False
            row_norms = np.linalg.norm(emb.astype(np.float64), axis=1)
            if int(np.sum(row_norms == 0.0)) != 0:
                return False
            return True
        except Exception:
            return False

    def validate_step0_outputs(self, paths_override: Optional[Dict[str, Path]] = None) -> bool:
        import numpy as np

        def _p(rel: str) -> Path:
            if paths_override and rel in paths_override:
                return paths_override[rel]
            return self.repo_root / rel

        all_p = _p("data/anc2vec_all.npz")
        if not all_p.is_file() or all_p.stat().st_size == 0:
            return False
        try:
            with open(all_p, "rb") as fp:
                z = np.load(fp, allow_pickle=False)
                terms = [str(t) for t in z["terms"]]
                emb = z["emb"]
                rels = [str(r) for r in z["relations"]] if "relations" in z.files else []
            if rels != ["is_a", "part_of"]:
                self.log.warning("anc2vec_all.npz relations=%s != ['is_a', 'part_of']", rels)
                return False
            if emb.ndim != 2 or emb.shape[1] != 200 or emb.shape[0] < EXPECTED_N_TERMS or len(terms) != emb.shape[0]:
                return False
            if not np.isfinite(emb).all():
                return False
            if int(np.sum(np.linalg.norm(emb.astype(np.float64), axis=1) == 0.0)) != 0:
                return False
        except Exception as exc:
            self.log.warning("anc2vec_all.npz validation failed: %s", exc)
            return False

        for rel in [
            "data/label_emb_anc2vec.npz",
            "data/label_emb_random.npz",
            "data/label_emb_anc2vec_shuffled_seed0.npz",
        ]:
            if not self._validate_aligned_embedding_npz(_p(rel)):
                return False
        return True

    def validate_step1_sweep(
        self, csv_path: Optional[Path] = None, json_path: Optional[Path] = None
    ) -> Optional[Tuple[float, float]]:
        import pandas as pd

        cp = csv_path or (self.repo_root / "results_cafa5" / "stage1_blind_val_sweep.csv")
        jp = json_path or (self.repo_root / "results_cafa5" / "stage1_blind_val_sweep.json")
        if not cp.is_file() or not jp.is_file():
            return None
        try:
            df = pd.read_csv(cp)
            if len(df) < 2:
                return None
            with open(jp, "r", encoding="utf-8") as fp:
                payload = json.load(fp)
            if payload.get("heldout_benchmark_accessed") is not False:
                return None
            sel = payload.get("selected_hyperparameters")
            if not isinstance(sel, dict):
                return None
            gamma = float(sel["selected_gamma"])
            lap_lambda = float(sel["selected_lap_lambda"])
            if not (math.isfinite(gamma) and math.isfinite(lap_lambda)):
                return None
            return gamma, lap_lambda
        except Exception:
            return None

    def validate_step1_pilot(
        self,
        expected_gamma: float,
        expected_lap_lambda: float,
        csv_path: Optional[Path] = None,
        json_path: Optional[Path] = None,
    ) -> bool:
        import pandas as pd

        cp = csv_path or (self.repo_root / "results_cafa5" / "stage2_blind_val_pilot.csv")
        jp = json_path or (self.repo_root / "results_cafa5" / "stage2_blind_val_pilot.json")
        if not cp.is_file() or not jp.is_file():
            return False
        try:
            df = pd.read_csv(cp)
            if len(df) < 1:
                return False
            with open(jp, "r", encoding="utf-8") as fp:
                payload = json.load(fp)
            if payload.get("heldout_benchmark_accessed") is not False:
                return False
            if abs(float(payload["gamma"]) - expected_gamma) > 1e-6:
                return False
            if abs(float(payload["lap_lambda"]) - expected_lap_lambda) > 1e-6:
                return False
            if not payload.get("records"):
                return False
            return True
        except Exception:
            return False

    def validate_model_artifacts(
        self,
        h5_path: Path,
        test_pkl_path: Path,
        valid_pkl_path: Path,
        csv_path: Path,
    ) -> Optional[Dict[str, Any]]:
        """Validate all 4 model outputs locally in `deepgoplus-cafa5`."""
        import h5py
        import numpy as np
        import pandas as pd

        for p in [h5_path, test_pkl_path, valid_pkl_path, csv_path]:
            if not p.is_file() or p.stat().st_size == 0:
                return None
        try:
            # 1. HDF5 checkpoint integrity
            if h5_path.stat().st_size < 1024 * 100:
                return None
            with h5py.File(h5_path, "r") as hf:
                if "model_weights" not in hf.keys():
                    return None

            # 2. Test predictions DataFrame (1673, 6019)
            test_df = pd.read_pickle(test_pkl_path)
            if len(test_df) != EXPECTED_N_TEST:
                return None
            if list(test_df["proteins"].astype(str)) != list(self._base_test_df()["proteins"].astype(str)):
                return None
            P_te = np.vstack(test_df["preds"].values)
            if P_te.shape != (EXPECTED_N_TEST, EXPECTED_N_TERMS) or P_te.dtype != np.float32:
                return None
            if not np.isfinite(P_te).all():
                return None
            if "labels" not in test_df.columns:
                return None
            Y_te = np.vstack(test_df["labels"].values)
            if Y_te.shape != (EXPECTED_N_TEST, EXPECTED_N_TERMS):
                return None

            # 3. Validation predictions DataFrame (14225, 6019)
            val_df = pd.read_pickle(valid_pkl_path)
            if len(val_df) != EXPECTED_N_VALID:
                return None
            if list(val_df["proteins"].astype(str)) != list(self._base_valid_df()["proteins"].astype(str)):
                return None
            P_va = np.vstack(val_df["preds"].values)
            if P_va.shape != (EXPECTED_N_VALID, EXPECTED_N_TERMS) or P_va.dtype != np.float32:
                return None
            if not np.isfinite(P_va).all():
                return None

            # 4. Training history CSV
            hist = pd.read_csv(csv_path)
            if len(hist) < 1 or "val_loss" not in hist.columns:
                return None
            val_losses = hist["val_loss"].astype(float).to_numpy()
            if not np.isfinite(val_losses).all():
                return None
            best_idx = int(np.argmin(val_losses))
            best_epoch_1based = int(hist["epoch"].iloc[best_idx]) + 1 if "epoch" in hist.columns else best_idx + 1
            return {
                "epochs_ran": int(len(hist)),
                "best_val_epoch": best_epoch_1based,
                "best_val_loss": round(float(val_losses[best_idx]), 6),
                "training_csv_sha256": sha256_file(csv_path),
            }
        except Exception as exc:
            self.log.warning("Artifact validation failed for %s: %s", h5_path.name, exc)
            return None

    # ------------------------------------------------------------------
    # Working-Tree Bundle Creation, Colab L4 Provisioning & Chunked Transfers
    # ------------------------------------------------------------------
    def build_working_tree_bundle(self) -> Tuple[Path, str]:
        bundle_path = Path("/tmp/stage2_bundle.tar.gz")
        self.log.info("Building clean-room working-tree bundle at %s ...", bundle_path)

        files_to_pack: List[str] = []
        for pat in ["*.py", "*.sh", "stage2_run_manifest.json", "metadata/*.json"]:
            for p in sorted(glob.glob(str(self.repo_root / pat))):
                rel = os.path.relpath(p, self.repo_root)
                if rel == "run_stage2_overnight.py":
                    continue
                files_to_pack.append(rel)

        # anc2vec_repo/ explicitly excluding anc2vec_repo/.git and __pycache__
        anc_root = self.repo_root / "anc2vec_repo"
        for root_d, dirnames, filenames in os.walk(anc_root):
            dirnames[:] = sorted(d for d in dirnames if d not in {".git", "__pycache__"})
            for fn in sorted(filenames):
                if fn.endswith((".pyc", ".pyo")):
                    continue
                full_p = Path(root_d) / fn
                files_to_pack.append(os.path.relpath(full_p, self.repo_root))

        for rel in BUNDLE_DATA_INPUTS:
            if not (self.repo_root / rel).is_file():
                raise FileNotFoundError(f"Bundle input missing: {rel}")
            files_to_pack.append(rel)

        # Include already-validated Step 0 outputs on resume/reconnect so fresh VMs have them
        if self.validate_step0_outputs():
            for rel in STEP0_OPTIONAL_BUNDLE_OUTPUTS:
                if (self.repo_root / rel).is_file():
                    files_to_pack.append(rel)

        with tarfile.open(bundle_path, "w:gz", compresslevel=3) as tf_tar:
            for rel in files_to_pack:
                tf_tar.add(self.repo_root / rel, arcname=rel, recursive=False)

        digest = sha256_file(bundle_path)
        size_mb = bundle_path.stat().st_size / (1024.0 * 1024.0)
        self.log.info(
            "Built bundle %s (%.2f MiB, %d files, sha256=%s)",
            bundle_path,
            size_mb,
            len(files_to_pack),
            digest[:16],
        )
        return bundle_path, digest

    def _exec_remote_python_snippet(
        self, session_name: str, code: str, timeout_sec: int = 300
    ) -> str:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", prefix="stage2_snip_", delete=False, encoding="utf-8"
        ) as tf_py:
            tf_py.write(code)
            script_path = Path(tf_py.name)
        try:
            res = self._run_colab_cli(
                ["exec", "-s", session_name, "--timeout", "0", "-f", str(script_path)],
                timeout_sec=timeout_sec,
                check=True,
            )
            combined = (res.stdout or "") + "\n" + (res.stderr or "")
            return combined
        finally:
            script_path.unlink(missing_ok=True)

    def chunked_upload(self, session_name: str, local_path: Path, remote_path: str) -> None:
        """Upload `local_path` to `remote_path` in <=12 MiB chunks and verify remote SHA-256."""
        total_bytes = local_path.stat().st_size
        expected_sha = sha256_file(local_path)

        if total_bytes <= UPLOAD_CHUNK_BYTES:
            self._exec_remote_python_snippet(
                session_name,
                f"import os; os.makedirs(os.path.dirname({remote_path!r}) or '/content', exist_ok=True); print('__MKDIR_OK__')",
                timeout_sec=60,
            )
            for attempt in range(1, 4):
                try:
                    self._run_colab_cli(
                        ["upload", "-s", session_name, str(local_path), remote_path],
                        timeout_sec=180,
                        check=True,
                    )
                    break
                except Exception:
                    if attempt == 3:
                        raise
                    time.sleep(3 * attempt)
            verify_out = self._exec_remote_python_snippet(
                session_name,
                (
                    "import hashlib\n"
                    f"h = hashlib.sha256(open({remote_path!r}, 'rb').read()).hexdigest()\n"
                    "print('__UPLOAD_SHA256__=' + h)\n"
                ),
                timeout_sec=90,
            )
            if f"__UPLOAD_SHA256__={expected_sha}" not in verify_out:
                raise RuntimeError(f"Single-file upload SHA-256 mismatch for {remote_path}: {verify_out[-400:]}")
            return

        xfer_id = f"up_{int(time.time())}_{os.getpid()}"
        remote_xfer_dir = f"/content/_xfer/{xfer_id}"
        self._exec_remote_python_snippet(
            session_name,
            (
                "import os\n"
                f"os.makedirs({remote_xfer_dir!r}, exist_ok=True)\n"
                f"os.makedirs(os.path.dirname({remote_path!r}) or '/content', exist_ok=True)\n"
                "print('__XFER_INIT_OK__')\n"
            ),
            timeout_sec=60,
        )

        n_chunks = int(math.ceil(total_bytes / float(UPLOAD_CHUNK_BYTES)))
        self.log.info(
            "Uploading %s -> %s in %d chunks (%.2f MiB total)...",
            local_path.name,
            remote_path,
            n_chunks,
            total_bytes / (1024.0 * 1024.0),
        )
        with tempfile.TemporaryDirectory(prefix="stage2_up_") as tmp_d:
            with open(local_path, "rb") as src_fp:
                for idx in range(n_chunks):
                    buf = src_fp.read(UPLOAD_CHUNK_BYTES)
                    chunk_name = f"part_{idx:04d}"
                    local_chunk = Path(tmp_d) / chunk_name
                    with open(local_chunk, "wb") as cfp:
                        cfp.write(buf)
                    remote_chunk = f"{remote_xfer_dir}/{chunk_name}"
                    for attempt in range(1, 4):
                        try:
                            self._run_colab_cli(
                                ["upload", "-s", session_name, str(local_chunk), remote_chunk],
                                timeout_sec=180,
                                check=True,
                            )
                            break
                        except Exception:
                            if attempt == 3:
                                raise
                            time.sleep(3 * attempt)
                    local_chunk.unlink(missing_ok=True)

        assemble_out = self._exec_remote_python_snippet(
            session_name,
            (
                "import glob, hashlib, os, shutil\n"
                f"parts = sorted(glob.glob({remote_xfer_dir!r} + '/part_*'))\n"
                f"assert len(parts) == {n_chunks}, f'Expected {n_chunks} parts, found {{len(parts)}}'\n"
                "h = hashlib.sha256()\n"
                f"with open({remote_path!r}, 'wb') as out_fp:\n"
                "    for p in parts:\n"
                "        data = open(p, 'rb').read()\n"
                "        h.update(data)\n"
                "        out_fp.write(data)\n"
                f"shutil.rmtree({remote_xfer_dir!r}, ignore_errors=True)\n"
                "print('__UPLOAD_SHA256__=' + h.hexdigest())\n"
            ),
            timeout_sec=180,
        )
        if f"__UPLOAD_SHA256__={expected_sha}" not in assemble_out:
            raise RuntimeError(
                f"Chunked upload SHA-256 verification failed for {remote_path}: {assemble_out[-500:]}"
            )

    def chunked_download(
        self,
        session_name: str,
        remote_path: str,
        local_dest: Path,
        compress: bool = True,
    ) -> str:
        """Download `remote_path` in <=16 MiB chunks, verify raw SHA-256, and write to `local_dest`."""
        local_dest.parent.mkdir(parents=True, exist_ok=True)
        xfer_id = f"dl_{int(time.time() * 1000)}_{os.getpid()}"
        remote_xfer_dir = f"/content/_xfer/{xfer_id}"
        use_gzip = bool(compress and not remote_path.endswith((".npz", ".gz")))

        prep_code = f"""
import gzip, hashlib, json, os

src = {remote_path!r}
xfer_dir = {remote_xfer_dir!r}
chunk_sz = {DOWNLOAD_CHUNK_BYTES}
use_gzip = {use_gzip!r}

if not os.path.isfile(src):
    raise FileNotFoundError(f"Remote file missing: {{src}}")

os.makedirs(xfer_dir, exist_ok=True)
raw_h = hashlib.sha256()
raw_size = 0
chunks_meta = []

class ChunkSink:
    def __init__(self):
        self.idx = 0
        self.cur_fp = None
        self.cur_h = None
        self.cur_len = 0
        self.cur_path = None

    def _rotate(self):
        if self.cur_fp is not None:
            self.cur_fp.close()
            chunks_meta.append({{"path": self.cur_path, "size": self.cur_len, "sha256": self.cur_h.hexdigest()}})
            self.idx += 1
        self.cur_path = f"{{xfer_dir}}/chunk_{{self.idx:04d}}"
        self.cur_fp = open(self.cur_path, "wb")
        self.cur_h = hashlib.sha256()
        self.cur_len = 0

    def write(self, b):
        mv = memoryview(b)
        off = 0
        while off < len(mv):
            if self.cur_fp is None or self.cur_len >= chunk_sz:
                self._rotate()
            take = min(chunk_sz - self.cur_len, len(mv) - off)
            sl = mv[off:off + take]
            self.cur_fp.write(sl)
            self.cur_h.update(sl)
            self.cur_len += take
            off += take
        return len(b)

    def flush(self):
        if self.cur_fp is not None:
            self.cur_fp.flush()

    def close(self):
        if self.cur_fp is not None:
            self.cur_fp.close()
            chunks_meta.append({{"path": self.cur_path, "size": self.cur_len, "sha256": self.cur_h.hexdigest()}})
            self.cur_fp = None

sink = ChunkSink()
with open(src, "rb") as rfp:
    if use_gzip:
        gz = gzip.GzipFile(filename="", mode="wb", fileobj=sink, compresslevel=1)
        while True:
            blk = rfp.read(4 * 1024 * 1024)
            if not blk:
                break
            raw_h.update(blk)
            raw_size += len(blk)
            gz.write(blk)
        gz.close()
    else:
        while True:
            blk = rfp.read(4 * 1024 * 1024)
            if not blk:
                break
            raw_h.update(blk)
            raw_size += len(blk)
            sink.write(blk)
sink.close()

# Handle 0-byte edge case cleanly
if raw_size == 0 and not chunks_meta:
    p0 = f"{{xfer_dir}}/chunk_0000"
    open(p0, "wb").close()
    chunks_meta.append({{"path": p0, "size": 0, "sha256": hashlib.sha256(b"").hexdigest()}})

meta = {{
    "raw_size": raw_size,
    "raw_sha256": raw_h.hexdigest(),
    "gzipped": use_gzip,
    "chunks": chunks_meta,
}}
print("__XFER_DOWN_META__=" + json.dumps(meta))
"""
        prep_out = self._exec_remote_python_snippet(session_name, prep_code, timeout_sec=300)
        meta: Optional[Dict[str, Any]] = None
        for line in prep_out.splitlines():
            if line.startswith("__XFER_DOWN_META__="):
                meta = json.loads(line[len("__XFER_DOWN_META__=") :])
        if meta is None:
            raise RuntimeError(f"Failed to prepare remote download for {remote_path}:\n{prep_out[-800:]}")

        chunks = meta["chunks"]
        try:
            with tempfile.TemporaryDirectory(prefix="stage2_dl_") as tmp_d:
                local_chunks: List[Path] = []
                for i, cinfo in enumerate(chunks):
                    lchunk = Path(tmp_d) / f"chunk_{i:04d}"
                    for attempt in range(1, 4):
                        try:
                            self._run_colab_cli(
                                ["download", "-s", session_name, cinfo["path"], str(lchunk)],
                                timeout_sec=240,
                                check=True,
                            )
                            got_c_sha = sha256_file(lchunk)
                            if got_c_sha != cinfo["sha256"]:
                                raise RuntimeError(
                                    f"Chunk {i} SHA-256 mismatch ({got_c_sha} != {cinfo['sha256']})"
                                )
                            break
                        except Exception:
                            if attempt == 3:
                                raise
                            time.sleep(3 * attempt)
                    local_chunks.append(lchunk)
                    # Free remote chunk immediately
                    self._run_colab_cli(["rm", "-s", session_name, cinfo["path"]], timeout_sec=60, check=False)

                # Stream-reassemble (and decompress if gzipped) into local_dest
                raw_h = hashlib.sha256()
                if meta["gzipped"]:
                    concat_gz = Path(tmp_d) / "payload.gz"
                    with open(concat_gz, "wb") as wfp:
                        for lc in local_chunks:
                            with open(lc, "rb") as rfp:
                                shutil.copyfileobj(rfp, wfp, length=4 * 1024 * 1024)
                            lc.unlink(missing_ok=True)
                    with gzip.open(concat_gz, "rb") as gz_in, open(local_dest, "wb") as out_fp:
                        while True:
                            blk = gz_in.read(4 * 1024 * 1024)
                            if not blk:
                                break
                            raw_h.update(blk)
                            out_fp.write(blk)
                        out_fp.flush()
                        os.fsync(out_fp.fileno())
                else:
                    with open(local_dest, "wb") as out_fp:
                        for lc in local_chunks:
                            with open(lc, "rb") as rfp:
                                while True:
                                    blk = rfp.read(4 * 1024 * 1024)
                                    if not blk:
                                        break
                                    raw_h.update(blk)
                                    out_fp.write(blk)
                            lc.unlink(missing_ok=True)
                        out_fp.flush()
                        os.fsync(out_fp.fileno())

                if raw_h.hexdigest() != meta["raw_sha256"]:
                    local_dest.unlink(missing_ok=True)
                    raise RuntimeError(
                        f"End-to-end SHA-256 mismatch for {remote_path}: "
                        f"got {raw_h.hexdigest()}, expected {meta['raw_sha256']}"
                    )
                return str(meta["raw_sha256"])
        finally:
            self._exec_remote_python_snippet(
                session_name,
                f"import shutil; shutil.rmtree({remote_xfer_dir!r}, ignore_errors=True)",
                timeout_sec=60,
            )

    def ensure_colab_session(self) -> str:
        """Provision a fresh Colab L4 VM (if none active), upload bundle once, and assert onto.py SHA-256."""
        if self.session_name is not None:
            return self.session_name

        self.enforce_cu_budget("before_l4_provision")
        sname = f"stage2-l4-{int(time.time()) % 100000}"
        self.created_sessions.add(sname)
        self.log.info("Provisioning Colab %s session '%s' ...", self.args.gpu, sname)
        self._run_colab_cli(
            ["new", "-s", sname, "--gpu", self.args.gpu],
            timeout_sec=240,
            check=True,
        )
        self.session_name = sname

        bundle_path, _ = self.build_working_tree_bundle()
        try:
            self.chunked_upload(sname, bundle_path, "/content/stage2_bundle.tar.gz")
        finally:
            bundle_path.unlink(missing_ok=True)

        bootstrap_code = f"""
import hashlib, json, os, subprocess, sys, tarfile

work_dir = "/content/work"
os.makedirs(work_dir, exist_ok=True)
with tarfile.open("/content/stage2_bundle.tar.gz", "r:gz") as tf_tar:
    if hasattr(tarfile, "data_filter"):
        tf_tar.extractall(work_dir, filter="data")
    else:
        tf_tar.extractall(work_dir)
os.remove("/content/stage2_bundle.tar.gz")

for d in ["data", "results", "results_cafa5", "results_cafa5/supplementary", "metadata", "logs"]:
    os.makedirs(os.path.join(work_dir, d), exist_ok=True)

onto_p = os.path.join(work_dir, "anc2vec_repo", "anc2vec", "train", "onto.py")
onto_sha = hashlib.sha256(open(onto_p, "rb").read()).hexdigest()
if onto_sha != {EXPECTED_ONTO_SHA256!r}:
    raise RuntimeError(f"Remote onto.py SHA-256 mismatch: {{onto_sha}}")

gpu_q = subprocess.run(
    ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
    capture_output=True, text=True
)
df_q = subprocess.run(["df", "-h", "/content"], capture_output=True, text=True)

os.environ["TF_USE_LEGACY_KERAS"] = "1"
vers = {{"python": sys.version.split()[0], "TF_USE_LEGACY_KERAS": "1"}}
for mod in ["tensorflow", "keras", "tf_keras", "numpy", "pandas", "scipy", "sklearn", "h5py", "click"]:
    try:
        m = __import__(mod)
        vers[mod] = str(getattr(m, "__version__", "installed"))
    except Exception as exc:
        vers[mod] = f"missing ({{exc}})"

info = {{
    "session_name": {sname!r},
    "gpu_info": gpu_q.stdout.strip(),
    "nvidia_smi_rc": gpu_q.returncode,
    "disk_df_h": df_q.stdout.strip(),
    "onto_py_sha256": onto_sha,
    "onto_py_sha256_verified": True,
    "pickle_bridge_mode": "npz_f32_to_local_pandas_1.5.3",
    "h5_bridge_mode": "TF_USE_LEGACY_KERAS=1_plus_InputLayer_optional_strip",
    "versions": vers,
}}
print("__BOOTSTRAP_INFO__=" + json.dumps(info))
"""
        boot_out = self._exec_remote_python_snippet(sname, bootstrap_code, timeout_sec=240)
        boot_info: Optional[Dict[str, Any]] = None
        for line in boot_out.splitlines():
            if line.startswith("__BOOTSTRAP_INFO__="):
                boot_info = json.loads(line[len("__BOOTSTRAP_INFO__=") :])
        if boot_info is None:
            raise RuntimeError(f"Remote bootstrap verification failed:\n{boot_out[-1000:]}")

        if boot_info["nvidia_smi_rc"] != 0 or self.args.gpu.upper() not in boot_info["gpu_info"].upper():
            raise RuntimeError(
                f"Expected NVIDIA {self.args.gpu} GPU, got nvidia-smi output: {boot_info['gpu_info']!r}"
            )
        if boot_info["onto_py_sha256"] != EXPECTED_ONTO_SHA256:
            raise RuntimeError(f"Remote onto.py digest mismatch: {boot_info['onto_py_sha256']}")

        self.summary["remote_environment"] = boot_info
        self.save_progress()
        self.log.info(
            "Colab session '%s' READY: GPU=%s | TF=%s | tf_keras=%s | onto.py SHA-256 verified",
            sname,
            boot_info["gpu_info"],
            boot_info["versions"].get("tensorflow"),
            boot_info["versions"].get("tf_keras"),
        )
        return sname

    # ------------------------------------------------------------------
    # Remote Job Runner with Heartbeat, Timeout & Retry-Reconnect
    # ------------------------------------------------------------------
    def run_remote_command_once(
        self,
        session_name: str,
        command_str: str,
        job_log_path: Path,
        timeout_sec: int,
    ) -> None:
        """Execute `command_str` in a fresh `/content/work` child process on Colab L4."""
        argv = shlex.split(command_str)
        remote_runner_code = f"""
import os, queue, signal, subprocess, sys, threading, time

os.chdir("/content/work")
argv = {argv!r}
if argv and argv[0] in ("python", "python3"):
    argv[0] = sys.executable

env = os.environ.copy()
env["PYTHONDONTWRITEBYTECODE"] = "1"
env["PYTHONUNBUFFERED"] = "1"
env["TF_CPP_MIN_LOG_LEVEL"] = "1"
env["TF_USE_LEGACY_KERAS"] = "1"

t0 = time.time()
timeout_s = {int(timeout_sec)}
proc = subprocess.Popen(
    argv,
    cwd="/content/work",
    env=env,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
    start_new_session=True,
)

q = queue.Queue()
def _reader():
    try:
        for line in proc.stdout:
            q.put(line)
    finally:
        q.put(None)

thr = threading.Thread(target=_reader, daemon=True)
thr.start()

last_heartbeat = time.time()
eof = False
timed_out = False
while not eof:
    elapsed = time.time() - t0
    if elapsed > timeout_s:
        timed_out = True
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            proc.kill()
        break
    try:
        item = q.get(timeout=5.0)
        if item is None:
            eof = True
        else:
            sys.stdout.write(item)
            sys.stdout.flush()
            last_heartbeat = time.time()
    except queue.Empty:
        if time.time() - last_heartbeat >= 20.0:
            print(f"[stage2-heartbeat] job running elapsed={{int(elapsed)}}s", flush=True)
            last_heartbeat = time.time()

rc = proc.wait()
if timed_out:
    print(f"__STAGE2_REMOTE_TIMEOUT__={{timeout_s}}", flush=True)
    print("__STAGE2_REMOTE_EXIT_CODE__=124", flush=True)
else:
    print(f"__STAGE2_REMOTE_EXIT_CODE__={{rc}}", flush=True)
"""
        job_log_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", prefix="stage2_job_", delete=False, encoding="utf-8"
        ) as tf_py:
            tf_py.write(remote_runner_code)
            runner_path = Path(tf_py.name)

        remote_rc: Optional[int] = None
        proc: Optional[subprocess.Popen] = None
        try:
            cmd = [
                str(self.colab_bin),
                "--auth=adc",
                "exec",
                "-s",
                session_name,
                "--timeout",
                "0",
                "-f",
                str(runner_path),
            ]
            with open(job_log_path, "a", encoding="utf-8") as log_fp:
                log_fp.write(
                    f"\n=== [{utc_now_iso()}] START session={session_name} cmd={command_str} ===\n"
                )
                log_fp.flush()
                proc = subprocess.Popen(
                    cmd,
                    cwd=self.repo_root,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                t0 = time.time()
                hard_outer_limit = timeout_sec + 180
                assert proc.stdout is not None
                for line in proc.stdout:
                    log_fp.write(line)
                    log_fp.flush()
                    m_rc = re.search(r"__STAGE2_REMOTE_EXIT_CODE__=(-?\d+)", line)
                    if m_rc:
                        remote_rc = int(m_rc.group(1))
                    if time.time() - t0 > hard_outer_limit:
                        proc.kill()
                        raise TimeoutError(
                            f"Outer colab exec exceeded {hard_outer_limit}s for: {command_str}"
                        )
                cli_rc = proc.wait(timeout=30)
                log_fp.write(
                    f"=== [{utc_now_iso()}] END cli_rc={cli_rc} remote_rc={remote_rc} ===\n"
                )
                log_fp.flush()

            if cli_rc != 0 or remote_rc != 0:
                raise RuntimeError(
                    f"Remote command failed (cli_rc={cli_rc}, remote_rc={remote_rc}): {command_str} "
                    f"(see {job_log_path})"
                )
        except BaseException:
            if proc is not None and proc.poll() is None:
                try:
                    proc.kill()
                    proc.wait(timeout=10)
                except Exception:
                    pass
            raise
        finally:
            runner_path.unlink(missing_ok=True)

    # ------------------------------------------------------------------
    # Step 0: Strict 2-Relation Anc2Vec Training & Controls
    # ------------------------------------------------------------------
    def execute_step0(self) -> None:
        step_cfg = self.manifest["execution_plan"][0]
        step_rec = self.summary["steps"]["step_0_clean_2rel_anc2vec"]

        if self.validate_step0_outputs():
            self.log.info("[Step 0] All 4 clean 2-relation Anc2Vec outputs exist and pass validation — SKIPPING.")
            step_rec.update(
                {
                    "status": "SKIPPED_RESUMED",
                    "outputs_sha256": {
                        rel: sha256_file(self.repo_root / rel) for rel in step_cfg["expected_outputs"]
                    },
                }
            )
            self.save_progress()
            return

        t0 = time.time()
        max_attempts = 1 + self.args.max_retries_per_job
        last_err: Optional[Exception] = None

        for attempt in range(1, max_attempts + 1):
            attempt_t0 = time.time()
            try:
                self.enforce_cu_budget(f"step0_attempt_{attempt}")
                sname = self.ensure_colab_session()
                job_log = self.logs_dir / "stage2_step0_anc2vec.log"
                per_cmd_timeout = max(300, self.args.step0_timeout_sec)

                for idx, cmd_str in enumerate(step_cfg["commands"], start=1):
                    elapsed = time.time() - attempt_t0
                    rem_timeout = max(120, int(self.args.step0_timeout_sec - elapsed))
                    self.log.info("[Step 0 | %d/%d | attempt %d] %s", idx, len(step_cfg["commands"]), attempt, cmd_str)
                    self.run_remote_command_once(
                        sname, cmd_str, job_log, timeout_sec=min(per_cmd_timeout, rem_timeout)
                    )

                # Download all 4 outputs to local `.part` staging, validate, and commit atomically
                self.staging_dir.mkdir(parents=True, exist_ok=True)
                staged_map: Dict[str, Path] = {}
                for rel in step_cfg["expected_outputs"]:
                    part_p = self.staging_dir / (os.path.basename(rel) + ".part")
                    self.chunked_download(sname, f"/content/work/{rel}", part_p, compress=False)
                    staged_map[rel] = part_p

                if not self.validate_step0_outputs(paths_override=staged_map):
                    raise RuntimeError("Downloaded Step 0 `.npz` artifacts failed local shape/NaN/2-rel validation!")

                for rel, part_p in staged_map.items():
                    os.replace(part_p, self.repo_root / rel)

                step_rec.update(
                    {
                        "status": "COMPLETED",
                        "attempts": attempt,
                        "wall_time_sec": round(time.time() - t0, 2),
                        "outputs_sha256": {
                            rel: sha256_file(self.repo_root / rel) for rel in step_cfg["expected_outputs"]
                        },
                    }
                )
                self.save_progress()
                self.log.info("[Step 0] COMPLETED in %.1fs (kept aligned .npz files on L4 VM).", time.time() - t0)
                return
            except OrchestratorHalt:
                raise
            except Exception as exc:
                last_err = exc
                self.log.error("[Step 0] Attempt %d/%d failed: %s", attempt, max_attempts, exc)
                if attempt < max_attempts:
                    self.teardown_colab_sessions(reason=f"step0_retry_{attempt}")

        step_rec.update({"status": "FAILED", "error": str(last_err)})
        self.save_progress()
        raise OrchestratorHalt(f"Step 0 failed after {max_attempts} attempts: {last_err}")

    # ------------------------------------------------------------------
    # Step 1: Blind Validation Sweep & End-to-End Pilot
    # ------------------------------------------------------------------
    def execute_step1(self) -> Tuple[float, float]:
        step_cfg = self.manifest["execution_plan"][1]
        step_rec = self.summary["steps"]["step_1_blind_validation_hyperparameter_selection"]
        sweep_cmd, pilot_cmd_tpl = step_cfg["commands"][0], step_cfg["commands"][1]

        # --- Step 1a: Frozen-feature blind validation sweep ---
        selected = self.validate_step1_sweep()
        if selected is not None:
            sel_gamma, sel_lambda = selected
            self.log.info(
                "[Step 1a] Valid sweep outputs already exist locally (gamma=%.4g, lap_lambda=%.4g) — SKIPPING.",
                sel_gamma,
                sel_lambda,
            )
            step_rec["sweep"] = {
                "status": "SKIPPED_RESUMED",
                "selected_gamma": sel_gamma,
                "selected_lap_lambda": sel_lambda,
            }
        else:
            t0 = time.time()
            max_attempts = 1 + self.args.max_retries_per_job
            last_err: Optional[Exception] = None
            sel_gamma, sel_lambda = float("nan"), float("nan")

            for attempt in range(1, max_attempts + 1):
                try:
                    self.enforce_cu_budget(f"step1_sweep_attempt_{attempt}")
                    sname = self.ensure_colab_session()
                    job_log = self.logs_dir / "stage2_step1_sweep.log"
                    self.log.info("[Step 1a | attempt %d] %s", attempt, sweep_cmd)
                    self.run_remote_command_once(
                        sname, sweep_cmd, job_log, timeout_sec=self.args.step1_timeout_sec
                    )

                    self.staging_dir.mkdir(parents=True, exist_ok=True)
                    csv_part = self.staging_dir / "stage1_blind_val_sweep.csv.part"
                    json_part = self.staging_dir / "stage1_blind_val_sweep.json.part"
                    self.chunked_download(
                        sname, "/content/work/results_cafa5/stage1_blind_val_sweep.csv", csv_part, compress=False
                    )
                    self.chunked_download(
                        sname, "/content/work/results_cafa5/stage1_blind_val_sweep.json", json_part, compress=False
                    )

                    parsed = self.validate_step1_sweep(csv_path=csv_part, json_path=json_part)
                    if parsed is None:
                        raise RuntimeError("Stage 1 sweep JSON missing valid finite (selected_gamma, selected_lap_lambda)!")
                    sel_gamma, sel_lambda = parsed

                    (self.repo_root / "results_cafa5").mkdir(parents=True, exist_ok=True)
                    os.replace(csv_part, self.repo_root / "results_cafa5" / "stage1_blind_val_sweep.csv")
                    os.replace(json_part, self.repo_root / "results_cafa5" / "stage1_blind_val_sweep.json")

                    # Clean remote frozen feature cache after sweep finishes
                    self._exec_remote_python_snippet(
                        sname,
                        "import os; p='/content/work/data/stage1_frozen_cache_10k.npz'; os.path.exists(p) and os.remove(p)",
                        timeout_sec=60,
                    )
                    step_rec["sweep"] = {
                        "status": "COMPLETED",
                        "attempts": attempt,
                        "wall_time_sec": round(time.time() - t0, 2),
                        "selected_gamma": sel_gamma,
                        "selected_lap_lambda": sel_lambda,
                    }
                    last_err = None
                    break
                except OrchestratorHalt:
                    raise
                except Exception as exc:
                    last_err = exc
                    self.log.error("[Step 1a] Attempt %d/%d failed: %s", attempt, max_attempts, exc)
                    if attempt < max_attempts:
                        self.teardown_colab_sessions(reason=f"step1_sweep_retry_{attempt}")

            if last_err is not None:
                step_rec["sweep"] = {"status": "FAILED", "error": str(last_err)}
                self.save_progress()
                raise OrchestratorHalt(f"Step 1a blind sweep failed after {max_attempts} attempts: {last_err}")

        # Record hyperparameter provenance & canonical *_lap50_prior tag alias note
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
        self.summary["hyperparameter_selection"] = {
            "selected_gamma": sel_gamma,
            "selected_lap_lambda": sel_lambda,
            "canonical_tag_alias_note": alias_note,
        }
        self.save_progress()

        # --- Step 1b: 10% end-to-end validation pilot ---
        if self.validate_step1_pilot(sel_gamma, sel_lambda):
            self.log.info("[Step 1b] Valid pilot outputs already exist locally — SKIPPING.")
            step_rec["pilot"] = {"status": "SKIPPED_RESUMED"}
            self.save_progress()
            return sel_gamma, sel_lambda

        pilot_cmd = pilot_cmd_tpl.replace("${SELECTED_GAMMA}", f"{sel_gamma:g}").replace(
            "${SELECTED_LAP_LAMBDA}", f"{sel_lambda:g}"
        )
        t0 = time.time()
        max_attempts = 1 + self.args.max_retries_per_job
        last_err = None

        for attempt in range(1, max_attempts + 1):
            try:
                self.enforce_cu_budget(f"step1_pilot_attempt_{attempt}")
                sname = self.ensure_colab_session()
                job_log = self.logs_dir / "stage2_step1_pilot.log"
                self.log.info("[Step 1b | attempt %d] %s", attempt, pilot_cmd)
                self.run_remote_command_once(
                    sname, pilot_cmd, job_log, timeout_sec=self.args.step1_timeout_sec
                )

                self.staging_dir.mkdir(parents=True, exist_ok=True)
                csv_part = self.staging_dir / "stage2_blind_val_pilot.csv.part"
                json_part = self.staging_dir / "stage2_blind_val_pilot.json.part"
                self.chunked_download(
                    sname, "/content/work/results_cafa5/stage2_blind_val_pilot.csv", csv_part, compress=False
                )
                self.chunked_download(
                    sname, "/content/work/results_cafa5/stage2_blind_val_pilot.json", json_part, compress=False
                )

                if not self.validate_step1_pilot(sel_gamma, sel_lambda, csv_path=csv_part, json_path=json_part):
                    raise RuntimeError("Stage 2 pilot outputs failed local JSON/CSV validation!")

                (self.repo_root / "results_cafa5").mkdir(parents=True, exist_ok=True)
                os.replace(csv_part, self.repo_root / "results_cafa5" / "stage2_blind_val_pilot.csv")
                os.replace(json_part, self.repo_root / "results_cafa5" / "stage2_blind_val_pilot.json")

                step_rec["pilot"] = {
                    "status": "COMPLETED",
                    "attempts": attempt,
                    "wall_time_sec": round(time.time() - t0, 2),
                }
                self.save_progress()
                return sel_gamma, sel_lambda
            except OrchestratorHalt:
                raise
            except Exception as exc:
                last_err = exc
                self.log.error("[Step 1b] Attempt %d/%d failed: %s", attempt, max_attempts, exc)
                if attempt < max_attempts:
                    self.teardown_colab_sessions(reason=f"step1_pilot_retry_{attempt}")

        step_rec["pilot"] = {"status": "FAILED", "error": str(last_err)}
        self.save_progress()
        raise OrchestratorHalt(f"Step 1b blind pilot failed after {max_attempts} attempts: {last_err}")

    # ------------------------------------------------------------------
    # Step 2: Uniform L4 Clean-Room Training (Models 1-11) + Bridge + Cleanup
    # ------------------------------------------------------------------
    def _download_and_reconstruct_model_outputs(
        self,
        session_name: str,
        canonical_tag: str,
        h5_rel: str,
        test_pkl_rel: str,
        valid_pkl_rel: str,
        csv_rel: str,
    ) -> Dict[str, Any]:
        """Convert Colab `.pkl` predictions to portable `.npz`, transfer all 4 files, validate & commit."""
        import numpy as np

        remote_bridge_test = f"/content/work/data/_bridge_test_{canonical_tag}.npz"
        remote_bridge_valid = f"/content/work/data/_bridge_valid_{canonical_tag}.npz"

        bridge_code = f"""
import hashlib, json, os
import numpy as np
import pandas as pd

os.chdir("/content/work")
for req in [{h5_rel!r}, {test_pkl_rel!r}, {valid_pkl_rel!r}, {csv_rel!r}]:
    if not os.path.isfile(req) or os.path.getsize(req) == 0:
        raise FileNotFoundError(f"Missing or empty remote training artifact: {{req}}")

te_df = pd.read_pickle({test_pkl_rel!r})
P_te = np.vstack(te_df["preds"].values).astype(np.float32)
Y_te = np.vstack(te_df["labels"].values).astype(np.int32)
assert P_te.shape == ({EXPECTED_N_TEST}, {EXPECTED_N_TERMS}), f"Bad test preds shape: {{P_te.shape}}"
assert Y_te.shape == ({EXPECTED_N_TEST}, {EXPECTED_N_TERMS}), f"Bad test labels shape: {{Y_te.shape}}"
assert np.isfinite(P_te).all(), "NaN/Inf in remote test predictions!"
te_prots = [str(x) for x in te_df["proteins"].tolist()]
np.savez_compressed(
    {remote_bridge_test!r},
    preds_f32=P_te,
    labels_i32=Y_te,
    proteins_json=np.array(json.dumps(te_prots)),
    preds_sha256=np.array(hashlib.sha256(P_te.tobytes()).hexdigest()),
    labels_sha256=np.array(hashlib.sha256(Y_te.tobytes()).hexdigest()),
)
del te_df, P_te, Y_te

va_df = pd.read_pickle({valid_pkl_rel!r})
P_va = np.vstack(va_df["preds"].values).astype(np.float32)
assert P_va.shape == ({EXPECTED_N_VALID}, {EXPECTED_N_TERMS}), f"Bad valid preds shape: {{P_va.shape}}"
assert np.isfinite(P_va).all(), "NaN/Inf in remote valid predictions!"
va_prots = [str(x) for x in va_df["proteins"].tolist()]
np.savez_compressed(
    {remote_bridge_valid!r},
    preds_f32=P_va,
    proteins_json=np.array(json.dumps(va_prots)),
    preds_sha256=np.array(hashlib.sha256(P_va.tobytes()).hexdigest()),
)
del va_df, P_va
print("__BRIDGE_PACK_OK__")
"""
        pack_out = self._exec_remote_python_snippet(session_name, bridge_code, timeout_sec=300)
        if "__BRIDGE_PACK_OK__" not in pack_out:
            raise RuntimeError(f"Remote .npz bridge packaging failed for {canonical_tag}:\n{pack_out[-800:]}")

        self.staging_dir.mkdir(parents=True, exist_ok=True)
        csv_part = self.staging_dir / f"training_{canonical_tag}.csv.part"
        bridge_te_local = self.staging_dir / f"_bridge_test_{canonical_tag}.npz.part"
        bridge_va_local = self.staging_dir / f"_bridge_valid_{canonical_tag}.npz.part"
        test_pkl_part = self.staging_dir / f"predictions_{canonical_tag}.pkl.part"
        valid_pkl_part = self.staging_dir / f"valid_predictions_{canonical_tag}.pkl.part"
        h5_part = self.staging_dir / f"model_{canonical_tag}.h5.part"

        try:
            # 1. Training CSV
            self.chunked_download(session_name, f"/content/work/{csv_rel}", csv_part, compress=False)

            # 2. Portable .npz bridges -> local pandas 1.5.3 DataFrames
            self.chunked_download(session_name, remote_bridge_test, bridge_te_local, compress=False)
            with open(bridge_te_local, "rb") as fp:
                zte = np.load(fp, allow_pickle=False)
                P_te = zte["preds_f32"].astype(np.float32)
                Y_te = zte["labels_i32"].astype(np.int32)
                te_prots = json.loads(str(zte["proteins_json"].item()))
                exp_te_sha = str(zte["preds_sha256"].item())
                exp_yl_sha = str(zte["labels_sha256"].item())
            bridge_te_local.unlink(missing_ok=True)

            if hashlib.sha256(P_te.tobytes()).hexdigest() != exp_te_sha:
                raise RuntimeError(f"Test predictions float32 digest mismatch for {canonical_tag}")
            if hashlib.sha256(Y_te.tobytes()).hexdigest() != exp_yl_sha:
                raise RuntimeError(f"Test labels int32 digest mismatch for {canonical_tag}")
            out_te_df = self._base_test_df().copy()
            if [str(x) for x in out_te_df["proteins"].tolist()] != te_prots:
                raise RuntimeError(f"Test protein ordering mismatch for {canonical_tag}")
            out_te_df["labels"] = list(Y_te)
            out_te_df["preds"] = list(P_te)
            out_te_df.to_pickle(test_pkl_part)
            del out_te_df, P_te, Y_te

            self.chunked_download(session_name, remote_bridge_valid, bridge_va_local, compress=False)
            with open(bridge_va_local, "rb") as fp:
                zva = np.load(fp, allow_pickle=False)
                P_va = zva["preds_f32"].astype(np.float32)
                va_prots = json.loads(str(zva["proteins_json"].item()))
                exp_va_sha = str(zva["preds_sha256"].item())
            bridge_va_local.unlink(missing_ok=True)

            if hashlib.sha256(P_va.tobytes()).hexdigest() != exp_va_sha:
                raise RuntimeError(f"Valid predictions float32 digest mismatch for {canonical_tag}")
            out_va_df = self._base_valid_df().copy()
            if [str(x) for x in out_va_df["proteins"].tolist()] != va_prots:
                raise RuntimeError(f"Validation protein ordering mismatch for {canonical_tag}")
            out_va_df["preds"] = list(P_va)
            out_va_df.to_pickle(valid_pkl_part)
            del out_va_df, P_va

            # 3. Model HDF5 checkpoint (gzip-chunked + InputLayer config normalized for TF 2.15.1)
            self.chunked_download(session_name, f"/content/work/{h5_rel}", h5_part, compress=True)
            normalize_legacy_keras_h5_for_tf215(h5_part)

            # 4. Validate all 4 staged artifacts locally before atomic commit
            metrics = self.validate_model_artifacts(h5_part, test_pkl_part, valid_pkl_part, csv_part)
            if metrics is None:
                raise RuntimeError(f"Staged model artifacts failed local integrity check for {canonical_tag}")

            os.replace(h5_part, self.repo_root / h5_rel)
            os.replace(test_pkl_part, self.repo_root / test_pkl_rel)
            os.replace(valid_pkl_part, self.repo_root / valid_pkl_rel)
            os.replace(csv_part, self.repo_root / csv_rel)

            # 5. Immediate remote disk cleanup of heavy model .h5/.pkl/.npz files
            cleanup_code = f"""
import os
for p in [
    "/content/work/" + {h5_rel!r},
    "/content/work/" + {test_pkl_rel!r},
    "/content/work/" + {valid_pkl_rel!r},
    {remote_bridge_test!r},
    {remote_bridge_valid!r},
]:
    if os.path.exists(p):
        os.remove(p)
print("__REMOTE_MODEL_CLEANUP_OK__")
"""
            clean_out = self._exec_remote_python_snippet(session_name, cleanup_code, timeout_sec=90)
            metrics["remote_cleanup_done"] = "__REMOTE_MODEL_CLEANUP_OK__" in clean_out
            return metrics
        finally:
            for tmp_p in [bridge_te_local, bridge_va_local]:
                tmp_p.unlink(missing_ok=True)

    def execute_step2(self, selected_gamma: float, selected_lap_lambda: float) -> None:
        models_plan = self.manifest["execution_plan"][2]["models"]
        models_rec = self.summary["steps"]["step_2_uniform_l4_cleanroom_training"]
        consecutive_failures = 0
        any_model_failed = False

        for m in models_plan:
            order = int(m["order"])
            rec = models_rec[str(order)]
            canonical_tag = self._canonical_tag_for_model(m)
            h5_rel, test_pkl_rel, valid_pkl_rel, csv_rel = m["resume_check_files"]

            existing = self.validate_model_artifacts(
                self.repo_root / h5_rel,
                self.repo_root / test_pkl_rel,
                self.repo_root / valid_pkl_rel,
                self.repo_root / csv_rel,
            )
            uses_semlap = "${SELECTED_GAMMA}" in m["command"] or "${SELECTED_LAP_LAMBDA}" in m["command"]
            rec["gamma_used"] = selected_gamma if uses_semlap else None
            rec["lap_lambda_used"] = selected_lap_lambda if uses_semlap else None

            if existing is not None:
                self.log.info(
                    "[Step 2 | Model %d/11 '%s' (%s)] All 4 artifacts exist & pass integrity check (best_val_loss=%.5f @ ep %d) — SKIPPING.",
                    order,
                    m["display_name"],
                    canonical_tag,
                    existing["best_val_loss"],
                    existing["best_val_epoch"],
                )
                rec.update(existing)
                rec["status"] = "SKIPPED_RESUMED"
                self.save_progress()
                continue

            resolved_cmd = m["command"].replace("${SELECTED_GAMMA}", f"{selected_gamma:g}").replace(
                "${SELECTED_LAP_LAMBDA}", f"{selected_lap_lambda:g}"
            )
            max_attempts = 1 + self.args.max_retries_per_job
            t0 = time.time()
            last_err: Optional[Exception] = None
            succeeded = False

            for attempt in range(1, max_attempts + 1):
                rec["attempts"] = attempt
                try:
                    self.enforce_cu_budget(f"step2_model{order}_{canonical_tag}_attempt{attempt}")
                    sname = self.ensure_colab_session()
                    job_log = self.logs_dir / f"stage2_{canonical_tag}.log"
                    self.log.info(
                        "[Step 2 | Model %d/11 '%s' (%s) | attempt %d/%d] %s",
                        order,
                        m["display_name"],
                        canonical_tag,
                        attempt,
                        max_attempts,
                        resolved_cmd,
                    )
                    self.run_remote_command_once(
                        sname,
                        resolved_cmd,
                        job_log,
                        timeout_sec=self.args.per_model_timeout_sec,
                    )
                    metrics = self._download_and_reconstruct_model_outputs(
                        sname,
                        canonical_tag,
                        h5_rel,
                        test_pkl_rel,
                        valid_pkl_rel,
                        csv_rel,
                    )
                    rec.update(metrics)
                    rec["status"] = "COMPLETED"
                    rec["wall_time_sec"] = round(time.time() - t0, 2)
                    self.save_progress()
                    self.log.info(
                        "[Step 2 | Model %d/11 '%s'] COMPLETED in %.1fs (best_val_loss=%.5f @ ep %d, remote_cleanup=%s).",
                        order,
                        m["display_name"],
                        rec["wall_time_sec"],
                        rec["best_val_loss"],
                        rec["best_val_epoch"],
                        rec["remote_cleanup_done"],
                    )
                    consecutive_failures = 0
                    succeeded = True
                    break
                except OrchestratorHalt:
                    raise
                except Exception as exc:
                    last_err = exc
                    self.log.error(
                        "[Step 2 | Model %d/11 '%s'] Attempt %d/%d failed: %s",
                        order,
                        m["display_name"],
                        attempt,
                        max_attempts,
                        exc,
                    )
                    if attempt < max_attempts:
                        self.teardown_colab_sessions(reason=f"model{order}_retry_{attempt}")

            if not succeeded:
                any_model_failed = True
                consecutive_failures += 1
                rec["status"] = "FAILED"
                rec["wall_time_sec"] = round(time.time() - t0, 2)
                rec["error"] = str(last_err)
                self.save_progress()
                if consecutive_failures >= self.args.max_consecutive_failures:
                    raise OrchestratorHalt(
                        f"Reached --max-consecutive-failures ({consecutive_failures}) at Model {order} "
                        f"({canonical_tag}): {last_err}"
                    )

        if any_model_failed:
            raise OrchestratorHalt(
                "One or more Step 2 models failed; halting cleanly before Step 3 evaluation."
            )

    # ------------------------------------------------------------------
    # Step 3: Strictly Local CPU Evaluation & Dynamic Figures
    # ------------------------------------------------------------------
    def execute_step3_local(self) -> None:
        step_cfg = self.manifest["execution_plan"][3]
        step_rec = self.summary["steps"]["step_3_cleanroom_alpha_tuning_and_evaluation"]

        # Assert 0 active Colab sessions BEFORE starting Step 3
        active_sessions, raw_sessions = self.list_active_sessions(retries=3)
        if active_sessions or "No active sessions found" not in raw_sessions:
            raise OrchestratorHalt(
                f"Refusing to start Step 3 while Colab sessions remain active: {active_sessions}"
            )
        step_rec["l4_teardown_verified_before_step3"] = True
        self.save_progress()

        for d in [
            "results",
            "results_cafa5",
            "results_cafa5/supplementary",
            "metadata",
            "thesis_paper/figures",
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

        local_env = os.environ.copy()
        conda_bin = str(self.conda_python.parent)
        local_env["PATH"] = conda_bin + os.pathsep + local_env.get("PATH", "")
        local_env["CONDA_DEFAULT_ENV"] = self.manifest["target_environment"]["local_conda_env"]
        local_env["CONDA_PREFIX"] = str(self.conda_prefix)
        local_env["PYTHONDONTWRITEBYTECODE"] = "1"
        local_env["CUDA_VISIBLE_DEVICES"] = ""
        local_env["TF_CPP_MIN_LOG_LEVEL"] = "1"

        step3_log = self.logs_dir / "stage2_step3_local_eval.log"
        cmd_records: List[Dict[str, Any]] = []
        step_rec["commands"] = cmd_records

        for idx, cmd_str in enumerate(step_cfg["commands"], start=1):
            t0 = time.time()
            self.log.info("[Step 3 Local CPU | %d/%d] %s", idx, len(step_cfg["commands"]), cmd_str)
            with open(step3_log, "a", encoding="utf-8") as lfp:
                lfp.write(f"\n=== [{utc_now_iso()}] STEP 3 ({idx}/{len(step_cfg['commands'])}): {cmd_str} ===\n")
                lfp.flush()
                res = subprocess.run(
                    ["bash", "-c", f"set -Eeuo pipefail; {cmd_str}"],
                    cwd=self.repo_root,
                    env=local_env,
                    stdin=subprocess.DEVNULL,
                    stdout=lfp,
                    stderr=subprocess.STDOUT,
                    timeout=self.args.step3_timeout_sec,
                )
            dur = round(time.time() - t0, 2)
            rec_item = {
                "index": idx,
                "command": cmd_str,
                "exit_code": int(res.returncode),
                "wall_time_sec": dur,
            }
            cmd_records.append(rec_item)
            self.save_progress()
            if res.returncode != 0:
                step_rec["status"] = "FAILED"
                self.save_progress()
                raise OrchestratorHalt(
                    f"Step 3 local evaluation command #{idx} exited with code {res.returncode} "
                    f"(see {step3_log}): {cmd_str}"
                )
            self.log.info("[Step 3 Local CPU | %d/%d] OK in %.1fs", idx, len(step_cfg["commands"]), dur)

        step_rec["status"] = "COMPLETED"
        self.save_progress()

    # ------------------------------------------------------------------
    # Markdown Execution Report Renderer
    # ------------------------------------------------------------------
    def render_execution_report(self) -> None:
        if self.args.dry_run:
            return
        cu = self.summary["compute_units"]
        hp = self.summary["hyperparameter_selection"]
        rem = self.summary.get("remote_environment", {})
        rem_vers = rem.get("versions", {})

        lines = [
            "# Stage 2 Clean-Room Overnight Execution Report",
            "",
            f"- **Execution Status:** **`{self.summary['status']}`**",
            f"- **Halt Reason:** `{self.summary['halt_reason'] or 'None (clean completion)'}`",
            f"- **Git Branch / Commit:** `{self.summary['git_branch']}` @ `{self.summary['git_commit']}`",
            f"- **Started (UTC):** `{self.summary['started_at_utc']}`",
            f"- **Finished (UTC):** `{self.summary['finished_at_utc']}`",
            f"- **Total Wall-Clock Time:** `{self.summary['total_wall_time_sec']:.1f} s` (`{self.summary['total_wall_time_sec'] / 3600.0:.2f} hr`)",
            f"- **Colab L4 GPU Provenance:** `{rem.get('gpu_info', 'N/A (no remote session launched)')}`",
            f"- **Remote Software Stack:** Python `{rem_vers.get('python', 'N/A')}`, TensorFlow `{rem_vers.get('tensorflow', 'N/A')}`, `tf_keras` `{rem_vers.get('tf_keras', 'N/A')}` (`TF_USE_LEGACY_KERAS=1`), NumPy `{rem_vers.get('numpy', 'N/A')}`, Pandas `{rem_vers.get('pandas', 'N/A')}`",
            f"- **Compute Units:** Start `{cu.get('initial_balance_cu')}` CU -> End `{cu.get('ending_balance_cu')}` CU (**Spent: `{cu.get('spent_cu', 0.0):.2f}` CU**, ceiling `{cu.get('max_spent_cu_limit')} CU`, floor `{cu.get('min_balance_cu_limit')} CU`)",
            f"- **Post-Run `0` Active Colab Sessions Verified:** **`{cu.get('final_active_sessions_verified_zero')}`**",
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
            "## 2. Step 2 Uniform L4 Clean-Room Training Summary",
            "",
            "| # | Model | Canonical Tag | Status | Attempts | Wall (s) | Epochs | Best Ep | Best Val Loss |",
            "| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        m_map = self.summary["steps"]["step_2_uniform_l4_cleanroom_training"]
        for k in sorted(m_map.keys(), key=lambda x: int(x)):
            r = m_map[k]
            lines.append(
                f"| {r['order']} | {r['display_name']} | `{r['canonical_file_tag']}` | `{r['status']}` | "
                f"{r.get('attempts', 0)} | {r.get('wall_time_sec', 0.0):.1f} | "
                f"{r.get('epochs_ran') or '-'} | {r.get('best_val_epoch') or '-'} | "
                f"{r.get('best_val_loss') if r.get('best_val_loss') is not None else '-'} |"
            )

        lines.extend(["", "---", "", "## 3. Step 3 Local CPU Evaluation & Headline Metrics Preview", ""])
        s3 = self.summary["steps"]["step_3_cleanroom_alpha_tuning_and_evaluation"]
        lines.append(
            f"- **Step 3 Status:** `{s3.get('status')}` (L4 teardown verified before Step 3: `{s3.get('l4_teardown_verified_before_step3')}`)"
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
                keep = [c for c in ["MF_wFmax", "MF_Fmax", "BP_wFmax", "BP_Fmax", "CC_wFmax", "CC_Fmax", "MF_AUPR", "BP_AUPR", "CC_AUPR"] if c in cdf.columns]
                lines.extend(["", "### Protein-Centric Headline Preview (`results_cafa5/comparison.csv`)", "", "```text", cdf[keep].to_string(), "```"])
            except Exception as exc:
                lines.append(f"- Could not render `comparison.csv` preview: `{exc}`")

        auc_csv = self.repo_root / "results_cafa5" / "class_auc_comparison.csv"
        if auc_csv.is_file():
            try:
                import pandas as pd

                adf = pd.read_csv(auc_csv)
                lines.extend(["", "### Class-Centric Headline Preview (`results_cafa5/class_auc_comparison.csv`)", "", "```text", adf.to_string(index=False), "```"])
            except Exception as exc:
                lines.append(f"- Could not render `class_auc_comparison.csv` preview: `{exc}`")

        lines.extend(["", "---", "", "## 4. Key Artifact SHA-256 Checksums", ""])
        for rel, digest in sorted(self.summary.get("key_artifact_sha256", {}).items()):
            lines.append(f"- `{rel}`: `{digest}`")
        lines.append("")

        atomic_write_text(self.report_md_path, "\n".join(lines))

    # ------------------------------------------------------------------
    # Dry-Run & Main Orchestration Entrypoint
    # ------------------------------------------------------------------
    def run_dry_run(self) -> int:
        self.log.info("=== STAGE 2 OVERNIGHT ORCHESTRATOR DRY-RUN (0 GPU SESSIONS) ===")
        prereq = self.verify_local_prerequisites()
        self.log.info("Local prerequisites PASSED: %s", json.dumps(prereq))

        try:
            sessions, _ = self.list_active_sessions(retries=1)
            bal, rate, act = self.query_usage_cu("dry_run_check")
            self.log.info(
                "Colab ADC check PASSED: active_sessions=%d | balance=%.2f CU | usage_rate=%.2f/hr",
                len(sessions),
                bal,
                rate,
            )
        except Exception as exc:
            self.log.warning("Colab read-only status check skipped/unavailable in dry-run: %s", exc)

        s0_skip = self.validate_step0_outputs()
        s1_sweep = self.validate_step1_sweep()
        s1_pilot = (
            self.validate_step1_pilot(s1_sweep[0], s1_sweep[1]) if s1_sweep is not None else False
        )

        plan_report = {
            "mode": "DRY_RUN",
            "gpu_sessions_created": 0,
            "manifest": str(self.manifest_path),
            "conda_python": str(self.conda_python),
            "colab_bin": str(self.colab_bin),
            "target_gpu": self.args.gpu,
            "guardrails": self.summary["guardrails"],
            "step_0_clean_2rel_anc2vec": {
                "would_skip": s0_skip,
                "commands": self.manifest["execution_plan"][0]["commands"],
            },
            "step_1_blind_validation": {
                "sweep_would_skip": s1_sweep is not None,
                "cached_selection": s1_sweep,
                "pilot_would_skip": s1_pilot,
                "commands": self.manifest["execution_plan"][1]["commands"],
            },
            "step_2_models": [],
            "mandatory_teardown_before_step_3": True,
            "step_3_local_cpu_commands": self.manifest["execution_plan"][3]["commands"],
        }

        for m in self.manifest["execution_plan"][2]["models"]:
            h5_rel, te_rel, va_rel, csv_rel = m["resume_check_files"]
            valid_m = self.validate_model_artifacts(
                self.repo_root / h5_rel,
                self.repo_root / te_rel,
                self.repo_root / va_rel,
                self.repo_root / csv_rel,
            )
            plan_report["step_2_models"].append(
                {
                    "order": m["order"],
                    "display_name": m["display_name"],
                    "canonical_file_tag": self._canonical_tag_for_model(m),
                    "would_skip": valid_m is not None,
                    "command": m["command"],
                }
            )

        print(json.dumps(plan_report, indent=2))
        self.log.info("DRY-RUN COMPLETE (exit code 0, 0 Colab sessions created).")
        return 0

    def run(self) -> int:
        if self.args.dry_run:
            return self.run_dry_run()

        self.acquire_lock()
        self.register_lifecycle_handlers()
        exit_code = 0

        try:
            prereq = self.verify_local_prerequisites()
            self.log.info("Verified clean-room prerequisites: %s", json.dumps(prereq))

            for d in [
                "results",
                "results_cafa5",
                "results_cafa5/supplementary",
                "metadata",
                "thesis_paper/figures",
                "logs",
            ]:
                (self.repo_root / d).mkdir(parents=True, exist_ok=True)

            # Record existing server-side sessions at startup; refuse if sessions are already running
            active_at_start, _ = self.list_active_sessions(retries=3)
            self.startup_endpoints = {s["endpoint"] for s in active_at_start}
            if active_at_start and not self.args.allow_existing_sessions:
                raise OrchestratorHalt(
                    f"Found pre-existing active Colab sessions at startup ({active_at_start}). "
                    "Stop them first or pass --allow-existing-sessions."
                )

            if not self.args.only_step3:
                self.enforce_cu_budget("startup")
                self.save_progress()

                self.execute_step0()
                sel_gamma, sel_lambda = self.execute_step1()
                self.execute_step2(sel_gamma, sel_lambda)

                # Mandatory Colab L4 teardown BEFORE Step 3 starts
                self.log.info("=== Step 2 complete: executing mandatory Colab L4 teardown BEFORE Step 3 ===")
                if not self.teardown_colab_sessions(reason="pre_step3_mandatory_teardown"):
                    raise OrchestratorHalt("Failed to verify 0 active Colab sessions before Step 3!")

            if not self.args.skip_step3:
                self.execute_step3_local()

            self.summary["status"] = "COMPLETE"
            self.summary["halt_reason"] = None
            self.log.info("=== STAGE 2 OVERNIGHT PIPELINE COMPLETE ===")

        except GracefulSignalInterrupt as sig_exc:
            exit_code = 130
            self.summary["status"] = "PARTIAL_HALTED"
            self.summary["halt_reason"] = str(sig_exc)
            self.log.error("Pipeline interrupted cleanly: %s", sig_exc)
        except OrchestratorHalt as halt_exc:
            exit_code = 2
            self.summary["status"] = "PARTIAL_HALTED"
            self.summary["halt_reason"] = str(halt_exc)
            self.log.error("Pipeline halted by guardrail: %s", halt_exc)
        except Exception as exc:
            exit_code = 1
            self.summary["status"] = "PARTIAL_HALTED"
            self.summary["halt_reason"] = f"Unhandled {type(exc).__name__}: {exc}"
            self.log.exception("Unhandled fatal error in orchestrator:")
        finally:
            try:
                self.teardown_colab_sessions(reason="final_cleanup_guarantee")
            except Exception as td_exc:
                self.log.error("Final teardown warning: %s", td_exc)
            if self.staging_dir.is_dir():
                shutil.rmtree(self.staging_dir, ignore_errors=True)
            self.summary["finished_at_utc"] = utc_now_iso()
            self.save_progress()
            try:
                self.render_execution_report()
            except Exception as rep_exc:
                self.log.error("Report rendering warning: %s", rep_exc)
            self.release_lock()

        return exit_code


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Crash-safe overnight orchestrator for Stage 2 Colab L4 training + local CPU evaluation."
    )
    ap.add_argument("--manifest", default="stage2_run_manifest.json", help="Path to Stage 2 run manifest JSON")
    ap.add_argument("--colab-bin", default="/home/luumi/.local/bin/colab", help="Path to colab CLI binary")
    ap.add_argument("--gpu", default="L4", help="Colab GPU accelerator type (default: L4)")
    ap.add_argument("--max-spent-cu", type=float, default=120.0, help="Hard ceiling on Colab compute units spent")
    ap.add_argument("--min-balance-cu", type=float, default=200.0, help="Hard floor on remaining Colab compute units")
    ap.add_argument("--step0-timeout-sec", type=int, default=1800, help="Timeout (s) for Step 0 Anc2Vec (default: 1800)")
    ap.add_argument("--step1-timeout-sec", type=int, default=3600, help="Timeout (s) per Step 1 sweep/pilot job (default: 3600)")
    ap.add_argument("--per-model-timeout-sec", type=int, default=2700, help="Timeout (s) per Step 2 model (default: 2700)")
    ap.add_argument("--step3-timeout-sec", type=int, default=7200, help="Timeout (s) per Step 3 local command (default: 7200)")
    ap.add_argument("--max-retries-per-job", type=int, default=2, help="Max transient reconnect retries per remote job (default: 2)")
    ap.add_argument("--max-consecutive-failures", type=int, default=2, help="Abort after N consecutive failed models (default: 2)")
    ap.add_argument("--allow-existing-sessions", action="store_true", default=False, help="Allow pre-existing Colab sessions at startup")
    ap.add_argument("--skip-step3", action="store_true", default=False, help="Run Steps 0-2 + L4 teardown only, skipping local Step 3")
    ap.add_argument("--only-step3", action="store_true", default=False, help="Run local CPU Step 3 only (asserting 0 active Colab sessions)")
    ap.add_argument("--dry-run", action="store_true", default=False, help="Verify local contract and print resolved plan with 0 GPU sessions")
    return ap


def main() -> None:
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    repo_root = Path(__file__).resolve().parent
    _, target_py = resolve_conda_env_python(repo_root, "deepgoplus-cafa5")
    if target_py.is_file() and Path(sys.executable).resolve() != target_py.resolve():
        os.execv(
            str(target_py),
            [str(target_py), "-B", str(Path(__file__).resolve())] + sys.argv[1:],
        )

    parser = build_arg_parser()
    args = parser.parse_args()
    orchestrator = Stage2OvernightOrchestrator(args)
    sys.exit(orchestrator.run())


if __name__ == "__main__":
    main()
