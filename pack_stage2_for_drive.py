#!/usr/bin/env python3
"""Zero-CLI Stage 2 Clean-Room Google Drive Bundle Packer.

Validates all clean-room Stage 2 prerequisites from `stage2_run_manifest.json` (including the
11 unchanged input SHA-256 checksums, the patched 2-relation `anc2vec_repo/anc2vec/train/onto.py`
SHA-256, and the 4 completed Step 0 Anc2Vec `.npz` embedding artifacts), then exports:
  * `/tmp/stage2_drive_export/stage2_drive_bundle.tar.gz`
  * `/tmp/stage2_drive_export/bundle_manifest.json`
  * `/tmp/stage2_drive_export/stage2_colab_web.ipynb`
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

EXPECTED_BRANCH = "fix/clean-room-remediation"
EXPECTED_ONTO_SHA256 = "bae9770aa51a7d9921b812118da94197d55ae632a13b3c79cb8cd23cbd82819c"
EXPECTED_N_TERMS = 6019
EXPECTED_DIAMOND_ONLY_ALPHAS = {"alphas": {"mf": 1.0, "bp": 1.0, "cc": 1.0}}

DEFAULT_EXPORT_DIR = "/tmp/stage2_drive_export"
BUNDLE_FILENAME = "stage2_drive_bundle.tar.gz"
MANIFEST_FILENAME = "bundle_manifest.json"
NOTEBOOK_FILENAME = "stage2_colab_web.ipynb"

EXCLUDED_ROOT_SCRIPTS = {
    "run_stage2_overnight.py",
    "pack_stage2_for_drive.py",
    "import_stage2_from_drive.py",
}

BUNDLE_DATA_INPUTS = [
    "data/go.obo",
    "data/train_part.pkl",
    "data/valid_data.pkl",
    "data/test_data.pkl",
    "data/terms.pkl",
    "data/clean_data_stats.json",
    "data/anc2vec_all.npz",
    "data/label_emb_text.npz",
    "data/label_emb_cooc.npz",
    "data/label_emb_random.npz",
    "data/label_emb_anc2vec.npz",
    "data/label_emb_anc2vec_shuffled_seed0.npz",
]

STEP0_ALIGNED_OUTPUTS = [
    "data/label_emb_anc2vec.npz",
    "data/label_emb_random.npz",
    "data/label_emb_anc2vec_shuffled_seed0.npz",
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
    tmp_path = path.with_suffix(path.suffix + f".part.{os.getpid()}")
    with open(tmp_path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)
        fp.write("\n")
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(tmp_path, path)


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


def git_info(repo_root: Path) -> Tuple[str, str]:
    br = subprocess.run(
        ["git", "branch", "--show-current"],
        cwd=repo_root,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    sha = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=repo_root,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return br, sha


def load_model_terms(terms_pkl: Path) -> List[str]:
    import pandas as pd

    df = pd.read_pickle(terms_pkl)
    terms = [str(t) for t in df["terms"].values.flatten()]
    if len(terms) != EXPECTED_N_TERMS:
        raise RuntimeError(f"Expected {EXPECTED_N_TERMS} terms in {terms_pkl}, got {len(terms)}")
    return terms


def validate_aligned_embedding_npz(path: Path, expected_terms: List[str]) -> Dict[str, Any]:
    import numpy as np

    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty aligned embedding file: {path}")
    with open(path, "rb") as fp:
        z = np.load(fp, allow_pickle=False)
        terms = [str(t) for t in z["terms"]]
        emb = z["emb"]
    if terms != expected_terms:
        raise RuntimeError(f"Term ordering mismatch against terms.pkl in {path}")
    if emb.ndim != 2 or emb.shape != (EXPECTED_N_TERMS, 200):
        raise RuntimeError(f"Expected shape ({EXPECTED_N_TERMS}, 200) in {path}, got {emb.shape}")
    if not np.isfinite(emb).all():
        raise RuntimeError(f"NaN/Inf values detected in {path}")
    zero_rows = int(np.sum(np.linalg.norm(emb.astype(np.float64), axis=1) == 0.0))
    if zero_rows != 0:
        raise RuntimeError(f"Detected {zero_rows} all-zero rows in {path}")
    return {
        "shape": list(emb.shape),
        "dtype": str(emb.dtype),
        "zero_rows": zero_rows,
        "nan_inf_count": 0,
        "aligned_to_terms_pkl": True,
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
    }


def validate_step0_all_npz(path: Path) -> Dict[str, Any]:
    import numpy as np

    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty Step 0 Anc2Vec embedding file: {path}")
    with open(path, "rb") as fp:
        z = np.load(fp, allow_pickle=False)
        terms = [str(t) for t in z["terms"]]
        emb = z["emb"]
        rels = [str(r) for r in z["relations"]] if "relations" in z.files else []
    if rels != ["is_a", "part_of"]:
        raise RuntimeError(
            f"Expected strict 2-relation ['is_a', 'part_of'] in {path}, got {rels!r}"
        )
    if (
        emb.ndim != 2
        or emb.shape[1] != 200
        or emb.shape[0] < EXPECTED_N_TERMS
        or len(terms) != emb.shape[0]
    ):
        raise RuntimeError(
            f"Invalid anc2vec_all.npz shape/terms in {path}: shape={emb.shape}, n_terms={len(terms)}"
        )
    if not np.isfinite(emb).all():
        raise RuntimeError(f"NaN/Inf values detected in {path}")
    zero_rows = int(np.sum(np.linalg.norm(emb.astype(np.float64), axis=1) == 0.0))
    if zero_rows != 0:
        raise RuntimeError(f"Detected {zero_rows} all-zero rows in {path}")
    return {
        "shape": list(emb.shape),
        "dtype": str(emb.dtype),
        "relations": rels,
        "zero_rows": zero_rows,
        "nan_inf_count": 0,
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
    }


def verify_cleanroom_prerequisites(
    repo_root: Path, manifest: Dict[str, Any]
) -> Dict[str, Any]:
    br, commit_sha = git_info(repo_root)
    if br != EXPECTED_BRANCH:
        raise RuntimeError(f"Expected git branch {EXPECTED_BRANCH!r}, found {br!r}")
    if manifest.get("readiness_verdict") != "READY_FOR_STAGE_2":
        raise RuntimeError("stage2_run_manifest.json readiness_verdict is not READY_FOR_STAGE_2")

    onto_path = repo_root / "anc2vec_repo" / "anc2vec" / "train" / "onto.py"
    if not onto_path.is_file():
        raise FileNotFoundError(f"Missing patched onto.py at {onto_path}")
    onto_sha = sha256_file(onto_path)
    if onto_sha != EXPECTED_ONTO_SHA256:
        raise RuntimeError(
            f"onto.py SHA-256 mismatch: got {onto_sha}, expected {EXPECTED_ONTO_SHA256}"
        )

    terms_list = load_model_terms(repo_root / "data" / "terms.pkl")

    # Validate all 4 completed Step 0 outputs first (required for Web UI bundle)
    step0_meta: Dict[str, Any] = {
        "data/anc2vec_all.npz": validate_step0_all_npz(repo_root / "data" / "anc2vec_all.npz")
    }
    for rel in STEP0_ALIGNED_OUTPUTS:
        step0_meta[rel] = validate_aligned_embedding_npz(repo_root / rel, terms_list)

    # Validate manifest cleanroom_input_artifacts (11 exact SHA-256 + post-Step-0 random control rule)
    expected_shas: Dict[str, str] = manifest["cleanroom_input_artifacts"]["sha256"]
    verified_inputs: Dict[str, str] = {}
    unchanged_exact_matches = 0
    for rel_path, exp_sha in expected_shas.items():
        full_p = repo_root / rel_path
        if not full_p.is_file():
            raise FileNotFoundError(f"Missing clean-room input artifact: {rel_path}")
        got_sha = sha256_file(full_p)
        if rel_path == "data/label_emb_random.npz":
            # Post-Step-0 rule (run_stage2_overnight.py:881-886): Step 0 overwrote label_emb_random.npz
            # with Anc2Vec-std-matched seed-0 Gaussian control already validated above.
            verified_inputs[rel_path] = f"{got_sha} (post-Step-0 aligned random control)"
            continue
        if got_sha != exp_sha:
            raise RuntimeError(
                f"Manifest SHA-256 mismatch for {rel_path}: got {got_sha}, expected {exp_sha}"
            )
        verified_inputs[rel_path] = got_sha
        unchanged_exact_matches += 1

    if unchanged_exact_matches != 11:
        raise RuntimeError(
            f"Expected 11 unchanged clean-room input SHA-256 matches, got {unchanged_exact_matches}"
        )

    for meta_rel in [
        "metadata/alphas_diamond_only.json",
        "metadata/alphas_cnn_only.json",
        "metadata/alphas_start.json",
        "data/clean_data_stats.json",
    ]:
        if not (repo_root / meta_rel).is_file():
            raise FileNotFoundError(f"Missing required clean-room file: {meta_rel}")
    with open(repo_root / "metadata" / "alphas_diamond_only.json", "r", encoding="utf-8") as fp:
        d_alphas = json.load(fp)
    if d_alphas != EXPECTED_DIAMOND_ONLY_ALPHAS:
        raise RuntimeError(
            f"metadata/alphas_diamond_only.json invalid: got {d_alphas}, expected {EXPECTED_DIAMOND_ONLY_ALPHAS}"
        )

    return {
        "git_branch": br,
        "git_commit": commit_sha,
        "onto_py_sha256": onto_sha,
        "unchanged_exact_sha256_count": unchanged_exact_matches,
        "verified_inputs": verified_inputs,
        "step0_artifacts": step0_meta,
    }


def collect_bundle_files(repo_root: Path) -> List[str]:
    files_to_pack: List[str] = []
    seen: set[str] = set()

    def _add(rel: str) -> None:
        norm = rel.replace("\\", "/")
        if norm not in seen:
            seen.add(norm)
            files_to_pack.append(norm)

    for pat in ["*.py", "*.sh", "stage2_run_manifest.json", "metadata/*.json"]:
        for p in sorted(glob.glob(str(repo_root / pat))):
            rel = os.path.relpath(p, repo_root).replace("\\", "/")
            if rel in EXCLUDED_ROOT_SCRIPTS:
                continue
            if os.path.isfile(p):
                _add(rel)

    anc_root = repo_root / "anc2vec_repo"
    if not anc_root.is_dir():
        raise FileNotFoundError(f"Missing anc2vec_repo directory at {anc_root}")
    for root_d, dirnames, filenames in os.walk(anc_root):
        dirnames[:] = sorted(d for d in dirnames if d not in {".git", "__pycache__"})
        for fn in sorted(filenames):
            if fn.endswith((".pyc", ".pyo")):
                continue
            full_p = Path(root_d) / fn
            if full_p.is_file():
                _add(os.path.relpath(full_p, repo_root))

    for rel in BUNDLE_DATA_INPUTS:
        full_p = repo_root / rel
        if not full_p.is_file():
            raise FileNotFoundError(f"Required bundle data file missing: {rel}")
        _add(rel)

    return files_to_pack


def build_drive_export(repo_root: Path, manifest_rel: str, export_dir: Path) -> Dict[str, Any]:
    manifest_path = (repo_root / manifest_rel).resolve()
    with open(manifest_path, "r", encoding="utf-8") as fp:
        manifest = json.load(fp)

    notebook_src = repo_root / NOTEBOOK_FILENAME
    if not notebook_src.is_file():
        raise FileNotFoundError(
            f"Missing {NOTEBOOK_FILENAME} in {repo_root}; ensure the notebook exists before packing."
        )

    print(f"[1/4] Verifying clean-room Stage 2 prerequisites from {manifest_path.name} ...", flush=True)
    prereq_info = verify_cleanroom_prerequisites(repo_root, manifest)
    print(
        f"      Verified branch={prereq_info['git_branch']}@{prereq_info['git_commit']} | "
        f"11 unchanged input SHA-256s | onto.py SHA-256={prereq_info['onto_py_sha256'][:16]}... | "
        "4 Step 0 Anc2Vec .npz artifacts OK.",
        flush=True,
    )

    files_to_pack = collect_bundle_files(repo_root)
    export_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = export_dir / BUNDLE_FILENAME
    bundle_part = export_dir / f"{BUNDLE_FILENAME}.part.{os.getpid()}"

    print(
        f"[2/4] Packing {len(files_to_pack)} files into {bundle_path} ...",
        flush=True,
    )
    per_file_records: Dict[str, Dict[str, Any]] = {}
    with tarfile.open(bundle_part, "w:gz", compresslevel=3) as tf_tar:
        for rel in files_to_pack:
            full_p = repo_root / rel
            per_file_records[rel] = {
                "sha256": sha256_file(full_p),
                "size_bytes": full_p.stat().st_size,
            }
            tf_tar.add(full_p, arcname=rel, recursive=False)
    os.replace(bundle_part, bundle_path)

    print("[3/4] Verifying exported tarball integrity and member checksums ...", flush=True)
    bundle_sha = sha256_file(bundle_path)
    bundle_bytes = bundle_path.stat().st_size
    bundle_mib = round(bundle_bytes / (1024.0 * 1024.0), 2)

    with tarfile.open(bundle_path, "r:gz") as tf_check:
        tar_names = tf_check.getnames()
        if tar_names != files_to_pack:
            raise RuntimeError(
                f"Tarball member list mismatch: expected {len(files_to_pack)} files, found {len(tar_names)}"
            )
        for bad in tar_names:
            if "__pycache__" in bad or bad.endswith((".pyc", ".pyo")) or "anc2vec_repo/.git" in bad:
                raise RuntimeError(f"Forbidden path leaked into bundle: {bad}")
        onto_member = tf_check.extractfile("anc2vec_repo/anc2vec/train/onto.py")
        if onto_member is None:
            raise RuntimeError("anc2vec_repo/anc2vec/train/onto.py missing inside tarball!")
        tar_onto_sha = hashlib.sha256(onto_member.read()).hexdigest()
        if tar_onto_sha != EXPECTED_ONTO_SHA256:
            raise RuntimeError(
                f"Tarball onto.py SHA-256 mismatch: {tar_onto_sha} != {EXPECTED_ONTO_SHA256}"
            )

    notebook_dst = export_dir / NOTEBOOK_FILENAME
    notebook_part = export_dir / f"{NOTEBOOK_FILENAME}.part.{os.getpid()}"
    shutil.copy2(notebook_src, notebook_part)
    os.replace(notebook_part, notebook_dst)
    notebook_sha = sha256_file(notebook_dst)
    if notebook_sha != sha256_file(notebook_src):
        raise RuntimeError("Copied stage2_colab_web.ipynb SHA-256 mismatch!")

    export_manifest = {
        "bundle_schema_version": "1.0.0-stage2-drive-export",
        "created_at_utc": utc_now_iso(),
        "stage2_manifest_version": manifest.get("manifest_version"),
        "git_branch": prereq_info["git_branch"],
        "git_commit": prereq_info["git_commit"],
        "python_executable": sys.executable,
        "bundle_filename": BUNDLE_FILENAME,
        "bundle_path": str(bundle_path),
        "bundle_sha256": bundle_sha,
        "bundle_size_bytes": bundle_bytes,
        "bundle_size_mib": bundle_mib,
        "notebook_filename": NOTEBOOK_FILENAME,
        "notebook_sha256": notebook_sha,
        "notebook_size_bytes": notebook_dst.stat().st_size,
        "onto_py_sha256": prereq_info["onto_py_sha256"],
        "step0_bundled": True,
        "step0_artifacts": prereq_info["step0_artifacts"],
        "file_count": len(files_to_pack),
        "files": per_file_records,
    }
    export_manifest_path = export_dir / MANIFEST_FILENAME
    atomic_write_json(export_manifest_path, export_manifest)

    print(
        f"[4/4] Export READY at {export_dir}:\n"
        f"      - {bundle_path} ({bundle_mib:.2f} MiB, {len(files_to_pack)} files, sha256={bundle_sha})\n"
        f"      - {notebook_dst} (sha256={notebook_sha})\n"
        f"      - {export_manifest_path}",
        flush=True,
    )
    return export_manifest


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Pack clean-room Stage 2 inputs + Step 0 embeddings for Google Drive + Colab Web UI."
    )
    ap.add_argument(
        "--manifest",
        default="stage2_run_manifest.json",
        help="Path to stage2_run_manifest.json (default: stage2_run_manifest.json)",
    )
    ap.add_argument(
        "--export-dir",
        default=DEFAULT_EXPORT_DIR,
        help=f"Export directory for Drive upload artifacts (default: {DEFAULT_EXPORT_DIR})",
    )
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

    args = build_arg_parser().parse_args()
    os.chdir(repo_root)
    build_drive_export(repo_root, args.manifest, Path(args.export_dir).resolve())


if __name__ == "__main__":
    main()
