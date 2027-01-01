#!/usr/bin/env python3
"""Fast Read-Only Clean-Room v2 Public Release Verification Suite.

Verifies public repository reproducibility and hygiene without requiring heavy external
binary archives (`data/*.h5`, `data/*.pkl`, `data/*.dmnd`) and without mutating any
repository file:
  1. All active `.py` files compile cleanly (`py_compile`) with zero imports from
     `_archive_quarantine/` or retired `thesis_paper/`, and Step 3 runners guard absent
     `thesis_paper/` cleanly.
  2. Portable environment lockfiles (`environment.yml`, `requirements_lock.txt`),
     strict 2-relation Anc2Vec patch (`patches/anc2vec_onto_2rel.patch` + `setup_anc2vec.sh`),
     `README.md`, `STAGE2_EXECUTION_REPORT.md`, and `docs/remediation/*` exist and conform
     to cross-machine portability rules.
  3. All committed Stage 2 clean-room v2 evaluation outputs (`comparison.csv`,
     `class_auc_comparison.csv`, all 69 `results_cafa5/*_{mf,bp,cc}.txt` summaries,
     blind validation sweep/pilot JSON+CSV artifacts, `stage2_execution_summary.json`,
     `metadata/alphas_validation_*.json`, and `results_cafa5/supplementary/*`) exist,
     parse cleanly, and reproduce `comparison.csv` out-of-the-box via `collect_results.py`.
  4. Zero `thesis_paper/` files remain active or tracked in Git, and zero oversized
     (`> 10 MB`) or blocked binary files are tracked in Git.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parent.parent
os.chdir(REPO_ROOT)

import numpy as np
import pandas as pd

EXPECTED_ONTO_SHA256 = "bae9770aa51a7d9921b812118da94197d55ae632a13b3c79cb8cd23cbd82819c"
EXPECTED_ANC2VEC_COMMIT = "d828ad7ce9606e98cd349a5c48d6fc825edcf4c1"

CANONICAL_TAGS = [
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

REQUIRED_PIP_PACKAGES = {
    "tensorflow",
    "keras",
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "joblib",
    "h5py",
    "matplotlib",
    "click",
    "protobuf",
    "ml-dtypes",
}

FORBIDDEN_IMPORT_ROOTS = {
    "_archive_quarantine",
    "thesis_paper",
    "build_thesis_docx",
    "generate_thesis_figures",
}

BLOCKED_GIT_EXTENSIONS = (
    ".h5",
    ".keras",
    ".pkl",
    ".npz",
    ".npy",
    ".dmnd",
    ".fa",
    ".fasta",
    ".res",
    ".obo",
    ".docx",
    ".tar.gz",
    ".zip",
    ".log",
)


def log(msg: str) -> None:
    print(f"[RELEASE-VERIFY] {msg}", flush=True)


def check_1_python_compilation_and_imports(tmp_dir: Path) -> None:
    log("Suite 1/4: Compiling active Python files & auditing imports / Step 3 guards...")
    py_files = sorted(REPO_ROOT.glob("*.py")) + sorted((REPO_ROOT / "tests").glob("*.py"))
    assert len(py_files) >= 20, f"Unexpectedly few Python files found: {len(py_files)}"

    pyc_dir = tmp_dir / "pyc"
    pyc_dir.mkdir(parents=True, exist_ok=True)

    for idx, py_path in enumerate(py_files):
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        cfile = pyc_dir / f"{idx}_{py_path.name}.pyc"
        py_compile.compile(str(py_path), cfile=str(cfile), doraise=True)

        src = py_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    assert root_mod not in FORBIDDEN_IMPORT_ROOTS, (
                        f"Forbidden quarantined import {alias.name!r} in {rel}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_mod = node.module.split(".")[0]
                assert root_mod not in FORBIDDEN_IMPORT_ROOTS, (
                    f"Forbidden quarantined from-import {node.module!r} in {rel}"
                )

    for runner_name in ("import_stage2_from_drive.py", "run_stage2_overnight.py"):
        runner_src = (REPO_ROOT / runner_name).read_text(encoding="utf-8")
        assert '"thesis_paper/figures",' not in runner_src, (
            f"{runner_name} still unconditionally creates 'thesis_paper/figures'"
        )
        assert "SKIPPED: retired thesis_paper/ absent" in runner_src, (
            f"{runner_name} missing clean skip guard for retired thesis_paper/"
        )

    log(f"  PASS: {len(py_files)} Python scripts compiled cleanly; 0 quarantined imports; Step 3 runners guarded.")


def check_2_environment_patch_and_docs(tmp_dir: Path) -> None:
    log("Suite 2/4: Verifying environment.yml, requirements_lock.txt, Anc2Vec patch, and README.md...")

    env_path = REPO_ROOT / "environment.yml"
    assert env_path.is_file(), "Missing environment.yml"
    env_txt = env_path.read_text(encoding="utf-8")
    assert "name: deepgoplus-cafa5" in env_txt, "environment.yml missing environment name"
    assert "conda-forge" in env_txt and "bioconda" in env_txt, (
        "environment.yml must include conda-forge and bioconda channels"
    )
    assert "diamond=2.1.11" in env_txt, "environment.yml must pin diamond=2.1.11"
    assert "-r requirements_lock.txt" in env_txt, "environment.yml must reference -r requirements_lock.txt"
    assert "prefix:" not in env_txt, "environment.yml must not contain machine-specific prefix:"
    for retired_dep in ("python-docx", "lxml", "pandoc"):
        assert retired_dep not in env_txt, f"Retired v1 dependency {retired_dep!r} present in environment.yml"
    for raw_ln in env_txt.splitlines():
        ln = raw_ln.split("#", 1)[0].strip()
        if ln.startswith("- ") and "=" in ln and not ln.startswith("- -r"):
            spec = ln[2:].strip()
            assert spec.count("=") == 1, (
                f"Machine-specific conda build hash detected in environment.yml line: {raw_ln!r}"
            )

    req_path = REPO_ROOT / "requirements_lock.txt"
    assert req_path.is_file(), "Missing requirements_lock.txt"
    req_lines = req_path.read_text(encoding="utf-8").splitlines()
    pip_req_pat = re.compile(r"^([A-Za-z0-9_.-]+)==([A-Za-z0-9_.+-]+)$")
    seen_pkgs = set()
    for idx, raw_ln in enumerate(req_lines, start=1):
        stripped = raw_ln.strip()
        if not stripped or stripped.startswith("#"):
            continue
        m = pip_req_pat.match(stripped)
        assert m is not None, f"Invalid pip requirement syntax at requirements_lock.txt:{idx}: {raw_ln!r}"
        pkg_lower = m.group(1).lower()
        assert not pkg_lower.startswith("nvidia-") and not pkg_lower.endswith("-cu12"), (
            f"Excluded CUDA wheel found in requirements_lock.txt: {stripped}"
        )
        assert pkg_lower not in {"diamond", "python-docx", "lxml", "pandoc"}, (
            f"Conda-only or retired package found in requirements_lock.txt: {stripped}"
        )
        seen_pkgs.add(pkg_lower)
    missing_pkgs = REQUIRED_PIP_PACKAGES - seen_pkgs
    assert not missing_pkgs, f"requirements_lock.txt missing required packages: {sorted(missing_pkgs)}"

    patch_path = REPO_ROOT / "patches" / "anc2vec_onto_2rel.patch"
    setup_sh = REPO_ROOT / "setup_anc2vec.sh"
    readme_md = REPO_ROOT / "README.md"
    stage2_rep = REPO_ROOT / "STAGE2_EXECUTION_REPORT.md"
    assert patch_path.is_file() and patch_path.stat().st_size > 500, "Missing or empty patches/anc2vec_onto_2rel.patch"
    assert setup_sh.is_file() and os.access(setup_sh, os.X_OK), "setup_anc2vec.sh missing or not executable"
    setup_txt = setup_sh.read_text(encoding="utf-8")
    assert "set -Eeuo pipefail" in setup_txt, "setup_anc2vec.sh missing strict shell mode"
    assert EXPECTED_ANC2VEC_COMMIT in setup_txt, "setup_anc2vec.sh missing pinned Anc2Vec commit"
    assert EXPECTED_ONTO_SHA256 in setup_txt, "setup_anc2vec.sh missing expected onto.py SHA-256"

    if (REPO_ROOT / "anc2vec_repo" / ".git").is_dir():
        onto_live = REPO_ROOT / "anc2vec_repo" / "anc2vec" / "train" / "onto.py"
        if onto_live.is_file():
            got_live = hashlib.sha256(onto_live.read_bytes()).hexdigest()
            assert got_live == EXPECTED_ONTO_SHA256, f"Live onto.py SHA-256 mismatch: {got_live}"
        patch_test_dir = tmp_dir / "anc2vec_patch_verify"
        (patch_test_dir / "anc2vec" / "train").mkdir(parents=True, exist_ok=True)
        orig_onto = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT / "anc2vec_repo"), "show", "HEAD:anc2vec/train/onto.py"]
        )
        test_onto = patch_test_dir / "anc2vec" / "train" / "onto.py"
        test_onto.write_bytes(orig_onto)
        subprocess.run(
            ["git", "apply", str(patch_path)],
            cwd=patch_test_dir,
            check=True,
            capture_output=True,
            text=True,
        )
        patched_sha = hashlib.sha256(test_onto.read_bytes()).hexdigest()
        assert patched_sha == EXPECTED_ONTO_SHA256, (
            f"Patch dry-run SHA-256 mismatch: {patched_sha} != {EXPECTED_ONTO_SHA256}"
        )

    assert readme_md.is_file() and readme_md.stat().st_size > 2500, "README.md missing or incomplete"
    readme_txt = readme_md.read_text(encoding="utf-8")
    for req_token in ("6,019", "128,021", "14,225", "1,673", "setup_anc2vec.sh", "environment.yml", "clean_data_stats.json"):
        assert req_token in readme_txt, f"README.md missing expected clean-room documentation token: {req_token!r}"
    assert stage2_rep.is_file(), "STAGE2_EXECUTION_REPORT.md missing at repo root"

    for doc_fn in ("AUDIT_REPORT.md", "STAGE1_REMEDIATION_REPORT.md", "STAGE2_COLAB_WEB_INSTRUCTIONS.md"):
        assert (REPO_ROOT / "docs" / "remediation" / doc_fn).is_file(), (
            f"Expected remediation doc missing: docs/remediation/{doc_fn}"
        )

    log(f"  PASS: environment.yml, requirements_lock.txt ({len(seen_pkgs)} pkgs), Anc2Vec patch, and docs verified.")


def check_3_results_and_collect_repro(tmp_dir: Path) -> None:
    log("Suite 3/4: Verifying all 69 summary .txt files, CSV/JSON metrics, and collect_results.py reproduction...")
    res_dir = REPO_ROOT / "results_cafa5"

    expected_txts = {f"diamond_only_{o}.txt" for o in ("mf", "bp", "cc")}
    for tag in CANONICAL_TAGS:
        for mode in ("cnn_only", "hybrid"):
            for o in ("mf", "bp", "cc"):
                expected_txts.add(f"{tag}_{mode}_{o}.txt")
    assert len(expected_txts) == 69

    actual_txts = {
        p.name
        for p in res_dir.glob("*.txt")
        if p.name.endswith(("_mf.txt", "_bp.txt", "_cc.txt"))
    }
    assert actual_txts == expected_txts, (
        f"Expected 69 summary .txt files in results_cafa5/, got {len(actual_txts)} "
        f"(missing={sorted(expected_txts - actual_txts)}, extra={sorted(actual_txts - expected_txts)})"
    )
    for fn in sorted(expected_txts):
        txt = (res_dir / fn).read_text(encoding="utf-8")
        assert "Length of test set: 1673" in txt and "wFmax:" in txt, f"Malformed summary file: {fn}"

    comp_path = res_dir / "comparison.csv"
    auc_path = res_dir / "class_auc_comparison.csv"
    comp_df = pd.read_csv(comp_path, header=[0, 1], index_col=0)
    assert comp_df.shape == (23, 15), f"Unexpected comparison.csv shape: {comp_df.shape}"
    assert np.isfinite(comp_df.to_numpy(dtype=float)).all(), "Non-finite value in comparison.csv"

    auc_df = pd.read_csv(auc_path)
    assert len(auc_df) == 11, f"Expected 11 rows in class_auc_comparison.csv, got {len(auc_df)}"
    assert "Prop_Class_AUC_All(1074)" in auc_df.columns and "Prop_Rare_lt100_AUC(28)" in auc_df.columns

    repro_csv = tmp_dir / "repro_comparison.csv"
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(REPO_ROOT / "collect_results.py"),
            "--dir",
            str(res_dir),
            "--out-csv",
            str(repro_csv),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert repro_csv.read_text(encoding="utf-8") == comp_path.read_text(encoding="utf-8"), (
        "collect_results.py output differs from committed results_cafa5/comparison.csv!"
    )

    sweep_json = json.loads((res_dir / "stage1_blind_val_sweep.json").read_text(encoding="utf-8"))
    assert sweep_json.get("heldout_benchmark_accessed") is False
    assert float(sweep_json["selected_hyperparameters"]["selected_gamma"]) == 0.0
    assert float(sweep_json["selected_hyperparameters"]["selected_lap_lambda"]) == 50.0
    assert len(pd.read_csv(res_dir / "stage1_blind_val_sweep.csv")) >= 20

    pilot_json = json.loads((res_dir / "stage2_blind_val_pilot.json").read_text(encoding="utf-8"))
    assert pilot_json.get("heldout_benchmark_accessed") is False
    assert len(pd.read_csv(res_dir / "stage2_blind_val_pilot.csv")) >= 5

    exec_sum = json.loads((res_dir / "stage2_execution_summary.json").read_text(encoding="utf-8"))
    assert exec_sum.get("status") == "COMPLETE"
    assert len(exec_sum["steps"]["step_2_uniform_l4_cleanroom_training"]) == 11

    for tag in CANONICAL_TAGS:
        alpha_p = REPO_ROOT / "metadata" / f"alphas_validation_{tag}.json"
        assert alpha_p.is_file(), f"Missing validation alphas: {alpha_p}"
        alphas = json.loads(alpha_p.read_text(encoding="utf-8"))["alphas"]
        assert set(alphas.keys()) == {"mf", "bp", "cc"}

    supp_dir = res_dir / "supplementary"
    assert len(pd.read_csv(supp_dir / "protein_centric_full.csv")) == 69
    assert len(pd.read_csv(supp_dir / "frequency_bins_class_metrics.csv")) == 55
    assert len(pd.read_csv(supp_dir / "paired_bootstrap_tests.csv")) == 50
    supp_sum = json.loads((supp_dir / "supplementary_summary.json").read_text(encoding="utf-8"))
    assert supp_sum.get("n_boot") == 2000

    log("  PASS: All 69 .txt summaries, CSV/JSON metrics, 11 alpha files, and supplementary stats verified.")


def check_4_git_hygiene_and_retired_thesis_absent() -> None:
    log("Suite 4/4: Verifying absent thesis_paper/ and Git binary/size guardrails...")
    assert not (REPO_ROOT / "thesis_paper").exists(), "thesis_paper/ still exists at repository root!"

    tracked_all = set(
        x
        for x in subprocess.check_output(["git", "ls-files"], text=True).splitlines()
        if x
    )
    tracked_deleted = set(
        x
        for x in subprocess.check_output(["git", "ls-files", "--deleted"], text=True).splitlines()
        if x
    )
    tracked_live = sorted(tracked_all - tracked_deleted)

    thesis_tracked_live = [p for p in tracked_live if p.startswith("thesis_paper/")]
    assert not thesis_tracked_live, f"Retired thesis_paper/ files remain live in Git: {thesis_tracked_live}"

    max_bytes = 10 * 1024 * 1024
    for rel in tracked_live:
        assert not rel.startswith(("_archive_quarantine/", "logs/", "results/")), (
            f"Forbidden directory tracked in Git: {rel}"
        )
        assert not rel.startswith("results_cafa5/eval_"), f"Eval log tracked in Git: {rel}"
        for ext in BLOCKED_GIT_EXTENSIONS:
            assert not rel.lower().endswith(ext), f"Blocked extension {ext!r} tracked in Git: {rel}"
        p = REPO_ROOT / rel
        sz = p.stat().st_size
        assert sz <= max_bytes, f"Tracked file exceeds 10 MB limit: {rel} ({sz} bytes)"

    log(f"  PASS: {len(tracked_live)} live Git-tracked files audited (0 thesis_paper/, 0 binaries, all <= 10 MB).")


def main() -> None:
    pre_status = subprocess.check_output(["git", "status", "--porcelain"], text=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="verify_release_cleanroom_"))
    try:
        check_1_python_compilation_and_imports(tmp_dir)
        check_2_environment_patch_and_docs(tmp_dir)
        check_3_results_and_collect_repro(tmp_dir)
        check_4_git_hygiene_and_retired_thesis_absent()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    post_status = subprocess.check_output(["git", "status", "--porcelain"], text=True)
    assert pre_status == post_status, (
        f"Verification script mutated working tree!\nBefore:\n{pre_status}\nAfter:\n{post_status}"
    )
    log("ALL 4 CLEAN-ROOM V2 RELEASE VERIFICATION SUITES PASSED (EXIT 0).")


if __name__ == "__main__":
    main()
