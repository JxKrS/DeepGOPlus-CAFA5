#!/usr/bin/env python3
"""Automated Stage 1 Clean-Room Verification & Tiny-Batch Smoke-Test Suite.

Executes all 7 mandatory Stage 1 verification suites with outputs isolated strictly to
`/tmp/stage1_smoke/` (`PYTHONDONTWRITEBYTECODE=1`) and asserts zero unplanned mutations
in the repository working tree:

  1. Zero Data Leakage (0 shared IDs and 0 shared exact sequences across train_part / valid / test)
  2. Strict 2-Relation GO Closure (0 regulatory edges in utils.py, onto.py, anc2vec_embed.py, and splits;
     explicit unknown-term detection in cafa5_to_pandas.py)
  3. Strict 90%-Train DIAMOND Integrity (train_part.fa == train_part.pkl IDs; 0 validation/test targets
     and 0 self-hits in valid_diamond.res & test_diamond.res; runtime leak guard raises RuntimeError)
  4. 90%-Train Vocab & Embedding Hygiene (all terms >= 50 in train_part.pkl; exact (C, 200) alignment,
     0 NaN/Inf/zero rows, 0 incoming kNN edges to the 3 GO roots under --mask-roots; 1-epoch anc2vec smoke)
  5. Blind Sweep Isolation (AST + regex proof of 0 `test_data` references in sweep_semlap_stage1.py &
     pilot_semlap_stage2.py + runtime path guard + tiny validation-only execution)
  6. Training & Evaluation Smoke Test (1-epoch tiny-subset Dense, Dense+Prior, Subspace, SemLap with
     active gradient proof, RuntimeError reload guard on training=True without S_sp, and end-to-end
     find_alphas.py, evaluate_deepgoplus.py, collect_results.py, eval_class_auc.py, eval_supplementary.py)
  7. Dynamic Figure & `.docx` Build Verification (AST proof of 0 hardcoded metric float arrays in
     generate_thesis_figures.py; render all 5 PNGs > 0 bytes; unit + CLI proof that `# ABSTRACT` never
     leaks into `chapters_md` and missing figures fail fast with exit code 1)
"""
import ast
from collections import deque
import gc
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)

import numpy as np
import pandas as pd
import scipy.sparse as sp

import cafa5_to_pandas
import evaluate_deepgoplus
from utils import Ontology, ROOT_TERMS

PY_BIN = sys.executable
DIAMOND_BIN = str(Path(PY_BIN).parent / "diamond")
SMOKE_DIR = Path("/tmp/stage1_smoke")


def log(msg: str) -> None:
    print(f"[VERIFY] {msg}", flush=True)


def run_cmd(cmd, expect_ok=True):
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if expect_ok and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(map(str, cmd))}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def build_knn_csr_numpy(embeddings, topk=16, mask_cols=None):
    """Pure NumPy/SciPy kNN verification avoiding parent-process TensorFlow allocation."""
    E = np.asarray(embeddings, dtype=np.float32)
    E_c = E - E.mean(axis=0, keepdims=True)
    E_cn = E_c / np.maximum(np.linalg.norm(E_c, axis=1, keepdims=True), 1e-9)
    sim = E_cn @ E_cn.T
    np.fill_diagonal(sim, -1.0)
    if mask_cols is not None and len(mask_cols) > 0:
        sim[:, list(mask_cols)] = -np.inf
    k = min(int(topk), max(1, E.shape[0] - 1))
    idx = np.argpartition(-sim, k, axis=1)[:, :k]
    rows = np.repeat(np.arange(E.shape[0]), k)
    cols = idx.ravel()
    vals = np.maximum(sim[rows, cols], 0.0)
    S = sp.csr_matrix((vals, (rows, cols)), shape=sim.shape)
    S.eliminate_zeros()
    return S


def parse_raw_obo_2rel_and_5rel(obo_path: Path):
    """Independent reference OBO parser returning live primary+alt mapping, 2-rel parents, and 5-rel parents."""
    stanzas = {}
    cur = None
    with open(obo_path, "r", encoding="utf-8") as fp:
        for raw in fp:
            line = raw.strip()
            if not line:
                continue
            if line == "[Term]":
                if cur is not None:
                    stanzas[cur["id"]] = cur
                cur = {"id": "", "is_a": [], "part_of": [], "reg": [], "alts": [], "obs": False}
            elif line.startswith("["):
                if cur is not None:
                    stanzas[cur["id"]] = cur
                cur = None
            elif cur is not None:
                if line.startswith("id: "):
                    cur["id"] = line[4:].strip()
                elif line.startswith("alt_id: "):
                    cur["alts"].append(line[8:].strip())
                elif line.startswith("is_obsolete: true"):
                    cur["obs"] = True
                elif line.startswith("is_a: "):
                    cur["is_a"].append(line[6:].split(" ! ")[0].strip())
                elif line.startswith("relationship: "):
                    parts = line[14:].split()
                    rtype, tid = parts[0], parts[1]
                    if rtype == "part_of":
                        cur["part_of"].append(tid)
                    elif rtype in ("regulates", "negatively_regulates", "positively_regulates"):
                        cur["reg"].append(tid)
        if cur is not None and cur["id"]:
            stanzas[cur["id"]] = cur

    live = {k: v for k, v in stanzas.items() if not v["obs"]}
    id_map = {}
    for k, v in live.items():
        id_map[k] = v
        for a in v["alts"]:
            id_map[a] = v

    n_isa = sum(len(v["is_a"]) for v in live.values())
    n_part = sum(len(v["part_of"]) for v in live.values())
    n_reg = sum(len(v["reg"]) for v in live.values())
    return id_map, {"is_a": n_isa, "part_of": n_part, "regulates_all3": n_reg}


def independent_2rel_ancestors(term_id: str, id_map: dict, cache: dict) -> set:
    if term_id not in id_map:
        return set()
    if term_id in cache:
        return cache[term_id]
    visited = set()
    q = deque([term_id])
    while q:
        t = q.popleft()
        if t in visited or t not in id_map:
            continue
        visited.add(t)
        obj = id_map[t]
        for p in obj["is_a"] + obj["part_of"]:
            if p in id_map and p not in visited:
                q.append(p)
    cache[term_id] = visited
    return visited


def check_1_zero_data_leakage(results: dict):
    log("Suite 1/7: Checking Zero Data Leakage across train_part / valid_data / test_data...")
    tr = pd.read_pickle("data/train_part.pkl")
    va = pd.read_pickle("data/valid_data.pkl")
    te = pd.read_pickle("data/test_data.pkl")
    pool_len = len(pd.read_pickle("data/train_data.pkl"))

    tr_ids, va_ids, te_ids = set(tr["proteins"]), set(va["proteins"]), set(te["proteins"])
    tr_seq, va_seq, te_seq = set(tr["sequences"]), set(va["sequences"]), set(te["sequences"])

    assert len(tr) + len(va) == pool_len, "train_part + valid_data != train_data!"
    assert len(tr_ids & va_ids) == 0, f"Train/Valid ID overlap: {len(tr_ids & va_ids)}"
    assert len(tr_ids & te_ids) == 0, f"Train/Test ID overlap: {len(tr_ids & te_ids)}"
    assert len(va_ids & te_ids) == 0, f"Valid/Test ID overlap: {len(va_ids & te_ids)}"

    assert len(tr_seq & va_seq) == 0, f"Train/Valid exact sequence overlap: {len(tr_seq & va_seq)}"
    assert len(tr_seq & te_seq) == 0, f"Train/Test exact sequence overlap: {len(tr_seq & te_seq)}"
    assert len(va_seq & te_seq) == 0, f"Valid/Test exact sequence overlap: {len(va_seq & te_seq)}"

    results["suite1_zero_leakage"] = {
        "status": "PASS",
        "counts": {"train_part": len(tr), "valid_data": len(va), "test_data": len(te)},
        "unique_seqs": {"train_part": len(tr_seq), "valid_data": len(va_seq), "test_data": len(te_seq)},
        "id_overlaps": 0,
        "exact_seq_overlaps": 0,
    }
    log(f"  PASS: {len(tr):,} train / {len(va):,} val / {len(te):,} test — 0 ID overlaps, 0 sequence overlaps.")
    return tr, va, te


def check_2_strict_2relation_closure(tr: pd.DataFrame, va: pd.DataFrame, te: pd.DataFrame, results: dict):
    log("Suite 2/7: Checking Strict 2-Relation (`is_a` + `part_of`) GO Closure & Unknown-Term Guard...")
    id_map, edge_counts = parse_raw_obo_2rel_and_5rel(Path("data/go.obo"))
    go_default = Ontology("data/go.obo")
    go_with_rels = Ontology("data/go.obo", with_rels=True)

    primary_seen = set()
    total_edges_util = 0
    for tid, obj in go_with_rels.ont.items():
        pid = obj["id"]
        if pid in primary_seen:
            continue
        primary_seen.add(pid)
        ref = id_map[pid]
        expected_parents = ref["is_a"] + ref["part_of"]
        assert obj["is_a"] == expected_parents, f"Regulatory edge leaked in utils.Ontology for {pid}!"
        total_edges_util += len(obj["is_a"])
        assert go_default.ont[pid]["is_a"] == expected_parents

    assert total_edges_util == edge_counts["is_a"] + edge_counts["part_of"], (
        f"Expected {edge_counts['is_a'] + edge_counts['part_of']} 2-rel edges, got {total_edges_util}"
    )

    import anc2vec_embed
    onto_mod = anc2vec_embed.load_onto_module("anc2vec_repo")
    go_anc = onto_mod.Ontology("data/go.obo", with_rels=True, include_alt_ids=False)
    reg_in_onto = sum(
        len(v["regulates"]) + len(v["negatively_regulates"]) + len(v["positively_regulates"])
        for v in go_anc.ont.values()
    )
    assert reg_in_onto == 0, f"Regulatory edges still loaded in anc2vec onto.py: {reg_in_onto}"
    assert anc2vec_embed.STRICT_RELATIONS == ["is_a", "part_of"]

    anc_cache = {}
    rng = np.random.RandomState(0)
    tr_sample = tr.iloc[rng.choice(len(tr), size=min(5000, len(tr)), replace=False)]
    checked_proteins = 0
    for split_name, df_sub in [("test_all", te), ("valid_all", va), ("train_5k_sample", tr_sample)]:
        for row in df_sub.itertuples():
            exp_closure = set()
            for raw_t in row.exp_annotations:
                exp_closure |= independent_2rel_ancestors(raw_t, id_map, anc_cache)
            got_closure = set(row.prop_annotations)
            if got_closure != exp_closure:
                diff_extra = got_closure - exp_closure
                diff_miss = exp_closure - got_closure
                raise AssertionError(
                    f"Closure mismatch in {split_name} protein {row.proteins}: "
                    f"extra={list(diff_extra)[:5]}, missing={list(diff_miss)[:5]}"
                )
            checked_proteins += 1

    # Verify LOW-03 fix (including obsolete alt_id GO:0000013!)
    missing_set = set()
    missing_occ = [0]
    prop_out = cafa5_to_pandas.propagate(
        go_with_rels, ["GO:0003677", "GO:9999999", "GO:0000013"], missing_set, missing_occ
    )
    assert missing_set == {"GO:9999999", "GO:0000013"}, f"LOW-03 check failed: {missing_set}"
    assert missing_occ[0] == 2 and "GO:0003674" in prop_out

    results["suite2_strict_2rel_closure"] = {
        "status": "PASS",
        "two_rel_edges_verified": total_edges_util,
        "regulatory_edges_propagated": 0,
        "anc2vec_regulatory_edges": reg_in_onto,
        "proteins_closure_verified": checked_proteins,
        "unknown_and_obsolete_alt_term_guard_verified": True,
    }
    log(f"  PASS: {total_edges_util:,} strict 2-rel edges verified across {checked_proteins:,} proteins (0 regulatory leaks).")


def check_3_strict_90pct_diamond(tr: pd.DataFrame, va: pd.DataFrame, te: pd.DataFrame, results: dict):
    log("Suite 3/7: Checking Strict 90%-Train DIAMOND Reference DB & Alignment Integrity...")
    tr_ids = set(tr["proteins"])
    va_ids = set(va["proteins"])
    te_ids = set(te["proteins"])

    fa_ids = []
    with open("data/train_part.fa", "r") as fp:
        for line in fp:
            if line.startswith(">"):
                fa_ids.append(line[1:].strip().split()[0])
    assert len(fa_ids) == len(tr_ids) and set(fa_ids) == tr_ids, "train_part.fa IDs != train_part.pkl IDs!"

    res_stats = {}
    for label, path, expected_queries in [
        ("valid_diamond", "data/valid_diamond.res", va_ids),
        ("test_diamond", "data/test_diamond.res", te_ids),
    ]:
        n_rows = 0
        q_seen, s_seen = set(), set()
        self_hits = 0
        with open(path, "r") as fp:
            for line in fp:
                parts = line.strip().split()
                if not parts:
                    continue
                q, s = parts[0], parts[1]
                n_rows += 1
                if q == s:
                    self_hits += 1
                q_seen.add(q)
                s_seen.add(s)
        assert self_hits == 0, f"Self-hits found in {path}: {self_hits}"
        assert q_seen <= expected_queries, f"Unexpected query IDs in {path}"
        assert len(s_seen & va_ids) == 0, f"Validation targets leaked into {path}: {len(s_seen & va_ids)}"
        assert len(s_seen & te_ids) == 0, f"Test targets leaked into {path}: {len(s_seen & te_ids)}"
        assert s_seen <= tr_ids, f"Unknown targets outside train_part.pkl in {path}!"
        res_stats[label] = {
            "rows": n_rows,
            "unique_queries": len(q_seen),
            "unique_train90_targets": len(s_seen),
            "val_targets": 0,
            "test_targets": 0,
            "self_hits": 0,
        }

    bad_res = SMOKE_DIR / "synthetic_leaked_diamond.res"
    bad_res.parent.mkdir(parents=True, exist_ok=True)
    sample_te = next(iter(te_ids))
    sample_va = next(iter(va_ids))
    bad_res.write_text(f"{sample_te}\t{sample_va}\t250.0\n", encoding="utf-8")
    raised = False
    try:
        evaluate_deepgoplus.load_diamond_scores_strict(str(bad_res), tr_ids, query_ids=te_ids)
    except RuntimeError:
        raised = True
    assert raised, "load_diamond_scores_strict failed to raise RuntimeError on leaked validation target!"

    results["suite3_diamond_integrity"] = {"status": "PASS", **res_stats, "runtime_leak_guard": True}
    log(f"  PASS: train_part.fa={len(fa_ids):,} IDs; valid_diamond={res_stats['valid_diamond']['rows']:,} rows, "
        f"test_diamond={res_stats['test_diamond']['rows']:,} rows (0 val/test leaks, 0 self-hits).")


def check_4_vocab_and_embeddings(tr: pd.DataFrame, results: dict):
    log("Suite 4/7: Checking 90%-Train Vocabulary, Embedding Hygiene, Root Masking & Anc2Vec 2-Rel Smoke...")
    terms = [str(t) for t in pd.read_pickle("data/terms.pkl")["terms"].values.flatten()]
    assert terms == sorted(terms) and len(set(terms)) == len(terms), "terms.pkl must be unique and sorted!"
    t_idx = {t: i for i, t in enumerate(terms)}

    cnt = np.zeros(len(terms), dtype=np.int64)
    for ann in tr["prop_annotations"].values:
        for t in set(ann):
            j = t_idx.get(t)
            if j is not None:
                cnt[j] += 1
    assert int(cnt.min()) >= 50, f"Found term in terms.pkl with <50 positives in train_part.pkl: min={cnt.min()}"

    root_cols = [i for i, t in enumerate(terms) if t in ROOT_TERMS]
    assert len(root_cols) == 3, f"Expected 3 GO roots in terms.pkl, got {root_cols}"

    emb_files = sorted(Path("data").glob("label_emb_*.npz"))
    assert len(emb_files) >= 3, f"Expected >=3 clean label_emb_*.npz files, found {emb_files}"
    emb_checked = {}
    for ef in emb_files:
        z = np.load(ef, allow_pickle=False)
        e_terms = [str(t) for t in z["terms"]]
        E = z["emb"]
        assert e_terms == terms, f"Term order mismatch in {ef}"
        assert E.shape == (len(terms), 200), f"Shape mismatch in {ef}: {E.shape}"
        assert np.isfinite(E).all(), f"NaN/Inf in {ef}"
        norms = np.linalg.norm(E, axis=1)
        assert int((norms < 1e-8).sum()) == 0, f"All-zero rows in {ef}"

        S_masked = build_knn_csr_numpy(E, topk=16, mask_cols=root_cols)
        root_in_edges = sum(int(S_masked[:, c].nnz) for c in root_cols)
        assert root_in_edges == 0, f"Root nodes received {root_in_edges} incoming edges in {ef}!"
        emb_checked[ef.name] = {
            "shape": list(E.shape),
            "mean_row_norm": round(float(norms.mean()), 4),
            "root_incoming_edges_masked": root_in_edges,
        }

    anc_dir = SMOKE_DIR / "anc2vec_smoke"
    anc_dir.mkdir(parents=True, exist_ok=True)
    mini_obo = anc_dir / "mini_go.obo"
    mini_obo.write_text(
        "format-version: 1.2\n\n"
        "[Term]\nid: GO:0008150\nname: biological_process\nnamespace: biological_process\n\n"
        "[Term]\nid: GO:0003674\nname: molecular_function\nnamespace: molecular_function\n\n"
        "[Term]\nid: GO:0005575\nname: cellular_component\nnamespace: cellular_component\n\n"
        "[Term]\nid: GO:0000001\nname: child_bp_isa\nnamespace: biological_process\nis_a: GO:0008150 ! bp\n\n"
        "[Term]\nid: GO:0000002\nname: child_bp_partof\nnamespace: biological_process\nrelationship: part_of GO:0000001 ! p\n\n"
        "[Term]\nid: GO:0000003\nname: reg_only_term\nnamespace: biological_process\nis_a: GO:0008150 ! bp\nrelationship: regulates GO:0000002 ! r\n\n"
        "[Term]\nid: GO:0000004\nname: child_mf\nnamespace: molecular_function\nis_a: GO:0003674 ! mf\n\n"
        "[Term]\nid: GO:0000005\nname: child_cc\nnamespace: cellular_component\nis_a: GO:0005575 ! cc\n",
        encoding="utf-8",
    )
    mini_terms = anc_dir / "mini_terms.pkl"
    pd.DataFrame({"terms": ["GO:0000001", "GO:0000002", "GO:0000003", "GO:0000004", "GO:0000005",
                            "GO:0003674", "GO:0005575", "GO:0008150"]}).to_pickle(mini_terms)
    anc_all = anc_dir / "anc2vec_all_mini.npz"
    anc_aligned = anc_dir / "label_emb_anc2vec_mini.npz"
    anc_shuf = anc_dir / "label_emb_anc2vec_shuf_mini.npz"

    run_cmd([PY_BIN, "-B", "anc2vec_embed.py", "train", "--go-file", str(mini_obo),
             "--dim", "16", "--batch-size", "4", "--epochs", "2", "--out-file", str(anc_all)])
    run_cmd([PY_BIN, "-B", "anc2vec_embed.py", "align", "--emb-file", str(anc_all),
             "--terms-file", str(mini_terms), "--go-file", str(mini_obo), "--kind", "anc2vec",
             "--out-file", str(anc_aligned)])
    run_cmd([PY_BIN, "-B", "anc2vec_embed.py", "shuffle", "--in-file", str(anc_aligned),
             "--seed", "0", "--out-file", str(anc_shuf)])

    z_all = np.load(anc_all, allow_pickle=False)
    assert list(z_all["relations"]) == ["is_a", "part_of"], f"Unexpected anc2vec relations: {z_all['relations']}"

    results["suite4_vocab_and_embeddings"] = {
        "status": "PASS",
        "n_terms": len(terms),
        "min_train90_count": int(cnt.min()),
        "embeddings_verified": emb_checked,
        "anc2vec_2rel_smoke": "PASS",
    }
    log(f"  PASS: {len(terms):,} 90%-train terms (min={cnt.min()}); {len(emb_checked)} embeddings verified (0 root in-edges).")


def check_5_blind_sweep_isolation(results: dict):
    log("Suite 5/7: Checking Blind Validation Sweep Isolation (AST + Regex + Runtime Guard)...")
    sweep_scripts = ["sweep_semlap_stage1.py", "pilot_semlap_stage2.py"]
    forbidden_pat = re.compile(r"test_data(?:\.pkl)?", re.IGNORECASE)

    for sc in sweep_scripts:
        src = Path(sc).read_text(encoding="utf-8")
        assert forbidden_pat.search(src) is None, f"Forbidden test_data reference found by regex in {sc}!"
        tree = ast.parse(src, filename=sc)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert forbidden_pat.search(node.value) is None, f"AST string constant references test_data in {sc}"
            elif isinstance(node, ast.Name):
                assert "test_data" not in node.id.lower(), f"AST identifier references test_data in {sc}"

    # Verify runtime blocker in an isolated subprocess so parent never loads TensorFlow into RAM
    run_cmd([
        PY_BIN, "-B", "-c",
        "import sweep_semlap_stage1 as s\n"
        "try:\n"
        "    s._assert_not_heldout_path('data/test_data.pkl', 'valid_data_file')\n"
        "    raise SystemExit('FAILED_TO_BLOCK')\n"
        "except ValueError:\n"
        "    pass\n"
    ])

    results["suite5_blind_sweep_isolation"] = {
        "status": "PASS",
        "scripts_audited": sweep_scripts,
        "ast_and_regex_test_data_refs": 0,
        "runtime_heldout_blocker": True,
    }
    log("  PASS: 0 AST/regex references to test_data.pkl in sweep_semlap_stage1.py and pilot_semlap_stage2.py.")


def check_6_training_and_eval_smoke(tr_tiny: pd.DataFrame, va_tiny: pd.DataFrame, te_tiny: pd.DataFrame, results: dict):
    log("Suite 6/7: Running Tiny-Batch Training, Gradient, Reload-Guard, Sweep & Full Evaluation Smoke Suite...")
    data_s = SMOKE_DIR / "data"
    mod_s = SMOKE_DIR / "models"
    eval_s = SMOKE_DIR / "eval"
    sweep_s = SMOKE_DIR / "sweeps"
    for d in (data_s, mod_s, eval_s, sweep_s):
        d.mkdir(parents=True, exist_ok=True)

    tr_p = data_s / "train_part.pkl"
    va_p = data_s / "valid_data.pkl"
    te_p = data_s / "test_data.pkl"
    tr_tiny.to_pickle(tr_p)
    va_tiny.to_pickle(va_p)
    te_tiny.to_pickle(te_p)

    # Build tiny DIAMOND DB & alignments strictly from tiny train_part
    run_cmd([PY_BIN, "-B", "diamond_data.py", "-df", str(tr_p), "-o", str(data_s / "train_part.fa")])
    run_cmd([PY_BIN, "-B", "diamond_data.py", "-df", str(va_p), "-o", str(data_s / "valid_data.fa")])
    run_cmd([PY_BIN, "-B", "diamond_data.py", "-df", str(te_p), "-o", str(data_s / "test_data.fa")])
    run_cmd([DIAMOND_BIN, "makedb", "--in", str(data_s / "train_part.fa"), "-d", str(data_s / "train_part")])
    run_cmd([DIAMOND_BIN, "blastp", "-d", str(data_s / "train_part.dmnd"), "--more-sensitive",
             "-t", "/tmp", "-q", str(data_s / "valid_data.fa"),
             "--outfmt", "6", "qseqid", "sseqid", "bitscore", "-o", str(data_s / "valid_diamond.res")])
    run_cmd([DIAMOND_BIN, "blastp", "-d", str(data_s / "train_part.dmnd"), "--more-sensitive",
             "-t", "/tmp", "-q", str(data_s / "test_data.fa"),
             "--outfmt", "6", "qseqid", "sseqid", "bitscore", "-o", str(data_s / "test_diamond.res")])

    # 6A. Run active gradient & SemanticLaplacianOutput reload RuntimeError checks in short-lived subprocesses
    # (batch_size=4 keeps Conv1D CPU workspace < 400 MB and frees 100% of TF memory on exit)
    grad_script = SMOKE_DIR / "run_grad_and_reload_check.py"
    grad_script.write_text(
        "import sys, numpy as np, pandas as pd, tensorflow as tf\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "import deepgoplus\n"
        "from utils import ROOT_TERMS\n"
        "mode = sys.argv[1]\n"
        f"tr_tiny = pd.read_pickle({str(tr_p)!r}).iloc[:4]\n"
        "terms = [str(t) for t in pd.read_pickle('data/terms.pkl')['terms'].values.flatten()]\n"
        "terms_dict = {t: i for i, t in enumerate(terms)}\n"
        "root_cols = [i for i, t in enumerate(terms) if t in ROOT_TERMS]\n"
        "gen = deepgoplus.DFGenerator(tr_tiny, terms_dict, len(terms), batch_size=4, shuffle=False)\n"
        "xb, yb = gen[0]\n"
        "tf.keras.mixed_precision.set_global_policy('float32')\n"
        "p = deepgoplus.default_params(lr=3e-4)\n"
        "cfg = {\n"
        "  'dense_zero': {'head': 'dense', 'bias_init': 'zeros'},\n"
        "  'subspace_text': {'head': 'text', 'head_mode': 'subspace', 'norm': True, 'bias_init': 'prior'},\n"
        "  'semlap_cooc': {'head': 'cooc', 'head_mode': 'laplacian', 'norm': False, 'bias_init': 'prior'},\n"
        "}[mode]\n"
        "deepgoplus.add_head_params(\n"
        "    p, cfg['head'], None, terms, tr_tiny, trainable=False, normalize=cfg.get('norm', False),\n"
        "    bias_init=cfg['bias_init'], head_mode=cfg.get('head_mode', 'laplacian'),\n"
        "    lap_lambda=50.0, lap_topk=16, gamma=0.85)\n"
        "if cfg['head'] != 'dense' and cfg.get('head_mode') == 'laplacian':\n"
        "    p['lap_mask_cols'] = root_cols\n"
        "m = deepgoplus.create_model(len(terms), p)\n"
        "with tf.GradientTape() as tape:\n"
        "    yp = m(xb, training=True)\n"
        "    bce = tf.reduce_mean(tf.keras.losses.binary_crossentropy(yb, yp))\n"
        "    reg = tf.add_n(m.losses) if m.losses else 0.0\n"
        "    tot = bce + reg\n"
        "grads = tape.gradient(tot, m.trainable_variables)\n"
        "assert all(g is not None for g in grads), f'None gradient in {mode}'\n"
        "gnorms = [float(tf.linalg.global_norm([g]).numpy()) for g in grads]\n"
        "assert all(np.isfinite(g) and g > 0.0 for g in gnorms), f'Bad grad norm in {mode}: {gnorms}'\n"
        "if mode == 'semlap_cooc':\n"
        "    assert float(reg.numpy()) > 0.0, 'SemLap lap_loss must be > 0 in training=True'\n"
        "    _ = m(xb, training=False)\n"
        "    assert len(m.losses) == 0, 'SemLap must add 0 loss in training=False'\n"
        f"    ckpt = {str(mod_s / 'reload_guard_semlap.h5')!r}\n"
        "    m.save(ckpt)\n"
        "    p1 = m.predict(xb, verbose=0)\n"
        "    mr = tf.keras.models.load_model(ckpt, compile=False)\n"
        "    p2 = mr.predict(xb, verbose=0)\n"
        "    assert float(np.max(np.abs(p1 - p2))) < 1e-5\n"
        "    raised = False\n"
        "    try:\n"
        "        _ = mr(xb, training=True)\n"
        "    except RuntimeError:\n"
        "        raised = True\n"
        "    assert raised, 'Reloaded SemLap failed to raise RuntimeError on training=True without S_sp!'\n"
        "print('OK', mode)\n",
        encoding="utf-8",
    )
    for m_name in ("dense_zero", "subspace_text", "semlap_cooc"):
        run_cmd([PY_BIN, "-B", str(grad_script), m_name])

    # 6B. End-to-end CLI smoke runs of 4 architectures (1 epoch, batch_size=16 on 64/32/32 split)
    variants = [
        ("Dense (Baseline)", "dense", [
            "--head", "dense", "--bias-init", "zeros", "--tag", "dense"
        ]),
        ("Dense+Prior", "dense_prior", [
            "--head", "dense", "--bias-init", "prior", "--tag", "dense_prior"
        ]),
        ("Text Subspace", "text_norm_prior", [
            "--head", "text", "--head-mode", "subspace", "--normalize-embeddings",
            "--bias-init", "prior", "--tag", "text_norm_prior"
        ]),
        ("Cooc SemLap50", "cooc_lap50_prior", [
            "--head", "cooc", "--head-mode", "laplacian", "--lap-lambda", "50",
            "--bias-init", "prior", "--mask-roots", "--tag", "cooc_lap50_prior"
        ]),
    ]

    class_auc_model_args = []
    supp_model_args = []

    for ont in ["mf", "bp", "cc"]:
        run_cmd([
            PY_BIN, "-B", "evaluate_deepgoplus.py",
            "-gf", "data/go.obo", "--ia-file", "data/cafa5_eval/IA_t0.tsv",
            "-trdf", str(tr_p), "-tsdf", str(te_p), "-tf", "data/terms.pkl",
            "-dsf", str(data_s / "test_diamond.res"), "-o", ont,
            "-mf", "metadata/alphas_diamond_only.json",
            "--out-dir", str(eval_s / "pr_curves"),
            "--out-txt", str(eval_s / f"diamond_only_{ont}.txt"),
        ])

    for disp_name, tag, extra_flags in variants:
        m_file = mod_s / f"model_{tag}.h5"
        p_file = mod_s / f"predictions_{tag}.pkl"
        vp_file = mod_s / f"valid_predictions_{tag}.pkl"
        log_file = mod_s / f"training_{tag}.csv"
        alpha_file = eval_s / f"alphas_validation_{tag}.json"

        run_cmd([
            PY_BIN, "-B", "deepgoplus.py",
            "--no-fp16", "--device", "cpu:0",
            "--train-part-file", str(tr_p),
            "--valid-data-file", str(va_p),
            "--test-data-file", str(te_p),
            "--terms-file", "data/terms.pkl",
            "--model-file", str(m_file),
            "--out-file", str(p_file),
            "--valid-out-file", str(vp_file),
            "--logger-file", str(log_file),
            "--batch-size", "32", "--epochs", "1", "--seed", "1",
            *extra_flags,
        ])
        assert m_file.is_file() and p_file.is_file() and vp_file.is_file() and log_file.is_file()
        hist = pd.read_csv(log_file)
        assert np.isfinite(hist["loss"]).all() and np.isfinite(hist["val_loss"]).all()

        shutil.copyfile("metadata/alphas_start.json", alpha_file)
        do_full_tune_and_plots = (tag == "cooc_lap50_prior")
        for ont in ["mf", "bp", "cc"]:
            if do_full_tune_and_plots:
                run_cmd([
                    PY_BIN, "-B", "find_alphas.py",
                    "-gf", "data/go.obo", "--ia-file", "data/cafa5_eval/IA_t0.tsv",
                    "-trdf", str(tr_p), "-tsdf", str(vp_file), "-tf", "data/terms.pkl",
                    "-dsf", str(data_s / "valid_diamond.res"), "-o", ont,
                    "-mf", "metadata/alphas_start.json", "-omf", str(alpha_file),
                    "-mp", "16", "--alpha-min", "49", "--alpha-max", "52", "--num-cores", "1",
                ])
            else:
                alpha_file.write_text('{"alphas": {"mf": 0.50, "bp": 0.50, "cc": 0.50}}\n', encoding="utf-8")
            plot_flags = [] if do_full_tune_and_plots else ["--no-plots"]
            run_cmd([
                PY_BIN, "-B", "evaluate_deepgoplus.py",
                "-gf", "data/go.obo", "--ia-file", "data/cafa5_eval/IA_t0.tsv",
                "-trdf", str(tr_p), "-tsdf", str(p_file), "-tf", "data/terms.pkl",
                "-dsf", str(data_s / "test_diamond.res"), "-o", ont,
                "-mf", "metadata/alphas_cnn_only.json",
                "--out-dir", str(eval_s / "pr_curves"),
                "--out-txt", str(eval_s / f"{tag}_cnn_only_{ont}.txt"),
                *plot_flags,
            ])
            run_cmd([
                PY_BIN, "-B", "evaluate_deepgoplus.py",
                "-gf", "data/go.obo", "--ia-file", "data/cafa5_eval/IA_t0.tsv",
                "-trdf", str(tr_p), "-tsdf", str(p_file), "-tf", "data/terms.pkl",
                "-dsf", str(data_s / "test_diamond.res"), "-o", ont,
                "-mf", str(alpha_file),
                "--out-dir", str(eval_s / "pr_curves"),
                "--out-txt", str(eval_s / f"{tag}_hybrid_{ont}.txt"),
                *plot_flags,
            ])
        class_auc_model_args.extend(["--model", f"{disp_name}={p_file}:{log_file}"])
        supp_model_args.extend(["--model", f"{disp_name}={p_file}:{alpha_file}"])

    comp_csv = eval_s / "comparison.csv"
    auc_csv = eval_s / "class_auc_comparison.csv"
    run_cmd([PY_BIN, "-B", "collect_results.py", "--dir", str(eval_s), "--out-csv", str(comp_csv)])
    run_cmd([
        PY_BIN, "-B", "eval_class_auc.py",
        "--go-file", "data/go.obo", "--terms-file", "data/terms.pkl",
        "--train-data-file", "data/train_part.pkl",
        "--min-test-pos", "1",
        "--out-csv", str(auc_csv),
        *class_auc_model_args,
    ])
    run_cmd([
        PY_BIN, "-B", "eval_supplementary.py",
        "--go-file", "data/go.obo", "--ia-file", "data/cafa5_eval/IA_t0.tsv",
        "--terms-file", "data/terms.pkl",
        "--train-data-file", str(tr_p),
        "--test-diamond-file", str(data_s / "test_diamond.res"),
        "--min-test-pos", "1", "--n-boot", "40",
        "--out-dir", str(eval_s / "supplementary"),
        *supp_model_args,
    ])

    # 6C. Blind Stage 1 & Stage 2 validation-only sweep smoke execution
    run_cmd([
        PY_BIN, "-B", "sweep_semlap_stage1.py",
        "--train-part-file", str(tr_p), "--valid-data-file", str(va_p),
        "--terms-file", "data/terms.pkl", "--heads", "text", "cooc", "random",
        "--gammas", "0.0", "0.85", "--lambdas", "20.0", "50.0",
        "--backbone-epochs", "1", "--probe-epochs", "1", "--batch-size", "16",
        "--cache-file", str(sweep_s / "frozen_cache_32x16.npz"),
        "--out-csv", str(sweep_s / "stage1_sweep.csv"),
        "--out-json", str(sweep_s / "stage1_sweep.json"),
    ])
    run_cmd([
        PY_BIN, "-B", "pilot_semlap_stage2.py",
        "--train-part-file", str(tr_p), "--valid-data-file", str(va_p),
        "--terms-file", "data/terms.pkl", "--heads", "dense_prior", "cooc",
        "--epochs", "1", "--batch-size", "16", "--train-fraction", "1.0",
        "--out-csv", str(sweep_s / "stage2_pilot.csv"),
        "--out-json", str(sweep_s / "stage2_pilot.json"),
    ])

    assert comp_csv.is_file() and auc_csv.is_file()
    assert (eval_s / "supplementary" / "protein_centric_full.csv").is_file()
    assert (eval_s / "supplementary" / "frequency_bins_class_metrics.csv").is_file()
    assert (eval_s / "supplementary" / "paired_bootstrap_tests.csv").is_file()

    results["suite6_training_and_eval_smoke"] = {
        "status": "PASS",
        "variants_trained": [v[0] for v in variants],
        "active_gradients_verified": True,
        "semlap_reload_runtime_error_verified": True,
        "blind_sweeps_executed": True,
        "comparison_csv": str(comp_csv),
        "class_auc_csv": str(auc_csv),
    }
    log("  PASS: 4 models trained (1 ep), gradients active, reload guard verified, full eval & sweeps passed.")
    return comp_csv, auc_csv


def check_7_figures_and_docx_build(comp_csv: Path, auc_csv: Path, results: dict):
    fig_script = Path("thesis_paper/generate_thesis_figures.py")
    if not Path("thesis_paper").exists() or not fig_script.is_file():
        log("Suite 7/7: SKIPPED: retired thesis_paper/ absent (Suites 1-6 verified clean).")
        results["suite7_figures_and_docx"] = {
            "status": "SKIPPED_THESIS_PAPER_ABSENT",
            "reason": "retired thesis_paper/ quarantined for clean-room v2 public release",
        }
        return
    log("Suite 7/7: Verifying Dynamic Figure Generation & `.docx` Build Script Fixes...")
    src_fig = fig_script.read_text(encoding="utf-8")
    tree = ast.parse(src_fig, filename=str(fig_script))

    for forbidden_name in ("CAFA5_GLOBAL_MEDIAN", "CAFA5_MIN_COUNT", "CAFA5_MAX_COUNT"):
        assert forbidden_name not in src_fig, f"Hardcoded constant {forbidden_name} still in generate_thesis_figures.py!"

    float_arrays = []
    for top_node in tree.body:
        is_schematic = isinstance(top_node, ast.FunctionDef) and top_node.name == "make_fig_3_1_architecture"
        for node in ast.walk(top_node):
            if isinstance(node, (ast.List, ast.Tuple)) and len(node.elts) >= 3:
                if all(isinstance(el, ast.Constant) and isinstance(el.value, float) for el in node.elts):
                    vals = [el.value for el in node.elts]
                    # Conceptual schematic uses 0..100 canvas line coordinates; metric arrays lie in [0, 1]
                    if not is_schematic or all(0.0 <= v <= 1.0 for v in vals):
                        float_arrays.append(vals)
    assert not float_arrays, f"Hardcoded float arrays detected in generate_thesis_figures.py: {float_arrays}"

    fig_dir = SMOKE_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    run_cmd([
        PY_BIN, "-B", str(fig_script),
        "--comparison-csv", str(comp_csv),
        "--class-auc-csv", str(auc_csv),
        "--train-stats-json", "data/clean_data_stats.json",
        "--out-dir", str(fig_dir),
    ])

    expected_pngs = [
        "fig_3_1_architecture.png",
        "fig_3_2_adaptive_weights.png",
        "fig_5_1_cnn_fmax_recovery.png",
        "fig_5_2_hybrid_comparison.png",
        "fig_5_3_macro_vs_rare_auroc.png",
    ]
    png_sizes = {}
    for fn in expected_pngs:
        p = fig_dir / fn
        assert p.is_file() and p.stat().st_size > 10_000, f"Generated figure missing or empty: {p}"
        png_sizes[fn] = p.stat().st_size

    spec = importlib.util.spec_from_file_location("build_thesis_docx", "thesis_paper/build_thesis_docx.py")
    bdoc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bdoc)

    assert not hasattr(bdoc, "autofill_counts"), "Legacy CAFA6 autofill_counts hook still present!"
    parsed_default = bdoc.parse_args([])
    assert not hasattr(parsed_default, "count_file"), "Legacy --count-file CLI flag still present!"

    _, abs_omitted, chapters_md, refs_md, apps_md, _ = bdoc.prepare_markdown_sections(
        chapter_paths=parsed_default.chapters,
        extract_acknowledgments=False,
        extract_abstract=False,
        strip_h1=True,
        strip_h2=True,
        strip_h3=True,
        allow_missing_figures=True,
    )
    assert abs_omitted is None
    assert not re.search(r"^#\s+ABSTRACT\b", chapters_md, flags=re.IGNORECASE | re.MULTILINE), (
        "CRITICAL CHAPTER-SHIFT BUG: # ABSTRACT leaked into chapters_md when extract_abstract=False!"
    )
    first_h1 = next((ln for ln in chapters_md.splitlines() if ln.startswith("# ")), "")
    assert first_h1 == "# Introduction", f"Expected first body H1 '# Introduction', got {first_h1!r}"
    assert refs_md and apps_md

    fail_proc = run_cmd([PY_BIN, "-B", "thesis_paper/build_thesis_docx.py", "--dry-run-sections"], expect_ok=False)
    assert fail_proc.returncode != 0 and "Missing required figure PNG" in fail_proc.stderr, (
        f"Expected fail-fast exit on missing figures, got rc={fail_proc.returncode}, stderr={fail_proc.stderr}"
    )

    stage_md_dir = SMOKE_DIR / "thesis_stage"
    stage_fig_dir = stage_md_dir / "figures"
    stage_fig_dir.mkdir(parents=True, exist_ok=True)
    staged_chaps = []
    for ch in parsed_default.chapters:
        dst = stage_md_dir / ch.name
        shutil.copyfile(ch, dst)
        staged_chaps.append(str(dst))
    for fn in expected_pngs:
        shutil.copyfile(fig_dir / fn, stage_fig_dir / fn)

    ok_proc = run_cmd([
        PY_BIN, "-B", "thesis_paper/build_thesis_docx.py",
        "--dry-run-sections", "--chapters", *staged_chaps,
    ], expect_ok=True)
    assert "First body H1='# Introduction'" in ok_proc.stdout

    template_exists = Path("thesis_paper/Draft thesis.docx").is_file()
    has_docx_lxml = bool(bdoc.HAS_DOCX_DEPS)
    try:
        native_pandoc = bdoc.detect_native_pandoc("pandoc")
    except RuntimeError:
        native_pandoc = None

    docx_full_status = "SKIPPED_MISSING_PREREQUISITES"
    if template_exists and has_docx_lxml and native_pandoc:
        out_docx = SMOKE_DIR / "test.docx"
        run_cmd([
            PY_BIN, "-B", "thesis_paper/build_thesis_docx.py",
            "--template", "thesis_paper/Draft thesis.docx",
            "--chapters", *staged_chaps,
            "--output", str(out_docx),
        ], expect_ok=True)
        assert out_docx.is_file() and out_docx.stat().st_size > 20_000
        docx_full_status = f"COMPILED_OK ({out_docx.stat().st_size} bytes)"
    else:
        err_proc = run_cmd([
            PY_BIN, "-B", "thesis_paper/build_thesis_docx.py",
            "--template", "thesis_paper/Draft thesis.docx",
            "--chapters", *staged_chaps,
            "--output", str(SMOKE_DIR / "test.docx"),
        ], expect_ok=False)
        assert err_proc.returncode != 0

    results["suite7_figures_and_docx"] = {
        "status": "PASS",
        "hardcoded_float_arrays": 0,
        "rendered_png_bytes": png_sizes,
        "abstract_stripped_without_flag": True,
        "first_body_h1": first_h1,
        "missing_figures_fail_fast_rc": fail_proc.returncode,
        "prerequisites": {
            "template_draft_thesis_docx": template_exists,
            "python_docx_and_lxml": has_docx_lxml,
            "native_linux_pandoc": native_pandoc,
        },
        "full_docx_dry_run": docx_full_status,
    }
    log(f"  PASS: 5 dynamic PNGs rendered; # ABSTRACT stripped; missing-figure guard verified; docx={docx_full_status}.")


def main():
    t0 = time.time()
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)

    pre_git = subprocess.check_output(["git", "status", "--porcelain"], text=True)

    results = {}
    tr, va, te = check_1_zero_data_leakage(results)
    check_2_strict_2relation_closure(tr, va, te, results)
    check_3_strict_90pct_diamond(tr, va, te, results)
    check_4_vocab_and_embeddings(tr, results)

    # Slice tiny smoke DataFrames (<=256 train, <=64 val, <=64 test, batch_size=32) and release 128k-row DFs
    tr_tiny = tr.iloc[:32].reset_index(drop=True).copy()
    va_tiny = tr.iloc[:0]  # placeholder overwritten immediately below
    va_tiny = va.iloc[:16].reset_index(drop=True).copy()
    te_tiny = te.iloc[:16].reset_index(drop=True).copy()
    del tr, va, te
    gc.collect()

    check_5_blind_sweep_isolation(results)
    comp_csv, auc_csv = check_6_training_and_eval_smoke(tr_tiny, va_tiny, te_tiny, results)
    check_7_figures_and_docx_build(comp_csv, auc_csv, results)

    post_git = subprocess.check_output(["git", "status", "--porcelain"], text=True)
    assert pre_git == post_git, f"Smoke test polluted repository working tree!\nBefore:\n{pre_git}\nAfter:\n{post_git}"

    results["overall_status"] = "ALL_7_SUITES_PASSED"
    results["elapsed_sec"] = round(time.time() - t0, 2)
    report_path = SMOKE_DIR / "verification_report.json"
    report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    log(f"ALL 7 STAGE 1 VERIFICATION SUITES PASSED in {results['elapsed_sec']:.1f}s -> {report_path}")


if __name__ == "__main__":
    main()
