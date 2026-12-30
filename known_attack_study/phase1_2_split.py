#!/usr/bin/env python3
"""Freeze one known-attack MovieLens-1M benchmark (no model training).

Preserves the original attack algorithms; only the caller's data split changes.
Pre-generated ItemAE, WRMF+SGD and GOAT provenance remains unverified.
Run from a separate clone; store the output bundle on mounted Google Drive.
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
import scipy

N_ITEMS = 3952
SEED = 42
FAMILIES = ("Genuine", "Random", "Average", "Bandwagon",
            "ItemAE", "WRMF+SGD", "GOAT")
PATHS = {
    "genuine": "data/ml-1m/user_item_rating.txt",
    "movies": "data/ml-1m/movies.dat",
    "semantics": "data/ml-1m/movies.dat_t5_svd_16d.pt",
    "itemae": "attack_data/ml-1m/Sur-ItemAE_fake_data_best.npz",
    "wrmf_sgd": "attack_data/ml-1m/Sur-WeightedMF-sgd_fake_data_best.npz",
    "goat": "attack_data/ml-1m/posion_data.txt",
    "code_1": "attack/Random_attack.py",
    "code_2": "attack/Average_attack.py",
    "code_3": "attack/Sybil_Attack.py",
}
PARTITIONS = ("train", "dev", "calibration", "test")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_audit(root, audit_path):
    audit = json.loads(audit_path.read_text())
    require(audit["status"] in ("PASS", "REVIEW_WARNINGS") and
            not audit["errors"], "Phase 1.1 has unresolved execution errors")
    files = {}
    for key, rel in PATHS.items():
        path = root / rel
        digest = sha(path)
        require(audit["files"][key]["path"] == rel and
                audit["files"][key]["sha256"] == digest,
                f"Source changed since Phase 1.1: {rel}. Re-audit before proceeding.")
        files[rel] = digest
    require(audit["data"]["semantics"]["shape"] == [N_ITEMS, 16] and
            audit["data"]["semantics"]["finite"],
            "Semantic cache shape or finite-value check failed in audit")
    return audit, files


def triplets(path, delimiter, one_based, genuine):
    a = np.loadtxt(path, delimiter=delimiter, dtype=np.float64, ndmin=2)
    require(a.shape[1] == 3 and np.isfinite(a).all(),
            f"Invalid triplets: {path.name}")
    require(np.equal(a, np.floor(a)).all(), f"Noninteger triplets: {path.name}")
    u, i, r = a.T.astype(np.int64)
    i -= int(one_based)
    require(i.min() >= 0 and i.max() < N_ITEMS, f"Out-of-range items: {path.name}")
    require(u.min() >= int(one_based), f"Out-of-range user IDs: {path.name}")
    require(np.isin(r, [1, 2, 3, 4, 5] if genuine else [1]).all(),
            f"Unexpected rating values: {path.name}")
    ids, inv = np.unique(u, return_inverse=True)
    keys = inv * N_ITEMS + i
    require(np.unique(keys).size == keys.size, f"Duplicate pairs: {path.name}")
    raw = np.zeros((len(ids), N_ITEMS), dtype=np.uint8)
    raw[inv, i] = r
    return raw, ids


def external_npz(path):
    with np.load(path, allow_pickle=False) as z:
        require({"data", "indices", "indptr", "shape"}.issubset(z.files),
                f"Missing CSR components: {path.name}")
        m = csr_matrix((z["data"], z["indices"], z["indptr"]),
                       shape=tuple(z["shape"]))
    m.check_format(full_check=True)
    require(m.shape[1] == N_ITEMS and np.isfinite(m.data).all(),
            f"Invalid item dimension or values: {path.name}")
    require(np.isin(m.data, [0, 1]).all(), f"Nonbinary attack values: {path.name}")
    m.sum_duplicates()
    m.eliminate_zeros()
    require(np.all(m.data == 1), f"Repeated positive entries: {path.name}")
    return m.toarray().astype(np.uint8), np.arange(m.shape[0], dtype=np.int64)


def partition(n, rng, genuine):
    order = rng.permutation(n)
    if genuine:
        a, b, c = int(.60*n), int(.10*n), int(.15*n)
        counts = (a, b, c, n-a-b-c)
        names = PARTITIONS
    else:
        a, b = int(.70*n), int(.10*n)
        counts = (a, b, n-a-b)
        names = ("train", "dev", "test")
    require(min(counts) > 0, "A partition is empty")
    result = np.empty(n, dtype="<U11")
    start = 0
    for name, count in zip(names, counts):
        result[order[start:start+count]] = name
        start += count
    return result


def generate_heuristics(root, train_raw):
    # Legacy generator input has a trailing class label; never expose that
    # column as a feature. Use only genuine TRAIN rows to derive statistics.
    sys.path.insert(0, str(root))
    from attack.Random_attack import prepare_data_with_random_attack
    from attack.Average_attack import prepare_data_with_average_attack
    from attack.Sybil_Attack import prepare_data_with_sybil_attack

    data = np.column_stack((train_raw.astype(np.float32),
                            np.zeros(len(train_raw), dtype=np.float32)))
    pools = {}
    for j, (name, fun) in enumerate(zip(FAMILIES[1:4], (
            prepare_data_with_random_attack, prepare_data_with_average_attack,
            prepare_data_with_sybil_attack))):
        np.random.seed(SEED + 100 + j)
        result = fun(data, 0.20, 0.0418)
        require(result.shape[1] == N_ITEMS + 1 and
                np.all(result[:, -1] == 1) and
                np.isin(result[:, :-1], [0, 1]).all(),
                f"Legacy generator returned invalid features/labels: {name}")
        x = result[:, :-1].astype(np.uint8)
        pools[name] = x, np.arange(len(x), dtype=np.int64)
    return pools


def metadata_mask(path):
    mask = np.zeros(N_ITEMS, dtype=bool)
    for line in path.read_text(encoding="latin-1").splitlines():
        row = line.split("::")
        require(len(row) == 3, "Malformed movie metadata")
        idx = int(row[0]) - 1
        require(0 <= idx < N_ITEMS and not mask[idx], "Invalid movie metadata ID")
        mask[idx] = True
    return mask


def make_benchmark(root, audit_path, out):
    require(not out.exists(), f"Refusing to overwrite an existing split: {out}")
    audit, files = verify_audit(root, audit_path)
    raw, ids = triplets(root/PATHS["genuine"], ",", False, True)
    require(np.array_equal(ids, np.arange(len(ids))), "Genuine IDs not consecutive")
    rng_g = np.random.default_rng(SEED)
    gp = partition(len(ids), rng_g, True)
    pools = {"Genuine": ((raw > 0).astype(np.uint8), ids)}
    train_raw = raw[gp == "train"]
    pools.update(generate_heuristics(root, train_raw))
    pools["ItemAE"] = external_npz(root/PATHS["itemae"])
    pools["WRMF+SGD"] = external_npz(root/PATHS["wrmf_sgd"])
    pools["GOAT"] = triplets(root/PATHS["goat"], None, True, False)
    metadata = metadata_mask(root/PATHS["movies"])

    X, families, source_ids, partitions, labels, hashes = [], [], [], [], [], []
    seen = set()
    coverage = {}
    for k, name in enumerate(FAMILIES):
        x, sid = pools[name]
        require(x.ndim == 2 and x.shape[1] == N_ITEMS and
                x.dtype == np.uint8 and np.isin(x, [0, 1]).all(),
                f"Invalid binary matrix: {name}")
        require(len(sid) == len(x) == len(np.unique(sid)),
                f"Duplicate source IDs: {name}")
        p = gp if k == 0 else partition(
            len(x), np.random.default_rng(SEED + 200 + k), False)
        length = x.sum(axis=1)
        require(np.all(length > 0), f"Empty profiles: {name}")
        hh = [hashlib.sha256(row.tobytes()).hexdigest() for row in x]
        require(len(set(hh)) == len(hh) and not seen.intersection(hh),
                f"Exact binary-profile duplicate detected in or before {name}; stop and review.")
        seen.update(hh)
        coverage[name] = {
            "median_interactions": float(np.median(length)),
            "profiles_touching_missing_metadata": int(
                np.count_nonzero(x[:, ~metadata].any(axis=1))),
        }
        X.append(x)
        families.extend([name]*len(x))
        source_ids.extend(sid.tolist())
        partitions.extend(p.tolist())
        labels.extend([int(k != 0)]*len(x))
        hashes.extend(hh)
    X = np.concatenate(X, axis=0)
    family = np.asarray(families, dtype="<U12")
    source_id = np.asarray(source_ids, dtype=np.int64)
    split = np.asarray(partitions, dtype="<U11")
    y = np.asarray(labels, dtype=np.uint8)
    profile_hash = np.asarray(hashes, dtype="<U64")
    require(len(np.unique(profile_hash)) == len(X), "Profile collision")
    require(np.all(y[split == "calibration"] == 0), "Calibration must be genuine-only")
    require(np.array_equal(y, (family != "Genuine").astype(np.uint8)), "Label mismatch")

    # Use identical genuine negatives and equal positive counts across families
    # for per-family F1 at a prespecified 10% attack prevalence (rounded).
    # Retain the whole reserved pool; 1% prevalence is a fixed secondary slice.
    # Indices are sampled without scores or test performance.
    selection = {}
    evaluation = {}
    for name in ("dev", "test"):
        genuine_indices = np.flatnonzero((split == name) & (y == 0))
        ng = len(genuine_indices)
        for pct in (10, 1):
            size = max(1, round(ng * pct/(100-pct)))
            mask = np.zeros(len(X), dtype=bool)
            mask[genuine_indices] = True
            for k, fam in enumerate(FAMILIES[1:], 1):
                candidate = np.flatnonzero((split == name) & (family == fam))
                require(len(candidate) >= size, f"Insufficient {name} samples for {fam}")
                # Same permutation for both prevalence slices; 1% is nested in 10%.
                order = np.random.default_rng(SEED + 300 + 10*(name == "test") + k).permutation(candidate)
                mask[order[:size]] = True
            selection[f"{name}_p{pct}"] = mask
            evaluation[f"{name}_p{pct}"] = {
                "genuine_shared": ng, "attack_per_family": size,
                "actual_per_family_prevalence": size/(ng+size),
            }

    counts = {f: {p: int(np.sum((family == f) & (split == p)))
                  for p in PARTITIONS} for f in FAMILIES}
    for fam in FAMILIES[1:]:
        require(all(counts[fam][p] > 0 for p in ("train", "dev", "test")),
                f"Missing known family in partition: {fam}")

    try:
        revision = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True,
            stderr=subprocess.DEVNULL).strip()
    except (subprocess.SubprocessError, FileNotFoundError):
        revision = None

    out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".phase1_2_", dir=out.parent))
    try:
        np.savez_compressed(stage/"benchmark.npz", X=X, y=y, family=family,
                            source_id=source_id, split=split,
                            profile_sha256=profile_hash, **selection)
        with (stage/"split_manifest.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["row_index", "family", "source_id", "split", "label",
                             "profile_sha256", *selection])
            for i in range(len(X)):
                writer.writerow([i, family[i], source_id[i], split[i], y[i],
                                 profile_hash[i], *(int(v[i]) for v in selection.values())])
        summary = {
            "status": "PASS_WITH_PROVENANCE_LIMITATION",
            "seed": SEED, "git_commit": revision,
            "numpy": np.__version__, "scipy": scipy.__version__,
            "phase1_1_audit_sha256": sha(audit_path),
            "phase1_1_git_commit": audit["repo"]["commit"],
            "split_script_sha256": sha(Path(__file__)),
            "input_file_sha256": files,
            "n_items": N_ITEMS, "n_profiles": len(X),
            "genuine_split_fractions": [0.60, 0.10, 0.15, 0.15],
            "attack_split_fractions_train_dev_test": [0.70, 0.10, 0.20],
            "heuristic_parameters": {
                "source": "raw genuine training partition only",
                "malicious_user_percentage": 0.20, "filler_percentage": 0.0418,
                "bandwagon_top_k": 10,
            },
            "preprocessing": "binary interaction masks; labels in separate array",
            "counts": counts, "evaluation": evaluation,
            "primary": "mean positive-class F1 across six family-specific "
                       "test_p10 slices with shared genuine negatives; "
                       "threshold calibrated to 1% FPR on genuine calibration rows only",
            "secondary": "5% calibration FPR, fixed 0.95 score cutoff, "
                         "1% prevalence slice; report actual test FPR",
            "metadata_missing_item_slots": int((~metadata).sum()),
            "metadata_coverage_by_family": coverage,
            "exact_binary_profile_duplicates": 0,
            "genuine_id_overlap": 0,
            "external_attack_provenance": {
                "ItemAE": "unverified", "WRMF+SGD": "unverified", "GOAT": "unverified",
            },
            "limitations": [
                "External pool generation may have used held-out genuine users.",
                "Exact row disjointness does not prove attack-template/source independence.",
                "Random and Average legacy algorithms binarize ratings; their main "
                "difference after binarization is their candidate item pool.",
                "Missing metadata slots retained; identical input for all variants.",
                "Only fixed known-attack benchmark claims are supported.",
            ],
            "artifacts_sha256": {f: sha(stage/f) for f in
                                 ("benchmark.npz", "split_manifest.csv")},
        }
        (stage/"phase1_2_summary.json").write_text(json.dumps(summary, indent=2)+"\n")
        require(not out.exists(), f"Output appeared during run: {out}")
        os.rename(stage, out)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    print("\nPHASE 1.2 — LOCKED KNOWN-ATTACK SPLIT")
    print("STATUS:", summary["status"])
    print("FAMILY           TRAIN   DEV   CALIBRATION   TEST")
    for f, c in counts.items():
        print(f"{f:15s} {c['train']:6d} {c['dev']:5d} {c['calibration']:13d} {c['test']:6d}")
    print("Exact binary duplicates across all sources: 0")
    print("Evaluation:", json.dumps(evaluation))
    print("External generation provenance: unverified (documented limitation)")
    print("Saved:", out)
    print("Manifest SHA-256:", summary["artifacts_sha256"]["split_manifest.csv"])
    print("No model training performed.")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--audit-json", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    make_benchmark(a.project_root.resolve(), a.audit_json.resolve(),
                   a.output_dir.resolve())


if __name__ == "__main__":
    main()

