#!/usr/bin/env python3
"""Phase 4: paired semantic-embedding robustness + confidence calibration.

Use from the PAD-LLM-main repository root, with this file saved as
phase4_robustness.py.

Example:
  python phase4_robustness.py --smoke-test
  python phase4_robustness.py --check-only --b4-root /content/drive/MyDrive/PAD_LLM_main/phase3/b4
  python phase4_robustness.py --fold GOAT --b4-root /content/drive/MyDrive/PAD_LLM_main/phase3/b4 \
    --output-root /content/drive/MyDrive/PAD_LLM_main/phase4/robustness
  python phase4_robustness.py --b4-root /content/drive/MyDrive/PAD_LLM_main/phase3/b4 \
    --output-root /content/drive/MyDrive/PAD_LLM_main/phase4/robustness

This script does NO CNN/detector training. It reproduces B5's held-out test
population and its disjoint clean known-only calibration partition, then
perturbs only the 3952 x 16 item-label embedding input. The B4 genre matrix
remains clean: this is a targeted *embedding* shift experiment, not a full
simulation of corrupted raw metadata or genre descriptors.

For each fold, one fixed clean calibration fits both the B5 prototype-distance
rejection thresholds and a scalar temperature for the binary detector. The
unknown family NEVER enters calibration. The same evaluation users are scored
under every corruption level; reported differences are paired comparisons.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR if (SCRIPT_DIR / "phase3").is_dir() else SCRIPT_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FOLDS = ("GOAT", "ItemAE", "WRMF_SGD", "Random", "Average", "Bandwagon")
MODES = ("missing", "shuffled")
DEFAULT_LEVELS = (0.0, 0.1, 0.2, 0.3, 0.5)
SEED = 42


def atomic_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def corrupt_embedding(clean: torch.Tensor, mode: str, fraction: float, seed: int):
    """Return altered semantic input and affected item IDs, with nested masks.

    For the same seed, increasing q changes a superset of the item IDs.
    'missing' zeroes item embeddings; 'shuffled' swaps only the selected
    embeddings using a rotation of a seeded permutation (no identical index).
    """
    if mode not in MODES:
        raise ValueError(f"Invalid mode {mode}")
    if not (0 <= fraction <= 1):
        raise ValueError("fraction must be in [0,1]")
    n, dim = clean.shape
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    n_bad = int(round(n * fraction))
    selected = order[:n_bad]
    result = clean.clone()
    if n_bad:
        ids = torch.as_tensor(selected, device=clean.device, dtype=torch.long)
        if mode == "missing":
            result[ids] = 0
        elif n_bad > 1:
            donors = torch.as_tensor(np.roll(selected, 1).copy(), device=clean.device, dtype=torch.long)
            result[ids] = clean[donors]
    return result, selected.tolist()


def ece_score(labels: np.ndarray, probabilities: np.ndarray, bins: int = 15):
    """Multibin calibration error for binary probabilities on known classes."""
    p = np.asarray(probabilities, dtype=float)
    y = np.asarray(labels, dtype=float)
    if len(p) == 0 or np.any((p < 0) | (p > 1)):
        raise ValueError("invalid probabilities")
    digit = np.minimum((p * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        mask = digit == b
        if np.any(mask):
            total += float(np.mean(mask)) * abs(float(np.mean(p[mask])) - float(np.mean(y[mask])))
    return total


def calibration_metrics(labels: np.ndarray, probabilities: np.ndarray):
    return {
        "brier": float(np.mean((probabilities - labels) ** 2)),
        "ece_15": ece_score(labels, probabilities),
        "negative_log_likelihood": float(np.mean(
            -labels * np.log(np.clip(probabilities, 1e-12, 1.0))
            -(1.0-labels) * np.log(np.clip(1-probabilities, 1e-12, 1.0)))),
    }


def fit_temperature(logits: torch.Tensor, known_binary_labels: np.ndarray) -> float:
    """Fit a single post-hoc temperature on clean known-class calibration data.

    This calibrates the downstream detector probabilities, NOT B5's distance
    rejection thresholds and does not modify any model weights.
    """
    x = logits.detach().cpu().double().flatten()
    y = torch.tensor(known_binary_labels, dtype=torch.double)
    if x.numel() != y.numel() or len(np.unique(known_binary_labels)) != 2:
        raise ValueError("temperature calibration must have both known classes")
    log_t = torch.zeros((), dtype=torch.double, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.2, max_iter=100, tolerance_grad=1e-9)

    def closure():
        optimizer.zero_grad()
        t = torch.exp(log_t).clamp(min=0.05, max=20.0)
        loss = F.binary_cross_entropy_with_logits(x / t, y)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.exp(log_t.detach()).clamp(0.05, 20.0).item())


def safe_div(n: int, d: int):
    return float(n / d) if d else None


def detection_metrics(truth: np.ndarray, pred: np.ndarray, r5):
    metrics = r5.three_state_metrics(truth, pred)
    genuine, known, unseen = truth == 0, truth == 1, truth == 2
    tp = int(np.count_nonzero((pred != 0) & unseen))
    fp = int(np.count_nonzero((pred != 0) & genuine))
    fn = int(np.count_nonzero((pred == 0) & unseen))
    metrics.update({
        "heldout_any_alert_recall": safe_div(tp, int(np.sum(unseen))),
        "heldout_any_alert_precision_vs_genuine": safe_div(tp, tp + fp),
        "heldout_any_alert_f1_vs_genuine": safe_div(2 * tp, 2 * tp + fp + fn),
        "false_alert_rate_on_genuine": safe_div(fp, int(np.sum(genuine))),
        "heldout_missed_as_normal": fn,
        "heldout_flagged_as_known_malicious": int(np.count_nonzero((pred == 1) & unseen)),
        "heldout_flagged_as_unknown": int(np.count_nonzero((pred == 2) & unseen)),
    })
    return metrics


def build_b5_partitions(held_out: str, r5):
    """Reproduce the B5 test and known-only calibration partitions exactly."""
    from data_clean.ml_1m_attack_data_clean import create_loao_split

    split = create_loao_split(
        normal_file=str(ROOT / "data/ml-1m/user_item_rating.txt"),
        attack_file1=str(ROOT / "attack_data/ml-1m/Sur-ItemAE_fake_data_best.npz"),
        attack_file2=str(ROOT / "attack_data/ml-1m/Sur-WeightedMF-sgd_fake_data_best.npz"),
        attack_file3=str(ROOT / "attack_data/ml-1m/posion_data.txt"),
        held_out_attack=held_out,
        proportion=r5.TEST_POOL_RATIO,
        seed=r5.SEED,
    )
    if held_out in split["train_attack_families"]:
        raise AssertionError("Leakage: held-out family present in training")
    genuine = split["genuine_test"]
    cal_norm, eval_norm = r5.stratified_parts(genuine, r5.VALIDATION_FRACTION, r5.SEED + 100)
    cal_parts, eval_parts = [cal_norm], [eval_norm]
    truth_parts = [np.zeros(len(eval_norm), dtype=np.int64)]

    for i, family in enumerate(x for x in r5.FOLDS if x != held_out):
        users = split["test_by_attack"][family]
        users = users[users[:, -1] == 1]
        cal_k, eval_k = r5.stratified_parts(users, r5.VALIDATION_FRACTION, r5.SEED + 101 + i)
        cal_parts.append(cal_k)
        eval_parts.append(eval_k)
        truth_parts.append(np.ones(len(eval_k), dtype=np.int64))

    unseen = split["test_by_attack"][held_out]
    unseen = unseen[unseen[:, -1] == 1]
    eval_parts.append(unseen)
    truth_parts.append(np.full(len(unseen), 2, dtype=np.int64))
    cal = np.concatenate(cal_parts)
    ev = np.concatenate(eval_parts)
    truth = np.concatenate(truth_parts)
    assert len(ev) == len(truth)
    assert np.all(np.isin(cal[:, -1], [0, 1]))
    assert int(np.sum(truth == 2)) == len(unseen)
    return cal, ev, truth


def load_models(fold: str, b4_root: Path, device, r5, genre_matrix):
    from detection_model import DetectionModel
    cnn = r5.b4.CNN3DRepresentationB4(
        device, r5.ITEM_COUNT, r5.SEMANTIC_DIM, r5.PERFORMER_HEADS,
        gate_variant="B4", genre_matrix=genre_matrix,
    ).to(device)
    cnn_path = b4_root / fold / "cnn/cnn_final.pth"
    det_path = b4_root / fold / "detector/detector_final.pth"
    try:
        weights = torch.load(cnn_path, map_location=device, weights_only=True)
    except TypeError:
        weights = torch.load(cnn_path, map_location=device)
    cnn.load_state_dict(weights, strict=True)
    cnn.eval()
    detector = DetectionModel().to(device)
    with torch.no_grad():
        detector(torch.zeros((1, 64), device=device))
    try:
        weights = torch.load(det_path, map_location=device, weights_only=True)
    except TypeError:
        weights = torch.load(det_path, map_location=device)
    detector.load_state_dict(weights, strict=True)
    detector.eval()
    return cnn, detector


def evaluate_fold(fold: str, idx: int, r5, args, base_embeddings: torch.Tensor, genre_matrix):
    from utils import load_item_label_data
    device = r5.get_device()
    cnn, detector = load_models(fold, args.b4_root, device, r5, genre_matrix)
    calibration, evaluation, truth = build_b5_partitions(fold, r5)
    item_embeddings = base_embeddings.to(device)
    print(f"[P4 {fold}] clean calibration={len(calibration)}, eval={len(evaluation)} device={device}", flush=True)

    # Calibrate ONCE per fold, using only clean known profiles.
    cal_features = r5.features_in_batches(cnn, calibration[:, :-1], item_embeddings, device, batch_size=args.batch_size)
    cal_logits = r5.detector_logits(detector, cal_features, device)
    head = r5.b5.PrototypeOpenSetHead(cnn.class_prototypes, r5.BINARY_THRESHOLD)
    distances = head.calibrate(cal_features, torch.from_numpy(calibration[:, -1]), r5.KNOWN_COVERAGE)
    temp = fit_temperature(cal_logits, calibration[:, -1].astype(int))

    clean_predictions = None
    results = []
    for mode in args.modes:
        for q in args.levels:
            # One canonical clean baseline; the mode is irrelevant at q = 0.
            if q == 0 and mode != args.modes[0]:
                continue
            seed = SEED + 1000 * idx + (17 if mode == "missing" else 71)
            label = f"{mode}_{int(round(100*q)):02d}pct" if q else "clean_00pct"
            destination = args.output_root / fold / (label + ".json")
            if destination.exists() and not args.force:
                saved = json.loads(destination.read_text(encoding="utf8"))
                # For paired decision flips, recover the clean predictions.
                if q == 0:
                    clean_predictions = np.asarray(saved["predictions"], dtype=int)
                results.append(saved)
                print(f"[P4 {fold}] SKIP {label} (already saved)", flush=True)
                continue
            corrupted, affected = corrupt_embedding(item_embeddings, mode, q, seed)
            features = r5.features_in_batches(cnn, evaluation[:, :-1], corrupted, device, batch_size=args.batch_size)
            logits = r5.detector_logits(detector, features, device)
            with torch.no_grad():
                pred = head.predict(features, logits)["predictions"].cpu().numpy().astype(int)
            metrics = detection_metrics(truth, pred, r5)
            if q == 0:
                # This must reproduce B5's exact clean three-state confusion
                # matrix before we interpret any corruption-induced changes.
                baseline_file = args.b5_root / fold / "b5_results.json"
                if baseline_file.is_file():
                    expected = json.loads(baseline_file.read_text(encoding="utf8"))
                    observed_cm = metrics["confusion_matrix_rows_truth_cols_prediction"]
                    expected_cm = expected["confusion_matrix_rows_truth_cols_prediction"]
                    if observed_cm != expected_cm:
                        raise RuntimeError(
                            f"Clean Phase 4 confusion matrix differs from saved B5 for {fold}. "
                            "Check dataset, semantic embeddings, checkpoints and code versions first. "
                            f"Expected {expected_cm}, observed {observed_cm}.")
                    print(f"[P4 {fold}] Clean baseline exactly matches saved B5.", flush=True)
                else:
                    print(f"[P4 {fold}] WARNING: No B5 baseline at {baseline_file}; "
                          "clean consistency could not be verified.", flush=True)
            if q == 0:
                clean_predictions = pred.copy()
            if clean_predictions is None:
                raise RuntimeError("Run q=0 first to establish paired clean baseline")
            metrics.update({
                "decision_flip_rate": float(np.mean(pred != clean_predictions)),
                "genuine_flip_rate": float(np.mean(pred[truth == 0] != clean_predictions[truth == 0])),
                "heldout_flip_rate": float(np.mean(pred[truth == 2] != clean_predictions[truth == 2])),
            })
            known_mask = truth < 2
            binary_y = truth[known_mask].astype(int)
            raw_probs = torch.sigmoid(logits[known_mask]).numpy()
            scaled_probs = torch.sigmoid(logits[known_mask] / temp).numpy()
            metrics["calibration_raw_known_eval"] = calibration_metrics(binary_y, raw_probs)
            metrics["calibration_temperature_scaled_known_eval"] = calibration_metrics(binary_y, scaled_probs)
            payload = {
                "fold": fold,
                "mode": "clean" if q == 0 else mode,
                "corruption_fraction_requested": q,
                "fraction_of_items_corrupted": len(affected) / r5.ITEM_COUNT,
                "affected_item_ids_zero_based": affected,
                "seed": seed,
                "unknown_family_in_calibration": False,
                "calibration_semantics": "clean item-label embeddings; no held-out attack family",
                "corrupted_input": "item-label embedding tensor ONLY; fixed B4 genre matrix",
                "known_coverage": r5.KNOWN_COVERAGE,
                "prototype_distance_thresholds": distances.detach().cpu().tolist(),
                "binary_decision_threshold": r5.BINARY_THRESHOLD,
                "temperature_fit_on_clean_known_calibration": temp,
                "calibration_size": len(calibration),
                "eval_size": len(evaluation),
                "metrics": metrics,
                "predictions": pred.tolist(),
            }
            atomic_json(destination, payload)
            results.append(payload)
            print(f"[P4 {fold}] {label}: held-out any-alert={100*metrics['heldout_any_alert_recall']:.1f}%, "
                  f"unknown-recall={100*metrics['unknown_attack_recall']:.1f}%, "
                  f"genuine false-alert={100*metrics['false_alert_rate_on_genuine']:.1f}%", flush=True)
    del cnn, detector
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return results


def build_summary(output: Path):
    rows = []
    for fold in FOLDS:
        for f in (output / fold).glob("*.json"):
            if not any(f.name.startswith(k) for k in ("clean_", "missing_", "shuffled_")):
                continue
            x = json.loads(f.read_text(encoding="utf8"))
            m = x["metrics"]
            rows.append({
                "fold": x["fold"], "condition": x["mode"], "q": x["corruption_fraction_requested"],
                "unknown_recall": m["unknown_attack_recall"], "unknown_precision": m["unknown_flag_precision"],
                "heldout_any_alert_recall": m["heldout_any_alert_recall"],
                "heldout_any_alert_f1_vs_genuine": m["heldout_any_alert_f1_vs_genuine"],
                "genuine_false_alert_rate": m["false_alert_rate_on_genuine"],
                "known_recall": m["known_attack_recall"],
                "normal_accuracy": m["normal_accuracy"],
                "decision_flip_rate": m["decision_flip_rate"],
                "raw_ece": m["calibration_raw_known_eval"]["ece_15"],
                "scaled_ece": m["calibration_temperature_scaled_known_eval"]["ece_15"],
                "raw_brier": m["calibration_raw_known_eval"]["brier"],
                "scaled_brier": m["calibration_temperature_scaled_known_eval"]["brier"],
                "temperature": x["temperature_fit_on_clean_known_calibration"],
            })
    rows.sort(key=lambda z: (FOLDS.index(z["fold"]), z["q"], z["condition"]))
    if not rows:
        return
    path = output / "phase4_summary.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)
    print(f"[P4] Summary ({len(rows)} rows): {path}")


def smoke_test():
    torch.manual_seed(4)
    x = torch.arange(200, dtype=torch.float32).reshape(20, 10)
    a, ai = corrupt_embedding(x, "missing", 0.2, seed=45)
    b, bi = corrupt_embedding(x, "missing", 0.5, seed=45)
    assert set(ai).issubset(bi) and len(ai) == 4 and len(bi) == 10
    assert torch.all(a[ai] == 0) and torch.equal(x, corrupt_embedding(x, "missing", 0, 12)[0])
    s, si = corrupt_embedding(x, "shuffled", 0.3, 45)
    assert len(si) == 6 and torch.all(s[si] != x[si])
    assert abs(ece_score(np.array([0., 1.]), np.array([0.0, 1.0]))) < 1e-8
    logits = torch.tensor([-3, -2, 2, 3] * 10, dtype=torch.float32)
    labels = np.array([0, 0, 1, 1] * 10)
    temp = fit_temperature(logits, labels)
    assert 0.05 <= temp <= 20.0
    print("[SMOKE PASS] Paired semantic-embedding corruption, metrics, temperature scaling; NO model training.")


def main():
    parser = argparse.ArgumentParser(description="Phase 4: metadata embedding corruption + known-only calibration")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--fold", choices=FOLDS, default=None)
    parser.add_argument("--max-folds", type=int, default=6)
    parser.add_argument("--b4-root", type=Path, default=Path("/content/drive/MyDrive/PAD_LLM_main/phase3/b4"))
    parser.add_argument("--output-root", type=Path, default=Path("/content/drive/MyDrive/PAD_LLM_main/phase4/robustness"))
    parser.add_argument("--b5-root", type=Path, default=Path("/content/drive/MyDrive/PAD_LLM_main/phase3/b5"))
    parser.add_argument("--levels", type=float, nargs="+", default=list(DEFAULT_LEVELS))
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--force", action="store_true", help="Recompute existing result files")
    args = parser.parse_args()
    if args.smoke_test:
        smoke_test()
        return
    if any(not (0 <= q <= 1) for q in args.levels):
        parser.error("Corruption levels must lie between 0 and 1")
    args.levels = sorted(set([0.0] + args.levels))
    if not (1 <= args.max_folds <= 6):
        parser.error("max-folds must be in range 1..6")

    from phase3 import run_phase3_B5 as r5
    selected = [args.fold] if args.fold else FOLDS[:args.max_folds]
    r5.preflight(max(FOLDS.index(f) for f in selected) + 1, args.b4_root)
    if args.check_only:
        print(f"[CHECK PASS] B4 weights and MovieLens data present for {len(selected)} selected fold(s)")
        return
    from utils import load_item_label_data
    clean = torch.as_tensor(
        load_item_label_data(str(ROOT / "data/ml-1m/movies.dat"), r5.ITEM_COUNT),
        dtype=torch.float32,
    )
    if tuple(clean.shape) != (r5.ITEM_COUNT, r5.SEMANTIC_DIM):
        raise RuntimeError(f"Unexpected item semantic embedding shape: {tuple(clean.shape)}")
    genres = r5.b4.B3.load_movie_genres(ROOT / "data/ml-1m/movies.dat", r5.ITEM_COUNT)
    print(f"[P4] B4 is frozen. Modes={args.modes}, levels={args.levels}, folds={selected}")
    for idx, fold in enumerate(selected):
        evaluate_fold(fold, FOLDS.index(fold), r5, args, clean, genres)
        build_summary(args.output_root)
    print(f"[P4] Completed. Inspect {args.output_root / 'phase4_summary.csv'}")


if __name__ == "__main__":
    main()
