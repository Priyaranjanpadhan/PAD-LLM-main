#!/usr/bin/env python3
"""NEW Phase 4 / H1: attack-family signature diagnostic (NOT CNN retraining).

Place at PAD-LLM-main/new_phase4/run_h1.py. Run from repository root.

  python new_phase4/run_h1.py --smoke-test
  python new_phase4/run_h1.py --check-only
  python -u new_phase4/run_h1.py --fold WRMF_SGD
  python -u new_phase4/run_h1.py

Existing phase4 semantic-robustness results and all phase3 B4/B5 weights
remain untouched. H1 tests whether known attack families are encoded in the
B4 representation and whether binary-classifier detection transfers to an
entirely held-out attack family at comparable false-positive budgets.

Protocol: EXACT B5 known-only calibration/evaluation partition:
- For each LOAO fold, all known attacks were in the original B4 training pool;
  the held-out family was excluded from B4 training.
- Our family-identity *diagnostic probe* is trained only on disjoint known-attack
  CALIBRATION profiles (five generator classes); it is evaluated on known-
  attack EVALUATION profiles. Held-out profiles never train the probe.
- A binary-score threshold targeting 5% calibration genuine FPR uses only
  genuine CALIBRATION scores. Its actual evaluation FPR is also reported.
- B4 and its detector are frozen; only a small linear diagnostic probe is fit.
- Results are descriptive. Above-chance family decoding is consistent with
  family-specific information in B4 features, but DOES NOT prove the malicious
  classifier uses those signatures causally.

Outputs: one folder per held-out attack under new_phase4/h1, including
JSON, per-family CSV, and cached embeddings (.npz) for H2/H3, plus summaries.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, f1_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FAMILIES = ("GOAT", "ItemAE", "WRMF_SGD", "Random", "Average", "Bandwagon")
SEED = 42
TARGET_FPR = 0.05
BINARY_THRESHOLD = 0.95


def default_b4_root() -> Path:
    candidates = [
        Path('/content/drive/MyDrive/PAD_LLM_main/phase3/b4'),
        Path('/content/drive/MyDrive/PAD-LLM/phase3/b4'),
        ROOT / 'phase3' / 'results' / 'b4',
    ]
    return next((p for p in candidates if p.is_dir()), candidates[0] if Path('/content').exists() else candidates[-1])


def default_output_root() -> Path:
    if Path('/content/drive/MyDrive/PAD_LLM_main').exists():
        return Path('/content/drive/MyDrive/PAD_LLM_main/new_phase4/h1')
    if Path('/content/drive/MyDrive/PAD-LLM').exists():
        return Path('/content/drive/MyDrive/PAD-LLM/new_phase4/h1')
    return ROOT / 'new_phase4' / 'results' / 'h1'


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def atomic_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def write_csv(path: Path, rows: List[dict], headers: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=headers, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float('nan')


def safe_ap(y: np.ndarray, p: np.ndarray) -> float:
    return float(average_precision_score(y, p)) if np.any(y == 1) else float('nan')


def genuine_threshold(scores: np.ndarray, target_fpr: float = TARGET_FPR) -> float:
    """Conservative threshold: > 95th percentile of genuine calibration scores.

    By using the next representable float, exact score ties cannot push
    calibration false-positive rate above its intended bound.
    """
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(scores) < 20 or not np.isfinite(scores).all():
        raise ValueError('Need >=20 finite genuine calibration scores')
    try:
        upper = np.quantile(scores, 1 - target_fpr, method='higher')
    except TypeError:  # older NumPy
        upper = np.quantile(scores, 1 - target_fpr, interpolation='higher')
    return float(np.nextafter(float(upper), np.inf))


def rating_descriptors(ratings: np.ndarray) -> np.ndarray:
    """Low-dimensional hand-crafted controls from raw ratings (not labels).

    Zeros mean no rating. These control features are NOT an extra deployed
    detector; they only help compare raw attack fingerprints with CNN features.
    """
    a = np.asarray(ratings, dtype=np.float32)
    present = a > 0
    n = present.sum(axis=1).astype(np.float32)
    safe_n = np.maximum(n, 1.)
    mean = (a * present).sum(axis=1) / safe_n
    variance = (((a - mean[:, None]) ** 2) * present).sum(axis=1) / safe_n
    histogram = np.stack([((np.rint(a) == k) & present).sum(axis=1) / safe_n for k in range(1, 6)], axis=1)
    ent = -(histogram * np.log(np.clip(histogram, 1.e-12, 1.))).sum(axis=1)
    out = np.column_stack((
        np.log1p(n), n / float(a.shape[1]), mean, np.sqrt(variance),
        histogram, ent, (a == 5).sum(axis=1) / safe_n,
        (a >= 4).sum(axis=1) / safe_n, ((a <= 2) & present).sum(axis=1) / safe_n,
    ))
    return out.astype(np.float32)


def family_probe(x_train: np.ndarray, y_train: np.ndarray,
                 x_eval: np.ndarray, y_eval: np.ndarray) -> dict:
    """Five-way known-family probe, fitted ONLY on known calibration samples."""
    y_train = np.asarray(y_train)
    y_eval = np.asarray(y_eval)
    classes = np.unique(y_train)
    if len(classes) < 2 or len(set(y_eval).difference(set(classes))) > 0:
        raise ValueError('Probe requires all known families in calibration')
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=1200, class_weight='balanced', random_state=SEED),
    )
    model.fit(x_train, y_train)
    pred = model.predict(x_eval)
    return {
        'accuracy': float(accuracy_score(y_eval, pred)),
        'balanced_accuracy': float(balanced_accuracy_score(y_eval, pred)),
        'macro_f1': float(f1_score(y_eval, pred, labels=classes, average='macro', zero_division=0)),
        'chance_balanced_accuracy': 1.0 / len(classes),
        'majority_eval_accuracy': float(max(np.mean(y_eval == c) for c in np.unique(y_eval))),
        'calibration_count': int(len(y_train)),
        'evaluation_count': int(len(y_eval)),
        'families': classes.tolist(),
    }


def group_score_metrics(scores: np.ndarray, genuine_scores: np.ndarray,
                        fixed_threshold: float, calibrated_threshold: float) -> dict:
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    genuine_scores = np.asarray(genuine_scores, dtype=np.float64).reshape(-1)
    labels = np.r_[np.zeros(len(genuine_scores), dtype=np.int8), np.ones(len(scores), dtype=np.int8)]
    probs = np.r_[genuine_scores, scores]
    return {
        'n_profiles': int(len(scores)),
        'mean_score': float(np.mean(scores)),
        'median_score': float(np.median(scores)),
        'score_q10': float(np.quantile(scores, .1)),
        'score_q90': float(np.quantile(scores, .9)),
        'recall_at_0.95': float(np.mean(scores >= fixed_threshold)),
        'recall_at_calibrated_5pct_fpr': float(np.mean(scores >= calibrated_threshold)),
        'auroc_vs_same_genuine': safe_auc(labels, probs),
        'ap_vs_same_genuine': safe_ap(labels, probs),
        'ap_random_baseline_prevalence': float(len(scores) / len(probs)),
    }


def validate_files(root: Path, folds: List[str]) -> None:
    needed = [
        ROOT / 'phase3' / 'run_phase3_B5.py',
        ROOT / 'phase3' / 'main_phase3_B5.py',
        ROOT / 'phase3' / 'main_phase3_B4.py',
        ROOT / 'data/ml-1m/user_item_rating.txt',
        ROOT / 'data/ml-1m/movies.dat',
        ROOT / 'attack_data/ml-1m/Sur-ItemAE_fake_data_best.npz',
        ROOT / 'attack_data/ml-1m/Sur-WeightedMF-sgd_fake_data_best.npz',
        ROOT / 'attack_data/ml-1m/posion_data.txt',
    ]
    for fold in folds:
        needed.extend([root / fold / 'cnn' / 'cnn_final.pth', root / fold / 'detector' / 'detector_final.pth'])
    missing = [str(p) for p in needed if not p.is_file()]
    if missing:
        raise FileNotFoundError('Missing Phase 3 prerequisites:\n' + '\n'.join(missing) +
                                '\nProvide --b4-root if checkpoints are stored elsewhere.')
    print(f'[CHECK PASS] prerequisites exist for {len(folds)} fold(s). No training.')


def build_b5_split(legacy, held_out: str) -> dict:
    """Exact B5 partition sizes/order/seeds. Keep original held-out excluded."""
    from data_clean.ml_1m_attack_data_clean import create_loao_split
    fold = create_loao_split(
        normal_file=str(ROOT / 'data/ml-1m/user_item_rating.txt'),
        attack_file1=str(ROOT / 'attack_data/ml-1m/Sur-ItemAE_fake_data_best.npz'),
        attack_file2=str(ROOT / 'attack_data/ml-1m/Sur-WeightedMF-sgd_fake_data_best.npz'),
        attack_file3=str(ROOT / 'attack_data/ml-1m/posion_data.txt'),
        held_out_attack=held_out,
        proportion=legacy.TEST_POOL_RATIO,
        seed=legacy.SEED,
    )
    if held_out in fold['train_attack_families']:
        raise AssertionError('LEAKAGE: held-out attack included in original train families')
    genuine = fold['genuine_test']
    if not np.all(genuine[:, -1] == 0):
        raise ValueError('Expected genuine_test class=0')
    cal_normal, eval_normal = legacy.stratified_parts(genuine, legacy.VALIDATION_FRACTION, legacy.SEED + 100)
    known = [name for name in FAMILIES if name != held_out]
    cal_parts = [cal_normal]
    eval_parts = [eval_normal]
    cal_family = ['genuine'] * len(cal_normal)
    eval_family = ['genuine'] * len(eval_normal)
    for idx, name in enumerate(known):
        profiles = fold['test_by_attack'][name]
        profiles = profiles[profiles[:, -1] == 1]
        cal, eva = legacy.stratified_parts(profiles, legacy.VALIDATION_FRACTION, legacy.SEED + 101 + idx)
        cal_parts.append(cal)
        eval_parts.append(eva)
        cal_family += [name] * len(cal)
        eval_family += [name] * len(eva)
    held = fold['test_by_attack'][held_out]
    held = held[held[:, -1] == 1]
    if len(held) == 0:
        raise ValueError('No held-out evaluation samples')
    eval_parts.append(held)
    eval_family += [held_out] * len(held)
    calibration = np.concatenate(cal_parts, axis=0)
    evaluation = np.concatenate(eval_parts, axis=0)
    cal_family = np.asarray(cal_family, dtype='U16')
    eval_family = np.asarray(eval_family, dtype='U16')
    if not np.array_equal(calibration[:, -1].astype(int), (cal_family != 'genuine').astype(int)):
        raise AssertionError('Unexpected calibration labels/order')
    if np.any(cal_family == held_out):
        raise AssertionError('HELD-OUT FAMILY LEAKED INTO CALIBRATION')
    if len(np.unique(cal_family)) != 6 or len(np.unique(eval_family)) != 7:
        raise AssertionError('Expected five known attack families + genuine, and one held-out evaluation family')
    return dict(calibration=calibration, evaluation=evaluation,
                cal_family=cal_family, eval_family=eval_family, known_families=known)


def get_model_features(legacy, held_out: str, source: Path,
                       parts: dict, device: torch.device):
    from detection_model import DetectionModel
    from utils import load_item_label_data
    labels = torch.as_tensor(
        load_item_label_data(str(ROOT / 'data/ml-1m/movies.dat'), legacy.ITEM_COUNT),
        dtype=torch.float32, device=device)
    genres = legacy.b4.B3.load_movie_genres(ROOT / 'data/ml-1m/movies.dat', legacy.ITEM_COUNT)
    cnn = legacy.b4.CNN3DRepresentationB4(
        device, legacy.ITEM_COUNT, legacy.SEMANTIC_DIM,
        legacy.PERFORMER_HEADS, gate_variant='B4', genre_matrix=genres,
    ).to(device).eval()
    try:
        cstate = torch.load(source / held_out / 'cnn' / 'cnn_final.pth', map_location=device, weights_only=True)
    except TypeError:  # older torch versions
        cstate = torch.load(source / held_out / 'cnn' / 'cnn_final.pth', map_location=device)
    cnn.load_state_dict(cstate, strict=True)
    detector = DetectionModel().to(device)
    with torch.no_grad():
        detector(torch.zeros((1, 64), device=device))  # initialize LazyLinear
    try:
        dstate = torch.load(source / held_out / 'detector' / 'detector_final.pth', map_location=device, weights_only=True)
    except TypeError:
        dstate = torch.load(source / held_out / 'detector' / 'detector_final.pth', map_location=device)
    detector.load_state_dict(dstate, strict=True)
    detector.eval()
    cal_z = legacy.features_in_batches(cnn, parts['calibration'][:, :-1], labels, device).numpy()
    eval_z = legacy.features_in_batches(cnn, parts['evaluation'][:, :-1], labels, device).numpy()
    cal_logits = legacy.detector_logits(detector, torch.from_numpy(cal_z), device).numpy()
    eval_logits = legacy.detector_logits(detector, torch.from_numpy(eval_z), device).numpy()
    if cal_z.shape[1] != 64 or eval_z.shape[1] != 64:
        raise ValueError('Expected 64-dimensional B4 features')
    if not np.isfinite(cal_logits).all() or not np.isfinite(eval_logits).all():
        raise FloatingPointError('CNN/detector generated nonfinite scores')
    # detach intermediate GPU weights before iterating to next fold
    del cnn, detector
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return cal_z, eval_z, cal_logits, eval_logits


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.where(x >= 0, 1 / (1 + np.exp(-np.clip(x, -700, 700))),
                    np.exp(np.clip(x, -700, 700)) / (1 + np.exp(np.clip(x, -700, 700))))


def evaluate_fold(legacy, held_out: str, source: Path, output: Path, device: torch.device) -> None:
    parts = build_b5_split(legacy, held_out)
    print(f'[H1 {held_out}] calibration: {len(parts["calibration"])}, evaluation: {len(parts["evaluation"])}', flush=True)
    cal_z, eval_z, cal_logits, eval_logits = get_model_features(legacy, held_out, source, parts, device)
    cal_p = sigmoid_np(cal_logits)
    eval_p = sigmoid_np(eval_logits)
    cal_family, eval_family = parts['cal_family'], parts['eval_family']
    genuine_cal_p = cal_p[cal_family == 'genuine']
    genuine_eval_p = eval_p[eval_family == 'genuine']
    genuine_5pct_threshold = genuine_threshold(genuine_cal_p)
    actual_fpr = float(np.mean(genuine_eval_p >= genuine_5pct_threshold))
    baseline_fpr = float(np.mean(genuine_eval_p >= BINARY_THRESHOLD))

    records: List[dict] = []
    for name in parts['known_families'] + [held_out]:
        scores = eval_p[eval_family == name]
        row = dict(fold_held_out=held_out, family=name, status='HELD_OUT' if name == held_out else 'KNOWN',
                   calibrated_score_threshold=genuine_5pct_threshold, eval_genuine_fpr_at_calibrated_threshold=actual_fpr,
                   eval_genuine_fpr_at_0_95=baseline_fpr)
        row.update(group_score_metrics(scores, genuine_eval_p, BINARY_THRESHOLD, genuine_5pct_threshold))
        records.append(row)

    # Diagnostic five-class probes. No held-out family appears in probe training.
    cal_known = cal_family != 'genuine'
    eval_known = (eval_family != 'genuine') & (eval_family != held_out)
    raw_cal = rating_descriptors(parts['calibration'][cal_known, :-1])
    raw_eval = rating_descriptors(parts['evaluation'][eval_known, :-1])
    probe_z = family_probe(cal_z[cal_known], cal_family[cal_known],
                           eval_z[eval_known], eval_family[eval_known])
    probe_raw = family_probe(raw_cal, cal_family[cal_known],
                             raw_eval, eval_family[eval_known])

    known_rows = [r for r in records if r['status'] == 'KNOWN']
    held_row = next(r for r in records if r['status'] == 'HELD_OUT')
    mean_known = lambda field: float(np.mean([r[field] for r in known_rows]))
    metrics = {
        'fold_held_out': held_out,
        'hypothesis': 'Family-specific signatures vs cross-family invariant malicious indicators',
        'protocol': 'B5 disjoint known-only calibration and evaluation; frozen B4 CNN and detector',
        'calibration_genuine_count': int(sum(cal_family == 'genuine')),
        'calibration_known_count': int(sum(cal_known)),
        'evaluation_genuine_count': int(sum(eval_family == 'genuine')),
        'evaluation_known_count': int(sum(eval_known)),
        'evaluation_held_out_count': int(sum(eval_family == held_out)),
        'held_out_in_calibration': False,
        'fixed_threshold': BINARY_THRESHOLD,
        'genuine_calibrated_threshold_for_5pct_fpr': genuine_5pct_threshold,
        'calibration_genuine_fpr': float(np.mean(genuine_cal_p >= genuine_5pct_threshold)),
        'evaluation_genuine_fpr_at_5pct_target': actual_fpr,
        'evaluation_genuine_fpr_at_0_95': baseline_fpr,
        'known_macro_recall_at_0_95': mean_known('recall_at_0.95'),
        'held_out_recall_at_0_95': held_row['recall_at_0.95'],
        'known_macro_recall_at_5pct_target': mean_known('recall_at_calibrated_5pct_fpr'),
        'held_out_recall_at_5pct_target': held_row['recall_at_calibrated_5pct_fpr'],
        'known_macro_auc': mean_known('auroc_vs_same_genuine'),
        'held_out_auc': held_row['auroc_vs_same_genuine'],
        'gap_auc_known_minus_held_out': mean_known('auroc_vs_same_genuine') - held_row['auroc_vs_same_genuine'],
        'gap_recall_5pct_target_known_minus_held_out': mean_known('recall_at_calibrated_5pct_fpr') - held_row['recall_at_calibrated_5pct_fpr'],
        'probe_latent': probe_z,
        'probe_raw_rating_statistics': probe_raw,
        'family_metrics': records,
        'cautions': [
            'Family decoding does not prove detector causally relies on attack-family features.',
            'Five-family probe trains on a small known calibration sample; report variability.',
            'FPR=5% is a CALIBRATION target, not a guaranteed test false-positive rate.',
            'AUROC/AP evaluate ranking, not 3-state B5 novelty rejection.',
            'Because attack families are benchmark-known to researchers, iterating on all six can cause research-level benchmark overfitting.',
        ],
    }
    folder = output / held_out
    folder.mkdir(parents=True, exist_ok=True)
    atomic_json(folder / 'h1_results.json', metrics)
    write_csv(folder / 'h1_family_scores.csv', records, list(records[0].keys()))
    atomic_npz(folder / 'h1_features.npz',
               cal_z=cal_z.astype(np.float32), eval_z=eval_z.astype(np.float32),
               cal_logits=cal_logits.astype(np.float32), eval_logits=eval_logits.astype(np.float32),
               cal_family=cal_family, eval_family=eval_family,
               cal_raw_descriptors=rating_descriptors(parts['calibration'][:, :-1]),
               eval_raw_descriptors=rating_descriptors(parts['evaluation'][:, :-1]))
    print(f'[H1 {held_out}] TPR@0.95 known={metrics["known_macro_recall_at_0_95"]:.3f} '
          f'held-out={metrics["held_out_recall_at_0_95"]:.3f} | '
          f'AUROC known={metrics["known_macro_auc"]:.3f} held-out={metrics["held_out_auc"]:.3f} | '
          f'family probe latent bACC={probe_z["balanced_accuracy"]:.3f}, '
          f'raw bACC={probe_raw["balanced_accuracy"]:.3f} '
          f'(chance=0.20) | test FPR={actual_fpr:.3f}', flush=True)


def collect_summary(output: Path, folds: List[str]) -> None:
    finished = []
    family_rows = []
    for name in folds:
        f = output / name / 'h1_results.json'
        if f.is_file():
            d = json.loads(f.read_text(encoding='utf-8'))
            finished.append(d)
            family_rows.extend(d['family_metrics'])
    if not finished:
        return
    flds = [
        'fold_held_out', 'calibration_genuine_count', 'calibration_known_count',
        'evaluation_genuine_count', 'evaluation_known_count', 'evaluation_held_out_count',
        'genuine_calibrated_threshold_for_5pct_fpr',
        'calibration_genuine_fpr', 'evaluation_genuine_fpr_at_5pct_target', 'evaluation_genuine_fpr_at_0_95',
        'known_macro_recall_at_0_95', 'held_out_recall_at_0_95',
        'known_macro_recall_at_5pct_target', 'held_out_recall_at_5pct_target',
        'known_macro_auc', 'held_out_auc', 'gap_auc_known_minus_held_out',
        'gap_recall_5pct_target_known_minus_held_out',
        'latent_probe_balanced_accuracy', 'raw_probe_balanced_accuracy',
        'latent_probe_macro_f1', 'raw_probe_macro_f1',
    ]
    def summary_row(d):
        row = {k: d.get(k) for k in flds}
        row.update(latent_probe_balanced_accuracy=d['probe_latent']['balanced_accuracy'],
                   raw_probe_balanced_accuracy=d['probe_raw_rating_statistics']['balanced_accuracy'],
                   latent_probe_macro_f1=d['probe_latent']['macro_f1'],
                   raw_probe_macro_f1=d['probe_raw_rating_statistics']['macro_f1'])
        return row
    write_csv(output / 'h1_fold_summary.csv', [summary_row(d) for d in finished], flds)
    write_csv(output / 'h1_family_summary.csv', family_rows, list(family_rows[0].keys()))
    measure_names = [
        'known_macro_recall_at_0_95', 'held_out_recall_at_0_95',
        'known_macro_recall_at_5pct_target', 'held_out_recall_at_5pct_target',
        'known_macro_auc', 'held_out_auc', 'gap_auc_known_minus_held_out',
        'gap_recall_5pct_target_known_minus_held_out', 'evaluation_genuine_fpr_at_5pct_target',
    ]
    overall = {
        'completed_folds': [d['fold_held_out'] for d in finished],
        'n_folds': len(finished),
        'macro_means': {k: float(np.mean([d[k] for d in finished])) for k in measure_names},
        'mean_latent_probe_balanced_accuracy': float(np.mean([d['probe_latent']['balanced_accuracy'] for d in finished])),
        'mean_raw_probe_balanced_accuracy': float(np.mean([d['probe_raw_rating_statistics']['balanced_accuracy'] for d in finished])),
        'all_folds_complete': len(finished) == 6,
        'interpretation_warning': 'H1 evaluates signatures and classifier transfer, not causal attribution or a new detector.',
    }
    atomic_json(output / 'h1_aggregate.json', overall)
    print('[H1 SUMMARY] ' + json.dumps(overall, indent=2), flush=True)


def smoke_test() -> None:
    rng = np.random.default_rng(4)
    genuine = np.r_[np.linspace(.001, .5, 100), [0.2, 0.3]]
    threshold = genuine_threshold(genuine)
    assert np.mean(genuine >= threshold) <= TARGET_FPR
    assert 0 <= threshold <= 1
    raw = np.array([[5, 0, 2, 4, 0], [0, 0, 0, 0, 0], [1, 1, 2, 0, 0]], dtype=np.float32)
    desc = rating_descriptors(raw)
    assert desc.shape == (3, 13) and np.isfinite(desc).all(), desc.shape
    y = np.repeat(np.arange(5), 10)
    xs = np.vstack([rng.normal(loc=i * 3, scale=.2, size=(10, 6)) for i in range(5)])
    probe = family_probe(xs[::2], y[::2], xs[1::2], y[1::2])
    assert probe['balanced_accuracy'] > .8
    labels = np.r_[np.zeros(100, dtype=int), np.ones(40, dtype=int)]
    scores = np.r_[rng.uniform(.02, .1, 100), rng.uniform(.85, .99, 40)]
    metric = group_score_metrics(scores[100:], scores[:100], .95, .7)
    assert metric['auroc_vs_same_genuine'] > .99 and metric['ap_vs_same_genuine'] > .99
    print('[SMOKE PASS] threshold, raw rating descriptors, 5-family probe, ROC/AP. No models loaded.', flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description='New Phase 4 H1: test attack-family specificity of frozen B4 features')
    p.add_argument('--smoke-test', action='store_true')
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--fold', choices=FAMILIES, help='One held-out family; recommended for pilot')
    p.add_argument('--max-folds', type=int, default=6)
    p.add_argument('--b4-root', type=Path, default=None)
    p.add_argument('--output-root', type=Path, default=None)
    p.add_argument('--force', action='store_true', help='Recompute results for selected folds')
    args = p.parse_args()
    if args.smoke_test:
        smoke_test()
        return
    if not 1 <= args.max_folds <= 6:
        p.error('--max-folds must be 1..6')
    chosen = [args.fold] if args.fold else list(FAMILIES[:args.max_folds])
    source = args.b4_root or default_b4_root()
    output = args.output_root or default_output_root()
    validate_files(source, chosen)
    print(f'[PATH] B4 checkpoints: {source}\n[PATH] H1 output: {output}', flush=True)
    if args.check_only:
        return
    from phase3 import run_phase3_B5 as legacy
    device = legacy.get_device()
    print(f'[DEVICE] {device}', flush=True)
    for name in chosen:
        result = output / name / 'h1_results.json'
        cache = output / name / 'h1_features.npz'
        if result.exists() and cache.exists() and not args.force:
            print(f'[SKIP] {name} already completed', flush=True)
            continue
        evaluate_fold(legacy, name, source, output, device)
    # Always report all available completed folds, not just the selected pilot.
    collect_summary(output, list(FAMILIES))
    print('[DONE] H1 diagnostic complete. No CNN/detector weights modified.', flush=True)


if __name__ == '__main__':
    main()
