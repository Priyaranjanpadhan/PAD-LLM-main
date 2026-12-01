#!/usr/bin/env python3
"""PAD-LLM / new_phase4 / H2 — latent overlap & normality-based anomaly diagnostic.

Runs entirely from cached H1 h1_features.npz; does NOT load/retrain CNN or
modify any phase3/phase4/H1 files.

Main comparison: attack false-negative rate at fixed TARGET calibration
false-positive rates (1% and 5%), with ACTUAL test FPR reported as well.

Methodological guards:
- Held-out attack family NEVER used in fitting, thresholding or score selection.
- Reference distributions fit ONLY on a portion of genuine CALIBRATION users.
- All score thresholds calibrated ONLY on the remaining disjoint genuine
  CALIBRATION users (including re-calibrated B4 sigmoid for a FAIR comparison).
- Same held-out attack and genuine evaluation profiles for every scoring method.
- Any apparent gain is a diagnostic result on existing benchmark families,
  NOT validated generalization to new independently designed attacks.

Run from PAD-LLM-main repository root:
    python new_phase4/run_h2.py --smoke-test
    python new_phase4/run_h2.py --check-only
    python -u new_phase4/run_h2.py --fold WRMF_SGD
    python -u new_phase4/run_h2.py

Output: Drive/PAD_LLM_main/new_phase4/h2 or local new_phase4/results/h2.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
from typing import Dict

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler, normalize

ROOT = Path(__file__).resolve().parent.parent
FOLDS = ("GOAT", "ItemAE", "WRMF_SGD", "Random", "Average", "Bandwagon")
METHODS = ("b4_probability", "cosine_centroid", "cosine_knn", "mahalanobis_latent", "mahalanobis_raw")
FPR_BUDGETS = (0.01, 0.05)
SEED = 20261201
NORMAL_FIT_FRAC = 0.60


def default_h1_root() -> Path:
    candidates = (
        Path('/content/drive/MyDrive/PAD_LLM_main/new_phase4/h1'),
        Path('/content/drive/MyDrive/PAD-LLM/new_phase4/h1'),
        ROOT / 'new_phase4' / 'results' / 'h1',
    )
    return next((p for p in candidates if p.is_dir()), candidates[0] if Path('/content').exists() else candidates[-1])


def default_output_root() -> Path:
    h1 = default_h1_root()
    return h1.parent / 'h2'


def atomic_json(path: Path, d: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(d, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def atomic_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def load_h1_cache(h1_root: Path, held: str) -> dict:
    path = h1_root / held / 'h1_features.npz'
    if not path.is_file():
        raise FileNotFoundError(f'Missing H1 cache for {held}: {path}')
    required = ('cal_z', 'eval_z', 'cal_logits', 'eval_logits', 'cal_family', 'eval_family',
                'cal_raw_descriptors', 'eval_raw_descriptors')
    with np.load(path, allow_pickle=False) as d:
        missing = [key for key in required if key not in d.files]
        if missing:
            raise ValueError(f'H1 feature cache {path} lacks keys: {missing}')
        a = {k: np.array(d[k]) for k in required}
    calfam = a['cal_family'].astype(str).reshape(-1)
    evalfam = a['eval_family'].astype(str).reshape(-1)
    if np.any(calfam == held):
        raise ValueError('LEAKAGE: held-out attack present in H1 calibration data')
    if set(np.unique(evalfam)) != {'genuine', *FOLDS}:
        raise ValueError(f'Unexpected H1 evaluation class families: {sorted(set(evalfam))}')
    if not (len(a['cal_z']) == len(a['cal_logits']) == len(calfam) == len(a['cal_raw_descriptors'])):
        raise ValueError('Misaligned H1 calibration arrays')
    if not (len(a['eval_z']) == len(a['eval_logits']) == len(evalfam) == len(a['eval_raw_descriptors'])):
        raise ValueError('Misaligned H1 evaluation arrays')
    if a['cal_z'].ndim != 2 or a['cal_z'].shape[1] != 64 or a['eval_z'].shape[1] != 64:
        raise ValueError('Expected B4 64-dimensional embeddings')
    if a['cal_raw_descriptors'].shape[1] != a['eval_raw_descriptors'].shape[1]:
        raise ValueError('Raw descriptor dimension mismatch')
    for k in ('cal_z', 'eval_z', 'cal_logits', 'eval_logits', 'cal_raw_descriptors', 'eval_raw_descriptors'):
        if not np.isfinite(a[k]).all():
            raise ValueError(f'Non-finite cached features: {k}')
    if sum(calfam == 'genuine') < 100 or sum(evalfam == 'genuine') < 100 or sum(evalfam == held) < 10:
        raise ValueError('Missing adequate genuine/held-out sample support')
    return a


def sigmoid_stable(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    # Avoid exp overflow; ranking is monotonic in logit.
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def one_sided_threshold(scores: np.ndarray, target_fpr: float) -> float:
    """Higher score is more suspicious; enforce calibration FPR <= target."""
    x = np.asarray(scores, dtype=float).reshape(-1)
    if len(x) < 20 or not np.isfinite(x).all() or not (0 < target_fpr < 1):
        raise ValueError('Need >=20 finite calibration scores and 0<fpr<1')
    try:
        t = np.quantile(x, 1.0 - target_fpr, method='higher')
    except TypeError:
        t = np.quantile(x, 1.0 - target_fpr, interpolation='higher')
    return float(np.nextafter(float(t), np.inf))


def cosine_centroid_scores(fit: np.ndarray, queries: np.ndarray) -> np.ndarray:
    fit_norm = normalize(np.asarray(fit, dtype=np.float64))
    q_norm = normalize(np.asarray(queries, dtype=np.float64))
    centroid = fit_norm.mean(axis=0, keepdims=True)
    centroid = normalize(centroid)
    # Distance from normal centroid (high is anomalous).
    return 1.0 - (q_norm @ centroid.T).ravel()


def knn_cosine_scores(fit: np.ndarray, queries: np.ndarray, k: int = 5) -> np.ndarray:
    if k < 1:
        raise ValueError('K must be >=1')
    nbr = NearestNeighbors(n_neighbors=min(k, len(fit)), metric='cosine', algorithm='brute')
    nbr.fit(normalize(np.asarray(fit, dtype=np.float64)))
    dist, _ = nbr.kneighbors(normalize(np.asarray(queries, dtype=np.float64)))
    return dist.mean(axis=1)


def mahalanobis_scores(fit: np.ndarray, queries: np.ndarray) -> np.ndarray:
    """Shrinkage covariance to avoid singular dimensions / high collinearity."""
    fit = np.asarray(fit, dtype=np.float64)
    queries = np.asarray(queries, dtype=np.float64)
    scaler = StandardScaler().fit(fit)
    xfit = scaler.transform(fit)
    xq = scaler.transform(queries)
    cov = LedoitWolf(assume_centered=False).fit(xfit)
    delta = xq - cov.location_[None, :]
    # squared Mahalanobis distance; do not sqrt for stable ranking.
    return np.clip(np.einsum('ij,jk,ik->i', delta, cov.precision_, delta, optimize=True), 0, None)


def normal_scores(fit_z: np.ndarray, x_z: np.ndarray, fit_raw: np.ndarray, x_raw: np.ndarray,
                  k: int = 5) -> dict:
    return {
        'cosine_centroid': cosine_centroid_scores(fit_z, x_z),
        'cosine_knn': knn_cosine_scores(fit_z, x_z, k),
        'mahalanobis_latent': mahalanobis_scores(fit_z, x_z),
        'mahalanobis_raw': mahalanobis_scores(fit_raw, x_raw),
    }


def compare_genuine_attacks(cal_score: np.ndarray, eval_score: np.ndarray,
                           eval_family: np.ndarray, held: str, method: str,
                           target_fpr: float) -> dict:
    genuine_eval = eval_score[eval_family == 'genuine']
    held_eval = eval_score[eval_family == held]
    known_eval = eval_score[(eval_family != 'genuine') & (eval_family != held)]
    threshold = one_sided_threshold(cal_score, target_fpr)
    actual_fpr = float(np.mean(genuine_eval >= threshold))
    held_recall = float(np.mean(held_eval >= threshold))
    known_recall = float(np.mean(known_eval >= threshold)) if len(known_eval) else None
    y = np.r_[np.zeros(len(genuine_eval), dtype=np.int8), np.ones(len(held_eval), dtype=np.int8)]
    s = np.r_[genuine_eval, held_eval]
    return {
        'fold_held_out': held, 'method': method, 'target_fpr': target_fpr,
        'actual_eval_fpr': actual_fpr,
        'threshold_known_genuine_cal_only': float(threshold),
        'held_out_recall': held_recall,
        'held_out_fnr': float(1.0 - held_recall),
        'known_attack_recall': known_recall,
        'auroc': float(roc_auc_score(y, s)),
        'average_precision': float(average_precision_score(y, s)),
        'ap_chance_prevalence': float(y.mean()),
        'genuine_score_median': float(np.median(genuine_eval)),
        'held_out_score_median': float(np.median(held_eval)),
        'genuine_score_q10': float(np.quantile(genuine_eval, .10)),
        'genuine_score_q90': float(np.quantile(genuine_eval, .90)),
        'held_out_score_q10': float(np.quantile(held_eval, .10)),
        'held_out_score_q90': float(np.quantile(held_eval, .90)),
        'n_genuine_eval': int(len(genuine_eval)),
        'n_held_out_eval': int(len(held_eval)),
        'n_known_eval': int(len(known_eval)),
        'n_genuine_for_calibration': int(len(cal_score)),
    }


def analyze_fold(held: str, h1_root: Path, out_root: Path, k: int, fit_fraction: float) -> dict:
    a = load_h1_cache(h1_root, held)
    calfam = a['cal_family'].astype(str).reshape(-1)
    evalfam = a['eval_family'].astype(str).reshape(-1)
    cal_normal_idx = np.flatnonzero(calfam == 'genuine')
    rng = np.random.default_rng(SEED + FOLDS.index(held))
    shuffled = rng.permutation(cal_normal_idx)
    n_fit = int(np.floor(len(shuffled) * fit_fraction))
    if n_fit < 60 or len(shuffled) - n_fit < 60:
        raise ValueError('Need >=60 genuine samples each for distribution fit and calibration')
    fit_ix, threshold_ix = shuffled[:n_fit], shuffled[n_fit:]
    assert not set(fit_ix).intersection(set(threshold_ix))
    xfit_z, xfit_raw = a['cal_z'][fit_ix], a['cal_raw_descriptors'][fit_ix]
    # Combine threshold + evaluation score computations for each normality model.
    all_z = np.concatenate([a['cal_z'][threshold_ix], a['eval_z']], axis=0)
    all_raw = np.concatenate([a['cal_raw_descriptors'][threshold_ix], a['eval_raw_descriptors']], axis=0)
    normal = normal_scores(xfit_z, all_z, xfit_raw, all_raw, k=k)
    normal['b4_probability'] = np.concatenate([
        sigmoid_stable(a['cal_logits'][threshold_ix]), sigmoid_stable(a['eval_logits'])
    ])
    records = []
    n_cal = len(threshold_ix)
    for method in METHODS:
        s = normal[method]
        cal_s = s[:n_cal]
        eval_s = s[n_cal:]
        if len(eval_s) != len(evalfam) or not np.isfinite(s).all():
            raise ValueError(f'Bad {method} score shape/nonfinite')
        for fpr in FPR_BUDGETS:
            records.append(compare_genuine_attacks(cal_s, eval_s, evalfam, held, method, fpr))
    dest = out_root / held
    dest.mkdir(parents=True, exist_ok=True)
    atomic_csv(dest / 'h2_metrics.csv', records, list(records[0]))
    # One row per eval profile; useful for paired H3 comparisons, never training.
    eval_rows = []
    for i, family in enumerate(evalfam):
        eval_rows.append(dict(index=i, family=family, status=('GENUINE' if family == 'genuine' else
                         ('HELD_OUT' if family == held else 'KNOWN')),
                         **{method: float(normal[method][n_cal+i]) for method in METHODS}))
    atomic_csv(dest / 'h2_profile_scores.csv', eval_rows, list(eval_rows[0]))
    payload = dict(fold_held_out=held,
       experiment='H2 genuine-distribution separability, frozen H1 caches',
       h1_cache=str(h1_root / held / 'h1_features.npz'),
       normal_fit_n=int(len(fit_ix)), normal_threshold_cal_n=int(n_cal),
       eval_genuine_n=int(np.sum(evalfam=='genuine')),
       eval_held_out_n=int(np.sum(evalfam==held)),
       eval_known_n=int(np.sum((evalfam!='genuine')&(evalfam!=held))),
       h1_held_out_in_calibration=False,
       fit_and_threshold_indices_disjoint=True,
       threshold_targets=list(FPR_BUDGETS), nearest_neighbors=int(k),
       method_notes={
           'b4_probability':'Frozen B4 detector, recalibrated on EXACT SAME genuine threshold sample as anomaly scores; differs from H1 threshold that used all 453 genuine calibration profiles.',
           'cosine_centroid':'Cosine distance of normalized embedding to genuine mean embedding.',
           'cosine_knn':f'Mean cosine distance to {k} nearest genuine reference profiles.',
           'mahalanobis_latent':'LedoitWolf-shrinkage Mahalanobis^2 in standardized B4 64-D features.',
           'mahalanobis_raw':'LedoitWolf-shrinkage Mahalanobis^2 in H1 13-dimensional rating descriptors.',
       },
       metrics=records,
       cautions=['Diagnostic only, not out-of-sample new-attack evidence.',
                 '1% calibration target is statistically coarse with approximately 181 genuine threshold samples.',
                 'Train the genuine-reference distribution on calibration genuine only; no held-out data used in fitting or thresholding.',
                 'FNR is prioritized subject to actual evaluation FPR; higher recall with higher FPR is not a free improvement.',
                 'Do not choose a winning method using all six test-fold results and call it independently validated.'])
    atomic_json(dest / 'h2_results.json', payload)
    print(f'\n[H2 {held}] fit genuine={len(fit_ix)}, threshold genuine={n_cal}, genuine eval={payload["eval_genuine_n"]}, held-out={payload["eval_held_out_n"]}', flush=True)
    for method in METHODS:
        r5=next(x for x in records if x['method']==method and x['target_fpr']==.05)
        r1=next(x for x in records if x['method']==method and x['target_fpr']==.01)
        print(f'  {method:22s} FNR@5%={r5["held_out_fnr"]:.3f} actualFPR={r5["actual_eval_fpr"]:.3f} | FNR@1%={r1["held_out_fnr"]:.3f} actualFPR={r1["actual_eval_fpr"]:.3f} | AUROC={r5["auroc"]:.3f}',flush=True)
    return payload


def summarize(out_root: Path):
    metrics = []
    for held in FOLDS:
        f = out_root / held / 'h2_results.json'
        if f.is_file():
            d=json.loads(f.read_text(encoding='utf-8'))
            metrics.extend(d['metrics'])
    if not metrics:
        return
    atomic_csv(out_root / 'h2_fold_summary.csv', metrics, list(metrics[0]))
    group=[]
    for method in METHODS:
        for target in FPR_BUDGETS:
            subset=[m for m in metrics if m['method']==method and m['target_fpr']==target]
            if not subset: continue
            group.append(dict(method=method,target_fpr=target,n_folds=len(subset),
                 mean_held_out_fnr=float(np.mean([m['held_out_fnr'] for m in subset])),
                 mean_held_out_recall=float(np.mean([m['held_out_recall'] for m in subset])),
                 mean_actual_eval_fpr=float(np.mean([m['actual_eval_fpr'] for m in subset])),
                 mean_known_recall=float(np.mean([m['known_attack_recall'] for m in subset])),
                 mean_auroc=float(np.mean([m['auroc'] for m in subset])),
                 mean_average_precision=float(np.mean([m['average_precision'] for m in subset]))))
    atomic_csv(out_root / 'h2_aggregate.csv', group, list(group[0]))
    atomic_json(out_root / 'h2_aggregate.json', dict(
      completed_folds=[x for x in FOLDS if (out_root/x/'h2_results.json').is_file()],
      n_folds=len({m['fold_held_out'] for m in metrics}),
      aggregated_scores=group, note='No CNN training; all scores computed on frozen H1 cache and calibrated from genuine profiles only.',
      interpretation='FNR is compared at fixed calibration FPR budgets; report actual held-out genuine evaluation FPR.'))
    print(f'\n[H2 SUMMARY] saved {out_root / "h2_aggregate.csv"} ({len({m["fold_held_out"] for m in metrics})}/6 folds)',flush=True)


def smoke_test() -> None:
    rng=np.random.default_rng(7)
    center_normal=np.zeros(64);center_normal[0]=2.0
    center_attack=np.zeros(64);center_attack[1]=2.0
    fit=center_normal+rng.normal(scale=.15,size=(90,64))
    cal=center_normal+rng.normal(scale=.15,size=(40,64))
    genuine=center_normal+rng.normal(scale=.15,size=(120,64))
    attack=center_attack+rng.normal(scale=.15,size=(50,64))
    rawfit=fit[:,:13];rawq=np.concatenate([cal,genuine,attack])[:,:13]
    norm=normal_scores(fit,np.concatenate([cal,genuine,attack]),rawfit,rawq,k=5)
    assert set(norm)==set(METHODS)-{'b4_probability'}
    for m,v in norm.items():
        assert len(v)==210 and np.isfinite(v).all() and float(np.mean(v[-50:]))>float(np.mean(v[40:160]))
        t=one_sided_threshold(v[:40],0.05)
        assert float(np.mean(v[:40]>=t))<=0.05+1.e-9
    evalfam=np.array(['genuine']*120+['WRMF_SGD']*50,dtype='U16')
    z=compare_genuine_attacks(norm['mahalanobis_latent'][:40],norm['mahalanobis_latent'][40:],evalfam,'WRMF_SGD','mahalanobis_latent',.05)
    assert z['auroc']>.99 and z['held_out_fnr']<.10
    assert np.isclose(z['held_out_fnr']+z['held_out_recall'],1)
    print('[H2 SMOKE PASS] genuine fitting, 4 novelty scores, held-out FNR@FPR, AUROC/AP. No B4 models loaded.')


def main() -> None:
    parser=argparse.ArgumentParser(description='H2: why do held-out attack embeddings look genuine?')
    parser.add_argument('--smoke-test',action='store_true')
    parser.add_argument('--check-only',action='store_true')
    parser.add_argument('--fold',choices=FOLDS)
    parser.add_argument('--max-folds',type=int,default=6)
    parser.add_argument('--h1-root',type=Path,default=None)
    parser.add_argument('--output-root',type=Path,default=None)
    parser.add_argument('--neighbors',type=int,default=5)
    parser.add_argument('--fit-fraction',type=float,default=NORMAL_FIT_FRAC)
    parser.add_argument('--force',action='store_true')
    args=parser.parse_args()
    if args.smoke_test:
        smoke_test();return
    if not (1<=args.max_folds<=6) or not (0.3<=args.fit_fraction<=0.7):
        parser.error('--max-folds must be 1..6; fit-fraction must be between .3 and .7')
    if args.neighbors<1:
        parser.error('--neighbors must be >=1')
    chosen=[args.fold] if args.fold else list(FOLDS[:args.max_folds])
    h1_root=args.h1_root or default_h1_root()
    out_root=args.output_root or default_output_root()
    print(f'[INPUT] H1 cache: {h1_root}\n[OUTPUT] H2 files: {out_root}',flush=True)
    for held in chosen:
        path=h1_root / held / 'h1_features.npz'
        if not path.is_file():
            raise FileNotFoundError(f'H1 cache absent: {path}; run H1 or correct --h1-root')
        if args.check_only:
            with np.load(path,allow_pickle=False) as a:
                print(f'[CHECK {held}] arrays={a.files}, cal_z={a["cal_z"].shape}, eval_z={a["eval_z"].shape}',flush=True)
    if args.check_only:
        print('[CHECK PASS] all requested H1 feature caches present. No models loaded.');return
    for held in chosen:
        f=out_root / held / 'h2_results.json'
        if f.is_file() and not args.force:
            print(f'[SKIP] {held}: completed H2 result exists',flush=True);continue
        analyze_fold(held,h1_root,out_root,k=args.neighbors,fit_fraction=args.fit_fraction)
    summarize(out_root)
    print('[DONE] H2 diagnostic complete; H1, B4 and old phase4 were not modified.',flush=True)


if __name__=='__main__':
    main()
