#!/usr/bin/env python3
"""NEW PHASE 4 / H3 — LABEL-BLIND COHORT-LEVEL COORDINATION DIAGNOSTIC.

Run from PAD-LLM-main root (where new_phase4/run_h1.py is present):
    python new_phase4/run_h3.py --smoke-test
    python new_phase4/run_h3.py --check-only
    python -u new_phase4/run_h3.py --fold WRMF_SGD
    python -u new_phase4/run_h3.py
    python -u new_phase4/run_h3.py --cohort mixed  # optional sensitivity check

No B4 loading, CNN inference, model training or H1/H2/old-Phase4 writes.
Rebuild raw profile rows with exactly the H1/B5 random split and validate
alignment against H1's cached raw descriptors, family labels, and logits.

IMPORTANT: Transductive, cohort-level offline test, not a production detector.
The isolated cohort is deliberately constructed from genuine users + ONE
held-out attack family for benchmark evaluation; labels are NEVER used to
compute similarity or item-burst scores, only to assemble/evaluate the cohort.
A same-sized *entirely genuine* calibration cohort provides thresholds.
This design can favor a coordinated family and does not establish transfer
to heterogeneous, lower-prevalence or previously untested attack families.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FOLDS = ("GOAT", "ItemAE", "WRMF_SGD", "Random", "Average", "Bandwagon")
TARGET_FPRS = (0.01, 0.05)
ITEM_COUNT = 3952
SEED = 42


def default_h1_root():
    for p in (Path('/content/drive/MyDrive/PAD_LLM_main/new_phase4/h1'),
              Path('/content/drive/MyDrive/PAD-LLM/new_phase4/h1'),
              ROOT / 'new_phase4' / 'results' / 'h1'):
        if p.is_dir():
            return p
    return Path('/content/drive/MyDrive/PAD_LLM_main/new_phase4/h1') if Path('/content').is_dir() else ROOT / 'new_phase4' / 'results' / 'h1'


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def atomic_csv(path, rows, headers):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=headers, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def sigmoid(x):
    x = np.clip(np.asarray(x, dtype=np.float64).reshape(-1), -80, 80)
    return 1.0 / (1.0 + np.exp(-x))


def threshold_genuine(x, fpr):
    """The smallest score above the conservative empirical genuine quantile."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if len(x) < 100 or not np.isfinite(x).all():
        raise ValueError('Insufficient finite genuine calibration scores')
    try:
        v = np.quantile(x, 1-fpr, method='higher')
    except TypeError:
        v = np.quantile(x, 1-fpr, interpolation='higher')
    return float(np.nextafter(float(v), np.inf))


def stratified_parts(arr, fraction, seed):
    rng = np.random.default_rng(seed)
    ix = rng.permutation(len(arr))
    n = max(1, int(round(len(arr) * fraction)))
    return arr[ix[:n]], arr[ix[n:]]


def reconstruct_h1_eval(held):
    """One LOAO data-generation call; outputs identical to H1/B5 evaluation."""
    from data_clean.ml_1m_attack_data_clean import create_loao_split
    f = create_loao_split(
        normal_file=str(ROOT/'data/ml-1m/user_item_rating.txt'),
        attack_file1=str(ROOT/'attack_data/ml-1m/Sur-ItemAE_fake_data_best.npz'),
        attack_file2=str(ROOT/'attack_data/ml-1m/Sur-WeightedMF-sgd_fake_data_best.npz'),
        attack_file3=str(ROOT/'attack_data/ml-1m/posion_data.txt'),
        held_out_attack=held, proportion=.05, seed=SEED)
    if held in f['train_attack_families']:
        raise RuntimeError('Held-out family leaked into original B4 training')
    _, eval_norm = stratified_parts(f['genuine_test'], .25, SEED+100)
    eval_parts = [eval_norm]
    eval_family = ['genuine'] * len(eval_norm)
    for ix, family in enumerate([x for x in FOLDS if x != held]):
        pool = f['test_by_attack'][family]
        pool = pool[pool[:, -1] == 1]
        _, eva = stratified_parts(pool, .25, SEED+101+ix)
        eval_parts.append(eva)
        eval_family.extend([family] * len(eva))
    unknown = f['test_by_attack'][held]
    unknown = unknown[unknown[:, -1] == 1]
    eval_parts.append(unknown)
    eval_family.extend([held] * len(unknown))
    evaluation = np.concatenate(eval_parts, axis=0)
    evaluation_family = np.asarray(eval_family, dtype='U16')
    genuine_train = np.asarray(f['genuine_train'][:, :-1], dtype=np.float32)
    return evaluation, evaluation_family, genuine_train


def validate_against_h1(evaluation, family, cache):
    """Abort rather than silently compare different benchmark test profiles."""
    import importlib.util
    path = ROOT / 'new_phase4' / 'run_h1.py'
    spec = importlib.util.spec_from_file_location('pad_newphase4_h1_validation', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not np.array_equal(family, cache['eval_family'].astype('U16')):
        raise RuntimeError('H1 eval family/order mismatch: verify code and split seed')
    if not np.allclose(mod.rating_descriptors(evaluation[:, :-1]), cache['eval_raw_descriptors'], atol=1e-6, rtol=1e-5):
        raise RuntimeError('Reconstructed raw profiles do not match H1 cache. Do not compare invalid runs.')
    if not np.array_equal(evaluation[:, -1].astype(np.int64), (family!='genuine').astype(np.int64)):
        raise RuntimeError('Unexpected genuine/malicious labels in reconstructed profiles')


def load_cache(path):
    required=('eval_family', 'eval_logits', 'eval_raw_descriptors', 'cal_family', 'cal_logits')
    with np.load(path, allow_pickle=False) as d:
        if not set(required).issubset(d.files):
            raise ValueError(f'Missing H1 cache fields in {path}')
        a={k:np.asarray(d[k]) for k in required}
    return a


def genuine_item_prior(genuine_fit, nitems):
    """Smoothed item popularity learned ONLY from genuine training rows."""
    b = (np.asarray(genuine_fit) > 0)
    if b.shape[1] != nitems:
        raise ValueError('Expected consistent item dimensions')
    n = len(b)
    return (b.sum(axis=0).astype(np.float64) + 1.0) / (n + 2.0)


def coordination_scores(ratings, genuine_prior, k=5):
    """Label-blind, within-cohort, normalized similarities and item-frequency excess.

    IDs, target-item ground truth, class labels and original B4 predictions
    are NOT inputs. Each profile's score depends on all its peers.
    """
    x = sparse.csr_matrix((np.asarray(ratings, dtype=np.float32) > 0).astype(np.float32))
    n, nitems = x.shape
    if n < k+2 or genuine_prior.shape != (nitems,):
        raise ValueError('Invalid cohort size or item prior shape')
    nnz = np.asarray(x.sum(axis=1)).reshape(-1)
    if np.any(nnz==0):
        # Empty profiles are permissible; they have zero coordination similarity.
        pass

    def topk_cosine(weight):
        # Cosine similarity of user interaction vectors after item weighting.
        xw = x.multiply(np.asarray(weight, dtype=np.float32).reshape(1,-1)).tocsr()
        sq = np.asarray(xw.multiply(xw).sum(axis=1)).reshape(-1)
        denom = np.sqrt(np.maximum(sq, 1e-12))
        xw = sparse.diags(1.0/denom) @ xw
        sim = (xw @ xw.T).toarray().astype(np.float32)
        np.fill_diagonal(sim, -np.inf)
        kk=min(k, n-1)
        # Largest k other profiles, mean captures repeated coordination.
        return np.sort(np.partition(sim, n-kk, axis=1)[:, n-kk:], axis=1).mean(axis=1).astype(np.float64)

    # IDF weights derived from genuine-train popularity, not cohort labels.
    idf = np.log(1.0/np.clip(genuine_prior, 1e-5, 1.0))
    idf = np.clip(idf, 0.1, 6.0)
    unweighted = topk_cosine(np.ones(nitems, dtype=np.float32))
    rare_weighted = topk_cosine(np.sqrt(idf))

    # Label-blind item concentration: compare observed item popularity in
    # THIS cohort to expected popularity from genuine-training profiles.
    observed=np.asarray(x.sum(axis=0)).reshape(-1).astype(np.float64)
    expected=n*genuine_prior
    sd=np.sqrt(np.maximum(n*genuine_prior*(1-genuine_prior), 4.0))
    z=(observed-expected)/sd
    # Exclude nearly unobserved reference items to reduce one-off rare-item spikes.
    z[expected < 2.0]=0.0
    z=np.maximum(z, 0.0)
    # Maximum excess-popularity item touched by each profile (still label-blind).
    item_excess=np.asarray(x.multiply(z.reshape(1,-1)).max(axis=1).toarray()).reshape(-1).astype(np.float64)
    return {
        'peer_cosine_top5': unweighted,
        'peer_rare_cosine_top5': rare_weighted,
        'item_excess_max': item_excess,
    }


def metrics(held, fam, score, cal, method, fpr):
    cut=threshold_genuine(cal, fpr)
    gn=score[fam == 'genuine']
    at=score[fam == held]
    known=score[(fam!='genuine') & (fam!=held)]
    y=np.r_[np.zeros(len(gn),dtype=np.int8),np.ones(len(at),dtype=np.int8)]
    p=np.r_[gn,at]
    result={
        'fold_held_out':held, 'cohort':None, 'method':method,
        'target_calibration_fpr':fpr, 'threshold':cut,
        'actual_eval_fpr':float(np.mean(gn >= cut)),
        'held_out_recall':float(np.mean(at >= cut)),
        'held_out_fnr':float(np.mean(at < cut)),
        'known_attack_recall':float(np.mean(known >=cut)) if len(known) else None,
        'auroc':float(roc_auc_score(y,p)),
        'average_precision':float(average_precision_score(y,p)),
        'ap_random_baseline_prevalence':float(len(at)/len(p)),
        'n_eval_genuine':int(len(gn)), 'n_eval_held_out':int(len(at)),
        'n_eval_known':int(len(known)), 'n_cal_genuine':int(len(cal)),
    }
    return result


def evaluate_fold(held, h1root, output, cohort, k, force=False):
    outdir=output/cohort/held
    if (outdir/'h3_results.json').is_file() and not force:
        print(f'[SKIP] {cohort}/{held}: existing results preserved.',flush=True)
        return
    cache=load_cache(h1root/held/'h1_features.npz')
    evaluation,family,genuine_train=reconstruct_h1_eval(held)
    validate_against_h1(evaluation,family,cache)
    select=(family == 'genuine') | (family == held) if cohort == 'isolated' else np.ones(len(family),dtype=bool)
    x_eval=np.asarray(evaluation[select,:-1],dtype=np.float32)
    f_eval=family[select]
    if len(x_eval) not in (1450,1790):
        print(f'[WARN] Unexpected cohort size {len(x_eval)}: comparing matched clean cohort of equal size anyway.')
    if np.sum(f_eval==held)<10 or np.sum(f_eval=='genuine')<100:
        raise ValueError('Insufficient genuine and held-out evaluation profiles')
    if len(genuine_train)<=len(x_eval)+100:
        raise ValueError('Insufficient genuine train users for independent calibration cohort and prior fit')
    rng=np.random.default_rng(SEED+710)
    permutation=rng.permutation(len(genuine_train))
    cal_rows=genuine_train[permutation[:len(x_eval)]]
    prior_rows=genuine_train[permutation[len(x_eval):]]
    prior=genuine_item_prior(prior_rows,x_eval.shape[1])
    cal_coord=coordination_scores(cal_rows,prior,k)
    eval_coord=coordination_scores(x_eval,prior,k)

    # B4 comparison uses the existing H1 frozen logits and genuine H1
    # calibration probabilities. B4 and cohort metrics share EXACT eval users,
    # though calibration populations differ (B4: 453; cohort scores: N genuine).
    b4_eval=sigmoid(cache['eval_logits'])[select]
    b4_cal=sigmoid(cache['cal_logits'])[cache['cal_family'].astype(str)=='genuine']
    scores={'b4_probability':b4_eval,**eval_coord}
    cal={'b4_probability':b4_cal,**cal_coord}

    measures=[]
    for name,score in scores.items():
        for fpr in TARGET_FPRS:
            m=metrics(held,f_eval,score,cal[name],name,fpr)
            m['cohort']=cohort
            measures.append(m)
            print(f'[H3 {cohort} {held}] {name:<23s} targetFPR={fpr:.0%} FNR={m["held_out_fnr"]:.1%} '
                  f'evalFPR={m["actual_eval_fpr"]:.1%} AUROC={m["auroc"]:.3f}',flush=True)

    outdir.mkdir(parents=True,exist_ok=True)
    cols=['eval_index_within_cohort','family_evaluation_only','b4_probability','peer_cosine_top5',
          'peer_rare_cosine_top5','item_excess_max']
    atomic_csv(outdir/'h3_profile_scores.csv', [dict(zip(cols,[i,str(f_eval[i]),*[float(scores[key][i]) for key in cols[2:]]])) for i in range(len(f_eval))],cols)
    atomic_csv(outdir/'h3_metrics.csv',measures,list(measures[0].keys()))
    summary={
        'fold_held_out':held,'cohort':cohort,'n_eval_total':len(x_eval),
        'n_eval_genuine':int(np.sum(f_eval=='genuine')),
        'n_eval_held_out':int(np.sum(f_eval==held)),
        'n_eval_known':int(np.sum((f_eval!='genuine')&(f_eval!=held))),
        'n_calibration_clean_cohort':len(cal_rows),
        'n_item_prior_fit_genuine':len(prior_rows),
        'item_count':x_eval.shape[1],
        'transductive':True,
        'held_out_used_for_threshold_selection':False,
        'test_labels_used_in_score_computation':False,
        'cohort_constructed_for_benchmark_using_attack_family_labels':True,
        'h1_evaluation_alignment_verified':True,
        'different_calibration_population_for_b4':True,
        'methods':list(scores), 'metrics':measures,
        'cautions':[
            'Transductive scores depend on the composition and attack prevalence of the entire evaluation batch.',
            'Isolated evaluation deliberately includes 91 accounts of one held-out family; this grouping is favorable to coordinated-attack detection.',
            'Cohort members and corpus size are held constant between clean-score calibration and test within each fold.',
            'Only presence/absence of interaction was used because genuine inputs are binarized; no claims about rating-value agreement.',
            'B4 calibration from 453 genuine H1 profiles, group score calibration from independently sampled same-sized genuine training cohort.',
            'A successful score does not prove an attacker coordinated intentionally or that all unseen families will be detected.',
        ],
    }
    atomic_json(outdir/'h3_results.json',summary)


def collect(output, cohorts, folds):
    for cohort in cohorts:
        rows=[]
        for held in folds:
            p=output/cohort/held/'h3_results.json'
            if p.is_file():
                rows.extend(json.loads(p.read_text(encoding='utf-8'))['metrics'])
        if not rows:
            continue
        atomic_csv(output/cohort/'h3_fold_summary.csv',rows,list(rows[0].keys()))
        grouped={}
        for m in rows:
            key=(m['method'],m['target_calibration_fpr'])
            grouped.setdefault(key,[]).append(m)
        summary=[]
        for (method,target),rr in sorted(grouped.items()):
            summary.append(dict(cohort=cohort, method=method,target_calibration_fpr=target,n_folds=len(rr),
                                mean_held_out_fnr=float(np.mean([x['held_out_fnr'] for x in rr])),
                                mean_held_out_recall=float(np.mean([x['held_out_recall'] for x in rr])),
                                mean_actual_eval_fpr=float(np.mean([x['actual_eval_fpr'] for x in rr])),
                                mean_auroc=float(np.mean([x['auroc'] for x in rr])),
                                mean_average_precision=float(np.mean([x['average_precision'] for x in rr]))))
        atomic_csv(output/cohort/'h3_aggregate.csv',summary,list(summary[0].keys()))
        atomic_json(output/cohort/'h3_aggregate.json',{
            'cohort':cohort,'completed_folds':sorted(set(x['fold_held_out'] for x in rows)),
            'means':summary,
            'caution':'Same LOAO benchmark used repeatedly; attack-label-informed batch composition; no independent external attack validation.'})


def preflight(h1root,folds):
    required=[ROOT/'data/ml-1m/user_item_rating.txt',ROOT/'data/ml-1m/movies.dat',
              ROOT/'attack_data/ml-1m/Sur-ItemAE_fake_data_best.npz',
              ROOT/'attack_data/ml-1m/Sur-WeightedMF-sgd_fake_data_best.npz',
              ROOT/'attack_data/ml-1m/posion_data.txt',
              ROOT/'data_clean/ml_1m_attack_data_clean.py',ROOT/'new_phase4/run_h1.py']
    required += [h1root/f/'h1_features.npz' for f in folds]
    missing=[str(p) for p in required if not p.is_file()]
    if missing: raise FileNotFoundError('H3 prerequisites missing:\n'+'\n'.join(missing))
    print(f'[CHECK PASS] {len(folds)} H1 caches and raw data sources found; no B4 checkpoint required.',flush=True)


def smoke_test():
    rng=np.random.default_rng(13)
    genuine=(rng.random((190,80)) < .045).astype(np.float32)
    attacks=(rng.random((12,80)) < .045).astype(np.float32)
    attacks[:,5]=1.0  # same item; synthetic coordination
    prior=genuine_item_prior(genuine,80)
    a=coordination_scores(np.vstack([genuine,attacks]),prior,k=5)
    b=coordination_scores(np.vstack([genuine,attacks])[::-1],prior,k=5)
    for key in a:
        if not np.allclose(a[key],b[key][::-1],atol=1e-6):
            raise AssertionError(f'Permutation invariance failed: {key}')
        assert len(a[key])==202 and np.isfinite(a[key]).all()
    th=threshold_genuine(a['item_excess_max'][:190],0.05)
    assert np.isfinite(th)
    assert np.allclose(sigmoid([-80,0,80]),[0,.5,1])
    print('[H3 SMOKE PASS] label-blind cohort scores, permutation invariance, genuine threshold, no CNN.',flush=True)


def main():
    parser=argparse.ArgumentParser(description='H3: coordination across profiles, not individual novelty')
    parser.add_argument('--smoke-test',action='store_true')
    parser.add_argument('--check-only',action='store_true')
    parser.add_argument('--fold',choices=FOLDS)
    parser.add_argument('--cohort',choices=['isolated','mixed','both'],default='isolated',
                        help='isolated = genuine + held-out only (primary); mixed includes five known families (secondary)')
    parser.add_argument('--h1-root',type=Path,default=None)
    parser.add_argument('--output-root',type=Path,default=None)
    parser.add_argument('--k',type=int,default=5)
    parser.add_argument('--force',action='store_true')
    args=parser.parse_args()
    if args.smoke_test:
        smoke_test(); return
    if args.k<1: parser.error('--k must be >=1')
    h1root=args.h1_root or default_h1_root()
    output=args.output_root or h1root.parent/'h3'
    folds=[args.fold] if args.fold else list(FOLDS)
    preflight(h1root,folds)
    if args.check_only:
        print(f'[CHECK] input: {h1root}\n[CHECK] output: {output}\n[CHECK] cohorts: {args.cohort}',flush=True)
        return
    cohorts=['isolated','mixed'] if args.cohort=='both' else [args.cohort]
    for c in cohorts:
        for f in folds:
            evaluate_fold(f,h1root,output,c,args.k,args.force)
    collect(output,cohorts,FOLDS)
    print(f'[H3 COMPLETE] Saved to {output}; no previous phases modified.',flush=True)


if __name__=='__main__':main()
