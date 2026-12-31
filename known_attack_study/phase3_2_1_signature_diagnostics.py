"""Phase 3.2.1: diagnose why the sparse binary logistic baseline is so strong.

Development-only diagnostic. The locked benchmark is never rewritten. All
feature rankings and popularity rules are derived from the training partition.
No test-set scores, labels, or results are accessed.
"""
from pathlib import Path
import argparse
import csv
import json
import subprocess
import time
import hashlib
import warnings

import numpy as np

from phase1_3_pilot import (
    FAMILIES, BENCH_HASH, MANIFEST_HASH, MOVIES_HASH,
    require_hash, sha, threshold, family_metrics, save_json,
)
from phase3_1_baselines import evaluate, get_models

EXPECTED_BASELINE = "binary_profile_logistic"
TOP_K = (1,5,20,100,500)


def frequencies(X, family, cols):
    result={}
    for f in ("Genuine",*FAMILIES):
        mask=family==f
        if not mask.any():
            raise ValueError(f"Missing family: {f}")
        result[f]=X[mask][:,cols].mean(axis=0)
    return result


def rank_abs(coef, present):
    coef=np.asarray(coef,dtype=float).reshape(-1)
    # Stable column-ID tie break, exclude nonexistent metadata IDs.
    ids=np.flatnonzero(present)
    return ids[np.lexsort((ids,-np.abs(coef[ids])))]


def cross_partition_duplicates(X,ntrain,ncal):
    """Count exact duplicate groups among allowed partitions after masking."""
    groups={}
    for i,row in enumerate(np.packbits(X,axis=1)):
        h=hashlib.sha256(row.tobytes()).digest()
        p="train" if i<ntrain else "calibration" if i<ntrain+ncal else "dev"
        groups.setdefault(h,[]).append(p)
    dup=[v for v in groups.values() if len(v)>1]
    cross=[v for v in dup if len(set(v))>1]
    return {"duplicate_groups":len(dup),"cross_partition_duplicate_groups":len(cross)}


def primary_metrics(scores,nt,nc,dfam,dev10,dev1,probability=True):
    cs=scores[nt:nt+nc]
    ds=scores[nt+nc:]
    ev=evaluate(cs,ds,dfam,dev10,dev1,probability)
    p=ev["fpr_1pct"]["dev_p10"]
    match=ev["matched_dev_fp_budget_diagnostic"]
    return {"mean_family_f1":p["mean_positive_f1"],"actual_dev_fpr":p["per_family"]["Random"]["fpr"],
            "matched_dev_f1":match["mean_family_f1"],"matched_actual_dev_fpr":match["actual_dev_fpr"],
            "per_family":p["per_family"],"evaluation":ev}


def write_scores(path,ids,scores,fam,y,nt,nc,dev10,dev1):
    with path.open("w",newline="") as fp:
        w=csv.writer(fp)
        w.writerow(["partition","benchmark_row","family","label","score","dev_p10","dev_p1"])
        for k,(i,s,ff,yy) in enumerate(zip(ids[nt:],scores[nt:],fam[nt:],y[nt:])):
            w.writerow(["calibration" if k<nc else "dev",int(i),ff,int(yy),repr(float(s)),
                        0 if k<nc else int(dev10[k-nc]),0 if k<nc else int(dev1[k-nc])])


def self_test():
    assert rank_abs(np.array([1,-4,2,9]),np.array([True,True,True,False])).tolist()==[1,2,0]
    x=np.array([[0,1],[1,1],[0,1],[1,0]],dtype=np.uint8)
    assert cross_partition_duplicates(x,2,1)=={"duplicate_groups":1,"cross_partition_duplicate_groups":1}
    print("SELF-TEST PASS: ranked feature selection, missing-slot exclusion, cross-split duplicate check.")


def run(args):
    import joblib
    import scipy
    import sklearn
    from scipy.sparse import csr_matrix
    from sklearn.exceptions import ConvergenceWarning
    from threadpoolctl import threadpool_limits
    started=time.perf_counter()
    root=args.project_root.resolve()
    require_hash(args.benchmark_dir/"benchmark.npz",BENCH_HASH)
    require_hash(args.benchmark_dir/"split_manifest.csv",MANIFEST_HASH)
    require_hash(root/"data/ml-1m/movies.dat",MOVIES_HASH)
    base_path=args.baseline_dir/"phase3_1_summary.json"
    summary=json.loads(base_path.read_text())
    cfg=summary["config"]
    if summary["status"]!="COMPLETE_BASELINES_DEV_ONLY" or summary["final_test_evaluated"] is not False:
        raise RuntimeError("Complete Phase 3.1 summary required")
    if cfg["benchmark_sha256"]!=BENCH_HASH or cfg["manifest_sha256"]!=MANIFEST_HASH or cfg["input_mode"]!="masked":
        raise RuntimeError("Baseline benchmark mismatch")
    if cfg["sklearn"]!=sklearn.__version__:
        raise RuntimeError("Use the same scikit-learn version as Phase 3.1 to verify the saved model")
    model_path=args.baseline_dir/f"{EXPECTED_BASELINE}_model.joblib"
    score_path=args.baseline_dir/f"{EXPECTED_BASELINE}_scores.csv"
    expected=summary["baselines"][EXPECTED_BASELINE]
    require_hash(model_path,expected["model_sha256"])
    require_hash(score_path,expected["scores_sha256"])
    # Only load the trusted model created by the user's own Phase 3.1 runner.
    model=joblib.load(model_path)
    if model.coef_.shape!=(1,3952) or model.classes_.tolist()!=[0,1]:
        raise RuntimeError("Unexpected saved classifier shape/classes")
    with np.load(args.benchmark_dir/"benchmark.npz",allow_pickle=False) as z:
        split=z["split"]
        train=np.flatnonzero(split=="train")
        cal=np.flatnonzero(split=="calibration")
        dev=np.flatnonzero(split=="dev")
        ids=np.concatenate([train,cal,dev])
        X=z["X"][ids].copy()
        y=z["y"].reshape(-1)[ids]
        family=z["family"][ids]
        dev10=z["dev_p10"][dev].astype(bool)
        dev1=z["dev_p1"][dev].astype(bool)
    nt,nc,nd=len(train),len(cal),len(dev)
    assert (nt,nc,nd)==(12752,906,1906)
    assert X.shape==(nt+nc+nd,3952) and np.array_equal(y,(family!="Genuine").astype(y.dtype))
    assert (y[nt:nt+nc]==0).all()
    dfam=family[nt+nc:]
    for mask,k in ((dev10,67),(dev1,6)):
        assert (mask&(dfam=="Genuine")).sum()==604
        assert all((mask&(dfam==f)).sum()==k for f in FAMILIES)
    present=np.zeros(3952,dtype=bool)
    movie_titles={}
    for line in (root/"data/ml-1m/movies.dat").read_text(encoding="latin-1").splitlines():
        a,title,_=line.split("::",2)
        col=int(a)-1
        present[col]=True
        movie_titles[col]=title
    assert int((~present).sum())==69
    X[:,~present]=0
    sparse=csr_matrix(X,dtype=np.float32)
    original_scores=model.predict_proba(sparse)[:,1].astype(float)
    with score_path.open(newline="") as fp:
        rows=list(csv.DictReader(fp))
    if len(rows)!=nc+nd:
        raise RuntimeError("Saved score row count differs")
    for k,(row,i,ff,yy) in enumerate(zip(rows,ids[nt:],family[nt:],y[nt:])):
        if (int(row["benchmark_row"])!=i or row["family"]!=ff or int(row["label"])!=yy or
            row["partition"]!=("calibration" if k<nc else "dev") or
            int(row["dev_p10"])!=(0 if k<nc else int(dev10[k-nc])) or
            int(row["dev_p1"])!=(0 if k<nc else int(dev1[k-nc]))):
            raise RuntimeError("Saved score identity mismatch")
    saved_scores=np.array([float(r["score"]) for r in rows])
    if not np.isfinite(saved_scores).all():
        raise RuntimeError("Invalid saved scores")
    max_score_delta=float(np.max(np.abs(original_scores[nt:]-saved_scores)))
    if not np.allclose(original_scores[nt:],saved_scores,atol=1e-8,rtol=1e-8):
        raise RuntimeError(f"Saved model score reproduction failed: {max_score_delta}")
    original=primary_metrics(original_scores,nt,nc,dfam,dev10,dev1)
    if original["evaluation"]!=expected["evaluation"]:
        # Save/report scores are exactly round-tripped as floats; model
        # reproduction may differ in insignificant last digits. Verify decisions
        # and use the saved scores for the reference threshold on this comparison.
        stable=primary_metrics(np.concatenate([original_scores[:nt],saved_scores]),nt,nc,dfam,dev10,dev1)
        if stable["evaluation"]!=expected["evaluation"]:
            raise RuntimeError("Original saved score metrics did not reproduce")
        original=stable
    coef=model.coef_.reshape(-1)
    ordered=rank_abs(coef,present)
    popularity=X[:nt][family[:nt]=="Genuine"].sum(axis=0)
    target=int(np.argmax(popularity))
    popular=np.argsort(popularity)[::-1]
    top10=popular[(popular!=target)&present[popular]][:10]
    target_and_top10=np.concatenate(([target],top10))
    focus=np.unique(np.concatenate([ordered[:30],target_and_top10]))
    train_freq=frequencies(X[:nt],family[:nt],focus)
    dev_freq=frequencies(X[nt+nc:],dfam,focus)
    fi={int(c):i for i,c in enumerate(focus)}
    rank={int(c):i+1 for i,c in enumerate(ordered)}
    signatures=[]
    for c in focus:
        c=int(c); i=fi[c]
        signatures.append({"column_zero_based":c,"movie_id":c+1,"title":movie_titles[c],
                           "coefficient":float(coef[c]),"absolute_coefficient_rank":rank[c],
                           "train_genuine_popularity":int(popularity[c]),
                           "train_presence":{f:float(a[i]) for f,a in train_freq.items()},
                           "full_dev_presence":{f:float(a[i]) for f,a in dev_freq.items()}})
    signatures.sort(key=lambda x:x["absolute_coefficient_rank"])
    out=args.output_dir
    out.mkdir(parents=True,exist_ok=False)
    config={"phase":"3.2.1","input_mode":"masked","benchmark_sha256":BENCH_HASH,
            "manifest_sha256":MANIFEST_HASH,"phase3_1_summary_sha256":sha(base_path),
            "script_sha256":sha(__file__),"source_model_sha256":expected["model_sha256"],
            "source_score_sha256":expected["scores_sha256"],
            "source_model_score_max_abs_difference":max_score_delta,
            "train_only_feature_ranking":True,"final_test_evaluated":False,
            "selection_method":"descending absolute coefficient trained on locked training rows only; tie by item column ID",
            "top_k_removal":list(TOP_K),"sklearn":sklearn.__version__,"numpy":np.__version__,
            "scipy":scipy.__version__,
            "git_commit":subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip(),
            "diagnostic_only":"Temporary masks, not a new confirmatory benchmark or deployment prescription"}
    save_json(out/"run_config.json",config)
    save_json(out/"item_signatures.json",{"target_column":target,"target_movie_id":target+1,
              "target_train_genuine_count":int(popularity[target]),"top10_other_popular_columns":top10.tolist(),
              "signatures":signatures})
    with (out/"item_signatures.csv").open("w",newline="") as fp:
        w=csv.writer(fp)
        fams=("Genuine",*FAMILIES)
        w.writerow(["column","movie_id","title","coefficient","abs_rank","train_genuine_popularity",
                    *["train_"+f for f in fams],*["dev_"+f for f in fams]])
        for r in signatures:
            w.writerow([r["column_zero_based"],r["movie_id"],r["title"],r["coefficient"],
                        r["absolute_coefficient_rank"],r["train_genuine_popularity"],
                        *[r["train_presence"][f] for f in fams],*[r["full_dev_presence"][f] for f in fams]])
    print("PHASE 3.2.1 — TRAIN-DERIVED ITEM SIGNATURE DIAGNOSTIC",flush=True)
    print(f"Verified raw logistic: F1={100*original['mean_family_f1']:.2f}%, score delta={max_score_delta:.3g}",flush=True)
    print(f"Most popular genuine training item: column {target}, MovieID {target+1}",flush=True)
    for r in signatures[:10]:
        print(f"rank {r['absolute_coefficient_rank']:2d} MovieID {r['movie_id']:4d} coef {r['coefficient']:+.4f}; "
              +", ".join(f"{f}={100*v:.1f}%" for f,v in r["train_presence"].items()),flush=True)
    rules={}
    for name,s in (("train_popular_target_present",X[:,target].astype(float)),
                   ("target_and_top10_popular_count",X[:,target_and_top10].sum(axis=1).astype(float))):
        rules[name]=primary_metrics(s,nt,nc,dfam,dev10,dev1,probability=False)
        print(f"rule {name}: F1={100*rules[name]['mean_family_f1']:.2f}%",flush=True)
    variants={}
    masks={"popular_target_removed":np.array([target]),"target_and_top10_popular_removed":target_and_top10,
           **{f"top_abs_{k}_removed":ordered[:k] for k in TOP_K}}
    for name,columns in masks.items():
        x=X.copy()
        x[:,columns]=0
        dup=cross_partition_duplicates(x,nt,nc)
        sp=csr_matrix(x,dtype=np.float32)
        # Frozen classifier stress test, independently recalibrated on masked
        # genuine calibration rows; no claims of a newly trained model here.
        frozen=model.predict_proba(sp)[:,1].astype(float)
        fresult=primary_metrics(frozen,nt,nc,dfam,dev10,dev1)
        # Fresh classifier trained under same temporary mask, using training only.
        new=get_models()[EXPECTED_BASELINE]
        with warnings.catch_warnings():
            warnings.simplefilter("error",ConvergenceWarning)
            with threadpool_limits(limits=4):
                new.fit(sp[:nt],y[:nt])
                fresh=new.predict_proba(sp)[:,1].astype(float)
        fresh_result=primary_metrics(fresh,nt,nc,dfam,dev10,dev1)
        p=out/f"{name}_refit_scores.csv"
        write_scores(p,ids,fresh,family,y,nt,nc,dev10,dev1)
        joblib.dump(new,out/f"{name}_refit_model.joblib")
        variants[name]={"removed_count":len(columns),"removed_columns":columns.astype(int).tolist(),
                        "post_mask_allowed_partition_duplicates":dup,"frozen_recalibrated":fresult,
                        "refitted":fresh_result,"refit_scores_sha256":sha(p),
                        "refit_model_sha256":sha(out/f"{name}_refit_model.joblib")}
        print(f"{name}: frozen F1={100*fresult['mean_family_f1']:.2f}%, "
              f"refit F1={100*fresh_result['mean_family_f1']:.2f}%, cross-split duplicate groups={dup['cross_partition_duplicate_groups']}",flush=True)
        del x,sp,new,frozen,fresh
    save_json(out/"phase3_2_1_summary.json",{"status":"COMPLETE_SIGNATURE_DIAGNOSTIC_DEV_ONLY",
              "config":config,"original":original,"rules":rules,"variants":variants,
              "target_column":target,"top10_popular_columns":top10.tolist(),
              "item_signatures_sha256":sha(out/"item_signatures.json"),
              "elapsed_seconds":time.perf_counter()-started,"final_test_evaluated":False})
    print("STATUS: COMPLETE_SIGNATURE_DIAGNOSTIC_DEV_ONLY\nSaved:",out,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--project-root",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--benchmark-dir",type=Path)
    p.add_argument("--baseline-dir",type=Path)
    p.add_argument("--output-dir",type=Path)
    a=p.parse_args()
    if a.self_test:
        self_test()
    elif None in (a.benchmark_dir,a.baseline_dir,a.output_dir):
        p.error("Provide benchmark, baseline and output directories.")
    else:
        run(a)
