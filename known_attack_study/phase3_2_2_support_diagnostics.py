"""Phase 3.2.2: bounded genuine-support and profile-length diagnostic.

All support counts and mask definitions come only from genuine training rows.
Keep the locked benchmark unchanged and never score the reserved test.
"""
from pathlib import Path
import argparse
import csv
import json
import subprocess
import time
import warnings

import numpy as np

from phase1_3_pilot import FAMILIES, BENCH_HASH, MANIFEST_HASH, MOVIES_HASH, require_hash, sha, save_json
from phase3_1_baselines import get_models
from phase3_2_1_signature_diagnostics import primary_metrics, cross_partition_duplicates, write_scores

SUPPORT_LIMITS=(1,5,20)
FEATURE_NAMES=("length","count_zero_support","fraction_zero_support","count_support_lt5",
               "fraction_support_lt5","count_support_lt20","fraction_support_lt20",
               "mean_log1p_support","std_log1p_support")


def support_masks(support,present):
    return {f"support_lt{k}":present&(support<k) for k in SUPPORT_LIMITS}


def support_features(X,support,present):
    n=X.sum(axis=1).astype(float)
    safe=np.maximum(n,1)
    masks=support_masks(support,present)
    result=[n]
    for m in masks.values():
        c=X[:,m].sum(axis=1).astype(float)
        result.extend([c,c/safe])
    log=np.log1p(support).astype(float)
    avg=X@log/safe
    variance=np.maximum(X@(log**2)/safe-avg**2,0)
    result.extend([avg,np.sqrt(variance)])
    z=np.stack(result,axis=1)
    if not np.isfinite(z).all():
        raise FloatingPointError("Invalid support features")
    return z


def family_stats(features,family):
    result={}
    for f in ("Genuine",*FAMILIES):
        rows=features[family==f]
        if not len(rows):
            raise ValueError(f"Empty family: {f}")
        result[f]={"profiles":len(rows),"median_length":float(np.median(rows[:,0])),
                   "median_zero_support_count":float(np.median(rows[:,1])),
                   "fraction_profiles_touching_zero_support":float((rows[:,1]>0).mean()),
                   "mean_zero_support_fraction":float(rows[:,2].mean()),
                   "fraction_profiles_touching_support_lt5":float((rows[:,3]>0).mean()),
                   "fraction_profiles_touching_support_lt20":float((rows[:,5]>0).mean())}
    return result


def compact_result(r):
    return {k:r[k] for k in ("mean_family_f1","actual_dev_fpr","matched_dev_f1","matched_actual_dev_fpr","per_family")}


def self_test():
    x=np.array([[1,0,1,0],[0,1,1,0],[0,0,0,0]],dtype=np.uint8)
    support=np.array([0,4,20,0])
    present=np.array([True,True,True,False])
    z=support_features(x,support,present)
    assert z.shape==(3,len(FEATURE_NAMES))
    assert np.allclose(z[0,:7],[2,1,.5,1,.5,1,.5])
    assert np.allclose(z[1,:7],[2,0,0,1,.5,1,.5])
    assert np.allclose(z[2],0)
    assert support_masks(support,present)["support_lt1"].tolist()==[True,False,False,False]
    print("SELF-TEST PASS: genuine-support masks, absent metadata exclusion and feature edge cases.")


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
    prior_file=args.signature_dir/"phase3_2_1_summary.json"
    prior=json.loads(prior_file.read_text())
    if (prior["status"]!="COMPLETE_SIGNATURE_DIAGNOSTIC_DEV_ONLY" or
        prior["config"]["benchmark_sha256"]!=BENCH_HASH or prior["config"]["manifest_sha256"]!=MANIFEST_HASH
        or prior["final_test_evaluated"] is not False):
        raise RuntimeError("Completed compatible Phase 3.2.1 required")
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
    assert X.shape==(nt+nc+nd,3952)
    assert np.array_equal(y,(family!="Genuine").astype(y.dtype))
    assert (y[nt:nt+nc]==0).all()
    dfam=family[nt+nc:]
    for mask,k in ((dev10,67),(dev1,6)):
        assert (mask&(dfam=="Genuine")).sum()==604
        assert all((mask&(dfam==f)).sum()==k for f in FAMILIES)
    present=np.zeros(3952,dtype=bool)
    for line in (root/"data/ml-1m/movies.dat").read_text(encoding="latin-1").splitlines():
        present[int(line.split("::",1)[0])-1]=True
    assert int((~present).sum())==69
    X[:,~present]=0
    support=X[:nt][family[:nt]=="Genuine"].sum(axis=0)
    masks=support_masks(support,present)
    with threadpool_limits(limits=4):
        features=support_features(X,support,present)
    stats={"train":family_stats(features[:nt],family[:nt]),"full_dev":family_stats(features[nt+nc:],dfam)}
    counts={name:int(m.sum()) for name,m in masks.items()}
    out=args.output_dir
    out.mkdir(parents=True,exist_ok=False)
    config={"phase":"3.2.2","input_mode":"metadata_masked","benchmark_sha256":BENCH_HASH,
            "manifest_sha256":MANIFEST_HASH,"phase3_2_1_summary_sha256":sha(prior_file),
            "script_sha256":sha(__file__),"git_commit":subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip(),
            "numpy":np.__version__,"scipy":scipy.__version__,"sklearn":sklearn.__version__,
            "support_population":"Genuine training users only","support_limits":list(SUPPORT_LIMITS),
            "feature_names":list(FEATURE_NAMES),"train_only_fitting":True,"temporary_diagnostic_masks":True,
            "final_test_evaluated":False}
    save_json(out/"run_config.json",config)
    np.save(out/"genuine_train_item_support.npy",support,allow_pickle=False)
    save_json(out/"support_by_family.json",stats)
    print("PHASE 3.2.2 — GENUINE SUPPORT AND LENGTH DIAGNOSTICS",flush=True)
    print("Metadata-present item counts by train support:",counts,flush=True)
    for f,row in stats["full_dev"].items():
        print(f"{f}: median length={row['median_length']:.0f}, median zero-support count={row['median_zero_support_count']:.0f}, "
              f"touch zero-support={100*row['fraction_profiles_touching_zero_support']:.2f}%",flush=True)
    detail={}
    report={}
    def record(name,scores,probability,model=None,extra=None):
        full=primary_metrics(scores,nt,nc,dfam,dev10,dev1,probability=probability)
        path=out/f"{name}_scores.csv"
        write_scores(path,ids,scores,family,y,nt,nc,dev10,dev1)
        with path.open(newline="") as fp:
            rows=list(csv.DictReader(fp))
        if [int(r["benchmark_row"]) for r in rows]!=ids[nt:].tolist():
            raise RuntimeError("Score artifact row order mismatch")
        saved=np.array([float(r["score"]) for r in rows])
        if compact_result(primary_metrics(np.concatenate([scores[:nt],saved]),nt,nc,dfam,dev10,dev1,probability=probability))!=compact_result(full):
            raise RuntimeError("Saved metrics mismatch")
        model_hash=None
        if model is not None:
            p=out/f"{name}_model.joblib"
            joblib.dump(model,p)
            model_hash=sha(p)
        detail[name]={"metrics":full,"scores_sha256":sha(path),"model_sha256":model_hash,**(extra or {})}
        report[name]={**compact_result(full),"scores_sha256":sha(path),"model_sha256":model_hash,**(extra or {})}
        print(f"{name}: calibrated F1={100*full['mean_family_f1']:.2f}%, "
              f"dev FPR={100*full['actual_dev_fpr']:.2f}%, matched-dev F1={100*full['matched_dev_f1']:.2f}%",flush=True)
    # Rules have no trained parameters; thresholds use only genuine calibration.
    record("zero_support_count",features[:,1],False)
    record("zero_support_fraction",features[:,2],False)
    # A learned classifier on length can detect both tails and fixed lengths;
    # the previous one-sided length rule could not do this.
    for name,kind,a in (
        ("learned_length_random_forest","descriptor_random_forest",features[:,:1]),
        ("support_feature_logistic","descriptor_logistic",features),
        ("support_feature_random_forest","descriptor_random_forest",features)):
        model=get_models()[kind]
        with warnings.catch_warnings():
            warnings.simplefilter("error",ConvergenceWarning)
            with threadpool_limits(limits=4):
                model.fit(a[:nt],y[:nt])
                scores=model.predict_proba(a)[:,1].astype(float)
        record(name,scores,True,model,{"definition":"length only" if name.startswith("learned_length") else "nine length and train-only support statistics"})
    # Same raw logistic architecture as Phase 3.1, refitted under each
    # predeclared label-independent support condition. No deep comparison
    # under these masks is claimed without training deep models likewise.
    for name,mask in masks.items():
        x=X.copy()
        x[:,mask]=0
        duplicates=cross_partition_duplicates(x,nt,nc)
        sp=csr_matrix(x,dtype=np.float32)
        model=get_models()["binary_profile_logistic"]
        with warnings.catch_warnings():
            warnings.simplefilter("error",ConvergenceWarning)
            with threadpool_limits(limits=4):
                model.fit(sp[:nt],y[:nt])
                scores=model.predict_proba(sp)[:,1].astype(float)
        record(f"binary_logistic_{name}_masked",scores,True,model,
               {"removed_metadata_present_items":int(mask.sum()),"post_mask_allowed_partition_duplicates":duplicates})
        del x,sp,model,scores
    save_json(out/"phase3_2_2_detailed_metrics.json",detail)
    save_json(out/"phase3_2_2_summary.json",{"status":"COMPLETE_SUPPORT_DIAGNOSTIC_DEV_ONLY",
              "config":config,"support_item_counts":counts,"family_stats":stats,
              "prior_binary_logistic_f1":prior["original"]["mean_family_f1"],"results":report,
              "elapsed_seconds":time.perf_counter()-started,"final_test_evaluated":False})
    print("STATUS: COMPLETE_SUPPORT_DIAGNOSTIC_DEV_ONLY\nSaved:",out,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--project-root",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--benchmark-dir",type=Path)
    p.add_argument("--signature-dir",type=Path)
    p.add_argument("--output-dir",type=Path)
    a=p.parse_args()
    if a.self_test:
        self_test()
    elif None in (a.benchmark_dir,a.signature_dir,a.output_dir):
        p.error("Provide benchmark, signature diagnostic and output directories.")
    else:
        run(a)
