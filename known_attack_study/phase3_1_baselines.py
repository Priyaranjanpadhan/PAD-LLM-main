"""Phase 3.1: independent classical baselines, masked known-attack benchmark.

Train only on locked training rows; calibrate on genuine calibration users,
evaluate development only. No tuning on or scoring of final-test rows.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
import types

import numpy as np

from phase1_3_pilot import (
    FAMILIES, BENCH_HASH, MANIFEST_HASH, SEM_HASH, MOVIES_HASH,
    require_hash, sha, threshold, family_metrics, save_json,
)

FEATURE_NAMES = ("profile_length", "semantic_mean_half", "semantic_max_half",
                 "semantic_variance", "normalized_genre_entropy")
SEED = 42


def descriptors(x, sem, genres, batch=128):
    """The four historical B3 descriptors on binary masks, plus profile length."""
    x=np.asarray(x)
    sem=np.asarray(sem,dtype=np.float32)
    genres=np.asarray(genres,dtype=np.float32)
    if x.ndim!=2 or sem.ndim!=2 or genres.ndim!=2 or x.shape[1]!=sem.shape[0] or x.shape[1]!=genres.shape[0]:
        raise ValueError("Inconsistent descriptor input shapes")
    def unit(a):
        return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-8)
    unit_movies=unit(sem)
    result=[]
    for i in range(0,len(x),batch):
        p=x[i:i+batch].astype(np.float32)
        if not ((p==0)|(p==1)).all():
            raise ValueError("Expected binary input")
        total=p.sum(axis=1)
        safe=np.maximum(total,1e-8)
        taste=p@sem/safe[:,None]
        mismatch=1-np.clip(unit(taste)@unit_movies.T,-1,1)
        mean=(p*mismatch).sum(axis=1)/safe
        var=(p*(mismatch-mean[:,None])**2).sum(axis=1)/safe
        maximum=np.where(p>0,mismatch,-1e6).max(axis=1)
        maximum=np.where(total>0,maximum,0)
        mass=p@genres
        prob=mass/np.maximum(mass.sum(axis=1,keepdims=True),1e-8)
        entropy=-(prob*np.log(np.maximum(prob,1e-8))).sum(axis=1)/np.log(max(2,genres.shape[1]))
        result.append(np.stack([total,mean/2,maximum/2,var,entropy],axis=1))
    z=np.concatenate(result)
    if not np.isfinite(z).all():
        raise FloatingPointError("Nonfinite features")
    return z


def get_models():
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    def lr():
        return LogisticRegression(C=1.,class_weight="balanced",solver="liblinear",
                                  max_iter=2000,random_state=SEED)
    return {
        "descriptor_logistic":make_pipeline(StandardScaler(),lr()),
        "descriptor_random_forest":RandomForestClassifier(n_estimators=200,max_depth=12,
                            min_samples_leaf=5,class_weight="balanced_subsample",
                            random_state=SEED,n_jobs=-1),
        "binary_profile_logistic":lr(),
    }


def evaluate(cs,ds,family,dev10,dev1,probability):
    results={}
    settings=[("fpr_1pct",threshold(cs,.01)),("fpr_5pct",threshold(cs,.05))]
    if probability:
        settings.append(("fixed_0_95",.95))
    for name,t in settings:
        results[name]={"calibration_fpr":float((cs>t).mean()),"threshold":t}
        for sl,mask in (("dev_p10",dev10),("dev_p1",dev1)):
            results[name][sl]=family_metrics(ds[mask],family[mask],t)
    d=ds[dev10]
    f=family[dev10]
    neg=d[f=="Genuine"]
    if len(neg)!=604:
        raise ValueError("Unexpected genuine development count")
    t=float(np.sort(neg)[::-1][6])
    diagnostic=family_metrics(d,f,t)
    assert int((neg>t).sum())<=6
    results["matched_dev_fp_budget_diagnostic"]={
        "max_false_positives":6,"n_genuine":604,
        "actual_dev_fpr":diagnostic["per_family"]["Random"]["fpr"],
        "mean_family_f1":diagnostic["mean_positive_f1"],"threshold":t,
        "per_family":diagnostic["per_family"],
        "warning":"Development-only descriptive threshold; do not use on final test."
    }
    return results


def self_test():
    x=np.array([[1,0,0],[1,1,0],[0,0,0],[0,0,1]],dtype=np.uint8)
    e=np.array([[1,0],[-1,0],[0,1]],dtype=np.float32)
    g=np.array([[1,0],[0,1],[1,1]],dtype=np.float32)
    f=descriptors(x,e,g,batch=2)
    assert f.shape==(4,5) and np.isfinite(f).all()
    assert np.allclose(f[0],[1,0,0,0,0])
    assert np.allclose(f[2],0)
    assert np.allclose(f[1],[2,.5,.5,0,1])
    assert np.allclose(f[3],[1,0,0,0,1])
    assert np.allclose(f,descriptors(x,e,g,batch=3))
    from scipy.sparse import csr_matrix
    from sklearn.base import clone
    for name,model in get_models().items():
        data=csr_matrix(x) if name=="binary_profile_logistic" else f
        m=clone(model).fit(data,np.array([0,1,0,1]))
        assert np.isfinite(m.predict_proba(data)).all()
    print("SELF-TEST PASS: descriptor edge cases, batching and classical model fit/predict.")


def run(args):
    started=time.perf_counter()
    import torch
    import scipy
    import sklearn
    import joblib
    from scipy.sparse import csr_matrix
    from sklearn.exceptions import ConvergenceWarning
    import warnings
    root=args.project_root.resolve()
    sys.path.insert(0,str(root))
    require_hash(args.benchmark_dir/"benchmark.npz",BENCH_HASH)
    require_hash(args.benchmark_dir/"split_manifest.csv",MANIFEST_HASH)
    require_hash(root/"data/ml-1m/movies.dat",MOVIES_HASH)
    require_hash(root/"data/ml-1m/movies.dat_t5_svd_16d.pt",SEM_HASH)
    require_hash(root/"phase3/main_phase3_B3.py","edfd9878b4b0c4b498a3ed171c49e74c6f08a8b05666206e3e71315e83f9a46a")
    require_hash(root/"phase3/main_phase3_B1&B2.py","3e9c88e6b2e5ad0699e157da6b48e817116a26b3a2ba1379e65df98e2d8cbbac")
    require_hash(root/"cnn_model.py","cc30011d8c4a34da44b53942140a016af1489d9f99fead2a21ca1bb69c7dee1f")
    spec=importlib.util.spec_from_file_location("historical_descriptors",root/"phase3/main_phase3_B3.py")
    b3=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=b3
    spec.loader.exec_module(b3)
    phase2=json.loads((args.phase2_dir/"phase2_summary.json").read_text())
    if phase2.get("status")!="COMPLETE_ABLATION_DEV_ONLY" or phase2.get("final_test_evaluated") is not False:
        raise RuntimeError("Complete Phase 2 summary required")
    cfg2=phase2["config"]
    if cfg2["input_mode"]!="masked" or cfg2["benchmark_sha256"]!=BENCH_HASH or cfg2["manifest_sha256"]!=MANIFEST_HASH:
        raise RuntimeError("Phase 2 benchmark mismatch")
    with np.load(args.benchmark_dir/"benchmark.npz",allow_pickle=False) as z:
        split=z["split"]
        train=np.flatnonzero(split=="train")
        dev=np.flatnonzero(split=="dev")
        cal=np.flatnonzero(split=="calibration")
        ids=np.concatenate([train,cal,dev])
        # Only retrieve feature and label rows for training, calibration and development.
        X=z["X"][ids].copy()
        y=z["y"].reshape(-1)[ids]
        fam=z["family"][ids]
        dev10=z["dev_p10"][dev].astype(bool)
        dev1=z["dev_p1"][dev].astype(bool)
    nt,nc,nd=len(train),len(cal),len(dev)
    assert (nt,nc,nd)==(12752,906,1906)
    assert X.shape==(nt+nc+nd,3952)
    assert np.array_equal(y,(fam!="Genuine").astype(y.dtype))
    assert (y[nt:nt+nc]==0).all()
    dfam=fam[nt+nc:]
    for mask,k in ((dev10,67),(dev1,6)):
        assert (mask&(dfam=="Genuine")).sum()==604
        assert all((mask&(dfam==f)).sum()==k for f in FAMILIES)
    present=np.zeros(3952,dtype=bool)
    for line in (root/"data/ml-1m/movies.dat").read_text(encoding="latin-1").splitlines():
        present[int(line.split("::",1)[0])-1]=True
    assert int((~present).sum())==69
    X[:,~present]=0
    sem=torch.load(root/"data/ml-1m/movies.dat_t5_svd_16d.pt",map_location="cpu",weights_only=True).float()
    genres=b3.load_movie_genres(root/"data/ml-1m/movies.dat",3952).float()
    assert sem.shape==(3952,16)
    # Confirm the independent implementation against the actual historical B3
    # code on genuine training/attack training rows only (no network fitted).
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=4):
        features=descriptors(X,sem.numpy(),genres.numpy())
    torch.set_num_threads(min(4,torch.get_num_threads()))
    sample=np.random.default_rng(SEED).choice(nt,size=64,replace=False)
    dummy=types.SimpleNamespace(genre_multihot=genres)
    historical=b3.CNN3DSemanticB3.anomaly_descriptors(dummy,torch.from_numpy(X[sample]).float(),sem)
    delta=float(np.max(np.abs(historical.numpy()-features[sample,1:])))
    if not np.allclose(historical.numpy(),features[sample,1:],atol=2e-5,rtol=2e-5):
        raise RuntimeError(f"Descriptor parity check failed: max absolute error {delta}")
    print(f"PHASE 3.1 — CPU BASELINES, MASKED INPUT; train={nt}, calibration={nc}, development={nd}",flush=True)
    print(f"Descriptor parity check passed, max absolute error {delta:.3g}",flush=True)
    out=args.output_dir
    out.mkdir(parents=True,exist_ok=False)
    config={"phase":"3.1","seed":SEED,"input_mode":"masked","train":nt,"calibration":nc,"development":nd,
            "benchmark_sha256":BENCH_HASH,"manifest_sha256":MANIFEST_HASH,"semantics_sha256":SEM_HASH,
            "movies_sha256":MOVIES_HASH,"script_sha256":sha(__file__),
            "phase2_summary_sha256":sha(args.phase2_dir/"phase2_summary.json"),
            "git_commit":subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip(),
            "numpy":np.__version__,"scipy":scipy.__version__,"sklearn":sklearn.__version__,"torch":str(torch.__version__),
            "feature_names":FEATURE_NAMES,"descriptor_parity_max_abs_error":delta,
            "training_only_fitting":True,"final_test_evaluated":False,
            "primary_dev":"mean family positive F1 at 1% genuine calibration FPR",
            "hyperparameter_selection":"fixed settings, no tuning"}
    save_json(out/"run_config.json",config)
    sparse=None
    models=get_models()
    results={}
    for name in ("profile_length",*models):
        t0=time.perf_counter()
        probability=name!="profile_length"
        if not probability:
            scores=features[:,0].astype(float)
            model_hash=None
            spec_name="One-sided raw profile interaction count (no fitting)"
        else:
            m=models[name]
            if name=="binary_profile_logistic":
                if sparse is None:
                    sparse=csr_matrix(X,dtype=np.float32)
                inputs=sparse
            else:
                inputs=features
            print("Fitting:",name,flush=True)
            with warnings.catch_warnings():
                warnings.simplefilter("error",ConvergenceWarning)
                with threadpool_limits(limits=4):
                    m.fit(inputs[:nt],y[:nt])
                    scores=m.predict_proba(inputs)[:,1].astype(float)
            joblib.dump(m,out/f"{name}_model.joblib")
            model_hash=sha(out/f"{name}_model.joblib")
            spec_name=str(m)
        if not np.isfinite(scores).all():
            raise FloatingPointError("Nonfinite scores")
        cs=scores[nt:nt+nc]
        ds=scores[nt+nc:]
        evaluation=evaluate(cs,ds,dfam,dev10,dev1,probability)
        path=out/f"{name}_scores.csv"
        with path.open("w",newline="") as fp:
            w=csv.writer(fp)
            w.writerow(["partition","benchmark_row","family","label","score","dev_p10","dev_p1"])
            for k,(i,score,ff,yy) in enumerate(zip(ids[nt:],scores[nt:],fam[nt:],y[nt:])):
                w.writerow(["calibration" if k<nc else "dev",int(i),ff,int(yy),repr(float(score)),
                            0 if k<nc else int(dev10[k-nc]),0 if k<nc else int(dev1[k-nc])])
        with path.open(newline="") as fp:
            reread=list(csv.DictReader(fp))
        if [int(row["benchmark_row"]) for row in reread]!=ids[nt:].tolist() or [int(row["label"]) for row in reread]!=y[nt:].tolist():
            raise RuntimeError("Saved score rows misaligned")
        r=np.array([float(row["score"]) for row in reread])
        assert evaluate(r[:nc],r[nc:],dfam,dev10,dev1,probability)==evaluation
        primary=evaluation["fpr_1pct"]["dev_p10"]
        match=evaluation["matched_dev_fp_budget_diagnostic"]
        results[name]={"definition":spec_name,"mean_family_f1":primary["mean_positive_f1"],
                       "actual_dev_fpr":primary["per_family"]["Random"]["fpr"],
                       "matched_dev_f1":match["mean_family_f1"],"matched_actual_dev_fpr":match["actual_dev_fpr"],
                       "evaluation":evaluation,"seconds":time.perf_counter()-t0,
                       "model_sha256":model_hash,"scores_sha256":sha(path)}
        print(f"{name}: calibrated F1={100*primary['mean_positive_f1']:.2f}%; "
              f"dev FPR={100*primary['per_family']['Random']['fpr']:.2f}%; matched dev F1={100*match['mean_family_f1']:.2f}%",flush=True)
        save_json(out/"phase3_1_summary.json",{"status":"PARTIAL_DEV_ONLY","config":config,"baselines":results})
    deep={name:{"mean_family_f1":v["mean_family_f1"],"actual_dev_fpr":v["actual_dev_fpr"],
                "matched_dev_f1":v["matched_development_fp_budget_diagnostic"]["mean_family_f1"]}
          for name,v in phase2["variants"].items()}
    save_json(out/"phase3_1_summary.json",{"status":"COMPLETE_BASELINES_DEV_ONLY","config":config,
              "baselines":results,"phase2_deep_comparators":deep,
              "elapsed_seconds":time.perf_counter()-started,"final_test_evaluated":False})
    print("STATUS: COMPLETE_BASELINES_DEV_ONLY\nSaved:",out,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--project-root",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--benchmark-dir",type=Path)
    p.add_argument("--phase2-dir",type=Path)
    p.add_argument("--output-dir",type=Path)
    a=p.parse_args()
    if a.self_test:
        self_test()
    elif None in (a.benchmark_dir,a.phase2_dir,a.output_dir):
        p.error("Provide benchmark, Phase 2 and output directories.")
    else:
        run(a)
