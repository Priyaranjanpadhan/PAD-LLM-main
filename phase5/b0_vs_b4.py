#!/usr/bin/env python3
"""Day 1: paired, known-only calibrated B0 vs B4 comparison.

Inputs: saved per-fold test embeddings + detectors (B0 and B4), H1 B4 features
with disjoint genuine calibration/evaluation labels, original fold_results.json.
No CNN training, and never calibrate on held-out attacks.

Limit: original cached test embeddings contain 18 held-out attacks per family,
not all 91 in the H1 evaluation. Report this limitation explicitly.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score, roc_auc_score

FAMILIES = ["GOAT", "ItemAE", "WRMF_SGD", "Random", "Average", "Bandwagon"]
MODELS = {"B0": "LOAO_ML1M", "B4": "phase3/b4"}
TARGETS = (0.01, 0.05)


def safe_tensor_load(path: Path) -> np.ndarray:
    """Use the secure PyTorch weights-only loader for trusted experiment tensors."""
    t = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(t, torch.Tensor) or t.ndim != 2 or t.shape[1] != 64:
        raise ValueError(f"Expected [n,64] tensor: {path}; got {type(t)} / {getattr(t, 'shape', None)}")
    return t.detach().float().cpu().numpy()


def detector_logits(features: np.ndarray, ckpt_path: Path) -> np.ndarray:
    """Exact saved detector inference, independently verified on H1 stored logits.

    Sequential FC indices 0,2,4,7; ReLU between Linear layers.
    Dropout (index 6) inactive during evaluation.
    """
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    expected = {f"fc.{i}.{which}" for i in (0, 2, 4, 7) for which in ("weight", "bias")}
    if not isinstance(sd, dict) or set(sd.keys()) != expected:
        raise ValueError(f"Unexpected detector checkpoint keys in {ckpt_path}: {list(sd.keys()) if isinstance(sd,dict) else type(sd)}")
    x = torch.from_numpy(features).float()
    with torch.inference_mode():
        for idx in (0, 2, 4, 7):
            x = F.linear(x, sd[f"fc.{idx}.weight"], sd[f"fc.{idx}.bias"])
            if idx != 7:
                x = F.relu(x)
    return x.reshape(-1).numpy().astype(np.float64)


def sigmoid(v: np.ndarray) -> np.ndarray:
    # Compute numerically stable sigmoid in float64 to preserve ranking.
    p = np.empty_like(v, dtype=np.float64)
    pos = v >= 0
    p[pos] = 1.0 / (1.0 + np.exp(-v[pos]))
    e = np.exp(v[~pos])
    p[~pos] = e / (1.0 + e)
    return p


def calibrated_threshold(cal_genuine: np.ndarray, target_fpr: float) -> tuple[float, int]:
    """Highest false-positive budget not exceeding floor(alpha*N).

    Predict attack for score > threshold. Handles score ties conservatively.
    Never inspect the held-out attack scores here.
    """
    n = len(cal_genuine)
    k = int(np.floor(target_fpr * n))
    if not n or not (0 <= k < n):
        raise ValueError("Invalid calibration size / false-positive target")
    ascending = np.sort(np.asarray(cal_genuine, dtype=np.float64))
    boundary = ascending[n - k - 1]
    return float(np.nextafter(boundary, np.inf)), k


def load_alignment(b4_features: np.ndarray, npz_path: Path, held_out: str):
    """Match the archived B4 test rows to H1 feature rows, preserving row order.

    This uses nearest neighbors only to recover genuine vs held-out labels and
    genuine calibration/evaluation membership; NO held-out scores are used for
    threshold selection. Matches must be 1:1 with nearly identical embeddings.
    """
    with np.load(npz_path, allow_pickle=False) as f:
        z_cal, z_eval = f["cal_z"], f["eval_z"]
        family_cal, family_eval = f["cal_family"].astype(str), f["eval_family"].astype(str)
        logits = np.concatenate([f["cal_logits"], f["eval_logits"]]).astype(np.float64)
    all_z = np.vstack([z_cal, z_eval])
    families = np.concatenate([family_cal, family_eval])
    n_cal = len(z_cal)
    dist, ix = cKDTree(all_z).query(b4_features, k=1)
    if np.any(~np.isfinite(dist)) or np.max(dist) >= 1e-3:
        raise ValueError(f"H1-B4 embedding match failed for {held_out}: max Euclidean distance {np.max(dist):.6g}")
    if len(np.unique(ix)) != len(ix):
        raise ValueError(f"H1 alignment not one-to-one for {held_out}")
    roles = np.where(ix < n_cal, "calibration", "evaluation")
    genuine = families[ix] == "genuine"
    malicious = families[ix] == held_out
    if np.any(~(genuine | malicious)):
        raise ValueError(f"Some B4 test rows match an unexpected attack family in {held_out}")
    cal_mask = genuine & (roles == "calibration")
    gen_eval = genuine & (roles == "evaluation")
    atk_eval = malicious & (roles == "evaluation")
    if int(cal_mask.sum()) != 453 or int(gen_eval.sum()) != 1359 or int(atk_eval.sum()) != 18:
        raise ValueError(f"Unexpected split for {held_out}: calibration genuine={cal_mask.sum()}, "
                         f"eval genuine={gen_eval.sum()}, held-out={atk_eval.sum()}")
    return cal_mask, gen_eval, atk_eval, logits[ix], ix, dist


def check_reference_counts(root: Path, variant: str, family: str,
                           score: np.ndarray, atk_mask: np.ndarray):
    resultfile = root / MODELS[variant] / family / "fold_results.json"
    with open(resultfile, encoding="utf-8") as f:
        expected = json.load(f)["unknown_attack_metrics"]
    p = score > 0.95
    actual = dict(tp=int((p & atk_mask).sum()), fp=int((p & ~atk_mask).sum()),
                  fn=int((~p & atk_mask).sum()), tn=int((~p & ~atk_mask).sum()))
    for k, value in actual.items():
        if value != expected[k]:
            raise ValueError(f"ROW ALIGNMENT / INFERENCE INVALID for {variant}/{family}: "
                             f"original {k}={expected[k]}, replay {k}={value}. "
                             "Do not run a scientific comparison until resolved.")
    return actual


def metrics_at_target(cal: np.ndarray, g: np.ndarray, a: np.ndarray, target: float) -> dict:
    thr, max_cal_fp = calibrated_threshold(cal, target)
    fp = int(np.sum(g > thr))
    tp = int(np.sum(a > thr))
    n_g, n_a = len(g), len(a)
    return dict(threshold=thr, calibration_fpr=float(np.mean(cal > thr)),
                max_cal_fp=max_cal_fp, evaluation_fpr=fp/n_g,
                held_out_recall=tp/n_a, held_out_fnr=1-tp/n_a,
                fp=fp, tn=n_g-fp, tp=tp, fn=n_a-tp,
                eval_genuine_n=n_g, eval_attack_n=n_a,
                auroc=roc_auc_score(np.r_[np.zeros(n_g),np.ones(n_a)],np.r_[g,a]),
                average_precision=average_precision_score(np.r_[np.zeros(n_g),np.ones(n_a)],np.r_[g,a]))


def point_and_bootstrap(scores, masks, family: str, n_boot: int, seed: int):
    cal_mask, gen_mask, atk_mask = masks
    data = {name: {"cal":s[cal_mask],"g":s[gen_mask],"a":s[atk_mask]}
            for name,s in scores.items()}
    rows = []
    for model in ("B0", "B4"):
        d = data[model]
        for t in TARGETS:
            result = metrics_at_target(d["cal"], d["g"], d["a"], t)
            rows.append({"held_out":family,"model":model,"target_fpr":t,**result})
    rng = np.random.default_rng(seed)
    boots = []
    n_cal,n_g,n_a = len(data["B0"]["cal"]),len(data["B0"]["g"]),len(data["B0"]["a"])
    # Paired, stratified bootstrap: resample each population once and apply
    # identical sampled indices to both models. Recalibrate thresholds inside
    # the bootstrap to include variability from the 453 calibration users.
    for bi in range(n_boot):
        ci = rng.integers(n_cal,size=n_cal)
        gi = rng.integers(n_g,size=n_g)
        ai = rng.integers(n_a,size=n_a)
        sample = {}
        for model in ("B0","B4"):
            d=data[model]
            c,g,a=d["cal"][ci],d["g"][gi],d["a"][ai]
            labels = np.r_[np.zeros(n_g),np.ones(n_a)]
            allscores=np.r_[g,a]
            auc=float(roc_auc_score(labels,allscores))
            ap=float(average_precision_score(labels,allscores))
            for t in TARGETS:
                thr,_=calibrated_threshold(c,t)
                key=f"{model}_{int(t*100):02d}"
                sample[f"{key}_recall"]=float(np.mean(a>thr))
                sample[f"{key}_fnr"]=1-sample[f"{key}_recall"]
                sample[f"{key}_fpr"]=float(np.mean(g>thr))
                sample[f"{key}_auroc"]=auc
                sample[f"{key}_ap"]=ap
        for t in TARGETS:
            suffix=f"{int(t*100):02d}"
            sample[f"delta_recall_{suffix}"]=sample[f"B4_{suffix}_recall"]-sample[f"B0_{suffix}_recall"]
            sample[f"delta_fpr_{suffix}"]=sample[f"B4_{suffix}_fpr"]-sample[f"B0_{suffix}_fpr"]
        boots.append({"held_out":family,"draw":bi,**sample})
    return rows, boots


def confidence_summary(points: pd.DataFrame, boot: pd.DataFrame) -> tuple[pd.DataFrame,pd.DataFrame]:
    cirows=[]
    for (family,model,target),group in points.groupby(["held_out","model","target_fpr"],sort=False):
        b=boot[boot["held_out"]==family]
        key=f"{model}_{int(target*100):02d}"
        for point_col,boot_col in (("held_out_recall","recall"),("held_out_fnr","fnr"),
                                   ("evaluation_fpr","fpr"),("auroc","auroc"),
                                   ("average_precision","ap")):
            ci=np.quantile(b[f"{key}_{boot_col}"],[0.025,0.975])
            cirows.append({"held_out":family,"model":model,"target_fpr":target,
                           "metric":point_col,"estimate":float(group.iloc[0][point_col]),
                           "ci95_low":float(ci[0]),"ci95_high":float(ci[1]),
                           "ci_method":"paired stratified bootstrap, calibration recalibrated"})
    # Macro average: first average six held-out families equally, then
    # bootstrap both the family identities and individual user populations.
    macro_points=[]
    for t in TARGETS:
        for model in ("B0","B4"):
            g=points[(points.model==model)&(points.target_fpr==t)]
            for c in ("held_out_recall","held_out_fnr","evaluation_fpr","auroc","average_precision"):
                macro_points.append({"model":model,"target_fpr":t,"metric":c,
                                     "estimate_macro_mean":g[c].mean()})
        pv=points[points.target_fpr==t].pivot(index="held_out",columns="model",values=["held_out_recall","evaluation_fpr"])
        for m, col in (("delta_recall_b4_minus_b0","held_out_recall"),
                       ("delta_fpr_b4_minus_b0","evaluation_fpr")):
            macro_points.append({"model":"B4-B0","target_fpr":t,"metric":m,
                                "estimate_macro_mean":float((pv[(col,"B4")]-pv[(col,"B0")]).mean())})
    macro=pd.DataFrame(macro_points)
    allfamilies=points.held_out.unique().tolist()
    rng=np.random.default_rng(2409)
    lookup={f:boot[boot.held_out==f].reset_index(drop=True) for f in allfamilies}
    nboot=len(next(iter(lookup.values())))
    for ridx,row in macro.iterrows():
        metric=row["metric"]
        target=row["target_fpr"]
        suffix=f"{int(target*100):02d}"
        if metric.startswith("delta_"):
            col=("delta_recall_" if "recall" in metric else "delta_fpr_")+suffix
        else:
            mt={"held_out_recall":"recall","held_out_fnr":"fnr","evaluation_fpr":"fpr",
                "auroc":"auroc","average_precision":"ap"}[metric]
            col=f"{row['model']}_{suffix}_{mt}"
        m=[]
        for _ in range(nboot):
            fidx=rng.integers(len(allfamilies),size=len(allfamilies))
            value=[]
            for j in fidx:
                f=allfamilies[j]
                b=lookup[f]
                value.append(float(b.iloc[int(rng.integers(len(b)))][col]))
            m.append(float(np.mean(value)))
        lo,hi=np.quantile(m,[.025,.975])
        macro.at[ridx,"ci95_low"]=lo
        macro.at[ridx,"ci95_high"]=hi
    return pd.DataFrame(cirows),macro


def process_fold(root:Path, out:Path, family:str, n_boot:int, seed:int):
    X={}; scores={}
    for model,subdir in MODELS.items():
        base=root/subdir/family
        X[model]=safe_tensor_load(base/"features"/f"test_{family}_features.pt")
        scores[model]=sigmoid(detector_logits(X[model],base/"detector"/"detector_final.pth"))
    if X["B0"].shape!=X["B4"].shape:
        raise ValueError(f"B0-B4 row count mismatch for {family}")
    masks=load_alignment(X["B4"],root/"new_phase4"/"h1"/family/"h1_features.npz",family)
    cal_mask,gen_mask,atk_mask,h1_logits,h1_ix,dist=masks
    # Validate cached B4 inference exactly reproduces the existing H1 logits.
    b4_logits=detector_logits(X["B4"],root/"phase3"/"b4"/family/"detector"/"detector_final.pth")
    max_err=float(np.max(np.abs(h1_logits-b4_logits)))
    if max_err>1e-3:
        raise ValueError(f"B4/H1 logit replay mismatch for {family}: {max_err:.6g}")
    counts={model:check_reference_counts(root,model,family,scores[model],atk_mask)
            for model in ("B0","B4")}
    print(f"Validated {family}: {len(X['B0'])} aligned rows; "
          f"calibration={cal_mask.sum()}, genuine_eval={gen_mask.sum()}, attack_eval={atk_mask.sum()}; "
          f"original 0.95 counts={counts}; max B4/H1 logits error={max_err:.2g}")
    eval_mask=gen_mask|atk_mask
    per_user=pd.DataFrame({"original_test_row":np.arange(len(X["B0"]))[eval_mask],
          "h1_feature_index":h1_ix[eval_mask],"held_out":family,
          "label_malicious":atk_mask[eval_mask].astype(int),
          "b0_score":scores["B0"][eval_mask],"b4_score":scores["B4"][eval_mask]})
    per_user.to_csv(out/f"{family}_paired_evaluation_scores.csv",index=False)
    pt,boot=point_and_bootstrap(scores,(cal_mask,gen_mask,atk_mask),family,n_boot,seed)
    audit={"family":family,"n_test_cached":len(X["B0"]),
           "n_cal_genuine":int(cal_mask.sum()),"n_eval_genuine":int(gen_mask.sum()),
           "n_eval_held_out":int(atk_mask.sum()),"max_h1_feature_match_distance":float(np.max(dist)),
           "max_h1_b4_logit_replay_error":max_err,"replayed_reference_counts":counts,
           "verified_row_order":"Replayed original 0.95 per-fold confusion matrices for B0 and B4"}
    with open(out/f"{family}_validation.json","w") as f:
        json.dump(audit,f,indent=2)
    return pt,boot


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--drive-root",default="/content/drive/MyDrive/PAD_LLM_main")
    parser.add_argument("--out",default=None)
    parser.add_argument("--fold",choices=FAMILIES,default=None,help="Run one fold for testing")
    parser.add_argument("--bootstrap",type=int,default=1000)
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    root=Path(args.drive_root).expanduser()
    out=Path(args.out) if args.out else root/"new_phase4"/"day1_matched_fpr"
    out.mkdir(parents=True,exist_ok=True)
    folds=[args.fold] if args.fold else FAMILIES
    points=[];boots=[]
    for j,family in enumerate(folds):
        p,b=process_fold(root,out,family,args.bootstrap,args.seed+j*100)
        points.extend(p)
        boots.extend(b)
    pointdf=pd.DataFrame(points)
    bootdf=pd.DataFrame(boots)
    pointdf.to_csv(out/"day1_fold_metrics.csv",index=False)
    ci,macro=confidence_summary(pointdf,bootdf)
    ci.to_csv(out/"day1_fold_bootstrap_ci.csv",index=False)
    macro.to_csv(out/"day1_macro_summary_ci.csv",index=False)
    with open(out/"day1_protocol.json","w") as f:
        json.dump({"question":"B0 vs B4 held-out attack ranking/detection at equal genuine calibration FPR targets",
                   "folds":folds,"models":list(MODELS),"targets":TARGETS,
                   "calibration":"H1 disjoint 453 genuine, per fold; no attacks used",
                   "evaluation":"1359 H1 evaluation genuine + original 18 held-out malicious profiles per fold",
                   "attack_prevalence_evaluation":18/(1359+18),
                   "n_bootstrap":args.bootstrap,"bootstrap_seed":args.seed,
                   "bootstrap":"paired stratified, resample calibration and evaluation; thresholds recalibrated",
                   "limits":["Target FPR on 453 genuine is discrete (~4/453 and 22/453).",
                             "FPR may differ on 1359 evaluation genuine; report actual FPR.",
                             "Only 18 cached held-out attack profiles per family; 91-sample H1 benchmark is not rerun for B0.",
                             "Row alignment is checked against H1 B4 caches and original per-fold confusion matrices.",
                             "Same 18 attack profiles assumed for B0 and B4 after validating original confusion counts.",
                             "Intervals use six families and one trained seed, not across-training-seed uncertainty."]},f,indent=2)
    print("\nCOMPLETE! Saved results to:",out)
    print("\nFold table (target 5%):")
    print(pointdf[pointdf.target_fpr==.05][["held_out","model","evaluation_fpr","held_out_recall","auroc","average_precision"]].to_string(index=False))
    print("\nMacro and paired intervals:")
    print(macro.to_string(index=False))
    print("\nDo not tune on the held-out attack results. Save all CSV/JSON files for review.")

if __name__=="__main__":
    main()
