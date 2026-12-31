"""Phase 2: four fresh component ablations with Phase 1.4 endpoints reused.

Based on the successful matched Phase 1.4 runner. No historical source edits,
no test-set scoring. Matched empirical development FPR is a diagnostic only.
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

import numpy as np

from phase1_3_pilot import (
    FAMILIES, BENCH_HASH, MANIFEST_HASH, SEM_HASH, MOVIES_HASH,
    require_hash, sha, threshold, family_metrics, save_json,
)

SOURCE_HASHES = {
    "cnn_model.py": "cc30011d8c4a34da44b53942140a016af1489d9f99fead2a21ca1bb69c7dee1f",
    "detection_model.py": "44c9abd901e3039eb917ce8a4ae087adcec6aa793de05d4142773b1baf5af794",
    "phase3/main_phase3_B1&B2.py": "3e9c88e6b2e5ad0699e157da6b48e817116a26b3a2ba1379e65df98e2d8cbbac",
    "phase3/main_phase3_B3.py": "edfd9878b4b0c4b498a3ed171c49e74c6f08a8b05666206e3e71315e83f9a46a",
    "phase3/main_phase3_B4.py": "51334aef09c295492ad1e10f1a16825feed8d0d6c605199db53f0716f47a751f",
}
BATCH = 8
HEAD_EPOCHS = 100
SAVE_EVERY = 200
LR = 1e-4



# Four new fits; the two endpoints are verified and reused, never retrained.
NEW_VARIANTS = ("gate", "gate_descriptors", "gate_descriptors_supcon", "gate_descriptors_proto")
ORDER = ("reference", *NEW_VARIANTS, "enhanced")
PHASE = dict(zip(ORDER, ("2.1","2.2","2.3","2.4","2.5","2.6")))
VARIANT_DEFINITIONS = {
    "reference": "shared scalar gate, focal + legacy hard-negative contrastive (mixed)",
    "gate": "adaptive vector gate, focal + legacy hard-negative contrastive (mixed)",
    "gate_descriptors": "adaptive gate + four descriptors, focal + legacy hard-negative contrastive (mixed)",
    "gate_descriptors_supcon": "adaptive gate + four descriptors, focal + 0.20 supervised contrastive (raw); replaces legacy contrastive",
    "gate_descriptors_proto": "adaptive gate + four descriptors, focal + legacy hard-negative contrastive (mixed) + 0.05 prototype (raw)",
    "enhanced": "adaptive gate + four descriptors, focal + 0.20 supervised contrastive + 0.05 prototype (raw)",
}


def score_metrics_from_csv(directory, expected, family, y, split, dev10, dev1):
    """Verify saved artifact hashes, alignment and the primary metric; no test rows."""
    directory=Path(directory)
    require_hash(directory/"model_weights.pt",expected["weights_sha256"])
    path=directory/"dev_calibration_scores.csv"
    require_hash(path,expected["scores_sha256"])
    cal=np.flatnonzero(split=="calibration")
    dev=np.flatnonzero(split=="dev")
    ids=np.concatenate((cal,dev))
    scores=[]
    with path.open(newline="") as fp:
        rows=list(csv.DictReader(fp))
    if len(rows)!=len(ids):
        raise RuntimeError(f"Score row count mismatch at {path}")
    for row,i in zip(rows,ids):
        if (int(row["benchmark_row"])!=i or row["partition"]!=split[i]
            or row["family"]!=family[i] or int(row["label"])!=y[i]
            or int(row["dev_p10"])!=int(dev10[i]) or int(row["dev_p1"])!=int(dev1[i])):
            raise RuntimeError(f"Score identity or split mismatch at {path}, row {i}")
        scores.append(float(row["score"]))
    scores=np.array(scores,dtype=float)
    if not np.isfinite(scores).all() or not ((0<=scores)&(scores<=1)).all():
        raise RuntimeError("Invalid saved probabilities")
    cs,ds=scores[:len(cal)],scores[len(cal):]
    chosen=dev10[dev]
    dscore,dfamily=ds[chosen],family[dev[chosen]]
    t=threshold(cs,.01)
    primary=family_metrics(dscore,dfamily,t)
    actual=expected["evaluation"]["fpr_1pct"]
    if primary!=actual["dev_p10"] or t!=actual["threshold"] or float((cs>t).mean())!=actual["calibration_fpr"]:
        raise RuntimeError(f"Saved primary metrics did not reproduce at {path}")
    # Secondary POST-HOC development discrimination diagnostic: choose a
    # threshold on development genuine scores allowing <=6/604 false alarms.
    # Never use this threshold on the final test, and never select by it.
    negatives=dscore[dfamily=="Genuine"]
    if len(negatives)!=604:
        raise RuntimeError("Unexpected genuine development population")
    limit=6
    dt=float(np.sort(negatives)[::-1][limit])
    diagnostic=family_metrics(dscore,dfamily,dt)
    assert int((negatives>dt).sum())<=limit
    return {
        "mean_family_f1":primary["mean_positive_f1"],
        "actual_dev_fpr":primary["per_family"]["Random"]["fpr"],
        "calibration_fpr":float((cs>t).mean()),"threshold":t,
        "per_family":primary["per_family"],
        "mean_family_recall":float(np.mean([x["recall"] for x in primary["per_family"].values()])),
        "elapsed_seconds":expected["elapsed_seconds"],
        "matched_development_fp_budget_diagnostic":{
            "max_genuine_false_positives":limit,"n_genuine":len(negatives),
            "threshold":dt,"actual_dev_fpr":diagnostic["per_family"]["Random"]["fpr"],
            "mean_family_f1":diagnostic["mean_positive_f1"],
            "mean_family_recall":float(np.mean([x["recall"] for x in diagnostic["per_family"].values()])),
            "per_family":diagnostic["per_family"],
            "warning":"Post-hoc development diagnostic only; threshold is not for test evaluation."
        },
    }


def verify_endpoints(root, directory, input_mode, family, y, split, dev10, dev1):
    pair=json.loads((directory/"phase1_4_summary.json").read_text())
    config=json.loads((directory/"run_config.json").read_text())
    if pair["status"]!="COMPLETE_PAIRED_DEV_ONLY" or pair["config"]!=config or pair["final_test_evaluated"]:
        raise RuntimeError("Phase 1.4 pair is incomplete or incompatible")
    checks={"input_mode":input_mode,"seed":42,"epochs":10,"batch_size":BATCH,
            "head_epochs":HEAD_EPOCHS,"benchmark_sha256":BENCH_HASH,"manifest_sha256":MANIFEST_HASH,
            "semantics_sha256":SEM_HASH,"movies_sha256":MOVIES_HASH,"source_hashes":SOURCE_HASHES,
            "script_sha256":sha(root/"known_attack_study/phase1_4_train.py"),
            "metric_helper_sha256":sha(root/"known_attack_study/phase1_3_pilot.py"),
            "final_test_evaluated":False}
    for key,value in checks.items():
        if config.get(key)!=value:
            raise RuntimeError(f"Phase 1.4 config mismatch: {key}")
    results={}
    initial_hashes=None
    for name in ("reference","enhanced"):
        directory_variant=directory/name
        old=json.loads((directory_variant/"summary.json").read_text())
        if old["status"]!="COMPLETE_DEV_ONLY" or old["variant"]!=name or old["config"]!=config:
            raise RuntimeError("Invalid Phase 1.4 variant summary")
        if initial_hashes is None:
            initial_hashes=old["initial_reference_hashes"]
        elif initial_hashes!=old["initial_reference_hashes"]:
            raise RuntimeError("Phase 1.4 reference initialization hashes differ")
        m=score_metrics_from_csv(directory_variant,old,family,y,split,dev10,dev1)
        for k in ("mean_family_f1","actual_dev_fpr","calibration_fpr","per_family"):
            if m[k]!=pair["variants"][name][k]:
                raise RuntimeError(f"Pair summary mismatch: {name} {k}")
        results[name]=m
    diff=100*(results["enhanced"]["mean_family_f1"]-results["reference"]["mean_family_f1"])
    if abs(diff-pair["enhanced_minus_reference_f1_percentage_points"])>1e-9:
        raise RuntimeError("Pair difference mismatch")
    for name,m in results.items():
        d=m["matched_development_fp_budget_diagnostic"]
        print(f"{input_mode} {name}: verified calibrated dev F1={100*m['mean_family_f1']:.2f}%; "
              f"matched-dev budget F1={100*d['mean_family_f1']:.2f}% at {100*d['actual_dev_fpr']:.2f}% dev FPR",flush=True)
    return config,results,initial_hashes


def verify_only(args):
    require_hash(args.benchmark_dir/"benchmark.npz",BENCH_HASH)
    require_hash(args.benchmark_dir/"split_manifest.csv",MANIFEST_HASH)
    with np.load(args.benchmark_dir/"benchmark.npz",allow_pickle=False) as z:
        family,y,split,dev10,dev1=(z[k] for k in ("family","y","split","dev_p10","dev_p1"))
    config,results,_=verify_endpoints(args.project_root,args.phase1_4_dir,args.input_mode,
                                  family,y.reshape(-1),split,dev10.astype(bool),dev1.astype(bool))
    report={"status":"VERIFIED_DEV_ONLY","config":config,"variants":results,
            "final_test_evaluated":False}
    if args.verification_file:
        if args.verification_file.exists():
            if json.loads(args.verification_file.read_text())!=report:
                raise RuntimeError("Existing verification report differs")
        else:
            save_json(args.verification_file,report)
        print("Saved:",args.verification_file,flush=True)
    print("STATUS: VERIFIED_DEV_ONLY",flush=True)



def epoch_order(train, seed, epoch):
    return np.random.default_rng(np.random.SeedSequence([seed, epoch])).permutation(train)


def masked_duplicate_count(x):
    """Count duplicate binary rows after masking; fail rather than change the split."""
    packed = np.packbits(x, axis=1)
    hashes = [hashlib.sha256(row.tobytes()).digest() for row in packed]
    return len(hashes) - len(set(hashes))


def checked_config(out, config):
    out.mkdir(parents=True, exist_ok=True)
    path = out/"run_config.json"
    if path.exists():
        if json.loads(path.read_text()) != config:
            raise RuntimeError("Existing run has different configuration; use a new output directory.")
    elif any(out.iterdir()):
        raise RuntimeError("Existing nonempty output directory lacks a run configuration.")
    else:
        save_json(path, config)


def self_test():
    i = np.arange(64)
    a = epoch_order(i,42,0)
    assert np.array_equal(a,epoch_order(i,42,0))
    assert not np.array_equal(a,epoch_order(i,42,1))
    assert np.array_equal(np.sort(a),i)
    assert masked_duplicate_count(np.array([[0,1],[1,0],[0,1]], dtype=np.uint8)) == 1
    assert threshold(np.arange(906),.01) == 896
    import tempfile
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        checked_config(path, {"seed":42})
        checked_config(path, {"seed":42})
        try:
            checked_config(path, {"seed":43})
        except RuntimeError:
            pass
        else:
            raise AssertionError("Configuration mismatch accepted")
    print("SELF-TEST PASS: epoch ordering, duplicate check, calibration, resume configuration.")


def run(args):
    import torch
    import torch.nn as nn
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required. Select GPU runtime in Colab.")
    root = args.project_root.resolve()
    sys.path.insert(0,str(root))
    for rel, expected in SOURCE_HASHES.items():
        require_hash(root/rel,expected)
    data = args.benchmark_dir
    require_hash(data/"benchmark.npz",BENCH_HASH)
    require_hash(data/"split_manifest.csv",MANIFEST_HASH)
    movie_file = root/"data/ml-1m/movies.dat"
    sem_file = root/"data/ml-1m/movies.dat_t5_svd_16d.pt"
    require_hash(movie_file,MOVIES_HASH)
    require_hash(sem_file,SEM_HASH)
    import cnn_model as cnn
    from detection_model import DetectionModel
    import importlib.metadata
    spec = importlib.util.spec_from_file_location("known_attack_enhanced",root/"phase3/main_phase3_B4.py")
    enhanced = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = enhanced
    spec.loader.exec_module(enhanced)
    device = torch.device("cuda")
    with np.load(data/"benchmark.npz",allow_pickle=False) as z:
        X,y,family,split = (z[k] for k in ("X","y","family","split"))
        dev10,dev1 = z["dev_p10"].astype(bool),z["dev_p1"].astype(bool)
    y = y.reshape(-1)
    assert X.shape == (19086,3952) and y.shape == (19086,)
    assert np.array_equal(y,(family!="Genuine").astype(y.dtype))
    train,dev,cal = (np.flatnonzero(split==s) for s in ("train","dev","calibration"))
    assert (len(train),len(dev),len(cal)) == (12752,1906,906)
    assert (family[cal]=="Genuine").all()
    assert (split[dev10]=="dev").all() and (split[dev1]=="dev").all()
    assert (dev1<=dev10).all()
    assert len(train)%BATCH==0
    for mask,positives in ((dev10,67),(dev1,6)):
        assert int((mask & (family=="Genuine")).sum())==604
        assert all(int((mask & (family==f)).sum())==positives for f in FAMILIES)
    sem = torch.load(sem_file,map_location="cpu",weights_only=True).float().to(device)
    assert sem.shape==(3952,16) and torch.isfinite(sem).all()
    genres = enhanced.B3.load_movie_genres(movie_file,3952)
    present = np.zeros(3952,dtype=bool)
    for line in movie_file.read_text(encoding="latin-1").splitlines():
        present[int(line.split("::",1)[0])-1]=True
    assert int((~present).sum())==69
    missing = torch.as_tensor(~present,device=device)
    if args.input_mode=="masked":
        # Remove invalid interaction positions only. Keep the same semantic
        # cache, item dimension, labels, and partitions for both variants.
        X[:,~present]=0
        duplicates=masked_duplicate_count(X)
        if duplicates:
            raise RuntimeError(f"Masking created {duplicates} exact duplicate rows; review before training.")
    else:
        duplicates=0  # locked original split already certified
    config = {
        "phase":"1.4","seed":args.seed,"epochs":args.epochs,"batch_size":BATCH,
        "head_epochs":HEAD_EPOCHS,"cnn_lr":LR,"head_lr":.001,
        "input_mode":args.input_mode,"masked_duplicate_rows":duplicates,
        "benchmark_sha256":BENCH_HASH,"manifest_sha256":MANIFEST_HASH,
        "semantics_sha256":SEM_HASH,"movies_sha256":MOVIES_HASH,
        "source_hashes":SOURCE_HASHES,"script_sha256":sha(root/"known_attack_study/phase1_4_train.py"),
        "metric_helper_sha256":sha(Path(__file__).with_name("phase1_3_pilot.py")),
        "torch":str(torch.__version__),"numpy":np.__version__,
        "performer_pytorch_version":importlib.metadata.version("performer-pytorch"),
        "cnn_optimizer":"Adam(weight_decay=1e-4), OneCycleLR",
        "reference_loss":"focal + hard-negative contrastive on mixed profiles",
        "enhanced_loss":"focal + 0.20 supervised contrastive + 0.05 binary prototype on raw profiles",
        "clear_pgd_parameter_gradients":True,
        "fresh_initialization":True,
        "primary_dev":"mean positive-class F1 over six family-specific 10% prevalence slices at 1% calibration FPR",
        "final_test_evaluated":False,
    }
    base_config,endpoint_results,endpoint_initial_hashes=verify_endpoints(
        root,args.phase1_4_dir,args.input_mode,family,y,split,dev10,dev1)
    if config!=base_config:
        raise RuntimeError("Ablation training configuration differs from Phase 1.4; check environment and settings.")
    config={**config,"phase":"2","script_sha256":sha(__file__),
            "phase1_4_config_sha256":sha(args.phase1_4_dir/"run_config.json"),
            "phase1_4_script_sha256":base_config["script_sha256"],
            "variant_definitions":VARIANT_DEFINITIONS,
            "primary_attribution_condition":args.input_mode}
    out=args.output_dir
    checked_config(out,config)
    steps=len(train)//BATCH
    total_steps=steps*args.epochs
    print(f"PHASE 2 — {args.input_mode.upper()} INPUT",flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)}; training={len(train)}, development={len(dev)}, calibration={len(cal)}",flush=True)
    print(f"Budget each model: {args.epochs} CNN epochs x {steps} steps; {HEAD_EPOCHS} detector epochs. Final test remains sealed.",flush=True)

    def seed(s):
        cnn.set_random_seed(s)

    def ratings(ids):
        return torch.as_tensor(X[ids],dtype=torch.float32,device=device)

    def labels(ids):
        return torch.as_tensor(y[ids],dtype=torch.float32,device=device)

    def mask_augmented(r):
        if args.input_mode=="masked":
            r[:,missing]=0
        return r

    def extract(model,ids):
        model.eval()
        chunks=[]
        with torch.no_grad():
            for k in range(0,len(ids),BATCH):
                chunks.append(model.forward_features(ratings(ids[k:k+BATCH]),sem))
        z=torch.cat(chunks)
        if z.shape!=(len(ids),64) or not torch.isfinite(z).all():
            raise FloatingPointError("Invalid extracted features")
        return z

    def new_reference():
        seed(args.seed)
        model=cnn.CNN3DModel(device,3952,16,4,use_attn_pool=True).to(device)
        model.apply(cnn.init_weights)
        return model

    def save_weights(path,payload):
        temp=path.with_suffix(".tmp")
        torch.save(payload,temp)
        temp.replace(path)

    def run_variant(name):
        vout=out/name
        vout.mkdir(exist_ok=True)
        completed=vout/"summary.json"
        ckpath=vout/"cnn_checkpoint.pt"
        weights_path=vout/"model_weights.pt"
        scores_path=vout/"dev_calibration_scores.csv"
        if completed.exists():
            old=json.loads(completed.read_text())
            if old["status"]!="COMPLETE_DEV_ONLY" or old["config"]!=config:
                raise RuntimeError(f"Unexpected existing summary: {completed}")
            require_hash(weights_path,old["weights_sha256"])
            require_hash(scores_path,old["scores_sha256"])
            print(f"{name}: already completed, verified saved files.",flush=True)
            return old
        started=time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        model=new_reference()
        initial_hashes={}
        for key,value in model.state_dict().items():
            initial_hashes[key]=hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
        if initial_hashes!=endpoint_initial_hashes:
            raise RuntimeError("Common initial reference weights differ from Phase 1.4; use the same runtime/GPU.")
        init={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        del model
        seed(args.seed)
        if name=="gate":
            model=enhanced.B3.B2Model(device,3952,16,4,gate_variant="B2",use_attn_pool=True).to(device)
        elif name in ("gate_descriptors","gate_descriptors_supcon"):
            model=enhanced.B3.CNN3DSemanticB3(device,3952,16,4,genre_matrix=genres,use_attn_pool=True).to(device)
        elif name=="gate_descriptors_proto":
            model=enhanced.CNN3DRepresentationB4(device,3952,16,4,genre_matrix=genres,use_attn_pool=True).to(device)
        else:
            raise ValueError(name)
        model.apply(cnn.init_weights)
        dst=model.state_dict()
        common={k:v for k,v in init.items() if k in dst and dst[k].shape==v.shape}
        model.load_state_dict(common,strict=False)
        for key in common:
            actual=hashlib.sha256(model.state_dict()[key].detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            assert actual==initial_hashes[key]
        del init,dst,common
        opt=torch.optim.Adam(model.parameters(),lr=LR,weight_decay=1e-4)
        scheduler=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=LR,total_steps=total_steps)
        focal=cnn.DynamicWeightedFocalLoss(gamma=2)
        hard=cnn.HardNegativeContrastiveLoss(temperature=.5,hard_neg_k=1)
        sup=enhanced.SupervisedContrastiveLoss(.5)
        proto=enhanced.PrototypeRegularizationLoss()
        history=[]
        done=0
        sums=np.zeros(4,dtype=float)
        previous_seconds=0.0
        if ckpath.exists():
            cp=torch.load(ckpath,map_location="cpu",weights_only=True)
            if cp["config"]!=config or cp["variant"]!=name or cp["initial_reference_hashes"]!=initial_hashes:
                raise RuntimeError("Incompatible checkpoint; do not overwrite")
            model.load_state_dict(cp["model"])
            opt.load_state_dict(cp["optimizer"])
            scheduler.load_state_dict(cp["scheduler"])
            done=int(cp["completed_steps"])
            history=cp["history"]
            sums=np.array(cp["sums"],dtype=float)
            previous_seconds=float(cp["elapsed_seconds"])
            if not 0<=done<=total_steps or len(history)!=done//steps:
                raise RuntimeError("Invalid checkpoint progress")
            if scheduler.last_epoch!=done:
                raise RuntimeError("Scheduler/checkpoint step count mismatch")
            print(f"{name}: resuming from step {done}/{total_steps}",flush=True)
            del cp

        def checkpoint(completed_steps):
            save_weights(ckpath,{"config":config,"variant":name,"completed_steps":completed_steps,
                          "model":model.state_dict(),"optimizer":opt.state_dict(),
                          "scheduler":scheduler.state_dict(),"history":history,
                          "sums":sums.tolist(),"initial_reference_hashes":initial_hashes,
                          "elapsed_seconds":previous_seconds+time.perf_counter()-started})
        model.train()
        for epoch in range(done//steps,args.epochs):
            order=epoch_order(train,args.seed,epoch)
            first=done%steps if epoch==done//steps else 0
            for b in range(first,steps):
                step=epoch*steps+b
                seed(args.seed+100+step)
                ids=order[b*BATCH:(b+1)*BATCH]
                r,l=ratings(ids),labels(ids)
                noisy,nl=cnn.augment_data(r,l)
                noisy=mask_augmented(noisy)
                mixed,ml=cnn.mixup(noisy,nl)
                adv=cnn.generate_adversarial_samples(model,mixed,ml,sem,epsilon=.01,alpha=.005,num_steps=1)
                adv=mask_augmented(adv)
                opt.zero_grad(set_to_none=True)
                cls=focal(model(mixed,sem).reshape(-1),ml)+focal(model(adv,sem).reshape(-1),ml)
                reg=torch.zeros((),device=device)
                if name=="gate_descriptors_supcon":
                    con=sup(model.forward_features(r,sem),l.long())
                    loss=cls+.2*con
                else:
                    con=hard(model.forward_features(mixed,sem),(ml>.5).float())
                    loss=cls+con
                    if name=="gate_descriptors_proto":
                        reg=proto(model.forward_features(r,sem),l.long(),model.class_prototypes)
                        loss=loss+.05*reg
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"{name} nonfinite loss at step {step+1}")
                loss.backward()
                grads=[p.grad for p in model.parameters() if p.grad is not None]
                if not grads or not bool(torch.stack([torch.isfinite(g).all() for g in grads]).all()):
                    raise FloatingPointError(f"{name} nonfinite gradient at step {step+1}")
                opt.step()
                scheduler.step()
                sums+=np.asarray(torch.stack([x.detach() for x in (loss,cls,con,reg)]).cpu().tolist(),dtype=float)
                if (step+1)%100==0 or b==steps-1:
                    elapsed=previous_seconds+time.perf_counter()-started
                    print(f"{name}: epoch {epoch+1}/{args.epochs}, step {b+1}/{steps}, loss={float(loss.detach()):.5f}, elapsed={elapsed/60:.1f}min",flush=True)
                if b==steps-1:
                    history.append({"epoch":epoch+1,**dict(zip(("loss","focal","contrastive","prototype"),(sums/steps).tolist()))})
                    sums[:]=0
                if (step+1)%SAVE_EVERY==0 or b==steps-1:
                    checkpoint(step+1)
            print(f"{name}: epoch {epoch+1} saved, mean loss={history[-1]['loss']:.5f}",flush=True)
        print(f"{name}: extracting 64D features for all training and development/calibration users",flush=True)
        ztrain=extract(model,train)
        seed(args.seed+1000000)
        detector=DetectionModel().to(device)
        detector.eval()
        with torch.no_grad():
            detector(ztrain[:1])
        yt=labels(train).view(-1,1)
        criterion=nn.BCEWithLogitsLoss(pos_weight=(len(yt)/(2*yt.sum())).detach())
        head_opt=torch.optim.Adam(detector.parameters(),lr=.001)
        detector.train()
        head_losses=[]
        for e in range(HEAD_EPOCHS):
            head_opt.zero_grad(set_to_none=True)
            loss=criterion(detector(ztrain),yt)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite binary-head loss")
            loss.backward()
            if not all(bool(torch.isfinite(p.grad).all()) for p in detector.parameters() if p.grad is not None):
                raise FloatingPointError("Nonfinite binary-head gradient")
            head_opt.step()
            head_losses.append(float(loss.detach()))
            if (e+1)%20==0:
                print(f"{name}: binary head {e+1}/{HEAD_EPOCHS}, loss={head_losses[-1]:.5f}",flush=True)
        detector.eval()
        with torch.no_grad():
            cs=torch.sigmoid(detector(extract(model,cal))).flatten().cpu().numpy()
            ds=torch.sigmoid(detector(extract(model,dev))).flatten().cpu().numpy()
        if not np.isfinite(cs).all() or not np.isfinite(ds).all():
            raise FloatingPointError("Nonfinite detector scores")
        evaluate={}
        for setting,t in (("fpr_1pct",threshold(cs,.01)),("fpr_5pct",threshold(cs,.05)),("fixed_0_95",.95)):
            evaluate[setting]={"calibration_fpr":float((cs>t).mean()),"threshold":t}
            for slice_name,mask in (("dev_p10",dev10),("dev_p1",dev1)):
                selected=mask[dev]
                evaluate[setting][slice_name]=family_metrics(ds[selected],family[dev[selected]],t)
        temp=scores_path.with_suffix(".tmp")
        with temp.open("w",newline="") as fp:
            w=csv.writer(fp)
            w.writerow(["partition","benchmark_row","family","label","score","dev_p10","dev_p1"])
            for part,ids,scores in (("calibration",cal,cs),("dev",dev,ds)):
                w.writerows((part,int(i),family[i],int(y[i]),float(s),int(dev10[i]),int(dev1[i])) for i,s in zip(ids,scores))
        temp.replace(scores_path)
        save_weights(weights_path,{"config":config,"variant":name,"cnn":model.state_dict(),
                                  "detector":detector.state_dict(),"initial_reference_hashes":initial_hashes})
        torch.cuda.synchronize()
        summary={"status":"COMPLETE_DEV_ONLY","variant":name,"config":config,
                 "git_commit":subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip(),
                 "gpu":torch.cuda.get_device_name(0),"cnn_epoch_history":history,
                 "head_losses":head_losses,"evaluation":evaluate,
                 "counts":{"train":len(train),"dev":len(dev),"calibration":len(cal)},
                 "elapsed_seconds":previous_seconds+time.perf_counter()-started,
                 "peak_allocated_mib_this_session":torch.cuda.max_memory_allocated()/2**20,
                 "initial_reference_hashes":initial_hashes,
                 "weights_sha256":sha(weights_path),"scores_sha256":sha(scores_path)}
        save_json(completed,summary)
        result=evaluate["fpr_1pct"]["dev_p10"]
        print(f"{name}: COMPLETE_DEV_ONLY; mean family F1={100*result['mean_positive_f1']:.2f}%; "
              f"actual dev FPR={100*result['per_family']['Random']['fpr']:.2f}%",flush=True)
        return summary

    def aggregate():
        all_results=dict(endpoint_results)
        for name in NEW_VARIANTS:
            path=out/name/"summary.json"
            if path.exists():
                result=json.loads(path.read_text())
                if result["config"]!=config or result["status"]!="COMPLETE_DEV_ONLY":
                    raise RuntimeError("Ablation summaries do not match locked configuration")
                all_results[name]=score_metrics_from_csv(out/name,result,family,y,split,dev10,dev1)
        ordered={name:{"phase":PHASE[name],"definition":VARIANT_DEFINITIONS[name],**all_results[name]}
                 for name in ORDER if name in all_results}
        summary={"status":"COMPLETE_ABLATION_DEV_ONLY" if len(ordered)==len(ORDER) else "PARTIAL_ABLATION_DEV_ONLY",
                 "config":config,"variants":ordered,"final_test_evaluated":False}
        for name,v in ordered.items():
            print(f"Phase {v['phase']} {name}: mean family F1={100*v['mean_family_f1']:.2f}%; "
                  f"dev FPR={100*v['actual_dev_fpr']:.2f}%",flush=True)
        save_json(out/"phase2_summary.json",summary)
        print(f"STATUS: {summary['status']}\nSaved: {out}",flush=True)
    aggregate()
    selected=NEW_VARIANTS if args.variant=="all" else (args.variant,)
    for name in selected:
        run_variant(name)
        torch.cuda.empty_cache()
        aggregate()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--verify-only",action="store_true")
    p.add_argument("--verification-file",type=Path)
    p.add_argument("--project-root",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--benchmark-dir",type=Path)
    p.add_argument("--phase1-4-dir",type=Path)
    p.add_argument("--output-dir",type=Path)
    p.add_argument("--variant",choices=(*NEW_VARIANTS,"all"),default="all")
    p.add_argument("--input-mode",choices=("original","masked"),default="masked")
    p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    if a.self_test:
        self_test()
    elif a.benchmark_dir is None or a.phase1_4_dir is None:
        p.error("Provide benchmark and Phase 1.4 directories.")
    elif a.verify_only:
        verify_only(a)
    elif a.output_dir is None or a.epochs!=10 or a.seed!=42:
        p.error("Provide output directory; Phase 2 must reuse 10 epochs and seed 42.")
    else:
        run(a)
