"""Phase 1.4: fresh paired known-attack training with resumable checkpoints.

Run an original or missing-metadata-masked input condition. Only development
and genuine calibration scores are evaluated. Final test is reserved.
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
        "source_hashes":SOURCE_HASHES,"script_sha256":sha(__file__),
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
    out=args.output_dir
    checked_config(out,config)
    steps=len(train)//BATCH
    total_steps=steps*args.epochs
    print(f"PHASE 1.4 — {args.input_mode.upper()} INPUT",flush=True)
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
        if name=="enhanced":
            init={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            del model
            seed(args.seed)
            model=enhanced.CNN3DRepresentationB4(device,3952,16,4,genre_matrix=genres,use_attn_pool=True).to(device)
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
                if name=="reference":
                    con=hard(model.forward_features(mixed,sem),(ml>.5).float())
                    reg=torch.zeros((),device=device)
                    loss=cls+con
                else:
                    f=model.forward_features(r,sem)
                    con=sup(f,l.long())
                    reg=proto(f,l.long(),model.class_prototypes)
                    loss=cls+.2*con+.05*reg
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

    selected=("reference","enhanced") if args.variant=="both" else (args.variant,)
    for name in selected:
        run_variant(name)
        torch.cuda.empty_cache()
    results={}
    for name in ("reference","enhanced"):
        path=out/name/"summary.json"
        if path.exists():
            result=json.loads(path.read_text())
            if result["config"]!=config or result["status"]!="COMPLETE_DEV_ONLY":
                raise RuntimeError("Pair summaries do not match locked configuration")
            require_hash(out/name/"model_weights.pt",result["weights_sha256"])
            require_hash(out/name/"dev_calibration_scores.csv",result["scores_sha256"])
            primary=result["evaluation"]["fpr_1pct"]["dev_p10"]
            results[name]={"mean_family_f1":primary["mean_positive_f1"],
                           "actual_dev_fpr":primary["per_family"]["Random"]["fpr"],
                           "calibration_fpr":result["evaluation"]["fpr_1pct"]["calibration_fpr"],
                           "per_family":primary["per_family"],
                           "elapsed_seconds":result["elapsed_seconds"]}
    pair={"status":"COMPLETE_PAIRED_DEV_ONLY" if len(results)==2 else "PARTIAL_PAIR",
          "config":config,"variants":results,"final_test_evaluated":False}
    if len(results)==2:
        pair["enhanced_minus_reference_f1_percentage_points"]=100*(results["enhanced"]["mean_family_f1"]-results["reference"]["mean_family_f1"])
        print(f"Paired development F1 difference: {pair['enhanced_minus_reference_f1_percentage_points']:+.2f} percentage points",flush=True)
    save_json(out/"phase1_4_summary.json",pair)
    print(f"STATUS: {pair['status']}\nSaved: {out}",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--project-root",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--benchmark-dir",type=Path)
    p.add_argument("--output-dir",type=Path)
    p.add_argument("--variant",choices=("reference","enhanced","both"),default="both")
    p.add_argument("--input-mode",choices=("original","masked"),default="original")
    p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    if a.self_test:
        self_test()
    elif a.benchmark_dir is None or a.output_dir is None or a.epochs<1 or a.seed<0:
        p.error("Provide benchmark/output dirs, positive epochs, and nonnegative seed.")
    else:
        run(a)
