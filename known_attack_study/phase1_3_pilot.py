"""Phase 1.3: bounded, paired CUDA pilot; no final-test evaluation.

Uses the locked Phase 1.2 data and unchanged historical architecture modules.
The pilot is a functional check, NOT a new publishable result.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import random
import subprocess
import sys
import time

import numpy as np

FAMILIES = ("Random", "Average", "Bandwagon", "ItemAE", "WRMF+SGD", "GOAT")
SEED = 42
BATCH = 8
STEPS = 8
DETECTOR_EPOCHS = 5
BENCH_HASH = "661c7fa4cf4e6d93042bf52be845c6b2538a823a8b3190d8a027a236e96da57f"
MANIFEST_HASH = "fb1eaeff58c68ca6ae8ce3b97f63b7172f69cd27bfe0459c77db3a7fbf50edf4"
SEM_HASH = "beb4f801fd6d45a4712209a80990137f774cdfdaf970653afee74abb8a503071"
MOVIES_HASH = "0140fc2356357c1a851d0f52e893a1e4d3696df632c4141cea8d5bc3d621f0b9"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def require_hash(path, expected):
    actual = sha(path)
    if actual != expected:
        raise RuntimeError(f"Hash mismatch for {path}: {actual}")


def threshold(scores, alpha):
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Expected nonempty finite 1-D calibration scores")
    if not 0 <= alpha < 1:
        raise ValueError("Invalid FPR target")
    k = math.floor(alpha * len(scores))
    t = float(np.sort(scores)[::-1][k])
    assert int((scores > t).sum()) <= k
    return t


def metrics(neg, pos, t):
    neg, pos = np.asarray(neg), np.asarray(pos)
    if not len(neg) or not len(pos):
        raise ValueError("Empty evaluation class")
    fp, tp = int((neg > t).sum()), int((pos > t).sum())
    tn, fn = len(neg)-fp, len(pos)-tp
    return dict(tp=tp, fp=fp, tn=tn, fn=fn, fpr=fp/len(neg),
                recall=tp/len(pos), precision=tp/max(1, tp+fp),
                f1=2*tp/max(1, 2*tp+fp+fn))


def family_metrics(scores, family, t):
    result = {f: metrics(scores[family == "Genuine"], scores[family == f], t)
              for f in FAMILIES}
    return {"threshold": t, "per_family": result,
            "mean_positive_f1": float(np.mean([r["f1"] for r in result.values()]))}


def pick(rng, pool, n):
    if len(pool) < n:
        raise ValueError(f"Pool has only {len(pool)} rows, need {n}")
    return rng.choice(pool, n, replace=False)


def pilot_indices(split, family, dev_mask):
    rng = np.random.default_rng(SEED)
    pool = lambda s, f: np.flatnonzero((split == s) & (family == f))
    genuine = pick(rng, pool("train", "Genuine"), 2*STEPS)
    attack = {f: pick(rng, pool("train", f), STEPS) for f in FAMILIES}
    train = []
    for b in range(STEPS):
        ids = np.array([*genuine[2*b:2*b+2], *[attack[f][b] for f in FAMILIES]])
        train.extend(rng.permutation(ids))
    dev = np.concatenate([pick(rng, np.flatnonzero(dev_mask & (family == f)),
                               64 if f == "Genuine" else 8)
                          for f in ("Genuine", *FAMILIES)])
    cal = pick(rng, pool("calibration", "Genuine"), 128)
    train = np.array(train)
    assert len(np.unique(np.concatenate([train, dev, cal]))) == len(train)+len(dev)+len(cal)
    assert (split[train] == "train").all() and (split[dev] == "dev").all()
    assert (split[cal] == "calibration").all()
    return train, dev, cal


def save_json(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def run(args):
    import torch
    import torch.nn as nn
    root = args.project_root.resolve()
    sys.path.insert(0, str(root))
    import cnn_model as cnn
    from detection_model import DetectionModel
    module_path = root/"phase3/main_phase3_B4.py"
    spec = importlib.util.spec_from_file_location("known_attack_enhanced", module_path)
    enhanced = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = enhanced
    spec.loader.exec_module(enhanced)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required. Select GPU runtime in Colab.")
    device = torch.device("cuda")
    data = args.benchmark_dir
    out = args.output_dir
    if out.exists():
        raise FileExistsError(f"Output exists; choose a new directory, not overwrite: {out}")
    require_hash(data/"benchmark.npz", BENCH_HASH)
    require_hash(data/"split_manifest.csv", MANIFEST_HASH)
    sem_file = root/"data/ml-1m/movies.dat_t5_svd_16d.pt"
    movie_file = root/"data/ml-1m/movies.dat"
    require_hash(sem_file, SEM_HASH)
    require_hash(movie_file, MOVIES_HASH)
    # Validate the historical architecture modules against the phase 1.1 audit.
    for rel, expected in {
        "cnn_model.py": "cc30011d8c4a34da44b53942140a016af1489d9f99fead2a21ca1bb69c7dee1f",
        "detection_model.py": "44c9abd901e3039eb917ce8a4ae087adcec6aa793de05d4142773b1baf5af794",
        "phase3/main_phase3_B1&B2.py": "3e9c88e6b2e5ad0699e157da6b48e817116a26b3a2ba1379e65df98e2d8cbbac",
        "phase3/main_phase3_B3.py": "edfd9878b4b0c4b498a3ed171c49e74c6f08a8b05666206e3e71315e83f9a46a",
        "phase3/main_phase3_B4.py": "51334aef09c295492ad1e10f1a16825feed8d0d6c605199db53f0716f47a751f",
    }.items():
        require_hash(root/rel, expected)
    with np.load(data/"benchmark.npz", allow_pickle=False) as z:
        X, y, family, split = (z[k] for k in ("X","y","family","split"))
        dev_mask = z["dev_p10"].astype(bool)
    y = y.reshape(-1)
    assert X.shape == (19086,3952) and y.shape == (19086,)
    assert np.array_equal(y, (family != "Genuine").astype(y.dtype))
    assert len(dev_mask) == len(X) and (split[dev_mask] == "dev").all()
    train, dev, cal = pilot_indices(split, family, dev_mask)
    sem = torch.load(sem_file, map_location="cpu", weights_only=True).float().to(device)
    assert sem.shape == (3952,16) and torch.isfinite(sem).all()
    genres = enhanced.B3.load_movie_genres(movie_file, 3952)
    # Audit inexpensive shortcut baselines, using DEVELOPMENT only.
    present = np.zeros(3952, dtype=bool)
    for line in movie_file.read_text(encoding="latin-1").splitlines():
        present[int(line.split("::",1)[0])-1] = True
    assert int((~present).sum()) == 69
    full_cal = np.flatnonzero(split == "calibration")
    full_dev = np.flatnonzero(dev_mask)
    diagnostics = {}
    for name, score in (
        ("missing_metadata_interaction", (X[:,~present].sum(axis=1)>0).astype(float)),
        ("profile_length", X.sum(axis=1).astype(float)),
    ):
        t = threshold(score[full_cal], .01)
        diagnostics[name] = family_metrics(score[full_dev], family[full_dev], t)
        diagnostics[name]["calibration_fpr"] = float((score[full_cal] > t).mean())
    out.mkdir(parents=True, exist_ok=False)
    run_summary = {
        "status": "RUNNING", "pilot_only": True, "seed": SEED,
        "git_commit": subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"], text=True).strip(),
        "script_sha256": sha(__file__), "benchmark_sha256": BENCH_HASH,
        "manifest_sha256": MANIFEST_HASH, "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "numpy": np.__version__,
        "counts": {"train":len(train), "dev":len(dev), "calibration":len(cal)},
        "training": {"batch_size":BATCH, "cnn_steps_per_variant":STEPS,
                     "detector_epochs":DETECTOR_EPOCHS, "cnn_lr":1e-4,
                     "float32":True, "adversarial_gradient_clear_both":True,
                     "shared_initial_weights":True},
        "development_shortcut_diagnostics": diagnostics, "variants": {},
        "final_test_evaluated":False,
        "limitations":["Short pilot scores are not final estimates.",
                       "External attack generation provenance is unverified.",
                       "Missing metadata and profile length may be shortcut signals."],
    }
    save_json(out/"phase1_3_pilot_summary.json", run_summary)
    np.savez(out/"pilot_indices.npz", train=train, dev=dev, calibration=cal)
    print("PHASE 1.3 — PAIRED GPU PILOT", flush=True)
    print(f"GPU: {run_summary['gpu']}; train={len(train)}, dev={len(dev)}, calibration={len(cal)}", flush=True)
    for name, d in diagnostics.items():
        print(f"DEV shortcut {name}: mean family F1={d['mean_positive_f1']:.4f}, "
              f"cal FPR={d['calibration_fpr']:.4f}", flush=True)
    def seed(s):
        cnn.set_random_seed(s)
    def ratings(ids):
        return torch.as_tensor(X[ids], dtype=torch.float32, device=device)
    def labels(ids):
        return torch.as_tensor(y[ids], dtype=torch.float32, device=device)
    def extract(model, ids):
        model.eval()
        with torch.no_grad():
            features = torch.cat([model.forward_features(ratings(ids[i:i+BATCH]), sem)
                                  for i in range(0,len(ids),BATCH)])
        if features.shape != (len(ids),64) or not torch.isfinite(features).all():
            raise FloatingPointError("Nonfinite or invalid features")
        return features
    initial = None
    try:
        for name in ("reference", "enhanced"):
            started = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            seed(SEED)
            if name == "reference":
                model = cnn.CNN3DModel(device,3952,16,4,use_attn_pool=True).to(device)
            else:
                model = enhanced.CNN3DRepresentationB4(device,3952,16,4,
                    genre_matrix=genres,use_attn_pool=True).to(device)
            model.apply(cnn.init_weights)
            if name == "reference":
                initial = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else:
                state = model.state_dict()
                common = {k:v for k,v in initial.items() if k in state and state[k].shape == v.shape}
                model.load_state_dict(common,strict=False)
            optimizer = torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=1e-4,total_steps=STEPS)
            focal = cnn.DynamicWeightedFocalLoss(gamma=2)
            hard = cnn.HardNegativeContrastiveLoss(temperature=.5,hard_neg_k=1)
            sup = enhanced.SupervisedContrastiveLoss(.5)
            proto = enhanced.PrototypeRegularizationLoss()
            history = []
            model.train()
            for b in range(STEPS):
                seed(SEED+100+b)
                ids = train[b*BATCH:(b+1)*BATCH]
                r, l = ratings(ids), labels(ids)
                noisy, nl = cnn.augment_data(r,l)
                mixed, ml = cnn.mixup(noisy,nl)
                adv = cnn.generate_adversarial_samples(model,mixed,ml,sem,
                                                        epsilon=.01,alpha=.005,num_steps=1)
                # Existing PGD helper accumulates parameter grads; discard them
                # in BOTH variants before backpropagating the actual training objective.
                optimizer.zero_grad(set_to_none=True)
                cls = focal(model(mixed,sem).reshape(-1),ml) + focal(model(adv,sem).reshape(-1),ml)
                if name == "reference":
                    con = hard(model.forward_features(mixed,sem),(ml>.5).float())
                    regular = torch.zeros((),device=device)
                    loss = cls + con
                else:
                    f = model.forward_features(r,sem)
                    con = sup(f,l.long())
                    regular = proto(f,l.long(),model.class_prototypes)
                    loss = cls + .2*con + .05*regular
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"{name} nonfinite loss at step {b+1}")
                loss.backward()
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                if not grads or not all(bool(torch.isfinite(g).all()) for g in grads):
                    raise FloatingPointError(f"{name} nonfinite/missing gradients")
                record = {"step":b+1,"loss":float(loss.detach()),
                          "focal":float(cls.detach()),"contrastive":float(con.detach()),
                          "prototype":float(regular.detach())}
                if name == "enhanced":
                    for key in ("gate_weight","anomaly_weight","class_prototypes"):
                        g = getattr(model,key).grad
                        if g is None:
                            raise RuntimeError(f"Missing gradient: {key}")
                        record[key+"_gradient_norm"] = float(g.norm())
                optimizer.step()
                scheduler.step()
                history.append(record)
                print(f"{name}: CNN step {b+1}/{STEPS}, loss={record['loss']:.5f}",flush=True)
            z_train = extract(model,train)
            seed(SEED+500)
            detector = DetectionModel().to(device)
            detector(z_train[:1])  # materialize the LazyLinear before optimizer
            opt = torch.optim.Adam(detector.parameters(),lr=.001)
            yt = labels(train).view(-1,1)
            criterion = nn.BCEWithLogitsLoss(pos_weight=(len(yt)/(2*yt.sum())).detach())
            detector.train()
            head_losses = []
            for epoch in range(DETECTOR_EPOCHS):
                opt.zero_grad(set_to_none=True)
                loss = criterion(detector(z_train),yt)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite detector loss")
                loss.backward()
                opt.step()
                head_losses.append(float(loss.detach()))
            detector.eval()
            with torch.no_grad():
                cs = torch.sigmoid(detector(extract(model,cal))).flatten().cpu().numpy()
                ds = torch.sigmoid(detector(extract(model,dev))).flatten().cpu().numpy()
            if not np.isfinite(cs).all() or not np.isfinite(ds).all():
                raise FloatingPointError("Nonfinite detector scores")
            evals = {}
            for label, t in (("fpr_1pct",threshold(cs,.01)),("fpr_5pct",threshold(cs,.05)),
                             ("fixed_0_95",.95)):
                evals[label] = family_metrics(ds,family[dev],t)
                evals[label]["calibration_fpr"] = float((cs>t).mean())
            with (out/f"{name}_pilot_scores.csv").open("w",newline="") as fp:
                w = csv.writer(fp)
                w.writerow(["partition","benchmark_row","family","label","score"])
                for part, ids, scores in (("calibration",cal,cs),("dev",dev,ds)):
                    w.writerows((part,int(i),family[i],int(y[i]),float(s)) for i,s in zip(ids,scores))
            torch.save({"cnn":model.state_dict(),"detector":detector.state_dict(),
                        "pilot_only":True},out/f"{name}_pilot_weights.pt")
            torch.cuda.synchronize()
            run_summary["variants"][name] = {"history":history,"head_losses":head_losses,
                "development":evals,"elapsed_seconds":time.perf_counter()-started,
                "peak_gpu_allocated_mib":torch.cuda.max_memory_allocated()/2**20,
                "trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad)}
            print(f"{name}: completed in {run_summary['variants'][name]['elapsed_seconds']:.1f}s; "
                  f"peak allocated MiB={run_summary['variants'][name]['peak_gpu_allocated_mib']:.0f}",flush=True)
            save_json(out/"phase1_3_pilot_summary.json",run_summary)
            del model, detector, optimizer, scheduler, opt, z_train, loss, grads, cls, con, regular, r, l, noisy, nl, mixed, ml, adv, yt, criterion
            if name == "enhanced":
                del f, g
            # gc cleanup via local variables replaced at next iteration; empty cached blocks.
            torch.cuda.empty_cache()
        run_summary["status"] = "PASS_PILOT_ONLY"
        save_json(out/"phase1_3_pilot_summary.json",run_summary)
        print("STATUS: PASS_PILOT_ONLY",flush=True)
        print("Saved:",out,flush=True)
    except Exception as error:
        run_summary["status"] = "FAILED"
        run_summary["error"] = repr(error)
        save_json(out/"phase1_3_pilot_summary.json",run_summary)
        raise


def self_test():
    assert threshold(np.arange(128),.01) == 126
    assert threshold(np.ones(128),.01) == 1
    assert metrics(np.array([.1,.9]),np.array([.8,.2]),.5)["f1"] == .5
    split = []
    family = []
    for f in ("Genuine",*FAMILIES):
        for s,n in (("train",32),("dev",80),("calibration",128 if f=="Genuine" else 0)):
            split.extend([s]*n)
            family.extend([f]*n)
    split,family = np.array(split),np.array(family)
    ids = pilot_indices(split,family,split=="dev")
    assert tuple(map(len,ids)) == (64,112,128)
    assert all(np.array_equal(a,b) for a,b in zip(ids,pilot_indices(split,family,split=="dev")))
    print("SELF-TEST PASS: sampling, threshold ties, and confusion metrics (no GPU).")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--project-root",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--benchmark-dir",type=Path)
    p.add_argument("--output-dir",type=Path)
    a = p.parse_args()
    if a.self_test:
        self_test()
    elif a.benchmark_dir is None or a.output_dir is None:
        p.error("--benchmark-dir and --output-dir are required")
    else:
        run(a)
