"""Phase 3.3: frozen known-attack evaluation, no training or test calibration.

Run only after accepting the fixed evaluation protocol. All calibration-score
parity checks must pass before any test predictions are made. Models and
thresholds are recorded in a freeze manifest before the test is scored.
"""
import argparse
import csv
import importlib.util
import importlib.metadata
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from phase1_3_pilot import (
    FAMILIES, BENCH_HASH, MANIFEST_HASH, MOVIES_HASH, SEM_HASH,
    sha, require_hash, save_json, threshold, family_metrics,
)
from phase1_4_train import SOURCE_HASHES
from phase3_1_baselines import descriptors
from phase3_2_2_support_diagnostics import support_features

ORIGINAL = ("reference", "enhanced")
MASKED = ("reference", "gate", "gate_descriptors", "gate_descriptors_supcon",
          "gate_descriptors_proto", "enhanced")
CLASSICAL = ("profile_length", "descriptor_logistic", "descriptor_random_forest",
             "binary_profile_logistic")
SUPPORT = ("zero_support_count", "zero_support_fraction", "learned_length_random_forest",
           "support_feature_logistic", "support_feature_random_forest")
RULES = ("profile_length", "zero_support_count", "zero_support_fraction")

def read_json(path):
    return json.loads(path.read_text())

def checked_summary(directory, filename, status, mode, root=None, script=None):
    p = directory / filename
    s = read_json(p)
    c = s["config"]
    if (s["status"] != status or s["final_test_evaluated"] is not False or
        c["benchmark_sha256"] != BENCH_HASH or c["manifest_sha256"] != MANIFEST_HASH or
        c["input_mode"] != mode):
        raise RuntimeError(f"Incompatible or incomplete summary: {p}")
    if script:
        require_hash(root / "known_attack_study" / script, c["script_sha256"])
    return s

def read_saved_scores(path, digest, ids, split, family, labels, dev10, dev1):
    require_hash(path, digest)
    with path.open(newline="") as fp:
        rows = list(csv.DictReader(fp))
    if len(rows) != len(ids):
        raise RuntimeError(f"Unexpected saved score count: {path}")
    scores = []
    for r, i in zip(rows, ids):
        if (int(r["benchmark_row"]) != i or r["partition"] != split[i] or
            r["family"] != family[i] or int(r["label"]) != labels[i] or
            int(r["dev_p10"]) != int(dev10[i]) or int(r["dev_p1"]) != int(dev1[i])):
            raise RuntimeError(f"Saved score alignment failed at {path}, row {i}")
        scores.append(float(r["score"]))
    scores = np.asarray(scores)
    if not np.isfinite(scores).all():
        raise RuntimeError(f"Nonfinite saved scores: {path}")
    return scores

def frozen_thresholds(cal, probability):
    if probability and not ((0 <= cal) & (cal <= 1)).all():
        raise ValueError("Probability scores out of range")
    out = {}
    for name, t in (("fpr_1pct", threshold(cal, .01)),
                    ("fpr_5pct", threshold(cal, .05))):
        out[name] = {"threshold": t, "calibration_fpr": float((cal > t).mean())}
    if probability:
        out["fixed_0_95"] = {"threshold": .95, "calibration_fpr": float((cal > .95).mean())}
    return out

def evaluate_frozen(scores, family, masks, settings):
    out = {}
    for name, setting in settings.items():
        t = setting["threshold"]
        out[name] = {**setting}
        for sl, mask in masks.items():
            out[name][sl] = family_metrics(scores[mask], family[mask], t)
    return out

def check_parity(actual, saved, name, probability):
    if actual.shape != saved.shape or not np.isfinite(actual).all():
        raise RuntimeError(f"Invalid reloaded scores: {name}")
    if probability and not ((0 <= actual) & (actual <= 1)).all():
        raise RuntimeError(f"Reloaded probability out of bounds: {name}")
    delta = float(np.max(np.abs(actual - saved)))
    if not np.allclose(actual, saved, atol=2e-5, rtol=2e-5):
        raise RuntimeError(f"Calibration score parity FAILED for {name}: max abs={delta:g}")
    return delta

def run(args):
    import torch
    import scipy
    import sklearn
    import joblib
    from scipy.sparse import csr_matrix
    from threadpoolctl import threadpool_limits
    from phase2_ablation import verify_endpoints, score_metrics_from_csv
    root = args.project_root.resolve()
    study = args.study_dir.resolve()
    out = args.output_dir.resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite final evaluation directory: {out}")
    if not torch.cuda.is_available():
        raise RuntimeError("Use a Colab GPU runtime, preferably the original Tesla T4.")
    if not args.evaluate_test:
        raise RuntimeError("Test set remains sealed. Pass --evaluate-test only after approving the fixed protocol.")
    start = time.perf_counter()
    sys.path.insert(0, str(root))
    for rel, expected in SOURCE_HASHES.items():
        require_hash(root / rel, expected)
    data = study / "phase1_2_split"
    require_hash(data / "benchmark.npz", BENCH_HASH)
    require_hash(data / "split_manifest.csv", MANIFEST_HASH)
    movies = root / "data/ml-1m/movies.dat"
    sem_file = root / "data/ml-1m/movies.dat_t5_svd_16d.pt"
    require_hash(movies, MOVIES_HASH)
    require_hash(sem_file, SEM_HASH)
    with np.load(data / "benchmark.npz", allow_pickle=False) as z:
        split, family, y = z["split"], z["family"], z["y"].reshape(-1)
        X = z["X"]
        dev10, dev1 = z["dev_p10"].astype(bool), z["dev_p1"].astype(bool)
        test10, test1 = z["test_p10"].astype(bool), z["test_p1"].astype(bool)
    train, cal, dev, test = (np.flatnonzero(split == k)
                             for k in ("train", "calibration", "dev", "test"))
    assert X.shape == (19086, 3952) and len(y) == len(X)
    assert (len(train), len(cal), len(dev), len(test)) == (12752, 906, 1906, 3522)
    assert (family[cal] == "Genuine").all()
    assert np.array_equal(y, (family != "Genuine").astype(y.dtype))
    assert (test1 <= test10).all()
    for mask, n in ((test10, 101), (test1, 9)):
        assert (split[mask] == "test").all()
        assert int((mask & (family == "Genuine")).sum()) == 906
        assert all(int((mask & (family == f)).sum()) == n for f in FAMILIES)
    allowed = np.concatenate((cal, dev))

    original_dir, masked_dir = study/"phase1_4_original", study/"phase1_4_masked"
    ablation_dir = study/"phase2_masked"
    classical_dir = study/"phase3_1_baselines"
    support_dir = study/"phase3_2_2_support"
    orig_cfg, _, _ = verify_endpoints(root, original_dir, "original", family, y, split, dev10, dev1)
    mask_cfg, _, _ = verify_endpoints(root, masked_dir, "masked", family, y, split, dev10, dev1)
    ablation = checked_summary(ablation_dir, "phase2_summary.json", "COMPLETE_ABLATION_DEV_ONLY",
                               "masked", root, "phase2_ablation.py")
    classic = checked_summary(classical_dir, "phase3_1_summary.json", "COMPLETE_BASELINES_DEV_ONLY",
                              "masked", root, "phase3_1_baselines.py")
    sup = checked_summary(support_dir, "phase3_2_2_summary.json", "COMPLETE_SUPPORT_DIAGNOSTIC_DEV_ONLY",
                          "metadata_masked", root, "phase3_2_2_support_diagnostics.py")
    require_hash(ablation_dir/"phase2_summary.json", classic["config"]["phase2_summary_sha256"])
    require_hash(study/"phase3_2_1_signatures/phase3_2_1_summary.json", sup["config"]["phase3_2_1_summary_sha256"])
    for c in (orig_cfg, mask_cfg, ablation["config"]):
        for k,v in {"torch":str(torch.__version__), "numpy":np.__version__,
                    "performer_pytorch_version":importlib.metadata.version("performer-pytorch")}.items():
            if c[k] != v:
                raise RuntimeError(f"Neural inference environment mismatch: {k}: {c[k]} vs {v}")
    for c in (classic["config"], sup["config"]):
        for k,v in {"numpy":np.__version__, "scipy":scipy.__version__, "sklearn":sklearn.__version__}.items():
            if c[k] != v:
                raise RuntimeError(f"Classical inference environment mismatch: {k}: {c[k]} vs {v}")

    import cnn_model as cnn
    from detection_model import DetectionModel
    spec = importlib.util.spec_from_file_location("known_attack_enhanced", root/"phase3/main_phase3_B4.py")
    enhanced = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = enhanced
    spec.loader.exec_module(enhanced)
    device = torch.device("cuda")
    sem_cpu = torch.load(sem_file, map_location="cpu", weights_only=True).float()
    sem = sem_cpu.to(device)
    genres = enhanced.B3.load_movie_genres(movies, 3952).float()
    present = np.zeros(3952, dtype=bool)
    for line in movies.read_text(encoding="latin-1").splitlines():
        present[int(line.split("::",1)[0])-1] = True
    assert int((~present).sum()) == 69
    train_genuine = X[train[family[train] == "Genuine"]].copy()
    train_genuine[:, ~present] = 0
    support = train_genuine.sum(axis=0)
    stored_support = np.load(support_dir/"genuine_train_item_support.npy", allow_pickle=False)
    if not np.array_equal(support, stored_support):
        raise RuntimeError("Genuine-training support vector did not reproduce")
    del train_genuine

    registry = []
    def register_deep(mode, name, parent, expected_config):
        d = parent / name
        s = read_json(d/"summary.json")
        if s["status"] != "COMPLETE_DEV_ONLY" or s["variant"] != name or s["config"] != expected_config:
            raise RuntimeError(f"Invalid neural summary: {d}")
        verified = score_metrics_from_csv(d, s, family, y, split, dev10, dev1)
        if mode == "masked":
            expected = ablation["variants"][name]
            for key in ("mean_family_f1", "actual_dev_fpr", "calibration_fpr", "per_family"):
                if verified[key] != expected[key]:
                    raise RuntimeError(f"Phase 2 result does not match {name}: {key}")
        registry.append(dict(id=f"{mode}_{name}", name=name, mode=mode, kind="neural",
            summary=d/"summary.json", expected=s, eval=s["evaluation"],
            model=d/"model_weights.pt", model_sha=s["weights_sha256"],
            scores=d/"dev_calibration_scores.csv", score_sha=s["scores_sha256"], probability=True))
    for name in ORIGINAL:
        register_deep("original", name, original_dir, orig_cfg)
    for name in MASKED:
        endpoint = name in ORIGINAL
        register_deep("masked", name, masked_dir if endpoint else ablation_dir,
                      mask_cfg if endpoint else ablation["config"])

    support_detail = read_json(support_dir/"phase3_2_2_detailed_metrics.json")
    for kind, names, parent, summary, items in (
        ("classical", CLASSICAL, classical_dir, "phase3_1_summary.json", classic["baselines"]),
        ("support", SUPPORT, support_dir, "phase3_2_2_summary.json", sup["results"]),
    ):
        for name in names:
            r = items[name]
            probability = name not in RULES
            ev = r["evaluation"] if kind == "classical" else support_detail[name]["metrics"]["evaluation"]
            if kind == "support":
                for key in ("model_sha256","scores_sha256"):
                    if support_detail[name][key] != r[key]:
                        raise RuntimeError(f"Support summary hash disagreement: {name}")
            registry.append(dict(id=f"masked_{name}", name=name, mode="masked", kind=kind,
                summary=parent/summary, expected=r, eval=ev, probability=probability,
                model=parent/f"{name}_model.joblib" if probability else None,
                model_sha=r["model_sha256"], scores=parent/f"{name}_scores.csv", score_sha=r["scores_sha256"]))

    def neural_scores(r, ids):
        name = r["name"]
        require_hash(r["model"], r["model_sha"])
        ck = torch.load(r["model"], map_location="cpu", weights_only=True)
        if ck["config"] != r["expected"]["config"] or ck["variant"] != name:
            raise RuntimeError(f"Checkpoint config mismatch: {name}")
        cnn.set_random_seed(42)
        if name == "reference":
            model = cnn.CNN3DModel(device,3952,16,4,use_attn_pool=True)
        elif name == "gate":
            model = enhanced.B3.B2Model(device,3952,16,4,gate_variant="B2",use_attn_pool=True)
        elif name in ("gate_descriptors", "gate_descriptors_supcon"):
            model = enhanced.B3.CNN3DSemanticB3(device,3952,16,4,genre_matrix=genres,use_attn_pool=True)
        else:
            model = enhanced.CNN3DRepresentationB4(device,3952,16,4,genre_matrix=genres,use_attn_pool=True)
        model = model.to(device)
        model.load_state_dict(ck["cnn"], strict=True)
        head = DetectionModel().to(device)
        with torch.no_grad():
            head(torch.zeros((1,64), device=device))
        head.load_state_dict(ck["detector"], strict=True)
        model.eval()
        head.eval()
        chunks = []
        with torch.no_grad():
            for k in range(0,len(ids),8):
                x = X[ids[k:k+8]].copy()
                if r["mode"] == "masked":
                    x[:,~present] = 0
                chunks.append(model.forward_features(torch.as_tensor(x,dtype=torch.float32,device=device),sem))
            features = torch.cat(chunks)
            if features.shape != (len(ids),64) or not torch.isfinite(features).all():
                raise RuntimeError(f"Invalid reloaded features {r['id']}")
            scores = torch.sigmoid(head(features)).flatten().cpu().numpy().astype(float)
        del model, head, ck, chunks, features
        torch.cuda.empty_cache()
        return scores

    def cpu_scores(r, ids):
        name = r["name"]
        x = X[ids].copy()
        x[:,~present] = 0
        with threadpool_limits(limits=4):
            if r["kind"] == "support":
                f = support_features(x, support, present)
                if name == "zero_support_count":
                    return f[:,1].astype(float)
                if name == "zero_support_fraction":
                    return f[:,2].astype(float)
                inp = f[:,:1] if name == "learned_length_random_forest" else f
            elif name == "binary_profile_logistic":
                inp = csr_matrix(x, dtype=np.float32)
            else:
                f = descriptors(x, sem_cpu.numpy(), genres.numpy())
                if name == "profile_length":
                    return f[:,0].astype(float)
                inp = f
            require_hash(r["model"], r["model_sha"])
            model = joblib.load(r["model"])
            assert np.array_equal(model.classes_, [0,1])
            return model.predict_proba(inp)[:,1].astype(float)

    def predict(r, ids):
        return neural_scores(r, ids) if r["kind"] == "neural" else cpu_scores(r, ids)

    print("PHASE 3.3 — FROZEN FINAL EVALUATION")
    print("Preflight: verifying all 17 models/rules, without test scoring.", flush=True)
    frozen = {}
    for r in registry:
        if r["model"] is not None:
            require_hash(r["model"], r["model_sha"])
        saved = read_saved_scores(r["scores"],r["score_sha"],allowed,split,family,y,dev10,dev1)
        cs, ds = saved[:len(cal)], saved[len(cal):]
        settings = frozen_thresholds(cs, r["probability"])
        dv = evaluate_frozen(ds,family[dev],{"dev_p10":dev10[dev],"dev_p1":dev1[dev]},settings)
        for key,v in dv.items():
            if v != r["eval"][key]:
                raise RuntimeError(f"Saved operating-point metrics differ: {r['id']}, {key}")
        reloaded = predict(r, cal)
        delta = check_parity(reloaded, cs, r["id"], r["probability"])
        primary = dv["fpr_1pct"]["dev_p10"]
        frozen[r["id"]] = dict(input_mode=r["mode"], name=r["name"], kind=r["kind"],
            model_path=str(r["model"]) if r["model"] else None, model_sha256=r["model_sha"],
            source_summary=str(r["summary"]), source_summary_sha256=sha(r["summary"]),
            dev_calibration_scores_sha256=r["score_sha"],
            max_calibration_score_abs_delta=delta, calibration_thresholds=settings,
            dev_primary_f1=primary["mean_positive_f1"], dev_actual_fpr=primary["per_family"]["Random"]["fpr"])
        print(f"Verified {r['id']}: cal max delta={delta:.3g}", flush=True)
    assert len(frozen) == 17
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(status="FROZEN_BEFORE_TEST_SCORING", git_commit=subprocess.check_output(
        ["git","-C",str(root),"rev-parse","HEAD"],text=True).strip(),
        script_sha256=sha(__file__), benchmark_sha256=BENCH_HASH, manifest_sha256=MANIFEST_HASH,
        movies_sha256=MOVIES_HASH, semantics_sha256=SEM_HASH,
        source_hashes=SOURCE_HASHES, support_vector_sha256=sha(support_dir/"genuine_train_item_support.npy"),
        input_modes={"original":"unchanged 3952 binary columns; compare original pair only",
                     "masked":"same columns, 69 missing-metadata slots zeroed for all models"},
        primary="mean positive-class F1 across six fixed test_p10 family slices at 1% calibration FPR",
        secondary="5% calibration FPR, fixed 0.95 probability cutoff, and test_p1; actual test FPR reported",
        score_rule="score strictly greater than stored genuine-calibration threshold",
        no_model_selection_on_test=True, no_retraining=True, seed=42,
        limitations=["Single seed", "Fixed known-attack benchmark only", "External attack-pool generation provenance unverified"],
        models=frozen)
    save_json(out/"freeze_manifest.json",manifest)
    print("Freeze manifest saved. Starting untouched test scoring.",flush=True)
    results, detailed = {}, {}
    masks = {"test_p10":test10[test],"test_p1":test1[test]}
    for r in registry:
        rid = r["id"]
        scores = predict(r, test)
        if scores.shape != (len(test),) or not np.isfinite(scores).all():
            raise RuntimeError(f"Invalid test scores: {rid}")
        if r["probability"] and not ((0<=scores)&(scores<=1)).all():
            raise RuntimeError(f"Invalid test probabilities: {rid}")
        ev = evaluate_frozen(scores,family[test],masks,frozen[rid]["calibration_thresholds"])
        path = out/f"{rid}_test_scores.csv"
        with path.open("w",newline="") as fp:
            writer = csv.writer(fp)
            writer.writerow(["partition","benchmark_row","family","label","score","test_p10","test_p1"])
            for i,s in zip(test,scores):
                writer.writerow(["test",int(i),family[i],int(y[i]),repr(float(s)),int(test10[i]),int(test1[i])])
        with path.open(newline="") as fp:
            rows = list(csv.DictReader(fp))
        assert len(rows) == len(test)
        for row,i in zip(rows,test):
            assert int(row["benchmark_row"]) == i and row["partition"] == "test"
            assert row["family"] == family[i] and int(row["label"]) == y[i]
            assert int(row["test_p10"]) == int(test10[i]) and int(row["test_p1"]) == int(test1[i])
        reread = np.array([float(row["score"]) for row in rows])
        assert evaluate_frozen(reread,family[test],masks,frozen[rid]["calibration_thresholds"]) == ev
        p = ev["fpr_1pct"]["test_p10"]
        results[rid] = dict(input_mode=r["mode"], kind=r["kind"],
            dev_primary_f1=frozen[rid]["dev_primary_f1"], test_mean_family_f1=p["mean_positive_f1"],
            actual_test_fpr=p["per_family"]["Random"]["fpr"],
            calibration_fpr=ev["fpr_1pct"]["calibration_fpr"],
            threshold=ev["fpr_1pct"]["threshold"], per_family=p["per_family"],
            test_scores_sha256=sha(path))
        detailed[rid] = ev
        print(f"{rid}: test F1={100*p['mean_positive_f1']:.2f}%, actual test FPR={100*results[rid]['actual_test_fpr']:.2f}%",flush=True)
        save_json(out/"phase3_3_detailed_metrics.json",detailed)
        save_json(out/"phase3_3_summary.json",dict(status="PARTIAL_FROZEN_TEST",results=results))
    diffs = {mode:100*(results[f"{mode}_enhanced"]["test_mean_family_f1"]-
                       results[f"{mode}_reference"]["test_mean_family_f1"]) for mode in ("original","masked")}
    save_json(out/"phase3_3_summary.json",dict(status="COMPLETE_FROZEN_TEST",
        final_test_evaluated=True, freeze_manifest_sha256=sha(out/"freeze_manifest.json"),
        test_counts={"full":len(test),"p10_genuine":906,"p10_attack_per_family":101,
                     "p1_genuine":906,"p1_attack_per_family":9},
        enhanced_minus_reference_f1_percentage_points=diffs,
        results=results, elapsed_seconds=time.perf_counter()-start))
    print("Enhanced minus reference (percentage points):", diffs)
    print("STATUS: COMPLETE_FROZEN_TEST\nSaved:",out,flush=True)

def self_test():
    cal = np.linspace(0,1,906)
    settings = frozen_thresholds(cal,True)
    assert settings["fpr_1pct"]["calibration_fpr"] == 9/906
    f = np.array(["Genuine"]*906 + list(FAMILIES)*101)
    s = np.array([0.]*906 + [1.]*606)
    r = evaluate_frozen(s, f, {"test_p10":np.ones(len(s),bool)}, settings)
    assert r["fpr_1pct"]["test_p10"]["mean_positive_f1"] == 1
    assert not "fixed_0_95" in frozen_thresholds(cal,False)
    assert check_parity(cal,cal,"synthetic",True) == 0
    try:
        check_parity(cal,cal+.01,"bad",False)
        raise AssertionError("Parity check did not reject discrepancy")
    except RuntimeError:
        pass
    print("SELF-TEST PASS: frozen thresholds, family metrics and score parity.")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--study-dir",type=Path)
    p.add_argument("--output-dir",type=Path)
    p.add_argument("--evaluate-test",action="store_true")
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:
        self_test()
    elif a.study_dir is None or a.output_dir is None:
        p.error("Provide --study-dir and --output-dir.")
    else:
        run(a)
