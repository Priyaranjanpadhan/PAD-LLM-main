#!/usr/bin/env python3
"""Read-only Phase 1.1 data audit for PAD-LLM known-attack study.
No model training, no split creation, no source-data modification.
Run: python known_attack_study/phase1_1_audit.py --project-root /content/PAD-LLM-main
"""
import argparse, hashlib, json, platform, subprocess, sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix, coo_matrix

N=3952
FILES={"genuine":"data/ml-1m/user_item_rating.txt","movies":"data/ml-1m/movies.dat",
"semantics":"data/ml-1m/movies.dat_t5_svd_16d.pt","itemae":"attack_data/ml-1m/Sur-ItemAE_fake_data_best.npz",
"wrmf_sgd":"attack_data/ml-1m/Sur-WeightedMF-sgd_fake_data_best.npz","goat":"attack_data/ml-1m/posion_data.txt"}
CODE=["data_clean/ml_1m_attack_data_clean.py","attack/Random_attack.py","attack/Average_attack.py",
"attack/Sybil_Attack.py","attack/Adversarial_attack_data_clean.py","attack/Posion_data_clean.py",
"cnn_model.py","detection_model.py","phase3/main_phase3_B1&B2.py","phase3/main_phase3_B3.py",
"phase3/main_phase3_B4.py","phase3/run_phase3_B4.py"]

def sha(p):
 h=hashlib.sha256()
 with open(p,"rb") as f:
  for b in iter(lambda:f.read(1048576),b""):h.update(b)
 return h.hexdigest()
def git(root,*args):
 try:return subprocess.run(["git","-C",str(root),*args],capture_output=True,text=True,check=True).stdout.strip()
 except Exception:return None
def quant(x):
 x=np.asarray(x)
 if not x.size:return None
 q=np.quantile(x.astype(float),[0,.25,.5,.75,.9,.95,1])
 return dict(zip(["min","p25","median","p75","p90","p95","max"],map(float,q)))
def vstats(x):
 x=np.asarray(x);x=x[np.isfinite(x)];u,c=np.unique(x,return_counts=True)
 return {"n":int(x.size),"min":float(x.min()) if x.size else None,"max":float(x.max()) if x.size else None,
 "unique_n":int(len(u)),"unique_if_le_20":[[float(a),int(b)] for a,b in zip(u,c)] if len(u)<=20 else None}
def phash(m):
 m=m.tocsr(copy=True);m.sum_duplicates();m.eliminate_zeros();m.sort_indices();out=[]
 for i in range(m.shape[0]):
  c=np.unique(m.indices[m.indptr[i]:m.indptr[i+1]]).astype(np.int32)
  out.append(hashlib.sha256(c.tobytes()).hexdigest())
 return out
def dups(h):
 c=Counter(h);return {"profiles":len(h),"unique":len(c),"duplicate_groups":sum(v>1 for v in c.values()),
 "rows_in_duplicate_groups":sum(v for v in c.values() if v>1)}
def main():
 p=argparse.ArgumentParser();p.add_argument("--project-root",required=True);root=Path(p.parse_args().project_root).expanduser().resolve()
 if not root.is_dir():raise FileNotFoundError(root)
 out=root/"known_attack_study"/"phase1_1_audit";out.mkdir(parents=True,exist_ok=True)
 R={"created_utc":datetime.now(timezone.utc).isoformat(),"root":str(root),"status":"STARTED",
 "repo":{"commit":git(root,"rev-parse","HEAD"),"branch":git(root,"branch","--show-current"),
 "working_tree":git(root,"status","--short"),"origin":git(root,"remote","get-url","origin")},
 "environment":{"python":sys.version,"platform":platform.platform(),"numpy":np.__version__},
 "files":{},"data":{},"overlap":{},"warnings":[],"errors":[]}
 for k,rel in {**FILES,**{f"code_{i}":s for i,s in enumerate(CODE)}}.items():
  f=root/rel;R["files"][k]={"path":rel,"exists":f.is_file(),"bytes":f.stat().st_size if f.is_file() else None,
  "sha256":sha(f) if f.is_file() else None}
  if not f.is_file():R["warnings"].append("Missing file: "+rel)
 try:
  import torch
  R["environment"].update({"torch":torch.__version__,"cuda":torch.cuda.is_available(),
  "cuda_device":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
  "mps":bool(hasattr(torch.backends,"mps") and torch.backends.mps.is_available())})
  try:import torch_xla;R["environment"]["torch_xla"]=True
  except Exception:R["environment"]["torch_xla"]=False
 except Exception as e:R["warnings"].append("PyTorch check failed: "+repr(e))
 hashes={}
 f=root/FILES["genuine"]
 if f.is_file():
  try:
   a=np.loadtxt(f,delimiter=",",dtype=np.float64,ndmin=2)
   if a.shape[1]!=3 or not np.isfinite(a).all():raise ValueError(f"expected finite 3-column triplets; got {a.shape}")
   u,it,r=a[:,0].astype(int),a[:,1].astype(int),a[:,2]
   pairs=np.unique(np.column_stack([u,it]),axis=0).shape[0]
   m=coo_matrix(((r>0).astype(float),(u,it)),shape=(u.max()+1,N)).tocsr();m.sum_duplicates();m.data[:]=1;m.eliminate_zeros()
   h=phash(m);hashes["genuine"]=h
   R["data"]["genuine"]={"triplet_rows":len(a),"users":int(len(np.unique(u))),"user_id_range":[int(u.min()),int(u.max())],
   "items":int(len(np.unique(it))),"item_id_range":[int(it.min()),int(it.max())],
   "zero_based_3952_range_valid":bool(it.min()>=0 and it.max()<N),"ratings":vstats(r),
   "duplicate_user_item_pairs":int(len(a)-pairs),"profile_length_quantiles":quant(np.diff(m.indptr)),
   "binary_profile_duplicates":dups(h),"matrix_shape":list(m.shape)}
  except Exception as e:R["errors"].append("Genuine inspection: "+repr(e))
 f=root/FILES["movies"]
 if f.is_file():
  try:
   ids=[];genres=set();bad=0
   for line in f.read_text(encoding="latin-1").splitlines():
    z=line.split("::")
    if len(z)!=3:bad+=1;continue
    try:ids.append(int(z[0]))
    except ValueError:bad+=1;continue
    genres.update(g for g in z[2].split("|") if g)
   R["data"]["movies"]={"rows":len(ids),"unique_ids":len(set(ids)),"id_range":[min(ids),max(ids)] if ids else None,
   "malformed_rows":bad,"genres":sorted(genres)}
  except Exception as e:R["errors"].append("Movies: "+repr(e))
 f=root/FILES["semantics"]
 if f.is_file():
  try:
   import torch
   z=torch.load(f,map_location="cpu",weights_only=True)
   R["data"]["semantics"]={"type":"Tensor","shape":list(z.shape),"dtype":str(z.dtype),
   "finite":bool(torch.isfinite(z).all()),"min":float(z.min()),"max":float(z.max())} if isinstance(z,torch.Tensor) else {"type":type(z).__name__,"keys":list(z) if isinstance(z,dict) else None}
  except Exception as e:R["errors"].append("Semantics: "+repr(e))
 for name in ("itemae","wrmf_sgd"):
  f=root/FILES[name]
  if not f.is_file():continue
  try:
   with np.load(f,allow_pickle=False) as z:
    if not {"data","indices","indptr","shape"}.issubset(z.files):raise ValueError("CSR fields missing")
    m=csr_matrix((z["data"],z["indices"],z["indptr"]),shape=tuple(z["shape"]))
   m.sum_duplicates();m.eliminate_zeros();m.sort_indices();h=phash(m);hashes[name]=h
   R["data"][name]={"shape":list(m.shape),"nnz":int(m.nnz),"item_dim_3952":m.shape[1]==N,
   "index_range":[int(m.indices.min()),int(m.indices.max())] if m.nnz else None,
   "values":vstats(m.data),"profile_length_quantiles":quant(np.diff(m.indptr)),"binary_profile_duplicates":dups(h)}
  except Exception as e:R["errors"].append(name+": "+repr(e))
 f=root/FILES["goat"]
 if f.is_file():
  try:
   a=np.loadtxt(f,dtype=np.float64,ndmin=2)
   if a.shape[1]!=3 or not np.isfinite(a).all():raise ValueError(f"expected finite 3-column triplets; got {a.shape}")
   u,it,r=a[:,0].astype(int),a[:,1].astype(int),a[:,2]
   uu,inv=np.unique(u,return_inverse=True);pairs=np.unique(np.column_stack([u,it]),axis=0).shape[0]
   if it.min()>=1 and it.max()<=N:col=it-1;mapping="1-based, compatible with current loader"
   elif it.min()>=0 and it.max()<N:col=it;mapping="0-based, current loader subtract-one would be wrong"
   else:col=it-1;mapping="out-of-range/ambiguous"
   m=coo_matrix(((r>0).astype(float),(inv,col)),shape=(len(uu),N)).tocsr();m.sum_duplicates();m.data[:]=1;m.eliminate_zeros()
   h=phash(m);hashes["goat"]=h
   R["data"]["goat"]={"triplets":len(a),"profiles":len(uu),"user_id_range":[int(u.min()),int(u.max())],
   "raw_item_id_range":[int(it.min()),int(it.max())],"item_mapping":mapping,"ratings":vstats(r),
   "duplicate_pairs":int(len(a)-pairs),"profile_length_quantiles":quant(np.diff(m.indptr)),"binary_profile_duplicates":dups(h)}
   if "compatible" not in mapping:R["warnings"].append("GOAT item mapping must be reviewed")
  except Exception as e:R["errors"].append("GOAT: "+repr(e))
 names=list(hashes)
 for i,a in enumerate(names):
  for b in names[i+1:]:R["overlap"][a+"_vs_"+b]=len(set(hashes[a])&set(hashes[b]))
 f=root/"data_clean/ml_1m_attack_data_clean.py"
 if f.is_file():
  try:
   s=f.read_text().split("def attack_data_deal",1)[1].split("def create_loao_split",1)[0]
   g=min(s.find("prepare_data_with_random_attack"),s.find("prepare_data_with_average_attack"),s.find("prepare_data_with_sybil_attack"))
   sp=s.find("split_data(rating_matrix)");risk=g>=0 and sp>=0 and g<sp
   R["data"]["legacy_builder"]={"heuristics_generated_before_genuine_split":risk}
   if risk:R["warnings"].append("Legacy heuristic attack profiles are generated before genuine split. A new split-first generator is required.")
  except Exception as e:R["warnings"].append("Legacy builder review: "+repr(e))
 R["data"]["external_attack_provenance"]={"ItemAE":"unverified","WRMF+SGD":"unverified","GOAT":"unverified",
 "required":"generator code/command, seed, and source-user partition"}
 R["warnings"].append("Profile inspection cannot establish whether external attack generation used the full MovieLens user population.")
 R["status"]="BLOCKED" if R["errors"] else ("REVIEW_WARNINGS" if R["warnings"] else "PASS")
 (out/"phase1_1_audit.json").write_text(json.dumps(R,indent=2))
 lines=["PHASE 1.1 — READ-ONLY DATA AUDIT","STATUS: "+R["status"],"UTC: "+R["created_utc"],
 "REPOSITORY: "+json.dumps(R["repo"],sort_keys=True),"","FILES"]
 lines += [f'{k}: {"FOUND" if v["exists"] else "MISSING"} bytes={v["bytes"]} sha256={v["sha256"]}' for k,v in R["files"].items()]
 lines += ["","DATA"]+[k+": "+json.dumps(v,sort_keys=True) for k,v in R["data"].items()]
 lines += ["","EXACT BINARY PROFILE OVERLAP"]+[f"{k}: {v}" for k,v in R["overlap"].items()]
 lines += ["","WARNINGS"]+["- "+x for x in R["warnings"]]+["","ERRORS"]+["- "+x for x in R["errors"]]
 lines += ["","Aggregate statistics and hashes only; no raw rows, user IDs, or credentials exported.",
 "No model training, split generation, or historical source edits."]
 (out/"phase1_1_audit.txt").write_text("\n".join(lines));print("\n".join(lines));print("JSON:",out/"phase1_1_audit.json")
 return 1 if R["errors"] else 0
if __name__=="__main__":raise SystemExit(main())
