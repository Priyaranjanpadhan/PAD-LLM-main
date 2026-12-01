# New Phase 4 — H1: Attack-Family Signature Diagnostic

This is **separate from** the completed `phase4/robustness` experiment. It does **not** modify Phase 3/B4/B5 weights.

## Hypothesis

**H1 (diagnostic, not proven):** The B4 representation may encode attack-generator-specific features that aid recognition of known families but transfer poorly to an entirely held-out family.

The experiment does *not* prove which features the binary classifier causally uses. The diagnostic family probe is trained using only known-family calibration data and only tests the presence of decodable attack-family information in the learned representation.

## What it does

1. Reconstructs the exact six-fold B5 evaluation partition: normal calibration/evaluation, five known-family calibration/evaluation sets, one held-out family **only in evaluation**.
2. Loads each fold's already-trained B4 CNN and binary detector; **no CNN retraining**.
3. Measures binary detector **recall at the original 0.95 threshold**, AUROC versus the same genuine evaluation pool, and recall at a threshold that targets 5% genuine FPR on known-only calibration data. Reports the *actual* test genuine FPR as well.
4. Fits a tiny **five-class diagnostic logistic regression probe** to known-family calibration embeddings and evaluates on disjoint known-family evaluation embeddings.
5. Fits an identical probe on simple raw rating statistics as a control. Chance balanced accuracy for five classes is 20%.
6. Saves embeddings, logits, raw descriptors, split family labels, metrics and summary tables for later H2/H3 experiments.

## Use

Commit `new_phase4/run_h1.py` to the same GitHub repository as the `phase3` folder. In a fresh Colab:

```python
!git clone https://github.com/Priyaranjanpadhan/PAD-LLM-main.git
%cd /content/PAD-LLM-main
from google.colab import drive
drive.mount('/content/drive')

!python new_phase4/run_h1.py --smoke-test
!python new_phase4/run_h1.py --check-only
!python -u new_phase4/run_h1.py --fold WRMF_SGD
!python -u new_phase4/run_h1.py
```

Optional explicit checkpoints and outputs:

```bash
python -u new_phase4/run_h1.py \
  --b4-root /content/drive/MyDrive/PAD_LLM_main/phase3/b4 \
  --output-root /content/drive/MyDrive/PAD_LLM_main/new_phase4/h1
```

## Saved outputs

```text
MyDrive/PAD_LLM_main/new_phase4/h1/
  WRMF_SGD/
    h1_results.json
    h1_family_scores.csv
    h1_features.npz
  GOAT/ ...
  ItemAE/ ...
  Random/ ...
  Average/ ...
  Bandwagon/ ...
  h1_fold_summary.csv
  h1_family_summary.csv
  h1_aggregate.json
```

The run is resumable: if `h1_results.json` **and** `h1_features.npz` exist for a fold, it is skipped. Pass `--force` to deliberately recompute.

## How to interpret outcomes

- **Known >> held-out TPR at matched FPR:** supports a transfer limitation under attack-family shift.
- **Held-out AUROC high but thresholded recall low:** ranking information exists; the decision threshold may be part of the problem.
- **Both held-out AUROC and TPR poor:** suggests that this detector's scores do not separate held-out attacks from genuine profiles.
- **Embeddings decode known attack-family identity above 20% balanced accuracy:** shows family-specific signal exists in embeddings. It does **not** prove the malicious/normal classifier relies on it.
- **Raw descriptors decode families similarly well:** some separability may reflect simple rating statistics rather than a unique property of learned representations.

H1 is **diagnosis, not a claimed new detection solution**. Next step H2 examines genuine/held-out overlap in representation space. H3 can investigate whether the available profile information is intrinsically insufficient and whether multi-user/target-item evidence is needed.

## Caveats

- B4 CNN and detector were trained on known attack families. The small *probe* is trained only on held-out fold's known-family calibration samples, not on the held-out family.
- Calibration `target FPR=5%` is an estimate. The evaluation FPR can differ; report it.
- The six attacks are a finite benchmark, not a guarantee of real-world unknown-attack detection.
- Only one saved B4 training seed per fold is available. Additional independent seeds and external attack families strengthen any publication claim.
- Small known calibration sets make attack-family probe estimates noisy.

## Local validation already performed

`python -m py_compile`, the built-in no-data smoke test, and an end-to-end synthetic integration test of JSON/CSV/NPZ writes have passed. **Actual MovieLens/Drive evaluation still needs to be run on your Colab.**
