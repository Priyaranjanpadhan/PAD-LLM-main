# New Phase 4 — H2: genuine-profile overlap and FNR at controlled FPR

**Aim:** Determine whether unseen attack profiles that B4 misses are actually distinguishable from genuine users by (a) B4 detector probability, (b) simple distances in B4 learned feature space, or (c) raw rating statistics. This is a **diagnostic experiment**, not yet a new validated attack detector.

## Existing work is preserved

- Existing `phase3/` B4/B5 models: **not loaded, not retrained, not written**.
- Existing `phase4/robustness/`: **never modified**.
- Existing `new_phase4/h1/`: **read-only**.
- Newly created output: `MyDrive/PAD_LLM_main/new_phase4/h2/`.

## Input

The six `new_phase4/h1/<FOLD>/h1_features.npz` caches created by H1. Each contains:

`cal_z`, `eval_z` (64-D embeddings); `cal_logits`, `eval_logits` (binary detector logits); `cal_family`, `eval_family` (genuine / named attack labels); `cal_raw_descriptors`, `eval_raw_descriptors` (13 rating statistics).

Per fold there are typically 453 genuine calibration profiles, 115 known-attack calibration profiles, 1,359 genuine evaluation profiles, 340 known-attack evaluation profiles and 91 held-out attack profiles. **Held-out profiles are never used for thresholding or model fitting.**

## Method: no CNN training

1. Split the **453 genuine calibration profiles** deterministically into 60% normal-distribution fitting (271) and 40% *separate* genuine threshold calibration (182).
2. Fit normality scores ONLY on the 271 genuine samples:
   - `cosine_centroid`: cosine distance to mean normalized genuine embedding.
   - `cosine_knn`: average cosine distance to five nearest genuine embeddings.
   - `mahalanobis_latent`: shrinkage-covariance distance in 64-D learned features.
   - `mahalanobis_raw`: shrinkage-covariance distance in 13-D rating descriptors.
3. Also evaluate frozen `b4_probability` as a comparison. Its threshold is recalibrated using **the same 182 genuine profiles** as the anomaly scores (for fairness). It may not match H1's original 453-genuine threshold.
4. Choose each score threshold using only the 182 genuine calibration profiles to *target* FPR 1% and FPR 5%. **Actual test-set FPR may differ.** At 1%, a sample of 182 genuine profiles gives a statistically coarse tail estimate.
5. Calculate **FNR** (`1 - held-out recall`), AUROC and average precision using the *same* held-out evaluation and genuine users for all five methods. Known attack recall is also provided.
6. Report FNR alongside actual evaluation FPR; a score that detects everything by flagging all genuine users is NOT an improvement.

## Colab usage

Commit `new_phase4/run_h2.py` into the existing PAD-LLM-main repo, then:

```python
!git clone https://github.com/Priyaranjanpadhan/PAD-LLM-main.git
%cd /content/PAD-LLM-main
from google.colab import drive
drive.mount('/content/drive')
!python new_phase4/run_h2.py --smoke-test
!python new_phase4/run_h2.py --check-only
!python -u new_phase4/run_h2.py --fold WRMF_SGD
!python -u new_phase4/run_h2.py
```

The runner detects the mounted Drive `MyDrive/PAD_LLM_main/new_phase4/h1` folder by default. If your actual path differs, supply `--h1-root /your/path/new_phase4/h1` and optionally `--output-root /your/path/new_phase4/h2`.

`--force` overwrites **only selected H2 output files**; it never touches H1 or other phases. Without `--force`, completed H2 fold results are skipped.

## Outputs

```
new_phase4/h2/
  GOAT/
    h2_results.json
    h2_metrics.csv
    h2_profile_scores.csv
  ItemAE/
  WRMF_SGD/
  Random/
  Average/
  Bandwagon/
  h2_fold_summary.csv
  h2_aggregate.csv
  h2_aggregate.json
```

Look first at **WRMF_SGD/h2_metrics.csv**, especially `held_out_fnr`, `actual_eval_fpr`, `auroc`, and `average_precision` for the five methods. Then compare `h2_aggregate.csv` across all six folds.

## How to interpret

- If *some normal-only distance score* has lower WRMF_SGD FNR than B4 at a similar actual FPR, the B4 representation retains attack evidence not exploited by the supervised classifier, or the raw rating descriptors retain useful evidence. This would motivate a subsequent *independently validated* hybrid approach.
- If raw statistics distinguish held-out attacks but learned embeddings do not, some information may be lost by the representation.
- If none of the scores distinguish a held-out family at acceptable FPR, this supports a narrow conclusion: **these tested per-profile features/scores are inadequate**. It does not prove all possible individual-profile detectors are fundamentally impossible.
- If AUROC is below 0.5 for a normality score, inspect score distributions; the attack may be *unusually similar* to normal references rather than distant.

**Research limitation:** Testing and selecting algorithms against the same six benchmark families risks researcher-level overfitting. Do not announce an independently generalizing method based solely on H2. Reserve an additional attack family or untouched external evaluation for final validation.

**Validation state:** Syntax, synthetic smoke test and simulated full-run output test passed; actual MovieLens H2 experiment is not yet executed here.
