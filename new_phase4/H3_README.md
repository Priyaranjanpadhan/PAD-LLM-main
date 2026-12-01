# New Phase 4 — H3: Label-blind cross-profile coordination diagnosis

## Hypothesis

**H3:** Some attack families that look normal at the individual-user level are distinguishable by their coordinated interactions or by abnormal group-level item concentration.

The existing B4 detector/H1/H2 operate primarily on individual-user embeddings and ratings. H3 tests **three label-blind cohort statistics** on each user in a population: mean cosine similarity to the 5 most similar other users, the same similarity with rare items up-weighted using a genuine-only reference, and the maximum unexpected item-popularity z-score among that user's interacted items.

It reuses H1's B4 probabilities as the reference and **does not retrain CNNs**. It reconstructs the raw B5/LOAO evaluation rows with the *same random seeds*, and verifies their 13 raw descriptors and family ordering exactly match H1's cached test rows. If they do not match, it stops rather than reporting invalid comparisons.

## VERY IMPORTANT: scientific validity

- Scores are **transductive**: a user score changes if other users in the evaluated population change. This is offline cohort detection, not online single-profile classification.
- **No attack-family labels, held-out labels, target items, classifier predictions or known malicious examples are used to compute coordination scores or choose thresholds.** Labels are used ONLY to assemble a benchmark population and report performance.
- The **primary** isolated evaluation cohort deliberately contains *1,359 genuine + 91 held-out attack profiles*, so the attack generator can form a sizeable cluster. This is a **controlled stress test** and may not represent real deployment. The **secondary** mixed cohort adds all five known attack families (1,359 genuine + 340 known attacks + 91 held-out). Compare both settings.
- For each cohort, the coordinator is calibrated using a **separate, same-sized all-genuine cohort** sampled from B4's genuine training population. An independent remaining set of genuine training users estimates item popularity; no evaluation user is used in either step.
- B4 baseline is calibrated on the 453 genuine B5/H1 calibration users, whereas coordination scores have same-sized all-genuine cohort calibration. Threshold calibrations are not identical; always show the **actual evaluation genuine FPR**, not only the nominal 1%/5% target.
- Genuine ratings are **binary interactions** in the LOAO data pipeline. We therefore measure shared item *interaction*, not agreement about whether an item was rated 1 versus 5 stars. Calling these 'rating agreement' would be inaccurate.
- A visible attack cluster may result from **how synthetic benchmark attacks were generated or sampled**, rather than a universal fingerprint of malicious coordination. This must be checked by a controlled experiment or with additional independent attacks.
- Once you examine all six families, the same six cannot serve as completely untouched external validation for a newly designed algorithm. Reserve an independent attack generator or dataset as a later validation.

## Method and output

1. Reconstruct the original 5%-pool LOAO test partitions using the same B5 seeds; align with H1 cache.
2. For each held-out family, create **isolated** and optionally **mixed** evaluation cohorts. The scorer never sees the class labels.
3. Construct an independent equally sized **all-genuine calibration cohort** from genuine training profiles; estimate item-popularity prior from the other genuine training profiles.
4. Score each cohort with:
   - `peer_cosine_top5`: average cosine similarity to the 5 most similar other users, using interaction indicators.
   - `peer_rare_cosine_top5`: same but weight rare items more (idf from genuine prior).
   - `item_excess_max`: largest unexpected popularity z-score among items interacted with by the profile; item popularity expected from genuine training, not attack labels.
   - `b4_probability`: frozen B4 detector score from H1 for the same evaluation users.
5. Calibrate each score using **genuine-only calibration scores** for a target 1% and 5% FPR. Report true test FPR, held-out FNR and Recall, AUROC and average precision.
6. No model is fitted on held-out attacks. No confidence in generalization until independent validation.

## Colab

Add `new_phase4/run_h3.py` and `new_phase4/H3_README.md` to the existing PAD-LLM-main GitHub repository and push.

```python
!git clone https://github.com/Priyaranjanpadhan/PAD-LLM-main.git
%cd /content/PAD-LLM-main
from google.colab import drive
drive.mount('/content/drive')
!python new_phase4/run_h3.py --smoke-test
!python new_phase4/run_h3.py --check-only
!python -u new_phase4/run_h3.py --fold WRMF_SGD
!python -u new_phase4/run_h3.py
# Optional sensitivity test (recommend after primary run):
!python -u new_phase4/run_h3.py --cohort mixed
```

The script checks `MyDrive/PAD_LLM_main/new_phase4/h1` first, and then older alternatives. Override via `--h1-root` and `--output-root` if needed.

## Files

```
MyDrive/PAD_LLM_main/new_phase4/
  h1/                                 # read-only
  h2/                                 # read-only
  h3/
    isolated/
      WRMF_SGD/
        h3_results.json
        h3_metrics.csv
        h3_profile_scores.csv
      GOAT/ ItemAE/ Random/ Average/ Bandwagon/
      h3_fold_summary.csv
      h3_aggregate.csv
      h3_aggregate.json
    mixed/                             # only if --cohort mixed or both
      WRMF_SGD/ ...
      h3_fold_summary.csv
      h3_aggregate.csv
      h3_aggregate.json
```

For WRMF+SGD, start at `h3/isolated/WRMF_SGD/h3_metrics.csv`; compare `held_out_fnr` and `actual_eval_fpr` against `b4_probability`.

## Decision after H3

- Better held-out FNR at a **comparable actual FPR** (especially WRMF+SGD): evidence that group-level signals add useful information.
- Better only at a much higher FPR: not a clear security gain. Need matched ROC/operating-point analysis.
- Good only in isolated cohort, poor in mixed: possible favorable-benchmark-cohort artifact; do not claim generality.
- None helps WRMF+SGD: profile-level and these cohort-level indicators are insufficient under tested conditions; investigate item-target manipulation or collective recommendation influence next.

**Validation state:** script syntax and synthetic smoke tests only until MovieLens evaluation runs in Colab. The script does not claim any real H3 results in advance.
