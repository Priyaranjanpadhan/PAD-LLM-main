# Known-Attack Detection Enhancement Study

## Research objective
Develop and validate an enhanced poisoning-profile detector against the original PAD-LLM-derived reference under a reproducible *known-attack* protocol.

Status: PLANNED. No new experiments have been executed in this folder.

## Research boundary
All six attack generators are represented in training and held-out evaluation through disjoint profiles. This is not LOAO, and it does not support claims about unseen-family generalization.

The historical figures 73.14% reference and 87.81% enhanced known-family macro-F1 came from an earlier LOAO-derived analysis at the fixed 0.95 threshold. They are motivation only, NOT new known-attack benchmark results.

## Immutable source baseline
Snapshot at project planning: main commit 61e3ec86c98716764c80ecb71715169ac4030373 (2026-12-19).
Treat original cnn_model.py, detection_model.py, data_clean/, phase3/, phase5/ and all previous results as read-only. Use imports/copies when justified; do not modify the historical code to obtain new results.

## Phase 1 — Benchmark setup and fair comparison
1.1 Audit source values, duplicates, IDs, metadata alignment, and training/test leakage; preserve a read-only raw-data inventory.
1.2 Create a single locked known-attack split manifest with disjoint training, development, genuine-only threshold-calibration, and test users/profiles. All six attack families are in training and in evaluation, without overlapping profiles. Save seed and provenance.
1.3 Run CPU smoke test and tiny accelerator pilot. Save predictions, true labels, per-family confusion counts, actual FPR, recall, precision, F1, and elapsed time.
1.4 Train original reference and complete enhanced detector with same splits and training budget (pilot seed 42). Compare their known-family macro-F1 and matched-calibration-FPR performance. Save both fixed 0.95 and genuine-calibrated operating points.

## Phase 2 — Component contribution (ablation)
2.1 Reference only.
2.2 Adaptive feature-wise local/global gate.
2.3 Adaptive gate + four semantic/behavioral descriptors.
2.4 Phase 2.3 + supervised contrastive objective only.
2.5 Phase 2.3 + binary prototype regularization only.
2.6 Full enhanced model with both objectives.
The original model already includes focal and a contrastive objective; define exactly what is replaced/retained in each controlled comparison. Equalize training budget and score calibration.

## Phase 3 — Stability and external baselines
3.1 Compare a length-only baseline, logistic regression on train-derived descriptors, and a tree ensemble alongside both deep detectors using the same held-out data.
3.2 Replicate important comparisons at seeds 42, 43, 44, 45, 46 if computation permits; show variability and uncertainty, not only a best run.
3.3 Evaluate profile prevalence sensitivity, measured FPR, inference runtime, parameter count, and compute cost.

## Phase 4 — Supervisor assessment and potential manuscript
Produce reproducible results and method descriptions, preserve negative findings. Begin conference formatting only after supervisor approval.

## Experimental rules
- Freeze protocol/splits before evaluating the final held-out test set; avoid tuning on the final test labels.
- Primary outcome: equal-family mean positive-class F1 across six *known* attack families, accompanied by recall and actual genuine-user FPR at a prespecified calibration FPR. Recommended operational primary target: 1% FPR; 5% and historical score threshold 0.95 are secondary.
- Use the same split lists, seeds and permitted preprocessing for every paired comparison. Reuse raw input preparation only; never reuse embeddings from a different trained CNN as if they were equivalent.
- Each run stores run ID, code revision, configuration, split hash, model weights, scores/labels, metrics, and checkpoints. Errors and negative outcomes remain in the record.
- Do not mark a result as confirmed until recomputed from saved scores and labels.
- Use a CUDA GPU in Colab with the current runner; it chooses CUDA/MPS/CPU and is not written for TPU/XLA. Do not silently treat a TPU environment as compatible.

## Planned outputs
Google Drive: MyDrive/PAD_LLM_main/known_attack_study/
- manifests/
- phase1/
- phase2/
- phase3/
- plots/
- logs/
- supervisor_summary/

Next implementation: create Phase 1.1 data-audit/manifest code plus smoke tests entirely in this folder, then pilot the reference and full enhanced models on the same locked split.

Research review document: companion Google Doc, to be updated after every meaningful completed run.
