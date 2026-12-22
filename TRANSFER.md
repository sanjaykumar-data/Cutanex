# Offline transfer experiments

Research only. No diagnostic use. Keep all downloads and outputs outside this repo.
Install numpy, onnx, onnxruntime, scikit-learn, joblib, pyarrow and Pillow.
Use an empty private directory as D. For Fed-ISIC-2019 (Flower / FLamby, CC BY-NC 4.0) run
fetch_fed.py and fed_research.py with D as their argument to prepare fed.sqlite.
Download the following into D. Scripts check their SHA-256 digests.

* m12.onnx from https://media.githubusercontent.com/media/onnx/models/main/validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx
* pad.zip from https://huggingface.co/datasets/cristianolivera1/pad-ufes-20-processed/resolve/main/pad_ufes20_512.zip
  (Pacheco et al., 2020, doi:10.17632/zr7vgbcyr2.1, CC BY 4.0, JPEG resize to max 512px by mirror).

Run with D set in the shell.

    python mobile_features.py "$D" train test
    python mobile_head.py "$D" ''
    python pad_features.py "$D"
    python mobile_head.py "$D" pad_

Frozen MobileNet V2 with RGB resize to 224, ImageNet normalization and pooled 1280-D features.
Choose ridge strength and class weighting by mean of validation accuracy and balanced accuracy.
Refit on all non-test rows. Fed uses the original image split after pixel deduplication, with
no verified patient separation. Its test split was previously used to evaluate CatBoost.
PAD uses patient-grouped folds (0 test, 1 validation, remaining training).
Do not pool the numeric Fed classes and PAD string labels. Inspect scores.json and pad_scores.json
including confusion matrices in sorted class order before interpreting accuracy.

All copies of repeated PAD pixel hashes are excluded (SQLite fold -1). Run
python accuracy_head.py "$D" '' for the separate Fed accuracy-only criterion.
This second analysis followed inspection of the first results on the same test set.
Use fresh external data for independent confirmation.

## Neural classifiers and fusion

Use the same frozen V2 features. Place the following model in D as m4.onnx.
https://huggingface.co/onnx-community/mobilenetv4_conv_small.e2400_r224_in1k/resolve/main/onnx/model.onnx

    python v4_features.py "$D" train test
    python fusion.py "$D" ''
    python fusion.py "$D" v4_
    python fusion.py "$D"
    python verify_fusion.py "$D"

The two heads use standardized frozen features. Validation chooses epoch, blending
weight and the exponent used to adjust for class frequency. The balanced profile
optimizes the mean of accuracy and balanced accuracy. Adjusted scores are not
calibrated probabilities. Evaluation reuses the prior Fed test split, so results
are exploratory. Only open trusted joblib files. No patient-facing use.

## Joint feature trial

Run ensemble.py with D as the argument to create six trusted local checkpoints.
Run joint.py with D after preparing both validation curves as described above.
The fixed stratified validation split uses one seed per backbone as a proxy for
the final six-head baseline to choose mixing weight, prior correction and epoch.
The offline test compares against all six heads. No patient IDs are supplied in
this Fed mirror. This is an exploratory comparison on a reused test set.

## Refit after similarity screening (21 December 2026)

Use fresh V2 and V4 features generated from the original deduplicated fed.sqlite,
in source_row order. Store the private train_review JSON array from the
audit-fed-similarity-20261221 research record as exclude.json in D. Never commit
this list, embeddings, images or checkpoints. The experiment quarantines 39
training candidates while retaining the entire exploratory test split. These
are possible near matches, not 39 confirmed duplicates. Patient IDs remain
unavailable. No claim of independent validation is justified.

    OPENBLAS_NUM_THREADS=1 python audited_fusion.py "$D" fit
    OPENBLAS_NUM_THREADS=1 python audited_fusion.py "$D" evaluate
    OPENBLAS_NUM_THREADS=1 python check_audited.py "$D"

The comparison fixes the joint-v1 settings before fitting and uses fresh
standardizers for every classifier. Do not mix earlier weights with these heads.
The replay checks scaler means, optimizer example counts and the confusion
matrix. Only load trusted local joblib artifacts.

## Separate clinical photo trials (22 December 2026)

Keep all data, feature caches and weights in a private directory D. Neither
experiment supplies patient diagnosis or replaces the eight-label benchmark.
These jobs use the original, checksum-verified MobileNet backbones above.

* PAD-UFES-20 uses the existing pad.sqlite and the original patient-grouped
  folds from pad_features.py. The database stores folds but no patient IDs,
  so the grouping cannot be independently reconstructed from this copy.
  Negative folds are excluded. Run python pad_trial.py "$D" extract and
  python pad_trial.py "$D" train. Unit-normalize the two embeddings separately
  and together. Select SVC settings by the mean of validation accuracy,
  balanced accuracy and macro F1. Fold zero has been used before. Interpret
  all six labels separately, especially MEL and SCC. Never load untrusted
  joblib files.
* SCIN (Google Research, Skin Condition Image Network) is a training-only
  pilot under https://github.com/google-research-datasets/scin/blob/main/LICENSE
  with source documentation at https://github.com/google-research-datasets/scin.
  Put the license and dataset/scin_cases.csv and dataset/scin_labels.csv
  from gs://dx-scin-public-data into "$D/scin" as LICENSE, cases.csv and
  labels.csv. Run python scin_pilot.py "$D" fetch then
  python scin_pilot.py "$D" train. Images are reduced to RGB 224px. Use
  one close-up per case, the leading weighted differential at weight >=0.60,
  pixel identity and a small thumbnail near-duplicate screen. These labels
  are differential opinions. Case IDs do not establish distinct patients.
  Do not re-identify contributors or use this collection for independent
  validation. No clinical accuracy is measured. A new case set with verified
  patient separation and negative controls is required before generalization
  can be assessed. No private samples or model artifacts belong in this repo.

The public reference demo is a separate, restricted replay path. Source
selection is supplied by the user. It cannot detect skin or exclude disease.
