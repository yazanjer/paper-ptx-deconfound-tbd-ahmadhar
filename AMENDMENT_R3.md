# Amendment R3: retraining on a patient-grouped SIIM-ACR split

Status: frozen before any model was trained on the split below. Its SHA-256 digest is stored in
`results/amendment_r3_hash.txt` in the same commit. Written on 10 December 2026 in response to Reviewer 1,
comment 2, of IEEE Access manuscript Access-2026-62056.

## Why
SIIM-ACR has no patient identifiers. The post hoc mapping of SIIM-ACR images onto NEATX-annotated
ChestX-ray14 images (perceptual hash, Hamming distance <= 4) showed that 83% of mapped internal-test images share
a patient with the training or validation split. This amendment repeats the whole experiment on a split in which
no known patient crosses splits.

## What changes
1. **Split** (`splits_pg/siim.csv`, built by `scripts/r3_patient_grouped_split.py`, deterministic):
   - images are linked to ChestX-ray14 patients through `results/r1_inputs/siim_neatx_pairs.csv`; images and
     patients are joined into connected components (an image matched to several patients links them);
   - every component that contains a patient of the NIH device-cohort test split is removed from SIIM-ACR
     (261 images), so that no known patient is shared between development data and the primary external test set;
   - the remaining mapped components (2,336 images) are assigned whole to one split with
     `StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=0)`, stratified by pneumothorax x device
     pseudo-label: fold 0 -> val, folds 1-2 -> test_internal, folds 3-9 -> train;
   - unmapped images (their patients cannot be identified) keep their original split.
   Result: train 7,256 / val 1,066 / test_internal 2,092 images; 31 and 62 device-absent positives in val and
   test_internal; 0 known patient components in more than one split.
2. **Run names**: `pg_<name>` for each of the twelve Plan B configurations `pb_<name>`.

## What does not change
Code paths, model definitions, hyper-parameters, augmentation, number of epochs, seeds (0-4; 0-2 for SegFormer-B2
and the two lambda runs), device pseudo-labels (`results/device_labels/siim_device_labels.csv`), the checkpoint
selection rule (validation device-absent sensitivity at 95% specificity), the threshold rule (95% specificity on
validation), the external sets (NIH device-cohort test, 521 images; PTX-498, 482 images), the endpoints and the
statistical methods (patient-cluster bootstrap, two-stage bootstrap over patients and seeds, clustered DeLong with
Holm adjustment), exactly as in `PREREGISTRATION.md` and the R2 analysis scripts.

## Reporting
The original 54 runs remain the primary analysis. The 54 `pg_` runs are reported in full, for every configuration
and every endpoint, as a sensitivity analysis of patient overlap, whatever their direction. The external sets are
evaluated once per run, after training, by `ptx.evaluate_external`; no `pg_` setting is changed after any external
result is seen. Runs that fail are re-run once with the same seed; anything else is reported as missing.
