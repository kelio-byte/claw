# Evaluation Guardrails

This note defines minimal guardrails for robust DTI training/evaluation loops.

## 1. Always Save a Fallback Checkpoint

Do not rely on a single metric branch that can become `None`.

Pattern:
- initialize `best_state = None`
- after first epoch, save checkpoint unconditionally
- later epochs can update by monitored metric

Reason:
- single-class validation can make AUC undefined and block checkpoint updates

## 2. Handle Single-Class Validation Explicitly

Validation folds can become single-class under smoke sampling or rare edge cases.

Recommended fallback:
- if `val_auc is None`, monitor `-val_loss` or `val_f1`
- record in metrics payload: `validation_is_single_class: true`

Avoid:
- treating undefined AUC as `-inf` without fallback logic

## 3. Guard Threshold Search

If threshold is tuned on validation:
- skip threshold sweeps when validation is single-class
- or use a fixed threshold fallback (`0.5`)
- suppress repeated warning spam from sklearn in threshold loops

## 4. Keep Metric Schema Stable

Cross-fold summary JSON should use a stable schema across folds and datasets.

Prefer:
- `{"auc": {"mean": ..., "std": ..., "n_valid": ...}}`

Avoid:
- conditionally switching between `auc` and `auc_mean/auc_std` keys

## 5. Validate Hyperparameter Bounds Early

Before training:
- `0 < val_ratio < 1`
- `decision_threshold == -1 or 0 <= decision_threshold <= 1`
- `early_stop >= 1`

Raise clear `ValueError` with argument names.

## 6. Keep Model Selection and Decision Objective Aligned

If deployment metric is thresholded F1:
- consider selecting best checkpoint by F1/AUPR

If benchmark metric is ranking quality:
- select by AUC/AUPR and report thresholded metrics as secondary

Document this choice in `metrics.json` config.
