# MotionJudge — Pose-Only Preference Model Experimental Report

**Date:** 22 December 2026  
**Track:** Pose-only / kinematic preference prediction  
**Status:** Development-stage report  
**Dataset:** MotionPercept MDM pairwise preference data

## 1. Executive summary

MotionJudge's first pose-only preference-learning experiments are complete. A kinematic feature pipeline was applied to MotionPercept SMPL motion sequences and Bradley–Terry-style pairwise logistic-regression models were trained.

The dataset contains 46,740 training pairs and 5,823 official validation pairs. Each record has `motion_better` and `motion_worse` tensors of shape `(60, 25, 3)`, dtype `float32`. All records in both files passed the implemented structural and finite-value checks.

A key data-split finding was that exact motion identities overlap both in a random pair-level split and between the official training and validation files. To address this for internal development, preference pairs were grouped through connected components of a graph whose nodes are exact motion tensor identities. The resulting internal split contains 37,376 fitting pairs and 9,364 evaluation pairs, with zero exact identities shared across partitions.

On that identity-disjoint development split, the combined nine-feature model achieved 66.04% pairwise accuracy and 0.7324 mirrored-pair AUC. The six-feature variability-focused model achieved 65.48% accuracy and 0.7278 AUC. A paired cluster bootstrap found an observed 0.5553 percentage-point accuracy difference (combined minus variability-focused), with a 95% percentile interval of 0.0000 to 1.1131 percentage points. This does not establish conclusive superiority of the combined model.

**Current decision:** Retain the nine-feature combined model as the leading observed candidate and the six-feature variability-focused model as a compact alternative. Neither is proven superior. The grouped holdout has been used for model selection and is not an untouched final test set.

## 2. Dataset and representation

| Split | Preference pairs | Integrity result |
|---|---:|---|
| MDM training | 46,740 | 46,740 valid; 0 invalid |
| MDM validation | 5,823 | 5,823 valid; 0 invalid |
| Total | 52,563 | Both files passed implemented checks |

Each record contains:
- `motion_better`
- `motion_worse`

Each tensor has shape `(60, 25, 3)` and dtype `torch.float32`.

The representation used in this implementation is interpreted as:
- First 24 entries: SMPL joint rotations in axis-angle form.
- 25th entry: global root translation.
- 60 frames per sequence.

These are not 25 XYZ joint-position tracks. Reconstructing joint positions requires the appropriate SMPL model, parameters, joint hierarchy and forward kinematics.

Structural checks confirm expected keys, shapes, dtypes and finite values. They do not establish perceptual validity, annotation reliability or absence of motion-generation artefacts.

## 3. Feature engineering

The initial feature extractor generated ten features per motion:

1. `root_path_length` — sum of consecutive root displacement magnitudes.
2. `root_net_displacement` — distance between final and initial root positions.
3. `root_step_mean` — mean root displacement per transition.
4. `root_step_std` — standard deviation of root displacement.
5. `root_step_p95` — 95th percentile of root displacement.
6. `joint_angular_step_mean` — mean geodesic relative rotation angle.
7. `joint_angular_step_std` — standard deviation of relative rotation angles.
8. `joint_angular_step_p95` — 95th percentile of relative rotation angles.
9. `joint_angular_step_max` — maximum relative rotation angle.
10. `root_acceleration_proxy_mean` — mean magnitude of the second finite difference of root translation.

### Redundant feature

For fixed 60-frame sequences with 59 transitions:

`root_step_mean = root_path_length / 59`

Therefore, `root_step_mean` and `root_path_length` are perfectly linearly dependent. V2 removed `root_step_mean`, leaving nine features. This explains why V1's two corresponding coefficients were equal and why the remaining root-path coefficient approximately doubled in V2.

Root measurements are in dataset coordinate units per frame transition; frame rate and physical scale have not been established. They must not be described as metres, m/s or m/s². Angular changes are in radians per frame transition. These features are proxies, not direct measures of perceived naturalness.

### Feature matrix outputs

| Matrix | Shape |
|---|---|
| Training preferred | `(46,740, 10)` |
| Training less-preferred | `(46,740, 10)` |
| Validation preferred | `(5,823, 10)` |
| Validation less-preferred | `(5,823, 10)` |

All generated feature values were finite. Compressed feature archives were saved in Google Drive under `MotionJudge/data/processed/features/`.

## 4. Pairwise learning setup

Each motion receives a scalar preference score from its features. Pairwise preference is predicted from the score or feature difference.

The implementation used:
- `StandardScaler`, fitted on model-fitting motion features only.
- Difference features (`preferred - less-preferred`).
- Reversed pair augmentation with reversed labels.
- Logistic regression with `fit_intercept=False`, `C=1.0`, `solver="lbfgs"`, `max_iter=2000`, `random_state=42`.

The V1 order-symmetry check produced a maximum error of `2.220446049250313e-16`, and passed.

## 5. Initial baselines on official validation

V1 and V2 were fitted using all 46,740 MDM training pairs and evaluated on the 5,823 official validation pairs.

| Metric | V1: 10 features | V2: 9 features |
|---|---:|---:|
| Pairwise accuracy | 66.53% | 66.5121% |
| Mirrored-pair AUC | 0.7425 | 0.742438 |
| Mean preference probability | 0.5895 | — |

Removing the redundant feature simplified the model without meaningful performance change.

The original validation labels place the preferred sequence first. Precision measured only on this orientation is not informative in the usual binary-classification sense; it can equal 1 whenever the model predicts positive cases. Pairwise accuracy and mirrored-pair AUC are more relevant here.

These official-validation results are exploratory, not blind independent test results.

## 6. Identity-leakage investigation

### Random pair-level split

An initial random 80:20 split produced 37,392 fitting pairs and 9,348 evaluation pairs. Exact tensor-content SHA-256 hashes found:
- 7,414 exact motion identities shared across fitting and evaluation.
- 8,714 of 9,348 evaluation pairs (93.218%) contained at least one motion identity already seen in fitting.

These metrics are retained as exploratory only.

### Official training-validation overlap

Exact hashes across official files found:

| Quantity | Result |
|---|---:|
| Unique training motion identities | 63,485 |
| Unique validation motion identities | 7,764 |
| Shared exact identities | 1,070 |
| Validation pairs affected | 3,210 / 5,823 |
| Affected percentage | 55.126% |

The official validation file is not identity-disjoint from the training file. It may be reported as the official benchmark with this limitation disclosed, but it cannot establish performance on unseen motion identities.

### Connected-component analysis

A graph was created where each unique exact motion identity is a node and each pairwise comparison connects its two motions. Connected components were computed with Union-Find.

| Pairs per component | Number of components |
|---:|---:|
| 1 | 322 |
| 2 | 2,851 |
| 3 | 13,572 |
| **Total** | **16,745** |

The largest connected component contained only three preference pairs, allowing a component-disjoint internal development split.

## 7. Corrected identity-grouped development split

`GroupShuffleSplit` was applied using connected-component identifiers.

| Partition | Pairs | Exact motion identities |
|---|---:|---:|
| Fitting | 37,376 | 50,772 |
| Evaluation | 9,364 | 12,713 |
| Shared identities | — | **0** |

The split is approximately 80:20, keeps connected components intact and has zero exact motion identity overlap.

This is an identity-disjoint **development holdout**. It was subsequently used for model comparison and selection, so it is no longer an untouched final test set. Exact hashing also cannot detect near-duplicate or semantically related motions.

## 8. Feature ablation results

Four groups were evaluated:

- **Translation-only (5):** root path length, root net displacement, root step standard deviation, root step P95, root acceleration proxy mean.
- **Rotation-only (4):** joint angular step mean, standard deviation, P95 and maximum.
- **Variability-focused (6):** root step standard deviation, root step P95, root acceleration proxy mean, joint angular step standard deviation, joint angular step P95 and maximum.
- **Combined V2 (9):** all nine non-redundant features.

### Random pair-level ablation — exploratory

| Model | Accuracy | Mirrored AUC | Log loss |
|---|---:|---:|---:|
| Translation-only | 65.60% | 0.7136 | 0.6347 |
| Rotation-only | 63.67% | 0.7056 | 0.6120 |
| Variability-focused | 66.02% | 0.7282 | 0.6028 |
| Combined | 66.09% | 0.7330 | 0.5999 |

These results are affected by exact identity overlap and are exploratory only.

### Identity-grouped ablation — development evaluation

| Model | Features | Accuracy | Mirrored AUC | Log loss | Mean preference probability |
|---|---:|---:|---:|---:|---:|
| Translation-only | 5 | 65.05% | 0.7085 | 0.6309 | 0.5555 |
| Rotation-only | 4 | 63.52% | 0.7056 | 0.6138 | 0.5715 |
| Variability-focused | 6 | 65.48% | 0.7278 | 0.6021 | 0.5814 |
| Combined V2 | 9 | 66.04% | 0.7324 | 0.5999 | 0.5845 |

The combined model has the highest observed accuracy and AUC. The variability-focused model is close with three fewer features.

### Disagreement and cluster-aware comparison

On the same 9,364 evaluation pairs:
- Combined model only correct: 326.
- Variability-focused model only correct: 274.
- Both models agree: 8,764 (93.59%).

Component outcomes:
- Combined better: 291.
- Variability-focused better: 244.
- Tied: 2,814.

Observed accuracy difference (combined minus variability-focused): **+0.555318 percentage points**.

A 5,000-replicate paired cluster bootstrap, resampling connected components, produced a 95% percentile interval of **0.0000 to 1.113052 percentage points**. The lower bound touches zero, so the available evidence does not establish conclusive superiority for the combined model.

**Model-selection decision:** Keep Combined V2 as the leading observed candidate and Variability-focused as the compact alternative. Do not claim that one is statistically superior.

## 9. Exploratory single-pair case study

One validation preference pair was examined. Its less-preferred sequence showed a large root displacement and simultaneous joint-rotation changes at transition 31 → 32, followed by a long sequence of low-activity transitions.

This prompted investigation of:
- Root displacement peaks.
- Joint angular change peaks.
- Local temporal variability.
- Near-stationary ratio.
- Longest low-activity run.
- Possible low-activity tails.

This is a single-pair observation only. It does not establish a general rule that abrupt motion or pauses cause lower human preference. Intentional pauses and fast actions can both be natural. Visual inspection and broader evaluation are necessary.

## 10. Saved experiment artifacts

Recorded Google Drive locations:

**Features — `MotionJudge/data/processed/features/`**
- `train_kinematic_features.npz`
- `validation_kinematic_features.npz`

**Initial models — `MotionJudge/models/`**
- `motionjudge_pose_baseline_v1.joblib`
- `motionjudge_pose_baseline_v2.joblib`
- `pose_model_comparison.csv`

**Random ablation — `MotionJudge/experiments/pose_ablation_v1/`**
- `ablation_results.csv`
- `ablation_models.joblib`
- `internal_split_indices.npz`
- `experiment_config.json`

**Identity-grouped development experiment — `MotionJudge/experiments/pose_grouped_split_v1/`**
- `grouped_split_indices.npz`
- `split_metadata.json`
- `grouped_ablation_results.csv`
- `grouped_ablation_models.joblib`

Retain the split indices, group assignments, feature names, model configurations and random seeds with each experiment.

## 11. Limitations and follow-up

1. **No untouched final test set:** The identity-grouped development holdout has been used for model selection. Obtain a fresh identity-disjoint test source or reserve a separate untouched group split.
2. **Official validation identity overlap:** 55.126% of official validation pairs contain at least one exact motion identity shared with training.
3. **Near-duplicate leakage:** Exact hashing does not detect similar motions with changed values or common source templates.
4. **Pair dependence:** Pairwise records may share motion identities; identity grouping addresses exact overlap across the internal fitting/evaluation partition.
5. **Physical scale and frame rate:** Not established; physical time-based units cannot yet be claimed.
6. **SMPL reconstruction:** Visual rendering requires suitable model assets, parameters and forward kinematics.
7. **Preference scope:** Pairwise choices do not explain why a motion was preferred or provide dimension-specific ratings.
8. **Single-pair finding:** The anomaly analysis is exploratory and cannot be generalised.
9. **Domain generalisation:** Results on MDM-generated 3D motion do not establish performance on other animation systems or real-person videos.
10. **Current model scope:** The pose-only model uses engineered summary features rather than learning directly from full motion sequences.
11. **Validation exposure:** The official validation set has been used for exploratory analysis and initial model evaluation; it is not a blind test.

## 12. Conclusion and next phase

The pose-only pipeline is operational and has produced interpretable preference-ranking baselines. The identity-grouped development evaluation is more defensible than the earlier pair-level random split.

The leading observed result is Combined V2 at **66.04% pairwise accuracy and 0.7324 mirrored-pair AUC** on 9,364 identity-disjoint development comparisons. Variability-focused achieved **65.48% and 0.7278 AUC**. The cluster-bootstrap comparison did not establish a conclusive advantage for Combined V2.

The next phase is the **visual-only VLM branch**. Before integrating a model, MotionJudge needs a reproducible process to render the SMPL motions into videos, preserve motion identities and preference labels, confirm rendering conventions and frame rate, and define video-level evaluation tasks. The visual branch should be tested on the same motion comparisons where feasible.

**Current conclusion:** MotionJudge has a working pose-only research baseline and a documented identity-disjoint development experiment. It does not yet have a validated general-purpose motion-quality evaluator, an independent final test result, or evidence that multimodal fusion improves human-preference alignment.
