# MotionJudge — Dataset Analysis

**Document status:** Initial dataset inspection and exploratory analysis  
**Date:** 21 December 2026  
**Project:** MotionJudge — Human-Aligned Multimodal Motion Quality Evaluation  
**Dataset:** MotionPercept (MDM preference data)  
**Primary purpose of this note:** Record the verified data structure, quality checks, exploratory kinematic analysis, implementation decisions, and limitations before model development.

---

## 1. Executive summary

MotionJudge successfully downloaded and inspected the MotionPercept preprocessed preference archive and loaded the MDM validation dataset in Google Colab.

The extracted validation file contains **5,823 pairwise human-preference examples**. Each example contains a `motion_better` sequence and a `motion_worse` sequence. Both are `float32` tensors with shape `(60, 25, 3)`.

All 5,823 entries passed the structural checks performed in the initial validation script:

- Expected dictionary keys were present.
- Both motion tensors had the expected shape.
- Both tensors used `float32`.
- All values were finite.

The representation is not a set of 25 XYZ joint locations. The current interpretation, based on the MotionCritic data representation examined during this work, is that the first 24 entries encode SMPL joint rotations in axis-angle form and the final entry contains global root translation.

A reusable PyTorch pair dataset loader was implemented and tested with a batch of 16 pairs. Initial kinematic features were calculated, and one preference pair was examined in detail. That pair showed a conspicuous root-translation and joint-rotation discontinuity in the less-preferred sequence, followed by a long low-activity tail. This is an exploratory observation from one pair, not a general conclusion about the dataset.

**The validation file is suitable for continued pipeline development and evaluation, subject to the limitations documented below. The training file must be inspected separately before model fitting.**

---

## 2. Dataset source and files

### 2.1 Source

- Dataset: [MotionPercept on Hugging Face](https://huggingface.co/datasets/littlekoyo/MotionPercept)
- Related implementation: [MotionCritic GitHub repository](https://github.com/littlekoyo/MotionCritic)

### 2.2 Downloaded archive

The following archive was downloaded from the dataset repository:

```text
data/raw/mlists_corrected.zip
```

Observed local archive size: approximately **1,530.95 MB** (reported by the ZIP inspection script).

The archive inventory contained 115 files, including:

| File | Observed compressed archive size | Role / decision |
|---|---:|---|
| `mlists/mlist_mdmfull_val_corrected.pth` | 135.41 MB | MDM validation preference pairs; extracted and inspected |
| `mlists/mlist_mdmfull_train_corrected.pth` | 1,106.24 MB | MDM training preference pairs; extraction/upload in progress |
| `mlists/mlist_flame_better.pth` | 14.02 MB | Separate FLAME data; not used in the initial MDM experiment |
| `mlists/gt/*.pth` | Multiple files | Ground-truth / source motion resources; not yet inspected |

The archive also contains macOS metadata entries (`__MACOSX`, `.DS_Store`), which are not part of the motion data used in the current pipeline.

### 2.3 Extracted validation file

```text
data/processed/mlists/mlist_mdmfull_val_corrected.pth
```

Observed extracted size: **135.41 MB**.

The validation file was uploaded to Google Drive at:

```text
MotionJudge/data/processed/mlists/
    mlist_mdmfull_val_corrected.pth
```

It was successfully loaded in Google Colab.

---

## 3. Verified data schema

### 3.1 Root structure

The deserialised object is a Python `list`:

```text
Root object: list
Length: 5,823
```

Each list element is a dictionary with two keys:

```python
{
    "motion_better": Tensor,
    "motion_worse": Tensor
}
```

Each tensor has:

```text
Shape: (60, 25, 3)
Dtype: torch.float32
```

### 3.2 Motion representation

The current representation interpretation is:

| Tensor dimension / slice | Meaning |
|---|---|
| `motion[:, :24, :]` | 24 SMPL joint axis-angle rotation vectors |
| `motion[:, 24, :]` | Global root translation, with three components |
| `60` | Number of motion frames |
| `3` | Axis-angle vector components or root translation components, depending on the entry |

**Important:** The tensor must not be interpreted as 25 XYZ joint positions. Any conversion to 3D joint positions requires the appropriate SMPL model, joint hierarchy, model parameters, and forward-kinematics procedure.

### 3.3 Preference semantics

Each record presents two motion sequences:

- `motion_better`: the sequence preferred in the recorded pairwise comparison.
- `motion_worse`: the less-preferred sequence in that comparison.

The preference is relative and pairwise. It is not an absolute scalar naturalness score, nor does this file by itself provide separate human ratings for every quality dimension (for example, smoothness, realism, or biomechanical plausibility).

---

## 4. Validation and data-quality checks

### 4.1 Training split — initial load check

The training file was successfully loaded in Google Colab:

```text
Object type: list
Number of preference pairs: 46,740
Sampled records inspected: 3
Keys: motion_better, motion_worse
Both sampled tensor shapes: (60, 25, 3)
```

This confirms the training file can be deserialised with `weights_only=True` and that the first three records match the expected schema. **It does not yet confirm that all 46,740 records pass validation.** A full scan is the remaining dataset-verification task.

The MDM training and validation files contain 46,740 and 5,823 pairs respectively, for a combined total of 52,563 pairs.

### 4.2 Validation split — full scan

The initial validation script iterated through the complete validation list and checked:

1. Each record is a dictionary.
2. Required keys exist.
3. Both values are PyTorch tensors.
4. Both tensors have shape `(60, 25, 3)`.
5. Both tensors use `torch.float32`.
6. All tensor values are finite.

### 4.2.1 Results

| Check | Result |
|---|---:|
| Total preference pairs | 5,823 |
| Valid pairs | 5,823 |
| Invalid pairs | 0 |
| Better-motion rotation values checked | 8,385,120 |
| Worse-motion rotation values checked | 8,385,120 |
| Better-motion root translation values checked | 349,380 |
| Worse-motion root translation values checked | 349,380 |
| Non-finite values found by the validation script | 0 |

The counts above are consistent with:
- `5,823 × 60 × 24 × 3` rotation components per preference side.
- `5,823 × 60 × 3` root-translation components per preference side.

**Interpretation:** The validation file passed the implemented structural and finite-value checks. This does not establish that every sequence is perceptually valid, correctly generated, or free from motion artefacts.

---

## 5. Dataset-level descriptive statistics

The following statistics were calculated over all 5,823 validation pairs. They are descriptive statistics, not model-performance results.

### 5.1 Joint axis-angle rotation components

Each component is summarised across all frames and all 24 joint rotation vectors.

| Statistic | Better: component 1 | Better: component 2 | Better: component 3 | Worse: component 1 | Worse: component 2 | Worse: component 3 |
|---|---:|---:|---:|---:|---:|---:|
| Mean | 0.00744858 | -0.00625152 | -0.00196505 | 0.00628396 | -0.00652868 | -0.00640511 |
| Standard deviation | 0.37665611 | 0.41838521 | 0.35359825 | 0.40631538 | 0.43041325 | 0.36841916 |
| Minimum | -2.29239726 | -3.10226560 | -2.82921386 | -2.77426076 | -3.13140869 | -3.11147261 |
| Maximum | 2.80627680 | 2.53469706 | 2.55845237 | 3.05739498 | 3.13496900 | 3.11101270 |

### 5.2 Root translation components

| Statistic | Better: X | Better: Y | Better: Z | Worse: X | Worse: Y | Worse: Z |
|---|---:|---:|---:|---:|---:|---:|
| Mean | -0.00144442 | -0.00799709 | -0.02418031 | 0.00022439 | -0.00765337 | -0.02878790 |
| Standard deviation | 0.10402560 | 0.07956926 | 0.19925590 | 0.15725538 | 0.08495405 | 0.27415051 |
| Minimum | -0.86905986 | -0.74354905 | -3.54415727 | -2.64067388 | -0.79187351 | -9.51933002 |
| Maximum | 0.99627745 | 0.62230724 | 1.45694840 | 3.24275637 | 0.74812466 | 2.52816224 |

### 5.3 Preliminary observation

In this validation collection, the reported root-translation component standard deviations are larger for the `motion_worse` group than for the `motion_better` group, particularly in X and Z.

This is a dataset-level descriptive difference. It must not be interpreted as evidence that smaller root translation or lower movement amplitude is inherently better. Differences may depend on action type, motion length, coordinate conventions, root trajectory, and the distribution of generated samples.

---

## 6. Reusable preference-pair loader

A PyTorch `Dataset` wrapper was implemented and successfully tested.

Conceptual sample returned:

```python
{
    "motion_better": better_tensor,
    "motion_worse": worse_tensor,
    "preference": torch.tensor(1, dtype=torch.long)
}
```

The test `DataLoader` used a batch size of 16 and returned:

```text
Better motion:       torch.Size([16, 60, 25, 3])
Worse motion:        torch.Size([16, 60, 25, 3])
Preference labels:   torch.Size([16])
```

The loader test succeeded.

### Implementation note

If pair order is randomly swapped during training, the preference label must also be inverted. Otherwise the model may learn an incorrect or positional shortcut.

---

## 7. Initial kinematic feature extraction

A first feature-extraction function was implemented for one motion sequence.

### 7.1 Root translation features

From the global root translation sequence, the function calculates:

- Root path length: sum of consecutive root displacement magnitudes.
- Root net displacement: distance between final and initial root positions.
- Mean root step distance.
- Standard deviation of root step distance.
- 95th percentile of root step distance.
- Root acceleration proxy: mean magnitude of the second finite difference of root translation.

These measurements are expressed in the dataset's coordinate units and per-frame transitions. The physical scale and frame rate have not yet been verified; therefore they must not be reported as metres, metres per second, or metres per second squared.

### 7.2 Rotation-aware features

For the first 24 axis-angle entries:

1. Convert each axis-angle vector to a rotation matrix.
2. Calculate the relative rotation between consecutive frames.
3. Convert the relative rotation to its rotation-vector representation.
4. Calculate the geodesic rotation angle (magnitude) for each joint and transition.

The function reports:

- Mean joint angular step.
- Standard deviation of joint angular steps.
- 95th percentile of angular steps.
- Maximum angular step.

Angular step magnitudes are in radians per frame transition.

### 7.3 Important limitations

- These features are proxies and are not direct measurements of human-perceived naturalness.
- Root translation second differences are not physical acceleration unless frame timing and coordinate scale are known.
- Axis-angle components should not be treated as independent XYZ landmark positions.
- Joint indices have not yet been mapped to semantic joint names in the current MotionJudge notebook.
- A large angular change may be legitimate in a jump, turn, spin, or dance sequence.
- A large root displacement can reflect a genuine action, a coordinate/preprocessing issue, or a discontinuity. It requires contextual inspection.

---

## 8. Exploratory analysis of validation preference pair 0

One validation pair (`dataset[0]`) was examined to understand how preference labels may relate to temporal movement patterns.

**This is a single-example case study, not a dataset-wide finding.**

### 8.1 Overall feature comparison

| Feature | Human-preferred | Less-preferred |
|---|---:|---:|
| Root path length | 1.31980 | 2.51224 |
| Root net displacement | 0.39788 | 0.86359 |
| Root step mean | 0.02237 | 0.04258 |
| Root step standard deviation | 0.01472 | 0.15609 |
| Root step 95th percentile | 0.04731 | 0.10074 |
| Mean joint angular step | 0.07333 | 0.08056 |
| Joint angular step standard deviation | 0.07342 | 0.19681 |
| Joint angular step 95th percentile | 0.20715 | 0.31431 |
| Maximum joint angular step | 0.83839 | 3.14106 |
| Root acceleration proxy mean | 0.01553 | 0.06264 |

### 8.2 Critical transition

At transition 31 → 32:

| Measurement | Human-preferred | Less-preferred |
|---|---:|---:|
| Root displacement | 0.01861 | 1.21454 |
| Mean joint angular change | 0.03703 | 0.94540 |
| Maximum joint angular change | 0.09322 | 3.14106 |

The less-preferred sequence therefore has a very large root displacement and simultaneous rotational changes at this transition.

### 8.3 Neighbouring transitions

The less-preferred sequence shows elevated root and angular changes before the largest event, followed by very small movement values in later transitions.

The preferred sequence also contains noticeable movement changes (for example, transition 32 → 33), showing why a simple rule that penalises all large changes would be inadequate.

### 8.4 Near-stationary tail diagnostic

An exploratory diagnostic classified a transition as near-stationary when **both**:
- Root displacement was below a selected threshold.
- Mean joint angular change was below the same numerical threshold.

Results for this single pair:

| Threshold | Preferred near-stationary transitions | Less-preferred near-stationary transitions |
|---|---:|---:|
| 0.0001 | 0 / 59 | 0 / 59 |
| 0.0010 | 0 / 59 | 8 / 59 |
| 0.0100 | 0 / 59 | 24 / 59 |

For the less-preferred sequence, the 24 transitions under the 0.01 threshold are consecutive, from transition 35 → 36 through 58 → 59.

This is better described as a **near-stationary tail** than an exact freeze: the values are small but not identically zero.

The same numeric threshold is only an exploratory diagnostic. Root displacement and angular change have different units and distributions, so the final method should use separately justified scales or normalization.

### 8.5 Interpretation limits

Possible explanations include:
- The generated motion terminates early.
- The sequence includes an intentional pause.
- The motion-generation or preprocessing pipeline produces a low-activity tail.
- The sample represents a movement where a pause is expected.

The tensor statistics alone cannot distinguish these explanations. Rendering the motion and checking source metadata are required before assigning a semantic explanation.

---

## 9. Key research implications for MotionJudge

The initial investigation motivates several candidate feature groups:

1. **Global translation dynamics:** path length, net displacement, step distribution, and local displacement peaks.
2. **Joint rotational dynamics:** relative angular change, angular-step distribution, and multi-joint changes.
3. **Temporal consistency:** local variability, abrupt transitions, and changes across neighbouring windows.
4. **Activity profile:** near-stationary ratio, longest low-activity run, and possible low-activity tail.
5. **Evidence grounding:** link any detected event to its frame transition and the underlying measurements.

These are candidates for controlled experiments. They should not be turned directly into hand-written rules that claim a movement is good or bad.

The central experiment remains a comparison of:

- **Pose-only:** preference model using appropriate motion/kinematic features.
- **Visual-only:** video-language model assessment of rendered motion.
- **Multimodal:** a model combining visual and pose-derived evidence.

All systems should be compared against the same held-out human-preference examples where possible.

---

## 10. Data split, leakage, and evaluation protocol

### 10.1 Training and validation roles

The archive contains separate MDM training and validation files:

- `mlist_mdmfull_train_corrected.pth`
- `mlist_mdmfull_val_corrected.pth`

The training file must be used for fitting model parameters and developing feature transformations. The validation file should be used for evaluation and model selection according to a predeclared protocol.

### 10.2 Validation-set exposure disclosure

The validation set has already been used to:
- Inspect its schema and data quality.
- Calculate descriptive statistics.
- Examine pair 0 in detail.
- Explore candidate kinematic features and diagnostic thresholds.

Therefore, it should **not** be described as a completely untouched, blind test set. Avoid tuning many feature definitions or model hyperparameters on this validation set. Use the training data for feature development, freeze the main protocol, and, if feasible, establish an additional held-out test set or clearly report the validation-set exploration.

### 10.3 Pairwise evaluation

The model's task is to predict which of two motions is preferred. Appropriate metrics to consider include:
- Pairwise preference accuracy.
- Balanced accuracy if class balance or sampling requires it.
- Rank/correlation measures only where the evaluation design supports them.
- Confidence calibration and uncertainty analysis, once a suitable protocol and sufficient data are available.

Do not report performance until a model has been trained and evaluated. No model accuracy has been established in this document.

---

## 11. Known limitations and open questions

1. **3D motion rather than ordinary video:** MotionPercept provides structured motion data. It does not by itself provide a ready-made dataset of MP4 videos with the same preference labels.
2. **SMPL reconstruction:** Converting the motion representation into visual character animations requires the appropriate SMPL assets, parameters, coordinate conventions, and rendering pipeline.
3. **Frame rate and coordinate scale:** These have not yet been verified. Physical units and time-based derivatives must wait until then.
4. **Semantic joint mapping:** Joint index-to-name mapping must be confirmed from the correct SMPL joint convention before producing named anatomical explanations.
5. **Preference-label scope:** Pairwise preferences do not directly identify why one motion was preferred or provide independent ratings for every quality dimension.
6. **Single-pair anomaly:** The investigated discontinuity and near-stationary tail are observations from one pair only.
7. **Generalisation:** Performance on generated 3D motion does not automatically generalise to real-person video, other animation systems, or other motion domains.
8. **Human preference subjectivity:** Preferences can depend on action type, context, viewing conditions, and annotator variation.
9. **Visual-language alignment:** Rendering the motions into video and matching the visual branch to the pose branch remains to be implemented.
10. **Application and deployment:** The React frontend, FastAPI backend, database, deployment, and user-facing explanation interface have not yet been implemented.

---

## 12. Environment and implementation notes

### Local development

- Operating system: Windows 11
- Python: 3.14.6 (64-bit)
- Project virtual environment: `.venv`
- Initial libraries installed: NumPy, Pandas, Matplotlib, tqdm, Hugging Face Hub
- PyTorch CPU package installed in the local environment: `2.16.0+cpu`

### Local PyTorch execution blocker

The local Windows environment blocked loading:

```text
torch\lib\c10.dll
```

The Code Integrity event log reported Event IDs 3077 and 3033 and identified an application-control policy block. Smart App Control was reported as enabled.

The project therefore uses **Google Colab for PyTorch execution** rather than disabling Windows security controls.

### Colab

- Google Drive mounted successfully.
- Validation `.pth` file found and loaded.
- Validation inspection and feature experiments completed in Colab.

---

## 13. Work completed and next steps

### Completed

- [x] Establish MotionJudge research direction and initial architecture.
- [x] Create local project structure and Python virtual environment.
- [x] Download `mlists_corrected.zip`.
- [x] Inspect ZIP contents.
- [x] Extract MDM validation data.
- [x] Upload validation file to Google Drive.
- [x] Load validation data in Google Colab.
- [x] Upload and load MDM training data in Google Colab (46,740 pairs).
- [x] Validate all 46,740 training pairs for expected keys, shapes, dtype, and finite values (46,740 valid; 0 invalid).
- [x] Inspect the validation-list structure and tensor shapes.
- [x] Validate all 5,823 preference pairs for expected keys, shapes, dtype, and finite values.
- [x] Implement and test a reusable pairwise PyTorch dataset loader.
- [x] Implement initial root-translation and rotation-aware kinematic features.
- [x] Examine one pair and visualise its temporal feature curves.
- [x] Run an exploratory near-stationary-tail diagnostic on that pair.

### Next

1. Implement a feature-extraction pipeline over the training split.
2. Define feature normalization using training data only.
3. Establish simple, interpretable pairwise baselines.
4. Train the first pose-only preference model.
5. Evaluate using the documented validation protocol.
6. Investigate rendering the SMPL motions for the visual-language branch.

---

## 14. Current conclusion

The MotionJudge dataset foundation is operational. The MDM validation set contains 5,823 structurally valid pairwise preferences. The MDM training split has also been fully scanned: all 46,740 pairs passed the implemented structural and finite-value checks, with zero invalid records. The first reusable loading and exploratory kinematic-analysis components are working.

The initial pairwise case study suggests that root displacement spikes, joint rotational changes, and low-activity tails may be useful signals to investigate. These findings are preliminary and do not yet establish general relationships between those features and human preference.

**The next research milestone is a reproducible pose-only pairwise preference baseline trained on the MDM training split and evaluated under a clearly documented validation protocol.**

No claim of model accuracy, generalisable motion-quality prediction, multimodal improvement, or human-alignment performance is made at this stage.
