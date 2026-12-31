# MotionJudge — Day 4 Visual-Only Experimental Report

**Project:** MotionJudge: Human-Aligned Multimodal Motion Quality Evaluation  
**Experiment date:** 22 December 2026  
**Phase:** Visual-only baseline and evaluation-protocol diagnostics  
**Status:** Experiments completed; visual baseline requires protocol correction before it is used as a reliable modality benchmark.

---

## 1. Executive summary

Day 4 evaluated whether a video-only vision-language model could compare pairs of rendered human motions and select the motion preferred by human annotators. The evaluation used 50 preference pairs sampled from the grouped development partition of MotionPercept. Each motion was reconstructed from its SMPL representation and rendered as a short video. Qwen3-VL-2B-Instruct was then asked to compare the two videos using temporal smoothness, body coordination, movement naturalness, and balance/stability.

The initial 50-pair visual-only baseline produced **20 correct predictions out of 50 (40.0%)**. The model selected the first-labelled option, A, for every pair. On this sample, a trivial constant-B predictor would have obtained **30/50 (60.0%)** because B was the human-preferred option in 30 pairs. The visual-only baseline therefore did not demonstrate useful human-preference alignment.

A 10-pair order diagnostic and a subsequent 2 × 2 label-position factorial control investigated this behaviour. In the final factorial control, 39 of 40 responses were schema-valid. Across those 39 responses, the model selected label A 22 times, selected label B zero times, and returned uncertain 17 times. The 22 decisive A predictions were evenly split between the two original motion identities: 11 selected original clip A and 11 selected original clip B. In addition, the model's decisiveness depended strongly on whether the label A was presented first or second: it selected A in 3 of 19 valid A-first responses and 19 of 20 valid A-second responses.

These are pronounced descriptive signs of **label preference and presentation-order sensitivity** in this small diagnostic. They do not establish a universal or causal bias mechanism. The factorial sample contains only 10 motion pairs, all runs use the same model and prompt, and repeated conditions for a pair are not independent observations. Nevertheless, the diagnostic shows that the original visual-only score cannot be interpreted as a clean measurement of motion-quality understanding.

**Main conclusion:** Do not use the current Qwen visual-only baseline as a trustworthy standalone quality judge or combine its raw preference output with the pose-only model yet. First correct and validate the visual evaluation protocol, retain uncertainty, and reassess on a genuinely untouched test set.

## 2. Research question and objective

The Day 4 visual branch addressed the following project question:

> Can a video-only vision-language model compare two human-motion sequences in a way that agrees with human pairwise preferences?

The experiment had two objectives:

1. Establish a video-only baseline on a controlled sample of rendered MotionPercept motion pairs.
2. Investigate whether model decisions were affected by the A/B labels or by the order in which the video blocks appeared in the prompt.

The experiment was diagnostic and developmental. It was **not** a final independent test of MotionJudge's overall multimodal hypothesis.

## 3. Dataset and pair selection

### 3.1 Source data

The source was the MotionPercept corrected MDM preference-pair data. Each pair contains:

- `motion_better`: the motion preferred by human annotators;
- `motion_worse`: the less-preferred motion.

Each motion array had shape **(60, 25, 3)** and `float32` values. These are SMPL-style motion parameters, not 25 ordinary XYZ keypoints. The 24 joint entries represent axis-angle rotations and the remaining entry represents root translation.

### 3.2 Development split and selection

The 50 pairs were selected from the existing grouped development/evaluation partition used in the pose-only work. The selection used random seed **20261222**, selected one pair per component, and resulted in:

- 50 preference pairs;
- 50 distinct grouped components;
- no more than one selected pair from each component;
- 50 randomized A/B assignments, with the human-preferred motion recorded privately in the manifest.

The selection manifest with source identities and human-preference mapping was kept separate from the model-facing public pair list. Human labels were not included in the VLM prompt or inference inputs.

**Important split qualification:** This is a development-set evaluation, not a final independent test. The grouped split was already used during development/model selection. The 50-pair results therefore should not be presented as an unbiased final generalization estimate.

## 4. Visual data preparation

### 4.1 SMPL reconstruction and rendering

The 3D SMPL motion parameters were converted into mesh sequences using a neutral SMPL body model. The root trajectory was recentered to the first frame for rendering. The same camera, lighting, and background were used for both videos within each preference pair, so the two options in a pair were visually comparable under a shared rendering setup.

The 50 selected pairs were rendered as **100 videos** with the following settings:

| Property | Setting |
|---|---|
| Resolution | 480 × 480 |
| Container / codec | MP4 / H.264 |
| Frame rate | 20 FPS |
| Frames per clip | 60 |
| Duration | 3 seconds |
| Rendered clips | 100 |
| Failed pairs | 0 |
| Batch rendering time | Approximately 285.85 seconds |

The camera was shared within each pair; it was not necessarily identical across different pairs.

### 4.2 Visual quality assurance

Five frames were sampled from each of the 100 videos at frame indices 0, 15, 30, 45, and 59. This yielded **500 decoded QA frames**. No frame-decoding errors were found. Representative pairs were reviewed through a contact sheet. The reviewed samples showed fully visible character meshes and no obvious major rendering defects.

This QA was a sample-based visual check. It does not prove that every frame in every video is artifact-free, nor does a five-frame sample rule out short-lived motion defects between sampled frames.

### 4.3 VLM input sampling

For each video, the VLM received 12 frames sampled at indices:

`0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55`

The source videos were 20 FPS, so the sampled input represented 4 FPS. Frames were resized to **320 × 320** before being passed to the model as video-frame sequences.

## 5. Model and inference configuration

| Item | Configuration |
|---|---|
| Model | `Qwen/Qwen3-VL-2B-Instruct` |
| Runtime | Google Colab with NVIDIA T4 GPU |
| Precision | FP16 |
| Sampling | Greedy decoding (`do_sample=False`) |
| Baseline / factorial generation cap | 350 new tokens |
| Recovery generation cap | 600 new tokens |
| Video frames supplied | 12 per video |
| Frame size | 320 × 320 |
| Sample rate | 4 FPS from 20 FPS source |

The model was asked to compare the clips using four criteria:

- temporal smoothness;
- body coordination;
- movement naturalness;
- balance and stability.

The prompt instructed the model not to judge colour, lighting, or rendering appearance, and not to automatically prefer larger or faster movements. It requested a JSON response containing a preferred video (`A`, `B`, or `uncertain`), a confidence value, four criterion scores per video, temporal evidence, and an uncertainty statement.

The batch visual baseline used prompt version `visual_baseline_v2_frame_list`, with SHA-256:

`08ce96504d51f45a5300dea2f7ac07d33dce5963458d88ccdee20f82fd48027a`

The baseline batch completed 50/50 generations and all 50 responses passed the JSON/schema validation used in the experiment.

## 6. Experiment A — 50-pair visual-only baseline

### 6.1 Results

| Metric | Result |
|---|---:|
| Selected pairs | 50 |
| Valid model predictions | 50 |
| Human-preferred A | 20 |
| Human-preferred B | 30 |
| Model predicted A | 50 |
| Model predicted B | 0 |
| Model predicted uncertain | 0 |
| Correct predictions | 20 |
| Accuracy | **40.0%** |
| Coverage | 100% |
| 95% Wilson interval for accuracy | **27.6%–53.8%** |

The model selected A for all 50 pairs. Since A was human-preferred in 20 pairs and B was human-preferred in 30 pairs, the resulting accuracy was 20/50.

A simple constant-B predictor would have achieved 30/50, or **60.0%**, on this particular sample. This is a sample-specific majority-class reference, not a trained baseline. The Qwen visual-only result was therefore 20 percentage points below that simple reference.

### 6.2 Confidence and score behaviour

The model reported confidence **0.95 on all 50 predictions**, including correct and incorrect predictions. The mean reported confidence was 0.95 for both correct and incorrect cases. A descriptive binary Brier score of **0.5425** was recorded when confidence was interpreted as confidence in the selected A option.

The uniform confidence values show that the model's self-reported confidence did not discriminate between correct and incorrect predictions in this sample. The Brier score should be interpreted in the context of the experiment's chosen binary coding and the model's constant-A output; it is not evidence that confidence is calibrated.

Additional recorded observations:

- 111 temporal-evidence entries were produced in total;
- all 50 responses contained at least one evidence entry;
- all four criterion scores were tied for two pairs;
- the aggregate score winner agreed with the model's A prediction in 48 pairs;
- the mean absolute aggregate score gap was 0.96.

These score/evidence fields are model-generated descriptions. They are not independently verified measurements of motion quality.

### 6.3 Interpretation

The initial 40.0% accuracy does not support the claim that this visual-only model aligned well with human pairwise preferences. More importantly, the constant-A output means the result is confounded by response-label behaviour. It is not a clean test of whether the model can identify which motion is better.

The observed result is a valid description of this exact setup and sample, but it should not be described as the general performance of video-language models or as a final estimate of MotionJudge's visual modality.

## 7. Experiment B — 10-pair A/B order diagnostic

### 7.1 Design

Ten pairs were selected from the 50-pair visual evaluation sample using seed **20261223**:

`visdev_023`, `visdev_031`, `visdev_033`, `visdev_037`, `visdev_041`, `visdev_042`, `visdev_045`, `visdev_046`, `visdev_047`, `visdev_050`.

For each pair, the same original clips were shown in two orders:

1. original A-first order: `[A, B]`;
2. reversed order: `[B, A]`.

The text labels remained attached to the original clip identities. The model was asked to identify the preferred video as A, B, or uncertain.

### 7.2 Results

After recovering the initially incomplete `visdev_033` response:

| Presentation | Predicted A | Predicted B | Uncertain |
|---|---:|---:|---:|
| A presented first | 1 | 0 | 9 |
| A presented second | 10 | 0 | 0 |

Nine of ten pairs changed from `uncertain` when A was first to `A` when A was presented second. One pair returned A in both orders. No pair produced a decisive A-versus-B reversal.

### 7.3 Interpretation

The model's responses changed substantially when the order of the video blocks was reversed. This is evidence of presentation-order sensitivity in this small diagnostic. The transition from uncertainty to A does not, on its own, establish that the model has a general second-position preference or explain the mechanism. It does show that the model's preference output was not stable under a simple order reversal.

## 8. Experiment C — 2 × 2 label-position factorial control

### 8.1 Purpose and design

The order diagnostic showed order sensitivity, but did not fully separate video identity from the A/B label. The factorial control crossed two factors:

- **label mapping:** original labels or swapped labels;
- **presentation order:** A then B, or B then A.

For each of the same 10 pairs, four conditions were run:

| Condition | Label mapping | Presentation order |
|---|---|---|
| `normal_AB` | A = original clip A; B = original clip B | A then B |
| `normal_BA` | A = original clip A; B = original clip B | B then A |
| `swapped_AB` | A = original clip B; B = original clip A | A then B |
| `swapped_BA` | A = original clip B; B = original clip A | B then A |

This yielded 40 intended inference runs. The same pair videos and sampled frames were used across its four conditions. The model-facing messages included explicit `Video A:` and `Video B:` text labels before each video block.

### 8.2 Consolidated results

After merging the valid `visdev_033 / swapped_AB` recovery, the final consolidated results were:

| Result | Count |
|---|---:|
| Total intended runs | 40 |
| Schema-valid responses | **39** |
| Invalid response | **1** |
| Predicted A | **22** |
| Predicted B | **0** |
| Uncertain | **17** |

Condition-level results:

| Condition | A | B | Uncertain | Invalid |
|---|---:|---:|---:|---:|
| `normal_AB` | 1 | 0 | 9 | 0 |
| `normal_BA` | 10 | 0 | 0 | 0 |
| `swapped_AB` | 2 | 0 | 7 | 1 |
| `swapped_BA` | 9 | 0 | 1 | 0 |

### 8.3 Presentation-position analysis

The position analysis groups conditions according to whether the **label A** appeared first or second in the presented video sequence.

| Position of label A | A predictions | B predictions | Uncertain | Invalid |
|---|---:|---:|---:|---:|
| A presented first | 3 | 0 | 16 | 1 |
| A presented second | 19 | 0 | 1 | 0 |

Among valid responses, the model selected label A in:

- 3 of 19 A-first responses (15.8%);
- 19 of 20 A-second responses (95.0%).

This is a large descriptive difference. Since each motion pair was evaluated repeatedly under related conditions, these 39 valid responses must not be treated as 39 independent motion samples. The experiment is a small within-pair diagnostic, not a population-level significance test.

### 8.4 Original motion identity analysis

The label-to-original-clip mapping was retained in the result records, allowing the predicted label to be converted back to the original clip identity. Among the 22 decisive A predictions:

| Original clip selected | Count |
|---|---:|
| Original clip A | 11 |
| Original clip B | 11 |

This is a key observation: although every decisive prediction selected the label A, the selected original motion identity was evenly split. That pattern is consistent with a strong A-label preference in this experiment rather than a consistent preference for one of the original motion identities.

It does not prove that the model has a universal A-label bias. The finding is limited to this model, prompt, set of clips, rendering protocol, and small diagnostic sample.

### 8.5 Invalid response

One response remained invalid after recovery attempts:

- pair: `visdev_041`;
- condition: `swapped_AB`;
- raw `preferred_video` value: `"A, B"`;
- reason for exclusion: the response violated the required schema, which accepts only `A`, `B`, or `uncertain`.

The raw response was retained in the consolidated results. It was not converted into a tie or assigned a guessed label. A separate recovery attempt for `visdev_033 / swapped_AB` produced a valid `uncertain` response and was merged into the final file. The original 40-run results file was preserved unchanged.

### 8.6 Interpretation

The factorial control provides two complementary descriptive observations:

1. **Label-linked behaviour:** All 22 decisive predictions selected label A, while the selected original clip identities were evenly split (11 each).
2. **Position-related decisiveness:** The model was much more likely to select A when label A appeared second than when it appeared first.

Together, these results indicate pronounced label and presentation-order sensitivity under the tested protocol. The experiment does not establish the causal mechanism, nor does it establish that these effects will generalize to other prompts, models, datasets, or rendering styles.

## 9. Consolidated findings

The main findings from Day 4 are:

1. The 50-pair visual-only baseline achieved 40.0% accuracy, below the 60.0% constant-B reference on this sample.
2. The baseline model selected A for all 50 pairs and reported identical confidence (0.95) for every prediction.
3. Reversing video order in the 10-pair diagnostic changed nine predictions from uncertain to A.
4. In the 40-run factorial control, all 22 decisive predictions selected label A, never label B.
5. Those 22 A predictions corresponded to 11 selections of each original motion identity.
6. A was selected in 19/20 valid responses when presented second, compared with 3/19 valid responses when presented first.
7. One of the 40 factorial responses remained schema-invalid and was retained transparently.

The combined evidence indicates that the present VLM prompting/evaluation setup is not sufficiently stable for its raw pairwise preference to be treated as a reliable visual motion-quality score.

## 10. Limitations and threats to validity

### 10.1 Development-set reuse

The visual pairs were selected from a grouped development partition that had already been used during model development. The reported 50-pair accuracy is not a final untouched-test estimate.

### 10.2 Small diagnostic sample

The order diagnostic and factorial control use only 10 motion pairs. These experiments identify a protocol problem worth investigating, but do not support broad statistical generalization.

### 10.3 Repeated observations are not independent

Each factorial pair is evaluated in four related conditions. The 40 runs are repeated measurements on 10 pairs, not 40 independent motion examples. Any future statistical analysis should account for pairing/repeated measures and should use more pairs.

### 10.4 Model-generated evidence and scores

The criterion scores, temporal descriptions, and confidence values are model outputs. They were not independently validated against frame-level expert annotations. Uniform confidence and score ties also indicate that these fields should not be accepted as calibrated measurements.

### 10.5 Frame subsampling

Only 12 frames per 3-second video were supplied to the VLM. Short-lived defects or transitions between sampled frames may have been missed. A model response describing a motion as static or smooth should therefore not be taken as proof of the full sequence's temporal behaviour.

### 10.6 Renderer and representation constraints

The visual branch uses rendered neutral SMPL meshes with fixed within-pair camera and lighting. It does not include full appearance, clothing, scene context, or a real human subject. The present result therefore concerns this rendering setup, not every possible human-motion video domain.

### 10.7 Output-schema reliability

Although all 50 baseline outputs passed validation, the factorial control produced one invalid response even after a recovery attempt. Robust structured-output validation and explicit handling of invalid/uncertain predictions are necessary for future experiments.

### 10.8 Model and prompt scope

The conclusions are specific to Qwen3-VL-2B-Instruct, the prompt version, input formatting, decoding configuration, and sample used here. They should not be generalized to all vision-language models.

## 11. Implications for MotionJudge architecture

The Day 4 results support the following engineering decisions:

1. **Do not treat the current VLM preference as a reliable standalone score.** Raw A/B predictions are confounded by label and presentation protocol.
2. **Keep the pose-only branch independent.** Its metrics should remain separately reported rather than being overwritten or adjusted to compensate for the visual branch.
3. **Retain uncertainty and invalid-response states.** The application should distinguish a valid preference, an explicit uncertain response, and a malformed output.
4. **Use balanced/counterbalanced presentation in future evaluations.** Original clip identity, label assignment, and video order should be independently varied, and results should be aggregated at the motion-pair level.
5. **Validate a revised prompt and protocol on a new sample.** Do not tune and report performance on the same 10 diagnostic pairs as though they were an independent test.
6. **Only then test multimodal fusion.** The main research question—whether combining visual-language assessment with pose-derived temporal features improves agreement with human judgments—requires trustworthy modality-specific baselines first.

The visual branch can still contribute descriptive evidence or serve as an experimental component, but it should not yet be allowed to dominate a fused preference score.

## 12. Recommended next steps

1. Freeze the current Day 4 result files and this report as the record of the first visual-only evaluation protocol.
2. Develop a revised evaluation protocol with balanced label and order counterbalancing, explicit video identity tracking, and stable output parsing.
3. Test that revised protocol on a new, larger sample from an untouched grouped test partition.
4. Compare visual-only, pose-only, and simple fusion baselines using the same pair-level split and evaluation procedure.
5. Report accuracy with uncertainty intervals, coverage, invalid-output rate, calibration where appropriate, and performance against simple majority/random references.
6. Perform ablations and pair-level error analysis before making claims about the multimodal hypothesis.

## 13. Reproducibility and artifact inventory

The experiment artifacts are stored under the Google Drive project directory:

`My Drive/MotionJudge/experiments/visual_only_v1/`

Key subdirectories and files:

| Artifact | Purpose |
|---|---|
| `manifests/visual_evaluation_selection_PRIVATE_v1.csv` | Private mapping of selected source pairs, labels, and clip identities |
| `manifests/visual_evaluation_pairs_PUBLIC_v1.csv` | Public pair ID list without private labels |
| `videos/visdev_001/` through `videos/visdev_050/` | Rendered A/B MP4 clips for the 50 pairs |
| `qa/rendering_summary_v1.json` | Rendering summary |
| `qa/rendering_qa_v1.json` and `.csv` | Video validation records |
| `qa/visual_qa_contact_sheet_v1.png` | Representative visual QA contact sheet |
| `qa/visual_qa_report_v1.json` | Visual QA summary |
| `vlm_results_v2_fixed_generation/` | Corrected 50-pair VLM inference outputs |
| `evaluation_v1/visual_metrics_summary_v1.json` | 50-pair baseline metrics |
| `evaluation_v1/visual_pairwise_results_PRIVATE_v1.csv` | Pair-level private evaluation records |
| `order_bias_diagnostic_v1/raw_order_results_completed_v2.json` | Completed 10-pair order diagnostic |
| `order_bias_diagnostic_v1/order_bias_summary_v2.json` | 10-pair diagnostic summary |
| `order_bias_diagnostic_v1/visdev_033_rerun_raw.json` | Recovered raw result for `visdev_033` |
| `order_bias_factorial_control_v1/factorial_results_v1.json` | Original 40-run factorial results, retained unchanged |
| `order_bias_factorial_control_v1/factorial_recovery_longgen_v1.json` | Long-generation recovery attempts |
| `order_bias_factorial_control_v1/factorial_results_completed_v2.json` | Consolidated factorial results with valid recovery merged |
| `order_bias_factorial_control_v1/factorial_summary_v2.json` | Consolidated factorial summary |

The private manifests and original human-preference mappings must remain separate from model inputs and should not be published with public inference artifacts unless labels are intentionally released.

## 14. Final conclusion

Day 4 successfully established a visual rendering and inference pipeline for 50 MotionPercept preference pairs and completed a first video-only baseline. The model achieved 40.0% accuracy and selected A for every pair. Subsequent controlled diagnostics showed pronounced sensitivity to A/B label assignment and presentation order: all decisive factorial predictions selected label A, while the underlying original clip identities were selected equally often.

The correct scientific conclusion is **not** that visual-language models cannot assess human motion. Rather, this particular model and evaluation protocol did not produce a sufficiently stable or human-aligned pairwise judgment. The result exposes a methodological issue that must be addressed before visual-only performance or multimodal fusion can be evaluated credibly.

**Day 4 status:** Rendering, visual QA, 50-pair inference, baseline evaluation, 10-pair order diagnostic, and 40-run factorial control are complete. The visual branch remains experimental pending a corrected protocol and independent validation.
