# MotionJudge — Day 3 Visual-Only Experiment Report

**Project:** MotionJudge: Human-Aligned Multimodal Motion Quality Evaluation  
**Date:** 22 December 2026  
**Workstream:** Visual-only branch (SMPL reconstruction, video rendering, VLM pilot)  
**Status:** Day 3 planned sessions completed; dataset-scale visual evaluation remains outstanding.

---

## 1. Executive summary

Day 3 established a working path from MotionPercept's SMPL-based motion sequences to rendered MP4 clips and a first video vision-language-model (VLM) comparison.

The work successfully:

- inspected the stored motion representation and the PP-Motion rendering implementation;
- identified the neutral SMPL model and additional joint-regressor requirements of the stock renderer;
- configured a Colab headless EGL rendering environment;
- loaded the official neutral SMPL body model through `smplx.SMPLLayer`;
- reconstructed a 60-frame MotionPercept sequence into SMPL mesh vertices;
- rendered a three-second MP4 at 20 FPS;
- rendered a randomized A/B preference pair with matching video properties;
- loaded Qwen3-VL-2B-Instruct on a Tesla T4 and completed one blind A/B inference;
- compared the model's prediction with the private human-preference mapping and saved the evaluation record.

The first VLM prediction was **incorrect**: Qwen selected Video A, while Video B was the human-preferred motion. Qwen reported 0.95 confidence and assigned identical scores of 5/5 to both videos on all four criteria. This is a useful diagnostic result, but one pair is not sufficient to estimate model performance or generalisation.

## 2. Dataset representation and renderer inspection

### 2.1 Motion tensor

The inspected MotionPercept samples have shape:

```text
(60, 25, 3)
```

The representation used in the reconstruction pipeline is:

- entries `0–23`: 24 SMPL axis-angle joint rotations;
- entry `24`: root translation with three coordinates;
- sequence length: 60 frames.

The first rotation is the global body orientation. The remaining 23 rotations form the SMPL body pose.

### 2.2 PP-Motion renderer inspection

The inspected `PP-Motion/PP-Motion/render/render.py` renderer accepts a tensor in the layout `(1, 25, 3, sequence_length)` and supports `pose_format="rotvec"`. The stored sequence therefore needs a layout permutation before use with that renderer.

The PP-Motion `Rotation2xyz` implementation separates the final entry as root translation, converts the first 24 rotations from axis-angle to matrices, uses the first joint rotation as global orientation, and passes the remaining 23 as body pose. It recentres root translation relative to the first frame when applying translation to the generated vertices.

The stock PP-Motion `SMPL` wrapper loads `SMPL_NEUTRAL.pkl` and also loads `J_regressor_extra.npy` unconditionally. It computes extra joints even when the requested output is mesh vertices. MotionJudge therefore used a mesh-only `smplx.SMPLLayer` adapter instead of requiring the extra joint regressor.

### 2.3 Playback rate decision

Repository inspection found several unrelated FPS settings. The PP-Motion renderer writes at 24 FPS, while MDMCritic generation scripts use 20 FPS for HumanML3D and the annotation configuration inspected for the relevant workflow records 20 FPS. The visual pilot was rendered at 20 FPS: 60 frames produce a three-second video.

This 20 FPS setting is the selected rendering setting for this pilot. The dataset tensor itself does not store timestamps or FPS metadata, so the report does not claim that 20 FPS has been independently recovered from the tensor.

## 3. Environment and dependency setup

### 3.1 Runtime

The work was performed in Google Colab with:

| Component | Observed configuration |
|---|---|
| Python | 3.13.18 |
| PyTorch | 2.14.1+cu130 (final VLM runtime) |
| GPU | NVIDIA Tesla T4 |
| GPU memory | 15.64 GB reported |
| CUDA | Available |
| EGL | Mesa EGL selected for headless rendering |

### 3.2 Rendering dependencies

The runtime initially lacked `smplx`, `trimesh`, and `pyrender`. The missing system GLU library caused a Pyrender/Pyglet import failure. Installing the system package `libglu1-mesa` and restarting the runtime resolved that import issue.

An offscreen rendering test with a simple 3D mesh then succeeded:

- output image shape: `(240, 320, 3)`;
- depth map shape: `(240, 320)`;
- finite depth values: `True`.

### 3.3 SMPL loading compatibility

The official neutral model pickle required the legacy `chumpy` package. Chumpy was installed and compatibility adjustments were applied for the Python 3.13 / NumPy 2.x runtime.

A subsequent SMPL forward-pass failure exposed an input-format mismatch. `SMPLLayer` was supplied axis-angle vectors where this layer's call expected rotation matrices. The corrected path converted axis-angle vectors using `smplx.lbs.batch_rodrigues`.

Neutral-body generation then succeeded:

| Output | Observed shape |
|---|---:|
| Vertices | `(1, 6890, 3)` |
| Joints | `(1, 45, 3)` |
| Faces | `(13776, 3)` |
| Vertex finiteness | `True` |

The 45 returned joints are the SMPL-X library output for this model configuration. The mesh-only rendering path uses vertices and faces and does not rely on a 24-joint output count.

### 3.4 VLM dependency resolution

The VLM environment installation initially introduced a Hugging Face Hub / `datasets` version conflict. Upgrading `datasets` then conflicted with the installed NVIDIA cuDF requirement on PyArrow. Since `datasets` was not required for this local video inference, it was removed and PyArrow was restored to 23.0.1.

Final verified components:

| Package | Version / status |
|---|---|
| PyTorch | 2.14.1+cu130 |
| Transformers | 5.27.1 |
| Hugging Face Hub | 2.8.0 |
| Accelerate | 1.16.0 |
| PyArrow | 23.0.1 |
| PyAV | 19.1.0 |
| Qwen VL Utils | 0.0.14 |
| CUDA | Available; Tesla T4 |

## 4. SMPL asset handling

The official SMPL Python package was downloaded after registering on the official SMPL website. The neutral model was placed in private Google Drive storage and renamed for the project:

```text
My Drive/MotionJudge/private_assets/smpl/SMPL_NEUTRAL.pkl
```

Reported file size: 235.74 MB.

**Licensing and repository hygiene:** the model file is a licensed asset. It must remain in private storage and must not be committed to the public MotionJudge Git repository or redistributed. Any future hosted/commercial deployment must be reviewed against the applicable SMPL licence and permissions. This report does not grant or imply any additional rights.

## 5. First real-motion reconstruction

The first preferred motion in the validation preference list was reconstructed.

Input:

```text
(60, 25, 3)
```

Processing:

1. Split the 24 axis-angle rotations and root translation.
2. Convert 24 rotations per frame to 3×3 rotation matrices with `batch_rodrigues`.
3. Use the first rotation as `global_orient` and the remaining 23 as `body_pose`.
4. Run the neutral SMPL model for all 60 frames with zero-valued shape coefficients.
5. Recenter root translation relative to frame zero and apply it to each mesh frame.

Observed reconstruction:

| Metric | Result |
|---|---:|
| Frames | 60 |
| Vertices per frame | 6,890 |
| Total vertex positions | 1,240,200 |
| All vertex values finite | `True` |
| Root path length | 1.3197975 (dataset coordinate units) |
| Vertex tensor | `(60, 6890, 3)` |

Saved to private Drive storage:

```text
MotionJudge/data/processed/visual/first_motion_vertices.npz
```

## 6. First MP4 rendering

The reconstructed mesh sequence was rendered using Pyrender/EGL with a fixed camera, lighting and material.

| Property | Result |
|---|---:|
| Frames | 60 |
| Frame rate | 20 FPS |
| Duration | 3.0 seconds |
| Resolution | 480 × 480 |
| Codec | H.264 |
| File size | approximately 0.21 MB |
| Rendering throughput | approximately 9.12 frames/second in the reported run |

Saved as:

```text
MotionJudge/data/processed/visual/first_motion_render_20fps.mp4
MotionJudge/data/processed/visual/first_motion_preview.png
```

The uploaded MP4 was reviewed using sampled frames. The character remained visible in the sampled frames, with no obvious mesh corruption in those samples. This was a spot-check, not a frame-by-frame validation of all motion artefacts.

## 7. Paired A/B video generation

The first preference pair was rendered as two clips. Their A/B presentation order was randomized with NumPy seed 42. Both clips were rendered under a shared camera derived from the combined bounds of the two motions, with the same lighting, material, resolution, and FPS.

Output files:

```text
MotionJudge/data/processed/visual/pilot_pair_000/pair_000_A.mp4
MotionJudge/data/processed/visual/pilot_pair_000/pair_000_B.mp4
MotionJudge/data/processed/visual/pilot_pair_000/private_pair_metadata.json
MotionJudge/data/processed/visual/pilot_pair_000/private_pair_qa_contact_sheet.png
```

Observed metadata for both videos:

| Property | Video A | Video B |
|---|---:|---:|
| Codec | H.264 | H.264 |
| Resolution | 480 × 480 | 480 × 480 |
| Frame rate | 20 FPS | 20 FPS |
| Frame count | 60 | 60 |
| Duration | 3.000 seconds | 3.000 seconds |
| File size | approximately 0.149 MB | approximately 0.160 MB |

Both files were confirmed to exist and open successfully through OpenCV after remounting Google Drive. The contact sheet was inspected; full-body visibility was retained in the sampled frames. Contact-sheet row-label overlap was a presentation issue and not a video-file issue.

The private mapping file records which clip is `motion_better` and which is `motion_worse`. It was not passed to the VLM.

## 8. First video-VLM pilot

### 8.1 Model and inference setup

Model: `Qwen/Qwen3-VL-2B-Instruct`  
Precision: FP16  
Device: Tesla T4 (`cuda:0`)  

Observed model-loading statistics:

- GPU memory allocated after model load: approximately 4.26 GB;
- GPU memory reserved after model load: approximately 4.28 GB.

The unauthenticated Hugging Face Hub warning did not prevent model download or loading.

The videos were sampled at 4 FPS, resulting in 12 frames per video. Frames were processed at 320 × 320. The model input contained 1,561 tokens.

Observed inference statistics:

| Metric | Result |
|---|---:|
| Input videos | 2 |
| Sampled frames per video | 12 |
| Sampling rate | 4 FPS |
| Frame resolution | 320 × 320 |
| Input token count | 1,561 |
| Inference time | 20.65 seconds |
| Peak allocated GPU memory | 4.61 GB |

### 8.2 Raw model prediction

Qwen returned:

- `preferred_video`: `A`;
- self-reported confidence: `0.95`;
- temporal smoothness: 5/5 for both A and B;
- body coordination: 5/5 for both A and B;
- movement naturalness: 5/5 for both A and B;
- balance/stability: 5/5 for both A and B.

Its explanation described both clips as smooth and coordinated, without identifying a meaningful distinction or supplying timestamped evidence.

### 8.3 Human-preference comparison

After the blind inference completed, the private mapping was loaded for evaluation.

| Field | Result |
|---|---|
| Model prediction | A |
| Human-preferred video | B |
| Correct | `False` |
| Pairwise agreement | 0/1 |
| Self-reported confidence | 0.95 |
| All criteria tied | `True` |

The evaluation record was saved at:

```text
MotionJudge/data/processed/visual/pilot_pair_000/vlm_results/experiment_evaluation.json
```

The blind prediction was saved separately at:

```text
MotionJudge/data/processed/visual/pilot_pair_000/vlm_results/qwen3vl_pair_000_prediction.json
```

### 8.4 Interpretation

This result demonstrates that the video input, model inference, structured response capture, and post-inference label comparison pipeline work for one pair.

It does **not** demonstrate that Qwen3-VL can reliably evaluate human-motion quality. In this example, it selected the human-labelled worse motion while reporting high confidence. Its equal maximum scores indicate poor discrimination in this response, and the generic explanations do not provide useful comparative temporal evidence.

The reported confidence is generated by the model and is not calibrated probability. It should not be interpreted as a statistically calibrated 95% chance of being correct.

A single pair provides no meaningful estimate of accuracy, confidence calibration, robustness, or generalisation.

## 9. Known limitations and research safeguards

1. **Single-pair pilot:** the observed 0/1 agreement is a diagnostic outcome only. It is not a dataset-level accuracy estimate.
2. **VLM discrimination:** all criteria were tied at 5/5. The response failed to distinguish the two clips.
3. **Evidence quality:** the VLM gave generic observations and no useful timestamped comparison.
4. **Video sampling:** 4 FPS sampling yields 12 frames from a three-second clip. Fast transitions may be missed. The model did not process every source frame.
5. **Rendered representation:** both videos are SMPL mesh renderings with zero-valued body-shape coefficients, not original RGB footage. Findings apply to this rendering pipeline and should not be generalized to real-person RGB video without separate evaluation.
6. **Renderer validity:** the pilot verifies that the pipeline runs; visual and biomechanical fidelity still need more thorough checks.
7. **FPS metadata:** 20 FPS was selected based on the inspected annotation/generation conventions for this workflow. The motion tensor itself contains no timestamps or FPS metadata.
8. **Data leakage:** the private A/B mapping was withheld from the VLM and loaded only after prediction. Continue preserving this blind protocol for all experiments.
9. **Evaluation split:** the previously investigated official validation set had exact motion-identity overlap with training. It must not be presented as an identity-disjoint unseen-motion test. The grouped development split was already used in model selection and is not an untouched final test set.
10. **Licensed assets:** SMPL model files must remain private and outside public source control. Deployment rights require separate licence review.
11. **Transformers video processing warning:** the installed Transformers version warned that its video processor may not apply the same per-frame pixel cap as the reference `qwen-vl-utils` implementation. This should be addressed explicitly in the next controlled inference version and documented with the exact preprocessing settings.

## 10. Day 3 session status

| Session | Work | Status |
|---|---|---|
| 1 | Inspect motion representation, renderer and playback conventions | Completed |
| 2 | Configure rendering environment and test EGL | Completed |
| 3 | Load SMPL and reconstruct first real motion | Completed |
| 4 | Render and validate paired A/B videos | Completed |
| 5 | Load Qwen3-VL and run one blind video comparison | Completed |
| 6 | Compare the first prediction with the private human preference and save result | Completed |

**Day 3: 6/6 planned sessions completed.** Dataset-scale visual-only evaluation has not yet been completed and belongs to the next phase.

## 11. Recommended next steps

1. Fix and version the video preprocessing path, including an explicit per-frame pixel cap and exact sampled timestamps.
2. Create a reproducible pilot protocol for approximately 30–50 preference pairs from a development partition, with A/B order randomized independently for every pair.
3. Preserve the private ground-truth mapping outside the model input and prediction files.
4. Measure pairwise accuracy, tie/abstention rate, score differentiation, confidence versus correctness, and evidence quality.
5. Inspect a sample of failures manually; avoid changing prompt/model settings based on the final test set.
6. Create a new identity-disjoint final evaluation partition or obtain a separately sourced test set before making generalisation claims.
7. Compare visual-only results with the existing pose-only baseline under a consistent evaluation protocol.

---

## 12. Key conclusion

Day 3 produced a functioning visual pipeline for MotionJudge: a licensed SMPL body model was loaded, real motion tensors were reconstructed into mesh sequences, comparable A/B videos were rendered, and Qwen3-VL processed the pair.

The first VLM comparison was incorrect and undifferentiated despite high self-reported confidence. This negative pilot result is retained as an honest diagnostic observation. The next research milestone is a larger, controlled, identity-aware visual-only evaluation—not a claim of successful motion-quality prediction.
