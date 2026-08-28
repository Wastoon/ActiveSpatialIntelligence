# Project Status

This repository is currently a research prototype for GSBS-Agent. It contains
the first-pass module skeletons and smoke-test data flow, but it does not yet
provide validated evidence for centimeter-level geometry, long-horizon active
perception, or emergent embodied policy behavior.

## Implemented

- Root-level HDF5 episode schema used by `EmbodiedSpatialDataset`:
  - `frames/rgb`: `[T, 3, H, W]`
  - `frames/depth`: `[T, 1|3, H, W]`
  - `frames/normal`: `[T, 3, H, W]`
  - `siglip_features`: `[T, 768, h, w]`
  - `ego_motion`: `[T, 4, 4]`
  - optional `cam_intrinsics`: `[T, 3, 3]`
- OXE TFRecord-to-HDF5 processing path with Pi3/SigLIP feature extraction.
  The converter now performs per-dataset RLDS schema detection for RGB,
  action, language, reward, and terminal fields, and records the selected
  source keys as HDF5 metadata.
- ADT sequence-to-HDF5 processing path for Stage 1 metric representation work.
  It reads ADT metadata, object instances, trajectory poses, 2D boxes, local 3D
  boxes, timestamped object poses, and online camera calibration; full image
  conversion uses exported RGB frames or `projectaria_tools` VRS decoding.
- Pi3/Pi3X loading fails fast when weights are absent, except for explicitly
  marked developer-only smoke paths.
- `EmbodiedSpatialDataset` supports optional temporal windows via
  `sequence_length`, `frame_stride`, and `index_all_frames`, and rescales
  camera intrinsics when images are resized.
- `EmbodiedSpatialDataset` exposes optional Stage 2 fields: padded
  `robot_action`, `robot_action_mask`, `robot_action_dim`, `reward`,
  `discount`, terminal flags, language instructions, and OXE source metadata.
- Stage 1 Slot-RVQ-VAE smoke-test training loop.
- System 2 memory buffer projection, SID+geometry matching, occlusion/stale
  lifecycle tracking, confidence serialization, and token serialization.
- Stage 2 actor-critic prototype for offline smoke tests. It now injects parsed
  SID/geometry embeddings into the language-model input path before the
  actor/value heads, uses OXE language instructions as prompts when present,
  consumes OXE rewards when available, and adds a coarse behavior-cloning
  auxiliary loss from normalized robot actions.
- `scripts/evaluate_agent.py` audits schemas and computes optional bbox MAE /
  SID change rate when prediction and GT datasets are present.
- `GenerativeSpatialBrain` uses configured SID/codebook and coordinate token
  ranges instead of hard-coded 1024/100 assumptions.

## Not Yet Validated

- Ego4D processor does not contain a production data loader yet. It refuses to
  run unless `--allow_dummy_data` is passed.
- ADT conversion still depends on local assets and tools: this checkout can
  schema-audit `/mnt/LF_rongye_lbs/adt/projectaria_tools_adt_data`, but full VRS
  frame extraction requires `projectaria_tools` unless RGB/depth frames are
  pre-exported into the sequence directories.
- `scripts/generate_dummy_data.py` also refuses to emit random fixture data
  unless `--allow_dummy_data` is passed.
- The default training scripts still use single-frame samples. They need a
  sequence-aware training loop before supporting long-horizon claims.
- The memory buffer is a deterministic tracker with exponential smoothing and
  lifecycle bookkeeping. It is not yet a probabilistic Kalman filter with
  covariance propagation.
- The Stage 2 script is a prototype PPO loop and does not use verl. OXE reward
  can now be read from converted datasets, but this is still offline data and
  not a real closed-loop environment success signal.
- OXE action dimensions and semantics differ across source datasets. The current
  Stage 2 behavior-cloning target is a coarse high-level heuristic over padded
  continuous actions, not a validated cross-robot action vocabulary.
- The Stage 2 active-perception branch currently thresholds action-logit
  entropy. It is a policy-interface prototype, not proof that spatial
  uncertainty has been calibrated.
- There is no completed environment rollout evaluator for Text-to-SID recall,
  information efficiency, or active perception task success.

## Compliance Notes

- The root code license is BSD 3-Clause.
- Pi3/Pi3X model weights are listed by the upstream project as CC BY-NC 4.0 and
  strictly non-commercial. Treat Pi3-backed runs as research/PoC only unless a
  commercial-use geometry backend is substituted.
- Dataset EULAs for ADT, Ego4D, and OXE must be tracked separately before any
  public release or commercial landing analysis.
- Do not use random frontend or dummy data flags as evidence for metric
  calibration, active perception, SID stability, or task success.
