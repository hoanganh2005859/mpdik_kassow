# Known Limitations

- `final_dls_summary.json` in this release is a representative SMOKE DLS run (one sample per
  split x shape x orientation_mode x anchor_class x challenge_family, PROMPT_KR810_
  DATASET_V3.md section 7.8), not a full 630-trial baseline evaluation; it is labeled as such and
  must not be read as a full-dataset performance claim. A full baseline may be run later with the
  same solver configuration without changing any dataset content.
- No numeric quantitative-performance acceptance threshold is pre-registered; structural/isolation
  acceptance (this release's validation gates) is the only pass/fail criterion used here.
- This dataset covers Tier 0-4 kinematics only; no dynamics, actuator, controller, torque, or
  collision content is included.
- V2's easy/medium/hard trial-difficulty system and its calibrated percentile bands are retired;
  see `docs/V2_TRIAL_DIFFICULTY_CALIBRATION.md` in the source repository for that historical design
  (not shipped in this dataset).
