# Package Contents: `KR810_MPDIK_PPO_DLS_OFFICIAL_PROGRAMS_V1.zip`

Built by `scripts/build_mpdik_package.py` (invoked via `scripts/windows/05_export_official_package.bat`).
Single root folder `KR810_MPDIK_PPO_DLS_OFFICIAL_PROGRAMS_V1/`, ~178 files (varies by a few as
reports are updated), ~19.5 MB (dominated by the KR810 mesh STL files under `assets/meshes/`).

## Included

- `srpdik/` -- the full package: every MPDIK module (`mpdik_constants.py`, `mpdik_config.py`,
  `data/point_ik_dataset.py`, `features/mpdik_observation.py`, `policy/mpdik_action.py`,
  `policy/mpdik_reward.py`, `envs/mpdik_ppo_dls_env.py`, `training/mpdik_ppo_factory.py`,
  `training/mpdik_trainer.py`, `training/mpdik_checkpoint.py`, `cli/train_mpdik.py`,
  `cli/evaluate_mpdik.py`, `cli/evaluate_mpdik_trajectory.py`) plus the full legacy SR-PPO-DLS
  package (kept importable, no longer default -- see `reports/MPDIK_IMPLEMENTATION_AUDIT.md` §2-3).
- `configs/` -- every `mpdik_*.json` plus `dls_locked.json` (locked DLS snapshot, required by both
  methods), `robot.json` (required by `ModelContext`), and the full set of legacy SR-PPO configs
  (kept so the legacy code path in `srpdik/` stays importable and loadable). **Excluded**:
  `configs/evaluation/` -- an unrelated, in-flight Dataset-v2 evaluation harness effort (see
  `reports/SOURCE_AUDIT_BEFORE_MPDIK.md` §6), out of scope for this package.
- `assets/` -- the KR810 MJCF model (`kr810.xml`) and its mesh STLs.
- `tests/` -- the complete test suite: all 9 new `tests/test_mpdik_*.py` files, the pinned
  `tests/test_dls_regression.py` and its `tests/fixtures/dls_reference.json`, and every legacy
  SR-PPO test except `test_kaggle_pipeline.py` (see exclusions below) -- the whole
  `python -m pytest -q` run reproduces from the package alone.
- `scripts/` -- `build_mpdik_package.py` (this builder, so the package is self-reproducing) and
  `scripts/windows/*.bat` (preflight, 600K training, validation evaluation x2, package export).
- `pyproject.toml`, `requirements.txt` -- unchanged from the live repo.
- `README.md` (original project README) and `README_MPDIK_KR810.md` (MPDIK-specific).
- `reports/SOURCE_AUDIT_BEFORE_MPDIK.md`, `MPDIK_IMPLEMENTATION_AUDIT.md`,
  `PAPER_COMPATIBILITY_NOTES.md`, `TEST_RESULTS_MPDIK.md`, and this file.
- `SOURCE_PACKAGE_MANIFEST.json` -- relative path, byte size, and SHA-256 for every file above,
  plus `method`/`method_version`/`observation_schema_version`/`action_semantics`/
  `reward_schema_version`/`git_commit`/`created_utc`.
- `SHA256SUMS.txt` -- flat `sha256  path` list, same file set as the manifest.
- `verify_source_package.py` -- standalone post-extraction verifier (new, updated for MPDIK; see
  `reports/TEST_RESULTS_MPDIK.md` §... run output recorded after extraction, below).

## Excluded (never in this ZIP)

Dataset NPZ/ZIP files, `.venv/`, `__pycache__/`, `.pytest_cache/`, `.git/`, trained-model
checkpoints (`results/`, `runs/`), `backups/`, `dist/` (the ZIP does not contain itself),
`evaluate_train/` (the local staging area this task worked from -- kaggle input zips, extracted
copies, scratch runs), `kaggle/`, `docs/` (unrelated in-flight `H8_SEED11_*` diagnostic reports),
and no secrets/credentials of any kind. Also excluded: `configs/evaluation/` and
`tests/test_kaggle_pipeline.py` -- both depend on in-flight work (a separate Dataset-v2 evaluation
harness, and `kaggle/create_kaggle_package.py`'s Kaggle-deployment tooling respectively) that is
out of scope for the MPDIK official programs package; neither is core `srpdik`/MPDIK
functionality and both were confirmed to be the *only* two exclusions needed to make
`python -m pytest -q` pass unmodified from a clean extraction (see §"Post-build verification
performed" below).

## Post-build verification performed

1. Extracted the ZIP into a clean temporary directory (not the working repo).
2. Ran `python verify_source_package.py` from the extraction root.
3. Ran `python -m srpdik.cli.train_mpdik --help`, `evaluate_mpdik --help`,
   `evaluate_mpdik_trajectory --help` from the extraction root to confirm the CLIs import and
   parse cleanly with no working-tree-relative assumptions.
4. Recomputed the ZIP's own SHA-256 and compared it against
   `dist/KR810_MPDIK_PPO_DLS_OFFICIAL_PROGRAMS_V1.zip.sha256`.

Exact output of each step is in `reports/TEST_RESULTS_MPDIK.md` §5 ("Post-package verification").
