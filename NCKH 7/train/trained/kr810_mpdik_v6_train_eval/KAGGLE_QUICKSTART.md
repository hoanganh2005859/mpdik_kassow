# Kaggle quickstart -- kr810_mpdik_v6 training-ready distribution

The package contains Dataset V5, so Kaggle needs only one input: this package's ZIP (or the
Kaggle-auto-extracted directory it produces). The default device is CPU (`DEVICE = "cpu"`,
accelerator `None`) and the fixed internal reproducibility seed is 11. No GPU is required and
`DummyVecEnv` is used throughout -- unchanged from V1-V5.

V6 keeps V5's DLS-first, PPO-rescue-only-on-failure step semantics, but changes the observation
schema (28-D -> **20-D**, dropping the previous-action and attempt-progress rescue-context
fields) and the reward (V5's rescue-only reward -> the **V3 / paper `TCR + TPR`** formula). See
`ALGORITHM_V6.md`, `OBSERVATION_20D.md` and `MIGRATION_V5_TO_V6.md` before comparing results
against a V5 run.

All commands below are plain Linux/Kaggle shell or Python -- no Windows `^` line continuation and
no invalid f-string-inside-magic syntax anywhere in this file.

## 1. Find and extract the package (no hard-coded single input path)

Kaggle input mount points vary per notebook (dataset name, version suffix, etc.), so this searches
`/kaggle/input` by glob **pattern**, not by one exact hard-coded name, and fails loudly instead of
silently picking a wrong match when the search is ambiguous:

```python
from pathlib import Path
import zipfile

def find_one(root: Path, pattern: str) -> Path:
    matches = sorted(set(root.rglob(pattern)))
    if len(matches) == 0:
        raise FileNotFoundError(f"no match for {pattern!r} under {root} -- attach the package as a Kaggle input")
    if len(matches) > 1:
        raise RuntimeError(f"ambiguous: {len(matches)} matches for {pattern!r} under {root}: {matches}")
    return matches[0]

kaggle_input = Path('/kaggle/input')
zip_candidates = sorted(kaggle_input.rglob('kr810_mpdik_v6*.zip'))
if len(zip_candidates) == 1:
    with zipfile.ZipFile(zip_candidates[0]) as zf:
        zf.extractall('/kaggle/working')
    PACKAGE_ROOT = find_one(Path('/kaggle/working'), 'kr810_mpdik_v6*')
elif len(zip_candidates) == 0:
    # Kaggle already auto-extracted the package input as a directory.
    PACKAGE_ROOT = find_one(kaggle_input, 'kr810_mpdik_v6*')
else:
    raise RuntimeError(f"ambiguous: {len(zip_candidates)} zip matches under {kaggle_input}: {zip_candidates}")

DATASET_PATH = PACKAGE_ROOT / 'data_trajectory/KR810_Frozen630_MPDIK_Dataset_v5.0.0'
assert (DATASET_PATH / 'frozen_trials_630.npz').is_file()
print("PACKAGE_ROOT =", PACKAGE_ROOT)
```

## 2. Install the declared dependencies

```python
!pip install -q -r "{PACKAGE_ROOT}/requirements.txt"
```

(Substitute the real path if your notebook cell does not support `{}` interpolation in shell
magics -- e.g. `requirements_path = str(PACKAGE_ROOT / 'requirements.txt')` then
`!pip install -q -r "$requirements_path"`.)

## 3. Verify before training

```python
import sys
sys.path.insert(0, str(PACKAGE_ROOT))

# checksum verification
import hashlib
checksums = (DATASET_PATH / 'CHECKSUMS.sha256').read_text().splitlines()
for line in checksums:
    digest, _, relpath = line.strip().partition('  ')
    if not relpath:
        continue
    actual = hashlib.sha256((DATASET_PATH / relpath).read_bytes()).hexdigest()
    assert actual == digest, f"checksum mismatch: {relpath}"
print("Dataset V5 checksums OK")

# observation/action dimension check
from srpdik.mpdik_constants import OBSERVATION_DIM, ACTION_DIM, MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT
assert OBSERVATION_DIM == 20 and ACTION_DIM == 7 and MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT == 1000
print("observation_dim=20, action_dim=7, max_ppo_attempts_per_failed_waypoint=1000 confirmed")
```

Then run the mandatory preflight and the sequential DLS baseline census (PPO disabled) shipped in
`scripts/`:

```python
import subprocess

subprocess.run(["python", str(PACKAGE_ROOT / "scripts/preflight_v6.py")], check=True)
subprocess.run(
    ["python", str(PACKAGE_ROOT / "scripts/sequential_dls_baseline_census.py"), "--smoke"],
    check=True,
)
```

If the preflight or the sequential baseline census reports a failure, **stop** and audit the
DLS/config/target-conversion path before trusting any PPO result -- do not proceed to training.

## 4. Train, select, evaluate, and export a forward-only actor

Run the CLIs directly, in order (subprocess is used instead of shell `!` magics so multi-argument
commands never rely on line-continuation syntax at all):

```python
import subprocess

def run(args):
    subprocess.run([str(a) for a in args], check=True)

training_output = "/kaggle/working/KR810_MPDIK_V6_TRAINING"

run(["python", PACKAGE_ROOT / "train_mpdik.py", "--output", training_output, "--smoke"])
run(["python", PACKAGE_ROOT / "select_best_mpdik.py",
     "--training-output", training_output, "--smoke"])
run(["python", PACKAGE_ROOT / "scripts/export_frozen_actor.py",
     "--model", f"{training_output}/models/smoke_model/smoke_model.zip",
     "--output-dir", f"{training_output}/models/smoke_model"])
run(["python", PACKAGE_ROOT / "evaluate_mpdik.py",
     "--checkpoint", f"{training_output}/models/smoke_model/smoke_model.zip",
     "--output", f"{training_output}/smoke_model_evaluation", "--smoke"])
run(["python", PACKAGE_ROOT / "evaluate_frozen_actor.py",
     "--model-dir", f"{training_output}/models/smoke_model",
     "--dataset-path", str(DATASET_PATH),
     "--output-dir", f"{training_output}/smoke_frozen_actor_evaluation", "--smoke"])
```

then, for the full (non-smoke) run:

1. package/checksum verification (as above);
2. Dataset V5 verification;
3. observation dimension check (20-D);
4. `scripts/preflight_v6.py` (baseline success + baseline failure -> PPO rescue, reward
   breakdown, exact-timeout test double, 200x7 shape check, literal `max_ppo_attempts == 1000`);
5. `scripts/sequential_dls_baseline_census.py` (full 630x200 sequential baseline, PPO disabled);
6. smoke train (short timestep budget, 4 environments) -- pipeline check only, never an official
   result;
7. smoke model selection + smoke artifact packaging (never `best_model.zip`/`official_best_model.json`);
8. smoke evaluation (SB3 deterministic and forward-only TorchScript, parity checked);
9. full training (400000 requested timesteps, actual 401408) -- **long-running, run explicitly**,
   without the `--smoke` flag;
10. full checkpoint evaluation across all periodic checkpoints and official best-model selection
    (`select_best_mpdik.py` without `--smoke`, ranked over the full 630x200 dataset only);
11. forward-only actor export (`scripts/export_frozen_actor.py`) from the official best checkpoint,
    100-observation forward-parity check, and `models/best_model/inference_bundle.zip` packaging;
12. full best-model evaluation, both the SB3 evaluator and `evaluate_frozen_actor.py`;
13. report export (`waypoint_results_126000.csv`, `trajectory_summary_630.csv`,
    `trajectory_joint_solutions_630x200x7.npz`, ...);
14. final results ZIP.

Each stage can be rerun independently; nothing here silently skips a stage or reports PASS for a
stage that did not run. A run started with `--smoke` can never produce
`models/best_model/best_model.zip` or `official_best_model.json` -- every entry point that accepts
a subset flag (`--trials`/`--waypoints`/`--max-trials`/`--max-waypoints`) enforces this at runtime.

A runnable version of this notebook is `KR810_MPDIK_V6_20D_TRAIN_EVAL_KAGGLE.ipynb` in this
package.
