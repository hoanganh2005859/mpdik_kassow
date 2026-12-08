======================================================================
DATASET V5 IS ALREADY BUNDLED HERE
kr810_mpdik_v4 / data_trajectory
======================================================================

This package ships Dataset V5 already extracted and validated at:

    kr810_mpdik_v4/data_trajectory/KR810_Frozen630_MPDIK_Dataset_v5.0.0/
        frozen_trials_630.npz
        MANIFEST.json
        CHECKSUMS.sha256
        README.md
        audit/source_mapping.csv

You do not need to download or copy anything to train with the default
command:

    python train_mpdik.py --output "...\KR810_MPDIK_V4_TRAINING"

The dataset path is resolved from the package root, not from the
current working directory, so this works from any directory.

If you want to point at a different copy of Dataset V5 (another
drive, a Kaggle input directory), pass it explicitly:

    python train_mpdik.py --dataset-path "<...>\KR810_Frozen630_MPDIK_Dataset_v5.0.0"

--dataset-path accepts either the dataset directory or the
frozen_trials_630.npz file itself. A .zip archive is not accepted --
extract it first.


DO NOT RENAME frozen_trials_630.npz
----------------------------------------------------------------------

The filename is part of the contract. The loader looks for exactly
"frozen_trials_630.npz" and will not accept a renamed, re-compressed,
re-saved or "similar looking" file.


DO NOT MODIFY THE DATA
----------------------------------------------------------------------

Do not edit, resample, re-interpolate, re-normalize or re-order
anything inside the dataset:

    - do not touch the quaternions (they are wxyz and are used exactly
      as stored -- they are never re-normalized or sign-flipped);
    - do not touch q_initial;
    - do not touch trial_index;
    - do not change the waypoint order inside a trial;
    - do not generate new target poses or new trajectories.

The loader validates all of this on every run (630 x 200 shapes,
dtypes, finiteness, trial_index == 0..629, quaternion norm error
<= 1e-8) and refuses to start training if anything drifted.


WHAT THIS DATASET IS
----------------------------------------------------------------------

KR810_Frozen630_MPDIK_Dataset_v5.0.0 is a fixed training and
evaluation task set (630 trial-runs x 200 waypoints, 210 unique source
trajectories x 3 start variants) used for controlled training and for
comparing the DLS-only baseline against MPDIK. It is not held-out,
not unseen, and not a generalization test.
======================================================================
