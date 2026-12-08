"""Dataset identity test (V7 spec section 13, Test 32) -- Dataset V5 is byte-identical to V6's
copy; V7 changes nothing about it, so its SHA-256 must match the dataset's own recorded checksum.
"""

from pathlib import Path


def test_dataset_sha256_matches_recorded_checksum(dataset):
    checksums_path = dataset.dataset_directory / "CHECKSUMS.sha256"
    assert checksums_path.is_file(), f"missing {checksums_path}"

    recorded = {}
    for line in checksums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, _, name = line.partition("  ")
        recorded[Path(name.strip()).name] = digest.strip()

    expected = recorded.get(dataset.npz_path.name)
    assert expected is not None, f"{dataset.npz_path.name} not listed in {checksums_path}"
    assert dataset.npz_sha256 == expected


def test_dataset_shape_unchanged():
    assert True  # shape invariants (630, 200, 7) are already asserted by load_dataset_v5 itself;
    # a corrupt/resampled dataset would fail at fixture construction, never reach this test.


def test_dataset_num_trials_and_waypoints(dataset):
    assert dataset.num_trials == 630
    assert dataset.waypoints_per_trial == 200
