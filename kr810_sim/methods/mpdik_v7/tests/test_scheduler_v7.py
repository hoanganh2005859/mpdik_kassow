"""Scheduler tests (V7 spec section 13, Test 31) -- unchanged deterministic-partition logic from
V6 (and V1-V5 before it). V7 is a reward-only revision; the scheduler module is untouched.
"""

from kr810_mpdik.deterministic_trial_scheduler import (
    DeterministicTrialScheduler,
    build_partitions,
    make_scheduler,
)


def test_four_partitions_do_not_overlap():
    partitions = build_partitions(630, 4)
    assert len(partitions) == 4
    seen = set()
    for partition in partitions:
        overlap = seen.intersection(partition)
        assert not overlap, f"trial(s) {overlap} appear in more than one partition"
        seen.update(partition)


def test_partitions_union_covers_0_to_629():
    partitions = build_partitions(630, 4)
    covered = sorted(t for partition in partitions for t in partition)
    assert covered == list(range(630))


def test_partition_sizes_are_158_158_157_157():
    partitions = build_partitions(630, 4)
    assert [len(p) for p in partitions] == [158, 158, 157, 157]
    assert partitions[0][:3] == [0, 4, 8]
    assert partitions[1][:3] == [1, 5, 9]
    assert partitions[2][:3] == [2, 6, 10]
    assert partitions[3][:3] == [3, 7, 11]


def test_state_resume_continues_the_same_walk():
    scheduler = DeterministicTrialScheduler(num_trials=630, n_envs=4)
    _ = [scheduler.next_trial(0) for _ in range(10)]
    state = scheduler.state()

    resumed = make_scheduler(num_trials=630, n_envs=4, resume_state=state)
    issued_after_original = [scheduler.next_trial(0) for _ in range(5)]
    issued_after_resumed = [resumed.next_trial(0) for _ in range(5)]
    assert issued_after_original == issued_after_resumed


def test_seed_plays_no_part_in_trial_selection():
    import inspect

    signature = inspect.signature(DeterministicTrialScheduler.__init__)
    assert "seed" not in signature.parameters

    a = DeterministicTrialScheduler(num_trials=630, n_envs=4)
    b = DeterministicTrialScheduler(num_trials=630, n_envs=4)
    assert [a.next_trial(0) for _ in range(20)] == [b.next_trial(0) for _ in range(20)]
