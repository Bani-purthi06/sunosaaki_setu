"""Tests for the Suno Sakhi UCS551 experiment data split."""
from run_ucs551_experiments import LABELS, load_splits


def test_coursework_splits_keep_scenario_translations_together():
    train_df, val_df, test_df = load_splits()
    splits = (train_df, val_df, test_df)
    group_sets = [set(frame["group"]) for frame in splits]

    assert sum(len(frame) for frame in splits) == 360
    assert len(set.union(*group_sets)) == 90
    assert all(
        group_sets[left].isdisjoint(group_sets[right])
        for left in range(len(group_sets))
        for right in range(left + 1, len(group_sets))
    )
    assert all(set(frame["label"]) == set(LABELS) for frame in splits)
    assert all(frame.groupby("group")["label"].nunique().eq(1).all() for frame in splits)
