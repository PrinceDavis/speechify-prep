import pytest

from pipeline.config import SplitConfig
from pipeline.splitting import assign_dataset_splits, calculate_evaluation_group_count


@pytest.mark.parametrize("group_by", ["episode", "speaker"])
def test_group_isolation_and_stable_manifest_order(group_by, clip_record_factory):
    clips = [
        clip_record_factory(str(i), episode=str(i // 2), speaker=str(i % 3), digest=str(i))
        for i in range(12)
    ]
    config = SplitConfig(group_by=group_by)
    records = assign_dataset_splits(clips, config)
    assert records == assign_dataset_splits(clips[::-1], config)
    assert [record["id"] for record in records] == sorted(clip["id"] for clip in clips)
    assert all("split" not in clip for clip in clips)
    training = {record[group_by] for record in records if record["split"] == "train"}
    evaluation = {record[group_by] for record in records if record["split"] == "eval"}
    assert training and evaluation and training.isdisjoint(evaluation)


def test_seed_selects_whole_groups_not_individual_clips(clip_record_factory):
    clips = [
        clip_record_factory(str(index), episode=episode, digest=str(index))
        for index, episode in enumerate(["ep1", "ep1", "ep1", "ep2", "ep3", "ep4", "ep5"])
    ]
    default = assign_dataset_splits(clips)
    custom = assign_dataset_splits(clips, SplitConfig(seed=17))
    assert [clip["episode"] for clip in default if clip["split"] == "eval"] == ["ep1"] * 3
    assert [clip["episode"] for clip in custom if clip["split"] == "eval"] == ["ep3"]


@pytest.mark.parametrize("group_count,fraction,expected_count", [
    (0, 0.2, 0), (1, 0.2, 0), (2, 0.2, 1), (8, 0.2, 2), (5, 0.5, 2), (3, 0.9, 2),
])
def test_evaluation_group_count(group_count, fraction, expected_count):
    assert calculate_evaluation_group_count(group_count, fraction) == expected_count


def test_empty_and_single_group(clip_record_factory):
    assert assign_dataset_splits([]) == []
    clips = [clip_record_factory("1"), clip_record_factory("2")]
    assert [record["split"] for record in assign_dataset_splits(clips)] == ["train", "train"]


@pytest.mark.parametrize("speaker", ["", "  "])
def test_missing_group_identity(speaker, clip_record_factory):
    clips = [clip_record_factory("1", speaker=speaker)]
    with pytest.raises(ValueError, match="Missing group identity"):
        assign_dataset_splits(clips, SplitConfig(group_by="speaker"))


@pytest.mark.parametrize("fraction", [0, 1, -0.5, 1.5, float("nan")])
def test_invalid_evaluation_fraction(fraction):
    with pytest.raises(ValueError, match="evaluation_fraction"):
        SplitConfig(evaluation_fraction=fraction)
