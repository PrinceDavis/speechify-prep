"""8. Keep each episode or speaker entirely in training or evaluation."""

from .config import DEFAULT_SPLIT_CONFIG, GroupBy, SplitConfig
from .records import ClipRecord, ManifestRecord
from .utils.identity import stable_id


def assign_dataset_splits(
    clips: list[ClipRecord], config: SplitConfig = DEFAULT_SPLIT_CONFIG
) -> list[ManifestRecord]:
    """Choose evaluation groups and return the manifest in stable clip ID order."""
    group_ids = collect_group_ids(clips, config.group_by)
    evaluation_group_count = calculate_evaluation_group_count(
        len(group_ids), config.evaluation_fraction
    )
    evaluation_group_ids = select_evaluation_groups(group_ids, evaluation_group_count, config.seed)
    return build_manifest_records(clips, config.group_by, evaluation_group_ids)


def collect_group_ids(clips: list[ClipRecord], group_by: GroupBy) -> set[str]:
    group_ids: set[str] = set()
    for clip in clips:
        group_id = clip[group_by]
        if not isinstance(group_id, str) or not group_id.strip():
            raise ValueError("Missing group identity")
        group_ids.add(group_id)
    return group_ids


def calculate_evaluation_group_count(group_count: int, evaluation_fraction: float) -> int:
    # A single group stays in training: splitting it would leak data into evaluation.
    if group_count < 2:
        return 0

    desired_count = round(group_count * evaluation_fraction)
    # Reserve at least one group for each split.
    return min(group_count - 1, max(1, desired_count))


def select_evaluation_groups(
    group_ids: set[str], evaluation_group_count: int, seed: int
) -> set[str]:
    """Use a seeded ordering independent of the order episodes arrived in."""
    ordered_group_ids = sorted(group_ids, key=lambda group_id: stable_id(seed, group_id))
    return set(ordered_group_ids[:evaluation_group_count])


def build_manifest_records(
    clips: list[ClipRecord], group_by: GroupBy, evaluation_group_ids: set[str]
) -> list[ManifestRecord]:
    manifest_records: list[ManifestRecord] = []
    for clip in sorted(clips, key=lambda clip: clip["id"]):
        group_id = clip[group_by]
        dataset_split = "eval" if group_id in evaluation_group_ids else "train"
        manifest_records.append(ManifestRecord(**clip, split=dataset_split))
    return manifest_records
