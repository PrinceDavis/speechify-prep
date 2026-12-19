"""8. Split unique groups before assigning individual clips."""
from .dataset import stable_id


def split(rows, group_by="episode", eval_fraction=0.2, seed=42):
    if group_by not in ("speaker", "episode") or not 0 < eval_fraction < 1:
        raise ValueError("Invalid split configuration")
    groups = {row[group_by] for row in rows}
    if any(not isinstance(g, str) or not g.strip() for g in groups):
        raise ValueError("Missing group identity")
    ordered = sorted(groups, key=lambda g: stable_id(seed, g))
    # A single group cannot populate both sets without leakage.
    n = min(len(groups)-1, max(1, round(len(groups)*eval_fraction)))
    evaluation = set(ordered[:max(0, n)])
    return [dict(row, split="eval" if row[group_by] in evaluation else "train")
            for row in sorted(rows, key=lambda r: r["id"])]
