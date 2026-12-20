import pytest

from pipeline.splitting import split


@pytest.mark.parametrize("group", ["episode", "speaker"])
def test_no_leakage(group):
    rows = [dict(id=i, episode=str(i//2), speaker=str(i%3)) for i in range(12)]
    result = split(rows, group)
    assert result == split(rows[::-1], group)
    train, evaluation = [{r[group] for r in result if r["split"] == name}
                         for name in ("train", "eval")]
    assert train and evaluation and train.isdisjoint(evaluation)


def test_single_group():
    assert split([dict(id=1, episode="one")])[0]["split"] == "train"
    with pytest.raises(ValueError):
        split([dict(id=1, speaker="")], "speaker")
