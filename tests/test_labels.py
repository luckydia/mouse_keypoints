import pandas as pd
import pytest

from mouse_keypoints.data import (
    ID_COLUMN,
    build_labels,
    filter_by_likelihood,
    load_dlc_csv,
    split_coords_and_likelihood,
    tag_video,
)


@pytest.fixture
def dlc_csv(tmp_path):
    rows = [
        ["scorer", "m", "m", "m", "m", "m", "m"],
        ["bodyparts", "nose", "nose", "nose", "ear", "ear", "ear"],
        ["coords", "x", "y", "likelihood", "x", "y", "likelihood"],
        ["0", "10", "20", "0.95", "30", "40", "0.2"],
        ["1", "11", "21", "0.50", "31", "41", "0.9"],
    ]
    path = tmp_path / "dlc.csv"
    pd.DataFrame(rows).to_csv(path, header=False, index=False)
    return path


def test_load_and_split(dlc_csv):
    raw = load_dlc_csv(dlc_csv)
    coords, likelihood = split_coords_and_likelihood(raw)
    assert list(coords.columns) == [ID_COLUMN, "nose_x", "nose_y", "ear_x", "ear_y"]
    assert list(likelihood.columns) == [ID_COLUMN, "nose_likelihood", "ear_likelihood"]
    assert coords["nose_x"].tolist() == [10.0, 11.0]


def test_filter_tag_build(dlc_csv):
    raw = load_dlc_csv(dlc_csv)
    coords, likelihood = split_coords_and_likelihood(raw)
    kept = filter_by_likelihood(coords, likelihood, "nose", threshold=0.79)
    assert kept[ID_COLUMN].tolist() == [0]
    tagged = tag_video(kept, "video1")
    assert tagged[ID_COLUMN].tolist() == ["0_video1"]
    assert len(build_labels([tagged, tagged])) == 2


def test_filter_unknown_bodypart(dlc_csv):
    coords, likelihood = split_coords_and_likelihood(load_dlc_csv(dlc_csv))
    with pytest.raises(KeyError):
        filter_by_likelihood(coords, likelihood, "tail")
