import numpy as np
import pandas as pd
import pytest

from mouse_keypoints.data import ID_COLUMN, keypoint_columns, keypoint_names, make_splits
from mouse_keypoints.inference import per_video_table, summarize_errors


def test_summarize_errors_overall_and_per_keypoint():
    # 4 frames x 2 keypoints; keypoint "b" is unlabelled in the last frame (NaN)
    errors = np.array([[1.0, 4.0], [3.0, 8.0], [5.0, 12.0], [7.0, np.nan]])
    overall, per_kp = summarize_errors(errors, ["a", "b"], thresholds=(5.0,), rmse_resized=2.0)

    assert overall["n_frames"] == 4 and overall["n_points"] == 7
    assert overall["mean_px"] == pytest.approx(np.mean([1, 4, 3, 8, 5, 12, 7]))
    assert overall["pck@5px"] == pytest.approx(4 / 7)          # 1, 4, 3, 5 are within 5 px
    assert overall["rmse_resized_px"] == 2.0

    assert per_kp["keypoint"].tolist() == ["a", "b"]
    assert per_kp["mean_px"].tolist() == pytest.approx([4.0, 8.0])
    assert per_kp["n"].tolist() == [4, 3]                      # NaN is excluded from keypoint b
    assert per_kp["pck@5px"].tolist() == pytest.approx([3 / 4, 1 / 3])


def test_summarize_errors_all_nan_keypoint_does_not_crash():
    errors = np.array([[1.0, np.nan], [2.0, np.nan]])
    _, per_kp = summarize_errors(errors, ["a", "b"])
    assert np.isnan(per_kp.loc[1, "mean_px"]) and per_kp.loc[1, "n"] == 0


def test_per_video_table():
    errors = np.array([[1.0], [3.0], [10.0]])
    videos = pd.Series(["video1", "video1", "video2"])
    table = per_video_table(errors, videos, thresholds=(5.0,)).set_index("video")
    assert table.loc["video1", "mean_px"] == pytest.approx(2.0)
    assert table.loc["video2", "n_frames"] == 1
    assert table.loc["video2", "pck@5px"] == 0.0


def test_keypoint_columns_validates_interleaving():
    good = pd.DataFrame(columns=[ID_COLUMN, "eye_x", "eye_y", "nose_x", "nose_y"])
    assert keypoint_names(good) == ["eye", "nose"]
    bad = pd.DataFrame(columns=[ID_COLUMN, "eye_x", "nose_x", "eye_y", "nose_y"])
    with pytest.raises(ValueError):
        keypoint_columns(bad)


def test_make_splits_dispatch_and_unknown():
    ids = [f"{n}_video1" for n in range(1000)] + [f"{n}_video2" for n in range(1000)]
    labels = pd.DataFrame({ID_COLUMN: ids, "a_x": 1.0, "a_y": 1.0})
    train, val = make_splits(labels, "video", val_videos=("video2",))
    assert val[ID_COLUMN].str.endswith("video2").all()
    train, val = make_splits(labels, "blocks", 0.2, 100, seed=3)
    assert len(train) + len(val) == len(labels)
    with pytest.raises(ValueError):
        make_splits(labels, "nonsense")
