import pandas as pd
import pytest

from mouse_keypoints.data import (
    ID_COLUMN,
    build_frame_index,
    split_by_blocks,
    split_by_video,
)


@pytest.fixture
def labels():
    ids = [f"{n}_video1" for n in range(0, 2000, 2)] + [f"{n}_video2" for n in range(1000)]
    return pd.DataFrame({ID_COLUMN: ids, "nose_x": 1.0, "nose_y": 2.0})


def _blocks(df, size):
    parts = df[ID_COLUMN].str.rsplit("_", n=1, expand=True)
    return set(parts[1] + "_" + (parts[0].astype(int) // size).astype(str))


def test_split_by_video(labels):
    train, val = split_by_video(labels, ["video2"])
    assert val[ID_COLUMN].str.endswith("video2").all()
    assert train[ID_COLUMN].str.endswith("video1").all()
    assert len(train) + len(val) == len(labels)


def test_split_by_video_unknown(labels):
    with pytest.raises(ValueError):
        split_by_video(labels, ["video9"])


def test_split_by_blocks_keeps_blocks_whole(labels):
    train, val = split_by_blocks(labels, val_fraction=0.2, block_size=100)
    assert len(train) + len(val) == len(labels)
    assert not set(train[ID_COLUMN]) & set(val[ID_COLUMN])
    assert not _blocks(train, 100) & _blocks(val, 100)   # no block is shared
    assert 0 < len(val) < len(labels)


def test_split_by_blocks_deterministic(labels):
    a = split_by_blocks(labels, block_size=100, seed=1)[1][ID_COLUMN].tolist()
    b = split_by_blocks(labels, block_size=100, seed=1)[1][ID_COLUMN].tolist()
    assert a == b


def test_build_frame_index_and_missing(labels, tmp_path):
    small = labels.iloc[:3]
    folder = tmp_path / "video1"
    folder.mkdir()
    for n in (0, 2, 4):
        (folder / f"{n}.jpg").write_bytes(b"x")
    paths, keypoints = build_frame_index(small, tmp_path)
    assert [p.split("/")[-1].split("\\")[-1] for p in paths] == ["0.jpg", "2.jpg", "4.jpg"]
    assert keypoints.shape == (3, 2)

    (folder / "2.jpg").unlink()
    with pytest.raises(FileNotFoundError):
        build_frame_index(small, tmp_path)


def test_fkdataset_scales_keypoints_and_returns_meta(tmp_path):
    import cv2
    import numpy as np
    from mouse_keypoints.data import FKDataset

    (tmp_path / "video1").mkdir()
    frame = np.zeros((200, 400, 3), np.uint8)
    frame[:, :, 2] = 255                                   # red in BGR
    cv2.imwrite(str(tmp_path / "video1" / "5.jpg"), frame)
    labels = pd.DataFrame({ID_COLUMN: ["5_video1"], "a_x": [200.0], "a_y": [100.0],
                           "b_x": [np.nan], "b_y": [np.nan], "c_x": [900.0], "c_y": [10.0]})
    paths, keypoints = build_frame_index(labels, tmp_path)

    dataset = FKDataset(paths, keypoints, 96, transform_image=lambda im: im, return_meta=True)
    image, kp, meta = dataset[0]
    assert abs(int(image[0, 0, 0]) - 255) <= 2 and image[0, 0, 2] <= 2   # BGR -> RGB
    assert list(kp[:2]) == pytest.approx([48, 48])                       # 200/400*96, 100/200*96
    assert list(kp[2:4]) == [-1, -1]                                     # NaN -> -1
    assert kp[4] == -1 and kp[5] == pytest.approx(4.8)                   # out-of-range x invalidated alone
    assert list(meta) == [400, 200]                                      # original (w, h)
