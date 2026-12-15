import logging
import sys
import types

from mouse_keypoints.utils import ExperimentTracker, get_logger, setup_logging


def test_setup_logging_is_idempotent_and_writes_file(tmp_path):
    log_file = tmp_path / "run.log"
    setup_logging("INFO", log_file)
    setup_logging("INFO", log_file)
    root = logging.getLogger("mouse_keypoints")
    assert len(root.handlers) == 2  # console + file, no duplicates
    get_logger("mouse_keypoints.test").info("hello")
    for h in root.handlers:
        h.flush()
    assert "hello" in log_file.read_text()


def test_tracker_disabled_is_noop():
    t = ExperimentTracker(enabled=False)
    t.log_metrics({"a": 1}, step=0)
    t.set_summary(best=1)
    t.finish()
    assert not t.enabled


def test_tracker_missing_wandb_falls_back(monkeypatch):
    monkeypatch.setitem(sys.modules, "wandb", None)  # forces ImportError
    t = ExperimentTracker(enabled=True)
    assert not t.enabled
    t.log_metrics({"a": 1})  # must not raise


def test_tracker_logs_to_wandb(monkeypatch):
    calls = []

    class Run:
        id, name, url = "abc", "run", "http://x"
        summary = {}
        def finish(self): calls.append("finish")
        def log_artifact(self, *a, **k): calls.append("artifact")

    fake = types.SimpleNamespace(
        init=lambda **k: Run(),
        log=lambda m, step=None: calls.append(("log", m, step)),
        Artifact=lambda **k: types.SimpleNamespace(add_file=lambda p: None),
        watch=lambda *a, **k: None,
    )
    monkeypatch.setitem(sys.modules, "wandb", fake)
    with ExperimentTracker(enabled=True, config={"lr": 1}) as t:
        assert t.enabled
        t.log_metrics({"val/rmse": 0.5}, step=3)
    assert ("log", {"val/rmse": 0.5}, 3) in calls
    assert "finish" in calls


def test_tracker_logs_images_and_tables(monkeypatch):
    calls = []

    class Run:
        id, name, url = "abc", "run", "http://x"
        summary = {}
        def finish(self): pass

    fake = types.SimpleNamespace(
        init=lambda **k: Run(),
        log=lambda payload, step=None: calls.append((payload, step)),
        Image=lambda path, caption=None: ("image", path, caption),
        Table=lambda dataframe=None: ("table", dataframe),
    )
    monkeypatch.setitem(sys.modules, "wandb", fake)
    with ExperimentTracker(enabled=True) as t:
        t.log_image("val/predictions", "a.png", step=2, caption="epoch 2")
        t.log_table("eval/per_keypoint", "DF")
    assert ({"val/predictions": ("image", "a.png", "epoch 2")}, 2) in calls
    assert ({"eval/per_keypoint": ("table", "DF")}, None) in calls


def test_tracker_image_and_table_are_noops_when_disabled():
    t = ExperimentTracker(enabled=False)
    t.log_image("k", "a.png")
    t.log_table("k", None)
