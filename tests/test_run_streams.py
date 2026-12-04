"""nbs-cli run: other streams (staged_baseline) and camera frames as files."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from nbs_agents.cli.config import CliConfig
from nbs_agents.cli.core import Beamline, CliError
from nbs_agents.cli.main import build_parser, run_command


class FakeArray:
    def __init__(self, value):
        self.value = np.asarray(value)

    def read(self):
        return self.value


class FakeStream:
    """A Tiled event stream: iterate its keys, read one key at a time."""

    def __init__(self, columns):
        self.columns = columns

    def __iter__(self):
        return iter(self.columns)

    def __getitem__(self, key):
        return FakeArray(self.columns[key])

    def read(self):
        """The whole stream, as an xarray Dataset gives it (``data_vars``, ``ds[key].values``)."""
        columns = self.columns

        class Dataset:
            data_vars = list(columns)

            def __getitem__(self, key):
                return type("Var", (), {"values": np.asarray(columns[key])})()

        return Dataset()


class FakeRun:
    def __init__(self, streams, start=None):
        self.metadata = {
            "start": {"uid": "abcdef12", "scan_id": 71, "plan_name": "nbs_count", "time": 1.0, **(start or {})},
            "stop": {"exit_status": "success", "time": 2.0},
        }
        self.streams = streams

    def __contains__(self, key):
        return key in self.streams

    def __iter__(self):
        return iter(self.streams)

    def __getitem__(self, key):
        return self.streams[key]


def bar_frames():
    frames = np.full((2, 6, 8), 50, dtype=np.uint16)
    frames[0, 2:4, 3:5] = 1000
    frames[1, 2:4, 3:5] = 65535  # saturated end frame
    return frames


def make_run():
    staged = FakeStream({
        "time": [1.0, 2.0],
        "seq_num": [1, 2],
        "bar_cam_stats1_total": [10.0, 20.0],
        "staged_baseline_status": ["ok", "ok"],
        "ts_bar_cam_stats1_total": [1.0, 2.0],
        "bar_cam_image": bar_frames(),
    })
    return FakeRun({"primary": FakeStream({"i0": [1.0, 2.0]}), "staged_baseline": staged},
                   start={"staged_baseline": {"devices": ["bar_cam"], "skipped": {}}})


@pytest.fixture
def bl():
    return Beamline(CliConfig())


def test_stream_data_reads_any_stream(bl):
    data = bl.stream_data(make_run(), "staged_baseline")
    assert set(data) == {"time", "bar_cam_stats1_total", "staged_baseline_status", "bar_cam_image"}
    assert data["bar_cam_image"].shape == (2, 6, 8)


def test_missing_stream_names_the_others(bl):
    with pytest.raises(CliError, match="staged_baseline_end.*primary.*staged_baseline"):
        bl.stream_data(make_run(), "staged_baseline_end")


def test_summary_lists_streams_and_staged_baseline(bl):
    bl.run_baseline = lambda run: {}
    bl.run_data = lambda run: {"i0": np.array([1.0, 2.0])}
    out = bl.run_summary(make_run())
    assert out["streams"] == ["primary", "staged_baseline"]
    assert out["staged_baseline"] == {"devices": ["bar_cam"], "skipped": {}}


def test_save_images_writes_png_and_npy(bl, tmp_path):
    out = bl.save_images(make_run(), "staged_baseline", tmp_path / "frames")
    assert out["stream"] == "staged_baseline"
    frames = out["frames"]
    assert [(f["key"], f["frame"], f["label"]) for f in frames] == [
        ("bar_cam_image", 0, "start"), ("bar_cam_image", 1, "end")]
    for f in frames:
        assert Path(f["png"]).is_file() and Path(f["png"]).read_bytes()[:4] == b"\x89PNG"
    assert frames[0]["saturated_fraction"] == 0 and frames[1]["saturated_fraction"] > 0
    assert frames[0]["max"] == 1000
    (npy,) = out["arrays"]
    assert np.load(npy["file"]).shape == (2, 6, 8)


def test_end_stream_frames_are_labelled_end(bl, tmp_path):
    run = make_run()
    run.streams["staged_baseline_end"] = FakeStream({"bar_cam_image": bar_frames()[1:]})
    out = bl.save_images(run, "staged_baseline_end", tmp_path)
    assert [f["label"] for f in out["frames"]] == ["end"]


def test_primary_frames_are_labelled_by_point(bl, tmp_path):
    run = FakeRun({"primary": FakeStream({"fs1_cam_image": bar_frames(), "i0": [1.0, 2.0]})})
    out = bl.save_images(run, "primary", tmp_path)
    assert [f["label"] for f in out["frames"]] == ["point0", "point1"]


def test_no_images_is_an_error(bl, tmp_path):
    with pytest.raises(CliError, match="no camera images"):
        bl.save_images(make_run(), "primary", tmp_path)


class CliRun:
    def __init__(self, tmp_path):
        self.run = make_run()
        self.bl = Beamline(CliConfig())
        self.bl.run_baseline = lambda run: {}
        self.bl.run_data = lambda run: {"i0": np.array([1.0, 2.0])}

    def __call__(self, *argv):
        from unittest.mock import patch

        with patch("nbs_agents.cli.main.get_run", return_value=self.run), \
                patch("nbs_agents.cli.main.run_in_catalog", side_effect=lambda bl, c, cat: (bl, None)):
            return run_command(self.bl, build_parser().parse_args(["run", "71", *argv]))


@pytest.fixture
def cli(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return CliRun(tmp_path)


def test_cli_stream_data_prints_image_shape(cli):
    out = cli("--stream", "staged_baseline", "--data")
    assert out["stream"] == "staged_baseline"
    assert out["data"]["bar_cam_image"]["shape"] == [2, 6, 8]
    assert out["data"]["bar_cam_stats1_total"].tolist() == [10.0, 20.0]


def test_cli_stream_save_keeps_images(cli, tmp_path):
    out = cli("--stream", "staged_baseline", "--save", "sb.json")
    saved = json.loads(Path(out["saved"]).read_text())
    assert np.asarray(saved["data"]["bar_cam_image"]).shape == (2, 6, 8)


def test_cli_images_inside_the_folder(cli, tmp_path):
    out = cli("--stream", "staged_baseline", "--images", "frames")
    pngs = [f["png"] for f in out["images"]["frames"]]
    assert all(Path(p).parent == tmp_path.resolve() / "frames" for p in pngs)
    with pytest.raises(CliError):
        cli("--stream", "staged_baseline", "--images", "../outside")
