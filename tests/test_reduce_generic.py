"""
nbs-reduce for runs that are not spectra, against an in-process Tiled server:
a count, a count with a camera and the beam blocked, a mirror pitch scan with
a plateau, a maximizer's fly scan and a snaking 2-D grid scan.
"""

import json
import time

import numpy as np
import pytest

from nbs_agents.reduce import cli
from nbs_agents.reduce.plot import grid_image
from nbs_agents.reduce.runs import Run

pytest.importorskip("tiled.server")
pytest.importorskip("bluesky_tiled_plugins")

API_KEY = "0123456789abcdef0123456789abcdef"
PITCH = np.linspace(-0.3, 0.3, 25)
GRATING = np.linspace(1.2, 1.6, 41)


def plateau(x, half=0.1, edge=0.15, height=120.0):
    return np.clip(height * (1 - (np.abs(x) - half).clip(0) / edge), 0, None)


def write_run(writer, scan_id, plan, columns, motors=(), dims=(), hint=None, extra=None, image=None):
    """
    One run: ``columns`` maps a key to its values per point; ``motors`` the
    scanned devices and ``dims`` their hinted axis keys (none for a count).
    ``image`` names a camera whose 4x4 frames go in as ``<image>_image``.
    """
    from event_model import compose_run

    hint = list(columns) if hint is None else hint
    n = len(next(iter(columns.values())))
    md = {"plan_name": plan, "scan_id": scan_id, "num_points": n, "motors": list(motors),
          "detectors": [k for k in columns if k not in dims] + ([image] if image else []),
          "hints": {"dimensions": [[[d], "primary"] for d in dims] or [[["time"], "primary"]]},
          "plot_hints": {"primary": ["sc"], "normalization": ["i0"], "reference": ["ref"]}} | (extra or {})
    bundle = compose_run(metadata=md)
    writer("start", bundle.start_doc)
    data_keys = {k: {"dtype": "number", "shape": [], "source": "sim", "object_name": k.split("_stats")[0] if "_stats" in k else k}
                 for k in columns}
    if image:
        data_keys[f"{image}_image"] = {"dtype": "array", "shape": [4, 4], "source": "sim", "object_name": image}
    desc = bundle.compose_descriptor(
        name="primary", data_keys=data_keys, object_keys={k: [k] for k in data_keys},
        hints={k: {"fields": [k]} for k in hint},
    )
    writer("descriptor", desc.descriptor_doc)
    t0 = time.time()
    for i in range(n):
        values = {k: float(v[i]) for k, v in columns.items()}
        if image:
            values[f"{image}_image"] = np.full((4, 4), float(i))
        writer("event", desc.compose_event(data=values, timestamps={k: t0 + i for k in values}))
    writer("stop", bundle.compose_stop())
    return bundle.start_doc["uid"]


@pytest.fixture(scope="module")
def tiled_runs(tmp_path_factory):
    from bluesky_tiled_plugins import TiledWriter
    from tiled.client import from_uri
    from tiled.server import SimpleTiledServer

    server = SimpleTiledServer(directory=tmp_path_factory.mktemp("tiled"), api_key=API_KEY)
    uri = server.uri.split("?")[0]
    writer = TiledWriter(from_uri(uri, api_key=API_KEY))
    rng = np.random.default_rng(2)
    uids = {}
    uids["count"] = write_run(writer, 1, "nbs_count",
                              {"i0": [114.0, 114.4, 112.8], "sc": [126.1, 126.8, 126.3], "ref": [0.0, 0.006, -0.004]})
    cam = {"i0": [0.0, 0.0], "sc": [0.0, 0.0], "ref": [0.01, -0.02],
           "fs1_cam_stats1_total": [2.40e8, 2.41e8], "fs1_cam_stats1_centroid_x": [317.2, 317.2],
           "fs1_cam_stats1_centroid_y": [238.9, 238.9], "fs1_cam_stats1_sigma_x": [87.9, 87.9]}
    uids["camera"] = write_run(writer, 2, "nbs_count", cam,
                               hint=["i0", "sc", "ref", "fs1_cam_stats1_total", "fs1_cam_stats1_centroid_x",
                                     "fs1_cam_stats1_centroid_y"])
    i0 = plateau(PITCH)
    uids["mirror"] = write_run(writer, 3, "nbs_rel_scan",
                               {"mir1_pitch_readback": PITCH, "mir1_pitch_setpoint": PITCH, "i0": i0,
                                "sc": 1.12 * i0, "ref": 0.01 * rng.standard_normal(PITCH.size)},
                               motors=["mir1_pitch"], dims=["mir1_pitch_readback"],
                               hint=["i0", "sc", "ref", "mir1_pitch_readback"])
    ref = 40 + 30 * np.exp(-((GRATING - 1.43) ** 2) / (2 * 0.02 ** 2))
    uids["fly"] = write_run(writer, 4, "fly_scan",
                            {"grating": GRATING, "ref": ref, "i0": np.full(GRATING.size, 100.0)},
                            motors=["grating"], dims=["grating"], hint=["ref", "i0", "grating"],
                            extra={"maximizer_args": {"plan": "fly_scan", "max_channel": ["ref"]}})
    xs, ys = np.linspace(0, 3, 4), np.linspace(10, 12, 3)
    fast, slow, sig = [], [], []
    for r, y in enumerate(ys):
        row = xs if r % 2 == 0 else xs[::-1]
        for x in row:
            fast.append(x), slow.append(y), sig.append(10 * y + x)
    # The last row stops after two points
    fast, slow, sig = fast[:-2], slow[:-2], sig[:-2]
    uids["grid"] = write_run(writer, 5, "nbs_grid_scan",
                             {"manip_y": slow, "manip_x": fast, "sc": sig, "i0": np.full(len(sig), 100.0)},
                             motors=["manip_y", "manip_x"], dims=["manip_y", "manip_x"],
                             hint=["sc", "i0", "manip_y", "manip_x"],
                             extra={"shape": [3, 4], "extents": [[10, 12], [0, 3]], "snaking": [False, True]})
    yield uri, uids
    server.close()


@pytest.fixture
def config_file(tiled_runs, tmp_path, monkeypatch):
    uri, _ = tiled_runs
    path = tmp_path / "nbs-cli.toml"
    path.write_text(f'[nbs_cli]\ntiled_uri = "{uri}"\nsignal = "sc"\nnorm = "i0"\nreference = "ref"\n')
    monkeypatch.setenv("NBS_CLI_CONFIG", str(path))
    monkeypatch.setenv("TILED_API_KEY", API_KEY)
    monkeypatch.chdir(tmp_path)
    return path


def reduce(capsys, *argv):
    status = cli.main(list(argv))
    return status, json.loads(capsys.readouterr().out)


def test_a_count_keeps_its_detectors_raw_against_time(config_file, capsys):
    status, out = reduce(capsys, "summary", "1")
    assert status == 0, out
    assert out["keys"]["type"] == "count" and out["analysis"] == "stats"
    assert out["keys"]["signal"] == ["i0", "sc"] and out["keys"]["norm"] is None
    assert out["keys"]["x"] == "time"
    assert "edge_jump" not in json.dumps(out) and out["flags"] == []
    assert out["signals"]["i0"]["check"]["mean"] == pytest.approx(113.7, abs=0.1)


def test_a_camera_count_plots_the_camera_and_never_asks(config_file, capsys):
    status, out = reduce(capsys, "summary", "2")
    assert status == 0, out
    assert out["keys"]["signal"] == ["i0", "sc", "fs1_cam_stats1_total", "fs1_cam_stats1_centroid_x",
                                     "fs1_cam_stats1_centroid_y"]
    assert out["signals"]["i0"]["check"]["problems"] == ["zero"]
    status, out = reduce(capsys, "plot", "2", "--kind", "bars", "-o", "cam.png")
    assert status == 0 and "warnings" not in out, out


def test_a_mirror_scan_finds_its_plateau(config_file, capsys):
    status, out = reduce(capsys, "summary", "3")
    assert status == 0, out
    assert out["keys"]["type"] == "scan" and out["analysis"] == "peak"
    assert out["keys"]["x"] == "mir1_pitch_readback" and "mir1_pitch_setpoint" not in out["keys"]["signal"]
    peak = out["signals"]["i0"]["peak"]
    assert peak["plateau"] == [-0.1, 0.1] and peak["max"] == 120.0 and not peak["max_at_edge"]
    assert out["flags"] == []
    status, out = reduce(capsys, "plot", "3", "--kind", "panels", "-o", "mirror.png")
    assert status == 0 and "warnings" not in out, out
    assert "i0, sc, panels" in out["caption"]


def test_a_fly_scan_plots_its_max_channel_with_the_max(config_file, capsys):
    status, out = reduce(capsys, "summary", "4")
    assert status == 0, out
    assert out["keys"]["type"] == "fly" and out["keys"]["signal"] == ["ref"]
    assert out["signals"]["ref"]["peak"]["max_at"] == pytest.approx(1.43, abs=0.01)
    status, out = reduce(capsys, "plot", "4", "--kind", "panels", "--mark-max", "-o", "fly.png")
    assert status == 0 and "warnings" not in out, out


def test_a_grid_scan_maps_with_snaking_and_a_short_last_row(config_file, capsys):
    status, out = reduce(capsys, "plot", "5", "--kind", "map", "-o", "grid.png")
    assert status == 0, out
    assert out["runs"][0]["keys"]["type"] == "grid"
    assert any("10 of 12 points measured" in w for w in out["warnings"]), out
    from nbs_agents.reduce.cli import Reducer
    from nbs_agents.cli.config import CliConfig
    from nbs_agents.reduce.config import ReduceConfig

    reducer = Reducer(CliConfig.load(), ReduceConfig.load())
    image = grid_image(reducer.run("5"), "sc")["image"]
    # Each cell holds 10 * y + x for its own (y, x): snaking put the second row back in order
    assert image[1].tolist() == [110.0, 111.0, 112.0, 113.0]
    assert np.isnan(image[2, 2:]).all() and image[2, :2].tolist() == [120.0, 121.0]


def test_given_keys_and_rules_still_come_first(config_file, capsys):
    status, out = reduce(capsys, "summary", "3", "--signal", "sc", "--norm", "i0")
    assert out["keys"]["signal"] == ["sc"] and out["keys"]["norm"] == "i0"
    status, out = reduce(capsys, "summary", "3", "--type", "xas")
    assert out["keys"]["type"] == "xas" and out["analysis"] == "edge"


def test_xas_runs_are_unchanged(config_file, capsys):
    # A run of these types is never ambiguous; xas keeps the spectroscopy rules
    status, out = reduce(capsys, "keys", "3")
    assert status == 0 and out["defaults"]["type"] == "scan" and "ambiguous" not in out["defaults"]


class StandIn:
    """Enough of a Run for generic_keys: data, hints, axes, roles and times."""

    def __init__(self, data, hinted, dims=(), start=None, detectors=()):
        self.data = {k: np.asarray(v) for k, v in data.items()}
        self.hinted, self.dimensions = list(hinted), list(dims)
        self.start = start or {}
        self.detectors = set(detectors)
        self.times = np.arange(3.0)

    def role(self, key):
        return "motor" if key in self.dimensions else "detector" if key in self.detectors else "other"


def test_generic_keys_skip_images_setpoints_and_extra_camera_stats():
    from nbs_agents.reduce.keys import generic_keys

    run = StandIn({"i0": [1, 2, 3], "cam_image": np.zeros((3, 4, 4)), "cam_stats1_total": [1, 2, 3],
                   "cam_stats1_sigma_x": [1, 1, 1], "m_setpoint": [0, 1, 2], "m": [0, 1, 2], "ref": [0, 0, 1]},
                  hinted=["i0", "cam_image", "cam_stats1_total", "cam_stats1_sigma_x", "ref", "m"], dims=["m"])
    keys = generic_keys(run, reference="ref")
    assert (keys["signal"], keys["norm"], keys["x"]) == (["i0", "cam_stats1_total"], None, "m")
    # Nothing hinted: every detector, then every number
    run = StandIn({"a": [1, 2, 3], "b": [3, 2, 1]}, hinted=[], detectors=["b"])
    assert generic_keys(run, x="time")["signal"] == ["b"]
    assert generic_keys(run, x="time")["x"] == "time"
    run = StandIn({"a": [1, 2, 3]}, hinted=[])
    assert generic_keys(run, x="point")["signal"] == ["a"] and generic_keys(run, x="point")["x"] is None
    run = StandIn({"img": np.zeros((3, 2, 2))}, hinted=["img"])
    assert generic_keys(run)["signal"] == []
    # A maximizer's channel first
    run = StandIn({"ref": [1, 3, 2], "i0": [1, 1, 1], "g": [0, 1, 2]}, hinted=["i0", "ref", "g"], dims=["g"],
                  start={"maximizer_args": {"max_channel": ["ref"]}})
    assert generic_keys(run, "max_channel")["signal"] == ["ref"]
