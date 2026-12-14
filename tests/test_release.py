"""Offline release checks. No network, Metal device or licensed weights required."""

import base64
import io
import json
from importlib.metadata import version
from types import SimpleNamespace

import numpy as np
import pytest

from kimodo_mlx.benchmark import summarize
from kimodo_mlx.cli import parser, run
from kimodo_mlx.reporting import save_measurement, write_report
from kimodo_mlx.skeleton import Rig
from kimodo_mlx.viewer import render_viewer


def test_distribution_and_cli_versions_agree(capsys):
    from kimodo_mlx import __version__

    assert version("kimodo-mlx") == __version__
    with pytest.raises(SystemExit) as result:
        parser().parse_args(["--version"])
    assert result.value.code == 0
    assert capsys.readouterr().out.strip() == __version__


def test_repeated_summary():
    assert summarize(range(10, 0, -1)) == {"count": 10, "median": 5.5, "p95": 10, "min": 1, "max": 10}
    assert summarize(range(1, 21))["p95"] == 19
    for series in ([], [-1], [float("inf")], [float("nan")]):
        with pytest.raises(ValueError):
            summarize(series)


def test_reports_do_not_replace_baselines(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    base = tmp_path / "reports"
    base.mkdir()
    target = base / "test.json"
    baseline = '{"trial":[{"time":2}]}'
    target.write_text(baseline)
    (tmp_path / "link").symlink_to(base)
    for path in (target, tmp_path / "link" / "test.json"):
        with pytest.raises(ValueError):
            save_measurement(path, {"trial": []})
    result = write_report("test.json", {"trial": [{"time": 1.5}]})
    assert target.read_text() == baseline
    changes = json.loads(result.with_suffix(".json.diff.json").read_text())["changes"]
    assert changes == [{"field": "trial[0].time", "reference": 2, "current": 1.5, "delta": -0.5}]


def test_demo_is_offline_by_default():
    args = parser().parse_args(["demo", "--no-open"])
    assert not args.download and args.encoder == "bf16" and args.model == "both"
    assert (args.duration, args.steps, args.seed) == (3, 50, 87)
    args.steps = 0
    with pytest.raises(ValueError):
        run(args)


def test_html_roundtrip_and_prompt_escaping(tmp_path):
    rig = Rig([f"J{i}" for i in range(77)], np.arange(77) - 1, np.zeros((77, 3)))
    soma = SimpleNamespace(full=rig, subset=list(range(30)))
    clip = {
        "root_positions": np.zeros((2, 3)),
        "posed_joints": np.zeros((2, 77, 3)),
        "foot_contacts": np.eye(2, 6, dtype=bool),
        "local_rot_mats": np.tile(np.eye(3), (2, 77, 1, 1)),
    }
    prompt = "</script><script>window.injected=true</script>"
    out = tmp_path / "test.html"
    items = [(prompt, "SOMA RP", clip)]
    html = render_viewer(items, soma, out).read_text()
    assert prompt not in html and "/*CLIPS*/" not in html
    doc = json.loads(html.split('type="application/json">')[1].split("</script>")[0])[0]
    assert doc["label"] == prompt and np.shape(doc["xyz"]) == (2, 30, 3)
    assert doc["contacts"] == [[True, False], [True, False]]
    files = {k: base64.b64decode(v) for k, v in doc["files"].items()}
    assert files["bvh"].startswith(b"HIERARCHY")
    assert len(json.loads(files["json"])["names"]) == 77
    with np.load(io.BytesIO(files["npz"]), allow_pickle=False) as archive:
        for key, value in clip.items():
            np.testing.assert_array_equal(archive[key], value)
    clip["posed_joints"][0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="posed_joints"):
        render_viewer(items, soma, out)
