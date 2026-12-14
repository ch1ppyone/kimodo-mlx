import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from kimodo_mlx.assets import MODELS


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import analyze_study
    import study

    assert sys.modules["study"] is study
    return study, analyze_study


def test_case_design_and_noise(study):
    suite, _ = study
    cases = suite.cases()
    assert len({r["prompt"] for r in cases}) == 50
    assert len({r["seed"] for r in cases}) == 50
    assert Counter(r["frames"] for r in cases) == {n: 10 for n in (60, 90, 120, 150, 180)}
    fp = suite.selected("fp32")
    assert len(fp) == 10
    other = suite.selected("fp32", True)
    assert len(other) == 40 and sorted(r["id"] for r in fp + other) == list(range(50))
    with pytest.raises(ValueError):
        suite.selected("bf16", True)
    for column in ("frames", "category"):
        assert list(Counter(r[column] for r in fp).values()) == [2] * 5
    for name, dim in zip(MODELS, (369, 366), strict=True):
        x = suite.noise(cases[0], name)
        assert x.shape == (1, 60, dim)
        np.testing.assert_array_equal(x, suite.noise(cases[0], name))


def test_study_invalidates_stale_fixtures(study, monkeypatch, tmp_path):
    suite, _ = study
    monkeypatch.setattr(suite, "OUT", tmp_path)
    suite.save("row", vec=np.ones(4))
    np.testing.assert_array_equal(suite.load("row")["vec"], np.ones(4))
    monkeypatch.setattr(suite, "STEPS", suite.STEPS + 1)
    with pytest.raises(ValueError, match="settings changed"):
        suite.load("row")


def test_contact_proxy_and_units(study):
    _, metrics = study
    joints = np.zeros((3, 77, 3), "f")
    joints[1, 0, 0] = 0.01
    joints[1, 0, 1] = -0.02
    flags = np.zeros((3, 6), bool)
    clip = {"posed_joints": joints, "foot_contacts": flags}
    assert metrics.proxy(clip, range(6))["slide_cm_s"] is None
    flags[:2, 0] = True
    result = metrics.proxy(clip, range(6))
    assert result["contact_pairs"] == 1
    assert result["slide_cm_s"] == pytest.approx(30)
    assert result["max_below_floor_mm"] == pytest.approx(20)
    assert result["frames_below_1cm"] == 1
    assert metrics.distance(np.array([0.003, 0.004, 0]), np.zeros(3)) == pytest.approx(5)
