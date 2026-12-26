"""A pair of skinned shoes crossing by a few millimetres."""

import numpy as np
from test_clothing import character

from kimodo_mlx.clothing import _world
from kimodo_mlx.retarget import SIDES, Take
from kimodo_mlx.stride import PELVIS, _options, refine

pytest_plugins = ("test_characters",)


def shoes(a):
    t, _ = character(
        a,
        [
            [-0.004, 0, 0.03],
            [0.09, 0, 0],
            [-0.004, 0, -0.03],
            [0, -0.02, 0],
            [0, 0.02, 0],
            [-0.11, 0.02, 0.08],
        ],
        [[0, 1, 2], [3, 4, 5]],
        [a.rig.names.index(side + "Foot") for side in SIDES for _ in range(3)],
        False,
    )
    take = Take(
        np.array([[0, 1, 0], [0, 1, 0.1], [0, 1, 0.2]]),
        {j: np.tile(np.eye(3), (3, 1, 1)) for j in t.roles.values()},
        {},
        contacts=np.ones((3, len(t.markers)), bool),
    )
    return t, take


def test_separate_feet_without_changing_travel_or_planted_velocities(rigged):
    t, take = shoes(rigged)
    report = {"part": "soft_hem", "after": 5}
    output = refine(t, {"any": take}, report)["any"]
    assert report["stride"]["any"] == {"before": 5, "after": 0, "before_240hz": 17, "after_240hz": 0}
    assert output is not take and output.translation is take.translation
    for side in SIDES:
        j = t.roles[side + "Foot"]
        before, after = (_world(t, u, (0.25, 0.5, 0.75))[j] for u in (take, output))
        np.testing.assert_allclose(before[:, :3, :3], after[:, :3, :3], atol=1e-10)
        shift = after[:, :3, 3] - before[:, :3, 3]
        assert abs(shift[0, 0]) < 0.02 and abs(shift[0, 1]) < 1e-10
        np.testing.assert_allclose(shift - shift[0], 0, atol=1e-10)
    assert refine(t, {"any": output}, {"part": "hem"})["any"] is output


def test_no_local_swing_correction_on_planted_keys(rigged):
    t, take = shoes(rigged)
    bit = PELVIS["Left"]
    hits = np.full(5, bit)

    def soles(_):
        return {"Left": np.ones(3)}

    assert not list(_options(t, take, bit, hits, soles))
    take.contacts[1] = False
    trial = next(_options(t, take, bit, hits, soles))
    for j, r in trial.rotations.items():
        np.testing.assert_array_equal(r[[0, 2]], take.rotations[j][[0, 2]])
    assert not np.array_equal(trial.rotations[t.roles["LeftLeg"]], take.rotations[t.roles["LeftLeg"]])


def test_reject_new_pair_only_visible_at_an_eighth_frame(rigged, monkeypatch):
    from kimodo_mlx.crossings import Surface

    t, take = shoes(rigged)
    evaluate = Surface.evaluate
    attempted = []

    def obstruct(surface, mat, **kwargs):
        hits = evaluate(surface, mat, **kwargs)
        if len(hits) == 17 and not hits.any():
            attempted.append(True)
            hits[-1] |= 1
        return hits

    monkeypatch.setattr(Surface, "evaluate", obstruct)
    report = {"part": "soft_hem", "after": 5}
    assert refine(t, {"any": take}, report)["any"] is take
    assert attempted and report["stride"]["any"] == {
        "before": 5,
        "after": 5,
        "before_240hz": 17,
        "after_240hz": 17,
    }
