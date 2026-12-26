"""Portable miniature humanoid with a skin, asymmetric poses and a scaled parent."""

import json
import struct
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from kimodo_mlx.cli import parser, run
from kimodo_mlx.glb import Character
from kimodo_mlx.retarget import Retarget
from kimodo_mlx.skeleton import Rig


def store(path, doc, data):
    meta = json.dumps(doc).encode()
    meta += b" " * (-len(meta) % 4)
    path.write_bytes(
        struct.pack("<4sIII4s", b"glTF", 2, 28 + len(meta) + len(data), len(meta), b"JSON")
        + meta
        + struct.pack("<I4s", len(data), b"BIN\0")
        + data
    )


@pytest.fixture
def rigged(tmp_path):
    names = ["Hips", "Spine1", "Spine2", "Chest", "Head"]
    labels = ["Hips", "Spine", "Spine1", "Spine2", "Head"]
    parents = [-1, 0, 1, 2, 3]
    rest = [[0, 0, 0], [0, 0.1, 0], [0, 0.2, 0], [0, 0.3, 0], [0, 0.7, 0]]
    for s, sign in (("Left", 1), ("Right", -1)):
        i = len(names)
        names += [s + k for k in ("Arm", "ForeArm", "Hand", "Leg", "Shin", "Foot", "ToeBase")]
        labels += [s + k for k in ("Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Foot", "ToeBase")]
        parents += [3, i, i + 1, 0, i + 3, i + 4, i + 5]
        rest.extend(
            [
                [x * sign, y, z]
                for x, y, z in [
                    (0.2, 0.45, 0),
                    (0.5, 0.45, 0),
                    (0.75, 0.45, 0),
                    (0.1, -0.1, 0),
                    (0.1, -0.55, 0.02),
                    (0.1, -0.95, 0),
                    (0.1, -1, 0.12),
                ]
            ]
        )
    rest = np.array(rest)
    rig = Rig(names, np.array(parents), rest)
    nodes = [
        {"name": "mixamorig:" + n, "translation": (rest[i] - rest[max(parents[i], 0)]).tolist()}
        for i, n in enumerate(labels)
    ]
    nodes[0]["translation"] = [0, 1, 0]
    for i, p in enumerate(parents[1:], 1):
        nodes[p].setdefault("children", []).append(i)
    nodes.extend([{"name": "Armature", "children": [0]}, {"mesh": 0, "skin": 0}])
    inv = np.tile(np.eye(4, dtype="<f4"), (len(rest), 1, 1))
    inv[:, 3, :3] = -rest - [0, 1, 0]
    xyz = np.array([[0.1, 0, 0], [0.2, 0, 0], [0.1, 0, 0.2]], dtype="<f4")
    joints = np.array([[names.index("LeftFoot"), 0, 0, 0]] * 3, dtype="u1")
    weights = np.array([[255, 0, 0, 0]] * 3, dtype="u1")
    raw = b""
    accessors = []
    views = []
    for i, (values, kind, component) in enumerate(
        [(inv, "MAT4", 5126), (xyz, "VEC3", 5126), (joints, "VEC4", 5121), (weights, "VEC4", 5121)]
    ):
        views.append({"buffer": 0, "byteOffset": len(raw), "byteLength": values.nbytes})
        raw += values.tobytes()
        accessors.append({"bufferView": i, "componentType": component, "type": kind, "count": len(values)})
    accessors[3]["normalized"] = True
    doc = {
        "asset": {"version": "2.0"},
        "nodes": nodes,
        "buffers": [{"byteLength": len(raw)}],
        "skins": [{"joints": list(range(len(names))), "inverseBindMatrices": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 1, "JOINTS_0": 2, "WEIGHTS_0": 3}}]}],
        "accessors": accessors,
        "bufferViews": views,
        "scene": 0,
        "scenes": [{"nodes": [len(names), len(names) + 1]}],
    }
    path = tmp_path / "hero.glb"
    store(path, doc, raw)
    clip = {
        "root_positions": np.array([[0, 1, 0], [0, 1, 0.1], [0, 1, 0.2]]),
        "global_rot_mats": np.tile(np.eye(3), (3, 77, 1, 1)),
        "foot_contacts": np.zeros((3, 6), bool),
    }
    return SimpleNamespace(path=path, rig=rig, doc=doc, raw=raw, clip=clip, out=tmp_path / "out.glb")


def track(c, index, prop):
    a = c.doc["animations"][0]
    (ch,) = [ch for ch in a["channels"] if ch["target"] == {"node": index, "path": prop}]
    s = a["samplers"][ch["sampler"]]
    return c._array(s["output"], "VEC3" if prop == "translation" else "VEC4")


def test_rotations_parent_space_and_existing_clip(rigged):
    f = rigged
    before = f.path.read_bytes()
    target = Retarget(f.path, f.rig)
    assert target.roles["LeftLeg"] == f.rig.names.index("LeftLeg")
    assert target.roles["LeftShin"] == f.rig.names.index("LeftShin")
    arm = target.roles["LeftArm"]
    hand = target.roles["LeftHand"]
    turn = Rotation.from_euler("z", [[0], [175], [185]], degrees=True).as_matrix()
    f.clip["global_rot_mats"][:, arm : hand + 1] = turn[:, None]
    result = target.bake(f.clip, f.out, name="Wave")
    c = Character(f.out)
    assert f.path.read_bytes() == before and c.data.startswith(f.raw)
    assert result["slide_cm_s"] is None
    np.testing.assert_allclose(track(c, 0, "translation"), f.clip["root_positions"])
    q = track(c, arm, "rotation")
    np.testing.assert_allclose(Rotation.from_quat(q).as_matrix(), turn, atol=1e-6)
    assert (q[1] * q[2]).sum() > 0
    np.testing.assert_allclose(track(c, hand, "rotation"), np.tile([0, 0, 0, 1], (3, 1)), atol=1e-6)
    out2 = f.out.with_name("new.glb")
    Retarget(f.out, f.rig).bake(f.clip, out2, name="Jump")
    assert [a["name"] for a in Character(out2).doc["animations"]] == ["Jump", "Wave"]
    with pytest.raises(ValueError, match="unique"):
        Retarget(f.out, f.rig).bake(f.clip, f.out.with_name("other.glb"), name="Wave")


@pytest.mark.parametrize("scale,yaw", [(0.01, 90), (1, 180), (2, 0)])
def test_parent_scale_and_facing(rigged, scale, yaw):
    f = rigged
    f.doc["nodes"][-2].update(
        scale=[scale] * 3,
        translation=[1, 2, 3],
        rotation=Rotation.from_euler("y", yaw, degrees=True).as_quat().tolist(),
    )
    store(f.path, f.doc, f.raw)
    t = Retarget(f.path, f.rig)
    assert t.scale == pytest.approx(scale)
    t.bake(f.clip, f.out)
    np.testing.assert_allclose(
        track(Character(f.out), 0, "translation"), f.clip["root_positions"], atol=1e-6
    )


def test_matrix_node_and_custom_mapping(rigged):
    f = rigged
    node = f.doc["nodes"][0]
    matrix = np.eye(4)
    matrix[:3, 3] = node.pop("translation")
    node.update(name="myBody", matrix=matrix.T.ravel().tolist())
    store(f.path, f.doc, f.raw)
    with pytest.raises(ValueError, match="Hips"):
        Retarget(f.path, f.rig)
    Retarget(f.path, f.rig, bone_map={"Hips": "myBody"}).bake(f.clip, f.out)
    assert "matrix" not in Character(f.out).doc["nodes"][0]


def test_lock_uses_mesh_and_preserves_airborne_frame(rigged):
    f = rigged
    f.clip["root_positions"][:, 1] = [0.95, 1.4, 0.95]
    f.clip["foot_contacts"][[0, 2]] = True
    f.clip["global_rot_mats"][[0, 2], f.rig.names.index("LeftFoot")] = Rotation.from_euler(
        "x", 30, degrees=True
    ).as_matrix()
    Retarget(f.path, f.rig).bake(f.clip, f.out, foot_lock=True)
    y = track(Character(f.out), 0, "translation")[:, 1]
    assert y[1] == pytest.approx(1.4)
    assert y[0] == pytest.approx(0.95 + 0.05 * np.cos(np.pi / 6) + 0.2 * 0.5)
    assert y[2] == pytest.approx(y[0])


@pytest.mark.parametrize(
    "case",
    [
        "cycle",
        "scale",
        "duplicate",
        "unskinned",
        "image",
        "short",
        "index",
        "bad_joint",
        "truncated_view",
        "nan",
        "reflection",
        "flags",
        "shape",
        "two_skins",
    ],
)
def test_invalid_input_never_writes(rigged, case):
    f = rigged
    nodes = f.doc["nodes"]
    if case == "cycle":
        nodes[0]["children"].append(len(nodes) - 2)
    if case == "scale":
        nodes[0]["scale"] = [1, 0.98, 1]
    if case == "duplicate":
        nodes[1]["name"] = nodes[0]["name"]
    if case == "unskinned":
        f.doc["skins"] = []
    if case == "two_skins":
        f.doc["skins"] *= 2
    if case == "image":
        f.doc["images"] = [{"uri": "external.png"}]
    if case == "index":
        f.doc["skins"][0]["joints"][0] = -1
    if case == "bad_joint":
        data = bytearray(f.raw)
        data[f.doc["bufferViews"][2]["byteOffset"]] = 255
        f.raw = bytes(data)
    if case == "truncated_view":
        f.doc["bufferViews"][1]["byteLength"] = 4
    if case == "nan":
        f.clip["root_positions"][0, 0] = np.nan
    if case == "reflection":
        f.clip["global_rot_mats"][0, 0, 0, 0] = -1
    if case == "flags":
        f.clip["foot_contacts"] = np.ones((3, 4))
    if case == "shape":
        f.clip["root_positions"] = np.zeros((2, 3))
    store(f.path, f.doc, f.raw)
    if case == "short":
        f.path.write_bytes(f.path.read_bytes()[:-1])
    with pytest.raises(ValueError):
        Retarget(f.path, f.rig).bake(f.clip, f.out, foot_lock=True)
    assert not f.out.exists()


def test_cli_clip_no_metal(rigged, monkeypatch):
    f = rigged
    monkeypatch.setattr("kimodo_mlx.skeleton.Soma", lambda _: SimpleNamespace(full=f.rig))
    clip = f.out.with_suffix(".npz")
    np.savez(clip, **f.clip)
    args = parser().parse_args(
        ["animate", "--character", str(f.path), "--clip", str(clip), "--output", str(f.out)]
    )
    run(args)
    before = f.out.read_bytes()
    with pytest.raises(ValueError, match="new"):
        run(args)
    assert f.out.read_bytes() == before
    with pytest.raises(ValueError, match="separate"):
        Retarget(f.path, f.rig).bake(f.clip, f.path)


def test_cli_clothing_fit_requires_stabilization_and_a_glb_source(rigged, monkeypatch, capsys):
    f = rigged
    monkeypatch.setattr("kimodo_mlx.skeleton.Soma", lambda _: SimpleNamespace(full=f.rig))
    clip = f.out.with_suffix(".npz")
    np.savez(clip, **f.clip)
    source = f.path.read_bytes()
    args = parser().parse_args(
        [
            "animate",
            "--character",
            str(f.path),
            "--clip",
            str(clip),
            "--output",
            str(f.out),
            "--fit-clothing",
        ]
    )
    with pytest.raises(ValueError, match="--stabilize"):
        run(args)
    args.stabilize = True
    args.output = f.out.with_suffix(".blend")
    with pytest.raises(ValueError, match="GLB"):
        run(args)
    assert not args.output.exists() and not f.out.exists()
    args.output = f.out
    run(args)
    info = json.loads(capsys.readouterr().out)
    assert not info["clothing"]["applied"] and info["clothing"]["skipped"]
    assert Character(f.out).data.startswith(f.raw) and f.path.read_bytes() == source


def test_airborne_clearance_on_long_shoes(rigged):
    f = rigged
    # Toe-down pitch eats the jump on a longer shoe without mesh-aware lift.
    f.clip["root_positions"][1, 1] = 1.25
    f.clip["global_rot_mats"][1, f.rig.names.index("LeftFoot")] = Rotation.from_euler(
        "x", 30, degrees=True
    ).as_matrix()
    Retarget(f.path, f.rig).bake(f.clip, f.out, foot_lock=True)
    y = track(Character(f.out), 0, "translation")[1, 1]
    assert y == pytest.approx(1.25 + (0.2 - 0.12) * 0.5)


def test_cli_rejects_motion_only_fbx(rigged, monkeypatch):
    f = rigged
    monkeypatch.setattr("kimodo_mlx.skeleton.Soma", lambda _: SimpleNamespace(full=f.rig))
    args = parser().parse_args(
        ["animate", "--character", "walk.fbx", "--prompt", "Jump.", "--output", str(f.out)]
    )
    with pytest.raises(ValueError, match="With Skin"):
        run(args)


def test_arm_in_a_pose_points_along_source_arm(rigged):
    f = rigged
    j = f.rig.names.index("LeftForeArm")
    f.doc["nodes"][j]["translation"] = [0.2, -0.2, 0]
    store(f.path, f.doc, f.raw)
    t = Retarget(f.path, f.rig)
    t.bake(f.clip, f.out)
    q = track(Character(f.out), t.roles["LeftArm"], "rotation")[0]
    v = Rotation.from_quat(q).apply([0.2, -0.2, 0])
    np.testing.assert_allclose(v, [np.sqrt(0.08), 0, 0], atol=1e-6)


def test_pack_npz_and_in_place_cycle(rigged, monkeypatch, capsys):
    f = rigged
    monkeypatch.setattr("kimodo_mlx.skeleton.Soma", lambda _: SimpleNamespace(full=f.rig))
    path = f.out.with_suffix(".json")
    clip = {k: np.concatenate([v] * 24) for k, v in f.clip.items()}
    clip["root_positions"][:, 2] = np.arange(72) / 30
    clip["foot_contacts"][:] = True
    np.savez(path.with_suffix(".npz"), **clip)
    pack = [
        {"name": "InPlace", "clip": "out.npz", "in_place": True},
        {"name": "Travel", "clip": "out.npz"},
    ]
    path.write_text(json.dumps(pack))
    args = parser().parse_args(
        [
            "animate",
            "--character",
            str(f.path),
            "--actions",
            str(path),
            "--output",
            str(f.out),
            "--loop",
            "--root-motion",
            "--smooth",
            "--stabilize",
            "--foot-lock",
        ]
    )
    run(args)
    report = json.loads(capsys.readouterr().out)["animations"]
    assert report["InPlace"]["slide_cm_s"] == pytest.approx(report["Travel"]["slide_cm_s"])
    assert report["InPlace"]["seam_velocity_cm_s"] < 1e-8
    c = Character(f.out)
    assert c.data.startswith(f.raw)
    assert [a["name"] for a in c.doc["animations"]] == list(report) == ["InPlace", "Travel"]
    xyz = track(c, 0, "translation")
    np.testing.assert_array_equal(xyz[0], xyz[-1])
    c.doc["animations"].pop(0)
    z = track(c, 0, "translation")[:, 2]
    assert z[-1] > z[0]
    assert z[-1] - z[0] == pytest.approx(report["Travel"]["travel_xz_m"][1])


def test_plan_rejects_bad_actions_before_inference(rigged):
    f = rigged
    path = f.out.with_suffix(".json")
    args = parser().parse_args(
        ["animate", "--character", str(f.path), "--actions", str(path), "--output", str(f.out)]
    )
    first = {"name": "Walk", "prompt": "Walk."}
    last = {"name": "Dance", "prompt": "Dance."}
    for bad in [[], {}, [first, first], [last, {"name": "Missing"}]] + [
        [first, {**last, key: value}]
        for key, value in [
            ("loop", 1),
            ("in_place", "true"),
            ("seed", -1),
            ("best_of", True),
            ("best_of", 0),
            ("prompt", " "),
            ("duration", 12),
            ("smooth", np.nan),
            ("smooth", 1.1),
            ("clip", "also.npz"),
            ("typo", 1),
        ]
    ]:
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            run(args)
        assert not f.out.exists()


@pytest.mark.parametrize("mode", ["default", "learned", "fallback"])
def test_best_of_multiple_prompts_loads_once(rigged, mode):
    from kimodo_mlx import ranker
    from kimodo_mlx.actions import export, plan

    f = rigged
    path = f.out.with_suffix(".json")
    path.write_text(
        json.dumps(
            [
                {"name": "Walk", "prompt": "Walk.", "seed": 9},
                {"name": "Sit", "prompt": "Sit.", "best_of": 1},
            ]
        )
    )
    args = parser().parse_args(
        [
            "animate",
            "--character",
            str(f.path),
            "--actions",
            str(path),
            "--output",
            str(f.out),
            "--best-of",
            "3",
        ]
    )
    if mode != "default":
        args.ranker = f.path.with_name("ranker.json")
        args.ranker.write_text(
            json.dumps(
                {
                    "schema": ranker.SCHEMA,
                    "features": list(ranker.FEATURES),
                    "weights": [-1, 0, 0, 0, 0, 0],
                    "target": "human",
                }
            )
        )
    seen = []

    def generate(prompt, *, seed, **kwargs):
        seen.append((prompt, seed))
        pipe.last = {"seed": seed}
        clip = {k: v.copy() for k, v in f.clip.items()}
        clip["foot_contacts"][:] = mode != "fallback" or seed != 11
        clip["root_positions"][:, 2] *= 0 if seed == 10 else 1
        return clip

    pipe = SimpleNamespace(generate=generate)
    pipes = [pipe]
    report = export(Retarget(f.path, f.rig), plan(args), args, pipes.pop)["animations"]
    assert seen == [("Walk.", 9), ("Walk.", 10), ("Walk.", 11), ("Sit.", 42)]
    if mode == "learned":
        assert report["Walk"]["ranker"] == "human"
        assert report["Walk"]["selected_seed"] == 9
        return
    if mode == "fallback":
        assert report["Walk"]["ranker"] == "default (missing contacts)"
    assert report["Walk"]["selected_seed"] == report["Walk"]["generation"]["seed"] == 10
    assert report["Walk"]["selection"] == {"drift": "marker", "crossings": False}
    assert report["Walk"]["quality"]["status"] == "limited"
    assert len(report["Walk"]["candidates"]) == 3
    assert not track(Character(f.out), 0, "translation")[:, 2].any()


def test_quality_filter_and_ranking():
    from kimodo_mlx.quality import dynamics, rank, smooth

    root = np.zeros((35, 3))
    root[:, 1] = np.sin(np.linspace(0, np.pi, len(root)))
    height = root[:, 1].copy()
    angles = np.arange(len(root)) % 2 * 0.04
    angles[15:20] += 1
    deltas = {"Hand": Rotation.from_euler("x", angles[:, None]).as_matrix()}
    before = dynamics(deltas)
    smooth(root, deltas, 0.7)
    np.testing.assert_array_equal(root[:, 1], height)
    assert dynamics(deltas)["angular_change_deg_frame2"] < before["angular_change_deg_frame2"]
    assert Rotation.from_matrix(deltas["Hand"][15]).magnitude() > 0.98
    m = {**before, "slide_cm_s": 1.0, "contact_pairs": 22}
    scores = rank(
        [m, {**m, "slide_cm_s": None, "contact_pairs": 0}, {**m, "angular_speed_deg_frame": 0}, m]
    )
    assert scores[0] == scores[3] < min(scores[1:3])
    frozen = {**m, "angular_speed_deg_frame": 0, "angular_change_deg_frame2": 0, "slide_cm_s": 0}
    assert rank([frozen, frozen]) == [0, 0]
    scores = rank([frozen, frozen, {**m, "angular_change_deg_frame2": 0.1}])
    assert scores[2] < scores[0] == scores[1]


def test_mixed_pack_checks_npz_before_starting_inference(rigged):
    from kimodo_mlx.actions import export, plan

    f = rigged
    path = f.out.with_suffix(".json")
    path.write_text(json.dumps([{"name": "A", "prompt": "Wave."}, {"name": "B", "clip": "out.npz"}]))
    args = parser().parse_args(
        ["animate", "--character", str(f.path), "--actions", str(path), "--output", str(f.out)]
    )
    np.savez(path.with_suffix(".npz"), invalid=1)
    actor = Retarget(f.path, f.rig)
    with pytest.raises(ValueError, match="NPZ for B"):
        export(actor, plan(args), args, lambda: pytest.fail("unexpected model load"))
    assert not f.out.exists()
    np.savez(path.with_suffix(".npz"), **f.clip)
    pipe = SimpleNamespace(generate=lambda *args, **kwargs: f.clip, last={})
    export(actor, plan(args), args, lambda: pipe)
    assert [a["name"] for a in Character(f.out).doc["animations"]] == ["A", "B"]


@pytest.mark.parametrize(
    "change",
    [
        {"weights": [0] * 5},
        {"weights": [float("nan")] * 6},
        {"weights": [True] * 6},
        {"target": "other"},
        {"features": []},
        {"schema": None},
    ],
)
def test_reject_invalid_ranker_before_inference(rigged, change):
    from kimodo_mlx import ranker
    from kimodo_mlx.actions import export, plan

    f = rigged
    model = f.path.with_suffix(".json")
    model.write_text(
        json.dumps(
            {
                "schema": ranker.SCHEMA,
                "features": list(ranker.FEATURES),
                "weights": [0] * 6,
                "target": "human",
            }
            | change
        )
    )
    args = parser().parse_args(
        [
            "animate",
            "--character",
            str(f.path),
            "--prompt",
            "Walk.",
            "--output",
            str(f.out),
            "--ranker",
            str(model),
        ]
    )
    with pytest.raises(ValueError, match="best-of"):
        plan(args)
    args.best_of = 2
    with pytest.raises(ValueError, match="rank"):
        export(Retarget(f.path, f.rig), plan(args), args, lambda: pytest.fail("unexpected model load"))
    assert not f.out.exists()


def test_rank_measured_contacts_and_residual_mesh_crossings():
    from kimodo_mlx.quality import assess, rank

    base = {
        "contact_pairs": 10,
        "slide_cm_s": 1,
        "angular_speed_deg_frame": 2,
        "angular_change_deg_frame2": 1,
        "frames": 12,
    }
    mesh = {"pairs": 16, "keys_after": 0, "midpoints_after": 0}
    clear = dict(base, soles={"slide_cm_s": 1, "intervals": 2}, intersections=mesh)
    sliding = dict(clear, soles={"slide_cm_s": 6, "intervals": 2})
    hits = dict(clear, intersections=dict(mesh, midpoints_after=2))
    assert assess(clear)["status"] == "ok"
    assert assess(sliding)["issues"] == ["foot_slide"]
    assert assess(hits)["issues"] == ["mesh_crossings"]
    assert assess(base)["status"] == "limited"
    assert rank([clear, sliding, hits])[0] < min(rank([sliding, hits]))
    skipped = dict(base, intersections={"skipped": "No measurable pairs"})
    assert rank([skipped, hits, sliding]) == [3, 3, 3]
    assert rank([dict(clear, intersections=dict(mesh, pairs=12)), hits]) == [3, 3]
    high = {
        "slide_cm_s": 1,
        "intervals": 2,
        "max_hover_cm": 2,
        "max_penetration_cm": 1,
        "landings": [{"frame": 2, "gap_cm": 2}],
    }
    assert assess(dict(clear, soles=high))["issues"] == ["raised_support", "below_floor", "landing_offset"]
