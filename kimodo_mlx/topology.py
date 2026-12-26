"""Conservative inference for anonymous, connected, Y-up biped skins."""

import re
from itertools import combinations, pairwise

import numpy as np

# UniRig uses bone_{i} when no anatomical labels are available. The numbers
# identify joints, but need not be sequential or encode their anatomical order.
_GENERIC = re.compile(r"(?:(?:bone|joint|jnt)(?:[_. -]?\d+)?|\d+)(?:\.\d{3})?(?:_end)?", re.IGNORECASE)


def _paired(a, b):
    """Reject collapsed links and strongly asymmetric pairs."""
    return min(a, b) > 1e-6 and min(a, b) >= 0.72 * max(a, b)


def infer(character) -> dict[str, int]:
    """Accept only two clear bilateral forks. Leave all named assets to normal mapping."""
    names = character.names
    if len(names) < 15 or len(set(names.values())) != len(names):
        return {}
    children = {i: [] for i in names}
    roots = []
    for i, name in names.items():
        parent = character.parent.get(i)
        if parent in names:
            children[parent].append(i)
        else:
            roots.append(i)
        if not _GENERIC.fullmatch(name) and not (parent not in names and name.lower() == "root"):
            return {}
    if len(roots) != 1:
        return {}

    def chain(i):
        # Stop at fingers, facial branches or the next bilateral fork.
        path = [i]
        while len(children[i]) == 1 and len(path) <= 5:
            i = children[i][0]
            path.append(i)
        return path

    hips = chain(roots[0])[-1]
    if len(children[hips]) not in (3, 4):
        return {}
    p = {i: character.world[i][:3, 3] for i in names}
    if not np.isfinite(list(p.values())).all():
        return {}

    def length(a, b):
        return np.linalg.norm(p[b] - p[a])

    paths = [chain(start) for start in children[hips]]
    trunks = [path for path in paths if len(children[path[-1]]) == 3]
    if len(trunks) != 1:
        return {}
    spine = trunks[0]
    paths.remove(spine)
    if len(spine) > 5 or any(children[path[-1]] for path in paths):
        return {}
    # A tail may also point down. Require a unique pair of opposite legs.
    descending = [
        path
        for path in paths
        if 3 <= len(path) <= 5
        and all(p[a][1] - p[b][1] > 0.65 * length(a, b) for a, b in pairwise(path[:3]))
    ]
    pairs = [
        [a, b]
        for a, b in combinations(descending, 2)
        if len(a) == len(b)
        and np.linalg.norm(((p[a[0]] + p[b[0]]) / 2 - p[hips])[::2])
        <= 0.35 * np.linalg.norm((p[a[0]] - p[b[0]])[::2])
    ]
    if len(pairs) != 1:
        return {}
    legs = pairs[0]
    chest = spine[-1]
    if not all(p[b][1] > p[a][1] for a, b in pairwise([hips, *spine])):
        return {}
    for j in (0, 1):
        if not _paired(*(length(leg[j], leg[j + 1]) for leg in legs)):
            return {}
    leg_length = np.mean([length(leg[0], leg[2]) for leg in legs])
    axis = (p[legs[0][0]] - p[legs[1][0]]) * [1, 0, 1]
    width = np.linalg.norm(axis)
    if not (
        0.08 * leg_length < width < 1.1 * leg_length
        and 0.2 * leg_length < p[chest][1] - p[hips][1] < 1.4 * leg_length
    ):
        return {}
    if any(abs(p[leg[0]][1] - p[hips][1]) > 0.35 * leg_length for leg in legs):
        return {}
    axis /= width
    # In a right-handed Y-up rig the anatomical left axis crossed with up
    # points forward. Toe vectors disambiguate rigs facing away from +Z.
    front = np.cross(axis, [0, 1, 0])
    if len(legs[0]) >= 4:
        toes = [(p[leg[3]] - p[leg[2]]) * [1, 0, 1] for leg in legs]
        facing = np.array(toes) @ front
        if facing[0] * facing[1] <= 0 or any(
            abs(f) <= max(0.035 * leg_length, 0.55 * np.linalg.norm(v))
            for f, v in zip(facing, toes, strict=True)
        ):
            return {}
        sign = facing[0]
    elif abs(front[2]) > 0.95:
        sign = front[2]
    else:
        return {}
    if sign < 0:
        legs.reverse()
        axis *= -1

    def lateral(i):
        return (p[i] - p[hips]) @ axis

    for path in paths:
        if path in legs:
            continue
        # Ignore only an unbranched central appendage extending behind the pelvis.
        rear = np.cross([0, 1, 0], axis)
        if (
            len(path) < 2
            or abs(lateral(path[0])) > 0.25 * width
            or any((p[i] - p[hips]) @ rear < 0.04 * leg_length for i in path)
        ):
            return {}
    if any(abs(lateral(i)) > 0.25 * width for i in spine):
        return {}
    branches = sorted(children[chest], key=lateral)
    head = chain(branches[1])
    if len(head) == 1 and len(children[head[0]]) == 2:
        # Some necks carry a short twist helper parallel to the head joint.
        neck = head[0]
        tip, skull = sorted(children[neck], key=lambda i: length(neck, i))
        if (
            not children[tip]
            and len(children[skull]) >= 2
            and length(neck, tip) < 0.75 * length(neck, skull)
            and (p[tip] - p[neck]) @ (p[skull] - p[neck]) > 0.95 * length(neck, tip) * length(neck, skull)
        ):
            head.append(skull)
    if not 1 <= len(head) <= 3 or any(abs(lateral(i)) > 0.3 * width for i in head[:2]):
        return {}
    if len(head) == 3:
        # A long terminal marker above the skull is common in FBX exports.
        if length(head[1], head[2]) < max(0.18 * leg_length, 1.5 * length(head[0], head[1])):
            return {}
        head.pop()
    if not all(p[b][1] > p[a][1] for a, b in pairwise([chest, *head])):
        return {}

    arms = [chain(branches[2]), chain(branches[0])]
    if len(arms[0]) != len(arms[1]) or len(arms[0]) not in (3, 4):
        return {}
    if any(not p[hips][1] < p[arm[-3]][1] < p[head[-1]][1] for arm in arms):
        return {}
    for j in (-3, -2):
        if not _paired(*(length(arm[j], arm[j + 1]) for arm in arms)):
            return {}
    result = {"Hips": hips, "Chest": chest, "Head": head[-1]}
    if len(spine) > 1:
        result["Spine1"] = spine[0]
    if len(spine) > 2:
        result["Spine2"] = spine[len(spine) // 2]
    if len(head) == 2:
        result["Neck1"] = head[0]
    for side, s, arm, leg in zip(("Left", "Right"), (1, -1), arms, legs, strict=True):
        if min(s * lateral(i) for i in leg[:3]) < 0.15 * width:
            return {}
        if s * lateral(arm[0]) < 0.06 * width or min(s * lateral(i) for i in arm[-3:]) < 0.35 * width:
            return {}
        upper, lower = length(arm[-3], arm[-2]), length(arm[-2], arm[-1])
        if not (0.45 < upper / lower < 2.2 and 0.28 * leg_length < upper + lower < 1.8 * leg_length):
            return {}
        if len(arm) == 4:
            result[side + "Shoulder"] = arm[0]
        for role, i in zip(("Arm", "ForeArm", "Hand"), arm[-3:], strict=True):
            result[side + role] = i
        for role, i in zip(("Leg", "Shin", "Foot", "ToeBase"), leg[:4], strict=False):
            result[side + role] = i
    return result
