"""Append motion data to an embedded glTF 2.0 character without re-encoding its meshes."""

import json
import struct
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .export import quaternions


def _index(i, entries):
    if type(i) is not int or not 0 <= i < len(entries):
        raise ValueError(f"Invalid glTF index {i}")
    return i


def _read(path):
    if path.suffix.lower() == ".pmx":
        from .pmx import load

        return load(path)
    if path.suffix.lower() not in (".glb", ".vrm"):
        raise ValueError(
            "Supply a skinned GLB, VRM or PMX character, or use Blender for FBX and Rigify .blend."
        )
    file_size = path.stat().st_size
    with path.open("rb") as stream:
        if file_size >= 2**32 or stream.read(12) != struct.pack("<4sII", b"glTF", 2, file_size):
            raise ValueError("Invalid GLB 2.0 header or file size")

        def chunk(tag):
            header = stream.read(8)
            if len(header) != 8 or header[4:] != tag:
                raise ValueError(f"Expected GLB {tag!r} chunk")
            size = int.from_bytes(header[:4], "little")
            if size > file_size - stream.tell():
                raise ValueError("Invalid GLB chunk length")
            data = stream.read(size)
            if size % 4 or len(data) != size:
                raise ValueError("Truncated or unaligned GLB")
            return data

        doc = json.loads(chunk(b"JSON").decode("utf-8"))
        data = chunk(b"BIN\0")
        if stream.read(1) or doc["asset"]["version"] != "2.0":
            raise ValueError("Expected GLB 2.0 with JSON and BIN chunks only")
    if (
        len(doc["buffers"]) != 1
        or "uri" in doc["buffers"][0]
        or any("uri" in image and not image["uri"].startswith("data:") for image in doc.get("images", []))
    ):
        raise ValueError("Export a self-contained GLB with embedded buffers and textures")
    if len(data) - doc["buffers"][0]["byteLength"] not in range(4):
        raise ValueError("Inconsistent GLB buffer length")
    if path.suffix.lower() == ".vrm" and not {"VRM", "VRMC_vrm"}.intersection(doc.get("extensions", {})):
        raise ValueError("Expected a VRM humanoid extension in .vrm input")
    return doc, data


def _local(node):
    if "matrix" in node:
        matrix = np.asarray(node["matrix"], float).reshape(4, 4).T
        if not np.allclose(matrix[3], [0, 0, 0, 1]):
            raise ValueError("Invalid glTF transform")
    else:
        matrix = np.eye(4)
        xyz = np.asarray(node.get("translation", [0, 0, 0]), float)
        factors = np.asarray(node.get("scale", [1, 1, 1]), float)
        if xyz.shape != (3,) or factors.shape != (3,) or np.any(factors <= 0):
            raise ValueError("Expected three translation values and positive XYZ scales")
        matrix[:3, 3] = xyz
        q = np.asarray(node.get("rotation", [0, 0, 0, 1]), float)
        if q.shape != (4,) or not np.isclose(np.linalg.norm(q), 1, atol=1e-4):
            raise ValueError("Invalid joint quaternion")
        matrix[:3, :3] = Rotation.from_quat(q).as_matrix() * factors
    scale = np.linalg.norm(matrix[:3, 0])
    if (
        not np.isfinite(matrix).all()
        or scale < 1e-9
        # Blender 5.3 exports showed up to 22 ppm of scale drift on ARP thighs.
        or not np.allclose((matrix[:3, :3].T @ matrix[:3, :3]) / scale**2, np.eye(3), rtol=4e-5, atol=1e-5)
        or np.linalg.det(matrix[:3, :3]) <= 0
    ):
        raise ValueError("Apply non-uniform, zero or reflected bone scales before export")
    return matrix


class Character:
    """One skeleton in a self-contained GLB. Keep all existing clips and binary offsets."""

    def __init__(self, path):
        self.path = Path(path)
        self.morph_weights = None
        try:
            self._load()
        except (AttributeError, IndexError, KeyError, TypeError, OverflowError) as exc:
            raise ValueError(f"Malformed GLB character ({exc})") from exc

    def _load(self):
        doc, self.data = _read(self.path)
        self.doc = doc
        nodes = doc["nodes"]
        skins = doc.get("skins", [])
        used = {_index(n["skin"], skins) for n in nodes if "skin" in n}
        if not used or len(used) != len(skins):
            raise ValueError("Expected a character with each skin attached to a mesh")
        for node in nodes:
            if "skin" in node:
                _index(node["mesh"], doc["meshes"])
        self.names = {}
        for skin in skins:
            joints = [_index(i, nodes) for i in skin["joints"]]
            if not joints or len(set(joints)) != len(joints):
                raise ValueError("Empty skin or duplicate skin joint")
            self.names.update({i: nodes[i].get("name", "") for i in joints})
        if not all(isinstance(n, str) for n in self.names.values()):
            raise ValueError("Expected string bone names")
        self.parent = {}
        for i, node in enumerate(nodes):
            for child in node.get("children", []):
                if _index(child, nodes) in self.parent:
                    raise ValueError("A glTF node cannot have two parents")
                self.parent[child] = i
        self.world = {None: np.eye(4)}
        for joint in self.names:
            chain = []
            while joint not in self.world:
                if len(chain) >= 512:
                    raise ValueError("Cyclic or too deep GLB hierarchy")
                chain.append(joint)
                joint = self.parent.get(joint)
            for i in reversed(chain):
                self.world[i] = self.world[self.parent.get(i)] @ _local(nodes[i])

        if len(skins) > 1:
            # One shared skeleton may use different local palettes for clothes, hair and body.
            roots = set()
            for i in self.names:
                while i in self.parent:
                    i = self.parent[i]
                roots.add(i)
            if len(roots) != 1:
                raise ValueError("Expected all skins to share one skeleton")

    def destination(self, output):
        path = Path(output)
        if path.suffix.lower() != ".glb" or path.resolve() == self.path.resolve():
            raise ValueError("Choose a separate .glb output")
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Output already exists: {path}")
        return path

    def check_names(self, names):
        existing = {a.get("name") for a in self.doc.get("animations", [])}
        if (
            not names
            or any(not isinstance(n, str) or not n.strip() for n in names)
            or len(set(names)) != len(names)
            or not existing.isdisjoint(names)
        ):
            raise ValueError("Choose nonempty, unique animation names distinct from existing clips")

    def write(self, output, hips, actions, floor_tracks=None):
        path = self.destination(output)
        # Work on copies of the edited collections so a character can be reused.
        doc = self.doc.copy()
        for key in ("accessors", "bufferViews", "nodes", "animations"):
            doc[key] = list(doc.get(key, []))
        self.check_names(list(actions))
        extra = bytearray()

        def accessor(array, kind):
            values = np.asarray(array, dtype="<f4")
            if not np.isfinite(values).all():
                raise ValueError("Non-finite animation data")
            view = {"buffer": 0, "byteOffset": len(self.data) + len(extra), "byteLength": values.nbytes}
            item = {
                "bufferView": len(doc["bufferViews"]),
                "componentType": 5126,
                "count": len(values),
                "type": kind,
            }
            if kind == "SCALAR":
                item.update(min=[float(values.min())], max=[float(values.max())])
            doc["bufferViews"].append(view)
            doc["accessors"].append(item)
            extra.extend(values.tobytes())
            return len(doc["accessors"]) - 1

        def channel(i, prop, values, kind, clock=None):
            node = doc["nodes"][i]
            if prop != "weights" and "matrix" in node:
                matrix = _local(node)
                node = doc["nodes"][i] = node.copy()
                del node["matrix"]
                scale = np.linalg.norm(matrix[:3, 0])
                node.update(
                    translation=matrix[:3, 3].tolist(),
                    scale=[scale] * 3,
                    rotation=Rotation.from_matrix(matrix[:3, :3] / scale).as_quat().tolist(),
                )
            channels.append({"sampler": len(samplers), "target": {"node": i, "path": prop}})
            samplers.append(
                {
                    "input": times if clock is None else clock,
                    "output": accessor(values, kind),
                    "interpolation": "LINEAR",
                }
            )

        new_animations = []
        for name, take in actions.items():
            translation, rotations = take.translation, take.rotations
            times = accessor(np.arange(len(translation)) / 30, "SCALAR")
            channels, samplers = [], []
            lifted = (floor_tracks or {}).get(name, {})
            if lifted:
                count = len(lifted[hips])
                subframes = accessor(np.linspace(0, (len(translation) - 1) / 30, count), "SCALAR")
            for i, values in {hips: translation, **take.branch_translations}.items():
                if i in lifted:
                    channel(i, "translation", lifted[i], "VEC3", subframes)
                else:
                    channel(i, "translation", values, "VEC3")
            qs = quaternions(np.stack(list(rotations.values()), axis=1))
            for i, values in zip(rotations, qs.transpose(1, 0, 2), strict=True):
                channel(i, "rotation", values, "VEC4")
            if self.morph_weights is not None:
                curve = self.morph_weights.get(name)
                if curve is None or curve.shape != (len(translation),):
                    raise ValueError("Missing or mismatched fitted hem animation")
                (mesh,) = (i for i, node in enumerate(doc["nodes"]) if "mesh" in node)
                channel(mesh, "weights", curve, "SCALAR")
            new_animations.append({"name": name, "channels": channels, "samplers": samplers})
        doc["animations"][:0] = new_animations
        size = len(self.data) + len(extra)
        doc["buffers"] = [dict(doc["buffers"][0], byteLength=size)]
        meta = json.dumps(doc, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
        meta += b" " * (-len(meta) % 4)
        header = struct.pack("<4sIII4s", b"glTF", 2, 28 + len(meta) + size, len(meta), b"JSON")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            try:
                f.writelines([header, meta, struct.pack("<I4s", size, b"BIN\0"), self.data, extra])
            except BaseException:
                path.unlink(missing_ok=True)
                raise
        return path

    def _array(self, index, kind):
        """Read a dense accessor for CPU skinning. Respect interleaved views."""
        doc = self.doc
        a = doc["accessors"][_index(index, doc["accessors"])]
        if (
            a["type"] != kind
            or "sparse" in a
            or "bufferView" not in a
            or a["componentType"] not in ((5121, 5123, 5125) if kind == "SCALAR" else (5121, 5123, 5126))
            or (kind == "SCALAR" and a.get("normalized"))
        ):
            raise ValueError("Foot Lock needs uncompressed dense skin attributes")
        view = doc["bufferViews"][_index(a["bufferView"], doc["bufferViews"])]
        if "EXT_meshopt_compression" in view.get("extensions", {}) or view["buffer"] != 0:
            raise ValueError("Foot Lock needs a plain embedded buffer")
        dtype = np.dtype({5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]])
        width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[kind]
        count = a["count"]
        stride = view.get("byteStride", width * dtype.itemsize)
        offset = a.get("byteOffset", 0)
        if (
            count <= 0
            or stride < width * dtype.itemsize
            or offset < 0
            or offset + (count - 1) * stride + width * dtype.itemsize > view["byteLength"]
            or view.get("byteOffset", 0) < 0
            or view.get("byteOffset", 0) + view["byteLength"] > self.doc["buffers"][0]["byteLength"]
        ):
            raise ValueError("Invalid skin buffer bounds")
        arr = np.ndarray(
            (count, width), dtype, self.data, view.get("byteOffset", 0) + offset, (stride, dtype.itemsize)
        )
        if a.get("normalized"):
            if dtype.kind != "u":
                raise ValueError("Invalid normalized accessor")
            arr = arr.astype(float) / np.iinfo(dtype).max
        if not np.isfinite(arr).all():
            raise ValueError("Non-finite skin data")
        return arr

    def skin(self, *, triangles=False):
        """Yield positions and four weights per vertex for skinned primitives."""
        slots = {i: j for j, i in enumerate(self.names)}
        for node in self.doc["nodes"]:
            if "skin" not in node:
                continue
            skin = self.doc["skins"][node["skin"]]
            if "inverseBindMatrices" not in skin:
                raise ValueError("Foot Lock needs inverse bind matrices")
            inv = self._array(skin["inverseBindMatrices"], "MAT4").reshape(-1, 4, 4).transpose(0, 2, 1)
            joints = skin["joints"]
            if len(inv) < len(joints):
                raise ValueError("Missing inverse bind matrices")
            palette = np.array([slots[i] for i in joints])
            matrices = np.zeros((len(slots), 4, 4))
            matrices[palette] = np.stack([self.world[i] for i in joints]) @ inv[: len(joints)]
            meshes = self.doc["meshes"]
            for prim in meshes[_index(node["mesh"], meshes)]["primitives"]:
                attr = prim["attributes"]
                if "JOINTS_1" in attr or "KHR_draco_mesh_compression" in prim.get("extensions", {}):
                    raise ValueError("Foot Lock needs uncompressed geometry with four weights per vertex")
                xyz = self._array(attr["POSITION"], "VEC3")
                js = self._array(attr["JOINTS_0"], "VEC4")
                ws = self._array(attr["WEIGHTS_0"], "VEC4")
                if (
                    len(js) != len(xyz)
                    or len(ws) != len(js)
                    or js.dtype.kind != "u"
                    or js.max() >= len(joints)
                    or ws.min() < 0
                    or not np.allclose(ws.sum(axis=1), 1, atol=0.01)
                ):
                    raise ValueError("Invalid joint indices or weights")
                values = xyz, palette[js], ws / ws.sum(axis=1, keepdims=True), matrices
                if not triangles:
                    yield values
                elif prim.get("mode", 4) == 4:
                    indices = (
                        self._array(prim["indices"], "SCALAR") if "indices" in prim else np.arange(len(xyz))
                    )
                    if indices.size % 3 or indices.max() >= len(xyz):
                        raise ValueError("Invalid skin triangle indices")
                    yield *values, indices.reshape(-1, 3)
