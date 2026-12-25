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
    if path.suffix.lower() != ".glb":
        raise ValueError("Supply a rigged .glb character. Convert Mixamo FBX to GLB first.")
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
        or not np.allclose((matrix[:3, :3].T @ matrix[:3, :3]) / scale**2, np.eye(3), atol=1e-5)
        or np.linalg.det(matrix[:3, :3]) <= 0
    ):
        raise ValueError("Apply non-uniform, zero or reflected bone scales before export")
    return matrix


class Character:
    """One skin in a self-contained GLB. Keep all existing clips and binary offsets."""

    def __init__(self, path):
        self.path = Path(path)
        try:
            self._load()
        except (AttributeError, IndexError, KeyError, TypeError, OverflowError) as exc:
            raise ValueError(f"Malformed GLB character ({exc})") from exc

    def _load(self):
        doc, self.data = _read(self.path)
        self.doc = doc
        nodes = doc["nodes"]
        if len(doc.get("skins", [])) != 1 or not any(n.get("skin") == 0 and "mesh" in n for n in nodes):
            raise ValueError("Expected a character with one skin attached to a mesh")
        for node in nodes:
            if node.get("skin") == 0:
                _index(node["mesh"], doc["meshes"])
        joints = doc["skins"][0]["joints"]
        self.names = {i: nodes[_index(i, nodes)].get("name", "") for i in joints}
        if not all(isinstance(n, str) for n in self.names.values()):
            raise ValueError("Expected string bone names")
        if len(self.names) != len(joints):
            raise ValueError("Duplicate skin joint")
        self.parent = {}
        for i, node in enumerate(nodes):
            for child in node.get("children", []):
                if _index(child, nodes) in self.parent:
                    raise ValueError("A glTF node cannot have two parents")
                self.parent[child] = i
        self.world = {None: np.eye(4)}
        for joint in joints:
            chain = []
            while joint not in self.world:
                if len(chain) >= 512:
                    raise ValueError("Cyclic or too deep GLB hierarchy")
                chain.append(joint)
                joint = self.parent.get(joint)
            for i in reversed(chain):
                self.world[i] = self.world[self.parent.get(i)] @ _local(nodes[i])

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

    def write(self, output, hips, actions):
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
                item.update(min=[0.0], max=[float(values[-1])])
            doc["bufferViews"].append(view)
            doc["accessors"].append(item)
            extra.extend(values.tobytes())
            return len(doc["accessors"]) - 1

        def channel(i, prop, values, kind):
            node = doc["nodes"][i]
            if "matrix" in node:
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
            samplers.append({"input": times, "output": accessor(values, kind), "interpolation": "LINEAR"})

        new_animations = []
        for name, take in actions.items():
            translation, rotations = take.translation, take.rotations
            times = accessor(np.arange(len(translation)) / 30, "SCALAR")
            channels, samplers = [], []
            channel(hips, "translation", translation, "VEC3")
            qs = quaternions(np.stack(list(rotations.values()), axis=1))
            for i, values in zip(rotations, qs.transpose(1, 0, 2), strict=True):
                channel(i, "rotation", values, "VEC4")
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
            or a["componentType"] not in (5121, 5123, 5126)
        ):
            raise ValueError("Foot Lock needs uncompressed dense skin attributes")
        view = doc["bufferViews"][_index(a["bufferView"], doc["bufferViews"])]
        if "EXT_meshopt_compression" in view.get("extensions", {}) or view["buffer"] != 0:
            raise ValueError("Foot Lock needs a plain embedded buffer")
        dtype = np.dtype({5121: "u1", 5123: "<u2", 5126: "<f4"}[a["componentType"]])
        width = {"VEC3": 3, "VEC4": 4, "MAT4": 16}[kind]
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

    def skin(self):
        """Yield positions and four weights per vertex for skinned primitives."""
        skin = self.doc["skins"][0]
        if "inverseBindMatrices" not in skin:
            raise ValueError("Foot Lock needs inverse bind matrices")
        inv = self._array(skin["inverseBindMatrices"], "MAT4").reshape(-1, 4, 4).transpose(0, 2, 1)
        if len(inv) < len(self.names):
            raise ValueError("Missing inverse bind matrices")
        matrices = np.stack([self.world[i] for i in self.names]) @ inv[: len(self.names)]
        for node in self.doc["nodes"]:
            if node.get("skin") != 0:
                continue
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
                    or js.max() >= len(matrices)
                    or ws.min() < 0
                    or not np.allclose(ws.sum(axis=1), 1, atol=0.01)
                ):
                    raise ValueError("Invalid joint indices or weights")
                yield xyz, js, ws / ws.sum(axis=1, keepdims=True), matrices
