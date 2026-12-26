"""Experimental PMX 2.0/2.1 to embedded glTF. Import the rest mesh and skeleton only.

Use 8 cm per MMD unit. SDEF and QDEF retain their bone weights with linear skinning.
No external textures, toon shading, morphs, IK constraints or physics are evaluated.
Format reference: https://gist.github.com/hakanai/d442724ac3728c1b50e50f7d1df65e1b
"""

import struct
from pathlib import Path

import numpy as np

_SCALE = np.array([0.08, 0.08, -0.08])


class _Reader:
    def __init__(self, path):
        if path.stat().st_size > 256 * 1024**2:
            raise ValueError("PMX file exceeds 256 MiB")
        self.raw = memoryview(path.read_bytes())
        self.pos = 0
        magic, version, size = self.unpack("4sfB")
        if magic != b"PMX " or version not in (2.0, float(np.float32(2.1))) or size != 8:
            raise ValueError("Expected PMX 2.0 or 2.1 with eight globals")
        encoding, extra, *widths = self.unpack("8B")
        if encoding > 1 or extra > 4 or any(n not in (1, 2, 4) for n in widths):
            raise ValueError("Invalid PMX encoding, UV channels or index width")
        self.encoding = ("utf-16-le", "utf-8")[encoding]
        self.extra = extra
        self.v21 = version > 2
        self.vertex_size = widths[0]
        codes = {1: "b", 2: "h", 4: "i"}
        self.tex, self.bone = codes[widths[1]], codes[widths[3]]

    def read(self, n):
        start = self.pos
        if n < 0 or start + n > len(self.raw):
            raise ValueError("Truncated PMX data")
        self.pos += n
        return self.raw[start : self.pos]

    def unpack(self, fmt):
        return struct.unpack("<" + fmt, self.read(struct.calcsize("<" + fmt)))

    def count(self, limit, stride=1):
        (n,) = self.unpack("i")
        if not 0 <= n <= limit or n * stride > len(self.raw) - self.pos:
            raise ValueError("Invalid or truncated PMX section")
        return n

    def text(self):
        return bytes(self.read(self.count(1 << 20))).decode(self.encoding)

    def name(self):
        local, universal = self.text(), self.text()
        return local or universal

    def index(self, fmt, count, *, optional=False):
        (i,) = self.unpack(fmt)
        if not (-1 if optional else 0) <= i < count:
            raise ValueError("Invalid PMX index")
        return i


def _vertices(r):
    n = r.count(1_000_000, 38 + 16 * r.extra)
    vertices = np.empty((n, 8), "<f4")
    joints = np.zeros((n, 4), "<i4")
    weights = np.zeros((n, 4), "<f4")
    for i in range(n):
        vertices[i] = r.unpack("8f")
        r.read(16 * r.extra)
        (kind,) = r.unpack("B")
        if kind == 0:
            (joints[i, 0],) = r.unpack(r.bone)
            weights[i, 0] = 1
        elif kind in (1, 3):
            a, b, w = r.unpack(2 * r.bone + "f")
            joints[i, :2] = a, b
            weights[i, :2] = w, 1 - w
            if kind == 3:
                r.read(36)  # SDEF C, R0, R1
        elif kind == 2 or (kind == 4 and r.v21):
            joints[i] = r.unpack(4 * r.bone)
            weights[i] = r.unpack("4f")
        else:
            raise ValueError("Unsupported PMX vertex deformation")
        r.read(4)  # Edge scale
    if not n or not np.isfinite(vertices).all():
        raise ValueError("Empty or non-finite PMX geometry")
    if not np.isfinite(weights).all() or np.any((weights < 0) | (weights > 1)):
        raise ValueError("Invalid PMX skin weights")
    if np.any((joints < -1) | ((joints == -1) & (weights > 0))):
        raise ValueError("Invalid PMX joint influence")
    # glTF requires each nonzero influence to refer to a distinct joint.
    for j in range(1, 4):
        for k in range(j):
            same = joints[:, j] == joints[:, k]
            weights[same, k] += weights[same, j]
            weights[same, j] = 0
    totals = weights.sum(axis=1, keepdims=True)
    if np.any(totals <= 0):
        raise ValueError("Unweighted PMX vertex")
    weights /= totals
    vertices[:, :3] *= _SCALE
    normals = vertices[:, 3:6]
    normals[:, 2] *= -1
    lengths = np.linalg.norm(normals.astype(float), axis=1, keepdims=True)
    if np.any(lengths == 0):
        raise ValueError("Zero PMX normal")
    normals /= lengths
    return vertices, joints, weights


def _materials(r, count):
    textures = r.count(65536, 4)
    for _ in range(textures):
        r.read(r.count(1 << 20))  # Never interpret a texture path on the host filesystem.
    materials = []
    used = 0
    for _ in range(r.count(4096, 70)):
        name = r.name()
        rgba = r.unpack("4f")
        if not np.isfinite(rgba).all():
            raise ValueError("Non-finite PMX color")
        r.read(28)  # Specular, power and ambient
        (flags,) = r.unpack("B")
        if flags & 0xC0:
            raise ValueError("PMX point and line materials are unsupported")
        r.read(20)
        r.index(r.tex, textures, optional=True)
        r.index(r.tex, textures, optional=True)
        mode, shared = r.unpack("BB")
        if mode > 3 or shared > 1:
            raise ValueError("Invalid PMX material mode")
        if shared:
            r.index("B", 10)
        else:
            r.index(r.tex, textures, optional=True)
        r.text()
        (size,) = r.unpack("i")
        if size < 0 or size % 3 or used + size > count:
            raise ValueError("Invalid PMX material surface range")
        if size:
            color = np.clip(rgba, 0, 1).tolist()
            material = {
                "name": name,
                "doubleSided": bool(flags & 1),
                "pbrMetallicRoughness": {"baseColorFactor": color, "metallicFactor": 0.0},
            }
            if color[3] < 1:
                material["alphaMode"] = "BLEND"
            materials.append((material, slice(used, used + size)))
        used += size
    if used != count:
        raise ValueError("PMX materials do not cover all triangles")
    return materials


def _bones(r):
    n = r.count(65535, 28)
    nodes = []
    parents = []
    positions = np.empty((n, 3))
    for i in range(n):
        nodes.append({"name": r.name()})
        positions[i] = r.unpack("3f")
        parents.append(r.index(r.bone, n, optional=True))
        _, flags = r.unpack("iH")
        if flags & 1:
            r.index(r.bone, n, optional=True)
        else:
            r.read(12)
        if flags & 0x0300:
            r.index(r.bone, n)
            r.read(4)
        if flags & 0x0400:
            r.read(12)
        if flags & 0x0800:
            r.read(24)
        if flags & 0x2000:
            r.read(4)
        if flags & 0x0020:
            r.index(r.bone, n)
            r.read(8)
            for _ in range(r.count(65535, 2)):
                r.index(r.bone, n)
                if r.index("B", 2):
                    r.read(24)
    if not n or not np.isfinite(positions).all():
        raise ValueError("Empty or non-finite PMX skeleton")
    positions *= _SCALE
    # PMX stores absolute joint positions. glTF nodes need parent-relative translations.
    nodes.append({"name": "PMX Armature"})
    for i, parent in enumerate(parents):
        nodes[parent].setdefault("children", []).append(i)
        local = positions[i] if parent == -1 else positions[i] - positions[parent]
        nodes[i]["translation"] = local.tolist()
    pending = [(n, 0)]
    visited = 0
    while pending:
        i, depth = pending.pop()
        if depth >= 512:
            raise ValueError("PMX bone hierarchy too deep")
        visited += 1
        pending.extend((child, depth + 1) for child in nodes[i].get("children", []))
    if visited != n + 1:
        raise ValueError("Cycle in PMX bone hierarchy")
    inverse = np.tile(np.eye(4, dtype="<f4"), (n, 1, 1))
    inverse[:, 3, :3] = -positions  # glTF stores MAT4 column-major.
    return nodes, inverse


def load(path: Path):
    """Return a self-contained glTF document and its binary buffer, without writing files."""
    r = _Reader(path)
    name = r.name()
    r.text()
    r.text()
    vertices, joints, weights = _vertices(r)
    count = r.count(3_000_000, r.vertex_size)
    faces = np.frombuffer(r.read(count * r.vertex_size), dtype=f"<u{r.vertex_size}")
    if not count or count % 3 or faces.max() >= len(vertices):
        raise ValueError("Invalid PMX triangle indices")
    materials = _materials(r, count)
    nodes, inverse = _bones(r)
    # Later sections (morphs, display frames and physics) are never evaluated.
    r.read(20 if r.v21 else 16)  # At least their section counts must fit.
    if joints.max() >= len(inverse):
        raise ValueError("PMX vertex references a missing bone")
    joints[weights == 0] = 0
    joints = joints.astype("<u2")
    data = bytearray()
    accessors, views, primitives = [], [], []

    def store(values, kind, component=5126, bounds=False):
        i = len(views)
        views.append({"buffer": 0, "byteOffset": len(data), "byteLength": values.nbytes})
        data.extend(values.tobytes())
        accessor = {"bufferView": i, "componentType": component, "type": kind, "count": len(values)}
        if bounds:
            accessor.update(min=values.min(axis=0).tolist(), max=values.max(axis=0).tolist())
        accessors.append(accessor)
        return i

    for i, (_, span) in enumerate(materials):
        # Compact each material's vertex set. Reverse winding after reflecting Z.
        ids, indices = np.unique(faces[span], return_inverse=True)
        attributes = {
            "POSITION": store(vertices[ids, :3], "VEC3", bounds=True),
            "NORMAL": store(vertices[ids, 3:6], "VEC3"),
            "TEXCOORD_0": store(vertices[ids, 6:], "VEC2"),
            "JOINTS_0": store(joints[ids], "VEC4", 5123),
            "WEIGHTS_0": store(weights[ids], "VEC4"),
        }
        triangles = indices.reshape(-1, 3)[:, [0, 2, 1]].flatten().astype("<u4")
        primitives.append(
            {"attributes": attributes, "indices": store(triangles, "SCALAR", 5125), "material": i}
        )
    root = len(inverse)
    nodes.append({"mesh": 0, "skin": 0, "name": name})
    doc = {
        "asset": {"version": "2.0", "generator": "Kimodo MLX experimental PMX import"},
        "scene": 0,
        "scenes": [{"nodes": [root, root + 1]}],
        "nodes": nodes,
        "skins": [
            {"joints": list(range(root)), "skeleton": root, "inverseBindMatrices": store(inverse, "MAT4")}
        ],
        "meshes": [{"primitives": primitives}],
        "materials": [material for material, _ in materials],
        "buffers": [{"byteLength": len(data)}],
        "bufferViews": views,
        "accessors": accessors,
    }
    return doc, bytes(data)
