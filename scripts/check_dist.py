"""Verify the portable wheel and source archive without installing either one."""

import sys
import tarfile
import tomllib
import zipfile
from email.parser import BytesParser
from importlib.metadata import version
from pathlib import Path


def check_dist(folder):
    (wheel,) = folder.glob("kimodo_mlx-*-py3-none-any.whl")
    (source,) = folder.glob("kimodo_mlx-*.tar.gz")
    release = tomllib.loads(Path("pyproject.toml").read_text())["project"]["version"]
    assert release == version("kimodo-mlx")
    assert f"version: {release}" in Path("CITATION.cff").read_text().splitlines()
    prefix = f"kimodo_mlx-{release}"
    assert wheel.name == f"{prefix}-py3-none-any.whl"
    assert source.name == f"{prefix}.tar.gz"
    licenses = {"LICENSE", "LICENSE-APACHE", "NOTICE", "ATTRIBUTION.md"}
    with zipfile.ZipFile(wheel) as archive:
        assert archive.testzip() is None
        members = set(archive.namelist())
        meta = f"{prefix}.dist-info"
        assert {f"{meta}/licenses/{name}" for name in licenses} <= members
        assert f"{meta}/entry_points.txt" in members
        metadata = BytesParser().parsebytes(archive.read(f"{meta}/METADATA"))
        assert metadata["Version"] == release
        assert "tokenizers<1,>=0.22" in metadata.get_all("Requires-Dist")
        package = {p: archive.read(p) for p in members if p.startswith("kimodo_mlx/")}
        assert package == {
            str(p): p.read_bytes()
            for p in Path("kimodo_mlx").iterdir()
            if p.suffix in {".py", ".json", ".html"}
        }
    with tarfile.open(source) as archive:
        source_files = set()
        for member in archive:
            if member.isdir():
                continue
            assert member.isfile()
            assert member.name.startswith(prefix + "/")
            path = member.name.split("/", 1)[1]
            source_files.add(path)
            if path in package:
                assert archive.extractfile(member).read() == package[path]
        assert licenses | set(package) <= source_files
        assert {
            "uv.lock",
            "docs/PACKAGE.md",
            "tests/test_footwork.py",
            "tests/test_characters.py",
            "tests/test_rigify.py",
            "tests/unity/KimodoGroundTest.cs",
            "tests/test_rigs.py",
            "tests/test_vrm.py",
            "unity/Editor/KimodoHumanoid.cs",
            "unity/Editor/KimodoGeneric.cs",
            "unity/Editor/KimodoCalibrate.cs",
            "unity/Runtime/KimodoContacts.cs",
            "unity/Runtime/KimodoGround.cs",
            "unity/Runtime/KimodoSteps.cs",
            "unity/Runtime/KimodoSurface.cs",
            "examples/game-actions.json",
            "examples/action-editor.html",
            "tests/test_action_editor.py",
            "tests/test_pmx.py",
            "tests/test_smpl.py",
            "tests/test_topology.py",
            "tests/test_ground.py",
            "tests/test_limbs.py",
            "tests/test_clearance.py",
            "tests/test_crossings.py",
            "tests/test_clothing.py",
            "tests/test_intersections.py",
            "tests/test_cycles.py",
            "benchmarks/study.py",
            "benchmarks/analyze_study.py",
            "benchmarks/prompts.json",
            "tests/test_study.py",
        } <= source_files
        info = archive.extractfile(f"{prefix}/PKG-INFO").read()
        assert BytesParser().parsebytes(info)["Version"] == release
    for files in (members, source_files):
        assert {"kimodo_mlx/assets.json", "kimodo_mlx/viewer.html", "kimodo_mlx/cli.py"} <= files
        for path in files:
            assert not Path(path).is_absolute()
            parts = Path(path).parts
            assert not {"models", "outputs", "staging", ".git", ".venv", "__pycache__", ".."} & set(parts)
            assert Path(path).suffix not in {
                ".so",
                ".dylib",
                ".bin",
                ".gguf",
                ".safetensors",
                ".npz",
                ".npy",
                ".glb",
                ".vrm",
                ".pmx",
                ".fbx",
                ".blend",
                ".key",
                ".pem",
                ".gif",
                ".png",
                ".pt",
                ".pth",
                ".ckpt",
                ".mp4",
                ".bvh",
                ".zip",
            }, path
    print(f"Verified {wheel.name} and {source.name}")


if __name__ == "__main__":
    check_dist(Path(sys.argv[1]))
