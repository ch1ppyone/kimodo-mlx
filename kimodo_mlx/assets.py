"""Downloads require the download command or an explicit demo --download flag."""

import hashlib
import json
import os
import shutil
from pathlib import Path
from urllib.request import urlopen

LOCK = json.loads(Path(__file__).with_suffix(".json").read_text())
MODELS = ("soma-rp-v1.2", "soma-rp-ardyrep-v1.2")
QWEN = ("qwen", "ubaada")
TEXT = ("encoder", "tokenizer", "supervised")
GGUF = "Llama-3-Kimodo-BF16.gguf"


def path(base, name):
    return Path(base) / LOCK[name]["repo"]


def matches(p, size, digest):
    if not p.is_file() or p.stat().st_size != size:
        return False
    if digest.startswith("git:"):
        return hashlib.sha1(f"blob {size}\0".encode() + p.read_bytes()).hexdigest() == digest[4:]
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def ensure(base, names, *, fetch=False):
    base = Path(base)
    if fetch:
        base.mkdir(parents=True, exist_ok=True)
    missing = []
    for name in names:
        for f, (size, digest) in LOCK[name]["files"].items():
            dst = path(base, name) / f
            if not matches(dst, size, digest):
                missing.append((name, f, dst, size, digest))
    if not missing:
        return
    if not fetch:
        option = " --text-encoder qwen" if any(name in QWEN for name in names) else ""
        raise ValueError(f"Missing or corrupt file {missing[0][2]}. Run kimodo-mlx download{option}.")
    needed = sum(x[3] for x in missing)
    free = shutil.disk_usage(base).free
    print(f"Downloading {needed / 1e9:.3f} GB, available {free / 1e9:.2f} GB")
    if free < needed + 256 * 1024**2:
        raise OSError("Insufficient free space in model directory")
    for name, f, dst, size, digest in missing:
        spec = LOCK[name]
        dst.parent.mkdir(exist_ok=True, parents=True)
        try:
            if name == "soma":
                url = f"https://raw.githubusercontent.com/{spec['repo']}/{spec['revision']}/kimodo/{f}"
                tmp = dst.with_suffix(".partial")
                with urlopen(url, timeout=60) as response:
                    tmp.write_bytes(response.read(size + 1))
                if not matches(tmp, size, digest):
                    raise ValueError(f"Hash mismatch for {tmp}")
                tmp.replace(dst)
            else:
                os.environ.setdefault("HF_XET_CACHE", str(base.resolve() / ".xet"))
                from huggingface_hub import hf_hub_download

                hf_hub_download(
                    spec["repo"],
                    f,
                    revision=spec["revision"],
                    local_dir=path(base, name),
                    force_download=dst.exists(),
                )
        except Exception as exc:
            raise OSError(
                f"Download failed for {dst}. Check connectivity, HF access and free space. Retry to resume. {exc}"
            ) from exc
        if not matches(dst, size, digest):
            raise ValueError(f"Integrity check failed: {dst}")


def text_assets(text_encoder):
    if text_encoder == "qwen":
        return QWEN
    if text_encoder == "llama":
        return TEXT
    raise ValueError("Expected text_encoder='llama' or 'qwen'")


def encoder_variant(text_encoder, encoder, encoder_bits, stream_encoder, adapter_bits):
    text_assets(text_encoder)
    if encoder is not None and encoder not in ("fp32", "fp16", "bf16", "int8", "int4", "none"):
        raise ValueError("Unsupported text encoder")
    if encoder_bits is not None:
        if encoder_bits not in (4, 8) or encoder not in (None, "bf16"):
            raise ValueError("Choose either an encoder precision or 4/8 encoder bits")
        encoder = f"int{encoder_bits}"
    if adapter_bits is not None and (text_encoder != "qwen" or adapter_bits not in (4, 8)):
        raise ValueError("Adapter bits require Qwen and 4 or 8 bits")
    if encoder == "none" and (stream_encoder or text_encoder == "qwen"):
        raise ValueError("This mode requires text")
    if text_encoder == "llama" and encoder == "fp16":
        raise ValueError("FP16 text encoding requires Qwen")
    return encoder or "bf16"
