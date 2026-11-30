from __future__ import annotations

import hashlib
import lzma
import os
import shutil
import tempfile
import threading
from pathlib import Path
from typing import NamedTuple

folder = os.path.dirname(__file__)  # huggingface

_CHUNK_SIZE = 1024 * 1024
_ASSET_LOCK = threading.RLock()


class Token:
    wan_compress = os.path.join(folder, "wan.tokenizer.json.xz")
    wan_t2v = os.path.join(folder, "Wan-AI", "Wan2.1-T2V-14B", "tokenizer", "tokenizer.json")
    wan_i2v = os.path.join(folder, "Wan-AI", "Wan2.1-I2V-14B", "tokenizer", "tokenizer.json")

    neta_compress = os.path.join(folder, "neta.tokenizer.json.xz")
    neta_lumina = os.path.join(folder, "neta-art", "Neta-Lumina", "tokenizer", "tokenizer.json")

    pid = os.path.join(folder, "nvidia", "PiD", "tokenizer", "tokenizer.json")

    z_compress = os.path.join(folder, "z.tokenizer.json.xz")
    z_image = os.path.join(folder, "Tongyi-MAI", "Z-Image-Turbo", "tokenizer", "tokenizer.json")

    f2_4b = os.path.join(folder, "black-forest-labs", "FLUX.2-klein-4B", "tokenizer", "tokenizer.json")
    f2_9b = os.path.join(folder, "black-forest-labs", "FLUX.2-klein-9B", "tokenizer", "tokenizer.json")

    anima = os.path.join(folder, "circlestone-labs", "Anima", "tokenizer", "tokenizer.json")

    ernie_compress = os.path.join(folder, "ernie.tokenizer.json.xz")
    ernie = os.path.join(folder, "baidu", "ERNIE-Image", "tokenizer", "tokenizer.json")

    flux2_dev_compress = os.path.join(folder, "flux2dev.tokenizer.json.xz")
    flux2_dev = os.path.join(folder, "black-forest-labs", "FLUX.2-dev", "tokenizer", "tokenizer.json")

    fibo_compress = os.path.join(folder, "fibo.tokenizer.json.xz")
    fibo = os.path.join(folder, "briaai", "FIBO", "tokenizer", "tokenizer.json")

    moss_compress = os.path.join(folder, "moss.tokenizer.json.xz")
    moss = os.path.join(folder, "OpenMOSS-Team", "MOSS-Image-SFT", "tokenizer", "tokenizer.json")

    # Remi: Anima-3.8B's second text encoder
    qwen35_compress = os.path.join(folder, "qwen35.tokenizer.json.xz")
    qwen35 = os.path.join(folder, "Qwen", "Qwen3.5-4B", "tokenizer", "tokenizer.json")


class sha256:
    wan = "20a46ac256746594ed7e1e3ef733b83fbc5a6f0922aa7480eda961743de080ef"
    # https://huggingface.co/Wan-AI/Wan2.1-T2V-14B-Diffusers/blob/main/tokenizer/tokenizer.json

    neta = "3f289bc05132635a8bc7aca7aa21255efd5e18f3710f43e3cdb96bcd41be4922"
    # https://huggingface.co/neta-art/Neta-Lumina-diffusers/blob/main/tokenizer/tokenizer.json

    z = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
    # https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/blob/main/tokenizer/tokenizer.json

    f2 = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
    # https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/blob/main/tokenizer/tokenizer.json

    ernie = "577575622324b2e099e2648be26bdeb5e5815ffe66d7004e9e3ddbf421db6bf1"
    # https://huggingface.co/baidu/ERNIE-Image/blob/main/tokenizer/tokenizer.json

    flux2_dev = "b76085f9923309d873994d444989f7eb6ec074b06f25b58f1e8d7b7741070949"
    # https://huggingface.co/black-forest-labs/FLUX.2-dev/blob/main/tokenizer/tokenizer.json (Mistral Small 3.2 Tekken)

    fibo = "7b6a500b662a34eb3f0374db856ba4ad7de4c81040571d78dc0d357238930005"
    # https://huggingface.co/briaai/FIBO/blob/main/tokenizer/tokenizer.json (SmolLM3-3B, the Llama 3 vocabulary)

    moss = "0a04a9fd30a9fd98e9ce0328986f698c66329c3e4367bed61586f2be0a9b2bec"
    # https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT/blob/main/tokenizer/tokenizer.json

    qwen35 = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
    # https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/tokenizer.json

    clip_vocab = "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349"
    qwen_image_vocab = "87a257b04b17642a0688c98cd1df89c398bda4fee532d6f88b38a659ecb4ac8d"
    z_vocab = "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"
    moss_vocab = "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003"

    clip_merges = "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a"
    qwen2_merges = "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5"
    moss_merges = "a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d"


class Asset(NamedTuple):
    rel_dir: str
    filename: str
    archive: str
    sha256: str


_CLIP_VOCAB_ARCHIVE = os.path.join(folder, "clip.vocab.json.xz")
_QWEN_IMAGE_VOCAB_ARCHIVE = os.path.join(folder, "qwen_image.vocab.json.xz")
_Z_VOCAB_ARCHIVE = os.path.join(folder, "z.vocab.json.xz")
_MOSS_VOCAB_ARCHIVE = os.path.join(folder, "moss.vocab.json.xz")

_CLIP_MERGES_ARCHIVE = os.path.join(folder, "clip.merges.txt.xz")
_QWEN2_MERGES_ARCHIVE = os.path.join(folder, "qwen2.merges.txt.xz")
_MOSS_MERGES_ARCHIVE = os.path.join(folder, "moss.merges.txt.xz")

_CLIP_DIRS = (
    "CabalResearch/Mugen/tokenizer",
    "CabalResearch/Mugen/tokenizer_2",
    "black-forest-labs/FLUX.1-dev/tokenizer",
    "black-forest-labs/FLUX.1-schnell/tokenizer",
    "diffusers/stable-diffusion-xl-1.0-inpainting-0.1/tokenizer",
    "diffusers/stable-diffusion-xl-1.0-inpainting-0.1/tokenizer_2",
    "runwayml/stable-diffusion-inpainting/tokenizer",
    "runwayml/stable-diffusion-v1-5/tokenizer",
    "stabilityai/stable-diffusion-3.5-large/tokenizer",
    "stabilityai/stable-diffusion-3.5-large/tokenizer_2",
    "stabilityai/stable-diffusion-xl-base-1.0/tokenizer",
    "stabilityai/stable-diffusion-xl-base-1.0/tokenizer_2",
    "stabilityai/stable-diffusion-xl-refiner-1.0/tokenizer",
)

_QWEN_IMAGE_DIRS = (
    "Qwen/Qwen-Image-2.1/tokenizer",
    "Qwen/Qwen-Image/tokenizer",
    "black-forest-labs/FLUX.3-Image-Klein/tokenizer",
    "briaai/Fibo-2.0-dev/tokenizer",
    "krea/Krea-2-Raw/tokenizer",
)

_Z_DIRS = (
    "Tongyi-MAI/Z-Image-Turbo/tokenizer",
    "black-forest-labs/FLUX.2-klein-4B/tokenizer",
    "black-forest-labs/FLUX.2-klein-9B/tokenizer",
    "circlestone-labs/Anima/tokenizer",
)

ASSETS: tuple[Asset, ...] = (
    Asset("Wan-AI/Wan2.1-T2V-14B/tokenizer", "tokenizer.json", Token.wan_compress, sha256.wan),
    Asset("Wan-AI/Wan2.1-I2V-14B/tokenizer", "tokenizer.json", Token.wan_compress, sha256.wan),
    Asset("neta-art/Neta-Lumina/tokenizer", "tokenizer.json", Token.neta_compress, sha256.neta),
    Asset("nvidia/PiD/tokenizer", "tokenizer.json", Token.neta_compress, sha256.neta),
    Asset("Tongyi-MAI/Z-Image-Turbo/tokenizer", "tokenizer.json", Token.z_compress, sha256.z),
    Asset("black-forest-labs/FLUX.2-klein-4B/tokenizer", "tokenizer.json", Token.z_compress, sha256.f2),
    Asset("black-forest-labs/FLUX.2-klein-9B/tokenizer", "tokenizer.json", Token.z_compress, sha256.f2),
    Asset("circlestone-labs/Anima/tokenizer", "tokenizer.json", Token.z_compress, sha256.f2),
    Asset("baidu/ERNIE-Image/tokenizer", "tokenizer.json", Token.ernie_compress, sha256.ernie),
    Asset("black-forest-labs/FLUX.2-dev/tokenizer", "tokenizer.json", Token.flux2_dev_compress, sha256.flux2_dev),
    Asset("briaai/FIBO/tokenizer", "tokenizer.json", Token.fibo_compress, sha256.fibo),
    Asset("OpenMOSS-Team/MOSS-Image-SFT/tokenizer", "tokenizer.json", Token.moss_compress, sha256.moss),
    Asset("Qwen/Qwen3.5-4B/tokenizer", "tokenizer.json", Token.qwen35_compress, sha256.qwen35),
    *(Asset(d, "vocab.json", _CLIP_VOCAB_ARCHIVE, sha256.clip_vocab) for d in _CLIP_DIRS),
    *(Asset(d, "vocab.json", _QWEN_IMAGE_VOCAB_ARCHIVE, sha256.qwen_image_vocab) for d in _QWEN_IMAGE_DIRS),
    *(Asset(d, "vocab.json", _Z_VOCAB_ARCHIVE, sha256.z_vocab) for d in _Z_DIRS),
    Asset("OpenMOSS-Team/MOSS-Image-SFT/tokenizer", "vocab.json", _MOSS_VOCAB_ARCHIVE, sha256.moss_vocab),
    *(Asset(d, "merges.txt", _CLIP_MERGES_ARCHIVE, sha256.clip_merges) for d in _CLIP_DIRS),
    *(Asset(d, "merges.txt", _QWEN2_MERGES_ARCHIVE, sha256.qwen2_merges) for d in (*_QWEN_IMAGE_DIRS, *_Z_DIRS)),
    Asset("OpenMOSS-Team/MOSS-Image-SFT/tokenizer", "merges.txt", _MOSS_MERGES_ARCHIVE, sha256.moss_merges),
)

_DIR_ASSETS: dict[str, tuple[Asset, ...]] = {}
for _asset in ASSETS:
    _DIR_ASSETS[_asset.rel_dir] = (*_DIR_ASSETS.get(_asset.rel_dir, ()), _asset)


def _file_sha256(path: str | os.PathLike[str]) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as file:
        while chunk := file.read(_CHUNK_SIZE):
            hasher.update(chunk)
    return hasher.hexdigest()


def decompress(source: str, target: str, expected_sha256: str | None = None):
    target_path = os.fspath(target)
    target_dir = os.path.dirname(os.path.abspath(target_path))
    os.makedirs(target_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=f".{os.path.basename(target_path)}.", suffix=".tmp", dir=target_dir)
    try:
        hasher = hashlib.sha256()
        with os.fdopen(fd, "wb") as output_file, lzma.open(source, "rb") as input_file:
            while chunk := input_file.read(_CHUNK_SIZE):
                hasher.update(chunk)
                output_file.write(chunk)
        digest = hasher.hexdigest()
        if expected_sha256 is not None and digest != expected_sha256:
            raise ValueError(f"SHA-256 mismatch decompressing {source} -> {target_path}: expected {expected_sha256}, got {digest}")
        os.chmod(tmp_path, 0o644)
        try:
            os.replace(tmp_path, target_path)
        except PermissionError:
            if expected_sha256 is not None and os.path.isfile(target_path) and _file_sha256(target_path) == expected_sha256:
                return
            raise
    finally:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def compress(source: str, target: str):
    with open(source, "rb") as input_file, lzma.open(target, "wb") as output_file:
        while chunk := input_file.read(_CHUNK_SIZE):
            output_file.write(chunk)


def _ensure_file(source: str, target: str, expected_sha256: str) -> None:
    with _ASSET_LOCK:
        if os.path.isfile(target) and _file_sha256(target) == expected_sha256:
            return
        decompress(source, target, expected_sha256=expected_sha256)


def _atomic_copy_file(source: Path, target: Path) -> None:
    os.makedirs(target.parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    os.close(fd)
    try:
        shutil.copy2(source, tmp_path)
        try:
            os.replace(tmp_path, target)
        except PermissionError:
            if target.is_file():
                return
            raise
    finally:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def process():
    base = Path(folder)
    for asset in ASSETS:
        target = base.joinpath(*asset.rel_dir.split("/"), asset.filename)
        _ensure_file(asset.archive, str(target), asset.sha256)


def prepare_tokenizer_dir(
    tokenizer_dir: str | os.PathLike[str],
    scratch_dir: str | os.PathLike[str] | None = None,
) -> str:
    src_dir = Path(os.path.abspath(tokenizer_dir))
    try:
        rel_dir = src_dir.resolve().relative_to(Path(folder).resolve()).as_posix()
    except ValueError:
        rel_dir = ""
    assets = _DIR_ASSETS.get(rel_dir, ())

    if scratch_dir is None:
        for asset in assets:
            _ensure_file(asset.archive, str(src_dir / asset.filename), asset.sha256)
        return str(src_dir)

    dst_dir = Path(os.path.abspath(scratch_dir))
    os.makedirs(dst_dir, exist_ok=True)
    managed = {asset.filename for asset in assets}
    with _ASSET_LOCK:
        if src_dir.is_dir():
            for entry in src_dir.iterdir():
                if entry.is_file() and entry.name not in managed and not entry.name.endswith(".tmp"):
                    _atomic_copy_file(entry, dst_dir / entry.name)
        for asset in assets:
            _ensure_file(asset.archive, str(dst_dir / asset.filename), asset.sha256)
    return str(dst_dir)


def ensure_tokenizer(tokenizer_dir: str | os.PathLike[str]) -> str:
    return prepare_tokenizer_dir(tokenizer_dir, scratch_dir=None)


def compare_sha256(path: str, target: str):
    digest = _file_sha256(path)
    if digest != target:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {target}, got {digest}")
