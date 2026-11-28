"""Tests for deduplicated HuggingFace tokenizer archives and atomic preparation."""

from __future__ import annotations

import hashlib
import lzma
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from backend.huggingface import (
    ASSETS,
    Token,
    compare_sha256,
    decompress,
    ensure_tokenizer,
    folder,
    prepare_tokenizer_dir,
    sha256,
)

HF_ROOT = Path(folder)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def test_assets_archives_exist_and_match_sha256():
    assert len(ASSETS) == 51
    assert sum(asset.filename == "tokenizer.json" for asset in ASSETS) == 11
    assert sum(asset.filename == "vocab.json" for asset in ASSETS) == 20
    assert sum(asset.filename == "merges.txt" for asset in ASSETS) == 20

    checked_archives: dict[str, str] = {}
    for asset in ASSETS:
        archive_path = Path(asset.archive)
        assert archive_path.is_file(), asset.archive
        if asset.archive not in checked_archives:
            with lzma.open(archive_path, "rb") as stream:
                checked_archives[asset.archive] = _sha256_bytes(stream.read())
        assert checked_archives[asset.archive] == asset.sha256, asset

    compress_attrs = [name for name in vars(Token) if name.endswith("_compress")]
    target_attrs = [name for name in vars(Token) if not name.startswith("_") and not name.endswith("_compress")]
    assert len(compress_attrs) == 6
    assert len(target_attrs) == 11


@pytest.mark.parametrize(
    ("rel_dir", "cls_name", "probe_text", "expected_token"),
    [
        ("runwayml/stable-diffusion-inpainting/tokenizer", "CLIPTokenizer", "a red fox", None),
        ("black-forest-labs/FLUX.1-schnell/tokenizer", "CLIPTokenizer", "a red fox", None),
        ("black-forest-labs/FLUX.3-Image-Klein/tokenizer", "Qwen2Tokenizer", "<|im_start|>user\nhi<|im_end|>", 151644),
        ("circlestone-labs/Anima/tokenizer", "Qwen2Tokenizer", "a red fox", None),
        ("OpenMOSS-Team/MOSS-Image-SFT/tokenizer", "Qwen2Tokenizer", "a red fox", None),
    ],
)
def test_prepare_tokenizer_dir_loads_with_transformers(tmp_path, rel_dir, cls_name, probe_text, expected_token):
    transformers = pytest.importorskip("transformers")
    tokenizer_cls = getattr(transformers, cls_name)

    src_dir = HF_ROOT / rel_dir
    scratch = tmp_path / "prepared"
    prepared = Path(prepare_tokenizer_dir(src_dir, scratch))
    assert prepared == scratch.resolve() or prepared == scratch

    tokenizer = tokenizer_cls.from_pretrained(str(prepared), local_files_only=True)
    encoded = tokenizer.encode(probe_text)
    assert encoded
    if expected_token is not None:
        assert expected_token in encoded


def test_ensure_tokenizer_is_safe_noop_outside_huggingface(tmp_path):
    external = tmp_path / "custom_tokenizer"
    external.mkdir()
    vocab = external / "vocab.json"
    merges = external / "merges.txt"
    vocab.write_text('{"a": 0}', encoding="utf-8")
    merges.write_text("#version: 0.2\n", encoding="utf-8")

    result = ensure_tokenizer(external)
    assert Path(result) == external
    assert vocab.read_text(encoding="utf-8") == '{"a": 0}'
    assert merges.read_text(encoding="utf-8") == "#version: 0.2\n"

    missing = tmp_path / "does_not_exist"
    assert Path(ensure_tokenizer(missing)) == missing
    assert not missing.exists()


def test_prepare_tokenizer_dir_heals_corrupted_file_and_cleans_bad_decompress(tmp_path):
    src_dir = HF_ROOT / "black-forest-labs/FLUX.1-schnell/tokenizer"
    scratch = tmp_path / "heal"
    prepare_tokenizer_dir(src_dir, scratch)

    vocab_path = scratch / "vocab.json"
    assert _sha256_file(vocab_path) == sha256.clip_vocab

    vocab_path.write_bytes(b"corrupted-payload")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        compare_sha256(str(vocab_path), sha256.clip_vocab)

    prepare_tokenizer_dir(src_dir, scratch)
    assert _sha256_file(vocab_path) == sha256.clip_vocab

    bad_target = tmp_path / "bad" / "vocab.json"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        decompress(str(HF_ROOT / "clip.vocab.json.xz"), str(bad_target), expected_sha256="0" * 64)
    assert not bad_target.exists()
    assert not list(bad_target.parent.glob("*.tmp"))


def test_prepare_tokenizer_dir_concurrent_threads_are_atomic(tmp_path):
    transformers = pytest.importorskip("transformers")

    src_dir = HF_ROOT / "black-forest-labs/FLUX.3-Image-Klein/tokenizer"
    shared_scratch = tmp_path / "concurrent"

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: prepare_tokenizer_dir(src_dir, shared_scratch), range(16)))

    assert all(Path(res) == shared_scratch for res in results)
    assert _sha256_file(shared_scratch / "vocab.json") == sha256.qwen_image_vocab
    assert _sha256_file(shared_scratch / "merges.txt") == sha256.qwen2_merges
    assert not list(shared_scratch.glob("*.tmp"))
    assert not list(shared_scratch.glob(".*.tmp"))

    tokenizer = transformers.Qwen2Tokenizer.from_pretrained(str(shared_scratch), local_files_only=True)
    assert "<|im_start|>" in tokenizer.get_vocab()
