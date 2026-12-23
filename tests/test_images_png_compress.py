"""Regression tests for lossless fast PNG encoding and 4chan size-bound compress_level guard."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image


def _make_rgb(w: int, h: int, seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8), mode="RGB")


def _make_rgba(w: int, h: int, seed: int = 1) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8)
    arr[0, 0, 3] = 0
    arr[0, min(1, w - 1), 3] = 128
    arr[0, min(2, w - 1), 3] = 255
    return Image.fromarray(arr, mode="RGBA")


def _make_i16(w: int, h: int, seed: int = 2) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 65536, size=(h, w), dtype=np.uint16)
    return Image.fromarray(arr)


def test_fast_png_and_compress_level_pixel_and_pnginfo_exact(webui, monkeypatch, tmp_path):
    from modules import images

    monkeypatch.setattr(images, "opts", webui.opts)
    monkeypatch.setitem(webui.opts.data, "enable_pnginfo", True)
    monkeypatch.setitem(webui.opts.data, "export_for_4chan", True)
    monkeypatch.setitem(webui.opts.data, "img_downscale_threshold", 4.0)
    monkeypatch.setitem(webui.opts.data, "target_side_length", 4096)

    geninfo = "masterpiece, rooftop café 日本語\nSteps: 8, Seed: 12345"
    extra = {"workflow": '{"nodes": [1, 2, 3]}'}

    for tag, img, expect_fast_encoder in [
        ("rgb", _make_rgb(256, 256), True),
        ("rgba", _make_rgba(128, 128), True),
        ("rgb_1x1", _make_rgb(1, 1, seed=3), True),
        ("rgb_1x7", _make_rgb(1, 7, seed=4), True),
        ("rgb_7x1", _make_rgb(7, 1, seed=5), True),
        ("i16", _make_i16(128, 128), False),
    ]:
        fast_path = tmp_path / f"{tag}_fast.png"
        pil_l2_path = tmp_path / f"{tag}_pil_l2.png"
        ref_path = tmp_path / f"{tag}_ref.png"

        seen_kwargs = []
        orig_save = Image.Image.save

        def _spy_save(self, fp, *args, **kwargs):
            seen_kwargs.append(dict(kwargs))
            return orig_save(self, fp, *args, **kwargs)

        # 1. Default fast path (Sub+Huffman for RGB/RGBA, Pillow compress_level=2 for I;16)
        monkeypatch.setenv("REMI_FAST_PNG", "1")
        monkeypatch.setattr(Image.Image, "save", _spy_save)
        images.save_image_with_geninfo(img, geninfo, str(fast_path), existing_pnginfo=extra)
        monkeypatch.setattr(Image.Image, "save", orig_save)
        if expect_fast_encoder:
            assert seen_kwargs == []
        else:
            assert seen_kwargs and seen_kwargs[-1].get("compress_level") == 2

        # 2. REMI_FAST_PNG=0 kill switch falls back to Pillow compress_level=2
        seen_kwargs.clear()
        monkeypatch.setenv("REMI_FAST_PNG", "0")
        monkeypatch.setattr(Image.Image, "save", _spy_save)
        images.save_image_with_geninfo(img, geninfo, str(pil_l2_path), existing_pnginfo=extra)
        monkeypatch.setattr(Image.Image, "save", orig_save)
        assert seen_kwargs and seen_kwargs[-1].get("compress_level") == 2
        monkeypatch.setenv("REMI_FAST_PNG", "1")

        # 3. Tight export_for_4chan threshold forces default Pillow compress_level=6
        monkeypatch.setitem(webui.opts.data, "img_downscale_threshold", 0.01)
        seen_kwargs.clear()
        monkeypatch.setattr(Image.Image, "save", _spy_save)
        images.save_image_with_geninfo(img, geninfo, str(ref_path), existing_pnginfo=extra)
        monkeypatch.setattr(Image.Image, "save", orig_save)
        assert seen_kwargs and "compress_level" not in seen_kwargs[-1]
        monkeypatch.setitem(webui.opts.data, "img_downscale_threshold", 4.0)

        for candidate in (fast_path, pil_l2_path):
            with Image.open(candidate) as im_cand, Image.open(ref_path) as im_ref:
                assert im_cand.mode == im_ref.mode
                assert im_cand.size == im_ref.size
                assert np.array_equal(np.asarray(im_cand), np.asarray(im_ref))
                assert im_cand.info.get("parameters") == im_ref.info.get("parameters") == geninfo
                assert im_cand.info.get("workflow") == im_ref.info.get("workflow") == extra["workflow"]


def test_fast_png_defers_special_chunks_to_pillow(webui, monkeypatch, tmp_path):
    from modules import images

    monkeypatch.setattr(images, "opts", webui.opts)
    monkeypatch.setitem(webui.opts.data, "enable_pnginfo", False)
    monkeypatch.setitem(webui.opts.data, "export_for_4chan", False)

    for special_key, special_val in (("icc_profile", b"fake-icc-bytes"), ("default_image", True)):
        img = _make_rgb(32, 32, seed=9)
        img.info[special_key] = special_val
        assert images._can_fast_save_png(img) is False

    img = _make_rgb(32, 32, seed=9)
    img.info["icc_profile"] = b"fake-icc-bytes"
    seen_save = []
    orig_save = Image.Image.save
    monkeypatch.setattr(Image.Image, "save", lambda self, fp, *a, **kw: (seen_save.append(True), orig_save(self, fp, *a, **kw))[1])
    out = tmp_path / "with_icc.png"
    images.save_image_with_geninfo(img, "", str(out))
    assert seen_save == [True]


def test_export_for_4chan_boundary_guards_compress_level(webui, monkeypatch):
    from modules import images

    monkeypatch.setattr(images, "opts", webui.opts)

    im_768 = Image.new("RGB", (768, 768))
    monkeypatch.setitem(webui.opts.data, "export_for_4chan", True)
    monkeypatch.setitem(webui.opts.data, "img_downscale_threshold", 4.0)
    monkeypatch.setitem(webui.opts.data, "target_side_length", 4096)
    assert images._png_compress_level(im_768, 512) == 2

    monkeypatch.setitem(webui.opts.data, "img_downscale_threshold", 1.0)
    assert images._png_compress_level(im_768, 512) is None

    monkeypatch.setitem(webui.opts.data, "img_downscale_threshold", 4.0)
    assert images._png_compress_level(im_768, 3 * 1024 * 1024) is None

    im_big = Image.new("RGB", (4097, 64))
    assert images._png_compress_level(im_big, 512) == 2

    monkeypatch.setitem(webui.opts.data, "export_for_4chan", False)
    monkeypatch.setitem(webui.opts.data, "img_downscale_threshold", 0.01)
    assert images._png_compress_level(im_768, 3 * 1024 * 1024) == 2


def test_concurrent_save_and_callback_rename(webui, monkeypatch, tmp_path):
    from modules import images, script_callbacks

    monkeypatch.setattr(images, "opts", webui.opts)
    monkeypatch.setattr(images.shared, "opts", webui.opts)
    monkeypatch.setitem(webui.opts.data, "export_for_4chan", True)
    monkeypatch.setitem(webui.opts.data, "img_downscale_threshold", 4.0)
    monkeypatch.setitem(webui.opts.data, "target_side_length", 4096)
    monkeypatch.setitem(webui.opts.data, "save_images_replace_action", "Add number suffix")

    imgs = [_make_rgb(64, 64, seed=i) for i in range(4)]

    def _save_one(i: int):
        return images.save_image(imgs[i], str(tmp_path), "sample", forced_filename=f"worker_{i}", info=f"id={i}")

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_save_one, range(4)))

    saved_paths = [r[0] for r in results]
    assert len(set(saved_paths)) == 4
    assert not list(tmp_path.rglob("*.tmp"))
    for i, p in enumerate(saved_paths):
        with Image.open(p) as im:
            assert im.size == (64, 64)
            assert np.array_equal(np.asarray(im), np.asarray(imgs[i]))
            assert im.info.get("parameters") == f"id={i}"

    renamed_target = str(tmp_path / "callback_renamed.png")

    def _rename_cb(params):
        params.filename = renamed_target

    monkeypatch.setattr(script_callbacks, "before_image_saved_callback", _rename_cb)
    fullfn, _ = images.save_image(imgs[0], str(tmp_path), "ignored", forced_filename="orig_name", info="renamed")
    assert fullfn == renamed_target
    with Image.open(fullfn) as im:
        assert np.array_equal(np.asarray(im), np.asarray(imgs[0]))
        assert im.info.get("parameters") == "renamed"
