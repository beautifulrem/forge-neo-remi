"""Clearing the prompt cache (ImageStitch's new references, a model reload) clears the Hires.
fix conds too: their cache key does not see the references edit models encode into the conds."""

import pytest


def test_clearing_the_prompt_cache_clears_the_hires_conds(webui, monkeypatch):
    from modules.processing import StableDiffusionProcessing, StableDiffusionProcessingTxt2Img as Txt2Img

    for owner, name in ((StableDiffusionProcessing, "cached_c"), (StableDiffusionProcessing, "cached_uc"), (Txt2Img, "cached_hr_c"), (Txt2Img, "cached_hr_uc")):
        monkeypatch.setattr(owner, name, ["key", "conds", {}])
    p = Txt2Img.__new__(Txt2Img)  # the cache methods need no other state
    p.cached_hr_c, p.cached_hr_uc = Txt2Img.cached_hr_c, Txt2Img.cached_hr_uc

    p.clear_prompt_cache()

    assert Txt2Img.cached_hr_c == Txt2Img.cached_hr_uc == [None, None, None]
    assert p.cached_hr_c == p.cached_hr_uc == p.cached_c == [None, None, None]
    assert StableDiffusionProcessing.cached_c == [None, None, None]


@pytest.mark.parametrize(
    ("prompt", "model", "passes"),
    [
        ("a cat", {}, 1),
        ("a [cat:dog:0.5]", {}, 2),  # the switch falls on another step of each pass
        ("a cat", {"is_sdxl": True}, 2),  # SDXL encodes the size
        ("a cat", {"ref_latents": ["an image"]}, 2),  # fitted to the size
    ],
)
def test_the_hires_pass_reuses_the_first_pass_prompt(webui, monkeypatch, prompt, model, passes):
    from types import SimpleNamespace

    from modules import processing, shared
    from modules.prompt_parser import SdConditioning

    monkeypatch.setattr(shared, "sd_model", SimpleNamespace(set_clip_skip=lambda skip: None, extra_generation_params={}, **model), raising=False)
    p = processing.StableDiffusionProcessingTxt2Img(prompt=prompt, width=512, height=512)
    encoded = []
    first, hires = [None, None, None], [None, None, None]
    p.get_conds_with_caching(lambda *args: encoded.append(args), SdConditioning([prompt], width=512, height=512, distilled_cfg_scale=3.0), 20, [first], {})
    p.get_conds_with_caching(lambda *args: encoded.append(args), SdConditioning([prompt], width=1024, height=1024, distilled_cfg_scale=3.0), 20, [hires, first], {}, 5)
    assert len(encoded) == passes
