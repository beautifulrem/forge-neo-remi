from enum import Enum


class PresetArch(Enum):
    sd = 1  # SD1
    xl = 2  # SDXL
    flux = 3  # Flux.1
    klein = 4  # Flux.2
    qwen = 5  # Qwen-Image
    lumina = 6  # Lumina-Image-2.0
    zit = 7  # Z-Image-Turbo
    wan = 8  # Wan2.2
    anima = 9  # Anima
    ernie = 10  # Ernie-Image
    pid = 11  # PiD
    krea = 12  # Krea2
    qwen21 = 13  # Qwen-Image-2.1
    moss = 14  # MOSS-Image
    flux3 = 15  # FLUX.3 Image Klein
    sd3 = 16  # Stable Diffusion 3 / 3.5 (Remi)

    @staticmethod
    def choices() -> list[str]:
        return [preset.name for preset in PresetArch]


SAMPLERS = {
    PresetArch.sd: "Euler a",
    PresetArch.xl: "Euler a",
    PresetArch.flux: "Euler",
    PresetArch.klein: "Euler",
    PresetArch.qwen: "LCM",
    PresetArch.lumina: "Res Multistep",
    PresetArch.zit: "Euler",
    PresetArch.wan: "Euler",
    PresetArch.anima: "ER SDE",
    PresetArch.ernie: "Euler",
    PresetArch.pid: "LCM",
    PresetArch.krea: "Euler",
    PresetArch.qwen21: "Euler",
    PresetArch.moss: "Euler",
    PresetArch.flux3: "Euler",
    PresetArch.sd3: "Euler",
}

SCHEDULERS = {
    PresetArch.sd: "Automatic",
    PresetArch.xl: "Automatic",
    PresetArch.flux: "Beta",
    PresetArch.klein: "Beta",
    PresetArch.qwen: "Normal",
    PresetArch.lumina: "Simple",
    PresetArch.zit: "Beta",
    PresetArch.wan: "Simple",
    PresetArch.anima: "Automatic",
    PresetArch.ernie: "Simple",
    PresetArch.pid: "Simple",
    PresetArch.krea: "Simple",
    PresetArch.qwen21: "Simple",
    PresetArch.moss: "Simple",
    PresetArch.flux3: "Simple",
    PresetArch.sd3: "SGM Uniform",
}

STEPS = {
    PresetArch.sd: 32,
    PresetArch.xl: 24,
    PresetArch.flux: 20,
    PresetArch.klein: 4,
    PresetArch.qwen: 8,
    PresetArch.lumina: 32,
    PresetArch.zit: 9,
    PresetArch.wan: 4,
    PresetArch.anima: 36,
    PresetArch.ernie: 8,
    PresetArch.pid: 4,
    PresetArch.krea: 8,
    PresetArch.qwen21: 32,
    PresetArch.moss: 50,
    PresetArch.flux3: 16,
    PresetArch.sd3: 28,  # SD 3.5 Large's model card; backend/nn/sd3.py advises the other releases
}

CFG = {
    PresetArch.sd: 6.0,
    PresetArch.xl: 4.5,
    PresetArch.flux: 1.0,
    PresetArch.klein: 1.0,
    PresetArch.qwen: 1.0,
    PresetArch.lumina: 4.0,
    PresetArch.zit: 1.0,
    PresetArch.wan: 1.0,
    PresetArch.anima: 4.5,
    PresetArch.ernie: 1.0,
    PresetArch.pid: 1.0,
    PresetArch.krea: 1.0,
    PresetArch.qwen21: 2.5,
    PresetArch.moss: 3.0,
    PresetArch.flux3: 1.0,
    PresetArch.sd3: 3.5,
}

DISTILL = {
    PresetArch.flux: 3.0,
}

SHIFT = {
    PresetArch.xl: -9.0,
    PresetArch.lumina: 6.0,
    PresetArch.zit: 9.0,
    PresetArch.wan: 5.0,
    PresetArch.anima: 3.0,
    PresetArch.ernie: 3.0,
    PresetArch.pid: -1.5,
    PresetArch.krea: -1.15,
    PresetArch.moss: 5.0,
    PresetArch.sd3: 3.0,
}

FRAMES = {
    PresetArch.wan.name: 16,
}


def use_distill(arch: str) -> bool:
    return arch in [preset.name for preset in DISTILL.keys()]


def use_shift(arch: str) -> bool:
    return arch in [preset.name for preset in SHIFT.keys()]


def is_video(arch: str) -> int:
    return FRAMES.get(arch, 1)


def register(options_templates: dict):
    from modules.options import OptionInfo, OptionRow, options_section
    from modules.shared import cmd_opts
    from modules.shared_items import list_samplers, list_schedulers
    from remi import ui

    # (getattr: modules_forge.shared adds the flag; a bare import of modules.shared, as in tests, parses without it)
    disabled = getattr(cmd_opts, "disable_preset", None) or ()
    sampler_args = lambda: {"choices": [x.name for x in list_samplers()], "allow_custom": True}  # noqa: E731
    scheduler_args = lambda: {"choices": list_schedulers(), "allow_custom": True}  # noqa: E731

    def _row(row_id: str, entries: dict) -> dict:
        return {f"{row_id}1": OptionRow(), **entries, f"{row_id}0": OptionRow()}

    def _triple(name: str, row_key: str, suffix: str, default, label: str, slider: dict) -> dict:
        return _row(
            f"{name}_{row_key}",
            {
                f"{name}_t2i_{suffix}": OptionInfo(default, f"txt2img {label}", ui.Slider, slider),
                f"{name}_t2i_hr_{suffix}": OptionInfo(default, f"txt2img Hires. {label}", ui.Slider, slider),
                f"{name}_i2i_{suffix}": OptionInfo(default, f"img2img {label}", ui.Slider, slider),
            },
        )

    for arch in PresetArch:
        name = arch.name
        if name in disabled:
            continue

        options_templates.update(
            options_section(
                (None, "Forge Hidden Options"),
                {
                    f"forge_checkpoint_{name}": OptionInfo(None),
                    f"forge_additional_modules_{name}": OptionInfo([]),
                    f"forge_unet_storage_dtype_{name}": OptionInfo("Automatic"),
                },
            )
        )

        sampler, scheduler = SAMPLERS[arch], SCHEDULERS[arch]
        section_opts: dict = {}
        for tab_key, tab_label in (("t2i", "txt2img"), ("i2i", "img2img")):
            section_opts.update(
                _row(
                    f"{name}_{tab_key}_ss",
                    {
                        f"{name}_{tab_key}_sampler": OptionInfo(sampler, f"{tab_label} Sampler", ui.Choice, sampler_args),
                        f"{name}_{tab_key}_scheduler": OptionInfo(scheduler, f"{tab_label} Scheduler", ui.Choice, scheduler_args),
                    },
                )
            )
        section_opts.update(_triple(name, "steps", "step", STEPS[arch], "Steps", {"minimum": 0, "maximum": 150, "step": 1}))
        section_opts.update(_triple(name, "cfg", "cfg", CFG[arch], "CFG", {"minimum": 0, "maximum": 24, "step": 0.5}))

        if (distill := DISTILL.get(arch)) is not None:
            section_opts.update(_triple(name, "dcfg", "dcfg", distill, "Distilled CFG", {"minimum": 1, "maximum": 24, "step": 0.5}))
        if (shift := SHIFT.get(arch)) is not None:
            section_opts[f"{name}_show_shift"] = OptionInfo(shift > 0.0, "Display Shift Slider")
            section_opts.update(_triple(name, "dcfg", "dcfg", abs(shift), "Shift", {"minimum": 1, "maximum": 24, "step": 0.5}))

        fps = FRAMES.get(name, 1)
        batch_label = "Frames" if fps > 1 else "Batch Size"
        batch_slider = {"minimum": 1, "maximum": fps * 15 + 1, "step": fps} if fps > 1 else {"minimum": 1, "maximum": 8, "step": 1}
        section_opts.update(
            _row(
                f"{name}_batch",
                {
                    f"{name}_t2i_batch_size": OptionInfo(1, f"txt2img {batch_label}", ui.Slider, batch_slider),
                    f"{name}_i2i_batch_size": OptionInfo(1, f"img2img {batch_label}", ui.Slider, batch_slider),
                },
            )
        )
        dim_slider = {"minimum": 0, "maximum": 2048, "step": 64}
        section_opts.update(
            _row(
                f"{name}_t2i_dim",
                {
                    f"{name}_t2i_width": OptionInfo(0, "txt2img Width", ui.Slider, dim_slider),
                    f"{name}_i2i_width": OptionInfo(0, "img2img Width", ui.Slider, dim_slider),
                },
            )
        )
        section_opts.update(
            _row(
                f"{name}_i2i_dim",
                {
                    f"{name}_t2i_height": OptionInfo(0, "txt2img Height", ui.Slider, dim_slider),
                    f"{name}_i2i_height": OptionInfo(0, "img2img Height", ui.Slider, dim_slider),
                },
            )
        )
        options_templates.update(options_section((f"ui_{name}", name.upper(), "presets"), section_opts))
