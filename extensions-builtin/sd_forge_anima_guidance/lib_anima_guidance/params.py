"""Declarative script arguments and Remi UI tree for Anima Guidance & Corrections."""

from __future__ import annotations

from modules.anima_feature_conflicts import (
    APG_GUIDANCE,
    CFG_ZERO_STAR_GUIDANCE,
    FDG_GUIDANCE,
    GUIDANCE_MODES,
    SMC_GUIDANCE,
    STANDARD_GUIDANCE,
)
from remi import ui

_REQUIRED = object()


def _arg(name: str, key: str | None, preset: str | None, default=_REQUIRED):
    return (name, f"Anima {key}" if key else None, f"guidance.{preset}" if preset else None, default)


# One row per script argument, in the positional order of params() (the
# API's positional order, see table_params): (name of the control and parameter, infotext key
# or None, preset name or None, default for an argument list stored before the
# control was added, see script_arguments, or _REQUIRED). The local
# modulation file paths have no key: they are never written to infotext, and
# a pasted PNG must not pick which local file is loaded. Keys use only word
# characters, spaces, "-" and "/": parse_generation_parameters reads no other.
SCRIPT_ARGS = (
    _arg("enable", "guidance enabled", "enabled"),
    _arg("guidance_mode", "CFG guidance mode", "mode"),
    _arg("smc_alpha", "SMC alpha", "smc_alpha"),
    _arg("smc_lambda", "SMC lambda", "smc_lambda"),
    _arg("skim_enable", "Skimmed CFG", "skim_enabled"),
    _arg("skim_scale", "skim CFG", "skim_scale"),
    _arg("full_negative", "skim full negative", "skim_full_negative"),
    _arg("disable_flip_filter", "skim disable flip filter", "skim_disable_flip"),
    _arg("start_percent", "skim start", "skim_start"),
    _arg("end_percent", "skim end", "skim_end"),
    _arg("flip_percent", "skim flip", "skim_flip"),
    _arg("dcw_enable", "DCW", "dcw_enabled"),
    _arg("dcw_lambda", "DCW lambda", "dcw_lambda"),
    _arg("dcw_schedule", "DCW schedule", "dcw_schedule"),
    _arg("dcw_bands", "DCW bands", "dcw_bands"),
    _arg("cns_strength", "CNS strength", "cns_strength"),
    _arg("flow_unipc_solver_type", "Flow UniPC solver type", "unipc_solver"),
    _arg("flow_unipc_disable_corrector_first", "Flow UniPC disabled correctors", "unipc_disabled_correctors"),
    _arg("flow_unipc_thresholding", "Flow UniPC thresholding", "unipc_thresholding"),
    _arg("flow_unipc_dynamic_thresholding_ratio", "Flow UniPC threshold percentile", "unipc_threshold_ratio"),
    _arg("flow_unipc_sample_max_value", "Flow UniPC threshold maximum", "unipc_threshold_max"),
    _arg("flow_pc3_gamma", "Flow PC3 gamma", "pc3_gamma"),
    _arg("flow_pc3_tolerance", "Flow PC3 tolerance", "pc3_tolerance"),
    _arg("modulation_enable", "modulation guidance", "modulation_enabled"),
    _arg("modulation_weight", "modulation weight", "modulation_weight"),
    _arg("modulation_start", "modulation start block", "modulation_start"),
    _arg("modulation_end", "modulation end block", "modulation_end"),
    _arg("modulation_base", "modulation base prompt", None),
    _arg("modulation_positive", "modulation positive direction", None),
    _arg("modulation_negative", "modulation negative direction", None),
    _arg("adapter_mode", "modulation adapter mode", "modulation_adapter_mode"),
    _arg("adapter_path", None, None),
    _arg("clip_mode", "modulation CLIP mode", "modulation_clip_mode"),
    _arg("clip_path", None, None),
    _arg("nag_enable", "NAG", "nag_enabled", False),
    _arg("nag_scale", "NAG scale", "nag_scale", 2.0),
    _arg("nag_tau", "NAG tau", "nag_tau", 2.5),
    _arg("nag_alpha", "NAG alpha", "nag_alpha", 0.5),
    _arg("nag_start", "NAG start", "nag_start", 0.0),
    _arg("nag_end", "NAG end", "nag_end", 0.5),
    _arg("momentum_enable", "Momentum Guidance", "momentum_enabled", False),
    _arg("momentum_strength", "Momentum strength", "momentum_strength", 0.5),
    _arg("momentum_ema", "Momentum EMA", "momentum_ema", 0.6),
    _arg("fdg_high_scale", "FDG detail guidance", "fdg_detail", 12.0),
    _arg("guidance_range_enable", "CFG active range", "range_enabled", False),
    _arg("guidance_range_start", "CFG range start", "range_start", 0.0),
    _arg("guidance_range_end", "CFG range end", "range_end", 1.0),
    _arg("cfg_zero_init_steps", "CFG-Zero zero-init steps", "cfg_zero_init_steps", 1),
    _arg("apg_eta", "APG eta", "apg_eta", 0.0),
    _arg("apg_norm_threshold", "APG norm threshold", "apg_norm_threshold", 0.0),
    _arg("apg_momentum", "APG momentum", "apg_momentum", -0.5),
)
SCRIPT_ARG_NAMES = tuple(row[0] for row in SCRIPT_ARGS)
SCRIPT_ARG_DEFAULTS = {name: default for name, _, _, default in SCRIPT_ARGS if default is not _REQUIRED}
INFOTEXT_KEYS = {name: key for name, key, _, _ in SCRIPT_ARGS if key is not None}

# The CFG range, NAG and Skim windows go through Forge's percent_to_sigma,
# unlike the step fractions of other panels.
MODEL_TIME_INFO = (
    "Fraction of model (sigma) time, not of the step count: with Anima's shift 3, "
    "0.5 is sigma 0.75, so the steps a window covers depend on the scheduler."
)

LOCAL_FILE = "Local file"
ARTIFACT_MODES = ("Auto-download pinned", LOCAL_FILE)

# What the panel says about the combination the conflict locks left (the
# messages of an actual resolution come as the __conflicts__ toast).
COMPATIBILITY_FDG = "**Compatibility:** FDG owns CFG combine; Momentum and DCW are locked."
COMPATIBILITY_MOMENTUM = "**Compatibility:** Momentum requires Standard CFG guidance."
COMPATIBILITY_DCW = "**Compatibility:** DCW is active, so FDG is unavailable."


def _mode_is(mode: str):
    return ui.param("guidance_mode", eq=mode)


def _pct(name: str, default: float, label: str, *, info: str = MODEL_TIME_INFO) -> ui.Slider:
    return ui.Slider(name, 0.0, 1.0, default, 0.01, label=label, info=info)


def _artifact_row(mode_name: str, path_name: str, mode_label: str, path_label: str, *, hide_local_paths: bool) -> ui.Row:
    return ui.Row(
        ui.Choice(mode_name, list(ARTIFACT_MODES), ARTIFACT_MODES[0], label=mode_label),
        # Server paths are privileged: not shown under --hide-ui-dir-config
        ui.Text(
            path_name, "", label=path_label, info="Inside the models folder (absolute, or relative to it).",
            hidden=hide_local_paths, visible_if=ui.param(mode_name, eq=LOCAL_FILE),
        ),
    )


def guidance_params(title: str, *, hide_local_paths: bool) -> ui.Section:
    """The panel's ``params()`` tree. Inputs are named as in SCRIPT_ARGS
    (whose order is the positional one); settings of a switch or a CFG mode
    are shown only while it is selected."""

    fdg = _mode_is(FDG_GUIDANCE)
    momentum_on = ui.all_of(ui.param("momentum_enable"), ui.not_(fdg))
    dcw_on = ui.all_of(ui.param("dcw_enable"), ui.not_(ui.param("momentum_enable")), ui.not_(fdg))
    return ui.Section(
        title,
        enable=ui.Toggle("enable", False, label=title),
        children=[
            ui.Markdown("Only applies to Anima. Guidance patches are installed on a cloned model for the current generation and recorded in PNG metadata."),
            ui.Markdown(COMPATIBILITY_FDG, visible_if=fdg),
            ui.Markdown(COMPATIBILITY_MOMENTUM, visible_if=momentum_on),
            ui.Markdown(COMPATIBILITY_DCW, visible_if=dcw_on),
            ui.Choice(
                "guidance_mode", list(GUIDANCE_MODES), STANDARD_GUIDANCE, label="CFG guidance mode",
                info="SMC-CFG, CFG-Zero*, APG, TCFG and FDG are mutually exclusive combine modes. Skimmed CFG is applied before the selected combine. TCFG has no settings: it drops the part of the negative prediction that does not lie along the direction it shares with the positive one.",
            ),
            ui.Row(
                ui.Slider("smc_alpha", 0.0, 1.0, 0.2, 0.01, label="SMC adaptive alpha", info="Switching gain = alpha x mean absolute conditional residual."),
                ui.Slider("smc_lambda", 0.0, 10.0, 5.0, 0.1, label="SMC surface lambda"),
                visible_if=_mode_is(SMC_GUIDANCE),
            ),
            ui.Slider(
                "cfg_zero_init_steps", 0, 10, 1, 1, label="CFG-Zero* zero-init steps",
                info="Used only by CFG-Zero*. The first N sampler steps output zero velocity (the latent is left unchanged) when the pass starts from pure noise; hires and img2img passes are not zeroed. 0 keeps only the optimized scale.",
                visible_if=_mode_is(CFG_ZERO_STAR_GUIDANCE),
            ),
            ui.Row(
                ui.Slider("apg_eta", 0.0, 1.0, 0.0, 0.01, label="APG eta", info="Used only by APG. Weight of the guidance part parallel to the prediction (the oversaturating part); 1 keeps it like CFG."),
                ui.Slider("apg_norm_threshold", 0.0, 100.0, 0.0, 0.5, label="APG norm threshold", info="Used only by APG. Caps the L2 norm of the guidance update over the whole latent (grows with resolution); 0 disables."),
                ui.Slider("apg_momentum", -0.95, 0.95, -0.5, 0.01, label="APG momentum", info="Used only by APG. Negative values are the paper's reverse momentum; 0 disables."),
                visible_if=_mode_is(APG_GUIDANCE),
            ),
            ui.Slider(
                "fdg_high_scale", 0.0, 30.0, 12.0, 0.1, label="FDG detail guidance",
                info="Used only by FDG: the guidance scale of the high-frequency band (the low band uses CFG). Keep it above CFG; below CFG it weakens detail guidance. FDG and DCW exclude each other: in this panel the one turned on last wins and locks the other; in API calls with both on, FDG wins. FDG is disabled with the CNS sampler.",
                visible_if=fdg,
            ),
            ui.Group(
                "Advanced Anima guidance",
                ui.Markdown("NAG modifies cross-attention; Momentum modifies the final flow velocity. NAG guides the base prompt path while synthetic Regional/Artist branches stay isolated. Momentum is limited to single-evaluation Euler samplers and requires the Standard CFG mode."),
                ui.Toggle("nag_enable", False, label="Enable NAG attention guidance"),
                ui.Row(
                    ui.Slider("nag_scale", 0.0, 8.0, 2.0, 0.05, label="NAG scale"),
                    ui.Slider("nag_tau", 0.1, 10.0, 2.5, 0.1, label="NAG normalization tau"),
                    ui.Slider("nag_alpha", 0.0, 1.0, 0.5, 0.01, label="NAG blend alpha"),
                    visible_if=ui.param("nag_enable"),
                ),
                ui.Row(_pct("nag_start", 0.0, "NAG start"), _pct("nag_end", 0.5, "NAG end"), visible_if=ui.param("nag_enable")),
                ui.Toggle("momentum_enable", False, label="Enable Momentum Guidance"),
                ui.Row(
                    ui.Slider("momentum_strength", 0.0, 1.5, 0.5, 0.01, label="Momentum strength"),
                    ui.Slider("momentum_ema", 0.0, 0.99, 0.6, 0.01, label="Momentum EMA decay"),
                    visible_if=ui.param("momentum_enable"),
                ),
                ui.Toggle("guidance_range_enable", False, label="Limit CFG to a sampling range"),
                ui.Row(_pct("guidance_range_start", 0.0, "CFG range start"), _pct("guidance_range_end", 1.0, "CFG range end"), visible_if=ui.param("guidance_range_enable")),
                open=False,
            ),
            ui.Toggle("skim_enable", False, label="Skimmed CFG anti-burn"),
            ui.Row(
                ui.Slider("skim_scale", 0.0, 10.0, 2.5, 0.1, label="Skimming fallback CFG", info="Only flagged values are limited to this effective CFG; 1.5–3 is a useful Anima range."),
                ui.Toggle("full_negative", False, label="Full skim negative", info="Uses a zero fallback for flagged negative-prompt values."),
                ui.Toggle("disable_flip_filter", False, label="Disable flipping filter", info="More aggressive; keeps values normally rejected by the sign-flip safety filter."),
                visible_if=ui.param("skim_enable"),
            ),
            ui.Row(
                _pct("start_percent", 0.0, "Skim start"),
                _pct("end_percent", 1.0, "Skim end"),
                _pct("flip_percent", 0.0, "Filter flip point", info="0 disables timed inversion of the flipping filter. A model (sigma) time fraction, like Skim start/end."),
                visible_if=ui.param("skim_enable"),
            ),
            ui.Group(
                "DCW latent bias correction",
                ui.Toggle("dcw_enable", False, label="Enable DCW"),
                ui.Row(
                    ui.Slider("dcw_lambda", -0.1, 0.1, -0.015, 0.001, label="DCW lambda", info="Anima LL-band starting point: -0.015."),
                    ui.Choice("dcw_schedule", ["one_minus_sigma", "sigma", "constant"], "one_minus_sigma", label="DCW schedule"),
                    ui.Choice("dcw_bands", ["LL", "LH", "HL", "HH", "LH+HL+HH", "all"], "LL", label="DCW frequency bands", info="LL is the Anima-tuned default; all reproduces broadband correction."),
                    visible_if=ui.param("dcw_enable"),
                ),
                open=False,
            ),
            ui.Group(
                "CNS colored-noise sampler",
                ui.Slider("cns_strength", 0.0, 1.0, 1.0, 0.05, label="Anima ER SDE CNS strength", info="Used only by the Anima ER SDE CNS sampler. 0 is stock ER-SDE noise; 1 is full calibrated recoloring."),
                open=False,
            ),
            ui.Group(
                "Flow corrective sampler tuning",
                ui.Markdown("These controls are wired only to `Anima Flow UniPC2` and `Anima Flow PC3`; upstream defaults are preserved."),
                ui.Row(
                    ui.Choice("flow_unipc_solver_type", ["bh2", "bh1"], "bh2", label="UniPC solver type"),
                    ui.Slider("flow_unipc_disable_corrector_first", 0, 10, 0, 1, label="UniPC disabled early correctors"),
                    ui.Toggle("flow_unipc_thresholding", False, label="UniPC dynamic thresholding"),
                ),
                ui.Row(
                    ui.Slider("flow_unipc_dynamic_thresholding_ratio", 0.5, 1.0, 0.995, 0.001, label="UniPC threshold percentile"),
                    ui.Slider("flow_unipc_sample_max_value", 1.0, 10.0, 1.0, 0.1, label="UniPC threshold maximum"),
                    visible_if=ui.param("flow_unipc_thresholding"),
                ),
                ui.Row(
                    ui.Slider("flow_pc3_gamma", 0.0, 1.0, 1.0, 0.05, label="PC3 maximum correction gamma"),
                    ui.Slider("flow_pc3_tolerance", 0.0001, 0.05, 0.005, 0.0005, label="PC3 correction tolerance"),
                ),
                open=False,
            ),
            ui.Group(
                "CLIP modulation guidance",
                ui.Markdown("Adds the official-style CLIP pooled modulation path to Anima. The first automatic use downloads a pinned 163 MiB adapter and 235 MiB CLIP-L encoder."),
                ui.Toggle("modulation_enable", False, label="Enable CLIP modulation guidance"),
                ui.Group(
                    ui.Row(
                        ui.Slider("modulation_weight", -20.0, 20.0, 3.0, 0.05, label="Direction weight", info="proj(base) + weight x (proj(positive direction) - proj(negative direction)), where proj is the adapter's projection of the CLIP-L pooled vector."),
                        ui.Slider("modulation_start", 0, 63, 0, 1, label="Start block"),
                        ui.Slider("modulation_end", -1, 63, -1, 1, label="End block", info="-1 means the final block. Start/end count the adapter's blocks (the pinned one has Anima 2B's 28); on 2.9B/3.8B they select the same original blocks."),
                    ),
                    ui.Text("modulation_base", "", label="Base CLIP prompt override", info="Empty uses each image's normal positive prompt. The normal negative prompt is used for unconditional rows."),
                    ui.Row(
                        ui.Text("modulation_positive", "high quality, detailed, accurate anatomy", label="Positive modulation direction"),
                        ui.Text("modulation_negative", "low quality, artifacts, bad anatomy", label="Negative modulation direction"),
                    ),
                    _artifact_row("adapter_mode", "adapter_path", "Modulation adapter", "Local adapter .pt path", hide_local_paths=hide_local_paths),
                    _artifact_row("clip_mode", "clip_path", "CLIP-L encoder", "Local CLIP-L .safetensors path", hide_local_paths=hide_local_paths),
                    visible_if=ui.param("modulation_enable"),
                ),
                open=False,
            ),
        ],
    )
