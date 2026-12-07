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

# One row per script argument, in the positional order of params() (the
# API's positional order, see table_params): (name of the control and parameter, infotext key
# or None, preset name or None, default for an argument list stored before the
# control was added, see script_arguments, or _REQUIRED). The local
# modulation file paths have no key: they are never written to infotext, and
# a pasted PNG must not pick which local file is loaded. Keys use only word
# characters, spaces, "-" and "/": parse_generation_parameters reads no other.
SCRIPT_ARGS = (
    ("enable", "Anima guidance enabled", "guidance.enabled", _REQUIRED),
    ("guidance_mode", "Anima CFG guidance mode", "guidance.mode", _REQUIRED),
    ("smc_alpha", "Anima SMC alpha", "guidance.smc_alpha", _REQUIRED),
    ("smc_lambda", "Anima SMC lambda", "guidance.smc_lambda", _REQUIRED),
    ("skim_enable", "Anima Skimmed CFG", "guidance.skim_enabled", _REQUIRED),
    ("skim_scale", "Anima skim CFG", "guidance.skim_scale", _REQUIRED),
    ("full_negative", "Anima skim full negative", "guidance.skim_full_negative", _REQUIRED),
    ("disable_flip_filter", "Anima skim disable flip filter", "guidance.skim_disable_flip", _REQUIRED),
    ("start_percent", "Anima skim start", "guidance.skim_start", _REQUIRED),
    ("end_percent", "Anima skim end", "guidance.skim_end", _REQUIRED),
    ("flip_percent", "Anima skim flip", "guidance.skim_flip", _REQUIRED),
    ("dcw_enable", "Anima DCW", "guidance.dcw_enabled", _REQUIRED),
    ("dcw_lambda", "Anima DCW lambda", "guidance.dcw_lambda", _REQUIRED),
    ("dcw_schedule", "Anima DCW schedule", "guidance.dcw_schedule", _REQUIRED),
    ("dcw_bands", "Anima DCW bands", "guidance.dcw_bands", _REQUIRED),
    ("cns_strength", "Anima CNS strength", "guidance.cns_strength", _REQUIRED),
    ("flow_unipc_solver_type", "Anima Flow UniPC solver type", "guidance.unipc_solver", _REQUIRED),
    ("flow_unipc_disable_corrector_first", "Anima Flow UniPC disabled correctors", "guidance.unipc_disabled_correctors", _REQUIRED),
    ("flow_unipc_thresholding", "Anima Flow UniPC thresholding", "guidance.unipc_thresholding", _REQUIRED),
    ("flow_unipc_dynamic_thresholding_ratio", "Anima Flow UniPC threshold percentile", "guidance.unipc_threshold_ratio", _REQUIRED),
    ("flow_unipc_sample_max_value", "Anima Flow UniPC threshold maximum", "guidance.unipc_threshold_max", _REQUIRED),
    ("flow_pc3_gamma", "Anima Flow PC3 gamma", "guidance.pc3_gamma", _REQUIRED),
    ("flow_pc3_tolerance", "Anima Flow PC3 tolerance", "guidance.pc3_tolerance", _REQUIRED),
    ("modulation_enable", "Anima modulation guidance", "guidance.modulation_enabled", _REQUIRED),
    ("modulation_weight", "Anima modulation weight", "guidance.modulation_weight", _REQUIRED),
    ("modulation_start", "Anima modulation start block", "guidance.modulation_start", _REQUIRED),
    ("modulation_end", "Anima modulation end block", "guidance.modulation_end", _REQUIRED),
    ("modulation_base", "Anima modulation base prompt", None, _REQUIRED),
    ("modulation_positive", "Anima modulation positive direction", None, _REQUIRED),
    ("modulation_negative", "Anima modulation negative direction", None, _REQUIRED),
    ("adapter_mode", "Anima modulation adapter mode", "guidance.modulation_adapter_mode", _REQUIRED),
    ("adapter_path", None, None, _REQUIRED),
    ("clip_mode", "Anima modulation CLIP mode", "guidance.modulation_clip_mode", _REQUIRED),
    ("clip_path", None, None, _REQUIRED),
    ("nag_enable", "Anima NAG", "guidance.nag_enabled", False),
    ("nag_scale", "Anima NAG scale", "guidance.nag_scale", 2.0),
    ("nag_tau", "Anima NAG tau", "guidance.nag_tau", 2.5),
    ("nag_alpha", "Anima NAG alpha", "guidance.nag_alpha", 0.5),
    ("nag_start", "Anima NAG start", "guidance.nag_start", 0.0),
    ("nag_end", "Anima NAG end", "guidance.nag_end", 0.5),
    ("momentum_enable", "Anima Momentum Guidance", "guidance.momentum_enabled", False),
    ("momentum_strength", "Anima Momentum strength", "guidance.momentum_strength", 0.5),
    ("momentum_ema", "Anima Momentum EMA", "guidance.momentum_ema", 0.6),
    ("fdg_high_scale", "Anima FDG detail guidance", "guidance.fdg_detail", 12.0),
    ("guidance_range_enable", "Anima CFG active range", "guidance.range_enabled", False),
    ("guidance_range_start", "Anima CFG range start", "guidance.range_start", 0.0),
    ("guidance_range_end", "Anima CFG range end", "guidance.range_end", 1.0),
    ("cfg_zero_init_steps", "Anima CFG-Zero zero-init steps", "guidance.cfg_zero_init_steps", 1),
    ("apg_eta", "Anima APG eta", "guidance.apg_eta", 0.0),
    ("apg_norm_threshold", "Anima APG norm threshold", "guidance.apg_norm_threshold", 0.0),
    ("apg_momentum", "Anima APG momentum", "guidance.apg_momentum", -0.5),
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
            ui.Markdown(
                "Only applies to Anima. Guidance patches are installed on a cloned "
                "model for the current generation and recorded in PNG metadata."
            ),
            ui.Markdown(COMPATIBILITY_FDG, visible_if=fdg),
            ui.Markdown(COMPATIBILITY_MOMENTUM, visible_if=momentum_on),
            ui.Markdown(COMPATIBILITY_DCW, visible_if=dcw_on),
            ui.Choice(
                "guidance_mode",
                list(GUIDANCE_MODES),
                STANDARD_GUIDANCE,
                label="CFG guidance mode",
                info="SMC-CFG, CFG-Zero*, APG, TCFG and FDG are mutually exclusive combine modes. Skimmed CFG is applied before the selected combine. TCFG has no settings: it drops the part of the negative prediction that does not lie along the direction it shares with the positive one.",
            ),
            ui.Row(
                ui.Slider("smc_alpha", 0.0, 1.0, 0.2, 0.01, label="SMC adaptive alpha", info="Switching gain = alpha x mean absolute conditional residual."),
                ui.Slider("smc_lambda", 0.0, 10.0, 5.0, 0.1, label="SMC surface lambda"),
                visible_if=_mode_is(SMC_GUIDANCE),
            ),
            ui.Slider(
                "cfg_zero_init_steps",
                0,
                10,
                1,
                1,
                label="CFG-Zero* zero-init steps",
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
                "fdg_high_scale",
                0.0,
                30.0,
                12.0,
                0.1,
                label="FDG detail guidance",
                info="Used only by FDG: the guidance scale of the high-frequency band (the low band uses CFG). Keep it above CFG; below CFG it weakens detail guidance. FDG and DCW exclude each other: in this panel the one turned on last wins and locks the other; in API calls with both on, FDG wins. FDG is disabled with the CNS sampler.",
                visible_if=fdg,
            ),
            ui.Group(
                "Advanced Anima guidance",
                ui.Markdown(
                    "NAG modifies cross-attention; Momentum modifies the final flow velocity. "
                    "NAG guides the base prompt path while synthetic Regional/Artist branches stay isolated. "
                    "Momentum is limited to single-evaluation Euler samplers and requires the Standard CFG mode."
                ),
                ui.Toggle("nag_enable", False, label="Enable NAG attention guidance"),
                ui.Row(
                    ui.Slider("nag_scale", 0.0, 8.0, 2.0, 0.05, label="NAG scale"),
                    ui.Slider("nag_tau", 0.1, 10.0, 2.5, 0.1, label="NAG normalization tau"),
                    ui.Slider("nag_alpha", 0.0, 1.0, 0.5, 0.01, label="NAG blend alpha"),
                    visible_if=ui.param("nag_enable"),
                ),
                ui.Row(
                    ui.Slider("nag_start", 0.0, 1.0, 0.0, 0.01, label="NAG start", info=MODEL_TIME_INFO),
                    ui.Slider("nag_end", 0.0, 1.0, 0.5, 0.01, label="NAG end", info=MODEL_TIME_INFO),
                    visible_if=ui.param("nag_enable"),
                ),
                ui.Toggle("momentum_enable", False, label="Enable Momentum Guidance"),
                ui.Row(
                    ui.Slider("momentum_strength", 0.0, 1.5, 0.5, 0.01, label="Momentum strength"),
                    ui.Slider("momentum_ema", 0.0, 0.99, 0.6, 0.01, label="Momentum EMA decay"),
                    visible_if=ui.param("momentum_enable"),
                ),
                ui.Toggle("guidance_range_enable", False, label="Limit CFG to a sampling range"),
                ui.Row(
                    ui.Slider("guidance_range_start", 0.0, 1.0, 0.0, 0.01, label="CFG range start", info=MODEL_TIME_INFO),
                    ui.Slider("guidance_range_end", 0.0, 1.0, 1.0, 0.01, label="CFG range end", info=MODEL_TIME_INFO),
                    visible_if=ui.param("guidance_range_enable"),
                ),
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
                ui.Slider("start_percent", 0.0, 1.0, 0.0, 0.01, label="Skim start", info=MODEL_TIME_INFO),
                ui.Slider("end_percent", 0.0, 1.0, 1.0, 0.01, label="Skim end", info=MODEL_TIME_INFO),
                ui.Slider(
                    "flip_percent",
                    0.0,
                    1.0,
                    0.0,
                    0.01,
                    label="Filter flip point",
                    info="0 disables timed inversion of the flipping filter. A model (sigma) time fraction, like Skim start/end.",
                ),
                visible_if=ui.param("skim_enable"),
            ),
            ui.Group(
                "DCW latent bias correction",
                ui.Toggle("dcw_enable", False, label="Enable DCW"),
                ui.Row(
                    ui.Slider("dcw_lambda", -0.1, 0.1, -0.015, 0.001, label="DCW lambda", info="Anima LL-band starting point: -0.015."),
                    ui.Choice("dcw_schedule", ["one_minus_sigma", "sigma", "constant"], "one_minus_sigma", label="DCW schedule"),
                    ui.Choice(
                        "dcw_bands",
                        ["LL", "LH", "HL", "HH", "LH+HL+HH", "all"],
                        "LL",
                        label="DCW frequency bands",
                        info="LL is the Anima-tuned default; all reproduces broadband correction.",
                    ),
                    visible_if=ui.param("dcw_enable"),
                ),
                open=False,
            ),
            ui.Group(
                "CNS colored-noise sampler",
                ui.Slider(
                    "cns_strength",
                    0.0,
                    1.0,
                    1.0,
                    0.05,
                    label="Anima ER SDE CNS strength",
                    info="Used only by the Anima ER SDE CNS sampler. 0 is stock ER-SDE noise; 1 is full calibrated recoloring.",
                ),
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
                ui.Markdown(
                    "Adds the official-style CLIP pooled modulation path to Anima. "
                    "The first automatic use downloads a pinned 163 MiB adapter and 235 MiB CLIP-L encoder."
                ),
                ui.Toggle("modulation_enable", False, label="Enable CLIP modulation guidance"),
                ui.Group(
                    ui.Row(
                        ui.Slider(
                            "modulation_weight",
                            -20.0,
                            20.0,
                            3.0,
                            0.05,
                            label="Direction weight",
                            info="proj(base) + weight x (proj(positive direction) - proj(negative direction)), where proj is the adapter's projection of the CLIP-L pooled vector.",
                        ),
                        ui.Slider("modulation_start", 0, 63, 0, 1, label="Start block"),
                        ui.Slider(
                            "modulation_end",
                            -1,
                            63,
                            -1,
                            1,
                            label="End block",
                            info="-1 means the final block. Start/end count the adapter's blocks (the pinned one has Anima 2B's 28); on 2.9B/3.8B they select the same original blocks.",
                        ),
                    ),
                    ui.Text(
                        "modulation_base",
                        "",
                        label="Base CLIP prompt override",
                        info="Empty uses each image's normal positive prompt. The normal negative prompt is used for unconditional rows.",
                    ),
                    ui.Row(
                        ui.Text("modulation_positive", "high quality, detailed, accurate anatomy", label="Positive modulation direction"),
                        ui.Text("modulation_negative", "low quality, artifacts, bad anatomy", label="Negative modulation direction"),
                    ),
                    ui.Row(
                        ui.Choice("adapter_mode", list(ARTIFACT_MODES), ARTIFACT_MODES[0], label="Modulation adapter"),
                        # Server paths are privileged: not shown under --hide-ui-dir-config
                        ui.Text(
                            "adapter_path",
                            "",
                            label="Local adapter .pt path",
                            info="Inside the models folder (absolute, or relative to it).",
                            hidden=hide_local_paths,
                            visible_if=ui.param("adapter_mode", eq=LOCAL_FILE),
                        ),
                    ),
                    ui.Row(
                        ui.Choice("clip_mode", list(ARTIFACT_MODES), ARTIFACT_MODES[0], label="CLIP-L encoder"),
                        ui.Text(
                            "clip_path",
                            "",
                            label="Local CLIP-L .safetensors path",
                            info="Inside the models folder (absolute, or relative to it).",
                            hidden=hide_local_paths,
                            visible_if=ui.param("clip_mode", eq=LOCAL_FILE),
                        ),
                    ),
                    visible_if=ui.param("modulation_enable"),
                ),
                open=False,
            ),
        ],
    )
