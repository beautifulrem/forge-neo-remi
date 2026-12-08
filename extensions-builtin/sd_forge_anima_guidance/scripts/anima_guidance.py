"""Native Anima guidance and correction controls for Forge Neo."""

from __future__ import annotations

import math
import os
import logging
from types import SimpleNamespace

from backend import memory_management
from backend.logging import setup_logger
from lib_anima_guidance.modulation import (
    ADAPTER_BLOCKS,
    ADAPTER_MAX_BYTES,
    ADAPTER_SHA256,
    ADAPTER_URL,
    CLIP_MAX_BYTES,
    CLIP_SHA256,
    CLIP_URL,
    ModulationPatch,
    block_layout,
    check_adapter_for_dit,
    clear_caches as clear_modulation_caches,
    clip_prompt_text,
    dit_block_count,
    encode_clip_pooled,
    prepare_modulation_vectors,
    resolve_artifact,
)
from lib_anima_guidance.skim import make_skim_cfg_function
from lib_anima_guidance.smc import SMCCFGState, make_smc_cfg_function
from lib_anima_guidance.dcw import DCWState, parse_band_mask
from lib_anima_guidance.advanced import (
    IGNORES_UNCOND,
    APGState,
    CFGZeroStarState,
    MomentumGuidanceState,
    make_apg_cfg_function,
    make_cfg_zero_star_cfg_function,
    make_fdg_cfg_function,
    make_guidance_range_cfg_function,
    make_guidance_range_uncond_skip,
    make_momentum_post_cfg_function,
    make_tcfg_cfg_function,
    make_zero_init_cfg_function,
    make_zero_init_model_wrapper,
    sigma_value,
)
from lib_anima_guidance.nag import NAGAttentionModifier
from lib_anima_guidance.params import (
    ARTIFACT_MODES as ARTIFACT_MODES,
    COMPATIBILITY_DCW as COMPATIBILITY_DCW,
    COMPATIBILITY_FDG as COMPATIBILITY_FDG,
    COMPATIBILITY_MOMENTUM as COMPATIBILITY_MOMENTUM,
    INFOTEXT_KEYS,
    LOCAL_FILE as LOCAL_FILE,
    MODEL_TIME_INFO as MODEL_TIME_INFO,
    SCRIPT_ARGS,
    SCRIPT_ARG_DEFAULTS,
    SCRIPT_ARG_NAMES,
    _REQUIRED as _REQUIRED,
    guidance_params,
)
from backend.nn.anima_attention import ANIMA_ATTENTION_MODIFIERS
from modules import paths, script_callbacks, scripts, sd_samplers_anima_cns, shared, spectrum_force
from modules.anima_guidance_state import clear_stateful_guidance, register_stateful_guidance
from modules.anima_feature_conflicts import (
    APG_GUIDANCE,
    CFG_ZERO_STAR_GUIDANCE,
    CNS_SAMPLER,
    DCW_INPAINT_MESSAGE,
    FDG_GUIDANCE,
    SMC_GUIDANCE,
    STANDARD_GUIDANCE,
    TCFG_GUIDANCE,
    record_conflict_resolution,
    resolve_guidance_conflicts,
)
from modules.anima_support import clamp, effective_prompt_batch, is_anima_auxiliary_denoiser, is_anima_engine, process_ref, schedule_steps, script_arguments, table_params, to_float

logger = logging.getLogger("AnimaGuidance")
setup_logger(logger)


def _record(p, name: str, value, *, unless_recorded: bool = False) -> None:
    """Write ``value`` to infotext under the key SCRIPT_ARGS gives control ``name``.

    The key is the one the ``params()`` input ``name`` pastes back from.
    ``unless_recorded`` keeps a value an earlier pass of the job wrote.
    """

    if unless_recorded:
        p.extra_generation_params.setdefault(INFOTEXT_KEYS[name], value)
    else:
        p.extra_generation_params[INFOTEXT_KEYS[name]] = value


def _record_switched_off(p, args: SimpleNamespace, dcw_enabled: bool) -> None:
    """Record the Standard mode and each sub-feature this pass leaves off.

    Forge's UI paste leaves a control whose key is missing as it is, so
    without these a pasted PNG keeps whatever the panel had switched on.
    Only the switch is written, not the settings of a feature that is off.
    A hires pass whose sampler drops a feature keeps the first pass's value.
    """

    if args.guidance_mode == STANDARD_GUIDANCE:
        _record(p, "guidance_mode", STANDARD_GUIDANCE, unless_recorded=True)
    if not args.skim_enable:
        _record(p, "skim_enable", False, unless_recorded=True)
    if not dcw_enabled:
        _record(p, "dcw_enable", False, unless_recorded=True)
    if not args.modulation_enable:
        _record(p, "modulation_enable", False, unless_recorded=True)
    if not args.nag_enable:
        _record(p, "nag_enable", False, unless_recorded=True)
    if not args.momentum_enable:
        _record(p, "momentum_enable", False, unless_recorded=True)
    if not args.guidance_range_enable:
        _record(p, "guidance_range_enable", False, unless_recorded=True)


def _is_anima(p) -> bool:
    return is_anima_engine(getattr(p, "sd_model", None))


def _dcw_before_denoiser(params) -> None:
    process = getattr(params.denoiser, "p", None)
    if is_anima_auxiliary_denoiser(process):
        return
    state = getattr(process, "_anima_dcw_state", None)
    if state is None:
        return
    if getattr(params.denoiser, "mask", None) is not None:
        # params.x is a blended copy here, not the sampler's latent: the
        # in-place correction would be lost. Installing DCW already checks
        # p.mask; this catches a mask set after that.
        process._anima_dcw_state = None
        params_dict = process.extra_generation_params
        for key in [key for key in params_dict if key.startswith("Anima DCW")]:
            del params_dict[key]
        _record(process, "dcw_enable", False)
        record_conflict_resolution(process, DCW_INPAINT_MESSAGE)
        logger.warning("Anima DCW was disabled: %s", DCW_INPAINT_MESSAGE)
        return
    state.before_denoiser(params.x, sigma_value(params.sigma))


def _capture_dcw_denoised(process, state: DCWState, denoised):
    """Do not let PC3 endpoint probes replace the main-step DCW history."""

    if is_anima_auxiliary_denoiser(process):
        return denoised
    return state.capture_denoised(denoised)


script_callbacks.on_cfg_denoiser(_dcw_before_denoiser, name="anima_dcw_pre_step")


def _stash_nag_negative(params) -> None:
    process = getattr(params.denoiser, "p", None)
    modifier = getattr(process, "_anima_nag_modifier", None)
    if modifier is not None and not is_anima_auxiliary_denoiser(process):
        modifier.set_negative_context(params.text_uncond)


script_callbacks.on_cfg_denoiser(_stash_nag_negative, name="anima_nag_negative_context")
script_callbacks.on_script_unloaded(clear_modulation_caches, name="anima_modulation_caches")


def _cns_strength(args: SimpleNamespace) -> float:
    return clamp(to_float(args.cns_strength, 1.0), 0.0, 1.0)


def _prefetch_cns_gamma(p, args: SimpleNamespace) -> None:
    """Fetch the CNS gamma table before sampling when a pass will use it.

    The sampler only reads the downloaded file: a first download inside it
    would stall up to its 30 s timeout with the model on the GPU. Without
    Guidance enabled the sampler runs at its default strength 1.
    """

    samplers = {p.sampler_name}
    if getattr(p, "enable_hr", False):
        samplers.add(getattr(p, "hr_sampler_name", None) or p.sampler_name)
    if CNS_SAMPLER not in samplers or not _is_anima(p):
        return
    strength = _cns_strength(args) if args.enable else float(getattr(p, "cns_strength", 1.0))
    if strength > 0.0:
        sd_samplers_anima_cns.prefetch_gamma(p)


def _install_sampler_tuning(p, args: SimpleNamespace, active_sampler: str) -> None:
    """Settings of one sampler, applied and recorded only while it is active."""

    if active_sampler == CNS_SAMPLER:
        p.cns_strength = _cns_strength(args)
        _record(p, "cns_strength", p.cns_strength)

    if active_sampler == "Anima Flow UniPC2":
        p.flow_unipc_solver_type = str(args.flow_unipc_solver_type)
        p.flow_unipc_disable_corrector_first = max(
            0, int(args.flow_unipc_disable_corrector_first)
        )
        p.flow_unipc_thresholding = bool(args.flow_unipc_thresholding)
        p.flow_unipc_dynamic_thresholding_ratio = clamp(to_float(args.flow_unipc_dynamic_thresholding_ratio, 0.995), 0.5, 1.0)
        p.flow_unipc_sample_max_value = clamp(to_float(args.flow_unipc_sample_max_value, 1.0), 1.0)
        _record(p, "flow_unipc_solver_type", p.flow_unipc_solver_type)
        _record(p, "flow_unipc_disable_corrector_first", p.flow_unipc_disable_corrector_first)
        _record(p, "flow_unipc_thresholding", p.flow_unipc_thresholding)
        if p.flow_unipc_thresholding:
            _record(p, "flow_unipc_dynamic_thresholding_ratio", p.flow_unipc_dynamic_thresholding_ratio)
            _record(p, "flow_unipc_sample_max_value", p.flow_unipc_sample_max_value)

    if active_sampler == "Anima Flow PC3":
        p.flow_pc3_gamma = clamp(to_float(args.flow_pc3_gamma, 1.0), 0.0, 1.0)
        p.flow_pc3_tolerance = clamp(to_float(args.flow_pc3_tolerance, 0.005), 0.0001, 0.05)
        _record(p, "flow_pc3_gamma", p.flow_pc3_gamma)
        _record(p, "flow_pc3_tolerance", p.flow_pc3_tolerance)


def _install_modulation(p, args: SimpleNamespace, unet):
    """A clone of ``unet`` with CLIP modulation guidance, or None if that failed.

    A failure is logged and recorded, and the generation continues without it.
    """

    try:
        dit = unet.model.diffusion_model
        if str(args.adapter_mode) == "Auto-download pinned":
            # Fail before downloading ~400 MB for a model it cannot patch.
            block_layout(ADAPTER_BLOCKS, dit_block_count(dit))
        automatic_adapter = os.path.join(paths.models_path, "Anima", "modulation_guidance", "checkpoint_4000.pt")
        automatic_clip = os.path.join(paths.models_path, "CLIP", "Anima-Mod-Guidance", "clip_l.safetensors")
        # The local paths are typed in the web UI: only files in the models
        # folder, and none under --hide-ui-dir-config (see resolve_local_artifact).
        local_file_policy = dict(
            models_root=paths.models_path,
            local_files_allowed=not shared.cmd_opts.hide_ui_dir_config,
        )
        resolved_adapter = resolve_artifact(
            str(args.adapter_mode),
            str(args.adapter_path),
            automatic_adapter,
            url=ADAPTER_URL,
            sha256=ADAPTER_SHA256,
            maximum_bytes=ADAPTER_MAX_BYTES,
            **local_file_policy,
        )
        check_adapter_for_dit(resolved_adapter, dit)
        resolved_clip = resolve_artifact(
            str(args.clip_mode),
            str(args.clip_path),
            automatic_clip,
            url=CLIP_URL,
            sha256=CLIP_SHA256,
            maximum_bytes=CLIP_MAX_BYTES,
            **local_file_policy,
        )
        base = str(args.modulation_base)
        positive_prompts, negative_prompts = effective_prompt_batch(p)
        base_prompts = [base] * len(positive_prompts) if base.strip() else positive_prompts
        all_clip_prompts = [*base_prompts, *negative_prompts, str(args.modulation_positive), str(args.modulation_negative)]
        steps, hires_steps = schedule_steps(p)
        pooled = encode_clip_pooled(
            [clip_prompt_text(prompt, steps, hires_steps) for prompt in all_clip_prompts],
            clip_path=resolved_clip,
            config_dir=os.path.join(paths.script_path, "backend", "huggingface", "black-forest-labs", "FLUX.1-schnell", "text_encoder"),
            tokenizer_dir=os.path.join(paths.script_path, "backend", "huggingface", "black-forest-labs", "FLUX.1-schnell", "tokenizer"),
            device=memory_management.text_encoder_device(),
        )
        batch = len(positive_prompts)
        projected_positive, projected_negative, scales = prepare_modulation_vectors(
            adapter_path=resolved_adapter,
            base_positive=pooled[:batch],
            base_negative=pooled[batch : 2 * batch],
            direction_positive=pooled[-2:-1],
            direction_negative=pooled[-1:],
            weight=float(args.modulation_weight),
        )
        patched, effective_start, effective_end = ModulationPatch(
            positive=projected_positive,
            negative=projected_negative,
            scales=scales,
            start_layer=int(args.modulation_start),
            end_layer=int(args.modulation_end),
        ).apply(unet)
        _record(p, "modulation_enable", True)
        _record(p, "modulation_weight", float(args.modulation_weight))
        _record(p, "modulation_start", int(effective_start))
        _record(p, "modulation_end", int(effective_end))
        _record(p, "modulation_positive", str(args.modulation_positive))
        _record(p, "modulation_negative", str(args.modulation_negative))
        _record(p, "adapter_mode", str(args.adapter_mode))
        _record(p, "clip_mode", str(args.clip_mode))
        # Empty too: a pasted PNG must not keep the panel's override.
        _record(p, "modulation_base", base)
        return patched
    except Exception as error:
        logger.exception("Anima modulation guidance was disabled for this generation: %s", error)
        _record(p, "modulation_enable", f"disabled: {type(error).__name__}")
        return None


def _install_nag(p, args: SimpleNamespace, unet, predictor) -> None:
    sigma_start = float(predictor.percent_to_sigma(float(args.nag_start)))
    sigma_end = float(predictor.percent_to_sigma(float(args.nag_end)))

    def report_unbatched_nag(p=process_ref(p)):
        _record(p, "nag_enable", "inactive: no negative context for a positive-only call")
        logger.warning(
            "Anima NAG was skipped: a model call had no negative-prompt context to guide against "
            "(no unconditional rows and no stashed negative context, or an unknown batch layout)"
        )

    nag_modifier = NAGAttentionModifier(
        scale=float(args.nag_scale),
        tau=float(args.nag_tau),
        alpha=float(args.nag_alpha),
        sigma_start=sigma_start,
        sigma_end=sigma_end,
        on_unbatched=report_unbatched_nag,
    )
    unet.append_transformer_option(ANIMA_ATTENTION_MODIFIERS, nag_modifier)
    # Positive-only calls (CFG 1, or branches Forge split for VRAM)
    # get the negative context from the CFG callback instead: no
    # unconditional forward pass is needed just for NAG.
    p._anima_nag_modifier = nag_modifier
    # NAG only changes the output inside its own sigma window.
    spectrum_force.request(unet, spectrum_force.sigma_window(sigma_start, sigma_end))
    _record(p, "nag_enable", True)
    _record(p, "nag_scale", float(args.nag_scale))
    _record(p, "nag_tau", float(args.nag_tau))
    _record(p, "nag_alpha", float(args.nag_alpha))
    _record(p, "nag_start", float(args.nag_start))
    _record(p, "nag_end", float(args.nag_end))


def _cfg_mode_function(p, args: SimpleNamespace, previous):
    """The combine hook of the selected CFG mode; ``previous`` for Standard."""

    mode = args.guidance_mode
    if mode == SMC_GUIDANCE:
        cfg_function = make_smc_cfg_function(
            register_stateful_guidance(p, SMCCFGState(lam=float(args.smc_lambda), alpha=float(args.smc_alpha))),
            process=process_ref(p),
        )
        _record(p, "guidance_mode", SMC_GUIDANCE)
        _record(p, "smc_alpha", float(args.smc_alpha))
        _record(p, "smc_lambda", float(args.smc_lambda))
        return cfg_function
    if mode == FDG_GUIDANCE:
        cfg_function = make_fdg_cfg_function(float(args.fdg_high_scale))
        _record(p, "guidance_mode", FDG_GUIDANCE)
        _record(p, "fdg_high_scale", float(args.fdg_high_scale))
        return cfg_function
    if mode == CFG_ZERO_STAR_GUIDANCE:
        cfg_function = make_cfg_zero_star_cfg_function()
        _record(p, "guidance_mode", CFG_ZERO_STAR_GUIDANCE)
        _record(p, "cfg_zero_init_steps", max(0, int(args.cfg_zero_init_steps)))
        return cfg_function
    if mode == APG_GUIDANCE:
        cfg_function = make_apg_cfg_function(
            register_stateful_guidance(
                p,
                APGState(
                    eta=float(args.apg_eta),
                    norm_threshold=float(args.apg_norm_threshold),
                    momentum=float(args.apg_momentum),
                ),
            ),
            process=process_ref(p),
        )
        _record(p, "guidance_mode", APG_GUIDANCE)
        _record(p, "apg_eta", float(args.apg_eta))
        _record(p, "apg_norm_threshold", float(args.apg_norm_threshold))
        _record(p, "apg_momentum", float(args.apg_momentum))
        return cfg_function
    if mode == TCFG_GUIDANCE:
        cfg_function = make_tcfg_cfg_function()
        _record(p, "guidance_mode", TCFG_GUIDANCE)
        return cfg_function
    return previous


def _install_cfg_hooks(p, args: SimpleNamespace, unet, predictor, cfg_mode_enabled: bool) -> None:
    """The CFG combine mode, wrapped by Skimmed CFG, the CFG range and zero-init."""

    mode = args.guidance_mode
    fdg_enabled = mode == FDG_GUIDANCE
    previous = unet.model_options.get("sampler_cfg_function")
    active_cfg_function = _cfg_mode_function(p, args, previous)
    if previous is not None and active_cfg_function is not previous:
        p.extra_generation_params["Anima CFG replaced existing"] = getattr(
            previous, "__name__", type(previous).__name__
        )

    if args.skim_enable:
        flip_sigma = None
        if 0.0 < float(args.flip_percent) < 1.0:
            flip_sigma = float(predictor.percent_to_sigma(float(args.flip_percent)))
        active_cfg_function = make_skim_cfg_function(
            active_cfg_function,
            sigma_start=float(predictor.percent_to_sigma(float(args.start_percent))),
            sigma_end=float(predictor.percent_to_sigma(float(args.end_percent))),
            skimming_scale=float(args.skim_scale),
            full_skim_negative=bool(args.full_negative),
            disable_flipping_filter=bool(args.disable_flip_filter),
            flip_sigma=flip_sigma,
        )

    if args.guidance_range_enable:
        active_cfg_function = make_guidance_range_cfg_function(
            active_cfg_function,
            sigma_start=float(predictor.percent_to_sigma(float(args.guidance_range_start))),
            sigma_end=float(predictor.percent_to_sigma(float(args.guidance_range_end))),
        )
        _record(p, "guidance_range_enable", True)
        _record(p, "guidance_range_start", float(args.guidance_range_start))
        _record(p, "guidance_range_end", float(args.guidance_range_end))

    zero_init_steps = max(0, int(args.cfg_zero_init_steps)) if mode == CFG_ZERO_STAR_GUIDANCE else 0
    if zero_init_steps > 0:
        # Outermost, so zero-init sees every sigma of the pass (the CFG
        # range does not call its inner hook outside its window). It
        # zeroes only a pass that starts from pure noise.
        zero_init_state = register_stateful_guidance(
            p,
            CFGZeroStarState(
                zero_init_steps,
                start_sigma=float(predictor.percent_to_sigma(0.0)),
            ),
        )
        active_cfg_function = make_zero_init_cfg_function(
            active_cfg_function,
            zero_init_state,
            process=process_ref(p),
        )
        # The same steps skip the model: their predictions are discarded.
        unet.set_model_unet_function_wrapper(
            make_zero_init_model_wrapper(
                unet.model_options.get("model_function_wrapper"),
                zero_init_state,
                process=process_ref(p),
            )
        )
        # Spectrum must neither forecast nor learn from those steps.
        spectrum_force.request(unet, zero_init_state.would_zero_init)

    if cfg_mode_enabled or args.skim_enable or args.guidance_range_enable:
        # At CFG 1 Skimmed CFG, SMC-CFG, CFG-Zero*, APG, TCFG and the CFG range all
        # reduce to the conditional prediction, AND-prompt weights or not
        # (CFG-Zero*'s zero-init reads neither), so only FDG (whose detail band still guides there) keeps
        # Forge from skipping that pass. A wrapped hook from another
        # extension set its own flag already.
        unet.set_model_sampler_cfg_function(
            active_cfg_function,
            disable_cfg1_optimization=bool(fdg_enabled),
        )
    if args.guidance_range_enable:
        # Outside the window only the conditional prediction is used, so
        # the unconditional forward pass is skipped on those steps.
        unet.set_model_sampler_pre_cfg_function(
            make_guidance_range_uncond_skip(active_cfg_function)
        )


def _install_momentum(p, args: SimpleNamespace, unet) -> None:
    momentum_state = register_stateful_guidance(
        p,
        MomentumGuidanceState(
            momentum=float(args.momentum_strength),
            ema_decay=float(args.momentum_ema),
        ),
    )
    # Momentum reads only the combined prediction, so it needs no
    # unconditional pass at CFG 1 (or outside the CFG range).
    unet.set_model_sampler_post_cfg_function(
        make_momentum_post_cfg_function(momentum_state, process=process_ref(p)),
    )
    spectrum_force.request(unet, "anima_momentum")
    _record(p, "momentum_enable", True)
    _record(p, "momentum_strength", float(args.momentum_strength))
    _record(p, "momentum_ema", float(args.momentum_ema))


def _install_dcw(p, args: SimpleNamespace, unet) -> None:
    dcw_state = register_stateful_guidance(
        p,
        DCWState(
            lam=float(args.dcw_lambda),
            schedule=str(args.dcw_schedule),
            bands=parse_band_mask(str(args.dcw_bands)),
        ),
    )
    p._anima_dcw_state = dcw_state

    # DCW only reads the final (post-CFG) prediction, so at CFG 1 it
    # does not need the unconditional pass Forge otherwise skips.
    def dcw_post_cfg(hook_args, p=process_ref(p), dcw_state=dcw_state):
        return _capture_dcw_denoised(p, dcw_state, hook_args["denoised"])

    setattr(dcw_post_cfg, IGNORES_UNCOND, True)
    unet.set_model_sampler_post_cfg_function(dcw_post_cfg)
    _record(p, "dcw_enable", True)
    _record(p, "dcw_lambda", float(args.dcw_lambda))
    _record(p, "dcw_schedule", str(args.dcw_schedule))
    _record(p, "dcw_bands", str(args.dcw_bands))


def _record_skim(p, args: SimpleNamespace) -> None:
    # Every setting, defaults too: a pasted PNG must not keep the panel's.
    _record(p, "skim_enable", True)
    _record(p, "skim_scale", float(args.skim_scale))
    _record(p, "full_negative", bool(args.full_negative))
    _record(p, "disable_flip_filter", bool(args.disable_flip_filter))
    _record(p, "start_percent", float(args.start_percent))
    _record(p, "end_percent", float(args.end_percent))
    _record(p, "flip_percent", float(args.flip_percent))


class AnimaGuidanceScript(scripts.Script):
    sorting_priority = 2030
    requires_capabilities = ("anima_hooks",)

    def title(self):
        return "Anima Guidance & Corrections"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def params(self, is_img2img):
        # The mode / Momentum / DCW locks against the sampler are the core
        # __conflicts__ action's, found by these inputs' preset fields.
        root = guidance_params(self.title(), hide_local_paths=bool(shared.cmd_opts.hide_ui_dir_config))
        self.param_order = table_params(SCRIPT_ARGS, root)
        return root

    @staticmethod
    def _arguments(values) -> SimpleNamespace:
        # Positional script args are named by SCRIPT_ARGS, the table that
        # orders params() (param_order), so their order is written only once.
        # Forge's own keywords (x, noise, c, uc) are not script args.
        return script_arguments("Anima guidance", SCRIPT_ARG_NAMES, values, defaults=SCRIPT_ARG_DEFAULTS)

    def process(self, p, *values):
        # Once per job, before any pass samples.
        args = self._arguments(values)
        _prefetch_cns_gamma(p, args)
        # NAG reads the negative prompt's context from the CFG callback, also
        # at CFG 1 where Forge would not encode the negative prompt.
        if args.enable and args.nag_enable:
            p.keep_negative_conds = True

    def process_before_every_sampling(self, p, *values, **kwargs):
        self._process_before_every_sampling(p, self._arguments(values))

    def _clear_run_state(self, p):
        p._anima_dcw_state = None
        p._anima_nag_modifier = None
        clear_stateful_guidance(p)

    def postprocess(self, p, processed, *args, **kwargs):
        self._clear_run_state(p)

    def cleanup(self, p, *args, **kwargs):
        self._clear_run_state(p)

    def _process_before_every_sampling(self, p, args: SimpleNamespace):
        # The global pre-denoiser hook applies whatever DCW state p holds: a
        # pass without DCW (e.g. hires after it was dropped for the sampler)
        # must not keep correcting towards the previous pass's history.
        self._clear_run_state(p)
        active_sampler = (
            (getattr(p, "hr_sampler_name", None) or p.sampler_name)
            if getattr(p, "is_hr_pass", False)
            else p.sampler_name
        )
        # SMC with alpha <= 0 installs nothing, so it must not evict Momentum.
        if str(args.guidance_mode) == SMC_GUIDANCE and float(args.smc_alpha) <= 0.0:
            args.guidance_mode = STANDARD_GUIDANCE
        conflict_state = resolve_guidance_conflicts(
            sampler=str(active_sampler),
            mode=str(args.guidance_mode),
            momentum=bool(args.momentum_enable),
            dcw=bool(args.dcw_enable),
            inpaint_mask=getattr(p, "mask", None) is not None,
        )
        args.guidance_mode = conflict_state.mode
        args.momentum_enable = conflict_state.momentum
        args.dcw_enable = conflict_state.dcw
        # Every mode but Standard installs a combine hook: SMC with alpha <= 0
        # became Standard above, and the resolver only resets modes to it.
        cfg_mode_enabled = args.guidance_mode != STANDARD_GUIDANCE
        dcw_enabled = bool(args.dcw_enable) and not math.isclose(float(args.dcw_lambda), 0.0)
        if not args.enable or not _is_anima(p):
            return

        # Every _record() key is the input's ``infotext`` key, so
        # pasted parameters restore the panel.
        _record(p, "enable", True)

        if conflict_state.messages:
            resolution = "; ".join(conflict_state.messages)
            record_conflict_resolution(p, *conflict_state.messages)
            logger.warning("Anima compatibility resolver: %s", resolution)

        _record_switched_off(p, args, dcw_enabled)
        _install_sampler_tuning(p, args, active_sampler)

        if not (
            args.skim_enable
            or cfg_mode_enabled
            or dcw_enabled
            or args.modulation_enable
            or args.nag_enable
            or args.momentum_enable
            or args.guidance_range_enable
        ):
            return

        unet = p.sd_model.forge_objects.unet
        patched = _install_modulation(p, args, unet) if args.modulation_enable else None
        unet = unet.clone() if patched is None else patched
        predictor = unet.model.predictor
        if args.nag_enable:
            _install_nag(p, args, unet, predictor)
        _install_cfg_hooks(p, args, unet, predictor, cfg_mode_enabled)
        # resolve_guidance_conflicts() already dropped Momentum for unsupported
        # samplers and every mode but Standard CFG (or reset the mode to
        # Standard when Momentum was the last switch), and recorded why.
        if args.momentum_enable:
            _install_momentum(p, args, unet)
        if dcw_enabled:
            _install_dcw(p, args, unet)
        p.sd_model.forge_objects.unet = unet

        if args.skim_enable:
            _record_skim(p, args)
