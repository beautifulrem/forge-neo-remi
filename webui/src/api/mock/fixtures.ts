/** Mock fixtures (VITE_MOCK=1 and renderer tests) built with concise schema node helpers. */
import type { Bootstrap, Models, PageSchema, PromptStyle } from "@/api/types"
import type { ChoiceOption, Node, RequiredInput, ScriptSchema, TabSchema, ToggleNode } from "@/ui/schema"
import { mockAdviceFor, mockCapabilitiesForPreset } from "./capabilities"

const options = (values: string[]): ChoiceOption[] => values.map((value) => ({ value, label: value }))

// Schema node builders emitting exact `Node` objects without repeating boilerplate keys.
const slider = (name: string, label: string, minimum: number, maximum: number, step: number, extra: Record<string, unknown> = {}): Node =>
  ({ type: "slider", name, label, minimum, maximum, step, ...extra }) as Node
const num = (name: string, label: string, minimum: number, maximum: number, step: number, extra: Record<string, unknown> = {}): Node =>
  ({ type: "number", name, label, minimum, maximum, step, ...extra }) as Node
const choice = (name: string, label: string, choices: string[] | ChoiceOption[], extra: Record<string, unknown> = {}): Node =>
  ({ type: "choice", name, label, choices: typeof choices[0] === "string" ? options(choices as string[]) : choices, ...extra }) as Node
const multi = (name: string, label: string, choices: string[] | ChoiceOption[], extra: Record<string, unknown> = {}): Node =>
  ({ type: "multichoice", name, label, choices: typeof choices[0] === "string" ? options(choices as string[]) : choices, ...extra }) as Node
const toggle = (name: string, label: string, extra: Record<string, unknown> = {}): ToggleNode => ({ type: "toggle", name, label, ...extra }) as ToggleNode
const text = (name: string, label: string, extra: Record<string, unknown> = {}): Node => ({ type: "text", name, label, ...extra }) as Node
const img = (name: string, label: string, extra: Record<string, unknown> = {}): Node => ({ type: "image", name, label, ...extra }) as Node
const seed = (name: string, label: string, extra: Record<string, unknown> = {}): Node => ({ type: "seed", name, label, ...extra }) as Node
const row = (children: Node[], extra: Record<string, unknown> = {}): Node => ({ type: "row", children, ...extra }) as Node
const col = (children: Node[], extra: Record<string, unknown> = {}): Node => ({ type: "column", children, ...extra }) as Node
const group = (children: Node[], extra: Record<string, unknown> = {}): Node => ({ type: "group", children, ...extra }) as Node
const section = (title: string, children: Node[], extra: Record<string, unknown> = {}): Node => ({ type: "section", title, children, ...extra }) as Node
const tabs = (children: Node[], extra: Record<string, unknown> = {}): Node => ({ type: "tabs", children, ...extra }) as Node
const tabNode = (title: string, children: Node[], extra: Record<string, unknown> = {}): Node => ({ type: "tab", title, children, ...extra }) as Node
const btn = (label: string, action: string, variant?: string): Node => ({ type: "button", label, action, ...(variant ? { variant } : {}) }) as Node
const out = (name: string, kind: string, label?: string): Node => ({ type: "output", name, kind, ...(label ? { label } : {}) }) as Node
const md = (t: string, extra: Record<string, unknown> = {}): Node => ({ type: "markdown", text: t, ...extra }) as Node
const slot = (s: string): Node => ({ type: "slot", section: s }) as Node
const jsonNode = (name: string, label: string, extra: Record<string, unknown> = {}): Node => ({ type: "json", name, label, ...extra }) as Node

export const SAMPLERS = options(["Euler a", "Euler", "DPM++ 2M", "DPM++ 2M SDE", "DPM++ SDE", "DPM++ 3M SDE", "DDIM", "UniPC", "LCM", "Heun", "DPM2", "LMS", "Restart", "ER SDE"])
export const SCHEDULERS = options(["Automatic", "Simple", "Karras", "Exponential", "SGM Uniform", "Beta"])

const IMG2IMG_MODES = ["img2img", "Sketch", "Inpaint", "Inpaint sketch", "Inpaint upload"]
const IMG2IMG_REQUIRED: RequiredInput[] = [
  { param: "init_img", message: "an image is required", when: { param: "mode", in: IMG2IMG_MODES } },
  { param: "mask", message: "paint a mask over the image", when: { param: "mode", eq: "Inpaint" } },
  { param: "sketch", message: "paint the area to inpaint", when: { param: "mode", eq: "Inpaint sketch" } },
  { param: "mask_upload", message: "a mask image is required", when: { param: "mode", eq: "Inpaint upload" } },
]

const sizeSlider = (tab: "txt2img" | "img2img", name: "width" | "height", extra: { on_change?: string }) =>
  slider(name, name === "width" ? "Width" : "Height", 64, tab === "txt2img" ? 4096 : 2048, 8, { integer: true, infotext: name === "width" ? "Size-1" : "Size-2", ...extra })

function coreLayout(tab: "txt2img" | "img2img"): Node {
  const hires = tab === "txt2img" ? { on_change: "hr_resolution" } : {}
  const img2img: Node[] = tab === "img2img"
    ? [
        group([
          choice("mode", "Mode", IMG2IMG_MODES, { style: "radio", hidden: true }),
          tabs(IMG2IMG_MODES.map((m) => tabNode(m, [], { value: m })), { bind: "mode" }),
          img("init_img", "Image for img2img", { kind: "image", mode: "RGBA" }),
          img("sketch", "Sketch", { kind: "sketch", source: "init_img", mode: "RGBA", visible_if: { param: "mode", in: ["Sketch", "Inpaint sketch"] } }),
          img("mask", "Mask", { kind: "mask", source: "init_img", visible_if: { param: "mode", eq: "Inpaint" } }),
          img("mask_upload", "Mask", { kind: "mask", visible_if: { param: "mode", eq: "Inpaint upload" } }),
        ]),
        group(
          [
            slider("mask_blur", "Mask blur", 0, 64, 1, { integer: true }),
            row([
              choice("inpaint_full_res", "Inpaint area", ["Whole picture", "Only masked"], { style: "radio" }),
              slider("inpaint_full_res_padding", "Only masked padding, pixels", 0, 256, 4, { integer: true }),
            ]),
          ],
          { visible_if: { param: "mode", in: ["Inpaint", "Inpaint sketch", "Inpaint upload"] } },
        ),
        slider("denoising_strength", "Denoising strength", 0, 1, 0.01, { info: "How much the source image is changed; 0 keeps it, 1 replaces it." }),
      ]
    : []

  const resize = tab === "img2img"
    ? col(
        [
          choice("resize_tab", "Resize", ["Resize to", "Resize by"], { hidden: true }),
          tabs(
            [
              tabNode("Resize to", [sizeSlider(tab, "width", hires), sizeSlider(tab, "height", hires)], { value: "Resize to" }),
              tabNode("Resize by", [slider("scale_by", "Scale", 0.5, 4, 0.05), out("scale_by_resolution", "text")], { value: "Resize by" }),
            ],
            { bind: "resize_tab" },
          ),
        ],
        { width: "fill" },
      )
    : col([sizeSlider(tab, "width", hires), sizeSlider(tab, "height", hires)], { width: "fill" })

  return col([
    text("prompt", "Prompt", { lines: 3, max_lines: 12, prompt: true, placeholder: "Prompt\n({{generate}} to Generate ; {{skip}} to Skip ; {{interrupt}} to Interrupt)" }),
    text("negative_prompt", "Negative prompt", { lines: 2, max_lines: 8, prompt: true, placeholder: "Negative prompt" }),
    multi("styles", "Styles", styles.map((s) => ({ value: s.name, label: s.name }))),
    ...img2img,
    slot("sampler"),
    row([
      resize,
      btn("Swap", "swap_dimensions", "tool"),
      col([slider("batch_count", "Batch count", 1, 100, 1, { integer: true }), slider("batch_size", "Batch size", 1, 8, 1, { integer: true })], { width: 4 }),
    ]),
    slider("cfg_scale", "CFG Scale", 1, 30, 0.5, { info: "How strongly the image follows the prompt." }),
    md("CFG **1** disables the negative prompt.", { visible_if: { param: "cfg_scale", lte: 1 } }),
    slot("seed"),
    ...(tab === "txt2img"
      ? [
          section(
            "Hires. fix",
            [
              out("hr_final_resolution", "text"),
              row([
                choice("hr_upscaler", "Upscaler", ["Latent", "Latent (bicubic)", "ESRGAN_4x", "R-ESRGAN 4x+", "SwinIR 4x"], { width: 6 }),
                slider("hr_second_pass_steps", "Hires steps", 0, 150, 1, { integer: true, width: 6 }),
              ]),
              row([
                slider("denoising_strength", "Denoising strength", 0, 1, 0.01, { width: 6 }),
                slider("hr_scale", "Upscale by", 1, 4, 0.05, { width: 6, on_change: "hr_resolution", inactive_if: { any: [{ param: "hr_resize_x", gt: 0 }, { param: "hr_resize_y", gt: 0 }] } }),
              ]),
              row([
                slider("hr_resize_x", "Resize width to", 0, 4096, 8, { integer: true, width: 6, on_change: "hr_resolution", inactive_if: { param: "hr_resize_x", lte: 0 } }),
                slider("hr_resize_y", "Resize height to", 0, 4096, 8, { integer: true, width: 6, on_change: "hr_resolution", inactive_if: { param: "hr_resize_y", lte: 0 } }),
              ]),
              md("> Upscaling beyond **2×** needs a lot of VRAM.", { visible_if: { param: "hr_scale", gt: 2 } }),
              group([text("hr_prompt", "Hires prompt", { lines: 2, prompt: true, placeholder: "Leave empty to reuse the prompt" }), text("hr_negative_prompt", "Hires negative prompt", { lines: 2, prompt: true })], { title: "Hires prompts", open: false }),
            ],
            { open: false, enable: toggle("enable_hr", "Hires. fix", { exclusive: { group: "pid_hires", member: "hires" }, on_change: "hr_resolution" }) },
          ),
        ]
      : []),
    slot("accordions"),
    { type: "separator" },
    group([choice("script", "Script", ["None", "X/Y/Z plot", "Prompt matrix"], { info: "Selectable scripts change how the batch is produced." }), slot("scripts")]),
  ])
}

const coreDefaults = (tab: "txt2img" | "img2img") => ({
  prompt: "1girl, solo, (masterpiece:1.2), cherry blossoms, <lora:watercolor_pastel_v1_0:0.8>",
  negative_prompt: "lowres, bad anatomy, watermark",
  width: 1024, height: 1024, batch_count: 1, batch_size: 1, cfg_scale: 5, styles: [], script: "None",
  ...(tab === "txt2img"
    ? { enable_hr: false, hr_upscaler: "Latent", hr_second_pass_steps: 0, denoising_strength: 0.7, hr_scale: 2, hr_resize_x: 0, hr_resize_y: 0, hr_prompt: "", hr_negative_prompt: "" }
    : { mode: "img2img", init_img: null, sketch: null, mask: null, mask_upload: null, mask_blur: 4, inpaint_full_res: "Only masked", inpaint_full_res_padding: 32, denoising_strength: 0.75, resize_tab: "Resize to", scale_by: 1 }),
})

// ---------------------------------------------------------------- scripts

const ANIMA: ScriptSchema = {
  id: "anima", title: "Anima", kind: "alwayson", section: null, order: 0,
  layout: section(
    "Anima",
    [
      tabs([
        tabNode("Preset", [
          choice("preset", "Preset", [{ value: "balanced", label: "Balanced" }, { value: "detail", label: "Detail" }, { value: "speed", label: "Speed" }], { style: "radio", preset: "preset" }),
          row([btn("Apply preset", "apply_preset", "primary"), btn("Reset to recommended", "recommended", "ghost")]),
          md("Presets set **sampler**, **steps** and **CFG** together. See the [Anima guide](https://example.com/anima) for details.\n\n- *Balanced*: quality and speed\n- *Detail*: more steps, lower CFG\n- *Speed*: fewest steps"),
          out("status", "text", "Status"),
        ]),
        tabNode("Sampling", [
          group(
            [
              row([num("shift", "Timestep shift", 0, 10, 0.1, { precision: 2, infotext: "Anima shift" }), slider("rescale", "Guidance rescale", 0, 1, 0.05)]),
              multi("quality_tags", "Quality tags", ["masterpiece", "best quality", "very aesthetic", "absurdres", "newest", "highres"], { allow_custom: true, info: "Appended to the prompt; type to add your own." }),
              row([toggle("lock_steps", "Lock steps", { exclusive: { group: "anima-lock", member: "steps" } }), toggle("lock_cfg", "Lock CFG", { exclusive: { group: "anima-lock", member: "cfg" } })]),
              { type: "color", name: "tint", label: "Color tint", visible_if: { any: [{ param: "preset", eq: "detail" }, { param: "core.enable_hr" }] } },
            ],
            { enabled_if: { param: "enable" } },
          ),
          md("Enable Anima to edit these parameters.", { visible_if: { not: { param: "enable" } } }),
        ]),
        tabNode("Blocks", [
          {
            type: "custom", name: "block_weights", label: "Block weights", widget: "block-weights",
            props: { blocks: ["IN0", "IN1", "IN2", "IN3", "MID", "OUT0", "OUT1", "OUT2", "OUT3"], minimum: 0, maximum: 1.5, step: 0.05, presets: [{ label: "All 1", values: [1, 1, 1, 1, 1, 1, 1, 1, 1] }, { label: "Style only", values: [0, 0, 0, 0, 0, 1, 1, 1, 1] }] },
          },
          jsonNode("advanced", "Advanced (JSON)", { info: "Raw options passed to the sampler patch." }),
          { type: "state", name: "internal_state", label: "" },
        ]),
      ]),
    ],
    { open: true, enable: toggle("enable", "Enable Anima") },
  ),
  defaults: { enable: false, preset: "balanced", shift: 3, rescale: 0, quality_tags: ["masterpiece", "best quality"], lock_steps: false, lock_cfg: false, tint: "#ff9ec7", block_weights: [1, 1, 1, 1, 1, 1, 1, 1, 1], advanced: { sigma_max: 14.6, rho: 7 }, internal_state: { version: 2 } },
  args: ["enable", "preset", "shift", "rescale", "quality_tags", "lock_steps", "lock_cfg", "tint", "block_weights", "advanced", "internal_state"],
}

const CONTROLNET: ScriptSchema = {
  id: "controlnet", title: "ControlNet", kind: "alwayson", section: null, order: 10,
  layout: section(
    "ControlNet Unit 0",
    [
      row([img("image", "Control image", { kind: "image", width: 6 }), img("mask", "Control mask", { kind: "mask", source: "image", width: 6 })]),
      choice("module", "Preprocessor", ["none", "canny", "depth_anything_v2", "openpose_full", "lineart_anime", "tile_resample"], { style: "radio" }),
      choice("model", "Model", ["None", "control_v11p_sd15_canny", "noobai_xl_depth", "illustrious_lineart"], { allow_custom: true, on_change: "model_changed" }),
      slider("weight", "Control weight", 0, 2, 0.05),
      { type: "file", name: "custom_model", label: "Custom model file", accept: ".safetensors,.pth" },
      md("Anima is enabled: control weights are rescaled automatically.", { visible_if: { all: [{ param: "anima.enable" }, { param: "enabled" }] } }),
      { type: "html", text: '<p>Need models? See the <a href="https://huggingface.co/lllyasviel">model list</a>.<script>alert("xss")</script><img src="x" onerror="alert(1)"></p>' },
    ],
    { enable: toggle("enabled", "Enable") },
  ),
  defaults: { enabled: false, image: null, mask: null, module: "none", model: "None", weight: 1, custom_model: null },
  args: ["enabled", "image", "mask", "module", "model", "weight", "custom_model"],
}

const BATCH: ScriptSchema = {
  id: "batch-tools", title: "Batch tools", kind: "alwayson", section: null, order: 20,
  layout: section("Batch tools", [
    { type: "image_list", name: "references", label: "Reference images" },
    multi("steps_to_save", "Save intermediate", ["Before hires", "Mask", "Grid"], { style: "checkboxes" }),
    btn("Analyze references", "analyze", "secondary"),
    { type: "gallery", name: "analysis", label: "Analysis" },
    out("report", "json", "Report"),
    out("summary", "html"),
  ]),
  defaults: { references: [], steps_to_save: [] },
  args: ["references", "steps_to_save"],
}

const SEED: ScriptSchema = {
  id: "seed", title: "Seed", kind: "alwayson", section: "seed", order: 0,
  layout: group(
    [
      row([seed("seed", "Seed", { infotext: "Seed", width: "fill" }), toggle("subseed_show", "Extra")]),
      row([seed("subseed", "Variation seed", { infotext: "Variation seed", width: "fill" }), slider("subseed_strength", "Variation strength", 0, 1, 0.01, { width: 6 })], { visible_if: { param: "subseed_show" } }),
    ],
    { open: true },
  ),
  defaults: { seed: -1, subseed_show: false, subseed: -1, subseed_strength: 0 },
  args: ["seed", "subseed_show", "subseed", "subseed_strength"],
}

const SAMPLER: ScriptSchema = {
  id: "sampler", title: "Sampler", kind: "alwayson", section: "sampler", order: 0,
  layout: row([
    choice("sampler_name", "Sampling method", SAMPLERS, { width: 5, infotext: "Sampler" }),
    choice("scheduler", "Schedule type", SCHEDULERS, { width: 4, infotext: "Schedule type" }),
    slider("steps", "Sampling steps", 1, 150, 1, { integer: true, width: "fill", infotext: "Steps" }),
  ]),
  defaults: { steps: 28, sampler_name: "Euler a", scheduler: "Automatic" },
  args: ["steps", "sampler_name", "scheduler"],
}

const REFINER: ScriptSchema = {
  id: "refiner", title: "Refiner", kind: "alwayson", section: "accordions", order: 0,
  layout: section(
    "Refiner",
    [row([choice("checkpoint", "Checkpoint", ["", "animagine-xl-4.0.safetensors", "noobai-xl-vpred-1.0.safetensors"], { width: "fill" }), slider("switch_at", "Switch at", 0.01, 1, 0.01, { width: 6 })])],
    { open: false, enable: toggle("enable", "Refiner") },
  ),
  defaults: { enable: false, checkpoint: "", switch_at: 0.8 },
  args: ["enable", "checkpoint", "switch_at"],
}

const XYZ: ScriptSchema = {
  id: "xyz-plot", title: "X/Y/Z plot", kind: "selectable", section: "scripts", order: 0,
  visible_if: { param: "core.script", eq: "X/Y/Z plot" },
  layout: col([row([choice("x_type", "X type", ["Nothing", "Seed", "Steps", "CFG Scale", "Sampler"], { width: 4 }), text("x_values", "X values", { placeholder: "1-5, 10", width: "fill" })]), toggle("draw_legend", "Draw legend")]),
  defaults: { x_type: "Nothing", x_values: "", draw_legend: true },
  args: ["x_type", "x_values", "draw_legend"],
}

const PROMPT_MATRIX: ScriptSchema = {
  id: "prompt-matrix", title: "Prompt matrix", kind: "selectable", section: "scripts", order: 1,
  visible_if: { param: "core.script", eq: "Prompt matrix" },
  layout: col([toggle("put_at_start", "Put variable parts at start of prompt"), num("margin", "Grid margins (px)", 0, 500, 2, { integer: true })]),
  defaults: { put_at_start: false, margin: 0 },
}

const MISC: ScriptSchema = {
  id: "misc-ext", title: "Misc extension", kind: "alwayson", section: "unknown-slot", order: 99,
  layout: group([jsonNode("flag", "Flag"), jsonNode("pair", "Pair")], { open: true }),
  defaults: { flag: true, pair: [0.5, "auto"] },
}

export function tabSchema(tab: "txt2img" | "img2img"): TabSchema {
  const preset = String(bootstrap.options.forge_preset ?? "xl")
  const capabilities = mockCapabilitiesForPreset(preset, String(bootstrap.options.sd_model_checkpoint ?? ""), String(bootstrap.options.forge_unet_storage_dtype ?? ""))
  const coreDefaultValues = coreDefaults(tab)
  const animaGated = preset !== "xl" && preset !== "sd" && !capabilities.capabilities.includes("anima_hooks")
  const scripts: ScriptSchema[] = [
    SEED, SAMPLER, REFINER,
    animaGated
      ? { ...ANIMA, requires_capabilities: ["anima_hooks"], applicable: false, inapplicable_reason: `Requires Anima engine hooks (active model: ${capabilities.engine_label ?? capabilities.preset})`, inapplicable_template: "Requires {{capabilities}} (active model: {{model}})", inapplicable_params: { capabilities: ["Anima engine hooks"], model: capabilities.engine_label ?? capabilities.preset } }
      : { ...ANIMA, applicable: true },
    CONTROLNET, BATCH, XYZ, PROMPT_MATRIX, MISC,
  ]
  const scriptDefaults = Object.fromEntries(scripts.map((s) => [s.id, s.defaults]))
  return {
    version: 1, tab,
    core: { owner: "core", layout: coreLayout(tab), defaults: coreDefaultValues, required: tab === "img2img" ? IMG2IMG_REQUIRED : [] },
    scripts, capabilities,
    advice: mockAdviceFor(preset, coreDefaultValues, scriptDefaults, bootstrap.options as Record<string, unknown>),
    conflict_params: [...(tab === "txt2img" ? ["core.enable_hr"] : []), "anima.lock_cfg", "anima.lock_steps", "refiner.checkpoint", "refiner.enable", "sampler.sampler_name", "sampler.scheduler"],
  }
}

export const extrasSchema: TabSchema = {
  version: 1, tab: "extras",
  core: {
    owner: "core",
    layout: col([img("image", "Source"), choice("upscaler_1", "Upscaler", ["None", "Lanczos", "Nearest", "R-ESRGAN 4x+"]), slider("upscaling_resize", "Scale by", 1, 8, 0.05)]),
    defaults: { image: null, upscaler_1: "Lanczos", upscaling_resize: 2 },
    required: [{ param: "image", message: "an image is required", when: true }],
  },
  scripts: [],
}

export const toolboxPage: PageSchema = {
  version: 1, id: "toolbox", title: "Toolbox", owner: "page:toolbox",
  layout: col([
    md("## Toolbox\nA schema-rendered extension page."),
    text("text", "Text to transform", { lines: 3 }),
    choice("transform", "Transform", ["upper", "lower", "reverse"], { style: "radio" }),
    btn("Run", "run", "primary"),
    out("result", "text", "Result"),
    section(
      "Prompt kit",
      [
        text("kit_prompt", "Consolidated prompt", { lines: 2 }),
        row([
          btn("Build prompt", "kit_build", "secondary"),
          { type: "custom", name: "kit_send", widget: "send-button", label: "", persist: false, submit: false, props: { to: "prompt", source: "kit_prompt", label: "Send to txt2img Prompt" } },
          { type: "custom", name: "kit_replace", widget: "send-button", label: "", persist: false, submit: false, props: { to: "prompt", source: "kit_prompt", mode: "replace", label: "Replace txt2img Prompt" } },
          btn("Clear all fields", "kit_clear", "danger"),
        ]),
        row([col([text("kit_quality", "Quality"), text("kit_subject", "Subject")]), col([text("kit_series", "Series"), text("kit_general", "General tags")])]),
        out("kit_status", "text"),
      ],
      { open: true },
    ),
  ]),
  defaults: { text: "Hello Remi", transform: "upper", kit_prompt: "", kit_send: null, kit_replace: null, kit_quality: "masterpiece", kit_subject: "1girl", kit_series: "", kit_general: "smile" },
}

// ---------------------------------------------------------------- app

export const MOCK_SOURCE_URL = "https://github.com/beautifulrem/forge-neo-remi/tree/remi"

export const bootstrap: Bootstrap = {
  version: "remi-mock",
  features: ["jobs", "uploads", "preview.binary", "folders.open"],
  tabs: ["txt2img", "img2img", "extras", "png-info", "gallery", "networks", "queue", "settings", "extensions"],
  pages: [{ id: "toolbox", title: "Toolbox", icon: "wrench" }, { id: "json-builder", title: "JSON Builder", icon: "braces", widget: "json-builder" }],
  locales: [{ id: "zh_CN", name: "简体中文" }],
  locale: null,
  options: {
    sd_model_checkpoint: "animagine-xl-4.0.safetensors [a1b2c3]", forge_preset: "xl", forge_additional_modules: [], forge_unet_storage_dtype: "Automatic",
    keyedit_precision_attention: 0.1, keyedit_precision_extra: 0.05, keyedit_move: true, ctrl_enter_interrupt: false, show_progress_in_title: true,
    prevent_screen_sleep_during_generation: true, notification_volume: 60, js_modal_lightbox: true, js_modal_lightbox_initially_zoomed: false,
    js_live_preview_in_modal_lightbox: true, send_seed: true, send_size: true,
  },
  models: { checkpoint: "animagine-xl-4.0.safetensors [a1b2c3]", vae: "Automatic", text_encoders: [], modules: [] },
  not_ported: [],
  auth: { required: false, source_url: MOCK_SOURCE_URL },
  queue: { size: 0, paused: false, running: null },
  user_assets: ["user.css"],
}

const GB = 1024 ** 3
export const models: Models = {
  checkpoints: (
    [
      ["animagine-xl-4.0.safetensors [a1b2c3]", "xl", 6.46],
      ["noobai-xl-vpred-1.0.safetensors [d4e5f6]", "xl", 6.62],
      ["illustrious-xl-v2.safetensors [0718aa]", "xl", 6.46],
      ["anima-preview.safetensors [99c0de]", "anima", 3.9],
      ["flux1-dev-fp8.safetensors [5e1f00]", "flux", 11.1],
    ] as const
  ).map(([title, arch, size]) => ({ name: title.replace(/ \[.*\]$/, ""), title, arch, size: Math.round(size * GB) })),
  vae: [{ name: "Automatic" }, { name: "sdxl_vae.safetensors" }],
  text_encoders: [{ name: "clip_l.safetensors" }, { name: "t5xxl_fp8.safetensors" }],
  modules: (
    [
      ["sdxl_vae.safetensors", 0.31], ["ae.safetensors", 0.31], ["qwen_image_vae.safetensors", 0.24],
      ["clip_l.safetensors", 0.23], ["t5xxl_fp8_e4m3fn.safetensors", 4.6], ["qwen_3_06b_base.safetensors", 1.1],
    ] as const
  ).map(([name, gb]) => ({ name, size: Math.round(gb * GB) })),
  unet_dtypes: ["Automatic", "Automatic (fp16 LoRA)", "float8-e4m3fn", "float8-e4m3fn (fp16 LoRA)", "float8-e5m2", "float8-e5m2 (fp16 LoRA)", "float8-e4m3fn (Anima scaled)", "int8 (Anima ConvRot)"],
  presets: ["sd", "xl", "flux", "klein", "qwen", "lumina", "zit", "wan", "anima", "ernie", "pid", "krea", "qwen21", "moss", "flux3", "sd3"],
  samplers: SAMPLERS.map((s) => ({ name: String(s.value), aliases: [] })),
  schedulers: SCHEDULERS.map((s) => ({ name: String(s.value) })),
  upscalers: [{ name: "Latent" }, { name: "R-ESRGAN 4x+" }],
  styles: [],
}

export const styles: PromptStyle[] = [
  { name: "Anime quality", prompt: "masterpiece, best quality, {prompt}, very aesthetic", negative_prompt: "lowres, worst quality, bad anatomy" },
  { name: "Watercolor", prompt: "watercolor (medium), soft colors", negative_prompt: "photorealistic" },
  { name: "Cinematic", prompt: "cinematic lighting, depth of field, film grain", negative_prompt: "" },
]

export const serverCatalogZh: Record<string, string> = {
  // pi-lens-ignore: no-dupe-keys -- false positive: the rule reads only the first fragment of "Prompt\n(…)" below
  Prompt: "提示词",
  "Prompt\n({{generate}} to Generate ; {{skip}} to Skip ; {{interrupt}} to Interrupt)": "提示词\n（{{generate}} 生成；{{skip}} 跳过；{{interrupt}} 中断）",
  "Negative prompt": "反向提示词",
  "requires Remi {{required}} or newer; this is Remi {{running}}": "需要 Remi {{required}} 或更新版本；当前为 Remi {{running}}",
  "Sampling method": "采样方法",
  Sampler: "采样器",
  "Resize to": "调整到",
  "Resize by": "按倍率缩放",
  "Scale by": "按倍率缩放",
  "Schedule type": "调度类型",
  "Sampling steps": "迭代步数",
  Width: "宽度",
  Height: "高度",
  "Batch count": "批次数",
  "Batch size": "单批数量",
  "CFG Scale": "提示词引导系数 (CFG)",
  Seed: "随机数种子",
  "Hires. fix": "高分辨率修复",
  Upscaler: "放大算法",
  "Hires steps": "高分迭代步数",
  "Denoising strength": "重绘幅度",
  "Upscale by": "放大倍数",
  Script: "脚本",
  None: "无",
  "Enable Anima": "启用 Anima",
  Preset: "预设",
  Balanced: "均衡",
  Detail: "细节",
  Speed: "速度",
  "Variation seed": "差异随机种子",
  Extra: "更多",
  Refiner: "精炼器",
  Checkpoint: "模型",
  "Switch at": "切换时机",
  "Variation strength": "差异强度",
  Swap: "交换",
  Infotext: "生成信息",
  "Infotext is what the webui calls the text that contains generation parameters, and can be used to generate the same image again.":
    "生成信息（Infotext）是 WebUI 对包含生成参数的文本的称呼，可用于再次生成相同的图像。",
  "an image is required": "需要一张图像",
  "the server stopped while the job ran": "任务运行时服务器停止了",
  "Out of memory: the model was unloaded": "内存不足：模型已卸载",
  "the job's end could not be saved": "未能保存任务的结束状态",
  "deleted from the queue": "已从队列中删除",
  "not replayable: its arguments do not map to the current parameters": "无法重放：其参数与当前参数对应不上",
  "a recipe named {{name}} already exists": "已存在名为 {{name}} 的配方",
  "recipe name is required": "请填写配方名称",
  "chain is already {{status}}": "管线已处于 {{status}} 状态",
  "only queued jobs can be edited": "只能编辑排队中的任务",
  "the job is not queued any more": "该任务已不在队列中",
  "the model was not loaded": "模型未能加载",
  "Requires {{capabilities}} (active model: {{model}})": "需要 {{capabilities}}（当前模型：{{model}}）",
  "Anima engine hooks": "Anima 引擎钩子",
  "Active model lacks required capabilities: {{capabilities}}": "当前模型缺少所需能力：{{capabilities}}",
  "Qwen-Image-2.1 Turbo detected with steps={{steps}}, cfg={{cfg}}: the 8-step distilled Turbo checkpoint/LoRA works best at ~8 steps with CFG 1.0.":
    "检测到 Qwen-Image-2.1 Turbo，steps={{steps}}，cfg={{cfg}}：8 步蒸馏的 Turbo 模型或 LoRA 在约 8 步、CFG 1.0 时效果最好。",
  "Set Turbo (8 steps · CFG 1.0)": "设为 Turbo（8 步 · CFG 1.0）",
  "must be at most {{maximum}}, got {{value}}": "不能大于 {{maximum}}，当前为 {{value}}",
  "must be at least {{minimum}}, got {{value}}": "不能小于 {{minimum}}，当前为 {{value}}",
  "expected a number, got {{value}}": "应为数值，当前为 {{value}}",
  "expected a number, got {{type}}": "应为数值，当前为 {{type}}",
  "expected a finite number, got {{value}}": "应为有限数值，当前为 {{value}}",
  "a seed is required": "需要填写种子",
  "a seed is a whole number, got {{value}}": "种子须为整数，当前为 {{value}}",
  "a seed is -1 (random) or between 0 and {{maximum}}, got {{value}}": "种子须为 -1（随机）或 0 到 {{maximum}} 之间，当前为 {{value}}",
  "a choice is required": "需要选择一项",
  "{{value}} is not one of the choices ({{choices}})": "{{value}} 不在可选项中（{{choices}}）",
  "{{value}}: there are no choices": "{{value}}：没有可选项",
  "a mask image is required": "需要一张蒙版图像",
  "the prompt contains #invalid (mock validation demo)": "提示词含有 #invalid（mock 校验演示）",
  "{{value}} contains #invalid (mock validation demo)": "{{value}} 含有 #invalid（mock 校验演示）",
  "Preset “{{preset}}” applied": "已应用预设“{{preset}}”",
  "Recommended values restored": "已恢复推荐值",
  "Compatibility: LCM uses the SGM Uniform schedule": "兼容性：LCM 使用 SGM Uniform 调度",
  "Mock: no handler for {{action}}": "Mock：没有 {{action}} 的处理器",
}
