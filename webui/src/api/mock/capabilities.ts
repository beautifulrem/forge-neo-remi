/** Pure mock capability summaries & pre-submit workflow advice helpers. */
import type { AdviceItem, ModelCapabilitySummary } from "@/ui/schema"

type Values = Record<string, unknown>

type PresetSpec = Omit<ModelCapabilitySummary, "preset" | "supports_cfg_guidance" | "supports_negative_prompt" | "badges">

const PRESET_ALIASES: Record<string, string> = {
  sd15: "sd", sd1: "sd", sdxl: "xl", flux2: "klein", zimage: "zit", "z-image": "zit",
  krea2: "krea", "qwen-2.1": "qwen21", "qwen2.1": "qwen21", "moss-image": "moss", kromoss: "moss", "flux-3": "flux3", "flux.3": "flux3",
}

const STD_ATTN = ["sdpa", "flash", "sage"]
const DIT_QUANTS = ["bf16", "fp8", "scaled_fp8", "int8_convrot", "gguf"]
const BASE_QUANTS = ["bf16", "fp8", "gguf"]
const SD_QUANTS = ["fp16", "bf16", "fp8", "gguf"]

function preset(
  engine_label: string,
  defaults: [sampler: string, scheduler: string, steps: number, cfg_scale: number],
  extra: Partial<Omit<PresetSpec, "engine_label" | "defaults">> = {},
): PresetSpec {
  const capabilities = extra.capabilities ?? []
  const dit_name = extra.dit_name ?? null
  return {
    dit_name,
    engine_label,
    capabilities,
    max_references: extra.max_references ?? 0,
    reference_slot_format: extra.reference_slot_format ?? null,
    reference_slot_start: extra.reference_slot_start ?? 1,
    supports_rgba: capabilities.includes("rgba_output"),
    supports_control_blocks: capabilities.includes("control_blocks"),
    attention_backends: extra.attention_backends ?? STD_ATTN,
    quant_formats: extra.quant_formats ?? (dit_name ? DIT_QUANTS : BASE_QUANTS),
    compile_preset: capabilities.includes("per_block_compile") ? `${engine_label} per-block` : null,
    is_video: capabilities.includes("video"),
    frames: extra.frames ?? 1,
    use_distill: extra.use_distill ?? false,
    use_shift: extra.use_shift ?? true,
    defaults: { sampler: defaults[0], scheduler: defaults[1], steps: defaults[2], cfg_scale: defaults[3] },
  }
}

const PRESET_SPECS: Record<string, PresetSpec> = {
  sd: preset("SD 1.5", ["Euler a", "Automatic", 20, 7], { attention_backends: [...STD_ATTN, "xformers"], quant_formats: SD_QUANTS, use_shift: false }),
  xl: preset("SDXL", ["Euler a", "Automatic", 28, 5], { attention_backends: [...STD_ATTN, "xformers"], quant_formats: SD_QUANTS, use_shift: false }),
  flux: preset("FLUX.1", ["Euler", "Simple", 20, 1], { capabilities: ["distilled_cfg1", "multi_reference"], max_references: 1, quant_formats: ["bf16", "fp8", "gguf", "svdq", "nvfp4"], use_distill: true }),
  klein: preset("FLUX.2 Klein", ["Euler", "Simple", 20, 1], { capabilities: ["distilled_cfg1", "multi_reference"], max_references: 4, use_distill: true }),
  qwen: preset("Qwen-Image", ["Euler", "Simple", 24, 4], { capabilities: ["distilled_cfg1", "multi_reference"], max_references: 4, reference_slot_format: "Picture {i}" }),
  lumina: preset("Lumina-Image-2.0", ["Euler", "Simple", 24, 4]),
  zit: preset("Z-Image", ["Euler", "Simple", 8, 1], { dit_name: "zimage", capabilities: ["control_blocks", "distilled_cfg1", "multi_reference", "per_block_compile", "spectrum"], max_references: 4, use_distill: true }),
  wan: preset("Wan 2.2", ["Euler", "Simple", 20, 5], { capabilities: ["multi_reference", "video"], max_references: 1, frames: 81 }),
  anima: preset("Anima", ["ER SDE", "Automatic", 30, 4], { dit_name: "anima", capabilities: ["anima_hooks", "control_blocks", "multi_reference", "per_block_compile", "rgba_output", "spectrum"], max_references: 4, attention_backends: [...STD_ATTN, "masked_sdpa"] }),
  ernie: preset("ERNIE-Image", ["Euler", "Simple", 8, 1], { dit_name: "ernie", capabilities: ["distilled_cfg1", "per_block_compile", "spectrum"], use_distill: true }),
  pid: preset("PiD", ["Euler", "Simple", 1, 1], { capabilities: ["distilled_cfg1"], quant_formats: ["bf16", "fp8"], use_distill: true, use_shift: false }),
  krea: preset("Krea 2", ["Euler", "Simple", 24, 3.5], { dit_name: "krea2", capabilities: ["distilled_cfg1", "multi_reference", "per_block_compile", "spectrum"], max_references: 4 }),
  qwen21: preset("Qwen-Image-2.1", ["Euler", "Simple", 8, 1], { dit_name: "qwen21", capabilities: ["control_blocks", "distilled_cfg1", "multi_reference", "per_block_compile", "prefix_kv_cache", "rgba_output", "spectrum"], max_references: 10, reference_slot_format: "<image_{i}>", use_distill: true }),
  moss: preset("MOSS-Image", ["Euler", "Simple", 24, 3.5], { dit_name: "moss", capabilities: ["distilled_cfg1", "multi_reference", "per_block_compile", "spectrum", "structured_layout"], max_references: 4 }),
  flux3: preset("FLUX.3", ["Euler", "Simple", 8, 1], { dit_name: "flux3", capabilities: ["distilled_cfg1", "multi_reference", "per_block_compile", "spectrum", "structured_layout"], max_references: 10, reference_slot_format: "ref_image_{i}", reference_slot_start: 0, use_distill: true }),
}

export function normalizeMockPreset(p: string | null | undefined): string {
  const key = String(p ?? "xl").trim().toLowerCase() || "xl"
  return PRESET_ALIASES[key] ?? key
}

/** Builds a `ModelCapabilitySummary` matching `backend/nn/model_capabilities.py`. */
export function mockCapabilitiesForPreset(p: string | null | undefined, checkpoint?: string | null, dtype?: string | null): ModelCapabilitySummary {
  const norm = normalizeMockPreset(p)
  const spec = PRESET_SPECS[norm] ?? PRESET_SPECS.xl!
  const ckpt = String(checkpoint ?? "").toLowerCase()
  const combined = `${ckpt} ${String(dtype ?? "").toLowerCase()}`
  const badges: string[] = []
  if (ckpt.includes("diffusers") || ckpt.includes("model_index.json")) badges.push("Diffusers")
  const quantBadge = (
    [
      [/gguf/, "GGUF"],
      [/nvfp4|\bfp4\b/, "NVFP4"],
      [/svdq|nunchaku/, "SVDQuant"],
      [/convrot|int8/, "INT8-ConvRot"],
      [/fp8|float8|e4m3|e5m2/, "FP8"],
    ] as const
  ).find(([re]) => re.test(combined))?.[1]
  if (quantBadge) badges.push(quantBadge)
  if (spec.use_distill || /turbo|distill|lightning|dmd/.test(ckpt)) badges.push("Turbo")
  if (spec.supports_rgba) badges.push("RGBA")
  if (spec.supports_control_blocks) badges.push("Control")

  return {
    preset: norm,
    ...spec,
    capabilities: [...spec.capabilities],
    attention_backends: [...(spec.attention_backends ?? [])],
    quant_formats: [...(spec.quant_formats ?? [])],
    defaults: { ...spec.defaults },
    supports_cfg_guidance: true,
    supports_negative_prompt: true,
    badges,
  }
}

/** Derives pre-submit workflow advice items matching `backend/nn/dit_registry.py`. */
export function mockAdviceFor(p: string | null | undefined, core: Values = {}, scripts: Record<string, Values> = {}, options: Values = {}): AdviceItem[] {
  const norm = normalizeMockPreset(p)
  const items: AdviceItem[] = []
  const cfg = Number(core.cfg_scale ?? 5)
  const steps = Number(scripts.sampler?.steps ?? 28)

  if (norm === "qwen21") {
    if (steps > 12 || cfg > 1.5) {
      items.push({
        code: "qwen21.turbo_mismatch",
        severity: "warning",
        message: `Qwen-Image-2.1 Turbo detected with steps=${steps}, cfg=${cfg}: the 8-step distilled Turbo checkpoint/LoRA works best at ~8 steps with CFG 1.0.`,
        template: "Qwen-Image-2.1 Turbo detected with steps={{steps}}, cfg={{cfg}}: the 8-step distilled Turbo checkpoint/LoRA works best at ~8 steps with CFG 1.0.",
        params: { steps: String(steps), cfg: String(cfg) },
        patch: { "sampler.steps": { value: 8 }, cfg_scale: { value: 1 } },
        action_label: "Set Turbo (8 steps · CFG 1.0)",
      })
    }
    if (/^jpe?g$/i.test(String(options.samples_format ?? "png"))) {
      items.push({ code: "qwen21.rgba_jpeg", severity: "warning", message: "Output format is JPEG; switch to PNG to keep alpha transparency.", patch: { __options__: { samples_format: "png" } }, action_label: "Switch Output to PNG" })
    }
  } else if ((norm === "flux3" || norm === "flux" || norm === "klein") && cfg > 1.5) {
    items.push({ code: `${norm}.distilled_cfg`, severity: "warning", message: "Distilled FLUX works best with CFG 1.0.", patch: { cfg_scale: { value: 1 } }, action_label: "Set CFG 1.0" })
  } else if (norm === "anima" && (steps < 20 || cfg > 6)) {
    items.push({ code: "anima.sampling_range", severity: "info", message: "Anima recommends 28–36 steps with CFG 3.5–5.0.", patch: { "sampler.steps": { value: 30 }, cfg_scale: { value: 4 } }, action_label: "Use Anima defaults" })
  } else if ((norm === "moss" || norm === "krea") && cfg > 4.5) {
    items.push({ code: `${norm}.cfg_hint`, severity: "info", message: "Lower CFG (3.0–4.0) preserves color balance on this DiT.", patch: { cfg_scale: { value: 3.5 } }, action_label: "Set CFG 3.5" })
  }

  if (String(scripts.sampler?.sampler_name ?? "") === "LCM" && cfg > 2.5) {
    items.push({ code: "sampler.lcm_cfg", severity: "warning", message: "LCM works best at low CFG (1.0–2.0) and 4–8 steps.", patch: { cfg_scale: { value: 1.5 }, "sampler.steps": { value: 6 } }, action_label: "Tune for LCM" })
  }
  return items
}
