/**
 * Mock /api/v2 server (VITE_MOCK=1): answers requests from fixtures and
 * simulates jobs, emitting the same WebSocket events and binary preview
 * frames as the real server. Generated "images" are served by the dev
 * server's mock plugin (vite.config.ts) as SVG under /api/v2/files/mock-*.
 */
import { materializeStyles } from "@/features/prompt-editor/styles/apply-styles"
import { encodeFrame, FrameFormat } from "../frames"
import { buildIndex } from "@/ui/form-index"
import type { InputNode, ValidationError } from "@/ui/schema"
import { missingInputs, tabOwners } from "@/ui/tab"
import type { ActionRequest, Bootstrap, FormTab, InfotextParsed, Job, JobOutput, JobRequest, PromptStyle, TokenCountRequest } from "../types"
import { bootstrap, extrasSchema, models, serverCatalogZh, styles, tabSchema, toolboxPage } from "./fixtures"
import { broadcast, broadcastBinary } from "./socket"
import { adminRoutes } from "./admin"
import { authRoutes, mockRefusal } from "./auth"
import { mockAdviceFor, mockCapabilitiesForPreset } from "./capabilities"
import { missingLoras, networkRoutes } from "./networks"
import { libraryRoutes } from "./library"
import { loadPendingModel } from "./model"
import { workbenchRoutes } from "./workbench"

type Handler = (match: RegExpExecArray, body: unknown, url: URL, headers: Headers) => unknown | Promise<unknown>

/** Thrown by a handler to answer with an error status and JSON body. */
export class MockHttpError extends Error {
  readonly status: number
  readonly body: unknown
  constructor(status: number, body: unknown) {
    super(`HTTP ${status}`)
    this.status = status
    this.body = body
  }
}

/** A refused queue, pipeline or recipe operation, as the server answers it: the English sentence and its template and values. */
export function refused(status: number, template: string, params: Record<string, string> = {}): MockHttpError {
  const detail = template.replace(/\{\{(\w+)\}\}/g, (match, name: string) => params[name] ?? match)
  return new MockHttpError(status, { detail, template, params })
}

const jobs: Job[] = []
let seq = 0
let uploadSeq = 0
let running: { id: string; cancel: () => void; skip: () => void } | null = null
const queue: { job: Job; request: JobRequest }[] = []
const requests = new Map<string, JobRequest>()

const delay = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms))

function json(data: unknown, status = 200): Response {
  return new Response(data === undefined ? null : JSON.stringify(data), {
    status: data === undefined ? 204 : status,
    headers: { "Content-Type": "application/json" },
  })
}

// ---------------------------------------------------------------- actions

type Values = Record<string, unknown>

const PRESETS: Record<string, [sampler: string, steps: number, cfg: number]> = {
  balanced: ["Euler a", 28, 5],
  detail: ["DPM++ 2M", 40, 4],
  speed: ["Euler a", 16, 4.5],
}

/** UI preset → [size, cfg, sampler, steps] (a stand-in for `forge_preset_patch`). */
const FORGE_PRESETS: Record<string, [number, number, string, number]> = {
  sd: [512, 7, "Euler a", 20],
  xl: [1024, 5, "Euler a", 28],
  flux: [1024, 1, "Euler", 20],
  klein: [1024, 1, "Euler", 20],
  qwen: [1024, 4, "Euler", 24],
  lumina: [1024, 4, "Euler", 24],
  zit: [1024, 1, "Euler", 8],
  wan: [832, 5, "Euler", 20],
  anima: [1024, 4, "ER SDE", 30],
  ernie: [1024, 1, "Euler", 8],
  pid: [1024, 1, "Euler", 1],
  krea: [1024, 3.5, "Euler", 24],
  qwen21: [1024, 1, "Euler", 8],
  moss: [1024, 3.5, "Euler", 24],
  flux3: [1024, 1, "Euler", 8],
}

/** The Hires. fix target size (`calculate_target_resolution`): the resize sizes win over the factor; one left at 0 keeps the aspect ratio. */
function hiresTarget(core: Values): { width: number; height: number } {
  const width = Number(core.width ?? 1024)
  const height = Number(core.height ?? 1024)
  const x = Number(core.hr_resize_x ?? 0)
  const y = Number(core.hr_resize_y ?? 0)
  if (x > 0 && y > 0) return { width: x, height: y }
  if (x > 0) return { width: x, height: Math.round((x * height) / width) }
  if (y > 0) return { width: Math.round((y * width) / height), height: y }
  const scale = Number(core.hr_scale ?? 2)
  return { width: Math.round(width * scale), height: Math.round(height * scale) }
}

/** The Hires. fix output line (`remi.core.actions.hires_resolution`): a translatable message. */
function hiresLine(core: Values): { text: string; params: Record<string, string> } | "" {
  if (!core.enable_hr) return ""
  const snap = (n: number) => Math.round(n / 8) * 8
  const target = hiresTarget(core)
  return { text: "from {{from}} to {{to}}", params: { from: `${Number(core.width ?? 1024)}×${Number(core.height ?? 1024)}`, to: `${snap(target.width)}×${snap(target.height)}` } }
}

/**
 * A stand-in for `remi.core.conflicts.conflict_patch`, over the whole form
 * (`values` = core, `scripts` = the other owners). Keys are relative to core.
 * Rules: the Anima locks are one-of-two; Hires. fix and the refiner exclude
 * each other (the last one switched on wins); LCM pins the SGM Uniform schedule.
 */
export function conflictPatch(core: Values, scripts: Record<string, Values>, selected: string | undefined) {
  const patch: Record<string, unknown> = {}
  const anima = scripts.anima ?? {}
  if (anima.lock_steps && anima.lock_cfg) {
    const keep = selected === "anima.lock_cfg" ? "lock_cfg" : "lock_steps"
    patch[`anima.${keep === "lock_cfg" ? "lock_steps" : "lock_cfg"}`] = { value: false }
  }
  const refiner = scripts.refiner ?? {}
  if (core.enable_hr && refiner.enable) {
    if (selected === "refiner.enable") patch.enable_hr = { value: false }
    else patch["refiner.enable"] = { value: false }
  }
  const lcm = scripts.sampler?.sampler_name === "LCM"
  patch["sampler.scheduler"] = lcm ? { value: "SGM Uniform", enabled: false } : { enabled: true }
  if (lcm && selected === "sampler.sampler_name") {
    patch.__toast__ = { level: "warning", message: "Compatibility: LCM uses the SGM Uniform schedule" }
  }
  return patch
}

export function actionPatch(owner: string, action: string, body: ActionRequest & { selected?: string }) {
  const values = body.values ?? {}
  const scripts = body.scripts ?? {}
  switch (`${owner}/${action}`) {
    case "core/swap_dimensions":
      return { width: { value: values.height }, height: { value: values.width } }
    case "core/hr_resolution":
      return { __outputs__: { hr_final_resolution: hiresLine(values) } }
    case "core/__forge_preset__": {
      const preset = String((body as { preset?: unknown }).preset ?? "sd")
      const [size, cfg, sampler, steps] = FORGE_PRESETS[preset] ?? FORGE_PRESETS.sd!
      bootstrap.options.forge_preset = preset
      const capabilities = mockCapabilitiesForPreset(
        preset,
        String(bootstrap.options.sd_model_checkpoint ?? ""),
        String(bootstrap.options.forge_unet_storage_dtype ?? ""),
      )
      // selects the preset's model: the next job loads it (model.ts)
      broadcast({ type: "options.changed", keys: ["forge_preset"] })
      return {
        width: { value: size },
        height: { value: size },
        cfg_scale: { value: cfg },
        "sampler.sampler_name": { value: sampler },
        "sampler.steps": { value: steps },
        __settings__: { forge_preset: preset },
        __capabilities__: capabilities,
        __advice__: mockAdviceFor(
          preset,
          { ...values, width: size, height: size, cfg_scale: cfg },
          { ...scripts, sampler: { ...(scripts.sampler ?? {}), sampler_name: sampler, steps } },
          bootstrap.options as Values,
        ),
      }
    }
    case "core/__conflicts__": {
      const patch = conflictPatch(values, scripts, body.selected)
      const preset = String(bootstrap.options.forge_preset ?? "xl")
      return {
        ...patch,
        __advice__: mockAdviceFor(preset, values, scripts, bootstrap.options as Values),
      }
    }
    case "core/__advice__": {
      const presetOverride = (body as { preset?: unknown }).preset
      const preset = typeof presetOverride === "string" && presetOverride ? presetOverride : String(bootstrap.options.forge_preset ?? "xl")
      return {
        __advice__: mockAdviceFor(preset, values, scripts, bootstrap.options as Values),
        __capabilities__: mockCapabilitiesForPreset(
          preset,
          String(bootstrap.options.sd_model_checkpoint ?? ""),
          String(bootstrap.options.forge_unet_storage_dtype ?? ""),
        ),
      }
    }
    case "anima/apply_preset": {
      const [sampler, steps, cfg] = PRESETS[String(values.preset)] ?? PRESETS.balanced ?? ["Euler a", 28, 5]
      return {
        enable: { value: true },
        "sampler.sampler_name": { value: sampler },
        "sampler.steps": { value: steps },
        "core.cfg_scale": { value: cfg },
        __toast__: { level: "success", message: { text: "Preset “{{preset}}” applied", params: { preset: String(values.preset) } } },
        __outputs__: { status: `Sampler ${sampler}, ${steps} steps, CFG ${cfg}` },
      }
    }
    case "anima/recommended":
      return { shift: { value: 3 }, rescale: { value: 0 }, __toast__: { level: "info", message: "Recommended values restored" } }
    case "controlnet/model_changed":
      return values.model === "None"
        ? { weight: { enabled: false, info: null } }
        : { weight: { enabled: true, info: `Recommended weight for ${String(values.model)}: 0.8` } }
    case "batch-tools/analyze": {
      const refs = Array.isArray(values.references) ? values.references : []
      return {
        __outputs__: {
          analysis: refs.length > 0 ? refs : ["mock-analysis-1-200", "mock-analysis-2-320"],
          report: { images: refs.length, average_brightness: 0.42 },
          summary: "<p><strong>Done.</strong> No issues found.</p>",
        },
      }
    }
    case "page:toolbox/run": {
      const text = String(values.text ?? "")
      const result =
        values.transform === "lower" ? text.toLowerCase() : values.transform === "reverse" ? [...text].reverse().join("") : text.toUpperCase()
      return { __outputs__: { result } }
    }
    case "page:toolbox/kit_build": {
      const parts = ["kit_quality", "kit_subject", "kit_series", "kit_general"].map((name) => String(values[name] ?? "").trim()).filter(Boolean)
      return { kit_prompt: { value: parts.join(", ") }, __outputs__: { kit_status: "✅ Prompt built" } }
    }
    case "page:toolbox/kit_clear":
      return {
        ...Object.fromEntries(["kit_prompt", "kit_quality", "kit_subject", "kit_series", "kit_general"].map((name) => [name, { value: "" }])),
        __outputs__: { kit_status: "⚪ Fields cleared" },
      }
    default:
      return { __toast__: { level: "warning", message: { text: "Mock: no handler for {{action}}", params: { action: `${owner}/${action}` } } } }
  }
}

// ---------------------------------------------------------------- validation

/**
 * A small version of the server's request validation (schema-format.md §3):
 * numbers must be finite and in range, seeds whole, choices listed, plus
 * the schema's required inputs, and a demo rule ("#invalid" in the prompt).
 * A refused value says what the server says (`remi/ui/nodes.py`): its English
 * sentence with the template and values of the `remi.ui.Sentence`, so the zh
 * preview translates it through the catalog sample (`serverCatalogZh`).
 */
export function validateJob(request: JobRequest): ValidationError[] {
  const schema = request.tab === "extras" ? extrasSchema : tabSchema(request.tab)
  const index = buildIndex(tabOwners(schema))
  const errors: ValidationError[] = []
  const owners: [string, Values][] = [["core", request.core], ...Object.entries(request.scripts ?? {})]
  for (const [owner, values] of owners) {
    for (const [name, value] of Object.entries(values ?? {})) {
      const node = index.inputs.get(owner)?.get(name)
      const refusal = node ? invalid(node, value) : null
      if (refusal) errors.push({ owner, param: name, ...refusal })
    }
  }
  errors.push(...missingInputs(schema, request))
  if (String(request.core.prompt ?? "").includes("#invalid")) {
    errors.push({ owner: "core", param: "prompt", message: "the prompt contains #invalid (mock validation demo)" })
  }
  return errors
}

/** Why a value is refused: a catalog key, or a sentence with its template and values. */
type Refusal = { message: string; template?: string; params?: Record<string, string> }

/** A `remi.ui.Sentence` as the server sends it: the English sentence, its template and its values (text). */
export function sentence(template: string, params: Record<string, string>): Refusal {
  return { message: template.replace(/\{\{(\w+)\}\}/g, (_, name: string) => params[name] ?? ""), template, params }
}

/** Python's `repr` of a JSON value, as the server writes a refused value into its sentence. */
export function pyRepr(value: unknown): string {
  if (typeof value === "string") return `'${value.replaceAll("\\", "\\\\").replaceAll("'", "\\'")}'`
  if (typeof value === "boolean") return value ? "True" : "False"
  if (value === null || value === undefined) return "None"
  return typeof value === "number" ? String(value) : JSON.stringify(value)
}

/** Python's type name of a JSON value. */
function pyType(value: unknown): string {
  if (value === null || value === undefined) return "NoneType"
  if (Array.isArray(value)) return "list"
  return { string: "str", number: "float", boolean: "bool" }[typeof value as string] ?? "dict"
}

/** A number from a JSON number or a numeric string (`to_number`), or why not. */
function toNumber(value: unknown): number | Refusal {
  if (typeof value === "boolean") return sentence("expected a number, got {{value}}", { value: pyRepr(value) })
  if (typeof value === "string") {
    const number = value.trim() === "" ? Number.NaN : Number(value.trim())
    return Number.isFinite(number) ? number : sentence("expected a number, got {{value}}", { value: pyRepr(value) })
  }
  if (typeof value !== "number") return sentence("expected a number, got {{type}}", { type: pyType(value) })
  return Number.isFinite(value) ? value : sentence("expected a finite number, got {{value}}", { value: pyRepr(value) })
}

const SEED_MAX = 2n ** 63n - 1n

/** A value that matches none of the choices (`match_choice`). */
function notAChoice(value: unknown, choices: readonly unknown[]): Refusal {
  if (choices.length === 0) return sentence("{{value}}: there are no choices", { value: pyRepr(value) })
  const shown = choices.slice(0, 8).map(pyRepr).join(", ") + (choices.length > 8 ? ", ..." : "")
  return sentence("{{value}} is not one of the choices ({{choices}})", { value: pyRepr(value), choices: shown })
}

function invalid(node: InputNode, value: unknown): Refusal | null {
  switch (node.type) {
    case "slider":
    case "number": {
      const number = toNumber(value)
      if (typeof number !== "number") return number
      // a slider clamps; a number field refuses what is out of range
      if (node.type === "number" && node.minimum != null && number < node.minimum) return sentence("must be at least {{minimum}}, got {{value}}", { minimum: String(node.minimum), value: String(number) })
      if (node.type === "number" && node.maximum != null && number > node.maximum) return sentence("must be at most {{maximum}}, got {{value}}", { maximum: String(node.maximum), value: String(number) })
      return null
    }
    case "seed": {
      if (value === null || value === undefined) return { message: "a seed is required" }
      const number = toNumber(value)
      if (typeof number !== "number") return number
      if (!Number.isInteger(number)) return sentence("a seed is a whole number, got {{value}}", { value: pyRepr(value) })
      if (number < -1 || BigInt(number) > SEED_MAX) return sentence("a seed is -1 (random) or between 0 and {{maximum}}, got {{value}}", { maximum: String(SEED_MAX), value: String(number) })
      return null
    }
    case "choice": {
      if (value === null || value === undefined) return node.choices.length > 0 ? { message: "a choice is required" } : null
      if ((node.allow_custom && typeof value === "string") || node.choices.some((c) => c.value === value)) return null
      return notAChoice(value, node.choices.map((c) => c.value))
    }
    default:
      return null
  }
}

// ---------------------------------------------------------------- jobs

async function previewFrame(jobSeq: number, step: number, steps: number, hue: number): Promise<ArrayBuffer | null> {
  if (typeof document === "undefined") return null
  const canvas = document.createElement("canvas")
  canvas.width = 384
  canvas.height = 384
  const ctx = canvas.getContext("2d")
  if (!ctx) return null
  const t = step / steps
  const gradient = ctx.createLinearGradient(0, 0, 384, 384)
  gradient.addColorStop(0, `hsl(${hue} 70% ${20 + 40 * t}%)`)
  gradient.addColorStop(1, `hsl(${(hue + 80) % 360} 70% ${15 + 30 * t}%)`)
  ctx.fillStyle = gradient
  ctx.fillRect(0, 0, 384, 384)
  // Noise that fades as denoising progresses.
  for (let i = 0; i < 1400 * (1 - t); i++) {
    ctx.fillStyle = `hsla(${(hue + i) % 360} 80% 60% / ${0.6 * (1 - t)})`
    ctx.fillRect(Math.random() * 384, Math.random() * 384, 3, 3)
  }
  const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, "image/webp", 0.7))
  if (!blob) return null
  return encodeFrame(blob.type === "image/webp" ? FrameFormat.Webp : FrameFormat.Jpeg, jobSeq, step, new Uint8Array(await blob.arrayBuffer()))
}

function infotext(request: JobRequest, seed: number): string {
  const c = request.core
  const sampler = request.scripts.sampler ?? {}
  const size = `${String(c.width ?? 1024)}x${String(c.height ?? 1024)}`
  // Like the WebUI: the Hires. fix values only when it ran (txt2img), the factor when no target size is set, else the size.
  const resized = Number(c.hr_resize_x ?? 0) > 0 || Number(c.hr_resize_y ?? 0) > 0
  const hiresSize = hiresTarget(c)
  const target = resized ? `Hires resize: ${hiresSize.width}x${hiresSize.height}` : `Hires upscale: ${String(c.hr_scale ?? 2)}`
  const hires = request.tab === "txt2img" && c.enable_hr ? `, Denoising strength: ${String(c.denoising_strength ?? 0.7)}, ${target}, Hires upscaler: ${String(c.hr_upscaler ?? "Latent")}` : ""
  // The refiner script's values when it is on with a checkpoint (generation tabs).
  const refinerValues = request.scripts.refiner ?? {}
  const refiner = request.tab !== "extras" && refinerValues.enable && refinerValues.checkpoint ? `, Refiner: ${String(refinerValues.checkpoint)}, Refiner switch at: ${String(refinerValues.switch_at ?? 0.8)}` : ""
  return `${String(c.prompt ?? "")}\nNegative prompt: ${String(c.negative_prompt ?? "")}\nSteps: ${String(sampler.steps ?? 20)}, Sampler: ${String(sampler.sampler_name ?? "Euler a")}, Schedule type: ${String(sampler.scheduler ?? "Automatic")}, CFG scale: ${String(c.cfg_scale ?? 5)}, Seed: ${seed}, Size: ${size}${hires}${refiner}, Model: mock`
}

/** Sizes of uploads (where the browser could decode them) and of outputs, by file id: Extras scales them. */
const imageSizes = new Map<string, { width: number; height: number }>()

async function imageSize(file: Blob): Promise<{ width: number; height: number } | null> {
  if (typeof createImageBitmap !== "function") return null
  try {
    const bitmap = await createImageBitmap(file)
    const size = { width: bitmap.width, height: bitmap.height }
    bitmap.close()
    return size
  } catch {
    return null
  }
}

/** An output's size: Extras scales its source, Hires. fix the generated size; else the requested size. */
function outputSize(request: JobRequest): { width: number; height: number } {
  const c = request.core
  if (request.tab === "extras") {
    const source = imageSizes.get(String(c.image ?? "")) ?? { width: 512, height: 512 }
    const scale = Number(c.upscaling_resize ?? 2)
    return { width: Math.round(source.width * scale), height: Math.round(source.height * scale) }
  }
  if (request.tab === "txt2img" && c.enable_hr) return hiresTarget(c)
  return { width: Number(c.width ?? 1024), height: Number(c.height ?? 1024) }
}

/** Extras' infotext: the operations' parameters (as `run_extras_named` returns them). */
function extrasInfotext(request: JobRequest): string {
  return `Postprocess upscale by: ${String(request.core.upscaling_resize ?? 2)}, Postprocess upscaler: ${String(request.core.upscaler_1 ?? "None")}`
}

/** Like `GET /queue`; also sent to every socket right after its hello. */
let paused = false

export function queueStatus() {
  return { size: queue.length, paused, running: running?.id ?? null }
}

async function runJob(job: Job, request: JobRequest) {
  let cancelled = false
  let skipped = false
  running = { id: job.id, cancel: () => (cancelled = true), skip: () => (skipped = true) }
  job.status = "running"
  job.started_at = new Date().toISOString()
  const steps = request.tab === "extras" ? 5 : Math.min(Number(request.scripts.sampler?.steps ?? 20), 60)
  const count = Math.max(1, Number(request.core.batch_size ?? 1))
  // Batch count: batches made one after another (`p.n_iter`), each of `count` images.
  const batches = request.tab === "extras" ? 1 : Math.max(1, Math.min(100, Number(request.core.batch_count ?? 1)))
  const hue = Math.floor(Math.random() * 360)
  broadcast({ type: "job.started", job_id: job.id, seq: job.seq, steps, job_count: batches })
  broadcast({ type: "queue.changed", ...queueStatus() })
  // a model selected since the last load loads now, before the first step (remi/jobs/queue.py)
  await loadPendingModel()

  let made = 0
  // oxlint-disable-next-line eslint/no-unmodified-loop-condition -- the interrupt handler sets `cancelled` while this awaits
  for (let batch = 0; batch < batches && !cancelled; batch++) {
    // Like the WebUI's processing loop: Skip ends the current batch's sampling; the job goes on with the next one.
    skipped = false
    // oxlint-disable-next-line eslint/no-unmodified-loop-condition -- the skip and interrupt handlers set the flags while this awaits
    for (let step = 1; step <= steps && !cancelled && !skipped; step++) {
      await delay(90)
      const eta = ((steps - step) * 90 + (batches - batch - 1) * steps * 90) / 1000
      job.progress = { step, steps, eta, job_no: batch, job_count: batches }
      broadcast({ type: "job.progress", job_id: job.id, seq: job.seq, step, steps, eta, job_no: batch, job_count: batches })
      if (step % 3 === 0 || step === steps) {
        const frame = await previewFrame(job.seq ?? 0, step, steps, hue)
        if (frame) broadcastBinary(frame)
      }
    }
    // A skipped batch still yields its (partly denoised) images, as the WebUI returns them.
    if (!cancelled) made++
  }

  running = null
  job.finished_at = new Date().toISOString()
  if (cancelled) {
    // Like the server: an interrupted job ends as completed with status "interrupted".
    job.status = "interrupted"
    broadcast({ type: "job.completed", job_id: job.id, seq: job.seq, tab: job.tab, status: "interrupted", outputs: [] })
  } else {
    const seedValue = Number(request.scripts.seed?.seed ?? -1)
    const seed = seedValue === -1 ? Math.floor(Math.random() * 2 ** 32) : seedValue
    // In batch order; each image has its own seed (seed + index, as the WebUI's `all_seeds`).
    const outputs: JobOutput[] = Array.from({ length: made * count }, (_, i) => ({
      id: `mock-${job.seq}-${i}-${(hue + i * 40) % 360}`,
      kind: "image",
      ...outputSize(request),
      infotext: request.tab === "extras" ? extrasInfotext(request) : infotext(request, seed + i),
    }))
    const text = outputs[0]?.infotext ?? (request.tab === "extras" ? extrasInfotext(request) : infotext(request, seed))
    for (const output of outputs) imageSizes.set(output.id, { width: output.width ?? 0, height: output.height ?? 0 })
    if (request.tab !== "extras") lastInfotext = text // like params.txt: generations only
    job.status = "completed"
    job.outputs = outputs
    // like sd_forge_lora: a LoRA that is not there is noted (p.comment) and becomes a job warning
    const missing = missingLoras(String(request.core.prompt ?? ""))
    job.warnings = missing.length ? [{ message: "{{note}}", values: { note: `LoRA not found or failed to load: ${missing.join(", ")}` } }] : []
    broadcast({ type: "job.completed", job_id: job.id, seq: job.seq, tab: job.tab, status: "completed", outputs, infotext: text, warnings: job.warnings })
  }
  broadcast({ type: "queue.changed", ...queueStatus() })
  startNext()
}

/** Runs the next queued job unless one runs or the queue is paused. */
function startNext() {
  if (running || paused) return
  const next = queue.shift()
  if (next) void runJob(next.job, next.request)
}

function enqueue(request: JobRequest) {
  const job: Job = {
    id: `job-${++seq}`,
    seq,
    tab: request.tab,
    status: "queued",
    created_at: new Date().toISOString(),
    outputs: [],
    priority: request.priority ?? 0,
    forever: request.forever ?? false,
    summary: String(request.core.prompt ?? "").slice(0, 120),
    starred: false,
    replayable: true,
    notes: [],
    warnings: [],
  }
  jobs.unshift(job)
  requests.set(job.id, request)
  broadcast({ type: "job.queued", job_id: job.id, seq: job.seq, tab: job.tab, position: queue.length })
  queue.push({ job, request })
  startNext()
  return job
}

function enqueueAll(request: JobRequest) {
  const created = Array.from({ length: Math.max(1, Math.min(100, Number(request.repeat ?? 1))) }, () => enqueue(request))
  return { job_id: created[0]!.id, job_ids: created.map((job) => job.id), seq: created[0]!.seq }
}

/** The answers of keyed submissions (`Idempotency-Key`), as the server keeps them (the newest 100). */
const keyedAnswers = new Map<string, ReturnType<typeof enqueueAll>>()

// ---------------------------------------------------------------- prompt tools

/** A rough CLIP-like count: words and punctuation, extra networks and BREAK excluded. */
function countTokens({ text }: TokenCountRequest) {
  const clean = text.replace(/<[^<>\n]*>/g, " ").replace(/\bBREAK\b/g, " ")
  const tokens = clean.match(/[\p{L}\p{N}]+|[^\s\p{L}\p{N}]/gu)?.length ?? 0
  return { tokens, max_length: Math.max(75, Math.ceil(tokens / 75) * 75) }
}

let lastInfotext = ""

const PARAM_LINE = /\s*(\w[\w \-/]+):\s*("(?:\\.|[^\\"])+"|[^,]*)(?:,|$)/g

/** A stand-in for `remi.core.infotext.parse_infotext` over the mock schema's names. */
function parseInfotextMock(text: string, tab: FormTab | null | undefined): InfotextParsed {
  const source = text.trim() || lastInfotext
  const lines = source.split("\n")
  const params: Record<string, string> = {}
  const last = lines.at(-1) ?? ""
  const pairs = [...last.matchAll(PARAM_LINE)]
  if (pairs.length >= 3) {
    lines.pop()
    for (const m of pairs) params[m[1]!.trim()] = m[2]!.trim().replace(/^"(.*)"$/, "$1")
  }
  const negativeAt = lines.findIndex((line) => line.startsWith("Negative prompt:"))
  const prompt = (negativeAt === -1 ? lines : lines.slice(0, negativeAt)).join("\n").trim()
  const negative = negativeAt === -1 ? "" : lines.slice(negativeAt).join("\n").replace(/^Negative prompt:\s*/, "").trim()
  params.Prompt = prompt
  if (negativeAt !== -1) params["Negative prompt"] = negative

  const detected: FormTab = tab ?? ("Denoising strength" in params && !("Hires upscale" in params) ? "img2img" : "txt2img")
  const core: Record<string, unknown> = {}
  const scripts: Record<string, Record<string, unknown>> = {}
  const problems: InfotextParsed["problems"] = []
  const num = (key: string) => (key in params ? Number(params[key]) : undefined)
  if (prompt) core.prompt = prompt
  if (negativeAt !== -1) core.negative_prompt = negative
  if (num("CFG scale") !== undefined) core.cfg_scale = num("CFG scale")
  const size = /^(\d+)x(\d+)$/.exec(params.Size ?? "")
  if (size) Object.assign(core, { width: Number(size[1]), height: Number(size[2]) })
  if (num("Denoising strength") !== undefined) core.denoising_strength = num("Denoising strength")
  if (detected === "txt2img" && num("Hires upscale") !== undefined) Object.assign(core, { enable_hr: true, hr_scale: num("Hires upscale") })
  const sampler: Record<string, unknown> = {}
  if (num("Steps") !== undefined) sampler.steps = num("Steps")
  if (params.Sampler) {
    if (models.samplers.some((s) => s.name === params.Sampler)) sampler.sampler_name = params.Sampler
    else problems.push({ owner: "sampler", param: "sampler_name", ...notAChoice(params.Sampler, models.samplers.map((s) => s.name)) })
  }
  if (params["Schedule type"]) sampler.scheduler = params["Schedule type"]
  if (Object.keys(sampler).length > 0) scripts.sampler = sampler
  if (num("Seed") !== undefined) scripts.seed = { seed: num("Seed") }
  return { tab: detected, core, scripts, params, problems }
}

/** Where an end-to-end test leaves bootstrap changes before the app loads (`tests/e2e/helpers.ts` `overrideBootstrap`). */
export const BOOTSTRAP_OVERRIDE_KEY = "remi-mock-bootstrap"

/**
 * The bootstrap, with the options and user assets a test set (as a real
 * server's config and WebUI folder would have them).
 */
function bootstrapForTest(): Bootstrap {
  try {
    const raw = typeof sessionStorage === "undefined" ? null : sessionStorage.getItem(BOOTSTRAP_OVERRIDE_KEY)
    if (!raw) return bootstrap
    const patch = JSON.parse(raw) as { options?: Record<string, unknown>; add_user_assets?: string[] }
    const assets = [...new Set([...(bootstrap.user_assets ?? []), ...(patch.add_user_assets ?? [])])]
    return { ...bootstrap, options: { ...bootstrap.options, ...patch.options }, user_assets: assets }
  } catch {
    return bootstrap
  }
}

// ---------------------------------------------------------------- routes

const routes: [method: string, pattern: RegExp, handler: Handler][] = [
  ...authRoutes, // login (off unless a test turns it on)
  ...workbenchRoutes, // recipes, chains, boards, lineage, compare, diagnostics, workers, PUP, rules
  ...adminRoutes, // settings & extensions pages (admin.ts)
  ...networkRoutes,
  ...libraryRoutes, // gallery, PNG info & queue tools (library.ts)
  ["GET", /^\/app$/, () => bootstrapForTest()],
  ["GET", /^\/schema\/(txt2img|img2img|extras)$/, (m) => (m[1] === "extras" ? extrasSchema : tabSchema(m[1] as "txt2img" | "img2img"))],
  ["GET", /^\/pages\/toolbox$/, () => toolboxPage],
  ["GET", /^\/models$/, () => models],
  ["GET", /^\/i18n\/([\w-]+)$/, (m) => (m[1] === "zh_CN" ? serverCatalogZh : {})],
  [
    "POST",
    /^\/prompt\/tokens$/,
    async (_m, body) => {
      await delay(60)
      return countTokens(body as TokenCountRequest)
    },
  ],
  ["POST", /^\/infotext\/parse$/, (_m, body) => parseInfotextMock(String((body as { text?: unknown }).text ?? ""), (body as { tab?: FormTab }).tab)],
  ["GET", /^\/styles$/, () => styles],
  [
    "POST",
    /^\/styles\/apply$/,
    (_m, body) => {
      const b = body as { prompt?: string; negative_prompt?: string; styles?: string[] }
      const applied = materializeStyles({ prompt: b.prompt ?? "", negative: b.negative_prompt ?? "" }, b.styles ?? [], styles)
      return { prompt: applied.prompt, negative_prompt: applied.negative }
    },
  ],
  [
    "POST",
    /^\/infotext\/image$/,
    (_m, body) => {
      // Mock outputs carry their infotext; uploads have none.
      const id = String((body as { file_id?: unknown }).file_id ?? "")
      const text = jobs.flatMap((job) => job.outputs).find((output) => output.id === id)?.infotext
      return text ? { infotext: text, items: {}, parsed: parseInfotextMock(text, (body as { tab?: FormTab }).tab) } : { infotext: null, items: {}, parsed: null }
    },
  ],
  [
    "PUT",
    /^\/styles\/([^/]+)$/,
    (m, body) => {
      const name = decodeURIComponent(m[1] ?? "")
      if (!name.trim()) throw new MockHttpError(422, { detail: "A style needs a name" })
      const style: PromptStyle = { name, prompt: String((body as PromptStyle).prompt ?? ""), negative_prompt: String((body as PromptStyle).negative_prompt ?? "") }
      const index = styles.findIndex((s) => s.name === name)
      if (index === -1) styles.push(style)
      else styles[index] = style
      return style
    },
  ],
  [
    "DELETE",
    /^\/styles\/([^/]+)$/,
    (m) => {
      const index = styles.findIndex((s) => s.name === decodeURIComponent(m[1] ?? ""))
      if (index === -1) throw new MockHttpError(404, { detail: "Mock: unknown style" })
      styles.splice(index, 1)
      return undefined
    },
  ],
  ["POST", /^\/actions\/([^/]+)\/([^/]+)$/, async (m, body) => {
    await delay(150)
    return actionPatch(decodeURIComponent(m[1] ?? ""), decodeURIComponent(m[2] ?? ""), body as ActionRequest)
  }],
  [
    "POST",
    /^\/jobs$/,
    (_m, body, _url, headers) => {
      const key = headers.get("Idempotency-Key")
      const known = key ? keyedAnswers.get(key) : undefined
      if (known) return known
      const request = body as JobRequest
      const errors = validateJob(request)
      if (errors.length > 0) throw new MockHttpError(422, { errors })
      const answer = enqueueAll(request)
      if (key) {
        keyedAnswers.set(key, answer)
        if (keyedAnswers.size > 100) keyedAnswers.delete(keyedAnswers.keys().next().value!)
      }
      return answer
    },
  ],
  [
    "GET",
    /^\/jobs$/,
    (_m, _body, url) => {
      // Cursor = offset into the newest-first list.
      const offset = Number(url.searchParams.get("cursor") ?? 0) || 0
      const limit = Math.min(Number(url.searchParams.get("limit") ?? 50) || 50, 200)
      const statuses = url.searchParams.get("status")?.split(",")
      const terms = (url.searchParams.get("q") ?? "").toLowerCase().split(/\s+/).filter(Boolean)
      const starred = url.searchParams.get("starred")
      const tab = url.searchParams.get("tab")
      const matching = jobs.filter(
        (job) =>
          (!statuses || statuses.includes(job.status)) &&
          (!tab || job.tab === tab) &&
          (starred === null || job.starred === (starred === "true")) &&
          terms.every((term) => `${job.summary ?? ""} ${job.infotext ?? ""}`.toLowerCase().includes(term)),
      )
      const items = matching.slice(offset, offset + limit)
      return { items, next_cursor: offset + limit < matching.length ? String(offset + limit) : null, total: matching.length }
    },
  ],
  [
    "GET",
    /^\/jobs\/([^/]+)$/,
    (m) => {
      const job = jobs.find((j) => j.id === m[1])
      if (!job) throw new MockHttpError(404, { detail: "Mock: unknown job" })
      const request = requests.get(job.id)
      return { ...job, core: request?.core ?? {}, scripts: request?.scripts ?? {}, layout_hash: "mock", schema_version: 1 }
    },
  ],
  ["GET", /^\/queue\/items$/, () => queue.map((q) => q.job)],
  ["GET", /^\/queue$/, () => queueStatus()],
  // POST /queue/stop-forever: every generate-forever job stops after its current run (remi/jobs/queue.py)
  [
    "POST",
    /^\/queue\/stop-forever$/,
    () => {
      for (const job of jobs) job.forever = false
      broadcast({ type: "queue.changed", ...queueStatus() })
      return queueStatus()
    },
  ],
  // POST /interrupt: stops what runs and generate forever; `clear_queue` cancels the queued jobs too,
  // each announced as the server does (job.failed, status "cancelled")
  [
    "POST",
    /^\/interrupt$/,
    (_m, body) => {
      for (const job of jobs) job.forever = false
      if ((body as { clear_queue?: boolean } | undefined)?.clear_queue) {
        for (const { job } of queue.splice(0)) {
          job.status = "cancelled"
          job.finished_at = new Date().toISOString()
          broadcast({ type: "job.failed", job_id: job.id, seq: job.seq, tab: job.tab, status: "cancelled", error: "Cancelled" })
        }
      }
      running?.cancel()
      broadcast({ type: "queue.changed", ...queueStatus() })
      return queueStatus()
    },
  ],
  [
    "POST",
    /^\/queue\/(pause|resume)$/,
    (m) => {
      paused = m[1] === "pause"
      broadcast({ type: "queue.changed", ...queueStatus() })
      startNext()
      return queueStatus()
    },
  ],
  [
    "POST",
    /^\/queue\/reorder$/,
    (_m, body) => {
      const order = (body as { order?: string[] }).order ?? []
      const rank = new Map([...new Set(order)].map((id, index) => [id, index]))
      queue.sort((a, b) => b.job.priority - a.job.priority)
      const listed = queue.filter(({ job }) => rank.has(job.id)).sort((a, b) => b.job.priority - a.job.priority || rank.get(a.job.id)! - rank.get(b.job.id)!)
      let next = 0
      for (const [index, entry] of queue.entries()) if (rank.has(entry.job.id)) queue[index] = listed[next++]!
      broadcast({ type: "queue.changed", ...queueStatus() })
      return queueStatus()
    },
  ],
  [
    "POST",
    /^\/queue\/move$/,
    (_m, body) => {
      const { id, after, before, priority } = body as { id: string; after?: string | null; before?: string | null; priority?: number | null }
      const from = queue.findIndex((q) => q.job.id === id)
      if (from === -1) throw refused(409, "the job is not queued any more")
      const [entry] = queue.splice(from, 1)
      if (typeof priority === "number") entry!.job.priority = priority
      const anchor = after ? queue.findIndex((q) => q.job.id === after) : -1
      const below = before ? queue.findIndex((q) => q.job.id === before) : -1
      const at = anchor !== -1 ? anchor + 1 : below !== -1 ? below : from
      queue.splice(at, 0, entry!)
      queue.sort((a, b) => b.job.priority - a.job.priority)
      broadcast({ type: "queue.changed", ...queueStatus() })
      return queueStatus()
    },
  ],
  [
    "PATCH",
    /^\/jobs\/([^/]+)$/,
    (m, body) => {
      const job = jobs.find((j) => j.id === m[1])
      if (!job) throw new MockHttpError(404, { detail: "Mock: unknown job" })
      const patch = body as { priority?: number; forever?: boolean }
      if (typeof patch.priority === "number") job.priority = patch.priority
      if (typeof patch.forever === "boolean") job.forever = patch.forever
      queue.sort((a, b) => b.job.priority - a.job.priority)
      broadcast({ type: "queue.changed", ...queueStatus() })
      return job
    },
  ],
  [
    "POST",
    /^\/jobs\/([^/]+)\/duplicate$/,
    (m) => {
      const request = requests.get(m[1] ?? "")
      if (!request) throw new MockHttpError(404, { detail: "Mock: unknown job" })
      return enqueueAll({ ...request, repeat: 1 })
    },
  ],
  [
    "PUT",
    /^\/jobs\/([^/]+)\/params$/,
    (m, body) => {
      const job = jobs.find((j) => j.id === m[1])
      if (!job) throw new MockHttpError(404, { detail: "Mock: unknown job" })
      if (job.status !== "queued") throw refused(409, "only queued jobs can be edited")
      const { core, scripts } = body as { core: Record<string, unknown>; scripts: Record<string, Record<string, unknown>> }
      const request = { ...requests.get(job.id)!, core, scripts }
      const errors = validateJob(request)
      if (errors.length > 0) throw new MockHttpError(422, { errors })
      requests.set(job.id, request)
      job.summary = String(core.prompt ?? "").slice(0, 120)
      broadcast({ type: "queue.changed", ...queueStatus() })
      return { ...job, core, scripts, layout_hash: "mock", schema_version: 1 }
    },
  ],
  [
    "POST",
    /^\/outputs\/save$/,
    (_m, body) => {
      const { ids } = body as { ids: string[] }
      // No archive in mock mode: the zip download is skipped.
      return { saved: ids.map((id) => `${id}.png`), zip: null }
    },
  ],
  [
    "POST",
    /^\/jobs\/([^/]+)\/retry$/,
    (m) => {
      const request = requests.get(m[1] ?? "")
      if (!request) throw new MockHttpError(404, { detail: "Mock: unknown job" })
      return enqueueAll({ ...request, repeat: 1 })
    },
  ],
  [
    "POST",
    /^\/jobs\/([^/]+)\/(interrupt|skip)$/,
    (m) => {
      if (running && running.id === m[1]) {
        if (m[2] === "skip") running.skip()
        else running.cancel()
      }
      return undefined
    },
  ],
  [
    "DELETE",
    /^\/jobs\/([^/]+)$/,
    (m) => {
      const index = jobs.findIndex((j) => j.id === m[1])
      if (index >= 0 && jobs[index]?.status !== "running") jobs.splice(index, 1)
      const queued = queue.findIndex((q) => q.job.id === m[1])
      if (queued >= 0) queue.splice(queued, 1)
      broadcast({ type: "queue.changed", ...queueStatus() })
      return undefined
    },
  ],
  [
    "POST",
    /^\/uploads$/,
    async (_m, body) => {
      await delay(250)
      const file = body instanceof FormData ? body.get("file") : null
      const id = `upload-${++uploadSeq}`
      const size = file instanceof Blob ? await imageSize(file) : null
      if (size) imageSizes.set(id, size)
      return { id, name: file instanceof File ? file.name : "upload", width: size?.width ?? null, height: size?.height ?? null }
    },
  ],
]

/**
 * Where an end-to-end test leaves slow or failing endpoints before the app
 * loads (`tests/e2e/helpers.ts` `injectFaults`): a list of
 * `{ path, delay?, status? }`, `path` a regular expression on the path after
 * `/api/v2`. The first matching fault waits `delay` ms, then answers with
 * `status` (an error body) or goes on as usual.
 */
export const FAULTS_KEY = "remi-mock-faults"

type Fault = { path: string; delay?: number; status?: number }

function faultFor(method: string, path: string): Fault | null {
  try {
    const raw = typeof sessionStorage === "undefined" ? null : sessionStorage.getItem(FAULTS_KEY)
    if (!raw || method !== "GET") return null
    return (JSON.parse(raw) as Fault[]).find((fault) => new RegExp(fault.path).test(path)) ?? null
  } catch {
    return null
  }
}

export async function handleMockRequest(request: Request): Promise<Response> {
  const url = new URL(request.url, location.origin)
  const path = url.pathname.replace(/^\/api\/v2/, "")
  const refused = mockRefusal(path)
  if (refused) return json(refused.body, refused.status)
  const fault = faultFor(request.method, path)
  if (fault?.delay) await delay(fault.delay)
  if (fault?.status) return json({ detail: `Mock fault: ${request.method} ${path}` }, fault.status)
  for (const [method, pattern, handler] of routes) {
    if (method !== request.method) continue
    const match = pattern.exec(path)
    if (!match) continue
    const type = request.headers.get("Content-Type") ?? ""
    const body = type.includes("application/json") ? await request.json() : type.includes("multipart") ? await request.formData() : undefined
    try {
      return json(await handler(match, body, url, request.headers))
    } catch (error) {
      if (error instanceof MockHttpError) return json(error.body, error.status)
      return json({ detail: error instanceof Error ? error.message : String(error) }, 500)
    }
  }
  return json({ detail: `Mock: ${request.method} ${path} not found` }, 404)
}
