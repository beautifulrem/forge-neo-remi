/** Mock /api/v2 server (VITE_MOCK=1): fixtures, simulated jobs, WebSocket events and binary previews. */
import { splitInfotext } from "@/features/infotext/display"
import { buildIndex } from "@/ui/form-index"
import type { InputNode, ValidationError } from "@/ui/schema"
import { missingInputs, tabOwners } from "@/ui/tab"
import { encodeFrame, FrameFormat } from "../frames"
import type { ActionRequest, Bootstrap, FormTab, InfotextParsed, Job, JobOutput, JobRequest, PromptStyle, TokenCountRequest } from "../types"
import { adminRoutes } from "./admin"
import { materializeStyles } from "./apply-styles"
import { authRoutes, mockRefusal } from "./auth"
import { mockAdviceFor, mockCapabilitiesForPreset, normalizeMockPreset } from "./capabilities"
import { bootstrap, extrasSchema, models, serverCatalogZh, styles, tabSchema, toolboxPage } from "./fixtures"
import { addLibraryOutputs, findLibraryItem, libraryRoutes } from "./library"
import { loadPendingModel } from "./model"
import { missingLoras, networkRoutes } from "./networks"
import { delay, findOr404, idempotent, MockHttpError, type MockRoute, paginate, refused, route } from "./router"
import { broadcast, broadcastBinary } from "./socket"
import { workbenchRoutes } from "./workbench"

export { MockHttpError, refused }

type Values = Record<string, unknown>

const jobs: Job[] = []
let seq = 0
let uploadSeq = 0
let running: { id: string; cancel: (status?: "interrupted" | "cancelled") => void; skip: () => void } | null = null
const queue: { job: Job; request: JobRequest }[] = []
const requests = new Map<string, JobRequest>()
const keyedAnswers = new Map<string, ReturnType<typeof enqueueAll>>()
const imageSizes = new Map<string, { width: number; height: number }>()
let paused = false
let lastInfotext = ""

const json = (data: unknown, status = 200) =>
  new Response(data === undefined ? null : JSON.stringify(data), { status: data === undefined ? 204 : status, headers: { "Content-Type": "application/json" } })

// ---------------------------------------------------------------- actions

const PRESETS: Record<string, [string, number, number]> = { balanced: ["Euler a", 28, 5], detail: ["DPM++ 2M", 40, 4], speed: ["Euler a", 16, 4.5] }
const PRESET_SIZE: Record<string, number> = { sd: 512, wan: 832 }

function hiresTarget(core: Values) {
  const [w, h, x, y] = [Number(core.width ?? 1024), Number(core.height ?? 1024), Number(core.hr_resize_x ?? 0), Number(core.hr_resize_y ?? 0)]
  if (x > 0 && y > 0) return { width: x, height: y }
  if (x > 0) return { width: x, height: Math.round((x * h) / w) }
  if (y > 0) return { width: Math.round((y * w) / h), height: y }
  const scale = Number(core.hr_scale ?? 2)
  return { width: Math.round(w * scale), height: Math.round(h * scale) }
}

function hiresLine(core: Values) {
  if (!core.enable_hr) return ""
  const snap = (n: number) => Math.round(n / 8) * 8
  const target = hiresTarget(core)
  return { text: "from {{from}} to {{to}}", params: { from: `${Number(core.width ?? 1024)}×${Number(core.height ?? 1024)}`, to: `${snap(target.width)}×${snap(target.height)}` } }
}

export function conflictPatch(core: Values, scripts: Record<string, Values>, selected: string | undefined) {
  const patch: Record<string, unknown> = {}
  const anima = scripts.anima ?? {}
  if (anima.lock_steps && anima.lock_cfg) patch[`anima.${selected === "anima.lock_cfg" ? "lock_steps" : "lock_cfg"}`] = { value: false }
  if (core.enable_hr && scripts.refiner?.enable) patch[selected === "refiner.enable" ? "enable_hr" : "refiner.enable"] = { value: false }
  const lcm = scripts.sampler?.sampler_name === "LCM"
  patch["sampler.scheduler"] = lcm ? { value: "SGM Uniform", enabled: false } : { enabled: true }
  if (lcm && selected === "sampler.sampler_name") patch.__toast__ = { level: "warning", message: "Compatibility: LCM uses the SGM Uniform schedule" }
  return patch
}

const currentCaps = (preset: string) =>
  mockCapabilitiesForPreset(preset, String(bootstrap.options.sd_model_checkpoint ?? ""), String(bootstrap.options.forge_unet_storage_dtype ?? ""))

export function actionPatch(owner: string, action: string, body: ActionRequest & { selected?: string }) {
  const values = body.values ?? {}
  const scripts = body.scripts ?? {}
  const KIT_FIELDS = ["kit_quality", "kit_subject", "kit_series", "kit_general"]
  switch (`${owner}/${action}`) {
    case "core/swap_dimensions": return { width: { value: values.height }, height: { value: values.width } }
    case "core/hr_resolution": return { __outputs__: { hr_final_resolution: hiresLine(values) } }
    case "core/__forge_preset__": {
      const preset = String((body as { preset?: unknown }).preset ?? "sd")
      const capabilities = currentCaps(preset)
      const size = PRESET_SIZE[normalizeMockPreset(preset)] ?? 1024
      const { cfg_scale: cfg, sampler, steps } = capabilities.defaults ?? { cfg_scale: 7, sampler: "Euler a", steps: 20 }
      bootstrap.options.forge_preset = preset
      broadcast({ type: "options.changed", keys: ["forge_preset"] })
      return {
        width: { value: size }, height: { value: size }, cfg_scale: { value: cfg }, "sampler.sampler_name": { value: sampler }, "sampler.steps": { value: steps },
        __settings__: { forge_preset: preset }, __capabilities__: capabilities,
        __advice__: mockAdviceFor(preset, { ...values, width: size, height: size, cfg_scale: cfg }, { ...scripts, sampler: { ...(scripts.sampler ?? {}), sampler_name: sampler, steps } }, bootstrap.options as Values),
      }
    }
    case "core/__conflicts__":
      return { ...conflictPatch(values, scripts, body.selected), __advice__: mockAdviceFor(String(bootstrap.options.forge_preset ?? "xl"), values, scripts, bootstrap.options as Values) }
    case "core/__advice__": {
      const ov = (body as { preset?: unknown }).preset
      const preset = typeof ov === "string" && ov ? ov : String(bootstrap.options.forge_preset ?? "xl")
      return { __advice__: mockAdviceFor(preset, values, scripts, bootstrap.options as Values), __capabilities__: currentCaps(preset) }
    }
    case "anima/apply_preset": {
      const [sampler, steps, cfg] = PRESETS[String(values.preset)] ?? PRESETS.balanced!
      return {
        enable: { value: true }, "sampler.sampler_name": { value: sampler }, "sampler.steps": { value: steps }, "core.cfg_scale": { value: cfg },
        __toast__: { level: "success", message: { text: "Preset “{{preset}}” applied", params: { preset: String(values.preset) } } },
        __outputs__: { status: `Sampler ${sampler}, ${steps} steps, CFG ${cfg}` },
      }
    }
    case "anima/recommended": return { shift: { value: 3 }, rescale: { value: 0 }, __toast__: { level: "info", message: "Recommended values restored" } }
    case "controlnet/model_changed": return values.model === "None" ? { weight: { enabled: false, info: null } } : { weight: { enabled: true, info: `Recommended weight for ${String(values.model)}: 0.8` } }
    case "batch-tools/analyze": {
      const refs = Array.isArray(values.references) ? values.references : []
      return { __outputs__: { analysis: refs.length ? refs : ["mock-analysis-1-200", "mock-analysis-2-320"], report: { images: refs.length, average_brightness: 0.42 }, summary: "<p><strong>Done.</strong> No issues found.</p>" } }
    }
    case "page:toolbox/run": {
      const text = String(values.text ?? "")
      return { __outputs__: { result: values.transform === "lower" ? text.toLowerCase() : values.transform === "reverse" ? [...text].reverse().join("") : text.toUpperCase() } }
    }
    case "page:toolbox/kit_build":
      return { kit_prompt: { value: KIT_FIELDS.map((k) => String(values[k] ?? "").trim()).filter(Boolean).join(", ") }, __outputs__: { kit_status: "✅ Prompt built" } }
    case "page:toolbox/kit_clear":
      return { ...Object.fromEntries(["kit_prompt", ...KIT_FIELDS].map((k) => [k, { value: "" }])), __outputs__: { kit_status: "⚪ Fields cleared" } }
    default:
      return { __toast__: { level: "warning", message: { text: "Mock: no handler for {{action}}", params: { action: `${owner}/${action}` } } } }
  }
}

// ---------------------------------------------------------------- validation

type Refusal = { message: string; template?: string; params?: Record<string, string> }

export const sentence = (template: string, params: Record<string, string>): Refusal => ({
  message: template.replace(/\{\{(\w+)\}\}/g, (_, name: string) => params[name] ?? ""),
  template,
  params,
})

export function pyRepr(value: unknown): string {
  if (typeof value === "string") return `'${value.replaceAll("\\", "\\\\").replaceAll("'", "\\'")}'`
  if (typeof value === "boolean") return value ? "True" : "False"
  if (value === null || value === undefined) return "None"
  return typeof value === "number" ? String(value) : JSON.stringify(value)
}

const pyType = (v: unknown) =>
  v == null ? "NoneType" : Array.isArray(v) ? "list" : ({ string: "str", number: "float", boolean: "bool" }[typeof v as string] ?? "dict")

function toNumber(value: unknown): number | Refusal {
  if (typeof value === "boolean") return sentence("expected a number, got {{value}}", { value: pyRepr(value) })
  if (typeof value === "string") {
    const n = value.trim() === "" ? Number.NaN : Number(value.trim())
    return Number.isFinite(n) ? n : sentence("expected a number, got {{value}}", { value: pyRepr(value) })
  }
  if (typeof value !== "number") return sentence("expected a number, got {{type}}", { type: pyType(value) })
  return Number.isFinite(value) ? value : sentence("expected a finite number, got {{value}}", { value: pyRepr(value) })
}

const SEED_MAX = 2n ** 63n - 1n

function notAChoice(value: unknown, choices: readonly unknown[]): Refusal {
  if (!choices.length) return sentence("{{value}}: there are no choices", { value: pyRepr(value) })
  const shown = choices.slice(0, 8).map(pyRepr).join(", ") + (choices.length > 8 ? ", ..." : "")
  return sentence("{{value}} is not one of the choices ({{choices}})", { value: pyRepr(value), choices: shown })
}

function invalid(node: InputNode, value: unknown): Refusal | null {
  if (node.type === "slider" || node.type === "number") {
    const n = toNumber(value)
    if (typeof n !== "number") return n
    if (node.type === "number" && node.minimum != null && n < node.minimum) return sentence("must be at least {{minimum}}, got {{value}}", { minimum: String(node.minimum), value: String(n) })
    if (node.type === "number" && node.maximum != null && n > node.maximum) return sentence("must be at most {{maximum}}, got {{value}}", { maximum: String(node.maximum), value: String(n) })
    return null
  }
  if (node.type === "seed") {
    if (value == null) return { message: "a seed is required" }
    const n = toNumber(value)
    if (typeof n !== "number") return n
    if (!Number.isInteger(n)) return sentence("a seed is a whole number, got {{value}}", { value: pyRepr(value) })
    if (n < -1 || BigInt(n) > SEED_MAX) return sentence("a seed is -1 (random) or between 0 and {{maximum}}, got {{value}}", { maximum: String(SEED_MAX), value: String(n) })
    return null
  }
  if (node.type === "choice") {
    if (value == null) return node.choices.length ? { message: "a choice is required" } : null
    return (node.allow_custom && typeof value === "string") || node.choices.some((c) => c.value === value) ? null : notAChoice(value, node.choices.map((c) => c.value))
  }
  return null
}

export function validateJob(request: JobRequest): ValidationError[] {
  const schema = request.tab === "extras" ? extrasSchema : tabSchema(request.tab)
  const index = buildIndex(tabOwners(schema))
  const errors: ValidationError[] = []
  for (const [owner, values] of [["core", request.core], ...Object.entries(request.scripts ?? {})] as [string, Values][]) {
    for (const [name, value] of Object.entries(values ?? {})) {
      const node = index.inputs.get(owner)?.get(name)
      const refusal = node ? invalid(node, value) : null
      if (refusal) errors.push({ owner, param: name, ...refusal })
    }
  }
  errors.push(...missingInputs(schema, request))
  if (String(request.core.prompt ?? "").includes("#invalid")) errors.push({ owner: "core", param: "prompt", message: "the prompt contains #invalid (mock validation demo)" })
  return errors
}

// ---------------------------------------------------------------- jobs

async function previewFrame(jobSeq: number, step: number, steps: number, hue: number): Promise<ArrayBuffer | null> {
  if (typeof document === "undefined") return null
  const canvas = Object.assign(document.createElement("canvas"), { width: 384, height: 384 })
  const ctx = canvas.getContext("2d")
  if (!ctx) return null
  const t = step / steps
  const g = ctx.createLinearGradient(0, 0, 384, 384)
  g.addColorStop(0, `hsl(${hue} 70% ${20 + 40 * t}%)`)
  g.addColorStop(1, `hsl(${(hue + 80) % 360} 70% ${15 + 30 * t}%)`)
  ctx.fillStyle = g
  ctx.fillRect(0, 0, 384, 384)
  for (let i = 0; i < 1400 * (1 - t); i++) {
    ctx.fillStyle = `hsla(${(hue + i) % 360} 80% 60% / ${0.6 * (1 - t)})`
    ctx.fillRect(Math.random() * 384, Math.random() * 384, 3, 3)
  }
  const blob = await new Promise<Blob | null>((r) => canvas.toBlob(r, "image/webp", 0.7))
  return blob ? encodeFrame(blob.type === "image/webp" ? FrameFormat.Webp : FrameFormat.Jpeg, jobSeq, step, new Uint8Array(await blob.arrayBuffer())) : null
}

function infotext(req: JobRequest, seedVal: number): string {
  const c = req.core
  const s = req.scripts.sampler ?? {}
  const resized = Number(c.hr_resize_x ?? 0) > 0 || Number(c.hr_resize_y ?? 0) > 0
  const hs = hiresTarget(c)
  const hires = req.tab === "txt2img" && c.enable_hr ? `, Denoising strength: ${String(c.denoising_strength ?? 0.7)}, ${resized ? `Hires resize: ${hs.width}x${hs.height}` : `Hires upscale: ${String(c.hr_scale ?? 2)}`}, Hires upscaler: ${String(c.hr_upscaler ?? "Latent")}` : ""
  const ref = req.scripts.refiner ?? {}
  const refiner = req.tab !== "extras" && ref.enable && ref.checkpoint ? `, Refiner: ${String(ref.checkpoint)}, Refiner switch at: ${String(ref.switch_at ?? 0.8)}` : ""
  return `${String(c.prompt ?? "")}\nNegative prompt: ${String(c.negative_prompt ?? "")}\nSteps: ${String(s.steps ?? 20)}, Sampler: ${String(s.sampler_name ?? "Euler a")}, Schedule type: ${String(s.scheduler ?? "Automatic")}, CFG scale: ${String(c.cfg_scale ?? 5)}, Seed: ${seedVal}, Size: ${String(c.width ?? 1024)}x${String(c.height ?? 1024)}${hires}${refiner}, Model: mock`
}

async function imageSize(file: Blob): Promise<{ width: number; height: number } | null> {
  if (typeof createImageBitmap !== "function") return null
  try {
    const bm = await createImageBitmap(file)
    const size = { width: bm.width, height: bm.height }
    bm.close()
    return size
  } catch { return null }
}

function outputSize(req: JobRequest) {
  const c = req.core
  if (req.tab === "extras") {
    const src = imageSizes.get(String(c.image ?? "")) ?? { width: 512, height: 512 }
    const scale = Number(c.upscaling_resize ?? 2)
    return { width: Math.round(src.width * scale), height: Math.round(src.height * scale) }
  }
  return req.tab === "txt2img" && c.enable_hr ? hiresTarget(c) : { width: Number(c.width ?? 1024), height: Number(c.height ?? 1024) }
}

const extrasInfotext = (req: JobRequest) => `Postprocess upscale by: ${String(req.core.upscaling_resize ?? 2)}, Postprocess upscaler: ${String(req.core.upscaler_1 ?? "None")}`

export const queueStatus = () => ({ size: queue.length, paused, running: running?.id ?? null })
const broadcastQueue = () => { const s = queueStatus(); broadcast({ type: "queue.changed", ...s }); return s }
const requireJob = (id: string | undefined) => findOr404(jobs, (j) => j.id === id, "Mock: unknown job")
const requireJobRequest = (id: string | undefined) => {
  const r = requests.get(id ?? "")
  if (!r) throw new MockHttpError(404, { detail: "Mock: unknown job" })
  return r
}

function buildOutputs(job: Job, request: JobRequest, made: number, count: number, hue: number) {
  const sv = Number(request.scripts.seed?.seed ?? -1)
  const s = sv === -1 ? Math.floor(Math.random() * 2 ** 32) : sv
  const outputs: JobOutput[] = Array.from({ length: made * count }, (_, i) => ({
    id: `mock-${job.seq}-${i}-${(hue + i * 40) % 360}`,
    kind: "image",
    ...outputSize(request),
    infotext: request.tab === "extras" ? extrasInfotext(request) : infotext(request, s + i),
  }))
  const text = outputs[0]?.infotext ?? null
  for (const o of outputs) imageSizes.set(o.id, { width: o.width ?? 0, height: o.height ?? 0 })
  if (outputs.length) addLibraryOutputs(outputs, job)
  return { outputs, text }
}

function cancelQueuedJob(job: Job) {
  job.status = "cancelled"
  job.finished_at = new Date().toISOString()
  broadcast({ type: "job.failed", job_id: job.id, seq: job.seq, tab: job.tab, status: "cancelled", error: "Cancelled" })
}

async function runJob(job: Job, request: JobRequest) {
  let stopStatus: "interrupted" | "cancelled" | null = null
  let skipped = false
  running = {
    id: job.id,
    cancel: (status = "interrupted") => {
      if (stopStatus !== "cancelled") stopStatus = status
    },
    skip: () => { skipped = true },
  }
  job.status = "running"
  job.started_at = new Date().toISOString()
  const steps = request.tab === "extras" ? 5 : Math.min(Number(request.scripts.sampler?.steps ?? 20), 60)
  const count = Math.max(1, Number(request.core.batch_size ?? 1))
  const batches = request.tab === "extras" ? 1 : Math.max(1, Math.min(100, Number(request.core.batch_count ?? 1)))
  const hue = Math.floor(Math.random() * 360)
  broadcast({ type: "job.started", job_id: job.id, seq: job.seq, steps, job_count: batches })
  broadcastQueue()
  await loadPendingModel()

  let made = 0
  // oxlint-disable-next-line eslint/no-unmodified-loop-condition -- interrupt/cancel handler sets `stopStatus`
  for (let batch = 0; batch < batches && !stopStatus; batch++) {
    skipped = false
    // oxlint-disable-next-line eslint/no-unmodified-loop-condition -- skip/interrupt/cancel handlers flip flags
    for (let step = 1; step <= steps && !stopStatus && !skipped; step++) {
      await delay(90)
      if (stopStatus || skipped) break
      const eta = ((steps - step) * 90 + (batches - batch - 1) * steps * 90) / 1000
      job.progress = { step, steps, eta, job_no: batch, job_count: batches }
      broadcast({ type: "job.progress", job_id: job.id, seq: job.seq, step, steps, eta, job_no: batch, job_count: batches })
      if (step % 3 === 0 || step === steps) {
        const frame = await previewFrame(job.seq ?? 0, step, steps, hue)
        if (stopStatus || skipped) break
        if (frame) broadcastBinary(frame)
      }
    }
    if (!stopStatus) made++
  }

  running = null
  job.finished_at = new Date().toISOString()
  const { outputs, text } = made > 0 ? buildOutputs(job, request, made, count, hue) : { outputs: [] as JobOutput[], text: null }
  if (request.tab !== "extras" && text) lastInfotext = text
  job.outputs = outputs
  if (text) job.infotext = text
  if (stopStatus) {
    job.status = stopStatus
    broadcast({ type: "job.completed", job_id: job.id, seq: job.seq, tab: job.tab, status: stopStatus, outputs, ...(text ? { infotext: text } : {}) })
  } else {
    job.status = "completed"
    const missing = missingLoras(String(request.core.prompt ?? ""))
    job.warnings = missing.length ? [{ message: "{{note}}", values: { note: `LoRA not found or failed to load: ${missing.join(", ")}` } }] : []
    broadcast({ type: "job.completed", job_id: job.id, seq: job.seq, tab: job.tab, status: "completed", outputs, infotext: text, warnings: job.warnings })
  }
  broadcastQueue()
  startNext()
}

function startNext() {
  if (running || paused) return
  const next = queue.shift()
  if (next) void runJob(next.job, next.request)
}

function enqueue(request: JobRequest) {
  const job: Job = {
    id: `job-${++seq}`, seq, tab: request.tab, status: "queued", created_at: new Date().toISOString(), outputs: [],
    priority: request.priority ?? 0, forever: request.forever ?? false, summary: String(request.core.prompt ?? "").slice(0, 120),
    starred: false, replayable: true, notes: [], warnings: [],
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
  return { job_id: created[0]!.id, job_ids: created.map((j) => j.id), seq: created[0]!.seq }
}

// ---------------------------------------------------------------- prompt tools & infotext

function countTokens({ text }: TokenCountRequest) {
  const tokens = text.replace(/<[^<>\n]*>/g, " ").replace(/\bBREAK\b/g, " ").match(/[\p{L}\p{N}]+|[^\s\p{L}\p{N}]/gu)?.length ?? 0
  return { tokens, max_length: Math.max(75, Math.ceil(tokens / 75) * 75) }
}

export function infotextParamsToPatch(
  params: Record<string, string>,
  opts: { hires?: boolean; validateSampler?: boolean } = {},
): { core: Values; scripts: Record<string, Values>; problems: InfotextParsed["problems"] } {
  const core: Values = {}
  const scripts: Record<string, Values> = {}
  const problems: InfotextParsed["problems"] = []
  const num = (k: string) => (k in params ? Number(params[k]) : undefined)
  if (num("CFG scale") !== undefined) core.cfg_scale = num("CFG scale")
  const size = /^(\d+)x(\d+)$/.exec(params.Size ?? "")
  if (size) Object.assign(core, { width: Number(size[1]), height: Number(size[2]) })
  if (num("Denoising strength") !== undefined) core.denoising_strength = num("Denoising strength")
  if (opts.hires && num("Hires upscale") !== undefined) Object.assign(core, { enable_hr: true, hr_scale: num("Hires upscale") })
  const sampler: Values = {}
  if (num("Steps") !== undefined) sampler.steps = num("Steps")
  if (params.Sampler) {
    if (!opts.validateSampler || models.samplers.some((s) => s.name === params.Sampler)) sampler.sampler_name = params.Sampler
    else problems.push({ owner: "sampler", param: "sampler_name", ...notAChoice(params.Sampler, models.samplers.map((s) => s.name)) })
  }
  if (params["Schedule type"]) sampler.scheduler = params["Schedule type"]
  if (Object.keys(sampler).length) scripts.sampler = sampler
  if (num("Seed") !== undefined) scripts.seed = { seed: num("Seed") }
  return { core, scripts, problems }
}

function parseInfotextMock(text: string, tab: FormTab | null | undefined): InfotextParsed {
  const src = text.trim() || lastInfotext
  const parts = splitInfotext(src)
  const params: Record<string, string> = Object.fromEntries(parts.params)
  const hasNegative = parts.negative !== "" || /(?:^|\n)Negative prompt:/.test(src)
  params.Prompt = parts.prompt
  if (hasNegative) params["Negative prompt"] = parts.negative

  const detected: FormTab = tab ?? ("Denoising strength" in params && !("Hires upscale" in params) ? "img2img" : "txt2img")
  const { core, scripts, problems } = infotextParamsToPatch(params, { hires: detected === "txt2img", validateSampler: true })
  if (parts.prompt) core.prompt = parts.prompt
  if (hasNegative) core.negative_prompt = parts.negative
  return { tab: detected, core, scripts, params, problems }
}

export const BOOTSTRAP_OVERRIDE_KEY = "remi-mock-bootstrap"
export const FAULTS_KEY = "remi-mock-faults"

function bootstrapForTest(): Bootstrap {
  try {
    const raw = typeof sessionStorage === "undefined" ? null : sessionStorage.getItem(BOOTSTRAP_OVERRIDE_KEY)
    if (!raw) return bootstrap
    const patch = JSON.parse(raw) as { options?: Values; add_user_assets?: string[] }
    return { ...bootstrap, options: { ...bootstrap.options, ...patch.options }, user_assets: [...new Set([...(bootstrap.user_assets ?? []), ...(patch.add_user_assets ?? [])])] }
  } catch { return bootstrap }
}

// ---------------------------------------------------------------- routes

const routes: MockRoute[] = [
  ...authRoutes, ...workbenchRoutes, ...adminRoutes, ...networkRoutes, ...libraryRoutes,
  route("GET", "/app", () => bootstrapForTest()),
  route("GET", /^\/schema\/(txt2img|img2img|extras)$/, ({ params: [t] }) => (t === "extras" ? extrasSchema : tabSchema(t as "txt2img" | "img2img"))),
  route("GET", "/pages/toolbox", () => toolboxPage),
  route("GET", "/models", () => models),
  route("POST", "/models/refresh", () => ({ ok: true })),
  route("GET", /^\/i18n\/([\w-]+)$/, ({ params: [loc] }) => (loc === "zh_CN" ? serverCatalogZh : {})),
  route("POST", "/prompt/tokens", async ({ body }) => (await delay(60), countTokens(body as TokenCountRequest))),
  route("POST", "/infotext/parse", ({ body }) => parseInfotextMock(String((body as { text?: unknown }).text ?? ""), (body as { tab?: FormTab }).tab)),
  route("GET", "/styles", () => styles),
  route("POST", "/styles/apply", ({ body }) => {
    const b = body as { prompt?: string; negative_prompt?: string; styles?: string[] }
    const a = materializeStyles({ prompt: b.prompt ?? "", negative: b.negative_prompt ?? "" }, b.styles ?? [], styles)
    return { prompt: a.prompt, negative_prompt: a.negative }
  }),
  route("POST", "/infotext/image", ({ body }) => {
    const id = String((body as { file_id?: unknown }).file_id ?? "")
    const text = jobs.flatMap((j) => j.outputs).find((o) => o.id === id)?.infotext ?? findLibraryItem(id)?.infotext
    return text ? { infotext: text, items: {}, parsed: parseInfotextMock(text, (body as { tab?: FormTab }).tab) } : { infotext: null, items: {}, parsed: null }
  }),
  route("PUT", "/styles/:name", ({ params: [name], body }) => {
    if (!name!.trim()) throw new MockHttpError(422, { detail: "A style needs a name" })
    const style: PromptStyle = { name: name!, prompt: String((body as PromptStyle).prompt ?? ""), negative_prompt: String((body as PromptStyle).negative_prompt ?? "") }
    const idx = styles.findIndex((s) => s.name === name)
    if (idx === -1) styles.push(style); else styles[idx] = style
    return style
  }),
  route("DELETE", "/styles/:name", ({ params: [name] }) => {
    const idx = styles.findIndex((s) => s.name === name)
    if (idx === -1) throw new MockHttpError(404, { detail: "Mock: unknown style" })
    styles.splice(idx, 1)
    return undefined
  }),
  route("POST", "/actions/:owner/:action", async ({ params: [owner, action], body }) => (await delay(150), actionPatch(owner!, action!, body as ActionRequest))),
  route("POST", "/jobs", ({ body, headers }) =>
    idempotent(keyedAnswers, headers, () => {
      const req = body as JobRequest
      const errors = validateJob(req)
      if (errors.length) throw new MockHttpError(422, { errors })
      return enqueueAll(req)
    }),
  ),
  route("GET", "/jobs", ({ url }) => {
    const statuses = url.searchParams.get("status")?.split(",")
    const terms = (url.searchParams.get("q") ?? "").toLowerCase().split(/\s+/).filter(Boolean)
    const starred = url.searchParams.get("starred")
    const tab = url.searchParams.get("tab")
    const matching = jobs.filter(
      (j) => (!statuses || statuses.includes(j.status)) && (!tab || j.tab === tab) && (starred === null || j.starred === (starred === "true")) && terms.every((t) => `${j.summary ?? ""} ${j.infotext ?? ""}`.toLowerCase().includes(t)),
    )
    return paginate(matching, url, 50, 200)
  }),
  route("GET", "/jobs/:id", ({ params: [id] }) => {
    const job = requireJob(id)
    const req = requests.get(job.id)
    return { ...job, core: req?.core ?? {}, scripts: req?.scripts ?? {}, layout_hash: "mock", schema_version: 1 }
  }),
  route("GET", "/queue/items", () => queue.map((q) => q.job)),
  route("GET", "/queue", () => queueStatus()),
  route("POST", "/queue/stop-forever", () => { for (const j of jobs) j.forever = false; return broadcastQueue() }),
  route("POST", "/interrupt", ({ body }) => {
    for (const j of jobs) j.forever = false
    if ((body as { clear_queue?: boolean } | undefined)?.clear_queue) {
      for (const { job } of queue.splice(0)) cancelQueuedJob(job)
    }
    running?.cancel()
    return broadcastQueue()
  }),
  route("POST", /^\/queue\/(pause|resume)$/, ({ params: [act] }) => { paused = act === "pause"; broadcastQueue(); startNext(); return queueStatus() }),
  route("POST", "/queue/reorder", ({ body }) => {
    const rank = new Map([...new Set((body as { order?: string[] }).order ?? [])].map((id, i) => [id, i]))
    queue.sort((a, b) => b.job.priority - a.job.priority)
    const listed = queue.filter(({ job }) => rank.has(job.id)).sort((a, b) => b.job.priority - a.job.priority || rank.get(a.job.id)! - rank.get(b.job.id)!)
    let next = 0
    for (const [i, entry] of queue.entries()) if (rank.has(entry.job.id)) queue[i] = listed[next++]!
    return broadcastQueue()
  }),
  route("POST", "/queue/move", ({ body }) => {
    const { id, after, before, priority } = body as { id: string; after?: string | null; before?: string | null; priority?: number | null }
    const from = queue.findIndex((q) => q.job.id === id)
    if (from === -1) throw refused(409, "the job is not queued any more")
    const [entry] = queue.splice(from, 1)
    if (typeof priority === "number") entry!.job.priority = priority
    const anchor = after ? queue.findIndex((q) => q.job.id === after) : -1
    const below = before ? queue.findIndex((q) => q.job.id === before) : -1
    queue.splice(anchor !== -1 ? anchor + 1 : below !== -1 ? below : from, 0, entry!)
    queue.sort((a, b) => b.job.priority - a.job.priority)
    return broadcastQueue()
  }),
  route("PATCH", "/jobs/:id", ({ params: [id], body }) => {
    const job = requireJob(id)
    const patch = body as { priority?: number; forever?: boolean }
    if (typeof patch.priority === "number") job.priority = patch.priority
    if (typeof patch.forever === "boolean") job.forever = patch.forever
    queue.sort((a, b) => b.job.priority - a.job.priority)
    broadcastQueue()
    return job
  }),
  route("POST", /^\/jobs\/([^/]+)\/(duplicate|retry)$/, ({ params: [id] }) => enqueueAll({ ...requireJobRequest(id), repeat: 1 })),
  route("PUT", "/jobs/:id/params", ({ params: [id], body }) => {
    const job = requireJob(id)
    if (job.status !== "queued") throw refused(409, "only queued jobs can be edited")
    const { core, scripts } = body as { core: Values; scripts: Record<string, Values> }
    const req = { ...requests.get(job.id)!, core, scripts }
    const errors = validateJob(req)
    if (errors.length) throw new MockHttpError(422, { errors })
    requests.set(job.id, req)
    job.summary = String(core.prompt ?? "").slice(0, 120)
    broadcastQueue()
    return { ...job, core, scripts, layout_hash: "mock", schema_version: 1 }
  }),
  route("POST", "/outputs/save", ({ body }) => ({ saved: (body as { ids: string[] }).ids.map((id) => `${id}.png`), zip: null })),
  route("POST", "/jobs/:id/interrupt", ({ params: [id] }) => {
    const job = requireJob(id)
    if (running?.id === job.id) {
      running.cancel("interrupted")
    } else if (job.status === "queued") {
      const q = queue.findIndex((e) => e.job.id === job.id)
      if (q >= 0) queue.splice(q, 1)
      cancelQueuedJob(job)
      broadcastQueue()
    }
    return job
  }),
  route("POST", "/jobs/:id/skip", ({ params: [id] }) => {
    const job = requireJob(id)
    if (running?.id !== job.id) throw refused(409, "the job is not running")
    running.skip()
    return undefined
  }),
  route("DELETE", "/jobs/:id", ({ params: [id] }) => {
    const job = requireJob(id)
    if (running?.id === job.id) {
      running.cancel("cancelled")
      return undefined
    }
    const idx = jobs.findIndex((j) => j.id === job.id)
    if (idx >= 0) jobs.splice(idx, 1)
    requests.delete(job.id)
    const q = queue.findIndex((e) => e.job.id === job.id)
    if (q >= 0) queue.splice(q, 1)
    broadcastQueue()
    return undefined
  }),
  route("POST", "/uploads", async ({ body }) => {
    await delay(250)
    const file = body instanceof FormData ? body.get("file") : null
    const id = `upload-${++uploadSeq}`
    const size = file instanceof Blob ? await imageSize(file) : null
    if (size) imageSizes.set(id, size)
    return { id, name: file instanceof File ? file.name : "upload", width: size?.width ?? null, height: size?.height ?? null }
  }),
]

type Fault = { path: string; delay?: number; status?: number }
function faultFor(method: string, path: string): Fault | null {
  try {
    const raw = typeof sessionStorage === "undefined" ? null : sessionStorage.getItem(FAULTS_KEY)
    return raw && method === "GET" ? ((JSON.parse(raw) as Fault[]).find((f) => new RegExp(f.path).test(path)) ?? null) : null
  } catch { return null }
}

export async function handleMockRequest(request: Request): Promise<Response> {
  const url = new URL(request.url, location.origin)
  const path = url.pathname.replace(/^\/api\/v2/, "")
  const authErr = mockRefusal(path)
  if (authErr) return json(authErr.body, authErr.status)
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
