/** Mock routes for settings, extensions, config-state backups, licenses, sysinfo, and server control. */
import type { SettingsSchema } from "@/ui/schema"
import settingsContract from "./contract/settings.json"
import { bootstrap } from "./fixtures"
import { loadedModel, reloadModel, unloadModel } from "./model"
import { delay, findOr404, MockHttpError, type MockRoute, refused, removeOr404, route } from "./router"
import { pyRepr, sentence } from "./server"
import { broadcast } from "./socket"

const settings = settingsContract as unknown as SettingsSchema
const values: Record<string, unknown> = { ...settings.values, ...bootstrap.options }
const schema = (): SettingsSchema => ({ ...settings, quicksettings: (values.quicksettings_list as string[]) ?? [], values: values as SettingsSchema["values"] })

function patchOptions(body: unknown) {
  const changes = (body ?? {}) as Record<string, unknown>
  const errors = Object.entries(changes).flatMap(([key, value]) => {
    if (!(key in values)) return [{ owner: "settings", param: key, message: "unknown setting" }]
    if (typeof value === "string" && value.includes("#invalid")) {
      return [{ owner: "settings", param: key, ...sentence("{{value}} contains #invalid (mock validation demo)", { value: pyRepr(value) }) }]
    }
    return []
  })
  if (errors.length) throw new MockHttpError(422, { errors })
  return changes
}

type Ext = {
  name: string; enabled: boolean; builtin: boolean; remote: string | null; remote_url: string | null; branch: string | null
  version: string | null; commit_hash: string | null; commit_url: string | null; commit_date: string | null; status: string | null; can_update: boolean
}

const BUILTIN = ["sd_forge_controlnet", "sd_forge_lora", "sd-webui-tagcomplete-neo", "agent-scheduler", "soft-inpainting", "sd_forge_anima_presets", "mobile", "sd-webui-detail-daemon"]
const USER = ["sd-webui-infinite-image-browsing", "stable-diffusion-webui-wd14-tagger", "sd-dynamic-prompts", "adetailer-extra"]
const INDEX_URL = "https://raw.githubusercontent.com/AUTOMATIC1111/stable-diffusion-webui-extensions/master/index.json"

function hash(name: string): string {
  let h = 2166136261
  for (const c of name) h = Math.imul(h ^ c.charCodeAt(0), 16777619)
  return (h >>> 0).toString(16).padStart(8, "0").repeat(5)
}

function makeExt(name: string, extra: Partial<Ext> = {}): Ext {
  return { name, enabled: true, builtin: true, remote: null, remote_url: null, branch: null, version: null, commit_hash: null, commit_url: null, commit_date: null, status: null, can_update: false, ...extra }
}

const extensions: Ext[] = [
  ...USER.map((name, i) => {
    const remote = `https://github.com/example/${name}`
    const commit = hash(name)
    return makeExt(name, { enabled: i !== 2, builtin: false, remote, remote_url: remote, branch: "main", version: commit.slice(0, 8), commit_hash: commit, commit_url: `${remote}/commit/${commit}`, commit_date: new Date(Date.UTC(2026, 6, 1 + i * 9)).toISOString() })
  }),
  ...BUILTIN.map((name) => makeExt(name)),
]
let disableAll = "none"

const listing = () => ({ items: extensions, disable_all: disableAll, access: true, restartable: true, disabled_by: disableAll === "none" ? null : disableAll, index_url: INDEX_URL })
const findExt = (name: string) => {
  const ext = extensions.find((item) => item.name === name)
  if (!ext) throw refused(404, "no extension {{name}}", { name })
  return ext
}

const TAGS = ["script", "tab", "editing", "manipulations", "online", "animation", "query", "training", "models", "UI related", "extras", "prompting", "ads", "localization"]
const WORDS = ["prompt", "tagger", "browser", "upscale", "mask", "pose", "lora", "style", "grid", "video", "depth", "color", "face", "batch", "wildcard", "inpaint"]

const extIndex = Array.from({ length: 1600 }, (_, i) => {
  const name = `${WORDS[i % WORDS.length]}-${WORDS[(i * 7) % WORDS.length]}-${i}`
  const day = new Date(Date.UTC(2022, 0, 1) + i * 86_400_000).toISOString()
  return {
    name: i === 3 ? USER[0]! : name,
    url: i === 3 ? `https://github.com/example/${USER[0]}` : `https://github.com/mock/${name}`,
    description: `Adds ${WORDS[(i * 3) % WORDS.length]} tools to the ${WORDS[(i * 5) % WORDS.length]} workflow.`,
    tags: [...new Set([TAGS[i % TAGS.length]!, TAGS[(i * 11) % TAGS.length]!])],
    added: day.slice(0, 10),
    created_at: day,
    commit_time: new Date(Date.UTC(2026, 0, 1) - (i % 400) * 86_400_000).toISOString(),
    stars: (i * 37) % 2400,
  }
})

type State = { id: string; name: string; created_at: string; commits: Record<string, string | null> }
const states: State[] = [
  { id: "2026_09_30-12_00_00_Backup (pre-update).json", name: "Backup (pre-update)", created_at: "2026-09-30T12:00:00Z", commits: Object.fromEntries(extensions.map((e) => [e.name, e.commit_hash ? hash(`${e.name}-old`) : null])) },
]

function stateDetail(state: State) {
  const repo = (commit: string | null, remote: string | null) => ({ remote, branch: remote ? "main" : null, commit_hash: commit, commit_url: commit && remote ? `${remote}/commit/${commit}` : null, commit_date: null })
  return {
    id: state.id, name: state.name, created_at: state.created_at, webui_commit: "a1b2c3d4e5", extensions: Object.keys(state.commits).length,
    webui: { saved: repo("a1b2c3d4e5", "https://github.com/example/remi"), current: repo("f6e7d8c9b0", "https://github.com/example/remi") },
    items: extensions.map((ext) => ({
      name: ext.name, builtin: ext.builtin,
      saved: ext.name in state.commits ? { ...repo(state.commits[ext.name] ?? null, ext.remote), enabled: true } : null,
      current: { ...repo(ext.commit_hash, ext.remote), enabled: ext.enabled },
    })),
  }
}

let downUntil = 0
let instance = "mock-1"
let hashes = { running: false, done: 0, total: 0, failed: [] as string[], current: [] as string[], finished_at: null as string | null }

const LICENSES = {
  groups: [
    { title: "Special Thanks", items: [{ id: "comfy", name: "ComfyUI", url: "https://github.com/Comfy-Org/ComfyUI", description: "Many inference code and structural optimizations were taken from this repository", license_url: "https://raw.githubusercontent.com/Comfy-Org/ComfyUI/master/LICENSE" }] },
    {
      title: "Diffusion Engine",
      items: [
        { id: "sd1", name: "Stable Diffusion", url: "https://github.com/Stability-AI/stablediffusion", description: "Inference Code for SD1", license_url: "https://raw.githubusercontent.com/Stability-AI/stablediffusion/main/LICENSE" },
        { id: "flux", name: "Flux", url: "https://github.com/black-forest-labs/flux", description: "Reference Code for Flux", license_url: "https://raw.githubusercontent.com/black-forest-labs/flux/main/LICENSE" },
      ],
    },
  ],
}

export const adminRoutes: MockRoute[] = [
  route("GET", "/options", () => schema()),
  route("PATCH", "/options", async ({ body }) => {
    await delay(350)
    const changes = patchOptions(body)
    Object.assign(values, changes)
    const opts = bootstrap.options as Record<string, unknown>
    for (const key of Object.keys(changes)) if (key in opts || key === "quicksettings_list") opts[key] = changes[key]
    if (typeof changes.sd_model_checkpoint === "string") bootstrap.models.checkpoint = changes.sd_model_checkpoint
    broadcast({ type: "options.changed", keys: Object.keys(changes) })
    return schema()
  }),
  route("POST", "/options/validate", ({ body }) => (patchOptions(body), { ok: true })),
  route("GET", "/internal/ping", () => {
    if (Date.now() < downUntil) throw new MockHttpError(503, { detail: "Mock: restarting" })
    return { instance }
  }),
  route("GET", "/server/status", () => ({
    restartable: true, extension_access: true, settings_frozen: false, model_loaded: loadedModel(),
    model_hash: loadedModel() ? "4f1c2a9d8e7b6c5a4f3e2d1c0b9a8f7e6d5c4b3a2f1e0d9c8b7a6f5e4d3c2b1a" : null,
    version: "0.0.1 (alpha), dev 0123456789 · Forge neo 2.33",
    release: { version: "0.0.1", stage: "alpha", label: "0.0.1 (alpha)", channel: "dev", commit: "0123456789", build: null },
  })),
  route("POST", /^\/server\/(reload|restart)$/, ({ params: [action] }) => {
    setTimeout(() => {
      downUntil = Date.now() + (action === "restart" ? 5000 : 3000)
      instance = `mock-${Date.now()}`
    }, 1200)
    return { ok: true, message: action === "restart" ? "restarting" : "reloading" }
  }),
  route("POST", "/models/unload", () => (unloadModel(), { ok: true })),
  route("POST", "/models/reload", async () => ({ ok: true, message: await reloadModel() })),
  route("GET", "/models/loaded", () => ({
    checkpoint: loadedModel(),
    items: loadedModel()
      ? [{ name: "KModel", memory_mb: 4870, device: "mps" }, { name: "IntegratedAutoencoderKL", memory_mb: 160, device: "mps" }, { name: "Qwen3Model", memory_mb: 1190, device: "cpu" }]
      : [],
  })),
  route("GET", "/models/hashes", () => hashes),
  route("POST", "/models/hashes", () => {
    if (hashes.running) throw refused(409, "the checkpoints are being hashed already")
    const total = 6
    hashes = { running: true, done: 0, total, failed: [], current: [], finished_at: null }
    const tick = setInterval(() => {
      hashes = { ...hashes, done: hashes.done + 1 }
      if (hashes.done >= total) {
        clearInterval(tick)
        hashes = { ...hashes, running: false, finished_at: new Date().toISOString() }
      }
    }, 700)
    return hashes
  }),
  route("GET", "/licenses", () => LICENSES),
  route("GET", "/sysinfo", () => ({
    Platform: "macOS-27.0-arm64", Python: "3.13.1", Version: "remi-mock", "Git status": "On branch remi-webui",
    "Script path": "/opt/remi", "Data path": "/opt/remi", "Extensions dir": "/opt/remi/extensions", Checksum: "0".repeat(64),
    Commandline: ["launch.py", "--listen"], CPU: { model: "Mock CPU", count_logical: 12 }, RAM: { total: "32GB", used: "12GB" },
    Extensions: extensions.filter((e) => e.enabled).map((e) => ({ name: e.name, path: e.name, commit: e.commit_hash, branch: e.branch, remote: e.remote })),
    Config: { samples_format: "png" }, Packages: ["torch==2.14.1", "fastapi==0.120.0"],
  })),
  route("POST", "/sysinfo/check", ({ body }) => ({ valid: String((body as { text?: string }).text ?? "").includes('"Checksum"') })),
  route("GET", "/extensions", () => listing()),
  route("PATCH", "/extensions", async ({ body }) => {
    await delay(250)
    const { disabled, disable_all } = body as { disabled?: string[]; disable_all?: string }
    if (disabled) for (const ext of extensions) ext.enabled = !disabled.includes(ext.name)
    if (disable_all) disableAll = disable_all
    return listing()
  }),
  route("POST", "/extensions/:name/check", async ({ params: [name] }) => {
    const ext = findExt(name!)
    await delay(300 + Math.random() * 900)
    if (ext.name.includes("tagger")) {
      ext.status = "unknown (remote error)"
      ext.can_update = false
    } else {
      ext.can_update = ext.name.length % 2 === 0
      ext.status = ext.can_update ? "new commits" : "latest"
    }
    return ext
  }),
  route("POST", "/extensions/update", async ({ body }) => {
    await delay(900)
    for (const name of (body as { names: string[] }).names) {
      const ext = findExt(name)
      ext.commit_hash = hash(`${name}-${Date.now()}`)
      ext.version = ext.commit_hash.slice(0, 8)
      ext.can_update = false
      ext.status = "latest"
    }
    return listing()
  }),
  route("POST", "/extensions/install", async ({ body }) => {
    await delay(1500)
    const { url, dirname } = body as { url: string; dirname?: string | null }
    const name = dirname || url.replace(/\/+$/, "").replace(/\.git$/, "").split("/").pop() || "extension"
    if (extensions.some((ext) => ext.name === name)) throw refused(409, "the folder {{name}} already exists", { name })
    if (!/^(https?|ssh|git):\/\/|^git@/.test(url)) throw refused(422, "expected a git URL (https://, ssh://, git:// or git@host:path)")
    const commit = hash(name)
    const ext = makeExt(name, { builtin: false, remote: url, remote_url: url, branch: "main", version: commit.slice(0, 8), commit_hash: commit, commit_date: new Date().toISOString() })
    extensions.unshift(ext)
    return ext
  }),
  route("DELETE", "/extensions/:name", ({ params: [name] }) => {
    const ext = findExt(name!)
    if (ext.builtin) throw refused(422, "built-in extensions cannot be uninstalled; disable them instead")
    extensions.splice(extensions.indexOf(ext), 1)
    return undefined
  }),
  route("GET", "/extensions/index", async ({ url }) => {
    await delay(700)
    const names = new Set(extensions.map((e) => e.name))
    return {
      url: url.searchParams.get("url") || INDEX_URL,
      fetched_at: new Date().toISOString(),
      items: extIndex.map((entry, order) => ({ ...entry, order, installed: names.has(entry.url.split("/").pop() ?? "") })),
      tags: { ...Object.fromEntries(TAGS.map((tag) => [tag, `${tag} extensions`])), installed: "extensions that are already installed" },
    }
  }),
  route("GET", "/extensions/config-states", () => states.map((s) => ({ id: s.id, name: s.name, created_at: s.created_at, webui_commit: "a1b2c3d4e5", extensions: Object.keys(s.commits).length }))),
  route("POST", "/extensions/config-states", ({ body }) => {
    const name = String((body as { name?: string }).name || "Config")
    const now = new Date()
    const state: State = { id: `${now.toISOString().replace(/[:T]/g, "_").slice(0, 19)}_${name}.json`, name, created_at: now.toISOString(), commits: Object.fromEntries(extensions.map((e) => [e.name, e.commit_hash])) }
    states.unshift(state)
    return { id: state.id, name, created_at: state.created_at, webui_commit: "f6e7d8c9b0", extensions: extensions.length }
  }),
  route("GET", "/extensions/config-states/:id", ({ params: [id] }) => stateDetail(findOr404(states, (s) => s.id === id, "no config state"))),
  route("DELETE", "/extensions/config-states/:id", ({ params: [id] }) => (removeOr404(states, (s) => s.id === id, "no config state"), undefined)),
  route("POST", "/extensions/config-states/:id/restore", ({ body }) => {
    if (((body as { what?: string }).what ?? "extensions") !== "extensions") {
      throw new MockHttpError(422, { detail: "only the extensions of a backup can be restored; the WebUI checkout is never reset from here" })
    }
    return { reload: true }
  }),
]
