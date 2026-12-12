/** Mock routes for Gallery, PNG Info, and Queue tools. */
import type { components } from "../gen/schema"
import type { GalleryItem, GalleryQuery, ImageMetadata, ImportReport, JobOutput } from "../types"
type ImportSourceInfo = components["schemas"]["ImportSourceInfo"]
type OutputItem = components["schemas"]["OutputItem"]
import { countBy, findOr404, type MockRoute, paginate, route } from "./router"
import { broadcast } from "./socket"
import { mockBoardItemIds, mockBoardsVersion } from "./workbench"

const MODELS = ["anima-v1.safetensors", "sdxl-base.safetensors", "illustrious-xl.safetensors"]
const SIZES: [number, number][] = [[1024, 1024], [832, 1216], [1216, 832], [768, 1344], [1344, 768], [2048, 2048]]
const CATEGORIES = ["txt2img", "txt2img", "txt2img", "img2img", "extras", "grids"] as const
const PROMPTS = ["a red fox in fresh snow", "lighthouse at dusk, volumetric light", "portrait of a knight, intricate armor", "city street in the rain, neon", "watercolor garden with koi pond"]
const FOLDERS: Record<(typeof CATEGORIES)[number], string> = { txt2img: "txt2img-images", img2img: "img2img-images", extras: "extras-images", grids: "txt2img-grids" }

const now = Date.now()
const library: GalleryItem[] = Array.from({ length: Number(import.meta.env.VITE_MOCK_GALLERY_SIZE) || 260 }, (_, i) => {
  const [width, height] = SIZES[i % SIZES.length]!
  const category = CATEGORIES[i % CATEGORIES.length]!
  const model = MODELS[i % MODELS.length]!
  const created = new Date(now - i * 3_600_000 * 5).toISOString()
  return {
    id: `mock-lib${i}-${(i * 37) % 360}`,
    name: `${String(i).padStart(5, "0")}-${i * 7919}.png`,
    width: category === "grids" ? width * 2 : width,
    height,
    size: 900_000 + ((i * 7717) % 600_000),
    mime: "image/png",
    created_at: created,
    job_id: null,
    tab: category === "grids" ? "txt2img" : category,
    category,
    folder: category === "txt2img" || category === "img2img" ? `${FOLDERS[category]}/${created.slice(0, 10)}` : FOLDERS[category],
    model,
    starred: i % 11 === 0,
    infotext: `${PROMPTS[i % PROMPTS.length]!}\nNegative prompt: lowres, blurry\nSteps: 28, Sampler: Euler a, Schedule type: Karras, CFG scale: 5, Seed: ${100000 + i}, Size: ${width}x${height}, Model: ${model}`,
  }
})

export const findLibraryItem = (id: string) => library.find((e) => e.id === id)

/** A finished job's outputs join the library, newest first — like the real server persisting them. */
export function addLibraryOutputs(outputs: readonly JobOutput[], job: { id: string; tab: string }) {
  const created = new Date().toISOString()
  const items: GalleryItem[] = outputs.map((o) => ({
    id: o.id,
    name: `${o.id}.png`,
    width: o.width ?? 1024,
    height: o.height ?? 1024,
    size: 900_000,
    mime: "image/png",
    created_at: created,
    job_id: job.id,
    tab: job.tab as GalleryItem["tab"],
    category: (job.tab === "extras" ? "extras" : job.tab) as GalleryItem["category"],
    folder: `${FOLDERS[job.tab as keyof typeof FOLDERS] ?? "txt2img-images"}/${created.slice(0, 10)}`,
    model: null,
    starred: false,
    infotext: o.infotext ?? null,
  }))
  library.unshift(...items)
  libraryVersion++
}

let libraryVersion = 0
let lastFiltered: { key: string; version: number; items: GalleryItem[] } | null = null

function filteredCached(query: GalleryQuery): GalleryItem[] {
  const version = libraryVersion + mockBoardsVersion() * 100_000
  const key = JSON.stringify(query)
  if (lastFiltered?.key !== key || lastFiltered.version !== version) lastFiltered = { key, version, items: filtered(query) }
  return lastFiltered.items
}

function filtered(q: GalleryQuery): GalleryItem[] {
  const terms = (q.q ?? "").toLowerCase().split(/\s+/).filter(Boolean)
  const [since, until] = [q.since ? Date.parse(q.since) : null, q.until ? Date.parse(q.until) : null]
  const boardIds = q.board_id ? mockBoardItemIds(q.board_id) : null
  const items = library.filter((item) => {
    const time = Date.parse(item.created_at)
    const text = `${item.infotext ?? ""} ${item.name} ${item.model ?? ""}`.toLowerCase()
    return (
      (!boardIds || boardIds.has(item.id)) && (!q.category || item.category === q.category) && (!q.folder || item.folder === q.folder) &&
      (!q.model || item.model === q.model) && (since === null || time >= since) && (until === null || time < until) &&
      (q.starred == null || item.starred === q.starred) && terms.every((t) => text.includes(t))
    )
  })
  const sort = q.sort ?? "newest"
  const by = {
    newest: (a: GalleryItem, b: GalleryItem) => Date.parse(b.created_at) - Date.parse(a.created_at),
    oldest: (a: GalleryItem, b: GalleryItem) => Date.parse(a.created_at) - Date.parse(b.created_at),
    name: (a: GalleryItem, b: GalleryItem) => a.name.localeCompare(b.name),
    largest: (a: GalleryItem, b: GalleryItem) => (b.width ?? 0) * (b.height ?? 0) - (a.width ?? 0) * (a.height ?? 0),
  }[sort]
  return items.sort(by)
}

function queryOf(url: URL): GalleryQuery {
  const get = (k: string) => url.searchParams.get(k) ?? undefined
  const starred = get("starred")
  return {
    q: get("q"), board_id: get("board_id"), category: get("category") as GalleryQuery["category"], folder: get("folder"),
    model: get("model"), since: get("since"), until: get("until"),
    starred: starred === undefined ? undefined : starred === "true",
    sort: (get("sort") as GalleryQuery["sort"]) ?? "newest",
  }
}

const ids = (body: unknown) => new Set(((body as { ids?: string[] }).ids ?? []).map(String))

const metadata = (item: GalleryItem | undefined, id: string): ImageMetadata => ({
  name: item?.name ?? `${id}.png`, format: "PNG", mode: "RGB", width: item?.width ?? 1024, height: item?.height ?? 1024,
  size: item?.size ?? 1_048_576, infotext: item?.infotext ?? null,
  params: item?.infotext ? { Prompt: item.infotext.split("\n")[0]!, "Negative prompt": "lowres, blurry", Steps: "28", Sampler: "Euler a", "CFG scale": "5", Model: item.model ?? "" } : {},
  entries: [
    { group: "Image", key: "Format", value: "PNG", kind: "text" },
    { group: "Image", key: "Size", value: `${item?.width ?? 1024} × ${item?.height ?? 1024}`, kind: "text" },
    { group: "Metadata", key: "Software", value: "Remi WebUI (mock)", kind: "text" },
    { group: "Metadata", key: "ICC profile", value: "<3144 bytes>", kind: "binary" },
  ],
  chunks: [
    { type: "IHDR", length: 13, count: 1 }, { type: "iCCP", length: 3144, count: 1 },
    { type: "tEXt", length: 412, count: 1, key: "parameters" }, { type: "IDAT", length: 1_040_384, count: 127 }, { type: "IEND", length: 0, count: 1 },
  ],
})

const sources: ImportSourceInfo[] = [
  { id: "agent-scheduler", label: "Agent Scheduler", available: true, count: 14, path: "/data/extension-data/agent-scheduler/task_scheduler.sqlite3" },
  { id: "prompt-queue", label: "Prompt Queue", available: false, count: 0, path: null },
]

const report: ImportReport = {
  source: "agent-scheduler", path: sources[0]!.path!, total: 14, queued: 3, history: 9, refused: 1, invalid: 1, skipped: 0, errors: 0, paused: true,
  items: [
    { source_id: "t-1", title: "Night fox", outcome: "queued", notes: [] },
    { source_id: "t-2", title: "castle on a cliff", outcome: "refused", notes: [{ message: "Script arguments past the current parameters could not be mapped: {{count}}.", values: { count: 2 } }] },
    { source_id: "t-3", title: "repaint", outcome: "invalid", notes: [{ message: "Some values do not fit the current parameters; edit the job to queue it.", values: {} }] },
  ],
}

export const libraryRoutes: MockRoute[] = [
  route("GET", "/outputs", ({ url }) => {
    const q = (url.searchParams.get("q") ?? "").toLowerCase()
    const tab = url.searchParams.get("tab")
    const items = library
      .filter((i) => (!q || `${i.name}\n${i.infotext ?? ""}`.toLowerCase().includes(q)) && (!tab || i.tab === tab))
      .sort((a, b) => Date.parse(b.created_at) - Date.parse(a.created_at))
    const page = paginate(items, url, 50, 200)
    const out: OutputItem[] = page.items.map(({ id, name, width, height, infotext, created_at, job_id, tab: t }) => ({ id, kind: "image", name, width, height, infotext, created_at, job_id, tab: t }))
    return { ...page, items: out }
  }),
  route("GET", "/gallery", ({ url }) => paginate(filteredCached(queryOf(url)), url, 100, 500)),
  route("GET", "/gallery/facets", () => {
    const [models, categories, folders] = [countBy(library, (i) => i.model), countBy(library, (i) => i.category), countBy(library, (i) => i.folder)]
    const times = library.map((i) => i.created_at).sort()
    return {
      models: [...models].map(([name, count]) => ({ name, count })).sort((a, b) => b.count - a.count),
      categories: ["txt2img", "img2img", "extras", "grids", "saved", "other"].map((name) => ({ name, count: categories.get(name) ?? 0 })),
      folders: [...folders].map(([name, count]) => ({ name, count })).sort((a, b) => a.name.localeCompare(b.name)),
      oldest: times[0] ?? null, newest: times.at(-1) ?? null, total: library.length, starred: library.filter((i) => i.starred).length,
    }
  }),
  route("POST", "/gallery/star", ({ body }) => {
    const wanted = ids(body)
    const starred = (body as { starred?: boolean }).starred ?? true
    let count = 0
    for (const item of library) if (wanted.has(item.id)) { item.starred = starred; count++ }
    libraryVersion++
    broadcast({ type: "outputs.changed", ids: [...wanted] })
    return { count }
  }),
  route("POST", "/gallery/delete", ({ body }) => {
    const wanted = ids(body)
    const before = library.length
    library.splice(0, library.length, ...library.filter((i) => !wanted.has(i.id)))
    libraryVersion++
    broadcast({ type: "outputs.changed", ids: [...wanted] })
    return { count: before - library.length }
  }),
  route("POST", "/gallery/zip", ({ body }) => ({ id: "mock-zip-0", name: "gallery-mock.zip", count: ids(body).size })),
  route("POST", "/gallery/:id/reveal", () => ({ ok: true })),
  route("POST", "/outputs/refresh", () => ({ added: 0 })),
  route("GET", "/gallery/:id", ({ params: [id] }) => findOr404(library, (e) => e.id === id, "no such output")),
  route("POST", "/pnginfo", ({ body }) => {
    const id = String((body as { file_id?: unknown }).file_id ?? "")
    return metadata(findLibraryItem(id), id)
  }),
  route("GET", "/queue/import", () => sources),
  route("POST", /^\/queue\/import\/(agent-scheduler|prompt-queue)$/, () => report),
  route("POST", "/jobs/star", ({ body }) => ({ count: ids(body).size })),
  route("POST", "/jobs/clear-history", () => ({ count: 0 })),
]
