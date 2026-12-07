/** Mock `/networks`: 5,000 LoRAs in nested folders, embeddings, checkpoints and modules. */
import type { NetworkFolder, NetworkItem, NetworkKind, NetworkMeta } from "../types"
import { countBy, type MockRoute, paginate, route } from "./router"

const KINDS: NetworkKind[] = [
  { id: "lora", title: "LoRA", action: "prompt", negative: true, fields: ["description", "sd version", "activation text", "preferred weight", "negative text", "tags", "notes"], builtin: true },
  { id: "embeddings", title: "Textual Inversion", action: "prompt", negative: true, fields: ["description", "sd version", "tags", "notes"], builtin: true },
  { id: "checkpoints", title: "Checkpoints", action: "checkpoint", negative: false, fields: ["description", "sd version", "vae_te", "tags", "notes"], builtin: true },
  { id: "vae", title: "VAE", action: "module", negative: false, fields: ["description", "tags", "notes"], builtin: true },
  { id: "text_encoders", title: "Text Encoders", action: "module", negative: false, fields: ["description", "tags", "notes"], builtin: true },
]

const FOLDERS = ["", "styles", "styles/ink", "styles/paint", "characters", "characters/original", "concepts", "anime/girls", "anime/scenery", "poses", "styles/.wip"]
const WORDS = ["watercolor", "ink", "neon", "pastel", "cyber", "retro", "gothic", "sketch", "glow", "dream", "storm", "velvet", "comic", "film", "mecha", "floral"]
const ARCHS = ["anima", "xl", "sd", null, "anima", "flux"] as const
const DAY = 86_400
const currentArch = "anima"

type Entry = { item: NetworkItem; user: Record<string, unknown> }

function makeItem(kind: string, i: number, name: string, folder: string, extra: Partial<NetworkItem> = {}): NetworkItem {
  const path = folder ? `${folder}/${name}.safetensors` : `${name}.safetensors`
  return {
    name, title: name, kind, path, folder,
    preview: i % 7 === 3 ? null : `mock-net-${(i * 37) % 360}`,
    preview_type: i % 7 === 3 ? null : i === 11 ? "video" : "image",
    placeholder: null,
    description: i % 5 === 0 ? `A ${WORDS[i % WORDS.length]} look, trained on ${40 + (i % 90)} images.` : null,
    prompt: kind === "lora" ? `<lora:${name}:1>` : name,
    negative_prompt: null, activation_text: null, preferred_weight: null, negative_text: null,
    tags: i % 4 === 0 ? [WORDS[(i + 3) % WORDS.length]!] : [],
    preferred_modules: [], search_terms: [path],
    hash: (i * 2654435761).toString(16).slice(0, 10), alias: name, sd_version: "Unknown",
    arch: ARCHS[i % ARCHS.length] ?? null,
    subtype: kind === "lora" ? (i % 9 === 0 ? "LyCORIS" : "LoRA") : null,
    value: null,
    mtime: 1_760_000_000 - i * DAY * 0.37,
    created: 1_750_000_000 - ((i * 104_729) % 5000) * DAY * 0.05,
    size: 18_000_000 + ((i * 7919) % 400) * 1_000_000,
    editable: true, hidden: folder.split("/").some((p) => p.startsWith(".")),
    ...extra,
  }
}

function build(): Map<string, Entry[]> {
  const wrap = (item: NetworkItem): Entry => ({ item, user: {} })
  const lora = Array.from({ length: 5000 }, (_, i) => wrap(makeItem("lora", i, `${WORDS[i % WORDS.length]}_${WORDS[(i * 7 + 3) % WORDS.length]}_v${(i % 5) + 1}_${i}`, FOLDERS[i % FOLDERS.length]!)))
  const embeddings = ["easynegative", "bad_hands_5", "ng_deepnegative", "verybadimagenegative", "anima_quality", "detail_tweaker"].map((n, i) => wrap(makeItem("embeddings", i, n, i % 2 ? "negative" : "", { subtype: null })))
  const checkpoints = ["anima-preview-2", "animagine-xl-4.0", "noobai-xl-1.1", "flux1-dev-fp8", "sd15-dreamshaper-8"].map((n, i) =>
    wrap(makeItem("checkpoints", i, n, i > 2 ? "other" : "", { value: `${n}.safetensors [${(i * 99991).toString(16).padStart(10, "0")}]`, arch: ["anima", "xl", "xl", "flux", "sd"][i]!, size: 6_400_000_000 })),
  )
  const mod = (kind: string, names: string[]) => names.map((n, i) => wrap(makeItem(kind, i, n, "", { title: n.replace(/\.\w+$/, ""), value: n, arch: null })))
  return new Map([
    ["lora", lora],
    ["embeddings", embeddings],
    ["checkpoints", checkpoints],
    ["vae", mod("vae", ["qwen_image_vae.safetensors", "sdxl_vae.safetensors", "ae.safetensors"])],
    ["text_encoders", mod("text_encoders", ["qwen_3_06b_base.safetensors", "t5xxl_fp8.safetensors"])],
  ])
}

let data: Map<string, Entry[]> | null = null
const store = () => (data ??= build())

export function missingLoras(prompt: string): string[] {
  const known = new Set(store().get("lora")!.flatMap(({ item }) => [item.name, item.alias]))
  return [...new Set([...prompt.matchAll(/<lora:([^:>]+)/g)].map((m) => m[1]!.trim()).filter((n) => !known.has(n)))]
}

export function resetMockNetworks() {
  data = null
}

function entriesOf(kind: string): Entry[] {
  const entries = store().get(kind)
  if (!entries) throw new Error(`unknown network kind '${kind}'`)
  return entries
}

function view(entry: Entry): NetworkItem {
  const u = entry.user
  const weight = Number(u["preferred weight"]) || null
  const activation = typeof u["activation text"] === "string" ? u["activation text"] : null
  const neg = typeof u["negative text"] === "string" ? u["negative text"] : null
  const item: NetworkItem = {
    ...entry.item,
    preferred_weight: weight,
    activation_text: activation,
    negative_text: neg,
    negative_prompt: entry.item.kind === "lora" ? neg : null,
  }
  if (item.kind === "lora") item.prompt = `<lora:${item.name}:${weight ?? 1}>${activation ? ` ${activation}` : ""}`
  if (typeof u.description === "string") item.description = u.description
  if (Array.isArray(u.tags)) item.tags = u.tags.map(String)
  if (item.kind === "checkpoints") item.preferred_modules = Array.isArray(u.vae_te) ? u.vae_te.map(String) : []
  if (typeof u["sd version"] === "string") {
    item.sd_version = u["sd version"]
    if (u["sd version"] !== "Unknown") item.arch = u["sd version"]
  }
  return item
}

type Filters = { q: string; folder: string; archs: string[]; compatible: boolean }
const filtersOf = (url: URL): Filters => ({
  q: url.searchParams.get("q") ?? "",
  folder: url.searchParams.get("folder") ?? "",
  archs: url.searchParams.getAll("arch").flatMap((v) => v.split(",")).filter(Boolean),
  compatible: url.searchParams.get("compatible") === "true",
})

function matchItems(items: NetworkItem[], f: Filters, skip?: "folder" | "arch"): NetworkItem[] {
  const terms = f.q.toLowerCase().split(/\s+/).filter(Boolean)
  const showHidden = f.q.trim().length >= 4
  return items.filter((item) => {
    if (item.hidden && !showHidden) return false
    const hay = [item.name, item.path, item.description ?? "", item.activation_text ?? "", ...item.tags].join("\n").toLowerCase()
    if (terms.some((t) => !hay.includes(t))) return false
    if (skip !== "folder" && f.folder && item.folder !== f.folder && !item.folder?.startsWith(`${f.folder}/`)) return false
    if (skip !== "arch" && ((f.archs.length && !f.archs.includes(item.arch ?? "unknown")) || (f.compatible && item.arch && item.arch !== currentArch))) return false
    return true
  })
}

function folderTree(folders: string[]): NetworkFolder[] {
  const counts = new Map<string, number>()
  for (const folder of folders) {
    if (!folder) continue
    folder.split("/").forEach((_, i, parts) => {
      const p = parts.slice(0, i + 1).join("/")
      counts.set(p, (counts.get(p) ?? 0) + 1)
    })
  }
  const nodes = new Map<string, NetworkFolder>()
  const roots: NetworkFolder[] = []
  for (const p of [...counts.keys()].toSorted()) {
    const node: NetworkFolder = { path: p, name: p.split("/").at(-1)!, count: counts.get(p)!, children: [] }
    nodes.set(p, node)
    const parent = p.includes("/") ? nodes.get(p.slice(0, p.lastIndexOf("/"))) : undefined
    ;(parent ? parent.children! : roots).push(node)
  }
  return roots
}

function findEntry(kind: string, name: string): Entry {
  const entry = entriesOf(kind).find((c) => c.item.name === name)
  if (!entry) throw new Error(`no ${kind} named '${name}'`)
  return entry
}

function meta(entry: Entry): NetworkMeta {
  const item = view(entry)
  const tags = WORDS.map((tag, i) => ({ tag, count: Math.max(1, 120 - i * 9 - (item.name.length % 7)) }))
  return {
    ...item,
    metadata: { ss_output_name: item.name, ss_network_dim: "32", ss_network_alpha: "16", ss_base_model_version: item.arch ?? "unknown", ss_tag_frequency: { "10_set": Object.fromEntries(tags.map((t) => [t.tag, t.count])) } },
    user_metadata: entry.user,
    training: { output_name: item.name, dim: 32, alpha: 16, network_type: item.subtype, epochs: 10, steps: 2400, trained_at: "2026-09-01T12:00:00+00:00", resolutions: [{ resolution: "1024x1024", count: 80 }, { resolution: "832x1216", count: 30 }], dataset_size: 110 },
    dataset_tags: item.kind === "lora" ? tags : [],
  }
}

export const networkRoutes: MockRoute[] = [
  route("GET", "/networks", () => KINDS),
  route("POST", "/networks/refresh", () => ({ ok: true })),
  route("GET", "/networks/:kind", ({ params: [kind], url }) => {
    const items = matchItems(entriesOf(kind!).map(view), filtersOf(url))
    const sort = url.searchParams.get("sort") ?? "name"
    const dir = url.searchParams.get("order") === "desc" ? -1 : 1
    const key = (i: NetworkItem) => sort === "date" ? (i.mtime ?? 0) : sort === "created" ? (i.created ?? 0) : sort === "size" ? (i.size ?? 0) : sort === "path" ? i.path.toLowerCase() : i.title.toLowerCase()
    items.sort((a, b) => {
      const [x, y] = [key(a), key(b)]
      return (x < y ? -1 : x > y ? 1 : 0) * dir
    })
    return paginate(items, url, 100, 500, "offset")
  }),
  route("GET", "/networks/:kind/facets", ({ params: [kind], url }) => {
    const all = entriesOf(kind!).map(view)
    const f = filtersOf(url)
    const counts = countBy(matchItems(all, f, "arch"), (i) => i.arch ?? "unknown")
    const folderMatches = matchItems(all, f, "folder")
    return {
      kind,
      total: matchItems(all, f).length,
      folder_total: folderMatches.length,
      count: all.length,
      folders: folderTree(folderMatches.map((i) => i.folder ?? "")),
      archs: [...counts].map(([id, count]) => ({ id, count })).toSorted((a, b) => Number(a.id === "unknown") - Number(b.id === "unknown") || b.count - a.count),
      current_arch: currentArch,
    }
  }),
  route("POST", "/networks/:kind/refresh", () => ({ ok: true })),
  route("GET", "/networks/:kind/:name*/meta", ({ params: [kind, name] }) => meta(findEntry(kind!, name!))),
  route("PATCH", "/networks/:kind/:name*/meta", ({ params: [kind, name], body }) => {
    const entry = findEntry(kind!, name!)
    const { user_metadata: changes = {}, replace = false } = (body ?? {}) as { user_metadata?: Record<string, unknown>; replace?: boolean }
    const next: Record<string, unknown> = replace ? {} : { ...entry.user }
    for (const [k, v] of Object.entries(changes)) if (v === null) delete next[k]; else next[k] = v
    entry.user = next
    return meta(entry)
  }),
  route("PUT", "/networks/:kind/:name*/preview", ({ params: [kind, name], body }) => {
    const entry = findEntry(kind!, name!)
    entry.item = { ...entry.item, preview: String((body as { file_id?: unknown })?.file_id ?? entry.item.preview) }
    return view(entry)
  }),
  route("POST", "/networks/:kind/:name*/open-folder", () => ({ ok: true })),
]
