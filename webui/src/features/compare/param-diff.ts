/** Structured parameter diff engine (`POST /api/v2/gallery/compare` + deterministic local infotext diff fallback). */
import { api } from "@/api/endpoints"
import { isAbort } from "@/api/http"
import type {
  AdoptPatch, CompareDiffKind, CompareResult, CoreParamDiff, ExtensionParamDiff,
  FormTab, LoraDiff as ApiLoraDiff, ParamValues, PromptTokenDiff,
} from "@/api/types"
import { splitInfotext } from "@/features/infotext/display"
import type { PasteEntry, PasteResult } from "@/features/infotext/paste"
import { deliver } from "@/features/send-to/send-to"

export type DiffKind = CompareDiffKind
export type TokenDiff = PromptTokenDiff
export type FieldDiff = CoreParamDiff
export type LoraDiff = ApiLoraDiff
export type ExtensionDiff = ExtensionParamDiff
export type CompareDiffResult = Omit<CompareResult, "infotext_a" | "infotext_b" | "adopt_a_patch" | "adopt_b_patch"> & {
  infotext_a?: string | null; infotext_b?: string | null
  all_core?: { key: string; a?: unknown; b?: unknown; changed: boolean }[]
  adopt_a_patch?: AdoptPatch; adopt_b_patch?: AdoptPatch
}
export type LocalCompareDiffResult = CompareDiffResult & {
  adopt_a_patch: AdoptPatch & { raw_params: Record<string, string> }
  adopt_b_patch: AdoptPatch & { raw_params: Record<string, string> }
}

const CORE_PARAM_KEYS = new Set([
  "Steps", "Sampler", "Schedule type", "CFG scale", "Distilled CFG Scale", "Seed", "Variation seed", "Variation seed strength",
  "Size", "Model", "Model hash", "VAE", "VAE hash", "Denoising strength", "Clip skip", "Hires upscale", "Hires resize",
  "Hires steps", "Hires upscaler", "Hires checkpoint", "Hires sampler", "Hires schedule type", "Refiner", "Refiner switch at",
  "ENSD", "RNG", "Schedule max sigma", "Schedule min sigma", "Schedule rho", "Shift",
])

const EXTENSION_GROUPS = [
  "ADetailer", "ControlNet", "Anima", "FreeFuse", "NAG", "DAVE", "Regional", "Spectrum",
  "Dynamic Thresholding", "MultiDiffusion", "Tiled Diffusion", "Tiled VAE", "SAG", "PAG", "APG", "TCFG", "SPEED", "ImageStitch", "Forge Couple",
]
const LORA_TAG = /<(?:lora|lyco):([^:<>]+):([^<>]+)>/gi

export const tokenizePrompt = (prompt: string) => prompt.replace(LORA_TAG, "").split(/[,\n]+/).map((p) => p.trim()).filter(Boolean)

export function diffPromptTokens(aText: string, bText: string): TokenDiff {
  const aTokens = tokenizePrompt(aText)
  const bTokens = tokenizePrompt(bText)
  const bCounts = new Map<string, number>()
  for (const tok of bTokens) bCounts.set(tok, (bCounts.get(tok) ?? 0) + 1)
  const unchanged: string[] = []
  const removed: string[] = []
  const matched = new Map<string, number>()
  for (const tok of aTokens) {
    if ((bCounts.get(tok) ?? 0) - (matched.get(tok) ?? 0) > 0) { unchanged.push(tok); matched.set(tok, (matched.get(tok) ?? 0) + 1) }
    else removed.push(tok)
  }
  const added: string[] = []
  for (const tok of bTokens) {
    const used = matched.get(tok) ?? 0
    if (used > 0) matched.set(tok, used - 1)
    else added.push(tok)
  }
  return { a: aText, b: bText, added, removed, unchanged }
}

export function extractLoras(prompt: string, params: ReadonlyMap<string, string>): Map<string, string> {
  const map = new Map<string, string>()
  for (const m of prompt.matchAll(LORA_TAG)) {
    const name = m[1]!.trim()
    if (name) map.set(name, m[2]!.trim())
  }
  const hashes = params.get("Lora hashes")
  if (hashes) {
    for (const pair of hashes.split(",")) {
      const idx = pair.indexOf(":")
      const name = idx > 0 ? pair.slice(0, idx).trim() : ""
      if (name && !map.has(name)) map.set(name, "loaded")
    }
  }
  return map
}

const diffKind = (a: string | null, b: string | null): DiffKind => (a === null ? "added" : b === null ? "removed" : "changed")

export function diffInfotext(infotextA: string | null | undefined, infotextB: string | null | undefined): LocalCompareDiffResult {
  const aRaw = infotextA?.trim() ?? ""
  const bRaw = infotextB?.trim() ?? ""
  const aParts = aRaw ? splitInfotext(aRaw) : { prompt: "", negative: "", params: [] }
  const bParts = bRaw ? splitInfotext(bRaw) : { prompt: "", negative: "", params: [] }
  const prompt_diff = diffPromptTokens(aParts.prompt, bParts.prompt)
  const negative_diff = diffPromptTokens(aParts.negative, bParts.negative)
  const mapA = new Map<string, string>(aParts.params)
  const mapB = new Map<string, string>(bParts.params)
  const loraA = extractLoras(aParts.prompt, mapA)
  const loraB = extractLoras(bParts.prompt, mapB)
  const lora_diffs: LoraDiff[] = []
  for (const name of new Set([...loraA.keys(), ...loraB.keys()])) {
    const va = loraA.get(name) ?? null
    const vb = loraB.get(name) ?? null
    if (va !== vb) lora_diffs.push({ name, a: va, b: vb, kind: diffKind(va, vb) })
  }

  const allKeys = new Set([...mapA.keys(), ...mapB.keys()])
  allKeys.delete("Lora hashes")
  const core_diffs: FieldDiff[] = []
  const extension_diffs: ExtensionDiff[] = []
  const all_core: { key: string; a: string | null; b: string | null; changed: boolean }[] = []
  const adoptARaw: Record<string, string> = {}
  const adoptBRaw: Record<string, string> = {}

  for (const key of allKeys) {
    const a = mapA.get(key) ?? null
    const b = mapB.get(key) ?? null
    const changed = a !== b
    const group = EXTENSION_GROUPS.find((g) => key.startsWith(`${g} `)) ?? null
    const core = !group && (CORE_PARAM_KEYS.has(key) || !key.includes(" "))
    if (core) all_core.push({ key, a, b, changed })
    if (!changed) continue
    const row = { key, a, b, kind: diffKind(a, b) }
    if (core) core_diffs.push(row)
    else extension_diffs.push({ group: group ?? key.split(" ")[0] ?? "Extension", ...row })
    if (a !== null) adoptARaw[key] = a
    if (b !== null) adoptBRaw[key] = b
  }

  const identical = !prompt_diff.added.length && !prompt_diff.removed.length && !negative_diff.added.length && !negative_diff.removed.length && !core_diffs.length && !lora_diffs.length && !extension_diffs.length
  return {
    infotext_a: aRaw || null, infotext_b: bRaw || null, identical, prompt_diff, negative_diff, core_diffs, lora_diffs, extension_diffs, all_core,
    adopt_a_patch: { core: {}, scripts: {}, raw_params: adoptARaw },
    adopt_b_patch: { core: {}, scripts: {}, raw_params: adoptBRaw },
  }
}

export const totalDiffCount = (diff: CompareDiffResult) =>
  (diff.prompt_diff.added.length || diff.prompt_diff.removed.length ? 1 : 0) +
  (diff.negative_diff.added.length || diff.negative_diff.removed.length ? 1 : 0) +
  diff.core_diffs.length + diff.lora_diffs.length + diff.extension_diffs.length

export async function fetchCompareDiff(a: { id?: string; infotext?: string | null }, b: { id?: string; infotext?: string | null }, signal?: AbortSignal): Promise<CompareDiffResult> {
  try {
    const server = await api.gallery.compare(
      { ...(a.id ? { id_a: a.id } : {}), ...(b.id ? { id_b: b.id } : {}), ...(a.infotext ? { infotext_a: a.infotext } : {}), ...(b.infotext ? { infotext_b: b.infotext } : {}) },
      signal,
    )
    if (server && typeof server === "object" && "prompt_diff" in server && "core_diffs" in server) {
      return { ...server, all_core: server.all_core?.length ? server.all_core : diffInfotext(server.infotext_a ?? a.infotext, server.infotext_b ?? b.infotext).all_core }
    }
  } catch (err) {
    if (signal?.aborted || isAbort(err) || (err instanceof Error && err.name === "AbortError")) throw err
  }
  return diffInfotext(a.infotext, b.infotext)
}

export function patchToEntries(patch: AdoptPatch | undefined): PasteEntry[] {
  if (!patch) return []
  const out: PasteEntry[] = []
  if (patch.core && Object.keys(patch.core).length) out.push({ owner: "core", values: patch.core })
  for (const [owner, values] of Object.entries(patch.scripts ?? {})) if (values && Object.keys(values).length) out.push({ owner, values })
  return out
}

export async function applyCompareDiffToForm(diff: CompareDiffResult, side: "a" | "b", tab: FormTab = "txt2img"): Promise<PasteResult> {
  const target: FormTab = tab === "extras" ? "txt2img" : tab
  const direct = patchToEntries(side === "a" ? diff.adopt_a_patch : diff.adopt_b_patch)
  if (direct.length) return deliver(target, direct, {})

  const chosen = side === "a" ? diff.infotext_a : diff.infotext_b
  const other = side === "a" ? diff.infotext_b : diff.infotext_a
  if (!chosen) return { count: 0, locked: [] }

  const [parsedChosen, parsedOther] = await Promise.all([api.parseInfotext(chosen, target), other ? api.parseInfotext(other, target).catch(() => null) : Promise.resolve(null)])
  const delta = (c: ParamValues | undefined, o: ParamValues | undefined): ParamValues =>
    Object.fromEntries(Object.entries(c ?? {}).filter(([k, v]) => !o || JSON.stringify(o[k]) !== JSON.stringify(v)))
  const entries = patchToEntries({
    core: delta(parsedChosen.core, parsedOther?.core),
    scripts: Object.fromEntries(Object.entries(parsedChosen.scripts ?? {}).map(([owner, v]) => [owner, delta(v, parsedOther?.scripts?.[owner])])),
  })
  return entries.length ? deliver(target, entries, {}) : { count: 0, locked: [] }
}
