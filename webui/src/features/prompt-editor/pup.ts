/** Multimodal Prompt Upsampler (PUP) client and form-context helpers. */
import { api } from "@/api/endpoints"
import type { PromptUpsampled, PromptUpsampleRequest } from "@/api/types"
import { reducedRatio } from "@/lib/aspect-ratio"
import type { FormState } from "@/ui/form-store"

export const PUP_FAMILIES = ["auto", "flux3", "qwen21", "moss", "fibo", "zimage", "ernie", "anima"] as const
export type PupFamily = (typeof PUP_FAMILIES)[number]
export const PUP_FAMILY_LABELS: Record<Exclude<PupFamily, "auto">, string> = {
  flux3: "FLUX.3", qwen21: "Qwen-2.1", moss: "MOSS", fibo: "Fibo 2.0", zimage: "Z-Image", ernie: "ERNIE", anima: "Anima",
}

export const PUP_MODES = ["auto", "t2i", "t2i_bbox", "i2i", "i2i_bbox", "vgl_json"] as const
export type PupMode = (typeof PUP_MODES)[number]
export const PUP_MODE_LABELS: Record<PupMode, string> = {
  auto: "Auto", t2i: "Text to image", t2i_bbox: "Layout (BBox)", i2i: "Reference edit", i2i_bbox: "Reference + BBox", vgl_json: "VGL JSON",
}

export type PupRequest = PromptUpsampleRequest
export type PupResponse = PromptUpsampled

const FAMILY_RULES: readonly [Exclude<PupFamily, "auto">, RegExp][] = [
  ["flux3", /flux[.\-_]?3/],
  ["qwen21", /qwen(?:21|[-_]image[-_]2\.1)/],
  ["moss", /moss|kromoss/],
  ["fibo", /fibo/],
  ["zimage", /^zit$|z[-_]?image/],
  ["ernie", /ernie/],
  ["anima", /anima/],
]

export function detectPupFamily(preset?: string | null, checkpoint?: string | null, capabilityFamily?: string | null): PupFamily {
  for (const raw of [capabilityFamily, preset, checkpoint]) {
    if (typeof raw !== "string" || !raw.trim()) continue
    const s = raw.toLowerCase()
    const match = FAMILY_RULES.find(([, re]) => re.test(s))
    if (match) return match[0]
  }
  return "auto"
}

export function formatAspectRatio(width: unknown, height: unknown): string | null {
  const w = Number(width)
  const h = Number(height)
  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) return null
  const [rw, rh] = reducedRatio(w, h)
  return rw <= 21 && rh <= 21 ? `${rw}:${rh}` : `${Math.round(w)}x${Math.round(h)}`
}

export function collectFormReferenceIds(state: Pick<FormState, "values" | "index">): string[] {
  const out = new Set<string>()
  const push = (id: unknown) => { if (typeof id === "string" && id.trim()) out.add(id) }
  push(state.values.core?.init_img)
  for (const [owner, nodes] of state.index.inputs) {
    const vals = state.values[owner]
    if (!vals) continue
    for (const [name, node] of nodes) {
      if (node.type === "image_list" && Array.isArray(vals[name])) for (const id of vals[name]) push(id)
    }
  }
  return [...out]
}

export const upsamplePromptRequest = (body: PupRequest, signal?: AbortSignal): Promise<PupResponse> => api.promptTools.upsample(body, signal)
