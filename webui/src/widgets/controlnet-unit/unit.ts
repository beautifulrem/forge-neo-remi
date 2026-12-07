/** Pure ControlNet unit value rules, catalog/paste store watcher, and OpenPose JSON validator. */
import { isRecord } from "@/lib/persist"
import type { FormState, FormStore } from "@/ui/form-store"
import type { WidgetNode } from "@/ui/schema"

export type UnitValue = {
  enabled: boolean
  type_filter: string
  module: string
  model: string
  weight: number
  guidance_start: number
  guidance_end: number
  processor_res: number
  threshold_a: number
  threshold_b: number
  pixel_perfect: boolean
  control_mode: string
  resize_mode: string
  hr_option: string
  save_detected_map: boolean
  use_preview_as_input: boolean
  image: string | null
  sketch: string | null
  image_fg: string | null
  mask_image: string | null
  mask_image_fg: string | null
  generated_image: string | null
  mask_upload: boolean
  pose: unknown
  upload_independent?: boolean
}

export type SliderSpec = { label?: string; minimum?: number; maximum?: number; step?: number; value?: number; visible: boolean }
export type PreprocessorInfo = { name: string; tags: string[]; resolution: SliderSpec; slider_1: SliderSpec; slider_2: SliderSpec; control_mode: boolean; model: boolean }
export type ControlType = { name: string; modules: string[]; models: string[]; default_module: string; default_model: string }
export type Catalog = { preprocessors: PreprocessorInfo[]; models: string[]; types: ControlType[] }
export type Control = { label: string; info?: string; minimum?: number; maximum?: number; step?: number; default?: number | string; choices?: string[] }
export type UnitProps = { unit: number; img2img: boolean; tabs: string[]; controls: Record<string, Control>; invert_hint: string; catalog: Catalog }

export const PASTE_MARKER = "__paste__"
export const WIDGET = "controlnet-unit"
export const MAX_CANVAS = 4096

export const DEFAULT_UNIT: UnitValue = {
  enabled: false, type_filter: "All", module: "None", model: "None",
  weight: 1, guidance_start: 0, guidance_end: 1, processor_res: -1, threshold_a: -1, threshold_b: -1,
  pixel_perfect: false, control_mode: "Balanced", resize_mode: "Crop and Resize", hr_option: "Both",
  save_detected_map: true, use_preview_as_input: false,
  image: null, sketch: null, image_fg: null, mask_image: null, mask_image_fg: null, generated_image: null,
  mask_upload: false, pose: null,
}

export const defaultUnit = (img2img: boolean): UnitValue => (img2img ? { ...DEFAULT_UNIT, upload_independent: false } : { ...DEFAULT_UNIT })

const IMAGE_KEYS = new Set(["image", "sketch", "image_fg", "mask_image", "mask_image_fg", "generated_image"])
const PREVIEW_INPUTS: readonly (keyof UnitValue)[] = ["pixel_perfect", "module", "image", "sketch", "processor_res", "threshold_a", "threshold_b", "upload_independent"]

export function normalizeUnit(value: unknown, img2img: boolean): UnitValue {
  const unit = defaultUnit(img2img)
  if (!isRecord(value)) return unit
  const target = unit as Record<string, unknown>
  for (const key of Object.keys(target)) {
    if (!(key in value)) continue
    const raw = value[key]
    if (key === "pose") target[key] = raw ?? null
    else if (IMAGE_KEYS.has(key)) target[key] = typeof raw === "string" && raw !== "" ? raw : null
    else if (raw !== null && typeof raw === typeof target[key]) target[key] = raw
  }
  return unit
}

export const isPasted = (value: unknown): value is Record<string, unknown> => isRecord(value) && value[PASTE_MARKER] === true

export function applyEdit(unit: UnitValue, patch: Partial<UnitValue>): UnitValue {
  const next = { ...unit, ...patch }
  const stale = PREVIEW_INPUTS.some((key) => key in patch && !("generated_image" in patch) && patch[key] !== unit[key])
  return stale ? { ...next, generated_image: null, use_preview_as_input: false, pose: null } : next
}

export const preprocessorOf = (catalog: Catalog, name: string) => catalog.preprocessors.find((p) => p.name === name)
export const typeOf = (catalog: Catalog, name: string) => catalog.types.find((t) => t.name === name) ?? catalog.types.find((t) => t.name === "All")

export function modulesFor(unit: UnitValue, catalog: Catalog): string[] {
  const list = typeOf(catalog, unit.type_filter)?.modules ?? catalog.preprocessors.map((p) => p.name)
  return list.includes(unit.module) ? list : [...list, unit.module]
}

export function modelsFor(unit: UnitValue, catalog: Catalog): string[] {
  const list = typeOf(catalog, unit.type_filter)?.models ?? catalog.models
  return list.includes(unit.model) ? list : [...list, unit.model]
}

function sliderValues(p: PreprocessorInfo | undefined): Partial<UnitValue> {
  if (!p) return {}
  return {
    ...(typeof p.resolution.value === "number" ? { processor_res: p.resolution.value } : {}),
    ...(typeof p.slider_1.value === "number" ? { threshold_a: p.slider_1.value } : {}),
    ...(typeof p.slider_2.value === "number" ? { threshold_b: p.slider_2.value } : {}),
  }
}

export const selectModule = (unit: UnitValue, name: string, catalog: Catalog): UnitValue =>
  applyEdit(unit, { module: name, ...sliderValues(preprocessorOf(catalog, name)) })

export function selectType(unit: UnitValue, name: string, catalog: Catalog): UnitValue {
  const type = typeOf(catalog, name)
  if (!type) return applyEdit(unit, { type_filter: name })
  return { ...selectModule({ ...unit, type_filter: name }, type.default_module, catalog), model: type.default_model }
}

export function mergePasted(current: UnitValue, pasted: Record<string, unknown>, catalog?: Catalog | null): UnitValue {
  const fields = normalizeUnit({ ...current, ...pasted }, "upload_independent" in current)
  const patch: Partial<UnitValue> = {}
  for (const key of Object.keys(pasted)) {
    if (key !== PASTE_MARKER && key in fields) (patch as Record<string, unknown>)[key] = (fields as Record<string, unknown>)[key]
  }
  const next = applyEdit(current, patch)
  if (catalog && !(typeOf(catalog, next.type_filter)?.modules ?? []).includes(next.module)) next.type_filter = "All"
  return next
}

export const sliderValue = (value: number, spec: SliderSpec): number => (value < 0 && typeof spec.value === "number" ? spec.value : value)
export const closestEight = (size: number): number => {
  const rest = size % 8
  return rest <= 4 ? Math.round(size - rest) : Math.round(size + (8 - rest))
}
export const ownsImage = (unit: UnitValue, img2img: boolean): boolean => !img2img || unit.upload_independent === true

const watched = new WeakSet<FormStore>()
function unitProps(node: unknown): Partial<UnitProps> | null {
  const widget = node as WidgetNode | undefined
  return widget?.type === "custom" && widget.widget === WIDGET ? ((widget.props ?? {}) as Partial<UnitProps>) : null
}

export function catalogOf(state: FormState, owner: string, props: Partial<UnitProps>): Catalog | undefined {
  return (state.outputs[owner]?.catalog as Catalog | undefined) ?? props.catalog ?? unitProps(state.index.inputs.get(owner)?.get("unit_0"))?.catalog
}

export function watchPastes(store: FormStore): void {
  if (watched.has(store)) return
  watched.add(store)
  store.subscribe((state, prev) => {
    if (state.values === prev.values) return
    const merges: [string, Record<string, unknown>][] = []
    for (const [owner, values] of Object.entries(state.values)) {
      if (!values || values === prev.values[owner]) continue
      const nodes = state.index.inputs.get(owner)
      const merged: Record<string, unknown> = {}
      for (const [name, value] of Object.entries(values)) {
        if (!isPasted(value) || value === prev.values[owner]?.[name]) continue
        const props = unitProps(nodes?.get(name))
        if (!props) continue
        merged[name] = mergePasted(normalizeUnit(prev.values[owner]?.[name], props.img2img === true), value, catalogOf(state, owner, props))
      }
      if (Object.keys(merged).length > 0) merges.push([owner, merged])
    }
    for (const [owner, values] of merges) store.getState().setValues(owner, values)
  })
}

export type PoseProblem = { reason: "json" } | { reason: "empty" } | { reason: "object" } | { reason: "size"; key: string } | { reason: "list"; key: string }
export type ParsedPose = { ok: true; pose: unknown } | { ok: false; problem: PoseProblem }

export const poseText = (pose: unknown): string => (pose === null || pose === undefined ? "" : JSON.stringify(pose, null, 2))

export function parsePose(text: string): ParsedPose {
  let pose: unknown
  try {
    pose = JSON.parse(text)
  } catch {
    return { ok: false, problem: { reason: "json" } }
  }
  if (Array.isArray(pose) && pose.length === 0) return { ok: false, problem: { reason: "empty" } }
  const first = Array.isArray(pose) ? pose[0] : pose
  if (typeof first !== "object" || first === null || Array.isArray(first)) return { ok: false, problem: { reason: "object" } }
  const record = first as Record<string, unknown>
  for (const key of ["canvas_width", "canvas_height"]) {
    const size = record[key]
    if (typeof size !== "number" || !Number.isFinite(size) || size < 1 || size > MAX_CANVAS) return { ok: false, problem: { reason: "size", key } }
  }
  for (const key of ["people", "animals"]) {
    if (record[key] !== undefined && !Array.isArray(record[key])) return { ok: false, problem: { reason: "list", key } }
  }
  return { ok: true, pose }
}
