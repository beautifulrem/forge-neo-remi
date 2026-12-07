/** `region-boxes`: interactive Regional Conditioning boxes over the image aspect preview. */
import { type KeyboardEvent, type PointerEvent, useRef, useState } from "react"
import { useTranslation } from "react-i18next"
import { Button } from "@/components/ui/button"
import { Checkbox } from "@/components/ui/checkbox"
import { cn } from "@/lib/utils"
import { runChangeEffects } from "@/ui/actions"
import { useForm, useFormState, useOwner } from "@/ui/hooks"
import type { WidgetProps } from "@/ui/widgets"
import { registerWidgetCatalogs } from "../_lib/i18n"
import { type Box, dragBox, type Handle, isArrowKey, LAYOUTS, nudgeBox, snapTargets } from "./geometry"

const NS = registerWidgetCatalogs("region-boxes", import.meta.glob("./locales/*.json", { eager: true, import: "default" }))
const COLORS = [
  { box: "border-chart-2 bg-chart-2/20", swatch: "bg-chart-2" },
  { box: "border-chart-3 bg-chart-3/20", swatch: "bg-chart-3" },
  { box: "border-chart-4 bg-chart-4/20", swatch: "bg-chart-4" },
  { box: "border-chart-5 bg-chart-5/20", swatch: "bg-chart-5" },
]
const BOX_FIELDS = ["x", "y", "width", "height"] as const
const HANDLES: Handle[] = ["n", "s", "e", "w", "nw", "ne", "sw", "se"]
const PREVIEW_REM = 18
const SNAP_THRESHOLD = 0.015
const KEYSHORTCUTS = ["", "Shift+", "Alt+", "Alt+Shift+"].flatMap((m) => ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].map((k) => m + k)).join(" ")
const HANDLE_BASE = "absolute z-20 touch-none"
const CORNER = `${HANDLE_BASE} size-2.5 rounded-[2px] border border-background bg-foreground`
const HANDLE_CLASS: Record<Handle, string> = {
  move: "",
  nw: `${CORNER} -top-0.5 -left-0.5 cursor-nwse-resize`,
  ne: `${CORNER} -top-0.5 -right-0.5 cursor-nesw-resize`,
  sw: `${CORNER} -bottom-0.5 -left-0.5 cursor-nesw-resize`,
  se: `${CORNER} -right-0.5 -bottom-0.5 cursor-nwse-resize`,
  n: `${HANDLE_BASE} inset-x-2 top-0 h-1.5 cursor-ns-resize`,
  s: `${HANDLE_BASE} inset-x-2 bottom-0 h-1.5 cursor-ns-resize`,
  e: `${HANDLE_BASE} inset-y-2 right-0 w-1.5 cursor-ew-resize`,
  w: `${HANDLE_BASE} inset-y-2 left-0 w-1.5 cursor-ew-resize`,
}

type Region = { prefix: string; number: number; active: boolean; prompt: string; strength: number; box: Box }
type Drag = { index: number; handle: Handle; pointer: number; startX: number; startY: number; start: Box; rect: DOMRect; changed: boolean }

const num = (v: unknown, fb: number) => (typeof v === "number" && Number.isFinite(v) ? v : fb)
const percent = (v: number) => `${(Math.max(0, Math.min(v, 1)) * 100).toFixed(3)}%`
const fixed = (v: number) => v.toFixed(2)

export default function RegionBoxes({ props, disabled, id, label }: WidgetProps<null, { regions?: string[] }>) {
  const { t: tw } = useTranslation(NS)
  const { store, formId } = useForm()
  const owner = useOwner()
  const values = useFormState((s) => s.values[owner])
  const imageWidth = num(useFormState((s) => s.values.core?.width), 1024)
  const imageHeight = num(useFormState((s) => s.values.core?.height), 1024)
  const step = useFormState((s) => {
    const node = s.index.inputs.get(owner)?.get(`${props.regions?.[0]}_x`)
    return node && "step" in node && typeof node.step === "number" ? node.step : 0.01
  })
  const [selected, setSelected] = useState(0)
  const drag = useRef<Drag | null>(null)
  const canvas = useRef<HTMLDivElement>(null)

  const regions: Region[] = (props.regions ?? []).map((prefix, i) => ({
    prefix,
    number: i + 1,
    active: Boolean(values?.[`${prefix}_active`]),
    prompt: typeof values?.[`${prefix}_prompt`] === "string" ? (values[`${prefix}_prompt`] as string) : "",
    strength: num(values?.[`${prefix}_strength`], 1),
    box: { x: num(values?.[`${prefix}_x`], 0), y: num(values?.[`${prefix}_y`], 0), width: num(values?.[`${prefix}_width`], 0), height: num(values?.[`${prefix}_height`], 0) },
  }))
  const current = regions[selected] ? selected : 0
  const names = (prefix: string, fields: readonly string[]) => fields.map((f) => `${prefix}_${f}`)
  const effects = (changed: string[]) => runChangeEffects({ store, tab: formId }, owner, changed)
  const writeBox = (prefix: string, box: Box) => store.getState().setValues(owner, Object.fromEntries(BOX_FIELDS.map((f) => [`${prefix}_${f}`, box[f]])))

  const setActive = (region: Region, active: boolean) => {
    const name = `${region.prefix}_active`
    if (store.getState().setValues(owner, { [name]: active }).length === 0) effects([name])
  }

  const applyLayout = (boxes: readonly Box[]) => {
    const changed: Record<string, unknown> = {}
    regions.forEach((r, i) => {
      const box = boxes[i]
      changed[`${r.prefix}_active`] = box !== undefined
      if (box) for (const f of BOX_FIELDS) changed[`${r.prefix}_${f}`] = box[f]
    })
    store.getState().setValues(owner, changed)
    effects(Object.keys(changed))
  }

  const begin = (e: PointerEvent<HTMLElement>, index: number, handle: Handle) => {
    if (disabled || e.button !== 0 || !canvas.current) return
    e.preventDefault()
    e.stopPropagation()
    setSelected(index)
    const r = regions[index]
    if (!r) return
    e.currentTarget.setPointerCapture?.(e.pointerId)
    drag.current = { index, handle, pointer: e.pointerId, startX: e.clientX, startY: e.clientY, start: r.box, rect: canvas.current.getBoundingClientRect(), changed: false }
    ;(e.currentTarget.closest("[data-region]") as HTMLElement | null)?.focus({ preventScroll: true })
  }

  const end = (e: PointerEvent<HTMLElement>) => {
    const s = drag.current
    if (!s || s.pointer !== e.pointerId) return
    drag.current = null
    const r = regions[s.index]
    if (s.changed && r) effects(names(r.prefix, BOX_FIELDS))
  }

  const move = (e: PointerEvent<HTMLElement>) => {
    const s = drag.current
    if (!s || s.pointer !== e.pointerId) return
    if ((e.buttons & 1) === 0) return end(e)
    if (s.rect.width <= 0 || s.rect.height <= 0) return
    const r = regions[s.index]
    if (!r) return
    const others = regions.filter((o, i) => i !== s.index && o.active).map((o) => o.box)
    s.changed = true
    writeBox(r.prefix, dragBox(s.start, s.handle, (e.clientX - s.startX) / s.rect.width, (e.clientY - s.startY) / s.rect.height, { step, snaps: snapTargets(others), threshold: e.shiftKey ? 0 : SNAP_THRESHOLD }))
  }

  const onKeyDown = (e: KeyboardEvent<HTMLElement>, index: number) => {
    const r = regions[index]
    if (disabled || !r || !isArrowKey(e.key)) return
    e.preventDefault()
    writeBox(r.prefix, nudgeBox(r.box, e.key, (e.altKey ? 10 : 1) * step, e.shiftKey, step))
    effects(names(r.prefix, BOX_FIELDS))
  }

  const keysId = `${id}-keys`

  return (
    <div className="flex flex-col gap-2">
      <div role="toolbar" aria-label={tw("Region layouts")} className="flex flex-wrap gap-1">
        {LAYOUTS.filter((l) => l.boxes.length <= regions.length).map((l) => (
          <Button key={l.label} variant="outline" size="xs" disabled={disabled} onClick={() => applyLayout(l.boxes)}>{tw(l.label)}</Button>
        ))}
      </div>
      <div className="flex justify-center">
        <div
          ref={canvas}
          id={id}
          role="group"
          aria-label={label || tw("Regions")}
          aria-disabled={disabled || undefined}
          data-testid="region-canvas"
          className={cn("relative touch-none overflow-hidden rounded-md border bg-canvas select-none", disabled && "opacity-60")}
          style={{
            aspectRatio: `${imageWidth} / ${imageHeight}`,
            width: `min(100%, ${(PREVIEW_REM * (imageWidth / imageHeight)).toFixed(3)}rem)`,
            backgroundImage: "linear-gradient(to right, var(--border) 1px, transparent 1px), linear-gradient(to bottom, var(--border) 1px, transparent 1px)",
            backgroundSize: "25% 25%",
          }}
        >
          <span id={keysId} className="sr-only">{tw("Arrow keys move the region, Shift+arrow keys resize it, Alt moves in steps of ten.")}</span>
          {regions.map((r, i) => {
            const color = COLORS[i % COLORS.length]!
            const isSelected = i === current
            const unused = !r.prompt.trim() || r.strength <= 0 || r.box.width <= 0 || r.box.height <= 0
            return (
              <div
                key={r.prefix}
                data-region={r.number}
                tabIndex={r.active && !disabled ? 0 : -1}
                role="group"
                aria-roledescription={tw("region")}
                aria-label={tw("Region {{number}}: x {{x}}, y {{y}}, width {{width}}, height {{height}}", { number: r.number, x: fixed(r.box.x), y: fixed(r.box.y), width: fixed(r.box.width), height: fixed(r.box.height) })}
                aria-describedby={keysId}
                aria-keyshortcuts={KEYSHORTCUTS}
                aria-hidden={r.active ? undefined : true}
                className={cn(
                  "absolute flex min-h-0 min-w-0 flex-col items-start gap-0.5 overflow-hidden rounded-sm border-2 p-1 text-[0.625rem] leading-tight outline-none",
                  color.box,
                  r.active ? "z-1 cursor-move focus-visible:ring-3 focus-visible:ring-focus-ring" : "pointer-events-none z-0 border-dashed opacity-35",
                  r.active && unused && "border-dashed",
                  isSelected && r.active && "z-10 ring-3 ring-primary/30",
                )}
                style={{ left: percent(r.box.x), top: percent(r.box.y), width: percent(Math.min(r.box.width, 1 - r.box.x)), height: percent(Math.min(r.box.height, 1 - r.box.y)) }}
                onPointerDown={(e) => begin(e, i, "move")}
                onPointerMove={move}
                onPointerUp={end}
                onPointerCancel={end}
                onLostPointerCapture={end}
                onFocus={() => setSelected(i)}
                onKeyDown={(e) => onKeyDown(e, i)}
              >
                <span className="inline-flex items-center gap-1 rounded-sm bg-popover px-1 font-semibold text-popover-foreground tabular">
                  <span aria-hidden className={cn("size-1.5 rounded-full", color.swatch)} />
                  {r.number}
                </span>
                <span title={r.prompt.trim() || undefined} className={cn("line-clamp-3 break-words text-foreground", !r.prompt.trim() && "pe-[0.2em] text-muted-foreground italic")}>
                  {r.prompt.trim() || tw("Empty prompt: not used")}
                </span>
                {r.active && isSelected && !disabled
                  ? HANDLES.map((h) => <span key={h} aria-hidden data-handle={h} className={HANDLE_CLASS[h]} onPointerDown={(e) => begin(e, i, h)} />)
                  : null}
              </div>
            )
          })}
        </div>
      </div>
      <ul className="flex flex-wrap gap-x-3 gap-y-1" aria-label={tw("Regions")}>
        {regions.map((r, i) => (
          <li key={r.prefix} className="flex items-center gap-1.5 text-xs">
            <Checkbox checked={r.active} disabled={disabled} onCheckedChange={(c) => setActive(r, c === true)} aria-label={tw("Region {{number}} active", { number: r.number })} />
            <span aria-hidden className={cn("size-2.5 rounded-sm", COLORS[i % COLORS.length]!.swatch)} />
            <button
              type="button"
              className={cn("rounded-sm px-1 tabular hover:bg-accent", i === current && "font-semibold")}
              disabled={disabled || !r.active}
              onClick={() => { setSelected(i); canvas.current?.querySelector<HTMLElement>(`[data-region="${r.number}"]`)?.focus() }}
            >
              {tw("Region {{number}}", { number: r.number })}
            </button>
          </li>
        ))}
      </ul>
    </div>
  )
}
