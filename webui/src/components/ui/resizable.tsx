/** Horizontal resizable panels with drag, keyboard, collapsible panes, and persisted layouts. */
import * as React from "react"
import { cn } from "cn"
import { startPointerDrag } from "@/lib/pointer-drag"

type Size = number | string
export type Layout = Record<string, number>
type PanelSize = { asPercentage: number; inPixels: number }

export type PanelImperativeHandle = {
  collapse: () => void
  expand: () => void
  isCollapsed: () => boolean
  getSize: () => PanelSize
  resize: (size: Size) => void
}

type PanelSpec = {
  id: string
  defaultSize?: Size
  minSize?: Size
  maxSize?: Size
  collapsible: boolean
  collapsedSize: Size
  preservePixels: boolean
  onResize?: (size: PanelSize, id: string) => void
}

type GroupApi = {
  layout: Layout | null
  register: (panel: PanelSpec) => () => void
  panelHandle: (id: string) => PanelImperativeHandle
  separatorProps: (el: HTMLElement | null) => { controls: string; now: number; min: number; max: number } | null
  startDrag: (el: HTMLElement, event: React.PointerEvent) => void
  keyResize: (el: HTMLElement, event: React.KeyboardEvent) => void
  resetSeparator: (el: HTMLElement) => void
  version: number
}

const GroupCtx = React.createContext<GroupApi | null>(null)
const round = (v: number) => Math.round(v * 1000) / 1000
const pct = (size: Size | undefined, axis: number, fallback: number) =>
  size === undefined ? fallback : typeof size === "number" ? (axis > 0 ? (size / axis) * 100 : fallback) : Number.isFinite(Number.parseFloat(size)) ? Number.parseFloat(size) : fallback

const bounds = (p: PanelSpec, axis: number) => {
  const min = Math.min(100, pct(p.minSize, axis, 0))
  return { min, max: Math.max(min, pct(p.maxSize, axis, 100)), collapsed: pct(p.collapsedSize, axis, 0), collapsible: p.collapsible }
}
const isCollapsed = (size: number, b: ReturnType<typeof bounds>) => b.collapsible && Math.abs(size - b.collapsed) < 0.01
const clamp = (size: number, b: ReturnType<typeof bounds>) =>
  b.collapsible && size < b.min ? (size < (b.min + b.collapsed) / 2 ? b.collapsed : b.min) : Math.min(b.max, Math.max(b.min, size))

function validate(sizes: number[], panels: PanelSpec[], axis: number): number[] {
  const all = panels.map((p) => bounds(p, axis))
  const next = sizes.map((s, i) => (isCollapsed(s, all[i]!) ? all[i]!.collapsed : clamp(s, all[i]!)))
  let diff = 100 - next.reduce((a, b) => a + b, 0)
  const order = panels.map((p, i) => [i, p.defaultSize === undefined && !p.preservePixels ? 1 : 0] as const).sort((a, b) => b[1] - a[1])
  for (const [i] of order) {
    if (Math.abs(diff) < 0.001) break
    const b = all[i]!
    if (isCollapsed(next[i]!, b) && b.collapsed < b.min) continue
    const target = Math.min(b.max, Math.max(b.min, next[i]! + diff))
    diff -= target - next[i]!
    next[i] = target
  }
  return next.map(round)
}

function moveBoundary(start: number[], index: number, delta: number, panels: PanelSpec[], axis: number): number[] {
  const [a, b] = [bounds(panels[index]!, axis), bounds(panels[index + 1]!, axis)]
  const total = start[index]! + start[index + 1]!
  let first = clamp(start[index]! + delta, a)
  let second = total - first
  const clampedB = clamp(second, b)
  if (clampedB !== second) {
    second = clampedB
    first = total - second
    if (clamp(first, a) !== first) return start
  }
  const next = [...start]
  next[index] = round(first)
  next[index + 1] = round(second)
  return next
}

type GroupProps = Omit<React.ComponentProps<"div">, "dir"> & {
  orientation?: "horizontal"
  defaultLayout?: Layout
  onLayoutChanged?: (layout: Layout) => void
}

function ResizablePanelGroup({ orientation: _orientation = "horizontal", defaultLayout, onLayoutChanged, className, children, style, ...props }: GroupProps) {
  const el = React.useRef<HTMLDivElement | null>(null)
  const panels = React.useRef(new Map<string, PanelSpec>())
  const [order, setOrder] = React.useState<string[]>([])
  const [axis, setAxis] = React.useState(0)
  const [layout, setLayout] = React.useState<Layout | null>(null)
  const layoutRef = React.useRef<Layout | null>(null)
  const expanded = React.useRef(new Map<string, number>())
  const initialRef = React.useRef(defaultLayout)
  const changedRef = React.useRef(onLayoutChanged)
  React.useLayoutEffect(() => {
    layoutRef.current = layout
    changedRef.current = onLayoutChanged
  })
  const [version, setVersion] = React.useState(0)

  const ordered = () => order.map((id) => panels.current.get(id)).filter((p): p is PanelSpec => Boolean(p))
  const sizesOf = (cur: Layout) => ordered().map((p) => cur[p.id] ?? 0)
  const toLayout = (sizes: number[]) => Object.fromEntries(ordered().map((p, i) => [p.id, sizes[i]!]))
  const commit = (next: Layout) => { setLayout(next); changedRef.current?.(next) }

  const register = React.useCallback((panel: PanelSpec) => {
    panels.current.set(panel.id, panel)
    setVersion((v) => v + 1)
    return () => { panels.current.delete(panel.id); setVersion((v) => v + 1) }
  }, [])

  React.useLayoutEffect(() => {
    const group = el.current
    if (!group) return
    const ids = [...group.querySelectorAll<HTMLElement>(":scope > [data-panel]")].map((p) => p.id)
    setOrder((cur) => (cur.join("\n") === ids.join("\n") ? cur : ids))
  }, [version])

  React.useLayoutEffect(() => {
    const group = el.current
    if (!group) return
    const measure = () => setAxis(group.offsetWidth)
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(group)
    return () => observer.disconnect()
  }, [])

  const prevAxis = React.useRef(0)
  React.useLayoutEffect(() => {
    const list = ordered()
    if (!list.length || list.length !== order.length) return
    const cur = layoutRef.current
    let sizes: number[]
    if (cur && list.every((p) => p.id in cur)) {
      sizes = sizesOf(cur)
      if (prevAxis.current > 0 && axis > 0 && prevAxis.current !== axis) {
        sizes = sizes.map((s, i) => (list[i]!.preservePixels ? (s * prevAxis.current) / axis : s))
      }
    } else {
      const kept = initialRef.current
      if (kept && list.every((p) => typeof kept[p.id] === "number") && Object.keys(kept).length === list.length) {
        sizes = list.map((p) => kept[p.id]!)
      } else {
        const given = list.map((p) => (p.defaultSize === undefined ? null : pct(p.defaultSize, axis, 0)))
        const open = given.filter((s) => s === null).length
        const rest = 100 - given.reduce<number>((sum, s) => sum + (s ?? 0), 0)
        sizes = given.map((s) => s ?? (open ? rest / open : 0))
      }
    }
    prevAxis.current = axis
    const next = toLayout(axis > 0 ? validate(sizes, list, axis) : sizes.map(round))
    if (!cur || Object.keys(next).some((id) => next[id] !== cur[id]) || Object.keys(cur).length !== list.length) setLayout(next)
    // oxlint-disable-next-line react/exhaustive-deps -- recompute when panels or axis length change
  }, [order, axis, version])

  const reported = React.useRef(new Map<string, string>())
  React.useEffect(() => {
    if (!layout || axis <= 0) return
    for (const p of ordered()) {
      const asPercentage = layout[p.id] ?? 0
      const size = { asPercentage, inPixels: round((asPercentage / 100) * axis) }
      const key = `${asPercentage}:${size.inPixels}`
      if (reported.current.get(p.id) !== key) { reported.current.set(p.id, key); p.onResize?.(size, p.id) }
    }
  })

  const sepIndex = (sep: HTMLElement) => {
    let i = -1
    for (const child of el.current?.children ?? []) {
      if (child === sep) return i
      if ((child as HTMLElement).dataset.panel !== undefined) i += 1
    }
    return -1
  }

  const applyDelta = (index: number, delta: number) => {
    const cur = layoutRef.current
    if (!cur || index < 0 || index + 1 >= order.length) return
    const sizes = sizesOf(cur)
    const next = moveBoundary(sizes, index, delta, ordered(), axis)
    if (next.some((s, i) => s !== sizes[i])) commit(toLayout(next))
  }

  const panelHandle = (id: string): PanelImperativeHandle => {
    const idx = () => order.indexOf(id)
    const bOf = () => bounds(panels.current.get(id)!, axis)
    const setSize = (i: number, target: number) => {
      const cur = layoutRef.current
      const other = i + 1 < order.length ? i + 1 : i - 1
      if (!cur || i < 0 || other < 0) return
      const sizes = sizesOf(cur)
      const first = Math.min(i, other)
      commit(toLayout(moveBoundary(sizes, first, i === first ? target - sizes[i]! : sizes[i]! - target, ordered(), axis)))
    }
    return {
      collapse() {
        const cur = layoutRef.current, b = bOf()
        if (!cur || !b.collapsible || isCollapsed(cur[id] ?? 0, b)) return
        expanded.current.set(id, cur[id] ?? b.min)
        setSize(idx(), b.collapsed)
      },
      expand() {
        const cur = layoutRef.current, b = bOf()
        if (!cur || !isCollapsed(cur[id] ?? 0, b)) return
        setSize(idx(), expanded.current.get(id) ?? Math.max(b.min, pct(panels.current.get(id)!.defaultSize, axis, b.min)))
      },
      isCollapsed: () => Boolean(layoutRef.current) && isCollapsed(layoutRef.current![id] ?? 0, bOf()),
      getSize: () => { const asPercentage = layoutRef.current?.[id] ?? 0; return { asPercentage, inPixels: round((asPercentage / 100) * axis) } },
      resize: (size) => setSize(idx(), pct(size, axis, 0)),
    }
  }

  const separatorProps = (sep: HTMLElement | null) => {
    if (!sep || !layout) return null
    const i = sepIndex(sep), p = ordered()[i]
    if (!p || i + 1 >= order.length) return null
    const b = bounds(p, axis)
    return { controls: p.id, now: Math.round(layout[p.id] ?? 0), min: Math.round(b.collapsible ? b.collapsed : b.min), max: Math.round(b.max) }
  }

  const startDrag = (sep: HTMLElement, event: React.PointerEvent) => {
    const cur = layoutRef.current, i = sepIndex(sep)
    if (!cur || i < 0 || i + 1 >= order.length || axis <= 0) return
    event.preventDefault()
    sep.focus({ preventScroll: true })
    const start = sizesOf(cur), origin = event.clientX, list = ordered()
    sep.dataset.separator = "active"
    let last = cur
    startPointerDrag(sep, event.pointerId, {
      cursor: "col-resize",
      onMove: (e) => { last = toLayout(moveBoundary(start, i, ((e.clientX - origin) / axis) * 100, list, axis)); setLayout(last) },
      onEnd: () => { sep.dataset.separator = "inactive"; changedRef.current?.(last) },
    })
  }

  const keyResize = (sep: HTMLElement, event: React.KeyboardEvent) => {
    const cur = layoutRef.current, i = sepIndex(sep)
    if (!cur || i < 0 || i + 1 >= order.length) return
    if (event.key === "F6") {
      event.preventDefault()
      const seps = [...(el.current?.querySelectorAll<HTMLElement>(":scope > [role=separator]") ?? [])]
      const at = seps.indexOf(sep)
      seps[(at + (event.shiftKey ? -1 : 1) + seps.length) % seps.length]?.focus({ preventScroll: true })
      return
    }
    const keyDeltas: Record<string, number> = { ArrowRight: 5, ArrowLeft: -5, End: 100, Home: -100 }
    let delta: number | null = keyDeltas[event.key] ?? null
    if (event.key === "Enter") {
      const p = ordered()[i]!, b = bounds(p, axis), curVal = sizesOf(cur)[i]!
      if (b.collapsible) {
        if (isCollapsed(curVal, b)) delta = (expanded.current.get(p.id) ?? b.min) - curVal
        else { expanded.current.set(p.id, curVal); delta = b.collapsed - curVal }
      }
    }
    if (delta !== null) { event.preventDefault(); applyDelta(i, delta) }
  }

  const resetSeparator = (sep: HTMLElement) => {
    const cur = layoutRef.current, i = sepIndex(sep), p = ordered()[i]
    if (cur && p && p.defaultSize !== undefined) applyDelta(i, pct(p.defaultSize, axis, cur[p.id] ?? 0) - (cur[p.id] ?? 0))
  }

  return (
    <GroupCtx value={{ layout, register, panelHandle, separatorProps, startDrag, keyResize, resetSeparator, version: version + (layout ? 1 : 0) }}>
      <div ref={el} data-slot="resizable-panel-group" data-group="" data-orientation="horizontal" className={cn("flex h-full w-full", className)} style={{ ...style, flexDirection: "row", overflow: "hidden" }} {...props}>
        {children}
      </div>
    </GroupCtx>
  )
}

type PanelProps = Omit<React.ComponentProps<"div">, "id"> & {
  id: string
  defaultSize?: Size
  minSize?: Size
  maxSize?: Size
  collapsible?: boolean
  collapsedSize?: Size
  groupResizeBehavior?: "preserve-relative-size" | "preserve-pixel-size"
  onResize?: (size: PanelSize, id: string) => void
  panelRef?: React.Ref<PanelImperativeHandle | null>
}

function ResizablePanel({ id, defaultSize, minSize, maxSize, collapsible = false, collapsedSize = 0, groupResizeBehavior, onResize, panelRef, style, children, ...props }: PanelProps) {
  const group = React.useContext(GroupCtx)
  if (!group) throw new Error("<ResizablePanel> must be inside <ResizablePanelGroup>")
  const resized = React.useRef(onResize)
  React.useLayoutEffect(() => { resized.current = onResize })
  const { register } = group
  React.useLayoutEffect(
    () => register({ id, defaultSize, minSize, maxSize, collapsible, collapsedSize, preservePixels: groupResizeBehavior === "preserve-pixel-size", onResize: (s, pid) => resized.current?.(s, pid) }),
    [register, id, defaultSize, minSize, maxSize, collapsible, collapsedSize, groupResizeBehavior],
  )
  React.useImperativeHandle(panelRef, () => group.panelHandle(id))
  const size = group.layout?.[id] ?? (typeof defaultSize === "string" ? Number.parseFloat(defaultSize) : 1)
  const hidden = size < 0.01
  const el = React.useRef<HTMLDivElement>(null)
  React.useLayoutEffect(() => {
    const panel = el.current
    if (!hidden || !panel?.contains(document.activeElement)) return
    const sep = [panel.nextElementSibling, panel.previousElementSibling].find((n) => n instanceof HTMLElement && n.getAttribute("role") === "separator")
    if (sep instanceof HTMLElement) sep.focus()
  }, [hidden])
  return (
    <div ref={el} id={id} data-slot="resizable-panel" data-panel="" inert={hidden || undefined} style={{ ...style, flexBasis: 0, flexGrow: size, flexShrink: 1, overflow: "hidden" }} {...props}>
      {children}
    </div>
  )
}

function ResizableHandle({ withHandle, className, onPointerDown, onKeyDown, onDoubleClick, ...props }: React.ComponentProps<"div"> & { withHandle?: boolean }) {
  const group = React.useContext(GroupCtx)
  if (!group) throw new Error("<ResizableHandle> must be inside <ResizablePanelGroup>")
  const [el, setEl] = React.useState<HTMLDivElement | null>(null)
  const state = group.separatorProps(el)
  return (
    <div
      ref={setEl}
      role="separator"
      tabIndex={0}
      aria-orientation="vertical"
      aria-controls={state?.controls}
      aria-valuenow={state?.now}
      aria-valuemin={state?.min}
      aria-valuemax={state?.max}
      data-slot="resizable-handle"
      data-separator="inactive"
      className={cn(
        "relative flex w-px shrink-0 cursor-col-resize touch-none items-center justify-center bg-border ring-offset-background select-none after:absolute after:inset-y-0 after:left-1/2 after:w-1 after:-translate-x-1/2 focus-visible:ring-3 focus-visible:ring-focus-ring focus-visible:outline-hidden",
        className,
      )}
      onPointerDown={(e) => { onPointerDown?.(e); if (!e.defaultPrevented && e.button === 0) group.startDrag(e.currentTarget, e) }}
      onKeyDown={(e) => { onKeyDown?.(e); if (!e.defaultPrevented) group.keyResize(e.currentTarget, e) }}
      onDoubleClick={(e) => { onDoubleClick?.(e); if (!e.defaultPrevented) group.resetSeparator(e.currentTarget) }}
      {...props}
    >
      {withHandle && <div className="z-10 flex h-6 w-1 shrink-0 rounded-lg bg-border" />}
    </div>
  )
}

const usePanelRef = () => React.useRef<PanelImperativeHandle | null>(null)
const layoutStorageKey = (id: string, panelIds: readonly string[]) => `react-resizable-panels:${[id, ...panelIds].join(":")}`

function useDefaultLayout({ id, panelIds, storage }: { id: string; panelIds: string[]; storage?: Pick<Storage, "getItem" | "setItem"> }) {
  const key = layoutStorageKey(id, panelIds)
  const store = storage ?? (() => { try { return typeof localStorage === "undefined" ? undefined : localStorage } catch { return undefined } })()
  const defaultLayout = React.useMemo(() => {
    try {
      const saved = JSON.parse(store?.getItem(key) ?? "null") as unknown
      if (saved && typeof saved === "object" && Object.values(saved).every((v) => typeof v === "number")) return saved as Layout
    } catch { /* ignore damaged storage */ }
    return undefined
  }, [store, key])
  const onLayoutChanged = React.useCallback((l: Layout) => { try { store?.setItem(key, JSON.stringify(l)) } catch { /* ignore */ } }, [store, key])
  return { defaultLayout, onLayoutChanged }
}

export { layoutStorageKey, ResizableHandle, ResizablePanel, ResizablePanelGroup, useDefaultLayout, usePanelRef }
