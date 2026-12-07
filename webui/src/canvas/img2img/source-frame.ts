/** Source card layout, mode grid styles, and schema source pruning shared by SourcePanel and SourceFrame. */
import type { CSSProperties } from "react"
import { cn } from "@/lib/utils"
import { evaluate } from "@/ui/conditions"
import { useFormState } from "@/ui/hooks"
import { childrenOf, isInput, type Node, type TabNode, type TabsNode } from "@/ui/schema"
import type { EditorBinding } from "../core/modes"

const MODE_PARAM = "mode"

export const MODE_TEXT: Record<string, { label: string; description: string }> = {
  img2img: { label: "img2img", description: "Redraws the whole image." },
  Sketch: { label: "Sketch", description: "Paint colours over the image; the result is redrawn." },
  Inpaint: { label: "Inpaint", description: "Paint a mask; only the masked area is redrawn." },
  "Inpaint sketch": { label: "Inpaint sketch", description: "Paint colours; the painted area is redrawn with them." },
  "Inpaint upload": { label: "Inpaint upload", description: "Upload a mask image; its white (or opaque) areas are redrawn." },
  Batch: { label: "Batch", description: "Processes many images with the same settings." },
}

export const MODE_PICKER = "@container flex flex-col gap-2"
export const MODE_HINT = "px-0.5 text-xs text-muted-foreground"
export const IMAGE_LINES = "flex flex-col gap-1"
export const IMAGE_LINE = "flex items-center gap-2.5 rounded-lg border border-transparent p-1 transition-colors"
export const IMAGE_THUMB = "grid size-12 shrink-0 place-items-center overflow-hidden rounded-md border"
export const IMAGE_LABEL = "truncate text-sm font-medium"
export const IMAGE_TEXT = "line-clamp-2 text-xs break-words tabular-nums"
export const PAINT_HINT = "flex items-center gap-1.5 px-1 text-xs"

export function pruneSource(nodes: readonly Node[], handled: ReadonlySet<string>, modeParam: string, found: { tabs: TabsNode | null }): Node[] {
  const out: Node[] = []
  for (const node of nodes) {
    if (isInput(node)) {
      if (!handled.has(node.name) && !node.hidden && node.name !== modeParam) out.push(node)
      continue
    }
    if (node.type === "tabs" && node.bind === modeParam) {
      found.tabs = node
      continue
    }
    if (node.type === "slot" || !("children" in node) || node.type === "tab" || node.type === "tabs" || node.type === "section") {
      out.push(node)
      continue
    }
    const children = pruneSource(childrenOf(node), handled, modeParam, found)
    if (children.length === 0) continue
    const plain = node.type === "column" || (node.type === "group" && !node.title)
    if (!plain) out.push({ ...node, children } as Node)
    else if (node.visible_if === undefined && node.enabled_if === undefined) out.push(...children)
    else out.push({ type: "column", visible_if: node.visible_if, enabled_if: node.enabled_if, children })
  }
  return out
}

export function modeGrid(count: number): { style: CSSProperties; className: string } {
  const perRow = count > 4 ? Math.ceil(count / 2) : count
  return {
    style: { "--cols": perRow * 2, "--cols-wide": count } as CSSProperties,
    className: cn(
      "grid grid-cols-[repeat(var(--cols),minmax(0,1fr))] gap-1 rounded-md bg-muted p-1",
      count <= 5 ? "@[22rem]:grid-cols-[repeat(var(--cols-wide),minmax(0,1fr))]" : "@[30rem]:grid-cols-[repeat(var(--cols-wide),minmax(0,1fr))]",
    ),
  }
}

const centredIndex = (count: number) => (count > 4 && count % 2 === 1 ? Math.ceil(count / 2) : -1)

export function modeTile(count: number, index: number): string {
  return cn(
    "group/mode col-span-2 flex min-w-0 flex-col items-center justify-start gap-1 rounded-sm px-0.5 py-1.5 text-muted-foreground transition-colors outline-none select-none",
    count <= 5 ? "@[22rem]:col-span-1" : "@[30rem]:col-span-1",
    index === centredIndex(count) && (count <= 5 ? "col-start-2 @[22rem]:col-start-auto" : "col-start-2 @[30rem]:col-start-auto"),
    "hover:bg-background/60 hover:text-foreground focus-visible:ring-3 focus-visible:ring-focus-ring",
    "data-checked:bg-card data-checked:text-foreground data-checked:inset-ring data-checked:inset-ring-muted-foreground dark:data-checked:bg-accent",
  )
}

export const modeLabel = (tab: TabNode) => MODE_TEXT[String(tab.value)]?.label ?? tab.title

export function useModeOptions(tabs: TabsNode): TabNode[] {
  const visible = useFormState((s) => tabs.children.map((tab) => (evaluate(tab.visible_if, "core", (o, n) => s.values[o]?.[n]) ? "1" : "0")).join(""))
  return tabs.children.filter((_, i) => visible[i] === "1" && tabs.children[i]?.value !== undefined)
}

export function useSourceParts(nodes: readonly Node[], binding: EditorBinding | null) {
  const handled = new Set(binding ? [binding.background, ...binding.layers.map((l) => l.param)] : [])
  const found: { tabs: TabsNode | null } = { tabs: null }
  const rest = pruneSource(nodes, handled, MODE_PARAM, found)
  const modeNode = useFormState((s) => s.index.inputs.get("core")?.get(MODE_PARAM) ?? null)
  const mode = useFormState((s) => s.values.core?.[MODE_PARAM])
  const selected = found.tabs?.children.find((t) => t.value === mode) ?? null
  return { tabs: found.tabs, modeNode, mode, selected, rest }
}
