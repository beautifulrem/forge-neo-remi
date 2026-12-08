import { createContext, type ReactNode, use } from "react"
import { useTranslation } from "react-i18next"
import { Info } from "@/components/icons"
import { cn } from "@/lib/utils"
import { evaluate } from "../conditions"
import { EnabledProvider, OwnerProvider } from "../context"
import { scriptsForSlot } from "../form-index"
import { useFormState } from "../hooks"
import { RenderLayout } from "../Renderer"
import type { Node, ScriptSchema } from "../schema"
import { panelClass, panelTitleClass, usePanelDepth } from "./panel"

/** Scripts of the tab being rendered; core-form `slot` nodes place them. */
const ScriptsContext = createContext<readonly ScriptSchema[]>([])

export function ScriptsProvider({ scripts, children }: { scripts: readonly ScriptSchema[]; children: ReactNode }) {
  return <ScriptsContext value={scripts}>{children}</ScriptsContext>
}

/** Shared script rendering shell for slotted (`Slot`) and unslotted/selectable (`ScriptsPanel`) scripts. */
export function ScriptFrame({
  script,
  reason,
  collapseUntitled = false,
  headerAction,
  heading = "span",
}: {
  script: ScriptSchema
  reason?: string | null
  collapseUntitled?: boolean
  headerAction?: ReactNode
  heading?: "h2" | "span"
}) {
  const { t } = useTranslation()
  const depth = usePanelDepth()
  const visible = useFormState((s) => evaluate(script.visible_if, script.id, (o, n) => s.values[o]?.[n]))
  if (!visible || !script.layout) return null
  const inapplicable = script.applicable === false
  const layout = script.layout
  // A section or titled group names the script itself; anything else (e.g. an untitled group) is framed with the title.
  const titled = layout.type === "section" || (layout.type === "group" && Boolean(layout.title))
  // The frame replaces an untitled group's box (keeping its conditions).
  const body: Node = layout.type === "group" && !titled ? { ...layout, type: "column" } : layout
  const collapsed: Node | null = collapseUntitled && !titled && script.kind !== "selectable" ? { type: "section", title: script.title, open: false, children: [body] } : null
  const content = titled ? (
    <RenderLayout layout={layout} />
  ) : collapsed ? (
    <RenderLayout layout={collapsed} />
  ) : (
    <div role="group" aria-label={t(script.title)} className={cn("flex flex-col gap-3", panelClass(depth))}>
      {heading === "h2" && !headerAction ? (
        <h2 className={panelTitleClass(depth)}>{t(script.title)}</h2>
      ) : (
        <div className="flex min-h-8 items-center gap-2">
          <span className={panelTitleClass(depth)}>{t(script.title)}</span>
          {headerAction}
        </div>
      )}
      <RenderLayout layout={body} />
    </div>
  )
  return (
    <OwnerProvider owner={script.id}>
      <div data-script={script.id} data-applicable={inapplicable ? "false" : undefined} aria-disabled={inapplicable || undefined} className="min-w-0">
        {reason ? (
          <p className="mb-1 flex items-center gap-1.5 text-xs text-muted-foreground">
            <Info className="size-3 shrink-0" aria-hidden />
            <span className="truncate" title={reason}>{reason}</span>
          </p>
        ) : null}
        {inapplicable ? <EnabledProvider enabled={false}>{content}</EnabledProvider> : content}
      </div>
    </OwnerProvider>
  )
}

export function Slot({ section }: { section: string }) {
  const scripts = use(ScriptsContext)
  const slots = useFormState((s) => s.index.slots)
  // Non-applicable scripts move into the quiet "Not applicable for active model" drawer in ScriptsPanel.
  const allPlaced = scriptsForSlot(scripts, section, slots).filter((script) => script.applicable !== false)
  const visibleMask = useFormState((s) =>
    allPlaced
      .map((script) => (script.layout && evaluate(script.visible_if, script.id, (o, n) => s.values[o]?.[n]) ? "1" : "0"))
      .join(""),
  )
  const placed = allPlaced.filter((_, index) => visibleMask[index] === "1")
  if (placed.length === 0) return null
  return (
    <div className="flex flex-col gap-3" data-slot-section={section}>
      {placed.map((script) => (
        <ScriptFrame key={script.id} script={script} heading="h2" />
      ))}
    </div>
  )
}
