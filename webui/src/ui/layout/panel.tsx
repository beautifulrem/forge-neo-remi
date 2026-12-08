/**
 * Blocks of a form column (the generate parameters, an extension page) are an
 * inspector's panels, not cards: no box, no fill, no radius; a hairline above
 * each one and the space around it separate them. A panel inside a panel (an
 * extension's section in the Extensions list, a section in a section) is a
 * level down: a fainter hairline and a smaller title.
 */
// oxlint-disable react/only-export-components -- panel helpers and components share one module
import { createContext, type ReactNode, use, useId } from "react"
import { ChevronDown } from "@/components/icons"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { cn } from "@/lib/utils"

/** 0: a panel of the column; 1 and deeper: nested in one. */
export const PanelDepthContext = createContext(0)

export const usePanelDepth = () => use(PanelDepthContext)

export const panelClass = (depth: number) => (depth === 0 ? "border-t border-border pt-3" : "border-t border-border/60 pt-2.5")

export const panelTitleClass = (depth: number) => (depth === 0 ? "text-[0.9375rem] font-semibold tracking-[-0.01em]" : "text-sm font-semibold")

/** Inspector panel with hairline divider, heading, optional description/actions, and body. */
export function InspectorPanel({
  title,
  description,
  actions,
  depth: depthProp,
  className,
  headerClassName,
  onPaste,
  children,
}: {
  title: ReactNode
  description?: ReactNode
  actions?: ReactNode
  depth?: number
  className?: string
  headerClassName?: string
  onPaste?: (event: React.ClipboardEvent) => void
  children: ReactNode
}) {
  const id = useId()
  const contextDepth = usePanelDepth()
  const depth = depthProp ?? contextDepth
  return (
    <section aria-labelledby={id} onPaste={onPaste} className={cn("flex min-w-0 flex-col gap-3", panelClass(depth), className)}>
      {description ? (
        <div className={cn("flex items-start gap-3", headerClassName)}>
          <div className="min-w-0 flex-1">
            <h2 id={id} className={panelTitleClass(depth)}>{title}</h2>
            <p className="text-[0.8rem] text-muted-foreground">{description}</p>
          </div>
          {actions}
        </div>
      ) : (
        <div className={cn("flex min-h-8 items-center gap-2", headerClassName)}>
          <h2 id={id} className={panelTitleClass(depth)}>{title}</h2>
          {actions ? <div className="ml-auto flex shrink-0 items-center gap-1">{actions}</div> : null}
        </div>
      )}
      {children}
    </section>
  )
}

/** Collapsible inspector panel with hairline divider, title, optional trailing count/meta, and rotating chevron. */
export function CollapsiblePanel({
  title,
  meta,
  open,
  onOpenChange,
  depth = 0,
  children,
}: {
  title: ReactNode
  meta?: ReactNode
  open: boolean
  onOpenChange: (open: boolean) => void
  depth?: number
  children: ReactNode
}) {
  return (
    <Collapsible open={open} onOpenChange={onOpenChange} className={panelClass(depth)}>
      <CollapsibleTrigger className={cn("flex min-h-8 w-full items-center gap-2 rounded-sm text-left outline-none focus-visible:ring-3 focus-visible:ring-focus-ring", panelTitleClass(depth))}>
        <span className="min-w-0 truncate">{title}</span>
        {meta ? <span className="text-xs font-normal text-muted-foreground tabular-nums">{meta}</span> : null}
        <ChevronDown className={cn("ml-auto size-4 shrink-0 text-muted-foreground transition-transform duration-150", !open && "-rotate-90")} aria-hidden />
      </CollapsibleTrigger>
      <CollapsibleContent>{children}</CollapsibleContent>
    </Collapsible>
  )
}
