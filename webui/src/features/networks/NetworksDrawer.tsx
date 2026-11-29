/**
 * The network browser as a non-modal panel over the right side of Generate:
 * the prompts stay editable and visible while cards are clicked. Resizable
 * from its left edge (desktop), a bottom sheet on phones. Escape closes it
 * (unless a menu, dialog or search text takes the key); focus moves into the
 * search on open and back to the header button on close.
 */
import { Maximize2, X } from "@/components/icons"
import { useEffect, useRef } from "react"
import { useTranslation } from "react-i18next"
import { routeHref } from "@/app/router"
import { Button } from "@/components/ui/button"
import { useIsDesktop } from "@/lib/use-media-query"
import { cn } from "@/lib/utils"
import type { GenerateTab } from "@/features/progress/run-controller"
import { type BrowserHandle, NetworkBrowser } from "./NetworkBrowser"
import { DRAWER_ID } from "./shortcut"
import { DRAWER_WIDTH, useNetworksUi } from "./store"
import { FormTargetSwitch, PromptTargetSwitch } from "./TargetSwitch"

function ResizeHandle() {
  const { t } = useTranslation()
  const width = useNetworksUi((s) => s.drawerWidth)
  const setWidth = useNetworksUi((s) => s.setDrawerWidth)
  const max = () => Math.max(DRAWER_WIDTH.min, window.innerWidth - 320)
  return (
    <div
      role="separator"
      aria-orientation="vertical"
      aria-label={t("Resize the networks panel")}
      aria-valuemin={DRAWER_WIDTH.min}
      aria-valuemax={typeof window === "undefined" ? undefined : max()}
      aria-valuenow={width}
      tabIndex={0}
      onKeyDown={(event) => {
        const step = event.shiftKey ? 64 : 16
        if (event.key === "ArrowLeft") setWidth(Math.min(max(), width + step))
        else if (event.key === "ArrowRight") setWidth(width - step)
        else return
        event.preventDefault()
      }}
      onDoubleClick={() => setWidth(DRAWER_WIDTH.default)}
      onPointerDown={(event) => {
        event.preventDefault()
        const startX = event.clientX
        const startWidth = width
        const handle = event.currentTarget
        handle.setPointerCapture(event.pointerId)
        const move = (moveEvent: PointerEvent) => setWidth(Math.min(max(), startWidth + startX - moveEvent.clientX))
        const up = () => {
          handle.removeEventListener("pointermove", move)
          handle.removeEventListener("pointerup", up)
          handle.removeEventListener("pointercancel", up)
        }
        handle.addEventListener("pointermove", move)
        handle.addEventListener("pointerup", up)
        handle.addEventListener("pointercancel", up)
      }}
      className="group/resize absolute inset-y-0 -left-1.5 z-10 w-3 cursor-col-resize touch-none outline-none"
    >
      <span className="absolute inset-y-0 left-1/2 w-px -translate-x-1/2 bg-transparent transition-colors group-hover/resize:bg-ring/60 group-focus-visible/resize:bg-focus-ring group-focus-visible/resize:ring-3 group-focus-visible/resize:ring-focus-ring" />
    </div>
  )
}

/**
 * `chooseForm`: off Generate, where no form is in view, the drawer offers the form cards go into (the
 * Networks page's choice) and confirms each insertion with a toast, as the Networks page does.
 */
export default function NetworksDrawer({
  tab,
  chooseForm = false,
  autoFocus,
  onClose,
  returnFocus,
}: {
  tab: GenerateTab
  chooseForm?: boolean
  autoFocus: boolean
  onClose: () => void
  returnFocus: () => void
}) {
  const { t } = useTranslation()
  const desktop = useIsDesktop()
  const width = useNetworksUi((s) => s.drawerWidth)
  const browser = useRef<BrowserHandle>(null)
  const panel = useRef<HTMLElement>(null)

  useEffect(() => {
    if (autoFocus) browser.current?.focusSearch()
  }, [autoFocus])

  const close = () => {
    onClose()
    returnFocus()
  }

  return (
    <aside
      ref={panel}
      id={DRAWER_ID}
      role="dialog"
      aria-modal="false"
      aria-label={t("Networks")}
      data-slot="networks-drawer"
      onKeyDown={(event) => {
        if (event.key !== "Escape" || event.defaultPrevented) return
        const target = event.target as HTMLElement
        if (target.closest("[role=menu], [role=listbox][data-slot=select-content]")) return
        event.preventDefault()
        close()
      }}
      className={cn(
        "fixed z-40 flex flex-col bg-background shadow-2xl",
        "animate-in duration-200 fade-in-0",
        // its last row stays above the home indicator, its edge clear of a notch
        "pb-[env(safe-area-inset-bottom)]",
        desktop
          ? "top-12 right-0 bottom-0 pr-[env(safe-area-inset-right)] slide-in-from-right-8"
          : "inset-x-0 bottom-0 h-[82dvh] rounded-t-xl pr-[env(safe-area-inset-right)] pl-[env(safe-area-inset-left)] slide-in-from-bottom-8",
      )}
      style={desktop ? { width: `min(${width}px, calc(100vw - 4rem))` } : undefined}
    >
      {desktop ? <ResizeHandle /> : <div aria-hidden className="mx-auto mt-2 h-1 w-10 rounded-full bg-muted-foreground/30" />}
      {/* a div, not <header>: under role="dialog" a header would be a second page banner landmark */}
      <div className="flex flex-wrap items-center gap-x-2 gap-y-1.5 px-3 pt-2">
        <h2 className="font-heading text-[0.9375rem] font-semibold">{t("Networks")}</h2>
        {/* with the form choice too, a phone's sheet gives the targets a row of their own */}
        <div className={cn("ml-2 flex min-w-0 items-center gap-1.5", chooseForm && "max-sm:order-last max-sm:ml-0 max-sm:w-full")} role="group" aria-label={t("Insert into")}>
          {chooseForm ? <FormTargetSwitch /> : null}
          <PromptTargetSwitch />
        </div>
        <div className="ml-auto flex items-center gap-0.5">
          <Button
            variant="ghost"
            size="icon-sm"
            aria-label={t("Open the Networks page")}
            title={t("Open the Networks page")}
            // the page is the same browser, full size: the drawer does not stay over it
            render={<a href={routeHref({ name: "networks" })} onClick={onClose} />}
            nativeButton={false}
          >
            <Maximize2 />
          </Button>
          <Button variant="ghost" size="icon-sm" aria-label={t("Close")} title={t("Close (Esc)")} onClick={close}>
            <X />
          </Button>
        </div>
      </div>
      <NetworkBrowser ref={browser} surface="drawer" form={tab} toastOnApply={chooseForm} className="min-h-0 flex-1" />
    </aside>
  )
}
