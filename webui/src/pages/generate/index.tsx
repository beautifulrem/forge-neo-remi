/**
 * Generate (txt2img and img2img share this view; the mode switch sits in the
 * header). Desktop: three resizable, collapsible panes — parameters with the
 * sticky run controls | stage | history. Tablets: parameters | stage with a
 * history strip. Phones: one column with the run controls stuck to the bottom.
 */
import { PanelLeftClose, PanelLeftOpen, PanelRightClose, PanelRightOpen } from "@/components/icons"
import { Suspense, useEffect, useRef, useState } from "react"
import { useTranslation } from "react-i18next"
import { useClientOption } from "@/api/app-options"
import { useProgress } from "@/api/progress"
import { api } from "@/api/endpoints"
import { useSchema } from "@/api/queries"
import { useWs } from "@/api/ws"
import { HeaderSlot } from "@/app/header-slot"
import { type Route, routeHref } from "@/app/router"
import { Button } from "@/components/ui/button"
import { ResizableHandle, ResizablePanel, ResizablePanelGroup, useDefaultLayout, usePanelRef } from "@/components/ui/resizable"
import { Skeleton } from "@/components/ui/skeleton"
import { scrollBehavior } from "@/lib/motion"
import { useIsDesktop, useMediaQuery } from "@/lib/use-media-query"
import { cn } from "@/lib/utils"
import { selectedItem, useSession } from "@/features/gallery/session-store"
import { GENERATE_FORMS, type GenerateTab } from "@/features/progress/run-controller"
import { GenerateBar } from "./GenerateBar"
import { HistoryPane } from "./HistoryPane"
import { useOwnRunningJob } from "./hooks"
import { useResetRequest } from "./reset-request"
import { GENERATE_LAYOUTS, useLayoutEpoch } from "./ui-reset"
import { useGenerateCommands, useGenerateRuntime } from "./runtime"
import { useGenerateShortcuts } from "./shortcuts"
import { Stage } from "./Stage"
import { retryableLazy } from "@/lib/retryable-lazy"
import { usePinnedBar } from "@/lib/use-pinned-bar"

// The parameter form (the schema renderer with its controls, the prompt fields, the scripts) is its
// own chunk. Its fetch starts when this module runs, alongside the schema request, so the page's
// frame (panes, stage, history) does not wait for it; the column's skeleton stands in meanwhile
// (docs/remi-webui/frontend.md, "Performance").
const loadParamsPane = () => import("./ParamsPane")
void loadParamsPane().catch(() => {})
const ParamsPane = retryableLazy(() => loadParamsPane().then((m) => ({ default: m.ParamsPane })))

// The viewer's chunk loads on first open.
const Lightbox = retryableLazy(() => import("@/features/lightbox/Lightbox").then((m) => ({ default: m.Lightbox })))
const ResetFormDialog = retryableLazy(() => import("./ResetFormDialog").then((m) => ({ default: m.ResetFormDialog })))

/** txt2img ↔ img2img: two links set as tabs on the header's bottom edge (they are navigation). */
function ModeSwitch({ tab }: { tab: GenerateTab }) {
  const { t } = useTranslation()
  const modes: { value: GenerateTab; label: string }[] = [
    { value: "txt2img", label: t("txt2img") },
    { value: "img2img", label: t("img2img") },
  ]
  return (
    // the page's own tabs (`data-page-tabs`): on a phone the header's title gives way to them, and
    // they lose the room that set them apart from it
    <nav aria-label={t("Mode")} data-page-tabs="" className="inline-flex h-12 shrink-0 items-stretch gap-4 sm:pl-2">
      {modes.map((mode) => (
        <a
          key={mode.value}
          href={routeHref({ name: "generate", tab: mode.value })}
          aria-current={mode.value === tab ? "page" : undefined}
          className={cn(
            "relative flex h-12 items-center text-sm font-medium whitespace-nowrap text-muted-foreground transition-colors outline-none select-none",
            "after:absolute after:inset-x-0 after:bottom-[-1px] after:h-0.5 after:bg-transparent rounded-sm hover:text-foreground focus-visible:text-foreground focus-visible:ring-3 focus-visible:ring-focus-ring focus-visible:ring-inset",
            "aria-[current=page]:text-foreground aria-[current=page]:after:bg-primary",
          )}
        >
          {mode.label}
        </a>
      ))}
    </nav>
  )
}

/** The lightbox over the session results; subscribes to the live preview itself (no page re-render per frame). */
function ViewerHost({ open, onOpenChange, tab }: { open: boolean; onOpenChange: (open: boolean) => void; tab: GenerateTab }) {
  const liveInViewer = useClientOption("js_live_preview_in_modal_lightbox")
  const items = useSession((s) => s.items)
  const current = useSession((s) => selectedItem(s)?.key ?? null)
  const follow = useSession((s) => s.follow)
  const job = useOwnRunningJob()
  const preview = useWs((s) => (job && s.preview && (job.seq === undefined || s.preview.jobSeq === job.seq) ? s.preview.url : null))
  return (
    <Suspense fallback={null}>
      <Lightbox
        open={open}
        onOpenChange={onOpenChange}
        items={items}
        current={current}
        live={liveInViewer && follow ? preview : null}
        tab={tab}
        upscalable
        onNavigate={(key) => {
          useSession.getState().select(key)
          useSession.getState().setFollow(false)
        }}
      />
    </Suspense>
  )
}

function useViewer(tab: GenerateTab) {
  const [open, setOpen] = useState(false)
  // The viewer's chunk is fetched on first open and stays mounted (close animation).
  const [used, setUsed] = useState(false)
  if (open && !used) setUsed(true)
  const lightboxEnabled = useClientOption("js_modal_lightbox")

  const openViewer = (key?: string) => {
    const session = useSession.getState()
    if (key) {
      session.select(key)
      session.setFollow(false)
    }
    if (lightboxEnabled) {
      setOpen(true)
      return
    }
    const item = selectedItem(useSession.getState())
    if (item) window.open(api.fileUrl(item.fileId), "_blank", "noopener")
  }

  const viewer = used ? <ViewerHost open={open} onOpenChange={setOpen} tab={tab} /> : null
  return { openViewer, viewer }
}

function ParamsColumn({ tab, sticky, showModelBar }: { tab: GenerateTab; sticky: "top" | "bottom"; showModelBar?: boolean }) {
  const { data: schema } = useSchema(tab)
  const pinnedRef = usePinnedBar(sticky)
  const bar = (
    <div
      ref={pinnedRef}
      data-toast-obstacle={sticky === "bottom" ? "" : undefined}
      className={
        sticky === "top"
          ? "sticky top-0 z-10 border-b bg-background p-3"
          : "sticky bottom-0 z-10 border-t bg-background p-3"
      }
    >
      <GenerateBar tab={tab} />
    </div>
  )
  return (
    <>
      {sticky === "top" ? bar : null}
      <div className="p-3">
        <ParamsPane schema={schema} tab={tab} showModelBar={showModelBar} />
      </div>
      {sticky === "bottom" ? bar : null}
    </>
  )
}

function ParamsFallback() {
  return (
    <div className="flex flex-col gap-3 p-3" aria-busy>
      <Skeleton className="h-10 rounded-lg" />
      <Skeleton className="h-28 rounded-md" />
      <Skeleton className="h-40 rounded-md" />
    </div>
  )
}

function PaneToggle({ collapsed, side, onToggle }: { collapsed: boolean; side: "left" | "right"; onToggle: () => void }) {
  const { t } = useTranslation()
  const label = side === "left" ? (collapsed ? t("Show parameters") : t("Hide parameters")) : collapsed ? t("Show history") : t("Hide history")
  const Icon = side === "left" ? (collapsed ? PanelLeftOpen : PanelLeftClose) : collapsed ? PanelRightOpen : PanelRightClose
  return (
    // an action named for what it does next (Show / Hide), so not a toggle as well
    <Button variant="ghost" size="icon-sm" aria-label={label} title={label} onClick={onToggle}>
      <Icon />
    </Button>
  )
}

/**
 * A short window (a phone held sideways) gives the stage its column less the history strip's title
 * row: the picture, live or finished, takes the room, and the strip's thumbnails are a scroll away
 * with their title in sight (`min-h-7` and the column's `gap-2`). Running or not: the finished
 * picture would shrink back to a third of the window as it lands, and Generate forever would flip
 * the layout at every run. The img2img Source view keeps its own floor (`SOURCE_FLOOR` wins).
 */
const SHORT_WINDOW_STAGE = "[@media(max-height:32rem)]:min-h-[calc(100%-(--spacing(9)))]"

function DesktopLayout({ tab, openViewer, wide }: { tab: GenerateTab; openViewer: (key?: string) => void; wide: boolean }) {
  const { t } = useTranslation()
  const group = wide ? GENERATE_LAYOUTS.wide : GENERATE_LAYOUTS.medium
  const layout = useDefaultLayout({ id: group.id, panelIds: [...group.panelIds] })
  const paramsRef = usePanelRef()
  const historyRef = usePanelRef()
  const [paramsCollapsed, setParamsCollapsed] = useState(false)
  const [historyCollapsed, setHistoryCollapsed] = useState(false)
  const toggle = (ref: typeof paramsRef) => {
    const panel = ref.current
    if (!panel) return
    if (panel.isCollapsed()) panel.expand()
    else panel.collapse()
  }

  return (
    <ResizablePanelGroup orientation="horizontal" defaultLayout={layout.defaultLayout} onLayoutChanged={layout.onLayoutChanged}>
      <ResizablePanel
        id="params"
        panelRef={paramsRef}
        defaultSize={wide ? "34" : "44"}
        minSize={300}
        maxSize="60"
        collapsible
        collapsedSize={0}
        onResize={(size) => setParamsCollapsed(size.inPixels < 1)}
      >
        <div className="relative h-full overflow-y-auto overscroll-contain">
          <Suspense fallback={<ParamsFallback />}>
            <ParamsColumn tab={tab} sticky="top" />
          </Suspense>
        </div>
      </ResizablePanel>
      <ResizableHandle withHandle aria-label={t("Resize the parameters panel")} />
      <ResizablePanel id="stage" minSize={320}>
        {/* A short window (a phone held sideways) scrolls the column: the stage keeps all of it but
            the history strip's title, the img2img editor its floor, and the strip follows them
            instead of lying under them. */}
        <div className="flex h-full flex-col gap-2 overflow-y-auto overscroll-contain p-3">
          <Stage
            tab={tab}
            onOpenViewer={() => openViewer()}
            className={cn("min-h-0 flex-1", !wide && SHORT_WINDOW_STAGE)}
            leading={<PaneToggle side="left" collapsed={paramsCollapsed} onToggle={() => toggle(paramsRef)} />}
            trailing={wide ? <PaneToggle side="right" collapsed={historyCollapsed} onToggle={() => toggle(historyRef)} /> : null}
            toolbar={paramsCollapsed ? <GenerateBar tab={tab} showAdvice={false} className="min-w-0 flex-1" /> : null}
          />
          {wide ? null : <HistoryPane onOpen={openViewer} orientation="strip" className="shrink-0" />}
        </div>
      </ResizablePanel>
      {wide ? (
        <>
          <ResizableHandle withHandle aria-label={t("Resize the history panel")} />
          <ResizablePanel
            id="history"
            panelRef={historyRef}
            defaultSize="18"
            minSize={150}
            maxSize="35"
            collapsible
            collapsedSize={0}
            onResize={(size) => setHistoryCollapsed(size.inPixels < 1)}
          >
            <HistoryPane onOpen={openViewer} className="h-full p-3" />
          </ResizablePanel>
        </>
      ) : null}
    </ResizablePanelGroup>
  )
}

/**
 * The phone layout's stage: 70% of the window, at most 36rem, and never under the run bar pinned to
 * the column's foot. Held sideways (667×375, 740×360) 70vh ran under the bar, which covered the
 * progress strip along the stage's bottom edge and the picture's foot: the stage ends 4 px above the
 * bar (`--pinned-bottom` is the bar's depth with 8 px of clearance; the stage's top padding is
 * `p-3`). Upright from 640 px tall 70vh already ends clear of the bar and stays; shorter upright
 * windows (320×568), where it ran under the bar too, get the same bound. 8rem at least.
 */
const PHONE_STAGE = "h-[min(70vh,36rem,max(8rem,calc(100cqh-var(--pinned-bottom,0px)-(--spacing(2)))))]"

/**
 * Phones: one column, the run controls stuck to the bottom. The result area
 * leads once it has something to show (a running job of this client, or a
 * result); until then txt2img opens with the prompt rather than an empty
 * frame. img2img's stage holds the source image, its main input: it always leads.
 */
function PhoneLayout({ tab, openViewer }: { tab: GenerateTab; openViewer: (key?: string) => void }) {
  const running = useProgress((s) => Boolean(s.running && GENERATE_FORMS.includes(s.owned[s.running.jobId] as GenerateTab)))
  const hasResults = useSession((s) => s.items.length > 0)
  const showStage = tab === "img2img" || running || hasResults
  const stage = useRef<HTMLDivElement>(null)
  const shown = useRef(showStage)
  // The stage appearing above the form (the first Generate) is brought into view: the run is seen.
  useEffect(() => {
    if (showStage && !shown.current) {
      stage.current?.scrollIntoView?.({ block: "start", behavior: scrollBehavior() })
    }
    shown.current = showStage
  }, [showStage])

  return (
    // a size container: the stage ends clear of the run bar pinned to its foot (`PHONE_STAGE`)
    <div className="relative h-full overflow-y-auto overscroll-contain [container-type:size]">
      {/* Hidden, not unmounted: its live region still announces the first run. */}
      <div ref={stage} className={cn("flex flex-col gap-3 p-3 pb-0", !showStage && "hidden")}>
        <Stage tab={tab} onOpenViewer={() => openViewer()} className={PHONE_STAGE} />
        <HistoryPane onOpen={openViewer} orientation="strip" />
      </div>
      <Suspense fallback={<ParamsFallback />}>
        <ParamsColumn tab={tab} sticky="bottom" showModelBar />
      </Suspense>
    </div>
  )
}

/** Window effects that follow every progress step (title, wake lock), kept out of the page's render. */
function RuntimeEffects({ tab }: { tab: GenerateTab }) {
  useGenerateRuntime(tab)
  return null
}

export default function GeneratePage({ route }: { route: Extract<Route, { name: "generate" }> }) {
  const tab = route.tab
  const desktop = useIsDesktop()
  const wide = useMediaQuery("(min-width: 72rem)")
  const { openViewer, viewer } = useViewer(tab)
  const resetPending = useResetRequest((s) => s.tab !== null)
  // "Reset all parameters" resets the pane sizes too: the panes start again from their defaults
  const layoutEpoch = useLayoutEpoch((s) => s.epoch)
  useGenerateShortcuts(tab)
  useGenerateCommands(tab, openViewer)

  return (
    <>
      <RuntimeEffects tab={tab} />
      <HeaderSlot>
        <ModeSwitch tab={tab} />
      </HeaderSlot>
      {desktop ? (
        <DesktopLayout key={`${wide ? "wide" : "medium"}-${layoutEpoch}`} tab={tab} openViewer={openViewer} wide={wide} />
      ) : (
        <PhoneLayout tab={tab} openViewer={openViewer} />
      )}
      {viewer}
      {resetPending ? (
        <Suspense fallback={null}>
          <ResetFormDialog />
        </Suspense>
      ) : null}
    </>
  )
}
