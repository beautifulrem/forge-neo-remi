import { Palette, Search, TriangleAlert } from "@/components/icons"
import { type ReactNode, Suspense, useState } from "react"
import { useTranslation } from "react-i18next"
import type { LocaleInfo } from "@/api/types"
import { progressFraction, useProgress } from "@/api/progress"
import { useWs, type WsStatus } from "@/api/ws"
import { Button } from "@/components/ui/button"
import { Kbd } from "@/components/ui/kbd"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { FIELD_BUTTON_CLASS } from "@/components/ui/select-styles"
import { cn } from "@/lib/utils"
import { formatShortcut, useCommands } from "./commands"
import { useHeaderSlotTarget } from "./header-slot-store"
import { ErrorBoundary } from "@/components/ErrorBoundary"
import { renderFailureText } from "@/features/errors/error-text"
import { NetworksButton } from "@/features/networks/NetworksDrawerHost"
import { retryFailedLoads, retryableLazy } from "@/lib/retryable-lazy"

// Menus and the model picker pull in Base UI's menu/combobox; load them after first paint.
const AppearanceMenu = retryableLazy(() => import("./AppearanceMenu"))
const ModelBar = retryableLazy(() => import("@/features/model-bar/ModelBar"))
const QuickSettings = retryableLazy(() => import("@/features/quicksettings/QuickSettings"))

const STATUS_LABEL: Record<WsStatus, string> = {
  idle: "Connecting…",
  connecting: "Connecting…",
  open: "Connected",
  reconnecting: "Reconnecting…",
  closed: "Disconnected",
}

/**
 * Connection state: a dot with a hover tooltip for pointer users and a
 * polite, non-focusable live region for screen readers (no extra tab stop).
 * While the connection is lost the dot carries a word too: a touch screen
 * has no hover to show the tooltip.
 */
export function ConnectionDot() {
  const { t } = useTranslation()
  const status = useWs((s) => s.status)
  const label = t(STATUS_LABEL[status])
  // not while first connecting: that lasts a moment on every load
  const lost = status === "reconnecting" || status === "closed"
  return (
    <>
      <span role="status" className="sr-only">
        {label}
      </span>
      <Tooltip>
        {/* The word fills the dot's own room first: a phone's header has no more. Where a phone's header
            has none even for that (beside a page's tabs: 320 px in English with a quick setting pinned),
            the box shrinks toward the dot's 28 px and the word wraps to a second line it clips: the dot
            shows alone, its state still read out and in the tooltip. */}
        <TooltipTrigger
          render={
            <span
              aria-hidden
              className="flex h-7 min-w-7 shrink-0 flex-wrap content-start items-center justify-center gap-1 overflow-hidden rounded-sm max-sm:shrink"
            />
          }
        >
          <span className="flex h-7 items-center">
            <span
              className={cn(
                "size-1.5 shrink-0 rounded-full",
                status === "open" && "bg-success",
                // still, not pulsing: a reconnect can last as long as a job runs
                (status === "connecting" || status === "idle" || status === "reconnecting") && "bg-warning",
                status === "closed" && "bg-destructive",
              )}
            />
          </span>
          {lost ? <span className="flex h-7 items-center text-[0.6875rem] whitespace-nowrap text-muted-foreground">{t("Offline")}</span> : null}
        </TooltipTrigger>
        <TooltipContent>{label}</TooltipContent>
      </Tooltip>
    </>
  )
}

/** Thin progress line along the header's bottom edge while a job runs. */
function HeaderProgress() {
  const { t } = useTranslation()
  const running = useProgress((s) => s.running)
  const fraction = progressFraction(running)
  if (fraction === null) return null
  return (
    <div
      role="progressbar"
      aria-label={t("Generation progress")}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(fraction * 100)}
      className="absolute inset-x-0 -bottom-px h-0.5 overflow-hidden"
    >
      <div
        // not animated: one repaint per step instead of a 300 ms transition (see components/ui/progress)
        className="h-full origin-left bg-primary"
        style={{ transform: `scaleX(${fraction})` }}
      />
    </div>
  )
}

function HeaderControlBoundary({ label, children }: { label: string; children: ReactNode }) {
  const { t, i18n } = useTranslation()
  const [attempt, setAttempt] = useState(0)
  const [error, setError] = useState<Error | null>(null)
  const retry = () => {
    retryFailedLoads()
    setError(null)
    setAttempt((n) => n + 1)
  }
  return (
    <ErrorBoundary
      resetKey={attempt}
      onError={setError}
      fallback={
        <Button
          type="button"
          variant="ghost"
          size="sm"
          onClick={retry}
          title={error ? `${label} · ${renderFailureText(error, i18n.language)}` : label}
          aria-label={`${label} (${t("Try again")})`}
          className="h-7 gap-1 px-2 text-xs text-destructive"
        >
          <TriangleAlert className="size-3.5 shrink-0" aria-hidden />
          <span className="hidden sm:inline">{t("Try again")}</span>
        </Button>
      }
    >
      {children}
    </ErrorBoundary>
  )
}

export function Header({ title, locales }: { title: string; locales: LocaleInfo[] }) {
  const { t } = useTranslation()
  const setSlot = useHeaderSlotTarget((s) => s.setElement)
  const openPalette = () => useCommands.getState().setPalette(true)

  return (
    // Opaque, no backdrop-filter: only the page background is behind it, and its progress line
    // changes every step (a blur would be redrawn with it).
    <header className="group/header relative flex h-12 shrink-0 items-center gap-2 border-b border-border bg-background px-3 md:px-4">
      {/* page controls keep their size; the model bar (checkpoint name) is what shrinks, and on a phone,
          where it is hidden, the page title (the bottom bar names the page too). Beside a page's own
          tabs (`data-page-tabs`, Generate's modes) a phone's title gives way whole rather than leave a
          stub: visually hidden, still the page's heading. */}
      <h1
        title={title}
        className="min-w-0 truncate font-heading text-xl font-semibold tracking-[-0.02em] max-sm:group-has-data-page-tabs/header:sr-only sm:shrink-0"
      >
        {title}
      </h1>
      <div ref={setSlot} data-header-slot="" className="flex shrink-0 items-center gap-2 max-sm:gap-1" />
      {/* the networks drawer opens on every page. A hairline after a page's own controls (Generate's
          txt2img / img2img tabs): it opens a drawer, it is not a third mode (on a phone, which has no
          room for it, the button's icon alone sets it apart from the tabs' words) */}
      <span aria-hidden className="mx-1 h-5 w-px shrink-0 bg-border max-sm:hidden [[data-header-slot]:empty+&]:hidden" />
      <HeaderControlBoundary label={t("Networks")}>
        <NetworksButton />
      </HeaderControlBoundary>
      {/* 4 px apart on a phone: room for a page's tabs beside four of them at 320 px */}
      <div className="ml-auto flex min-w-0 shrink-0 items-center gap-1.5 max-sm:gap-1 max-sm:group-has-data-page-tabs/header:shrink sm:shrink">
        <div className="hidden min-w-0 sm:block">
          <HeaderControlBoundary label={t("Model")}>
            <Suspense fallback={<div aria-hidden className="h-7 w-[min(22rem,40vw)] rounded-sm bg-field" />}>
              <ModelBar />
            </Suspense>
          </HeaderControlBoundary>
        </div>
        <HeaderControlBoundary label={t("Quick settings")}>
          <Suspense fallback={null}>
            <QuickSettings />
          </Suspense>
        </HeaderControlBoundary>
        <span aria-hidden className="mx-0.5 hidden h-4 w-px shrink-0 bg-border sm:block" />
        <Button
          variant="ghost"
          size="sm"
          onClick={openPalette}
          className={cn(FIELD_BUTTON_CLASS, "hidden gap-2 pr-1.5 font-normal text-muted-foreground lg:inline-flex")}
        >
          <Search aria-hidden />
          <span>{t("Search")}</span>
          <Kbd className="touch-only:hidden">{formatShortcut("Mod+K")}</Kbd>
        </Button>
        <Button variant="ghost" size="icon-sm" onClick={openPalette} className="lg:hidden" aria-label={t("Search")}>
          <Search />
        </Button>
        <ConnectionDot />
        <HeaderControlBoundary label={t("Appearance")}>
          <Suspense
            fallback={
              <Button variant="ghost" size="icon-sm" disabled aria-label={t("Appearance")}>
                <Palette />
              </Button>
            }
          >
            <AppearanceMenu locales={locales} />
          </Suspense>
        </HeaderControlBoundary>
      </div>
      <HeaderProgress />
    </header>
  )
}
