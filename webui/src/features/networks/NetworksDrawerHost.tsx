/**
 * The networks panel on every page: the header's Networks button (`NetworksButton`, in the app
 * header) and Alt+N (also in the command palette) toggle the drawer (`NetworksDrawerHost`, in the
 * app shell), whose chunk loads on first open, and the prompt-focus tracking that decides where
 * cards go. On Generate prompt cards go into the form in view; elsewhere into the form chosen in the
 * drawer (the Networks page's choice too), which keeps them for when its page opens.
 */
import { Layers } from "@/components/icons"
import { Suspense, useEffect, useMemo } from "react"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"
import { create } from "zustand"
import { renderFailureText } from "@/features/errors/error-text"
import { type Command, formatShortcut, useRegisterCommands } from "@/app/commands"
import { ICON_SQUARE_BELOW_LG } from "@/app/header-slot"
import { useRoute } from "@/app/router"
import { ErrorBoundary } from "@/components/ErrorBoundary"
import { Button } from "@/components/ui/button"
import { Kbd } from "@/components/ui/kbd"
import { PRESSED_TINT_CLASS } from "@/components/ui/toggle"
import type { GenerateTab } from "@/features/progress/run-controller"
import { useTrackPromptFocus } from "./prompt-target"
import { DRAWER_ID, isNetworksShortcut, NETWORKS_SHORTCUT } from "./shortcut"
import { useNetworksUi } from "./store"
import { retryableLazy, retryFailedLoads } from "@/lib/retryable-lazy"
import { cn } from "@/lib/utils"

const NetworksDrawer = retryableLazy(() => import("./NetworksDrawer"))

/** The header button (`data-slot`): where the focus returns when the drawer closes. */
const TRIGGER_SLOT = "networks-trigger"

/** Opened by the user (focus the search) rather than restored after a reload. */
const useUserOpened = create<{ userOpened: boolean }>()(() => ({ userOpened: false }))

/** Opens or closes the drawer. */
function toggleNetworksDrawer(next = !useNetworksUi.getState().drawerOpen) {
  useUserOpened.setState({ userOpened: next })
  useNetworksUi.getState().setDrawer(next)
}

function focusTrigger() {
  document.querySelector<HTMLElement>(`[data-slot="${TRIGGER_SLOT}"]`)?.focus()
}

/** The form prompt cards go into: Generate's form in view, else the one chosen in the drawer. */
function useDrawerForm(): { form: GenerateTab; onGenerate: boolean } {
  const route = useRoute()
  const pageForm = useNetworksUi((s) => s.pageForm)
  return route.name === "generate" ? { form: route.tab, onGenerate: true } : { form: pageForm, onGenerate: false }
}

/** The header's Networks button: a toggle of the drawer, on every page. */
export function NetworksButton() {
  const { t } = useTranslation()
  const open = useNetworksUi((s) => s.drawerOpen)
  const label = open ? t("Hide networks") : t("Show networks")
  return (
    <Button
      data-slot={TRIGGER_SLOT}
      variant="ghost"
      size="sm"
      aria-pressed={open}
      aria-controls={open ? DRAWER_ID : undefined}
      aria-keyshortcuts="Alt+N"
      title={`${label} (${formatShortcut(NETWORKS_SHORTCUT)})`}
      onClick={() => toggleNetworksDrawer(!open)}
      // below lg, its label hidden, a 28 px square like the header's other icon buttons
      // 4 px from a page's tabs on a phone (the header's gap is 8): the room a pinned quick setting needs at 320 px
      className={cn("shrink-0 gap-1.5 max-sm:-ml-1", ICON_SQUARE_BELOW_LG, PRESSED_TINT_CLASS)}
    >
      <Layers aria-hidden />
      {/* read out below lg too: a toggle keeps one name ("Networks", pressed or not); the title,
          which says what a press does, is only its description */}
      <span className="max-lg:sr-only">{t("Networks")}</span>
      {/* the hint needs room: at 1280 px the header also holds the full model bar */}
      <Kbd className="hidden 2xl:inline-flex touch-only:hidden!">{formatShortcut(NETWORKS_SHORTCUT)}</Kbd>
    </Button>
  )
}

/** Alt+N, the palette command and the drawer itself (mounted once, in the app shell). */
export function NetworksDrawerHost() {
  const { t } = useTranslation()
  useTrackPromptFocus()
  const open = useNetworksUi((s) => s.drawerOpen)
  const userOpened = useUserOpened((s) => s.userOpened)
  const { form, onGenerate } = useDrawerForm()

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (!isNetworksShortcut(event) || event.repeat || event.isComposing) return
      // Not over another dialog (the image viewer, a menu's popover): the drawer would open beneath it and take the focus.
      const dialogs = document.querySelectorAll('[role="dialog"], [role="alertdialog"]')
      if ([...dialogs].some((dialog) => !dialog.closest(`#${DRAWER_ID}`))) return
      event.preventDefault()
      const next = !useNetworksUi.getState().drawerOpen
      toggleNetworksDrawer(next)
      if (!next) focusTrigger()
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [])

  const commands = useMemo<Command[]>(
    () => [
      {
        id: "networks.toggle",
        label: "Toggle the networks panel",
        group: "Networks",
        icon: Layers,
        keywords: ["lora", "embedding", "checkpoint", "extra networks"],
        shortcut: NETWORKS_SHORTCUT,
        run: () => toggleNetworksDrawer(),
      },
    ],
    [],
  )
  useRegisterCommands("networks-drawer", commands)

  // The drawer stays open across reloads and pages: one that fails to render closes (and says so)
  // rather than taking the page down with it on every load.
  if (!open) return null
  return (
    <ErrorBoundary
      fallback={null}
      onError={(error) => {
        toggleNetworksDrawer(false)
        toast.error(t("The networks panel could not be shown"), {
          description: renderFailureText(error),
          // opening it again loads a chunk that failed afresh (retryFailedLoads below)
          action: { label: t("Retry"), onClick: () => toggleNetworksDrawer(true) },
        })
        // a chunk that failed to load is fetched again when the panel is next opened (closed, it does not render)
        retryFailedLoads()
      }}
    >
      <Suspense fallback={null}>
        <NetworksDrawer tab={form} chooseForm={!onGenerate} autoFocus={userOpened} onClose={() => toggleNetworksDrawer(false)} returnFocus={focusTrigger} />
      </Suspense>
    </ErrorBoundary>
  )
}
