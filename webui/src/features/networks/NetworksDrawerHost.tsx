/** Header Networks button, Alt+N shortcut, palette command, and lazy drawer host. */
import { Layers } from "@/components/icons"
import { Suspense, useEffect, useMemo } from "react"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"
import { create } from "zustand"
import { type Command, formatShortcut, useRegisterCommands } from "@/app/commands"
import { ICON_SQUARE_BELOW_LG } from "@/app/header-slot"
import { useRoute } from "@/app/router"
import { ErrorBoundary } from "@/components/ErrorBoundary"
import { Button } from "@/components/ui/button"
import { Kbd } from "@/components/ui/kbd"
import { PRESSED_TINT_CLASS } from "@/components/ui/toggle"
import { renderFailureText } from "@/features/errors/error-text"
import { retryableLazy, retryFailedLoads } from "@/lib/retryable-lazy"
import { cn } from "@/lib/utils"
import { useTrackPromptFocus } from "./prompt-focus"
import { useNetworksUi } from "./store"

export const DRAWER_ID = "remi-networks-drawer"
const NETWORKS_SHORTCUT = "Alt+N"
const isNetworksShortcut = (e: KeyboardEvent) => e.altKey && !e.ctrlKey && !e.metaKey && !e.shiftKey && e.code === "KeyN"

const NetworksDrawer = retryableLazy(() => import("./NetworksDrawer"))
const TRIGGER_SLOT = "networks-trigger"
const useUserOpened = create<{ userOpened: boolean }>()(() => ({ userOpened: false }))

function toggleNetworksDrawer(next = !useNetworksUi.getState().drawerOpen) {
  useUserOpened.setState({ userOpened: next })
  useNetworksUi.getState().setDrawer(next)
}

const focusTrigger = () => document.querySelector<HTMLElement>(`[data-slot="${TRIGGER_SLOT}"]`)?.focus()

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
      className={cn("shrink-0 gap-1.5 max-sm:-ml-1", ICON_SQUARE_BELOW_LG, PRESSED_TINT_CLASS)}
    >
      <Layers aria-hidden />
      <span className="max-lg:sr-only">{t("Networks")}</span>
      <Kbd className="hidden 2xl:inline-flex touch-only:hidden!">{formatShortcut(NETWORKS_SHORTCUT)}</Kbd>
    </Button>
  )
}

export function NetworksDrawerHost() {
  const { t } = useTranslation()
  useTrackPromptFocus()
  const open = useNetworksUi((s) => s.drawerOpen)
  const userOpened = useUserOpened((s) => s.userOpened)
  const route = useRoute()
  const pageForm = useNetworksUi((s) => s.pageForm)
  const form = route.name === "generate" ? route.tab : pageForm
  const onGenerate = route.name === "generate"

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (!isNetworksShortcut(event) || event.repeat || event.isComposing) return
      const dialogs = document.querySelectorAll('[role="dialog"], [role="alertdialog"]')
      if ([...dialogs].some((d) => !d.closest(`#${DRAWER_ID}`))) return
      event.preventDefault()
      const next = !useNetworksUi.getState().drawerOpen
      toggleNetworksDrawer(next)
      if (!next) focusTrigger()
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [])

  const commands = useMemo<Command[]>(
    () => [{ id: "networks.toggle", label: "Toggle the networks panel", group: "Networks", icon: Layers, keywords: ["lora", "embedding", "checkpoint", "extra networks"], shortcut: NETWORKS_SHORTCUT, run: () => toggleNetworksDrawer() }],
    [],
  )
  useRegisterCommands("networks-drawer", commands)

  if (!open) return null
  return (
    <ErrorBoundary
      fallback={null}
      onError={(error) => {
        toggleNetworksDrawer(false)
        toast.error(t("The networks panel could not be shown"), {
          description: renderFailureText(error),
          action: { label: t("Retry"), onClick: () => toggleNetworksDrawer(true) },
        })
        retryFailedLoads()
      }}
    >
      <Suspense fallback={null}>
        <NetworksDrawer tab={form} chooseForm={!onGenerate} autoFocus={userOpened} onClose={() => toggleNetworksDrawer(false)} returnFocus={focusTrigger} />
      </Suspense>
    </ErrorBoundary>
  )
}
