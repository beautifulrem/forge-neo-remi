/** The application shell: rail + header + lazily loaded page, plus global services. */
import { DirectionProvider } from "@base-ui/react/direction-provider"
import { useQuery } from "@tanstack/react-query"
import { Keyboard, Languages, Monitor, Moon, Rows3, Rows4, Sun } from "@/components/icons"
import { Suspense, useEffect, useMemo } from "react"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"
import { bootstrapQuery } from "@/api/queries"
import { ErrorBoundary } from "@/components/ErrorBoundary"
import { PageSkeleton } from "@/components/PageSkeleton"
import { Toaster } from "@/components/ui/sonner"
import { useSignOutCommand } from "@/features/auth/session-actions"
import { ServerControlHost } from "@/features/server-control/ServerControlHost"
import { NetworksDrawerHost } from "@/features/networks/NetworksDrawerHost"
import { TooltipProvider } from "@/components/ui/tooltip"
import { activateLocale, browserLocale, useLocale } from "@/i18n"
import { useAppearance, useApplyAppearance } from "@/lib/theme"
import { type Command, formatShortcut, isPaletteKey, useCommands, useRegisterCommands } from "./commands"
import { Header } from "./Header"
import { availableLocales } from "./locales"
import { IconDefaults } from "@/components/IconDefaults"
import { BottomBar, NavRail } from "./NavRail"
import { routeTitle } from "./route-title"
import { documentTitle } from "./document-title"
import { buildNav, type NavItem, pageFor } from "./routes"
import { onShortcutsKey, useShortcutsHelp } from "./shortcuts-help"
import { navigate, routeKey, useRoute } from "./router"
import { toastSideOffsets, useToastBottomOffset } from "./toast-offset"
import { useUserStylesheet } from "./user-stylesheet"
import { useWsBridge } from "./ws-bridge"
import { retryFailedLoads, retryableLazy } from "@/lib/retryable-lazy"
import { useSafeAreaInsets } from "@/lib/safe-area"

const CommandPalette = retryableLazy(() => import("./CommandPalette"))
const ShortcutsDialog = retryableLazy(() => import("./ShortcutsDialog"))

function useGlobalShortcuts() {
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (isPaletteKey(event)) {
        event.preventDefault()
        const { palette, setPalette } = useCommands.getState()
        setPalette(!palette)
      } else onShortcutsKey(event)
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [])
}

function useShellCommands(nav: NavItem[], locales: ReturnType<typeof availableLocales>) {
  const setTheme = useAppearance((s) => s.setTheme)
  const setDensity = useAppearance((s) => s.setDensity)
  const setLocale = useLocale((s) => s.setLocale)
  const commands = useMemo<Command[]>(() => {
    return [
      ...nav.map((item) => ({
        id: `nav:${item.id}`,
        label: item.label,
        group: "Go to",
        icon: item.icon,
        run: () => navigate(item.route),
      })),
      { id: "help:shortcuts", label: "Keyboard shortcuts", group: "Help", icon: Keyboard, shortcut: "?", keywords: ["keys", "hotkeys"], run: () => useShortcutsHelp.getState().setOpen(true) },
      { id: "theme:light", label: "Light theme", group: "Appearance", icon: Sun, run: () => setTheme("light") },
      { id: "theme:dark", label: "Dark theme", group: "Appearance", icon: Moon, run: () => setTheme("dark") },
      { id: "theme:system", label: "System theme", group: "Appearance", icon: Monitor, run: () => setTheme("system") },
      { id: "density:comfortable", label: "Comfortable density", group: "Appearance", icon: Rows3, run: () => setDensity("comfortable") },
      { id: "density:compact", label: "Compact density", group: "Appearance", icon: Rows4, run: () => setDensity("compact") },
      ...locales.map((locale) => ({
        id: `locale:${locale.id}`,
        label: locale.name,
        group: "Language",
        icon: Languages,
        keywords: [locale.id, "language"],
        run: () => setLocale(locale.id),
      })),
    ]
  }, [nav, locales, setTheme, setDensity, setLocale])
  useRegisterCommands("shell", commands)
}

/** Toasts bottom-right, above the controls pinned to the bottom edge (toast-offset.ts). */
function AppToaster() {
  const { t } = useTranslation()
  const bottom = useToastBottomOffset()
  const insets = useSafeAreaInsets()
  return (
    <Toaster
      position="bottom-right"
      offset={{ bottom, ...toastSideOffsets(insets, false) }}
      mobileOffset={{ bottom, ...toastSideOffsets(insets, true) }}
      closeButton
      richColors={false}
      // sonner's own labels are English ("Notifications alt+T", "Close toast"); Alt+T is its default hotkey
      customAriaLabel={t("Notifications ({{shortcut}})", { shortcut: formatShortcut("Alt+T") })}
      closeButtonAriaLabel={t("Close notification")}
    />
  )
}

function AppShell() {
  const { t } = useTranslation()
  const route = useRoute()
  const bootstrap = useQuery(bootstrapQuery)
  const chosen = useLocale((s) => s.chosen)
  const direction = useLocale((s) => s.direction)
  const paletteOpen = useCommands((s) => s.palette)
  const paletteLoaded = useCommands((s) => s.paletteLoaded)
  const shortcutsOpen = useShortcutsHelp((s) => s.open)
  const shortcutsLoaded = useShortcutsHelp((s) => s.loaded)

  useApplyAppearance()
  useWsBridge()
  useGlobalShortcuts()
  useUserStylesheet(bootstrap.data?.user_assets)

  const serverLocale = bootstrap.data?.locale
  useEffect(() => {
    void activateLocale(chosen ?? serverLocale ?? browserLocale())
  }, [chosen, serverLocale])

  const nav = useMemo(() => buildNav(bootstrap.data?.tabs, bootstrap.data?.pages), [bootstrap.data])
  const locales = useMemo(() => availableLocales(bootstrap.data?.locales), [bootstrap.data])
  useShellCommands(nav, locales)
  useSignOutCommand()

  const title = t(routeTitle(route, nav))
  useEffect(() => {
    document.title = documentTitle(title)
  }, [title])

  const Page = pageFor(route)

  return (
    <DirectionProvider direction={direction}>
      <IconDefaults>
      <TooltipProvider delay={400}>
        <a
          href="#main"
          onClick={(event) => {
            event.preventDefault()
            document.getElementById("main")?.focus()
          }}
          className="sr-only z-50 rounded-md bg-primary px-3 py-2 text-primary-foreground focus:not-sr-only focus:fixed focus:top-2 focus:left-2"
        >
          {t("Skip to content")}
        </a>
        {/* the page reaches under a landscape notch (viewport-fit=cover): keep the shell beside it */}
        <div className="flex h-dvh overflow-hidden pr-[env(safe-area-inset-right)] pl-[env(safe-area-inset-left)]">
          <NavRail items={nav} route={route} />
          <div className="flex min-w-0 flex-1 flex-col">
            <ErrorBoundary resetKey={routeKey(route)} inline>
              <Header title={title} locales={locales} />
            </ErrorBoundary>
            <main id="main" tabIndex={-1} className="relative min-h-0 flex-1 overflow-clip outline-none">
              <ErrorBoundary resetKey={routeKey(route)}>
                <Suspense fallback={<PageSkeleton />}>
                  {/* oxlint-disable-next-line react/static-components -- a stable lazy component from the route table */}
                  <Page route={route} />
                </Suspense>
              </ErrorBoundary>
            </main>
            <BottomBar items={nav} route={route} />
          </div>
        </div>
        {paletteLoaded ? (
          <ErrorBoundary
            fallback={null}
            resetKey={paletteOpen}
            onError={() => {
              retryFailedLoads()
              toast.error(t("The dialog could not be shown"))
              useCommands.getState().setPalette(false)
            }}
          >
            <Suspense fallback={null}>
              <CommandPalette />
            </Suspense>
          </ErrorBoundary>
        ) : null}
        {shortcutsLoaded ? (
          <ErrorBoundary
            fallback={null}
            resetKey={shortcutsOpen}
            onError={() => {
              retryFailedLoads()
              toast.error(t("The dialog could not be shown"))
              useShortcutsHelp.getState().setOpen(false)
            }}
          >
            <Suspense fallback={null}>
              <ShortcutsDialog />
            </Suspense>
          </ErrorBoundary>
        ) : null}
        <NetworksDrawerHost />
        <AppToaster />
        <ServerControlHost />
      </TooltipProvider>
      </IconDefaults>
    </DirectionProvider>
  )
}

export function App() {
  return (
    <ErrorBoundary>
      <AppShell />
    </ErrorBoundary>
  )
}
