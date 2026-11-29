import { afterEach, beforeEach, describe, expect, it } from "vitest"
import { DRAWER_WIDTH, TREE_WIDTH, useNetworksUi } from "@/features/networks/store"
import { useLocale } from "@/i18n"
import { APPEARANCE_KEY, useAppearance } from "@/lib/theme"
import { hasStoredPreferences, resetPreferences, useLayoutEpoch } from "./ui-reset"

const PANES_3 = "react-resizable-panels:remi-generate-3:params:stage:history"
const PANES_2 = "react-resizable-panels:remi-generate-2:params:stage"

// "Browser local storage | Draft form values, theme, language, pane sizes (reset via Generate →
// 'Reset all parameters')" (docs/remi-webui/usage.md): the reset cleared the form only.
describe("the browser's preferences reset with the form", () => {
  beforeEach(() => {
    resetPreferences()
    localStorage.clear()
  })
  afterEach(() => localStorage.clear())

  it("keeps nothing to reset in a fresh browser", () => {
    expect(hasStoredPreferences()).toBe(false)
  })

  it("resets the theme, language and pane sizes, and removes their keys", () => {
    useAppearance.getState().setTheme("light")
    useAppearance.getState().setAccent("teal")
    useAppearance.getState().setDensity("compact")
    useLocale.getState().setLocale("zh-CN")
    useNetworksUi.getState().setDrawerWidth(900)
    useNetworksUi.getState().setTreeWidth(300)
    useNetworksUi.getState().setPageForm("img2img")
    localStorage.setItem(PANES_3, JSON.stringify({ params: 40, stage: 40, history: 20 }))
    localStorage.setItem(PANES_2, JSON.stringify({ params: 50, stage: 50 }))
    expect(localStorage.getItem(APPEARANCE_KEY)).not.toBeNull()
    expect(localStorage.getItem("remi-locale")).not.toBeNull()
    expect(hasStoredPreferences()).toBe(true)
    const epoch = useLayoutEpoch.getState().epoch

    resetPreferences()

    expect(useAppearance.getState()).toMatchObject({ theme: "dark", themeChosen: false, density: "comfortable", accent: "blue" })
    expect(useLocale.getState().chosen).toBeNull()
    expect(localStorage.getItem(APPEARANCE_KEY)).toBeNull()
    expect(localStorage.getItem("remi-locale")).toBeNull()
    expect(localStorage.getItem(PANES_3)).toBeNull()
    expect(localStorage.getItem(PANES_2)).toBeNull()
    expect(useNetworksUi.getState()).toMatchObject({ drawerWidth: DRAWER_WIDTH.default, treeWidth: TREE_WIDTH.default, pageForm: "img2img" })
    // the mounted panes start again from their defaults
    expect(useLayoutEpoch.getState().epoch).toBe(epoch + 1)
    expect(hasStoredPreferences()).toBe(false)
  })

  it("leaves the mounted panes alone when no layout was kept", () => {
    const epoch = useLayoutEpoch.getState().epoch
    resetPreferences()
    expect(useLayoutEpoch.getState().epoch).toBe(epoch)
  })

  it("counts a pane layout left by Generate as a preference", () => {
    localStorage.setItem(PANES_2, JSON.stringify({ params: 50, stage: 50 }))
    expect(hasStoredPreferences()).toBe(true)
  })
})
