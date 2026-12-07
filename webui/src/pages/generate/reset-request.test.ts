import { beforeEach, describe, expect, it, vi } from "vitest"
import { useAppearance } from "@/lib/theme"
import { getFormStore } from "@/ui/form-store"

const actions = vi.hoisted(() => ({ resetOwners: vi.fn() }))
vi.mock("@/ui/actions", async (orig) => ({ ...(await orig<typeof import("@/ui/actions")>()), ...actions }))

const { requestReset, resetAll, resetPreferences, useResetRequest } = await import("./ui-reset")

describe("requestReset", () => {
  beforeEach(() => {
    actions.resetOwners.mockReset()
    localStorage.clear()
    resetPreferences()
    getFormStore("txt2img").setState({ values: { core: {} }, defaults: { core: { prompt: "" } } })
    getFormStore("img2img").setState({ values: { core: {} }, defaults: { core: { prompt: "" } } })
    useResetRequest.setState({ tab: null })
  })

  it("resets at once when nothing would be lost", () => {
    requestReset("txt2img")
    expect(actions.resetOwners).toHaveBeenCalledWith(expect.objectContaining({ tab: "txt2img" }), ["core"])
    expect(useResetRequest.getState().tab).toBeNull()
  })

  it("asks first when prompts or images would be lost", () => {
    getFormStore("img2img").setState({ values: { core: { prompt: "a cat" } } })
    requestReset("img2img")
    expect(actions.resetOwners).not.toHaveBeenCalled()
    expect(useResetRequest.getState().tab).toBe("img2img")
  })

  it("asks first when a chosen theme, language or pane size would be lost", () => {
    useAppearance.setState({ themeChosen: true, theme: "light" })
    requestReset("txt2img")
    expect(actions.resetOwners).not.toHaveBeenCalled()
    expect(useResetRequest.getState().tab).toBe("txt2img")
    expect(useAppearance.getState().themeChosen).toBe(true)
  })

  it("resets the form and the browser's preferences together once confirmed", () => {
    useAppearance.setState({ themeChosen: true, theme: "light" })
    resetAll("img2img")
    expect(actions.resetOwners).toHaveBeenCalledWith(expect.objectContaining({ tab: "img2img" }), ["core"])
    expect(useAppearance.getState().themeChosen).toBe(false)
  })
})
