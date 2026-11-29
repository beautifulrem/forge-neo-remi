import { beforeEach, describe, expect, it, vi } from "vitest"

const helpers = vi.hoisted(() => ({ resetForm: vi.fn(), resetLosesWork: vi.fn() }))
vi.mock("./run-helpers", () => helpers)
const ui = vi.hoisted(() => ({ hasStoredPreferences: vi.fn(), resetPreferences: vi.fn() }))
vi.mock("./ui-reset", () => ui)

const { requestReset, resetAll, useResetRequest } = await import("./reset-request")

describe("requestReset", () => {
  beforeEach(() => {
    helpers.resetForm.mockReset()
    helpers.resetLosesWork.mockReset()
    ui.hasStoredPreferences.mockReset().mockReturnValue(false)
    ui.resetPreferences.mockReset()
    useResetRequest.setState({ tab: null })
  })

  it("resets at once when nothing would be lost", () => {
    helpers.resetLosesWork.mockReturnValue(false)
    requestReset("txt2img")
    expect(helpers.resetLosesWork).toHaveBeenCalledWith("txt2img")
    expect(helpers.resetForm).toHaveBeenCalledWith("txt2img")
    // the theme, language and pane sizes go with the form (docs/remi-webui/usage.md, "Where Data Is Stored")
    expect(ui.resetPreferences).toHaveBeenCalledOnce()
    expect(useResetRequest.getState().tab).toBeNull()
  })

  it("asks first when prompts or images would be lost", () => {
    helpers.resetLosesWork.mockReturnValue(true)
    requestReset("img2img")
    expect(helpers.resetForm).not.toHaveBeenCalled()
    expect(ui.resetPreferences).not.toHaveBeenCalled()
    expect(useResetRequest.getState().tab).toBe("img2img")
  })

  it("asks first when a chosen theme, language or pane size would be lost", () => {
    helpers.resetLosesWork.mockReturnValue(false)
    ui.hasStoredPreferences.mockReturnValue(true)
    requestReset("txt2img")
    expect(helpers.resetForm).not.toHaveBeenCalled()
    expect(ui.resetPreferences).not.toHaveBeenCalled()
    expect(useResetRequest.getState().tab).toBe("txt2img")
  })

  it("resets the form and the browser's preferences together once confirmed", () => {
    resetAll("img2img")
    expect(helpers.resetForm).toHaveBeenCalledWith("img2img")
    expect(ui.resetPreferences).toHaveBeenCalledOnce()
  })
})
