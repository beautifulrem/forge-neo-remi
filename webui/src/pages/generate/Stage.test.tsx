/** The stage on its own: what the empty viewfinder asks for, on a device with a keyboard or without one. */
import { QueryClientProvider } from "@tanstack/react-query"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { toast } from "sonner"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { api } from "@/api/endpoints"
import { ApiError } from "@/api/http"
import { models } from "@/api/mock/fixtures"
import { useProgress } from "@/api/progress"
import { keys, queryClient } from "@/api/queries"
import { useSession } from "@/features/gallery/session-store"
import { MODULES_HELP_URL } from "@/features/model-bar/model-options"
import { TOUCH_ONLY_QUERY } from "@/lib/use-media-query"
import { bootstrapWith } from "@/test/api-fixtures"
import { Stage } from "./Stage"

/** Makes `matchMedia` match the given queries (jsdom matches none). */
function mediaMatching(...queries: string[]) {
  vi.spyOn(window, "matchMedia").mockImplementation(
    (query: string) =>
      ({
        matches: queries.includes(query),
        media: query,
        onchange: null,
        addEventListener: () => {},
        removeEventListener: () => {},
        addListener: () => {},
        removeListener: () => {},
        dispatchEvent: () => false,
      }) as MediaQueryList,
  )
}

function renderStage() {
  render(
    <QueryClientProvider client={queryClient}>
      <Stage tab="txt2img" onOpenViewer={() => {}} />
    </QueryClientProvider>,
  )
}

describe("Stage", () => {
  beforeEach(() => {
    queryClient.setQueryData(keys.app, bootstrapWith({}))
    useSession.getState().clear()
  })
  afterEach(() => {
    vi.restoreAllMocks()
    queryClient.clear()
    useProgress.setState({ running: null, owned: {} })
  })

  it("asks for the keyboard shortcut where there is a keyboard", () => {
    renderStage()
    expect(screen.getByText(/^Write a prompt, then press (Ctrl\+Enter|⌘Enter|⌘↩) to generate$/)).toBeInTheDocument()
  })

  // A phone was told to press ⌘Enter (or Ctrl+Enter), keys it does not have.
  it("asks for a tap on Generate on a touch screen without a keyboard", () => {
    mediaMatching(TOUCH_ONLY_QUERY)
    renderStage()
    expect(screen.getByText("Write a prompt, then tap Generate")).toBeInTheDocument()
    expect(screen.queryByText(/press|⌘|Ctrl/)).toBeNull()
  })

  describe("while this tab's job runs", () => {
    beforeEach(() => useProgress.setState({ running: { jobId: "job-1", step: 6, steps: 20, eta: 12 }, owned: { "job-1": "txt2img" } }))
    const overlay = () => screen.getByRole("progressbar", { name: "Generation progress" }).closest<HTMLElement>("[data-slot=stage-progress]")!

    it("lays the progress over the lower part of the stage", () => {
      renderStage()
      expect(overlay().dataset.placement).toBe("float")
      expect(overlay()).toHaveTextContent("30%")
    })

    // Held sideways (844×390) the stage is short, and the progress block over its lower part covered
    // the middle of the picture: in a short window it is a strip along the bottom edge.
    it("keeps the progress to a strip along the bottom edge in a short window", () => {
      mediaMatching("(max-height: 32rem)")
      renderStage()
      expect(overlay().dataset.placement).toBe("edge")
      expect(overlay().className.split(/\s+/)).toEqual(expect.arrayContaining(["inset-x-0", "bottom-0"]))
      expect(overlay()).toHaveTextContent("30%")
      expect(overlay()).toHaveTextContent("ETA")
    })

    it("keeps the waiting message instead of checkpoint setup copy even when checkpoints is empty", () => {
      queryClient.setQueryData(keys.models, { ...models, checkpoints: [] })
      renderStage()
      expect(screen.getByText("Waiting for the first preview…")).toBeInTheDocument()
      expect(screen.queryByText("No checkpoints installed")).toBeNull()
    })
  })

  describe("when zero checkpoints are installed", () => {
    const emptyModels = { ...models, checkpoints: [] }

    it("shows setup guidance, help link, and Refresh instead of the prompt shortcut", () => {
      queryClient.setQueryData(keys.models, emptyModels)
      renderStage()
      expect(screen.getByText("No checkpoints installed")).toBeInTheDocument()
      expect(screen.getByText(/models\/Stable-diffusion/)).toBeInTheDocument()
      expect(screen.queryByText(/Write a prompt/)).toBeNull()
      const link = screen.getByRole("link", { name: "Where to get them" })
      expect(link).toHaveAttribute("href", MODULES_HELP_URL)
      expect(link).toHaveAttribute("target", "_blank")
      expect(link.getAttribute("rel")).toContain("noopener")
      expect(link.getAttribute("rel")).toContain("noreferrer")
      expect(screen.getByRole("button", { name: "Refresh" })).toBeEnabled()
    })

    it("refreshes models on click, keeps Refresh pending until the models refetch finishes, and returns to the prompt hint once checkpoints appear", async () => {
      queryClient.setQueryData(keys.models, emptyModels)
      let resolveRefresh: (value: { ok: boolean }) => void = () => {}
      let resolveModels: (value: typeof models) => void = () => {}
      const refreshSpy = vi.spyOn(api, "refreshModels").mockImplementation(() => new Promise((resolve) => (resolveRefresh = resolve)))
      const modelsSpy = vi.spyOn(api, "models").mockImplementation(() => new Promise((resolve) => (resolveModels = resolve)))
      renderStage()
      const refreshBtn = screen.getByRole("button", { name: "Refresh" })
      fireEvent.click(refreshBtn)

      await waitFor(() => expect(refreshBtn).toBeDisabled())
      expect(refreshBtn.querySelector(".animate-spin")).not.toBeNull()
      expect(refreshSpy).toHaveBeenCalledTimes(1)

      await act(async () => resolveRefresh({ ok: true }))
      await waitFor(() => expect(modelsSpy).toHaveBeenCalledTimes(1))
      expect(refreshBtn).toBeDisabled()
      expect(refreshBtn.querySelector(".animate-spin")).not.toBeNull()

      await act(async () => resolveModels(models))
      await waitFor(() => expect(screen.getByText(/^Write a prompt, then press/)).toBeInTheDocument())
      expect(screen.queryByText("No checkpoints installed")).toBeNull()
    })

    it("shows an inline Retry state when the models refetch fails with cached empty checkpoints, and recovers on retry", async () => {
      queryClient.setQueryData(keys.models, emptyModels)
      vi.spyOn(api, "refreshModels").mockResolvedValue({ ok: true })
      const modelsSpy = vi.spyOn(api, "models").mockRejectedValue(new ApiError(404, "boom")) // a 4xx is not retried
      renderStage()
      fireEvent.click(screen.getByRole("button", { name: "Refresh" }))

      const alert = await screen.findByRole("alert")
      expect(alert).toHaveTextContent("Could not load the models")
      expect(screen.queryByText(/Write a prompt/)).toBeNull()

      let resolveRetry: (value: typeof models) => void = () => {}
      modelsSpy.mockImplementation(() => new Promise((resolve) => (resolveRetry = resolve)))
      const retry = screen.getByRole("button", { name: "Retry" })
      fireEvent.click(retry)
      await waitFor(() => expect(retry).toHaveAttribute("aria-disabled", "true"))

      // Recovering with still-empty checkpoints returns to setup guidance + Refresh (not a dead end)
      await act(async () => resolveRetry(emptyModels))
      await waitFor(() => expect(screen.queryByRole("alert")).toBeNull())
      expect(screen.getByText("No checkpoints installed")).toBeInTheDocument()
      expect(screen.getByRole("button", { name: "Refresh" })).toBeEnabled()
    })

    it("shows an error toast and re-enables Refresh when refreshing fails", async () => {
      queryClient.setQueryData(keys.models, emptyModels)
      vi.spyOn(api, "refreshModels").mockRejectedValue(new ApiError(500, "disk error"))
      const errorToast = vi.spyOn(toast, "error").mockImplementation(() => "")
      renderStage()
      const refreshBtn = screen.getByRole("button", { name: "Refresh" })
      fireEvent.click(refreshBtn)

      await waitFor(() => expect(errorToast).toHaveBeenCalledWith("Could not refresh", expect.objectContaining({ description: expect.any(String) })))
      await waitFor(() => expect(refreshBtn).toBeEnabled())
    })

    it("does not flash setup guidance while models are still loading", () => {
      vi.spyOn(api, "models").mockImplementation(() => new Promise(() => {}))
      renderStage()
      expect(screen.queryByText("No checkpoints installed")).toBeNull()
      expect(screen.getByText(/^Write a prompt, then press/)).toBeInTheDocument()
    })
  })
})
