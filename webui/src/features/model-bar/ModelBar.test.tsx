import { QueryClientProvider } from "@tanstack/react-query"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { toast } from "sonner"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { api } from "@/api/endpoints"
import { ApiError } from "@/api/http"
import { bootstrap, models } from "@/api/mock/fixtures"
import { useProgress } from "@/api/progress"
import { keys, queryClient } from "@/api/queries"
import { i18n } from "@/i18n"
import zhCN from "@/locales/zh-CN.json"
import { navigate } from "@/app/router"
import { getFormStore } from "@/ui/form-store"
import ModelBar, { MODULES_HELP_URL } from "./ModelBar"
import { WorkerHealthPill } from "./WorkerHealthPill"

function renderBar() {
  return render(
    <QueryClientProvider client={queryClient}>
      <ModelBar />
    </QueryClientProvider>,
  )
}

/** The picker's own trigger (the narrow-header popover holds a second one once open). */
// named by its full name, then the text it shows (the count)
const modulesTriggers = () => screen.getAllByRole("button", { name: /^VAE \/ Text encoders/ })

describe("model bar modules picker", () => {
  let patch: ReturnType<typeof vi.spyOn>
  beforeEach(() => {
    queryClient.setQueryData(keys.app, structuredClone(bootstrap))
    queryClient.setQueryData(keys.models, models)
    patch = vi.spyOn(api, "patchOptions").mockResolvedValue({} as never)
    vi.spyOn(api, "app").mockResolvedValue(structuredClone(bootstrap))
  })
  afterEach(() => {
    vi.restoreAllMocks()
    queryClient.clear()
  })

  it("applies the selection once, when the picker closes", async () => {
    renderBar()
    fireEvent.click(modulesTriggers()[0]!)
    fireEvent.click(await screen.findByRole("checkbox", { name: "ae.safetensors" }))
    fireEvent.click(screen.getByRole("checkbox", { name: "clip_l.safetensors" }))
    expect(patch).not.toHaveBeenCalled()
    fireEvent.keyDown(screen.getByRole("checkbox", { name: "ae.safetensors" }), { key: "Escape" })
    await waitFor(() => expect(patch).toHaveBeenCalledTimes(1))
    expect(patch).toHaveBeenCalledWith({ forge_additional_modules: ["ae.safetensors", "clip_l.safetensors"] })
  })

  it("keeps a selection made in the narrow header's popover when everything closes at once", async () => {
    const { unmount } = renderBar()
    fireEvent.click(screen.getByRole("button", { name: "Model settings" }))
    // The nested picker inside the settings popover.
    await waitFor(() => expect(modulesTriggers()).toHaveLength(2))
    fireEvent.click(modulesTriggers()[1]!)
    fireEvent.click(await screen.findByRole("checkbox", { name: "qwen_image_vae.safetensors" }))
    // The page goes away (or the outer popover unmounts its content) without the picker closing itself.
    unmount()
    expect(patch).toHaveBeenCalledTimes(1)
    expect(patch).toHaveBeenCalledWith({ forge_additional_modules: ["qwen_image_vae.safetensors"] })
  })

  it("leaves room under the last row for its checkbox's hit box, so a list that fits does not scroll", async () => {
    renderBar()
    fireEvent.click(modulesTriggers()[0]!)
    const list = (await screen.findByRole("checkbox", { name: "ae.safetensors" })).closest("[role=group]")!
    // a 28 px row, the checkbox's 32 px after: box centred on it: 2 px past the row
    expect(list).toHaveClass("pb-0.5")
  })

  it("keeps the list at least 96 px tall when the popover is short, but no taller than a short list", async () => {
    renderBar()
    fireEvent.click(modulesTriggers()[0]!)
    const list = (await screen.findByRole("checkbox", { name: "ae.safetensors" })).closest("[role=group]")!
    // the help text below scrolls with the popover instead of squeezing the list to a row and a half
    expect(list).toHaveClass("min-h-24")
    fireEvent.change(screen.getByRole("textbox", { name: "Search modules" }), { target: { value: "ae.safe" } })
    expect(list).not.toHaveClass("min-h-24")
  })

  it("writes nothing when the selection did not change", async () => {
    const { unmount } = renderBar()
    fireEvent.click(modulesTriggers()[0]!)
    const box = await screen.findByRole("checkbox", { name: "ae.safetensors" })
    fireEvent.click(box)
    fireEvent.click(box)
    unmount()
    expect(patch).not.toHaveBeenCalled()
  })

  it("says what the modules are for and links to where to get them", async () => {
    renderBar()
    fireEvent.click(modulesTriggers()[0]!)
    const link = await screen.findByRole("link", { name: "Where to get them" })
    expect(link).toHaveAttribute("href", MODULES_HELP_URL)
    expect(link).toHaveAttribute("target", "_blank")
    expect(link.getAttribute("rel")).toContain("noopener")
    expect(screen.getByText(/Checkpoints without a built-in VAE or text encoder/)).toBeVisible()
  })
})

describe("model bar when the model list does not load", () => {
  beforeEach(() => {
    queryClient.setQueryData(keys.app, structuredClone(bootstrap))
    vi.spyOn(api, "app").mockResolvedValue(structuredClone(bootstrap))
  })
  afterEach(() => {
    vi.restoreAllMocks()
    queryClient.clear()
  })

  it("says the models could not load and loads them again on retry, instead of an empty picker", async () => {
    const list = vi.spyOn(api, "models").mockRejectedValue(new ApiError(404, "boom"))
    renderBar()
    const retry = await screen.findByRole("button", { name: /Could not load the models/ })
    list.mockResolvedValue(models)
    fireEvent.click(retry)
    await waitFor(() => expect(screen.queryByRole("button", { name: /Could not load the models/ })).toBeNull())
    expect(screen.getByRole("combobox", { name: "Checkpoint" })).toBeTruthy()
  })

  it("keeps the current model in view and names the failure in the retry's title", async () => {
    vi.spyOn(api, "models").mockRejectedValue(new ApiError(404, "boom")) // a 4xx is not retried
    renderBar()
    const retry = await screen.findByRole("button", { name: /Could not load the models/ })
    expect(retry).toHaveAttribute("title", "Could not load the models · It is no longer there. · Retry")
    expect(retry).toHaveTextContent("animagine-xl-4.0")
  })

  it("shows the retry is under way, then gives the focus to the picker it brought", async () => {
    const list = vi.spyOn(api, "models").mockRejectedValue(new ApiError(404, "boom"))
    renderBar()
    const retry = await screen.findByRole("button", { name: /Could not load the models/ })
    let answer: (value: typeof models) => void = () => {}
    list.mockImplementation(() => new Promise((resolve) => (answer = resolve)))
    retry.focus()
    fireEvent.click(retry)
    await waitFor(() => expect(retry).toHaveAttribute("aria-disabled", "true"))
    expect(document.activeElement).toBe(retry)
    // a second press while it runs asks nothing more
    fireEvent.click(retry)
    expect(list).toHaveBeenCalledTimes(2)
    await act(async () => answer(models))
    await waitFor(() => expect(document.activeElement).toBe(screen.getByRole("combobox", { name: "Checkpoint" })))
  })

  it("shows the failure in the modules picker too, with a retry", async () => {
    vi.spyOn(api, "models").mockRejectedValue(new ApiError(404, "boom"))
    renderBar()
    await screen.findByRole("button", { name: /Could not load the models/ })
    fireEvent.click(modulesTriggers()[0]!)
    const alert = await screen.findByRole("alert")
    expect(alert.textContent).toContain("Retry")
    expect(screen.queryByText("No modules found")).toBeNull()
  })

  // A retry of a list that never loaded went back to "pending": the failure and its Retry gave way
  // to "Loading…" under the focus, and came back if the retry failed again.
  it("keeps the modules picker's failure while its retry runs, with the Retry busy", async () => {
    const list = vi.spyOn(api, "models").mockRejectedValue(new ApiError(404, "boom"))
    renderBar()
    const checkpoint = await screen.findByRole("button", { name: /Could not load the models/ })
    fireEvent.click(modulesTriggers()[0]!)
    const alert = await screen.findByRole("alert")
    let answer: (value: typeof models) => void = () => {}
    list.mockImplementation(() => new Promise((resolve) => (answer = resolve)))
    const retry = within(alert).getByRole("button", { name: "Retry" })
    fireEvent.click(retry)
    await waitFor(() => expect(retry).toHaveAttribute("aria-disabled", "true"))
    expect(alert).toBeInTheDocument()
    expect(alert).toHaveTextContent("Could not load the models")
    expect(screen.queryByText("Loading…")).toBeNull()
    // the checkpoint picker's failure still names what failed
    expect(checkpoint).toHaveAttribute("title", "Could not load the models · It is no longer there. · Retry")
    await act(async () => answer(models))
    await waitFor(() => expect(screen.queryByRole("alert")).toBeNull())
  })

  it("says the modules are loading while the model list is on its way, not that there are none", async () => {
    vi.spyOn(api, "models").mockImplementation(() => new Promise(() => {})) // a slow server
    renderBar()
    fireEvent.click(modulesTriggers()[0]!)
    expect(await screen.findByText("Loading…")).toBeInTheDocument()
    expect(screen.queryByText("No modules found")).toBeNull()
  })
})

describe("worker health pill single-status-dot rule", () => {
  afterEach(() => {
    vi.restoreAllMocks()
    queryClient.clear()
  })

  it("stays quiet monochrome when healthy and only renders an alert dot when degraded", async () => {
    queryClient.setQueryData(["workers"], {
      mode: "inprocess",
      workers: [{ worker_id: "w0", state: "ready", device: "mps" }],
    })
    const { container, rerender } = render(
      <QueryClientProvider client={queryClient}>
        <WorkerHealthPill />
      </QueryClientProvider>,
    )
    expect(screen.getByRole("button", { name: /^Worker status/ })).toHaveTextContent("MPS")
    expect(container.querySelector('[data-slot="worker-alert-dot"]')).toBeNull()

    queryClient.setQueryData(["workers"], {
      mode: "pool",
      workers: [
        { worker_id: "w0", state: "ready", device: "cuda:0" },
        { worker_id: "w1", state: "crashed", device: "cuda:1" },
      ],
    })
    rerender(
      <QueryClientProvider client={queryClient}>
        <WorkerHealthPill />
      </QueryClientProvider>,
    )
    expect(screen.getByRole("button", { name: /^Worker status/ })).toHaveTextContent("1/2 GPU")
    expect(container.querySelector('[data-slot="worker-alert-dot"]')).not.toBeNull()
  })
})

describe("worker health pill states", () => {
  afterEach(async () => {
    vi.restoreAllMocks()
    queryClient.clear()
    await act(() => i18n.changeLanguage("en"))
  })

  it("names each worker's state in the UI language", async () => {
    i18n.addResourceBundle("zh-CN", "chrome", zhCN, true, true)
    await act(() => i18n.changeLanguage("zh-CN"))
    queryClient.setQueryData(["workers"], { mode: "pool", workers: [{ worker_id: "w0", state: "idle", device: "cuda:0" }, { worker_id: "w1", state: "restarting", device: "cuda:1" }] })
    render(
      <QueryClientProvider client={queryClient}>
        <WorkerHealthPill />
      </QueryClientProvider>,
    )
    fireEvent.click(screen.getByRole("button", { name: new RegExp(`^${zhCN["Worker status"]}`) }))
    const workers = await screen.findByRole("dialog")
    expect(within(workers).getByText(zhCN["Idle"])).toBeInTheDocument()
    expect(within(workers).getByText(zhCN["Restarting"])).toBeInTheDocument()
    expect(within(workers).queryByText("idle")).toBeNull()
  })
})

// The server's only stage is "loading": the zh UI showed lowercase English "loading" in the pill
// and in both live regions on every model switch.
describe("model bar loading stage", () => {
  afterEach(() => {
    useProgress.setState({ modelLoading: null })
    queryClient.clear()
  })

  it("names the stage in the UI language", async () => {
    queryClient.setQueryData(keys.app, structuredClone(bootstrap))
    queryClient.setQueryData(keys.models, models)
    useProgress.setState({ modelLoading: { stage: "loading", model: "x" } })
    renderBar()
    const statuses = await screen.findAllByRole("status")
    expect(statuses.some((status) => status.textContent === "Loading")).toBe(true)
    expect(statuses.some((status) => status.textContent === "loading")).toBe(false)
  })
})

describe("model badges route reactivity", () => {
  beforeEach(() => {
    queryClient.setQueryData(keys.app, structuredClone(bootstrap))
    queryClient.setQueryData(keys.models, models)
    vi.spyOn(api, "app").mockResolvedValue(structuredClone(bootstrap))
  })
  afterEach(() => {
    getFormStore("txt2img").getState().setCapabilities(null)
    getFormStore("img2img").getState().setCapabilities(null)
    vi.restoreAllMocks()
    queryClient.clear()
  })

  it("updates capability badges immediately when navigating between txt2img and img2img", async () => {
    getFormStore("txt2img").getState().setCapabilities({
      preset: "xl",
      dit_name: null,
      engine_label: "SDXL",
      capabilities: [],
      max_references: 0,
      reference_slot_format: null,
      supports_rgba: false,
      supports_control_blocks: false,
      badges: ["Diffusers"],
    })
    getFormStore("img2img").getState().setCapabilities({
      preset: "qwen21",
      dit_name: "qwen21",
      engine_label: "Qwen-Image-2.1",
      capabilities: ["rgba_output"],
      max_references: 10,
      reference_slot_format: "<image_{i}>",
      supports_rgba: true,
      supports_control_blocks: true,
      badges: ["Turbo", "RGBA"],
    })

    act(() => navigate({ name: "generate", tab: "txt2img" }))
    renderBar()
    const badges = document.querySelector('[data-slot="model-badges"]') as HTMLElement
    expect(badges).toHaveTextContent("Diffusers")
    expect(badges).not.toHaveTextContent("RGBA")

    act(() => navigate({ name: "generate", tab: "img2img" }))
    await waitFor(() => {
      const updated = document.querySelector('[data-slot="model-badges"]') as HTMLElement
      expect(updated).toHaveTextContent("Turbo")
      expect(updated).toHaveTextContent("RGBA")
      expect(updated).not.toHaveTextContent("Diffusers")
    })
  })

  // From 1280 to 1535 px the header showed no badge at all (inline from 2xl only, the popover listing
  // them below xl only), and from 1536 px a fourth badge could not be seen anywhere.
  it("reaches every badge at every width: the first inline, the rest through a +N popover", async () => {
    getFormStore("txt2img").getState().setCapabilities({
      preset: "qwen21",
      dit_name: "qwen21",
      engine_label: "Qwen-Image-2.1",
      capabilities: [],
      max_references: 0,
      reference_slot_format: null,
      supports_rgba: true,
      supports_control_blocks: true,
      badges: ["GGUF", "FP8", "Turbo", "RGBA", "Control"],
    })
    act(() => navigate({ name: "generate", tab: "txt2img" }))
    renderBar()
    const badges = document.querySelector('[data-slot="model-badges"]') as HTMLElement
    // inline from xl (1280 px), where the header has the room; below it the model settings popover lists them
    expect(badges).toHaveClass("hidden", "xl:flex")
    const inline = [...badges.querySelectorAll(":scope > span")]
    expect(inline.map((span) => span.textContent)).toEqual(["GGUF", "FP8", "Turbo"])
    expect(inline[0]).not.toHaveClass("hidden")
    expect(inline[1]).toHaveClass("hidden", "2xl:inline-flex")
    // one "+N" per width: +4 beside the one badge below 2xl, +2 beside the three from 2xl
    const narrow = within(badges).getByRole("button", { name: "All model capabilities (+4)" })
    const wide = within(badges).getByRole("button", { name: "All model capabilities (+2)" })
    expect(narrow).toHaveClass("2xl:hidden")
    expect(wide).toHaveClass("hidden", "2xl:inline-flex")
    fireEvent.click(narrow)
    const popover = await screen.findByRole("dialog", { name: "All model capabilities" })
    for (const label of ["GGUF", "FP8", "Turbo", "RGBA", "Control"]) expect(within(popover).getByText(label)).toBeInTheDocument()
  })

  it("shows no +N when every badge fits inline", () => {
    getFormStore("txt2img").getState().setCapabilities({
      preset: "xl",
      dit_name: null,
      engine_label: "SDXL",
      capabilities: [],
      max_references: 0,
      reference_slot_format: null,
      supports_rgba: false,
      supports_control_blocks: false,
      badges: ["Diffusers"],
    })
    act(() => navigate({ name: "generate", tab: "txt2img" }))
    renderBar()
    const badges = document.querySelector('[data-slot="model-badges"]') as HTMLElement
    expect(within(badges).queryByRole("button")).toBeNull()
  })
})

describe("checkpoint picker when zero checkpoints are installed", () => {
  const emptyModels = { ...models, checkpoints: [] }
  const emptyBootstrap = () => {
    const copy = structuredClone(bootstrap)
    copy.options.sd_model_checkpoint = ""
    return copy
  }

  beforeEach(() => {
    queryClient.setQueryData(keys.app, emptyBootstrap())
    vi.spyOn(api, "app").mockResolvedValue(emptyBootstrap())
  })
  afterEach(() => {
    vi.restoreAllMocks()
    queryClient.clear()
  })

  it("shows No checkpoints in the trigger and setup guidance with help link and Refresh inside the popup", async () => {
    queryClient.setQueryData(keys.models, emptyModels)
    renderBar()
    const trigger = screen.getByRole("combobox", { name: "Checkpoint" })
    expect(trigger).toHaveTextContent("No checkpoints")
    fireEvent.click(trigger)
    const popup = await screen.findByRole("dialog", { name: "Checkpoint" })
    expect(within(popup).getByText("No checkpoints installed")).toBeInTheDocument()
    expect(within(popup).getByText(/models\/Stable-diffusion/)).toBeInTheDocument()
    expect(within(popup).queryByText("No matches")).toBeNull()
    const link = within(popup).getByRole("link", { name: "Where to get them" })
    expect(link).toHaveAttribute("href", MODULES_HELP_URL)
    expect(link).toHaveAttribute("target", "_blank")
    expect(link.getAttribute("rel")).toContain("noopener")
    expect(link.getAttribute("rel")).toContain("noreferrer")
    expect(within(popup).getByRole("button", { name: "Refresh" })).toBeEnabled()
  })

  it("refreshes models on click, keeps Refresh pending until the models refetch finishes, and transitions when checkpoints appear", async () => {
    queryClient.setQueryData(keys.models, emptyModels)
    let resolveRefresh: (value: { ok: boolean }) => void = () => {}
    let resolveModels: (value: typeof models) => void = () => {}
    const refreshSpy = vi.spyOn(api, "refreshModels").mockImplementation(() => new Promise((resolve) => (resolveRefresh = resolve)))
    const modelsSpy = vi.spyOn(api, "models").mockImplementation(() => new Promise((resolve) => (resolveModels = resolve)))
    renderBar()
    const trigger = screen.getByRole("combobox", { name: "Checkpoint" })
    fireEvent.click(trigger)
    const popup = await screen.findByRole("dialog", { name: "Checkpoint" })
    const refreshBtn = within(popup).getByRole("button", { name: "Refresh" })
    fireEvent.click(refreshBtn)

    await waitFor(() => expect(refreshBtn).toBeDisabled())
    expect(refreshBtn.querySelector(".animate-spin")).not.toBeNull()
    expect(refreshSpy).toHaveBeenCalledTimes(1)

    await act(async () => resolveRefresh({ ok: true }))
    await waitFor(() => expect(modelsSpy).toHaveBeenCalledTimes(1))
    // Refresh stays disabled with spinner while the dependent GET /models refetch is still in flight
    expect(refreshBtn).toBeDisabled()
    expect(refreshBtn.querySelector(".animate-spin")).not.toBeNull()

    await act(async () => resolveModels(models))
    await waitFor(() => expect(within(popup).queryByText("No checkpoints installed")).toBeNull())
    expect(trigger).toHaveTextContent("Select a checkpoint")
    expect(within(popup).getByText("animagine-xl-4.0.safetensors")).toBeInTheDocument()
  })

  it("shows an inline Retry state when the models refetch fails with cached empty checkpoints, and recovers on retry", async () => {
    queryClient.setQueryData(keys.models, emptyModels)
    vi.spyOn(api, "refreshModels").mockResolvedValue({ ok: true })
    const modelsSpy = vi.spyOn(api, "models").mockRejectedValue(new ApiError(404, "boom")) // a 4xx is not retried
    renderBar()
    fireEvent.click(screen.getByRole("combobox", { name: "Checkpoint" }))
    const popup = await screen.findByRole("dialog", { name: "Checkpoint" })
    fireEvent.click(within(popup).getByRole("button", { name: "Refresh" }))

    const retry = await screen.findByRole("button", { name: /Could not load the models/ })
    expect(retry).toHaveTextContent("Retry")

    let resolveRetry: (value: typeof models) => void = () => {}
    modelsSpy.mockImplementation(() => new Promise((resolve) => (resolveRetry = resolve)))
    fireEvent.click(retry)
    await waitFor(() => expect(retry).toHaveAttribute("aria-disabled", "true"))

    await act(async () => resolveRetry(models))
    await waitFor(() => expect(screen.queryByRole("button", { name: /Could not load the models/ })).toBeNull())
    expect(screen.getByRole("combobox", { name: "Checkpoint" })).toHaveTextContent("Select a checkpoint")
  })

  it("shows an error toast and re-enables Refresh when refreshing fails", async () => {
    queryClient.setQueryData(keys.models, emptyModels)
    vi.spyOn(api, "refreshModels").mockRejectedValue(new ApiError(500, "scan failed"))
    const errorToast = vi.spyOn(toast, "error").mockImplementation(() => "")
    renderBar()
    fireEvent.click(screen.getByRole("combobox", { name: "Checkpoint" }))
    const popup = await screen.findByRole("dialog", { name: "Checkpoint" })
    const refreshBtn = within(popup).getByRole("button", { name: "Refresh" })
    fireEvent.click(refreshBtn)

    await waitFor(() => expect(errorToast).toHaveBeenCalledWith("Could not refresh", expect.objectContaining({ description: expect.any(String) })))
    await waitFor(() => expect(refreshBtn).toBeEnabled())
  })

  it("does not show No checkpoints or setup guidance while models are still loading", async () => {
    vi.spyOn(api, "models").mockImplementation(() => new Promise(() => {}))
    renderBar()
    const trigger = screen.getByRole("combobox", { name: "Checkpoint" })
    expect(trigger).toHaveTextContent("Loading…")
    expect(trigger).not.toHaveTextContent("No checkpoints")
    fireEvent.click(trigger)
    const popup = await screen.findByRole("dialog", { name: "Checkpoint" })
    expect(within(popup).queryByText("No checkpoints installed")).toBeNull()
  })
})
