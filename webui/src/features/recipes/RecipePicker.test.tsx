import { QueryClientProvider } from "@tanstack/react-query"
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { tabSchema } from "@/api/mock/fixtures"
import { queryClient } from "@/api/queries"
import { getFormStore } from "@/ui/form-store"
import { tabOwners } from "@/ui/tab"
import type { Recipe } from "@/api/types"
import { RECIPES_HREF } from "./capture"
import { RecipePicker } from "./RecipePicker"

const TXT: Recipe = {
  id: "r-txt",
  name: "Turbo 8-step",
  description: "",
  model_family: "qwen21",
  capabilities: [],
  tab: "txt2img",
  core_patch: { cfg_scale: 1 },
  scripts_patch: { sampler: { steps: 8 } },
  tags: [],
  created_at: "2026-11-22T00:00:00Z",
  updated_at: "2026-11-22T00:00:00Z",
}
const IMG: Recipe = { ...TXT, id: "r-img", name: "Repaint gently", tab: "img2img", core_patch: { cfg_scale: 4, mask_blur: 9 }, scripts_patch: {} }

const json = (body: unknown) => Response.json(body)

describe("Generate's Recipes picker", () => {
  let applied: { id: string; body: { tab?: string } }[]
  let listed: number
  beforeEach(() => {
    getFormStore("txt2img").getState().load(tabOwners(tabSchema("txt2img")))
    applied = []
    listed = 0
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const request = input as Request
      const url = new URL(request.url, "http://x")
      const apply = /\/recipes\/([^/]+)\/apply$/.exec(url.pathname)
      if (apply) {
        const body = JSON.parse(await request.clone().text()) as { tab?: string }
        applied.push({ id: apply[1]!, body })
        const recipe = apply[1] === IMG.id ? IMG : TXT
        return json({ recipe, tab: body.tab, patch: {}, core: recipe.core_patch, scripts: recipe.scripts_patch, conflicts: {}, warnings: [] })
      }
      if (url.pathname.endsWith("/recipes")) {
        listed++
        return json({ items: [IMG, TXT], total: 2 })
      }
      return json({})
    })
  })
  afterEach(() => {
    vi.restoreAllMocks()
    queryClient.clear()
  })

  const renderPicker = () =>
    render(
      <QueryClientProvider client={queryClient}>
        <RecipePicker tab="txt2img" />
      </QueryClientProvider>,
    )

  it("loads the recipes only when opened, this form's first", async () => {
    renderPicker()
    await new Promise((resolve) => setTimeout(resolve, 20))
    expect(listed).toBe(0)
    fireEvent.click(screen.getByRole("button", { name: "Recipes" }))
    const list = await screen.findByRole("list", { name: "Recipes" })
    expect(listed).toBe(1)
    const names = within(list)
      .getAllByRole("button")
      .map((button) => button.textContent)
    expect(names[0]).toContain("Turbo 8-step")
    expect(names[1]).toContain("Repaint gently")
    expect(screen.getByText("Manage recipes").closest("a")).toHaveAttribute("href", RECIPES_HREF)
  })

  it("applies the chosen recipe onto the form in view through the server and closes", async () => {
    const { toast } = await import("sonner")
    const success = vi.spyOn(toast, "success")
    renderPicker()
    fireEvent.click(screen.getByRole("button", { name: "Recipes" }))
    fireEvent.click(await screen.findByRole("button", { name: /Turbo 8-step/ }))
    await waitFor(() => expect(getFormStore("txt2img").getState().values.core?.cfg_scale).toBe(1))
    expect(getFormStore("txt2img").getState().values.sampler?.steps).toBe(8)
    expect(applied).toEqual([{ id: "r-txt", body: expect.objectContaining({ tab: "txt2img" }) }])
    expect(success).toHaveBeenCalledWith("Recipe “Turbo 8-step” applied (2 params)", expect.anything())
    await waitFor(() => expect(screen.queryByRole("list", { name: "Recipes" })).not.toBeInTheDocument())
  })

  // A recipe captured on img2img applied on txt2img: the current form is the target, and a value the
  // form does not have (the mask blur) is not counted as applied.
  it("applies a recipe of the other form onto this one, counting only what the form took", async () => {
    const { toast } = await import("sonner")
    const success = vi.spyOn(toast, "success")
    const failed = vi.spyOn(toast, "error")
    renderPicker()
    fireEvent.click(screen.getByRole("button", { name: "Recipes" }))
    fireEvent.click(await screen.findByRole("button", { name: /Repaint gently/ }))
    await waitFor(() => expect(success).toHaveBeenCalled())
    expect(failed).not.toHaveBeenCalled()
    expect(applied[0]!.body.tab).toBe("txt2img")
    expect(getFormStore("txt2img").getState().values.core?.cfg_scale).toBe(4)
    expect(getFormStore("txt2img").getState().values.core?.mask_blur).toBeUndefined()
    expect(success).toHaveBeenCalledWith("Recipe “Repaint gently” applied (1 param)", expect.anything())
  })

  it("displays human-readable preset labels and falls back to raw values for unknown families", async () => {
    const items: Recipe[] = [
      { ...TXT, id: "r-qwen", name: "Qwen Fast", model_family: "qwen21" },
      { ...TXT, id: "r-klein", name: "Flux 2 Clean", model_family: "klein" },
      { ...TXT, id: "r-zit", name: "ZIT Turbo", model_family: "zit" },
      { ...TXT, id: "r-custom", name: "Custom Family", model_family: "custom-arch" },
    ]
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = new URL((input as Request).url, "http://x")
      if (url.pathname.endsWith("/recipes")) return json({ items, total: items.length })
      return json({})
    })

    renderPicker()
    fireEvent.click(screen.getByRole("button", { name: "Recipes" }))
    const list = await screen.findByRole("list", { name: "Recipes" })
    const qwen = within(list).getByRole("button", { name: /Qwen Fast/ })
    const klein = within(list).getByRole("button", { name: /Flux 2 Clean/ })
    const zit = within(list).getByRole("button", { name: /ZIT Turbo/ })
    const custom = within(list).getByRole("button", { name: /Custom Family/ })

    expect(qwen).toHaveTextContent("Qwen-Image 2.1")
    expect(qwen).not.toHaveTextContent("qwen21")
    expect(klein).toHaveTextContent("Flux.2")
    expect(klein).not.toHaveTextContent("klein")
    expect(zit).toHaveTextContent("Z-Image Turbo")
    expect(zit).not.toHaveTextContent("zit")
    expect(custom).toHaveTextContent("custom-arch")
  })
})
