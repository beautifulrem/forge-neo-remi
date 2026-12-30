import { QueryClientProvider } from "@tanstack/react-query"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import type { ReactNode } from "react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { ApiError } from "@/api/http"
import { queryClient } from "@/api/queries"
import { i18n } from "@/i18n"
import zhCN from "@/locales/zh-CN.json"
import { type Favorite, type FavoritesPage, type HistoryItem, promptToolsApi } from "../api"
import { TEST_CONFIG } from "@/test/prompt-tools-fixtures"
import FavoritesPanel from "./FavoritesPanel"
import GeneratePanel from "./GeneratePanel"
import GroupsPanel from "./GroupsPanel"
import HistoryPanel from "./HistoryPanel"
import { groupTagText } from "./helpers"

const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>

const panelProps = (value: string, setValue = vi.fn()) => ({ value, setValue, kind: "positive" as const, label: "Prompt", disabled: false, config: TEST_CONFIG, close: vi.fn() })

afterEach(() => {
  vi.restoreAllMocks()
  queryClient.clear()
})

describe("quick tag groups", () => {
  it("write tags like an accepted completion", () => {
    expect(groupTagText("hanten_(clothes)", TEST_CONFIG.tags)).toBe("hanten \\(clothes\\)")
    expect(groupTagText("^_^", { ...TEST_CONFIG.tags, underscore_exclusions: ["^_^"] })).toBe("^_^")
    expect(groupTagText("long_hair", { ...TEST_CONFIG.tags, replace_underscores: false })).toBe("long_hair")
  })

  it("add an escaped tag and recognise it to remove it again", async () => {
    vi.spyOn(promptToolsApi, "groups").mockResolvedValue([{ name: "服装", groups: [{ name: "上衣", color: null, tags: [{ tag: "hanten_(clothes)", label: "半缠" }] }] }])
    const setValue = vi.fn()
    const { rerender } = render(<GroupsPanel {...panelProps("1girl", setValue)} />, { wrapper })
    const button = await screen.findByRole("button", { name: /半缠/ })
    expect(button).toHaveAttribute("aria-pressed", "false")
    fireEvent.click(button)
    expect(setValue).toHaveBeenLastCalledWith("1girl, hanten \\(clothes\\)")
    rerender(<GroupsPanel {...panelProps("1girl, hanten \\(clothes\\)", setValue)} />)
    expect(screen.getByRole("button", { name: /半缠/ })).toHaveAttribute("aria-pressed", "true")
    fireEvent.click(screen.getByRole("button", { name: /半缠/ }))
    expect(setValue).toHaveBeenLastCalledWith("1girl")
  }, 20_000)
})

describe("a panel whose list cannot load", () => {
  it("says what failed and retries instead of showing an empty list", async () => {
    const groups = vi.spyOn(promptToolsApi, "groups").mockRejectedValue(new Error("tag groups unavailable"))
    render(<GroupsPanel {...panelProps("")} />, { wrapper })
    const alert = await screen.findByRole("alert", {}, { timeout: 15_000 })
    expect(alert.textContent).not.toBe("")
    expect(screen.queryByText("No tag groups")).not.toBeInTheDocument()
    groups.mockResolvedValue([{ name: "服装", groups: [{ name: "上衣", color: null, tags: [{ tag: "hanten_(clothes)", label: "半缠" }] }] }])
    fireEvent.click(within(alert).getByRole("button", { name: "Retry" }))
    expect(await screen.findByRole("button", { name: /半缠/ })).toBeInTheDocument()
  }, 20_000)
})

const favorite = (id: string, text: string, fields: Partial<Favorite> = {}): Favorite => ({ id, collection_id: null, kind: "prompt", text, name: "", created: 0, position: 0, ...fields })

describe("favorites", () => {
  function setup() {
    vi.spyOn(promptToolsApi.collections, "list").mockResolvedValue([
      { id: null, name: "", created: 0, count: 1 },
      { id: "c1", name: "Faces", created: 0, count: 2 },
    ])
    const list = vi.spyOn(promptToolsApi.favorites, "list").mockImplementation(async (query): Promise<FavoritesPage> => {
      if (query.cursor) return { items: [favorite("f3", "third prompt")], next_cursor: null, total: 3 }
      return { items: [favorite("f1", "first prompt", { name: "First" }), favorite("f2", "smile, blush", { kind: "tags" })], next_cursor: "page2", total: 3 }
    })
    const update = vi.spyOn(promptToolsApi.favorites, "update").mockImplementation(async (id) => favorite(id, "x"))
    const setValue = vi.fn()
    const props = panelProps("1girl", setValue)
    render(<FavoritesPanel {...props} />, { wrapper })
    return { list, update, setValue, props }
  }

  it("asks the server for this prompt's kind and tag snippets, page by page", async () => {
    const { list } = setup()
    await screen.findByText("first prompt")
    expect(list).toHaveBeenCalledWith(expect.objectContaining({ kind: ["prompt", "tags"], collection: undefined, cursor: null }), expect.anything())
    fireEvent.click(screen.getByRole("button", { name: "Load more" }))
    await screen.findByText("third prompt")
    expect(list).toHaveBeenLastCalledWith(expect.objectContaining({ cursor: "page2" }), expect.anything())
    expect(screen.queryByRole("button", { name: "Load more" })).toBeNull()
  }, 20_000)

  it("uses a prompt, appends tags", async () => {
    const { setValue, props } = setup()
    fireEvent.click(await screen.findByRole("button", { name: /first prompt/ }))
    expect(setValue).toHaveBeenLastCalledWith("first prompt")
    expect(props.close).toHaveBeenCalled()
    fireEvent.click(screen.getByRole("button", { name: /smile, blush/ }))
    expect(setValue).toHaveBeenLastCalledWith("1girl, smile, blush")
  }, 20_000)

  it("moves a favorite to a collection from its menu", async () => {
    const { update } = setup()
    const row = (await screen.findByText("first prompt")).closest("li")!
    act(() => within(row).getByRole("button", { name: "Move to a collection" }).click())
    const target = await screen.findByRole("menuitemradio", { name: "Faces" })
    act(() => target.click())
    await waitFor(() => expect(update).toHaveBeenCalledWith("f1", { collection_id: "c1" }))
  }, 20_000)

  it("filters by collection", async () => {
    const { list } = setup()
    await screen.findByText("first prompt")
    act(() => screen.getByRole("combobox", { name: "Collection" }).click())
    const faces = await screen.findByRole("option", { name: "Faces (2)" })
    act(() => faces.click())
    await waitFor(() => expect(list).toHaveBeenLastCalledWith(expect.objectContaining({ collection: "c1" }), expect.anything()))
  }, 20_000)

  it("imports a file and links the export", async () => {
    setup()
    const imported = vi.spyOn(promptToolsApi.favorites, "import").mockResolvedValue({ added: 2 })
    await screen.findByText("first prompt")
    expect(screen.getByRole("link", { name: "Export favorites" })).toHaveAttribute("href", expect.stringContaining("/prompt-tools/favorites-export"))
    const input = document.querySelector<HTMLInputElement>('input[type="file"]')!
    const data = { version: 1, favorites: [{ text: "a" }, { text: "b" }] }
    const file = new File([JSON.stringify(data)], "favorites.json", { type: "application/json" })
    fireEvent.change(input, { target: { files: [file] } })
    await waitFor(() => expect(imported).toHaveBeenCalledWith(data))
  }, 20_000)

  // A name already taken is a 409, which read "It changed meanwhile; refresh and try again.": the
  // server says it with the sentence its body carries (translated by the server catalog).
  it("says a collection name is taken", async () => {
    const { toast } = await import("sonner")
    const error = vi.spyOn(toast, "error")
    setup()
    const detail = "a collection named Faces already exists"
    const taken = new ApiError(409, detail, { detail, template: "a collection named {{name}} already exists", params: { name: "Faces" } })
    vi.spyOn(promptToolsApi.collections, "create").mockRejectedValue(taken)
    await screen.findByText("first prompt")
    fireEvent.click(screen.getByRole("button", { name: "New collection" }))
    fireEvent.change(await screen.findByRole("textbox", { name: "New collection" }), { target: { value: "Faces" } })
    fireEvent.click(screen.getByRole("button", { name: "Save" }))
    await waitFor(() => expect(error).toHaveBeenLastCalledWith("Could not update the favorites", { description: detail }))
  }, 20_000)

  it("tells a file that is not a favorites export from an import the server refused", async () => {
    const { toast } = await import("sonner")
    const error = vi.spyOn(toast, "error")
    setup()
    const imported = vi.spyOn(promptToolsApi.favorites, "import").mockRejectedValue(new ApiError(413, "Request Entity Too Large"))
    await screen.findByText("first prompt")
    const input = document.querySelector<HTMLInputElement>('input[type="file"]')!
    fireEvent.change(input, { target: { files: [new File(["abc"], "notes.txt")] } })
    await waitFor(() => expect(error).toHaveBeenCalledWith("Not a favorites file", { description: "This file is not a favorites export." }))
    expect(imported).not.toHaveBeenCalled()
    fireEvent.change(input, { target: { files: [new File([JSON.stringify({ version: 1, favorites: [] })], "favorites.json")] } })
    await waitFor(() => expect(error).toHaveBeenLastCalledWith("Could not import favorites", { description: "The file is too large." }))
  }, 20_000)

  describe.each(["en", "zh-CN"] as const)("mutations and blank-name validation (%s)", (lang) => {
    const tLabel = (key: keyof typeof zhCN) => (lang === "zh-CN" ? zhCN[key] : key)

    beforeEach(async () => {
      if (lang === "zh-CN") {
        i18n.addResourceBundle("zh-CN", "chrome", zhCN, true, true)
        await act(() => i18n.changeLanguage("zh-CN"))
      }
    })

    afterEach(async () => {
      if (lang !== "en") await act(() => i18n.changeLanguage("en"))
    })

    it("blocks blank collection names, preserves input and focus on failure, and retries in place", async () => {
      const user = userEvent.setup()
      const { toast } = await import("sonner")
      const error = vi.spyOn(toast, "error").mockImplementation(() => "")
      const { list } = setup()
      let rejectFirst!: (err: unknown) => void
      const create = vi.spyOn(promptToolsApi.collections, "create").mockImplementationOnce(
        () => new Promise((_, reject) => { rejectFirst = reject }),
      )

      await screen.findByText("first prompt")
      await user.click(screen.getByRole("button", { name: tLabel("New collection") }))
      const input = await screen.findByRole("textbox", { name: tLabel("New collection") })
      const saveBtn = screen.getByRole("button", { name: tLabel("Save") })
      const cancelBtn = screen.getByRole("button", { name: tLabel("Cancel") })

      expect(saveBtn).toBeDisabled()
      expect(input).toHaveFocus()

      // Pressing Enter on an empty or whitespace-only name shows an inline alert without calling the API.
      await user.keyboard("{Enter}")
      expect(screen.getByRole("alert")).toHaveTextContent(tLabel("Enter a collection name."))
      expect(input).toHaveAttribute("aria-invalid", "true")
      expect(input).toHaveFocus()
      expect(create).not.toHaveBeenCalled()

      await user.type(input, "   ")
      expect(screen.queryByRole("alert")).toBeNull()
      expect(saveBtn).toBeDisabled()
      await user.keyboard("{Enter}")
      expect(screen.getByRole("alert")).toHaveTextContent(tLabel("Enter a collection name."))
      expect(create).not.toHaveBeenCalled()

      // Typing a valid name clears the alert and enables Save.
      await user.clear(input)
      await user.type(input, "Portraits")
      expect(screen.queryByRole("alert")).toBeNull()
      expect(input).not.toHaveAttribute("aria-invalid")
      expect(saveBtn).toBeEnabled()

      // Submit via Enter: form stays mounted, input is readOnly (keeping focus), and duplicate submits are blocked.
      await user.keyboard("{Enter}")
      expect(create).toHaveBeenCalledTimes(1)
      expect(create).toHaveBeenCalledWith("Portraits")
      expect(input).toHaveAttribute("readonly")
      expect(input).toHaveFocus()
      expect(saveBtn).toBeDisabled()
      expect(cancelBtn).toBeDisabled()
      await user.keyboard("{Enter}")
      expect(create).toHaveBeenCalledTimes(1)

      // On failure, typed text and keyboard focus remain intact for in-place retry.
      await act(async () => { rejectFirst(new ApiError(500, "disk full")) })
      await waitFor(() => expect(error).toHaveBeenCalledWith(tLabel("Could not update the favorites"), expect.anything()))
      expect(screen.getByRole("textbox", { name: tLabel("New collection") })).toHaveValue("Portraits")
      expect(input).not.toHaveAttribute("readonly")
      expect(input).toHaveFocus()
      expect(saveBtn).toBeEnabled()

      // Retrying via Enter succeeds, closes the form, and selects the new collection.
      create.mockResolvedValueOnce({ id: "c2", name: "Portraits", created: 0, count: 0 })
      await user.keyboard("{Enter}")
      await waitFor(() => expect(screen.queryByRole("textbox", { name: tLabel("New collection") })).toBeNull())
      await waitFor(() => expect(list).toHaveBeenLastCalledWith(expect.objectContaining({ collection: "c2" }), expect.anything()))
    }, 20_000)

    it("awaits collection delete, keeps filter and confirm open on failure, and resets filter on retry", async () => {
      const user = userEvent.setup()
      const { toast } = await import("sonner")
      const error = vi.spyOn(toast, "error").mockImplementation(() => "")
      const { list } = setup()
      let rejectFirst!: (err: unknown) => void
      const remove = vi.spyOn(promptToolsApi.collections, "remove").mockImplementationOnce(
        () => new Promise((_, reject) => { rejectFirst = reject }),
      )

      await screen.findByText("first prompt")
      act(() => screen.getByRole("combobox", { name: tLabel("Collection") }).click())
      const faces = await screen.findByRole("option", { name: "Faces (2)" })
      act(() => faces.click())
      await waitFor(() => expect(list).toHaveBeenLastCalledWith(expect.objectContaining({ collection: "c1" }), expect.anything()))

      await user.click(screen.getByRole("button", { name: tLabel("Delete the collection") }))
      const confirm = screen.getByRole("alert")
      const deleteBtn = within(confirm).getByRole("button", { name: tLabel("Delete") })
      const cancelBtn = within(confirm).getByRole("button", { name: tLabel("Cancel") })

      // While deletion is in flight, both buttons are disabled and filter is not reset yet.
      await user.click(deleteBtn)
      expect(remove).toHaveBeenCalledTimes(1)
      expect(remove).toHaveBeenCalledWith("c1")
      expect(deleteBtn).toBeDisabled()
      expect(cancelBtn).toBeDisabled()

      // On failure, confirmation stays open and active collection filter is preserved.
      await act(async () => { rejectFirst(new ApiError(500, "locked")) })
      await waitFor(() => expect(error).toHaveBeenCalledWith(tLabel("Could not update the favorites"), expect.anything()))
      expect(screen.getByRole("alert")).toBeInTheDocument()
      expect(deleteBtn).toBeEnabled()
      expect(cancelBtn).toBeEnabled()
      expect(list).toHaveBeenLastCalledWith(expect.objectContaining({ collection: "c1" }), expect.anything())

      // Retrying succeeds, closes confirmation, and resets filter to All.
      remove.mockResolvedValueOnce({ ok: true })
      await user.click(deleteBtn)
      await waitFor(() => expect(screen.queryByRole("alert")).toBeNull())
      await waitFor(() => expect(list).toHaveBeenLastCalledWith(expect.objectContaining({ collection: undefined }), expect.anything()))
    }, 20_000)

    it("awaits favorite rename, preserves input and focus on failure, and allows clearing the name", async () => {
      const user = userEvent.setup()
      const { toast } = await import("sonner")
      const error = vi.spyOn(toast, "error").mockImplementation(() => "")
      const { update } = setup()
      let rejectFirst!: (err: unknown) => void
      update.mockImplementationOnce(() => new Promise((_, reject) => { rejectFirst = reject }))

      const row = (await screen.findByText("first prompt")).closest("li")!
      await user.click(within(row).getByRole("button", { name: tLabel("Rename") }))
      const input = within(row).getByRole("textbox", { name: tLabel("Name") })
      const saveBtn = within(row).getByRole("button", { name: tLabel("Save") })
      const cancelBtn = within(row).getByRole("button", { name: tLabel("Cancel") })

      await user.clear(input)
      // Favorite names are optional: clearing keeps Save enabled.
      expect(saveBtn).toBeEnabled()
      await user.type(input, "Hero shot")

      await user.keyboard("{Enter}")
      expect(update).toHaveBeenCalledTimes(1)
      expect(update).toHaveBeenCalledWith("f1", { name: "Hero shot" })
      expect(input).toHaveAttribute("readonly")
      expect(input).toHaveFocus()
      expect(saveBtn).toBeDisabled()
      expect(cancelBtn).toBeDisabled()
      await user.keyboard("{Enter}")
      expect(update).toHaveBeenCalledTimes(1)

      // On failure, editor stays open with the typed name and focus intact.
      await act(async () => { rejectFirst(new ApiError(500, "database busy")) })
      await waitFor(() => expect(error).toHaveBeenCalledWith(tLabel("Could not update the favorites"), expect.anything()))
      expect(within(row).getByRole("textbox", { name: tLabel("Name") })).toHaveValue("Hero shot")
      expect(input).not.toHaveAttribute("readonly")
      expect(input).toHaveFocus()

      // Retrying via Enter succeeds and closes the editor.
      update.mockResolvedValueOnce(favorite("f1", "first prompt", { name: "Hero shot" }))
      await user.keyboard("{Enter}")
      await waitFor(() => expect(within(row).queryByRole("textbox", { name: tLabel("Name") })).toBeNull())
      expect(update).toHaveBeenLastCalledWith("f1", { name: "Hero shot" })
    }, 20_000)
  })
})

describe("writing a prompt", () => {
  it("sends the description, then replaces or extends the prompt with the edited answer", async () => {
    const generate = vi.spyOn(promptToolsApi, "generate").mockResolvedValue("1girl, reading, cherry blossoms")
    const setValue = vi.fn()
    const props = panelProps("masterpiece", setValue)
    const { unmount } = render(<GeneratePanel {...props} />, { wrapper })
    fireEvent.change(screen.getByLabelText("Describe the image"), { target: { value: "  a girl reading under a cherry tree " } })
    fireEvent.click(screen.getByRole("checkbox"))
    fireEvent.click(screen.getByRole("button", { name: "Write" }))
    const written = await screen.findByLabelText("Written prompt")
    expect(generate).toHaveBeenCalledWith({ description: "a girl reading under a cherry tree", prompt: "masterpiece", negative: false }, expect.any(AbortSignal))
    fireEvent.change(written, { target: { value: "1girl, reading" } })
    fireEvent.click(screen.getByRole("button", { name: "Add to the prompt" }))
    expect(setValue).toHaveBeenLastCalledWith("masterpiece, 1girl, reading")
    expect(props.close).toHaveBeenCalled()
    unmount()

    render(<GeneratePanel {...panelProps("", setValue)} kind="negative" />, { wrapper })
    expect(screen.queryByRole("checkbox")).toBeNull() // nothing to build on
    fireEvent.change(screen.getByLabelText("Describe the image"), { target: { value: "blur" } })
    fireEvent.click(screen.getByRole("button", { name: "Write" }))
    fireEvent.click(await screen.findByRole("button", { name: "Replace the prompt" }))
    expect(generate).toHaveBeenLastCalledWith({ description: "blur", prompt: "", negative: true }, expect.any(AbortSignal))
    expect(setValue).toHaveBeenLastCalledWith("1girl, reading, cherry blossoms")
  })

  // Closing the panel (it unmounts) left the request running and its answer could still land.
  it("drops its request when the panel closes", async () => {
    let answer!: (prompt: string) => void
    const generate = vi.spyOn(promptToolsApi, "generate").mockReturnValue(new Promise((resolve) => (answer = resolve)))
    const { unmount } = render(<GeneratePanel {...panelProps("")} />, { wrapper })
    fireEvent.change(screen.getByLabelText("Describe the image"), { target: { value: "a cat" } })
    fireEvent.click(screen.getByRole("button", { name: "Write" }))
    const signal = generate.mock.calls[0]?.[1]
    expect(signal).toBeInstanceOf(AbortSignal)
    expect(signal!.aborted).toBe(false)
    unmount()
    expect(signal!.aborted).toBe(true)
    await act(async () => answer("a cat, sitting"))
  })

  it("shows the service's error, after a sentence in the UI language", async () => {
    vi.spyOn(promptToolsApi, "generate").mockRejectedValue(new ApiError(502, "translation service unreachable"))
    render(<GeneratePanel {...panelProps("")} />, { wrapper })
    fireEvent.change(screen.getByLabelText("Describe the image"), { target: { value: "a cat" } })
    fireEvent.click(screen.getByRole("button", { name: "Write" }))
    expect(await screen.findByRole("alert")).toHaveTextContent("The service failed: translation service unreachable")
  })

  it("explains a refused request in the UI language", async () => {
    vi.spyOn(promptToolsApi, "generate").mockRejectedValue(new ApiError(409, "writing prompts needs the OpenAI-compatible translation provider with its URL and model"))
    render(<GeneratePanel {...panelProps("")} />, { wrapper })
    fireEvent.change(screen.getByLabelText("Describe the image"), { target: { value: "a cat" } })
    fireEvent.click(screen.getByRole("button", { name: "Write" }))
    expect(await screen.findByRole("alert")).toHaveTextContent("Set up the service in Settings first.")
  })

  // The panel kept the failure as text in the language of the moment it failed.
  it("says its failure again in a language picked after it", async () => {
    vi.spyOn(promptToolsApi, "generate").mockRejectedValue(new ApiError(409, "not set up"))
    render(<GeneratePanel {...panelProps("")} />, { wrapper })
    fireEvent.change(screen.getByLabelText("Describe the image"), { target: { value: "a cat" } })
    fireEvent.click(screen.getByRole("button", { name: "Write" }))
    expect(await screen.findByRole("alert")).toHaveTextContent("Set up the service in Settings first.")
    i18n.addResourceBundle("zh-CN", "chrome", zhCN, true, true)
    await act(() => i18n.changeLanguage("zh-CN"))
    try {
      expect(screen.getByRole("alert")).toHaveTextContent(zhCN["Set up the service in Settings first."])
    } finally {
      await act(() => i18n.changeLanguage("en"))
    }
  })
})

describe("prompt history", () => {
  afterEach(() => vi.useRealTimers())

  it("moves its times on while it stays open", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    vi.setSystemTime(new Date("2026-03-11T13:00:00"))
    const now = Date.now() / 1000
    const item: HistoryItem = { id: "h1", tab: "txt2img", prompt: "a cat", negative_prompt: "", name: "", created: now - 30, last_used: now - 30, uses: 1 }
    const list = vi.spyOn(promptToolsApi.history, "list").mockResolvedValue({ items: [item], next_cursor: null })
    render(<HistoryPanel {...panelProps("")} />, { wrapper })
    expect(await screen.findByText(/^30 seconds ago/, {}, { timeout: 15_000 })).toBeInTheDocument()
    // past the panel's own first renders (the search's debounce, the query settling)
    await act(() => vi.advanceTimersByTimeAsync(1000))
    act(() => vi.advanceTimersByTime(3 * 60_000))
    expect(screen.getByText(/^4 minutes ago/)).toBeInTheDocument()
    expect(list).toHaveBeenCalledTimes(1) // no new data: the time alone moved it on
  }, 20_000)

  it("takes an entry already gone (a second press, another tab) as deleted, without an error", async () => {
    const { toast } = await import("sonner")
    const failed = vi.spyOn(toast, "error").mockImplementation(() => "")
    const item: HistoryItem = { id: "h1", tab: "txt2img", prompt: "a cat", negative_prompt: "", name: "", created: 0, last_used: 0, uses: 1 }
    const list = vi.spyOn(promptToolsApi.history, "list").mockResolvedValue({ items: [item], next_cursor: null })
    const remove = vi.spyOn(promptToolsApi.history, "remove").mockRejectedValue(new ApiError(404, "no such history entry"))
    render(<HistoryPanel {...panelProps("")} />, { wrapper })
    fireEvent.click(await screen.findByRole("button", { name: "Delete" }, { timeout: 15_000 }))
    await waitFor(() => expect(remove).toHaveBeenCalledTimes(1))
    await waitFor(() => expect(list).toHaveBeenCalledTimes(2)) // the list is read again
    expect(failed).not.toHaveBeenCalled()
  }, 20_000)
})
