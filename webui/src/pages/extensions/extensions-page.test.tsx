import { QueryClientProvider } from "@tanstack/react-query"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { toast } from "sonner"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { api } from "@/api/endpoints"
import { ApiError } from "@/api/http"
import { queryClient } from "@/api/queries"
import { i18n } from "@/i18n"
import zhCN from "@/locales/zh-CN.json"
import ExtensionsPage from "./index"
import type { ConfigStateDetail, ExtensionIndex, ExtensionInfo, ExtensionList } from "./extensions-model"

const ext = (name: string, extra: Partial<ExtensionInfo> = {}): ExtensionInfo => ({
  name,
  enabled: true,
  builtin: false,
  remote: `https://github.com/u/${name}`,
  remote_url: `https://github.com/u/${name}`,
  branch: "main",
  version: "abcdef12",
  commit_hash: "abcdef1234",
  commit_url: null,
  commit_date: "2026-01-02T00:00:00Z",
  status: null,
  can_update: false,
  ...extra,
})

function listing(items: ExtensionInfo[], extra: Partial<ExtensionList> = {}): ExtensionList {
  return { items, disable_all: "none", access: true, restartable: true, disabled_by: null, index_url: "https://example.org/index.json", ...extra }
}

function renderPage(query?: string) {
  return render(
    <QueryClientProvider client={queryClient}>
      <ExtensionsPage route={{ name: "extensions", query: query ? new URLSearchParams(query) : undefined }} />
    </QueryClientProvider>,
  )
}

describe("extensions page", { timeout: 20_000 }, () => {
  let items: ExtensionInfo[]
  beforeEach(() => {
    items = [ext("tagger"), ext("browser", { enabled: false }), ext("sd_forge_lora", { builtin: true, remote: null, remote_url: null, version: null })]
    vi.spyOn(api.extensions, "list").mockImplementation(async () => listing(items))
  })
  afterEach(() => {
    vi.restoreAllMocks()
    queryClient.clear()
  })

  it("keeps the list when a refetch fails, and offers a retry when the first load fails", async () => {
    renderPage()
    expect(await screen.findByText("tagger")).toBeInTheDocument()
    vi.spyOn(api.extensions, "list").mockRejectedValue(new ApiError(502, "bad gateway"))
    await act(() => queryClient.refetchQueries())
    // (the query notifies its observers on the next tick)
    await act(() => new Promise((resolve) => setTimeout(resolve, 50)))
    expect(screen.getByText("tagger")).toBeInTheDocument()

    // a first load that failed (a client error: not retried) offers a retry instead of an empty page
    queryClient.clear()
    const list = vi.spyOn(api.extensions, "list").mockRejectedValue(new ApiError(409, "busy"))
    renderPage()
    const retry = await screen.findByRole("button", { name: "Retry" })
    list.mockImplementation(async () => listing(items))
    fireEvent.click(retry)
    expect(await screen.findAllByText("tagger")).not.toHaveLength(0)
  })

  it("lists user and built-in extensions apart; built-in ones cannot be uninstalled", async () => {
    renderPage()
    expect(await screen.findByText("tagger")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: /Built-in/ })).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: /Built-in/ }))
    fireEvent.click(await screen.findByRole("button", { name: "Actions for sd_forge_lora" }))
    const menu = await screen.findByRole("menu")
    expect(within(menu).queryByRole("menuitem", { name: /Uninstall/ })).not.toBeInTheDocument()
  })

  // A filter that matched nothing said so, with no way back but deleting the text: an empty state
  // says what to do next.
  it("clears a filter that matches nothing from the empty state", async () => {
    window.history.replaceState(null, "", "/#/extensions?q=zzz")
    renderPage("q=zzz")
    expect(await screen.findByText("No extension matches.")).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Clear filters" }))
    expect(await screen.findByText("tagger")).toBeInTheDocument()
    expect(screen.getByRole("searchbox", { name: "Filter extensions" })).toHaveValue("")
    await act(() => new Promise((resolve) => setTimeout(resolve, 400))) // past the search field's pause
    expect(screen.getByText("tagger")).toBeInTheDocument()
    expect(location.hash).not.toContain("q=")
  })

  it("stages switches and saves them as the disabled list", async () => {
    const configure = vi.spyOn(api.extensions, "configure").mockImplementation(async (body) => listing(items.map((e) => ({ ...e, enabled: !body.disabled?.includes(e.name) }))))
    renderPage()
    fireEvent.click(await screen.findByRole("switch", { name: "tagger" }))
    expect(await screen.findByText("1 switched, 0 to update")).toBeInTheDocument()
    expect(configure).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole("button", { name: "Save" }))
    await waitFor(() => expect(configure).toHaveBeenCalledWith({ disabled: ["tagger", "browser"] }))
    await waitFor(() => expect(screen.queryByText("1 switched, 0 to update")).not.toBeInTheDocument())
  })

  it("checks for updates one extension at a time and offers the update", async () => {
    const check = vi.spyOn(api.extensions, "check").mockImplementation(async (name) => ({ ...items.find((e) => e.name === name)!, can_update: true, status: "new commits" }))
    renderPage()
    fireEvent.click(await screen.findByRole("button", { name: "Check for updates" }))
    // Disabled and built-in extensions are skipped.
    await waitFor(() => expect(check).toHaveBeenCalledTimes(1))
    expect(check).toHaveBeenCalledWith("tagger", expect.any(AbortSignal))
    expect(await screen.findByText("Update available")).toBeInTheDocument()
    fireEvent.click(screen.getByRole("checkbox", { name: "Update" }))
    expect(await screen.findByText("0 switched, 1 to update")).toBeInTheDocument()
  })

  it("says so when there is no user extension to check", async () => {
    items = [ext("browser", { enabled: false }), ext("local", { remote: null, remote_url: null }), ext("sd_forge_lora", { builtin: true, remote: null, remote_url: null, version: null })]
    const check = vi.spyOn(api.extensions, "check")
    const info = vi.spyOn(toast, "info")
    renderPage()
    fireEvent.click(await screen.findByRole("button", { name: "Check for updates" }))
    await waitFor(() => expect(info).toHaveBeenCalledWith("No user extensions to check", expect.objectContaining({ description: expect.stringContaining("Git repository") })))
    expect(check).not.toHaveBeenCalled()
  })

  it("explains when extension access is disabled", async () => {
    vi.spyOn(api.extensions, "list").mockResolvedValue(listing(items, { access: false }))
    renderPage()
    expect(await screen.findByText(/Extension management is disabled/)).toBeInTheDocument()
    expect(screen.getByRole("switch", { name: "tagger" })).toHaveAttribute("aria-disabled", "true")
  })

  it("validates the install form", async () => {
    const install = vi.spyOn(api.extensions, "install").mockResolvedValue(ext("sd-new"))
    renderPage("tab=url")
    const url = await screen.findByLabelText("Repository URL", {}, { timeout: 8000 })
    fireEvent.change(url, { target: { value: "not a url" } })
    fireEvent.blur(url)
    expect(await screen.findByText(/Enter a git URL/)).toBeInTheDocument()
    fireEvent.change(url, { target: { value: "https://github.com/u/sd-new.git" } })
    expect(screen.getByLabelText("Folder name")).toHaveAttribute("placeholder", "sd-new")
    fireEvent.click(screen.getByRole("button", { name: "Install" }))
    await waitFor(() => expect(install).toHaveBeenCalledWith({ url: "https://github.com/u/sd-new.git", branch: null, dirname: null }))
    expect(await screen.findByText("sd-new is installed.")).toBeInTheDocument()
  })

  it("opens the built-in group when a filter matches inside it, and labels switches of folders with spaces", async () => {
    items.push(ext("my ext", { remote: null, remote_url: null }))
    renderPage()
    const spaced = await screen.findByRole("switch", { name: "my ext" })
    const description = spaced.getAttribute("aria-describedby")
    expect(description && document.getElementById(description)).toBeTruthy()
    expect(screen.queryByText("sd_forge_lora")).not.toBeInTheDocument()
    fireEvent.change(screen.getByRole("searchbox", { name: "Filter extensions" }), { target: { value: "lora" } })
    expect(await screen.findByRole("switch", { name: "sd_forge_lora" })).toBeInTheDocument()
  })

  // The filter was the view's own state: a reload or Back lost it (the other views keep theirs in the address)
  it("keeps the filter in the address", async () => {
    history.replaceState(null, "", "#/extensions?q=browser")
    renderPage()
    expect(await screen.findByRole("switch", { name: "browser" })).toBeInTheDocument()
    expect(screen.getByRole("searchbox", { name: "Filter extensions" })).toHaveValue("browser")
    expect(screen.queryByRole("switch", { name: "tagger" })).not.toBeInTheDocument()
    fireEvent.change(screen.getByRole("searchbox", { name: "Filter extensions" }), { target: { value: "tagger " } })
    await waitFor(() => expect(location.hash).toBe("#/extensions?q=tagger"))
    history.replaceState(null, "", "#/extensions")
  })

  it("shows install errors in the user's language", async () => {
    vi.spyOn(api.extensions, "install").mockRejectedValue(
      new ApiError(409, "the folder sd-new already exists", { detail: "the folder sd-new already exists", template: "the folder {{name}} already exists", params: { name: "sd-new" } }),
    )
    i18n.addResourceBundle("zh-CN", "chrome", { "the folder {{name}} already exists": "文件夹 {{name}} 已存在" }, true, true)
    await i18n.changeLanguage("zh-CN")
    try {
      renderPage("tab=url")
      const url = await screen.findByRole("textbox", { name: /git|URL|地址|仓库/i }, { timeout: 8000 })
      fireEvent.change(url, { target: { value: "https://github.com/u/sd-new.git" } })
      fireEvent.submit(url.closest("form")!)
      expect(await screen.findByText("文件夹 sd-new 已存在")).toBeInTheDocument()
    } finally {
      await i18n.changeLanguage("en")
    }
  })
})

const detail = (id: string): ConfigStateDetail => ({
  id,
  name: "Before update",
  created_at: "2026-09-30T12:00:00Z",
  webui_commit: "a1b2c3d4",
  extensions: 1,
  webui: { saved: { commit_hash: "a1b2c3d4" }, current: { commit_hash: "f6e7d8c9" } },
  items: [{ name: "tagger", builtin: false, saved: { commit_hash: "1111111111", enabled: true }, current: { commit_hash: "2222222222", enabled: true } }],
})

describe("backups", { timeout: 20_000 }, () => {
  beforeEach(() => {
    vi.spyOn(api.extensions, "list").mockResolvedValue(listing([ext("tagger")]))
    vi.spyOn(api.extensions.states, "list").mockResolvedValue([{ id: "a.json", name: "Before update", created_at: "2026-09-30T12:00:00Z", webui_commit: "a1b2c3d4", extensions: 1 }])
    vi.spyOn(api.extensions.states, "get").mockImplementation(async (id) => detail(id))
  })
  afterEach(() => {
    vi.restoreAllMocks()
    queryClient.clear()
  })

  it("restores only the extensions, after confirming", async () => {
    const restore = vi.spyOn(api.extensions.states, "restore").mockResolvedValue({ reload: true })
    renderPage("tab=backup")
    fireEvent.click(await screen.findByRole("button", { name: "Restore extensions" }, { timeout: 8000 }))
    const dialog = await screen.findByRole("alertdialog")
    expect(within(dialog).getByText(/Every extension is reset to its recorded commit/)).toBeInTheDocument()
    expect(screen.queryByRole("radio", { name: "WebUI" })).not.toBeInTheDocument()
    fireEvent.click(within(dialog).getByRole("button", { name: "Restore extensions" }))
    await waitFor(() => expect(restore).toHaveBeenCalledWith("a.json"))
  })

  // The details table sat in a bordered, rounded box inside the page's panel: its rows' hairlines
  // and its header's tone already structure it (one border tone, no box in a box).
  it("lays the backup's table out with row hairlines, not a box", async () => {
    renderPage("tab=backup")
    const table = await screen.findByRole("table", { name: "Extensions in the backup and now" }, { timeout: 8000 })
    const names = table.parentElement!.className.split(/\s+/)
    expect(names).toContain("overflow-x-auto")
    expect(names.filter((name) => name === "border" || name.startsWith("rounded"))).toEqual([])
  })

  // On a phone the table scrolls sideways (min 32rem) with nothing to say there is more of it.
  it("fades the backup's table where it scrolls sideways", async () => {
    vi.spyOn(HTMLElement.prototype, "scrollWidth", "get").mockReturnValue(512)
    vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(340)
    renderPage("tab=backup")
    const table = await screen.findByRole("table", { name: "Extensions in the backup and now" }, { timeout: 8000 })
    await waitFor(() => expect(table.parentElement!.style.maskImage).toContain("linear-gradient(to right"))
  })

  // Every backup was a tab stop of its own, and the arrow keys did nothing in the list.
  it("moves through the backups with the arrow keys, one tab stop for the list", async () => {
    vi.spyOn(api.extensions.states, "list").mockResolvedValue([
      { id: "a.json", name: "Before update", created_at: "2026-09-30T12:00:00Z", webui_commit: "a1b2c3d4", extensions: 1 },
      { id: "b.json", name: "Monday", created_at: "2026-09-28T12:00:00Z", webui_commit: "a1b2c3d4", extensions: 1 },
      { id: "c.json", name: "Last week", created_at: "2026-09-21T12:00:00Z", webui_commit: "a1b2c3d4", extensions: 1 },
    ])
    renderPage("tab=backup")
    const list = await screen.findByRole("listbox", { name: "Backups" }, { timeout: 8000 })
    const options = () => within(list).getAllByRole("option")
    expect(options().map((option) => option.tabIndex)).toEqual([0, -1, -1])
    fireEvent.keyDown(options()[0]!, { key: "ArrowDown" })
    expect(options()[1]).toHaveAttribute("aria-selected", "true")
    expect(options()[1]).toHaveFocus()
    expect(options().map((option) => option.tabIndex)).toEqual([-1, 0, -1])
    fireEvent.keyDown(options()[1]!, { key: "End" })
    expect(options()[2]).toHaveFocus()
    fireEvent.keyDown(options()[2]!, { key: "ArrowDown" })
    expect(options()[2]).toHaveAttribute("aria-selected", "true")
    fireEvent.keyDown(options()[2]!, { key: "Home" })
    expect(options()[0]).toHaveAttribute("aria-selected", "true")
    fireEvent.keyDown(options()[0]!, { key: "ArrowUp" })
    expect(options()[0]).toHaveFocus()
  })

  it("asks before deleting a backup", async () => {
    const remove = vi.spyOn(api.extensions.states, "remove").mockResolvedValue(undefined as never)
    renderPage("tab=backup")
    fireEvent.click(await screen.findByRole("button", { name: "Delete this backup" }, { timeout: 8000 }))
    const dialog = await screen.findByRole("alertdialog")
    expect(within(dialog).getByText(/“Before update” is deleted/)).toBeInTheDocument()
    expect(remove).not.toHaveBeenCalled()
    fireEvent.click(within(dialog).getByRole("button", { name: "Cancel" }))
    await waitFor(() => expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument())
    expect(remove).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole("button", { name: "Delete this backup" }))
    fireEvent.click(within(await screen.findByRole("alertdialog")).getByRole("button", { name: "Delete" }))
    await waitFor(() => expect(remove).toHaveBeenCalledWith("a.json"))
  })
})

const indexOf = (count: number): ExtensionIndex => ({
  url: "https://example.org/index.json",
  fetched_at: null,
  tags: { script: "scripts", installed: "already installed" },
  items: Array.from({ length: count }, (_, i) => ({
    name: `ext-${i}`,
    url: `https://github.com/u/ext-${i}`,
    description: `Extension number ${i}`,
    tags: ["script"],
    added: i % 2 === 0 ? `2024-01-${String((i % 28) + 1).padStart(2, "0")}` : null,
    created_at: null,
    // the last ten have no commit after 2025-01-01, so the default "2025+" filter hides them
    commit_time: i < count - 10 ? "2025-06-01T00:00:00Z" : "2024-06-01T00:00:00Z",
    stars: i,
    order: i,
    installed: false,
  })),
})

describe("available extensions", { timeout: 20_000 }, () => {
  beforeEach(() => {
    vi.spyOn(HTMLElement.prototype, "offsetHeight", "get").mockReturnValue(800)
    vi.spyOn(HTMLElement.prototype, "clientHeight", "get").mockReturnValue(800)
    vi.spyOn(HTMLElement.prototype, "offsetWidth", "get").mockReturnValue(1000)
    vi.spyOn(api.extensions, "list").mockResolvedValue(listing([]))
  })
  afterEach(() => {
    vi.restoreAllMocks()
    queryClient.clear()
  })

  it("loads the index into one virtualized list in the page scroll, and installs", async () => {
    const index = vi.spyOn(api.extensions, "index").mockResolvedValue(indexOf(500))
    const install = vi.spyOn(api.extensions, "install").mockResolvedValue(ext("ext-0"))
    const { container } = renderPage("tab=available")
    fireEvent.click(await screen.findByRole("button", { name: "Load index" }, { timeout: 8000 }))
    await waitFor(() => expect(index).toHaveBeenCalled())
    const list = await screen.findByRole("list", { name: "Available extensions" })
    // Virtualized: far fewer rows than entries; no scroller of its own.
    const rows = within(list).getAllByRole("listitem")
    expect(rows.length).toBeGreaterThan(0)
    expect(rows.length).toBeLessThan(100)
    expect(container.querySelectorAll(".overflow-y-auto")).toHaveLength(1)
    expect(screen.getByRole("status")).toHaveTextContent("490 of 500 extensions")
    fireEvent.click(screen.getByRole("button", { name: "2025+" }))
    expect(screen.getByRole("status")).toHaveTextContent("500 of 500 extensions")
    // Newest first: dated entries before undated ones.
    expect(within(rows[0]!).getByText("ext-26")).toBeInTheDocument()
    fireEvent.change(screen.getByRole("searchbox", { name: "Search extensions" }), { target: { value: "ext-7" } })
    fireEvent.click(await screen.findByRole("button", { name: "Install ext-7" }))
    await waitFor(() => expect(install).toHaveBeenCalledWith({ url: "https://github.com/u/ext-7" }))
  })

  // Another tab and back asked for Load index again, though the index was in hand.
  it("shows the loaded index again after the tab remounts", async () => {
    const index = vi.spyOn(api.extensions, "index").mockResolvedValue(indexOf(20))
    const first = renderPage("tab=available")
    const field = await screen.findByRole("textbox", { name: "Extension index URL" }, { timeout: 8000 })
    await waitFor(() => expect(field).toBeEnabled())
    fireEvent.change(field, { target: { value: "https://example.org/other.json" } })
    fireEvent.click(screen.getByRole("button", { name: "Load index" }))
    expect(await screen.findByRole("list", { name: "Available extensions" })).toBeInTheDocument()
    first.unmount()

    renderPage("tab=available")
    expect(await screen.findByRole("list", { name: "Available extensions" }, { timeout: 8000 })).toBeInTheDocument()
    // the same index, from the cache: the field says which one, the button reloads it
    expect(screen.getByRole("textbox", { name: "Extension index URL" })).toHaveValue("https://example.org/other.json")
    expect(screen.getByRole("button", { name: "Reload index" })).toBeInTheDocument()
    expect(index).toHaveBeenCalledTimes(1)
    expect(index).toHaveBeenCalledWith({ url: "https://example.org/other.json" }, expect.anything())
  })


  // The view went back to "Load index" once the cached index was dropped (five minutes unused).
  it("loads the index again on its own after the cached one was dropped", async () => {
    const index = vi.spyOn(api.extensions, "index").mockResolvedValue(indexOf(20))
    const first = renderPage("tab=available")
    const field = await screen.findByRole("textbox", { name: "Extension index URL" }, { timeout: 8000 })
    await waitFor(() => expect(field).toBeEnabled())
    fireEvent.change(field, { target: { value: "https://example.org/other.json" } })
    fireEvent.click(screen.getByRole("button", { name: "Load index" }))
    expect(await screen.findByRole("list", { name: "Available extensions" })).toBeInTheDocument()
    first.unmount()
    queryClient.removeQueries({ queryKey: ["extensions", "index"] })

    renderPage("tab=available")
    expect(await screen.findByRole("list", { name: "Available extensions" }, { timeout: 8000 })).toBeInTheDocument()
    expect(screen.getByRole("textbox", { name: "Extension index URL" })).toHaveValue("https://example.org/other.json")
    expect(index).toHaveBeenCalledTimes(2)
    expect(index).toHaveBeenLastCalledWith({ url: "https://example.org/other.json" }, expect.anything())
  })

  // Filters that matched nothing said "Nothing matches" with no way back but undoing each one.
  it("clears the filters that match nothing back to a fresh tab's, keeping the sort", async () => {
    vi.spyOn(api.extensions, "index").mockResolvedValue(indexOf(500))
    const query = "tab=available&q=nothing-like-this&sort=stars&recent=0&tagmode=show"
    window.history.replaceState(null, "", `/#/extensions?${query}`)
    renderPage(query)
    const load = await screen.findByRole("button", { name: "Load index" }, { timeout: 8000 })
    await waitFor(() => expect(load).toBeEnabled()) // once the extension list says access is on
    fireEvent.click(load)
    expect(await screen.findByText("Nothing matches")).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Clear filters" }))
    expect(await screen.findByRole("list", { name: "Available extensions" })).toBeInTheDocument()
    expect(screen.getByRole("status")).toHaveTextContent("490 of 500 extensions") // the 2025+ default is back
    expect(screen.getByRole("searchbox", { name: "Search extensions" })).toHaveValue("")
    expect(location.hash).toContain("sort=stars")
    expect(location.hash).not.toMatch(/[?&](q|recent|tagmode)=/)
  })

  it("offers no clearing when the tab's own filters match nothing", async () => {
    vi.spyOn(api.extensions, "index").mockResolvedValue({ ...indexOf(3), items: indexOf(3).items.map((item) => ({ ...item, tags: ["ads"] })) })
    window.history.replaceState(null, "", "/#/extensions?tab=available")
    renderPage("tab=available")
    const load = await screen.findByRole("button", { name: "Load index" }, { timeout: 8000 })
    await waitFor(() => expect(load).toBeEnabled()) // once the extension list says access is on
    fireEvent.click(load)
    expect(await screen.findByText("Nothing matches")).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Clear filters" })).toBeNull()
  })


  // The "installed" tag is Remi's own, not the index's: its description showed in English in every language.
  it("describes the installed tag in the user's language", async () => {
    vi.spyOn(api.extensions, "index").mockResolvedValue({ ...indexOf(20), tags: { script: "scripts", installed: "extensions that are already installed" } })
    renderPage("tab=available")
    const load = await screen.findByRole("button", { name: "Load index" }, { timeout: 8000 })
    await waitFor(() => expect(load).toBeEnabled())
    fireEvent.click(load)
    const installed = await screen.findByRole("button", { name: "installed" })
    expect(installed).toHaveAttribute("title", "extensions that are already installed")
    i18n.addResourceBundle("zh-CN", "chrome", zhCN, true, true)
    await act(() => i18n.changeLanguage("zh-CN"))
    try {
      expect(screen.getByRole("button", { name: "installed" })).toHaveAttribute("title", "已安装的扩展")
      expect(screen.getByRole("button", { name: "script" })).toHaveAttribute("title", "scripts") // the index's own descriptions stay as they are
    } finally {
      await act(() => i18n.changeLanguage("en"))
    }
  })

  // When the extension list failed, the tab showed a disabled, empty URL field and nothing else.
  it("says why it cannot load the index when the extension list failed, with a Retry", async () => {
    const list = vi.spyOn(api.extensions, "list").mockRejectedValue(new ApiError(409, "busy")) // a client error: not retried
    renderPage("tab=available")
    const alert = await screen.findByRole("alert", {}, { timeout: 8000 })
    expect(alert).toHaveTextContent("It changed meanwhile; refresh and try again.") // by status, not the English detail
    expect(alert).not.toHaveTextContent("busy")
    expect(screen.getByRole("button", { name: "Load index" })).toBeDisabled()
    list.mockResolvedValue(listing([]))
    fireEvent.click(within(alert).getByRole("button", { name: "Retry" }))
    await waitFor(() => expect(screen.getByRole("button", { name: "Load index" })).toBeEnabled())
    expect(screen.queryByRole("alert")).toBeNull()
  })

  // An index that failed to load was a red line with no way to try again but the form above.
  // "1 of 1 extensions": an index of one extension counted it in the plural.
  it("counts a one-extension index in the singular", async () => {
    vi.spyOn(api.extensions, "index").mockResolvedValue(indexOf(1))
    renderPage("tab=available")
    const load = await screen.findByRole("button", { name: "Load index" }, { timeout: 8000 })
    await waitFor(() => expect(load).toBeEnabled()) // once the extension list says access is on
    fireEvent.click(load)
    await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent(/^0 of 1 extension$/), { timeout: 8000 })
  })

  it("offers a retry when the index fails to load", async () => {
    const index = vi.spyOn(api.extensions, "index").mockRejectedValue(new ApiError(404, "the index was not found", { detail: "the index was not found", template: "the index at {{url}} was not found", params: { url: "https://example.org/index.json" } }))
    renderPage("tab=available")
    const load = await screen.findByRole("button", { name: "Load index" }, { timeout: 8000 })
    await waitFor(() => expect(load).toBeEnabled()) // once the extension list says access is on
    fireEvent.click(load)
    const alert = await screen.findByRole("alert")
    expect(alert).toHaveTextContent("the index at https://example.org/index.json was not found") // its template, with its params
    index.mockResolvedValue(indexOf(20))
    fireEvent.click(within(alert).getByRole("button", { name: "Retry" }))
    expect(await screen.findByRole("list", { name: "Available extensions" })).toBeInTheDocument()
  })
})
