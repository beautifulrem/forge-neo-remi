import { QueryClientProvider } from "@tanstack/react-query"
import { act, configure, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { queryClient } from "@/api/queries"
import { useHeaderSlotTarget } from "@/app/commands"
import type { GalleryItem } from "@/api/types"
import { useGalleryView } from "@/features/library/filters"
import { daysAgo } from "@/features/library/labels"
import { i18n } from "@/i18n"
import zhCN from "@/locales/zh-CN.json"
import GalleryPage from "./index"

i18n.addResourceBundle("zh-CN", "chrome", zhCN, true, true)

type Call = { method: string; path: string; query: URLSearchParams; body: unknown }

// Layout in jsdom is slow when the whole suite runs in parallel.
configure({ asyncUtilTimeout: 5_000 })

const item = (index: number, extra: Partial<GalleryItem> = {}): GalleryItem => ({
  id: `img${index}`,
  name: `0000${index}.png`,
  width: index % 2 ? 832 : 1216,
  height: index % 2 ? 1216 : 832,
  size: 1000,
  mime: "image/png",
  created_at: "2026-10-15T08:00:00Z",
  category: "txt2img",
  model: "anima",
  starred: false,
  infotext: `prompt number ${index}\nSteps: 20, Seed: ${index}, Model: anima`,
  ...extra,
})

function mockServer(items: GalleryItem[], boards: unknown[] = [], folders: { name: string; count: number }[] = []) {
  const calls: Call[] = []
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
    // the typed client sends a Request; the boards client a URL and its init
    const request = typeof input === "string" ? new Request(new URL(input, location.origin), init) : (input as Request)
    const url = new URL(request.url)
    const path = url.pathname.replace("/api/v2", "")
    const text = request.method === "GET" ? "" : await request.text()
    calls.push({ method: request.method, path, query: url.searchParams, body: text ? JSON.parse(text) : undefined })
    let data: unknown = {}
    if (path === "/gallery") data = { items, next_cursor: null, total: items.length }
    else if (path === "/gallery/facets")
      data = { models: [{ name: "anima", count: items.length }], categories: [{ name: "txt2img", count: items.length }], folders, oldest: null, newest: null, total: items.length, starred: 0 }
    else if (path === "/gallery/star" || path === "/gallery/delete") data = { count: 1 }
    else if (path === "/boards") data = { items: boards, total: boards.length }
    return new Response(JSON.stringify(data), { status: 200, headers: { "Content-Type": "application/json" } })
  })
  return calls
}

function renderPage() {
  render(
    <QueryClientProvider client={queryClient}>
      <GalleryPage />
    </QueryClientProvider>,
  )
}

describe("gallery page", { timeout: 20_000 }, () => {
  beforeEach(() => {
    useGalleryView.setState({ q: "", category: null, folder: null, model: null, from: null, to: null, starred: false, sort: "newest", layout: "justified", size: "m" })
    // jsdom has no layout: give the grid a size so the virtualizer renders rows.
    vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(900)
    vi.spyOn(HTMLElement.prototype, "offsetWidth", "get").mockReturnValue(900)
    vi.spyOn(HTMLElement.prototype, "offsetHeight", "get").mockReturnValue(700)
    vi.spyOn(HTMLElement.prototype, "clientHeight", "get").mockReturnValue(700)
  })
  afterEach(async () => {
    vi.restoreAllMocks()
    queryClient.clear()
    await act(() => i18n.changeLanguage("en"))
  })

  // On a phone the Rescan button showed its icon alone in a 36 px box beside the header's 28 px
  // squares, named by its tooltip text: a 28 px square there, its label read out.
  it("shows Rescan in the header as a 28 px icon square on a phone, its label read out", async () => {
    mockServer([item(1)])
    const header = document.createElement("div")
    document.body.append(header)
    act(() => useHeaderSlotTarget.getState().setElement(header))
    try {
      renderPage()
      const rescan = await within(header).findByRole("button", { name: "Rescan" })
      expect(rescan).toHaveClass("max-sm:size-7", "max-sm:px-0")
      expect(within(rescan).getByText("Rescan")).toHaveClass("max-sm:sr-only")
    } finally {
      act(() => useHeaderSlotTarget.getState().setElement(null))
      header.remove()
    }
  })

  it("lays images out in justified rows at their aspect ratio", async () => {
    mockServer([item(1), item(2), item(3), item(4)])
    renderPage()
    const tiles = await screen.findAllByRole("listitem")
    expect(tiles).toHaveLength(4)
    const widths = tiles.map((tile) => Number.parseFloat(tile.style.width))
    const heights = tiles.map((tile) => Number.parseFloat(tile.style.height))
    // A portrait tile is narrower than a landscape one in the same row.
    expect(heights[0]).toBeCloseTo(heights[1]!)
    expect(widths[0]! / heights[0]!).toBeCloseTo(832 / 1216, 2)
    expect(screen.getByRole("button", { name: "prompt number 1" })).toBeInTheDocument()
    expect(screen.getByText("Images: 4")).toBeInTheDocument()
  })

  it("selects with the check boxes and acts on the selection", async () => {
    const calls = mockServer([item(1), item(2), item(3)])
    renderPage()
    fireEvent.click(await screen.findByRole("checkbox", { name: "Select 00001.png" }))
    fireEvent.click(screen.getByRole("checkbox", { name: "Select 00003.png", hidden: true }))
    const bar = screen.getByRole("toolbar", { name: "Selected images" })
    expect(bar).toHaveTextContent("2 selected")
    expect(within(bar).getByRole("button", { name: "Compare" })).toBeInTheDocument()

    fireEvent.click(within(bar).getByRole("button", { name: "Star" }))
    await waitFor(() => expect(calls.find((call) => call.path === "/gallery/star")?.body).toEqual({ ids: ["img1", "img3"], starred: true }))

    fireEvent.click(within(bar).getByRole("button", { name: "Remove…" }))
    const dialog = await screen.findByRole("alertdialog")
    expect(dialog).toHaveTextContent("Remove 2 images?")
    fireEvent.click(within(dialog).getByRole("checkbox"))
    fireEvent.click(within(dialog).getByRole("button", { name: "Delete files" }))
    await waitFor(() => expect(calls.find((call) => call.path === "/gallery/delete")?.body).toEqual({ ids: ["img1", "img3"], delete_files: true }))
  })

  // One depth cue per element (frontend.md): the check mark has its white edge, not an edge and a shadow.
  it("draws a tile's check mark with an edge and no shadow", async () => {
    mockServer([item(1)])
    renderPage()
    const check = await screen.findByRole("checkbox", { name: "Select 00001.png", hidden: true })
    expect(check.className.split(/\s+/)).toContain("border-2")
    expect(check.className.split(/\s+/).filter((name) => /(^|:)shadow/.test(name))).toEqual([])
  })

  // With the keyboard's focus on a tile (the viewer closed with Escape) its corner controls show, and
  // only that focus shows them. A tap on the star moved the focus to the star, which is not keyboard
  // focus: the controls went away between the finger landing and lifting, and the tap did nothing.
  it("keeps the focus where it is when a corner control is pressed", async () => {
    mockServer([item(1)])
    renderPage()
    const star = await screen.findByRole("button", { name: "Star", hidden: true })
    const check = screen.getByRole("checkbox", { name: "Select 00001.png", hidden: true })
    // fireEvent returns false when the press's default (moving the focus) was prevented
    expect(fireEvent.mouseDown(star)).toBe(false)
    expect(fireEvent.mouseDown(check)).toBe(false)
  })

  it("a click with a selection extends it; Escape clears it", async () => {
    mockServer([item(1), item(2), item(3)])
    renderPage()
    fireEvent.click(await screen.findByRole("checkbox", { name: "Select 00001.png" }))
    fireEvent.click(screen.getByRole("button", { name: "prompt number 3" }), { shiftKey: true })
    expect(screen.getByRole("toolbar", { name: "Selected images" })).toHaveTextContent("3 selected")
    fireEvent.keyDown(window, { key: "Escape" })
    expect(screen.queryByRole("toolbar", { name: "Selected images" })).not.toBeInTheDocument()
  })

  // A Mac's delete key is Backspace: only Delete (Fn+Delete there) asked to remove the selection
  it.each(["Delete", "Backspace"])("%s asks to remove the selection", async (key) => {
    mockServer([item(1), item(2)])
    renderPage()
    fireEvent.click(await screen.findByRole("checkbox", { name: "Select 00002.png" }))
    fireEvent.keyDown(window, { key })
    expect(await screen.findByRole("alertdialog")).toHaveTextContent("Remove this image?")
  })

  // The menu's own keys: Escape closed the menu and cleared the selection, Delete asked to remove it
  it("leaves the selection to a menu's Escape and Delete", async () => {
    const board = { id: "b1", name: "Portraits", description: "", item_count: 2, cover_file_id: null, created_at: "2026-01-01T00:00:00Z", updated_at: "2026-01-01T00:00:00Z" }
    mockServer([item(1), item(2)], [board])
    useGalleryView.setState({ boardId: "b1" })
    try {
      renderPage()
      fireEvent.click(await screen.findByRole("checkbox", { name: "Select 00001.png" }))
      fireEvent.click(await screen.findByRole("button", { name: "Board actions" }))
      const menu = await screen.findByRole("menu")
      const entry = within(menu).getAllByRole("menuitem")[0]!
      fireEvent.keyDown(entry, { key: "Delete" })
      expect(screen.queryByRole("alertdialog")).toBeNull()
      fireEvent.keyDown(entry, { key: "Escape" })
      expect(screen.getByRole("toolbar", { name: "Selected images", hidden: true })).toHaveTextContent("1 selected")
    } finally {
      useGalleryView.setState({ boardId: null })
    }
  })

  it("listens for its keys once, not again on every render", async () => {
    mockServer([item(1), item(2), item(3)])
    const listen = vi.spyOn(window, "addEventListener")
    renderPage()
    await screen.findByRole("checkbox", { name: "Select 00001.png" })
    const before = listen.mock.calls.filter(([type]) => type === "keydown").length
    fireEvent.click(screen.getByRole("checkbox", { name: "Select 00001.png" }))
    fireEvent.click(screen.getByRole("checkbox", { name: "Select 00002.png", hidden: true }))
    expect(screen.getByRole("toolbar", { name: "Selected images" })).toHaveTextContent("2 selected")
    expect(listen.mock.calls.filter(([type]) => type === "keydown").length).toBe(before)
    // and the listener sees the selection as it is now
    fireEvent.keyDown(window, { key: "Escape" })
    expect(screen.queryByRole("toolbar", { name: "Selected images" })).toBeNull()
  })

  it("leaves the selection alone while the delete confirmation is open", async () => {
    mockServer([item(1), item(2), item(3)])
    renderPage()
    fireEvent.click(await screen.findByRole("checkbox", { name: "Select 00001.png" }))
    fireEvent.keyDown(window, { key: "Delete" })
    const dialog = await screen.findByRole("alertdialog")
    const cancel = within(dialog).getByRole("button", { name: "Cancel" })
    fireEvent.keyDown(cancel, { key: "a", ctrlKey: true })
    fireEvent.keyDown(cancel, { key: "Backspace" })
    expect(dialog).toHaveTextContent("Remove this image?")
    expect(screen.getByRole("toolbar", { name: "Selected images", hidden: true })).toHaveTextContent("1 selected")
  })

  it("is one tab stop moved with the arrow keys; Space selects, F stars", async () => {
    const calls = mockServer([item(1), item(2), item(3), item(4), item(5), item(6)])
    renderPage()
    const first = await screen.findByRole("button", { name: "prompt number 1" })
    const tiles = screen.getAllByRole("button", { name: /^prompt number/ })
    expect(tiles.filter((tile) => tile.tabIndex === 0)).toEqual([first])
    expect(screen.getByRole("checkbox", { name: "Select 00001.png", hidden: true }).tabIndex).toBe(-1)

    first.focus()
    fireEvent.keyDown(first, { key: "ArrowRight" })
    const second = screen.getByRole("button", { name: "prompt number 2" })
    expect(second).toHaveFocus()
    expect(second.tabIndex).toBe(0)
    fireEvent.keyDown(second, { key: "ArrowDown" })
    expect(document.activeElement).not.toBe(second) // the image below, in the next row
    fireEvent.keyDown(document.activeElement!, { key: "Home" })
    expect(first).toHaveFocus()

    fireEvent.keyDown(first, { key: " " })
    expect(screen.getByRole("toolbar", { name: "Selected images" })).toHaveTextContent("1 selected")
    fireEvent.keyDown(first, { key: "f" })
    await waitFor(() => expect(calls.find((call) => call.path === "/gallery/star")?.body).toEqual({ ids: ["img1"], starred: true }))
  })

  it("keeps a tab stop on a tile in view after scrolling, and keeps a focused tile rendered", async () => {
    mockServer(Array.from({ length: 160 }, (_, index) => item(index + 1)))
    renderPage()
    const first = await screen.findByRole("button", { name: "prompt number 1" })
    const scroller = screen.getByTestId("gallery-scroller")
    const tabStops = () => screen.getAllByRole("button", { name: /^prompt number/ }).filter((tile) => tile.tabIndex === 0)

    // Scrolled far away with the mouse: the first tile is gone, a tile in view takes the tab stop.
    scroller.scrollTop = 4000
    fireEvent.scroll(scroller)
    await waitFor(() => expect(screen.queryByRole("button", { name: "prompt number 1" })).not.toBeInTheDocument())
    expect(tabStops()).toHaveLength(1)

    // A focused tile stays rendered (and focused) when it scrolls out of view.
    scroller.scrollTop = 0
    fireEvent.scroll(scroller)
    const again = await screen.findByRole("button", { name: "prompt number 1" })
    again.focus()
    scroller.scrollTop = 4000
    fireEvent.scroll(scroller)
    await waitFor(() => expect(tabStops().length).toBeGreaterThan(0))
    expect(screen.getByRole("button", { name: "prompt number 1" })).toHaveFocus()
    expect(first.isConnected || again.isConnected).toBe(true)
  })

  it("starts a new grid with the first image as the tab stop when the filters change", async () => {
    mockServer([item(1), item(2), item(3)])
    renderPage()
    const second = await screen.findByRole("button", { name: "prompt number 2" })
    second.focus()
    fireEvent.keyDown(second, { key: "End" })
    expect(screen.getByRole("button", { name: "prompt number 3" }).tabIndex).toBe(0)
    act(() => useGalleryView.setState({ sort: "oldest" }))
    await waitFor(() => expect(screen.getByRole("button", { name: "prompt number 1" }).tabIndex).toBe(0))
    expect(screen.getAllByRole("button", { name: /^prompt number/ }).filter((tile) => tile.tabIndex === 0)).toHaveLength(1)
  })

  it("sends the filters to the server", async () => {
    const calls = mockServer([item(1)])
    useGalleryView.setState({ starred: true, model: "anima", sort: "oldest", from: "2026-10-01" })
    renderPage()
    await screen.findAllByRole("listitem")
    const query = calls.find((call) => call.path === "/gallery")!.query
    expect(query.get("starred")).toBe("true")
    expect(query.get("model")).toBe("anima")
    expect(query.get("sort")).toBe("oldest")
    expect(query.get("since")).toMatch(/^2026-09-30T|^2026-10-01T/)
    expect(screen.getByRole("button", { name: "Clear filters" })).toBeInTheDocument()
  })

  // "filter by form, folder, model, …" (docs/remi-webui/usage.md): the folder is its own filter,
  // beside the form (the category), named as the server lists the folders.
  it("filters by folder", async () => {
    const calls = mockServer([item(1)], [], [
      { name: "txt2img-images/2026-11-28", count: 3 },
      { name: "txt2img-images/2026-11-29", count: 1 },
    ])
    useGalleryView.setState({ folder: "txt2img-images/2026-11-29" })
    renderPage()
    await screen.findAllByRole("listitem")
    expect(calls.find((call) => call.path === "/gallery")!.query.get("folder")).toBe("txt2img-images/2026-11-29")
    expect(await screen.findByRole("combobox", { name: "Folder" })).toHaveTextContent("txt2img-images/2026-11-29")
    expect(screen.getByRole("button", { name: "Clear filters" })).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Clear filters" }))
    expect(useGalleryView.getState().folder).toBeNull()
    await waitFor(() => expect(calls.filter((call) => call.path === "/gallery").at(-1)!.query.has("folder")).toBe(false))
  })

  // A folder kept from an earlier visit that holds nothing now: the select names it rather than
  // showing a blank filter over an empty gallery.
  it("keeps a stored folder that is gone named in its select", async () => {
    mockServer([], [], [{ name: "extras-images", count: 2 }])
    useGalleryView.setState({ folder: "txt2img-images/2025-01-01" })
    renderPage()
    expect(await screen.findByRole("combobox", { name: "Folder" })).toHaveTextContent("txt2img-images/2025-01-01")
  })

  it("filters Today from today on, so images made after midnight still show", async () => {
    const calls = mockServer([item(1)])
    renderPage()
    await screen.findAllByRole("listitem")
    fireEvent.click(screen.getAllByRole("button", { name: /^Date range/ })[0]!)
    fireEvent.click(await screen.findByRole("button", { name: "Today" }))
    expect(useGalleryView.getState().from).toBe(daysAgo(0))
    expect(useGalleryView.getState().to).toBeNull()
    await waitFor(() => expect(calls.some((call) => call.path === "/gallery" && call.query.has("since"))).toBe(true))
    expect(calls.filter((call) => call.path === "/gallery").every((call) => !call.query.has("until"))).toBe(true)
  })

  it("reads past pages left empty by missing files and counts only what it shows", async () => {
    // the server's first page skipped files that are gone: no items, a cursor, and a stale total
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = new URL((input as Request).url)
      const path = url.pathname.replace("/api/v2", "")
      let data: unknown = {}
      if (path === "/gallery") data = url.searchParams.get("cursor") ? { items: [item(7)], next_cursor: null, total: null } : { items: [], next_cursor: "c1", total: 10006 }
      else if (path === "/gallery/facets") data = { models: [], categories: [], oldest: null, newest: null, total: 1, starred: 0 }
      return new Response(JSON.stringify(data), { status: 200, headers: { "Content-Type": "application/json" } })
    })
    renderPage()
    expect(await screen.findByRole("button", { name: "prompt number 7" })).toBeInTheDocument()
    expect(screen.getByText("Images: 1")).toBeInTheDocument()
    expect(screen.queryByText("No images yet")).not.toBeInTheDocument()
  })

  it("keeps the images shown when a refetch fails", async () => {
    let failing = false
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = new URL((input as Request).url)
      const path = url.pathname.replace("/api/v2", "")
      if (path === "/gallery" && failing) return new Response(JSON.stringify({ detail: "disk unplugged" }), { status: 400, headers: { "Content-Type": "application/json" } })
      let data: unknown = {}
      if (path === "/gallery") data = { items: [item(1), item(2)], next_cursor: null, total: 2 }
      else if (path === "/gallery/facets") data = { models: [], categories: [], oldest: null, newest: null, total: 2, starred: 0 }
      return new Response(JSON.stringify(data), { status: 200, headers: { "Content-Type": "application/json" } })
    })
    renderPage()
    expect(await screen.findByRole("button", { name: "prompt number 1" })).toBeInTheDocument()
    failing = true // outputs.changed, a reconnect: the list is fetched again and that fails
    await act(() => queryClient.refetchQueries({ predicate: (query) => query.queryKey.includes("gallery") }))
    expect(screen.getByRole("button", { name: "prompt number 1" })).toBeInTheDocument()
    expect(screen.queryByText("Gallery unavailable")).not.toBeInTheDocument()
  })

  it("explains an empty library", async () => {
    mockServer([])
    renderPage()
    expect(await screen.findByText("No images yet")).toBeInTheDocument()
  })

  it("fetches an off-page lineage relative into Lightbox before falling back to PNG Info", async () => {
    const offPage = item(99, { name: "parent-99.png", infotext: "off page parent\nSteps: 20, Model: anima" })
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = new URL(typeof input === "string" ? input : (input as Request).url, location.origin)
      const path = url.pathname.replace("/api/v2", "")
      if (path === "/gallery") return Response.json({ items: [item(1)], next_cursor: null, total: 1 })
      if (path === "/gallery/facets") return Response.json({ models: [], categories: [], oldest: null, newest: null, total: 1, starred: 0 })
      if (path === "/boards") return Response.json({ items: [], total: 0 })
      if (path === "/gallery/img1/lineage") {
        return Response.json({
          file_id: "img1",
          item: { file_id: "img1", relation: "self", depth: 0, name: "00001.png" },
          ancestors: [{ file_id: "img99", relation: "init_img", depth: -1, name: "parent-99.png" }],
          siblings: [],
          descendants: [{ file_id: "missing-99", relation: "upscale", depth: 1, name: "missing-99.png" }],
        })
      }
      if (path === "/gallery/img99") return Response.json(offPage)
      if (path === "/gallery/img99/lineage") {
        return Response.json({
          file_id: "img99",
          item: { file_id: "img99", relation: "self", depth: 0, name: "parent-99.png" },
          ancestors: [],
          siblings: [],
          descendants: [{ file_id: "missing-99", relation: "upscale", depth: 1, name: "missing-99.png" }],
        })
      }
      if (path === "/gallery/missing-99") return Response.json({ detail: "not found" }, { status: 404 })
      return Response.json({})
    })

    renderPage()
    fireEvent.click(await screen.findByRole("button", { name: "prompt number 1" }))
    const jumpParent = await screen.findByTitle("Jump to parent-99.png")
    fireEvent.click(jumpParent)

    // Lightbox stays open and displays the fetched off-page item details.
    expect(await screen.findByText("parent-99.png")).toBeInTheDocument()
    expect(screen.getByRole("dialog", { name: "Image viewer" })).toBeInTheDocument()

    // Clicking a relative whose fetch fails falls back to #/png-info?file=...
    location.hash = "#/gallery"
    fireEvent.click(await screen.findByTitle("Jump to missing-99.png"))
    await waitFor(() => expect(location.hash).toBe("#/png-info?file=missing-99"))
    location.hash = ""
  })

  const locales = [
    {
      name: "en",
      lng: "en",
      removeAction: "Remove…",
      removeButton: "Remove",
      deleteFileButton: "Delete file",
      emptyTitle: "No images yet",
      scanButton: "Scan output folders",
    },
    {
      name: "zh_CN",
      lng: "zh-CN",
      removeAction: "移除…",
      removeButton: "移除",
      deleteFileButton: "删除文件",
      emptyTitle: "暂无图片",
      scanButton: "扫描输出文件夹",
    },
  ] as const

  it.each(locales)("resets disk deletion after Delete + Space + Escape and reaches empty state on confirm ($name)", async ({ lng, removeButton, deleteFileButton, emptyTitle, scanButton }) => {
    await act(() => i18n.changeLanguage(lng))
    const user = userEvent.setup()
    const calls = mockServer([item(1)])
    renderPage()

    const tile = await screen.findByRole("button", { name: "prompt number 1" })
    tile.focus()
    fireEvent.keyDown(tile, { key: " " })
    fireEvent.keyDown(window, { key: "Delete" })

    const dialog = await screen.findByRole("alertdialog")
    const checkbox = within(dialog).getByRole("checkbox")
    expect(checkbox).toHaveAttribute("aria-checked", "false")
    checkbox.focus()
    await user.keyboard(" ")
    expect(checkbox).toHaveAttribute("aria-checked", "true")
    expect(within(dialog).getByRole("button", { name: deleteFileButton })).toBeInTheDocument()

    await user.keyboard("{Escape}")
    await waitFor(() => expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument())

    fireEvent.keyDown(window, { key: "Delete" })
    const reopened = await screen.findByRole("alertdialog")
    expect(within(reopened).getByRole("checkbox")).toHaveAttribute("aria-checked", "false")
    const confirm = within(reopened).getByRole("button", { name: removeButton })
    fireEvent.click(confirm)

    await waitFor(() => expect(calls.find((call) => call.path === "/gallery/delete")?.body).toEqual({ ids: ["img1"], delete_files: false }))
    expect(await screen.findByText(emptyTitle)).toBeInTheDocument()
    expect(screen.getByRole("button", { name: scanButton })).toBeInTheDocument()
  })

  it.each(locales)("keeps Lightbox on failed image after HTTP 500, resets disk option, and advances on retry ($name)", async ({ lng, removeAction, removeButton, deleteFileButton }) => {
    await act(() => i18n.changeLanguage(lng))
    let deleteAttempts = 0
    const deleteBodies: unknown[] = []
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const request = typeof input === "string" ? new Request(new URL(input, location.origin), init) : (input as Request)
      const url = new URL(request.url)
      const path = url.pathname.replace("/api/v2", "")
      if (path === "/gallery") return Response.json({ items: [item(1), item(2)], next_cursor: null, total: 2 })
      if (path === "/gallery/facets") return Response.json({ models: [{ name: "anima", count: 2 }], categories: [{ name: "txt2img", count: 2 }], folders: [], oldest: null, newest: null, total: 2, starred: 0 })
      if (path === "/boards") return Response.json({ items: [], total: 0 })
      if (path === "/gallery/delete") {
        deleteAttempts++
        deleteBodies.push(JSON.parse(await request.text()))
        if (deleteAttempts === 1) return Response.json({ detail: "disk error" }, { status: 500 })
        return Response.json({ count: 1 })
      }
      return Response.json({})
    })

    renderPage()
    fireEvent.click(await screen.findByRole("button", { name: "prompt number 1" }))
    const lightbox = await screen.findByRole("dialog")
    expect(within(lightbox).getByText("00001.png")).toBeInTheDocument()

    fireEvent.click(within(lightbox).getByRole("button", { name: removeAction }))
    const firstDialog = await screen.findByRole("alertdialog")
    fireEvent.click(within(firstDialog).getByRole("checkbox"))
    fireEvent.click(within(firstDialog).getByRole("button", { name: deleteFileButton }))

    await waitFor(() => expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument())
    expect(deleteBodies).toEqual([{ ids: ["img1"], delete_files: true }])
    expect(within(lightbox).getByText("00001.png")).toBeInTheDocument()
    expect(within(lightbox).queryByText("00002.png")).not.toBeInTheDocument()

    fireEvent.click(within(lightbox).getByRole("button", { name: removeAction }))
    const retryDialog = await screen.findByRole("alertdialog")
    expect(within(retryDialog).getByRole("checkbox")).toHaveAttribute("aria-checked", "false")
    fireEvent.click(within(retryDialog).getByRole("button", { name: removeButton }))

    await waitFor(() => expect(within(lightbox).getByText("00002.png")).toBeInTheDocument())
    expect(deleteBodies).toEqual([
      { ids: ["img1"], delete_files: true },
      { ids: ["img1"], delete_files: false },
    ])
  })
})
