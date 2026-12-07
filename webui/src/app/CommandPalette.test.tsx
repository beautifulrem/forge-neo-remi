import { fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import CommandPalette from "./CommandPalette"
import { type Command, useCommands } from "./commands"

describe("CommandPalette", () => {
  const ran: string[] = []
  const make = (id: string, label: string, group: string, extra: Partial<Command> = {}): Command => ({
    id,
    label,
    group,
    run: () => ran.push(id),
    ...extra,
  })

  beforeEach(() => {
    ran.length = 0
    vi.spyOn(window, "requestAnimationFrame").mockImplementation((cb) => {
      cb(0)
      return 1
    })
    useCommands.setState({
      palette: true,
      paletteLoaded: true,
      sources: {
        shell: [
          make("nav:generate", "Generate", "Pages"),
          make("nav:gallery", "Gallery", "Pages", { keywords: ["images", "history"] }),
          make("theme:light", "Light theme", "Appearance", { shortcut: "Mod+L" }),
          make("theme:dark", "Dark theme", "Appearance"),
        ],
      },
    })
  })

  afterEach(() => {
    useCommands.setState({ palette: false, sources: {} })
    vi.restoreAllMocks()
  })

  it("filters by label and keywords, ranks exact matches first, and executes on Enter", () => {
    render(<CommandPalette />)
    const input = screen.getByRole("combobox")
    expect(screen.getAllByRole("option")).toHaveLength(4)

    fireEvent.change(input, { target: { value: "images" } })
    const options = screen.getAllByRole("option")
    expect(options).toHaveLength(1)
    expect(options[0]).toHaveTextContent("Gallery")
    expect(options[0]).toHaveAttribute("aria-selected", "true")
    expect(options[0]).toHaveAttribute("data-selected", "true")

    fireEvent.keyDown(input, { key: "Enter" })
    expect(ran).toEqual(["nav:gallery"])
    expect(useCommands.getState().palette).toBe(false)
  })

  it("loops keyboard navigation with ArrowDown, ArrowUp, Home, and End", () => {
    render(<CommandPalette />)
    const input = screen.getByRole("combobox")
    const selectedText = () => screen.getByRole("option", { selected: true }).textContent

    expect(selectedText()).toContain("Generate")
    fireEvent.keyDown(input, { key: "ArrowUp" })
    expect(selectedText()).toContain("Dark theme")
    fireEvent.keyDown(input, { key: "ArrowDown" })
    expect(selectedText()).toContain("Generate")
    fireEvent.keyDown(input, { key: "End" })
    expect(selectedText()).toContain("Dark theme")
    fireEvent.keyDown(input, { key: "Home" })
    expect(selectedText()).toContain("Generate")
  })

  it("shows empty status when nothing matches and resets query on reopen", () => {
    const { rerender } = render(<CommandPalette />)
    const input = screen.getByRole("combobox")

    fireEvent.change(input, { target: { value: "zzzz-no-match" } })
    expect(screen.queryAllByRole("option")).toHaveLength(0)
    expect(screen.getByRole("status")).toHaveTextContent("No results.")

    useCommands.setState({ palette: false })
    rerender(<CommandPalette />)
    useCommands.setState({ palette: true })
    rerender(<CommandPalette />)
    expect(screen.getByRole("combobox")).toHaveValue("")
    expect(screen.getAllByRole("option")).toHaveLength(4)
  })
})
