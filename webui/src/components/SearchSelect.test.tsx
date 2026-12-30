import { render, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { describe, expect, it, vi } from "vitest"
import { SearchSelect } from "./SearchSelect"

const options = ["Euler a", "Euler", "DPM++ 2M"].map((value) => ({ value, label: value }))

describe("SearchSelect", () => {
  it("picks the exact match with Enter, before longer matches listed earlier", async () => {
    const user = userEvent.setup()
    const onValueChange = vi.fn()
    render(<SearchSelect options={options} value="DPM++ 2M" onValueChange={onValueChange} aria-label="Sampler" />)
    await user.click(screen.getByRole("combobox", { name: "Sampler" }))
    await user.click(await screen.findByPlaceholderText("Search…"))
    // Enter right after the last letter: each item carries its index, so the exact match that
    // moved to the top is the one Enter picks, before Base UI has read the list's new DOM order
    await user.keyboard("euler{Enter}")
    await waitFor(() => expect(onValueChange).toHaveBeenCalledWith("Euler"))
    expect(onValueChange).toHaveBeenCalledTimes(1)
  })

  it("picks the first match with Enter while filtering", async () => {
    const user = userEvent.setup()
    const onValueChange = vi.fn()
    render(<SearchSelect options={options} value="Euler" onValueChange={onValueChange} aria-label="Sampler" />)
    await user.click(screen.getByRole("combobox", { name: "Sampler" }))
    await user.click(await screen.findByPlaceholderText("Search…"))
    await user.keyboard("dpm{Enter}")
    await waitFor(() => expect(onValueChange).toHaveBeenCalledWith("DPM++ 2M"))
  })

  it("names its popup dialog after the trigger's label", async () => {
    const user = userEvent.setup()
    render(
      <>
        <label htmlFor="sampler">Sampling method</label>
        <SearchSelect id="sampler" options={options} value="Euler" onValueChange={() => {}} />
      </>,
    )
    await user.click(screen.getByRole("combobox", { name: "Sampling method" }))
    expect(await screen.findByRole("dialog", { name: "Sampling method" })).toBeInTheDocument()
  })

  it("names its popup dialog after an aria-label", async () => {
    const user = userEvent.setup()
    render(<SearchSelect options={options} value="Euler" onValueChange={() => {}} aria-label="Checkpoint" />)
    await user.click(screen.getByRole("combobox", { name: "Checkpoint" }))
    expect(await screen.findByRole("dialog", { name: "Checkpoint" })).toBeInTheDocument()
  })

  it("renders emptyContent when options is empty instead of No matches", async () => {
    const user = userEvent.setup()
    const onRefresh = vi.fn()
    render(
      <SearchSelect
        options={[]}
        value={null}
        onValueChange={() => {}}
        aria-label="Checkpoint"
        emptyContent={
          <div>
            <p>Install a checkpoint first</p>
            <button type="button" onClick={onRefresh}>
              Refresh
            </button>
          </div>
        }
      />,
    )
    await user.click(screen.getByRole("combobox", { name: "Checkpoint" }))
    expect(await screen.findByText("Install a checkpoint first")).toBeInTheDocument()
    expect(screen.queryByText("No matches")).toBeNull()
    await user.click(screen.getByRole("button", { name: "Refresh" }))
    expect(onRefresh).toHaveBeenCalledTimes(1)
  })

  it("keeps No matches when options is non-empty and search matches nothing, even with emptyContent", async () => {
    const user = userEvent.setup()
    render(
      <SearchSelect
        options={options}
        value="Euler"
        onValueChange={() => {}}
        aria-label="Sampler"
        emptyContent={<p>Install a sampler</p>}
      />,
    )
    await user.click(screen.getByRole("combobox", { name: "Sampler" }))
    await user.click(await screen.findByPlaceholderText("Search…"))
    await user.keyboard("zzzz-unmatched")
    expect(await screen.findByText("No matches")).toBeInTheDocument()
    expect(screen.queryByText("Install a sampler")).toBeNull()
  })

  it("falls back to No matches when options is empty and emptyContent is omitted", async () => {
    const user = userEvent.setup()
    render(<SearchSelect options={[]} value={null} onValueChange={() => {}} aria-label="Sampler" />)
    await user.click(screen.getByRole("combobox", { name: "Sampler" }))
    expect(await screen.findByText("No matches")).toBeInTheDocument()
  })

  it("commits a highlighted option once with ArrowDown + Enter in allowCustom mode", async () => {
    const user = userEvent.setup()
    const onValueChange = vi.fn()
    render(<SearchSelect options={options} value={null} onValueChange={onValueChange} allowCustom aria-label="Sampler" />)
    const trigger = screen.getByRole("combobox", { name: "Sampler" })
    await user.click(trigger)
    const input = await screen.findByRole("combobox", { name: "Search…" })
    await user.type(input, "eul")
    await user.keyboard("{ArrowDown}{Enter}")
    await waitFor(() => expect(onValueChange).toHaveBeenCalledWith("Euler a"))
    expect(onValueChange).toHaveBeenCalledTimes(1)
    await waitFor(() => expect(screen.queryByRole("dialog", { name: "Sampler" })).toBeNull())
  })

  it("commits a custom value with Enter, closes the popup, and restores focus to the trigger", async () => {
    const user = userEvent.setup()
    const onValueChange = vi.fn()
    render(<SearchSelect options={options} value={null} onValueChange={onValueChange} allowCustom aria-label="Sampler" />)
    const trigger = screen.getByRole("combobox", { name: "Sampler" })
    await user.click(trigger)
    const input = await screen.findByRole("combobox", { name: "Search…" })
    await user.type(input, "My Custom Sampler{Enter}")
    await waitFor(() => expect(onValueChange).toHaveBeenCalledWith("My Custom Sampler"))
    expect(onValueChange).toHaveBeenCalledTimes(1)
    await waitFor(() => expect(screen.queryByRole("dialog", { name: "Sampler" })).toBeNull())
    await waitFor(() => expect(trigger).toHaveFocus())
  })

  it("commits a custom value via the Use button with keyboard, exposes a focus ring, closes the popup, and restores focus", async () => {
    const user = userEvent.setup()
    const onValueChange = vi.fn()
    render(<SearchSelect options={options} value={null} onValueChange={onValueChange} allowCustom aria-label="Sampler" />)
    const trigger = screen.getByRole("combobox", { name: "Sampler" })
    await user.click(trigger)
    const input = await screen.findByRole("combobox", { name: "Search…" })
    await user.type(input, "Custom One")
    const useButton = await screen.findByRole("button", { name: /Use “Custom One”/ })
    expect(useButton.className).toContain("focus-visible:ring-3")
    expect(useButton.className).toContain("focus-visible:ring-focus-ring")
    useButton.focus()
    expect(useButton).toHaveFocus()
    await user.keyboard("{Enter}")
    await waitFor(() => expect(onValueChange).toHaveBeenCalledWith("Custom One"))
    expect(onValueChange).toHaveBeenCalledTimes(1)
    await waitFor(() => expect(screen.queryByRole("dialog", { name: "Sampler" })).toBeNull())
    await waitFor(() => expect(trigger).toHaveFocus())
  })

  it("gives the search input an accessible name and keeps the status live region mounted without empty:hidden", async () => {
    const user = userEvent.setup()
    render(<SearchSelect options={options} value="Euler" onValueChange={() => {}} aria-label="Sampler" />)
    await user.click(screen.getByRole("combobox", { name: "Sampler" }))
    const input = await screen.findByRole("combobox", { name: "Search…" })
    expect(input).toHaveAttribute("aria-label", "Search…")
    const status = screen.getByRole("status")
    expect(status).toBeInTheDocument()
    expect(status.className).not.toContain("empty:hidden")
    expect(status.className).toContain("empty:p-0")
  })

  it("cancels with Escape and resets the search query when reopened", async () => {
    const user = userEvent.setup()
    const onValueChange = vi.fn()
    render(<SearchSelect options={options} value="Euler" onValueChange={onValueChange} allowCustom aria-label="Sampler" />)
    const trigger = screen.getByRole("combobox", { name: "Sampler" })
    await user.click(trigger)
    const input = await screen.findByRole("combobox", { name: "Search…" })
    await user.type(input, "temporary query")
    await user.keyboard("{Escape}")
    await waitFor(() => expect(screen.queryByRole("dialog", { name: "Sampler" })).toBeNull())
    await waitFor(() => expect(trigger).toHaveFocus())
    expect(onValueChange).not.toHaveBeenCalled()
    await user.click(trigger)
    expect(await screen.findByRole("combobox", { name: "Search…" })).toHaveValue("")
  })
})
