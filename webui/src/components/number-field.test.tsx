import { act, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { i18n } from "@/i18n"
import { Checkbox } from "./ui/checkbox"
import { NumberField } from "./ui/number-field"
import { Switch } from "./ui/switch"

describe("NumberField", () => {
  afterEach(async () => {
    await act(() => i18n.changeLanguage("en"))
  })

  it("names its stepper buttons in the current language", async () => {
    i18n.addResourceBundle("zh-CN", "chrome", { Increase: "增加", Decrease: "减少" }, true, true)
    render(<NumberField aria-label="Steps" defaultValue={20} />)
    expect(screen.getByRole("button", { name: "Increase" })).toBeInTheDocument()
    await act(() => i18n.changeLanguage("zh-CN"))
    expect(screen.getByRole("button", { name: "增加" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "减少" })).toBeInTheDocument()
  })

  it("supports stepping via buttons and keyboard shortcuts with clamping", () => {
    const onChange = vi.fn()
    const onCommit = vi.fn()
    render(<NumberField aria-label="Weight" defaultValue={1} min={0} max={2} step={0.5} smallStep={0.1} onValueChange={onChange} onValueCommitted={onCommit} />)
    const input = screen.getByRole("textbox", { name: "Weight" })

    fireEvent.click(screen.getByRole("button", { name: "Increase" }))
    expect(input).toHaveValue("1.5")
    expect(onCommit).toHaveBeenLastCalledWith(1.5)

    fireEvent.keyDown(input, { key: "ArrowDown", altKey: true })
    expect(input).toHaveValue("1.4")

    fireEvent.keyDown(input, { key: "End" })
    expect(input).toHaveValue("2")
    expect(screen.getByRole("button", { name: "Increase" })).toBeDisabled()

    fireEvent.keyDown(input, { key: "Home" })
    expect(input).toHaveValue("0")
    expect(screen.getByRole("button", { name: "Decrease" })).toBeDisabled()
  })

  it("commits typed values on Enter/blur, clears to null, and reverts invalid text", () => {
    const onCommit = vi.fn()
    render(<NumberField aria-label="Count" defaultValue={5} min={1} max={10} onValueCommitted={onCommit} />)
    const input = screen.getByRole("textbox", { name: "Count" })

    fireEvent.change(input, { target: { value: "99" } })
    fireEvent.keyDown(input, { key: "Enter" })
    expect(input).toHaveValue("10")
    expect(onCommit).toHaveBeenLastCalledWith(10)

    fireEvent.change(input, { target: { value: "not-a-number" } })
    fireEvent.blur(input)
    expect(input).toHaveValue("10")

    fireEvent.change(input, { target: { value: "" } })
    fireEvent.blur(input)
    expect(input).toHaveValue("")
    expect(onCommit).toHaveBeenLastCalledWith(null)
  })
})

describe("Checkbox and Switch", () => {
  it("toggle checked state and honor disabled", () => {
    const onCheck = vi.fn()
    const onSwitch = vi.fn()
    render(
      <>
        <Checkbox aria-label="Accept" onCheckedChange={onCheck} />
        <Switch aria-label="Enable" defaultChecked onCheckedChange={onSwitch} />
        <Switch aria-label="Locked" disabled onCheckedChange={onSwitch} />
      </>,
    )
    const box = screen.getByRole("checkbox", { name: "Accept" })
    expect(box).not.toBeChecked()
    fireEvent.click(box)
    expect(box).toBeChecked()
    expect(onCheck).toHaveBeenCalledWith(true)

    const sw = screen.getByRole("switch", { name: "Enable" })
    expect(sw).toBeChecked()
    fireEvent.click(sw)
    expect(sw).not.toBeChecked()
    expect(onSwitch).toHaveBeenCalledWith(false)

    const locked = screen.getByRole("switch", { name: "Locked" })
    expect(locked).toHaveAttribute("aria-disabled", "true")
    fireEvent.click(locked)
    expect(onSwitch).toHaveBeenCalledTimes(1)
  })
})
