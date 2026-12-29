import { useState } from "react"
import { act, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { i18n } from "@/i18n"
import { Checkbox } from "./ui/checkbox"
import { NumberField } from "./ui/number-field"
import { RadioGroup, RadioGroupItem } from "./ui/radio-group"
import { Switch } from "./ui/switch"

function ControlledSliderLike({ initial = 20, min = 1, max = 150 }: { initial?: number; min?: number; max?: number }) {
  const [value, setValue] = useState(initial)
  return <NumberField aria-label="Steps" value={value} min={min} max={max} step={1} onValueChange={(next) => next !== null && setValue(Math.round(next))} />
}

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
    expect(onCommit).toHaveBeenCalledTimes(1)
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

  it("allows clearing, decimal typing, Escape revert, and out-of-range typing in controlled callers that ignore null", () => {
    render(<ControlledSliderLike initial={20} min={64} max={4096} />)
    const input = screen.getByRole("textbox", { name: "Steps" })
    fireEvent.focus(input)

    // Backspace to empty stays empty even though parent ignores null
    fireEvent.change(input, { target: { value: "" } })
    expect(input).toHaveValue("")

    // Typing "1" on min=64 does not prematurely snap to "64"
    fireEvent.change(input, { target: { value: "1" } })
    expect(input).toHaveValue("1")

    // Incomplete decimal "0." stays intact while typing
    fireEvent.change(input, { target: { value: "0." } })
    expect(input).toHaveValue("0.")

    // Typing a float while parent rounds stays intact until blur
    fireEvent.change(input, { target: { value: "100.5" } })
    expect(input).toHaveValue("100.5")

    // Escape restores the pre-edit value (20)
    fireEvent.keyDown(input, { key: "Escape" })
    expect(input).toHaveValue("20")

    // Re-type valid number and commit on blur
    fireEvent.change(input, { target: { value: "512" } })
    fireEvent.blur(input)
    expect(input).toHaveValue("512")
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

describe("Checkbox, Switch, and RadioGroup", () => {
  it("toggle checked state, ignore Enter on checkbox, and honor disabled", () => {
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
    const enterEvent = new KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true })
    box.dispatchEvent(enterEvent)
    expect(enterEvent.defaultPrevented).toBe(true)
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

  it("manages controlled and uncontrolled toggle state with data-checked and data-unchecked on Checkbox and Switch", () => {
    const onCheckChange = vi.fn()
    const onSwitchChange = vi.fn()
    const { rerender } = render(
      <>
        <Checkbox aria-label="Uncontrolled Box" />
        <Switch aria-label="Uncontrolled Switch" defaultChecked />
        <Checkbox aria-label="Controlled Box" checked={false} onCheckedChange={onCheckChange} />
        <Switch aria-label="Controlled Switch" checked={true} onCheckedChange={onSwitchChange} />
      </>,
    )

    const uncontrolledBox = screen.getByRole("checkbox", { name: "Uncontrolled Box" })
    expect(uncontrolledBox).toHaveAttribute("data-unchecked", "")
    expect(uncontrolledBox).not.toHaveAttribute("data-checked")
    fireEvent.click(uncontrolledBox)
    expect(uncontrolledBox).toBeChecked()
    expect(uncontrolledBox).toHaveAttribute("data-checked", "")
    expect(uncontrolledBox).not.toHaveAttribute("data-unchecked")

    const uncontrolledSwitch = screen.getByRole("switch", { name: "Uncontrolled Switch" })
    expect(uncontrolledSwitch).toHaveAttribute("data-checked", "")
    expect(uncontrolledSwitch).not.toHaveAttribute("data-unchecked")
    fireEvent.click(uncontrolledSwitch)
    expect(uncontrolledSwitch).not.toBeChecked()
    expect(uncontrolledSwitch).toHaveAttribute("data-unchecked", "")
    expect(uncontrolledSwitch).not.toHaveAttribute("data-checked")

    const controlledBox = screen.getByRole("checkbox", { name: "Controlled Box" })
    expect(controlledBox).toHaveAttribute("data-unchecked", "")
    expect(controlledBox).not.toHaveAttribute("data-checked")
    fireEvent.click(controlledBox)
    expect(onCheckChange).toHaveBeenCalledWith(true)
    expect(controlledBox).not.toBeChecked()
    expect(controlledBox).toHaveAttribute("data-unchecked", "")

    const controlledSwitch = screen.getByRole("switch", { name: "Controlled Switch" })
    expect(controlledSwitch).toHaveAttribute("data-checked", "")
    expect(controlledSwitch).not.toHaveAttribute("data-unchecked")
    fireEvent.click(controlledSwitch)
    expect(onSwitchChange).toHaveBeenCalledWith(false)
    expect(controlledSwitch).toBeChecked()
    expect(controlledSwitch).toHaveAttribute("data-checked", "")

    rerender(
      <>
        <Checkbox aria-label="Uncontrolled Box" />
        <Switch aria-label="Uncontrolled Switch" defaultChecked />
        <Checkbox aria-label="Controlled Box" checked={true} onCheckedChange={onCheckChange} />
        <Switch aria-label="Controlled Switch" checked={false} onCheckedChange={onSwitchChange} />
      </>,
    )
    expect(controlledBox).toBeChecked()
    expect(controlledBox).toHaveAttribute("data-checked", "")
    expect(controlledBox).not.toHaveAttribute("data-unchecked")
    expect(controlledSwitch).not.toBeChecked()
    expect(controlledSwitch).toHaveAttribute("data-unchecked", "")
    expect(controlledSwitch).not.toHaveAttribute("data-checked")
  })

  it("runs caller onClick before toggling, cancels on preventDefault(), and guards disabled on Checkbox and Switch", () => {
    const onBoxChange = vi.fn()
    const onSwitchChange = vi.fn()
    const onBoxPreventedClick = vi.fn((event: React.MouseEvent<HTMLButtonElement>) => event.preventDefault())
    const onSwitchPreventedClick = vi.fn((event: React.MouseEvent<HTMLButtonElement>) => event.preventDefault())
    const onDisabledBoxChange = vi.fn()
    const onDisabledSwitchChange = vi.fn()

    render(
      <>
        <Checkbox aria-label="Guarded Box" onClick={onBoxPreventedClick} onCheckedChange={onBoxChange} />
        <Switch aria-label="Guarded Switch" defaultChecked onClick={onSwitchPreventedClick} onCheckedChange={onSwitchChange} />
        <Checkbox aria-label="Disabled Box" disabled onCheckedChange={onDisabledBoxChange} />
        <Switch aria-label="Disabled Switch" disabled defaultChecked onCheckedChange={onDisabledSwitchChange} />
      </>,
    )

    const guardedBox = screen.getByRole("checkbox", { name: "Guarded Box" })
    fireEvent.click(guardedBox)
    expect(onBoxPreventedClick).toHaveBeenCalledTimes(1)
    expect(onBoxChange).not.toHaveBeenCalled()
    expect(guardedBox).not.toBeChecked()
    expect(guardedBox).toHaveAttribute("data-unchecked", "")

    const guardedSwitch = screen.getByRole("switch", { name: "Guarded Switch" })
    fireEvent.click(guardedSwitch)
    expect(onSwitchPreventedClick).toHaveBeenCalledTimes(1)
    expect(onSwitchChange).not.toHaveBeenCalled()
    expect(guardedSwitch).toBeChecked()
    expect(guardedSwitch).toHaveAttribute("data-checked", "")

    const disabledBox = screen.getByRole("checkbox", { name: "Disabled Box" })
    expect(disabledBox).toBeDisabled()
    expect(disabledBox).toHaveAttribute("aria-disabled", "true")
    expect(disabledBox).toHaveAttribute("data-disabled", "")
    expect(disabledBox).toHaveAttribute("data-unchecked", "")
    fireEvent.click(disabledBox)
    expect(onDisabledBoxChange).not.toHaveBeenCalled()
    expect(disabledBox).not.toBeChecked()

    const disabledSwitch = screen.getByRole("switch", { name: "Disabled Switch" })
    expect(disabledSwitch).toBeDisabled()
    expect(disabledSwitch).toHaveAttribute("aria-disabled", "true")
    expect(disabledSwitch).toHaveAttribute("data-disabled", "")
    expect(disabledSwitch).toHaveAttribute("data-checked", "")
    fireEvent.click(disabledSwitch)
    expect(onDisabledSwitchChange).not.toHaveBeenCalled()
    expect(disabledSwitch).toBeChecked()
  })

  it("keeps the first enabled radio tabbable when unselected or unmatched", () => {
    const onChange = vi.fn()
    const { rerender } = render(
      <RadioGroup aria-label="Mode" value={null} onValueChange={onChange}>
        <RadioGroupItem value="a" aria-label="A" />
        <RadioGroupItem value="b" aria-label="B" />
      </RadioGroup>,
    )
    expect(screen.getByRole("radio", { name: "A" })).toHaveAttribute("tabindex", "0")
    expect(screen.getByRole("radio", { name: "B" })).toHaveAttribute("tabindex", "-1")

    rerender(
      <RadioGroup aria-label="Mode" value="unknown" onValueChange={onChange}>
        <RadioGroupItem value="a" aria-label="A" />
        <RadioGroupItem value="b" aria-label="B" />
      </RadioGroup>,
    )
    expect(screen.getByRole("radio", { name: "A" })).toHaveAttribute("tabindex", "0")
    expect(screen.getByRole("radio", { name: "B" })).toHaveAttribute("tabindex", "-1")
  })
})
