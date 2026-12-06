import { renderHook } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { padDirection, useGamepadNavigation, wheelDirection } from "./gamepad"

const pad = (x: number, pressed: number[] = []) => ({ axes: [x, 0], buttons: Array.from({ length: 17 }, (_, i) => ({ pressed: pressed.includes(i) })) })

describe("lightbox gamepad", () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it("reads the left stick past the dead zone and the d-pad", () => {
    expect(padDirection([null, pad(0.2)])).toBe(0)
    expect(padDirection([pad(-0.8)])).toBe(-1)
    expect(padDirection([null, pad(0.9)])).toBe(1)
    expect(padDirection([pad(0, [14])])).toBe(-1)
    expect(padDirection([pad(0, [15])])).toBe(1)
  })

  it("steps immediately on a direction reversal while throttling held repeats", () => {
    const frames: FrameRequestCallback[] = []
    vi.spyOn(window, "requestAnimationFrame").mockImplementation((cb) => frames.push(cb))
    vi.spyOn(window, "cancelAnimationFrame").mockImplementation(() => {})
    let current = [pad(1)]
    const original = Object.getOwnPropertyDescriptor(navigator, "getGamepads")
    Object.defineProperty(navigator, "getGamepads", { configurable: true, value: () => current })
    try {
      const steps: number[] = []
      const { unmount } = renderHook(() => useGamepadNavigation(true, 250, (delta) => steps.push(delta)))
      const tick = (now: number) => frames.shift()?.(now)

      tick(100) // right: steps immediately
      tick(116) // held right within repeatMs: throttled
      tick(350) // held right at repeatMs: repeats
      current = [pad(0, [14])]
      tick(366) // immediate reversal to d-pad left within repeatMs: steps immediately
      tick(382) // held left within repeatMs: throttled
      current = [pad(0)]
      tick(400) // neutral resets repeat state
      current = [pad(0, [14])]
      tick(416) // fresh left press after neutral: steps immediately

      expect(steps).toEqual([1, 1, -1, -1])
      unmount()
    } finally {
      if (original) Object.defineProperty(navigator, "getGamepads", original)
      else delete (navigator as Partial<Navigator>).getGamepads
    }
  })

  it("turns the page on a mostly horizontal wheel only", () => {
    expect(wheelDirection({ deltaX: -40, deltaY: 3 })).toBe(-1)
    expect(wheelDirection({ deltaX: 1, deltaY: 0 })).toBe(1)
    expect(wheelDirection({ deltaX: 0.2, deltaY: 0 })).toBe(0)
    expect(wheelDirection({ deltaX: 10, deltaY: 30 })).toBe(0) // vertical: zoom
    expect(wheelDirection({ deltaX: 50, deltaY: 0, ctrlKey: true })).toBe(0) // pinch
  })
})
