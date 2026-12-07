import { act, renderHook } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { useMediaQuery } from "./use-media-query"

describe("useMediaQuery", () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it("shares one MediaQueryList listener across subscribers and cleans up on final unmount", () => {
    let matches = false
    const addEventListener = vi.fn()
    const removeEventListener = vi.fn()
    const matchMedia = vi.spyOn(window, "matchMedia").mockImplementation((query: string) => ({
      get matches() {
        return matches
      },
      media: query,
      onchange: null,
      addEventListener,
      removeEventListener,
      addListener: () => {},
      removeListener: () => {},
      dispatchEvent: () => false,
    }) as MediaQueryList)

    const a = renderHook(() => useMediaQuery("(min-width: 64rem)"))
    const callsAfterA = matchMedia.mock.calls.length
    const b = renderHook(() => useMediaQuery("(min-width: 64rem)"))

    expect(a.result.current).toBe(false)
    expect(b.result.current).toBe(false)
    expect(addEventListener).toHaveBeenCalledTimes(1)
    expect(matchMedia).toHaveBeenCalledTimes(callsAfterA)

    const onChange = addEventListener.mock.calls[0]?.[1] as () => void
    act(() => {
      matches = true
      onChange()
    })
    expect(a.result.current).toBe(true)
    expect(b.result.current).toBe(true)

    a.unmount()
    expect(removeEventListener).toHaveBeenCalledTimes(0)
    b.unmount()
    expect(removeEventListener).toHaveBeenCalledTimes(1)
  })
})
