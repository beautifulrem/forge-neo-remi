/** Captures a pointer drag on `target` until pointerup/pointercancel, restoring any body cursor override. */
export function startPointerDrag(
  target: HTMLElement,
  pointerId: number,
  {
    cursor,
    onMove,
    onEnd,
  }: {
    cursor?: string
    onMove: (event: PointerEvent) => void
    onEnd?: () => void
  },
): void {
  target.setPointerCapture?.(pointerId)
  const previousCursor = cursor ? document.body.style.cursor : undefined
  if (cursor) document.body.style.cursor = cursor
  let ended = false
  const finish = () => {
    if (ended) return
    ended = true
    target.removeEventListener("pointermove", onMove)
    target.removeEventListener("pointerup", finish)
    target.removeEventListener("pointercancel", finish)
    target.removeEventListener("lostpointercapture", finish)
    if (previousCursor !== undefined) document.body.style.cursor = previousCursor
    onEnd?.()
  }
  target.addEventListener("pointermove", onMove)
  target.addEventListener("pointerup", finish)
  target.addEventListener("pointercancel", finish)
  target.addEventListener("lostpointercapture", finish)
}
