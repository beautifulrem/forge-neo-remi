"use client"

/**
 * Shared shell for on-demand Base UI popups (`dropdown-menu.tsx`, `popover.tsx`):
 * renders the light trigger immediately, fetches the implementation module on
 * hover/focus/open, suppresses accidental reopen when an outside press on the
 * trigger just closed the popup, and anchors the popup with `finalFocus`.
 */
import { mergeProps } from "@base-ui/react/merge-props"
import * as React from "react"
import { type LazyModule, loadForUse, prefetch } from "@/lib/lazy-module"
import { finalFocus, pressedOn, useMergedRef } from "./final-focus"

type OpenChangeDetails = { reason?: string; event?: Event } | undefined

type BaseRootProps<Details> = {
  open?: boolean
  defaultOpen?: boolean
  onOpenChange?: (open: boolean, details: Details) => void
  children?: unknown
}

type BaseTriggerProps = Omit<React.ComponentProps<"button">, "className" | "style"> & {
  render?: React.ReactElement | ((props: never, state: never) => React.ReactElement)
  ref?: React.Ref<unknown>
  className?: string | ((state: never) => string | undefined)
  style?: React.CSSProperties | ((state: never) => React.CSSProperties | undefined)
  nativeButton?: unknown
  openOnHover?: unknown
  delay?: unknown
  closeDelay?: unknown
  handle?: unknown
  payload?: unknown
}

type PopupState<RootProps, Details> = {
  open: boolean
  setOpen: (open: boolean, details?: Details) => void
  toggle: () => void
  root: Omit<RootProps, "open" | "defaultOpen" | "onOpenChange" | "children">
  anchor: HTMLElement | null
  setAnchor: (element: HTMLElement | null) => void
  triggerId: string
  popupId: string
}

type LazyPopupOptions<M, RootProps, ContentProps> = {
  name: string
  triggerName: string
  contentName: string
  triggerSlot: string
  hasPopup: "menu" | "dialog"
  withTriggerId?: boolean
  openOnArrowKey?: boolean
  implementation: LazyModule<M>
  pick: (module: M) => {
    Root: React.ComponentType<RootProps>
    Content: React.ComponentType<ContentProps & { id?: string; anchor?: HTMLElement | null; finalFocus?: () => HTMLElement | boolean }>
  }
}

export function createLazyPopup<
  M,
  RootProps extends BaseRootProps<Details>,
  TriggerProps extends BaseTriggerProps,
  ContentProps extends object,
  Details extends OpenChangeDetails = Parameters<NonNullable<RootProps["onOpenChange"]>>[1],
>({ name, triggerName, contentName, triggerSlot, hasPopup, withTriggerId = false, openOnArrowKey = false, implementation, pick }: LazyPopupOptions<M, RootProps, ContentProps>) {
  const Context = React.createContext<PopupState<RootProps, Details> | null>(null)

  function usePopup(part: string): PopupState<RootProps, Details> {
    const popup = React.useContext(Context)
    if (!popup) throw new Error(`<${part}> must be inside <${name}>`)
    return popup
  }

  function Root({ open: openProp, defaultOpen = false, onOpenChange, children, ...root }: RootProps) {
    const [ownOpen, setOwnOpen] = React.useState(defaultOpen)
    const open = openProp ?? ownOpen
    const [anchor, setAnchor] = React.useState<HTMLElement | null>(null)
    // when a press on the trigger (an outside press for the open popup) last closed it: the
    // click that follows must not open it again
    const closedAt = React.useRef(-Infinity)
    const triggerId = React.useId()
    const popupId = React.useId()
    const setOpen = (next: boolean, details?: Details) => {
      if (!next && details?.reason === "outside-press" && pressedOn(anchor, details.event)) closedAt.current = performance.now()
      if (openProp === undefined) setOwnOpen(next)
      onOpenChange?.(next, details as Details)
    }
    const toggle = () => {
      if (!open && performance.now() - closedAt.current < 400) return
      setOpen(!open)
    }
    // a popup whose code could not load closes again: the next press asks for it again
    const loadFailed = React.useEffectEvent(() => setOpen(false))
    React.useEffect(() => {
      if (open) loadForUse(implementation, loadFailed)
    }, [open])
    return <Context value={{ open, setOpen, toggle, root, anchor, setAnchor, triggerId, popupId }}>{children as React.ReactNode}</Context>
  }

  function Trigger({
    render,
    children,
    ref,
    className,
    style,
    // Base UI trigger options without meaning here (the popup opens on press)
    nativeButton: _nativeButton,
    openOnHover: _openOnHover,
    delay: _delay,
    closeDelay: _closeDelay,
    handle: _handle,
    payload: _payload,
    ...props
  }: TriggerProps) {
    const popup = usePopup(triggerName)
    const state = { open: popup.open, disabled: Boolean(props.disabled) } as never
    const elementRef = React.isValidElement(render) ? (render.props as { ref?: React.Ref<HTMLElement> }).ref : undefined
    const setRef = useMergedRef<HTMLElement>(popup.setAnchor, ref as React.Ref<HTMLElement> | undefined, elementRef)
    const own: React.ComponentProps<"button"> & Record<string, unknown> = {
      ...(withTriggerId ? { id: popup.triggerId } : {}),
      type: "button",
      "data-slot": triggerSlot,
      "aria-haspopup": hasPopup,
      "aria-expanded": popup.open,
      "aria-controls": popup.open ? popup.popupId : undefined,
      "data-popup-open": popup.open ? "" : undefined,
      className: typeof className === "function" ? className(state) : className,
      style: typeof style === "function" ? style(state) : style,
      // intent: fetch the popup before the press
      onPointerEnter: () => prefetch(implementation),
      onFocus: () => prefetch(implementation),
      onClick: (event: React.MouseEvent) => {
        if (!event.defaultPrevented && !props.disabled) popup.toggle()
      },
      ...(openOnArrowKey
        ? {
            onKeyDown: (event: React.KeyboardEvent) => {
              if (popup.open || props.disabled || (event.key !== "ArrowDown" && event.key !== "ArrowUp")) return
              event.preventDefault()
              popup.setOpen(true)
            },
          }
        : {}),
      children,
    }
    const merged = { ...mergeProps<"button">(own, props as React.ComponentProps<"button">), ref: setRef }
    if (typeof render === "function") return render(merged as never, state)
    if (React.isValidElement(render)) {
      const element = render as React.ReactElement<Record<string, unknown>>
      return React.cloneElement(element, { ...mergeProps<"button">(merged, element.props as React.ComponentProps<"button">), ref: setRef })
    }
    return <button {...merged} />
  }

  function Content(props: ContentProps) {
    const popup = usePopup(contentName)
    const module = implementation.useModule()
    if (!module) return null
    const { Root: ImplRoot, Content: ImplContent } = pick(module)
    return (
      <ImplRoot {...(popup.root as RootProps)} open={popup.open} onOpenChange={popup.setOpen as RootProps["onOpenChange"]}>
        <ImplContent id={popup.popupId} anchor={popup.anchor} finalFocus={finalFocus(popup.anchor, popup.popupId)} {...props} />
      </ImplRoot>
    )
  }

  return { Root, Trigger, Content }
}
