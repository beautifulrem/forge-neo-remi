/** Network browser grid card and list row, plus shared preview/item helpers. */
import { Check, Ellipsis, ImagePlus, Info, Layers, Pencil, TriangleAlert } from "@/components/icons"
import { memo, type MouseEvent, type ReactNode, useState } from "react"
import { useTranslation } from "react-i18next"
import { api } from "@/api/endpoints"
import type { NetworkItem, NetworkKind } from "@/api/types"
import { formatBytes } from "@/features/model-bar/model-options"
import { useMediaQuery } from "@/lib/use-media-query"
import { cn } from "@/lib/utils"
import { isEditable, KIND_ICON, type MenuAnchor, thumbWidth, useArchLabel } from "./actions"

export type ItemAction = "metadata" | "edit" | "preview" | "menu"

export type CardProps = {
  item: NetworkItem
  kind: NetworkKind | undefined
  id: string
  index: number
  active: boolean
  cursor: boolean
  mismatch: boolean
  width: number
  onApply: (item: NetworkItem, index: number) => void
  onAction: (action: ItemAction, item: NetworkItem, index: number, anchor: MenuAnchor) => void
}

function hueOf(text: string): number {
  let hash = 7
  for (let i = 0; i < text.length; i++) hash = (hash * 31 + text.charCodeAt(i)) % 360
  return hash
}

export function Preview({ item, width, className, rounded = "" }: { item: NetworkItem; width: number; className?: string; rounded?: string }) {
  const still = useMediaQuery("(prefers-reduced-motion: reduce)")
  const dpr = typeof window === "undefined" ? 1 : Math.min(window.devicePixelRatio || 1, 2)
  const src = item.preview ? (item.preview_type === "video" ? api.fileUrl(item.preview) : api.thumbUrl(item.preview, thumbWidth(width * dpr))) : null
  const [status, setStatus] = useState<{ src: string; state: "loaded" | "failed" } | null>(null)
  const loaded = status?.src === src && status.state === "loaded"
  const failed = status?.src === src && status.state === "failed"
  if (!src || failed) {
    const Icon = KIND_ICON[item.kind] ?? Layers
    const hue = hueOf(item.name)
    return (
      <div aria-hidden className={cn("flex items-center justify-center text-white/80", rounded, className)} style={{ backgroundImage: `linear-gradient(135deg, oklch(0.62 0.09 ${hue}), oklch(0.34 0.06 ${(hue + 70) % 360}))` }}>
        <Icon className="size-[28%] max-h-12 max-w-12 opacity-70" strokeWidth={1.5} />
      </div>
    )
  }
  const media = "absolute inset-0 size-full object-cover opacity-0 transition-opacity duration-200 data-loaded:opacity-100"
  return (
    <div aria-hidden className={cn("relative overflow-hidden bg-muted", rounded, className)}>
      {item.placeholder && !loaded ? <img src={item.placeholder} alt="" className="absolute inset-0 size-full scale-110 object-cover blur-md" draggable={false} /> : null}
      {item.preview_type === "video" ? (
        <video src={src} muted loop playsInline autoPlay={!still} preload={still ? "metadata" : "auto"} disablePictureInPicture data-loaded={loaded || undefined} onLoadedData={() => setStatus({ src, state: "loaded" })} onError={() => setStatus({ src, state: "failed" })} className={media} />
      ) : (
        <img src={src} alt="" loading="lazy" decoding="async" draggable={false} data-loaded={loaded || undefined} onLoad={() => setStatus({ src, state: "loaded" })} onError={() => setStatus({ src, state: "failed" })} className={media} />
      )}
    </div>
  )
}

function StateText({ active, kind, mismatch }: { active: boolean; kind: NetworkKind | undefined; mismatch: boolean }) {
  const { t } = useTranslation()
  const parts: string[] = []
  if (mismatch) parts.push(t("made for another architecture"))
  if (active) parts.push(kind?.action === "checkpoint" ? t("loaded") : kind?.action === "module" ? t("selected") : t("in the prompt"))
  return parts.length > 0 ? <span className="sr-only">{`, ${parts.join(", ")}`}</span> : null
}

function HoverActions({ item, kind, index, onAction, variant, className }: Pick<CardProps, "item" | "kind" | "index" | "onAction"> & { variant: "card" | "row"; className?: string }) {
  const { t } = useTranslation()
  const editable = isEditable(item)
  const buttons: { action: ItemAction; label: string; icon: ReactNode }[] = [
    { action: "metadata", label: t("Metadata"), icon: <Info /> },
    ...(editable && (kind?.fields.length ?? 0) > 0 ? [{ action: "edit" as const, label: t("Edit metadata"), icon: <Pencil /> }] : []),
    ...(editable && variant === "card" ? [{ action: "preview" as const, label: t("Set preview"), icon: <ImagePlus /> }] : []),
    { action: "menu", label: t("More actions"), icon: <Ellipsis /> },
  ]
  return (
    <div aria-hidden className={className}>
      {buttons.map((b) => (
        <button
          key={b.action}
          type="button"
          tabIndex={-1}
          title={b.label}
          onClick={(e: MouseEvent<HTMLButtonElement>) => { e.stopPropagation(); onAction(b.action, item, index, e.currentTarget) }}
          className={cn(
            variant === "card"
              ? "grid size-7 place-items-center rounded-md bg-black/45 text-white transition-colors outline-none hover:bg-black/70 [&_svg]:size-3.5"
              : "grid size-7 place-items-center rounded-md text-muted-foreground outline-none hover:bg-background hover:text-foreground [&_svg]:size-3.5",
            variant === "card" && b.action !== "menu" && "[@media(hover:none)]:hidden",
          )}
        >
          {b.icon}
        </button>
      ))}
    </div>
  )
}

const onCtx = (onAction: CardProps["onAction"], item: NetworkItem, index: number) => (e: MouseEvent<HTMLElement>) => {
  e.preventDefault()
  onAction("menu", item, index, { x: e.clientX, y: e.clientY, element: e.currentTarget })
}

function CardView({ item, kind, id, index, active, cursor, mismatch, width, onApply, onAction }: CardProps) {
  const archLabel = useArchLabel()
  return (
    <div role="none" data-cursor={cursor || undefined} className="group/card relative size-full">
      <div
        id={id}
        role="option"
        aria-selected={active}
        title={item.folder ? `${item.title}\n${item.folder}` : item.title}
        data-index={index}
        data-cursor={cursor || undefined}
        data-active={active || undefined}
        onClick={() => onApply(item, index)}
        onContextMenu={onCtx(onAction, item, index)}
        className={cn(
          "relative size-full cursor-pointer overflow-hidden rounded-md bg-card ring-1 ring-border transition-shadow select-none group-hover/card:ring-foreground/30 data-active:ring-2 data-active:ring-primary",
          "after:pointer-events-none after:absolute after:inset-0 after:rounded-[inherit] group-focus-visible/grid:data-cursor:after:outline-3 group-focus-visible/grid:data-cursor:after:-outline-offset-3 group-focus-visible/grid:data-cursor:after:outline-solid group-focus-visible/grid:data-cursor:after:outline-focus-ring",
        )}
      >
        <Preview item={item} width={width} className={cn("absolute inset-0 transition-[filter]", mismatch && "opacity-70 saturate-50")} />
        <div className="pointer-events-none absolute inset-x-0 bottom-0 bg-linear-to-t from-black/80 via-black/40 to-transparent px-2.5 pt-8 pb-2 text-white">
          <p className="line-clamp-2 text-[0.8rem] leading-snug font-medium [overflow-wrap:anywhere] drop-shadow-sm">{item.title}</p>
          {item.folder ? <p className="truncate text-[0.6875rem] leading-4 text-white/70">{item.folder}</p> : null}
        </div>
        <div className="pointer-events-none absolute top-1.5 left-1.5 flex max-w-[70%] flex-wrap gap-1">
          {item.arch ? (
            <span className={cn("rounded-xs px-1.5 py-px text-[0.625rem] leading-4 font-medium", mismatch ? "bg-warning text-background" : "bg-black/50 text-white")}>
              {mismatch ? <TriangleAlert className="-mt-px mr-0.5 inline size-2.5" aria-hidden /> : null}
              {archLabel(item.arch)}
            </span>
          ) : null}
          {item.subtype && item.subtype !== "LoRA" ? <span className="rounded-xs bg-black/50 px-1.5 py-px text-[0.625rem] leading-4 font-medium text-white">{item.subtype}</span> : null}
        </div>
        <StateText active={active} kind={kind} mismatch={mismatch} />
        {active ? (
          <span aria-hidden className="absolute right-1.5 bottom-1.5 grid size-5 place-items-center rounded-full bg-primary text-primary-foreground ring-2 ring-black/20">
            <Check className="size-3" strokeWidth={3} />
          </span>
        ) : null}
      </div>
      <HoverActions
        item={item} kind={kind} index={index} onAction={onAction} variant="card"
        className="pointer-events-none absolute top-1.5 right-1.5 flex flex-col gap-1 opacity-0 transition-opacity duration-150 group-hover/card:pointer-events-auto group-hover/card:opacity-100 group-focus-visible/grid:group-data-cursor/card:pointer-events-auto group-focus-visible/grid:group-data-cursor/card:opacity-100 [@media(hover:none)]:pointer-events-auto [@media(hover:none)]:opacity-100"
      />
    </div>
  )
}

function RowView({ item, kind, id, index, active, cursor, mismatch, onApply, onAction }: CardProps) {
  const { i18n } = useTranslation()
  const archLabel = useArchLabel()
  const date = item.mtime ? new Date(item.mtime * 1000).toLocaleDateString(i18n.language, { year: "numeric", month: "short", day: "numeric" }) : ""
  return (
    <div role="none" data-cursor={cursor || undefined} className="group/row relative size-full">
      <div
        id={id}
        role="option"
        aria-selected={active}
        data-index={index}
        data-cursor={cursor || undefined}
        data-active={active || undefined}
        onClick={() => onApply(item, index)}
        onContextMenu={onCtx(onAction, item, index)}
        className="flex size-full cursor-pointer items-center gap-3 rounded-lg px-2 transition-colors select-none group-hover/row:bg-muted group-focus-visible/grid:data-cursor:bg-accent group-focus-visible/grid:data-cursor:ring-3 group-focus-visible/grid:data-cursor:ring-focus-ring group-focus-visible/grid:data-cursor:ring-inset"
      >
        <div className="relative size-10 shrink-0">
          <Preview item={item} width={48} rounded="rounded-md" className={cn("absolute inset-0", mismatch && "opacity-70 saturate-50")} />
          {active ? (
            <span aria-hidden className="absolute -right-1 -bottom-1 grid size-4 place-items-center rounded-full bg-primary text-primary-foreground ring-2 ring-background">
              <Check className="size-2.5" strokeWidth={3} />
            </span>
          ) : null}
        </div>
        <div className="min-w-0 flex-1">
          <p title={item.title} className={cn("truncate text-sm", active && "font-medium text-primary")}>{item.title}</p>
          <p title={item.path} className="truncate text-xs text-muted-foreground">{item.path}</p>
        </div>
        <div className="hidden shrink-0 items-center gap-1 @md:flex">
          {item.subtype && item.subtype !== "LoRA" ? <span className="rounded-md bg-muted px-1.5 text-[0.6875rem] leading-5 text-muted-foreground">{item.subtype}</span> : null}
          {item.arch ? (
            <span className={cn("rounded-md px-1.5 text-[0.6875rem] leading-5", mismatch ? "bg-warning/20 text-[color-mix(in_oklch,var(--warning)_70%,var(--foreground))]" : "bg-muted text-muted-foreground")}>
              {archLabel(item.arch)}
            </span>
          ) : null}
        </div>
        <span className="hidden w-16 shrink-0 text-right text-xs text-muted-foreground tabular-nums @lg:block">{formatBytes(item.size) ?? ""}</span>
        <span className="hidden w-24 shrink-0 text-right text-xs text-muted-foreground tabular-nums @xl:block">{date}</span>
        <StateText active={active} kind={kind} mismatch={mismatch} />
      </div>
      <HoverActions
        item={item} kind={kind} index={index} onAction={onAction} variant="row"
        className="pointer-events-none absolute inset-y-1 right-1 flex items-center gap-0.5 rounded-md bg-muted pl-1.5 opacity-0 transition-opacity group-hover/row:pointer-events-auto group-hover/row:opacity-100 group-focus-visible/grid:group-data-cursor/row:pointer-events-auto group-focus-visible/grid:group-data-cursor/row:bg-accent group-focus-visible/grid:group-data-cursor/row:opacity-100 [@media(hover:none)]:pointer-events-auto [@media(hover:none)]:bg-transparent [@media(hover:none)]:opacity-100"
      />
    </div>
  )
}

export const NetworkCard = memo(CardView)
export const NetworkRow = memo(RowView)
