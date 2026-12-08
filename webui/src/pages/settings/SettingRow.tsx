/** Single setting row: schema control, help/notes/links/effect badges, unsaved marker, and pin/refresh/revert actions. */
import { useQuery } from "@tanstack/react-query"
import { ExternalLink, Lock, Pin, RefreshCw, Undo2 } from "@/components/icons"
import { useState } from "react"
import { useTranslation } from "react-i18next"
import { useStore } from "zustand"
import { TooltipButton } from "@/components/TooltipButton"
import { Badge } from "@/components/ui/badge"
import { Separator } from "@/components/ui/separator"
import { PRESSED_TINT_CLASS } from "@/components/ui/toggle"
import { MODEL_BAR_KEYS, QUICKSETTINGS_KEY, setPinned, useIsPinned } from "@/features/quicksettings/pinned"
import { cn } from "@/lib/utils"
import { runAction } from "@/ui/actions"
import { jsonEqual } from "@/ui/conditions"
import { RenderNode } from "@/ui/Renderer"
import { safeUrl } from "@/ui/rich-text"
import { Markdown, SafeHtml } from "@/ui/rich-text"
import type { SettingNode } from "@/ui/schema"
import type { SettingItem } from "./settings-model"
import { discardChanges, serverStatusQuery, setSettingsMode, SETTINGS_FORM, SETTINGS_OWNER, settingsForm, useSettingsEditor } from "./settings-store"

function useUnsaved(key: string): boolean {
  const value = useStore(settingsForm, (s) => s.values[SETTINGS_OWNER]?.[key])
  const saved = useSettingsEditor((s) => s.saved[key])
  const known = useSettingsEditor((s) => Object.hasOwn(s.saved, key))
  return known && !jsonEqual(value, saved)
}

function LockedNote({ reason }: { reason: string }) {
  const { t } = useTranslation()
  if (useQuery({ ...serverStatusQuery, select: (s) => s.settings_frozen }).data) return null
  return <p className="flex items-center gap-1 text-foreground/80"><Lock className="size-3 shrink-0" aria-hidden /><span>{t("{{label}}: ", { label: t("Locked") })}{t(reason)}</span></p>
}

function SettingHelp({ node }: { node: SettingNode }) {
  const { t } = useTranslation()
  const badges = node.needs_restart ? ["Requires restart"] : node.needs_reload_ui ? ["Requires Reload UI"] : []
  const quick = node.name === QUICKSETTINGS_KEY
  const hints = node.type === "choice" || node.type === "multichoice" ? node.choices.flatMap((c) => (node.choice_hints?.[c.label] ? [[c.label, node.choice_hints[c.label]!] as const] : [])) : []
  const defaultOrder = node.default_order ?? []
  if (!node.notes?.length && !node.links?.length && !hints.length && !defaultOrder.length && !node.html && !node.locked && !quick && !badges.length) return null
  return (
    <div className="flex flex-col gap-1 text-xs leading-snug text-muted-foreground">
      {node.locked ? <LockedNote reason={node.locked} /> : null}
      {node.notes?.map((note, i) => <p key={i}>{t(note)}</p>)}
      {quick ? (
        <p>
          {t("Pin a setting with the pin button next to it to add it here.")}{" "}
          <button type="button" className="rounded-sm text-primary underline-offset-2 hover:underline focus-visible:underline focus-visible:ring-3 focus-visible:ring-focus-ring focus-visible:outline-none" onClick={() => setSettingsMode("pinned")}>
            {t("Show pinned settings")}
          </button>
        </p>
      ) : null}
      {hints.length ? <ul className="flex flex-col gap-0.5">{hints.map(([label, hint]) => <li key={label}><span className="font-medium text-foreground/80">{t(label)}</span>: {t(hint)}</li>)}</ul> : null}
      {defaultOrder.length ? <div><p>{t("{{label}}: ", { label: t("Default order") })}</p><ol className="list-decimal pl-5">{defaultOrder.map((n) => <li key={n}>{n}</li>)}</ol></div> : null}
      {node.html ? <SafeHtml html={t(node.html)} className="[&_a]:text-primary [&_a]:underline [&_a]:underline-offset-2 hover:[&_a]:decoration-2" /> : null}
      {node.links?.length || badges.length ? (
        <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
          {badges.map((b) => <Badge key={b} variant="secondary" className="h-4.5 px-1.5 text-[0.6875rem] font-normal">{t(b)}</Badge>)}
          {node.links?.map((link) => (
            <a key={link.url} href={safeUrl(link.url) ?? undefined} target="_blank" rel="noreferrer noopener" className="inline-flex items-center gap-0.5 rounded-sm text-primary underline-offset-2 hover:underline focus-visible:underline focus-visible:ring-3 focus-visible:ring-focus-ring focus-visible:outline-none">
              {t(link.label)}<ExternalLink className="size-3" aria-hidden />
            </a>
          ))}
        </div>
      ) : null}
    </div>
  )
}

function SettingActions({ node }: { node: SettingNode }) {
  const { t } = useTranslation()
  const key = node.name
  const pinned = useIsPinned(key)
  const unsaved = useUnsaved(key)
  const [refreshing, setRefreshing] = useState(false)
  const label = t(node.label || key)
  return (
    <div className="flex shrink-0 items-center gap-0.5 pt-0.5 opacity-70 transition-opacity group-focus-within/setting:opacity-100 group-hover/setting:opacity-100">
      {unsaved ? <TooltipButton size="icon-xs" label={t("Revert {{label}}", { label })} onClick={() => discardChanges([key])} className="text-muted-foreground"><Undo2 /></TooltipButton> : null}
      {node.refresh ? (
        <TooltipButton
          size="icon-xs" label={t("Refresh the choices of {{label}}", { label })} disabled={refreshing} className="text-muted-foreground"
          onClick={() => { setRefreshing(true); void runAction({ store: settingsForm, tab: SETTINGS_FORM }, SETTINGS_OWNER, `refresh:${key}`).finally(() => setRefreshing(false)) }}
        >
          <RefreshCw className={cn(refreshing && "animate-spin")} />
        </TooltipButton>
      ) : null}
      {MODEL_BAR_KEYS.has(key) ? null : (
        <TooltipButton size="icon-xs" label={t("Pin {{label}} to quick settings", { label })} pressed={pinned} onClick={() => void setPinned(key, !pinned)} className={cn("text-muted-foreground", PRESSED_TINT_CLASS)}>
          <Pin />
        </TooltipButton>
      )}
    </div>
  )
}

export function SettingView({ node }: { node: SettingNode }) {
  const unsaved = useUnsaved(node.name)
  const { t } = useTranslation()
  return (
    <div data-setting={node.name} className={cn("group/setting relative -mx-3 flex flex-col gap-2 rounded-md px-3 py-3 transition-colors", unsaved ? "bg-primary/[0.06]" : "hover:bg-muted/40")}>
      {unsaved ? <span aria-hidden className="absolute inset-y-3 left-0 w-0.5 rounded-full bg-primary" /> : null}
      <div className="flex items-start gap-2">
        <div className="min-w-0 max-w-2xl flex-1"><RenderNode node={node} /></div>
        <SettingActions node={node} />
      </div>
      <SettingHelp node={node} />
      <div className="flex items-center gap-2">
        <code className="font-mono text-[0.6875rem] text-muted-foreground select-all">{node.name}</code>
        {unsaved ? <span className="text-[0.6875rem] font-medium text-primary">{t("Unsaved")}</span> : null}
      </div>
    </div>
  )
}

export function SettingItemView({ item }: { item: SettingItem }) {
  const { t } = useTranslation()
  if (item.kind === "setting") return <SettingView node={item.node} />
  if (item.kind === "row") return <div className="grid gap-x-6 sm:grid-cols-2">{item.nodes.map((n) => <SettingView key={n.name} node={n} />)}</div>
  if (item.kind === "markdown") return <Markdown text={t(item.node.text)} className="space-y-2 py-2 text-sm text-muted-foreground" />
  if (item.kind === "html") return <SafeHtml html={t(item.node.text)} className="py-2 text-sm text-muted-foreground [&_a]:text-primary [&_a]:underline [&_a]:underline-offset-2 hover:[&_a]:decoration-2" />
  return <Separator className="my-2" />
}
