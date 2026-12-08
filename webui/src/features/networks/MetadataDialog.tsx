/** Network metadata viewer dialog (`MetadataDialog`): file/training details, weighted dataset tags and raw header. */
import { ChevronDown, Copy } from "@/components/icons"
import { useState } from "react"
import { useTranslation } from "react-i18next"
import type { NetworkItem, NetworkMeta } from "@/api/types"
import { SearchInput } from "@/components/SearchInput"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { Skeleton } from "@/components/ui/skeleton"
import { copyWithToast } from "@/features/gallery/files"
import { formatBytes } from "@/features/model-bar/model-options"
import { t as translate } from "@/i18n"
import { useArchLabel } from "./actions"
import { MetaDialogShell } from "./MetaDialogShell"
import { Preview } from "./NetworkCard"
import { TagChips } from "./TagChips"
import { escapeTag } from "./tags"

const copy = (text: string, what: string) => copyWithToast(text, what, translate("Could not copy to the clipboard"))

function Facts({ rows }: { rows: [string, string][] }) {
  return (
    <dl className="grid grid-cols-[minmax(7rem,auto)_1fr] gap-x-4 gap-y-1.5 text-[0.8rem]">
      {rows.map(([label, value]) => (
        <div key={label} className="contents">
          <dt className="text-muted-foreground">{label}</dt>
          <dd className="min-w-0 [overflow-wrap:anywhere]">{value}</dd>
        </div>
      ))}
    </dl>
  )
}

function RawMetadata({ metadata }: { metadata: Record<string, unknown> }) {
  const { t } = useTranslation()
  const [filter, setFilter] = useState("")
  const needle = filter.trim().toLowerCase()
  const entries = Object.entries(metadata).filter(
    ([key, value]) => !needle || key.toLowerCase().includes(needle) || (typeof value === "string" && value.toLowerCase().includes(needle)),
  )
  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-center gap-2">
        <SearchInput type="text" value={filter} onValueChange={setFilter} placeholder={t("Filter keys and values")} aria-label={t("Filter keys and values")} wrapperClassName="flex-1" />
        <Button variant="outline" size="sm" onClick={() => void copy(JSON.stringify(metadata, null, 2), t("Metadata copied"))}>
          <Copy aria-hidden />
          {t("Copy JSON")}
        </Button>
      </div>
      <div className="max-h-80 overflow-auto rounded-lg bg-background">
        <table className="w-full text-xs">
          <tbody>
            {entries.map(([key, value]) => (
              <tr key={key} className="border-b align-top last:border-0">
                <th scope="row" className="w-1/3 px-2 py-1.5 text-left font-mono font-normal text-muted-foreground [overflow-wrap:anywhere]">{key}</th>
                <td className="px-2 py-1.5">
                  <pre className="max-h-48 overflow-auto font-mono whitespace-pre-wrap [overflow-wrap:anywhere]">{typeof value === "string" ? value : JSON.stringify(value, null, 2)}</pre>
                </td>
              </tr>
            ))}
            {entries.length === 0 ? (
              <tr>
                <td className="px-2 py-3 text-center text-muted-foreground">{t("Nothing matches")}</td>
              </tr>
            ) : null}
          </tbody>
        </table>
      </div>
    </div>
  )
}

const TRAINING_FIELDS: readonly [string, string][] = [
  ["output_name", "Output name"], ["title", "Title"], ["author", "Author"], ["network_type", "Network type"], ["module", "Module"],
  ["base_model", "Base model"], ["base_model_version", "Base model version"], ["architecture", "Architecture"], ["anima_depth", "Anima depth"],
]
const TRAINING_TAIL: readonly [string, string][] = [
  ["clip_skip", "Clip skip"], ["epochs", "Epochs"], ["steps", "Steps"], ["learning_rate", "Learning rate"], ["optimizer", "Optimizer"],
]

function MetadataBody({ meta }: { meta: NetworkMeta }) {
  const { t, i18n } = useTranslation()
  const archLabel = useArchLabel()
  const tr = meta.training as Record<string, unknown>
  const val = (v: unknown) => (v == null || v === "" ? null : String(v))
  const resolutions = Array.isArray(tr.resolutions) ? (tr.resolutions as { resolution: string; count: number }[]) : []
  const trained = typeof tr.trained_at === "string" ? new Date(tr.trained_at) : null
  const trainingRows = (
    [
      ...TRAINING_FIELDS.map(([k, lbl]) => [t(lbl), val(tr[k])] as [string, string | null]),
      [t("Dimension / alpha"), tr.dim !== undefined ? `${String(tr.dim)} / ${val(tr.alpha) ?? "–"}` : null],
      ...TRAINING_TAIL.map(([k, lbl]) => [t(lbl), val(tr[k])] as [string, string | null]),
      [t("Training images"), val(tr.dataset_size ?? tr.train_images)],
      [t("Trained"), trained && !Number.isNaN(trained.getTime()) ? trained.toLocaleString(i18n.language) : null],
      [resolutions.length > 1 ? t("Resolutions") : t("Resolution"), resolutions.length ? resolutions.slice(0, 6).map((r) => `${r.resolution} (${r.count})`).join(", ") + (resolutions.length > 6 ? ", …" : "") : null],
      [t("License"), val(tr.license)],
    ] as [string, string | null][]
  ).filter((r): r is [string, string] => r[1] !== null)

  const fileRows: [string, string][] = [
    [t("Path"), meta.path],
    ...(meta.alias && meta.alias !== meta.name ? ([[t("Alias"), meta.alias]] as [string, string][]) : []),
    ...(meta.hash ? ([[t("Hash"), meta.hash]] as [string, string][]) : []),
    ...(meta.size ? ([[t("Size"), formatBytes(meta.size) ?? ""]] as [string, string][]) : []),
    ...(meta.mtime ? ([[t("Modified"), new Date(meta.mtime * 1000).toLocaleString(i18n.language)]] as [string, string][]) : []),
  ]
  const tags = meta.dataset_tags
  const keys = Object.keys(meta.metadata)
  return (
    <div className="flex flex-col gap-5">
      <div className="flex gap-4">
        <Preview item={meta} width={160} rounded="rounded-lg" className="h-32 w-24 shrink-0 ring-1 ring-border" />
        <div className="flex min-w-0 flex-1 flex-col gap-2">
          <div className="flex flex-wrap gap-1">
            {meta.arch ? <Badge variant="secondary">{archLabel(meta.arch)}</Badge> : null}
            {meta.subtype ? <Badge variant="outline">{meta.subtype}</Badge> : null}
            {meta.tags.map((tag) => <Badge key={tag} variant="outline">{tag}</Badge>)}
          </div>
          <Facts rows={fileRows} />
        </div>
      </div>
      {meta.description ? <p className="text-[0.8rem] whitespace-pre-wrap text-foreground/85">{meta.description}</p> : null}
      {trainingRows.length ? (
        <section aria-labelledby="network-meta-training" className="flex flex-col gap-2">
          <h3 id="network-meta-training" className="text-[0.8rem] font-medium text-muted-foreground">{t("Training")}</h3>
          <Facts rows={trainingRows} />
        </section>
      ) : null}
      {tags.length ? (
        <section aria-labelledby="network-meta-tags" className="flex flex-col gap-2">
          <div className="flex items-center gap-2">
            <h3 id="network-meta-tags" className="text-[0.8rem] font-medium text-muted-foreground">{t("Training tags")}</h3>
            <span className="text-xs text-muted-foreground tabular-nums">{tags.length}</span>
            <Button variant="ghost" size="xs" className="ml-auto" onClick={() => void copy(tags.slice(0, 40).map((tag) => escapeTag(tag.tag)).join(", "), t("Tags copied"))}>
              <Copy aria-hidden />{t("Copy top 40")}
            </Button>
            <Button variant="ghost" size="xs" onClick={() => void copy(tags.map((tag) => escapeTag(tag.tag)).join(", "), t("Tags copied"))}>
              <Copy aria-hidden />{t("Copy all")}
            </Button>
          </div>
          <TagChips tags={tags} pickLabel={t("Click a tag to copy it")} onPick={(tag) => void copy(escapeTag(tag), t("Copied {{tag}}", { tag }))} />
        </section>
      ) : null}
      {keys.length ? (
        <Collapsible>
          <CollapsibleTrigger render={<Button variant="ghost" size="sm" className="group/raw -ml-2" />}>
            <ChevronDown className="transition-transform group-data-panel-open/raw:rotate-180" aria-hidden />
            {t("Raw metadata ({{count}} keys)", { count: keys.length })}
          </CollapsibleTrigger>
          <CollapsibleContent className="pt-2"><RawMetadata metadata={meta.metadata} /></CollapsibleContent>
        </Collapsible>
      ) : (
        <p className="text-xs text-muted-foreground">{t("The file has no embedded metadata.")}</p>
      )}
    </div>
  )
}

export function MetadataDialog({ item, open, onOpenChange }: { item: NetworkItem | null; open: boolean; onOpenChange: (open: boolean) => void }) {
  const { t } = useTranslation()
  const skeleton = (
    <div className="flex flex-col gap-3" aria-busy="true">
      <Skeleton className="h-32 w-full" />
      <Skeleton className="h-24 w-full" />
    </div>
  )
  return (
    <MetaDialogShell
      item={item}
      open={open}
      onOpenChange={onOpenChange}
      title={item?.title ?? ""}
      description={t("File information, training details and dataset tags")}
      sizeClass="max-h-[min(calc(88dvh-env(safe-area-inset-top)-env(safe-area-inset-bottom)),52rem)] sm:max-w-3xl"
      skeleton={skeleton}
    >
      {(meta) => <div className="-mx-4 min-h-0 flex-1 overflow-y-auto px-4 pb-1"><MetadataBody meta={meta} /></div>}
    </MetaDialogShell>
  )
}
