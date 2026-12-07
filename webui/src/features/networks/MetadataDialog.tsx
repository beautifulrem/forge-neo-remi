/**
 * Network metadata viewer and sidecar editor (`MetadataDialog`, `EditMetadataDialog`):
 * view file/training details, weighted dataset tags and raw header; edit `<model>.json`
 * sidecar fields and checkpoint preferred VAE / text encoders.
 */
import { useMutation, useQuery } from "@tanstack/react-query"
import { clientOption } from "@/api/app-options"
import { ChevronDown, Copy, Dices, Save } from "@/components/icons"
import { type ReactNode, useId, useState } from "react"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"
import { api } from "@/api/endpoints"
import { queryClient } from "@/api/queries"
import type { NetworkItem, NetworkKind, NetworkMeta } from "@/api/types"
import { QueryState } from "@/components/LoadFailed"
import { SearchInput } from "@/components/SearchInput"
import { SearchSelect } from "@/components/SearchSelect"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Input } from "@/components/ui/input"
import { NumberField } from "@/components/ui/number-field"
import { Skeleton } from "@/components/ui/skeleton"
import { Textarea } from "@/components/ui/textarea"
import { failureText } from "@/features/errors/error-text"
import { copyWithToast } from "@/features/gallery/files"
import { ModulesChecklist } from "@/features/model-bar/ModelBar"
import { fileName, formatBytes, PRESET_LABELS } from "@/features/model-bar/model-options"
import { t as translate } from "@/i18n"
import { type Draft, draftFrom, patchFrom, PREFERRED_WEIGHT_LIMIT, useArchLabel } from "./actions"
import { Preview } from "./NetworkCard"
import { metaQuery, networkKeys } from "./queries"
import { TagChips } from "./TagChips"
import { escapeTag, hasTag, randomPrompt, toggleTag } from "./tags"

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

function Field({ id, label, info, span, children }: { id: string; label: string; info?: string; span?: boolean; children: ReactNode }) {
  return (
    <div className={span ? "flex flex-col gap-1.5 sm:col-span-2" : "flex flex-col gap-1.5"}>
      <label htmlFor={id} className="text-[0.8rem] font-medium text-foreground/85">{label}</label>
      {children}
      {info ? <p id={`${id}-info`} className="text-xs text-muted-foreground">{info}</p> : null}
    </div>
  )
}

export function PreferredModules({ id, value, onChange }: { id: string; value: string[]; onChange: (next: string[]) => void }) {
  const { t } = useTranslation()
  const current = clientOption("forge_additional_modules").map(fileName)
  return (
    <div className="flex flex-col gap-1.5 sm:col-span-2">
      <div className="flex items-center gap-2">
        <span id={id} className="text-[0.8rem] font-medium text-foreground/85">{t("Preferred VAE / Text encoders")}</span>
        <Button type="button" variant="ghost" size="xs" className="ml-auto" disabled={current.length === 0} onClick={() => onChange(current)}>
          {t("Use the current selection")}
        </Button>
        <Button type="button" variant="ghost" size="xs" disabled={value.length === 0} onClick={() => onChange([])}>{t("Clear")}</Button>
      </div>
      <ModulesChecklist
        id={id}
        selected={value}
        onToggle={(name, on) => onChange(on ? [...value, name] : value.filter((v) => v !== name))}
        ariaLabelledBy={id}
        ariaDescribedBy={`${id}-info`}
        centerFailure
        className="max-h-40 rounded-lg bg-background p-1"
      />
      <p id={`${id}-info`} className="text-xs text-muted-foreground">{t("Loading the checkpoint from its card also selects these (none: the selection is kept).")}</p>
    </div>
  )
}

function MetadataEditor({ meta, kind, onDone }: { meta: NetworkMeta; kind: NetworkKind; onDone: () => void }) {
  const { t } = useTranslation()
  const id = useId()
  const archLabel = useArchLabel()
  const [draft, setDraft] = useState<Draft>(() => draftFrom(meta))
  const [random, setRandom] = useState("")
  const fields = kind.fields
  const has = (field: string) => fields.includes(field)
  const update = (patch: Partial<Draft>) => setDraft((old) => ({ ...old, ...patch }))
  const tags = meta.dataset_tags
  const save = useMutation({
    mutationFn: () => api.networks.editMeta(meta.kind, meta.name, patchFrom(draft, fields)),
    onSuccess: (data) => {
      queryClient.setQueryData(networkKeys.meta(meta.kind, meta.name), data)
      void queryClient.invalidateQueries({ queryKey: ["networks", "list", meta.kind] })
      void queryClient.invalidateQueries({ queryKey: ["networks", "facets", meta.kind] })
      toast.success(t("Saved"))
    },
    onError: (error) => toast.error(t("Could not save the metadata"), { description: failureText(error) }),
  })
  const versions = ["Unknown", ...Object.keys(PRESET_LABELS)].map((value) => ({ value, label: value === "Unknown" ? t("Unknown") : archLabel(value) }))

  return (
    <form className="flex min-h-0 flex-1 flex-col gap-4" onSubmit={(e) => { e.preventDefault(); save.mutate(undefined, { onSuccess: onDone }) }}>
      <div className="-mx-4 grid min-h-0 flex-1 grid-cols-1 gap-4 overflow-y-auto px-4 pb-1 sm:grid-cols-2">
        {has("description") ? (
          <Field id={`${id}-description`} label={t("Description")} span>
            <Textarea id={`${id}-description`} value={draft.description} onChange={(e) => update({ description: e.target.value })} rows={3} />
          </Field>
        ) : null}
        {has("sd version") ? (
          <Field id={`${id}-arch`} label={t("Architecture")} info={t("Which models it is made for; used by the compatibility filter.")}>
            <SearchSelect id={`${id}-arch`} options={versions} value={draft.sdVersion} onValueChange={(sdVersion) => update({ sdVersion })} aria-describedby={`${id}-arch-info`} />
          </Field>
        ) : null}
        {has("vae_te") ? <PreferredModules id={`${id}-modules`} value={draft.modules} onChange={(modules) => update({ modules })} /> : null}
        {has("preferred weight") ? (
          <Field id={`${id}-weight`} label={t("Preferred weight")} info={t("0 uses the default weight for extra networks (Settings).")}>
            <NumberField
              id={`${id}-weight`}
              value={draft.weight}
              onValueChange={(v) => update({ weight: v ?? 0 })}
              min={-PREFERRED_WEIGHT_LIMIT}
              max={PREFERRED_WEIGHT_LIMIT}
              step={0.05}
              smallStep={0.01}
              format={{ maximumFractionDigits: 3 }}
              aria-describedby={`${id}-weight-info`}
            />
          </Field>
        ) : null}
        {has("activation text") ? (
          <div className="flex flex-col gap-2 sm:col-span-2">
            <Field id={`${id}-activation`} label={t("Activation text")} info={t("Added to the prompt after the LoRA.")}>
              <Input id={`${id}-activation`} value={draft.activation} onChange={(e) => update({ activation: e.target.value })} aria-describedby={`${id}-activation-info`} />
            </Field>
            {tags.length ? (
              <TagChips
                tags={tags}
                pickLabel={t("Training tags: click to add to or remove from the activation text")}
                isOn={(tag) => hasTag(draft.activation, tag)}
                onPick={(tag) => update({ activation: toggleTag(draft.activation, tag) })}
                className="max-h-40 overflow-y-auto rounded-lg bg-background p-2"
              />
            ) : null}
          </div>
        ) : null}
        {has("negative text") ? (
          <Field id={`${id}-negative`} label={t("Negative text")} info={t("Added to the negative prompt with the card.")} span>
            <Input id={`${id}-negative`} value={draft.negative} onChange={(e) => update({ negative: e.target.value })} aria-describedby={`${id}-negative-info`} />
          </Field>
        ) : null}
        {has("tags") ? (
          <Field id={`${id}-tags`} label={t("Tags")} info={t("Comma-separated; searchable in the browser.")} span>
            <Input id={`${id}-tags`} value={draft.tags} onChange={(e) => update({ tags: e.target.value })} aria-describedby={`${id}-tags-info`} />
          </Field>
        ) : null}
        {has("notes") ? (
          <Field id={`${id}-notes`} label={t("Notes")} span>
            <Textarea id={`${id}-notes`} value={draft.notes} onChange={(e) => update({ notes: e.target.value })} rows={2} />
          </Field>
        ) : null}
        {tags.length ? (
          <div className="flex flex-col gap-1.5 sm:col-span-2">
            <div className="flex items-center gap-2">
              <span className="text-[0.8rem] font-medium text-foreground/85">{t("Random prompt")}</span>
              <Button type="button" variant="outline" size="xs" className="ml-auto" onClick={() => setRandom(randomPrompt(tags))}>
                <Dices aria-hidden />{t("Generate")}
              </Button>
              <Button type="button" variant="ghost" size="xs" disabled={!random} onClick={() => void copy(random, t("Copied"))}>
                <Copy aria-hidden />{t("Copy")}
              </Button>
            </div>
            <p aria-live="polite" className="min-h-10 rounded-lg bg-background px-2.5 py-2 text-xs text-foreground/85">
              {random || <span className="text-muted-foreground">{t("A prompt drawn from the training tags, by frequency.")}</span>}
            </p>
          </div>
        ) : null}
      </div>
      <DialogFooter>
        <Button type="button" variant="outline" onClick={onDone}>{t("Cancel")}</Button>
        <Button type="submit" disabled={save.isPending}><Save aria-hidden />{t("Save")}</Button>
      </DialogFooter>
    </form>
  )
}

function MetaDialogShell({
  item,
  open,
  onOpenChange,
  title,
  description,
  sizeClass,
  skeleton,
  children,
}: {
  item: NetworkItem | null
  open: boolean
  onOpenChange: (open: boolean) => void
  title: string
  description: string | undefined
  sizeClass: string
  skeleton: ReactNode
  children: (meta: NetworkMeta) => ReactNode
}) {
  const meta = useQuery({ ...metaQuery(item?.kind ?? "", item?.name ?? ""), enabled: Boolean(item && open) })
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className={`flex flex-col gap-4 ${sizeClass}`}>
        <DialogHeader className="pr-8">
          <DialogTitle className="truncate" title={item?.title}>{title}</DialogTitle>
          <DialogDescription>{description}</DialogDescription>
        </DialogHeader>
        <QueryState query={meta} loading={skeleton}>
          {() => (meta.data ? children(meta.data) : skeleton)}
        </QueryState>
      </DialogContent>
    </Dialog>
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

export function EditMetadataDialog({ item, kind, open, onOpenChange }: { item: NetworkItem | null; kind: NetworkKind | undefined; open: boolean; onOpenChange: (open: boolean) => void }) {
  const { t } = useTranslation()
  const skeleton = (
    <div className="flex flex-col gap-3" aria-busy="true">
      <Skeleton className="h-20 w-full" />
      <Skeleton className="h-8 w-full" />
      <Skeleton className="h-8 w-full" />
    </div>
  )
  return (
    <MetaDialogShell
      item={item}
      open={open}
      onOpenChange={onOpenChange}
      title={t("Edit {{name}}", { name: item?.title ?? "" })}
      description={item?.path}
      sizeClass="max-h-[min(calc(90dvh-env(safe-area-inset-top)-env(safe-area-inset-bottom)),52rem)] sm:max-w-2xl"
      skeleton={skeleton}
    >
      {(meta) => (kind ? <MetadataEditor key={`${meta.kind}:${meta.name}`} meta={meta} kind={kind} onDone={() => onOpenChange(false)} /> : skeleton)}
    </MetaDialogShell>
  )
}
