/** Network sidecar editor dialog (`EditMetadataDialog`): edit `<model>.json` fields and checkpoint preferred VAE / text encoders. */
import { useClientOption } from "@/api/app-options"
import { Copy, Dices, Save } from "@/components/icons"
import { type ReactNode, useId, useState } from "react"
import { useTranslation } from "react-i18next"
import { api } from "@/api/endpoints"
import { queryClient } from "@/api/queries"
import type { NetworkItem, NetworkKind, NetworkMeta } from "@/api/types"
import { SearchSelect } from "@/components/SearchSelect"
import { Button } from "@/components/ui/button"
import { DialogFooter } from "@/components/ui/dialog"
import { Input } from "@/components/ui/input"
import { NumberField } from "@/components/ui/number-field"
import { Skeleton } from "@/components/ui/skeleton"
import { Textarea } from "@/components/ui/textarea"
import { failureText } from "@/features/errors/error-text"
import { copyWithToast } from "@/features/gallery/files"
import { ModulesChecklist } from "@/features/model-bar/ModulesChecklist"
import { fileName, PRESET_LABELS } from "@/features/model-bar/model-options"
import { t as translate } from "@/i18n"
import { useActionMutation } from "@/lib/use-action-mutation"
import { type Draft, draftFrom, patchFrom, PREFERRED_WEIGHT_LIMIT, useArchLabel } from "./actions"
import { MetaDialogShell } from "./MetaDialogShell"
import { networkKeys } from "./queries"
import { TagChips } from "./TagChips"
import { hasTag, randomPrompt, toggleTag } from "./tags"

const copy = (text: string, what: string) => copyWithToast(text, what, translate("Could not copy to the clipboard"))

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
  const current = useClientOption("forge_additional_modules").map(fileName)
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
  const save = useActionMutation({
    mutationFn: () => api.networks.editMeta(meta.kind, meta.name, patchFrom(draft, fields)),
    onSuccess: (data) => {
      queryClient.setQueryData(networkKeys.meta(meta.kind, meta.name), data)
      void queryClient.invalidateQueries({ queryKey: ["networks", "list", meta.kind] })
      void queryClient.invalidateQueries({ queryKey: ["networks", "facets", meta.kind] })
    },
    success: t("Saved"),
    error: t("Could not save the metadata"),
    formatError: failureText,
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
