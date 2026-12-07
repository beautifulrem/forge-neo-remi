/** Lazy Multimodal Prompt Upsampler (PUP) dialog: family/mode selection, ref attachments, token diff, Apply/Revert. */
import { Check, Loader2, RotateCcw, Sparkles, TriangleAlert } from "@/components/icons"
import { useEffect, useId, useMemo, useRef, useState } from "react"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"
import { useClientOption } from "@/api/app-options"
import { api } from "@/api/endpoints"
import { Button } from "@/components/ui/button"
import { Checkbox } from "@/components/ui/checkbox"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { OptionSelect } from "@/components/ui/select"
import { Textarea } from "@/components/ui/textarea"
import { serviceFailureText } from "@/features/errors/error-text"
import { cn } from "@/lib/utils"
import { useForm, useFormState } from "@/ui/hooks"
import { sentenceText } from "@/ui/messages"
import { useUploadInfo } from "@/ui/uploads"
import { type DiffSegment, diffPromptTokens } from "./diff"
import { collectFormReferenceIds, detectPupFamily, formatAspectRatio, PUP_FAMILIES, PUP_FAMILY_LABELS, PUP_MODE_LABELS, PUP_MODES, type PupFamily, type PupMode, type PupResponse, upsamplePromptRequest } from "./pup"

type PupUpsamplerDialogProps = {
  open: boolean; onOpenChange: (open: boolean) => void; value: string; previousValue: string | null
  onApply: (nextPrompt: string, previousPrompt: string) => void; onRevert: () => void; disabled?: boolean
}

function ReferencePreview({ id, index }: { id: string; index: number }) {
  const info = useUploadInfo(id)
  return (
    <span className="relative size-8 shrink-0 overflow-hidden rounded-sm border border-border bg-checker">
      <img src={info?.url ?? api.thumbUrl(id, 96)} alt="" className="size-full object-cover" />
      <span aria-hidden className="absolute right-0 bottom-0 rounded-tl-xs bg-background/85 px-1 text-[0.625rem] leading-tight font-medium tabular-nums">{index + 1}</span>
    </span>
  )
}

function DiffColumn({ title, diff, side }: { title: string; diff: readonly DiffSegment[]; side: "before" | "after" }) {
  const skip = side === "before" ? "add" : "del"
  const mark = side === "before" ? "del" : "add"
  const markClass = side === "before" ? "rounded-xs bg-diff-del-bg px-0.5 text-diff-del line-through" : "rounded-xs bg-diff-add-bg px-0.5 font-medium text-diff-add"
  return (
    <div className="flex min-w-0 flex-col gap-1.5 p-3">
      <span className="font-mono text-[0.6875rem] font-medium tracking-tight text-muted-foreground">{title}</span>
      <div className="-mx-1 max-h-56 overflow-y-auto px-1 text-sm leading-relaxed break-words whitespace-pre-wrap">
        {diff.map((seg, i) => (seg.kind === skip ? null : <span key={i} className={cn(seg.kind === mark && markClass)}>{seg.text}</span>))}
      </div>
    </div>
  )
}

export default function PupUpsamplerDialog({ open, onOpenChange, value, previousValue, onApply, onRevert, disabled }: PupUpsamplerDialogProps) {
  const { t, i18n } = useTranslation()
  const id = useId()
  const { store } = useForm()
  const preset = useClientOption("forge_preset")
  const checkpoint = useClientOption("sd_model_checkpoint")
  const capabilityFamily = useFormState((s) => s.capabilities?.dit_name ?? s.capabilities?.preset ?? null)
  const width = useFormState((s) => s.values.core?.width)
  const height = useFormState((s) => s.values.core?.height)
  const referenceIdsKey = useFormState((s) => collectFormReferenceIds(s).join("\0"))
  const referenceIds = useMemo(() => (referenceIdsKey ? referenceIdsKey.split("\0") : []), [referenceIdsKey])

  const detectedFamily = detectPupFamily(preset, checkpoint, capabilityFamily)
  const aspectRatio = formatAspectRatio(width, height)

  const [family, setFamily] = useState<PupFamily>(detectedFamily)
  const [mode, setMode] = useState<PupMode>("auto")
  const [attachRefs, setAttachRefs] = useState(true)
  const [includeRatio, setIncludeRatio] = useState(true)
  const [instructions, setInstructions] = useState("")
  const [busy, setBusy] = useState(false)
  const [failed, setFailed] = useState<{ error: unknown } | null>(null)
  const [result, setResult] = useState<PupResponse | null>(null)
  const [edited, setEdited] = useState("")
  const [editing, setEditing] = useState(false)
  const [lastOpen, setLastOpen] = useState(open)
  if (open !== lastOpen) {
    setLastOpen(open)
    if (open) {
      setFamily(detectedFamily)
      setFailed(null)
      if (result && result.original_prompt !== value.trim()) { setResult(null); setEdited(""); setEditing(false) }
    }
  }

  const request = useRef<AbortController | null>(null)
  useEffect(() => { if (!open) request.current?.abort() }, [open])
  useEffect(() => () => request.current?.abort(), [])

  const diff = useMemo(() => (result ? diffPromptTokens(result.original_prompt, edited) : []), [result, edited])

  const run = async () => {
    const prompt = value.trim()
    if (!prompt || busy) return
    setBusy(true)
    setFailed(null)
    request.current?.abort()
    const controller = new AbortController()
    request.current = controller
    try {
      const refs = attachRefs ? collectFormReferenceIds(store.getState()) : []
      const answer = await upsamplePromptRequest({
        prompt, model_family: family, mode,
        reference_file_ids: refs.length ? refs : undefined,
        aspect_ratio: includeRatio ? aspectRatio : undefined,
        instructions: instructions.trim() || undefined,
      }, controller.signal)
      if (controller.signal.aborted) return
      setResult(answer)
      setEdited(answer.prompt)
      setEditing(false)
    } catch (error) {
      if (!controller.signal.aborted) setFailed({ error })
    } finally {
      if (request.current === controller) request.current = null
      setBusy(false)
    }
  }

  const effectiveFamily = family === "auto" ? detectedFamily : family
  const dot = <span aria-hidden className="size-0.5 rounded-full bg-muted-foreground/50" />

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-3xl">
        <DialogHeader>
          <div className="flex flex-wrap items-baseline gap-2.5 pr-6">
            <DialogTitle>{t("Upsample prompt (PUP)")}</DialogTitle>
            {detectedFamily !== "auto" ? <span className="font-mono text-xs text-muted-foreground">{PUP_FAMILY_LABELS[detectedFamily]}</span> : null}
            {effectiveFamily === "fibo" ? <span className="font-mono text-xs font-medium text-advice-warn">CC BY-NC 4.0</span> : null}
          </div>
          <DialogDescription>{t("Expand a brief prompt into a model-tailored studio description with optional reference images and aspect ratio.")}</DialogDescription>
        </DialogHeader>

        <div className="flex flex-col gap-3">
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
            <div className="flex flex-col gap-1">
              <Label htmlFor={`${id}-family`} className="text-[0.8rem] text-foreground/85">{t("Model family")}</Label>
              <OptionSelect<PupFamily> id={`${id}-family`} size="sm" options={PUP_FAMILIES.map((v) => ({ value: v, label: v === "auto" ? t("Auto") : PUP_FAMILY_LABELS[v] }))} value={family} onValueChange={setFamily} className="w-full" />
            </div>
            <div className="flex flex-col gap-1">
              <Label htmlFor={`${id}-mode`} className="text-[0.8rem] text-foreground/85">{t("Upsample mode")}</Label>
              <OptionSelect<PupMode> id={`${id}-mode`} size="sm" options={PUP_MODES.map((v) => ({ value: v, label: t(PUP_MODE_LABELS[v]) }))} value={mode} onValueChange={setMode} className="w-full" />
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-x-4 gap-y-2 rounded-md bg-background px-3 py-2">
            <Label className="font-normal text-foreground/85">
              <Checkbox checked={attachRefs && referenceIds.length > 0} disabled={!referenceIds.length} onCheckedChange={(c) => setAttachRefs(c === true)} />
              <span>{t("Attach reference images ({{count}})", { count: referenceIds.length })}</span>
            </Label>
            {aspectRatio ? (
              <Label className="font-normal text-foreground/85">
                <Checkbox checked={includeRatio} onCheckedChange={(c) => setIncludeRatio(c === true)} />
                <span>{t("Include aspect ratio ({{ratio}})", { ratio: aspectRatio })}</span>
              </Label>
            ) : null}
            {attachRefs && referenceIds.length > 0 ? (
              <div className="ml-auto flex items-center gap-1" aria-label={t("Attached references")}>
                {referenceIds.slice(0, 6).map((fileId, i) => <ReferencePreview key={fileId} id={fileId} index={i} />)}
                {referenceIds.length > 6 ? <span className="text-xs text-muted-foreground tabular-nums">+{referenceIds.length - 6}</span> : null}
              </div>
            ) : null}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <Input
              id={`${id}-instructions`} value={instructions} onChange={(e) => setInstructions(e.target.value)}
              placeholder={t("Optional steering note (e.g. dramatic rim lighting, keep exact pose)")} aria-label={t("Upsample instructions")} className="h-8 min-w-0 flex-1"
              onKeyDown={(e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) { e.preventDefault(); void run() } }}
            />
            <Button type="button" size="sm" variant={result ? "secondary" : "default"} onClick={() => void run()} disabled={disabled || busy || !value.trim()}>
              {busy ? <Loader2 className="animate-spin" aria-hidden /> : <Sparkles aria-hidden />}
              {busy ? t("Upsampling…") : t("Upsample")}
            </Button>
          </div>

          {failed ? <p role="alert" className="text-sm text-destructive">{serviceFailureText(failed.error, { 404: t("The image is no longer there.") }, i18n.language)}</p> : null}

          {result ? (
            <div className="flex flex-col gap-2 border-t border-border pt-3">
              <div className="flex flex-wrap items-center gap-2 font-mono text-xs text-muted-foreground">
                <span className="font-medium text-foreground">
                  {result.model_family === "generic" ? t("Generic") : (PUP_FAMILY_LABELS[result.model_family as keyof typeof PUP_FAMILY_LABELS] ?? result.model_family)}
                </span>
                {dot}<span>{t(PUP_MODE_LABELS[result.mode as PupMode] ?? result.mode)}</span>
                {dot}<span>{result.backend}</span>
                {result.used_reference_count > 0 ? <>{dot}<span className="tabular-nums">{t("{{count}} reference images attached", { count: result.used_reference_count })}</span></> : null}
                <Button type="button" variant="ghost" size="xs" className="ml-auto font-sans" onClick={() => setEditing((v) => !v)}>{editing ? t("Show diff") : t("Edit result")}</Button>
              </div>
              {result.warnings.length > 0 ? (
                <div className="flex flex-col gap-1 rounded-r-sm border-l-2 border-l-advice-warn bg-advice-warn-bg px-2.5 py-1.5 text-xs text-advice-warn">
                  {result.warnings.map((w, i) => (
                    <div key={i} className="flex items-start gap-1.5">
                      <TriangleAlert className="mt-0.5 size-3.5 shrink-0" aria-hidden />
                      <span>{sentenceText(i18n, w.message, w.template, w.params, i18n.language)}</span>
                    </div>
                  ))}
                </div>
              ) : null}
              {editing ? (
                <Textarea aria-label={t("Upsampled prompt")} value={edited} rows={6} onChange={(e) => setEdited(e.target.value)} className="max-h-64 font-sans text-sm" />
              ) : (
                <div className="grid grid-cols-1 divide-y divide-border overflow-hidden rounded-md bg-background md:grid-cols-2 md:divide-x md:divide-y-0" aria-label={t("Before and after comparison")}>
                  <DiffColumn title={t("Before")} diff={diff} side="before" />
                  <DiffColumn title={t("After")} diff={diff} side="after" />
                </div>
              )}
            </div>
          ) : null}
        </div>

        <DialogFooter className="gap-2 sm:justify-between">
          <div data-slot="pup-footer-start" className={cn("flex flex-col sm:flex-row", previousValue === null && "max-sm:hidden")}>
            {previousValue !== null ? (
              <Button type="button" variant="outline" size="sm" disabled={disabled} onClick={() => { onRevert(); toast.info(t("Reverted to original prompt")); onOpenChange(false) }}>
                <RotateCcw aria-hidden />{t("Revert")}
              </Button>
            ) : null}
          </div>
          <div data-slot="pup-footer-end" className="flex flex-col-reverse gap-2 sm:flex-row sm:items-center">
            <Button type="button" variant="ghost" size="sm" onClick={() => onOpenChange(false)}>{t("Close")}</Button>
            {result ? (
              <Button type="button" size="sm" disabled={disabled || !edited.trim()} onClick={() => { onApply(edited.trim(), result.original_prompt); toast.success(t("Upsampled prompt applied")); onOpenChange(false) }}>
                <Check aria-hidden />{t("Apply")}
              </Button>
            ) : null}
          </div>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
