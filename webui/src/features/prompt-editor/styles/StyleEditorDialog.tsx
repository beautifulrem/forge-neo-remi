/** Style editor dialog: select/name a style, edit prompts, copy from current form, save or delete. */
import { useMutation, useQuery } from "@tanstack/react-query"
import { ClipboardCopy, Save, Trash2 } from "@/components/icons"
import { Suspense, useId, useState } from "react"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"
import { api } from "@/api/endpoints"
import { useLoadFailure } from "@/api/load-failure"
import { keys, queryClient, stylesQuery } from "@/api/queries"
import type { PromptStyle } from "@/api/types"
import { ConfirmDialogView } from "@/components/ConfirmDialogView"
import { LoadFailed } from "@/components/LoadFailed"
import { SearchSelect } from "@/components/SearchSelect"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Skeleton } from "@/components/ui/skeleton"
import { failureText } from "@/features/errors/error-text"
import { LazyPromptEditor } from "../index"
import { recountStyledTokens } from "../use-token-count"

type StyleEditorDialogProps = { open: boolean; onOpenChange: (open: boolean) => void; currentPrompts: () => { prompt: string; negative: string }; initial?: string | null }

function refreshStyles() {
  void queryClient.invalidateQueries({ queryKey: keys.styles })
  void queryClient.invalidateQueries({ queryKey: ["schema"] })
  recountStyledTokens()
}

export function StyleEditorDialog({ open, onOpenChange, currentPrompts, initial }: StyleEditorDialogProps) {
  const { t } = useTranslation()
  const id = useId()
  const styles = useQuery({ ...stylesQuery, enabled: open, staleTime: 0 })
  const failure = useLoadFailure(styles)
  const [edited, setEdited] = useState<PromptStyle | null>(null)
  const initialStyle = styles.data?.find((s) => s.name === initial)
  const draft = edited ?? (initialStyle ? { ...initialStyle } : { name: initial ?? "", prompt: "", negative_prompt: "" })
  const setDraft = (update: (d: PromptStyle) => PromptStyle) => setEdited((cur) => update(cur ?? draft))
  const [confirmDelete, setConfirmDelete] = useState(false)
  const existing = styles.data?.find((s) => s.name === draft.name)
  const dirty = !existing || existing.prompt !== draft.prompt || existing.negative_prompt !== draft.negative_prompt
  const [shownOpen, setShownOpen] = useState(open)
  if (open !== shownOpen) {
    setShownOpen(open)
    if (!open && !dirty) setEdited(null)
  }

  const save = useMutation({
    mutationFn: (style: PromptStyle) => api.styles.save(style),
    onSuccess: (saved, style) => { refreshStyles(); toast.success(t("Style “{{name}}” saved", { name: saved?.name ?? style.name })) },
    onError: (err) => toast.error(t("Could not save the style"), { description: failureText(err) }),
  })
  const remove = useMutation({
    mutationFn: (name: string) => api.styles.remove(name),
    onSuccess: (_data, name) => { refreshStyles(); toast.success(t("Style “{{name}}” deleted", { name })); setEdited({ name: "", prompt: "", negative_prompt: "" }) },
    onError: (err) => toast.error(t("Could not delete the style"), { description: failureText(err) }),
  })

  return (
    <>
      <Dialog open={open} onOpenChange={onOpenChange}>
        <DialogContent className="flex max-h-[min(44rem,calc(100dvh-2rem-env(safe-area-inset-top)-env(safe-area-inset-bottom)))] flex-col gap-4 sm:max-w-2xl">
          <DialogHeader>
            <DialogTitle>{t("Styles")}</DialogTitle>
            <DialogDescription>{t("Use {prompt} in a style to place your prompt there; otherwise the style is appended to the prompt.")}</DialogDescription>
          </DialogHeader>
          <div className="-mx-1 flex min-h-0 flex-col gap-3 overflow-y-auto px-1 py-1">
            {failure ? (
              <LoadFailed error={failure.error} retrying={failure.retrying} message={t("Could not load the styles")} onRetry={() => void styles.refetch()} className="py-0" />
            ) : !styles.data ? (
              <div role="status" className="flex flex-col gap-3">
                <span className="sr-only">{t("Loading…")}</span>
                {["h-8", "h-20", "h-20"].map((h, i) => <div key={i} aria-hidden className="flex flex-col gap-1.5"><Skeleton className="h-5 w-24" /><Skeleton className={h} /></div>)}
              </div>
            ) : (
              <div className="flex flex-col gap-3">
                <div className="flex flex-col gap-1.5">
                  <span id={`${id}-name`} className="text-[0.8rem] font-medium">{t("Style", { context: "prompt" })}</span>
                  <SearchSelect
                    aria-labelledby={`${id}-name`}
                    options={styles.data.map((s) => ({ value: s.name, label: s.name }))}
                    value={draft.name || null}
                    onValueChange={(name) => {
                      const found = styles.data?.find((s) => s.name === name)
                      setEdited(found ? { ...found } : { name, prompt: draft.prompt, negative_prompt: draft.negative_prompt })
                    }}
                    allowCustom
                    placeholder={t("Choose a style or type a new name")}
                  />
                </div>
                {(["prompt", "negative_prompt"] as const).map((field) => (
                  <div key={field} className="flex flex-col gap-1.5">
                    <span id={`${id}-${field}`} className="text-[0.8rem] font-medium">{field === "prompt" ? t("Prompt") : t("Negative prompt")}</span>
                    <Suspense fallback={<div aria-hidden className="h-20 rounded-sm bg-field" />}>
                      <LazyPromptEditor value={draft[field]} onChange={(v) => setDraft((d) => ({ ...d, [field]: v }))} ariaLabel={field === "prompt" ? t("Style prompt") : t("Style negative prompt")} kind={field === "prompt" ? "positive" : "negative"} minLines={3} maxLines={10} />
                    </Suspense>
                  </div>
                ))}
              </div>
            )}
          </div>
          <DialogFooter className="flex-wrap gap-2 sm:justify-between">
            <Button variant="ghost" disabled={!styles.data} onClick={() => { const { prompt, negative } = currentPrompts(); setDraft((d) => ({ ...d, prompt, negative_prompt: negative })) }}>
              <ClipboardCopy />{t("Copy from prompts")}
            </Button>
            <div className="flex flex-col-reverse gap-2 sm:flex-row">
              <Button variant="outline" disabled={!existing || remove.isPending} onClick={() => setConfirmDelete(true)}><Trash2 />{t("Delete")}</Button>
              <Button disabled={!styles.data || styles.isFetching || !draft.name.trim() || !dirty || save.isPending} onClick={() => save.mutate({ ...draft, name: draft.name.trim() })}><Save />{t("Save")}</Button>
            </div>
          </DialogFooter>
        </DialogContent>
      </Dialog>
      <ConfirmDialogView open={confirmDelete} onOpenChange={setConfirmDelete} title={t("Delete style “{{name}}”?", { name: draft.name })} description={t("The style is removed from styles.csv.")} confirmLabel={t("Delete")} destructive onConfirm={() => { setConfirmDelete(false); remove.mutate(draft.name) }} />
    </>
  )
}
