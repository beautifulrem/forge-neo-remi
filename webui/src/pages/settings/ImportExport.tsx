/** Settings JSON import dialog: validates changes on the server and stages valid edits. */
import { Check, FileUp, Loader2, TriangleAlert } from "@/components/icons"
import { useId, useState } from "react"
import { useTranslation } from "react-i18next"
import { api } from "@/api/endpoints"
import { validationErrors } from "@/api/http"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { failureText, validationMessage } from "@/features/errors/error-text"
import { useAbortable } from "@/lib/use-abortable"
import type { FieldMessage } from "@/ui/schema"
import { type ImportPlan, planImport } from "./settings-model"
import { editorValues, stageValues, useSettingsEditor } from "./settings-store"

type Checked = { plan: ImportPlan; rejected: Record<string, FieldMessage> }

export function ImportDialog({ open, onOpenChange, onStaged }: { open: boolean; onOpenChange: (open: boolean) => void; onStaged: (count: number) => void }) {
  const { t, i18n } = useTranslation()
  const inputId = useId()
  const [checked, setChecked] = useState<Checked | null>(null)
  const { busy, failed, clearError, run } = useAbortable<Checked>(open)
  const reset = () => { setChecked(null); clearError() }

  const read = (file: File) => {
    reset()
    void run(
      async (signal) => {
        const { inputs } = useSettingsEditor.getState()
        const editable = new Set([...inputs].filter(([, n]) => n.enabled_if !== false && !n.locked).map(([k]) => k))
        const plan = planImport(await file.text(), editorValues(), editable)
        const rejected: Record<string, FieldMessage> = {}
        if (Object.keys(plan.changes).length) {
          try { await api.validateOptions(plan.changes, signal) } catch (err) {
            if (signal.aborted) throw err
            const errs = validationErrors(err)
            if (!errs) throw err
            for (const item of errs) rejected[item.param] = item
          }
        }
        return { plan, rejected }
      },
      setChecked,
    )
  }

  const valid = checked ? Object.entries(checked.plan.changes).filter(([k]) => !Object.hasOwn(checked.rejected, k)) : []
  const rejected = checked ? Object.entries(checked.rejected) : []

  return (
    <Dialog open={open} onOpenChange={(next) => { if (!next) reset(); onOpenChange(next) }}>
      <DialogContent className="sm:max-w-lg">
        <DialogHeader>
          <DialogTitle>{t("Import settings")}</DialogTitle>
          <DialogDescription>{t("Read a settings file. Its changes become unsaved edits you can review before applying them.")}</DialogDescription>
        </DialogHeader>
        <label htmlFor={inputId} className="flex cursor-pointer flex-col items-center gap-2 rounded-md border border-dashed px-4 py-6 text-center text-sm text-muted-foreground transition-colors hover:border-primary/50 hover:bg-muted/40 focus-within:ring-3 focus-within:ring-focus-ring">
          {busy ? <Loader2 className="size-5 animate-spin" aria-hidden /> : <FileUp className="size-5" aria-hidden />}
          <span>{t("Choose a .json settings file")}</span>
          <input id={inputId} type="file" accept="application/json,.json" className="sr-only" onChange={(e) => { const f = e.target.files?.[0]; e.target.value = ""; if (f) void read(f) }} />
        </label>
        {failed ? <p role="alert" className="flex items-center gap-2 text-sm text-destructive"><TriangleAlert className="size-4" aria-hidden />{t(failureText(failed.error, {}, i18n.language))}</p> : null}
        {checked ? (
          <div className="flex flex-col gap-2 text-sm" aria-live="polite">
            <p className="flex items-center gap-2"><Check className="size-4 text-success" aria-hidden />{t("{{count}} settings will change", { count: valid.length })}</p>
            <p className="text-muted-foreground">{t("{{same}} already match, {{unknown}} unknown here (ignored)", { same: checked.plan.same.length, unknown: checked.plan.unknown.length })}</p>
            {rejected.length ? (
              <div>
                <p className="font-medium text-destructive">{t("{{count}} values are not valid here and are skipped:", { count: rejected.length })}</p>
                <ul className="mt-1 max-h-32 overflow-y-auto text-xs">
                  {rejected.map(([k, msg]) => <li key={k}><code className="font-mono">{k}</code>: {validationMessage(msg, i18n.language)}</li>)}
                </ul>
              </div>
            ) : null}
          </div>
        ) : null}
        <DialogFooter>
          <Button variant="outline" onClick={() => onOpenChange(false)}>{t("Cancel")}</Button>
          <Button disabled={!valid.length} onClick={() => { stageValues(Object.fromEntries(valid)); onStaged(valid.length); reset(); onOpenChange(false) }}>{t("Stage changes")}</Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
