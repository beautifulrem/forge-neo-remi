/** Lazy field editor dialog with CodeMirror completions and prompt style application. */
import { useMutation, useQuery } from "@tanstack/react-query"
import { Suspense, useEffect, useId, useRef, useState } from "react"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"
import { api } from "@/api/endpoints"
import { stylesQuery } from "@/api/queries"
import { Sparkles } from "@/components/icons"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { failureText } from "@/features/errors/error-text"
import { LazyPromptEditor } from "@/features/prompt-editor"
import { ChipsSelect } from "@/ui/inputs/ChipsSelect"
import type { EditableField } from "./model"
import { type BuilderState, useBuilder } from "./store"

function readField(s: BuilderState, field: EditableField): string | null {
  if (field.kind === "summary") return s.caption
  const item = s.items.find((it) => it.id === field.id)
  return item && (field.field !== "text" || item.label === "text") ? item[field.field] : null
}

function writeField(field: EditableField, value: string) {
  const s = useBuilder.getState()
  if (field.kind === "summary") s.set({ caption: value })
  else s.updateItem(field.id, { [field.field]: value })
}

export function FieldEditor({ field, onClose }: { field: EditableField; onClose: () => void }) {
  const { t } = useTranslation()
  const id = useId()
  const styles = useQuery(stylesQuery)
  const [selected, setSelected] = useState<string[]>([])
  const [query, setQuery] = useState("")
  const alive = useRef(true)
  const [openedRevision] = useState(() => useBuilder.getState().draftRevision)

  const value = useBuilder((s) => readField(s, field))
  const itemIndex = useBuilder((s) => (field.kind === "item" ? s.items.findIndex((it) => it.id === field.id) : -1))
  const revision = useBuilder((s) => s.draftRevision)

  const gone = (field.kind === "item" && (itemIndex < 0 || value === null)) || revision !== openedRevision
  useEffect(() => { if (gone) onClose() }, [gone, onClose])
  useEffect(() => {
    alive.current = true
    return () => { alive.current = false }
  }, [])

  const title =
    field.kind === "summary"
      ? t("Edit the summary caption")
      : field.field === "caption"
        ? t("Edit the caption of item {{n}}", { n: itemIndex + 1 })
        : t("Edit the text of item {{n}}", { n: itemIndex + 1 })

  const apply = useMutation({
    mutationFn: (vars: { value: string; revision: number; styles: string[] }) => api.styles.apply({ prompt: vars.value, negative_prompt: "", styles: vars.styles }),
    onSuccess: (applied, vars) => {
      if (!alive.current || useBuilder.getState().draftRevision !== vars.revision || readField(useBuilder.getState(), field) !== vars.value) return
      writeField(field, applied.prompt)
      setSelected([])
      toast.success(t("Styles applied"))
    },
    onError: (err) => { if (alive.current) toast.error(t("Could not apply the styles"), { description: failureText(err) }) },
  })

  const busy = apply.isPending
  const options = (Array.isArray(styles.data) ? styles.data : []).map((s) => ({ value: s.name, label: s.name }))

  return (
    <Dialog
      open
      onOpenChange={(open) => {
        if (!open) {
          alive.current = false
          onClose()
        }
      }}
    >
      <DialogContent className="sm:max-w-2xl">
        <DialogHeader>
          <DialogTitle>{title}</DialogTitle>
          <DialogDescription>{t("Edit with prompt completions and styles; only this field of the draft changes")}</DialogDescription>
        </DialogHeader>
        <div className="flex flex-col gap-3">
          {value !== null ? (
            <Suspense fallback={<div aria-hidden className="rounded-sm bg-field" style={{ minHeight: "5.9rem" }} />}>
              <LazyPromptEditor value={value} onChange={(next) => writeField(field, next)} disabled={busy} kind="positive" scope={{ form: null, extension: true }} lint={false} minLines={4} maxLines={12} ariaLabel={title} />
            </Suspense>
          ) : null}
          <div className="flex flex-col gap-2">
            <span id={`${id}-styles`} className="text-[0.8rem] font-medium text-foreground/85">
              {t("Prompt styles")}
            </span>
            <div className="flex items-start gap-2">
              <div className="min-w-0 flex-1">
                <ChipsSelect
                  id={`${id}-styles-select`}
                  options={options}
                  selected={selected}
                  onChange={(values) => setSelected(values.map(String))}
                  allowCustom={false}
                  disabled={busy}
                  ariaLabel={t("Prompt styles")}
                  ariaDescribedBy={`${id}-styles`}
                  invalid={false}
                  query={query}
                  setQuery={setQuery}
                />
              </div>
              <Button variant="secondary" disabled={busy || !selected.length || value === null} onClick={() => value !== null && apply.mutate({ value, revision: useBuilder.getState().draftRevision, styles: [...selected] })}>
                <Sparkles aria-hidden />
                {t("Apply styles")}
              </Button>
            </div>
          </div>
        </div>
      </DialogContent>
    </Dialog>
  )
}
