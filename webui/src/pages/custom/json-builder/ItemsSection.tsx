/** Layout items list and per-item editor row for JSON Builder. */
import { Expand, Pencil, Plus, Trash2, X } from "@/components/icons"
import { useId } from "react"
import { useTranslation } from "react-i18next"
import { Segmented } from "@/components/Segmented"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { NumberField } from "@/components/ui/number-field"
import { Textarea } from "@/components/ui/textarea"
import { cn } from "@/lib/utils"
import { errorTextId } from "@/ui/a11y"
import { FieldError } from "@/ui/Field"
import { LABELS } from "./compile"
import type { Box, Label } from "./decompile"
import { type EditableField, type Item, LABEL_NAMES, type Missing, missingMessageId } from "./draft"
import { Section } from "./JsonBuilderPanels"
import { useBuilder } from "./store"
import { itemColor } from "./view"

const CORNERS = ["x1", "y1", "x2", "y2"] as const

function ItemRow({
  item,
  index,
  active,
  missing,
  onActivate,
  onEditField,
}: {
  item: Item
  index: number
  active: boolean
  missing: ReadonlySet<Missing>
  onActivate: (id: number) => void
  onEditField: (field: EditableField) => void
}) {
  const { t } = useTranslation()
  const id = useId()
  const updateItem = useBuilder((s) => s.updateItem)
  const removeItem = useBuilder((s) => s.removeItem)
  const edit = (field: "caption" | "text") => onEditField({ kind: "item", id: item.id, field })
  const captionMissing = missing.has(`item:${item.id}:caption`)
  const textMissing = missing.has(`item:${item.id}:text`)
  return (
    <li
      data-item={item.id}
      onFocusCapture={() => onActivate(item.id)}
      onPointerDown={() => onActivate(item.id)}
      className={cn("flex flex-col gap-1.5 rounded-md border border-transparent p-2 transition-colors hover:bg-muted/50", active && "border-primary/40 bg-primary/5 hover:bg-primary/5")}
    >
      <div className="flex items-center gap-1.5">
        <span className="w-5 shrink-0 text-center text-xs font-medium tabular-nums" style={{ color: `color-mix(in oklch, ${itemColor(index)} 45%, var(--foreground))` }} aria-hidden>
          {index + 1}
        </span>
        <Segmented<Label>
          size="sm"
          aria-label={t("Item type")}
          className="flex-1"
          options={LABELS.map((value) => ({ value, label: t(LABEL_NAMES[value]) }))}
          value={item.label}
          onValueChange={(label) => updateItem(item.id, { label })}
        />
        <Button size="icon-xs" variant="ghost" aria-label={t("Remove item {{n}}", { n: index + 1 })} title={t("Remove")} onClick={() => removeItem(item.id)}>
          <X aria-hidden />
        </Button>
      </div>
      <div className="flex items-start gap-1">
        <Textarea
          aria-label={t("Caption of item {{n}}", { n: index + 1 })}
          placeholder={t("Caption")}
          rows={1}
          className="min-h-8 min-w-0 flex-1 py-1.5"
          aria-invalid={captionMissing || undefined}
          aria-describedby={captionMissing ? errorTextId(missingMessageId(`item:${item.id}:caption`)) : undefined}
          value={item.caption}
          onChange={(event) => updateItem(item.id, { caption: event.target.value })}
          onDoubleClick={() => edit("caption")}
        />
        <Button size="icon-xs" variant="ghost" className="self-center" aria-label={t("Edit the caption of item {{n}} in the field editor", { n: index + 1 })} title={t("Open in the field editor")} onClick={() => edit("caption")}>
          <Pencil aria-hidden />
        </Button>
      </div>
      {captionMissing ? <FieldError id={missingMessageId(`item:${item.id}:caption`)} message={t("Required")} /> : null}
      {item.label === "text" ? (
        <div className="flex items-center gap-1">
          <Input
            aria-label={t("Text to render of item {{n}}", { n: index + 1 })}
            className="min-w-0 flex-1"
            placeholder={t("Text to render")}
            aria-invalid={textMissing || undefined}
            aria-describedby={textMissing ? errorTextId(missingMessageId(`item:${item.id}:text`)) : undefined}
            value={item.text}
            onChange={(event) => updateItem(item.id, { text: event.target.value })}
            onDoubleClick={() => edit("text")}
          />
          <Button size="icon-xs" variant="ghost" aria-label={t("Edit the text of item {{n}} in the field editor", { n: index + 1 })} title={t("Open in the field editor")} onClick={() => edit("text")}>
            <Pencil aria-hidden />
          </Button>
        </div>
      ) : null}
      {item.label === "text" && textMissing ? <FieldError id={missingMessageId(`item:${item.id}:text`)} message={t("Required")} /> : null}
      <div className="grid grid-cols-4 gap-1.5" role="group" aria-label={t("Box of item {{n}}", { n: index + 1 })}>
        {CORNERS.map((corner, i) => (
          <div key={corner} className="flex min-w-0 items-center gap-1">
            <label htmlFor={`${id}-${corner}`} className="text-[0.6875rem] text-muted-foreground">
              {corner}
            </label>
            <NumberField
              id={`${id}-${corner}`}
              size="sm"
              steppers={false}
              className="flex-1"
              value={item.bbox[i]!}
              format={{ maximumFractionDigits: 2, useGrouping: false }}
              onValueChange={(next) => {
                if (next === null) return
                const bbox = item.bbox.slice() as Box
                bbox[i] = next
                updateItem(item.id, { bbox })
              }}
            />
          </div>
        ))}
      </div>
    </li>
  )
}

export function ItemsSection({
  activeId,
  onActivate,
  onEditField,
  missing,
  expanded,
  onToggleExpand,
}: {
  activeId: number | null
  onActivate: (id: number) => void
  onEditField: (field: EditableField) => void
  missing: ReadonlySet<Missing>
  expanded: boolean
  onToggleExpand: () => void
}) {
  const { t } = useTranslation()
  const items = useBuilder((s) => s.items)
  const addItem = useBuilder((s) => s.addItem)
  const clearItems = useBuilder((s) => s.clearItems)
  return (
    <Section
      title={t("Items")}
      className={cn("min-h-0", expanded ? "flex-1" : "lg:min-h-48 lg:flex-1")}
      actions={
        <div className="flex items-center gap-1">
          <Button size="sm" variant="secondary" onClick={addItem}>
            <Plus aria-hidden />
            {t("Add item")}
          </Button>
          <Button size="sm" variant="ghost" onClick={clearItems}>
            <Trash2 aria-hidden />
            {t("Clear all")}
          </Button>
          <Button
            size="icon-sm"
            variant="ghost"
            aria-expanded={expanded}
            aria-label={expanded ? t("Collapse the item list") : t("Expand the item list")}
            title={expanded ? t("Collapse the item list") : t("Expand the item list")}
            onClick={onToggleExpand}
          >
            <Expand aria-hidden />
          </Button>
        </div>
      }
    >
      <ul className="-mr-1 flex min-h-0 flex-1 flex-col gap-2 overflow-y-auto pr-1" aria-label={t("Items")}>
        {items.map((item, index) => (
          <ItemRow key={item.id} item={item} index={index} active={item.id === activeId} missing={missing} onActivate={onActivate} onEditField={onEditField} />
        ))}
      </ul>
    </Section>
  )
}
