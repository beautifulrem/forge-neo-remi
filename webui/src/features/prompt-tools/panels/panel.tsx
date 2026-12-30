/** Shared primitives for prompt tools panels (header, search, inline rename/confirm, paged list, prompt item row). */
import { Check, X } from "@/components/icons"
import { type ReactNode, useId, useState } from "react"
import { useTranslation } from "react-i18next"
import { QueryState } from "@/components/LoadFailed"
import { SearchInput } from "@/components/SearchInput"
import { Button } from "@/components/ui/button"
import { Empty, EmptyDescription, EmptyHeader, EmptyTitle } from "@/components/ui/empty"
import { Input } from "@/components/ui/input"
import { Spinner } from "@/components/ui/spinner"

export function PanelAction({ label, onClick, children, disabled }: { label: string; onClick: () => void; children: ReactNode; disabled?: boolean }) {
  return (
    <Button type="button" variant="ghost" size="icon-xs" aria-label={label} title={label} onClick={onClick} disabled={disabled}>
      {children}
    </Button>
  )
}

export function PanelHeader({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="flex items-center gap-2 border-b px-3 py-2">
      <h2 className="truncate text-[0.9375rem] font-semibold">{title}</h2>
      <div className="ml-auto flex shrink-0 items-center gap-1">{children}</div>
    </div>
  )
}

export function SearchBox({ value, onChange, placeholder, className }: { value: string; onChange: (value: string) => void; placeholder: string; className?: string }) {
  const { t } = useTranslation()
  return <SearchInput value={value} onValueChange={onChange} placeholder={placeholder} aria-label={placeholder} clearLabel={t("Clear the search")} wrapperClassName={className} className="h-8 text-base md:text-sm" />
}

export function InlineNameForm({ initial, label, disabled, required = false, emptyMessage, showCancel = true, className, onSave, onCancel }: {
  initial: string
  label: string
  disabled?: boolean
  required?: boolean
  emptyMessage?: string
  showCancel?: boolean
  className?: string
  onSave: (name: string) => void
  onCancel: () => void
}) {
  const { t } = useTranslation()
  const errorId = useId()
  const [name, setName] = useState(initial)
  const [showEmptyError, setShowEmptyError] = useState(false)
  const trimmed = name.trim()
  const emptyInvalid = required && !trimmed
  const invalid = showEmptyError && emptyInvalid
  const submit = () => {
    if (disabled) return
    if (emptyInvalid) {
      setShowEmptyError(true)
      return
    }
    setShowEmptyError(false)
    onSave(trimmed)
  }
  return (
    <form className={className ?? "flex min-w-0 flex-1 flex-col gap-1"} onSubmit={(e) => { e.preventDefault(); submit() }}>
      <div className="flex min-w-0 flex-1 items-center gap-1">
        <Input
          autoFocus value={name} maxLength={200} readOnly={disabled} aria-label={label} placeholder={label}
          aria-invalid={invalid || undefined} aria-describedby={invalid ? errorId : undefined}
          className="h-7 text-xs"
          onChange={(e) => {
            setName(e.target.value)
            if (showEmptyError) setShowEmptyError(false)
          }}
          onKeyDown={(e) => { if (e.key === "Escape") { e.stopPropagation(); if (!disabled) onCancel() } }}
        />
        <PanelAction label={t("Save")} disabled={disabled || emptyInvalid} onClick={submit}><Check /></PanelAction>
        {showCancel ? <PanelAction label={t("Cancel")} disabled={disabled} onClick={onCancel}><X /></PanelAction> : null}
      </div>
      {invalid ? <p id={errorId} role="alert" className="text-xs text-destructive">{emptyMessage ?? t("Enter a name.")}</p> : null}
    </form>
  )
}

export function InlineConfirm({ message, confirmLabel, onConfirm, onCancel, truncate = false, disabled = false }: {
  message: string; confirmLabel: string; onConfirm: () => void; onCancel: () => void; truncate?: boolean; disabled?: boolean
}) {
  const { t } = useTranslation()
  return (
    <span role="alert" className={truncate ? "flex min-w-0 flex-1 items-center gap-1 text-xs" : "flex items-center gap-1 text-xs"}>
      <span className={truncate ? "min-w-0 flex-1 truncate text-muted-foreground" : "text-muted-foreground"}>{message}</span>
      <Button variant="ghost" size="xs" disabled={disabled} onClick={onCancel}>{t("Cancel")}</Button>
      <Button variant="destructive" size="xs" disabled={disabled} onClick={onConfirm}>{confirmLabel}</Button>
    </span>
  )
}

export function PromptRow({ editing, editForm, disabled, title, onUse, body, actions }: {
  editing: boolean; editForm: ReactNode; disabled: boolean; title: string; onUse: () => void; body: ReactNode; actions: ReactNode
}) {
  return (
    <li className="group/item px-2 py-1.5 hover:bg-muted/50 focus-within:bg-muted/50">
      {editing ? editForm : (
        <div className="flex items-start gap-1">
          <button type="button" disabled={disabled} onClick={onUse} title={title} className="min-w-0 flex-1 rounded-md px-1 py-0.5 text-left outline-none focus-visible:ring-3 focus-visible:ring-focus-ring disabled:opacity-50">
            {body}
          </button>
          <div className="flex shrink-0 items-center opacity-0 transition-opacity group-hover/item:opacity-100 group-focus-within/item:opacity-100 pointer-coarse:opacity-100">
            {actions}
          </div>
        </div>
      )}
    </li>
  )
}

type PagedQuery = Parameters<typeof QueryState>[0]["query"] & { hasNextPage: boolean; isFetchingNextPage: boolean; fetchNextPage: () => unknown }

export function PagedPanelBody({ query, empty, emptyTitle, emptyDescription, listLabel, children }: {
  query: PagedQuery; empty: boolean; emptyTitle: string; emptyDescription?: string; listLabel: string; children: ReactNode
}) {
  const { t } = useTranslation()
  return (
    <div className="min-h-0 flex-1 overflow-y-auto">
      <QueryState query={query} className="justify-center px-3" loading={<div className="flex h-32 items-center justify-center"><Spinner aria-label={t("Loading")} /></div>}>
        {() =>
          empty ? (
            <Empty className="py-8">
              <EmptyHeader>
                <EmptyTitle>{emptyTitle}</EmptyTitle>
                {emptyDescription ? <EmptyDescription>{emptyDescription}</EmptyDescription> : null}
              </EmptyHeader>
            </Empty>
          ) : (
            <ul className="divide-y" aria-label={listLabel}>{children}</ul>
          )
        }
      </QueryState>
      {query.hasNextPage ? (
        <div className="flex justify-center p-2">
          <Button variant="ghost" size="xs" onClick={() => void query.fetchNextPage()} disabled={query.isFetchingNextPage}>
            {query.isFetchingNextPage ? <Spinner aria-label={t("Loading")} /> : null}
            {t("Load more")}
          </Button>
        </div>
      ) : null}
    </div>
  )
}
