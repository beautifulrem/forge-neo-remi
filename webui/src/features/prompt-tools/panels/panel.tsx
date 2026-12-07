/** Shared pieces of the prompt tools panels. */
import type { ReactNode } from "react"
import { useTranslation } from "react-i18next"
import { SearchInput } from "@/components/SearchInput"
import { Button } from "@/components/ui/button"

export function PanelAction({ label, onClick, children, disabled }: { label: string; onClick: () => void; children: ReactNode; disabled?: boolean }) {
  return (
    <Button variant="ghost" size="icon-xs" aria-label={label} title={label} onClick={onClick} disabled={disabled}>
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
  return (
    <SearchInput
      value={value}
      onValueChange={onChange}
      placeholder={placeholder}
      aria-label={placeholder}
      clearLabel={t("Clear the search")}
      wrapperClassName={className}
      className="h-8 text-base md:text-sm"
    />
  )
}
