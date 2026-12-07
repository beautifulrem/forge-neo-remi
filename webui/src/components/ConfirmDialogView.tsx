/** The dialog of `ConfirmDialog` (its own chunk: the alert dialog code loads when one first opens). */
import { Loader2 } from "@/components/icons"
import type { ComponentProps, ReactNode, Ref } from "react"
import { useTranslation } from "react-i18next"
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog"

export type ConfirmDialogProps = {
  open: boolean
  onOpenChange: (open: boolean) => void
  title: ReactNode
  description?: ReactNode
  /** Optional extra body between the description and footer (e.g. a checkbox). */
  children?: ReactNode
  /** The confirming button's label. */
  confirmLabel: ReactNode
  onConfirm: () => void
  /** A confirming button styled as destructive (clearing, deleting, resetting). */
  destructive?: boolean
  /** Disables the confirming button (e.g. while a request runs or target is missing). */
  disabled?: boolean
  /** Shows a spinner on the confirming button and disables it while running. */
  pending?: boolean
  initialFocus?: ComponentProps<typeof AlertDialogContent>["initialFocus"]
  cancelRef?: Ref<HTMLButtonElement>
}

export function ConfirmDialogView({
  open,
  onOpenChange,
  title,
  description,
  children,
  confirmLabel,
  onConfirm,
  destructive = false,
  disabled = false,
  pending = false,
  initialFocus,
  cancelRef,
}: ConfirmDialogProps) {
  const { t } = useTranslation()
  return (
    <AlertDialog open={open} onOpenChange={onOpenChange}>
      <AlertDialogContent initialFocus={initialFocus}>
        <AlertDialogHeader>
          <AlertDialogTitle>{title}</AlertDialogTitle>
          {description ? <AlertDialogDescription>{description}</AlertDialogDescription> : null}
        </AlertDialogHeader>
        {children}
        <AlertDialogFooter>
          <AlertDialogCancel ref={cancelRef}>{t("Cancel")}</AlertDialogCancel>
          <AlertDialogAction variant={destructive ? "destructive" : "default"} disabled={disabled || pending} onClick={onConfirm}>
            {pending ? <Loader2 className="animate-spin" aria-hidden /> : null}
            {confirmLabel}
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  )
}
