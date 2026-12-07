import * as React from "react"
import { Dialog as DialogPrimitive } from "@base-ui/react/dialog"
import { cn } from "cn"
import { useTranslation } from "react-i18next"
import { X } from "@/components/icons"
import { Button } from "@/components/ui/button"
import { isFullModal, ModalRootContext, renderModalPopup } from "@/components/ui/modal-inert"
import { MODAL_CENTER_CLASS, MODAL_FOOTER_CLASS, MODAL_OVERLAY_CLASS } from "./popup-styles"

export function Dialog(props: DialogPrimitive.Root.Props) {
  return (
    <ModalRootContext value={isFullModal(props.modal)}>
      <DialogPrimitive.Root data-slot="dialog" {...props} />
    </ModalRootContext>
  )
}

export function DialogContent({ className, children, showCloseButton = true, ...props }: Omit<DialogPrimitive.Popup.Props, "render"> & { showCloseButton?: boolean }) {
  const { t } = useTranslation()
  return (
    <DialogPrimitive.Portal data-slot="dialog-portal">
      <DialogPrimitive.Backdrop data-slot="dialog-overlay" className={MODAL_OVERLAY_CLASS} />
      {/* the page behind is inert while it is open (modal-inert.tsx) */}
      <DialogPrimitive.Popup data-slot="dialog-content" render={renderModalPopup} className={cn(MODAL_CENTER_CLASS, "max-w-[calc(100%-2rem)] text-sm sm:max-w-sm", className)} {...props}>
        {children}
        {showCloseButton && (
          <DialogPrimitive.Close data-slot="dialog-close" render={<Button variant="ghost" className="absolute top-2 right-2" size="icon-sm" />}>
            <X />
            <span className="sr-only">{t("Close")}</span>
          </DialogPrimitive.Close>
        )}
      </DialogPrimitive.Popup>
    </DialogPrimitive.Portal>
  )
}

export const DialogHeader = ({ className, ...props }: React.ComponentProps<"div">) => (
  <div data-slot="dialog-header" className={cn("flex flex-col gap-2", className)} {...props} />
)

export const DialogFooter = ({ className, ...props }: React.ComponentProps<"div">) => (
  <div data-slot="dialog-footer" className={cn(MODAL_FOOTER_CLASS, className)} {...props} />
)

export const DialogTitle = ({ className, ...props }: DialogPrimitive.Title.Props) => (
  <DialogPrimitive.Title data-slot="dialog-title" className={cn("cn-font-heading text-[0.9375rem] leading-none font-medium", className)} {...props} />
)

export const DialogDescription = ({ className, ...props }: DialogPrimitive.Description.Props) => (
  <DialogPrimitive.Description
    data-slot="dialog-description"
    className={cn("text-sm text-muted-foreground *:[a]:underline *:[a]:underline-offset-3 *:[a]:hover:text-foreground", className)}
    {...props}
  />
)
