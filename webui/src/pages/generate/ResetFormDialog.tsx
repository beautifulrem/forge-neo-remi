/** Confirms "Reset all parameters" when it would discard prompt text, source images or a kept appearance, language or pane size (see `requestReset`). */
import { useTranslation } from "react-i18next"
import { ConfirmDialog } from "@/components/ConfirmDialog"
import { resetAll, useResetRequest } from "./reset-request"

export function ResetFormDialog() {
  const { t } = useTranslation()
  const tab = useResetRequest((s) => s.tab)
  const close = () => useResetRequest.setState({ tab: null })
  return (
    <ConfirmDialog
      open={tab !== null}
      onOpenChange={(open) => !open && close()}
      title={t("Reset all parameters?")}
      description={t("Every parameter returns to its default, including the prompts and the source images. The appearance (theme, density, accent), language and pane sizes this browser keeps are reset too.")}
      confirmLabel={t("Reset")}
      destructive
      onConfirm={() => {
        if (tab) resetAll(tab)
        close()
      }}
    />
  )
}
