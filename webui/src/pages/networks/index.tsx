/**
 * Networks: the full-screen network browser. Prompt cards go into the chosen
 * generation form (txt2img / img2img, positive or negative prompt), which
 * keeps them for when its page opens; checkpoint and module cards switch the
 * model at once.
 */
import { useTranslation } from "react-i18next"
import { HeaderSlot } from "@/app/header-slot"
import { routeHref } from "@/app/router"
import { Button } from "@/components/ui/button"
import { useMediaQuery } from "@/lib/use-media-query"
import { NetworkBrowser } from "@/features/networks/NetworkBrowser"
import { useNetworksUi } from "@/features/networks/store"
import { FormTargetSwitch, PromptTargetSwitch } from "@/features/networks/TargetSwitch"

/**
 * Where a prompt card goes: the form, the prompt, and a link to that form. On a phone's row of its
 * own the label is read out only and the two switches share the row's width.
 */
export function InsertTargets({ phone = false }: { phone?: boolean }) {
  const { t } = useTranslation()
  const form = useNetworksUi((s) => s.pageForm)
  const fit = phone ? "min-w-0 flex-1" : "shrink-0"
  return (
    <>
      <span className={phone ? "sr-only" : "shrink-0 text-xs text-muted-foreground"}>{t("Insert into")}</span>
      <FormTargetSwitch className={fit} />
      <PromptTargetSwitch className={fit} />
      <Button variant="ghost" size="sm" render={<a href={routeHref({ name: "generate", tab: form })} />} nativeButton={false} className="hidden shrink-0 text-muted-foreground sm:inline-flex">
        {t("Open {{form}}", { form: t(form) })}
      </Button>
    </>
  )
}

export default function NetworksPage() {
  const { t } = useTranslation()
  const form = useNetworksUi((s) => s.pageForm)
  const headerTargets = useMediaQuery("(min-width: 96rem)")
  return (
    <>
      {/* in the header from 2xl only; below it nothing goes there, so the header draws no hairline
          before its Networks button beside an empty slot */}
      {headerTargets ? (
        <HeaderSlot>
          <div className="hidden items-center gap-2 2xl:flex" role="group" aria-label={t("Insert into")}>
            <InsertTargets />
          </div>
        </HeaderSlot>
      ) : null}
      <div className="flex h-full min-h-0 flex-col">
        {/* Below 2xl the header (model bar, quick settings) has no room: the targets end the kinds row, and on
            a phone, where the kinds are a full-width select, they get a row of their own. */}
        <div className="flex items-center gap-2 overflow-x-auto border-b px-3 py-1.5 md:hidden" role="group" aria-label={t("Insert into")}>
          <InsertTargets phone />
        </div>
        <NetworkBrowser
          surface="page"
          form={form}
          toastOnApply
          tabsEnd={
            <div className="hidden shrink-0 items-center gap-2 md:flex 2xl:hidden" role="group" aria-label={t("Insert into")}>
              <InsertTargets />
            </div>
          }
          className="min-h-0 flex-1"
        />
      </div>
    </>
  )
}
