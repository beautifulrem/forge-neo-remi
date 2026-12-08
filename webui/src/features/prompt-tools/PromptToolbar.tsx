/** Prompt tools bar under a prompt editor: tag view, tidy, quick tags, history, favorites, translate, AI write. */
import { useQueryClient } from "@tanstack/react-query"
import { BrushCleaning, History, KeyRound, Languages, LayoutGrid, Sparkles, Star, Tags } from "@/components/icons"
import { type ReactNode, useEffect, useId, useRef, useState } from "react"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"
import { formatShortcut } from "@/app/commands"
import { LazyBoundary } from "@/components/LazyBoundary"
import { usePopupTooltip } from "@/components/popup-tooltip"
import { TooltipButton } from "@/components/TooltipButton"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuSeparator, DropdownMenuTrigger } from "@/components/ui/dropdown-menu"
import { Input } from "@/components/ui/input"
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover"
import { Spinner } from "@/components/ui/spinner"
import { PRESSED_TINT_CLASS } from "@/components/ui/toggle"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { failureText, serviceFailureText } from "@/features/errors/error-text"
import type { PromptDecoratorProps } from "@/features/prompt-editor/PromptDecorators"
import { retryableLazy } from "@/lib/retryable-lazy"
import { cn } from "@/lib/utils"
import { type PromptToolsConfig, promptToolsApi, toolKeys } from "./api"
import { parsePrompt, tidyPrompt } from "./chips/parse"
import type { PanelProps } from "./panels/helpers"
import { translatePromptToEnglish, translateTags } from "./translate"
import { type PromptView, usePromptViews } from "./view-store"

const GroupsPanel = retryableLazy(() => import("./panels/GroupsPanel"))
const HistoryPanel = retryableLazy(() => import("./panels/HistoryPanel"))
const FavoritesPanel = retryableLazy(() => import("./panels/FavoritesPanel"))
const GeneratePanel = retryableLazy(() => import("./panels/GeneratePanel"))

export type PromptToolbarProps = PromptDecoratorProps & { config: PromptToolsConfig; viewKey: string; view: PromptView }

const NETWORK_PROVIDERS = new Set(["libretranslate", "openai", "deepl"])
const PROVIDER_NAMES: Record<string, string> = { libretranslate: "LibreTranslate", openai: "OpenAI-compatible API", deepl: "DeepL" }
const LANGUAGE_NAMES: Record<string, string> = { zh_CN: "Simplified Chinese", zh_TW: "Traditional Chinese", ja: "Japanese", ko: "Korean", ru: "Russian", de: "German", fr: "French", es: "Spanish" }

function TranslationKeyDialog({ open, onOpenChange, configured }: { open: boolean; onOpenChange: (open: boolean) => void; configured: boolean }) {
  const { t } = useTranslation()
  const client = useQueryClient()
  const inputId = useId()
  const hintId = useId()
  const [key, setKey] = useState("")
  const [busy, setBusy] = useState(false)

  const save = async (value: string) => {
    setBusy(true)
    try {
      const { configured: stored } = await promptToolsApi.setTranslationKey(value)
      await client.invalidateQueries({ queryKey: toolKeys.config })
      toast.success(stored ? t("API key saved") : t("API key removed"))
      setKey("")
      onOpenChange(false)
    } catch (err) {
      toast.error(t("Could not save the API key"), { description: failureText(err) })
    } finally {
      setBusy(false)
    }
  }

  return (
    <Dialog open={open} onOpenChange={(next) => { if (!next) setKey(""); onOpenChange(next) }}>
      <DialogContent className="sm:max-w-md">
        <form className="contents" onSubmit={(e) => { e.preventDefault(); if (key.trim()) void save(key) }}>
          <DialogHeader>
            <DialogTitle>{t("Translation API key")}</DialogTitle>
            <DialogDescription>{t("Stored on the server, apart from the settings. It is never shown again; enter a new one to replace it.")}</DialogDescription>
          </DialogHeader>
          <div className="flex flex-col gap-1.5">
            <label htmlFor={inputId} className="text-sm font-medium">{t("API key")}</label>
            <Input id={inputId} type="password" autoComplete="off" spellCheck={false} value={key} placeholder={configured ? t("A key is set") : t("Paste the key")} aria-describedby={hintId} onChange={(e) => setKey(e.target.value)} />
            <p id={hintId} className="text-xs text-muted-foreground">{configured ? t("A key is set.") : t("No key is set.")}</p>
          </div>
          <DialogFooter>
            {configured ? (
              <Button type="button" variant="ghost" className="mr-auto text-destructive hover:bg-destructive/10 hover:text-destructive dark:hover:bg-destructive/20" disabled={busy} onClick={() => void save("")}>
                {t("Remove the key")}
              </Button>
            ) : null}
            <Button type="button" variant="outline" disabled={busy} onClick={() => onOpenChange(false)}>{t("Cancel")}</Button>
            <Button type="submit" disabled={busy || !key.trim()}>{t("Save")}</Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}

function PanelTool({ label, icon, disabled, wide, children }: { label: string; icon: ReactNode; disabled?: boolean; wide?: boolean; children: (close: () => void) => ReactNode }) {
  const { t } = useTranslation()
  const tip = usePopupTooltip()
  return (
    <Popover open={tip.popupOpen} onOpenChange={tip.onPopupOpenChange}>
      <Tooltip {...tip.tooltip}>
        <TooltipTrigger render={<PopoverTrigger render={<Button variant="ghost" size="icon-xs" aria-label={label} disabled={disabled} className="text-muted-foreground" {...tip.trigger} />} />}>
          {icon}
        </TooltipTrigger>
        <TooltipContent>{label}</TooltipContent>
      </Tooltip>
      <PopoverContent align="start" aria-label={label} className={cn("max-h-[min(36rem,70dvh,var(--available-height))] w-[min(28rem,calc(100vw-1rem))] gap-0 overflow-hidden p-0", wide && "w-[min(36rem,calc(100vw-1rem))]")}>
        {tip.popupOpen ? (
          <LazyBoundary
            resetKey={tip.popupOpen}
            fallback={<div className="flex h-40 items-center justify-center"><Spinner /></div>}
            errorMessage={t("The dialog could not be shown")}
            onError={() => tip.onPopupOpenChange(false)}
          >
            {children(() => tip.onPopupOpenChange(false))}
          </LazyBoundary>
        ) : null}
      </PopoverContent>
    </Popover>
  )
}

function TranslateTool({ value, setValue, disabled, config, viewKey }: PromptToolbarProps) {
  const { t } = useTranslation()
  const [busy, setBusy] = useState(false)
  const setView = usePromptViews((s) => s.setView)
  const tip = usePopupTooltip()
  const [keyDialog, setKeyDialog] = useState(false)
  const { language, translation_provider: provider, translation, translation_key } = config.tools
  const usable = Boolean(translation)
  const network = NETWORK_PROVIDERS.has(provider)
  const latest = useRef(value)
  useEffect(() => { latest.current = value })

  const run = async (action: () => Promise<void>) => {
    setBusy(true)
    try {
      await action()
    } catch (err) {
      toast.error(t("Translation failed"), { description: serviceFailureText(err) })
    } finally {
      setBusy(false)
    }
  }

  const toEnglish = () =>
    run(async () => {
      const result = await translatePromptToEnglish(value)
      if (latest.current !== value) return void toast.info(t("Translation not applied: the prompt changed meanwhile."))
      if (result.translated === 0) return void toast.info(t("Nothing to translate: every tag is already in English, or no translation was found."))
      setValue(result.text)
      toast.success(t("Translated {{count}} tags into English", { count: result.translated }), { description: t("Undo with {{keys}} in the editor.", { keys: formatShortcut("Mod+Z") }) })
    })

  const showTranslations = () =>
    run(async () => {
      const tags = parsePrompt(value).chips.filter((c) => c.kind === "tag" && !c.disabled).map((c) => c.text)
      const found = await translateTags(tags, language)
      setView(viewKey, "chips")
      if (found === 0) toast.info(t("No new translations: the tag view already shows what is known."))
    })

  return (
    <>
      <DropdownMenu open={tip.popupOpen} onOpenChange={tip.onPopupOpenChange}>
        <Tooltip {...tip.tooltip}>
          <TooltipTrigger render={<DropdownMenuTrigger render={<Button variant="ghost" size="icon-xs" aria-label={t("Translate")} disabled={disabled || busy} className="text-muted-foreground" {...tip.trigger} />} />}>
            {busy ? <Spinner /> : <Languages />}
          </TooltipTrigger>
          <TooltipContent>{t("Translate")}</TooltipContent>
        </Tooltip>
        <DropdownMenuContent align="start" className="w-64">
          {usable ? null : <p className="px-2 py-1.5 text-xs text-muted-foreground">{t("{{provider}} needs more settings: an API key, or the service URL and model in Settings.", { provider: t(PROVIDER_NAMES[provider] ?? provider) })}</p>}
          <DropdownMenuItem disabled={!usable} onClick={() => void toEnglish()}>{t("Write the prompt in English")}</DropdownMenuItem>
          {network ? (
            <>
              <DropdownMenuItem disabled={!usable} onClick={() => void showTranslations()}>{t("Show the tags in {{language}}", { language: t(LANGUAGE_NAMES[language] ?? language) })}</DropdownMenuItem>
              <DropdownMenuSeparator />
              <DropdownMenuItem onClick={() => setKeyDialog(true)}>
                <KeyRound />
                {translation_key ? t("Change the API key…") : t("Set the API key…")}
              </DropdownMenuItem>
            </>
          ) : null}
        </DropdownMenuContent>
      </DropdownMenu>
      {keyDialog ? <TranslationKeyDialog open={keyDialog} onOpenChange={setKeyDialog} configured={translation_key} /> : null}
    </>
  )
}

export default function PromptToolbar(props: PromptToolbarProps) {
  const { t } = useTranslation()
  const setView = usePromptViews((s) => s.setView)
  const { config, view, viewKey } = props
  const chips = view === "chips"
  const panel = (close: () => void): PanelProps => ({ value: props.value, setValue: props.setValue, kind: props.kind, label: props.label, disabled: props.disabled, config, close })

  return (
    <div role="group" aria-label={t("Prompt tools")} className="-mt-0.5 flex min-h-6 flex-wrap items-center gap-0.5">
      <TooltipButton size="icon-xs" label={t("Show as tags")} pressed={chips} onClick={() => setView(viewKey, chips ? "text" : "chips")} className={cn("text-muted-foreground", PRESSED_TINT_CLASS)}>
        <Tags />
      </TooltipButton>
      <TooltipButton
        size="icon-xs"
        label={t("Tidy up the separators")}
        disabled={props.disabled || !props.value.trim()}
        className="text-muted-foreground"
        onClick={() => {
          const tidy = tidyPrompt(props.value)
          if (tidy === props.value) return void toast.info(t("The prompt is already tidy."))
          props.setValue(tidy)
          toast.success(t("Separators tidied up"), { description: t("Undo with {{keys}} in the editor.", { keys: formatShortcut("Mod+Z") }) })
        }}
      >
        <BrushCleaning />
      </TooltipButton>
      {config.tools.groups ? <PanelTool label={t("Quick tags")} icon={<LayoutGrid />} disabled={props.disabled} wide>{(close) => <GroupsPanel {...panel(close)} />}</PanelTool> : null}
      {config.tools.history ? <PanelTool label={t("Prompt history")} icon={<History />}>{(close) => <HistoryPanel {...panel(close)} />}</PanelTool> : null}
      <PanelTool label={t("Favorites")} icon={<Star />}>{(close) => <FavoritesPanel {...panel(close)} />}</PanelTool>
      {config.tools.translation || NETWORK_PROVIDERS.has(config.tools.translation_provider) ? <TranslateTool {...props} /> : null}
      {config.tools.generate ? (
        <PanelTool label={props.kind === "negative" ? t("Write a negative prompt") : t("Write a prompt")} icon={<Sparkles />} disabled={props.disabled}>
          {(close) => <GeneratePanel {...panel(close)} />}
        </PanelTool>
      ) : null}
    </div>
  )
}
