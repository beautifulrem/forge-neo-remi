/** "Write a prompt" popover using the configured OpenAI-compatible provider. */
import { Loader2, Sparkles } from "@/components/icons"
import { useEffect, useId, useRef, useState } from "react"
import { useTranslation } from "react-i18next"
import { Button } from "@/components/ui/button"
import { Checkbox } from "@/components/ui/checkbox"
import { Label } from "@/components/ui/label"
import { Textarea } from "@/components/ui/textarea"
import { serviceFailureText } from "@/features/errors/error-text"
import { promptToolsApi } from "../api"
import { appendText, type PanelProps } from "./helpers"
import { PanelHeader } from "./panel"

export default function GeneratePanel({ value, setValue, kind, disabled, close }: PanelProps) {
  const { t, i18n } = useTranslation()
  const id = useId()
  const [description, setDescription] = useState("")
  const [buildOn, setBuildOn] = useState(false)
  const [result, setResult] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [failed, setFailed] = useState<{ error: unknown } | null>(null)
  const negative = kind === "negative"
  const request = useRef<AbortController | null>(null)
  useEffect(() => () => request.current?.abort(), [])

  const run = async () => {
    if (!description.trim() || busy) return
    setBusy(true)
    setFailed(null)
    request.current?.abort()
    const controller = new AbortController()
    request.current = controller
    try {
      const written = await promptToolsApi.generate({ description: description.trim(), prompt: buildOn ? value : "", negative }, controller.signal)
      if (!controller.signal.aborted) setResult(written)
    } catch (error) {
      if (!controller.signal.aborted) setFailed({ error })
    } finally {
      if (request.current === controller) request.current = null
      if (!controller.signal.aborted) setBusy(false)
    }
  }

  const applyText = (text: string) => { setValue(text); close() }

  return (
    <div className="flex min-h-0 flex-col">
      <PanelHeader title={negative ? t("Write a negative prompt") : t("Write a prompt")} />
      <form className="flex flex-col gap-2 p-3" onSubmit={(e) => { e.preventDefault(); void run() }}>
        <Label htmlFor={`${id}-description`}>{t("Describe the image")}</Label>
        <Textarea
          id={`${id}-description`} value={description} rows={3} maxLength={4000}
          placeholder={t("in any language, e.g. a girl reading under a cherry tree at dusk")}
          onChange={(e) => setDescription(e.target.value)}
          onKeyDown={(e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) { e.preventDefault(); void run() } }}
        />
        {value.trim() ? (
          <Label className="font-normal text-muted-foreground">
            <Checkbox checked={buildOn} onCheckedChange={(c) => setBuildOn(c === true)} />
            {t("Change the current prompt instead of writing a new one")}
          </Label>
        ) : null}
        <div className="flex items-center gap-2">
          <Button type="submit" size="sm" variant={result !== null ? "secondary" : "default"} disabled={!description.trim() || busy}>
            {busy ? <Loader2 className="animate-spin" aria-hidden /> : <Sparkles aria-hidden />}
            {t("Write")}
          </Button>
          <p className="text-xs text-muted-foreground">{t("Sent to the OpenAI-compatible service set up for translation.")}</p>
        </div>
        {failed ? <p role="alert" className="text-sm text-destructive">{serviceFailureText(failed.error, {}, i18n.language)}</p> : null}
      </form>
      {result !== null ? (
        <div className="flex flex-col gap-2 border-t p-3">
          <Label htmlFor={`${id}-result`}>{t("Written prompt")}</Label>
          <Textarea id={`${id}-result`} value={result} rows={4} onChange={(e) => setResult(e.target.value)} />
          <div className="flex flex-wrap gap-2">
            <Button size="sm" disabled={disabled || !result.trim()} onClick={() => applyText(result.trim())}>{t("Replace the prompt")}</Button>
            <Button size="sm" variant="outline" disabled={disabled || !result.trim()} onClick={() => applyText(appendText(value, result))}>{t("Add to the prompt")}</Button>
          </div>
        </div>
      ) : null}
    </div>
  )
}
