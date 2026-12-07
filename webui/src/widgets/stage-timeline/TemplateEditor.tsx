/** Stage template editor dialog: combine base presets, save panel, rename, or delete custom templates. */
import { useState } from "react"
import { useTranslation } from "react-i18next"
import type { ActionExtra } from "@/api/types"
import { Button } from "@/components/ui/button"
import { Checkbox } from "@/components/ui/checkbox"
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Input } from "@/components/ui/input"
import { NumberField } from "@/components/ui/number-field"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { useRunAction } from "@/ui/hooks"
import { fmt, type StageKind, stageWindow } from "../_anima/schedule"
import { type Curve, factorAt, kindOf, resolve, type Stage, type Template } from "./model"
import { Timeline } from "./Timeline"

const NS = "widget:stage-timeline"
const args = (extra: Record<string, unknown>) => extra as unknown as ActionExtra

type Props = {
  open: boolean
  onOpenChange: (open: boolean) => void
  panel: string
  templateName: string
  templates: Record<string, Template>
  builder: readonly { value: string; label: string; stage: string; mode: string }[]
  shift: number
  stages: readonly Stage[]
  curves: readonly Curve[]
}

export function TemplateEditor(props: Props) {
  const { t: tw } = useTranslation(NS)
  return (
    <Dialog open={props.open} onOpenChange={props.onOpenChange}>
      <DialogContent className="sm:max-w-2xl">
        <DialogHeader>
          <DialogTitle>{tw("Stage templates")}</DialogTitle>
          <DialogDescription>{tw("Templates are shared by the base and Hires. fix panels and saved in the extension's data folder.")}</DialogDescription>
        </DialogHeader>
        <Tabs defaultValue="combine">
          <TabsList>
            <TabsTrigger value="combine">{tw("Combine presets")}</TabsTrigger>
            <TabsTrigger value="manage">{tw("Manage templates")}</TabsTrigger>
          </TabsList>
          <TabsContent value="combine"><Combine {...props} /></TabsContent>
          <TabsContent value="manage"><Manage {...props} /></TabsContent>
        </Tabs>
      </DialogContent>
    </Dialog>
  )
}

function Combine(props: Props) {
  const { t: tw } = useTranslation(NS)
  const run = useRunAction()
  const current = props.templates[props.templateName]
  const initial = props.builder.filter((p) => current?.parts.some((part) => part.stage === p.stage && part.mode === p.mode)).map((p) => p.value)
  const [selected, setSelected] = useState<string[]>(initial.length ? initial : props.builder.slice(2, 3).map((p) => p.value))
  const [name, setName] = useState(current && !current.builtin ? props.templateName : "")
  const [shift, setShift] = useState(props.shift)
  const [busy, setBusy] = useState(false)

  const chosen = props.builder.filter((p) => selected.includes(p.value))
  const conflict = chosen.find((p) => chosen.some((o) => o.stage === p.stage && o.mode !== p.mode))
  const template: Template = { label: name, builtin: false, auto: true, stage: chosen.find((p) => p.mode === "allow")?.stage ?? chosen[0]?.stage ?? "", curve: null, parts: chosen.map((p) => ({ stage: p.stage, mode: p.mode, curve: "", strength: 1 })) }
  const resolved = resolve({ auto: true, start: 0, end: 1, peak: 0.5, strength: 1, curve: "" }, template, shift, props.stages, props.curves)
  const stageLabel = (kind: StageKind) => tw(props.stages.find((s) => s.kind === kind)?.label ?? kind)
  const stageName = (stage: string) => tw(props.stages.find((s) => s.value === stage)?.label ?? stage)

  return (
    <div className="flex flex-col gap-3 pt-2">
      <fieldset className="grid gap-1.5 sm:grid-cols-2">
        <legend className="mb-1 text-xs text-muted-foreground">{tw("Base presets")}</legend>
        {props.builder.map((p) => (
          <label key={p.value} className="flex items-center gap-2 text-sm">
            <Checkbox checked={selected.includes(p.value)} onCheckedChange={(c) => setSelected((l) => (c ? [...l, p.value] : l.filter((i) => i !== p.value)))} />
            {tw(p.label)}
          </label>
        ))}
      </fieldset>
      <div className="flex flex-wrap items-end gap-3">
        <label className="flex flex-col gap-1 text-xs text-muted-foreground">
          {tw("Preview Shift")}
          <NumberField aria-label={tw("Preview Shift")} size="sm" steppers={false} className="w-20" value={shift} min={1} max={24} step={0.5} onValueCommitted={(n) => n !== null && setShift(n)} />
        </label>
      </div>
      <Timeline
        shift={shift}
        stageLabels={{ composition: stageLabel("composition"), character: stageLabel("character"), style: stageLabel("style") }}
        factor={(x) => factorAt(resolved, x, props.curves)}
        bans={resolved.parts.filter((p) => p.mode === "ban").map((p) => p.window)}
        window={resolved.window}
        editable={false}
        tick={fmt}
        summary={tw("Preview of the combined template at Shift {{shift}}", { shift: fmt(shift) })}
      />
      <ul className="text-xs text-muted-foreground">
        {chosen.map((p) => {
          const w = stageWindow(kindOf(p.stage, props.stages), shift)
          return <li key={p.value}>{tw("{{stage}}: {{action}}", { stage: stageName(p.stage), action: p.mode === "ban" ? tw("Block") : tw("Apply") })} · {fmt(w.start)}–{fmt(w.end)}</li>
        })}
      </ul>
      {conflict ? <p role="alert" className="text-xs text-destructive">{tw("{{stage}} cannot be both applied and blocked.", { stage: stageName(conflict.stage) })}</p> : null}
      <div className="flex flex-wrap items-end gap-2">
        <label className="flex min-w-48 flex-1 flex-col gap-1 text-xs text-muted-foreground">
          {tw("Template name")}
          <Input value={name} onChange={(e) => setName(e.target.value)} />
        </label>
        <Button disabled={busy || !name.trim() || !chosen.length || Boolean(conflict)} onClick={async () => { setBusy(true); await run("template_combo", args({ name: name.trim(), presets: selected })); setBusy(false) }}>
          {tw("Save combo template")}
        </Button>
      </div>
    </div>
  )
}

function Manage(props: Props) {
  const { t: tw } = useTranslation(NS)
  const run = useRunAction()
  const custom = Object.entries(props.templates).filter(([, t]) => !t.builtin).map(([name]) => name)
  const [chosen, setChosen] = useState("")
  const target = custom.includes(chosen) ? chosen : (custom.includes(props.templateName) ? props.templateName : custom[0]) ?? ""
  const [renameTo, setRenameTo] = useState("")
  const [saveName, setSaveName] = useState("")
  const [auto, setAuto] = useState(true)
  const [busy, setBusy] = useState(false)

  const act = async (action: string, extra: Record<string, unknown>, after?: () => void) => {
    setBusy(true)
    const res = await run(action, args(extra))
    setBusy(false)
    if (res?.toast?.level === "success") after?.()
  }

  return (
    <div className="flex flex-col gap-4 pt-2">
      <section className="flex flex-col gap-2">
        <h3 className="text-sm font-medium">{tw("Save this panel as a template")}</h3>
        <div className="flex flex-wrap items-end gap-2">
          <label className="flex min-w-48 flex-1 flex-col gap-1 text-xs text-muted-foreground">
            {tw("New template name")}
            <Input value={saveName} onChange={(e) => setSaveName(e.target.value)} />
          </label>
          <label className="flex items-center gap-2 text-sm">
            <Checkbox checked={auto} onCheckedChange={(c) => setAuto(Boolean(c))} />
            {tw("Save as auto-timing template")}
          </label>
          <Button disabled={busy || !saveName.trim()} onClick={() => void act("template_save", { name: saveName.trim(), auto, panel: props.panel }, () => setSaveName(""))}>
            {tw("Save template")}
          </Button>
        </div>
      </section>
      <section className="flex flex-col gap-2">
        <h3 className="text-sm font-medium">{tw("Custom templates")}</h3>
        {custom.length ? (
          <div className="flex flex-wrap items-end gap-2">
            <label className="flex flex-col gap-1 text-xs text-muted-foreground">
              {tw("Existing template")}
              <select className="h-8 min-w-40 rounded-sm border border-transparent bg-field px-2 pr-7 text-sm text-foreground outline-none hover:bg-field-hover focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-focus-ring" value={target} onChange={(e) => setChosen(e.target.value)}>
                {custom.map((n) => <option key={n} value={n}>{n}</option>)}
              </select>
            </label>
            <label className="flex min-w-40 flex-1 flex-col gap-1 text-xs text-muted-foreground">
              {tw("Rename to")}
              <Input value={renameTo} onChange={(e) => setRenameTo(e.target.value)} />
            </label>
            <Button variant="outline" disabled={busy || !renameTo.trim()} onClick={() => void act("template_rename", { old: target, new: renameTo.trim() }, () => setRenameTo(""))}>{tw("Rename template")}</Button>
            <Button variant="destructive" disabled={busy} onClick={() => void act("template_delete", { name: target })}>{tw("Delete template")}</Button>
          </div>
        ) : (
          <p className="text-xs text-muted-foreground">{tw("No custom templates yet: built-in templates cannot be renamed or deleted.")}</p>
        )}
      </section>
    </div>
  )
}
