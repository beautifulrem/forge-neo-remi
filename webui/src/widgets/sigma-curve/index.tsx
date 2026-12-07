/** `sigma-curve`: Detail Daemon schedule preview with selectable daemon thumbnails. */
import { useTranslation } from "react-i18next"
import { cn } from "@/lib/utils"
import { useForm, useFormState, useOwner } from "@/ui/hooks"
import type { WidgetProps } from "@/ui/widgets"
import { registerWidgetCatalogs } from "../_lib/i18n"
import { curvePath, type DaemonState, daemonState, makeSchedule, summarize } from "./schedule"

const NS = registerWidgetCatalogs("sigma-curve", import.meta.glob("./locales/*.json", { eager: true, import: "default" }))
const STEPS = 50
type Daemon = { prefix: string; title: string; value: string }

function Curve({ state, on, width, height, detailed, label }: { state: DaemonState; on: boolean; width: number; height: number; detailed: boolean; label: string }) {
  const values = makeSchedule(STEPS, state)
  const { mean, mid } = summarize(values, state)
  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      role={label ? "img" : undefined}
      aria-label={label || undefined}
      aria-hidden={label ? undefined : true}
      className={cn("block h-full w-full overflow-visible", !on || !state.active ? "text-muted-foreground" : mean >= 0 ? "text-success" : "text-destructive")}
      preserveAspectRatio="none"
    >
      {detailed ? (
        <g className="text-muted-foreground" stroke="currentColor" strokeWidth={0.6} strokeDasharray="2 2" opacity={0.6}>
          <line x1={0} x2={width} y1={height / 2} y2={height / 2} vectorEffect="non-scaling-stroke" />
          <line x1={mid * width} x2={mid * width} y1={0} y2={height} vectorEffect="non-scaling-stroke" />
        </g>
      ) : (
        <line x1={0} x2={width} y1={height / 2} y2={height / 2} stroke="currentColor" strokeWidth={0.5} opacity={0.3} vectorEffect="non-scaling-stroke" />
      )}
      <path d={curvePath(values, width, height)} fill="none" stroke="currentColor" strokeWidth={detailed ? 2 : 1.5} strokeDasharray={state.hires ? "4 3" : undefined} strokeLinejoin="round" opacity={0.1 + (1 - state.fade) * 0.7} vectorEffect="non-scaling-stroke" />
    </svg>
  )
}

export default function SigmaCurve({ props, id, disabled }: WidgetProps<null, { daemons?: Daemon[]; tab?: string; enable?: string }>) {
  const { t: tw } = useTranslation(NS)
  const { store } = useForm()
  const owner = useOwner()
  const daemons = props.daemons ?? []
  const values = useFormState((s) => s.values[owner])
  const selectedValue = props.tab ? String(values?.[props.tab] ?? daemons[0]?.value ?? "") : (daemons[0]?.value ?? "")
  const on = props.enable ? values?.[props.enable] !== false : true
  const selected = daemons.find((d) => d.value === selectedValue) ?? daemons[0]
  if (!selected) return null

  const describe = (d: Daemon, state: DaemonState) =>
    tw("Daemon {{name}}: {{status}}, amount {{amount}}, peak {{peak}}", {
      name: d.title,
      status: state.active ? tw("active") : tw("inactive"),
      amount: state.amount,
      peak: summarize(makeSchedule(STEPS, state), state).peak.toFixed(2),
    })
  const selectedState = daemonState(values, selected.prefix)

  return (
    <div id={id} className="flex flex-col gap-2 sm:flex-row sm:items-stretch">
      <figure className="relative m-0 h-28 min-w-0 flex-1 rounded-lg bg-muted/50 px-2 py-2">
        <Curve state={selectedState} on={on} width={200} height={100} detailed label={describe(selected, selectedState)} />
        <figcaption className="pointer-events-none absolute top-1 left-2 text-xs font-medium text-muted-foreground tabular-nums">
          {selected.title}{selectedState.mode !== "both" ? ` · ${tw(selectedState.mode)}` : ""}
        </figcaption>
        <span className="pointer-events-none absolute top-1 right-2 text-[0.625rem] text-muted-foreground">1</span>
        <span className="pointer-events-none absolute right-2 bottom-1 text-[0.625rem] text-muted-foreground">−1</span>
      </figure>
      {daemons.length > 1 ? (
        <div role="group" aria-label={tw("Daemons")} className="grid grid-cols-5 gap-1 sm:w-48 sm:grid-cols-3">
          {daemons.map((d) => {
            const state = daemonState(values, d.prefix)
            const current = d.value === selected.value
            const desc = describe(d, state)
            return (
              <button
                key={d.value}
                type="button"
                disabled={disabled || !props.tab}
                aria-pressed={current}
                aria-label={desc}
                title={desc}
                onClick={() => props.tab && store.getState().setValues(owner, { [props.tab]: d.value })}
                className={cn("relative flex h-12 flex-col rounded-md bg-muted/50 px-1 pt-0.5 pb-1 text-left outline-none focus-visible:ring-3 focus-visible:ring-focus-ring", current ? "ring-1 ring-primary/70" : "hover:bg-accent")}
              >
                <span title={state.mode !== "both" ? `${d.title} ${tw(state.mode)}` : undefined} className="truncate text-[0.625rem] leading-none font-semibold text-muted-foreground">
                  {d.title}{state.mode !== "both" ? ` ${tw(state.mode)}` : ""}
                </span>
                <span className="min-h-0 flex-1"><Curve state={state} on={on} width={100} height={60} detailed={false} label="" /></span>
              </button>
            )
          })}
        </div>
      ) : null}
    </div>
  )
}
