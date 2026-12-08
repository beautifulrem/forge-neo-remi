/** Renderer contexts and hooks: which form/owner a node belongs to, and inherited enablement. */
import { createContext, use, useEffect, useId, useRef } from "react"
import { useTranslation } from "react-i18next"
import { useStore } from "zustand"
import { errorText, fieldErrorText } from "@/features/errors/error-text"
import type { ActionExtra } from "@/api/types"
import { t } from "@/i18n"
import { showToast } from "@/lib/toast"
import { describedBy, hintRef } from "./a11y"
import { runAction, runChangeEffects } from "./actions"
import { evaluate } from "./conditions"
import { type FormState, type FormStore, isModified, type Override } from "./form-store"
import { flushPendingWrites, hasPendingWrites } from "./pending-writes"
import type { Condition, InputNode } from "./schema"

export type FormContextValue = {
  /** Form id: txt2img / img2img / extras / page:<id>. */
  formId: string
  store: FormStore
}

export const FormContext = createContext<FormContextValue | null>(null)
export const OwnerContext = createContext<string>("core")
export const EnabledContext = createContext<boolean>(true)
/** The input's `inactive_if` holds: its value has no effect now (dimmed, still editable). */
export const InactiveContext = createContext<boolean>(false)
/** `undefined`: no provider (seed inputs fall back to the form's last result). */
export const SeedSourceContext = createContext<string | null | undefined>(undefined)
/** The translated title of the nearest titled section or group (fallback accessible name). */
export const ContainerTitleContext = createContext<string | null>(null)

/** "extra_options" → "Extra options" (fallback outside any titled container). */
export function readableName(name: string): string {
  const words = name.replace(/[_-]+/g, " ").trim()
  return words.charAt(0).toUpperCase() + words.slice(1)
}

export function useFallbackName(name: string): string {
  const { t: translate } = useTranslation()
  return use(ContainerTitleContext) || translate(readableName(name))
}

export function useForm(): FormContextValue {
  const ctx = use(FormContext)
  if (!ctx) throw new Error("renderer nodes must be inside <FormProvider>")
  return ctx
}

export const useOwner = () => use(OwnerContext)
export const useInheritedEnabled = () => use(EnabledContext)

export function useFormState<T>(selector: (s: FormState) => T): T {
  return useStore(useForm().store, selector)
}

/** Live result of a condition for the current owner. */
export function useCondition(cond: Condition | null | undefined): boolean {
  const owner = useOwner()
  return useFormState((s) => evaluate(cond, owner, (o, n) => s.values[o]?.[n]))
}

/**
 * Runs an action of the current owner (or `owner`) and applies the patch. A value still on its way
 * (an upload, a layer's last strokes) is written first, so the action sees what the user sees; with
 * none, the request goes at once.
 */
export function useRunAction() {
  const { store, formId } = useForm()
  const owner = useOwner()
  return (action: string, extra?: ActionExtra, target = owner) => {
    const run = () => runAction({ store, tab: formId }, target, action, extra)
    if (!hasPendingWrites(formId)) return run()
    return flushPendingWrites(formId).then(run, (error: unknown) => {
      showToast("error", t("Action failed"), errorText(error))
      return null
    })
  }
}

const CONTINUOUS = new Set(["slider", "number", "text", "color", "json"])
const EMPTY_OVERRIDE: Override = {}

/** A patch override wins over the node's static text; `null` in the patch clears it. */
function displayText(override: Override, key: "label" | "info" | "hint", fallback: string | null | undefined): string {
  if (Object.hasOwn(override, key)) return override[key] ?? ""
  return fallback ?? ""
}

export type ParamBinding<T> = {
  owner: string
  value: T
  defaultValue: unknown
  modified: boolean
  override: Override
  /** Untranslated label, info and hint (tooltip), after patch overrides ("" = none). */
  label: string
  info: string
  hint: string
  /** Server validation message from the last rejected submit, in the UI language. */
  error: string | undefined
  /** Node enablement: inherited × enabled_if × patch override. */
  enabled: boolean
  /** User edit: stores the value, then `on_change`, `on_input` and conflict locks (debounced for continuous kinds). */
  setValue: (value: T) => void
  reset: () => void
}

/** Binds an input node to the form store. */
export function useParam<T = unknown>(node: InputNode): ParamBinding<T> {
  const { store, formId } = useForm()
  const owner = useOwner()
  const inherited = useInheritedEnabled()
  const value = useStore(store, (s) => s.values[owner]?.[node.name]) as T
  const defaultValue = useStore(store, (s) => s.defaults[owner]?.[node.name])
  const modified = useStore(store, (s) => isModified(s, owner, node.name))
  const override = useStore(store, (s) => s.overrides[owner]?.[node.name]) ?? EMPTY_OVERRIDE
  const errors = useStore(store, (s) => s.errors[owner]?.[node.name])
  const { i18n } = useTranslation() // the message follows the UI language
  const conditionEnabled = useCondition(node.enabled_if)
  const enabled = inherited && conditionEnabled && override.enabled !== false

  const timer = useRef<ReturnType<typeof setTimeout>>(undefined)
  const pendingRun = useRef<(() => void) | null>(null)
  useEffect(
    () => () => {
      clearTimeout(timer.current)
      const flush = pendingRun.current
      pendingRun.current = null
      flush?.()
    },
    [],
  )

  const changed = () => {
    clearTimeout(timer.current)
    pendingRun.current = null
    const run = () => {
      pendingRun.current = null
      runChangeEffects({ store, tab: formId }, owner, [node.name])
      // User edits only: pastes and bulk changes go through runChangeEffects alone
      if (node.on_input && node.on_input !== node.on_change) void runAction({ store, tab: formId }, owner, node.on_input)
    }
    if (CONTINUOUS.has(node.type)) {
      pendingRun.current = run
      timer.current = setTimeout(run, 300)
    } else run()
  }

  return {
    owner,
    value,
    defaultValue,
    modified,
    override,
    label: displayText(override, "label", node.label),
    info: displayText(override, "info", node.info),
    hint: displayText(override, "hint", node.hint),
    error: fieldErrorText(errors, i18n.language),
    enabled,
    setValue: (next) => {
      store.getState().setValue(owner, node.name, next)
      changed()
    },
    reset: () => {
      store.getState().reset(owner, [node.name])
      changed()
    },
  }
}

export type FieldParam<T> = {
  id: string
  param: ReturnType<typeof useParam<T>>
  label: string
  fallbackName: string
  disabled: boolean
  describedBy: string | undefined
  describe: (...extra: (string | undefined)[]) => string | undefined
  t: ReturnType<typeof useTranslation>["t"]
}

/** Shared hook for schema inputs: id, param state, translated label, fallback a11y name, and aria-describedby. */
export function useFieldParam<T>(node: InputNode): FieldParam<T> {
  const { t: translate } = useTranslation()
  const id = useId()
  const param = useParam<T>(node)
  const label = translate(param.label)
  const fallbackName = useFallbackName(node.name)
  const disabled = !param.enabled
  const describe = (...extra: (string | undefined)[]) => describedBy(id, param.info, param.error, hintRef(id, param.hint), ...extra)
  return {
    id,
    param,
    label,
    fallbackName,
    disabled,
    describedBy: describe(),
    describe,
    t: translate,
  }
}
