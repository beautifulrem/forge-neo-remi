/**
 * API models for /api/v2. Server models come from the generated OpenAPI schema
 * (`gen/schema.d.ts`, `pnpm gen:api`); only free-form JSON dicts (schemas, param
 * values, action patches) and client-defaulted request fields are refined here.
 */
import type { Message } from "@/ui/messages"
import type { AdviceItem, ChoiceOption, ModelCapabilitySummary, PageSchema, SettingsSchema, TabSchema } from "@/ui/schema"
import type { components, paths } from "./gen/schema"

export type { PageSchema, SettingsSchema, TabSchema }

type S = components["schemas"]
type Defaulted<T, K extends keyof T> = Omit<T, K> & Partial<Pick<T, K>>
type GetQuery<P extends keyof paths> = NonNullable<paths[P] extends { get: { parameters: { query?: infer Q } } } ? Q : never>
type WithCoreScripts<T> = Omit<T, "core" | "scripts"> & { core: ParamValues; scripts: Record<string, ParamValues> }

export type PageInfo = S["PageInfo"]
export type LocaleInfo = S["LocaleInfo"]
export type QueueStatus = S["QueueStatus"]
export type AuthStatus = S["AuthStatus"]
export type Bootstrap = S["Bootstrap"]
export type Models = S["Models"]
export type PromptStyle = S["PromptStyle"]
export type TokenCountRequest = Defaulted<S["TokenCountRequest"], "steps" | "styles" | "negative">
export type TokenCount = S["TokenCount"]
export type FormTab = S["Job"]["tab"]
export type ParamValues = Record<string, unknown>

export type JobRequest = Defaulted<WithCoreScripts<S["JobRequest"]>, "priority" | "repeat" | "forever">
export type JobStatus = S["Job"]["status"]
export type JobOutput = S["JobOutput"]
export type Job = S["Job"]
export type JobDetail = S["JobDetail"]
export type Page<T> = { items: T[]; next_cursor?: string | null; total?: number | null }
export type JobsQuery = GetQuery<"/api/v2/jobs">

export type ImportSource = S["ImportSourceInfo"]["id"]
export type ImportReport = S["ImportReport"]
export type ImportItem = S["ImportItem"]
export type JobNote = S["Note"]

export type GalleryItem = S["GalleryItem"]
export type GalleryCategory = GalleryItem["category"]
export type GalleryQuery = GetQuery<"/api/v2/gallery">
export type GallerySort = NonNullable<GalleryQuery["sort"]>
export type ImageMetadata = S["ImageMetadata"]
export type MetadataEntry = S["MetadataEntry"]
export type Upload = S["Upload"]

export type NetworkItem = S["NetworkItem"]
export type NetworkMeta = S["NetworkMeta"]
export type NetworkKind = S["NetworkKind"]
export type NetworkFolder = S["NetworkFolder"]
export type NetworkQuery = GetQuery<"/api/v2/networks/{kind}">

export type OptionsResponse = SettingsSchema
export type InfotextParsed = Defaulted<Omit<S["InfotextParsed"], "scripts">, "params" | "problems"> & { scripts: Record<string, ParamValues> }

/** Per-param patch returned by an action; `null` label / info clears the text. */
export type ParamPatch = {
  value?: unknown
  choices?: ChoiceOption[]
  visible?: boolean
  enabled?: boolean
  label?: string | null
  info?: string | null
  hint?: string | null
  minimum?: number
  maximum?: number
  step?: number
}

export type ToastLevel = "info" | "success" | "warning" | "error"
type ToastMessage = string | Message
export type ActionToast = { level?: ToastLevel; message: ToastMessage; parts?: ToastMessage[] }

/** Reserved keys of an action response (schema-format.md §5). */
type ActionReserved = {
  __toast__?: ActionToast
  __outputs__?: Record<string, unknown>
  __settings__?: Record<string, unknown>
  __advice__?: AdviceItem[]
  __capabilities__?: ModelCapabilitySummary
}

export type ActionResponse = ActionReserved & { [param: string]: ParamPatch | ActionReserved[keyof ActionReserved] }

export type ActionExtra = { selected?: string } | { label: string } | { preset?: string }
export type ActionRequest = { tab?: string; values: ParamValues; core?: ParamValues; scripts?: Record<string, ParamValues> } & ActionExtra

// Boards, Lineage & Compare
export type Board = S["BoardItem"]
export type BoardCreate = Defaulted<S["BoardCreate"], "description">
export type BoardUpdate = S["BoardUpdate"]
export type LineageNode = S["LineageNode"]
export type LineageResponse = S["AssetLineage"]
export type CompareRequest = S["CompareRequest"]
export type CompareDiffKind = S["CoreParamDiff"]["kind"]
export type PromptTokenDiff = S["PromptTokenDiff"]
export type CoreParamDiff = S["CoreParamDiff"]
export type LoraDiff = S["LoraDiff"]
export type ExtensionParamDiff = S["ExtensionParamDiff"]
export type AdoptPatch = Defaulted<WithCoreScripts<S["AdoptPatch"]>, "raw_params">
export type CompareResult = Defaulted<Omit<S["CompareResult"], "adopt_a_patch" | "adopt_b_patch">, "all_core"> & {
  adopt_a_patch: AdoptPatch
  adopt_b_patch: AdoptPatch
}

// Multi-stage Chains
export type StageKind = S["StageSpecModel"]["kind"]
export type StageStatus = S["StageRunModel"]["status"]
export type ChainStatus = S["JobChainModel"]["status"]
export type StageSpec = Defaulted<Omit<S["StageSpecModel"], "index" | "tab" | "core" | "scripts">, "name" | "enabled" | "config"> & {
  index?: number
  tab?: FormTab
  core?: ParamValues
  scripts?: Record<string, ParamValues>
}
export type StageRun = WithCoreScripts<Omit<S["StageRunModel"], "tab">> & { tab: FormTab }
export type JobChain = Omit<S["JobChainModel"], "stages"> & { stages: StageRun[] }
export type ChainListResponse = Omit<S["Page_JobChainModel_"], "items"> & { items: JobChain[] }
export type ChainPreviewStage = S["StageCachePlan"]
export type ChainPreviewRequest = Omit<S["ChainPreviewRequest"], "stages"> & { stages: readonly StageSpec[] }
export type ChainPreviewResponse = S["ChainPreviewResult"]
export type ChainCreateRequest = Defaulted<Omit<S["ChainCreateRequest"], "stages">, "name" | "run_now" | "priority"> & { stages: readonly StageSpec[] }
export type ChainRerunRequest = Defaulted<Omit<S["ChainRerunRequest"], "stages">, "force_stages"> & { stages?: readonly StageSpec[] | null }
export type ChainTemplate = Omit<S["ChainTemplateModel"], "stages"> & { stages: StageSpec[] }
export type ChainTemplateCreate = Defaulted<Omit<S["ChainTemplateCreate"], "stages">, "description" | "tags"> & { stages: readonly StageSpec[] }

// Recipes
export type Recipe = Omit<S["RecipeItem"], "core_patch" | "scripts_patch"> & { core_patch: ParamValues; scripts_patch: Record<string, ParamValues> }
export type RecipeQuery = GetQuery<"/api/v2/recipes">
export type RecipeCreate = Defaulted<Omit<S["RecipeCreate"], "core_patch" | "scripts_patch">, "description" | "capabilities" | "tab" | "tags"> & {
  core_patch?: ParamValues
  scripts_patch?: Record<string, ParamValues>
}
export type RecipeUpdate = Omit<S["RecipeUpdate"], "core_patch" | "scripts_patch"> & {
  core_patch?: ParamValues | null
  scripts_patch?: Record<string, ParamValues> | null
}
export type RecipeListResponse = Omit<S["RecipeList"], "items"> & { items: Recipe[] }
export type RecipeImportRequest = Defaulted<S["RecipeImportRequest"], "version" | "overwrite">
export type RecipeApplyRequest = Defaulted<Omit<S["RecipeApplyRequest"], "core" | "scripts">, "check_conflicts"> & {
  core?: ParamValues
  scripts?: Record<string, ParamValues>
}
export type RecipeApplyResponse = WithCoreScripts<Omit<S["RecipeApplyResult"], "recipe">> & { recipe: Recipe }

// Workers, Diagnostics & Prompt Tools (PUP)
export type WorkerInfo = S["WorkerStatusModel"]
export type MlxStatus = S["MlxEnvironmentModel"]
export type WorkersResponse = S["WorkersResponse"]
export type ExtensionDiagnosticItem = S["ExtensionDiagnosticItem"]
export type PromptUpsampleRequest = Defaulted<
  S["PromptUpsampleRequest"],
  "reference_file_ids" | "reference_images" | "mode" | "current" | "negative" | "instructions" | "temperature" | "max_tokens"
>
export type PromptUpsampled = S["PromptUpsampled"]
