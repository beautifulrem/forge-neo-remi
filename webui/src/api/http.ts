/**
 * HTTP transport for /api/v2: native typed fetch client backed by the generated
 * /openapi.json (`gen/schema.d.ts`, `pnpm gen:api`) and error mapping.
 * Callers use the functions in `endpoints.ts`, never URLs.
 */
import type { RefusedValue, SentenceParams, ValidationError } from "@/ui/schema"
import type { paths } from "./gen/schema"
import { sessionRefused } from "./session"

declare global {
  interface Window {
    /** The server's root path under `--subpath` (index.html sets it; absent at the root). */
    __REMI_ROOT__?: string
  }
}

/** The app's mount path ("" at the server root, "/sd" under `--subpath /sd`). */
export const ROOT = (typeof window === "undefined" ? "" : (window.__REMI_ROOT__ ?? "")).replace(/\/+$/, "")

/** Path prefix of every API request (also the WebSocket's). */
export const API_BASE = `${ROOT}/api/v2`

export class ApiError extends Error {
  readonly status: number
  /** The decoded error body (see `validationErrors`). */
  readonly detail: unknown

  constructor(status: number, message: string, detail?: unknown) {
    super(message)
    this.name = "ApiError"
    this.status = status
    this.detail = detail
  }
}

/**
 * A request that got no answer the app can read: the server could not be reached (`fetch` failed:
 * stopped, restarting, offline) or answered with a body that is not JSON (a proxy's error page). A
 * `TypeError`, as `fetch` failing is, so every check for an unreachable server holds; error views
 * explain it by `errorText`, never by its (browser's English) message.
 */
export class RequestError extends TypeError {
  constructor(cause: unknown) {
    super("the request got no answer", { cause })
    this.name = "RequestError"
  }
}

/**
 * For a request that removes something (`.catch(alreadyGone)`): a 404 means it is gone already (a
 * second press before the list caught up, another tab), which is what was asked, not a failure.
 * Any other failure is thrown on.
 */
export function alreadyGone(error: unknown): void {
  if (!(error instanceof ApiError && error.status === 404)) throw error
}

/** The caller gave up on the request (an `AbortSignal`): not a failure to explain. */
export function isAbort(error: unknown): boolean {
  return error instanceof DOMException && error.name === "AbortError"
}

/** `error`, marked as a {@link RequestError} unless it is an answer (`ApiError`), already marked or an abort. */
function requestFailure(error: unknown): unknown {
  return error instanceof ApiError || error instanceof RequestError || isAbort(error) ? error : new RequestError(error)
}

/** `fetch`, with a failure to get an answer marked as a {@link RequestError}. */
export async function request(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
  try {
    return await fetch(input, init)
  } catch (error) {
    throw requestFailure(error)
  }
}

/**
 * A fresh `Idempotency-Key` for a submission (`POST /jobs`): random, also on a page served over plain
 * HTTP to another machine, where `crypto.randomUUID` does not exist (it needs a secure context).
 */
export function idempotencyKey(): string {
  if (typeof crypto.randomUUID === "function") return crypto.randomUUID()
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), (byte) => byte.toString(16).padStart(2, "0")).join("")
}

type QueryValue = string | number | boolean | null | undefined
export type Query = Record<string, QueryValue | readonly QueryValue[]>

/** Drops unset query values (`undefined`, `null`, `""`) and encodes scalars or repeated arrays. */
function encodeQuery(query: Query): string {
  const params = new URLSearchParams()
  for (const [key, raw] of Object.entries(query)) {
    for (const value of Array.isArray(raw) ? raw : [raw]) {
      if (value !== undefined && value !== null && value !== "") params.append(key, String(value))
    }
  }
  return params.toString()
}

/** An API URL for `<img>`, `<a>` and `<audio>` (`path` is relative to /api/v2). */
export function apiUrl(path: string, query?: Query): string {
  const qs = query ? encodeQuery(query) : ""
  return qs ? `${API_BASE}${path}?${qs}` : `${API_BASE}${path}`
}

async function transport(sent: Request): Promise<Response> {
  let response: Response
  // Read the env inline (not through MOCK): the bundler then drops the mock backend's chunk from a
  // production build (tools/perf/bundle.mjs --check fails on it).
  if (import.meta.env.VITE_MOCK === "1") {
    const { handleMockRequest } = await import("./mock/server")
    response = await handleMockRequest(sent)
  } else response = await request(sent)
  // The session ended or the server now requires a login: the app asks for it (features/auth).
  if (response.status === 401 && !new URL(sent.url).pathname.startsWith(`${API_BASE}/auth/`)) sessionRefused()
  return response
}

type HttpVerb = "get" | "post" | "put" | "patch" | "delete"
type PathsWithMethod<M extends HttpVerb> = { [P in keyof paths]: paths[P] extends { [K in M]: unknown } ? P : never }[keyof paths]
type Op<P extends keyof paths, M extends HttpVerb> = M extends keyof paths[P] ? paths[P][M] : never
type ContentOf<T> = T extends { content: { "application/json": infer B } }
  ? B
  : T extends { content: { "multipart/form-data": infer B } }
    ? B
    : T extends { content: { "application/octet-stream": infer B } }
      ? B
      : never
type OpParams<O> = O extends { parameters: infer P } ? P : never
type OpBody<O> = O extends { requestBody: infer B }
  ? ContentOf<B>
  : O extends { requestBody?: infer B }
    ? ContentOf<NonNullable<B>> | undefined
    : never
type ReqInit<O> = { signal?: AbortSignal } & ([OpParams<O>] extends [never]
  ? { params?: never }
  : Record<string, never> extends OpParams<O>
    ? { params?: OpParams<O> }
    : { params: OpParams<O> }) &
  ([OpBody<O>] extends [never]
    ? { body?: never }
    : undefined extends OpBody<O>
      ? { body?: OpBody<O> }
      : { body: OpBody<O> })
type OkResponse<O> = O extends { responses: infer R }
  ? { [K in keyof R]: K extends 200 | 201 | 202 ? ContentOf<R[K]> : K extends 204 ? undefined : never }[keyof R]
  : unknown
type MethodFn<M extends HttpVerb> = <P extends PathsWithMethod<M>, I extends ReqInit<Op<P, M>>>(
  url: P,
  ...init: Record<string, never> extends I ? [I?] : [I]
) => Promise<OkResponse<Op<P, M>>>

type RawInit = {
  params?: { path?: Record<string, unknown>; query?: Query; header?: Record<string, string | null | undefined> }
  body?: unknown
  signal?: AbortSignal
}

async function sendRequest(method: Uppercase<HttpVerb>, template: string, init?: RawInit): Promise<unknown> {
  const pathParams = init?.params?.path
  const resolved = pathParams
    ? template.replace(/\{([^}]+)\}/g, (_, key: string) => encodeURIComponent(String(pathParams[key] ?? "")))
    : template
  const qs = init?.params?.query ? encodeQuery(init.params.query) : ""
  const base = typeof location === "undefined" ? ROOT : `${location.origin}${ROOT}`
  const headers = new Headers({ Accept: "application/json" })
  for (const [k, v] of Object.entries(init?.params?.header ?? {})) {
    if (v !== undefined && v !== null) headers.set(k, v)
  }
  let body: BodyInit | undefined
  if (init?.body instanceof FormData) {
    body = init.body
  } else if (init?.body !== undefined) {
    headers.set("Content-Type", "application/json")
    body = JSON.stringify(init.body)
  }
  const sent = new Request(`${base}${resolved}${qs ? `?${qs}` : ""}`, { method, headers, body, signal: init?.signal })
  let response: Response
  try {
    response = await transport(sent)
  } catch (error) {
    throw requestFailure(error)
  }
  if (!response.ok) {
    let errBody: unknown
    try {
      const text = await response.text()
      if (text) {
        try {
          errBody = JSON.parse(text)
        } catch {
          errBody = text
        }
      }
    } catch {
      errBody = undefined
    }
    throw new ApiError(response.status, errorMessage(response.status, errBody), errBody)
  }
  if (response.status === 204 || response.headers.get("content-length") === "0") return undefined
  try {
    return await response.json()
  } catch (error) {
    throw requestFailure(error)
  }
}

const wrap = <M extends Uppercase<HttpVerb>>(m: M) =>
  ((url: string, init?: RawInit) => sendRequest(m, url, init)) as MethodFn<Lowercase<M>>

/** Typed native fetch wrappers checked against generated OpenAPI `paths`. */
export const req = { GET: wrap("GET"), POST: wrap("POST"), PUT: wrap("PUT"), PATCH: wrap("PATCH"), DELETE: wrap("DELETE") }

/** A rejected value as the server sends it: `owner` and `param` are null when it names no single field. */
type SentError = Omit<ValidationError, "owner" | "param"> & { owner: string | null; param: string | null }

function isValidationError(value: unknown): value is SentError {
  if (!value || typeof value !== "object") return false
  const { owner, param, message } = value as Record<string, unknown>
  const name = (part: unknown) => part === null || part === undefined || typeof part === "string"
  return name(owner) && name(param) && typeof message === "string"
}

/** A sentence's values as the server sends them (`remi.ui.Sentence`): text, or a list of names. */
export function sentenceParams(value: unknown): SentenceParams | undefined {
  if (!value || typeof value !== "object" || Array.isArray(value)) return undefined
  const entries = Object.entries(value)
  const valid = entries.every(([, item]) => typeof item === "string" || (Array.isArray(item) && item.every((name) => typeof name === "string")))
  return valid ? (Object.fromEntries(entries) as SentenceParams) : undefined
}

/**
 * A job's refused values as the server stores and sends them (`errors` of a job or of
 * `job.failed`): each message with a template only with its values, and the field it is about
 * (`owner` and `param`) when the entry names one. Entries of another shape (stored by hand) are
 * left out.
 */
export function fieldMessages(value: unknown): RefusedValue[] {
  if (!Array.isArray(value)) return []
  return value.flatMap((entry: unknown): RefusedValue[] => {
    if (!entry || typeof entry !== "object") return []
    const { message, template, params, owner, param } = entry as Record<string, unknown>
    if (typeof message !== "string") return []
    const values = sentenceParams(params)
    const field = typeof owner === "string" && typeof param === "string" ? { owner, param } : {}
    return [typeof template === "string" && values ? { message, template, params: values, ...field } : { message, ...field }]
  })
}

/**
 * A rejected value with only the fields the client reads (a template only with its values). One
 * that names no single field (a script no longer loaded) gets "" there: it marks no field, and
 * its message still says why.
 */
function validationEntry({ owner: sentOwner, param: sentParam, message, template, params }: SentError): ValidationError {
  const owner = sentOwner ?? ""
  const param = sentParam ?? ""
  const values = sentenceParams(params)
  return typeof template === "string" && values ? { owner, param, message, template, params: values } : { owner, param, message }
}

/** The rejected values of a `{"errors": [{owner, param, message}]}` body (schema-format.md §3), or null. */
export function validationErrors(error: unknown): ValidationError[] | null {
  const payload = error instanceof ApiError ? error.detail : error
  if (!payload || typeof payload !== "object" || !("errors" in payload)) return null
  const errors = (payload as { errors: unknown }).errors
  if (!Array.isArray(errors)) return null
  const valid = errors.filter(isValidationError).map(validationEntry)
  return valid.length > 0 ? valid : null
}

/**
 * Something readable from an error body: Remi's validation `errors`, or
 * FastAPI's `{detail: string | [{msg, loc}]}`.
 */
function errorMessage(status: number, payload: unknown): string {
  const errors = validationErrors(payload)
  if (errors)
    return errors
      .map((e) => {
        const name = [e.owner === "core" ? "" : e.owner, e.param].filter(Boolean).join(".")
        return name ? `${name}: ${e.message}` : e.message
      })
      .join("; ")
  if (payload && typeof payload === "object" && "detail" in payload) {
    const detail = (payload as { detail: unknown }).detail
    if (typeof detail === "string") return detail
    if (Array.isArray(detail) && detail.length > 0) {
      return detail
        .map((d) => (d && typeof d === "object" && "msg" in d ? String((d as { msg: unknown }).msg) : String(d)))
        .join("; ")
    }
  }
  if (typeof payload === "string" && payload) return payload
  return `HTTP ${status}`
}
