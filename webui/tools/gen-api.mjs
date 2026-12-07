/**
 * Generate compact, openapi-fetch-compatible TypeScript definitions from
 * `src/api/openapi.json` without third-party codegen dependencies.
 *
 *   node tools/gen-api.mjs            # writes src/api/gen/schema.d.ts
 *   node tools/gen-api.mjs --check    # exits 1 when out of date
 */
import { readFileSync, writeFileSync } from "node:fs"
import path from "node:path"
import { fileURLToPath } from "node:url"

const IDENT = /^[A-Za-z_$][A-Za-z0-9_$]*$/
const METHODS = ["get", "put", "post", "delete", "options", "head", "patch", "trace"]
const PARAM_LOCS = ["query", "header", "path", "cookie"]
const MEDIA_PREF = ["application/json", "multipart/form-data", "text/plain", "application/octet-stream"]

const propKey = (key) => (IDENT.test(key) ? key : JSON.stringify(key))
const pad = (depth) => "  ".repeat(depth)

function refToTs(ref) {
  if (ref.startsWith("#/components/schemas/")) return `S[${JSON.stringify(ref.slice(21))}]`
  if (ref.startsWith("#/components/responses/")) return `R[${JSON.stringify(ref.slice(23))}]`
  throw new Error(`Unsupported $ref: ${ref}`)
}

function schemaToTs(schema, depth = 0) {
  if (!schema || typeof schema !== "object") return "unknown"
  if (schema.$ref) return refToTs(schema.$ref)
  if ("const" in schema) return JSON.stringify(schema.const)
  if (Array.isArray(schema.enum)) return schema.enum.map((v) => JSON.stringify(v)).join(" | ")
  if (Array.isArray(schema.anyOf)) return schema.anyOf.map((s) => schemaToTs(s, depth)).join(" | ")
  if (Array.isArray(schema.oneOf)) return schema.oneOf.map((s) => schemaToTs(s, depth)).join(" | ")
  if (Array.isArray(schema.allOf)) return schema.allOf.map((s) => schemaToTs(s, depth)).join(" & ")

  if (Array.isArray(schema.type)) {
    return schema.type.map((t) => schemaToTs({ ...schema, type: t }, depth)).join(" | ")
  }
  if (schema.type === "null") return "null"
  if (schema.type === "string") return "string"
  if (schema.type === "integer" || schema.type === "number") return "number"
  if (schema.type === "boolean") return "boolean"
  if (schema.type === "array") {
    const item = schemaToTs(schema.items, depth)
    return item.includes("|") || item.includes("&") ? `(${item})[]` : `${item}[]`
  }
  if (schema.type === "object" || schema.properties || schema.additionalProperties !== undefined) {
    const props = schema.properties ? Object.entries(schema.properties) : []
    const req = new Set(schema.required ?? [])
    const addl = schema.additionalProperties
    if (!props.length) {
      if (addl === true || (addl && typeof addl === "object" && Object.keys(addl).length === 0)) {
        return "Record<string, unknown>"
      }
      if (addl && typeof addl === "object") {
        return `Record<string, ${schemaToTs(addl, depth)}>`
      }
      return "Record<string, unknown>"
    }
    const lines = ["{"]
    for (const [k, v] of props) {
      const hasDefault = v && typeof v === "object" && "default" in v && v.default !== null
      const opt = req.has(k) || hasDefault ? "" : "?"
      lines.push(`${pad(depth + 1)}${propKey(k)}${opt}: ${schemaToTs(v, depth + 1)}`)
    }
    if (addl === true) lines.push(`${pad(depth + 1)}[key: string]: unknown`)
    else if (addl && typeof addl === "object") {
      lines.push(`${pad(depth + 1)}[key: string]: ${schemaToTs(addl, depth + 1)}`)
    }
    lines.push(`${pad(depth)}}`)
    return lines.join("\n")
  }
  return "unknown"
}

function responseToTs(resp, depth) {
  if (resp.$ref) return refToTs(resp.$ref)
  const content = resp.content
  if (!content || typeof content !== "object") return "{ content?: never }"
  const types = Object.keys(content)
  if (types.length === 1 && types[0] === "application/json") {
    return `Json<${schemaToTs(content["application/json"]?.schema, depth)}>`
  }
  const ordered = [...MEDIA_PREF.filter((m) => m in content), ...types.filter((m) => !MEDIA_PREF.includes(m))]
  const entries = ordered.map((m) => `${JSON.stringify(m)}: ${schemaToTs(content[m]?.schema, depth + 2)}`)
  return `{ content: { ${entries.join("; ")} } }`
}

function paramsToTs(params, depth) {
  const byLoc = Object.fromEntries(PARAM_LOCS.map((l) => [l, []]))
  for (const p of params ?? []) {
    if (p && byLoc[p.in]) byLoc[p.in].push(p)
  }
  const parts = []
  for (const loc of PARAM_LOCS) {
    const list = byLoc[loc]
    if (!list.length) continue
    const allOpt = list.every((p) => !p.required)
    const fields = list.map((p) => `${propKey(p.name)}${p.required ? "" : "?"}: ${schemaToTs(p.schema, depth + 2)}`).join("; ")
    parts.push(`${loc}${allOpt ? "?" : ""}: { ${fields} }`)
  }
  return parts.length ? `{ ${parts.join("; ")} }` : null
}

function requestBodyToTs(body, depth) {
  if (!body?.content) return null
  const types = Object.keys(body.content)
  const opt = body.required ? "" : "?"
  if (types.length === 1 && types[0] === "application/json") {
    return `requestBody${opt}: Json<${schemaToTs(body.content["application/json"]?.schema, depth)}>`
  }
  const entries = types.map((m) => `${JSON.stringify(m)}: ${schemaToTs(body.content[m]?.schema, depth + 1)}`)
  return `requestBody${opt}: { content: { ${entries.join("; ")} } }`
}

export function generateApiTypes(doc) {
  const out = [
    "// Generated from src/api/openapi.json by `pnpm gen:api` (tools/gen-api.mjs). Do not edit.",
    "",
    'type Json<T> = { content: { "application/json": T } }',
    'type S = components["schemas"]',
    'type R = components["responses"]',
    "",
    "export interface paths {",
  ]

  for (const [route, item] of Object.entries(doc.paths ?? {})) {
    const sharedParams = item.parameters ?? []
    out.push(`  ${JSON.stringify(route)}: {`)
    for (const method of METHODS) {
      const op = item[method]
      if (!op) continue
      out.push(`    ${method}: {`)
      const mergedParams = [...sharedParams, ...(op.parameters ?? [])]
      const pTs = paramsToTs(mergedParams, 3)
      if (pTs) out.push(`      parameters: ${pTs}`)
      const bTs = requestBodyToTs(op.requestBody, 3)
      if (bTs) out.push(`      ${bTs}`)
      out.push("      responses: {")
      for (const [status, resp] of Object.entries(op.responses ?? {})) {
        const key = /^\d+$/.test(status) ? status : JSON.stringify(status)
        out.push(`        ${key}: ${responseToTs(resp, 4)}`)
      }
      out.push("      }")
      out.push("    }")
    }
    out.push("  }")
  }
  out.push("}", "", "export interface components {")

  out.push("  schemas: {")
  for (const [name, schema] of Object.entries(doc.components?.schemas ?? {})) {
    out.push(`    ${propKey(name)}: ${schemaToTs(schema, 2)}`)
  }
  out.push("  }")

  out.push("  responses: {")
  for (const [name, resp] of Object.entries(doc.components?.responses ?? {})) {
    out.push(`    ${propKey(name)}: ${responseToTs(resp, 2)}`)
  }
  out.push("  }")

  out.push("}", "")
  return out.join("\n")
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const root = path.resolve(import.meta.dirname, "..")
  const input = path.join(root, "src/api/openapi.json")
  const output = path.join(root, "src/api/gen/schema.d.ts")
  const generated = generateApiTypes(JSON.parse(readFileSync(input, "utf8")))
  if (process.argv.includes("--check")) {
    const current = readFileSync(output, "utf8")
    if (current !== generated) {
      console.error("src/api/gen/schema.d.ts is out of date; run `pnpm gen:api`")
      process.exit(1)
    }
  } else {
    writeFileSync(output, generated, "utf8")
  }
}
