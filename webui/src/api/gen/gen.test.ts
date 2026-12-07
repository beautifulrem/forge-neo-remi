import { readFileSync } from "node:fs"
import { fileURLToPath } from "node:url"
import { describe, expect, it } from "vitest"
import { generateApiTypes } from "../../../tools/gen-api.mjs"

const here = (name: string) => fileURLToPath(new URL(name, import.meta.url))

describe("generated API types", () => {
  it("match src/api/openapi.json (run `pnpm gen:api` after tools/export_openapi.py)", () => {
    const schema = JSON.parse(readFileSync(here("../openapi.json"), "utf8"))
    const generated = generateApiTypes(schema)
    const committed = readFileSync(here("./schema.d.ts"), "utf8")
    expect(generated).toContain("export interface paths")
    expect(committed).toBe(generated)
  })
})
