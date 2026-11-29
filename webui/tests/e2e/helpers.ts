/** Shared helpers for the mock-mode end-to-end tests. */
import AxeBuilder from "@axe-core/playwright"
import { expect, type Page } from "@playwright/test"

export const mod = process.platform === "darwin" ? "Meta" : "Control"

export type Theme = "light" | "dark"

/** Persists an appearance (and optionally a locale) before the app boots, as the user's stored choice. */
export async function presetStorage(page: Page, options: { theme?: Theme; locale?: string; accent?: string } = {}) {
  await page.addInitScript(({ theme, locale, accent = "blue" }) => {
    if (sessionStorage.getItem("remi-e2e-preset")) return // only on the first load: later reloads keep what the test changed
    sessionStorage.setItem("remi-e2e-preset", "1")
    if (theme) localStorage.setItem("remi-appearance", JSON.stringify({ state: { theme, themeChosen: true, density: "comfortable", accent }, version: 3 }))
    if (locale) localStorage.setItem("remi-locale", JSON.stringify({ state: { chosen: locale }, version: 1 }))
  }, options)
}

/** Opens a route and waits until its page chunk rendered (the main landmark has content and nothing is loading). */
export async function openRoute(page: Page, hash: string) {
  await page.goto(`/#/${hash}`)
  const main = page.getByRole("main")
  await expect(main).toBeVisible()
  await expect(main.locator("[aria-busy=true]")).toHaveCount(0)
  await expect(main.locator(":scope *").first()).toBeVisible()
}

/** Opens a generate tab and waits for its prompt editor. */
export async function openGenerate(page: Page, tab: "txt2img" | "img2img" = "txt2img") {
  await page.goto(`/#/${tab}`)
  await expect(page.getByRole("textbox", { name: "Prompt", exact: true })).toBeVisible()
}

/** Replaces the prompt editor's text. */
export async function setPrompt(page: Page, text: string) {
  const prompt = page.getByRole("textbox", { name: "Prompt", exact: true })
  await prompt.click()
  await page.keyboard.press(`${mod}+A`)
  await page.keyboard.type(text)
  return prompt
}

/** Types a value into a numeric field of the form and commits it (case-insensitive whole-label match). */
export async function setNumber(page: Page, label: string, value: number) {
  const escaped = label.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")
  const box = page.getByRole("textbox", { name: new RegExp(`^${escaped}$`, "i") }).first()
  await box.fill(String(value))
  await box.press("Tab")
  await expect(box).toHaveValue(String(value))
}

/** Renders a visible two-colour PNG of `width × height` in the page and returns its bytes. */
export async function makePng(page: Page, width: number, height: number): Promise<Buffer> {
  const data = await page.evaluate(
    ([w, h]) => {
      const canvas = document.createElement("canvas")
      canvas.width = w
      canvas.height = h
      const ctx = canvas.getContext("2d")!
      const gradient = ctx.createLinearGradient(0, 0, w, h)
      gradient.addColorStop(0, "#2a6df4")
      gradient.addColorStop(1, "#f4b42a")
      ctx.fillStyle = gradient
      ctx.fillRect(0, 0, w, h)
      return canvas.toDataURL("image/png").split(",")[1]!
    },
    [width, height] as const,
  )
  return Buffer.from(data, "base64")
}

/** Scans the settled page with axe-core and returns serious or critical WCAG / best-practice violations. */
export async function scanA11y(page: Page) {
  await page.waitForFunction(
    () => document.getAnimations().every((animation) => animation.playState !== "running" || animation.effect?.getTiming().iterations === Infinity),
    null,
    { timeout: 5_000 },
  )
  const results = await new AxeBuilder({ page })
    .withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa", "best-practice"])
    .analyze()
  return results.violations
    .filter((violation) => violation.impact === "serious" || violation.impact === "critical")
    .map((violation) => ({
      id: violation.id,
      impact: violation.impact,
      help: violation.help,
      nodes: violation.nodes.slice(0, 5).map((node) => `${node.target.join(" ")} :: ${node.failureSummary?.split("\n").slice(1, 3).join(" ")}`),
    }))
}

export async function expectNoA11yViolations(page: Page, context?: string) {
  expect(await scanA11y(page), context).toEqual([])
}

/** Collects console errors and uncaught page errors; call `assertClean()` at the end of a test. */
export function watchConsole(page: Page) {
  const problems: string[] = []
  page.on("console", (message) => {
    if (message.type() === "error") problems.push(`console.error: ${message.text()}`)
  })
  page.on("pageerror", (error) => problems.push(`pageerror: ${error.message}`))
  return {
    problems,
    assertClean() {
      expect(problems, problems.join("\n")).toEqual([])
    },
  }
}

/**
 * The real server the browser smoke runs against (`REMI_E2E_BASE_URL`, see
 * `playwright.config.ts`); null against the mock backend.
 */
export const REAL_SERVER = process.env.REMI_E2E_BASE_URL || null

export type BootstrapPatch = { options?: Record<string, unknown>; add_user_assets?: string[] }

/**
 * Changes what the app reads from `GET /api/v2/app` (client options, user
 * assets) for this page only, without changing the server's settings: the
 * response is rewritten on a real server, the mock backend reads the patch
 * from sessionStorage (`BOOTSTRAP_OVERRIDE_KEY` in `src/api/mock/server.ts`).
 * Call before the page loads.
 */
export async function overrideBootstrap(page: Page, patch: BootstrapPatch) {
  if (REAL_SERVER) {
    await page.route(/\/api\/v2\/app(\?|$)/, async (route) => {
      const response = await route.fetch()
      const json = (await response.json()) as { options?: Record<string, unknown>; user_assets?: string[] }
      const assets = [...new Set([...(json.user_assets ?? []), ...(patch.add_user_assets ?? [])])]
      await route.fulfill({ response, json: { ...json, options: { ...json.options, ...patch.options }, user_assets: assets } })
    })
  } else {
    await page.addInitScript((value) => sessionStorage.setItem("remi-mock-bootstrap", value), JSON.stringify(patch))
  }
}

export type Fault = { path: string; delay?: number; status?: number }

/**
 * Makes `GET /api/v2…` requests slow or failing for this page: `path` is a
 * regular expression on the path after `/api/v2`, `delay` waits that many ms,
 * `status` answers with that error. On a real server the requests are routed,
 * the mock backend reads the faults from sessionStorage (`FAULTS_KEY` in
 * `src/api/mock/server.ts`). Call before the page loads.
 */
export async function injectFaults(page: Page, faults: Fault[]) {
  if (REAL_SERVER) {
    await page.route(
      (url) => url.pathname.startsWith("/api/v2/"),
      async (route) => {
        const path = new URL(route.request().url()).pathname.replace(/^\/api\/v2/, "")
        const fault = route.request().method() === "GET" ? faults.find((item) => new RegExp(item.path).test(path)) : undefined
        if (!fault) return route.fallback()
        if (fault.delay) await new Promise((resolve) => setTimeout(resolve, fault.delay))
        if (fault.status) return route.fulfill({ status: fault.status, json: { detail: `Injected fault: ${path}` } })
        return route.fallback()
      },
    )
  } else {
    await page.addInitScript((value) => sessionStorage.setItem("remi-mock-faults", value), JSON.stringify(faults))
  }
}
