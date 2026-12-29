/** Generate page against the mock backend. */
import { expect, type Locator, type Page, test } from "@playwright/test"
import { mod, openGenerate as open, setNumber, setPrompt } from "./helpers"

/** The Generate button while none of the form's runs is in flight (it reads "Queue another" meanwhile). */
const idleGenerate = (page: Page) => page.getByRole("button", { name: /^Generate\b(?! several)/ }).first()

/** The Seed chip of the selected result's parameters. */
const seedChip = (page: Page) =>
  page
    .getByRole("region", { name: "Result" })
    .locator("dl > div")
    .filter({ has: page.locator("dt", { hasText: /^Seed$/ }) })
    .locator("dd")

test.describe("generate", () => {
  test("generates with Ctrl/Cmd+Enter and files the result into the history", async ({ page }) => {
    await open(page)
    await setPrompt(page, "1girl, cherry blossoms")
    await page.keyboard.press(`${mod}+Enter`)
    await expect(page.getByRole("button", { name: "Interrupt" })).toBeVisible()
    await expect(page.getByRole("img", { name: "Live preview" })).toBeVisible()
    await expect(page.getByRole("button", { name: "Interrupt" })).toBeHidden({ timeout: 15_000 })
    await expect(page.getByRole("listbox", { name: "History" }).getByRole("option")).toHaveCount(1)
    await expect(page.getByRole("img", { name: "Generated image" })).toBeVisible()
    await expect(page.getByText("1girl, cherry blossoms").first()).toBeVisible()
  })

  test("generates twice in a row from the same page", async ({ page }) => {
    // The second job is posted with the values the page loaded before the first one ran
    // (a real server once rejected it: a checkpoint title had gained its hash meanwhile).
    await open(page)
    await setPrompt(page, "1girl, twice")
    const generate = page.getByRole("button", { name: /^Generate/ }).first()
    const history = page.getByRole("listbox", { name: "History" }).getByRole("option")
    for (const count of [1, 2]) {
      await generate.click()
      await expect(page.getByRole("button", { name: "Interrupt" })).toBeVisible()
      await expect(page.getByRole("button", { name: "Interrupt" })).toBeHidden({ timeout: 15_000 })
      await expect(history).toHaveCount(count)
    }
    await expect(page.getByRole("alert")).toHaveCount(0)
  })

  test("Escape interrupts a running job", async ({ page }) => {
    await open(page)
    await page.getByRole("button", { name: /^Generate/ }).first().click()
    await expect(page.getByRole("button", { name: "Interrupt" })).toBeVisible()
    await page.locator("body").press("Escape")
    await expect(page.getByRole("button", { name: "Interrupt" })).toBeHidden({ timeout: 5_000 })
    await expect(page.getByRole("listbox", { name: "History" })).toHaveCount(0)
  })

  test("Escape in the prompt editor interrupts, as its placeholder says, once the editor has no use for it", async ({ page }) => {
    await open(page)
    const prompt = await setPrompt(page, "1girl, escape")
    await page.keyboard.press(`${mod}+Enter`)
    const interrupt = page.getByRole("button", { name: "Interrupt" })
    await expect(interrupt).toBeVisible()
    // With a selection, the first Escape is the editor's: it drops the selection, the job goes on.
    await page.keyboard.press(`${mod}+A`)
    await page.keyboard.press("Escape")
    expect(await page.evaluate(() => window.getSelection()?.isCollapsed)).toBe(true)
    await expect(interrupt).toBeVisible()
    // Nothing left for the editor: Escape interrupts, the focus stays in the prompt.
    await page.keyboard.press("Escape")
    await expect(interrupt).toBeHidden({ timeout: 5_000 })
    await expect(prompt).toBeFocused()
  })

  test("prompt editor: weight keys, bracket warning, token count", async ({ page }) => {
    await open(page)
    const prompt = await setPrompt(page, "a cat, blue sky")
    await page.keyboard.press(`${mod}+ArrowUp`)
    await expect(prompt).toHaveText("a cat, blue (sky:1.1)")
    await page.keyboard.press("End")
    await page.keyboard.type(", (unclosed")
    await expect(page.getByText(/Unbalanced brackets: 1/)).toBeVisible()
    await expect(page.locator(".cm-prompt-bracket-error")).toHaveCount(1)
  })

  test("switches to img2img and back with the header mode switch", async ({ page }) => {
    await open(page)
    await page.getByRole("navigation", { name: "Mode" }).getByRole("link", { name: "img2img" }).click()
    await expect(page).toHaveURL(/#\/img2img$/)
    await expect(page.getByRole("region", { name: "Source", exact: true })).toBeVisible()
    await page.getByRole("navigation", { name: "Mode" }).getByRole("link", { name: "txt2img" }).click()
    await expect(page).toHaveURL(/#\/txt2img$/)
  })

  test("opens the viewer from the stage and closes it with Escape", async ({ page }) => {
    await open(page)
    await page.getByRole("button", { name: /^Generate/ }).first().click()
    await expect(page.getByRole("img", { name: "Generated image" })).toBeVisible({ timeout: 15_000 })
    await page.getByRole("button", { name: "Open image viewer" }).first().click()
    const viewer = page.getByRole("dialog", { name: "Image viewer" })
    await expect(viewer).toBeVisible()
    // the backdrop is opaque: the page header never shows through the viewer's toolbar
    const backdrop = await page.locator("[data-slot=viewer-backdrop]").evaluate((element) => getComputedStyle(element).backgroundColor)
    expect(backdrop).not.toContain("/") // oklch(L C H / alpha) only when translucent
    expect(backdrop).not.toMatch(/^rgba/)
    await page.keyboard.press("Escape")
    await expect(viewer).toBeHidden()
  })

  test("sends a result to img2img with its parameters", async ({ page }) => {
    await open(page)
    await setPrompt(page, "a red fox")
    await page.keyboard.press(`${mod}+Enter`)
    await expect(page.getByRole("img", { name: "Generated image" })).toBeVisible({ timeout: 15_000 })
    await page.getByRole("button", { name: "Send to" }).click()
    await page.getByRole("menuitem", { name: "img2img", exact: true }).click()
    await expect(page).toHaveURL(/#\/img2img$/)
    await expect(page.getByRole("textbox", { name: "Prompt", exact: true })).toHaveText("a red fox")
    // The source image is set (its line offers to replace / remove it) and the stage shows it in the editor.
    await expect(page.getByRole("region", { name: "Source", exact: true }).getByRole("button", { name: /^Remove/ })).toBeVisible()
    await expect(page.getByRole("img", { name: /^Image editor, / })).toBeVisible()
    // "Resize by" shows the size the sent result is processed at (the result's own size × the scale).
    await page.getByRole("tab", { name: "Resize by", exact: true }).click()
    await setNumber(page, "Scale", 1.5)
    await expect(page.getByRole("tabpanel").filter({ has: page.getByRole("slider", { name: "Scale", exact: true }) })).toContainText("Resize from 1024×1024 to 1536×1536")
  })

  test("batch count N makes N results in batch order", async ({ page }) => {
    await open(page)
    await setPrompt(page, "a lantern")
    await setNumber(page, "Batch count", 3)
    await setNumber(page, "Sampling steps", 20) // about 2 s a batch: the batch counter stays on screen long enough to see
    await setNumber(page, "Seed", 1234)
    await page.getByRole("button", { name: /^Generate/ }).first().click()
    await expect(page.getByText(/Batch 1 of 3/).first()).toBeVisible()
    await expect(idleGenerate(page)).toBeVisible({ timeout: 20_000 })
    const results = page.getByRole("listbox", { name: "History" }).getByRole("option")
    await expect(results).toHaveCount(3)
    // Each image has its own seed (seed + index): the results keep the batch order.
    for (const [index, seed] of [1234, 1235, 1236].entries()) {
      await results.nth(index).click()
      await expect(seedChip(page)).toHaveText(String(seed))
    }
  })

  test("interrupting Batch 2 of 3 keeps Batch 1 in History and runs a follow-up job", async ({ page }) => {
    await open(page)
    await setPrompt(page, "a lantern in snow")
    await setNumber(page, "Batch count", 3)
    await setNumber(page, "Sampling steps", 60) // leave time to interrupt before the third batch on slower runners
    await page.getByRole("button", { name: /^Generate/ }).first().click()
    await expect(page.getByText(/Batch 2 of 3/).first()).toBeVisible({ timeout: 20_000 })

    await page.getByRole("button", { name: "Interrupt" }).click()
    await expect(idleGenerate(page)).toBeVisible({ timeout: 10_000 })
    const history = page.getByRole("listbox", { name: "History" }).getByRole("option")
    await expect(history).toHaveCount(1)

    // A follow-up job starts cleanly after interrupt and appends its own output
    await setNumber(page, "Batch count", 1)
    await setNumber(page, "Sampling steps", 12)
    await idleGenerate(page).click()
    await expect(page.getByRole("button", { name: "Interrupt" })).toBeVisible()
    await expect(idleGenerate(page)).toBeVisible({ timeout: 15_000 })
    await expect(history).toHaveCount(2)
  })

  test("shows the live preview of every image of a batch, not only the first", async ({ page }) => {
    await open(page)
    // every preview URL the stage's live image shows (the step starts at 0 again for each image of the job)
    await page.evaluate(() => {
      const seen = new Set<string>()
      Object.assign(window, { __previews: seen })
      const note = (node: Node) => {
        if (node instanceof HTMLImageElement && node.alt === "Live preview" && node.src) seen.add(node.src)
      }
      new MutationObserver((records) => {
        for (const record of records) {
          note(record.target)
          record.addedNodes.forEach((node) => {
            note(node)
            if (node instanceof Element) node.querySelectorAll("img").forEach(note)
          })
        }
      }).observe(document.body, { subtree: true, childList: true, attributes: true, attributeFilter: ["src", "alt"] })
    })
    await setNumber(page, "Batch count", 3)
    await setNumber(page, "Sampling steps", 12) // the mock sends a preview every third step: 4 per image
    await page.getByRole("button", { name: /^Generate/ }).first().click()
    await expect(page.getByText(/Batch 3 of 3/).first()).toBeVisible({ timeout: 10_000 })
    await expect(idleGenerate(page)).toBeVisible({ timeout: 20_000 })
    const shown = await page.evaluate(() => (window as unknown as { __previews: Set<string> }).__previews.size)
    // 12 frames (4 per image); a check on the step alone dropped images 2 and 3 but for their last frame (6)
    expect(shown).toBeGreaterThanOrEqual(11)
  })

  test("Alt+Enter skips the current image of a multi-image job and the job goes on", async ({ page }) => {
    await open(page)
    await setNumber(page, "Batch count", 2)
    await setNumber(page, "Sampling steps", 60) // about 5 s a batch: a skip shows as batch 2 starting at once
    await page.getByRole("button", { name: /^Generate/ }).first().click()
    await expect(page.getByText(/Batch 1 of 2/).first()).toBeVisible()
    await page.locator("body").press("Alt+Enter")
    await expect(page.getByText(/Batch 2 of 2/).first()).toBeVisible({ timeout: 3_000 })
    // Skip is not Interrupt: the job is still running; it ends with both batches' images.
    await expect(page.getByRole("button", { name: "Interrupt" })).toBeVisible()
    await page.getByRole("button", { name: "Skip" }).click()
    await expect(idleGenerate(page)).toBeVisible({ timeout: 5_000 })
    await expect(page.getByRole("listbox", { name: "History" }).getByRole("option")).toHaveCount(2)
    await expect(page.getByRole("img", { name: "Generated image" })).toBeVisible()
  })

  test("Generate forever queues run after run until it is stopped", async ({ page }) => {
    await open(page)
    await setNumber(page, "Sampling steps", 3)
    await page.getByRole("button", { name: "More generate options" }).click()
    const forever = page.getByRole("menuitemcheckbox", { name: "Generate forever" })
    await forever.click()
    await expect(forever).toHaveAttribute("aria-checked", "true")
    await page.keyboard.press("Escape") // a checkbox item leaves the menu open; Escape closes it, the runs go on
    await expect(forever).toBeHidden()
    await expect(page.getByText("Generating forever")).toBeVisible()
    const results = page.getByRole("listbox", { name: "History" }).getByRole("option")
    // Each run is queued when the previous one has finished.
    await expect.poll(() => results.count(), { timeout: 15_000 }).toBeGreaterThanOrEqual(3)
    await page.getByRole("button", { name: "Stop generating forever" }).click()
    await expect(page.getByText("Generating forever")).toBeHidden()
    // The run in progress finishes; no other one follows.
    await expect(idleGenerate(page)).toBeVisible({ timeout: 5_000 })
    const made = await results.count()
    await page.waitForTimeout(1_500)
    await expect(results).toHaveCount(made)
    await expect(idleGenerate(page)).toBeVisible()
  })

  test("Generate several times runs the form N times, one after another", async ({ page }) => {
    await open(page)
    await setNumber(page, "Sampling steps", 3)
    await page.getByRole("button", { name: "Generate several times" }).click()
    const runs = page.getByRole("spinbutton", { name: "Generate several times" }).or(page.getByRole("textbox", { name: "Generate several times" }))
    await runs.fill("3")
    await page.getByRole("button", { name: "Start" }).click()
    await expect(page.getByText(/2 more runs/)).toBeVisible()
    await expect(idleGenerate(page)).toBeVisible({ timeout: 15_000 })
    await expect(page.getByRole("listbox", { name: "History" }).getByRole("option")).toHaveCount(3)
  })

  test("returns GenerateBar to idle after cancelling a queued job from the Queue page", async ({ page }) => {
    await open(page)
    await setNumber(page, "Sampling steps", 60)
    await idleGenerate(page).click()
    const queueAnother = page.getByRole("button", { name: /^Queue another/ })
    await expect(queueAnother).toBeVisible()
    await queueAnother.click()

    await page.evaluate(() => (location.hash = "#/queue"))
    const queued = page.getByRole("list", { name: "Queued jobs" }).getByRole("listitem")
    await expect(queued).toHaveCount(1)
    await queued.first().getByRole("button", { name: /^More actions for job/ }).click()
    await page.getByRole("menuitem", { name: "Cancel job" }).click()
    await expect(queued).toHaveCount(0)

    await page.evaluate(() => (location.hash = "#/txt2img"))
    await expect(idleGenerate(page)).toBeVisible({ timeout: 20_000 })
    await expect(page.getByRole("button", { name: "Interrupt" })).toBeHidden()
    expect(await page.evaluate(() => sessionStorage.getItem("remi-run:txt2img"))).toBeNull()
  })

  test("interrupting a Generate several times run from the Queue page stops the remaining runs", async ({ page }) => {
    await open(page)
    await setNumber(page, "Sampling steps", 25)
    await page.getByRole("button", { name: "Generate several times" }).click()
    const runs = page.getByRole("spinbutton", { name: "Generate several times" }).or(page.getByRole("textbox", { name: "Generate several times" }))
    await runs.fill("3")
    await page.getByRole("button", { name: "Start" }).click()
    await expect(page.getByText(/2 more runs/)).toBeVisible()

    await page.getByRole("link", { name: /Queue/ }).first().click()
    await expect(page).toHaveURL(/#\/queue$/)
    const runningCard = page.getByRole("region", { name: "Now running" })
    await runningCard.getByRole("button", { name: "Interrupt" }).click()
    await expect(runningCard.getByText("Nothing is running")).toBeVisible({ timeout: 5_000 })
    await page.waitForTimeout(1_000)
    await expect(runningCard.getByText("Nothing is running")).toBeVisible()

    await page.getByRole("link", { name: /Generate|txt2img/ }).first().click()
    await expect(page).toHaveURL(/#\/txt2img$/)
    await expect(page.getByText(/more run/)).toBeHidden()
    await expect(idleGenerate(page)).toBeVisible()
  })

  test("phone layout stacks the panes with the run controls at the bottom @phone", async ({ page }) => {
    await open(page)
    const bar = page.getByRole("button", { name: /^Generate/ }).first()
    await expect(bar).toBeVisible()
    // nothing to show yet: the prompt opens the page, not an empty result frame
    await expect(page.getByRole("region", { name: "Result" })).toBeHidden()
    const viewport = page.viewportSize()!
    const promptBox = (await page.getByRole("textbox", { name: "Prompt", exact: true }).boundingBox())!
    expect(promptBox.y + promptBox.height).toBeLessThan(viewport.height)
    // a touch screen has no keyboard shortcuts to show
    await expect(bar.locator("kbd")).toBeHidden()
    const prompt = await setPrompt(page, "x")
    await prompt.press("Backspace") // the placeholder shows in an empty prompt
    await expect(page.locator(".cm-placeholder").first()).toHaveText("Prompt")
    await setPrompt(page, "a lighthouse")
    // the first run brings the result area in, above the form, scrolled into view
    await bar.click()
    const result = page.getByRole("region", { name: "Result" })
    await expect(result).toBeInViewport()
    await expect(page.getByRole("img", { name: "Generated image" })).toBeVisible({ timeout: 20_000 })
    await expect(page.getByRole("listbox", { name: "History" }).getByRole("option")).toHaveCount(1)
  })

  test("the image viewer's bar fits a phone: one-line counter, the rarer actions in a menu @phone", async ({ page }) => {
    await page.goto("/#/gallery")
    const grid = page.getByRole("list", { name: "Images" })
    await grid.getByRole("button").first().click()
    const viewer = page.getByRole("dialog", { name: "Image viewer" })
    await expect(viewer).toBeVisible()
    const counter = viewer.getByText(/^\d+ of \d+$/)
    await expect(counter).toBeVisible()
    const box = (await counter.boundingBox())!
    const lineHeight = await counter.evaluate((element) => parseFloat(getComputedStyle(element).lineHeight))
    expect(box.height).toBeLessThan(lineHeight * 1.5)
    // every control of the bar is inside the screen
    const width = page.viewportSize()!.width
    for (const button of await viewer.getByRole("button").all()) {
      if (!(await button.isVisible())) continue
      const rect = (await button.boundingBox())!
      expect(rect.x + rect.width, (await button.getAttribute("aria-label")) ?? "").toBeLessThanOrEqual(width)
    }
    await viewer.getByRole("button", { name: "More actions" }).click()
    await expect(page.getByRole("menuitem", { name: "Copy generation parameters" })).toBeVisible()
  })

  test("the prompt upsampler's footer stacks full-width buttons on a phone @phone", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 })
    await open(page)
    await setPrompt(page, "orange cat")
    const openDialog = async () => {
      await page.getByRole("button", { name: "Upsample prompt (PUP)" }).click()
      const dialog = page.getByRole("dialog", { name: "Upsample prompt (PUP)" })
      await expect(dialog).toBeVisible()
      // measured once it has zoomed in: its scale would shrink each box by a different moment's amount
      await expect.poll(() => dialog.evaluate((element) => element.getAnimations({ subtree: true }).filter((animation) => animation.playState === "running").length)).toBe(0)
      return dialog
    }
    /** The footer's buttons, top to bottom: one column of equal widths across the footer. */
    const expectStacked = async (dialog: Locator, names: string[]) => {
      const footer = dialog.locator("[data-slot=dialog-footer]")
      const boxes = []
      for (const name of names) boxes.push((await footer.getByRole("button", { name, exact: true }).boundingBox())!)
      const width = (await footer.boundingBox())!.width
      for (const [index, box] of boxes.entries()) {
        expect(Math.abs(box.width - boxes[0]!.width), names[index]).toBeLessThanOrEqual(1)
        expect(box.width, names[index]).toBeGreaterThan(width * 0.8)
        if (index > 0) expect(box.y, names[index]).toBeGreaterThanOrEqual(boxes[index - 1]!.y + boxes[index - 1]!.height)
      }
    }
    let dialog = await openDialog()
    await dialog.getByRole("button", { name: "Upsample", exact: true }).click()
    await expect(dialog.getByRole("button", { name: "Apply", exact: true })).toBeEnabled({ timeout: 15_000 })
    // the main action on top, as every dialog footer stacks on a phone
    await expectStacked(dialog, ["Apply", "Close"])
    await dialog.getByRole("button", { name: "Apply", exact: true }).click()
    await expect(dialog).toBeHidden()
    dialog = await openDialog()
    await expectStacked(dialog, ["Close", "Revert"])
  })

  test("a touch-only tablet shows no keyboard hints, even where a wide screen has room for them @phone", async ({ page }) => {
    // tablet width: the `sm`/`2xl` breakpoints would show the hints; the coarse pointer hides them
    await page.setViewportSize({ width: 1366, height: 1024 })
    expect(await page.evaluate(() => matchMedia("(any-pointer: fine)").matches)).toBe(false)
    for (const route of ["txt2img", "extras", "settings"]) {
      await page.goto(`/#/${route}`)
      const main = page.getByRole("main")
      await expect(main).toBeVisible()
      await expect(main.locator("[aria-busy=true]")).toHaveCount(0)
      await expect(page.getByRole("button").first()).toBeVisible()
      await expect(page.locator("kbd:visible"), route).toHaveCount(0)
    }
    await open(page)
    const prompt = await setPrompt(page, "x")
    await prompt.press("Backspace") // the placeholder shows in an empty prompt
    await expect(page.locator(".cm-placeholder").first()).toHaveText("Prompt")
  })
})
