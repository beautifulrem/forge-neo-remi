import { describe, expect, it } from "vitest"
import { IDLE, isBusy, phaseOf, reduce, type RunEffect, type RunEvent, type RunOptions, type RunState } from "./run-machine"

const restart: RunOptions = { interruptOnly: false }

/** Feeds events in order; returns the final state and every effect produced. */
function run(events: RunEvent[], options: RunOptions = restart, from: RunState = IDLE) {
  let state = from
  const effects: RunEffect[] = []
  for (const event of events) {
    const [next, produced] = reduce(state, event, options)
    state = next
    effects.push(...produced)
  }
  return { state, effects, phase: phaseOf(state) }
}

const submits = (effects: RunEffect[]) => effects.filter((e) => e.type === "submit").length

describe("run machine", () => {
  it("upscales a result with one job of its own (the ✨ button)", () => {
    const source = { fileId: "out-1", key: "a:0" }
    const { state, effects, phase } = run([{ type: "upscale", source }])
    expect(phase).toBe("submitting")
    expect(effects).toEqual([{ type: "submit", upscale: source }])
    const done = run([{ type: "submitted", jobIds: ["u"] }, { type: "started", jobId: "u" }, { type: "finished", jobId: "u", outcome: "completed" }], restart, state)
    expect(done.phase).toBe("idle")
    expect(submits(done.effects)).toBe(0)
  })

  it("goes idle → submitting → queued → running → idle", () => {
    expect(phaseOf(IDLE)).toBe("idle")
    expect(run([{ type: "generate" }]).phase).toBe("submitting")
    expect(run([{ type: "generate" }, { type: "submitted", jobIds: ["a"] }]).phase).toBe("queued")
    expect(run([{ type: "generate" }, { type: "submitted", jobIds: ["a"] }, { type: "started", jobId: "a" }]).phase).toBe("running")
    const done = run([
      { type: "generate" },
      { type: "submitted", jobIds: ["a"] },
      { type: "started", jobId: "a" },
      { type: "finished", jobId: "a", outcome: "completed" },
    ])
    expect(done.phase).toBe("idle")
    expect(submits(done.effects)).toBe(1)
  })

  it("queues another job when Generate is pressed while one runs", () => {
    const { state, effects } = run([
      { type: "generate" },
      { type: "submitted", jobIds: ["a"] },
      { type: "started", jobId: "a" },
      { type: "generate" },
      { type: "submitted", jobIds: ["b"] },
    ])
    expect(state.jobs).toEqual(["a", "b"])
    expect(submits(effects)).toBe(2)
  })

  it("ignores events of other clients' jobs", () => {
    const { state } = run([{ type: "started", jobId: "x" }, { type: "finished", jobId: "x", outcome: "completed" }])
    expect(state).toEqual(IDLE)
  })

  describe("a double click on Generate", () => {
    const keyOf = (effects: RunEffect[]) => effects.filter((e) => e.type === "submit").map((e) => e.key)

    it("sends the second press within 400 ms of a pending one with the first's key: the server queues one job", () => {
      const { state, effects, phase } = run([
        { type: "generate", key: "k1", at: 1000 },
        { type: "generate", key: "k2", at: 1300 },
        { type: "submitted", key: "k1", jobIds: ["a"] },
        { type: "submitted", key: "k1", jobIds: ["a"] },
      ])
      expect(keyOf(effects)).toEqual(["k1", "k1"])
      expect(state).toMatchObject({ jobs: ["a"], pending: 0 })
      expect(phase).toBe("queued")
    })

    it("keeps deliberate presses: a later one, or one after the answer, queues another job", () => {
      expect(keyOf(run([{ type: "generate", key: "k1", at: 1000 }, { type: "generate", key: "k2", at: 1400 }]).effects)).toEqual(["k1", "k2"])
      const answered = run([{ type: "generate", key: "k1", at: 1000 }, { type: "submitted", key: "k1", jobIds: ["a"] }, { type: "generate", key: "k2", at: 1100 }])
      expect(keyOf(answered.effects)).toEqual(["k1", "k2"])
    })

    it("compares with the first press, not the one before", () => {
      const { effects } = run([
        { type: "generate", key: "k1", at: 1000 },
        { type: "generate", key: "k2", at: 1300 },
        { type: "generate", key: "k3", at: 1600 },
      ])
      expect(keyOf(effects)).toEqual(["k1", "k1", "k3"])
    })

    it("a repeated answer after the job ended does not bring it back", () => {
      const { state, phase } = run([
        { type: "generate", key: "k1", at: 1000 },
        { type: "generate", key: "k2", at: 1100 },
        { type: "submitted", key: "k1", jobIds: ["a"] },
        { type: "started", jobId: "a" },
        { type: "finished", jobId: "a", outcome: "completed" },
        { type: "submitted", key: "k1", jobIds: ["a"] },
      ])
      expect(state).toMatchObject({ jobs: [], pending: 0 })
      expect(phase).toBe("idle")
    })

    it("an interrupt while both are pending cancels the job once", () => {
      const { state, effects } = run([
        { type: "generate", key: "k1", at: 1000 },
        { type: "generate", key: "k2", at: 1100 },
        { type: "interrupt" },
        { type: "submitted", key: "k1", jobIds: ["a"] },
        { type: "submitted", key: "k1", jobIds: ["a"] },
      ])
      expect(effects.filter((e) => e.type === "cancel")).toEqual([{ type: "cancel", jobId: "a" }])
      expect(state).toMatchObject({ jobs: [], pending: 0, dropPending: 0 })
    })

    it.each([1100, 1600])("keeps a new press at %i when it answers before the interrupted one", (at) => {
      const { state, effects } = run([
        { type: "generate", key: "old", at: 1000 },
        { type: "interrupt" },
        { type: "generate", key: "new", at },
        { type: "submitted", key: "new", jobIds: ["b"] },
        { type: "submitted", key: "old", jobIds: ["a"] },
      ])
      expect(keyOf(effects)).toEqual(["old", "new"])
      expect(effects.filter((e) => e.type === "cancel")).toEqual([{ type: "cancel", jobId: "a" }])
      expect(state).toMatchObject({ jobs: ["b"], pending: 0, dropPending: 0, presses: [] })
    })

    it("a rejected new press does not use up an older press's cancellation", () => {
      const { state, effects } = run([
        { type: "generate", key: "old", at: 1000 },
        { type: "interrupt" },
        { type: "generate", key: "new", at: 1600, runs: 3 },
        { type: "rejected", key: "new" },
        { type: "submitted", key: "old", jobIds: ["a"] },
      ])
      expect(effects.filter((e) => e.type === "cancel")).toEqual([{ type: "cancel", jobId: "a" }])
      expect(state).toMatchObject({ jobs: [], pending: 0, dropPending: 0, repeatLeft: 0 })
    })

    it("a rejected first request leaves the second, same-key one to answer", () => {
      const { state } = run([
        { type: "generate", key: "k1", at: 1000 },
        { type: "generate", key: "k2", at: 1100 },
        { type: "rejected", key: "k1" },
        { type: "submitted", key: "k1", jobIds: ["a"] },
      ])
      expect(state).toMatchObject({ jobs: ["a"], pending: 0 })
    })

    it("a repeated answer after the job ended does not hold up the runs left", () => {
      const { state, effects } = run([
        { type: "generate", runs: 3, key: "k1", at: 1000 },
        { type: "generate", runs: 3, key: "k2", at: 1100 },
        { type: "submitted", key: "k1", jobIds: ["a"] },
        { type: "started", jobId: "a" },
        { type: "finished", jobId: "a", outcome: "completed" },
        { type: "submitted", key: "k1", jobIds: ["a"] },
      ])
      expect(keyOf(effects)).toEqual(["k1", "k1", undefined])
      expect(state).toMatchObject({ repeatLeft: 1, pending: 1, jobs: [], presses: [] })
    })

    it("a press refused by both of its requests is one rejection", () => {
      const { state } = run([
        { type: "generate", key: "k1", at: 1000 },
        { type: "generate", key: "k2", at: 1100 },
        { type: "generate", key: "k3", at: 2000 },
        { type: "rejected", key: "k1" },
        { type: "rejected", key: "k1" },
      ])
      expect(state).toMatchObject({ pending: 1, presses: [{ key: "k3", requests: 1, answered: false }] })
    })

    it("never reuses a press's key for the loops' own submits", () => {
      const { effects } = run([
        { type: "forever", on: true },
        { type: "submitted", jobIds: ["a"] },
        { type: "generate", key: "k1", at: 1000 },
        { type: "submitted", key: "k1", jobIds: ["b"] },
        { type: "finished", jobId: "a", outcome: "completed" },
        { type: "finished", jobId: "b", outcome: "completed" },
      ])
      expect(keyOf(effects)).toEqual([undefined, "k1", undefined])
    })
  })

  it("rejected submits end forever and repeats", () => {
    const { state, phase } = run([{ type: "forever", on: true }, { type: "rejected" }])
    expect(phase).toBe("idle")
    expect(state.forever).toBe(false)
  })

  describe("Ctrl/Cmd+Enter", () => {
    const running = run([{ type: "generate" }, { type: "submitted", jobIds: ["a"] }, { type: "started", jobId: "a" }]).state

    it("generates when nothing of this form runs", () => {
      expect(run([{ type: "shortcut" }]).effects).toEqual([{ type: "submit" }])
    })

    it("a second press while the first submit is in flight queues no duplicate", () => {
      const { state, effects } = run([{ type: "shortcut" }, { type: "shortcut" }])
      expect(submits(effects)).toBe(1)
      expect(state.pending).toBe(1)
    })

    it("interrupts the running job and generates again once it has ended", () => {
      const interrupted = run([{ type: "shortcut" }], restart, running)
      expect(interrupted.effects).toEqual([{ type: "interrupt", jobId: "a", attempt: 1 }])
      expect(interrupted.phase).toBe("interrupting")
      const after = run([{ type: "finished", jobId: "a", outcome: "interrupted" }], restart, interrupted.state)
      expect(after.effects).toEqual([{ type: "submit" }])
      expect(after.phase).toBe("submitting")
    })

    it("only interrupts with ctrl_enter_interrupt", () => {
      const options = { interruptOnly: true }
      const interrupted = run([{ type: "shortcut" }], options, running)
      const after = run([{ type: "finished", jobId: "a", outcome: "interrupted" }], options, interrupted.state)
      expect(after.effects).toEqual([])
      expect(after.phase).toBe("idle")
    })
  })

  describe("interrupt and skip", () => {
    it("interrupts the running job and cancels this form's queued ones", () => {
      const { state, effects } = run([
        { type: "generate" },
        { type: "submitted", jobIds: ["a"] },
        { type: "generate" },
        { type: "submitted", jobIds: ["b"] },
        { type: "started", jobId: "a" },
        { type: "interrupt" },
      ])
      expect(effects.slice(-2)).toEqual([
        { type: "cancel", jobId: "b" },
        { type: "interrupt", jobId: "a", attempt: 1 },
      ])
      expect(state.jobs).toEqual(["a"])
      expect(phaseOf(state)).toBe("interrupting")
    })

    it("cancels a job whose submit was in flight when interrupted", () => {
      const { state, effects } = run([{ type: "generate" }, { type: "interrupt" }, { type: "submitted", jobIds: ["late"] }])
      expect(effects.at(-1)).toEqual({ type: "cancel", jobId: "late" })
      expect(isBusy(state)).toBe(false)
    })

    it("cancels every submit in flight, not just the first to answer", () => {
      // "Queue another" twice while a job runs, then Interrupt before either POST answered.
      const running = run([{ type: "generate" }, { type: "submitted", jobIds: ["a"] }, { type: "started", jobId: "a" }]).state
      const { state, effects } = run(
        [
          { type: "generate" },
          { type: "generate" },
          { type: "interrupt" },
          { type: "submitted", jobIds: ["b"] },
          { type: "submitted", jobIds: ["c1", "c2"] },
          { type: "finished", jobId: "a", outcome: "interrupted" },
        ],
        restart,
        running,
      )
      expect(effects.filter((e) => e.type === "cancel")).toEqual([
        { type: "cancel", jobId: "b" },
        { type: "cancel", jobId: "c1" },
        { type: "cancel", jobId: "c2" },
      ])
      expect(state.jobs).toEqual([])
      expect(phaseOf(state)).toBe("idle")
    })

    it("a submit answered after the interrupt does not stay busy when another was rejected", () => {
      const { state } = run([{ type: "generate" }, { type: "generate" }, { type: "interrupt" }, { type: "rejected" }, { type: "submitted", jobIds: ["x"] }])
      expect(state).toMatchObject({ pending: 0, dropPending: 0, jobs: [] })
    })

    it("skip acts on the running job only", () => {
      expect(run([{ type: "skip" }]).effects).toEqual([])
      const { effects } = run([{ type: "generate" }, { type: "submitted", jobIds: ["a"] }, { type: "started", jobId: "a" }, { type: "skip" }])
      expect(effects.at(-1)).toEqual({ type: "skip", jobId: "a" })
    })

    it("rolls back interrupting and restart on interrupt-failed for the running job", () => {
      const started = run([{ type: "generate" }, { type: "submitted", jobIds: ["a"] }, { type: "started", jobId: "a" }]).state
      const interrupting = run([{ type: "shortcut" }], restart, started).state
      expect(phaseOf(interrupting)).toBe("interrupting")
      expect(interrupting.restart).toBe(true)

      // stale failure for another job is ignored
      const ignored = run([{ type: "interrupt-failed", jobId: "other", attempt: interrupting.interruptAttempt }], restart, interrupting)
      expect(ignored.state).toBe(interrupting)

      const rolledBack = run([{ type: "interrupt-failed", jobId: "a", attempt: interrupting.interruptAttempt }], restart, interrupting)
      expect(rolledBack.phase).toBe("running")
      expect(rolledBack.state.interrupting).toBe(false)
      expect(rolledBack.state.restart).toBe(false)
      // when the job later finishes, it does not restart
      const after = run([{ type: "finished", jobId: "a", outcome: "completed" }], restart, rolledBack.state)
      expect(after.effects).toEqual([])
      expect(after.phase).toBe("idle")
    })

    it("sends one interrupt while already interrupting and ignores stale interrupt-failed attempts", () => {
      const started = run([{ type: "generate" }, { type: "submitted", jobIds: ["a"] }, { type: "started", jobId: "a" }]).state
      const first = run([{ type: "shortcut" }], restart, started)
      const second = run([{ type: "shortcut" }], restart, first.state)
      expect(first.effects).toEqual([{ type: "interrupt", jobId: "a", attempt: 1 }])
      expect(second.effects).toEqual([])
      expect(second.state.interruptAttempt).toBe(1)
      expect(second.state.interrupting).toBe(true)
      expect(second.state.restart).toBe(true)

      // First attempt fails, user retries with attempt 2, then a stale failure from attempt 1 arrives.
      const rolledBack = run([{ type: "interrupt-failed", jobId: "a", attempt: 1 }], restart, second.state)
      const retried = run([{ type: "shortcut" }], restart, rolledBack.state)
      expect(retried.effects).toEqual([{ type: "interrupt", jobId: "a", attempt: 2 }])
      const afterStaleFailure = run([{ type: "interrupt-failed", jobId: "a", attempt: 1 }], restart, retried.state)
      expect(afterStaleFailure.state).toBe(retried.state)

      // Finishing the interrupted job still submits the replacement promised by the shortcut.
      const afterFinish = run([{ type: "finished", jobId: "a", outcome: "interrupted" }], restart, afterStaleFailure.state)
      expect(afterFinish.effects).toEqual([{ type: "submit" }])
    })

    it("restores queued jobs on cancel-failed without duplicates and unlocks when the running job finishes", () => {
      const interrupted = run([
        { type: "generate" },
        { type: "submitted", jobIds: ["a"] },
        { type: "generate" },
        { type: "submitted", jobIds: ["b"] },
        { type: "started", jobId: "a" },
        { type: "interrupt" },
      ]).state
      expect(interrupted.jobs).toEqual(["a"])

      const restored = run([{ type: "cancel-failed", jobId: "b" }], restart, interrupted)
      expect(restored.state.jobs).toEqual(["a", "b"])
      // duplicate cancel-failed is a no-op
      expect(run([{ type: "cancel-failed", jobId: "b" }], restart, restored.state).state).toBe(restored.state)

      // once the running job finishes, interrupting clears so the remaining queued job can be retried
      const afterFinish = run([{ type: "finished", jobId: "a", outcome: "interrupted" }], restart, restored.state)
      expect(afterFinish.state.jobs).toEqual(["b"])
      expect(afterFinish.state.interrupting).toBe(false)
      expect(afterFinish.phase).toBe("queued")
    })

    it("does not restore a job on late cancel-failed if it finished or settled while cancellation was in flight", () => {
      const interrupted = run([
        { type: "generate" },
        { type: "submitted", jobIds: ["b"] },
        { type: "generate" },
        { type: "submitted", jobIds: ["c"] },
        { type: "interrupt" },
      ]).state
      expect(interrupted.jobs).toEqual([])
      expect(interrupted.cancelling).toEqual(["b", "c"])

      // b finishes via WS before its DELETE settles; c settles cleanly via cancel-settled.
      const settled = run(
        [
          { type: "finished", jobId: "b", outcome: "completed" },
          { type: "cancel-settled", jobId: "c" },
        ],
        restart,
        interrupted,
      ).state
      expect(settled.cancelling).toEqual([])
      expect(settled.cancelOrder).toEqual([])

      // Late cancel-failed events must not re-add either job.
      const afterLateFailures = run(
        [
          { type: "cancel-failed", jobId: "b" },
          { type: "cancel-failed", jobId: "c" },
        ],
        restart,
        settled,
      )
      expect(afterLateFailures.state.jobs).toEqual([])
      expect(afterLateFailures.phase).toBe("idle")
    })

    it("restores failed cancels in original queue order even when failures arrive in reverse order", () => {
      const interrupted = run([
        { type: "generate" },
        { type: "submitted", jobIds: ["b"] },
        { type: "generate" },
        { type: "submitted", jobIds: ["c"] },
        { type: "interrupt" },
      ]).state
      expect(interrupted.jobs).toEqual([])

      const afterReverseFailures = run(
        [
          { type: "cancel-failed", jobId: "c" },
          { type: "cancel-failed", jobId: "b" },
        ],
        restart,
        interrupted,
      )
      expect(afterReverseFailures.state.jobs).toEqual(["b", "c"])
      expect(afterReverseFailures.state.cancelling).toEqual([])
      expect(afterReverseFailures.state.cancelOrder).toEqual([])
    })
  })

  describe("forever and repeat", () => {
    it("generate forever resubmits after every finished job until stopped", () => {
      const first = run([{ type: "forever", on: true }, { type: "submitted", jobIds: ["a"] }, { type: "finished", jobId: "a", outcome: "completed" }])
      expect(submits(first.effects)).toBe(2)
      expect(first.state.forever).toBe(true)
      const stopped = run([{ type: "submitted", jobIds: ["b"] }, { type: "forever", on: false }, { type: "finished", jobId: "b", outcome: "completed" }], restart, first.state)
      expect(submits(stopped.effects)).toBe(0)
      expect(stopped.phase).toBe("idle")
    })

    it("turning forever on while busy waits for the current job", () => {
      const busy = run([{ type: "generate" }, { type: "submitted", jobIds: ["a"] }])
      const on = run([{ type: "forever", on: true }], restart, busy.state)
      expect(on.effects).toEqual([])
      expect(run([{ type: "finished", jobId: "a", outcome: "completed" }], restart, on.state).effects).toEqual([{ type: "submit" }])
    })

    it("interrupt and failures end forever", () => {
      const forever = run([{ type: "forever", on: true }, { type: "submitted", jobIds: ["a"] }, { type: "started", jobId: "a" }])
      expect(run([{ type: "interrupt" }, { type: "finished", jobId: "a", outcome: "interrupted" }], restart, forever.state).state.forever).toBe(false)
      const failed = run([{ type: "finished", jobId: "a", outcome: "failed" }], restart, forever.state)
      expect(failed.state.forever).toBe(false)
      expect(submits(failed.effects)).toBe(0)
    })

    it("repeat N submits N times, one after another", () => {
      let { state, effects } = run([{ type: "generate", runs: 3 }])
      expect(state.repeatLeft).toBe(2)
      for (const id of ["a", "b", "c"]) {
        const step = run([{ type: "submitted", jobIds: [id] }, { type: "finished", jobId: id, outcome: "completed" }], restart, state)
        state = step.state
        effects = [...effects, ...step.effects]
      }
      expect(submits(effects)).toBe(3)
      expect(phaseOf(state)).toBe("idle")
    })

    it("skip keeps the repeats going; stop-repeats ends them", () => {
      const started = run([{ type: "generate", runs: 3 }, { type: "submitted", jobIds: ["a"] }, { type: "started", jobId: "a" }, { type: "skip" }])
      expect(started.state.repeatLeft).toBe(2)
      const stopped = run([{ type: "stop-repeats" }, { type: "finished", jobId: "a", outcome: "completed" }], restart, started.state)
      expect(submits(stopped.effects)).toBe(0)
    })

    it.each(["submitted", "rejected", "running"] as const)("keeps a new forever loop when a local interrupt settles (%s)", (response) => {
      const job = { type: "submitted", jobIds: ["old"] } as const
      const before: RunEvent[] = [{ type: "generate" }]
      if (response === "running") before.push(job, { type: "started", jobId: "old" })
      const done = run([
        ...before,
        { type: "interrupt" },
        { type: "forever", on: true },
        response === "running" ? { type: "finished", jobId: "old", outcome: "interrupted" } : response === "rejected" ? { type: "rejected" } : job,
      ])
      expect(done.state).toMatchObject({ forever: true, pending: 1, dropPending: 0, jobs: [] })
      expect(submits(done.effects)).toBe(2)
      if (response === "submitted") expect(done.effects.at(-2)).toEqual({ type: "cancel", jobId: "old" })
    })

    it("stops repeats on an external interruption even if another tracked job finishes later", () => {
      const { state, effects } = run([
        { type: "generate", runs: 3 },
        { type: "submitted", jobIds: ["a", "b"] },
        { type: "finished", jobId: "a", outcome: "interrupted" },
        { type: "finished", jobId: "b", outcome: "completed" },
      ])
      expect(state.repeatLeft).toBe(0)
      expect(submits(effects)).toBe(1)
    })

    it("external interrupts stop forever and repeat loops without submitting again", () => {
      const forever = run([{ type: "forever", on: true }, { type: "submitted", jobIds: ["a"] }, { type: "started", jobId: "a" }])
      const interruptedForever = run([{ type: "finished", jobId: "a", outcome: "interrupted" }], restart, forever.state)
      expect(interruptedForever.state.forever).toBe(false)
      expect(interruptedForever.state.repeatLeft).toBe(0)
      expect(interruptedForever.phase).toBe("idle")
      expect(submits(interruptedForever.effects)).toBe(0)

      const repeat = run([{ type: "generate", runs: 3 }, { type: "submitted", jobIds: ["b"] }, { type: "started", jobId: "b" }])
      const interruptedRepeat = run([{ type: "finished", jobId: "b", outcome: "interrupted" }], restart, repeat.state)
      expect(interruptedRepeat.state.forever).toBe(false)
      expect(interruptedRepeat.state.repeatLeft).toBe(0)
      expect(interruptedRepeat.phase).toBe("idle")
      expect(submits(interruptedRepeat.effects)).toBe(0)
    })
  })

  it("restores jobs found after a reload", () => {
    const { state, phase } = run([{ type: "restore", jobs: ["a", "b"], running: "a" }])
    expect(state.jobs).toEqual(["a", "b"])
    expect(phase).toBe("running")
  })

  it("resumes Generate forever after a reload while its job is in flight, not once the loop has ended", () => {
    const restored = run([{ type: "restore", jobs: ["a"], running: "a" }, { type: "resume", forever: true, repeatLeft: 0 }])
    expect(restored.state.forever).toBe(true)
    expect(restored.effects).toEqual([])
    // The restored job finishing queues the next run.
    expect(submits(run([{ type: "finished", jobId: "a", outcome: "completed" }], restart, restored.state).effects)).toBe(1)
    // Nothing in flight any more (it finished while the page was away): no new run, the loop is over.
    const ended = run([{ type: "resume", forever: true, repeatLeft: 2 }])
    expect(ended.state).toEqual(IDLE)
    expect(ended.effects).toEqual([])
  })

  it("resumes the runs left of Generate several times after a reload", () => {
    const restored = run([{ type: "restore", jobs: ["a"], running: null }, { type: "resume", forever: false, repeatLeft: 2 }])
    expect(restored.state.repeatLeft).toBe(2)
    const next = run([{ type: "finished", jobId: "a", outcome: "completed" }], restart, restored.state)
    expect(submits(next.effects)).toBe(1)
    expect(next.state.repeatLeft).toBe(1)
  })
})
