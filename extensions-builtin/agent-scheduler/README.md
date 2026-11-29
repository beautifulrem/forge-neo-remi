# Agent Scheduler (superseded)

Agent Scheduler's queue, history, bookmarks, and **Enqueue** button are built into Remi WebUI as the **Queue** page (drag-to-reorder, priorities, pause/resume, editing, searchable starred history) and the **Add to queue** button next to Generate (`Ctrl+Shift+Enter` / `⌘⇧Enter` on Generate and Extras pages).

- `/agent-scheduler/v1/*` returns `410 Gone`; use `POST /api/v2/jobs` and `/api/v2/queue/*` (see `docs/remi-webui/architecture.md`).
- This directory keeps only the legacy CLI flags (`--agent-scheduler-sqlite-file`) so existing launch scripts continue working.

## Importing legacy tasks

Open **Queue → ⋯ → Import from Agent Scheduler**. The importer reads `<data>/extension-data/agent-scheduler/task_scheduler.sqlite3` (or `--agent-scheduler-sqlite-file`) read-only and skips previously imported tasks:

- Pending tasks are queued with the queue paused for review.
- Finished tasks move to history with existing output images, bookmarks become stars, and task names are preserved.
- Positional script arguments are mapped to current named params using a restricted loader (plain data, arrays, images only — no code execution); unmappable tail arguments are kept as *not replayable* and listed in the import report.

## Settings of the old extension

Kept settings retain their keys in **Settings → System → Queue** (defined in `modules/shared_options.py`, read by `remi/jobs/queue.py`):

| Setting | In Remi |
|---|---|
| `queue_history_retention_days` | Kept, same choices; starred jobs are kept and the images stay in the gallery. The default is "Keep forever" (it was "30 days"): the history now holds every generation, not only queued tasks, so a default clean-up would delete what you never queued. A saved value is used as it is. |
| `queue_automatic_requeue_failed_task` | Kept: a failed job goes to the end of the queue again, up to 3 attempts in all (the old one retried forever, so a job that always fails kept the queue busy); cancelled and interrupted jobs are not retried. |
| `queue_completion_action` | Kept, same actions (do nothing, stop the WebUI, sleep, hibernate, restart, shut down). It runs once, after the last queued job, and then goes back to "Do nothing", so a restarted WebUI does not shut the computer down again when its first job ends. Settable only from the WebUI, not from the API (`restrict_api`). |

### Not carried over

Checked by `tests/test_remi_server_jobs.py`:

| Setting | Why |
|---|---|
| `queue_paused` | It stored the pause state of the queue. The Queue page's pause / resume does that now, and the state is kept across restarts (the queue's database), so a separate "disable auto-processing" setting would be a second switch for the same thing. |
| `queue_button_hide_checkpoint` | It hid the checkpoint dropdown next to "Enqueue", which never had an effect in Forge Neo: the task got the override `Model hash: <checkpoint>`, and no setting reads that infotext key (the checkpoint's is `Model`), so queued tasks ran with whatever checkpoint was loaded. A queued job runs with the model bar's selection when it starts, as before. The importer keeps the old override on imported tasks, so the job's form shows which checkpoint a task was queued for. |
| `queue_button_placement` | "Add to queue" has one place in every form, next to Generate / Process, in the run controls that stay visible while you scroll; Ctrl+Shift+Enter reaches it from anywhere on the page. |
| `queue_ui_placement` | The queue is its own page, one click away in the navigation, which shows how many jobs wait; the header shows a running job's progress on every page. There is no Gradio tab layout to append it to. |
| `queue_grid_page_size` | The history loads 50 jobs a page as you scroll and only draws the visible rows, so a page size is no longer a speed setting. |
| `queue_keyboard_shortcut` | Replaced by a fixed shortcut, Ctrl+Shift+Enter (⌘⇧Enter on macOS), the Generate shortcut plus Shift. The old default, Ctrl+E (⌘E), is the browser's own shortcut for its search bar in Chrome and Firefox on Windows and Linux, and a remappable shortcut would need its own conflict checks against the prompt editor's keys. |
