from __future__ import annotations

import random
import string
import threading
import time
from collections import OrderedDict
from typing import List

from pydantic import BaseModel, Field

import modules.shared as shared

_lock = threading.Lock()
current_task = None
pending_tasks = OrderedDict()
finished_tasks = []


def start_task(id_task):
    global current_task

    with _lock:
        current_task = id_task
        pending_tasks.pop(id_task, None)


def finish_task(id_task):
    global current_task

    with _lock:
        pending_tasks.pop(id_task, None)
        if current_task == id_task:
            current_task = None

        finished_tasks.append(id_task)
        if len(finished_tasks) > 16:
            finished_tasks.pop(0)


def create_task_id(task_type):
    N = 7
    res = "".join(random.choices(string.ascii_uppercase + string.digits, k=N))
    return f"task({task_type}-{res})"


def add_task_to_queue(id_job):
    with _lock:
        pending_tasks[id_job] = time.time()


class PendingTasksResponse(BaseModel):
    size: int = Field(title="Pending task size")
    tasks: List[str] = Field(title="Pending task ids")


class ProgressRequest(BaseModel):
    id_task: str = Field(default=None, title="Task ID", description="id of the task to get progress for")
    id_live_preview: int = Field(default=-1, title="Live preview image ID", description="id of last received last preview image")
    live_preview: bool = Field(default=True, title="Include live preview", description="boolean flag indicating whether to include the live preview image")


class ProgressResponse(BaseModel):
    active: bool = Field(title="Whether the task is being worked on right now")
    queued: bool = Field(title="Whether the task is in queue")
    completed: bool = Field(title="Whether the task has already finished")
    progress: float | None = Field(default=None, title="Progress", description="The progress with a range of 0 to 1")
    eta: float | None = Field(default=None, title="ETA in secs")
    live_preview: str | None = Field(default=None, title="Live preview image", description="Current live preview; a data: uri")
    id_live_preview: int | None = Field(default=None, title="Live preview image ID", description="Send this together with next request to prevent receiving same image")
    textinfo: str | None = Field(default=None, title="Info text", description="Info text used by WebUI.")


def setup_progress_api(app):
    app.add_api_route("/internal/pending-tasks", get_pending_tasks, methods=["GET"])
    return app.add_api_route("/internal/progress", progressapi, methods=["POST"], response_model=ProgressResponse)


def get_pending_tasks():
    with _lock:
        pending_tasks_ids = list(pending_tasks)
    pending_len = len(pending_tasks_ids)
    return PendingTasksResponse(size=pending_len, tasks=pending_tasks_ids)


def progressapi(req: ProgressRequest):
    with _lock:
        active = req.id_task == current_task
        pending_snapshot = dict(pending_tasks)
        queued = req.id_task in pending_snapshot
        completed = req.id_task in finished_tasks

    if not active:
        textinfo = "Waiting..."
        if queued:
            sorted_queued = sorted(pending_snapshot.keys(), key=lambda x: pending_snapshot[x])
            queue_index = sorted_queued.index(req.id_task)
            textinfo = "In queue: {}/{}".format(queue_index + 1, len(sorted_queued))
        return ProgressResponse(active=active, queued=queued, completed=completed, id_live_preview=-1, textinfo=textinfo)

    from remi.realtime import compute_progress, encode_preview_data_uri, snapshot_preview

    progress, eta = compute_progress(shared.state)

    live_preview = None
    id_live_preview = req.id_live_preview

    if shared.opts.live_previews_enable and req.live_preview:
        snap_id, image, _ = snapshot_preview(shared.state)
        if snap_id != req.id_live_preview and image is not None:
            live_preview = encode_preview_data_uri(image, shared.opts.live_previews_image_format)
            id_live_preview = snap_id

    return ProgressResponse(active=active, queued=queued, completed=completed, progress=progress, eta=eta, live_preview=live_preview, id_live_preview=id_live_preview, textinfo=shared.state.textinfo)
