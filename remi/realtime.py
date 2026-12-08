"""Realtime events between the generation side and the WebSocket hubs.

The generation side (the jobs worker, :class:`ProgressMonitor`,
:class:`PreviewEncoder`) runs on plain threads and publishes to an
:class:`EventBus`; each running server's WebSocket hub subscribes to it and
fans events out to its clients from its own event loop. Nothing here imports
FastAPI or Gradio.

Binary preview frames (architecture.md, "WebSocket"): a little-endian header
``u8 type=1, u8 fmt (1=jpeg, 2=webp), u32 job_seq, u32 step`` followed by the
encoded image.
"""

from __future__ import annotations

import io
import logging
import struct
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

log = logging.getLogger(__name__)

FRAME_PREVIEW = 1
FORMAT_JPEG = 1
FORMAT_WEBP = 2
FORMAT_NAMES = {FORMAT_JPEG: "jpeg", FORMAT_WEBP: "webp"}
_HEADER = struct.Struct("<BBII")
HEADER_SIZE = _HEADER.size

DEFAULT_PREVIEW_FPS = 6.0

INLINE_MAX_PIXELS = {FORMAT_JPEG: 256 * 256, FORMAT_WEBP: 128 * 128}
"""Previews up to this size (by format) are encoded on the thread that assigns
them (about 0.1-1.5 ms) instead of waking the encoder thread; see
:meth:`PreviewEncoder.notify`."""

LISTENING_POLL_S = 1.0
"""How often the encoder looks at the state on its own while the state wakes
it (a client that connects mid-job gets the current preview)."""


@dataclass(frozen=True)
class PreviewFrame:
    fmt: int
    job_seq: int
    step: int
    data: bytes

    @property
    def format_name(self) -> str:
        return FORMAT_NAMES[self.fmt]

    def pack(self) -> bytes:
        return pack_frame(self.fmt, self.job_seq, self.step, self.data)


def pack_frame(fmt: int, job_seq: int, step: int, data: bytes) -> bytes:
    return _HEADER.pack(FRAME_PREVIEW, fmt, job_seq & 0xFFFFFFFF, max(0, step) & 0xFFFFFFFF) + data


class Subscriber(Protocol):
    """Receives events from any thread; must not block."""

    def send_event(self, event: dict[str, Any]) -> None: ...

    def send_frame(self, frame: PreviewFrame) -> None: ...


class EventBus:
    """Thread-safe fan-out of JSON events (``{"type": ..., **fields}``) and
    preview frames to the subscribed hubs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers: list[Subscriber] = []

    def subscribe(self, subscriber: Subscriber) -> Callable[[], None]:
        with self._lock:
            self._subscribers.append(subscriber)

        def unsubscribe() -> None:
            with self._lock:
                if subscriber in self._subscribers:
                    self._subscribers.remove(subscriber)

        return unsubscribe

    def _targets(self) -> list[Subscriber]:
        with self._lock:
            return list(self._subscribers)

    def publish(self, type: str, **fields: Any) -> None:
        event = {"type": type, **fields}
        for subscriber in self._targets():
            try:
                subscriber.send_event(event)
            except Exception:
                log.exception("event subscriber failed")

    def wants_frames(self) -> bool:
        """Whether a subscriber has someone to send previews to (a hub
        without clients says no through its ``wants_frames()``)."""

        return any(getattr(subscriber, "wants_frames", lambda: True)() for subscriber in self._targets())

    def publish_frame(self, frame: PreviewFrame) -> None:
        for subscriber in self._targets():
            try:
                subscriber.send_frame(frame)
            except Exception:
                log.exception("frame subscriber failed")


@dataclass(frozen=True)
class JobRef:
    """The running job as the realtime side sees it."""

    job_id: str
    seq: int
    tab: str
    begun: bool = True
    """``shared.state.begin()`` ran for it (before that the state is the previous job's)"""

    def fields(self) -> dict[str, Any]:
        return {"job_id": self.job_id, "seq": self.seq, "tab": self.tab}


CurrentJob = Callable[[], "JobRef | None"]


def _shared_state() -> Any:
    from modules import shared

    return shared.state


def _shared_opts() -> Any:
    from modules import shared

    return shared.opts


def compute_progress(state: Any, *, base: float = 0.0, now: float | None = None) -> tuple[float, float | None]:
    """Compute ``(progress, eta_seconds)`` from ``state``'s job/step counters."""

    job_count = max(int(state.job_count or 0), 0)
    job_no = int(state.job_no or 0)
    steps = int(state.sampling_steps or 0)
    step = int(state.sampling_step or 0)
    progress = base
    if job_count > 0:
        progress += job_no / job_count
        if steps > 0:
            progress += step / steps / job_count
    progress = max(0.0, min(progress, 1.0))
    eta: float | None = None
    if progress > 0 and state.time_start:
        elapsed = (now if now is not None else time.time()) - state.time_start
        eta = max(elapsed / progress - elapsed, 0.0)
    return progress, eta


def progress_snapshot(state: Any, now: float | None = None) -> dict[str, Any]:
    """Step, ETA and job counters of ``shared.state`` (as ``/internal/progress``
    computes them; ``job_no`` is 0-based)."""

    job_count, job_no = max(int(state.job_count or 0), 0), int(state.job_no or 0)
    steps, step = int(state.sampling_steps or 0), int(state.sampling_step or 0)
    progress, eta = compute_progress(state, now=now)
    return {
        "step": step,
        "steps": steps,
        "job_no": job_no,
        "job_count": job_count,
        "progress": round(progress, 4),
        "eta": round(eta, 2) if eta is not None else None,
        "text": state.textinfo if isinstance(state.textinfo, str) else None,
    }


class _Loop(threading.Thread):
    def __init__(self, name: str) -> None:
        super().__init__(name=name, daemon=True)
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def wait(self, seconds: float) -> bool:
        """Sleep; True once stopped."""

        return self._stop_event.wait(seconds)


class ProgressMonitor(_Loop):
    """Publishes ``job.progress`` whenever the running job's counters change.

    The thread polls every ``interval``; :meth:`publish_now` publishes at once
    (the preview encoder calls it just before a frame goes out, so a step's
    progress and preview reach the hub together, see :class:`PreviewEncoder`)."""

    def __init__(self, bus: EventBus, current_job: CurrentJob, *, interval: float = 0.2, state: Callable[[], Any] | None = None, on_tick: Callable[[], None] | None = None) -> None:
        super().__init__("remi-progress")
        self.bus, self.current_job, self.interval, self.state, self.on_tick = bus, current_job, interval, _shared_state if state is None else state, on_tick
        self._lock = threading.Lock()
        """held while the progress is compared and published (by this thread or :meth:`publish_now`)"""
        self._last: Any = None

    def run(self) -> None:
        while not self.wait(self.interval):
            try:
                if self.on_tick is not None:
                    self.on_tick()
                with self._lock:
                    self._last = self._publish(self._last)
            except Exception:
                log.exception("progress monitor")

    def publish_now(self) -> None:
        """Publishes the running job's progress now if it changed (any thread; never
        blocks: while this thread is publishing, it does it). The next poll finds
        nothing new, so the hub's event loop wakes once for the step instead of
        twice."""

        if not self._lock.acquire(blocking=False):
            return
        try:
            self._last = self._publish(self._last)
        except Exception:
            log.exception("progress monitor")
        finally:
            self._lock.release()

    def tick(self, last: Any) -> Any:
        if self.on_tick is not None:
            self.on_tick()
        return self._publish(last)

    def _publish(self, last: Any) -> Any:
        ref = self.current_job()
        if ref is None:
            return None
        if not ref.begun:  # the state is still the previous job's
            return last
        snapshot = progress_snapshot(self.state())
        if snapshot["job_count"] == 0 and last is not None and last[0] == ref.job_id:
            # The job is finishing (the state's counters are already reset): its
            # job.completed follows; a progress event now would read as 0 %.
            return last
        key = (ref.job_id, snapshot["step"], snapshot["steps"], snapshot["job_no"], snapshot["job_count"], snapshot["text"])
        if key != last:
            self.bus.publish("job.progress", **ref.fields(), **snapshot)
        return key


def preview_format(opts: Any) -> int:
    """JPEG when the live preview format is JPEG, WebP otherwise (PNG previews
    are sent as WebP)."""

    from remi.setting_values import setting

    return FORMAT_JPEG if setting("live_previews_image_format", "jpeg", opts=opts) == "jpeg" else FORMAT_WEBP


_PREVIEW_IMAGE_LOCK = threading.RLock()


def preview_image_lock() -> threading.RLock:
    """Lock serializing animated preview ``seek()``/``save()`` calls across threads."""

    return _PREVIEW_IMAGE_LOCK


def snapshot_preview(state: Any) -> tuple[int, Any, int]:
    """Read ``(id_live_preview, current_image, sampling_step)`` consistently without tearing."""

    id2 = 0
    image: Any = None
    step = 0
    for _ in range(4):
        id1 = getattr(state, "id_live_preview", 0)
        image = getattr(state, "current_image", None)
        step = int(getattr(state, "current_image_sampling_step", 0) or getattr(state, "sampling_step", 0) or 0)
        id2 = getattr(state, "id_live_preview", 0)
        if id1 == id2:
            return id1, image, step
    return id2, image, step


def encode_preview(image: Any, fmt: int, quality: int = 80) -> bytes:
    """One preview frame's image bytes (an animated preview's first frame)."""

    owned: list[Any] = []
    try:
        if getattr(image, "is_animated", False):
            with _PREVIEW_IMAGE_LOCK:
                image.seek(0)
                if hasattr(image, "copy"):
                    image = image.copy()
                    owned.append(image)
        buffer = io.BytesIO()
        if fmt == FORMAT_JPEG:
            if image.mode != "RGB":
                image = image.convert("RGB")
                owned.append(image)
            image.save(buffer, format="JPEG", quality=quality)
        else:
            if image.mode not in ("RGB", "RGBA"):
                image = image.convert("RGB")
                owned.append(image)
            image.save(buffer, format="WEBP", quality=quality, method=0)
        return buffer.getvalue()
    finally:
        for temp in owned:
            temp.close()


def encode_preview_data_uri(image: Any, image_format: str) -> str:
    """Encode a live preview image (or animated GIF) as a ``data:image/...;base64,...`` URI."""

    import base64

    is_video = bool(getattr(image, "is_animated", False))
    fmt = "gif" if is_video else image_format
    buffered = io.BytesIO()
    converted = None
    try:
        if fmt == "png":
            save_kwargs: dict[str, Any] = {"optimize": True} if max(*image.size) <= 256 else {"optimize": False, "compress_level": 1}
        elif fmt == "gif":
            save_kwargs = {"save_all": True, "loop": 0}
        else:
            converted = image.convert("RGB")
            image = converted
            save_kwargs = {}
        if is_video:
            with _PREVIEW_IMAGE_LOCK:
                image.seek(0)
                image.save(buffered, format=fmt, **save_kwargs)
        else:
            image.save(buffered, format=fmt, **save_kwargs)
        return f"data:image/{fmt};base64,{base64.b64encode(buffered.getvalue()).decode('ascii')}"
    finally:
        if converted is not None:
            converted.close()


class PreviewEncoder(_Loop):
    """Encodes only the newest live preview (``shared.state.current_image``),
    at most ``live_preview_fps`` frames per second, while a job runs.

    The state's ``live_preview_listeners`` call :meth:`notify` on the
    generation thread as soon as a preview is assigned. A small preview
    (:data:`INLINE_MAX_PIXELS`: the RGB / Approx NN previews of a few
    dozen pixels a side) whose throttle interval has passed is encoded and
    published right there: about 0.1-0.5 ms on the thread that already holds
    the interpreter, where waking this thread would make the sampler hand the
    GIL over and wait for this thread to be scheduled, which costs much more
    when the machine is busy. Larger previews, and newer ones assigned
    during a throttle wait, wake the thread, which encodes the newest one
    after the wait. A state without that hook is polled every interval.

    ``before_frame`` runs just before each frame is published (the server
    passes :meth:`ProgressMonitor.publish_now`): the step's ``job.progress``
    goes to the hub right before its preview, in the same wake-up of the
    hub's event loop. Each wake-up makes the sampler hand the GIL to the loop
    thread and wait for it to be scheduled; with the progress polled
    separately a served step cost two of them, a step nobody watches one."""

    def __init__(self, bus: EventBus, current_job: CurrentJob, *, state: Callable[[], Any] | None = None, opts: Callable[[], Any] = _shared_opts, before_frame: Callable[[], None] | None = None) -> None:
        super().__init__("remi-preview")
        self.bus, self.current_job, self.state, self.opts, self.before_frame = bus, current_job, _shared_state if state is None else state, opts, before_frame
        self._wake = threading.Event()
        self._listening: list[Callable[[], None]] | None = None
        self._lock = threading.Lock()
        """held while a preview is encoded (by this thread or inline)"""
        self._last: Any = None
        self._ready_at = 0.0
        """monotonic time before which no further frame goes out (the fps throttle)"""

    def interval(self) -> float:
        from remi.setting_values import setting

        # a number of its kind (not NaN, which turned the throttle off, nor 10**400), else the default
        fps = float(setting("live_preview_fps", float(DEFAULT_PREVIEW_FPS), opts=self.opts()) or DEFAULT_PREVIEW_FPS)
        return 1.0 / min(max(fps, 0.5), 30.0)

    def notify(self) -> None:
        """A new preview was assigned (called on the generation thread; never
        blocks): encoded here when it is small and not throttled, else this
        thread is woken."""

        if not self._encode_inline():
            self._wake.set()

    def _encode_inline(self) -> bool:
        if time.monotonic() < self._ready_at or not self._lock.acquire(blocking=False):
            return False  # throttled, or this thread is encoding: it takes the newest next
        try:
            _preview_id, image, _step = snapshot_preview(self.state())
            if image is None or getattr(image, "is_animated", False):
                return False
            if image.width * image.height > INLINE_MAX_PIXELS[preview_format(self.opts())]:
                return False
            self._step()
            return True
        except Exception:
            log.exception("preview encoder")
            return True
        finally:
            self._lock.release()

    def _step(self) -> None:
        """One tick under the lock; starts a throttle interval when a frame went out."""

        key = self.tick(self._last)
        if key is not None and key != self._last:
            self._ready_at = time.monotonic() + self.interval()
        self._last = key

    def stop(self) -> None:
        super().stop()
        self._wake.set()

    def _listen(self) -> None:
        try:
            listeners = getattr(self.state(), "live_preview_listeners", None)
        except Exception:
            return
        if listeners is self._listening or not isinstance(listeners, list):
            return
        self._unlisten()
        listeners.append(self.notify)
        self._listening = listeners

    def _unlisten(self) -> None:
        if self._listening is not None and self.notify in self._listening:
            self._listening.remove(self.notify)
        self._listening = None

    def run(self) -> None:
        try:
            while not self._stop_event.is_set():
                self._listen()
                # woken by notify(); the poll is a fallback (seldom while the state wakes this thread)
                self._wake.wait(LISTENING_POLL_S if self._listening is not None else self.interval())
                self._wake.clear()
                delay = self._ready_at - time.monotonic()
                if delay > 0 and self.wait(delay):  # throttle: the newest preview goes out after the delay
                    break
                try:
                    with self._lock:
                        self._step()
                except Exception:
                    log.exception("preview encoder")
        finally:
            self._unlisten()

    def tick(self, last: Any) -> Any:
        from remi.setting_values import setting

        ref = self.current_job()
        opts = self.opts()
        if ref is None or not setting("live_previews_enable", True, opts=opts):
            return None
        if not self.bus.wants_frames():  # nobody watching: do not encode
            return last
        if not ref.begun:  # the state still holds the previous job's last preview
            return last
        state = self.state()
        preview_id, image, step = snapshot_preview(state)
        key = (ref.job_id, preview_id)
        if key == last or image is None:
            return last
        fmt = preview_format(opts)
        data = encode_preview(image, fmt)
        if self.before_frame is not None:
            try:
                self.before_frame()
            except Exception:
                log.exception("preview encoder: before_frame")
        self.bus.publish_frame(PreviewFrame(fmt, ref.seq, step, data))
        return key
