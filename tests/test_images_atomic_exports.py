"""Regression tests for atomic video and ``.txt`` sidecar exports in ``modules/images.py``."""

from __future__ import annotations

import errno
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def _make_opts(outdir: Path, *, container: str = "mp4", save_txt: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        outdir_samples=str(outdir),
        outdir_videos=str(outdir),
        video_container=container,
        samples_filename_pattern="[seed]",
        save_to_dirs=False,
        save_images_add_number=False,
        save_txt=save_txt,
        video_crf=16,
        video_preset="fast",
        video_profile="main",
    )


def _make_processing(seed: int = 42, prompt: str = "test prompt") -> SimpleNamespace:
    return SimpleNamespace(
        seeds=[seed],
        prompts=[prompt],
        steps=20,
        cfg_scale=7.0,
        sampler_name="Euler",
        width=16,
        height=16,
        sd_model_name="model",
        sd_model_hash="0000000000",
        all_seeds=[seed],
        all_prompts=[prompt],
        styles=[],
        batch_size=1,
        n_iter=1,
    )


def _make_frames(count: int = 2) -> list[np.ndarray]:
    return [np.zeros((4, 4, 3), dtype=np.uint8) for _ in range(count)]


class _FakeStdin:
    def __init__(self, *, write_exc: BaseException | None = None, close_exc: BaseException | None = None) -> None:
        self._write_exc = write_exc
        self._close_exc = close_exc
        self.writes = 0
        self.closed = False

    def write(self, data: bytes) -> int:
        self.writes += 1
        if self._write_exc is not None:
            raise self._write_exc
        return len(data)

    def close(self) -> None:
        self.closed = True
        if self._close_exc is not None:
            exc = self._close_exc
            self._close_exc = None
            raise exc


class _FakePopen:
    def __init__(
        self,
        cmd: list[str],
        *,
        returncode: int = 0,
        payload: bytes = b"ENCODED_VIDEO_BYTES",
        write_exc: BaseException | None = None,
        close_exc: BaseException | None = None,
        alive_until_killed: bool = False,
    ) -> None:
        self.cmd = cmd
        self.out_path = Path(cmd[-1])
        self._returncode = returncode
        self._alive_until_killed = alive_until_killed
        self.stdin = _FakeStdin(write_exc=write_exc, close_exc=close_exc)
        self.killed = False
        self.waited = False
        # Simulate ffmpeg opening and writing to its output argument immediately.
        self.out_path.write_bytes(payload)

    def poll(self) -> int | None:
        if self._alive_until_killed and not self.killed:
            return None
        return self._returncode if self.waited or self.killed else None

    def kill(self) -> None:
        self.killed = True
        self._returncode = -9

    def wait(self) -> int:
        self.waited = True
        return self._returncode


def test_save_video_preserves_existing_file_on_ffmpeg_nonzero_exit_and_retries_cleanly(tmp_path, monkeypatch):
    from modules import images

    monkeypatch.setattr(images, "opts", _make_opts(tmp_path, container="mp4", save_txt=True))
    target = tmp_path / "42.mp4"
    sidecar = tmp_path / "42.txt"
    original_video = b"ORIGINAL_VALID_MP4_BYTES"
    original_sidecar = b"original prompt\n"
    target.write_bytes(original_video)
    sidecar.write_bytes(original_sidecar)

    seen_cmds: list[list[str]] = []

    def _failing_popen(cmd, stdin=None):
        seen_cmds.append(list(cmd))
        return _FakePopen(cmd, returncode=1, payload=b"PARTIAL_MOOV_TRUNCATED")

    monkeypatch.setattr(images.subprocess, "Popen", _failing_popen)

    with pytest.raises(RuntimeError, match="ffmpeg failed with exit status 1"):
        images.save_video(_make_processing(seed=42), _make_frames(), info="new prompt")

    # ffmpeg must have written to a hidden sibling temp file preserving .mp4, never directly to target.
    staged = Path(seen_cmds[0][-1])
    assert staged.parent == tmp_path
    assert staged != target
    assert staged.name.startswith(".42.")
    assert staged.name.endswith(".tmp.mp4")

    # Pre-existing target and sidecar must be untouched and no temporary files left behind.
    assert target.read_bytes() == original_video
    assert sidecar.read_bytes() == original_sidecar
    assert sorted(p.name for p in tmp_path.iterdir()) == ["42.mp4", "42.txt"]

    # Clean retry succeeds and atomically replaces both video and sidecar.
    new_video = b"COMPLETE_RETRY_MP4_BYTES"
    monkeypatch.setattr(
        images.subprocess,
        "Popen",
        lambda cmd, stdin=None: _FakePopen(cmd, returncode=0, payload=new_video),
    )

    saved = images.save_video(_make_processing(seed=42), _make_frames(), info="new prompt")
    assert saved == str(target)
    assert target.read_bytes() == new_video
    assert sidecar.read_bytes() == b"new prompt\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["42.mp4", "42.txt"]


def test_save_video_broken_pipe_surfaces_ffmpeg_exit_status_and_cleans_temp(tmp_path, monkeypatch):
    from modules import images

    monkeypatch.setattr(images, "opts", _make_opts(tmp_path, container="mkv", save_txt=False))
    target = tmp_path / "7.mkv"
    original_video = b"ORIGINAL_VALID_MKV_BYTES"
    target.write_bytes(original_video)

    seen_cmds: list[list[str]] = []

    def _broken_pipe_popen(cmd, stdin=None):
        seen_cmds.append(list(cmd))
        return _FakePopen(
            cmd,
            returncode=2,
            payload=b"PARTIAL_MKV_STREAM",
            write_exc=BrokenPipeError("broken pipe during write"),
            close_exc=BrokenPipeError("broken pipe during close"),
        )

    monkeypatch.setattr(images.subprocess, "Popen", _broken_pipe_popen)

    with pytest.raises(RuntimeError, match="ffmpeg failed with exit status 2"):
        images.save_video(_make_processing(seed=7), _make_frames(), info="ignored")

    staged = Path(seen_cmds[0][-1])
    assert staged.name.startswith(".7.")
    assert staged.name.endswith(".tmp.mkv")
    assert target.read_bytes() == original_video
    assert [p.name for p in tmp_path.iterdir()] == ["7.mkv"]


def test_save_video_keyboard_interrupt_kills_ffmpeg_and_cleans_temp(tmp_path, monkeypatch):
    from modules import images

    monkeypatch.setattr(images, "opts", _make_opts(tmp_path, container="mp4", save_txt=False))
    target = tmp_path / "99.mp4"
    original_video = b"ORIGINAL_MP4_BEFORE_INTERRUPT"
    target.write_bytes(original_video)

    created_procs: list[_FakePopen] = []

    def _interrupt_popen(cmd, stdin=None):
        proc = _FakePopen(
            cmd,
            returncode=0,
            payload=b"PARTIAL_INTERRUPTED_MP4",
            write_exc=KeyboardInterrupt(),
            alive_until_killed=True,
        )
        created_procs.append(proc)
        return proc

    monkeypatch.setattr(images.subprocess, "Popen", _interrupt_popen)

    with pytest.raises(KeyboardInterrupt):
        images.save_video(_make_processing(seed=99), _make_frames(), info="interrupted")

    assert len(created_procs) == 1
    assert created_procs[0].stdin.closed is True
    assert created_procs[0].killed is True
    assert created_procs[0].waited is True
    assert target.read_bytes() == original_video
    assert [p.name for p in tmp_path.iterdir()] == ["99.mp4"]


def test_write_txt_sidecar_preserves_existing_file_on_enospc_and_retries_cleanly(tmp_path, monkeypatch):
    from modules import images

    monkeypatch.setattr(images, "opts", _make_opts(tmp_path, save_txt=True))
    base = tmp_path / "00001-sample"
    sidecar = tmp_path / "00001-sample.txt"
    original_bytes = b"original prompt metadata\nSteps: 20, Seed: 1\n"
    sidecar.write_bytes(original_bytes)

    real_fdopen = os.fdopen

    class _EnospcFile:
        def __init__(self, inner) -> None:
            self._inner = inner

        def write(self, data: bytes) -> int:
            # Write an 8-byte prefix into the staged temp file, then fail with ENOSPC.
            self._inner.write(data[:8])
            self._inner.flush()
            raise OSError(errno.ENOSPC, "No space left on device")

        def flush(self) -> None:
            self._inner.flush()

        def fileno(self) -> int:
            return self._inner.fileno()

        def __enter__(self) -> _EnospcFile:
            self._inner.__enter__()
            return self

        def __exit__(self, exc_type, exc, tb) -> bool | None:
            return self._inner.__exit__(exc_type, exc, tb)

    def _failing_fdopen(fd, *args, **kwargs):
        return _EnospcFile(real_fdopen(fd, *args, **kwargs))

    monkeypatch.setattr(os, "fdopen", _failing_fdopen)

    with pytest.raises(OSError) as exc_info:
        images._write_txt_sidecar(str(base), "updated prompt café 日本語", folder=str(tmp_path))

    assert exc_info.value.errno == errno.ENOSPC
    assert sidecar.read_bytes() == original_bytes
    assert [p.name for p in tmp_path.iterdir()] == ["00001-sample.txt"]

    # Clean retry succeeds and writes exact UTF-8 bytes with trailing newline.
    monkeypatch.setattr(os, "fdopen", real_fdopen)
    written = images._write_txt_sidecar(str(base), "updated prompt café 日本語", folder=str(tmp_path))
    assert written == str(sidecar)
    assert sidecar.read_bytes() == "updated prompt café 日本語\n".encode("utf-8")
    assert [p.name for p in tmp_path.iterdir()] == ["00001-sample.txt"]
