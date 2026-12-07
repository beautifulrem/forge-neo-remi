"""Pinning tests for config state extension enablement restore and
preserving disabled built-in extensions across restore / initialize_rest."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from remi.testing import webui_state


def _git(*args: str, cwd: Path) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
        env={
            "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@t",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@t",
        },
    )
    return result.stdout.strip()


def _make_ext(extensions, name: str, path: Path, *, enabled: bool = True, is_builtin: bool = False):
    meta = extensions.ExtensionMetadata(str(path), name.lower())
    return extensions.Extension(name, str(path), enabled=enabled, is_builtin=is_builtin, metadata=meta)


def test_restore_extension_config_sets_enabled_and_preserves_disabled_builtins(tmp_path, monkeypatch):
    from modules import config_states, extensions, shared

    with webui_state():
        cfg_file = tmp_path / "config.json"
        monkeypatch.setattr(shared, "config_filename", str(cfg_file))

        ext_builtin_off = _make_ext(extensions, "builtin-off", tmp_path / "builtin" / "builtin-off", enabled=True, is_builtin=True)
        ext_builtin_on = _make_ext(extensions, "builtin-on", tmp_path / "builtin" / "builtin-on", enabled=True, is_builtin=True)
        ext_builtin_unlisted = _make_ext(extensions, "builtin-unlisted", tmp_path / "builtin" / "builtin-unlisted", enabled=False, is_builtin=True)

        user_a_dir = tmp_path / "extensions" / "user-a"
        user_a_dir.mkdir(parents=True)
        (user_a_dir / "README.md").write_text("v1", encoding="utf-8")
        _git("init", "-q", "-b", "main", cwd=user_a_dir)
        _git("add", ".", cwd=user_a_dir)
        _git("commit", "-q", "-m", "v1", cwd=user_a_dir)
        commit_v1 = _git("rev-parse", "HEAD", cwd=user_a_dir)

        ext_user_a = _make_ext(extensions, "user-a", user_a_dir, enabled=False, is_builtin=False)
        ext_user_b = _make_ext(extensions, "user-b", tmp_path / "extensions" / "user-b", enabled=True, is_builtin=False)

        monkeypatch.setattr(
            extensions,
            "extensions",
            [ext_builtin_off, ext_builtin_on, ext_builtin_unlisted, ext_user_a, ext_user_b],
        )
        monkeypatch.setattr(shared.opts, "disabled_extensions", ["builtin-unlisted"], raising=False)

        saved_state = {
            "created_at": 1_700_000_000.0,
            "webui": {},
            "extensions": {
                "builtin-off": {"name": "builtin-off", "enabled": False, "is_builtin": True},
                "builtin-on": {"name": "builtin-on", "enabled": True, "is_builtin": True},
                "user-a": {"name": "user-a", "enabled": True, "is_builtin": False, "commit_hash": commit_v1},
            },
        }
        monkeypatch.setattr(ext_user_a, "fetch_and_reset_hard", lambda commit=None: None)
        monkeypatch.setattr(ext_user_b, "read_info_from_repo", lambda: None)

        config_states.restore_extension_config(saved_state)

        assert ext_builtin_off.enabled is False
        assert ext_builtin_on.enabled is True
        assert ext_builtin_unlisted.enabled is False
        assert ext_user_a.enabled is True
        assert ext_user_b.enabled is False
        assert not hasattr(ext_user_a, "disabled")
        assert not hasattr(ext_user_b, "disabled")
        assert set(shared.opts.disabled_extensions) == {"builtin-off", "builtin-unlisted", "user-b"}


def test_initialize_rest_applies_restored_extension_enablement(tmp_path, monkeypatch):
    from modules import extensions, initialize, sd_samplers, shared

    with webui_state():
        builtin_dir = tmp_path / "extensions-builtin"
        ext_dir = tmp_path / "extensions"
        (builtin_dir / "builtin-core").mkdir(parents=True)
        user_dir = ext_dir / "user-ext"
        user_dir.mkdir(parents=True)
        (user_dir / "a.txt").write_text("v1", encoding="utf-8")
        _git("init", "-q", "-b", "main", cwd=user_dir)
        _git("add", ".", cwd=user_dir)
        _git("commit", "-q", "-m", "v1", cwd=user_dir)
        v1 = _git("rev-parse", "HEAD", cwd=user_dir)

        monkeypatch.setattr(extensions, "extensions_builtin_dir", str(builtin_dir))
        monkeypatch.setattr(extensions, "extensions_dir", str(ext_dir))
        monkeypatch.setattr(shared, "config_filename", str(tmp_path / "config.json"))
        monkeypatch.setattr(shared.opts, "disabled_extensions", ["builtin-core", "user-ext"], raising=False)

        backup_path = tmp_path / "state.json"
        backup_path.write_text(
            json.dumps(
                {
                    "created_at": 1_700_000_000.0,
                    "webui": {},
                    "extensions": {
                        "builtin-core": {"name": "builtin-core", "enabled": False, "is_builtin": True},
                        "user-ext": {"name": "user-ext", "enabled": True, "is_builtin": False, "commit_hash": v1},
                    },
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setattr(shared.opts, "restore_config_state_file", str(backup_path), raising=False)
        monkeypatch.setattr(extensions.Extension, "fetch_and_reset_hard", lambda self, commit=None: None)
        monkeypatch.setattr(sd_samplers, "set_samplers", lambda: None)
        monkeypatch.setattr(shared.cmd_opts, "ui_debug_mode", True, raising=False)

        from modules import scripts

        monkeypatch.setattr(scripts, "load_scripts", lambda: None)

        initialize.initialize_rest()

        by_name = {ext.name: ext for ext in extensions.extensions}
        assert by_name["builtin-core"].enabled is False
        assert by_name["user-ext"].enabled is True
        assert shared.opts.disabled_extensions == ["builtin-core"]
        assert shared.opts.restore_config_state_file == ""


def test_list_config_states_skips_non_finite_and_out_of_range_timestamps(tmp_path, monkeypatch):
    from modules import config_states

    states_dir = tmp_path / "config_states"
    states_dir.mkdir()
    (states_dir / "bad_nan.json").write_text('{"created_at": NaN, "name": "NaNState"}', encoding="utf-8")
    (states_dir / "bad_huge.json").write_text('{"created_at": 1e30, "name": "HugeState"}', encoding="utf-8")
    (states_dir / "bad_bool.json").write_text('{"created_at": true, "name": "BoolState"}', encoding="utf-8")
    (states_dir / "bad_list.json").write_text("[]", encoding="utf-8")
    (states_dir / "valid.json").write_text(json.dumps({"created_at": 1_700_000_000.0, "name": "GoodState"}), encoding="utf-8")

    monkeypatch.setattr(config_states, "config_states_dir", str(states_dir))
    listed = config_states.list_config_states()
    assert len(listed) == 1
    assert next(iter(listed)).startswith("GoodState:")


def test_read_repo_info_covers_normal_detached_bare_and_non_git(tmp_path):
    from remi.extensions_admin import read_repo_info

    plain = tmp_path / "plain"
    plain.mkdir()
    assert read_repo_info(plain) == {"remote": None, "commit_hash": None, "commit_date": None, "branch": None}

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "f.txt").write_text("hi", encoding="utf-8")
    _git("init", "-q", "-b", "main", cwd=repo)
    _git("add", ".", cwd=repo)
    _git("commit", "-q", "-m", "init", cwd=repo)
    head = _git("rev-parse", "HEAD", cwd=repo)

    # Local repo without remote still reports commit + branch cleanly
    info = read_repo_info(repo)
    assert info["remote"] is None
    assert info["commit_hash"] == head
    assert isinstance(info["commit_date"], int) and info["commit_date"] > 0
    assert info["branch"] == "main"

    # Remote URL + detached HEAD
    _git("remote", "add", "origin", "https://example.com/org/ext.git", cwd=repo)
    _git("checkout", "-q", "--detach", "HEAD", cwd=repo)
    detached = read_repo_info(repo)
    assert detached["remote"] == "https://example.com/org/ext.git"
    assert detached["commit_hash"] == head
    assert detached["branch"] is None

    # Bare repo returns empty metadata
    bare = tmp_path / "bare"
    bare.mkdir()
    _git("init", "-q", "--bare", cwd=bare)
    (bare / ".git").write_text("gitdir: .\n", encoding="utf-8")
    assert read_repo_info(bare) == {"remote": None, "commit_hash": None, "commit_date": None, "branch": None}


def test_match_histograms_and_api_underscore_helpers():
    import numpy as np
    from PIL import Image

    from modules.api.models import _underscore
    from modules.processing import apply_color_correction, setup_color_correction

    assert _underscore("DeviceType") == "device_type"
    assert _underscore("HTMLParser") == "html_parser"
    assert _underscore("foo-bar") == "foo_bar"
    assert _underscore("cfg_scale") == "cfg_scale"

    target_img = Image.fromarray(np.full((8, 8, 3), 200, dtype=np.uint8), mode="RGB")
    src_img = Image.fromarray(np.full((8, 8, 3), 50, dtype=np.uint8), mode="RGB")
    corrected = apply_color_correction(setup_color_correction(target_img), src_img)
    assert corrected.size == (8, 8)
    assert np.allclose(np.asarray(corrected), 200, atol=2)


def test_reset_repo_and_restore_webui_reject_flag_injection(tmp_path, monkeypatch):
    import pytest

    from modules import config_states
    from remi import extensions_admin as admin

    monkeypatch.setattr(admin, "_remote_name", lambda _p: "origin")
    for bad in ("--upload-pack=evil", " --evil", "   "):
        with pytest.raises(admin.GitError, match="invalid git ref"):
            admin.reset_repo(tmp_path, "main", bad)

    called = []
    monkeypatch.setattr(admin, "run_git", lambda *a, **kw: called.append(a))
    for bad in (None, "--evil", " --evil", "   "):
        config_states.restore_webui_config({"webui": {"commit_hash": bad}})
    assert called == []


def test_extensions_conftest_keeps_settings_isolated_after_argv_reset():
    import sys

    repo = Path(__file__).resolve().parents[1]
    script = (
        "import importlib.util, pathlib, sys; "
        f"p = pathlib.Path({str(repo / 'extensions-builtin' / 'conftest.py')!r}); "
        "spec = importlib.util.spec_from_file_location('ext_conftest', p); "
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); "
        "m._shared.prepare_imports(); "
        "sys.argv = sys.argv[:1]; "
        "from modules import shared_cmd_options; "
        "print(shared_cmd_options.cmd_opts.ui_settings_file)"
    )
    res = subprocess.run([sys.executable, "-c", script], cwd=repo, capture_output=True, text=True, check=True)
    settings_path = Path(res.stdout.strip().splitlines()[-1]).resolve()
    assert settings_path != (repo / "config.json").resolve()
    assert not settings_path.is_relative_to(repo.resolve())
