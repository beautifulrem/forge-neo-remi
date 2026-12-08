"""Pin the platform fixes of the 2026-11 cross-platform review: Windows command
lines, launcher scripts, scratch folders, SQLite URIs, worker encoding, old
textual inversion files and the Pillow 14 ``getdata`` removal."""

from __future__ import annotations

import ast
import os
import stat
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from modules import paths_internal

ROOT = Path(__file__).resolve().parents[1]


# region COMMANDLINE_ARGS


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (r"--ckpt-dir D:\models\SD --api", ["--ckpt-dir", r"D:\models\SD", "--api"]),
        ('--data-dir "D:\\data\\" --api', ["--data-dir", "D:\\data\\", "--api"]),
        ('--lora-dir "C:\\Program Files\\loras"', ["--lora-dir", "C:\\Program Files\\loras"]),
        ('--x="a b" --y', ["--x=a b", "--y"]),
        ('--empty ""', ["--empty", ""]),
        ("  ", []),
    ],
)
def test_windows_commandline_args_keep_backslashes(value, expected):
    assert paths_internal.split_commandline_args(value, windows=True) == expected


def test_posix_commandline_args_keep_shell_quoting():
    assert paths_internal.split_commandline_args("--data-dir '/a b' --x=\"c d\"", windows=False) == ["--data-dir", "/a b", "--x=c d"]


def test_options_reads_the_command_line_with_the_same_splitter():
    source = (ROOT / "modules/options.py").read_text(encoding="utf-8")
    assert "paths_internal.split_commandline_args(paths_internal.commandline_args)" in source
    assert "shlex.split(paths_internal.commandline_args)" not in source


# region launcher


def _launch_utils_function(name: str, namespace: dict):
    tree = ast.parse((ROOT / "modules/launch_utils.py").read_text(encoding="utf-8"))
    node = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), "launch_utils.py", "exec"), namespace)
    return namespace[name]


def test_triton_requirement_is_quoted_for_the_shell():
    # run() passes shell=True: cmd.exe and sh read a bare `triton<3.9` as a stdin redirect
    source = (ROOT / "modules/launch_utils.py").read_text(encoding="utf-8")
    assert "f'\"triton-windows<{ver_TRITON}\"'" in source
    assert "f'\"triton<{ver_TRITON}\"'" in source


def test_restart_marker_is_consumed_even_when_prepare_environment_is_skipped(tmp_path, monkeypatch):
    (tmp_path / "tmp").mkdir()
    marker = tmp_path / "tmp" / "restart"
    marker.write_text("")
    monkeypatch.delenv("SD_WEBUI_RESTARTING", raising=False)
    clear = _launch_utils_function("clear_restart_marker", {"os": os, "script_path": str(tmp_path)})
    clear()
    assert not marker.exists()
    assert os.environ["SD_WEBUI_RESTARTING"] == "1"
    clear()  # no marker: nothing to do

    launch = ast.parse((ROOT / "launch.py").read_text(encoding="utf-8"))
    main = next(node for node in launch.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    skip_branch = next(node for node in ast.walk(main) if isinstance(node, ast.If) and "skip_prepare_environment" in ast.unparse(node.test))
    assert "launch_utils.clear_restart_marker()" in ast.unparse(skip_branch.orelse)
    prepare = ast.unparse(next(node for node in ast.parse((ROOT / "modules/launch_utils.py").read_text(encoding="utf-8")).body if isinstance(node, ast.FunctionDef) and node.name == "prepare_environment"))
    assert "clear_restart_marker()" in prepare


@pytest.mark.parametrize("name", ["webui.bat", "webui-user.bat"])
def test_batch_files_start_in_their_own_folder(name):
    lines = (ROOT / name).read_bytes().decode("ascii").splitlines()
    commands = [line.strip() for line in lines if line.strip() and not line.strip().startswith("::")]
    assert commands[:2] == ["@echo off", 'cd /d "%~dp0"']


def test_webui_bat_error_report_does_not_loop_on_empty_stderr():
    lines = [line.strip() for line in (ROOT / "webui.bat").read_bytes().decode("ascii").splitlines()]
    start = lines.index(":show_stderr")
    end = lines.index(":endofscript")
    assert "goto :show_stderr" not in " ".join(lines[start + 1 : end])


def test_webui_bat_creates_the_venv_with_uv_when_python_3_13_is_missing():
    """README: Python 3.13, "or uv to provide it". As webui.sh: a default
    ``python`` that is not 3.13 (or missing) gets a venv from ``uv venv --python
    3.13 --seed`` (pip for :upgrade_pip); an explicit PYTHON is kept."""
    raw = (ROOT / "webui.bat").read_bytes()
    assert b"\n" not in raw.replace(b"\r\n", b"")  # CRLF only (tools/upstream_crlf.txt)
    lines = [line.strip() for line in raw.decode("ascii").splitlines() if line.strip() and not line.strip().startswith("::")]
    default = lines.index("if not defined PYTHON (")
    assert lines[default : default + 4] == ["if not defined PYTHON (", "set PYTHON=python", "set REMI_DEFAULT_PYTHON=1", ")"]
    assert lines[default - 1] == "set REMI_DEFAULT_PYTHON="  # not inherited from the caller's environment
    existing = lines.index('dir "%VENV_DIR%\\Scripts\\Python.exe" >tmp/stdout.txt 2>tmp/stderr.txt')
    create = lines.index(":create_venv")
    assert lines[existing + 1 : create] == [
        "if %ERRORLEVEL% == 0 goto :activate_venv",
        "if not defined REMI_DEFAULT_PYTHON goto :create_venv",
        '%PYTHON% -c "import sys; sys.exit(sys.version_info[:2] != (3, 13))" >tmp/stdout.txt 2>tmp/stderr.txt',
        "if %ERRORLEVEL% == 0 goto :create_venv",
        "uv help venv >tmp/stdout.txt 2>tmp/stderr.txt",
        "if not %ERRORLEVEL% == 0 goto :create_venv",
        "echo Creating venv in directory %VENV_DIR% using Python 3.13 from uv",
        'uv venv "%VENV_DIR%" --python 3.13 --seed >tmp/stdout.txt 2>tmp/stderr.txt',
        "if %ERRORLEVEL% == 0 goto :upgrade_pip",
        'echo Unable to create venv in directory "%VENV_DIR%" with uv',
        "goto :show_stdout_stderr",
    ]
    assert lines[create + 1].startswith('for /f "delims=" %%i in (\'CALL %PYTHON% -c')
    assert ":upgrade_pip" in lines[create:]
    # webui.sh does the same
    sh = (ROOT / "webui.sh").read_text(encoding="utf-8")
    assert 'uv venv "$VENV_DIR" --python 3.13 --seed' in sh


def test_model_yaml_is_read_as_utf8():
    source = (ROOT / "backend/loader.py").read_text(encoding="utf-8")
    assert 'open(config_filename, "r", encoding="utf-8")' in source


# region scratch folders, SQLite, workers


def test_discard_tree_removes_read_only_git_packs(tmp_path):
    from remi import extensions_admin

    pack = tmp_path / "clone" / ".git" / "objects" / "pack"
    pack.mkdir(parents=True)
    (pack / "pack-1.pack").write_bytes(b"x")
    os.chmod(pack / "pack-1.pack", stat.S_IREAD)
    extensions_admin._discard_tree(str(tmp_path / "clone"))
    assert not (tmp_path / "clone").exists()
    extensions_admin._discard_tree(str(tmp_path / "missing"))

    install = ast.unparse(next(node for node in ast.parse(Path(extensions_admin.__file__).read_text(encoding="utf-8")).body if isinstance(node, ast.FunctionDef) and node.name == "install"))
    assert "rmtree(temp, True)" not in install and install.count("_discard_tree(temp)") == 2


def test_discard_tree_never_raises(monkeypatch, tmp_path):
    from remi import extensions_admin

    def broken(path):
        raise PermissionError(path)

    monkeypatch.setattr(extensions_admin, "_rmtree", broken)
    extensions_admin._discard_tree(str(tmp_path))


class _FakePath:
    def __init__(self, uri):
        self.uri = uri

    def __call__(self, _path):
        return self

    def resolve(self):
        return self

    def as_uri(self):
        return self.uri


@pytest.mark.parametrize(
    ("as_uri", "expected"),
    [
        ("file://nas/share/x.db", "file:////nas/share/x.db?mode=ro"),
        ("file:///C:/data/x.db", "file:///C:/data/x.db?mode=ro"),
        ("file:///home/u/x%23.db", "file:///home/u/x%23.db?mode=ro"),
    ],
)
def test_readonly_uri_has_an_empty_authority(monkeypatch, as_uri, expected):
    from remi import sqlite_util

    monkeypatch.setattr(sqlite_util, "Path", _FakePath(as_uri))
    assert sqlite_util.readonly_uri("x.db") == expected


def test_readonly_uri_opens_a_real_database(tmp_path):
    import sqlite3

    from remi import sqlite_util

    path = tmp_path / "a b#.db"
    sqlite3.connect(path).close()
    sqlite3.connect(sqlite_util.readonly_uri(path), uri=True).close()


def test_worker_child_runs_in_utf8_mode(monkeypatch):
    from remi.worker.subprocess_worker import SubprocessWorker

    monkeypatch.delenv("PYTHONUTF8", raising=False)
    assert SubprocessWorker(gpu_id="1")._build_env()["PYTHONUTF8"] == "1"
    monkeypatch.setenv("PYTHONUTF8", "0")  # an explicit choice wins
    assert SubprocessWorker()._build_env()["PYTHONUTF8"] == "0"


# region textual inversion and Pillow


def test_a1111_parameter_dict_embedding_loads_with_weights_only(tmp_path):
    from backend.text_processing.textual_inversion import EmbeddingDatabase

    path = tmp_path / "old-style.pt"
    params = torch.nn.ParameterDict({"*": torch.nn.Parameter(torch.ones(2, 768))})
    torch.save({"string_to_token": {"*": 265}, "string_to_param": params, "name": "old-style", "step": 3, "sd_checkpoint": "abc", "sd_checkpoint_name": "model"}, path)

    db = EmbeddingDatabase(tokenizer=None)
    registered = []
    db.register_embedding = registered.append
    db.load_from_file(str(path), path.name)
    assert [embedding.name for embedding in registered] == ["old-style"]
    assert registered[0].vectors == 2 and registered[0].shape == 768


def test_unified_embedding_db_lists_on_cpu_and_hashes(tmp_path, monkeypatch):
    import safetensors.torch

    from backend.text_processing.textual_inversion import EmbeddingDatabase
    from modules import hashes
    from modules.textual_inversion import textual_inversion as compat

    monkeypatch.setattr(hashes, "sha256", lambda path, _title: hashes.calculate_sha256_real(path))
    safetensors.torch.save_file({"emb_params": torch.ones(2, 768)}, str(tmp_path / "zeta.sft"))
    safetensors.torch.save_file({"emb_params": torch.zeros(1, 768)}, str(tmp_path / "alpha.safetensors"))

    db = EmbeddingDatabase(hash_embeddings=True)
    db.add_embedding_dir(str(tmp_path))
    db.load_textual_inversion_embeddings(force_reload=True, sync_with_sd_model=False)
    assert list(db.word_embeddings) == ["alpha", "zeta"]
    assert db.word_embeddings["alpha"].vec.device.type == "cpu"
    assert db.word_embeddings["zeta"].shorthash and len(db.word_embeddings["zeta"].shorthash) == 12
    # Compat shim re-exports the unified loader with hashing enabled
    shim_db = compat.EmbeddingDatabase()
    shim_db.add_embedding_dir(str(tmp_path))
    shim_db.load_textual_inversion_embeddings(force_reload=True, sync_with_sd_model=False)
    assert list(shim_db.word_embeddings) == ["alpha", "zeta"]


def test_image_embed_reader_does_not_use_getdata(monkeypatch):
    from backend.text_processing import textual_inversion

    def removed(*_args, **_kwargs):
        raise AttributeError("getdata was removed in Pillow 14")

    rng = np.random.default_rng(0)
    image = Image.fromarray(rng.integers(16, 256, size=(8, 6, 3), dtype=np.uint8))
    with pytest.warns(DeprecationWarning):
        before = np.array(image.convert("RGB").getdata()).reshape(8, 6, 3).astype(np.uint8)  # the old reading
    assert np.array_equal(np.array(image.convert("RGB"), dtype=np.uint8), before)

    monkeypatch.setattr(Image.Image, "getdata", removed)
    assert textual_inversion.extract_image_data_embed(image) is None  # no embedded data, and no getdata call


def test_upscale_cache_key_does_not_use_getdata():
    tree = ast.parse((ROOT / "scripts/postprocessing_upscale.py").read_text(encoding="utf-8"))
    assert "getdata" not in ast.unparse(tree)
