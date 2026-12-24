"""``Options.save`` writes ``config.json`` whole or not at all. It dumped straight into the
open file: a value ``json`` cannot write (nested past the recursion limit, an unpaired
surrogate) stopped it half way, and the next start found a cut-short file and lost every
setting. Such a value is now left out of the file. ``modules/options.py`` is upstream's
(upstream-absorption.md §1.2)."""

import errno
import getpass
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def temporary_elsewhere(tmp_path, monkeypatch):
    """The temporary folder the guard looks up, and pytest's own folder in it, away from tmp_path
    (which is in pytest's): the files a test makes there stand for the owner's."""
    monkeypatch.delenv("PYTEST_DEBUG_TEMPROOT", raising=False)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "elsewhere"))
    return tmp_path / "elsewhere"


@pytest.fixture
def opts():
    from remi.testing import webui_state

    with webui_state() as state:
        yield state.opts


def _quote(value: str) -> str:
    """A value quoted for COMMANDLINE_ARGS as this system's launcher reads it: shell quoting, or on
    Windows cmd.exe's double quotes (paths_internal.split_commandline_args)."""
    return subprocess.list2cmdline([value]) if sys.platform == "win32" else shlex.quote(value)


def _deep(depth: int) -> list:
    value: list = []
    for _ in range(depth):
        value = [value]
    return value


@pytest.mark.parametrize("bad", [_deep(200_000), "x\udc80", {"a set"}], ids=["nested", "surrogate", "set"])
def test_a_value_json_cannot_write_is_left_out_with_an_error(tmp_path, monkeypatch, capsys, opts, bad):
    """Such a value (put into ``opts.data`` by an extension, past the API's checks) refused every
    later save until a restart: the other settings are saved, and the error names the setting."""
    config = tmp_path / "config.json"
    opts.save(str(config))
    before = json.loads(config.read_text(encoding="utf-8"))
    monkeypatch.setitem(opts.data, "remi_test_unwritable", bad)
    monkeypatch.setitem(opts.data, "remi_test_value", "saved")
    capsys.readouterr()
    opts.save(str(config))
    assert json.loads(config.read_text(encoding="utf-8")) == {**before, "remi_test_value": "saved"}
    assert "remi_test_unwritable" in capsys.readouterr().err and opts.data["remi_test_unwritable"] is bad
    assert sorted(path.name for path in tmp_path.iterdir()) == ["config.json"]  # no temporary file left


def test_a_save_replaces_the_file_whole_keeping_its_link_and_mode(tmp_path, monkeypatch, opts):
    real = tmp_path / "data" / "config.json"
    real.parent.mkdir()
    real.write_text("{}", encoding="utf-8")
    link = tmp_path / "config.json"
    if sys.platform != "win32":
        os.chmod(real, 0o640)
        link.symlink_to(real)
    else:
        link = real
    monkeypatch.setitem(opts.data, "remi_test_value", "é")
    opts.save(str(link))
    assert json.loads(real.read_text(encoding="utf-8"))["remi_test_value"] == "é"
    if sys.platform != "win32":
        assert link.is_symlink() and os.readlink(link) == str(real)
        assert real.stat().st_mode & 0o777 == 0o640
    assert sorted(path.name for path in real.parent.iterdir()) == ["config.json"]


def test_a_deep_value_json_can_write_is_saved_whole_and_reads_back(tmp_path, monkeypatch, opts):
    from modules import options

    if not options._writable("remi_test_deep", _deep(3000)):  # Windows: json's C recursion limit is lower
        pytest.skip("json cannot write this depth here (the unwritable case is tested on its own)")
    config = tmp_path / "config.json"
    monkeypatch.setitem(opts.data, "remi_test_deep", _deep(3000))
    opts.save(str(config))
    assert json.loads(config.read_text(encoding="utf-8"))["remi_test_deep"] == _deep(3000)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX modes and hard links")
@pytest.mark.skipif(getattr(os, "geteuid", lambda: 1)() == 0, reason="root writes through chmod 444 (containers, CI images)")
def test_a_read_only_file_still_refuses_the_save_and_a_hard_link_is_kept(tmp_path, monkeypatch, opts):
    """Swapping a new file in replaced a ``chmod 444`` settings file (the directory allowed it),
    where upstream's ``open(..., "w")`` refused: the file stays locked. A hard link would be cut
    from the new file: such a file is written in place, as before."""
    config = tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")
    os.chmod(config, 0o444)
    monkeypatch.setitem(opts.data, "remi_test_value", "new")
    with pytest.raises(PermissionError):
        opts.save(str(config))
    assert config.read_text(encoding="utf-8") == "{}"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["config.json"]

    os.chmod(config, 0o644)
    other = tmp_path / "other-name.json"
    os.link(config, other)
    opts.save(str(config))
    assert json.loads(other.read_text(encoding="utf-8"))["remi_test_value"] == "new"
    assert config.stat().st_ino == other.stat().st_ino


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX owners and groups")
def test_a_save_keeps_the_files_owner_and_group(tmp_path, monkeypatch, opts):
    """A new file swapped in belongs to the process: a settings file of another group (one shared
    with another account) or of another user changed hands at every save, where upstream's
    ``open(..., "w")`` kept them. The new file is given them, or the file is written in place when
    it cannot be (another user's file)."""
    config = tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")
    groups = [gid for gid in os.getgroups() if gid != config.stat().st_gid]
    if not groups:
        pytest.skip("the user is in one group only")
    os.chown(config, -1, groups[0])
    monkeypatch.setitem(opts.data, "remi_test_value", "new")
    opts.save(str(config))
    assert config.stat().st_gid == groups[0] and json.loads(config.read_text(encoding="utf-8"))["remi_test_value"] == "new"

    def refused(*args, **kwargs):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(os, "chown", refused)  # as for a file of another user
    inode = config.stat().st_ino
    monkeypatch.setitem(opts.data, "remi_test_value", "newer")
    opts.save(str(config))
    assert config.stat().st_ino == inode and config.stat().st_gid == groups[0]
    assert json.loads(config.read_text(encoding="utf-8"))["remi_test_value"] == "newer"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["config.json"]


def test_a_temporary_file_a_crash_left_is_removed_at_the_next_save(tmp_path, opts):
    config = tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")
    stale = tmp_path / f"config.json.{'a' * 32}.tmp"
    under_way = tmp_path / f"config.json.{'b' * 32}.tmp"  # another process's save, still being written
    other = tmp_path / "config.json.backup.tmp"
    for path in (stale, under_way, other):
        path.write_text("{", encoding="utf-8")
    hour_ago = time.time() - 3600
    os.utime(stale, (hour_ago, hour_ago))
    os.utime(other, (hour_ago, hour_ago))
    opts.save(str(config))
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(["config.json", under_way.name, other.name])


def test_a_value_held_for_the_run_is_saved_as_it_was_stored(tmp_path, monkeypatch, opts):
    """A value the WebUI had to fill in for this run (a frozen setting) is not saved while it
    is still the live value; once something else is set, that is saved."""

    config = tmp_path / "config.json"
    monkeypatch.setitem(opts.data, "sd_model_checkpoint", "")
    opts.hold_for_run("sd_model_checkpoint", "anima.safetensors")
    assert opts.sd_model_checkpoint == "anima.safetensors"
    opts.save(str(config))
    assert json.loads(config.read_text(encoding="utf8"))["sd_model_checkpoint"] == ""
    opts.data["sd_model_checkpoint"] = "other.safetensors"
    opts.save(str(config))
    assert json.loads(config.read_text(encoding="utf8"))["sd_model_checkpoint"] == "other.safetensors"
    opts.data.pop("remi_test_held", None)
    opts.hold_for_run("remi_test_held", 1)  # a key the file did not have stays out of it
    opts.save(str(config))
    assert "remi_test_held" not in json.loads(config.read_text(encoding="utf8"))


class _FullDisk:
    """A file handle on a full disk: what it writes stops part way with ENOSPC."""

    def __init__(self, handle):
        self.handle = handle

    def write(self, data):
        self.handle.write(data[: len(data) // 2])
        raise OSError(errno.ENOSPC, "No space left on device")

    def __getattr__(self, name):
        return getattr(self.handle, name)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.handle.close()


@pytest.mark.parametrize("linked", [False, True], ids=["file", "hard-linked"])
def test_a_full_disk_leaves_the_file_as_it_was(tmp_path, monkeypatch, opts, linked):
    """The new file next to it could not be written for lack of space, and the fallback wrote
    the file in place: it truncated config.json, then ran out of space too, leaving it cut
    short. A hard-linked file was written in place straight away. The save now fails before
    the file is touched."""
    from modules import options

    config = tmp_path / "config.json"
    opts.save(str(config))
    if linked:
        os.link(config, tmp_path / "other-name.json")
    before = config.read_bytes()
    real_open = open
    monkeypatch.setattr(options, "open", lambda path, mode="r", *args, **kwargs: _FullDisk(real_open(path, mode, *args, **kwargs)) if "w" in mode or "x" in mode else real_open(path, mode, *args, **kwargs), raising=False)
    monkeypatch.setitem(opts.data, "remi_test_value", "x" * 1000)
    with pytest.raises(OSError) as error:
        opts.save(str(config))
    assert error.value.errno == errno.ENOSPC
    assert config.read_bytes() == before
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(["config.json", *(["other-name.json"] if linked else [])])


def test_a_refused_swap_still_writes_the_file_in_place(tmp_path, monkeypatch, opts):
    """A file bind-mounted on its own (or held open on Windows) refuses the swap: once the new
    file showed the bytes fit, the file is written in place."""
    config = tmp_path / "config.json"
    opts.save(str(config))

    def refused(source, destination):
        raise OSError(errno.EBUSY, "Device or resource busy")

    monkeypatch.setattr(os, "replace", refused)
    monkeypatch.setitem(opts.data, "remi_test_value", "in place")
    opts.save(str(config))
    assert json.loads(config.read_text(encoding="utf-8"))["remi_test_value"] == "in place"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["config.json"]


def test_without_a_new_file_the_free_space_decides_before_the_file_is_written(tmp_path, monkeypatch, opts):
    """A folder this process cannot create files in (the file itself writable): no new file can
    show that the bytes fit, so the disk's free space must hold what the file grows by."""
    import shutil
    from types import SimpleNamespace

    from modules import options

    config = tmp_path / "config.json"
    opts.save(str(config))
    before = config.read_bytes()
    real_open = open

    def no_new_files(path, mode="r", *args, **kwargs):
        if "x" in mode:
            raise PermissionError(errno.EACCES, "Permission denied", path)
        return real_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(options, "open", no_new_files, raising=False)
    monkeypatch.setitem(opts.data, "remi_test_value", "x" * 1000)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(total=10**9, used=10**9, free=10))
    with pytest.raises(OSError) as error:
        opts.save(str(config))
    assert error.value.errno == errno.ENOSPC and config.read_bytes() == before
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(total=10**9, used=0, free=10**9))
    opts.save(str(config))
    assert json.loads(config.read_text(encoding="utf-8"))["remi_test_value"] == "x" * 1000


def test_under_pytest_the_repositorys_own_settings_file_is_refused(tmp_path, monkeypatch, opts):
    """A test once saved to the repository's ``config.json``, the owner's settings (ignored by
    git, so in no history), and rewrote them with the defaults. Under pytest that file is refused
    whatever path names it, so a test outside ``tests/`` (which ``tests/conftest.py`` never
    reaches) cannot do it again; the WebUI itself still saves there."""
    from modules import options

    owners = tmp_path / "repository" / "config.json"  # stands for the repository's settings file
    owners.parent.mkdir()
    owners.write_text('{"owner": 1}', encoding="utf-8")
    monkeypatch.setattr(options, "_REPOSITORY_SETTINGS", str(owners))
    os.link(owners, tmp_path / "hard.json")
    spellings = [owners, tmp_path / "repository" / ".." / "repository" / "config.json", tmp_path / "hard.json"]
    if sys.platform != "win32":
        (tmp_path / "link.json").symlink_to(owners)
        spellings.append(tmp_path / "link.json")
    for path in spellings:
        with pytest.raises(RuntimeError, match="repository's"):
            opts.save(str(path))
    assert owners.read_text(encoding="utf-8") == '{"owner": 1}'

    opts.save(str(tmp_path / "config.json"))  # a file of the test's own is saved
    assert json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))

    # between tests and while pytest collects them (module-level code) only PYTEST_VERSION is set
    monkeypatch.delenv("PYTEST_CURRENT_TEST")
    monkeypatch.delenv("REMI_TEST_HELPER", raising=False)  # the opts fixture's webui_state set it
    with pytest.raises(RuntimeError, match="repository's"):
        opts.save(str(owners))
    monkeypatch.delenv("PYTEST_VERSION", raising=False)  # outside pytest and its helpers: the WebUI's own save
    opts.save(str(owners))
    assert "owner" not in json.loads(owners.read_text(encoding="utf-8"))


@pytest.mark.parametrize("helper", ["webui_state", "server_app"])
def test_a_script_that_set_the_webui_up_with_a_test_helper_cannot_save_the_owners_settings(tmp_path, monkeypatch, opts, helper):
    """Outside pytest, a script that entered remi.testing.webui_state or remi.server.testing.server_app
    is a test as well, from then on, and so is a WebUI it starts (the mark is in the environment).
    Importing them is not: an extension may import remi.testing for its contract helpers."""
    from modules import options
    from remi.server.testing import server_app
    from remi.testing import webui_state

    owners = tmp_path / "config.json"  # stands for the repository's settings file
    owners.write_text('{"owner": 1}', encoding="utf-8")
    monkeypatch.setattr(options, "_REPOSITORY_SETTINGS", str(owners))
    for name in ("PYTEST_CURRENT_TEST", "PYTEST_VERSION", "REMI_TEST_HELPER"):
        monkeypatch.setenv(name, "")  # recorded first, so the mark the helper sets is undone too
        monkeypatch.delenv(name)
    assert "remi.testing" in sys.modules and "remi.server.testing" in sys.modules
    opts.save(str(owners))  # the WebUI's own save, with both modules loaded
    assert "owner" not in json.loads(owners.read_text(encoding="utf-8"))

    owners.write_text('{"owner": 1}', encoding="utf-8")
    root = tmp_path / "app"
    root.mkdir()
    entered = webui_state() if helper == "webui_state" else server_app(root)
    with entered, pytest.raises(RuntimeError, match="repository's"):
        opts.save(str(owners))  # marked on entry: the script that rewrote them saved in webui_state
    assert os.environ["REMI_TEST_HELPER"]
    with pytest.raises(RuntimeError, match="repository's"):
        opts.save(str(owners))  # and for the rest of the process
    assert owners.read_text(encoding="utf-8") == '{"owner": 1}'


@pytest.mark.parametrize("mark", ["PYTEST_VERSION", "PYTEST_CURRENT_TEST", "REMI_TEST_HELPER"])
def test_each_mark_alone_puts_the_process_under_test(tmp_path, monkeypatch, opts, mark):
    from modules import options

    owners = tmp_path / "config.json"  # stands for the repository's settings file
    owners.write_text('{"owner": 1}', encoding="utf-8")
    monkeypatch.setattr(options, "_REPOSITORY_SETTINGS", str(owners))
    for name in ("PYTEST_CURRENT_TEST", "PYTEST_VERSION", "REMI_TEST_HELPER"):
        monkeypatch.setenv(name, "")  # recorded first, so all three come back
        monkeypatch.delenv(name)
    monkeypatch.setenv(mark, "1")
    with pytest.raises(RuntimeError, match="repository's"):
        opts.save(str(owners))
    assert owners.read_text(encoding="utf-8") == '{"owner": 1}'


def test_the_guarded_file_is_the_repositorys_default_settings_file():
    # a WebUI a test starts with --data-dir <its folder> saves its settings there
    from modules import cmd_args, options, paths_internal

    guarded = options._REPOSITORY_SETTINGS
    assert guarded == os.path.join(paths_internal.script_path, "config.json")
    assert cmd_args.parser.get_default("ui_settings_file") == os.path.join(paths_internal.data_path, "config.json")
    assert paths_internal.parser.get_default("data_dir") == paths_internal.script_path


@pytest.mark.parametrize("form", ["--data-dir {}", "--data-dir={}", "--data {}", "--ui-settings-file {file}", "--ui-settings-file={file}", "--ui-settings {file}"])
def test_under_pytest_the_settings_file_commandline_args_named_is_refused(tmp_path, monkeypatch, opts, temporary_elsewhere, form):
    """An extension suite (its conftest does not drop COMMANDLINE_ARGS) run from a shell that exports
    it takes its --data-dir or --ui-settings-file, as the WebUI's parser reads them (abbreviated
    too): the owner's settings outside the repository. The value that reached the WebUI's command
    line at import counts, not the environment at save time (tests/conftest.py drops it later)."""
    from modules import paths_internal

    owners = tmp_path / "owner data" / "config.json"
    owners.parent.mkdir()
    owners.write_text('{"owner": 1}', encoding="utf-8")
    monkeypatch.setattr(paths_internal, "commandline_args", "--cpu " + form.format(_quote(str(owners.parent)), file=_quote(str(owners))))
    monkeypatch.delenv("COMMANDLINE_ARGS", raising=False)
    with pytest.raises(RuntimeError, match="COMMANDLINE_ARGS named"):
        opts.save(str(owners))
    assert owners.read_text(encoding="utf-8") == '{"owner": 1}'
    opts.save(str(tmp_path / "config.json"))  # a file of the test's own is saved


@pytest.mark.parametrize(("value", "named"), [("--data-dir=", "config.json"), ("--data-dir data", "data/config.json"), ("--ui-settings-file settings.json", "settings.json")])
def test_a_relative_or_empty_value_names_a_file_in_the_working_directory(tmp_path, monkeypatch, opts, temporary_elsewhere, value, named):
    # the WebUI opens a relative --data-dir or --ui-settings-file, and an empty --data-dir, from the
    # working directory it started in
    from modules import paths_internal

    started_in = tmp_path / "started in"
    owners = started_in / named
    owners.parent.mkdir(parents=True)
    owners.write_text('{"owner": 1}', encoding="utf-8")
    monkeypatch.setattr(paths_internal, "cwd", str(started_in))
    monkeypatch.setattr(paths_internal, "commandline_args", value)
    with pytest.raises(RuntimeError, match="COMMANDLINE_ARGS named"):
        opts.save(str(owners))
    assert owners.read_text(encoding="utf-8") == '{"owner": 1}'
    opts.save(str(owners.parent / "other.json"))


def test_both_files_are_refused_when_both_options_are_given(tmp_path, monkeypatch, opts, temporary_elsewhere):
    from modules import paths_internal

    data = tmp_path / "data"
    data.mkdir()
    settings = tmp_path / "settings.json"
    monkeypatch.setattr(paths_internal, "commandline_args", f"--data-dir {_quote(str(data))} --ui-settings-file {_quote(str(settings))}")
    for owners in (data / "config.json", settings):
        with pytest.raises(RuntimeError, match="COMMANDLINE_ARGS named"):
            opts.save(str(owners))
        assert not owners.exists()


@pytest.mark.parametrize("found_by", ["PYTEST_DEBUG_TEMPROOT", "the system's temporary folder"])
def test_a_folder_in_pytests_own_temporary_folder_is_the_tests_own(tmp_path, monkeypatch, opts, found_by):
    # a WebUI a test starts with COMMANDLINE_ARGS="--data-dir <its tmp_path>" saves there: pytest makes
    # tmp_path in pytest-of-<user> in its temporary root, whatever link that is reached through (on
    # macOS /var links to /private/var)
    from modules import paths_internal

    root = tmp_path / "root"
    data = root / f"pytest-of-{getpass.getuser()}" / "pytest-1" / "test0" / "data"
    data.mkdir(parents=True)
    link = tmp_path / "link to root"
    try:
        link.symlink_to(root, target_is_directory=True)
    except OSError:  # no symbolic links here: this checks the exemption only, not that the root is resolved
        link = root
    if found_by == "PYTEST_DEBUG_TEMPROOT":
        monkeypatch.setenv("PYTEST_DEBUG_TEMPROOT", str(link))
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "elsewhere"))
    else:
        monkeypatch.delenv("PYTEST_DEBUG_TEMPROOT", raising=False)
        monkeypatch.setattr(tempfile, "tempdir", str(link))
    monkeypatch.setattr(paths_internal, "commandline_args", f"--data-dir {_quote(str(data))}")
    opts.save(str(data / "config.json"))
    assert json.loads((data / "config.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("user", "folder", "own"),
    [
        ("someone", "pytest-of-someone", True),
        ("someone", "pytest-of-someone2", False),  # another user's, beside it
        ("someone", "pytest-of-unknown", False),
        (None, "pytest-of-unknown", True),  # no user name
        ("some/one", "pytest-of-unknown", True),  # a name with a path separator
        ("some/one", "pytest-of-some", False),
    ],
)
def test_pytests_own_folder_is_named_after_the_user_or_unknown(tmp_path, monkeypatch, opts, user, folder, own):
    # pytest falls back to pytest-of-unknown whenever it cannot make pytest-of-<user>; the guard only
    # without a name or for one with a path separator, so where they differ a test's file is refused
    from modules import paths_internal

    root = tmp_path / "root"
    data = root / folder / "pytest-1" / "data"
    data.mkdir(parents=True)
    monkeypatch.setenv("PYTEST_DEBUG_TEMPROOT", str(root))

    def getuser():
        if user is None:
            raise OSError("no user name")
        return user

    monkeypatch.setattr(getpass, "getuser", getuser)
    monkeypatch.setattr(paths_internal, "commandline_args", f"--data-dir {_quote(str(data))}")
    if own:
        opts.save(str(data / "config.json"))
    else:
        with pytest.raises(RuntimeError, match="COMMANDLINE_ARGS named"):
            opts.save(str(data / "config.json"))


@pytest.mark.skipif(sys.platform == "win32", reason="needs symbolic links")
def test_a_pytest_folder_that_is_a_link_is_not_the_tests_own(tmp_path, monkeypatch, opts):
    # pytest refuses a pytest-of-<user> it does not own; a script outside pytest never checks, and a
    # link planted there in a shared /tmp could lead to the owner's data folder: its files are the owner's
    from modules import paths_internal

    root = tmp_path / "root"
    root.mkdir()
    elsewhere = tmp_path / "owners data"
    elsewhere.mkdir()
    (root / "pytest-of-someone").symlink_to(elsewhere, target_is_directory=True)
    data = root / "pytest-of-someone" / "data"
    data.mkdir()
    monkeypatch.setenv("PYTEST_DEBUG_TEMPROOT", str(root))
    monkeypatch.setattr(getpass, "getuser", lambda: "someone")
    monkeypatch.setattr(paths_internal, "commandline_args", f"--data-dir {_quote(str(data))}")
    with pytest.raises(RuntimeError, match="COMMANDLINE_ARGS named"):
        opts.save(str(data / "config.json"))
    assert not (elsewhere / "data" / "config.json").exists()


def test_a_folder_elsewhere_in_the_system_temporary_folder_is_the_owners(tmp_path, monkeypatch, opts):
    # only pytest's own folder there is a test's: an owner may keep a data folder in /tmp
    from modules import paths_internal

    temporary = tmp_path / "temporary"
    owners = temporary / "owner data" / "config.json"
    owners.parent.mkdir(parents=True)
    owners.write_text('{"owner": 1}', encoding="utf-8")
    monkeypatch.delenv("PYTEST_DEBUG_TEMPROOT", raising=False)
    monkeypatch.setattr(tempfile, "tempdir", str(temporary))
    monkeypatch.setattr(paths_internal, "commandline_args", f"--data-dir {_quote(str(owners.parent))}")
    with pytest.raises(RuntimeError, match="COMMANDLINE_ARGS named"):
        opts.save(str(owners))
    assert owners.read_text(encoding="utf-8") == '{"owner": 1}'


def test_a_relative_data_folder_in_a_working_directory_that_is_the_temporary_folder_is_the_owners(tmp_path, monkeypatch, opts):
    # gettempdir() falls back to the working directory where no temporary folder is writable: a
    # relative --data-dir there is still the owner's (only pytest's own folder in it is a test's)
    from modules import paths_internal

    started_in = tmp_path / "started in"
    owners = started_in / "data" / "config.json"
    owners.parent.mkdir(parents=True)
    owners.write_text('{"owner": 1}', encoding="utf-8")
    monkeypatch.delenv("PYTEST_DEBUG_TEMPROOT", raising=False)
    monkeypatch.setattr(paths_internal, "cwd", str(started_in))
    monkeypatch.setattr(tempfile, "tempdir", str(started_in))
    monkeypatch.setattr(paths_internal, "commandline_args", "--data-dir data")
    with pytest.raises(RuntimeError, match="COMMANDLINE_ARGS named"):
        opts.save(str(owners))
    assert owners.read_text(encoding="utf-8") == '{"owner": 1}'


@pytest.mark.parametrize("value", ["--data-dir 'unbalanced", "--data-dir"])
def test_commandline_args_the_guard_cannot_read_leave_the_repositorys_file_guarded(tmp_path, monkeypatch, opts, value):
    # the WebUI itself stops on both (shlex's ValueError at import, argparse's exit)
    from modules import options, paths_internal

    monkeypatch.setattr(paths_internal, "commandline_args", value)
    owners = tmp_path / "config.json"
    owners.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(options, "_REPOSITORY_SETTINGS", str(owners))
    with pytest.raises(RuntimeError, match="repository's"):
        opts.save(str(owners))
    opts.save(str(tmp_path / "own.json"))


def test_importing_the_options_does_not_probe_the_temporary_folder():
    # tempfile.gettempdir() writes a probe file, and raises where no folder is writable: only the
    # guard, under test, needs it
    code = "import tempfile\n\ndef refuse():\n    raise AssertionError('the temporary folder was probed at import')\n\ntempfile.gettempdir = refuse\nimport modules.options\n"
    env = {key: value for key, value in os.environ.items() if key != "COMMANDLINE_ARGS"}
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-3000:]


def test_a_stored_low_bits_choice_keeps_working_under_its_new_name(tmp_path, opts):
    from remi.model_selection import _same_selection, check_value

    stored = tmp_path / "config.json"
    stored.write_text(json.dumps({"forge_unet_storage_dtype": "int8 (Anima ConvRot)", "forge_unet_storage_dtype_anima": "float8-e4m3fn (Anima scaled, fp16 LoRA)", "forge_preset": "anima"}), encoding="utf-8")
    opts.load(str(stored))
    assert opts.data == {"forge_unet_storage_dtype": "int8 (ConvRot)", "forge_unet_storage_dtype_anima": "float8-e4m3fn (scaled, fp16 LoRA)", "forge_preset": "anima"}
    opts.set("forge_unet_storage_dtype", "float8-e4m3fn (Anima scaled)")  # a request's override_settings
    assert opts.data["forge_unet_storage_dtype"] == "float8-e4m3fn (scaled)"
    assert check_value("forge_unet_storage_dtype", "int8 (Anima ConvRot)", dtypes=lambda: ["int8 (ConvRot)"]) == "int8 (ConvRot)"
    assert _same_selection("forge_unet_storage_dtype", "int8 (Anima ConvRot)", "int8 (ConvRot)")  # posted back: no change, frozen or not


def test_options_load_corrupt_json_cast_value_bool_and_concurrent_save(tmp_path, opts):
    """Options.load() handles corrupt/non-dict JSON gracefully, cast_value()
    parses bool strings properly, and Options.save() is safe under concurrent dict mutation."""

    import threading

    from modules.options import OptionInfo

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not valid json", encoding="utf-8")
    opts.load(str(corrupt))
    assert opts.data == {}

    non_dict = tmp_path / "list.json"
    non_dict.write_text("[1, 2, 3]", encoding="utf-8")
    opts.load(str(non_dict))
    assert opts.data == {}

    added_keys = ["remi_test_bool", *(f"remi_conc_{idx}" for idx in range(50))]
    try:
        opts.add_option("remi_test_bool", OptionInfo(True, "Test bool"))
        assert opts.cast_value("remi_test_bool", "False") is False
        assert opts.cast_value("remi_test_bool", "false") is False
        assert opts.cast_value("remi_test_bool", "0") is False
        assert opts.cast_value("remi_test_bool", "no") is False
        assert opts.cast_value("remi_test_bool", "off") is False
        assert opts.cast_value("remi_test_bool", "") is False
        assert opts.cast_value("remi_test_bool", "true") is True
        assert opts.cast_value("remi_test_bool", "1") is True

        target = tmp_path / "concurrent.json"
        errors: list[BaseException] = []

        def mutator():
            try:
                for idx in range(50):
                    opts.add_option(f"remi_conc_{idx}", OptionInfo(idx, f"c{idx}"))
                    opts.hold_for_run(f"remi_conc_{idx}", idx + 1)
            except BaseException as exc:
                errors.append(exc)

        def saver():
            try:
                for _ in range(25):
                    opts.save(str(target))
            except BaseException as exc:
                errors.append(exc)

        t1 = threading.Thread(target=mutator)
        t2 = threading.Thread(target=saver)
        t1.start()
        t2.start()
        t1.join(timeout=10)
        t2.join(timeout=10)
        assert errors == []
        assert json.loads(target.read_text(encoding="utf-8")) is not None
    finally:
        for key in added_keys:
            opts.data_labels.pop(key, None)
            opts.data.pop(key, None)
