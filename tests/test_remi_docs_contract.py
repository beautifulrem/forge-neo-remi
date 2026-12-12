"""The reference docs say what the server sends: a client or extension written
from them gets the fields it will meet (the 422 example in api.md had no
``template``, schema-format.md §4 left out the capability fields, and
architecture.md named another default extension index)."""

import json
import pathlib
import re

from remi.ui import types

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "remi-webui"


def _json_after(text: str, marker: str) -> object:
    start = text.index("```json", text.index(marker)) + len("```json")
    return json.loads(text[start : text.index("```", start)])


def test_the_api_guide_shows_a_rejected_value_as_the_schema_format_does():
    guide = _json_after((DOCS / "api.md").read_text(encoding="utf-8"), "answers **422**")
    reference = _json_after((DOCS / "schema-format.md").read_text(encoding="utf-8"), "A rejected request answers with")
    assert guide == reference
    assert {"template", "params"} <= set(reference["errors"][0])


def test_the_tab_schema_reference_lists_every_field():
    text = (DOCS / "schema-format.md").read_text(encoding="utf-8")
    section = text[text.index("## 4. Tab schema") :]
    block = section[section.index("```jsonc") : section.index("```", section.index("```jsonc") + 8)]
    keys = set(types.TabSchema.__annotations__) | set(types.ScriptEntry.__annotations__) | set(types.AdviceItemSchema.__annotations__)
    assert sorted(key for key in keys if f'"{key}"' not in block) == []


def test_the_route_table_names_the_default_extension_index():
    source = (ROOT / "remi" / "extensions_admin.py").read_text(encoding="utf-8")
    assert re.search(r"^DEFAULT_INDEX_URL = ", source, flags=re.M)
    table = (DOCS / "architecture.md").read_text(encoding="utf-8")
    row = next(line for line in table.splitlines() if line.startswith("| GET | `/extensions/index"))
    assert "`DEFAULT_INDEX_URL`" in row


def _published_statuses(event: str) -> set[str]:
    """The job statuses ``remi/jobs/queue.py`` publishes ``event`` with: the
    ``status=`` constant, the constants of the ``status = ...`` assignment in
    the same function, or — for ``status=<job>.status`` publishes of the
    persisted outcome — the statuses the ``if`` guarding that publish admits."""

    import ast

    from remi.jobs import store

    tree = ast.parse((ROOT / "remi" / "jobs" / "queue.py").read_text(encoding="utf-8"))
    found: set[str] = set()
    for function in (node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)):
        assigned = [node.value for node in ast.walk(function) if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "status" for t in node.targets)]
        for call in (node for node in ast.walk(function) if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "publish"):
            if not (call.args and isinstance(call.args[0], ast.Constant) and call.args[0].value == event):
                continue
            value = next(kw.value for kw in call.keywords if kw.arg == "status")
            if isinstance(value, ast.Name) and value.id == "status":
                sources = assigned
            elif isinstance(value, ast.Attribute):
                sources = [node.test for node in ast.walk(function) if isinstance(node, ast.If) and any(call is child for child in ast.walk(node))]
            else:
                sources = [value]
            found |= {getattr(store, name.id) for source in sources for name in ast.walk(source) if isinstance(name, ast.Name) and name.id.isupper()}
    return found


def test_the_event_table_lists_every_status_a_failed_job_is_published_with():
    row = next(line for line in (DOCS / "api.md").read_text(encoding="utf-8").splitlines() if line.startswith("| `job.failed` |"))
    listed = set(re.findall(r"`(\w+)`", row[row.index("`status` (") : row.index(")", row.index("`status` ("))]))
    published = _published_statuses("job.failed")
    assert {"failed", "cancelled", "interrupted"} <= published
    assert sorted(published - listed) == []


def test_the_paging_rule_names_every_list_that_is_a_plain_array():
    """Lists answer ``{items, next_cursor, total}``, except a few short unpaged
    ones that have always been JSON arrays: api.md names each of them."""

    spec = json.loads((ROOT / "webui" / "src" / "api" / "openapi.json").read_text(encoding="utf-8"))
    arrays = {path.removeprefix("/api/v2") for path, operations in spec["paths"].items() if path.startswith("/api/v2/") and operations.get("get", {}).get("responses", {}).get("200", {}).get("content", {}).get("application/json", {}).get("schema", {}).get("type") == "array"}
    text = (DOCS / "api.md").read_text(encoding="utf-8")
    paging = text[text.index("- **Paging.**") : text.index("- **Ids.**")]
    named = set(re.findall(r"`(?:GET /api/v2)?(/[\w/-]+)`", paging))
    assert len(arrays) == 8
    assert sorted(arrays - named) == []
