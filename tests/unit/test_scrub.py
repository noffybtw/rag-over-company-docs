from __future__ import annotations

import json

from conftest import CAPTURED, load_captured

from rag_docs.providers import append_row, scrub
from rag_docs.providers.base import EMAIL, EMAIL_PLACEHOLDER, SESSION_PLACEHOLDER, UUID_PLACEHOLDER

ADDRESS = "jordan.vale@quillfeather.example.com"


def test_scrub_replaces_ids_and_masks_addresses_at_any_depth():
    raw = {
        "session_id": "abc",
        "uuid": "def",
        "nested": [{"text": f"write to {ADDRESS}", "session_id": "ghi"}],
        "key " + ADDRESS: 1,
    }
    out = scrub(raw)
    assert out["session_id"] == SESSION_PLACEHOLDER and out["uuid"] == UUID_PLACEHOLDER
    assert out["nested"][0] == {"text": "write to <email>", "session_id": SESSION_PLACEHOLDER}
    assert "key <email>" in out
    assert raw["session_id"] == "abc"  # input not changed
    assert not EMAIL.search(EMAIL_PLACEHOLDER)


def test_append_row_never_writes_the_raw_ids_or_address(tmp_path):
    env = load_captured("claude-cli-success.synthetic.json")
    env["result"] = f"Ask {ADDRESS} for help."
    path = tmp_path / "rows.jsonl"
    append_row(path, {"reply": env["result"], "envelope": env})
    text = path.read_text()
    assert env["session_id"] not in text and env["uuid"] not in text and ADDRESS not in text
    row = json.loads(text)
    assert row["envelope"]["session_id"] == SESSION_PLACEHOLDER
    assert row["reply"] == "Ask <email> for help."


def test_committed_fixture_ids_are_invented_values():
    meta = json.loads((CAPTURED / "claude-cli-success.synthetic.meta.json").read_text())
    assert "every free value invented" in meta["origin"]
