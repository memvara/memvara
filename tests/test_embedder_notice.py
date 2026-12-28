"""A store whose embedder record is missing or unreadable says so in `memory_stats` (#354).

The open warns with `EmbedderChangedWarning` and writes the record again, so the warning
appears once, on a standard error that an MCP client over stdio keeps in a log nobody
reads. `Memvara.embedder_notice` keeps what the open found, and `memory_stats` shows it
for as long as the server process runs.

Everything here is offline and uses made-up data: the hashing embedder, a temporary
directory, and a fictional user.
"""

import json
import types
import warnings

import pytest

from memvara import (
    EmbedderChangedWarning,
    HashingEmbedder,
    Memvara,
    NullLLM,
)
from memvara import core as core_module
from memvara.server import MemvaraMCPServer
from memvara.server.tools import ToolContext

NOTICE_LINE = "embedder record: "


def _write_store(tmp_path, dim=128):
    """A store with one claim in it, written by the embedder its record will name."""
    path = str(tmp_path / "m.db")
    with Memvara(path, embedder=HashingEmbedder(dim=dim), llm=NullLLM()) as mem:
        mem.remember("user", "lives_in", "Lisbon")
    return path


def _damage_record(tmp_path, damage):
    """Tear the record the way a crash during its write does, or delete it the way a copy
    of the store taken without it does."""
    record = tmp_path / "m.db.embedder.json"
    if damage == "torn":
        record.write_text('{"embedder": "hashing:1')
    else:
        record.unlink()
    return record


def _open(path, embedder):
    """Open the store, with the warning the open raises caught rather than shown."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", EmbedderChangedWarning)
        return Memvara(path, embedder=embedder, llm=NullLLM())


def _other():
    """The same width as `_write_store`'s embedder, and another vector space."""
    return HashingEmbedder(dim=128, ngram=(2, 4))


def _stats(server):
    line = server.handle_line(json.dumps({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "memory_stats"}}))
    body = json.loads(line)["result"]
    assert body["isError"] is False, body
    return body["content"][0]["text"]


def _notice_lines(stats):
    return [line for line in stats.splitlines() if line.startswith(NOTICE_LINE)]


# -- the library keeps what the open found ------------------------------------

@pytest.mark.parametrize("damage", ["torn", "deleted"])
def test_an_open_that_rewrites_a_damaged_record_keeps_a_notice(tmp_path, damage):
    path = _write_store(tmp_path)
    record = _damage_record(tmp_path, damage)

    mem = _open(path, _other())
    try:
        notice = mem.embedder_notice
    finally:
        mem.close()

    assert notice is not None
    assert "missing or unreadable" in notice
    assert "hashing:128:2-4 (dim 128)" in notice, "must name the embedder the record now names"
    assert "128-dimensional" in notice
    assert "mem.reembed()" in notice, "must name the fix for vectors it did not write"
    assert "could not be written" not in notice
    assert json.loads(record.read_text()) == {"embedder": "hashing:128:2-4", "dim": 128}


def test_the_notice_names_no_path(tmp_path):
    path = _write_store(tmp_path)
    _damage_record(tmp_path, "deleted")

    mem = _open(path, _other())
    notice = mem.embedder_notice
    mem.close()

    assert str(tmp_path) not in notice and "m.db" not in notice
    assert "<db>.embedder.json" in notice


def test_a_record_that_could_not_be_written_says_the_warning_will_come_back(
        tmp_path, monkeypatch):
    path = _write_store(tmp_path)
    _damage_record(tmp_path, "deleted")
    monkeypatch.setattr(core_module, "write_fingerprint", lambda store, fp: False)

    mem = _open(path, _other())
    notice = mem.embedder_notice
    mem.close()

    assert "missing or unreadable" in notice
    assert "could not be written again" in notice and "will warn again" in notice
    assert "The record now names" not in notice
    assert "mem.reembed()" in notice


def test_the_notice_belongs_to_the_process_that_found_the_record_missing(tmp_path):
    """The next open finds the record the first one wrote, so it has nothing to report."""
    path = _write_store(tmp_path)
    _damage_record(tmp_path, "deleted")
    _open(path, _other()).close()

    mem = _open(path, _other())
    notice = mem.embedder_notice
    mem.close()

    assert notice is None


def test_a_store_with_its_record_in_order_keeps_no_notice(tmp_path):
    path = _write_store(tmp_path)
    mem = _open(path, HashingEmbedder(dim=128))
    notice = mem.embedder_notice
    mem.close()
    assert notice is None


def test_a_store_with_no_vectors_yet_keeps_no_notice(tmp_path):
    mem = _open(str(tmp_path / "new.db"), HashingEmbedder(dim=128))
    notice = mem.embedder_notice
    mem.close()
    assert notice is None


def test_a_mismatch_is_not_the_missing_record_case(tmp_path):
    """A record that names another embedder of the same width has its own warning, which
    says the vectors were written by another model. This notice is for a record that
    cannot say."""
    path = _write_store(tmp_path)
    mem = _open(path, _other())            # the record names hashing:128, this is 128:2-4
    notice = mem.embedder_notice
    mem.close()
    assert notice is None


# -- the server says it for the life of the process -----------------------------

@pytest.mark.parametrize("damage", ["torn", "deleted"])
def test_memory_stats_shows_the_notice_every_time_it_is_asked(tmp_path, damage):
    path = _write_store(tmp_path)
    _damage_record(tmp_path, damage)
    server = MemvaraMCPServer(_open(path, _other()), user="alice")
    try:
        first, second = _stats(server), _stats(server)
    finally:
        server.close()

    for stats in (first, second):
        [line] = _notice_lines(stats)
        assert "missing or unreadable" in line
        assert "hashing:128:2-4 (dim 128)" in line
        assert "mem.reembed()" in line
        assert str(tmp_path) not in stats, "the line must not leak the store's location"


def test_memory_stats_says_when_the_record_could_not_be_written(tmp_path, monkeypatch):
    path = _write_store(tmp_path)
    _damage_record(tmp_path, "deleted")
    monkeypatch.setattr(core_module, "write_fingerprint", lambda store, fp: False)
    server = MemvaraMCPServer(_open(path, _other()), user="alice")
    try:
        [line] = _notice_lines(_stats(server))
    finally:
        server.close()
    assert "could not be written again" in line


def test_memory_stats_adds_nothing_for_a_store_whose_record_was_in_order(tmp_path):
    path = _write_store(tmp_path)
    server = MemvaraMCPServer(_open(path, HashingEmbedder(dim=128)), user="alice")
    try:
        stats = _stats(server)
    finally:
        server.close()
    assert _notice_lines(stats) == []
    assert "embedder" not in stats


# -- nothing that already works changes ----------------------------------------

def test_a_tool_context_built_without_the_new_field_is_unchanged():
    ctx = ToolContext(memory=object())
    assert ctx.embedder_notice is None
    # Existing positional argument order remains compatible.
    positional = ToolContext(object(), "unknown", False, frozenset(), None, True)
    assert positional.hosted is True and positional.embedder_notice is None
    assert ToolContext(memory=object(), embedder_notice="x").embedder_notice == "x"


@pytest.mark.parametrize("value", [None, "", 7, ["a"]])
def test_only_a_non_empty_string_becomes_a_notice(value):
    """A hosted deployment has no such attribute, and a third-party memory may have any
    value, so `memory_stats` shows nothing it was not given as text."""
    from memvara.server.mcp import _embedder_fact

    assert _embedder_fact(types.SimpleNamespace()) is None
    assert _embedder_fact(types.SimpleNamespace(embedder_notice=value)) is None
    assert _embedder_fact(types.SimpleNamespace(embedder_notice="a notice")) == "a notice"
