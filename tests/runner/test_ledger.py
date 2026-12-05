"""Ledger tests. The crash cases are the point: the ledger is the single
source of truth for a multi-day batch, so every way a process can die
mid-write must cost at most the one line being written."""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
from typing import Any

import pytest

from tripverify.runner.ledger import Ledger, LedgerLocked
from tripverify.runner.outcome import GenerationRecord, Outcome


def _rec(key: str, **over: Any) -> GenerationRecord:
    kwargs: dict[str, Any] = {
        "cache_key": key,
        "task_id": "t",
        "model_id": "m",
        "scaffold_version": "scaffold-v1",
        "prompt_sha256": "0" * 64,
        "k_index": 0,
        "outcome": Outcome.OK,
        "plan_json": {"days": 1},
        "raw_response": '{"days": 1}',
        "error": None,
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "attempts": 1,
        "elapsed_s": 0.5,
        "started_at": "2026-12-05T00:00:00+00:00",
    }
    kwargs.update(over)
    return GenerationRecord(**kwargs)


def _raw_line(key: str) -> bytes:
    return (_rec(key).model_dump_json() + "\n").encode("utf-8")


# --- round trip ---------------------------------------------------------


def test_append_then_read_roundtrip(tmp_path: Path) -> None:
    led = Ledger(tmp_path / "l.jsonl")
    led.append(_rec("k1"))
    led.append(_rec("k2"))
    assert [r.cache_key for r in led.read_all()] == ["k1", "k2"]


def test_roundtrip_preserves_every_field(tmp_path: Path) -> None:
    led = Ledger(tmp_path / "l.jsonl")
    rec = _rec("k1", outcome=Outcome.TRANSPORT_FAIL, plan_json=None, error="x")
    led.append(rec)
    assert led.read_all() == [rec]


def test_completed_keys(tmp_path: Path) -> None:
    led = Ledger(tmp_path / "l.jsonl")
    led.append(_rec("k1"))
    assert led.completed_keys() == {"k1"}


def test_missing_file_reads_as_empty(tmp_path: Path) -> None:
    led = Ledger(tmp_path / "nope.jsonl")
    assert led.completed_keys() == set()
    assert led.read_all() == []


def test_empty_file_reads_as_empty(tmp_path: Path) -> None:
    p = tmp_path / "l.jsonl"
    p.write_bytes(b"")
    assert Ledger(p).read_all() == []


def test_append_creates_missing_parent_directory(tmp_path: Path) -> None:
    led = Ledger(tmp_path / "deep" / "er" / "l.jsonl")
    led.append(_rec("k1"))
    assert led.completed_keys() == {"k1"}


def test_duplicate_keys_are_all_kept_by_read_all(tmp_path: Path) -> None:
    # A TRANSPORT_FAIL followed by a later OK for the same key is normal on
    # resume; the ledger records history, the driver decides what is done.
    led = Ledger(tmp_path / "l.jsonl")
    led.append(_rec("k1", outcome=Outcome.TRANSPORT_FAIL, plan_json=None))
    led.append(_rec("k1"))
    assert [r.outcome for r in led.read_all()] == [
        Outcome.TRANSPORT_FAIL,
        Outcome.OK,
    ]
    assert led.completed_keys() == {"k1"}


# --- Review Focus 1: crash-truncated tail --------------------------------


def test_truncated_final_line_is_discarded(tmp_path: Path) -> None:
    p = tmp_path / "l.jsonl"
    led = Ledger(p)
    led.append(_rec("k1"))
    with p.open("a", encoding="utf-8") as fh:
        fh.write('{"cache_key": "k2", "task_id": "t", "outc')  # crash here
    assert led.completed_keys() == {"k1"}
    assert len(led.read_all()) == 1


def test_append_after_truncated_line_still_parses(tmp_path: Path) -> None:
    p = tmp_path / "l.jsonl"
    led = Ledger(p)
    led.append(_rec("k1"))
    with p.open("a", encoding="utf-8") as fh:
        fh.write('{"cache_key": "k2", "outc')
    led.append(_rec("k3"))
    assert led.completed_keys() == {"k1", "k3"}


def test_append_after_truncated_line_from_a_fresh_process(tmp_path: Path) -> None:
    # The real resume path: a new Ledger object has no memory of the crash.
    p = tmp_path / "l.jsonl"
    Ledger(p).append(_rec("k1"))
    with p.open("ab") as fh:
        fh.write(b'{"cache_key": "k2", "outc')
    fresh = Ledger(p)
    fresh.append(_rec("k3"))
    fresh.append(_rec("k4"))
    assert fresh.completed_keys() == {"k1", "k3", "k4"}


def test_repair_newline_is_written_once_not_per_append(tmp_path: Path) -> None:
    p = tmp_path / "l.jsonl"
    p.write_bytes(_raw_line("k1") + b'{"cache_key": "k2", "outc')
    led = Ledger(p)
    led.append(_rec("k3"))
    led.append(_rec("k4"))
    assert b"\n\n" not in p.read_bytes(), "no blank lines after a clean append"
    assert led.completed_keys() == {"k1", "k3", "k4"}


def test_clean_file_gets_no_extra_newline(tmp_path: Path) -> None:
    p = tmp_path / "l.jsonl"
    led = Ledger(p)
    led.append(_rec("k1"))
    led.append(_rec("k2"))
    assert p.read_bytes().count(b"\n") == 2


def test_complete_record_missing_only_its_newline_is_kept(tmp_path: Path) -> None:
    # Crash between the JSON and the "\n": the record is whole, so it is
    # done work and must not be rerun.
    p = tmp_path / "l.jsonl"
    p.write_bytes(_raw_line("k1") + _raw_line("k2").rstrip(b"\n"))
    led = Ledger(p)
    assert led.completed_keys() == {"k1", "k2"}
    led.append(_rec("k3"))
    assert led.completed_keys() == {"k1", "k2", "k3"}


def test_tail_cut_inside_a_multibyte_character(tmp_path: Path) -> None:
    # A crash can split a UTF-8 sequence. The line is undecodable, not just
    # unparseable; it must be skipped, not raise UnicodeDecodeError.
    p = tmp_path / "l.jsonl"
    full = _rec("k2", raw_response="中文行程").model_dump_json().encode("utf-8")
    cut = full.index("中".encode()) + 1  # one byte into a 3-byte character
    p.write_bytes(_raw_line("k1") + full[:cut])
    led = Ledger(p)
    assert led.completed_keys() == {"k1"}
    led.append(_rec("k3"))
    assert led.completed_keys() == {"k1", "k3"}


def test_trailing_nul_bytes_after_power_loss(tmp_path: Path) -> None:
    # NTFS can extend a file's length before the data lands, leaving a run
    # of NULs where the last records should be.
    p = tmp_path / "l.jsonl"
    p.write_bytes(_raw_line("k1") + b"\x00" * 64)
    led = Ledger(p)
    assert led.completed_keys() == {"k1"}
    led.append(_rec("k2"))
    assert led.completed_keys() == {"k1", "k2"}


def test_corruption_mid_file_loses_only_that_line(tmp_path: Path) -> None:
    p = tmp_path / "l.jsonl"
    p.write_bytes(_raw_line("k1") + b"{garbage\n" + _raw_line("k3"))
    assert Ledger(p).completed_keys() == {"k1", "k3"}


def test_blank_lines_are_ignored(tmp_path: Path) -> None:
    p = tmp_path / "l.jsonl"
    p.write_bytes(b"\n" + _raw_line("k1") + b"\n   \n\t\n" + _raw_line("k2") + b"\n")
    assert [r.cache_key for r in Ledger(p).read_all()] == ["k1", "k2"]


@pytest.mark.parametrize(
    "line",
    [
        b"[1, 2, 3]",
        b'"just a string"',
        b"42",
        b"null",
        b"{}",
        b'{"cache_key": "k9"}',  # valid JSON, fails record validation
    ],
)
def test_valid_json_that_is_not_a_record_is_skipped(
    tmp_path: Path, line: bytes
) -> None:
    p = tmp_path / "l.jsonl"
    p.write_bytes(_raw_line("k1") + line + b"\n" + _raw_line("k2"))
    assert Ledger(p).completed_keys() == {"k1", "k2"}


def test_record_with_unknown_field_is_not_completed(tmp_path: Path) -> None:
    # extra="forbid": a line carrying a stray field is unreadable, so its
    # generation must rerun rather than be trusted.
    p = tmp_path / "l.jsonl"
    d = json.loads(_raw_line("k2"))
    d["api_key"] = "leaked"
    p.write_bytes(_raw_line("k1") + json.dumps(d).encode() + b"\n")
    assert Ledger(p).completed_keys() == {"k1"}


# --- Windows line endings and encoding ----------------------------------


def test_crlf_line_endings_are_read(tmp_path: Path) -> None:
    # Git autocrlf, PowerShell Out-File and Notepad all produce these.
    p = tmp_path / "l.jsonl"
    p.write_bytes(_raw_line("k1").replace(b"\n", b"\r\n")
                  + _raw_line("k2").replace(b"\n", b"\r\n"))
    assert [r.cache_key for r in Ledger(p).read_all()] == ["k1", "k2"]


def test_append_after_crlf_file_stays_readable(tmp_path: Path) -> None:
    p = tmp_path / "l.jsonl"
    p.write_bytes(_raw_line("k1").replace(b"\n", b"\r\n"))
    led = Ledger(p)
    led.append(_rec("k2"))
    assert led.completed_keys() == {"k1", "k2"}


def test_file_ending_in_lone_cr_is_repaired(tmp_path: Path) -> None:
    p = tmp_path / "l.jsonl"
    p.write_bytes(_raw_line("k1").rstrip(b"\n") + b"\r")
    led = Ledger(p)
    led.append(_rec("k2"))
    assert led.completed_keys() == {"k1", "k2"}


def test_append_writes_lf_only_on_every_platform(tmp_path: Path) -> None:
    # Text-mode append on Windows would translate "\n" to "\r\n".
    p = tmp_path / "l.jsonl"
    led = Ledger(p)
    led.append(_rec("k1"))
    led.append(_rec("k2"))
    data = p.read_bytes()
    assert b"\r" not in data
    assert data.endswith(b"\n")


def test_embedded_newlines_and_line_separators_do_not_split_a_record(
    tmp_path: Path,
) -> None:
    # str.splitlines() would also split on \x85, \x0b, \x0c, \x1c-\x1e,
    # U+2028 and U+2029, all of which ensure_ascii=False leaves raw.
    nasty = "a\nb\r\nc\x85d\x0be\x0cf\x1cg h i\rj"
    p = tmp_path / "l.jsonl"
    led = Ledger(p)
    led.append(_rec("k1", raw_response=nasty))
    led.append(_rec("k2"))
    recs = led.read_all()
    assert [r.cache_key for r in recs] == ["k1", "k2"]
    assert recs[0].raw_response == nasty
    assert p.read_bytes().count(b"\n") == 2


def test_non_ascii_is_stored_as_utf8_not_locale_codepage(tmp_path: Path) -> None:
    # Windows default encoding (cp936/cp1252) must never be involved.
    p = tmp_path / "l.jsonl"
    led = Ledger(p)
    led.append(_rec("k1", raw_response="厦门三日游 \U0001f30a"))
    assert "厦门三日游 \U0001f30a".encode() in p.read_bytes()
    assert led.read_all()[0].raw_response == "厦门三日游 \U0001f30a"


def test_lone_surrogate_in_response_is_still_recorded(tmp_path: Path) -> None:
    # A model reply can carry an unpaired surrogate (e.g. via a JSON "\ud83d"
    # escape). UTF-8 cannot encode it; losing the whole generation over it
    # would be a harness failure charged to nobody.
    led = Ledger(tmp_path / "l.jsonl")
    led.append(_rec("k1", raw_response="bad \ud83d tail"))
    assert led.read_all()[0].raw_response == "bad \ud83d tail"


def test_utf8_bom_at_file_start_is_tolerated(tmp_path: Path) -> None:
    # Notepad and PowerShell 5 add a BOM when a user touches the file.
    p = tmp_path / "l.jsonl"
    p.write_bytes(b"\xef\xbb\xbf" + _raw_line("k1") + _raw_line("k2"))
    assert Ledger(p).completed_keys() == {"k1", "k2"}


def test_large_record_roundtrip(tmp_path: Path) -> None:
    big = "x" * 2_000_000
    led = Ledger(tmp_path / "l.jsonl")
    led.append(_rec("k1", raw_response=big))
    assert led.read_all()[0].raw_response == big


# --- Review Focus 2: exclusive lock ---------------------------------------


def test_second_lock_is_refused(tmp_path: Path) -> None:
    p = tmp_path / "l.jsonl"
    a = Ledger(p)
    a.acquire_lock()
    with pytest.raises(LedgerLocked) as exc:
        Ledger(p).acquire_lock()
    assert str(p) + ".lock" in str(exc.value)
    a.release_lock()
    Ledger(p).acquire_lock()  # released, so this succeeds


def test_lock_file_records_pid_and_iso_start_time(tmp_path: Path) -> None:
    p = tmp_path / "l.jsonl"
    Ledger(p).acquire_lock()
    info = json.loads(Path(str(p) + ".lock").read_text(encoding="utf-8"))
    assert info["pid"] == os.getpid()
    from datetime import datetime

    assert datetime.fromisoformat(info["started_at"]).tzinfo is not None


def test_lock_error_names_the_recorded_holder(tmp_path: Path) -> None:
    p = tmp_path / "l.jsonl"
    Ledger(p).acquire_lock()
    with pytest.raises(LedgerLocked) as exc:
        Ledger(p).acquire_lock()
    assert str(os.getpid()) in str(exc.value)


def test_lock_error_is_clear_even_if_lock_file_is_unreadable(tmp_path: Path) -> None:
    # Crash between O_CREAT and the write leaves an empty lock file. It must
    # still block, and still name the path.
    p = tmp_path / "l.jsonl"
    lock = Path(str(p) + ".lock")
    lock.write_bytes(b"")
    with pytest.raises(LedgerLocked) as exc:
        Ledger(p).acquire_lock()
    assert str(lock) in str(exc.value)


def test_lock_does_not_check_whether_recorded_pid_is_alive(tmp_path: Path) -> None:
    # Deliberate: liveness guessing is wrong in both directions.
    p = tmp_path / "l.jsonl"
    Path(str(p) + ".lock").write_text(
        json.dumps({"pid": 2**22 + 12345, "started_at": "2020-01-01T00:00:00+00:00"}),
        encoding="utf-8",
    )
    with pytest.raises(LedgerLocked):
        Ledger(p).acquire_lock()


def test_force_unlock_overrides(tmp_path: Path) -> None:
    p = tmp_path / "l.jsonl"
    Ledger(p).acquire_lock()
    Ledger(p).acquire_lock(force=True)


def test_force_unlock_works_when_no_lock_exists(tmp_path: Path) -> None:
    Ledger(tmp_path / "l.jsonl").acquire_lock(force=True)


def test_force_unlock_works_on_a_corrupt_lock_file(tmp_path: Path) -> None:
    p = tmp_path / "l.jsonl"
    Path(str(p) + ".lock").write_bytes(b"\x00\xff garbage")
    Ledger(p).acquire_lock(force=True)


def test_release_removes_the_lock_file(tmp_path: Path) -> None:
    p = tmp_path / "l.jsonl"
    led = Ledger(p)
    led.acquire_lock()
    assert Path(str(p) + ".lock").exists()
    led.release_lock()
    assert not Path(str(p) + ".lock").exists()


def test_release_is_idempotent_and_safe_without_acquire(tmp_path: Path) -> None:
    led = Ledger(tmp_path / "l.jsonl")
    led.release_lock()
    led.acquire_lock()
    led.release_lock()
    led.release_lock()


def test_release_does_not_delete_a_lock_taken_over_by_force(tmp_path: Path) -> None:
    # A was force-unlocked by B. When A finally exits and releases, it must
    # not remove B's lock and re-open the window for a third writer.
    p = tmp_path / "l.jsonl"
    a = Ledger(p)
    a.acquire_lock()
    b = Ledger(p)
    b.acquire_lock(force=True)
    a.release_lock()
    with pytest.raises(LedgerLocked):
        Ledger(p).acquire_lock()
    b.release_lock()
    Ledger(p).acquire_lock()


def test_failed_acquire_does_not_release_the_holders_lock(tmp_path: Path) -> None:
    p = tmp_path / "l.jsonl"
    a = Ledger(p)
    a.acquire_lock()
    loser = Ledger(p)
    with pytest.raises(LedgerLocked):
        loser.acquire_lock()
    loser.release_lock()
    with pytest.raises(LedgerLocked):
        Ledger(p).acquire_lock()


def test_context_manager_releases_on_exception(tmp_path: Path) -> None:
    p = tmp_path / "l.jsonl"
    with contextlib.suppress(ValueError), Ledger(p):
        raise ValueError
    Ledger(p).acquire_lock()


def test_context_manager_refuses_when_locked_and_leaves_lock_intact(
    tmp_path: Path,
) -> None:
    p = tmp_path / "l.jsonl"
    holder = Ledger(p)
    holder.acquire_lock()
    with pytest.raises(LedgerLocked), Ledger(p):
        pytest.fail("body must not run while another run holds the lock")
    with pytest.raises(LedgerLocked):
        Ledger(p).acquire_lock()


def test_lock_creates_missing_parent_directory(tmp_path: Path) -> None:
    led = Ledger(tmp_path / "out" / "l.jsonl")
    led.acquire_lock()
    led.release_lock()


def test_lock_does_not_touch_the_ledger_file(tmp_path: Path) -> None:
    p = tmp_path / "l.jsonl"
    led = Ledger(p)
    led.acquire_lock()
    assert not p.exists()
    led.release_lock()


def test_append_and_read_work_while_lock_is_held(tmp_path: Path) -> None:
    # On Windows an open lock handle must not block the ledger itself, and
    # release must not fail because a handle was left open.
    p = tmp_path / "l.jsonl"
    with Ledger(p) as led:
        led.append(_rec("k1"))
        assert led.completed_keys() == {"k1"}
    assert not Path(str(p) + ".lock").exists()
