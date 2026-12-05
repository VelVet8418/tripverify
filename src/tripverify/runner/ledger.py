"""Append-only JSONL ledger with crash-tolerant resume and an exclusive lock.

The ledger is the single source of truth for a long batch: a generation is
"done" if and only if a readable record for its cache key is on disk. Every
design choice here follows from one rule, *a line that cannot be read is a
generation that did not complete, and it reruns*.

Crash model
-----------
A process can die at any byte of a write, so the worst case is a final line
that is half-written JSON (or, after power loss on NTFS, a run of NUL bytes,
or a UTF-8 sequence cut in two). The reader skips any line that is blank,
undecodable, not JSON, or not a valid :class:`GenerationRecord`, so a crash
costs exactly the line being written and nothing else. The writer repairs a
missing trailing newline before it appends, so the next record starts on a
line of its own instead of being glued onto the broken one.

The file is handled as bytes and split on ``b"\\n"`` only. Text mode would
translate line endings on Windows and, worse, ``str.splitlines`` also splits
on ``\\x85``, U+2028 and friends, which ``ensure_ascii=False`` leaves raw
inside a model's reply. Windows tools that rewrite the file with CRLF endings
are tolerated on read.

Locking
-------
:meth:`Ledger.acquire_lock` creates ``<ledger>.lock`` with
``O_CREAT | O_EXCL`` and records the pid and start time. It exists because two
processes appending to one ledger interleave writes in ways the in-process
single-writer discipline cannot prevent.

It deliberately does **not** try to decide whether the recorded pid is still
alive. A wrong guess fails in both directions: declaring a live run dead
permits exactly the corruption the lock exists to prevent, and declaring a
dead run alive (pid reuse is routine on Windows) blocks a legitimate resume
after a crash. The operator can tell which is true using information this
process does not have, so the lock reports who holds it and ``force=True``
lets the operator override.
"""

from __future__ import annotations

import contextlib
import json
import os
import secrets
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Final, Self

from pydantic import ValidationError

from tripverify.runner.outcome import GenerationRecord

__all__ = ["Ledger", "LedgerLocked"]

#: Windows opens os.open() descriptors in text mode unless told otherwise.
_O_BINARY: Final[int] = getattr(os, "O_BINARY", 0)


class LedgerLocked(RuntimeError):
    """Another run holds the ledger lock.

    The message names the lock file, because the operator's next step is to
    look at it, or delete it if the run that made it is known to be dead.
    """


class Ledger:
    """One append-only JSONL file of :class:`GenerationRecord` lines.

    ``append`` is meant to be called from a single writer. The ledger does not
    require the lock to append or read, so tests and read-only tooling can use
    it freely; the driver is what acquires the lock.
    """

    def __init__(self, path: Path) -> None:
        self.path: Final[Path] = Path(path)
        self.lock_path: Final[Path] = Path(str(self.path) + ".lock")
        #: Exact bytes this instance wrote to the lock file, or None. Release
        #: only removes a lock whose content still matches, so a run that was
        #: force-unlocked cannot delete its replacement's lock on exit.
        self._lock_token: bytes | None = None

    # --- writing ---------------------------------------------------------

    def append(self, record: GenerationRecord) -> None:
        """Append one record as one line, flushed and fsynced.

        If the file is non-empty and does not end in ``"\\n"`` (a crash left a
        partial line), a newline is written first. The check runs on every
        append, not once per session: it is one byte read, and it keeps the
        invariant true even if something else touched the file in between.
        The newline and the record go out in a single ``write`` call.
        """
        line = _encode(record).encode("utf-8") + b"\n"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # "a+b": binary (no CRLF translation), appends always land at EOF,
        # and "+" lets us peek at the last byte.
        with self.path.open("a+b") as fh:
            end = fh.seek(0, os.SEEK_END)
            if end > 0:
                fh.seek(end - 1)
                if fh.read(1) != b"\n":
                    line = b"\n" + line
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())

    # --- reading ---------------------------------------------------------

    def read_all(self) -> list[GenerationRecord]:
        """Every readable record, in file order, duplicates included.

        Lines that are blank, undecodable, not JSON or not a valid record are
        skipped silently: they are generations that did not complete.
        """
        return list(self._iter_records())

    def completed_keys(self) -> set[str]:
        """Cache keys with at least one readable record.

        Streams the file and keeps only the keys, so a ledger of tens of
        thousands of full responses is not held in memory. Note this includes
        ``TRANSPORT_FAIL`` records; deciding those are not "done" is the
        driver's job, not the ledger's.
        """
        return {r.cache_key for r in self._iter_records()}

    def _iter_records(self) -> Iterator[GenerationRecord]:
        try:
            fh = self.path.open("rb")
        except FileNotFoundError:
            return
        with fh:
            # Binary iteration splits on b"\n" only, one line at a time.
            for raw in fh:
                rec = _parse_line(raw)
                if rec is not None:
                    yield rec

    # --- locking ---------------------------------------------------------

    def acquire_lock(self, force: bool = False) -> None:
        """Take the exclusive lock, or raise :class:`LedgerLocked`.

        With ``force=True`` any existing lock file is removed first. There is
        no liveness check of the recorded pid; see the module docstring.
        """
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        if force:
            with contextlib.suppress(FileNotFoundError):
                self.lock_path.unlink()
        token = json.dumps(
            {
                "pid": os.getpid(),
                "started_at": datetime.now(UTC).isoformat(),
                "nonce": secrets.token_hex(8),
            }
        ).encode("utf-8")
        try:
            fd = os.open(
                self.lock_path,
                os.O_CREAT | os.O_EXCL | os.O_WRONLY | _O_BINARY,
            )
        except FileExistsError:
            raise LedgerLocked(self._locked_message()) from None
        try:
            with os.fdopen(fd, "wb") as fh:  # closes fd, even on error
                fh.write(token)
                fh.flush()
                os.fsync(fh.fileno())
        except BaseException:
            # Do not leave an orphan lock that nobody holds.
            with contextlib.suppress(OSError):
                self.lock_path.unlink()
            raise
        self._lock_token = token

    def release_lock(self) -> None:
        """Remove the lock if this instance still owns it; otherwise no-op."""
        token, self._lock_token = self._lock_token, None
        if token is None:
            return
        try:
            if self.lock_path.read_bytes() != token:
                return  # taken over by a forced run; not ours to delete
            self.lock_path.unlink()
        except FileNotFoundError:
            pass

    def __enter__(self) -> Self:
        self.acquire_lock()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.release_lock()

    def _locked_message(self) -> str:
        try:
            info = json.loads(self.lock_path.read_bytes().decode("utf-8"))
            holder = (
                f" It was created by pid {info['pid']} at {info['started_at']}."
            )
        except (OSError, ValueError, KeyError, TypeError):
            holder = " Its contents could not be read."
        return (
            f"Ledger is locked: {self.lock_path}.{holder} "
            "Another run may be using this ledger. If you are certain it is "
            "not, delete the lock file or re-run with --force-unlock."
        )


def _encode(record: GenerationRecord) -> str:
    """Serialise one record to a single line of JSON (no trailing newline)."""
    data: dict[str, Any] = record.model_dump(mode="json")
    text = json.dumps(data, ensure_ascii=False)
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        # An unpaired surrogate in a model reply cannot be UTF-8 encoded.
        # Escaping it keeps the generation on disk; json.loads restores it.
        text = json.dumps(data, ensure_ascii=True)
    return text


def _parse_line(raw: bytes) -> GenerationRecord | None:
    """Return the record on one raw line, or None if it is not readable."""
    try:
        # utf-8-sig drops a BOM an editor may have added at the file start.
        text = raw.decode("utf-8-sig").strip()
    except UnicodeDecodeError:
        return None
    if not text:
        return None
    try:
        obj = json.loads(text)
        return GenerationRecord.model_validate(obj)
    except (ValueError, ValidationError, RecursionError):
        return None
