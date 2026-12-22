"""agent-inspector event store: fire-and-forget queue + background SQLite writer.

Hot-path invariant (mirrors ``agent/monitoring/emitter.py``): ``record()`` returns in
microseconds, never blocks on disk, never raises into the caller. On a full queue the
oldest event is dropped (bounded memory, newest-wins). A daemon thread drains batches,
redacts, serialises and INSERTs into a per-profile SQLite database (WAL). Retention is
row-capped: when the table exceeds ``max_rows`` the oldest rows are pruned.

This is a LOCAL audit store, not the content-free monitoring plane: payloads (capped and
redacted) are persisted so compaction/summary/inference traffic can be inspected after
the fact. Secrets keys are masked; long strings are truncated before they reach disk.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

_MAX_QUEUE = 10_000
_DRAIN_BATCH = 128
_MAX_STRING_CHARS = 1_200
_MAX_LIST_ITEMS = 40
_MAX_DEPTH = 6
_MAX_PAYLOAD_BYTES = 256_000
_SECRET_KEY_RE = re.compile(
    r"(api[_-]?key|secret|password|token|credential|authorization|cookie|bearer|private[_-]?key)",
    re.IGNORECASE,
)
_REDACTED = "***redacted***"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    hook TEXT NOT NULL,
    session_id TEXT NOT NULL DEFAULT '',
    task_id TEXT NOT NULL DEFAULT '',
    turn_id TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL DEFAULT '',
    kind TEXT NOT NULL DEFAULT '',
    payload TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS events_ts ON events (ts);
CREATE INDEX IF NOT EXISTS events_session ON events (session_id);
CREATE INDEX IF NOT EXISTS events_hook ON events (hook);
"""


def _redact_value(value: Any, depth: int = 0) -> Any:
    """Recursively mask secret-looking keys, truncate long strings/lists/depth."""
    if depth > _MAX_DEPTH:
        return "<depth limit>"
    if isinstance(value, str):
        if len(value) > _MAX_STRING_CHARS:
            return value[:_MAX_STRING_CHARS] + f"...[+{len(value) - _MAX_STRING_CHARS} chars]"
        return value
    if isinstance(value, dict):
        out: Dict[str, Any] = {}
        for key, item in value.items():
            # Only STRING values are masked: secret keys carry strings, while
            # count/usage keys named like tokens (tokens_before, completion_tokens)
            # are numbers and must survive for the token accounting to work.
            if _SECRET_KEY_RE.search(str(key)) and isinstance(item, str):
                out[str(key)] = _REDACTED
            else:
                out[str(key)] = _redact_value(item, depth + 1)
        return out
    if isinstance(value, (list, tuple)):
        items = [_redact_value(item, depth + 1) for item in list(value)[:_MAX_LIST_ITEMS]]
        if len(value) > _MAX_LIST_ITEMS:
            items.append(f"<+{len(value) - _MAX_LIST_ITEMS} more>")
        return items
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return f"<{type(value).__name__}>"


def _serialise(payload: Dict[str, Any]) -> str:
    redacted = _redact_value(payload)
    try:
        text = json.dumps(redacted, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        text = json.dumps({"<unserialisable>": str(type(payload))}, ensure_ascii=False)
    if len(text) > _MAX_PAYLOAD_BYTES:
        text = text[:_MAX_PAYLOAD_BYTES] + f"...[+{len(text) - _MAX_PAYLOAD_BYTES} bytes]"
    return text


class InspectorStore:
    """Owns the queue, the writer thread and the SQLite handle.

    Keyed by the owning profile's home: one process serves many profiles, so the
    database path is resolved per store instance from ``get_hermes_home()`` and never
    cached as a module constant.
    """

    def __init__(self, db_path: Path, *, max_rows: int = 50_000) -> None:
        self._path = Path(db_path)
        self._max_rows = max_rows
        self._queue: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=_MAX_QUEUE)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._started = False
        self._conn: Optional[sqlite3.Connection] = None
        self.enqueued = 0
        self.written = 0
        self.dropped = 0

    # ── hot path ────────────────────────────────────────────────────────────
    def record(self, hook: str, **fields: Any) -> None:
        """Enqueue one event. Never blocks, never raises."""
        event: Dict[str, Any] = {"hook": hook, "ts": time.time()}
        event.update(fields)
        try:
            self._ensure_started()
            try:
                self._queue.put_nowait(event)
                self.enqueued += 1
            except queue.Full:
                try:
                    self._queue.get_nowait()
                    self._queue.task_done()
                    self.dropped += 1
                    self._queue.put_nowait(event)
                except Exception:
                    self.dropped += 1
        except Exception:
            logger.debug("agent-inspector record failed", exc_info=True)

    # ── writer thread ───────────────────────────────────────────────────────
    def _ensure_started(self) -> None:
        if self._started:
            return
        with self._lock:
            if self._started:
                return
            self._thread = threading.Thread(
                target=self._run, name="agent-inspector-writer", daemon=True)
            self._thread.start()
            self._started = True

    def _open(self) -> sqlite3.Connection:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._path), check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.executescript(_SCHEMA)
        return conn

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                first = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            batch = [first]
            while len(batch) < _DRAIN_BATCH:
                try:
                    batch.append(self._queue.get_nowait())
                except queue.Empty:
                    break
            try:
                self._write_batch(batch)
            except Exception:
                logger.debug("agent-inspector batch write failed", exc_info=True)
            finally:
                for _ in batch:
                    self._queue.task_done()

    def _write_batch(self, batch: list) -> None:
        if self._conn is None:
            self._conn = self._open()
        rows = []
        for event in batch:
            hook = str(event.get("hook") or "")
            session_id = str(event.get("session_id") or "")
            task_id = str(event.get("task_id") or "")
            turn_id = str(event.get("turn_id") or "")
            model = str(event.get("model") or event.get("response_model") or "")
            kind = str(event.get("tool_name") or event.get("aux_task")
                       or event.get("kind") or hook)
            payload = {k: v for k, v in event.items() if k not in ("hook", "ts")}
            rows.append((float(event.get("ts") or time.time()), hook, session_id,
                         task_id, turn_id, model, kind, _serialise(payload)))
        self._conn.executemany(
            "INSERT INTO events (ts, hook, session_id, task_id, turn_id, model, kind, payload) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
        self._conn.commit()
        self.written += len(rows)
        self._maybe_prune()

    def _maybe_prune(self) -> None:
        if self._conn is None:
            return
        try:
            (count,) = self._conn.execute("SELECT COUNT(*) FROM events").fetchone()
            if count > self._max_rows:
                self._conn.execute(
                    "DELETE FROM events WHERE id <= (SELECT MIN(id) FROM events "
                    "OFFSET ? LIMIT 1)", (count - self._max_rows,))
                self._conn.commit()
        except Exception:
            logger.debug("agent-inspector prune failed", exc_info=True)

    # ── queries (read-only, safe from any thread) ───────────────────────────
    def _reader(self) -> Optional[sqlite3.Connection]:
        if not self._path.exists():
            return None
        return sqlite3.connect(f"file:{self._path}?mode=ro", uri=True)

    def counts(self) -> Dict[str, int]:
        conn = self._reader()
        if conn is None:
            return {}
        try:
            out: Dict[str, int] = {}
            for hook, n in conn.execute("SELECT hook, COUNT(*) FROM events GROUP BY hook"):
                out[str(hook)] = int(n)
            return out
        finally:
            conn.close()

    def tail(self, limit: int = 20) -> list:
        conn = self._reader()
        if conn is None:
            return []
        try:
            return conn.execute(
                "SELECT ts, hook, session_id, model, kind, payload FROM events "
                "ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        finally:
            conn.close()

    def search(self, term: str, limit: int = 20) -> list:
        conn = self._reader()
        if conn is None:
            return []
        try:
            return conn.execute(
                "SELECT ts, hook, session_id, model, kind, payload FROM events "
                "WHERE payload LIKE ? ORDER BY id DESC LIMIT ?",
                (f"%{term}%", limit)).fetchall()
        finally:
            conn.close()

    def token_totals(self) -> list:
        """Sum usage tokens from post_api_request / post_auxiliary_call payloads."""
        conn = self._reader()
        if conn is None:
            return []
        try:
            rows = conn.execute(
                "SELECT session_id, model, payload FROM events "
                "WHERE hook IN ('post_api_request', 'post_auxiliary_call') "
                "ORDER BY id").fetchall()
        finally:
            conn.close()
        totals: Dict[Any, list] = {}
        for session_id, model, payload_text in rows:
            try:
                payload = json.loads(payload_text)
            except json.JSONDecodeError:
                continue
            usage = payload.get("usage") or {}
            if not isinstance(usage, dict):
                continue
            key = (session_id, model)
            bucket = totals.setdefault(key, [0, 0, 0])
            for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
                value = usage.get(field)
                if isinstance(value, (int, float)):
                    bucket[{"prompt_tokens": 0, "completion_tokens": 1, "total_tokens": 2}[field]] += int(value)
        return [(k[0], k[1], v[0], v[1], v[2]) for k, v in sorted(totals.items())]

    def compactions(self, limit: int = 20) -> list:
        conn = self._reader()
        if conn is None:
            return []
        try:
            return conn.execute(
                "SELECT ts, kind, payload FROM events WHERE hook = 'post_compaction' "
                "ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        finally:
            conn.close()

    def stats(self) -> Dict[str, Any]:
        return {
            "path": str(self._path),
            "enqueued": self.enqueued,
            "written": self.written,
            "dropped": self.dropped,
            "queue": self._queue.qsize(),
            "rows": self._count_rows(),
        }

    def _count_rows(self) -> int:
        conn = self._reader()
        if conn is None:
            return 0
        try:
            (count,) = conn.execute("SELECT COUNT(*) FROM events").fetchone()
            return int(count)
        except Exception:
            return 0
        finally:
            conn.close()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None
        self._started = False


_STORES: Dict[Any, InspectorStore] = {}
_STORES_LOCK = threading.Lock()


def store_for(home: Any) -> InspectorStore:
    """One store per profile home (one process serves many profiles, so the home is
    resolved per call from the CURRENT scope, never cached at import)."""
    key = str(home)
    with _STORES_LOCK:
        existing = _STORES.get(key)
        if existing is not None:
            return existing
        store = InspectorStore(Path(home) / "agent-inspector" / "events.db")
        _STORES[key] = store
        return store


def current_store() -> InspectorStore:
    """The store for the currently-bound profile's home."""
    from hermes_constants import get_hermes_home

    return store_for(get_hermes_home())