"""
task_store.py — In-memory registry for tracking background task states.

Design: Uses a thread-safe dictionary keyed by UUID task_id to store the
status, result, and error for each background processing job.

Why in-memory (not Redis/Celery)?
  - For a single-server deployment (the default here), in-memory is fast,
    zero-dependency, and sufficient.
  - To scale to multiple workers, replace _store with a Redis-backed store
    using aioredis: `await redis.set(task_id, json.dumps(status_obj))`

Thread safety: Python's GIL protects dict reads/writes from race conditions
in CPython, but we use a threading.Lock for correctness under all runtimes.
"""

import threading
import uuid
from datetime import datetime
from enum import Enum
from typing import Any, Dict, Optional, List


# ─── Task State Enum ──────────────────────────────────────────────────────────

class TaskStatus(str, Enum):
    PENDING = "pending"       # Task received, not yet started
    PROCESSING = "processing" # Background worker is running
    DONE = "done"             # Completed successfully
    FAILED = "failed"         # Completed with an error


# ─── Internal Store ───────────────────────────────────────────────────────────

class _TaskStore:
    """
    Thread-safe in-memory store for task lifecycle tracking.
    Each task entry is a dict:
    {
        "task_id": str,
        "status": TaskStatus,
        "created_at": ISO datetime str,
        "completed_at": ISO datetime str | None,
        "result": Any | None,     # ArticleOut list on success
        "error": str | None,      # Error message on failure
        "meta": dict,             # Arbitrary metadata (e.g., title preview)
    }
    """

    def __init__(self) -> None:
        self._store: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()

    def create(self, meta: Optional[Dict] = None) -> str:
        """
        Register a new task and return its task_id (UUID4 string).
        Initial status is PENDING.
        """
        task_id = str(uuid.uuid4())
        with self._lock:
            self._store[task_id] = {
                "task_id": task_id,
                "status": TaskStatus.PENDING,
                "created_at": datetime.utcnow().isoformat() + "Z",
                "completed_at": None,
                "result": None,
                "error": None,
                "meta": meta or {},
            }
        return task_id

    def set_processing(self, task_id: str) -> None:
        """Mark task as actively processing."""
        with self._lock:
            if task_id in self._store:
                self._store[task_id]["status"] = TaskStatus.PROCESSING

    def set_done(self, task_id: str, result: Any) -> None:
        """Mark task as successfully completed with a result payload."""
        with self._lock:
            if task_id in self._store:
                self._store[task_id].update({
                    "status": TaskStatus.DONE,
                    "result": result,
                    "completed_at": datetime.utcnow().isoformat() + "Z",
                })

    def set_failed(self, task_id: str, error: str) -> None:
        """Mark task as failed with an error message."""
        with self._lock:
            if task_id in self._store:
                self._store[task_id].update({
                    "status": TaskStatus.FAILED,
                    "error": error,
                    "completed_at": datetime.utcnow().isoformat() + "Z",
                })

    def get(self, task_id: str) -> Optional[Dict[str, Any]]:
        """Return the task entry dict, or None if task_id is unknown."""
        with self._lock:
            return dict(self._store.get(task_id, {})) or None

    def get_all(self) -> List[Dict[str, Any]]:
        """Return a list of all current task entries."""
        with self._lock:
            return [dict(t) for t in self._store.values()]

    def purge_old(self, max_entries: int = 500) -> None:
        """
        Evict oldest completed tasks if the store grows too large.
        Called periodically to prevent unbounded memory growth.
        """
        with self._lock:
            if len(self._store) <= max_entries:
                return
            # Sort by created_at, evict oldest
            sorted_ids = sorted(
                self._store.keys(),
                key=lambda k: self._store[k]["created_at"],
            )
            to_remove = sorted_ids[: len(self._store) - max_entries]
            for tid in to_remove:
                del self._store[tid]


# ─── Singleton Instance ───────────────────────────────────────────────────────
# All modules import this single object — no need for dependency injection
task_store = _TaskStore()
