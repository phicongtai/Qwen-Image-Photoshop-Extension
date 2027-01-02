"""Atomic File-Queue IPC watcher for firewall-resilient CEP communication."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait as wait_futures
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

RequestDispatcher = Callable[[str, dict[str, Any]], tuple[int, dict[str, Any]]]

_HEAVY_ACTIONS = frozenset({"draft", "jobs/draft", "final", "jobs/final"})
_DEFAULT_STALE_MAX_AGE_SEC = 3600.0


def _is_heavy_action(action: str) -> bool:
    """Return True for long-running render actions dispatched off the watcher thread."""
    return action.strip().lower().lstrip("/") in _HEAVY_ACTIONS


def write_json_atomic(path: Path, payload: dict[str, Any]) -> Path:
    """Write JSON atomically using a temporary file in the same directory and `os.replace`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    tmp_path = path.parent / tmp_name
    data = json.dumps(payload, ensure_ascii=False, indent=2)
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return path


class FileIPCWatcher:
    """Polls `IPC_DIR/requests/*.json` and emits atomic responses and progress files."""

    def __init__(
        self,
        ipc_dir: Path,
        dispatcher: RequestDispatcher,
        poll_interval_sec: float = 0.15,
        max_workers: int = 2,
    ) -> None:
        self.ipc_dir = Path(ipc_dir)
        self.requests_dir = self.ipc_dir / "requests"
        self.responses_dir = self.ipc_dir / "responses"
        self.progress_dir = self.ipc_dir / "progress"
        self._dispatcher = dispatcher
        self._poll_interval_sec = max(0.02, float(poll_interval_sec))
        self._max_workers = max(1, int(max_workers))
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._executor_lock = threading.Lock()
        self._executor: ThreadPoolExecutor | None = ThreadPoolExecutor(
            max_workers=self._max_workers,
            thread_name_prefix="qwen-ipc-worker",
        )

    def _get_executor(self) -> ThreadPoolExecutor:
        with self._executor_lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=self._max_workers,
                    thread_name_prefix="qwen-ipc-worker",
                )
            return self._executor

    def ensure_dirs(self) -> None:
        """Create required IPC queue subdirectories if they do not exist."""
        self.requests_dir.mkdir(parents=True, exist_ok=True)
        self.responses_dir.mkdir(parents=True, exist_ok=True)
        self.progress_dir.mkdir(parents=True, exist_ok=True)

    def prune_stale_files(self, max_age_sec: float = _DEFAULT_STALE_MAX_AGE_SEC) -> int:
        """Delete stale `responses/*.json` and `progress/*.json` older than `max_age_sec`."""
        self.ensure_dirs()
        cutoff = time.time() - max(0.0, float(max_age_sec))
        removed = 0
        for folder in (self.responses_dir, self.progress_dir):
            for path in folder.glob("*.json"):
                if not path.is_file():
                    continue
                try:
                    if path.stat().st_mtime < cutoff:
                        path.unlink(missing_ok=True)
                        removed += 1
                except OSError:
                    logger.debug("Could not prune stale IPC file: %s", path.name)
        return removed

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        """Start the background daemon watcher thread."""
        if self.is_running:
            return
        self.ensure_dirs()
        self.prune_stale_files(max_age_sec=_DEFAULT_STALE_MAX_AGE_SEC)
        self._get_executor()
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="qwen-ipc-watcher",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        """Signal the background thread to stop and shut down the worker executor cleanly."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None
        with self._executor_lock:
            executor = self._executor
            self._executor = None
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)

    def write_progress(self, job_id: str, payload: dict[str, Any]) -> Path:
        """Atomically publish live progress for `job_id` to `IPC_DIR/progress/{job_id}.json`."""
        self.progress_dir.mkdir(parents=True, exist_ok=True)
        body = dict(payload)
        body["job_id"] = job_id
        body.setdefault("updated_at", time.time())
        return write_json_atomic(self.progress_dir / f"{job_id}.json", body)

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                processed = self.process_once(wait_for_heavy=False)
            except Exception:
                logger.exception("Unhandled error in File-Queue IPC watcher loop")
                processed = 0
            if processed == 0:
                self._stop_event.wait(self._poll_interval_sec)

    def process_once(self, wait_for_heavy: bool = True) -> int:
        """Process all pending JSON request files currently in `IPC_DIR/requests/`.

        Heavy render actions (`draft`, `final`) execute on a bounded thread pool so
        lightweight control actions (`health`, `status`, `job_status`, `cancel`,
        `free_vram`, `shutdown`) remain responsive on the watcher thread.
        """
        self.ensure_dirs()
        req_files = sorted(
            p
            for p in self.requests_dir.glob("*.json")
            if p.is_file() and not p.name.startswith(".")
        )
        processed = 0
        pending_futures: list[Future[None]] = []
        for req_path in req_files:
            if self._stop_event.is_set():
                break
            fut = self._handle_request_file(req_path)
            if fut is not None:
                pending_futures.append(fut)
            processed += 1
        if wait_for_heavy and pending_futures:
            wait_futures(pending_futures)
        return processed

    def _dispatch_and_write(self, req_id: str, action: str, payload: dict[str, Any]) -> None:
        try:
            status_code, data = self._dispatcher(action, payload)
            ok = 200 <= status_code < 300
            response: dict[str, Any] = {
                "id": req_id,
                "ok": ok,
                "status_code": status_code,
            }
            if ok:
                response["data"] = data
            else:
                response["error"] = data.get("error", "request_failed")
                response["detail"] = data.get("detail")
        except Exception as exc:
            logger.exception("Error dispatching IPC action '%s' (id=%s)", action, req_id)
            response = {
                "id": req_id,
                "ok": False,
                "status_code": 500,
                "error": "internal_error",
                "detail": str(exc),
            }
        write_json_atomic(self.responses_dir / f"{req_id}.json", response)

    def _handle_request_file(self, req_path: Path) -> Future[None] | None:
        fallback_id = req_path.stem
        claim_path = req_path.parent / f".{req_path.name}.{uuid.uuid4().hex[:8]}.processing"
        try:
            os.replace(req_path, claim_path)
        except OSError:
            return None

        try:
            raw_text = claim_path.read_text(encoding="utf-8")
            envelope = json.loads(raw_text)
            if not isinstance(envelope, dict):
                raise ValueError("IPC request payload must be a JSON object")
        except Exception as exc:
            logger.warning("Invalid IPC request file %s: %s", req_path.name, exc)
            write_json_atomic(
                self.responses_dir / f"{fallback_id}.json",
                {
                    "id": fallback_id,
                    "ok": False,
                    "status_code": 400,
                    "error": "invalid_request",
                    "detail": str(exc),
                },
            )
            return None
        finally:
            self._safe_unlink(claim_path)

        req_id = str(envelope.get("id") or fallback_id)
        action = str(envelope.get("action") or envelope.get("endpoint") or "").strip()
        payload = envelope.get("payload")
        if payload is None:
            payload = {}
        if not isinstance(payload, dict):
            write_json_atomic(
                self.responses_dir / f"{req_id}.json",
                {
                    "id": req_id,
                    "ok": False,
                    "status_code": 400,
                    "error": "invalid_payload",
                    "detail": "Field 'payload' must be a JSON object",
                },
            )
            return None

        if _is_heavy_action(action):
            executor = self._get_executor()
            return executor.submit(self._dispatch_and_write, req_id, action, payload)

        self._dispatch_and_write(req_id, action, payload)
        return None

    @staticmethod
    def _safe_unlink(path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            logger.warning("Could not delete processed IPC request file: %s", path.name)
