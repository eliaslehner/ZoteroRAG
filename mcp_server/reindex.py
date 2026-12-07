"""Run one incremental build at a time on the server's open collection."""

import logging
import threading
from concurrent.futures import Future

from indexer.build_index import build_index

logger = logging.getLogger(__name__)


class ReindexJob:
    def __init__(self, cfg, store, embedder):
        self.cfg = cfg
        self.store = store
        self.embedder = embedder
        self._lock = threading.Lock()
        self._job: Future | None = None

    def run(self, *, status_only: bool = False) -> dict:
        with self._lock:
            if not status_only and (self._job is None or self._job.done()):
                self._job = Future()
                threading.Thread(
                    target=self._build, args=(self._job,), name="reindex", daemon=True,
                ).start()
            job = self._job
        if job is None:
            return {"status": "idle"}
        if not job.done():
            return {"status": "running"}
        if error := job.exception():
            return {"status": "failed", "error": str(error)}
        return {"status": "completed", "papers": job.result()}

    def _build(self, job: Future) -> None:
        try:
            job.set_result(build_index(self.cfg, self.store, self.embedder))
        except Exception as exc:
            logger.exception("Background reindex failed")
            job.set_exception(exc)
