"""Finality tracking: :class:`FinalityTracker`, a background thread polling the
node's ``safe`` and ``finalized`` tags, so a run takes "send time + one
finality window" instead of N finality windows. Each row says where its
safe time came from.
"""

from __future__ import annotations

import threading
import time
from typing import Callable, List, Optional

from anchor_ml.chain import to_hex
from anchor_ml.measurement.transactions import SafeSource, TxMeasurement


_UNSUPPORTED_MARKERS = (
    "not supported", "unsupported", "method not found", "-32601",
    "invalid block tag", "unknown block tag", "invalid argument",
)


def _tag_unsupported(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(marker in text for marker in _UNSUPPORTED_MARKERS)


class FinalityTracker:
    """Polls the ``safe`` / ``finalized`` tags and stamps tracked txs.

    A tx counts as safe/final once the tag's block number reaches the tx's
    block. At finalization the canonical block hash at that height is compared
    with the receipt's, so a reorg shows up as ``reorged=True``.

    Only a "tag not supported" answer turns ``safe`` tracking off; other
    errors (rate limits, timeouts) are retried with backoff and the next poll
    tries again.
    """

    def __init__(
        self,
        w3,
        poll_s: float,
        *,
        clock: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
        retries: int = 3,
        backoff_s: float = 0.5,
    ):
        self.w3 = w3
        self.poll_s = poll_s
        self.clock = clock
        self.sleep = sleep
        self.retries = retries
        self.backoff_s = backoff_s
        self._pending: List[TxMeasurement] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.safe_supported = True
        self.errors = 0

    def track(self, m: TxMeasurement) -> None:
        with self._lock:
            self._pending.append(m)

    @property
    def pending(self) -> int:
        with self._lock:
            return sum(1 for m in self._pending if m.finality_ms is None)

    def _tag_number(self, tag: str) -> Optional[int]:
        for attempt in range(self.retries):
            try:
                return int(self.w3.eth.get_block(tag)["number"])
            except Exception as exc:
                self.errors += 1
                if _tag_unsupported(exc):
                    if tag == "safe":
                        self.safe_supported = False
                    return None
                if attempt + 1 < self.retries:
                    self.sleep(self.backoff_s * 2 ** attempt)
        return None

    def poll_once(self) -> None:
        with self._lock:
            todo = [m for m in self._pending if m.finality_ms is None]
        if not todo:
            return
        safe_n = self._tag_number("safe") if self.safe_supported else None
        final_n = self._tag_number("finalized")
        now = self.clock()
        for m in todo:
            if m.block_number is None:
                continue
            elapsed = (now - m.submitted_perf) * 1000
            if safe_n is not None and m.safe_ms is None and safe_n >= m.block_number:
                m.safe_ms = elapsed
                m.safe_source = SafeSource.TAG.value
            if final_n is not None and final_n >= m.block_number:
                if m.safe_ms is None:
                    m.safe_ms = elapsed  # finalized implies safe
                    m.safe_source = SafeSource.DERIVED.value
                m.finality_ms = elapsed
                try:
                    canonical = to_hex(self.w3.eth.get_block(m.block_number)["hash"])
                    m.reorged = canonical.lower() != m.block_hash.lower()
                except Exception:
                    m.reorged = None

    def _run(self) -> None:
        while not self._stop.is_set():
            self.poll_once()
            self._stop.wait(self.poll_s)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="finality", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.poll_s + 5)

    def wait_all(
        self, timeout_s: float, *, progress: Optional[Callable[[int, float], None]] = None,
        progress_every_s: float = 30.0,
    ) -> bool:
        start = self.clock()
        last = start
        while self.pending:
            now = self.clock()
            if now - start > timeout_s:
                return False
            if progress and now - last >= progress_every_s:
                progress(self.pending, now - start)
                last = now
            self.sleep(min(1.0, self.poll_s))
        return True
