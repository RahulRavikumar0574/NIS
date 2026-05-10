from __future__ import annotations

import logging
import threading
import time
from collections import deque
from pathlib import Path
from typing import Deque, Iterable, Optional

from .log_parser import LogEvent, LogParser
from insider_threat_predictor.privacy.security_utils import (
    compute_log_hash, 
    compute_hmac, 
    verify_hmac,
    sign_payload
)
from insider_threat_predictor.config import settings

logger = logging.getLogger(__name__)


class LogListener:
    """
    Tail a log file and convert new lines into structured events.

    This implementation uses a simple polling-based "tail -f" approach so it
    works cross-platform without extra dependencies.

    Parsed events are kept in an in-memory deque with a configurable maximum
    size to avoid unbounded growth. Downstream components (feature engine,
    risk engine, dashboard) can read from this buffer.
    """

    def __init__(
        self,
        log_path: Path | str,
        parser: Optional[LogParser] = None,
        poll_interval: float = 1.0,
        from_start: bool = False,
        max_queue_size: int = 10_000,
    ) -> None:
        """
        Args:
            log_path: Path to the log file (e.g. system.log).
            parser: Optional LogParser instance. A default parser is used
                    if none is provided.
            poll_interval: Sleep interval (seconds) between EOF checks.
            from_start: If True, read the file from the beginning on startup.
                        If False, seek to end and only consume new lines.
            max_queue_size: Maximum number of recent events kept in memory.
        """
        self.log_path = Path(log_path)
        self.parser = parser or LogParser()
        self.poll_interval = poll_interval
        self.from_start = from_start

        self._events: Deque[LogEvent] = deque(maxlen=max_queue_size)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_integrity_hash: str = "0" * 64

    @property
    def events(self) -> Deque[LogEvent]:
        """
        Return the internal deque of recent events.

        Callers should treat this as read-only or copy/snapshot it before
        iterating in long-running operations.
        """
        return self._events

    def snapshot(self) -> Iterable[LogEvent]:
        """
        Take a snapshot (shallow copy) of the current event buffer.
        """
        return list(self._events)

    def start(self) -> None:
        """
        Start the background listener thread.
        """
        if self._thread and self._thread.is_alive():
            logger.warning("LogListener already running for %s", self.log_path)
            return

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name=f"LogListener-{self.log_path.name}",
            daemon=True,
        )
        self._thread.start()
        logger.info("Started LogListener for %s", self.log_path)

    def stop(self) -> None:
        """
        Signal the listener to stop and wait for the thread to exit.
        """
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5)
        logger.info("Stopped LogListener for %s", self.log_path)

    def _run(self) -> None:
        """
        Internal loop that tails the log file and parses incoming lines.
        """
        try:
            # Use utf-8 with replacement to be resilient to occasional
            # encoding issues (e.g. BOMs or mixed encodings from external tools).
            with self.log_path.open("r", encoding="utf-8", errors="replace") as fh:
                # Seek to end or beginning based on configuration.
                if not self.from_start:
                    fh.seek(0, 2)  # 2 == os.SEEK_END

                while not self._stop_event.is_set():
                    position = fh.tell()
                    line = fh.readline()
                    if not line:
                        # No new data; rewind and sleep briefly.
                        fh.seek(position)
                        time.sleep(self.poll_interval)
                        continue

                    event = self.parser.parse_line(line)
                    if event is not None:
                        # Phase 2: HMAC Verification (if enforced)
                        if settings.ENFORCE_HMAC_VERIFICATION:
                            if not event.hmac or not verify_hmac(event.raw, event.hmac, settings.INSIDER_HMAC_KEY):
                                logger.error("HMAC verification failed for log: %s", line)
                                continue

                        # Phase 1: Hash Chaining
                        # Compute and attach integrity hash as part of a
                        # simple append-only hash chain.
                        integrity_hash = compute_log_hash(
                            self._last_integrity_hash, event.raw
                        )
                        event.previous_hash = self._last_integrity_hash
                        event.integrity_hash = integrity_hash
                        self._last_integrity_hash = integrity_hash

                        # Phase 2: Attach HMAC (if not already present/verified)
                        if not event.hmac:
                            event.hmac = compute_hmac(event.raw, settings.INSIDER_HMAC_KEY)

                        # Phase 2 OPTIONAL: Digital signature for high-risk (simulated here)
                        # In a real system, this would be based on risk score from models
                        if "ADMIN" in event.action_type or (event.privilege_level and "admin" in event.privilege_level.lower()):
                            if settings.RSA_PRIVATE_KEY_PATH.exists():
                                event.signature = sign_payload(event.raw, str(settings.RSA_PRIVATE_KEY_PATH))

                        self._events.append(event)
        except FileNotFoundError:
            logger.error("Log file %s does not exist.", self.log_path)
        except Exception:
            logger.exception(
                "Unexpected error while listening to log file %s", self.log_path
            )

