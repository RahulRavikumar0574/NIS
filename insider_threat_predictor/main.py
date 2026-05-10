from __future__ import annotations

import logging
import signal
import sys
import time

from insider_threat_predictor.config.settings import (
    LOG_FILE_PATH,
    LOG_POLL_INTERVAL_SECONDS,
    MAX_EVENT_QUEUE_SIZE,
)
from insider_threat_predictor.data_stream.log_listener import LogListener


def configure_logging() -> None:
    """
    Configure application-wide logging.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def main() -> None:
    """
    Entry point for the real-time log ingestion service.

    - Configures logging.
    - Starts a LogListener watching system.log.
    - Periodically logs a debug view of the latest event (for verification).
    """
    configure_logging()
    logger = logging.getLogger(__name__)

    logger.info("Starting real-time log ingestion.")
    logger.info("Watching log file: %s", LOG_FILE_PATH)

    listener = LogListener(
        log_path=LOG_FILE_PATH,
        poll_interval=LOG_POLL_INTERVAL_SECONDS,
        from_start=False,
        max_queue_size=MAX_EVENT_QUEUE_SIZE,
    )
    listener.start()

    def shutdown(signum, _frame) -> None:
        logger.info("Received signal %s, shutting down log ingestion.", signum)
        listener.stop()
        sys.exit(0)

    # Register clean shutdown handlers where supported.
    signal.signal(signal.SIGINT, shutdown)
    try:
        signal.signal(signal.SIGTERM, shutdown)
    except (AttributeError, ValueError):
        # SIGTERM may not be available or settable on some platforms (e.g. Windows).
        pass

    try:
        while True:
            # In Phase 1 we just keep the service alive and optionally emit
            # a debug view of the latest event for manual verification.
            time.sleep(5)
            if listener.events:
                latest = listener.events[-1]
                logger.debug(
                    "Latest event | user=%s | action=%s | resource=%s | privilege=%s | ts=%s",
                    latest.user_id,
                    latest.action_type,
                    latest.resource,
                    latest.privilege_level,
                    latest.timestamp.isoformat(),
                )
    except KeyboardInterrupt:
        shutdown(signal.SIGINT, None)


if __name__ == "__main__":
    main()

