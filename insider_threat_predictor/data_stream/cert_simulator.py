from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Tuple

import pandas as pd

from insider_threat_predictor.config.settings import CERT_DATASET_ROOT, LOG_FILE_PATH

logger = logging.getLogger(__name__)


@dataclass
class CERTEvent:
    """
    Normalized representation of a single CERT dataset row.
    """

    timestamp: datetime
    user_id: str
    action_type: str
    resource: str


class CERTStreamSimulator:
    """
    Simulate a real-time event stream from the CERT insider threat dataset.

    Instead of using CERT as a static CSV for batch ML training, this simulator
    replays events in timestamp order and appends them as JSON log lines to
    the system log file. The existing pipeline (LogListener -> FeatureEngine ->
    RiskEngine -> Dashboard) then treats them exactly like live system events.
    """

    def __init__(
        self,
        dataset_root: Path | str | None = None,
        log_path: Path | str = LOG_FILE_PATH,
        speedup: float = 3600.0,
    ) -> None:
        """
        Args:
            dataset_root: Root directory of the CERT dataset. Defaults to
                          CERT_DATASET_ROOT from settings.
            log_path: Path to the log file to append JSON lines to.
            speedup: Time compression factor. For example, 3600.0 means
                     "1 hour of CERT time is replayed in 1 second of
                     wall-clock time". Set to a very large value to replay
                     as fast as possible.
        """
        self.dataset_root = Path(dataset_root) if dataset_root else CERT_DATASET_ROOT
        self.log_path = Path(log_path)
        self.speedup = max(speedup, 1.0)

    # ------------------------------------------------------------------
    # Loading and normalization
    # ------------------------------------------------------------------
    def _load_logon_events(self) -> List[CERTEvent]:
        """
        Load logon.csv from the CERT dataset and map rows to CERTEvent.

        Expected columns (typical CERT schema):
            - date
            - user
            - pc
            - activity  (e.g., LOGON, LOGOFF)
        """
        path = self.dataset_root / "logon.csv"
        if not path.exists():
            logger.warning("CERT logon.csv not found at %s", path)
            return []

        df = pd.read_csv(path)
        if "date" not in df.columns or "user" not in df.columns:
            logger.warning("Unexpected schema for logon.csv: %s", df.columns.tolist())
            return []

        df["date"] = pd.to_datetime(df["date"])
        events: List[CERTEvent] = []
        for _, row in df.iterrows():
            ts = row["date"].to_pydatetime()
            user = str(row["user"])
            activity = str(row.get("activity", "LOGON"))
            pc = str(row.get("pc", ""))
            resource = f"pc:{pc}" if pc else "pc:unknown"
            events.append(
                CERTEvent(
                    timestamp=ts,
                    user_id=user,
                    action_type=activity,
                    resource=resource,
                )
            )
        return events

    def _load_file_events(self) -> List[CERTEvent]:
        """
        Load file.csv from the CERT dataset and map rows to CERTEvent.

        Expected columns (typical CERT schema):
            - date
            - user
            - pc
            - filename
            - activity (e.g., OPEN, WRITE, COPY)
        """
        path = self.dataset_root / "file.csv"
        if not path.exists():
            logger.warning("CERT file.csv not found at %s", path)
            return []

        df = pd.read_csv(path)
        required = {"date", "user", "filename"}
        if not required.issubset(df.columns):
            logger.warning("Unexpected schema for file.csv: %s", df.columns.tolist())
            return []

        df["date"] = pd.to_datetime(df["date"])
        events: List[CERTEvent] = []
        for _, row in df.iterrows():
            ts = row["date"].to_pydatetime()
            user = str(row["user"])
            activity = str(row.get("activity", "FILE"))
            filename = str(row.get("filename", ""))
            events.append(
                CERTEvent(
                    timestamp=ts,
                    user_id=user,
                    action_type=activity,
                    resource=filename,
                )
            )
        return events

    def iter_events(self) -> Iterable[Tuple[datetime, str]]:
        """
        Yield (timestamp, json_line) pairs for CERT events in chronological order.

        The json_line is formatted to match the LogParser expectations:
            {
              "timestamp": "...",
              "user_id": "...",
              "action_type": "...",
              "resource": "...",
              "privilege_level": null
            }
        """
        events: List[CERTEvent] = []
        events.extend(self._load_logon_events())
        events.extend(self._load_file_events())

        if not events:
            logger.warning("No CERT events loaded from %s", self.dataset_root)
            return []

        events.sort(key=lambda e: e.timestamp)

        for ev in events:
            payload = {
                "timestamp": ev.timestamp.isoformat(),
                "user_id": ev.user_id,
                "action_type": ev.action_type,
                "resource": ev.resource,
                "privilege_level": None,
            }
            yield ev.timestamp, json.dumps(payload)

    # ------------------------------------------------------------------
    # Replay
    # ------------------------------------------------------------------
    def run(self) -> None:
        """
        Replay CERT events into the system log file, optionally compressed
        in time by the configured speedup factor.
        """
        logger.info(
            "Starting CERT stream simulation from %s -> %s (speedup=%.1f)",
            self.dataset_root,
            self.log_path,
            self.speedup,
        )

        last_ts: datetime | None = None
        with self.log_path.open("a", encoding="utf-8") as fh:
            for ts, line in self.iter_events():
                if last_ts is not None:
                    delta = (ts - last_ts).total_seconds() / self.speedup
                    # Clamp sleep to a reasonable range for demos.
                    if delta > 0:
                        time.sleep(min(delta, 2.0))
                fh.write(line + "\n")
                fh.flush()
                last_ts = ts

        logger.info("Finished CERT stream simulation.")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    )
    simulator = CERTStreamSimulator()
    simulator.run()


if __name__ == "__main__":
    main()

