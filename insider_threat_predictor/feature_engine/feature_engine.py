from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Deque, Dict, Iterable, List, Optional

from insider_threat_predictor.data_stream.log_parser import LogEvent


def shannon_entropy(counts: Dict[str, int]) -> float:
    """
    Compute Shannon entropy (base 2) for a multiset represented by counts.

    Entropy H is defined as:
        H = - ∑_i p_i * log2(p_i)
    where p_i is the empirical probability of each distinct symbol.
    """
    total = sum(counts.values())
    if total <= 0:
        return 0.0

    entropy = 0.0
    for count in counts.values():
        p = count / total
        entropy -= p * math.log2(p)
    return entropy


@dataclass
class UserFeatures:
    """
    Feature snapshot for a single user within a sliding time window.
    """

    user_id: str
    window_start: Optional[datetime]
    window_end: Optional[datetime]
    access_frequency: int
    resource_diversity: int
    resource_entropy: float
    privilege_drift_index: float


class _UserActivityState:
    """
    Internal per-user state used by FeatureEngine.

    Maintains a time-bounded deque of recent events as well as a set of
    historically observed privilege levels to quantify privilege drift.
    """

    def __init__(self, window: timedelta) -> None:
        self.window: timedelta = window
        self.events: Deque[LogEvent] = deque()
        self.historical_privileges: set[str] = set()

    def add_event(self, event: LogEvent) -> None:
        """
        Add a new event and evict events that fall outside the sliding window.
        """
        self.events.append(event)
        self._evict_older_than(event.timestamp - self.window)

    def _evict_older_than(self, cutoff: datetime) -> None:
        """
        Remove events older than the cutoff timestamp.
        """
        while self.events and self.events[0].timestamp < cutoff:
            self.events.popleft()

    def compute_features(self) -> UserFeatures:
        """
        Compute features for the current sliding window.
        """
        if not self.events:
            return UserFeatures(
                user_id="",
                window_start=None,
                window_end=None,
                access_frequency=0,
                resource_diversity=0,
                resource_entropy=0.0,
                privilege_drift_index=0.0,
            )

        # Use the anonymized (hashed) identifier for all downstream analytics.
        user_id = self.events[-1].user_hash
        window_start = self.events[0].timestamp
        window_end = self.events[-1].timestamp

        # Access frequency: total number of events in the window.
        access_frequency = len(self.events)

        # Resource diversity and entropy: based on accessed resources.
        resource_counts: Counter[str] = Counter(e.resource for e in self.events)
        resource_diversity = len(resource_counts)
        resource_entropy = shannon_entropy(resource_counts)

        # Privilege drift index:
        # - current_privileges: unique privilege levels in the window.
        # - new_privileges: subset of current_privileges that have not been
        #   seen historically for this user.
        current_privileges = {
            e.privilege_level
            for e in self.events
            if e.privilege_level is not None
        }

        new_privileges = current_privileges - self.historical_privileges

        # Normalize drift by historical privilege cardinality (+1 to avoid div/0).
        denom = max(len(self.historical_privileges), 1)
        privilege_drift_index = len(new_privileges) / denom

        # Update historical privileges AFTER computing the drift so that
        # new privilege levels are treated as "drift" exactly once.
        self.historical_privileges.update(current_privileges)

        return UserFeatures(
            user_id=user_id,
            window_start=window_start,
            window_end=window_end,
            access_frequency=access_frequency,
            resource_diversity=resource_diversity,
            resource_entropy=resource_entropy,
            privilege_drift_index=privilege_drift_index,
        )


class FeatureEngine:
    """
    Maintains per-user sliding windows and computes behavior features
    in real time from LogEvent streams.
    """

    def __init__(self, window_seconds: int = 600) -> None:
        """
        Args:
            window_seconds: Size of the sliding time window in seconds
                            (default: 10 minutes).
        """
        self.window = timedelta(seconds=window_seconds)
        self._users: Dict[str, _UserActivityState] = {}

    def ingest_event(self, event: LogEvent) -> UserFeatures:
        """
        Ingest a single event and return the updated feature vector for
        the corresponding user.
        """
        # Use hashed user identifier as the key for state tracking.
        key = event.user_hash
        state = self._users.get(key)
        if state is None:
            state = _UserActivityState(self.window)
            self._users[key] = state

        state.add_event(event)
        return state.compute_features()

    def get_user_features(self, user_id: str) -> Optional[UserFeatures]:
        """
        Compute and return the latest features for a given user_id without
        ingesting a new event.
        """
        state = self._users.get(user_id)
        if state is None:
            return None
        return state.compute_features()

    def all_user_features(self) -> List[UserFeatures]:
        """
        Return feature snapshots for all users currently tracked.
        """
        return [state.compute_features() for state in self._users.values()]


def _unit_test_style_example() -> None:
    """
    Simple unit-test style example demonstrating FeatureEngine behavior.
    """
    from datetime import timezone

    engine = FeatureEngine(window_seconds=600)  # 10-minute window

    base_time = datetime(2026, 2, 23, 10, 0, 0, tzinfo=timezone.utc)

    events: Iterable[LogEvent] = [
        LogEvent(
            timestamp=base_time,
            user_id="alice",
            action_type="READ",
            resource="/exam/db/questions",
            privilege_level="faculty",
            raw="",
        ),
        LogEvent(
            timestamp=base_time + timedelta(minutes=1),
            user_id="alice",
            action_type="READ",
            resource="/exam/db/answers",
            privilege_level="faculty",
            raw="",
        ),
        LogEvent(
            timestamp=base_time + timedelta(minutes=2),
            user_id="alice",
            action_type="WRITE",
            resource="/exam/db/grades",
            privilege_level="admin",  # new privilege level
            raw="",
        ),
    ]

    for e in events:
        features = engine.ingest_event(e)
        print(
            f"user={features.user_id}, "
            f"freq={features.access_frequency}, "
            f"diversity={features.resource_diversity}, "
            f"entropy={features.resource_entropy:.3f}, "
            f"priv_drift={features.privilege_drift_index:.3f}"
        )


if __name__ == "__main__":
    _unit_test_style_example()

