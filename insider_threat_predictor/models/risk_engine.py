from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
from sklearn.ensemble import IsolationForest

from insider_threat_predictor.feature_engine.feature_engine import UserFeatures

logger = logging.getLogger(__name__)


@dataclass
class RiskScore:
    """
    Container for a single user's risk evaluation.

    Attributes:
        user_id: User identifier.
        risk: Normalized risk score in [0, 1] (higher = riskier).
        anomaly_score: Raw anomaly score from the model (unbounded).
        alert: Whether the score crosses the configured risk threshold.
    """

    user_id: str
    risk: float
    anomaly_score: float
    alert: bool


class RiskEngine:
    """
    Real-time anomaly-based insider risk scoring using Isolation Forest.

    Workflow:
        1. Collect a baseline of UserFeatures for a period assumed to be
           mostly benign behavior.
        2. Train the Isolation Forest via `fit`.
        3. For each new UserFeatures instance in the stream, call
           `score(features)` to obtain a RiskScore.
    """

    def __init__(
        self,
        contamination: float = 0.05,
        random_state: int = 42,
        n_estimators: int = 100,
        risk_threshold: float = 0.7,
    ) -> None:
        """
        Args:
            contamination: Expected proportion of anomalies in training data.
            random_state: RNG seed for reproducibility.
            n_estimators: Number of trees in the Isolation Forest.
            risk_threshold: Risk score above which an alert is raised.
        """
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
        )
        self._is_trained: bool = False

        # Used to normalize anomaly scores into [0, 1].
        self._score_min: Optional[float] = None
        self._score_max: Optional[float] = None

        self.risk_threshold = risk_threshold

    # ------------------------------------------------------------------
    # Feature vectorization
    # ------------------------------------------------------------------
    @staticmethod
    def _to_vector(features: UserFeatures) -> np.ndarray:
        """
        Map UserFeatures into a numeric feature vector.

        Current layout:
            [access_frequency,
             resource_diversity,
             resource_entropy,
             privilege_drift_index]
        """
        return np.array(
            [
                float(features.access_frequency),
                float(features.resource_diversity),
                float(features.resource_entropy),
                float(features.privilege_drift_index),
            ],
            dtype=float,
        )

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def fit(self, baseline_features: Sequence[UserFeatures]) -> None:
        """
        Train the Isolation Forest using a baseline of (mostly) normal behavior.

        Args:
            baseline_features: Sequence of UserFeatures snapshots collected
                               during a period assumed to be benign.
        """
        if not baseline_features:
            raise ValueError("baseline_features must contain at least one element.")

        X = np.vstack([self._to_vector(f) for f in baseline_features])
        self.model.fit(X)
        self._is_trained = True

        # Compute decision scores on the baseline to calibrate normalization.
        # IsolationForest.decision_function: larger values -> more normal.
        scores = self.model.decision_function(X)
        self._score_min = float(np.min(scores))
        self._score_max = float(np.max(scores))

        logger.info(
            "RiskEngine trained on %d samples. Score range: [%.4f, %.4f]",
            len(baseline_features),
            self._score_min,
            self._score_max,
        )

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------
    def _normalize_score(self, decision_score: float) -> float:
        """
        Transform Isolation Forest decision_function output into [0, 1] risk.

        decision_function: higher values = more normal, lower = more anomalous.

        We invert and normalize using baseline min/max:
            norm = (max_score - s) / (max_score - min_score)

        So:
            - Samples similar to baseline high-score points -> norm ~ 0 (low risk)
            - Samples with much lower score than baseline -> norm ~ 1 (high risk)
        """
        if self._score_min is None or self._score_max is None:
            # If not calibrated, fall back to a sigmoid-like heuristic.
            # This should normally not happen if `fit` is called.
            import math

            return 1.0 / (1.0 + math.exp(decision_score))

        if self._score_max == self._score_min:
            return 0.0

        norm = (self._score_max - decision_score) / (
            self._score_max - self._score_min
        )
        # Clip to [0, 1] for stability.
        return float(np.clip(norm, 0.0, 1.0))

    def score(self, features: UserFeatures) -> RiskScore:
        """
        Compute a RiskScore for a single UserFeatures snapshot.
        """
        if not self._is_trained:
            raise RuntimeError(
                "RiskEngine has not been trained. Call `fit` with baseline data first."
            )

        x = self._to_vector(features).reshape(1, -1)
        # decision_function returns an array of shape (n_samples,)
        decision_score = float(self.model.decision_function(x)[0])
        risk = self._normalize_score(decision_score)
        alert = risk >= self.risk_threshold

        if alert:
            logger.warning(
                "High insider risk detected for user=%s | risk=%.3f (score=%.4f)",
                features.user_id,
                risk,
                decision_score,
            )

        return RiskScore(
            user_id=features.user_id,
            risk=risk,
            anomaly_score=decision_score,
            alert=alert,
        )


def _first_time_training_example() -> Tuple[RiskEngine, RiskScore]:
    """
    Example demonstrating first-time training and scoring.

    This is not connected to the live pipeline yet; it just shows how to:
        1. Train on a baseline of UserFeatures.
        2. Score a new UserFeatures sample.
    """
    # Create some synthetic "normal" features (e.g., from logs over a benign day).
    baseline = [
        UserFeatures(
            user_id="alice",
            window_start=None,
            window_end=None,
            access_frequency=10,
            resource_diversity=5,
            resource_entropy=1.5,
            privilege_drift_index=0.0,
        ),
        UserFeatures(
            user_id="bob",
            window_start=None,
            window_end=None,
            access_frequency=8,
            resource_diversity=4,
            resource_entropy=1.3,
            privilege_drift_index=0.0,
        ),
        UserFeatures(
            user_id="carol",
            window_start=None,
            window_end=None,
            access_frequency=12,
            resource_diversity=6,
            resource_entropy=1.7,
            privilege_drift_index=0.0,
        ),
    ]

    engine = RiskEngine(contamination=0.05, risk_threshold=0.7)
    engine.fit(baseline)

    # Now imagine a suspicious user with high privilege drift and unusual activity.
    suspicious = UserFeatures(
        user_id="eve",
        window_start=None,
        window_end=None,
        access_frequency=30,
        resource_diversity=15,
        resource_entropy=3.0,
        privilege_drift_index=2.0,
    )

    risk_score = engine.score(suspicious)
    print(
        f"user={risk_score.user_id}, "
        f"risk={risk_score.risk:.3f}, "
        f"anomaly_score={risk_score.anomaly_score:.4f}, "
        f"alert={risk_score.alert}"
    )

    return engine, risk_score


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    )
    _first_time_training_example()

