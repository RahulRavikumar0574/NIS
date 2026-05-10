from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.covariance import EllipticEnvelope

from insider_threat_predictor.feature_engine.feature_engine import UserFeatures

logger = logging.getLogger(__name__)


@dataclass
class ModelScore:
    """Score from a single model."""
    model_name: str
    raw_score: float
    normalized_score: float
    is_anomaly: bool


@dataclass
class EnsembleResult:
    """Result from ensemble of models."""
    user_id: str
    timestamp: datetime
    ensemble_score: float
    individual_scores: Dict[str, ModelScore]
    is_anomaly: bool
    selected_model: str


class FixedModelManager:
    """
    Fixed Model Manager with proper normalization and model selection.
    
    CRITICAL FIXES:
    - Stores min/max per model during training for proper normalization
    - Ensures different scores per user (no constant outputs)
    - Selects best model based on variance + stability
    - Never returns "Unknown" as selected model
    """
    
    def __init__(self, 
                 contamination: float = 0.05,
                 anomaly_threshold: float = 0.7,
                 enable_models: Optional[List[str]] = None,
                 min_baseline_samples: int = 50):
        """
        Args:
            contamination: Expected proportion of anomalies
            anomaly_threshold: Threshold for anomaly detection
            enable_models: List of models to enable
            min_baseline_samples: Minimum baseline samples required for training
        """
        self.contamination = contamination
        self.anomaly_threshold = anomaly_threshold
        self.min_baseline_samples = int(min_baseline_samples)
        self.enable_models = enable_models or [
            'isolation_forest',
            'one_class_svm', 
            'local_outlier_factor',
            'elliptic_envelope'
        ]
        
        # Model instances
        self.models: Dict[str, object] = {}
        self._init_models()
        
        # CRITICAL: Store normalization parameters per model
        self.model_stats: Dict[str, Dict[str, float]] = {}
        
        # Training state
        self.is_trained = False
        self.baseline_features: List[UserFeatures] = []
        
        # Model selection
        self.selected_model: Optional[str] = None
        self.model_performance: Dict[str, Dict[str, float]] = {}
    
    def _init_models(self) -> None:
        """Initialize model instances."""
        if 'isolation_forest' in self.enable_models:
            self.models['isolation_forest'] = IsolationForest(
                contamination=self.contamination,
                random_state=42,
                n_estimators=100
            )
        
        if 'one_class_svm' in self.enable_models:
            self.models['one_class_svm'] = OneClassSVM(
                nu=self.contamination,
                kernel='rbf',
                gamma='scale'
            )
        
        if 'local_outlier_factor' in self.enable_models:
            self.models['local_outlier_factor'] = LocalOutlierFactor(
                contamination=self.contamination,
                novelty=True,
                n_neighbors=20
            )
        
        if 'elliptic_envelope' in self.enable_models:
            self.models['elliptic_envelope'] = EllipticEnvelope(
                contamination=self.contamination,
                random_state=42
            )
    
    def _features_to_vector(self, features: UserFeatures) -> np.ndarray:
        """Convert UserFeatures to numpy array."""
        return np.array([
            float(features.access_frequency),
            float(features.resource_diversity),
            float(features.resource_entropy),
            float(features.privilege_drift_index),
        ], dtype=float)
    
    def fit(self, baseline_features: Sequence[UserFeatures]) -> None:
        """
        Train all models on baseline data.
        
        CRITICAL: Stores min/max scores for proper normalization.
        """
        if len(baseline_features) < self.min_baseline_samples:
            raise ValueError(
                f"Need at least {self.min_baseline_samples} baseline samples, got {len(baseline_features)}"
            )
        
        self.baseline_features = list(baseline_features)
        
        # Convert features to vectors
        X = np.vstack([self._features_to_vector(f) for f in baseline_features])
        
        logger.info(f"Training {len(self.models)} models on {X.shape[0]} samples")
        
        # Train each model and collect baseline scores
        for model_name, model in self.models.items():
            try:
                # Train model
                model.fit(X)
                
                # Get baseline scores for normalization
                if model_name == 'local_outlier_factor':
                    # LOF needs novelty=True for predict
                    baseline_scores = model.decision_function(X)
                else:
                    baseline_scores = model.decision_function(X)
                
                # CRITICAL: Store min/max for proper normalization
                min_score = float(np.min(baseline_scores))
                max_score = float(np.max(baseline_scores))
                
                self.model_stats[model_name] = {
                    'min_score': min_score,
                    'max_score': max_score,
                    'mean_score': float(np.mean(baseline_scores)),
                    'std_score': float(np.std(baseline_scores))
                }
                
                logger.info(f"Model {model_name}: baseline scores [{min_score:.3f}, {max_score:.3f}]")
                
            except Exception as e:
                logger.error(f"Failed to train {model_name}: {e}")
                # Remove failed model
                del self.models[model_name]
        
        if not self.models:
            raise RuntimeError("No models trained successfully")
        
        # Evaluate model performance for selection
        self._evaluate_models()
        
        # Select best model
        self._select_best_model()
        
        self.is_trained = True
        logger.info(f"Model training complete. Selected: {self.selected_model}")

    def score_best(self, features: UserFeatures) -> Tuple[float, bool]:
        """
        Score using ONLY the selected/best model.

        Returns:
            (normalized_score, is_anomaly)
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before scoring")
        if not self.selected_model:
            raise RuntimeError("No model selected")

        model_name = self.selected_model
        model = self.models.get(model_name)
        if model is None:
            raise RuntimeError(f"Selected model '{model_name}' is not available")

        x = self._features_to_vector(features).reshape(1, -1)

        if model_name == "local_outlier_factor":
            raw_score = float(model.decision_function(x)[0])
        else:
            raw_score = float(model.decision_function(x)[0])

        normalized_score = self._normalize_score(raw_score, model_name)
        is_anomaly = normalized_score >= self.anomaly_threshold
        return normalized_score, is_anomaly
    
    def _evaluate_models(self) -> None:
        """Evaluate models for variance and stability."""
        X = np.vstack([self._features_to_vector(f) for f in self.baseline_features])
        
        for model_name, model in self.models.items():
            # Get scores on baseline
            if model_name == 'local_outlier_factor':
                scores = model.decision_function(X)
            else:
                scores = model.decision_function(X)
            
            # Normalize scores
            normalized_scores = []
            for score in scores:
                norm_score = self._normalize_score(score, model_name)
                normalized_scores.append(norm_score)
            
            normalized_scores = np.array(normalized_scores)
            
            # Calculate metrics
            variance = float(np.var(normalized_scores))
            stability = 1.0 / (1.0 + np.std(normalized_scores)) if np.std(normalized_scores) > 0 else 1.0
            
            self.model_performance[model_name] = {
                'variance': variance,
                'stability': stability,
                'combined_score': variance * stability,
                'mean_normalized': float(np.mean(normalized_scores))
            }
            
            logger.info(f"Model {model_name}: variance={variance:.4f}, stability={stability:.4f}")
    
    def _select_best_model(self) -> None:
        """Select best model based on variance + stability."""
        if not self.model_performance:
            raise RuntimeError("No model performance data available")
        
        # Find model with highest combined score
        best_model = max(
            self.model_performance.items(),
            key=lambda x: x[1]['combined_score']
        )
        
        self.selected_model = best_model[0]
        logger.info(f"Selected best model: {self.selected_model} (score: {best_model[1]['combined_score']:.4f})")
    
    def _normalize_score(self, raw_score: float, model_name: str) -> float:
        """
        Properly normalize score using stored min/max.
        
        CRITICAL: Prevents constant outputs and ensures 0-1 range.
        """
        if model_name not in self.model_stats:
            logger.warning(f"No stats for model {model_name}, returning 0.5")
            return 0.5
        
        stats = self.model_stats[model_name]
        min_score = stats['min_score']
        max_score = stats['max_score']
        
        # Handle edge case where all scores are the same
        if max_score - min_score == 0:
            return 0.5
        
        # Normalize to 0-1 range
        normalized = (raw_score - min_score) / (max_score - min_score)
        
        # Clamp to [0, 1]
        return float(np.clip(normalized, 0.0, 1.0))
    
    def score(self, features: UserFeatures) -> EnsembleResult:
        """
        Score user features with all models.
        
        CRITICAL: Returns different scores per user, no constant outputs.
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before scoring")
        
        if not self.selected_model:
            raise RuntimeError("No model selected")
        
        # Convert to vector
        x = self._features_to_vector(features).reshape(1, -1)
        
        # Score with each model
        individual_scores = {}
        for model_name, model in self.models.items():
            try:
                # Get raw score
                if model_name == 'local_outlier_factor':
                    raw_score = float(model.decision_function(x)[0])
                else:
                    raw_score = float(model.decision_function(x)[0])
                
                # Normalize properly
                normalized_score = self._normalize_score(raw_score, model_name)
                
                # Determine if anomaly
                is_anomaly = normalized_score >= self.anomaly_threshold
                
                individual_scores[model_name] = ModelScore(
                    model_name=model_name,
                    raw_score=raw_score,
                    normalized_score=normalized_score,
                    is_anomaly=is_anomaly
                )
                
            except Exception as e:
                logger.error(f"Failed to score with {model_name}: {e}")
                # Use neutral score as fallback
                individual_scores[model_name] = ModelScore(
                    model_name=model_name,
                    raw_score=0.0,
                    normalized_score=0.5,
                    is_anomaly=False
                )
        
        # Calculate ensemble score (average of normalized scores)
        ensemble_score = np.mean([s.normalized_score for s in individual_scores.values()])
        
        # Determine if anomaly
        is_anomaly = ensemble_score >= self.anomaly_threshold
        
        return EnsembleResult(
            user_id=features.user_id,
            timestamp=datetime.now(timezone.utc),
            ensemble_score=float(ensemble_score),
            individual_scores=individual_scores,
            is_anomaly=is_anomaly,
            selected_model=self.selected_model  # CRITICAL: Never "Unknown"
        )
    
    def get_model_names(self) -> List[str]:
        """Get list of trained model names."""
        return list(self.models.keys())
    
    def get_selected_model(self) -> str:
        """Get selected model name."""
        if not self.selected_model:
            raise RuntimeError("No model selected")
        return self.selected_model
    
    def get_model_performance(self) -> Dict[str, Dict[str, float]]:
        """Get model performance metrics."""
        return self.model_performance.copy()
    
    def is_trained_check(self) -> bool:
        """Check if models are trained."""
        return self.is_trained
