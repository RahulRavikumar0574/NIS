from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.covariance import EllipticEnvelope
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM

from insider_threat_predictor.feature_engine.feature_engine import UserFeatures

logger = logging.getLogger(__name__)


@dataclass
class ModelScore:
    """
    Container for individual model scores.
    
    Attributes:
        model_name: Name of the model that generated the score
        raw_score: Raw anomaly score from the model (unbounded)
        normalized_score: Normalized score in [0, 1] range
        is_anomaly: Whether the score indicates anomaly based on threshold
    """
    model_name: str
    raw_score: float
    normalized_score: float
    is_anomaly: bool


@dataclass
class EnsembleResult:
    """
    Container for ensemble scoring results.
    
    Attributes:
        user_id: User identifier
        individual_scores: Dictionary of model_name -> ModelScore
        ensemble_score: Final ensemble score in [0, 1] range
        majority_vote: Whether majority of models voted anomaly
        weighted_score: Weighted ensemble score (if weights provided)
        is_anomaly: Whether the final result indicates anomaly
    """
    user_id: str
    individual_scores: Dict[str, ModelScore]
    ensemble_score: float
    majority_vote: bool
    weighted_score: Optional[float]
    is_anomaly: bool


class ModelManager:
    """
    Multi-model unsupervised anomaly detection system.
    
    Manages multiple anomaly detection models, handles training, scoring,
    normalization, and ensemble methods for insider threat detection.
    """
    
    def __init__(
        self,
        contamination: float = 0.05,
        random_state: int = 42,
        n_estimators: int = 100,
        anomaly_threshold: float = 0.7,
        model_weights: Optional[Dict[str, float]] = None,
        enable_models: Optional[List[str]] = None,
    ) -> None:
        """
        Args:
            contamination: Expected proportion of anomalies in training data
            random_state: RNG seed for reproducibility
            n_estimators: Number of trees in Isolation Forest
            anomaly_threshold: Score threshold above which anomaly is declared
            model_weights: Optional weights for weighted ensemble (sum to 1.0)
            enable_models: List of model names to enable (None = all)
        """
        self.contamination = contamination
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.anomaly_threshold = anomaly_threshold
        self.model_weights = model_weights or {}
        self.enable_models = enable_models
        
        # Initialize all models
        self.models: Dict[str, Union[IsolationForest, OneClassSVM, LocalOutlierFactor, 
                                   EllipticEnvelope, KMeans, DBSCAN, PCA]] = {}
        self._is_trained: bool = False
        
        # Normalization parameters for each model
        self._normalization_params: Dict[str, Dict[str, float]] = {}
        self._stored_training_data: Optional[np.ndarray] = None
        
        # Will initialize models in fit() when we know n_samples
        self._pending_model_configs = enable_models or [
            'isolation_forest', 'one_class_svm', 'local_outlier_factor',
            'elliptic_envelope', 'kmeans', 'dbscan', 'pca'
        ]
    
    def _initialize_models(self, n_samples: int) -> None:
        """Initialize models with proper parameter sizing based on n_samples."""
        
        # CRITICAL FIX: KMeans - n_clusters = min(5, n_samples // 2)
        kmeans_clusters = min(5, max(2, n_samples // 2)) if n_samples >= 10 else None
        
        # CRITICAL FIX: LOF - n_neighbors = min(20, n_samples - 1)
        lof_neighbors = min(20, max(2, n_samples - 1))
        
        model_configs = {}
        
        if 'isolation_forest' in self._pending_model_configs:
            model_configs['isolation_forest'] = IsolationForest(
                n_estimators=self.n_estimators,
                contamination=self.contamination,
                random_state=self.random_state,
            )
        
        if 'one_class_svm' in self._pending_model_configs:
            model_configs['one_class_svm'] = OneClassSVM(
                nu=self.contamination,
                kernel='rbf',
                gamma='scale',
            )
        
        if 'local_outlier_factor' in self._pending_model_configs:
            model_configs['local_outlier_factor'] = LocalOutlierFactor(
                n_neighbors=lof_neighbors,  # CRITICAL FIX
                contamination=self.contamination,
                novelty=True,
            )
        
        if 'elliptic_envelope' in self._pending_model_configs:
            model_configs['elliptic_envelope'] = EllipticEnvelope(
                contamination=self.contamination,
                random_state=self.random_state,
            )
        
        # CRITICAL FIX: Skip KMeans if samples < 10
        if 'kmeans' in self._pending_model_configs and kmeans_clusters is not None:
            model_configs['kmeans'] = KMeans(
                n_clusters=kmeans_clusters,  # CRITICAL FIX
                random_state=self.random_state,
                n_init='auto',
            )
        
        if 'dbscan' in self._pending_model_configs:
            model_configs['dbscan'] = DBSCAN(
                eps=0.5,
                min_samples=5,
            )
        
        if 'pca' in self._pending_model_configs:
            model_configs['pca'] = PCA(
                n_components=min(2, n_samples - 1),
                random_state=self.random_state,
            )
        
        self.models = model_configs
        logger.info(f"Initialized {len(self.models)} models with n_samples={n_samples}")
        
        # Debug output
        for name, model in self.models.items():
            if hasattr(model, 'n_clusters'):
                logger.info(f"  {name}: n_clusters={model.n_clusters}")
            if hasattr(model, 'n_neighbors'):
                logger.info(f"  {name}: n_neighbors={model.n_neighbors}")
    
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
    
    def fit(self, baseline_features: Sequence[UserFeatures]) -> None:
        """
        Train all models using baseline data.
        
        Args:
            baseline_features: Sequence of UserFeatures snapshots collected
                              during a period assumed to be benign.
        """
        if not baseline_features:
            raise ValueError("baseline_features must contain at least one element.")
        
        n_samples = len(baseline_features)
        
        # CRITICAL FIX: Validate minimum baseline size
        if n_samples < 100:
            logger.warning(f"Baseline has only {n_samples} samples. Recommended: 100+")
        
        X = np.vstack([self._to_vector(f) for f in baseline_features])
        
        # Store training data
        self._stored_training_data = X.copy()
        
        # DEBUG: Print feature vectors
        logger.info(f"Training with {n_samples} samples, feature shape: {X.shape}")
        logger.info(f"Feature stats - min: {X.min(axis=0)}, max: {X.max(axis=0)}")
        logger.info(f"Feature variance: {X.var(axis=0)}")
        
        # Initialize models with proper sizing
        self._initialize_models(n_samples)
        
        # CRITICAL FIX: Use list() to avoid "dictionary changed size during iteration"
        model_names = list(self.models.keys())
        
        for model_name in model_names:
            model = self.models[model_name]
            try:
                if model_name == 'dbscan':
                    model.fit(X)
                    self._compute_dbscan_normalization(X, model, model_name)
                    
                elif model_name == 'kmeans':
                    model.fit(X)
                    self._compute_kmeans_normalization(X, model, model_name)
                    
                elif model_name == 'pca':
                    model.fit(X)
                    self._compute_pca_normalization(X, model, model_name)
                    
                else:
                    # Traditional anomaly detection models
                    model.fit(X)
                    # Get decision scores for normalization
                    scores = self._get_model_scores(model, X, model_name)
                    
                    # CRITICAL FIX: Proper normalization with range check
                    min_score = float(np.min(scores))
                    max_score = float(np.max(scores))
                    
                    # Handle edge case where all scores are the same
                    if abs(max_score - min_score) < 1e-10:
                        logger.warning(f"{model_name}: All scores identical ({min_score}). Using default range.")
                        min_score = min_score - 0.5
                        max_score = max_score + 0.5
                    
                    self._normalization_params[model_name] = {
                        'min': min_score,
                        'max': max_score,
                    }
                    
                    logger.info(f"{model_name}: score range [{min_score:.4f}, {max_score:.4f}]")
                
            except Exception as e:
                logger.error(f"Failed to train {model_name}: {e}")
                # CRITICAL FIX: Remove failed model safely
                if model_name in self.models:
                    del self.models[model_name]
                if model_name in self._normalization_params:
                    del self._normalization_params[model_name]
        
        self._is_trained = True
        logger.info(f"Training completed. Active models: {list(self.models.keys())}")
    
    def _get_model_scores(self, model, X: np.ndarray, model_name: str) -> np.ndarray:
        """Get raw scores from a model based on its type."""
        if hasattr(model, 'decision_function'):
            return model.decision_function(X)
        elif hasattr(model, 'score_samples'):
            # For LOF and similar models
            return model.score_samples(X)
        else:
            raise ValueError(f"Model {model_name} doesn't have scoring method")
    
    def _compute_dbscan_normalization(self, X: np.ndarray, model, model_name: str) -> None:
        """Compute normalization parameters for DBSCAN based on cluster distances."""
        labels = model.labels_
        
        # For noise points (-1), compute distance to nearest cluster
        distances = []
        for i, label in enumerate(labels):
            if label == -1:  # Noise point
                # Find distance to nearest non-noise point
                non_noise_mask = labels != -1
                if np.any(non_noise_mask):
                    non_noise_points = X[non_noise_mask]
                    dist = np.min(np.linalg.norm(non_noise_points - X[i], axis=1))
                    distances.append(dist)
                else:
                    distances.append(1.0)  # Default distance
            else:
                distances.append(0.0)  # Normal points have 0 distance
        
        self._normalization_params[model_name] = {
            'min': float(np.min(distances)),
            'max': float(np.max(distances)),
        }
    
    def _compute_kmeans_normalization(self, X: np.ndarray, model, model_name: str) -> None:
        """Compute normalization parameters for K-Means based on distance to centroid."""
        distances = model.transform(X)
        min_distances = np.min(distances, axis=1)
        
        self._normalization_params[model_name] = {
            'min': float(np.min(min_distances)),
            'max': float(np.max(min_distances)),
        }
    
    def _compute_pca_normalization(self, X: np.ndarray, model, model_name: str) -> None:
        """Compute normalization parameters for PCA based on reconstruction error."""
        X_reconstructed = model.inverse_transform(model.transform(X))
        reconstruction_errors = np.sum((X - X_reconstructed) ** 2, axis=1)
        
        self._normalization_params[model_name] = {
            'min': float(np.min(reconstruction_errors)),
            'max': float(np.max(reconstruction_errors)),
        }
    
    def _normalize_score(self, score: float, model_name: str) -> float:
        """
        CRITICAL FIX: Fixed normalization that prevents score collapsing.
        
        Formula: (score - min) / (max - min)
        Returns: normalized score in [0, 1]
        """
        if model_name not in self._normalization_params:
            # Fallback
            return 0.5
        
        params = self._normalization_params[model_name]
        min_score, max_score = params['min'], params['max']
        
        # CRITICAL FIX: Handle edge case
        if abs(max_score - min_score) < 1e-10:
            return 0.5
        
        # CRITICAL FIX: Proper normalization
        normalized = (score - min_score) / (max_score - min_score)
        
        # Clip to valid range
        return float(np.clip(normalized, 0.0, 1.0))
    
    def score(self, features: UserFeatures) -> EnsembleResult:
        """
        Score a single UserFeatures instance using all models.
        
        Args:
            features: UserFeatures to score
            
        Returns:
            EnsembleResult containing individual and ensemble scores
        """
        if not self._is_trained:
            raise RuntimeError("ModelManager has not been trained. Call `fit` first.")
        
        x = self._to_vector(features).reshape(1, -1)
        
        # DEBUG: Print feature vector
        logger.debug(f"Scoring user {features.user_id}: features = {x[0]}")
        
        individual_scores: Dict[str, ModelScore] = {}
        
        # CRITICAL FIX: Use list() to avoid dictionary iteration issues
        for model_name in list(self.models.keys()):
            model = self.models[model_name]
            try:
                raw_score = self._get_single_model_score(model, x, model_name)
                normalized_score = self._normalize_score(raw_score, model_name)
                is_anomaly = normalized_score >= self.anomaly_threshold
                
                individual_scores[model_name] = ModelScore(
                    model_name=model_name,
                    raw_score=raw_score,
                    normalized_score=normalized_score,
                    is_anomaly=is_anomaly,
                )
                
            except Exception as e:
                logger.error(f"Failed to score with {model_name}: {e}")
                continue
        
        # Compute ensemble scores
        ensemble_score = self._average_ensemble(individual_scores)
        majority_vote = self._majority_vote(individual_scores)
        weighted_score = self._weighted_ensemble(individual_scores) if self.model_weights else None
        
        # Final anomaly decision (use ensemble score by default)
        final_anomaly = ensemble_score >= self.anomaly_threshold
        
        return EnsembleResult(
            user_id=features.user_id,
            individual_scores=individual_scores,
            ensemble_score=ensemble_score,
            majority_vote=majority_vote,
            weighted_score=weighted_score,
            is_anomaly=final_anomaly,
        )
    
    def _get_single_model_score(self, model, x: np.ndarray, model_name: str) -> float:
        """Get score from a single model for a single sample."""
        if model_name == 'dbscan':
            # For DBSCAN, compute distance to nearest cluster
            labels = model.labels_
            unique_labels = set(labels)
            
            if -1 not in unique_labels:  # No noise found during training
                return 0.0
            
            # Find distance to nearest cluster center
            cluster_centers = []
            for label in unique_labels:
                if label != -1:  # Not noise
                    mask = labels == label
                    if np.any(mask):
                        cluster_centers.append(np.mean(self._stored_training_data[mask], axis=0))
            
            if cluster_centers:
                distances = [np.linalg.norm(x[0] - center) for center in cluster_centers]
                return float(np.min(distances))
            else:
                return 1.0
                
        elif model_name == 'kmeans':
            # Distance to nearest centroid
            distances = model.transform(x)
            return float(np.min(distances))
            
        elif model_name == 'pca':
            # Reconstruction error
            x_reconstructed = model.inverse_transform(model.transform(x))
            error = np.sum((x - x_reconstructed) ** 2)
            return float(error)
            
        else:
            # Traditional anomaly detection models
            if hasattr(model, 'decision_function'):
                return float(model.decision_function(x)[0])
            elif hasattr(model, 'score_samples'):
                return float(model.score_samples(x)[0])
            else:
                raise ValueError(f"Model {model_name} doesn't have scoring method")
    
    def _average_ensemble(self, scores: Dict[str, ModelScore]) -> float:
        """Compute average ensemble score."""
        if not scores:
            return 0.0
        
        total_score = sum(score.normalized_score for score in scores.values())
        return total_score / len(scores)
    
    def _majority_vote(self, scores: Dict[str, ModelScore]) -> bool:
        """Compute majority vote on anomaly classification."""
        if not scores:
            return False
        
        anomaly_votes = sum(1 for score in scores.values() if score.is_anomaly)
        return anomaly_votes > len(scores) / 2
    
    def _weighted_ensemble(self, scores: Dict[str, ModelScore]) -> float:
        """Compute weighted ensemble score."""
        if not scores or not self.model_weights:
            return self._average_ensemble(scores)
        
        weighted_sum = 0.0
        total_weight = 0.0
        
        for model_name, score in scores.items():
            if model_name in self.model_weights:
                weight = self.model_weights[model_name]
                weighted_sum += score.normalized_score * weight
                total_weight += weight
        
        if total_weight == 0:
            return self._average_ensemble(scores)
        
        return weighted_sum / total_weight
    
    def get_model_names(self) -> List[str]:
        """Get list of active model names."""
        return list(self.models.keys())
    
    def is_trained(self) -> bool:
        """Check if models have been trained."""
        return self._is_trained


@property
def _training_data(self) -> np.ndarray:
    """Get training data."""
    if not hasattr(self, '_stored_training_data'):
        raise RuntimeError("Training data not available")
    return self._stored_training_data
