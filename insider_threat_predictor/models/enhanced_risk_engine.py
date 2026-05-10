from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

from insider_threat_predictor.feature_engine.feature_engine import UserFeatures
from insider_threat_predictor.models.model_manager import ModelManager, EnsembleResult
from insider_threat_predictor.models.risk_engine import RiskEngine, RiskScore
from insider_threat_predictor.models.evaluation_metrics import EvaluationEngine
from insider_threat_predictor.models.masquerading_explanation import (
    MasqueradingExplanationEngine, 
    AnomalyExplanation
)

logger = logging.getLogger(__name__)


@dataclass
class EnhancedRiskScore:
    """
    Enhanced risk score combining legacy and multi-model approaches.
    
    Attributes:
        user_id: User identifier
        legacy_score: Original RiskScore from Isolation Forest
        ensemble_result: Multi-model ensemble results
        combined_risk: Final combined risk score
        explanation: Detailed anomaly explanation if anomalous
        recommendation: Security recommendation based on analysis
    """
    user_id: str
    legacy_score: RiskScore
    ensemble_result: EnsembleResult
    combined_risk: float
    explanation: Optional[AnomalyExplanation]
    recommendation: str


class EnhancedRiskEngine:
    """
    Enhanced risk engine that combines legacy Isolation Forest with multi-model ensemble.
    
    Provides backward compatibility with existing RiskEngine while adding multi-model
    capabilities, evaluation metrics, and detailed explanations.
    """
    
    def __init__(
        self,
        contamination: float = 0.05,
        random_state: int = 42,
        n_estimators: int = 100,
        risk_threshold: float = 0.7,
        enable_multi_model: bool = True,
        enable_explanations: bool = True,
        model_weights: Optional[Dict[str, float]] = None,
        enable_models: Optional[List[str]] = None,
    ) -> None:
        """
        Initialize enhanced risk engine.
        
        Args:
            contamination: Expected proportion of anomalies in training data
            random_state: RNG seed for reproducibility
            n_estimators: Number of trees in Isolation Forest
            risk_threshold: Risk score threshold for alerts
            enable_multi_model: Whether to enable multi-model ensemble
            enable_explanations: Whether to generate detailed explanations
            model_weights: Optional weights for weighted ensemble
            enable_models: List of models to enable in multi-mode
        """
        # Legacy risk engine for backward compatibility
        self.legacy_engine = RiskEngine(
            contamination=contamination,
            random_state=random_state,
            n_estimators=n_estimators,
            risk_threshold=risk_threshold,
        )
        
        # Multi-model components
        self.enable_multi_model = enable_multi_model
        self.enable_explanations = enable_explanations
        
        if enable_multi_model:
            self.model_manager = ModelManager(
                contamination=contamination,
                random_state=random_state,
                n_estimators=n_estimators,
                anomaly_threshold=risk_threshold,
                model_weights=model_weights,
                enable_models=enable_models,
            )
            self.evaluation_engine = EvaluationEngine()
        
        if enable_explanations:
            self.explanation_engine = MasqueradingExplanationEngine()
        
        self._is_trained: bool = False
        self.risk_threshold = risk_threshold
    
    def fit(self, baseline_features: Sequence[UserFeatures]) -> None:
        """
        Train both legacy and multi-model engines.
        
        Args:
            baseline_features: Sequence of UserFeatures for training
        """
        if not baseline_features:
            raise ValueError("baseline_features must contain at least one element.")
        
        logger.info(f"Training enhanced risk engine on {len(baseline_features)} samples")
        
        # Train legacy engine
        try:
            self.legacy_engine.fit(baseline_features)
            logger.info("Legacy risk engine trained successfully")
        except Exception as e:
            logger.error(f"Failed to train legacy risk engine: {e}")
            raise
        
        # Train multi-model engine if enabled
        if self.enable_multi_model:
            try:
                self.model_manager.fit(baseline_features)
                logger.info("Multi-model manager trained successfully")
            except Exception as e:
                logger.error(f"Failed to train multi-model manager: {e}")
                # Disable multi-model if training fails
                self.enable_multi_model = False
                logger.warning("Multi-model disabled due to training failure")
        
        self._is_trained = True
        logger.info("Enhanced risk engine training completed")
    
    def score(self, features: UserFeatures) -> EnhancedRiskScore:
        """
        Score user features using enhanced approach.
        
        Args:
            features: UserFeatures to score
            
        Returns:
            EnhancedRiskScore with comprehensive analysis
        """
        if not self._is_trained:
            raise RuntimeError("EnhancedRiskEngine has not been trained. Call `fit` first.")
        
        # Get legacy score for backward compatibility
        legacy_score = self.legacy_engine.score(features)
        
        # Get multi-model ensemble results if enabled
        ensemble_result = None
        if self.enable_multi_model:
            try:
                ensemble_result = self.model_manager.score(features)
            except Exception as e:
                logger.error(f"Multi-model scoring failed: {e}")
                # Fall back to legacy only
                ensemble_result = None
        
        # Combine scores
        combined_risk = self._combine_scores(legacy_score, ensemble_result)
        
        # Generate explanation if enabled and anomalous
        explanation = None
        if (self.enable_explanations and 
            ensemble_result and 
            combined_risk >= self.risk_threshold):
            try:
                # Get historical features for context if available
                historical_features = self._get_historical_features(features.user_id)
                explanation = self.explanation_engine.explain_anomaly(
                    features, ensemble_result, historical_features
                )
            except Exception as e:
                logger.error(f"Explanation generation failed: {e}")
        
        # Generate recommendation
        recommendation = self._generate_recommendation(
            legacy_score, ensemble_result, combined_risk, explanation
        )
        
        return EnhancedRiskScore(
            user_id=features.user_id,
            legacy_score=legacy_score,
            ensemble_result=ensemble_result,
            combined_risk=combined_risk,
            explanation=explanation,
            recommendation=recommendation,
        )
    
    def _combine_scores(
        self, 
        legacy_score: RiskScore, 
        ensemble_result: Optional[EnsembleResult]
    ) -> float:
        """
        Combine legacy and ensemble scores into final risk score.
        
        Args:
            legacy_score: Original Isolation Forest risk score
            ensemble_result: Multi-model ensemble results
            
        Returns:
            Combined risk score in [0, 1] range
        """
        if ensemble_result is None:
            # Fall back to legacy only
            return legacy_score.risk
        
        # Weighted combination - can be adjusted based on performance
        legacy_weight = 0.3
        ensemble_weight = 0.7
        
        combined = (legacy_score.risk * legacy_weight + 
                  ensemble_result.ensemble_score * ensemble_weight)
        
        # Boost score if both systems agree on anomaly
        if legacy_score.alert and ensemble_result.is_anomaly:
            combined = min(combined * 1.2, 1.0)  # 20% boost, max 1.0
        elif legacy_score.alert != ensemble_result.is_anomaly:
            # Reduce score if systems disagree
            combined = combined * 0.8
        
        return float(combined)
    
    def _get_historical_features(self, user_id: str) -> Optional[List[UserFeatures]]:
        """
        Get historical features for a user (placeholder).
        
        In a real implementation, this would access stored user history.
        """
        # This would be implemented to access stored user feature history
        # For now, return None to indicate no historical context available
        return None
    
    def _generate_recommendation(
        self,
        legacy_score: RiskScore,
        ensemble_result: Optional[EnsembleResult],
        combined_risk: float,
        explanation: Optional[AnomalyExplanation],
    ) -> str:
        """
        Generate security recommendation based on all available information.
        """
        if combined_risk >= 0.9:
            return "CRITICAL: Immediate isolation and investigation required"
        elif combined_risk >= 0.7:
            if explanation and explanation.severity == 'critical':
                return "HIGH: Account compromise suspected - immediate action required"
            else:
                return "HIGH: Enhanced monitoring and investigation recommended"
        elif combined_risk >= 0.5:
            if ensemble_result and ensemble_result.majority_vote:
                return "MEDIUM: Multiple models detect anomaly - increased monitoring advised"
            else:
                return "MEDIUM: Suspicious activity detected - continue monitoring"
        elif combined_risk >= 0.3:
            return "LOW: Minor deviations observed - standard monitoring sufficient"
        else:
            return "NORMAL: No significant threats detected"
    
    def get_legacy_score(self, features: UserFeatures) -> RiskScore:
        """
        Get legacy risk score for backward compatibility.
        
        Args:
            features: UserFeatures to score
            
        Returns:
            Original RiskScore from Isolation Forest
        """
        if not self._is_trained:
            raise RuntimeError("EnhancedRiskEngine has not been trained. Call `fit` first.")
        
        return self.legacy_engine.score(features)
    
    def get_ensemble_result(self, features: UserFeatures) -> Optional[EnsembleResult]:
        """
        Get multi-model ensemble result.
        
        Args:
            features: UserFeatures to score
            
        Returns:
            EnsembleResult if multi-model is enabled and trained
        """
        if not self._is_trained or not self.enable_multi_model:
            return None
        
        try:
            return self.model_manager.score(features)
        except Exception as e:
            logger.error(f"Ensemble scoring failed: {e}")
            return None
    
    def get_evaluation_metrics(self) -> Optional[Dict]:
        """
        Get evaluation metrics if multi-model is enabled.
        
        Returns:
            Dictionary of evaluation metrics or None
        """
        if not self.enable_multi_model:
            return None
        
        try:
            return self.evaluation_engine.compute_comprehensive_metrics()
        except Exception as e:
            logger.error(f"Failed to compute evaluation metrics: {e}")
            return None
    
    def add_evaluation_data(self, enhanced_score: EnhancedRiskScore, is_malicious: bool = False) -> None:
        """
        Add score to evaluation engine for metrics computation.
        
        Args:
            enhanced_score: EnhancedRiskScore to evaluate
            is_malicious: Whether the event is known to be malicious
        """
        if (self.enable_multi_model and 
            enhanced_score.ensemble_result and 
            hasattr(self, 'evaluation_engine')):
            try:
                self.evaluation_engine.add_result(
                    enhanced_score.ensemble_result, 
                    is_malicious
                )
            except Exception as e:
                logger.error(f"Failed to add evaluation data: {e}")
    
    def is_trained(self) -> bool:
        """Check if the engine has been trained."""
        return self._is_trained
    
    def get_model_names(self) -> List[str]:
        """Get list of active model names."""
        if self.enable_multi_model:
            return self.model_manager.get_model_names()
        return ['isolation_forest']  # Legacy only
    
    def get_status(self) -> Dict[str, Union[bool, str, List[str]]]:
        """
        Get comprehensive status of the enhanced risk engine.
        
        Returns:
            Dictionary with status information
        """
        status = {
            'trained': self._is_trained,
            'multi_model_enabled': self.enable_multi_model,
            'explanations_enabled': self.enable_explanations,
            'legacy_engine': 'active',
        }
        
        if self.enable_multi_model:
            status['active_models'] = self.model_manager.get_model_names()
            status['model_manager_trained'] = self.model_manager.is_trained()
        
        return status


# Backward compatibility wrapper
class BackwardCompatibleRiskEngine:
    """
    Wrapper that provides exact backward compatibility with original RiskEngine.
    
    This allows existing code to work without modifications while gaining
    access to enhanced features when needed.
    """
    
    def __init__(
        self,
        contamination: float = 0.05,
        random_state: int = 42,
        n_estimators: int = 100,
        risk_threshold: float = 0.7,
        **kwargs
    ) -> None:
        """Initialize with enhanced capabilities but backward-compatible interface."""
        self._enhanced_engine = EnhancedRiskEngine(
            contamination=contamination,
            random_state=random_state,
            n_estimators=n_estimators,
            risk_threshold=risk_threshold,
            **kwargs
        )
    
    def fit(self, baseline_features: Sequence[UserFeatures]) -> None:
        """Train the engine (backward-compatible)."""
        self._enhanced_engine.fit(baseline_features)
    
    def score(self, features: UserFeatures) -> RiskScore:
        """
        Score features and return legacy RiskScore for compatibility.
        
        Args:
            features: UserFeatures to score
            
        Returns:
            RiskScore (original format for backward compatibility)
        """
        enhanced_score = self._enhanced_engine.score(features)
        return enhanced_score.legacy_score
    
    def get_enhanced_score(self, features: UserFeatures) -> EnhancedRiskScore:
        """
        Get enhanced score with all additional features.
        
        Args:
            features: UserFeatures to score
            
        Returns:
            EnhancedRiskScore with full analysis
        """
        return self._enhanced_engine.score(features)
    
    @property
    def model(self):
        """Access to the underlying Isolation Forest model."""
        return self._enhanced_engine.legacy_engine.model
    
    @property
    def risk_threshold(self) -> float:
        """Get risk threshold."""
        return self._enhanced_engine.risk_threshold
    
    @risk_threshold.setter
    def risk_threshold(self, value: float) -> None:
        """Set risk threshold."""
        self._enhanced_engine.risk_threshold = value
        self._enhanced_engine.legacy_engine.risk_threshold = value
