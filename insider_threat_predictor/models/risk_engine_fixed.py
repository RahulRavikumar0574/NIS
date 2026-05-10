from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional
from enum import Enum

from insider_threat_predictor.models.model_manager_fixed import EnsembleResult
from insider_threat_predictor.models.masquerading_fixed import MasqueradingResult

logger = logging.getLogger(__name__)


class RiskLevel(Enum):
    """Risk level classification."""
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


@dataclass
class RiskAssessment:
    """Complete risk assessment for a user."""
    user_id: str
    timestamp: datetime
    final_risk_score: float  # 0.0 to 1.0
    risk_level: RiskLevel
    model_score: float
    masquerade_confidence: float
    is_masquerade: bool
    reasons: List[str]
    recommended_action: str


class FixedRiskEngine:
    """
    Fixed Risk Engine that combines model outputs with masquerading detection.
    
    CRITICAL FIXES:
    - Meaningful weighted combination of model + masquerade
    - Proper risk level classification
    - Clear recommended actions
    - No placeholder values
    """
    
    def __init__(self,
                 model_weight: float = 0.6,
                 masquerade_weight: float = 0.4,
                 high_risk_threshold: float = 0.7,
                 medium_risk_threshold: float = 0.4):
        """
        Args:
            model_weight: Weight for model anomaly score
            masquerade_weight: Weight for masquerade confidence
            high_risk_threshold: Threshold for HIGH risk
            medium_risk_threshold: Threshold for MEDIUM risk
        """
        self.model_weight = model_weight
        self.masquerade_weight = masquerade_weight
        self.high_risk_threshold = high_risk_threshold
        self.medium_risk_threshold = medium_risk_threshold
        
        # Ensure weights sum to 1.0
        total_weight = model_weight + masquerade_weight
        if total_weight != 1.0:
            self.model_weight = model_weight / total_weight
            self.masquerade_weight = masquerade_weight / total_weight
    
    def assess_risk(self, 
                   ensemble_result: EnsembleResult,
                   masquerade_result: Optional[MasqueradingResult] = None) -> RiskAssessment:
        """
        Assess user risk combining model and masquerading detection.
        
        CRITICAL: Returns meaningful risk score 0-1, not constant values.
        """
        # Get model anomaly score
        model_score = ensemble_result.ensemble_score
        
        # Get masquerade confidence
        if masquerade_result:
            masquerade_confidence = masquerade_result.confidence
            is_masquerade = masquerade_result.is_masquerade
            masquerade_reasons = masquerade_result.reasons
        else:
            masquerade_confidence = 0.0
            is_masquerade = False
            masquerade_reasons = []
        
        # Calculate final risk score (weighted combination)
        final_risk_score = (model_score * self.model_weight) + (masquerade_confidence * self.masquerade_weight)
        
        # Ensure score is in valid range
        final_risk_score = min(max(final_risk_score, 0.0), 1.0)
        
        # Determine risk level
        if final_risk_score >= self.high_risk_threshold:
            risk_level = RiskLevel.HIGH
        elif final_risk_score >= self.medium_risk_threshold:
            risk_level = RiskLevel.MEDIUM
        else:
            risk_level = RiskLevel.LOW
        
        # Build reasons
        reasons = []
        
        # Model-based reasons
        if model_score >= 0.7:
            reasons.append(f"High anomaly score from {ensemble_result.selected_model}: {model_score:.3f}")
        elif model_score >= 0.4:
            reasons.append(f"Moderate anomaly score: {model_score:.3f}")
        
        # Masquerading reasons
        if is_masquerade:
            reasons.append(f"Masquerading detected with {masquerade_confidence:.3f} confidence")
            reasons.extend(masquerade_reasons)
        elif masquerade_confidence > 0.3:
            reasons.append(f"Suspicious behavior patterns: {masquerade_confidence:.3f} confidence")
        
        # Determine recommended action
        recommended_action = self._get_recommended_action(risk_level, is_masquerade, final_risk_score)
        
        return RiskAssessment(
            user_id=ensemble_result.user_id,
            timestamp=datetime.now(timezone.utc),
            final_risk_score=final_risk_score,
            risk_level=risk_level,
            model_score=model_score,
            masquerade_confidence=masquerade_confidence,
            is_masquerade=is_masquerade,
            reasons=reasons,
            recommended_action=recommended_action
        )
    
    def _get_recommended_action(self, 
                               risk_level: RiskLevel, 
                               is_masquerade: bool, 
                               risk_score: float) -> str:
        """Get recommended action based on risk assessment."""
        if is_masquerade and risk_score >= 0.8:
            return "BLOCK - Immediate threat detected"
        elif is_masquerade and risk_score >= 0.6:
            return "VERIFY - Additional authentication required"
        elif risk_level == RiskLevel.HIGH:
            return "INVESTIGATE - High risk behavior detected"
        elif risk_level == RiskLevel.MEDIUM:
            return "MONITOR - Increased surveillance recommended"
        else:
            return "MONITOR - Normal activity"
