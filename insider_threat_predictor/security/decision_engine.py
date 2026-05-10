from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Dict, List, Optional, Tuple
import numpy as np

from insider_threat_predictor.feature_engine.feature_engine import UserFeatures
from insider_threat_predictor.models.model_manager import ModelManager, EnsembleResult
from insider_threat_predictor.models.risk_engine import RiskEngine, RiskScore
from insider_threat_predictor.models.behavioral_profiler import BehavioralProfiler, MasqueradingAlert
from insider_threat_predictor.security.risk_auth import RiskBasedAuth, VerificationChallenge

logger = logging.getLogger(__name__)


class SecurityAction(Enum):
    """Types of security actions that can be taken."""
    NONE = "none"
    MONITOR = "monitor"
    VERIFY = "verify"
    BLOCK = "block"
    INVESTIGATE = "investigate"


class MasqueradeStatus(Enum):
    """Masquerading detection status."""
    NORMAL = "normal"
    SUSPICIOUS = "suspicious"
    LIKELY_MASQUERADE = "likely_masquerade"
    CONFIRMED_MASQUERADE = "confirmed_masquerade"


@dataclass
class SecurityDecision:
    """Unified security decision combining all analysis results."""
    user_id: str
    timestamp: datetime
    
    # Model outputs
    ensemble_result: Optional[EnsembleResult]
    risk_score: Optional[RiskScore]
    selected_model: str
    model_confidence: float
    
    # Masquerading detection
    masquerade_status: MasqueradeStatus
    masquerade_confidence: float
    masquerade_alert: Optional[MasqueradingAlert]
    
    # Risk-based authentication
    verification_required: bool
    verification_method: Optional[str]
    verification_challenge: Optional[VerificationChallenge]
    
    # Final decision
    final_risk_score: float  # 0.0 to 1.0
    security_action: SecurityAction
    action_reasons: List[str]
    explanation: str
    
    # Investigation data
    baseline_features: Optional[UserFeatures]
    current_features: Optional[UserFeatures]
    feature_deviations: Dict[str, float]
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization."""
        return {
            'user_id': self.user_id,
            'timestamp': self.timestamp.isoformat(),
            'selected_model': self.selected_model,
            'model_confidence': self.model_confidence,
            'masquerade_status': self.masquerade_status.value,
            'masquerade_confidence': self.masquerade_confidence,
            'verification_required': self.verification_required,
            'verification_method': self.verification_method,
            'final_risk_score': self.final_risk_score,
            'security_action': self.security_action.value,
            'action_reasons': self.action_reasons,
            'explanation': self.explanation,
            'feature_deviations': self.feature_deviations,
            'risk_score': self.risk_score.risk if self.risk_score else None,
            'ensemble_score': self.ensemble_result.ensemble_score if self.ensemble_result else None
        }


class SecurityDecisionEngine:
    """
    Unified Security Decision Engine that combines outputs from:
    - ModelManager (anomaly detection)
    - BehavioralProfiler (masquerading detection)
    - RiskEngine (risk scoring)
    - RiskBasedAuth (authentication challenges)
    
    Produces a single, clear security decision with actionable recommendations.
    """
    
    def __init__(self,
                 model_manager: ModelManager,
                 risk_engine: RiskEngine,
                 behavioral_profiler: BehavioralProfiler,
                 risk_auth: RiskBasedAuth,
                 high_risk_threshold: float = 0.7,
                 masquerade_weight: float = 0.4,
                 model_weight: float = 0.6):
        """
        Args:
            model_manager: Multi-model anomaly detection
            risk_engine: Traditional risk scoring
            behavioral_profiler: Masquerading detection
            risk_auth: Risk-based authentication
            high_risk_threshold: Threshold for high-risk actions
            masquerade_weight: Weight for masquerading in final score
            model_weight: Weight for model outputs in final score
        """
        self.model_manager = model_manager
        self.risk_engine = risk_engine
        self.behavioral_profiler = behavioral_profiler
        self.risk_auth = risk_auth
        self.high_risk_threshold = high_risk_threshold
        self.masquerade_weight = masquerade_weight
        self.model_weight = model_weight
        
        self.decisions: List[SecurityDecision] = []
    
    def evaluate_user(self, user_id: str, current_features: UserFeatures,
                     ip_address: Optional[str] = None) -> SecurityDecision:
        """
        Evaluate user security status using all available engines.
        
        Returns:
            SecurityDecision with unified analysis and recommendations
        """
        timestamp = datetime.now(timezone.utc)
        
        # 1. Get model outputs
        ensemble_result = self._get_ensemble_result(user_id)
        risk_score = self._get_risk_score(user_id)
        selected_model, model_confidence = self._get_best_model(ensemble_result)
        
        # 2. Get masquerading detection
        masquerade_status, masquerade_confidence, masquerade_alert = self._get_masquerading_status(user_id)
        
        # 3. Get risk-based authentication
        verification_required, verification_method, verification_challenge = self._get_verification_status(
            user_id, current_features, ip_address
        )
        
        # 4. Get baseline for comparison
        baseline_features = self._get_baseline_features(user_id)
        feature_deviations = self._calculate_feature_deviations(baseline_features, current_features)
        
        # 5. Calculate final risk score
        final_risk_score = self._calculate_final_risk_score(
            ensemble_result, risk_score, masquerade_confidence, feature_deviations
        )
        
        # 6. Determine security action
        security_action, action_reasons, explanation = self._determine_security_action(
            final_risk_score, masquerade_status, verification_required, 
            selected_model, masquerade_confidence, feature_deviations
        )
        
        # Create decision
        decision = SecurityDecision(
            user_id=user_id,
            timestamp=timestamp,
            ensemble_result=ensemble_result,
            risk_score=risk_score,
            selected_model=selected_model,
            model_confidence=model_confidence,
            masquerade_status=masquerade_status,
            masquerade_confidence=masquerade_confidence,
            masquerade_alert=masquerade_alert,
            verification_required=verification_required,
            verification_method=verification_method,
            verification_challenge=verification_challenge,
            final_risk_score=final_risk_score,
            security_action=security_action,
            action_reasons=action_reasons,
            explanation=explanation,
            baseline_features=baseline_features,
            current_features=current_features,
            feature_deviations=feature_deviations
        )
        
        # Store decision
        self.decisions.append(decision)
        if len(self.decisions) > 1000:  # Keep last 1000 decisions
            self.decisions = self.decisions[-1000:]
        
        logger.info(f"Security decision for {user_id}: {security_action.value} (risk: {final_risk_score:.2f})")
        
        return decision
    
    def _get_ensemble_result(self, user_id: str) -> Optional[EnsembleResult]:
        """Get latest ensemble result for user."""
        # This would typically come from session state or a cache
        # For now, return None - will be populated by the dashboard
        return None
    
    def _get_risk_score(self, user_id: str) -> Optional[RiskScore]:
        """Get latest risk score for user."""
        # This would typically come from session state or a cache
        # For now, return None - will be populated by the dashboard
        return None
    
    def _get_best_model(self, ensemble_result: Optional[EnsembleResult]) -> Tuple[str, float]:
        """Get best performing model and confidence."""
        if not ensemble_result:
            return "Unknown", 0.0
        
        # Find model with highest individual score
        best_score = 0.0
        best_model = "Unknown"
        
        for model_name, score in ensemble_result.individual_scores.items():
            if score.normalized_score > best_score:
                best_score = score.normalized_score
                best_model = model_name
        
        return best_model, best_score
    
    def _get_masquerading_status(self, user_id: str) -> Tuple[MasqueradeStatus, float, Optional[MasqueradingAlert]]:
        """Get masquerading detection status."""
        alerts = self.behavioral_profiler.get_user_alerts(user_id, limit=1)
        
        if not alerts:
            return MasqueradeStatus.NORMAL, 0.0, None
        
        alert = alerts[0]
        confidence = alert.confidence
        
        if confidence >= 0.9:
            status = MasqueradeStatus.CONFIRMED_MASQUERADE
        elif confidence >= 0.7:
            status = MasqueradeStatus.LIKELY_MASQUERADE
        elif confidence >= 0.5:
            status = MasqueradeStatus.SUSPICIOUS
        else:
            status = MasqueradeStatus.NORMAL
        
        return status, confidence, alert
    
    def _get_verification_status(self, user_id: str, features: UserFeatures,
                                ip_address: Optional[str]) -> Tuple[bool, Optional[str], Optional[VerificationChallenge]]:
        """Get risk-based authentication status."""
        # Convert features to dict for risk assessment
        features_dict = {
            'privilege_drift_index': features.privilege_drift_index,
            'resource_entropy': features.resource_entropy,
            'access_frequency': features.access_frequency,
            'resource_diversity': features.resource_diversity
        }
        
        risk_score, risk_factors, challenge = self.risk_auth.assess_login_risk(
            user_id, features_dict, ip_address
        )
        
        verification_required = challenge is not None
        verification_method = challenge.method.value if challenge else None
        
        return verification_required, verification_method, challenge
    
    def _get_baseline_features(self, user_id: str) -> Optional[UserFeatures]:
        """Get baseline features for user."""
        profile = self.behavioral_profiler.get_user_profile(user_id)
        if not profile:
            return None
        
        # Create synthetic baseline features from profile statistics
        return UserFeatures(
            user_id=user_id,
            window_start=datetime.now(timezone.utc),
            window_end=datetime.now(timezone.utc),
            access_frequency=profile.access_frequency_stats['mean'],
            resource_diversity=profile.resource_diversity_stats['mean'],
            resource_entropy=profile.resource_entropy_stats['mean'],
            privilege_drift_index=profile.privilege_drift_stats['mean']
        )
    
    def _calculate_feature_deviations(self, baseline: Optional[UserFeatures],
                                    current: UserFeatures) -> Dict[str, float]:
        """Calculate feature deviations from baseline."""
        if not baseline:
            return {}
        
        deviations = {}
        
        # Calculate percentage deviations
        if baseline.access_frequency > 0:
            deviations['access_frequency'] = abs(current.access_frequency - baseline.access_frequency) / baseline.access_frequency
        
        if baseline.resource_diversity > 0:
            deviations['resource_diversity'] = abs(current.resource_diversity - baseline.resource_diversity) / baseline.resource_diversity
        
        if baseline.resource_entropy > 0:
            deviations['resource_entropy'] = abs(current.resource_entropy - baseline.resource_entropy) / baseline.resource_entropy
        
        deviations['privilege_drift'] = abs(current.privilege_drift_index - baseline.privilege_drift_index)
        
        return deviations
    
    def _calculate_final_risk_score(self, ensemble_result: Optional[EnsembleResult],
                                  risk_score: Optional[RiskScore],
                                  masquerade_confidence: float,
                                  feature_deviations: Dict[str, float]) -> float:
        """Calculate final unified risk score."""
        scores = []
        
        # Model-based risk
        if ensemble_result:
            scores.append(ensemble_result.ensemble_score * self.model_weight)
        elif risk_score:
            scores.append(risk_score.risk * self.model_weight)
        
        # Masquerading risk
        scores.append(masquerade_confidence * self.masquerade_weight)
        
        # Feature deviation risk
        if feature_deviations:
            avg_deviation = np.mean(list(feature_deviations.values()))
            deviation_risk = min(avg_deviation, 1.0)  # Cap at 1.0
            scores.append(deviation_risk * 0.2)  # 20% weight for deviations
        
        if not scores:
            return 0.0
        
        # Weighted average
        return min(np.mean(scores), 1.0)
    
    def _determine_security_action(self, final_risk_score: float,
                                 masquerade_status: MasqueradeStatus,
                                 verification_required: bool,
                                 selected_model: str,
                                 masquerade_confidence: float,
                                 feature_deviations: Dict[str, float]) -> Tuple[SecurityAction, List[str], str]:
        """Determine appropriate security action."""
        action_reasons = []
        
        # Critical: Confirmed masquerading
        if masquerade_status == MasqueradeStatus.CONFIRMED_MASQUERADE:
            action_reasons.append(f"Confirmed masquerading attack ({masquerade_confidence:.2f} confidence)")
            return SecurityAction.BLOCK, action_reasons, "IMMEDIATE ACTION REQUIRED: Block access - confirmed masquerading attack detected"
        
        # High: Likely masquerading
        if masquerade_status == MasqueradeStatus.LIKELY_MASQUERADE:
            action_reasons.append(f"Likely masquerading ({masquerade_confidence:.2f} confidence)")
            if final_risk_score >= 0.8:
                return SecurityAction.BLOCK, action_reasons, "HIGH RISK: Block access - likely masquerading attack"
            else:
                action_reasons.append("Verification required")
                return SecurityAction.VERIFY, action_reasons, "SECURITY VERIFICATION: Additional authentication required due to suspected masquerading"
        
        # High risk score
        if final_risk_score >= self.high_risk_threshold:
            action_reasons.append(f"High risk score ({final_risk_score:.2f})")
            if verification_required:
                action_reasons.append("Verification triggered")
                return SecurityAction.VERIFY, action_reasons, "VERIFICATION REQUIRED: High risk activity detected"
            else:
                return SecurityAction.INVESTIGATE, action_reasons, "INVESTIGATION RECOMMENDED: High risk behavior pattern detected"
        
        # Medium risk with verification
        if verification_required:
            action_reasons.append("Risk-based authentication triggered")
            return SecurityAction.VERIFY, action_reasons, "VERIFICATION: Additional authentication required"
        
        # Suspicious but not critical
        if masquerade_status == MasqueradeStatus.SUSPICIOUS:
            action_reasons.append(f"Suspicious behavior ({masquerade_confidence:.2f} confidence)")
            return SecurityAction.MONITOR, action_reasons, "MONITOR: Suspicious activity detected - continue monitoring"
        
        # Medium risk
        if final_risk_score >= 0.4:
            action_reasons.append(f"Medium risk ({final_risk_score:.2f})")
            return SecurityAction.MONITOR, action_reasons, "MONITOR: Medium risk activity - increased monitoring recommended"
        
        # Normal
        return SecurityAction.NONE, [], "Normal activity - no action required"
    
    def get_user_decisions(self, user_id: str, limit: int = 10) -> List[SecurityDecision]:
        """Get security decisions for specific user."""
        user_decisions = [d for d in self.decisions if d.user_id == user_id]
        return sorted(user_decisions, key=lambda d: d.timestamp, reverse=True)[:limit]
    
    def get_high_risk_users(self, hours: int = 24, limit: int = 20) -> List[SecurityDecision]:
        """Get users with high risk decisions."""
        cutoff = datetime.now(timezone.utc).timestamp() - (hours * 3600)
        recent_decisions = [d for d in self.decisions if d.timestamp.timestamp() > cutoff]
        
        high_risk = [d for d in recent_decisions if d.final_risk_score >= self.high_risk_threshold]
        high_risk.sort(key=lambda d: d.final_risk_score, reverse=True)
        
        return high_risk[:limit]
    
    def get_security_summary(self, hours: int = 24) -> Dict:
        """Get summary of security decisions."""
        cutoff = datetime.now(timezone.utc).timestamp() - (hours * 3600)
        recent_decisions = [d for d in self.decisions if d.timestamp.timestamp() > cutoff]
        
        if not recent_decisions:
            return {
                'total_decisions': 0,
                'avg_risk_score': 0.0,
                'high_risk_count': 0,
                'masquerade_count': 0,
                'verification_count': 0,
                'blocked_count': 0,
                'period_hours': hours
            }
        
        total = len(recent_decisions)
        avg_risk = np.mean([d.final_risk_score for d in recent_decisions])
        high_risk = len([d for d in recent_decisions if d.final_risk_score >= self.high_risk_threshold])
        masquerade = len([d for d in recent_decisions if d.masquerade_status != MasqueradeStatus.NORMAL])
        verification = len([d for d in recent_decisions if d.verification_required])
        blocked = len([d for d in recent_decisions if d.security_action == SecurityAction.BLOCK])
        
        return {
            'total_decisions': total,
            'avg_risk_score': avg_risk,
            'high_risk_count': high_risk,
            'masquerade_count': masquerade,
            'verification_count': verification,
            'blocked_count': blocked,
            'period_hours': hours
        }
