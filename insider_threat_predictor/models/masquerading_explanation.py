from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from insider_threat_predictor.feature_engine.feature_engine import UserFeatures
from insider_threat_predictor.models.model_manager import EnsembleResult, ModelScore

logger = logging.getLogger(__name__)


@dataclass
class AnomalyExplanation:
    """
    Detailed explanation for why an anomaly was detected.
    
    Attributes:
        user_id: User identifier
        anomaly_type: Type of anomaly detected
        confidence: Confidence level in the explanation (0-1)
        contributing_factors: List of factors contributing to the anomaly
        feature_analysis: Analysis of specific feature values
        model_consensus: How many models agreed on the anomaly
        recommended_actions: Recommended security actions
        severity: Severity level (low, medium, high, critical)
    """
    user_id: str
    anomaly_type: str
    confidence: float
    contributing_factors: List[str]
    feature_analysis: Dict[str, str]
    model_consensus: Dict[str, int]
    recommended_actions: List[str]
    severity: str


class MasqueradingExplanationEngine:
    """
    Generates explanations for detected anomalies, focusing on masquerading attacks.
    
    Analyzes feature patterns, model consensus, and behavioral deviations to provide
    actionable explanations for security analysts.
    """
    
    def __init__(self) -> None:
        """Initialize the explanation engine."""
        self.feature_thresholds = {
            'access_frequency': {'high': 50, 'medium': 20, 'low': 5},
            'resource_diversity': {'high': 15, 'medium': 8, 'low': 3},
            'resource_entropy': {'high': 2.5, 'medium': 1.5, 'low': 0.8},
            'privilege_drift_index': {'high': 1.5, 'medium': 0.5, 'low': 0.1},
        }
    
    def explain_anomaly(
        self, 
        features: UserFeatures, 
        ensemble_result: EnsembleResult,
        historical_features: Optional[List[UserFeatures]] = None
    ) -> AnomalyExplanation:
        """
        Generate a comprehensive explanation for an anomaly.
        
        Args:
            features: Current user features that triggered the anomaly
            ensemble_result: Ensemble scoring results
            historical_features: Historical feature data for context
            
        Returns:
            AnomalyExplanation with detailed analysis
        """
        # Determine anomaly type and severity
        anomaly_type, severity = self._classify_anomaly_type(features, ensemble_result)
        
        # Analyze contributing factors
        contributing_factors = self._analyze_contributing_factors(features, ensemble_result)
        
        # Feature-specific analysis
        feature_analysis = self._analyze_features(features, historical_features)
        
        # Model consensus analysis
        model_consensus = self._analyze_model_consensus(ensemble_result)
        
        # Calculate confidence
        confidence = self._calculate_confidence(ensemble_result, contributing_factors)
        
        # Generate recommended actions
        recommended_actions = self._generate_recommended_actions(
            anomaly_type, severity, contributing_factors
        )
        
        return AnomalyExplanation(
            user_id=features.user_id,
            anomaly_type=anomaly_type,
            confidence=confidence,
            contributing_factors=contributing_factors,
            feature_analysis=feature_analysis,
            model_consensus=model_consensus,
            recommended_actions=recommended_actions,
            severity=severity,
        )
    
    def _classify_anomaly_type(
        self, 
        features: UserFeatures, 
        ensemble_result: EnsembleResult
    ) -> Tuple[str, str]:
        """
        Classify the type of anomaly and determine severity.
        
        Returns:
            Tuple of (anomaly_type, severity)
        """
        # Check for masquerading indicators
        masquerading_score = 0
        privilege_abuse_score = 0
        data_exfiltration_score = 0
        unusual_behavior_score = 0
        
        # Privilege drift indicates potential masquerading
        if features.privilege_drift_index > self.feature_thresholds['privilege_drift_index']['high']:
            masquerading_score += 3
        elif features.privilege_drift_index > self.feature_thresholds['privilege_drift_index']['medium']:
            masquerading_score += 1
        
        # High resource diversity + high entropy suggests data exfiltration
        if (features.resource_diversity > self.feature_thresholds['resource_diversity']['high'] and
            features.resource_entropy > self.feature_thresholds['resource_entropy']['high']):
            data_exfiltration_score += 3
        elif (features.resource_diversity > self.feature_thresholds['resource_diversity']['medium'] and
              features.resource_entropy > self.feature_thresholds['resource_entropy']['medium']):
            data_exfiltration_score += 1
        
        # High access frequency could indicate privilege abuse or unusual behavior
        if features.access_frequency > self.feature_thresholds['access_frequency']['high']:
            privilege_abuse_score += 2
            unusual_behavior_score += 1
        elif features.access_frequency > self.feature_thresholds['access_frequency']['medium']:
            unusual_behavior_score += 1
        
        # Determine primary anomaly type
        scores = {
            'masquerading': masquerading_score,
            'privilege_abuse': privilege_abuse_score,
            'data_exfiltration': data_exfiltration_score,
            'unusual_behavior': unusual_behavior_score,
        }
        
        primary_type = max(scores, key=scores.get)
        if scores[primary_type] == 0:
            primary_type = 'normal'

        
        # Determine severity based on ensemble score and primary indicators
        if ensemble_result.ensemble_score >= 0.9:
            severity = 'critical'
        elif ensemble_result.ensemble_score >= 0.7:
            severity = 'high'
        elif ensemble_result.ensemble_score >= 0.5:
            severity = 'medium'
        else:
            severity = 'low'
        
        # Upgrade severity for certain patterns
        if primary_type == 'masquerading' and masquerading_score >= 3:
            severity = max(severity, 'high', key=lambda x: ['low', 'medium', 'high', 'critical'].index(x))
        
        return primary_type, severity
    
    def _analyze_contributing_factors(
        self, 
        features: UserFeatures, 
        ensemble_result: EnsembleResult
    ) -> List[str]:
        """Analyze and list factors contributing to the anomaly."""
        factors = []
        
        # Analyze each feature
        if features.privilege_drift_index > self.feature_thresholds['privilege_drift_index']['high']:
            factors.append(
                f"Critical privilege escalation detected (drift index: {features.privilege_drift_index:.2f})"
            )
        elif features.privilege_drift_index > self.feature_thresholds['privilege_drift_index']['medium']:
            factors.append(
                f"Elevated privilege levels observed (drift index: {features.privilege_drift_index:.2f})"
            )
        
        if features.resource_entropy > self.feature_thresholds['resource_entropy']['high']:
            factors.append(
                f"Unusually high access pattern entropy ({features.resource_entropy:.2f}) suggests systematic exploration"
            )
        elif features.resource_entropy > self.feature_thresholds['resource_entropy']['medium']:
            factors.append(
                f"Elevated access pattern entropy ({features.resource_entropy:.2f}) indicates diverse resource access"
            )
        
        if features.resource_diversity > self.feature_thresholds['resource_diversity']['high']:
            factors.append(
                f"Extensive resource access ({features.resource_diversity} distinct resources) detected"
            )
        elif features.resource_diversity > self.feature_thresholds['resource_diversity']['medium']:
            factors.append(
                f"Broad resource access ({features.resource_diversity} distinct resources) observed"
            )
        
        if features.access_frequency > self.feature_thresholds['access_frequency']['high']:
            factors.append(
                f"Extremely high activity volume ({features.access_frequency} actions in window)"
            )
        elif features.access_frequency > self.feature_thresholds['access_frequency']['medium']:
            factors.append(
                f"Elevated activity volume ({features.access_frequency} actions in window)"
            )
        
        # Analyze model consensus
        anomaly_models = sum(1 for score in ensemble_result.individual_scores.values() if score.is_anomaly)
        total_models = len(ensemble_result.individual_scores)
        
        if anomaly_models >= total_models * 0.8:
            factors.append(f"Strong model consensus: {anomaly_models}/{total_models} models detect anomaly")
        elif anomaly_models >= total_models * 0.5:
            factors.append(f"Moderate model consensus: {anomaly_models}/{total_models} models detect anomaly")
        
        # Add ensemble-specific observations
        if ensemble_result.ensemble_score >= 0.8:
            factors.append(f"Very high ensemble anomaly score ({ensemble_result.ensemble_score:.3f})")
        elif ensemble_result.ensemble_score >= 0.6:
            factors.append(f"High ensemble anomaly score ({ensemble_result.ensemble_score:.3f})")
        
        return factors
    
    def _analyze_features(
        self, 
        features: UserFeatures, 
        historical_features: Optional[List[UserFeatures]]
    ) -> Dict[str, str]:
        """Provide detailed analysis of each feature."""
        analysis = {}
        
        # Access frequency analysis
        if features.access_frequency == 0:
            analysis['access_frequency'] = "No activity detected in current window"
        elif features.access_frequency < self.feature_thresholds['access_frequency']['low']:
            analysis['access_frequency'] = f"Low activity level ({features.access_frequency} actions)"
        elif features.access_frequency < self.feature_thresholds['access_frequency']['medium']:
            analysis['access_frequency'] = f"Normal activity level ({features.access_frequency} actions)"
        elif features.access_frequency < self.feature_thresholds['access_frequency']['high']:
            analysis['access_frequency'] = f"Elevated activity level ({features.access_frequency} actions)"
        else:
            analysis['access_frequency'] = f"Extremely high activity level ({features.access_frequency} actions) - potential automated or malicious activity"
        
        # Resource diversity analysis
        if features.resource_diversity == 0:
            analysis['resource_diversity'] = "No resource access detected"
        elif features.resource_diversity < self.feature_thresholds['resource_diversity']['low']:
            analysis['resource_diversity'] = f"Limited resource access ({features.resource_diversity} resources)"
        elif features.resource_diversity < self.feature_thresholds['resource_diversity']['medium']:
            analysis['resource_diversity'] = f"Normal resource diversity ({features.resource_diversity} resources)"
        elif features.resource_diversity < self.feature_thresholds['resource_diversity']['high']:
            analysis['resource_diversity'] = f"Broad resource access ({features.resource_diversity} resources)"
        else:
            analysis['resource_diversity'] = f"Extensive resource access ({features.resource_diversity} resources) - potential data discovery or exfiltration"
        
        # Resource entropy analysis
        if features.resource_entropy == 0:
            analysis['resource_entropy'] = "No entropy (single or no resource accessed)"
        elif features.resource_entropy < self.feature_thresholds['resource_entropy']['low']:
            analysis['resource_entropy'] = f"Low access pattern entropy ({features.resource_entropy:.2f}) - focused access"
        elif features.resource_entropy < self.feature_thresholds['resource_entropy']['medium']:
            analysis['resource_entropy'] = f"Normal access pattern entropy ({features.resource_entropy:.2f})"
        elif features.resource_entropy < self.feature_thresholds['resource_entropy']['high']:
            analysis['resource_entropy'] = f"Elevated access pattern entropy ({features.resource_entropy:.2f}) - diverse access patterns"
        else:
            analysis['resource_entropy'] = f"Very high access pattern entropy ({features.resource_entropy:.2f}) - systematic or automated exploration"
        
        # Privilege drift analysis
        if features.privilege_drift_index == 0:
            analysis['privilege_drift_index'] = "No privilege escalation detected"
        elif features.privilege_drift_index < self.feature_thresholds['privilege_drift_index']['low']:
            analysis['privilege_drift_index'] = f"Minimal privilege changes ({features.privilege_drift_index:.2f})"
        elif features.privilege_drift_index < self.feature_thresholds['privilege_drift_index']['medium']:
            analysis['privilege_drift_index'] = f"Some privilege elevation ({features.privilege_drift_index:.2f})"
        elif features.privilege_drift_index < self.feature_thresholds['privilege_drift_index']['high']:
            analysis['privilege_drift_index'] = f"Significant privilege escalation ({features.privilege_drift_index:.2f}) - suspicious"
        else:
            analysis['privilege_drift_index'] = f"Critical privilege escalation ({features.privilege_drift_index:.2f}) - strong masquerading indicator"
        
        # Historical context if available
        if historical_features and len(historical_features) > 1:
            recent_features = historical_features[-5:]  # Last 5 snapshots
            
            avg_freq = sum(f.access_frequency for f in recent_features) / len(recent_features)
            avg_diversity = sum(f.resource_diversity for f in recent_features) / len(recent_features)
            avg_entropy = sum(f.resource_entropy for f in recent_features) / len(recent_features)
            
            # Compare current to historical averages
            freq_change = (features.access_frequency - avg_freq) / avg_freq if avg_freq > 0 else 0
            diversity_change = (features.resource_diversity - avg_diversity) / avg_diversity if avg_diversity > 0 else 0
            entropy_change = (features.resource_entropy - avg_entropy) / avg_entropy if avg_entropy > 0 else 0
            
            if abs(freq_change) > 0.5:
                analysis['historical_context'] = f"Access frequency changed by {freq_change*100:.1f}% compared to recent baseline"
            if abs(diversity_change) > 0.5:
                analysis['historical_context'] = f"Resource diversity changed by {diversity_change*100:.1f}% compared to recent baseline"
            if abs(entropy_change) > 0.5:
                analysis['historical_context'] = f"Access entropy changed by {entropy_change*100:.1f}% compared to recent baseline"
        
        return analysis
    
    def _analyze_model_consensus(self, ensemble_result: EnsembleResult) -> Dict[str, int]:
        """Analyze model consensus and voting patterns."""
        anomaly_votes = 0
        normal_votes = 0
        
        model_votes = {}
        for model_name, score in ensemble_result.individual_scores.items():
            if score.is_anomaly:
                anomaly_votes += 1
                model_votes[model_name] = 1
            else:
                normal_votes += 1
                model_votes[model_name] = 0
        
        consensus = {
            'anomaly_votes': anomaly_votes,
            'normal_votes': normal_votes,
            'total_models': len(ensemble_result.individual_scores),
            'unanimous_anomaly': anomaly_votes == len(ensemble_result.individual_scores),
            'unanimous_normal': normal_votes == len(ensemble_result.individual_scores),
            'majority_anomaly': anomaly_votes > normal_votes,
        }
        
        # Add individual model decisions
        consensus['model_decisions'] = model_votes
        
        return consensus
    
    def _calculate_confidence(
        self, 
        ensemble_result: EnsembleResult, 
        contributing_factors: List[str]
    ) -> float:
        """Calculate confidence in the explanation."""
        confidence = 0.5  # Base confidence
        
        # Boost confidence based on ensemble score
        if ensemble_result.ensemble_score >= 0.8:
            confidence += 0.3
        elif ensemble_result.ensemble_score >= 0.6:
            confidence += 0.2
        elif ensemble_result.ensemble_score >= 0.4:
            confidence += 0.1
        
        # Boost confidence based on model consensus
        anomaly_models = sum(1 for score in ensemble_result.individual_scores.values() if score.is_anomaly)
        total_models = len(ensemble_result.individual_scores)
        consensus_ratio = anomaly_models / total_models if total_models > 0 else 0
        
        if consensus_ratio >= 0.8:
            confidence += 0.2
        elif consensus_ratio >= 0.6:
            confidence += 0.1
        
        # Boost confidence based on number of contributing factors
        if len(contributing_factors) >= 4:
            confidence += 0.1
        elif len(contributing_factors) >= 2:
            confidence += 0.05
        
        return min(confidence, 1.0)
    
    def _generate_recommended_actions(
        self, 
        anomaly_type: str, 
        severity: str, 
        contributing_factors: List[str]
    ) -> List[str]:
        """Generate recommended security actions based on anomaly analysis."""
        actions = []
        
        # Severity-based actions
        if severity == 'critical':
            actions.extend([
                "IMMEDIATE: Isolate user account and revoke all access",
                "IMMEDIATE: Force password reset and multi-factor authentication",
                "URGENT: Conduct security interview with user",
                "URGENT: Review recent access logs for data exfiltration",
                "URGENT: Notify security incident response team",
            ])
        elif severity == 'high':
            actions.extend([
                "HIGH: Restrict privileged access temporarily",
                "HIGH: Require immediate password reset",
                "HIGH: Monitor all user activity in real-time",
                "HIGH: Review recent access patterns",
            ])
        elif severity == 'medium':
            actions.extend([
                "MEDIUM: Increase monitoring frequency",
                "MEDIUM: Review recent access logs",
                "MEDIUM: Consider temporary access restrictions",
            ])
        else:  # low
            actions.extend([
                "LOW: Continue standard monitoring",
                "LOW: Log anomaly for trend analysis",
            ])
        
        # Anomaly-type specific actions
        if anomaly_type == 'masquerading':
            actions.extend([
                "Verify user identity through additional authentication",
                "Check for account compromise indicators",
                "Review recent login locations and times",
                "Consider temporary account suspension",
            ])
        elif anomaly_type == 'privilege_abuse':
            actions.extend([
                "Audit current privilege assignments",
                "Review recent privilege escalation requests",
                "Consider privilege reduction",
            ])
        elif anomaly_type == 'data_exfiltration':
            actions.extend([
                "Monitor data transfer volumes",
                "Check for unauthorized data access",
                "Review download and export logs",
                "Consider data loss prevention measures",
            ])
        elif anomaly_type == 'unusual_behavior':
            actions.extend([
                "Continue enhanced monitoring",
                "Establish new behavioral baseline",
                "Consider user behavior analytics",
            ])
        
        # Factor-specific actions
        for factor in contributing_factors:
            if 'privilege' in factor.lower():
                actions.append("Audit and review all privilege assignments")
            elif 'entropy' in factor.lower() or 'diversity' in factor.lower():
                actions.append("Monitor for potential data discovery or exfiltration")
            elif 'frequency' in factor.lower():
                actions.append("Check for potential automated or scripted activity")
        
        return list(set(actions))  # Remove duplicates
    
    def generate_summary_report(self, explanation: AnomalyExplanation) -> str:
        """Generate a human-readable summary report."""
        report = f"""
ANOMALY DETECTION REPORT
========================

User ID: {explanation.user_id}
Anomaly Type: {explanation.anomaly_type.replace('_', ' ').title()}
Severity: {explanation.upper()}
Confidence: {explanation.confidence:.1%}

CONTRIBUTING FACTORS:
{chr(10).join(f"  - {factor}" for factor in explanation.contributing_factors)}

FEATURE ANALYSIS:
{chr(10).join(f"  {feature}: {analysis}" for feature, analysis in explanation.feature_analysis.items())}

MODEL CONSENSUS:
  Anomaly Votes: {explanation.model_consensus.get('anomaly_votes', 0)}/{explanation.model_consensus.get('total_models', 0)}
  Majority Anomaly: {'Yes' if explanation.model_consensus.get('majority_anomaly', False) else 'No'}

RECOMMENDED ACTIONS:
{chr(10).join(f"  {action}" for action in explanation.recommended_actions)}

---
Report generated by Multi-Model Insider Threat Detection System
"""
        return report.strip()
