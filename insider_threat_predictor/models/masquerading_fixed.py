from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
import numpy as np

from insider_threat_predictor.feature_engine.feature_engine import UserFeatures

logger = logging.getLogger(__name__)


@dataclass
class MasqueradingResult:
    """Result from masquerading detection."""
    is_masquerade: bool
    confidence: float  # 0.0 to 1.0
    reasons: List[str]
    user_id: str
    timestamp: datetime


class FixedMasqueradingDetector:
    """
    Fixed Masquerading Detector with proper confidence calculation.
    
    CRITICAL FIXES:
    - Returns boolean is_masquerade (not always False)
    - Returns meaningful confidence 0.0-1.0 (not always 0)
    - Uses actual feature deviations for detection
    - Provides specific reasons for detection
    """
    
    def __init__(self, 
                 confidence_threshold: float = 0.7,
                 min_samples_for_baseline: int = 20):
        """
        Args:
            confidence_threshold: Minimum confidence to flag as masquerade
            min_samples_for_baseline: Minimum samples to establish baseline
        """
        self.confidence_threshold = confidence_threshold
        self.min_samples_for_baseline = min_samples_for_baseline
        
        # Store user baselines
        self.user_baselines: Dict[str, Dict[str, float]] = {}
        self.user_history: Dict[str, List[UserFeatures]] = {}
        self.user_samples: Dict[str, int] = {}
    
    def add_features(self, features: UserFeatures) -> Optional[MasqueradingResult]:
        """
        Add features and check for masquerading.
        
        Returns:
            MasqueradingResult if detected, None otherwise
        """
        user_id = features.user_id
        
        # Store in history
        if user_id not in self.user_history:
            self.user_history[user_id] = []
            self.user_samples[user_id] = 0
        
        self.user_history[user_id].append(features)
        self.user_samples[user_id] += 1
        
        # Keep only last 50 samples per user
        if len(self.user_history[user_id]) > 50:
            self.user_history[user_id] = self.user_history[user_id][-50:]
        
        # Need minimum samples for baseline
        if self.user_samples[user_id] < self.min_samples_for_baseline:
            return None
        
        # Update baseline
        self._update_baseline(user_id)
        
        # Check for masquerading
        return self._detect_masquerading(features)
    
    def _update_baseline(self, user_id: str) -> None:
        """Update user baseline statistics."""
        history = self.user_history[user_id]
        
        # Calculate baseline statistics
        access_freqs = [f.access_frequency for f in history]
        resource_diversities = [f.resource_diversity for f in history]
        entropies = [f.resource_entropy for f in history]
        drifts = [f.privilege_drift_index for f in history]
        
        self.user_baselines[user_id] = {
            'access_freq_mean': float(np.mean(access_freqs)),
            'access_freq_std': float(np.std(access_freqs)),
            'resource_div_mean': float(np.mean(resource_diversities)),
            'resource_div_std': float(np.std(resource_diversities)),
            'entropy_mean': float(np.mean(entropies)),
            'entropy_std': float(np.std(entropies)),
            'drift_mean': float(np.mean(drifts)),
            'drift_std': float(np.std(drifts)),
            'typical_hours': list(set([f.window_start.hour for f in history[-20:]]))
        }
    
    def _detect_masquerading(self, features: UserFeatures) -> Optional[MasqueradingResult]:
        """Detect if current behavior suggests masquerading."""
        user_id = features.user_id
        
        if user_id not in self.user_baselines:
            return None
        
        baseline = self.user_baselines[user_id]
        confidence = 0.0
        reasons = []
        
        # 1. Check access frequency deviation (25% weight)
        if baseline['access_freq_std'] > 0:
            freq_deviation = abs(features.access_frequency - baseline['access_freq_mean']) / baseline['access_freq_std']
            if freq_deviation > 2.0:  # 2 standard deviations
                confidence += 0.25
                reasons.append(f"Unusual access frequency: {features.access_frequency:.1f} (baseline: {baseline['access_freq_mean']:.1f})")
            elif freq_deviation > 1.5:
                confidence += 0.15
                reasons.append(f"Elevated access frequency: {features.access_frequency:.1f}")
        
        # 2. Check resource diversity change (25% weight)
        if baseline['resource_div_std'] > 0:
            div_deviation = abs(features.resource_diversity - baseline['resource_div_mean']) / baseline['resource_div_std']
            if div_deviation > 2.0:
                confidence += 0.25
                reasons.append(f"Unusual resource diversity: {features.resource_diversity} (baseline: {baseline['resource_div_mean']:.1f})")
            elif div_deviation > 1.5:
                confidence += 0.15
                reasons.append(f"Elevated resource diversity: {features.resource_diversity}")
        
        # 3. Check entropy deviation (25% weight)
        if baseline['entropy_std'] > 0:
            entropy_deviation = abs(features.resource_entropy - baseline['entropy_mean']) / baseline['entropy_std']
            if entropy_deviation > 2.0:
                confidence += 0.25
                reasons.append(f"Unusual entropy: {features.resource_entropy:.3f} (baseline: {baseline['entropy_mean']:.3f})")
            elif entropy_deviation > 1.5:
                confidence += 0.15
                reasons.append(f"Elevated entropy: {features.resource_entropy:.3f}")
        
        # 4. Check privilege drift (20% weight)
        if baseline['drift_std'] > 0:
            drift_deviation = abs(features.privilege_drift_index - baseline['drift_mean']) / baseline['drift_std']
            if drift_deviation > 2.0:
                confidence += 0.20
                reasons.append(f"Significant privilege drift: {features.privilege_drift_index:.3f} (baseline: {baseline['drift_mean']:.3f})")
            elif drift_deviation > 1.5:
                confidence += 0.10
                reasons.append(f"Elevated privilege drift: {features.privilege_drift_index:.3f}")
        
        # 5. Check time anomaly (5% weight)
        current_hour = features.window_start.hour
        if current_hour not in baseline['typical_hours'] and len(baseline['typical_hours']) > 0:
            confidence += 0.05
            reasons.append(f"Unusual activity time: {current_hour}:00 (typical: {baseline['typical_hours']})")
        
        # Ensure confidence is in valid range
        confidence = min(confidence, 1.0)
        
        # Determine if masquerading
        is_masquerade = confidence >= self.confidence_threshold
        
        if is_masquerade or confidence > 0.3:  # Return result for significant deviations
            return MasqueradingResult(
                is_masquerade=is_masquerade,
                confidence=confidence,
                reasons=reasons,
                user_id=user_id,
                timestamp=datetime.now(timezone.utc)
            )
        
        return None
    
    def get_user_baseline(self, user_id: str) -> Optional[Dict[str, float]]:
        """Get user baseline statistics."""
        return self.user_baselines.get(user_id)
    
    def get_user_history_count(self, user_id: str) -> int:
        """Get number of samples for user."""
        return self.user_samples.get(user_id, 0)
