from __future__ import annotations

import json
import logging
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
import numpy as np
from pathlib import Path

from insider_threat_predictor.feature_engine.feature_engine import UserFeatures

logger = logging.getLogger(__name__)


@dataclass
class UserBehaviorProfile:
    """Stores behavioral baseline for a user."""
    user_id: str
    created_at: datetime
    last_updated: datetime
    
    # Feature statistics
    access_frequency_stats: Dict[str, float]  # mean, std, min, max
    resource_diversity_stats: Dict[str, float]
    resource_entropy_stats: Dict[str, float]
    privilege_drift_stats: Dict[str, float]
    
    # Behavioral patterns
    typical_resources: List[str]
    typical_actions: List[str]
    typical_hours: List[int]
    
    # Sample count for reliability
    sample_count: int
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization."""
        data = asdict(self)
        data['created_at'] = self.created_at.isoformat()
        data['last_updated'] = self.last_updated.isoformat()
        return data
    
    @classmethod
    def from_dict(cls, data: Dict) -> UserBehaviorProfile:
        """Create from dictionary."""
        data['created_at'] = datetime.fromisoformat(data['created_at'])
        data['last_updated'] = datetime.fromisoformat(data['last_updated'])
        return cls(**data)


@dataclass
class MasqueradingAlert:
    """Alert for potential masquerading."""
    user_id: str
    timestamp: datetime
    confidence: float  # 0.0 to 1.0
    reasons: List[str]
    current_features: UserFeatures
    baseline_profile: UserBehaviorProfile
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            'user_id': self.user_id,
            'timestamp': self.timestamp.isoformat(),
            'confidence': self.confidence,
            'reasons': self.reasons,
            'current_features': asdict(self.current_features),
            'baseline_profile': self.baseline_profile.to_dict()
        }


class BehavioralProfiler:
    """
    Profiles user behavior and detects potential masquerading attacks.
    
    Maintains statistical baselines per user and flags significant deviations.
    """
    
    def __init__(self, 
                 profile_store_path: Optional[Path] = None,
                 min_samples_for_profile: int = 20,
                 deviation_threshold: float = 2.0,
                 masquerade_threshold: float = 0.7):
        """
        Args:
            profile_store_path: Path to store/load profiles
            min_samples_for_profile: Minimum samples before creating profile
            deviation_threshold: Standard deviations for significant deviation
            masquerade_threshold: Confidence threshold for masquerading alert
        """
        self.profile_store_path = profile_store_path
        self.min_samples_for_profile = min_samples_for_profile
        self.deviation_threshold = deviation_threshold
        self.masquerade_threshold = masquerade_threshold
        
        self.profiles: Dict[str, UserBehaviorProfile] = {}
        self.feature_history: Dict[str, List[UserFeatures]] = {}
        self.masquerading_alerts: List[MasqueradingAlert] = []
        
        # Load existing profiles if path provided
        if profile_store_path and profile_store_path.exists():
            self._load_profiles()
    
    def add_features(self, features: UserFeatures) -> Optional[MasqueradingAlert]:
        """
        Add new features and check for masquerading.
        
        Returns:
            MasqueradingAlert if suspicious behavior detected, None otherwise
        """
        user_id = features.user_id
        
        # Store in history
        if user_id not in self.feature_history:
            self.feature_history[user_id] = []
        self.feature_history[user_id].append(features)
        
        # Keep only last 100 features per user
        if len(self.feature_history[user_id]) > 100:
            self.feature_history[user_id] = self.feature_history[user_id][-100:]
        
        # Check if we have enough data for profiling
        if len(self.feature_history[user_id]) < self.min_samples_for_profile:
            # Not enough data yet, just collect
            return None
        
        # Create or update profile
        if user_id not in self.profiles:
            self._create_profile(user_id)
        else:
            self._update_profile(user_id)
        
        # Check for masquerading
        return self._check_masquerading(features)
    
    def _create_profile(self, user_id: str) -> None:
        """Create initial behavioral profile for user."""
        history = self.feature_history[user_id]
        
        # Extract features
        access_freqs = [f.access_frequency for f in history]
        resource_diversities = [f.resource_diversity for f in history]
        entropies = [f.resource_entropy for f in history]
        drifts = [f.privilege_drift_index for f in history]
        
        # Calculate statistics
        def calc_stats(values):
            values = np.array(values)
            return {
                'mean': float(np.mean(values)),
                'std': float(np.std(values)),
                'min': float(np.min(values)),
                'max': float(np.max(values))
            }
        
        # Extract patterns
        resources = list(set([f.window_start.strftime('%H:%M') for f in history[-20:]]))
        actions = list(set(['LOGIN', 'LOGOFF', 'FILE_OPEN', 'FILE_WRITE']))
        hours = list(set([f.window_start.hour for f in history]))
        
        profile = UserBehaviorProfile(
            user_id=user_id,
            created_at=datetime.now(timezone.utc),
            last_updated=datetime.now(timezone.utc),
            access_frequency_stats=calc_stats(access_freqs),
            resource_diversity_stats=calc_stats(resource_diversities),
            resource_entropy_stats=calc_stats(entropies),
            privilege_drift_stats=calc_stats(drifts),
            typical_resources=resources[:10],  # Top 10
            typical_actions=actions,
            typical_hours=hours,
            sample_count=len(history)
        )
        
        self.profiles[user_id] = profile
        logger.info(f"Created behavioral profile for {user_id} with {len(history)} samples")
    
    def _update_profile(self, user_id: str) -> None:
        """Update existing profile with new data."""
        history = self.feature_history[user_id]
        profile = self.profiles[user_id]
        
        # Recalculate with recent data
        access_freqs = [f.access_frequency for f in history]
        resource_diversities = [f.resource_diversity for f in history]
        entropies = [f.resource_entropy for f in history]
        drifts = [f.privilege_drift_index for f in history]
        
        def calc_stats(values):
            values = np.array(values)
            return {
                'mean': float(np.mean(values)),
                'std': float(np.std(values)),
                'min': float(np.min(values)),
                'max': float(np.max(values))
            }
        
        profile.access_frequency_stats = calc_stats(access_freqs)
        profile.resource_diversity_stats = calc_stats(resource_diversities)
        profile.resource_entropy_stats = calc_stats(entropies)
        profile.privilege_drift_stats = calc_stats(drifts)
        profile.last_updated = datetime.now(timezone.utc)
        profile.sample_count = len(history)
        
        logger.debug(f"Updated behavioral profile for {user_id}")
    
    def _check_masquerading(self, features: UserFeatures) -> Optional[MasqueradingAlert]:
        """Check if current behavior suggests masquerading."""
        user_id = features.user_id
        profile = self.profiles.get(user_id)
        
        if not profile:
            return None
        
        reasons = []
        confidence = 0.0
        
        # Check access frequency deviation
        freq_stats = profile.access_frequency_stats
        freq_deviation = abs(features.access_frequency - freq_stats['mean']) / (freq_stats['std'] + 1e-10)
        if freq_deviation > self.deviation_threshold:
            reasons.append(f"Unusual access frequency: {features.access_frequency:.1f} (baseline: {freq_stats['mean']:.1f})")
            confidence += 0.2
        
        # Check resource diversity deviation
        div_stats = profile.resource_diversity_stats
        div_deviation = abs(features.resource_diversity - div_stats['mean']) / (div_stats['std'] + 1e-10)
        if div_deviation > self.deviation_threshold:
            reasons.append(f"Unusual resource diversity: {features.resource_diversity} (baseline: {div_stats['mean']:.1f})")
            confidence += 0.2
        
        # Check entropy deviation
        entropy_stats = profile.resource_entropy_stats
        entropy_deviation = abs(features.resource_entropy - entropy_stats['mean']) / (entropy_stats['std'] + 1e-10)
        if entropy_deviation > self.deviation_threshold:
            reasons.append(f"Unusual entropy: {features.resource_entropy:.3f} (baseline: {entropy_stats['mean']:.3f})")
            confidence += 0.2
        
        # Check privilege drift (critical indicator)
        drift_stats = profile.privilege_drift_stats
        if features.privilege_drift_index > drift_stats['mean'] + self.deviation_threshold * drift_stats['std']:
            reasons.append(f"Significant privilege drift: {features.privilege_drift_index:.3f} (baseline: {drift_stats['mean']:.3f})")
            confidence += 0.3
        
        # Check time-based patterns
        current_hour = features.window_start.hour
        if current_hour not in profile.typical_hours and len(profile.typical_hours) > 0:
            reasons.append(f"Unusual activity time: {current_hour}:00 (typical: {profile.typical_hours})")
            confidence += 0.1
        
        # Cap confidence at 1.0
        confidence = min(confidence, 1.0)
        
        # Create alert if confidence exceeds threshold
        if confidence >= self.masquerade_threshold:
            alert = MasqueradingAlert(
                user_id=user_id,
                timestamp=datetime.now(timezone.utc),
                confidence=confidence,
                reasons=reasons,
                current_features=features,
                baseline_profile=profile
            )
            
            self.masquerading_alerts.append(alert)
            # Keep only last 50 alerts
            if len(self.masquerading_alerts) > 50:
                self.masquerading_alerts = self.masquerading_alerts[-50:]
            
            logger.warning(f"Masquerading detected for {user_id}: confidence={confidence:.2f}, reasons={reasons}")
            return alert
        
        return None
    
    def get_user_profile(self, user_id: str) -> Optional[UserBehaviorProfile]:
        """Get behavioral profile for user."""
        return self.profiles.get(user_id)
    
    def get_recent_alerts(self, limit: int = 10) -> List[MasqueradingAlert]:
        """Get recent masquerading alerts."""
        return sorted(self.masquerading_alerts, key=lambda a: a.timestamp, reverse=True)[:limit]
    
    def get_user_alerts(self, user_id: str, limit: int = 5) -> List[MasqueradingAlert]:
        """Get alerts for specific user."""
        user_alerts = [a for a in self.masquerading_alerts if a.user_id == user_id]
        return sorted(user_alerts, key=lambda a: a.timestamp, reverse=True)[:limit]
    
    def _load_profiles(self) -> None:
        """Load profiles from file."""
        if not self.profile_store_path or not self.profile_store_path.exists():
            return
        
        try:
            with open(self.profile_store_path, 'r') as f:
                data = json.load(f)
                
            for profile_data in data.get('profiles', []):
                profile = UserBehaviorProfile.from_dict(profile_data)
                self.profiles[profile.user_id] = profile
            
            logger.info(f"Loaded {len(self.profiles)} behavioral profiles")
        except Exception as e:
            logger.error(f"Failed to load profiles: {e}")
    
    def save_profiles(self) -> None:
        """Save profiles to file."""
        if not self.profile_store_path:
            return
        
        try:
            self.profile_store_path.parent.mkdir(parents=True, exist_ok=True)
            
            data = {
                'profiles': [profile.to_dict() for profile in self.profiles.values()],
                'saved_at': datetime.now(timezone.utc).isoformat()
            }
            
            with open(self.profile_store_path, 'w') as f:
                json.dump(data, f, indent=2)
            
            logger.info(f"Saved {len(self.profiles)} behavioral profiles")
        except Exception as e:
            logger.error(f"Failed to save profiles: {e}")
    
    def get_profile_summary(self, user_id: str) -> Optional[Dict]:
        """Get summary of user's behavioral profile."""
        profile = self.profiles.get(user_id)
        if not profile:
            return None
        
        return {
            'user_id': user_id,
            'sample_count': profile.sample_count,
            'created_at': profile.created_at.isoformat(),
            'last_updated': profile.last_updated.isoformat(),
            'baseline_access_frequency': profile.access_frequency_stats['mean'],
            'baseline_resource_diversity': profile.resource_diversity_stats['mean'],
            'baseline_entropy': profile.resource_entropy_stats['mean'],
            'baseline_privilege_drift': profile.privilege_drift_stats['mean'],
            'typical_hours': profile.typical_hours,
            'alert_count': len([a for a in self.masquerading_alerts if a.user_id == user_id])
        }
