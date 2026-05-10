from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional
import uuid

logger = logging.getLogger(__name__)


class VerificationMethod(Enum):
    """Methods for additional verification."""
    EMAIL_CODE = "email_code"
    SMS_CODE = "sms_code"
    ADMIN_APPROVAL = "admin_approval"
    SECURITY_QUESTION = "security_question"
    BIOMETRIC = "biometric"


@dataclass
class VerificationChallenge:
    """A verification challenge for high-risk login."""
    challenge_id: str
    user_id: str
    risk_score: float
    method: VerificationMethod
    created_at: datetime
    expires_at: datetime
    is_completed: bool = False
    completed_at: Optional[datetime] = None
    challenge_data: Optional[Dict] = None
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            'challenge_id': self.challenge_id,
            'user_id': self.user_id,
            'risk_score': self.risk_score,
            'method': self.method.value,
            'created_at': self.created_at.isoformat(),
            'expires_at': self.expires_at.isoformat(),
            'is_completed': self.is_completed,
            'completed_at': self.completed_at.isoformat() if self.completed_at else None,
            'challenge_data': self.challenge_data
        }


@dataclass
class RiskEvent:
    """Record of a risk-based authentication event."""
    event_id: str
    user_id: str
    timestamp: datetime
    risk_score: float
    risk_factors: List[str]
    verification_required: bool
    verification_method: Optional[VerificationMethod]
    verification_success: Optional[bool]
    ip_address: Optional[str]
    user_agent: Optional[str]
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            'event_id': self.event_id,
            'user_id': self.user_id,
            'timestamp': self.timestamp.isoformat(),
            'risk_score': self.risk_score,
            'risk_factors': self.risk_factors,
            'verification_required': self.verification_required,
            'verification_method': self.verification_method.value if self.verification_method else None,
            'verification_success': self.verification_success,
            'ip_address': self.ip_address,
            'user_agent': self.user_agent
        }


class RiskBasedAuth:
    """
    Risk-based authentication system that triggers additional verification
    for suspicious login attempts.
    """
    
    def __init__(self,
                 risk_threshold: float = 0.7,
                 high_risk_threshold: float = 0.85,
                 challenge_duration_minutes: int = 15,
                 max_challenges_per_user: int = 3,
                 audit_log_path: Optional[Path] = None):
        """
        Args:
            risk_threshold: Minimum risk score to trigger verification
            high_risk_threshold: Risk score for high-security verification
            challenge_duration_minutes: How long challenges remain valid
            max_challenges_per_user: Maximum active challenges per user
            audit_log_path: Path to store risk events
        """
        self.risk_threshold = risk_threshold
        self.high_risk_threshold = high_risk_threshold
        self.challenge_duration_minutes = challenge_duration_minutes
        self.max_challenges_per_user = max_challenges_per_user
        self.audit_log_path = audit_log_path
        
        self.active_challenges: Dict[str, VerificationChallenge] = {}
        self.risk_events: List[RiskEvent] = []
        
        # User risk history
        self.user_risk_history: Dict[str, List[float]] = {}
        
        # Load existing events if path provided
        if audit_log_path and audit_log_path.exists():
            self._load_risk_events()
    
    def assess_login_risk(self, user_id: str, current_features: Dict,
                         ip_address: Optional[str] = None,
                         user_agent: Optional[str] = None) -> tuple[float, List[str], Optional[VerificationChallenge]]:
        """
        Assess risk for login attempt and create challenge if needed.
        
        Returns:
            (risk_score, risk_factors, verification_challenge)
        """
        risk_score = 0.0
        risk_factors = []
        
        # Factor 1: Unusual time (25% weight)
        current_hour = datetime.now().hour
        if current_hour < 6 or current_hour > 22:
            risk_score += 0.25
            risk_factors.append("Unusual login time")
        
        # Factor 2: High privilege drift (30% weight)
        privilege_drift = current_features.get('privilege_drift_index', 0)
        if privilege_drift > 1.0:
            risk_score += 0.30
            risk_factors.append("High privilege drift detected")
        elif privilege_drift > 0.5:
            risk_score += 0.15
            risk_factors.append("Elevated privilege drift")
        
        # Factor 3: Resource entropy anomaly (20% weight)
        entropy = current_features.get('resource_entropy', 0)
        if entropy > 2.5:
            risk_score += 0.20
            risk_factors.append("Unusual resource access pattern")
        elif entropy > 2.0:
            risk_score += 0.10
            risk_factors.append("Elevated resource entropy")
        
        # Factor 4: Access frequency deviation (15% weight)
        access_freq = current_features.get('access_frequency', 0)
        if access_freq > 50:
            risk_score += 0.15
            risk_factors.append("Unusually high access frequency")
        
        # Factor 5: User history (10% weight)
        user_history = self.user_risk_history.get(user_id, [])
        if user_history:
            avg_risk = sum(user_history) / len(user_history)
            if avg_risk > 0.5:
                risk_score += 0.10
                risk_factors.append("History of suspicious activity")
        
        # Cap at 1.0
        risk_score = min(risk_score, 1.0)
        
        # Log risk event
        event_id = str(uuid.uuid4())
        verification_required = risk_score >= self.risk_threshold
        verification_method = None
        verification_success = None
        
        if verification_required:
            verification_method = self._determine_verification_method(risk_score)
            challenge = self._create_challenge(user_id, risk_score, verification_method)
        else:
            challenge = None
        
        event = RiskEvent(
            event_id=event_id,
            user_id=user_id,
            timestamp=datetime.now(timezone.utc),
            risk_score=risk_score,
            risk_factors=risk_factors,
            verification_required=verification_required,
            verification_method=verification_method,
            verification_success=verification_success,
            ip_address=ip_address,
            user_agent=user_agent
        )
        
        self._add_risk_event(event)
        
        # Update user risk history
        if user_id not in self.user_risk_history:
            self.user_risk_history[user_id] = []
        self.user_risk_history[user_id].append(risk_score)
        
        # Keep only last 20 entries per user
        if len(self.user_risk_history[user_id]) > 20:
            self.user_risk_history[user_id] = self.user_risk_history[user_id][-20:]
        
        return risk_score, risk_factors, challenge
    
    def _determine_verification_method(self, risk_score: float) -> VerificationMethod:
        """Determine verification method based on risk level."""
        if risk_score >= self.high_risk_threshold:
            return VerificationMethod.ADMIN_APPROVAL
        elif risk_score >= 0.8:
            return VerificationMethod.SMS_CODE
        else:
            return VerificationMethod.EMAIL_CODE
    
    def _create_challenge(self, user_id: str, risk_score: float,
                         method: VerificationMethod) -> VerificationChallenge:
        """Create a verification challenge."""
        # Check user's active challenges
        user_challenges = [c for c in self.active_challenges.values() if c.user_id == user_id and not c.is_completed]
        if len(user_challenges) >= self.max_challenges_per_user:
            # Remove oldest challenge
            oldest = min(user_challenges, key=lambda c: c.created_at)
            del self.active_challenges[oldest.challenge_id]
        
        challenge_id = str(uuid.uuid4())
        created_at = datetime.now(timezone.utc)
        expires_at = created_at.replace(second=created_at.second + (self.challenge_duration_minutes * 60))
        
        # Generate challenge data
        challenge_data = self._generate_challenge_data(method)
        
        challenge = VerificationChallenge(
            challenge_id=challenge_id,
            user_id=user_id,
            risk_score=risk_score,
            method=method,
            created_at=created_at,
            expires_at=expires_at,
            challenge_data=challenge_data
        )
        
        self.active_challenges[challenge_id] = challenge
        logger.info(f"Created verification challenge for {user_id}: {method.value} (risk: {risk_score:.2f})")
        
        return challenge
    
    def _generate_challenge_data(self, method: VerificationMethod) -> Dict:
        """Generate method-specific challenge data."""
        if method == VerificationMethod.EMAIL_CODE:
            return {
                'code': f"{uuid.uuid4().int % 1000000:06d}",
                'sent_to': 'user@example.com'  # Would be actual email
            }
        elif method == VerificationMethod.SMS_CODE:
            return {
                'code': f"{uuid.uuid4().int % 100000:05d}",
                'sent_to': '+1***-***-1234'  # Would be actual phone
            }
        elif method == VerificationMethod.ADMIN_APPROVAL:
            return {
                'approval_id': str(uuid.uuid4()),
                'requires_admin': True,
                'pending_approval': True
            }
        else:
            return {}
    
    def verify_challenge(self, challenge_id: str, response: str) -> bool:
        """Verify a challenge response."""
        challenge = self.active_challenges.get(challenge_id)
        if not challenge:
            return False
        
        # Check if expired
        if datetime.now(timezone.utc) > challenge.expires_at:
            del self.active_challenges[challenge_id]
            return False
        
        # Verify based on method
        is_valid = False
        if challenge.method == VerificationMethod.EMAIL_CODE:
            expected_code = challenge.challenge_data.get('code')
            is_valid = response == expected_code
        elif challenge.method == VerificationMethod.SMS_CODE:
            expected_code = challenge.challenge_data.get('code')
            is_valid = response == expected_code
        elif challenge.method == VerificationMethod.ADMIN_APPROVAL:
            is_valid = response.lower() in ['approved', 'approve', 'yes']
        
        if is_valid:
            challenge.is_completed = True
            challenge.completed_at = datetime.now(timezone.utc)
            
            # Update corresponding risk event
            for event in self.risk_events:
                if (event.user_id == challenge.user_id and 
                    event.timestamp > challenge.created_at and
                    event.verification_success is None):
                    event.verification_success = True
                    break
            
            logger.info(f"Challenge verified for {challenge.user_id}")
        
        return is_valid
    
    def get_active_challenges(self, user_id: Optional[str] = None) -> List[VerificationChallenge]:
        """Get active verification challenges."""
        challenges = list(self.active_challenges.values())
        if user_id:
            challenges = [c for c in challenges if c.user_id == user_id]
        
        # Remove expired challenges
        now = datetime.now(timezone.utc)
        valid_challenges = []
        for challenge in challenges:
            if now <= challenge.expires_at:
                valid_challenges.append(challenge)
            else:
                del self.active_challenges[challenge.challenge_id]
        
        return sorted(valid_challenges, key=lambda c: c.created_at, reverse=True)
    
    def get_risk_events(self, user_id: Optional[str] = None,
                       hours: int = 24, limit: int = 50) -> List[RiskEvent]:
        """Get risk assessment events."""
        events = self.risk_events
        if user_id:
            events = [e for e in events if e.user_id == user_id]
        
        # Filter by time
        cutoff = datetime.now(timezone.utc).timestamp() - (hours * 3600)
        events = [e for e in events if e.timestamp.timestamp() > cutoff]
        
        return sorted(events, key=lambda e: e.timestamp, reverse=True)[:limit]
    
    def get_user_risk_summary(self, user_id: str) -> Dict:
        """Get risk summary for a user."""
        history = self.user_risk_history.get(user_id, [])
        recent_events = self.get_risk_events(user_id, hours=24)
        active_challenges = self.get_active_challenges(user_id)
        
        if not history:
            return {
                'user_id': user_id,
                'avg_risk_score': 0.0,
                'max_risk_score': 0.0,
                'total_events': 0,
                'verification_required_count': 0,
                'active_challenges': len(active_challenges),
                'risk_level': 'Unknown'
            }
        
        avg_risk = sum(history) / len(history)
        max_risk = max(history)
        verification_count = len([e for e in recent_events if e.verification_required])
        
        # Determine risk level
        if avg_risk >= 0.7:
            risk_level = 'High'
        elif avg_risk >= 0.4:
            risk_level = 'Medium'
        else:
            risk_level = 'Low'
        
        return {
            'user_id': user_id,
            'avg_risk_score': avg_risk,
            'max_risk_score': max_risk,
            'total_events': len(history),
            'verification_required_count': verification_count,
            'active_challenges': len(active_challenges),
            'risk_level': risk_level
        }
    
    def _add_risk_event(self, event: RiskEvent) -> None:
        """Add risk event to storage."""
        self.risk_events.append(event)
        
        # Keep only last 1000 events
        if len(self.risk_events) > 1000:
            self.risk_events = self.risk_events[-1000:]
        
        # Append to file
        if self.audit_log_path:
            try:
                with open(self.audit_log_path, 'a') as f:
                    f.write(json.dumps(event.to_dict()) + '\n')
            except Exception as e:
                logger.error(f"Failed to write risk event: {e}")
    
    def _load_risk_events(self) -> None:
        """Load existing risk events from file."""
        if not self.audit_log_path or not self.audit_log_path.exists():
            return
        
        try:
            with open(self.audit_log_path, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        event = RiskEvent(
                            event_id=data['event_id'],
                            user_id=data['user_id'],
                            timestamp=datetime.fromisoformat(data['timestamp']),
                            risk_score=data['risk_score'],
                            risk_factors=data['risk_factors'],
                            verification_required=data['verification_required'],
                            verification_method=VerificationMethod(data['verification_method']) if data['verification_method'] else None,
                            verification_success=data['verification_success'],
                            ip_address=data.get('ip_address'),
                            user_agent=data.get('user_agent')
                        )
                        self.risk_events.append(event)
                    except Exception as e:
                        logger.error(f"Failed to parse risk event: {e}")
            
            logger.info(f"Loaded {len(self.risk_events)} risk events")
        except Exception as e:
            logger.error(f"Failed to load risk events: {e}")
    
    def get_risk_statistics(self, hours: int = 24) -> Dict:
        """Get overall risk statistics."""
        cutoff = datetime.now(timezone.utc).timestamp() - (hours * 3600)
        recent_events = [e for e in self.risk_events if e.timestamp.timestamp() > cutoff]
        
        if not recent_events:
            return {
                'total_events': 0,
                'avg_risk_score': 0.0,
                'high_risk_events': 0,
                'verification_triggered': 0,
                'verification_success_rate': 0.0,
                'period_hours': hours
            }
        
        total_events = len(recent_events)
        avg_risk = sum(e.risk_score for e in recent_events) / total_events
        high_risk = len([e for e in recent_events if e.risk_score >= 0.7])
        verification_triggered = len([e for e in recent_events if e.verification_required])
        
        verification_success = len([e for e in recent_events 
                                  if e.verification_required and e.verification_success is True])
        verification_failed = len([e for e in recent_events 
                                 if e.verification_required and e.verification_success is False])
        
        success_rate = verification_success / (verification_success + verification_failed) if (verification_success + verification_failed) > 0 else 0.0
        
        return {
            'total_events': total_events,
            'avg_risk_score': avg_risk,
            'high_risk_events': high_risk,
            'verification_triggered': verification_triggered,
            'verification_success_rate': success_rate,
            'period_hours': hours
        }
