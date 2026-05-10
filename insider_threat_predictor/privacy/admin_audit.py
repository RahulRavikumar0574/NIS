from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class AdminAuditEvent:
    """Audit event for admin activities."""
    timestamp: datetime
    admin_user: str
    action: str
    target_user: Optional[str]
    details: Dict
    ip_address: Optional[str] = None
    user_agent: Optional[str] = None
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization."""
        return {
            'timestamp': self.timestamp.isoformat(),
            'admin_user': self.admin_user,
            'action': self.action,
            'target_user': self.target_user,
            'details': self.details,
            'ip_address': self.ip_address,
            'user_agent': self.user_agent
        }


class AdminAuditor:
    """
    Logs and tracks admin activities for compliance and security.
    """
    
    def __init__(self, audit_log_path: Optional[Path] = None):
        """
        Args:
            audit_log_path: Path to store audit logs
        """
        self.audit_log_path = audit_log_path or Path("admin_audit.log")
        self.audit_events: List[AdminAuditEvent] = []
        
        # Load existing events if file exists
        if self.audit_log_path.exists():
            self._load_audit_log()
    
    def log_identity_view(self, admin_user: str, target_user: str, 
                         user_hash: str, ip_address: Optional[str] = None) -> None:
        """Log when admin views a user's real identity."""
        event = AdminAuditEvent(
            timestamp=datetime.now(timezone.utc),
            admin_user=admin_user,
            action="VIEW_IDENTITY",
            target_user=target_user,
            details={
                'user_hash': user_hash,
                'reason': 'Admin accessed user identity'
            },
            ip_address=ip_address
        )
        self._add_event(event)
        logger.info(f"Admin {admin_user} viewed identity of {target_user} (hash: {user_hash})")
    
    def log_search(self, admin_user: str, search_query: str, 
                  results_count: int, ip_address: Optional[str] = None) -> None:
        """Log user search activity."""
        event = AdminAuditEvent(
            timestamp=datetime.now(timezone.utc),
            admin_user=admin_user,
            action="SEARCH_USERS",
            target_user=None,
            details={
                'search_query': search_query,
                'results_count': results_count
            },
            ip_address=ip_address
        )
        self._add_event(event)
        logger.info(f"Admin {admin_user} searched for: '{search_query}' ({results_count} results)")
    
    def login(self, admin_user: str, ip_address: Optional[str] = None) -> None:
        """Log admin login."""
        event = AdminAuditEvent(
            timestamp=datetime.now(timezone.utc),
            admin_user=admin_user,
            action="LOGIN",
            target_user=None,
            details={'success': True},
            ip_address=ip_address
        )
        self._add_event(event)
        logger.info(f"Admin {admin_user} logged in")
    
    def logout(self, admin_user: str, ip_address: Optional[str] = None) -> None:
        """Log admin logout."""
        event = AdminAuditEvent(
            timestamp=datetime.now(timezone.utc),
            admin_user=admin_user,
            action="LOGOUT",
            target_user=None,
            details={},
            ip_address=ip_address
        )
        self._add_event(event)
        logger.info(f"Admin {admin_user} logged out")
    
    def log_manual_mapping(self, admin_user: str, user_hash: str, 
                          real_user: str, ip_address: Optional[str] = None) -> None:
        """Log manual identity mapping creation."""
        event = AdminAuditEvent(
            timestamp=datetime.now(timezone.utc),
            admin_user=admin_user,
            action="CREATE_MAPPING",
            target_user=real_user,
            details={
                'user_hash': user_hash,
                'mapping_type': 'manual'
            },
            ip_address=ip_address
        )
        self._add_event(event)
        logger.info(f"Admin {admin_user} created mapping: {user_hash} -> {real_user}")
    
    def log_masquerading_investigation(self, admin_user: str, target_user: str,
                                    alert_id: str, action_taken: str,
                                    ip_address: Optional[str] = None) -> None:
        """Log masquerading investigation activities."""
        event = AdminAuditEvent(
            timestamp=datetime.now(timezone.utc),
            admin_user=admin_user,
            action="MASQUERADE_INVESTIGATION",
            target_user=target_user,
            details={
                'alert_id': alert_id,
                'action_taken': action_taken
            },
            ip_address=ip_address
        )
        self._add_event(event)
        logger.info(f"Admin {admin_user} investigated masquerading for {target_user}: {action_taken}")
    
    def get_admin_activity(self, admin_user: Optional[str] = None,
                          limit: int = 50) -> List[AdminAuditEvent]:
        """Get admin activity log."""
        events = self.audit_events
        if admin_user:
            events = [e for e in events if e.admin_user == admin_user]
        return sorted(events, key=lambda e: e.timestamp, reverse=True)[:limit]
    
    def get_identity_views(self, target_user: Optional[str] = None,
                          hours: int = 24) -> List[AdminAuditEvent]:
        """Get identity view events."""
        cutoff = datetime.now(timezone.utc).timestamp() - (hours * 3600)
        events = [e for e in self.audit_events 
                 if e.action == "VIEW_IDENTITY" and e.timestamp.timestamp() > cutoff]
        if target_user:
            events = [e for e in events if e.target_user == target_user]
        return sorted(events, key=lambda e: e.timestamp, reverse=True)
    
    def get_search_history(self, admin_user: Optional[str] = None,
                          limit: int = 20) -> List[AdminAuditEvent]:
        """Get search history."""
        events = [e for e in self.audit_events if e.action == "SEARCH_USERS"]
        if admin_user:
            events = [e for e in events if e.admin_user == admin_user]
        return sorted(events, key=lambda e: e.timestamp, reverse=True)[:limit]
    
    def _add_event(self, event: AdminAuditEvent) -> None:
        """Add event to memory and optionally to file."""
        self.audit_events.append(event)
        
        # Keep only last 1000 events in memory
        if len(self.audit_events) > 1000:
            self.audit_events = self.audit_events[-1000:]
        
        # Append to file
        try:
            with open(self.audit_log_path, 'a') as f:
                f.write(json.dumps(event.to_dict()) + '\n')
        except Exception as e:
            logger.error(f"Failed to write audit log: {e}")
    
    def _load_audit_log(self) -> None:
        """Load existing audit log from file."""
        try:
            with open(self.audit_log_path, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        event = AdminAuditEvent(
                            timestamp=datetime.fromisoformat(data['timestamp']),
                            admin_user=data['admin_user'],
                            action=data['action'],
                            target_user=data.get('target_user'),
                            details=data['details'],
                            ip_address=data.get('ip_address'),
                            user_agent=data.get('user_agent')
                        )
                        self.audit_events.append(event)
                    except Exception as e:
                        logger.error(f"Failed to parse audit line: {e}")
            
            logger.info(f"Loaded {len(self.audit_events)} audit events")
        except Exception as e:
            logger.error(f"Failed to load audit log: {e}")
    
    def get_audit_summary(self, hours: int = 24) -> Dict:
        """Get summary of admin activities."""
        cutoff = datetime.now(timezone.utc).timestamp() - (hours * 3600)
        recent_events = [e for e in self.audit_events if e.timestamp.timestamp() > cutoff]
        
        summary = {
            'total_events': len(recent_events),
            'unique_admins': len(set(e.admin_user for e in recent_events)),
            'identity_views': len([e for e in recent_events if e.action == "VIEW_IDENTITY"]),
            'searches': len([e for e in recent_events if e.action == "SEARCH_USERS"]),
            'logins': len([e for e in recent_events if e.action == "LOGIN"]),
            'investigations': len([e for e in recent_events if e.action == "MASQUERADE_INVESTIGATION"]),
            'period_hours': hours
        }
        
        return summary
