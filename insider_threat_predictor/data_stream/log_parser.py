from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Optional

from insider_threat_predictor.privacy.security_utils import (
    hash_user_id, 
    decrypt_payload, 
    generate_rsa_keys
)
from insider_threat_predictor.config import settings

logger = logging.getLogger(__name__)


@dataclass
class LogEvent:
    """
    Structured representation of a single log line.

    Attributes:
        timestamp: Datetime when the event occurred.
        user_id: Original user identifier from the source log.
        user_hash: Privacy-preserving hashed identifier used by all downstream
                   components (feature engine, risk engine, dashboard).
        action_type: High-level action type (e.g., LOGIN, READ, WRITE).
        resource: Target resource (e.g., file path, database object).
        privilege_level: Optional privilege / role at time of access.
        raw: Original raw log line for traceability and integrity checks.
        integrity_hash: Optional hash-chain value set by the LogListener.
        previous_hash: Optional previous hash-chain value.
        signature: Optional digital signature.
        hmac: Optional keyed hash message authentication code.
    """

    timestamp: datetime
    user_id: str
    user_hash: str
    action_type: str
    resource: str
    privilege_level: Optional[str] = None
    raw: str = ""
    integrity_hash: Optional[str] = None
    previous_hash: Optional[str] = None
    hmac: Optional[str] = None
    signature: Optional[str] = None
    real_user_id: str = ""


class LogParser:
    """
    Parses raw log lines into structured LogEvent instances.

    The parser is intentionally flexible and supports multiple formats:

    1. JSON lines with at least:
       {
         "timestamp": "...",
         "user_id": "...",
         "action_type": "...",
         "resource": "...",
         "privilege_level": "..."  # optional
       }

    2. Delimited text lines (pipe '|' or comma ','):
       timestamp | user_id | action_type | resource | privilege_level
       timestamp , user_id , action_type , resource , privilege_level

    The privilege_level field is optional in both cases.
    Malformed lines are logged and safely skipped.
    """

    def __init__(self, time_format: str = "%Y-%m-%dT%H:%M:%S%z") -> None:
        """
        Args:
            time_format: Fallback datetime format when ISO-8601 parsing fails.
        """
        self.time_format = time_format
        
        # Phase 3: Ensure keys exist and handle potential encryption
        if settings.ENCRYPT_LOG_PAYLOADS:
            if not settings.RSA_PRIVATE_KEY_PATH.exists() or not settings.RSA_PUBLIC_KEY_PATH.exists():
                logger.info("Generating new RSA keys for log encryption...")
                generate_rsa_keys(str(settings.RSA_PRIVATE_KEY_PATH), str(settings.RSA_PUBLIC_KEY_PATH))

    def parse_line(self, line: str) -> Optional[LogEvent]:
        """
        Parse a single raw log line.

        Returns:
            LogEvent if parsing succeeds, otherwise None.
        """
        # Trim whitespace and strip a potential UTF BOM if present.
        line = line.strip().lstrip("\ufeff")
        if not line:
            return None

        # Phase 3: Decrypt if line is encrypted (Base64 check or settings)
        if settings.ENCRYPT_LOG_PAYLOADS:
            try:
                # If it looks like JSON, it might not be encrypted yet (transition)
                # If it's not JSON, try to decrypt it.
                json.loads(line)
            except json.JSONDecodeError:
                try:
                    line = decrypt_payload(line, str(settings.RSA_PRIVATE_KEY_PATH))
                except Exception as e:
                    logger.warning(f"Failed to decrypt log line: {e}")
                    # If decryption fails, we continue with original line (might be plaintext)

        # First attempt: JSON log line
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            data = None

        if isinstance(data, dict):
            event = self._from_mapping(data, raw=line)
            if event is not None:
                return event

        # Second attempt: delimited text (pipe or comma)
        for delimiter in ("|", ","):
            parts = [p.strip() for p in line.split(delimiter)]
            if len(parts) >= 4:
                ts_str, user_id, action_type, resource, *rest = parts
                privilege = rest[0] if rest else None
                try:
                    ts = self._parse_timestamp(ts_str)
                except ValueError:
                    logger.warning(
                        "Failed to parse timestamp '%s' in line: %s", ts_str, line
                    )
                    return None

                return LogEvent(
                    timestamp=ts,
                    user_id=user_id,
                    user_hash=hash_user_id(user_id),
                    real_user_id=user_id,
                    action_type=action_type,
                    resource=resource,
                    privilege_level=privilege,
                    raw=line,
                )

        logger.warning("Unrecognized log format, skipping line: %s", line)
        return None

    def _from_mapping(self, data: Dict[str, Any], raw: str) -> Optional[LogEvent]:
        """
        Build a LogEvent from a mapping (e.g. parsed JSON).
        """
        try:
            ts = self._parse_timestamp(str(data["timestamp"]))
            user_id = str(data["user_id"])
            
            # Phase 7: Privacy Enhancement - Anonymization
            user_hash = data.get("user_hash") or hash_user_id(user_id)
            if settings.ANONYMIZE_USER_IDS:
                # Replace real ID with hash for privacy
                display_user_id = user_hash[:12] + "..."
            else:
                display_user_id = user_id

            action_type = str(data["action_type"])
            resource = str(data["resource"])
            privilege = data.get("privilege_level")
            if privilege is not None:
                privilege = str(privilege)
        except (KeyError, TypeError, ValueError) as exc:
            logger.warning("Malformed JSON log line skipped: %s (%s)", raw, exc)
            return None

        return LogEvent(
            timestamp=ts,
            user_id=display_user_id,
            user_hash=user_hash,
            real_user_id=user_id,
            action_type=action_type,
            resource=resource,
            privilege_level=privilege,
            raw=raw,
            hmac=data.get("hmac"),
            signature=data.get("signature")
        )

    def _parse_timestamp(self, value: str) -> datetime:
        """
        Parse a timestamp string into a datetime.

        Tries ISO-8601 first (including 'Z' UTC suffix), then falls back
        to the configured time_format.
        """
        # ISO-8601, including trailing 'Z' for UTC
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            pass

        # Explicit configured format
        return datetime.strptime(value, self.time_format)

