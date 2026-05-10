from __future__ import annotations

from pathlib import Path
import os

#
# Global configuration for the Insider Threat Predictor project.
#

# Package root (one level up from this file: config/ -> insider_threat_predictor/)
PACKAGE_ROOT: Path = Path(__file__).resolve().parents[1]

# Project root (one level up from the package: NIS_Project/)
PROJECT_ROOT: Path = PACKAGE_ROOT.parents[0]

# Path to the system log file that will be tailed in real time.
# By default we expect it at the project root:
#   D:\\Projects\\NIS_Project\\system.log
# This can be adjusted as needed or overridden via environment variables
# in later phases.
LOG_FILE_PATH: Path = PROJECT_ROOT / "system.log"

# Polling interval (in seconds) used by the log listener when checking
# for new lines at the end of the log file.
LOG_POLL_INTERVAL_SECONDS: float = 1.0

# Maximum number of most-recent events kept in memory.
MAX_EVENT_QUEUE_SIZE: int = 10_000

# Optional admin password for the dashboard. When set, access to the
# Streamlit UI requires this password. When unset, the dashboard is open
# (suitable for local development/demo use).
DASHBOARD_ADMIN_PASSWORD: str | None = os.getenv("INSIDER_ADMIN_PASSWORD")

REPORT_SIGNING_PRIVATE_KEY_PATH: Path | None = (
    Path(os.environ["INSIDER_RSA_PRIVATE_KEY_PATH"]).expanduser()
    if os.getenv("INSIDER_RSA_PRIVATE_KEY_PATH")
    else None
)

REPORT_SIGNING_PUBLIC_KEY_PATH: Path | None = (
    Path(os.environ["INSIDER_RSA_PUBLIC_KEY_PATH"]).expanduser()
    if os.getenv("INSIDER_RSA_PUBLIC_KEY_PATH")
    else None
)

ENABLE_SIGNED_REPORT_EXPORTS: bool = (
    os.getenv("INSIDER_ENABLE_SIGNED_EXPORTS", "true").strip().lower() in {"1", "true", "yes", "y"}
)

# HMAC secret key for log authentication.
INSIDER_HMAC_KEY: str = os.getenv("INSIDER_HMAC_KEY", "super-secret-hmac-key")

# Flag to enforce HMAC verification on ingestion.
ENFORCE_HMAC_VERIFICATION: bool = (
    os.getenv("INSIDER_ENFORCE_HMAC", "false").strip().lower() in {"1", "true", "yes", "y"}
)

# Public Key Cryptography (RSA) settings
RSA_KEY_DIR: Path = PROJECT_ROOT / "keys"
RSA_PRIVATE_KEY_PATH: Path = RSA_KEY_DIR / "log_private.pem"
RSA_PUBLIC_KEY_PATH: Path = RSA_KEY_DIR / "log_public.pem"

# Flag to enable/disable log payload encryption
ENCRYPT_LOG_PAYLOADS: bool = (
    os.getenv("INSIDER_ENCRYPT_LOGS", "false").strip().lower() in {"1", "true", "yes", "y"}
)

# User authentication settings
# format: username:hashed_password:role
# Default admin: password123
# Default analyst: analyst123
DEFAULT_USERS: str = os.getenv(
    "INSIDER_USERS", 
    "admin:$2b$12$AkLvRjpZovUsxjTw7J.3d.e7hYQ3Iyg/aKDWGcVBJDPLPX6ijdlre:admin,"
    "analyst:$2b$12$WSUNFvhvmm7JZFZ2rMra0uxI6NN.HUyXw1ThMyQs01pFYyl5yDzNq:analyst"
)

# API Security Settings
API_HOST: str = os.getenv("INSIDER_API_HOST", "127.0.0.1")
API_PORT: int = int(os.getenv("INSIDER_API_PORT", "5000"))
API_TOKEN: str = os.getenv("INSIDER_API_TOKEN", "secure-api-token-123")
USE_API_LAYER: bool = os.getenv("INSIDER_USE_API", "true").lower() in ("true", "1", "yes")

# Privacy Enhancement Settings
ANONYMIZE_USER_IDS: bool = os.getenv("INSIDER_ANONYMIZE_USERS", "true").lower() in ("true", "1", "yes")

# Root directory of the CERT insider threat dataset.
# Set via CERT_DATASET_ROOT environment variable, or place the dataset under
#   <project root>/data/CERT
CERT_DATASET_ROOT: Path = Path(
    os.getenv("CERT_DATASET_ROOT", PROJECT_ROOT / "data" / "CERT")
)

