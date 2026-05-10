from __future__ import annotations

import sys
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

try:
    from streamlit_autorefresh import st_autorefresh
except Exception:  # pragma: no cover
    st_autorefresh = None

from insider_threat_predictor.config.settings import (
    LOG_FILE_PATH,
    LOG_POLL_INTERVAL_SECONDS,
    MAX_EVENT_QUEUE_SIZE,
    DEFAULT_USERS,
)
from insider_threat_predictor.data_stream.log_listener import LogListener
from insider_threat_predictor.feature_engine.feature_engine import FeatureEngine, UserFeatures
from insider_threat_predictor.models.model_manager_fixed import FixedModelManager
from insider_threat_predictor.privacy.fernet_ids import FernetIdCipher
from insider_threat_predictor.privacy.security_utils import verify_password

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s - %(message)s")
logger = logging.getLogger(__name__)


RISK_HIGH = 0.7
RISK_MED = 0.3
BASELINE_MIN_SAMPLES = 50


def _apply_ui_theme() -> None:
    st.markdown(
        """
<style>
  .block-container { padding-top: 1.5rem; }
  .stMetric { background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.08); padding: 10px; border-radius: 10px; }
</style>
""",
        unsafe_allow_html=True,
    )


def _init_state() -> None:
    if "listener" not in st.session_state:
        st.session_state.listener = LogListener(
            log_path=LOG_FILE_PATH,
            poll_interval=LOG_POLL_INTERVAL_SECONDS,
            from_start=True,
            max_queue_size=MAX_EVENT_QUEUE_SIZE,
        )
        st.session_state.listener.start()

    if "feature_engine" not in st.session_state:
        st.session_state.feature_engine = FeatureEngine(window_seconds=600)

    if "model_manager" not in st.session_state:
        st.session_state.model_manager = FixedModelManager(
            contamination=0.05,
            anomaly_threshold=RISK_HIGH,
            min_baseline_samples=BASELINE_MIN_SAMPLES,
        )
        st.session_state.models_trained = False

    if "baseline_features" not in st.session_state:
        st.session_state.baseline_features: List[UserFeatures] = []

    if "processed_event_count" not in st.session_state:
        st.session_state.processed_event_count = 0

    if "latest_scores" not in st.session_state:
        # user_id -> (risk_score, is_anomaly, reason)
        st.session_state.latest_scores: Dict[str, Tuple[float, bool, str]] = {}

    if "latest_features" not in st.session_state:
        st.session_state.latest_features: Dict[str, UserFeatures] = {}

    if "id_cipher" not in st.session_state:
        st.session_state.id_cipher = FernetIdCipher.from_env()

    if "encrypted_ids" not in st.session_state:
        # real_user_id -> encrypted_token
        st.session_state.encrypted_ids: Dict[str, str] = {}


def _validate_features(features: UserFeatures) -> bool:
    MAX_ACCESS_FREQUENCY = 5_000
    MAX_RESOURCE_DIVERSITY = 1_000

    if features.access_frequency < 0 or features.access_frequency > MAX_ACCESS_FREQUENCY:
        return False
    if features.resource_diversity < 0 or features.resource_diversity > MAX_RESOURCE_DIVERSITY:
        return False
    if features.resource_entropy < 0.0:
        return False
    return True


def _reason_from_features(features: UserFeatures) -> str:
    parts: List[str] = []
    if features.privilege_drift_index > 1.0:
        parts.append("privilege drift")
    if features.resource_entropy > 2.0:
        parts.append("high entropy")
    if features.resource_diversity > 10:
        parts.append("many resources")
    if features.access_frequency > 20:
        parts.append("high frequency")
    return ", ".join(parts) if parts else "within baseline"


def _risk_level(score: float) -> str:
    if score >= RISK_HIGH:
        return "HIGH"
    if score >= RISK_MED:
        return "MEDIUM"
    return "LOW"


def _process_new_events() -> None:
    listener: LogListener = st.session_state.listener
    feature_engine: FeatureEngine = st.session_state.feature_engine
    model_manager: FixedModelManager = st.session_state.model_manager

    events = list(listener.events)
    start_idx = int(st.session_state.processed_event_count)
    if start_idx >= len(events):
        return

    for event in events[start_idx:]:
        features = feature_engine.ingest_event(event)
        if not _validate_features(features):
            continue

        st.session_state.latest_features[features.user_id] = features

        if not st.session_state.models_trained:
            st.session_state.baseline_features.append(features)
            if len(st.session_state.baseline_features) >= BASELINE_MIN_SAMPLES:
                try:
                    model_manager.fit(st.session_state.baseline_features)
                    st.session_state.models_trained = True
                except Exception as exc:
                    logger.exception("Failed to train models: %s", exc)
        else:
            try:
                # Dashboard uses ONLY the selected/best model
                score, is_anomaly = model_manager.score_best(features)
            except Exception as exc:
                logger.exception("Failed to score: %s", exc)
                continue

            reason = _reason_from_features(features)
            st.session_state.latest_scores[features.user_id] = (float(score), bool(is_anomaly), reason)

            # keep encrypted ID stable per user
            enc_map: Dict[str, str] = st.session_state.encrypted_ids
            if features.user_id not in enc_map:
                enc_map[features.user_id] = st.session_state.id_cipher.encrypt_user_id(features.user_id)

    st.session_state.processed_event_count = len(events)


def _require_login() -> bool:
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False
        st.session_state.user_role = None
        st.session_state.username = None

    if st.session_state.authenticated:
        return True

    st.title("Insider Threat Monitor")
    st.caption("Login required for demo roles (admin / analyst).")
    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submit = st.form_submit_button("Login")

        if submit:
            user_list = DEFAULT_USERS.split(",")
            for user_entry in user_list:
                try:
                    u, h, r = user_entry.split(":")
                except ValueError:
                    continue
                if u == username and verify_password(password, h):
                    st.session_state.authenticated = True
                    st.session_state.user_role = r
                    st.session_state.username = u
                    st.rerun()
            st.error("Invalid username or password")
    return False


def _page_dashboard() -> None:
    st.subheader("Dashboard")

    if st_autorefresh is not None:
        st_autorefresh(interval=int(LOG_POLL_INTERVAL_SECONDS * 1000), key="refresh-dashboard")
    _process_new_events()

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.metric("Events processed", int(st.session_state.processed_event_count))
    with col_b:
        st.metric("Users", int(len(st.session_state.latest_scores)))
    with col_c:
        st.metric("Best model", st.session_state.model_manager.get_selected_model() if st.session_state.models_trained else "Training…")

    if not st.session_state.models_trained:
        collected = len(st.session_state.baseline_features)
        st.info(f"Collecting baseline for training ({collected}/{BASELINE_MIN_SAMPLES})…")
        return

    rows = []
    for user_id, (score, is_anomaly, reason) in st.session_state.latest_scores.items():
        level = _risk_level(score)
        rows.append(
            {
                "user_id": user_id,
                "risk_score": round(float(score), 4),
                "level": level,
                "status": "ALERT" if is_anomaly else "OK",
                "reason": reason,
            }
        )

    if not rows:
        st.info("No scored users yet. Waiting for new events…")
        return

    df = pd.DataFrame(rows).sort_values("risk_score", ascending=False)

    def style_rows(row: pd.Series) -> List[str]:
        color = ""
        if row["level"] == "HIGH":
            color = "background-color: rgba(239, 68, 68, 0.22);"
        elif row["level"] == "MEDIUM":
            color = "background-color: rgba(245, 158, 11, 0.18);"
        elif row["level"] == "LOW":
            color = "background-color: rgba(34, 197, 94, 0.14);"
        return [color] * len(row)

    st.dataframe(df.style.apply(style_rows, axis=1), use_container_width=True, hide_index=True)


def _page_model_comparison() -> None:
    st.subheader("Model Comparison")
    if st_autorefresh is not None:
        st_autorefresh(interval=int(LOG_POLL_INTERVAL_SECONDS * 1000), key="refresh-comparison")
    _process_new_events()

    if not st.session_state.models_trained:
        collected = len(st.session_state.baseline_features)
        st.info(f"Collecting baseline for training ({collected}/{BASELINE_MIN_SAMPLES})…")
        return

    mm: FixedModelManager = st.session_state.model_manager
    perf = mm.get_model_performance()
    selected = mm.get_selected_model()

    rows = []
    for model_name, metrics in perf.items():
        rows.append(
            {
                "model_name": model_name,
                "avg_score": round(float(metrics.get("mean_normalized", 0.0)), 4),
                "variance": round(float(metrics.get("variance", 0.0)), 6),
                "stability": round(float(metrics.get("stability", 0.0)), 6),
                "selected": model_name == selected,
            }
        )

    df = pd.DataFrame(rows).sort_values("variance", ascending=False)
    st.dataframe(df, use_container_width=True, hide_index=True)

    best = perf.get(selected, {})
    st.markdown(
        f"**Why this model is chosen**: `{selected}` has the highest value of "
        f"`variance × stability` (combined score = {best.get('combined_score', 0.0):.6f})."
    )


def _page_admin_panel() -> None:
    st.subheader("Admin Panel")
    if st_autorefresh is not None:
        st_autorefresh(interval=int(LOG_POLL_INTERVAL_SECONDS * 1000), key="refresh-admin")
    _process_new_events()

    role = st.session_state.user_role
    is_admin = role == "admin"

    rows = []
    for user_id, (score, _is_anomaly, _reason) in st.session_state.latest_scores.items():
        token = st.session_state.encrypted_ids.get(user_id) or st.session_state.id_cipher.encrypt_user_id(user_id)
        rows.append(
            {
                "encrypted_user_id": token,
                "real_user_id": user_id if is_admin else None,
                "risk_score": round(float(score), 4),
            }
        )

    if not rows:
        st.info("No scored users yet.")
        return

    df = pd.DataFrame(rows).sort_values("risk_score", ascending=False)
    if not is_admin:
        df = df.drop(columns=["real_user_id"])
        st.caption("Role: analyst (encrypted IDs only)")
        st.dataframe(df, use_container_width=True, hide_index=True)
        return

    st.caption("Role: admin (can decrypt and view real IDs)")
    st.dataframe(df, use_container_width=True, hide_index=True)

    with st.expander("Decrypt an encrypted user ID"):
        token = st.text_input("Paste encrypted_user_id")
        if st.button("Decrypt"):
            try:
                real = st.session_state.id_cipher.decrypt_user_id(token.strip())
            except Exception as exc:
                st.error(str(exc))
            else:
                st.success(real)


def main() -> None:
    st.set_page_config(page_title="Insider Threat Demo", layout="wide")
    _apply_ui_theme()
    _init_state()

    if not _require_login():
        return

    st.sidebar.markdown(f"**User:** {st.session_state.username}")
    st.sidebar.markdown(f"**Role:** {st.session_state.user_role}")
    if st.sidebar.button("Logout"):
        st.session_state.authenticated = False
        st.session_state.user_role = None
        st.session_state.username = None
        st.rerun()

    page = st.sidebar.radio("Pages", ["Dashboard", "Model Comparison", "Admin Panel"], index=0)

    st.title("Real-Time Insider Threat Monitor")
    st.caption(f"Streaming from `{LOG_FILE_PATH}`")

    if page == "Dashboard":
        _page_dashboard()
    elif page == "Model Comparison":
        _page_model_comparison()
    else:
        _page_admin_panel()


if __name__ == "__main__":
    main()

