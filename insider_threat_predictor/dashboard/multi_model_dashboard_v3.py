from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import base64
import json
import logging
import hashlib
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
from collections import defaultdict

import numpy as np
import pandas as pd
import streamlit as st

from insider_threat_predictor.config.settings import (
    LOG_FILE_PATH,
    LOG_POLL_INTERVAL_SECONDS,
    MAX_EVENT_QUEUE_SIZE,
    DASHBOARD_ADMIN_PASSWORD,
    ENABLE_SIGNED_REPORT_EXPORTS,
    REPORT_SIGNING_PRIVATE_KEY_PATH,
    REPORT_SIGNING_PUBLIC_KEY_PATH,
    DEFAULT_USERS,
)
from insider_threat_predictor.privacy.security_utils import verify_password
from insider_threat_predictor.data_stream.log_listener import LogListener
from insider_threat_predictor.feature_engine.feature_engine import (
    FeatureEngine,
    UserFeatures,
)
from insider_threat_predictor.models.model_manager import ModelManager, EnsembleResult
from insider_threat_predictor.models.evaluation_metrics import EvaluationEngine
from insider_threat_predictor.models.risk_engine import RiskEngine, RiskScore
from insider_threat_predictor.models.behavioral_profiler import BehavioralProfiler, MasqueradingAlert
from insider_threat_predictor.privacy.admin_audit import AdminAuditor
from insider_threat_predictor.security.risk_auth import RiskBasedAuth, VerificationMethod

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

BASELINE_MIN_SAMPLES = 100
MAX_DISPLAY_USERS = 10


def _hash_user_id(user_id: str) -> str:
    """Hash user ID for privacy (analyst view)."""
    return hashlib.sha256(user_id.encode()).hexdigest()[:8]


def _get_display_user_id(user_id: str, is_admin: bool, identity_map: Dict[str, str]) -> str:
    """Get user ID for display based on role."""
    if is_admin:
        return identity_map.get(user_id, user_id)
    return _hash_user_id(user_id)


def _apply_ui_theme() -> None:
    st.markdown(
        """
<style>
  .block-container { padding-top: 1rem; }
  .stMetric { background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.08); padding: 8px; border-radius: 8px; }
  .section-card { background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.08); padding: 12px; border-radius: 10px; margin: 8px 0; }
  .user-table { font-size: 14px; }
  .high-risk { color: #ef4444; font-weight: bold; }
  .medium-risk { color: #f59e0b; font-weight: bold; }
  .low-risk { color: #22c55e; font-weight: bold; }
  .masquerade-alert { background: rgba(239, 68, 68, 0.2); border-left: 4px solid #ef4444; padding: 12px; border-radius: 6px; margin: 8px 0; }
  .verification-challenge { background: rgba(245, 158, 11, 0.2); border-left: 4px solid #f59e0b; padding: 12px; border-radius: 6px; margin: 8px 0; }
  .admin-audit { background: rgba(59, 130, 246, 0.2); border-left: 4px solid #3b82f6; padding: 12px; border-radius: 6px; margin: 8px 0; }
</style>
""",
        unsafe_allow_html=True,
    )


def _init_state() -> None:
    """Initialize Streamlit session_state objects."""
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
        st.session_state.model_manager = ModelManager(
            contamination=0.05,
            anomaly_threshold=0.7,
            enable_models=[
                'isolation_forest',
                'one_class_svm',
                'local_outlier_factor',
                'elliptic_envelope',
            ]
        )
        st.session_state.models_trained = False

    if "evaluation_engine" not in st.session_state:
        st.session_state.evaluation_engine = EvaluationEngine()

    if "risk_engine" not in st.session_state:
        st.session_state.risk_engine = RiskEngine(
            contamination=0.05,
            risk_threshold=0.7,
        )
        st.session_state.risk_trained = False

    # NEW: Behavioral profiler for masquerading detection
    if "behavioral_profiler" not in st.session_state:
        st.session_state.behavioral_profiler = BehavioralProfiler(
            profile_store_path=Path("behavioral_profiles.json"),
            min_samples_for_profile=20,
            deviation_threshold=2.0,
            masquerade_threshold=0.7
        )

    # NEW: Admin auditor for logging admin activities
    if "admin_auditor" not in st.session_state:
        st.session_state.admin_auditor = AdminAuditor(
            audit_log_path=Path("admin_audit.log")
        )

    # NEW: Risk-based authentication
    if "risk_auth" not in st.session_state:
        st.session_state.risk_auth = RiskBasedAuth(
            risk_threshold=0.7,
            high_risk_threshold=0.85,
            audit_log_path=Path("risk_auth.log")
        )

    if "baseline_features" not in st.session_state:
        st.session_state.baseline_features: List[UserFeatures] = []

    if "history" not in st.session_state:
        st.session_state.history: Dict[str, List[UserFeatures]] = {}

    if "latest_ensemble_results" not in st.session_state:
        st.session_state.latest_ensemble_results: Dict[str, EnsembleResult] = {}

    if "latest_risks" not in st.session_state:
        st.session_state.latest_risks: Dict[str, RiskScore] = {}

    if "processed_event_count" not in st.session_state:
        st.session_state.processed_event_count = 0

    if "user_identity_map" not in st.session_state:
        st.session_state.user_identity_map: Dict[str, str] = {}

    if "is_admin" not in st.session_state:
        st.session_state.is_admin = False

    # NEW: Masquerading alerts storage
    if "masquerading_alerts" not in st.session_state:
        st.session_state.masquerading_alerts: List[MasqueradingAlert] = []


def _process_new_events() -> None:
    """Consume new events and update features and risk scores."""
    listener = st.session_state.listener
    feature_engine = st.session_state.feature_engine
    model_manager = st.session_state.model_manager
    risk_engine = st.session_state.risk_engine
    evaluation_engine = st.session_state.evaluation_engine
    behavioral_profiler = st.session_state.behavioral_profiler

    events = list(listener.events)
    start_idx = st.session_state.processed_event_count

    if start_idx >= len(events):
        return

    for event in events[start_idx:]:
        # Build identity map for admin view
        if event.user_id:
            st.session_state.user_identity_map.setdefault(event.user_hash, event.user_id)

        features = feature_engine.ingest_event(event)

        # Track per-user feature history
        history = st.session_state.history
        history.setdefault(features.user_id, []).append(features)

        # NEW: Check for masquerading
        masquerading_alert = behavioral_profiler.add_features(features)
        if masquerading_alert:
            st.session_state.masquerading_alerts.append(masquerading_alert)
            # Keep only last 20 alerts
            if len(st.session_state.masquerading_alerts) > 20:
                st.session_state.masquerading_alerts = st.session_state.masquerading_alerts[-20]

        # Train models if not trained yet
        if not st.session_state.models_trained:
            st.session_state.baseline_features.append(features)
            if len(st.session_state.baseline_features) >= BASELINE_MIN_SAMPLES:
                try:
                    model_manager.fit(st.session_state.baseline_features)
                    risk_engine.fit(st.session_state.baseline_features)
                    st.session_state.models_trained = True
                    st.session_state.risk_trained = True
                    logger.info("Models trained successfully")
                except Exception as exc:
                    logger.exception(f"Failed to train models: {exc}")
        else:
            # Score with both engines
            try:
                ensemble_result = model_manager.score(features)
                st.session_state.latest_ensemble_results[features.user_id] = ensemble_result
                evaluation_engine.add_result(ensemble_result, is_malicious=False)

                risk_score = risk_engine.score(features)
                st.session_state.latest_risks[features.user_id] = risk_score
            except Exception as exc:
                logger.exception(f"Failed to score: {exc}")

    st.session_state.processed_event_count = len(events)


def _build_user_activity_table() -> None:
    """SECTION 1: User Activity Summary (aggregated)."""
    history = st.session_state.history
    listener = st.session_state.listener
    is_admin = st.session_state.is_admin
    identity_map = st.session_state.user_identity_map

    if not history:
        st.info("No user activity available yet.")
        return

    # Aggregate user activity from events
    user_stats = defaultdict(lambda: {'actions': 0, 'resources': set(), 'last_activity': None})

    for event in list(listener.events)[-1000:]:  # Last 1000 events
        user_id = event.user_id or event.user_hash
        user_stats[user_id]['actions'] += 1
        user_stats[user_id]['resources'].add(event.resource)
        if user_stats[user_id]['last_activity'] is None or event.timestamp > user_stats[user_id]['last_activity']:
            user_stats[user_id]['last_activity'] = event.timestamp

    # Build table data
    table_data = []
    for user_id, stats in list(user_stats.items())[:MAX_DISPLAY_USERS]:
        display_id = _get_display_user_id(user_id, is_admin, identity_map)
        table_data.append({
            'User': display_id,
            'Actions': stats['actions'],
            'Unique Resources': len(stats['resources']),
            'Last Activity': stats['last_activity'].strftime('%H:%M:%S') if stats['last_activity'] else 'N/A',
        })

    df = pd.DataFrame(table_data)
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.caption(f"Showing top {len(table_data)} users by activity (last 1000 events)")


def _build_feature_table() -> None:
    """SECTION 2: Feature Table with entropy, diversity, drift."""
    history = st.session_state.history
    is_admin = st.session_state.is_admin
    identity_map = st.session_state.user_identity_map

    if not history:
        st.info("No feature data available yet.")
        return

    # Get latest features per user
    feature_data = []
    for user_id, user_history in list(history.items())[:MAX_DISPLAY_USERS]:
        if not user_history:
            continue
        latest = user_history[-1]
        display_id = _get_display_user_id(user_id, is_admin, identity_map)

        # Determine risk indicators
        entropy_risk = "HIGH" if latest.resource_entropy > 2.0 else "MED" if latest.resource_entropy > 1.5 else "LOW"
        diversity_risk = "HIGH" if latest.resource_diversity > 10 else "MED" if latest.resource_diversity > 6 else "LOW"
        drift_risk = "HIGH" if latest.privilege_drift_index > 1.0 else "MED" if latest.privilege_drift_index > 0.5 else "LOW"

        feature_data.append({
            'User': display_id,
            'Entropy': f"{latest.resource_entropy:.3f} ({entropy_risk})",
            'Resource Diversity': f"{latest.resource_diversity} ({diversity_risk})",
            'Privilege Drift': f"{latest.privilege_drift_index:.3f} ({drift_risk})",
            'Access Freq': latest.access_frequency,
        })

    if not feature_data:
        st.info("No feature data available.")
        return

    df = pd.DataFrame(feature_data)

    # Color code based on risk
    def style_features(row):
        styles = [''] * len(row)
        # Highlight high risk values
        if '(HIGH)' in str(row['Entropy']):
            styles[1] = 'background-color: rgba(239, 68, 68, 0.3);'
        if '(HIGH)' in str(row['Resource Diversity']):
            styles[2] = 'background-color: rgba(239, 68, 68, 0.3);'
        if '(HIGH)' in str(row['Privilege Drift']):
            styles[3] = 'background-color: rgba(239, 68, 68, 0.3);'
        return styles

    styled_df = df.style.apply(style_features, axis=1)
    st.dataframe(styled_df, use_container_width=True, hide_index=True)


def _build_model_comparison_table() -> None:
    """SECTION 3: Model Comparison Table."""
    latest_results = st.session_state.latest_ensemble_results

    if not latest_results:
        st.info("No model results available yet. Waiting for training...")
        return

    # Compute model performance
    model_names = st.session_state.model_manager.get_model_names()
    model_stats = {name: [] for name in model_names}

    for user_id, result in latest_results.items():
        for model_name, score in result.individual_scores.items():
            if model_name in model_stats:
                model_stats[model_name].append(score.normalized_score)

    comparison_data = []
    for model_name, scores in model_stats.items():
        if len(scores) < 2:
            continue

        avg_score = np.mean(scores)
        variance = np.var(scores)
        stability = 1.0 / (1.0 + np.std(scores) / (avg_score + 1e-10)) if avg_score > 0 else 0

        comparison_data.append({
            'Model': model_name.replace('_', ' ').title(),
            'Avg Score': f"{avg_score:.3f}",
            'Variance': f"{variance:.4f}",
            'Stability': f"{stability:.3f}",
            'Combined': variance * stability,
        })

    if not comparison_data:
        st.info("Insufficient data for model comparison.")
        return

    # Sort by combined score
    comparison_data.sort(key=lambda x: x['Combined'], reverse=True)

    # Mark best model
    comparison_data[0]['Selected'] = '✅'
    for item in comparison_data[1:]:
        item['Selected'] = ''

    df = pd.DataFrame(comparison_data)

    # Highlight best
    def highlight_best(row):
        if row['Selected'] == '✅':
            return ['background-color: rgba(34, 197, 94, 0.2)'] * len(row)
        return [''] * len(row)

    styled_df = df.style.apply(highlight_best, axis=1)
    st.dataframe(styled_df, use_container_width=True, hide_index=True)
    st.caption("Best model selected based on highest (variance × stability)")


def _build_final_decision() -> None:
    """SECTION 4: Final Model Decision."""
    latest_results = st.session_state.latest_ensemble_results
    model_manager = st.session_state.model_manager

    if not latest_results or not model_manager.is_trained():
        collected = len(st.session_state.baseline_features)
        st.info(f"⏳ Collecting baseline data... ({collected}/{BASELINE_MIN_SAMPLES} baseline samples)")
        return

    # Get best model
    model_names = model_manager.get_model_names()
    model_scores = {}

    for model_name in model_names:
        scores = [result.individual_scores.get(model_name, type('obj', (object,), {'normalized_score': 0})()).normalized_score
                  for result in latest_results.values() if model_name in result.individual_scores]
        if len(scores) >= 2:
            variance = np.var(scores)
            stability = 1.0 / (1.0 + np.std(scores) / (np.mean(scores) + 1e-10))
            model_scores[model_name] = variance * stability

    if model_scores:
        best_model = max(model_scores, key=model_scores.get)
        best_display = best_model.replace('_', ' ').title()

        st.markdown(f"""
        <div style="
            background: rgba(34, 197, 94, 0.1);
            border: 2px solid #22c55e;
            border-radius: 8px;
            padding: 16px;
            margin: 8px 0;
        ">
            <h4 style="margin: 0 0 8px 0; color: #22c55e;">✅ Selected Model: {best_display}</h4>
            <p style="margin: 0; color: white;">
                <b>Reason:</b> Highest variance and stable anomaly detection.<br>
                <span style="color: rgba(255,255,255,0.7);">Score: {model_scores[best_model]:.4f} (variance × stability)</span>
            </p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.info("Unable to determine best model")


def _get_risk_explanation(features: UserFeatures, score: float) -> str:
    """Generate risk explanation based on features."""
    explanations = []

    if features.resource_entropy > 2.0:
        explanations.append("🔴 High entropy (unusual resource access patterns)")
    elif features.resource_entropy > 1.5:
        explanations.append("🟡 Elevated entropy")

    if features.resource_diversity > 10:
        explanations.append("🔴 High resource diversity (accessing many different resources)")
    elif features.resource_diversity > 6:
        explanations.append("🟡 Elevated resource diversity")

    if features.privilege_drift_index > 1.0:
        explanations.append("🔴 Significant privilege drift (escalating privileges)")
    elif features.privilege_drift_index > 0.5:
        explanations.append("🟡 Moderate privilege drift")

    if features.access_frequency > 20:
        explanations.append("🔴 Very high access frequency")
    elif features.access_frequency > 10:
        explanations.append("🟡 Elevated access frequency")

    if not explanations:
        if score >= 0.7:
            explanations.append("🔴 Model detected anomaly (composite indicators)")
        elif score >= 0.3:
            explanations.append("🟡 Minor behavioral deviation")
        else:
            explanations.append("🟢 Normal behavior")

    return "<br>".join(explanations)


def _build_user_risk_table() -> None:
    """SECTION 5: User Risk Assessment with explanations."""
    latest_results = st.session_state.latest_ensemble_results
    history = st.session_state.history
    is_admin = st.session_state.is_admin
    identity_map = st.session_state.user_identity_map

    if not latest_results:
        st.info("No risk scores available yet.")
        return

    # Determine best model
    model_names = st.session_state.model_manager.get_model_names()
    model_scores = {}

    for model_name in model_names:
        scores = [result.individual_scores.get(model_name, type('obj', (object,), {'normalized_score': 0})()).normalized_score
                  for result in latest_results.values() if model_name in result.individual_scores]
        if len(scores) >= 2:
            variance = np.var(scores)
            stability = 1.0 / (1.0 + np.std(scores) / (np.mean(scores) + 1e-10))
            model_scores[model_name] = variance * stability

    best_model = max(model_scores, key=model_scores.get) if model_scores else None

    # Build risk table
    risk_data = []
    for user_id, result in list(latest_results.items())[:MAX_DISPLAY_USERS]:
        # Get score from best model or ensemble
        if best_model and best_model in result.individual_scores:
            score = result.individual_scores[best_model].normalized_score
            source = best_model.replace('_', ' ').title()
        else:
            score = result.ensemble_score
            source = "Ensemble"

        # Determine risk level
        if score >= 0.7:
            level = "🔴 HIGH"
        elif score >= 0.3:
            level = "🟡 MEDIUM"
        else:
            level = "🟢 LOW"

        # Get features for explanation
        user_history = history.get(user_id, [])
        if user_history:
            features = user_history[-1]
            explanation = _get_risk_explanation(features, score)
        else:
            explanation = "No feature data"

        display_id = _get_display_user_id(user_id, is_admin, identity_map)

        risk_data.append({
            'User': display_id,
            'Risk Score': f"{score:.3f}",
            'Level': level,
            'Model': source,
            'Why?': explanation,
        })

    if not risk_data:
        st.info("No risk data available.")
        return

    # Sort by risk score descending
    risk_data.sort(key=lambda x: float(x['Risk Score']), reverse=True)

    df = pd.DataFrame(risk_data)

    # Style by risk level
    def highlight_risk(row):
        if '🔴 HIGH' in str(row['Level']):
            return ['background-color: rgba(239, 68, 68, 0.2)'] * len(row)
        elif '🟡 MEDIUM' in str(row['Level']):
            return ['background-color: rgba(245, 158, 11, 0.15)'] * len(row)
        else:
            return ['background-color: rgba(34, 197, 94, 0.1)'] * len(row)

    styled_df = df.style.apply(highlight_risk, axis=1)
    st.dataframe(styled_df, use_container_width=True, hide_index=True)

    # Summary metrics
    high_count = sum(1 for r in risk_data if '🔴 HIGH' in r['Level'])
    medium_count = sum(1 for r in risk_data if '🟡 MEDIUM' in r['Level'])
    low_count = sum(1 for r in risk_data if '🟢 LOW' in r['Level'])

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("🔴 High Risk", high_count)
    with col2:
        st.metric("🟡 Medium Risk", medium_count)
    with col3:
        st.metric("🟢 Low Risk", low_count)


def _build_masquerading_alerts() -> None:
    """NEW SECTION: Masquerading Detection Alerts."""
    alerts = st.session_state.masquerading_alerts
    is_admin = st.session_state.is_admin
    identity_map = st.session_state.user_identity_map

    if not alerts:
        st.info("No masquerading alerts detected.")
        return

    st.subheader("🚨 Masquerading Detection")

    for alert in alerts[-5:]:  # Show last 5 alerts
        display_user = _get_display_user_id(alert.user_id, is_admin, identity_map)
        
        st.markdown(f"""
        <div class="masquerade-alert">
            <h5 style="margin: 0 0 8px 0;">🚨 Possible Masquerade Detected</h5>
            <p style="margin: 4px 0;"><b>User:</b> {display_user}</p>
            <p style="margin: 4px 0;"><b>Confidence:</b> {alert.confidence:.2f}</p>
            <p style="margin: 4px 0;"><b>Time:</b> {alert.timestamp.strftime('%Y-%m-%d %H:%M:%S')}</p>
            <p style="margin: 4px 0;"><b>Reasons:</b></p>
            <ul style="margin: 4px 0 4px 20px;">
                {"".join(f"<li>{reason}</li>" for reason in alert.reasons)}
            </ul>
        </div>
        """, unsafe_allow_html=True)

        if is_admin:
            col1, col2, col3 = st.columns([1, 1, 2])
            with col1:
                if st.button(f"Investigate {alert.user_id[:8]}", key=f"inv_{alert.user_id}"):
                    st.session_state.admin_auditor.log_masquerading_investigation(
                        st.session_state.username,
                        alert.user_id,
                        str(alert.timestamp),
                        "Started investigation"
                    )
                    st.success("Investigation logged")
            with col2:
                if st.button(f"View Profile {alert.user_id[:8]}", key=f"prof_{alert.user_id}"):
                    profile = st.session_state.behavioral_profiler.get_profile_summary(alert.user_id)
                    if profile:
                        st.json(profile)


def _build_verification_challenges() -> None:
    """NEW SECTION: Risk-based Authentication Challenges."""
    risk_auth = st.session_state.risk_auth

    if not st.session_state.is_admin:
        return

    st.subheader("🔐 Verification Challenges")

    active_challenges = risk_auth.get_active_challenges()
    
    if not active_challenges:
        st.info("No active verification challenges.")
        return

    for challenge in active_challenges:
        st.markdown(f"""
        <div class="verification-challenge">
            <h5 style="margin: 0 0 8px 0;">🔐 Verification Required</h5>
            <p style="margin: 4px 0;"><b>User:</b> {challenge.user_id}</p>
            <p style="margin: 4px 0;"><b>Method:</b> {challenge.method.value.replace('_', ' ').title()}</p>
            <p style="margin: 4px 0;"><b>Risk Score:</b> {challenge.risk_score:.2f}</p>
            <p style="margin: 4px 0;"><b>Expires:</b> {challenge.expires_at.strftime('%H:%M:%S')}</p>
        </div>
        """, unsafe_allow_html=True)


def _build_admin_search() -> None:
    """NEW: Admin user search functionality."""
    if not st.session_state.is_admin:
        return

    st.subheader("🔍 User Search")
    
    search_query = st.text_input("Search users by ID or hash:")
    
    if search_query and st.button("Search"):
        identity_map = st.session_state.user_identity_map
        history = st.session_state.history
        
        # Search in identity map and history
        results = []
        
        # Search identity map
        for hash_val, real_id in identity_map.items():
            if search_query.lower() in hash_val.lower() or search_query.lower() in real_id.lower():
                results.append(('identity_map', hash_val, real_id))
        
        # Search history
        for user_id in history.keys():
            if search_query.lower() in user_id.lower():
                results.append(('history', user_id, identity_map.get(user_id, user_id)))
        
        # Log search
        st.session_state.admin_auditor.log_search(
            st.session_state.username,
            search_query,
            len(results)
        )
        
        if results:
            st.success(f"Found {len(results)} results:")
            for source, user_id, display_id in results[:10]:
                col1, col2, col3 = st.columns([2, 1, 1])
                with col1:
                    st.write(f"**{display_id}**")
                with col2:
                    if st.button("Reveal", key=f"reveal_{user_id}"):
                        st.session_state.admin_auditor.log_identity_view(
                            st.session_state.username,
                            display_id,
                            user_id
                        )
                        st.success(f"Identity revealed: {display_id}")
                with col3:
                    if st.button("Profile", key=f"profile_{user_id}"):
                        profile = st.session_state.behavioral_profiler.get_profile_summary(user_id)
                        if profile:
                            st.json(profile)
        else:
            st.warning("No users found.")


def _build_admin_audit_log() -> None:
    """NEW: Admin activity audit log."""
    if not st.session_state.is_admin:
        return

    st.subheader("📋 Admin Audit Log")
    
    auditor = st.session_state.admin_auditor
    recent_activity = auditor.get_admin_activity(limit=20)
    
    if not recent_activity:
        st.info("No admin activity recorded.")
        return
    
    audit_data = []
    for event in recent_activity:
        audit_data.append({
            'Time': event.timestamp.strftime('%H:%M:%S'),
            'Admin': event.admin_user,
            'Action': event.action.replace('_', ' ').title(),
            'Target': event.target_user or 'N/A',
            'Details': str(event.details)[:50] + '...' if len(str(event.details)) > 50 else str(event.details)
        })
    
    df = pd.DataFrame(audit_data)
    st.dataframe(df, use_container_width=True, hide_index=True)


def _build_multi_model_overview() -> None:
    """Main dashboard with enhanced sections."""

    # SECTION 1: USER ACTIVITY
    st.markdown("---")
    st.subheader("👥 Section 1: User Activity Summary")
    _build_user_activity_table()

    # SECTION 2: FEATURES
    st.markdown("---")
    st.subheader("📊 Section 2: User Features")
    _build_feature_table()

    # SECTION 3: MODEL COMPARISON
    st.markdown("---")
    st.subheader("🤖 Section 3: Model Comparison")
    _build_model_comparison_table()

    # SECTION 4: FINAL DECISION
    st.markdown("---")
    st.subheader("🎯 Section 4: Selected Model")
    _build_final_decision()

    # SECTION 5: USER RISK
    st.markdown("---")
    st.subheader("⚠️ Section 5: User Risk Assessment")
    _build_user_risk_table()

    # NEW: MASQUERADING ALERTS
    st.markdown("---")
    _build_masquerading_alerts()

    # NEW: ADMIN FEATURES (if admin)
    if st.session_state.is_admin:
        st.markdown("---")
        _build_admin_search()
        
        st.markdown("---")
        _build_verification_challenges()
        
        st.markdown("---")
        _build_admin_audit_log()


def _build_admin_identity_mapping() -> None:
    """Admin: Show identity mapping."""
    st.subheader("🔐 Identity Mapping")
    identity_map = st.session_state.user_identity_map

    if not identity_map:
        st.info("No identity mappings available yet.")
        return

    mapping_data = [
        {'Hashed ID': hash_val[:8] + "...", 'Real User': real_id}
        for hash_val, real_id in identity_map.items()
    ]

    df = pd.DataFrame(mapping_data)
    st.dataframe(df, use_container_width=True, hide_index=True)

    # Add new mapping
    with st.form("add_mapping"):
        st.markdown("**Add Identity Mapping**")
        hash_input = st.text_input("User Hash")
        real_input = st.text_input("Real User ID")
        submit = st.form_submit_button("Add Mapping")
        if submit and hash_input and real_input:
            st.session_state.user_identity_map[hash_input] = real_input
            st.session_state.admin_auditor.log_manual_mapping(
                st.session_state.username,
                hash_input,
                real_input
            )
            st.success("Mapping added")
            st.rerun()


def main() -> None:
    """Main dashboard with authentication and enhanced features."""
    st.set_page_config(
        page_title="Multi-Model Insider Threat Dashboard",
        layout="wide",
    )

    _apply_ui_theme()

    # Initialize auth state
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False
        st.session_state.user_role = None
        st.session_state.username = None
        st.session_state.is_admin = False

    # LOGIN PAGE
    if not st.session_state.authenticated:
        st.title("🔐 Insider Threat Monitor - Login")

        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submit = st.form_submit_button("Login")

            if submit:
                # Check against DEFAULT_USERS
                user_list = DEFAULT_USERS.split(",")
                auth_success = False
                role = None

                for user_entry in user_list:
                    try:
                        u, h, r = user_entry.split(":")
                        if u == username and verify_password(password, h):
                            auth_success = True
                            role = r
                            break
                    except ValueError:
                        continue

                if auth_success:
                    st.session_state.authenticated = True
                    st.session_state.user_role = role
                    st.session_state.username = username
                    st.session_state.is_admin = (role == "admin")
                    
                    # Log login
                    if "admin_auditor" in st.session_state:
                        st.session_state.admin_auditor.login(username)
                    
                    st.success(f"Logged in as {username} ({role})")
                    st.rerun()
                else:
                    st.error("Invalid username or password")
        return

    # LOGGED IN - Show dashboard
    # Sidebar
    st.sidebar.markdown(f"**Logged in:** {st.session_state.username}")
    st.sidebar.markdown(f"**Role:** {st.session_state.user_role}")
    st.sidebar.markdown("---")

    if st.sidebar.button("Logout"):
        if "admin_auditor" in st.session_state:
            st.session_state.admin_auditor.logout(st.session_state.username)
        st.session_state.authenticated = False
        st.session_state.user_role = None
        st.session_state.username = None
        st.session_state.is_admin = False
        st.rerun()

    _init_state()

    st.title("🤖 Multi-Model Insider Threat Monitor")
    st.caption(f"Streaming from: `{LOG_FILE_PATH}` | Role: {st.session_state.user_role}")

    # Navigation
    if st.session_state.is_admin:
        page = st.sidebar.radio(
            "Navigation",
            options=["📊 Dashboard", "🔍 Admin Tools", "⚙️ Configuration"],
            index=0,
        )
    else:
        page = st.sidebar.radio(
            "Navigation",
            options=["📊 Dashboard", "📈 Trends"],
            index=0,
        )

    # Process events
    _process_new_events()

    # Show status
    if not st.session_state.models_trained:
        collected = len(st.session_state.baseline_features)
        st.info(f"⏳ Training models... ({collected}/{BASELINE_MIN_SAMPLES} baseline samples)")

    # Dashboard page
    if page == "📊 Dashboard":
        _build_multi_model_overview()

    # Admin page (admin only)
    elif page == "🔍 Admin Tools" and st.session_state.is_admin:
        st.header("🔍 Admin Tools")
        _build_admin_identity_mapping()

    # Configuration page (admin only)
    elif page == "⚙️ Configuration" and st.session_state.is_admin:
        st.header("Configuration")
        st.info("Configuration options coming soon...")

    # Trends page (analyst)
    elif page == "📈 Trends":
        st.header("User Trends")
        st.info("Trend analysis coming soon...")


if __name__ == "__main__":
    main()
