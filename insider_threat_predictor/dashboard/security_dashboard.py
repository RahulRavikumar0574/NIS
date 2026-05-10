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
import plotly.graph_objects as go
import streamlit as st

from insider_threat_predictor.config.settings import (
    LOG_FILE_PATH,
    LOG_POLL_INTERVAL_SECONDS,
    MAX_EVENT_QUEUE_SIZE,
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
from insider_threat_predictor.security.risk_auth import RiskBasedAuth
from insider_threat_predictor.security.decision_engine import (
    SecurityDecisionEngine, 
    SecurityAction, 
    MasqueradeStatus,
    SecurityDecision
)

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
  .decision-card { background: rgba(255,255,255,0.02); border: 1px solid rgba(255,255,255,0.06); padding: 16px; border-radius: 12px; margin: 8px 0; }
  .high-risk { background: rgba(239, 68, 68, 0.2); border-left: 4px solid #ef4444; }
  .medium-risk { background: rgba(245, 158, 11, 0.15); border-left: 4px solid #f59e0b; }
  .low-risk { background: rgba(34, 197, 94, 0.1); border-left: 4px solid #22c55e; }
  .flow-diagram { background: rgba(59, 130, 246, 0.1); border: 1px solid rgba(59, 130, 246, 0.3); padding: 16px; border-radius: 8px; }
  .action-block { background: rgba(168, 85, 247, 0.1); border-left: 4px solid #a855f7; padding: 12px; border-radius: 6px; margin: 8px 0; }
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

    if "risk_engine" not in st.session_state:
        st.session_state.risk_engine = RiskEngine(
            contamination=0.05,
            risk_threshold=0.7,
        )
        st.session_state.risk_trained = False

    if "behavioral_profiler" not in st.session_state:
        st.session_state.behavioral_profiler = BehavioralProfiler(
            profile_store_path=Path("behavioral_profiles.json"),
            min_samples_for_profile=20,
            deviation_threshold=2.0,
            masquerade_threshold=0.7
        )

    if "admin_auditor" not in st.session_state:
        st.session_state.admin_auditor = AdminAuditor(
            audit_log_path=Path("admin_audit.log")
        )

    if "risk_auth" not in st.session_state:
        st.session_state.risk_auth = RiskBasedAuth(
            risk_threshold=0.7,
            high_risk_threshold=0.85,
            audit_log_path=Path("risk_auth.log")
        )

    # NEW: Security Decision Engine
    if "decision_engine" not in st.session_state:
        st.session_state.decision_engine = SecurityDecisionEngine(
            model_manager=st.session_state.model_manager,
            risk_engine=st.session_state.risk_engine,
            behavioral_profiler=st.session_state.behavioral_profiler,
            risk_auth=st.session_state.risk_auth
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

    if "security_decisions" not in st.session_state:
        st.session_state.security_decisions: List[SecurityDecision] = []


def _process_new_events() -> None:
    """Consume new events and update all security engines."""
    listener = st.session_state.listener
    feature_engine = st.session_state.feature_engine
    model_manager = st.session_state.model_manager
    risk_engine = st.session_state.risk_engine
    behavioral_profiler = st.session_state.behavioral_profiler
    decision_engine = st.session_state.decision_engine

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

        # Behavioral profiling for masquerading detection
        behavioral_profiler.add_features(features)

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
            # Score with engines
            try:
                ensemble_result = model_manager.score(features)
                st.session_state.latest_ensemble_results[features.user_id] = ensemble_result

                risk_score = risk_engine.score(features)
                st.session_state.latest_risks[features.user_id] = risk_score

                # Generate unified security decision
                decision = decision_engine.evaluate_user(features.user_id, features)
                st.session_state.security_decisions.append(decision)
                
                # Keep only last 100 decisions
                if len(st.session_state.security_decisions) > 100:
                    st.session_state.security_decisions = st.session_state.security_decisions[-100:]

            except Exception as exc:
                logger.exception(f"Failed to score: {exc}")

    st.session_state.processed_event_count = len(events)


def _build_flow_diagram() -> None:
    """Build simple flow diagram showing security decision process."""
    st.markdown("""
    <div class="flow-diagram">
        <h4>🔄 Security Decision Flow</h4>
        <div style="display: flex; justify-content: space-between; align-items: center; margin: 16px 0;">
            <div style="text-align: center; padding: 8px; background: rgba(59, 130, 246, 0.2); border-radius: 6px; flex: 1;">
                <strong>Log Events</strong><br>
                <small>System logs</small>
            </div>
            <div style="font-size: 20px;">→</div>
            <div style="text-align: center; padding: 8px; background: rgba(59, 130, 246, 0.2); border-radius: 6px; flex: 1;">
                <strong>Feature Extraction</strong><br>
                <small>Entropy, Diversity, Drift</small>
            </div>
            <div style="font-size: 20px;">→</div>
            <div style="text-align: center; padding: 8px; background: rgba(59, 130, 246, 0.2); border-radius: 6px; flex: 1;">
                <strong>Model Analysis</strong><br>
                <small>Multi-model detection</small>
            </div>
            <div style="font-size: 20px;">→</div>
            <div style="text-align: center; padding: 8px; background: rgba(59, 130, 246, 0.2); border-radius: 6px; flex: 1;">
                <strong>Risk Scoring</strong><br>
                <small>Unified risk score</small>
            </div>
            <div style="font-size: 20px;">→</div>
            <div style="text-align: center; padding: 8px; background: rgba(59, 130, 246, 0.2); border-radius: 6px; flex: 1;">
                <strong>Masquerade Detection</strong><br>
                <small>Behavioral analysis</small>
            </div>
            <div style="font-size: 20px;">→</div>
            <div style="text-align: center; padding: 8px; background: rgba(168, 85, 247, 0.3); border-radius: 6px; flex: 1;">
                <strong>Security Action</strong><br>
                <small>Block/Verify/Monitor</small>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def _build_security_decision_panel() -> None:
    """Build unified Security Decision Engine panel."""
    st.markdown("---")
    st.subheader("🛡️ Security Decision Engine")
    
    decisions = st.session_state.security_decisions
    is_admin = st.session_state.is_admin
    identity_map = st.session_state.user_identity_map

    if not decisions:
        st.info("No security decisions available yet. Waiting for data...")
        return

    # Show flow diagram
    _build_flow_diagram()

    # Get latest decisions per user
    latest_decisions = {}
    for decision in decisions:
        if decision.user_id not in latest_decisions or decision.timestamp > latest_decisions[decision.user_id].timestamp:
            latest_decisions[decision.user_id] = decision

    # Sort by risk score (highest first)
    sorted_decisions = sorted(latest_decisions.values(), key=lambda d: d.final_risk_score, reverse=True)

    # Summary metrics
    high_risk = len([d for d in sorted_decisions if d.final_risk_score >= 0.7])
    masquerade = len([d for d in sorted_decisions if d.masquerade_status != MasqueradeStatus.NORMAL])
    verification = len([d for d in sorted_decisions if d.verification_required])

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("📊 Total Users", len(sorted_decisions))
    with col2:
        st.metric("🔴 High Risk", high_risk)
    with col3:
        st.metric("🚨 Masquerade", masquerade)
    with col4:
        st.metric("🔐 Verification", verification)

    # Unified decision table
    st.markdown("### 🎯 Unified Security Decisions")
    
    decision_data = []
    for decision in sorted_decisions[:15]:  # Top 15 users
        display_user = _get_display_user_id(decision.user_id, is_admin, identity_map)
        
        # Risk level styling
        if decision.final_risk_score >= 0.7:
            risk_level = "🔴 HIGH"
        elif decision.final_risk_score >= 0.4:
            risk_level = "🟡 MEDIUM"
        else:
            risk_level = "🟢 LOW"
        
        # Action styling
        action_emoji = {
            SecurityAction.BLOCK: "🚫",
            SecurityAction.VERIFY: "🔐",
            SecurityAction.INVESTIGATE: "🔍",
            SecurityAction.MONITOR: "👁️",
            SecurityAction.NONE: "✅"
        }
        
        # Masquerade status
        masquerade_emoji = {
            MasqueradeStatus.CONFIRMED_MASQUERADE: "🚨",
            MasqueradeStatus.LIKELY_MASQUERADE: "⚠️",
            MasqueradeStatus.SUSPICIOUS: "❓",
            MasqueradeStatus.NORMAL: "✅"
        }
        
        decision_data.append({
            'User': display_user,
            'Final Risk': f"{decision.final_risk_score:.3f} ({risk_level})",
            'Selected Model': decision.selected_model.replace('_', ' ').title(),
            'Masquerade': f"{masquerade_emoji[decision.masquerade_status]} {decision.masquerade_confidence:.2f}",
            'Confidence': f"{decision.model_confidence:.3f}",
            'Action': f"{action_emoji[decision.security_action]} {decision.security_action.value.title()}",
        })

    df = pd.DataFrame(decision_data)

    # Style by risk level
    def style_decisions(row):
        styles = [''] * len(row)
        if '🔴 HIGH' in str(row['Final Risk']):
            styles = ['background-color: rgba(239, 68, 68, 0.2)'] * len(row)
        elif '🟡 MEDIUM' in str(row['Final Risk']):
            styles = ['background-color: rgba(245, 158, 11, 0.15)'] * len(row)
        elif '🚨' in str(row['Masquerade']):
            styles = ['background-color: rgba(239, 68, 68, 0.3)'] * len(row)
        return styles

    styled_df = df.style.apply(style_decisions, axis=1)
    st.dataframe(styled_df, use_container_width=True, hide_index=True)

    # Detailed decision cards for high-risk users
    st.markdown("### 🔍 High-Risk User Details")
    high_risk_decisions = [d for d in sorted_decisions if d.final_risk_score >= 0.7][:5]
    
    for decision in high_risk_decisions:
        display_user = _get_display_user_id(decision.user_id, is_admin, identity_map)
        
        # Risk level styling
        if decision.final_risk_score >= 0.8:
            card_class = "high-risk"
        elif decision.final_risk_score >= 0.7:
            card_class = "medium-risk"
        else:
            card_class = "low-risk"
        
        st.markdown(f"""
        <div class="decision-card {card_class}">
            <h5 style="margin: 0 0 8px 0;">🔴 High Risk User: {display_user}</h5>
            <div style="display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 12px; margin: 8px 0;">
                <div>
                    <strong>Final Risk Score:</strong> {decision.final_risk_score:.3f}<br>
                    <strong>Selected Model:</strong> {decision.selected_model.replace('_', ' ').title()}<br>
                    <strong>Model Confidence:</strong> {decision.model_confidence:.3f}
                </div>
                <div>
                    <strong>Masquerade Status:</strong> {decision.masquerade_status.value.replace('_', ' ').title()}<br>
                    <strong>Masquerade Confidence:</strong> {decision.masquerade_confidence:.3f}<br>
                    <strong>Verification Required:</strong> {'Yes' if decision.verification_required else 'No'}
                </div>
                <div>
                    <strong>Security Action:</strong> {decision.security_action.value.title()}<br>
                    <strong>Verification Method:</strong> {decision.verification_method or 'N/A'}<br>
                    <strong>Time:</strong> {decision.timestamp.strftime('%H:%M:%S')}
                </div>
            </div>
            <div style="margin: 8px 0;">
                <strong>Explanation:</strong> {decision.explanation}
            </div>
            <div style="margin: 8px 0;">
                <strong>Action Reasons:</strong>
                <ul style="margin: 4px 0 4px 20px;">
                    {"".join(f"<li>{reason}</li>" for reason in decision.action_reasons)}
                </ul>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Action buttons for admins
        if is_admin:
            col1, col2, col3 = st.columns([1, 1, 2])
            with col1:
                if st.button(f"Investigate {decision.user_id[:8]}", key=f"inv_{decision.user_id}"):
                    st.session_state.selected_investigation_user = decision.user_id
                    st.success("User selected for investigation")
            with col2:
                if st.button(f"View Timeline {decision.user_id[:8]}", key=f"time_{decision.user_id}"):
                    st.session_state.selected_timeline_user = decision.user_id
                    st.success("Timeline view opened")


def _build_action_taken_section() -> None:
    """Build 'Action Taken' section showing triggered authentication."""
    st.markdown("---")
    st.subheader("⚡ Actions Taken")
    
    decisions = st.session_state.security_decisions
    
    if not decisions:
        st.info("No actions taken yet.")
        return
    
    # Filter decisions with actions
    action_decisions = [d for d in decisions if d.security_action != SecurityAction.NONE]
    
    if not action_decisions:
        st.info("No security actions triggered yet.")
        return
    
    # Group by action type
    action_groups = defaultdict(list)
    for decision in action_decisions[-20:]:  # Last 20 actions
        action_groups[decision.security_action].append(decision)
    
    # Display each action type
    for action, action_list in action_groups.items():
        action_emoji = {
            SecurityAction.BLOCK: "🚫",
            SecurityAction.VERIFY: "🔐",
            SecurityAction.INVESTIGATE: "🔍",
            SecurityAction.MONITOR: "👁️",
        }
        
        st.markdown(f"""
        <div class="action-block">
            <h5>{action_emoji[action]} {action.value.title()} Actions ({len(action_list)})</h5>
        </div>
        """, unsafe_allow_html=True)
        
        for decision in action_list[-5:]:  # Last 5 per action type
            display_user = _get_display_user_id(
                decision.user_id, 
                st.session_state.is_admin, 
                st.session_state.user_identity_map
            )
            
            st.markdown(f"""
            <div style="margin: 8px 0; padding: 8px; background: rgba(255,255,255,0.02); border-radius: 6px;">
                <strong>User:</strong> {display_user} | 
                <strong>Time:</strong> {decision.timestamp.strftime('%H:%M:%S')} | 
                <strong>Risk:</strong> {decision.final_risk_score:.3f}
                <br>
                <strong>Reason:</strong> {decision.explanation}
            </div>
            """, unsafe_allow_html=True)


def _build_investigate_user_panel() -> None:
    """Build 'Investigate User' panel with timeline and feature comparison."""
    if not st.session_state.is_admin:
        return
    
    st.markdown("---")
    st.subheader("🔍 Investigate User")
    
    # User selection
    decisions = st.session_state.security_decisions
    if not decisions:
        st.info("No data available for investigation.")
        return
    
    users = list(set(d.user_id for d in decisions))
    selected_user = st.selectbox(
        "Select user to investigate:",
        options=users,
        format_func=lambda x: f"{x} ({st.session_state.user_identity_map.get(x, 'Unknown')})",
        key="investigation_user_select"
    )
    
    if not selected_user:
        return
    
    # Get user's decisions and history
    user_decisions = st.session_state.decision_engine.get_user_decisions(selected_user, limit=10)
    user_history = st.session_state.history.get(selected_user, [])
    user_profile = st.session_state.behavioral_profiler.get_user_profile(selected_user)
    
    if not user_decisions and not user_history:
        st.info(f"No data available for user {selected_user}")
        return
    
    # Display user info
    real_name = st.session_state.user_identity_map.get(selected_user, selected_user)
    st.markdown(f"### Investigating: {real_name}")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 📊 Security Timeline")
        if user_decisions:
            timeline_data = []
            for decision in user_decisions:
                timeline_data.append({
                    'Time': decision.timestamp.strftime('%H:%M:%S'),
                    'Risk Score': decision.final_risk_score,
                    'Action': decision.security_action.value,
                    'Masquerade': decision.masquerade_status.value
                })
            
            df_timeline = pd.DataFrame(timeline_data)
            st.dataframe(df_timeline, use_container_width=True, hide_index=True)
        else:
            st.info("No security decisions recorded")
    
    with col2:
        st.markdown("#### 📈 Feature Comparison")
        if user_profile and user_history:
            # Get baseline vs current
            baseline_features = {
                'Access Frequency': user_profile.access_frequency_stats['mean'],
                'Resource Diversity': user_profile.resource_diversity_stats['mean'],
                'Resource Entropy': user_profile.resource_entropy_stats['mean'],
                'Privilege Drift': user_profile.privilege_drift_stats['mean']
            }
            
            if user_history:
                current = user_history[-1]
                current_features = {
                    'Access Frequency': current.access_frequency,
                    'Resource Diversity': current.resource_diversity,
                    'Resource Entropy': current.resource_entropy,
                    'Privilege Drift': current.privilege_drift_index
                }
                
                comparison_data = []
                for feature in baseline_features:
                    baseline = baseline_features[feature]
                    current_val = current_features[feature]
                    deviation = abs(current_val - baseline) / baseline if baseline > 0 else 0
                    
                    comparison_data.append({
                        'Feature': feature,
                        'Baseline': f"{baseline:.2f}",
                        'Current': f"{current_val:.2f}",
                        'Deviation': f"{deviation:.2%}"
                    })
                
                df_comparison = pd.DataFrame(comparison_data)
                st.dataframe(df_comparison, use_container_width=True, hide_index=True)
        else:
            st.info("No feature data available")
    
    # Detailed explanation
    if user_decisions:
        latest_decision = user_decisions[0]
        st.markdown("#### 📋 Latest Security Analysis")
        st.markdown(f"""
        <div class="decision-card">
            <p><strong>Final Risk Score:</strong> {latest_decision.final_risk_score:.3f}</p>
            <p><strong>Security Action:</strong> {latest_decision.security_action.value.title()}</p>
            <p><strong>Explanation:</strong> {latest_decision.explanation}</p>
            <p><strong>Action Reasons:</strong></p>
            <ul>
                {"".join(f"<li>{reason}</li>" for reason in latest_decision.action_reasons)}
            </ul>
        </div>
        """, unsafe_allow_html=True)


def main() -> None:
    """Main Security Dashboard with unified decision engine."""
    st.set_page_config(
        page_title="Security Decision Dashboard",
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
        st.title("🛡️ Security Decision Dashboard - Login")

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

    st.title("🛡️ Security Decision Engine")
    st.caption(f"Unified security analysis from: `{LOG_FILE_PATH}`")

    # Process events
    _process_new_events()

    # Show status
    if not st.session_state.models_trained:
        collected = len(st.session_state.baseline_features)
        st.info(f"⏳ Training security models... ({collected}/{BASELINE_MIN_SAMPLES} baseline samples)")

    # Navigation
    page = st.sidebar.radio(
        "Navigation",
        options=["🛡️ Security Decisions", "⚡ Actions Taken", "🔍 Investigation"],
        index=0,
    )

    # Security Decisions page
    if page == "🛡️ Security Decisions":
        _build_security_decision_panel()

    # Actions Taken page
    elif page == "⚡ Actions Taken":
        _build_action_taken_section()

    # Investigation page (admin only)
    elif page == "🔍 Investigation":
        if st.session_state.is_admin:
            _build_investigate_user_panel()
        else:
            st.error("Access denied: Admin role required for investigation features.")


if __name__ == "__main__":
    main()
