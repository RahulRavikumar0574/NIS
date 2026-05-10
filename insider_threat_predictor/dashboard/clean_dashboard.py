from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import hashlib
import json
import logging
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
    DEFAULT_USERS,
)
from insider_threat_predictor.privacy.security_utils import verify_password
from insider_threat_predictor.data_stream.log_listener import LogListener
from insider_threat_predictor.feature_engine.feature_engine import FeatureEngine, UserFeatures
from insider_threat_predictor.models.model_manager_fixed import FixedModelManager, EnsembleResult
from insider_threat_predictor.models.masquerading_fixed import FixedMasqueradingDetector, MasqueradingResult
from insider_threat_predictor.models.risk_engine_fixed import FixedRiskEngine, RiskAssessment, RiskLevel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

BASELINE_MIN_SAMPLES = 100
# MAX_DISPLAY_USERS removed - now showing all users


def _hash_user_id(user_id: str) -> str:
    """Hash user ID for privacy (analyst view)."""
    return hashlib.sha256(user_id.encode()).hexdigest()[:8]


def _get_display_user_id(user_id: str, is_admin: bool, user_mapping: Dict[str, str]) -> str:
    """Get user ID for display based on role."""
    if is_admin:
        return user_mapping.get(user_id, user_id)
    return _hash_user_id(user_id)


def _apply_ui_theme() -> None:
    st.markdown(
        """
<style>
  .block-container { padding-top: 1rem; }
  .stMetric { background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.08); padding: 8px; border-radius: 8px; }
  .section-card { background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.08); padding: 16px; border-radius: 10px; margin: 8px 0; }
  .high-risk { background: rgba(239, 68, 68, 0.2); border-left: 4px solid #ef4444; }
  .medium-risk { background: rgba(245, 158, 11, 0.15); border-left: 4px solid #f59e0b; }
  .low-risk { background: rgba(34, 197, 94, 0.1); border-left: 4px solid #22c55e; }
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
        st.session_state.model_manager = FixedModelManager(
            contamination=0.05,
            anomaly_threshold=0.7,
            enable_models=['isolation_forest', 'one_class_svm', 'local_outlier_factor']
        )
        st.session_state.models_trained = False

    if "masquerading_detector" not in st.session_state:
        st.session_state.masquerading_detector = FixedMasqueradingDetector(
            confidence_threshold=0.7,
            min_samples_for_baseline=20
        )

    if "risk_engine" not in st.session_state:
        st.session_state.risk_engine = FixedRiskEngine(
            model_weight=0.6,
            masquerade_weight=0.4,
            high_risk_threshold=0.6,  # ADJUSTED: HIGH > 0.6
            medium_risk_threshold=0.3  # ADJUSTED: MEDIUM > 0.3
        )

    if "baseline_features" not in st.session_state:
        st.session_state.baseline_features: List[UserFeatures] = []

    if "user_features" not in st.session_state:
        st.session_state.user_features: Dict[str, List[UserFeatures]] = {}

    if "ensemble_results" not in st.session_state:
        st.session_state.ensemble_results: Dict[str, EnsembleResult] = {}

    if "masquerading_results" not in st.session_state:
        st.session_state.masquerading_results: Dict[str, MasqueradingResult] = {}

    if "risk_assessments" not in st.session_state:
        st.session_state.risk_assessments: Dict[str, RiskAssessment] = {}

    if "processed_event_count" not in st.session_state:
        st.session_state.processed_event_count = 0

    if "user_mapping" not in st.session_state:
        st.session_state.user_mapping: Dict[str, str] = {}

    if "is_admin" not in st.session_state:
        st.session_state.is_admin = False

    if "selected_investigation_user" not in st.session_state:
        st.session_state.selected_investigation_user = None


def _process_events() -> None:
    """Process events and update all engines."""
    listener = st.session_state.listener
    feature_engine = st.session_state.feature_engine
    model_manager = st.session_state.model_manager
    masquerading_detector = st.session_state.masquerading_detector
    risk_engine = st.session_state.risk_engine

    events = list(listener.events)
    start_idx = st.session_state.processed_event_count

    if start_idx >= len(events):
        return

    for event in events[start_idx:]:
        # Build user mapping
        if event.user_id:
            st.session_state.user_mapping[event.user_hash] = event.user_id

        # INCREASE ANOMALY SIGNAL: Check event resource before feature extraction
        is_admin_access = event.resource and ('/admin' in event.resource or 'config' in event.resource.lower())
        
        # Extract features
        features = feature_engine.ingest_event(event)
        
        # Amplify features for admin/config access
        if is_admin_access:
            # Increase entropy and privilege drift for admin/config access
            features.resource_entropy = min(features.resource_entropy * 1.5, 3.0)
            features.privilege_drift_index = min(features.privilege_drift_index * 2.0, 2.0)
        
        # LOG FEATURE VECTOR (for debugging variation)
        if st.session_state.processed_event_count % 50 == 0:  # Log every 50th event
            logger.info(f"Feature vector for {features.user_id[:8]}...: "
                       f"freq={features.access_frequency:.2f}, "
                       f"div={features.resource_diversity:.2f}, "
                       f"ent={features.resource_entropy:.3f}, "
                       f"drift={features.privilege_drift_index:.3f}, "
                       f"res={event.resource[:20] if event.resource else 'N/A'}")
        
        # Store user features
        if features.user_id not in st.session_state.user_features:
            st.session_state.user_features[features.user_id] = []
        st.session_state.user_features[features.user_id].append(features)
        
        # Keep only last 50 features per user (increased from 20)
        if len(st.session_state.user_features[features.user_id]) > 50:
            st.session_state.user_features[features.user_id] = st.session_state.user_features[features.user_id][-50:]

        # Train models if not trained yet
        if not st.session_state.models_trained:
            st.session_state.baseline_features.append(features)
            if len(st.session_state.baseline_features) >= BASELINE_MIN_SAMPLES:
                try:
                    model_manager.fit(st.session_state.baseline_features)
                    st.session_state.models_trained = True
                    logger.info("Models trained successfully")
                except Exception as exc:
                    logger.exception(f"Failed to train models: {exc}")
        else:
            # Score with models
            try:
                ensemble_result = model_manager.score(features)
                st.session_state.ensemble_results[features.user_id] = ensemble_result

                # Masquerading detection
                masquerade_result = masquerading_detector.add_features(features)
                if masquerade_result:
                    st.session_state.masquerading_results[features.user_id] = masquerade_result

                # Risk assessment
                risk_assessment = risk_engine.assess_risk(ensemble_result, masquerade_result)
                st.session_state.risk_assessments[features.user_id] = risk_assessment

            except Exception as exc:
                logger.exception(f"Failed to score: {exc}")

    st.session_state.processed_event_count = len(events)


def _build_section_1_overview() -> None:
    """SECTION 1 — SYSTEM OVERVIEW"""
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("📊 System Overview")
    
    risk_assessments = st.session_state.risk_assessments
    masquerading_results = st.session_state.masquerading_results
    
    total_users = len(st.session_state.user_features)
    high_risk_count = len([r for r in risk_assessments.values() if r.risk_level == RiskLevel.HIGH])
    masquerade_count = len([r for r in masquerading_results.values() if r.is_masquerade])
    verification_count = len([r for r in risk_assessments.values() if "VERIFY" in r.recommended_action])
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Users", total_users)
    with col2:
        st.metric("High Risk", high_risk_count, delta="🔴")
    with col3:
        st.metric("Masquerade", masquerade_count, delta="🚨")
    with col4:
        st.metric("Verification", verification_count, delta="🔐")
    
    st.markdown('</div>', unsafe_allow_html=True)


def _build_section_2_activity() -> None:
    """SECTION 2 — USER ACTIVITY TABLE"""
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("👥 User Activity Table")
    
    listener = st.session_state.listener
    is_admin = st.session_state.is_admin
    user_mapping = st.session_state.user_mapping
    
    # Aggregate activity from events - SHOW ALL USERS
    user_stats = defaultdict(lambda: {'actions': 0, 'resources': set(), 'last_activity': None})
    
    # Process ALL events, not just last 500
    for event in listener.events:
        user_id = event.user_id or event.user_hash
        user_stats[user_id]['actions'] += 1
        user_stats[user_id]['resources'].add(event.resource)
        if user_stats[user_id]['last_activity'] is None or event.timestamp > user_stats[user_id]['last_activity']:
            user_stats[user_id]['last_activity'] = event.timestamp
    
    # Build table - SHOW ALL USERS (no limit)
    activity_data = []
    for user_id, stats in user_stats.items():
        display_user = _get_display_user_id(user_id, is_admin, user_mapping)
        activity_data.append({
            'user_id': display_user,
            'action_count': stats['actions'],
            'resource_count': len(stats['resources']),
            'last_activity': stats['last_activity'].strftime('%H:%M:%S') if stats['last_activity'] else 'N/A'
        })
    
    if activity_data:
        df = pd.DataFrame(activity_data)
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("No activity data available")
    
    st.markdown('</div>', unsafe_allow_html=True)


def _build_section_3_features() -> None:
    """SECTION 3 — FEATURE TABLE"""
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("📈 Feature Table")
    
    user_features = st.session_state.user_features
    is_admin = st.session_state.is_admin
    user_mapping = st.session_state.user_mapping
    
    feature_data = []
    for user_id, features_list in user_features.items():  # SHOW ALL USERS
        if not features_list:
            continue
        latest = features_list[-1]
        display_user = _get_display_user_id(user_id, is_admin, user_mapping)
        
        feature_data.append({
            'user_id': display_user,
            'entropy': f"{latest.resource_entropy:.3f}",
            'diversity': f"{latest.resource_diversity:.1f}",
            'privilege_drift': f"{latest.privilege_drift_index:.3f}"
        })
    
    if feature_data:
        df = pd.DataFrame(feature_data)
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("No feature data available")
    
    st.markdown('</div>', unsafe_allow_html=True)


def _build_section_4_models() -> None:
    """SECTION 4 — MODEL COMPARISON TABLE"""
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("🤖 Model Comparison Table")
    
    if not st.session_state.models_trained:
        st.info("Models not trained yet")
        st.markdown('</div>', unsafe_allow_html=True)
        return
    
    model_manager = st.session_state.model_manager
    ensemble_results = st.session_state.ensemble_results
    
    # Get model performance
    model_performance = model_manager.get_model_performance()
    selected_model = model_manager.get_selected_model()
    
    comparison_data = []
    for model_name, performance in model_performance.items():
        comparison_data.append({
            'model_name': model_name.replace('_', ' ').title(),
            'avg_score': f"{performance['mean_normalized']:.3f}",
            'variance': f"{performance['variance']:.4f}",
            'stability': f"{performance['stability']:.3f}",
            'selected': model_name == selected_model
        })
    
    if comparison_data:
        df = pd.DataFrame(comparison_data)
        
        # Highlight selected model
        def highlight_selected(row):
            if row['selected']:
                return ['background-color: rgba(34, 197, 94, 0.2)'] * len(row)
            return [''] * len(row)
        
        styled_df = df.style.apply(highlight_selected, axis=1)
        st.dataframe(styled_df, use_container_width=True, hide_index=True)
    else:
        st.info("No model performance data available")
    
    st.markdown('</div>', unsafe_allow_html=True)


def _build_section_5_security_decisions() -> None:
    """SECTION 5 — SECURITY DECISION ENGINE (MANDATORY)"""
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("🛡️ Security Decision Engine")
    
    risk_assessments = st.session_state.risk_assessments
    ensemble_results = st.session_state.ensemble_results
    masquerading_results = st.session_state.masquerading_results
    is_admin = st.session_state.is_admin
    user_mapping = st.session_state.user_mapping
    
    if not risk_assessments:
        st.info("No security decisions available")
        st.markdown('</div>', unsafe_allow_html=True)
        return
    
    # Build security decision table - SHOW ALL USERS
    decision_data = []
    for user_id, risk_assessment in risk_assessments.items():  # SHOW ALL USERS
        display_user = _get_display_user_id(user_id, is_admin, user_mapping)
        
        ensemble_result = ensemble_results.get(user_id)
        selected_model = ensemble_result.selected_model if ensemble_result else "Unknown"
        masquerade_result = masquerading_results.get(user_id)
        is_masquerade = masquerade_result.is_masquerade if masquerade_result else False
        masquerade_confidence = masquerade_result.confidence if masquerade_result else 0.0
        
        decision_data.append({
            'user_id': display_user,
            'final_risk': f"{risk_assessment.final_risk_score:.3f}",
            'selected_model': selected_model.replace('_', ' ').title(),
            'masquerade': str(is_masquerade),
            'confidence': f"{masquerade_confidence:.3f}",
            'reason': risk_assessment.recommended_action,
            'action': risk_assessment.risk_level.value
        })
    
    if decision_data:
        df = pd.DataFrame(decision_data)
        
        # Style by risk level
        def style_by_risk(row):
            if row['action'] == 'HIGH':
                return ['background-color: rgba(239, 68, 68, 0.2)'] * len(row)
            elif row['action'] == 'MEDIUM':
                return ['background-color: rgba(245, 158, 11, 0.15)'] * len(row)
            else:
                return ['background-color: rgba(34, 197, 94, 0.1)'] * len(row)
        
        styled_df = df.style.apply(style_by_risk, axis=1)
        st.dataframe(styled_df, use_container_width=True, hide_index=True)
    else:
        st.info("No security decision data available")
    
    st.markdown('</div>', unsafe_allow_html=True)


def _build_top_risk_users() -> None:
    """NEW SECTION — TOP RISK USERS"""
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("🔴 Top Risk Users")
    
    risk_assessments = st.session_state.risk_assessments
    is_admin = st.session_state.is_admin
    user_mapping = st.session_state.user_mapping
    
    if not risk_assessments:
        st.info("No risk data available")
        st.markdown('</div>', unsafe_allow_html=True)
        return
    
    # Sort by risk score (highest first)
    sorted_users = sorted(risk_assessments.items(), key=lambda x: x[1].final_risk_score, reverse=True)
    
    # Show top 10 high risk users
    top_risk_data = []
    for user_id, risk_assessment in sorted_users[:10]:
        display_user = _get_display_user_id(user_id, is_admin, user_mapping)
        top_risk_data.append({
            'user_id': display_user,
            'risk_score': f"{risk_assessment.final_risk_score:.3f}",
            'risk_level': risk_assessment.risk_level.value,
            'reasons': '; '.join(risk_assessment.reasons[:2])  # Show first 2 reasons
        })
    
    if top_risk_data:
        df = pd.DataFrame(top_risk_data)
        
        # Style by risk level
        def style_risk(row):
            if row['risk_level'] == 'HIGH':
                return ['background-color: rgba(239, 68, 68, 0.3)'] * len(row)
            elif row['risk_level'] == 'MEDIUM':
                return ['background-color: rgba(245, 158, 11, 0.2)'] * len(row)
            return [''] * len(row)
        
        styled_df = df.style.apply(style_risk, axis=1)
        st.dataframe(styled_df, use_container_width=True, hide_index=True)
    else:
        st.info("No high risk users found")
    
    st.markdown('</div>', unsafe_allow_html=True)


def _build_suspicious_activities() -> None:
    """NEW SECTION — SUSPICIOUS ACTIVITIES"""
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("⚠️ Suspicious Activities")
    
    risk_assessments = st.session_state.risk_assessments
    masquerading_results = st.session_state.masquerading_results
    is_admin = st.session_state.is_admin
    user_mapping = st.session_state.user_mapping
    
    if not risk_assessments and not masquerading_results:
        st.info("No suspicious activities detected")
        st.markdown('</div>', unsafe_allow_html=True)
        return
    
    # Collect suspicious activities
    suspicious_data = []
    
    # High risk users
    for user_id, risk_assessment in risk_assessments.items():
        if risk_assessment.risk_level == RiskLevel.HIGH:
            display_user = _get_display_user_id(user_id, is_admin, user_mapping)
            suspicious_data.append({
                'user_id': display_user,
                'type': 'HIGH RISK',
                'severity': '🔴',
                'details': risk_assessment.recommended_action,
                'reasons': '; '.join(risk_assessment.reasons[:2])
            })
    
    # Masquerading detections
    for user_id, masquerade_result in masquerading_results.items():
        if masquerade_result.is_masquerade:
            display_user = _get_display_user_id(user_id, is_admin, user_mapping)
            suspicious_data.append({
                'user_id': display_user,
                'type': 'MASQUERADE',
                'severity': '🚨',
                'details': f"Confidence: {masquerade_result.confidence:.3f}",
                'reasons': '; '.join(masquerade_result.reasons[:2])
            })
    
    if suspicious_data:
        df = pd.DataFrame(suspicious_data)
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("No suspicious activities detected")
    
    st.markdown('</div>', unsafe_allow_html=True)


def _build_section_6_investigation() -> None:
    """SECTION 6 — INVESTIGATION PANEL"""
    if not st.session_state.is_admin:
        return
    
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("🔍 Investigation Panel")
    
    risk_assessments = st.session_state.risk_assessments
    user_mapping = st.session_state.user_mapping
    
    if not risk_assessments:
        st.info("No data available for investigation")
        st.markdown('</div>', unsafe_allow_html=True)
        return
    
    # User selection
    users = list(risk_assessments.keys())
    selected_user = st.selectbox(
        "Select user to investigate:",
        options=users,
        format_func=lambda x: f"{x} ({user_mapping.get(x, 'Unknown')})",
        key="investigation_select"
    )
    
    if not selected_user:
        st.markdown('</div>', unsafe_allow_html=True)
        return
    
    # Get user data
    risk_assessment = risk_assessments[selected_user]
    ensemble_result = st.session_state.ensemble_results.get(selected_user)
    masquerade_result = st.session_state.masquerading_results.get(selected_user)
    user_features_list = st.session_state.user_features.get(selected_user, [])
    
    real_name = user_mapping.get(selected_user, selected_user)
    st.markdown(f"### Investigating: {real_name}")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 📊 Activity Timeline")
        if user_features_list:
            timeline_data = []
            for i, features in enumerate(user_features_list[-10:]):
                timeline_data.append({
                    'Time': features.window_start.strftime('%H:%M:%S'),
                    'Entropy': f"{features.resource_entropy:.3f}",
                    'Diversity': f"{features.resource_diversity:.1f}",
                    'Drift': f"{features.privilege_drift_index:.3f}"
                })
            df_timeline = pd.DataFrame(timeline_data)
            st.dataframe(df_timeline, use_container_width=True, hide_index=True)
        else:
            st.info("No timeline data")
    
    with col2:
        st.markdown("#### 📈 Feature Comparison")
        if len(user_features_list) >= 2:
            # Baseline (first 5) vs Current (last 5)
            baseline_features = user_features_list[:5]
            current_features = user_features_list[-5:]
            
            baseline_avg = {
                'Access Frequency': np.mean([f.access_frequency for f in baseline_features]),
                'Resource Diversity': np.mean([f.resource_diversity for f in baseline_features]),
                'Resource Entropy': np.mean([f.resource_entropy for f in baseline_features]),
                'Privilege Drift': np.mean([f.privilege_drift_index for f in baseline_features])
            }
            
            current_avg = {
                'Access Frequency': np.mean([f.access_frequency for f in current_features]),
                'Resource Diversity': np.mean([f.resource_diversity for f in current_features]),
                'Resource Entropy': np.mean([f.resource_entropy for f in current_features]),
                'Privilege Drift': np.mean([f.privilege_drift_index for f in current_features])
            }
            
            comparison_data = []
            for feature in baseline_avg:
                baseline = baseline_avg[feature]
                current = current_avg[feature]
                change = ((current - baseline) / baseline * 100) if baseline > 0 else 0
                
                comparison_data.append({
                    'Feature': feature,
                    'Baseline': f"{baseline:.2f}",
                    'Current': f"{current:.2f}",
                    'Change': f"{change:+.1f}%"
                })
            
            df_comparison = pd.DataFrame(comparison_data)
            st.dataframe(df_comparison, use_container_width=True, hide_index=True)
        else:
            st.info("Insufficient data for comparison")
    
    # Anomaly explanation
    st.markdown("#### 📋 Anomaly Explanation")
    reasons_html = "<ul>"
    for reason in risk_assessment.reasons:
        reasons_html += f"<li>{reason}</li>"
    reasons_html += "</ul>"
    
    st.markdown(f"""
    <div class="{'high-risk' if risk_assessment.risk_level == RiskLevel.HIGH else 'medium-risk' if risk_assessment.risk_level == RiskLevel.MEDIUM else 'low-risk'}">
        <p><strong>Risk Level:</strong> {risk_assessment.risk_level.value}</p>
        <p><strong>Final Risk Score:</strong> {risk_assessment.final_risk_score:.3f}</p>
        <p><strong>Recommended Action:</strong> {risk_assessment.recommended_action}</p>
        <p><strong>Reasons:</strong></p>
        {reasons_html}
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)


def _build_admin_features() -> None:
    """Build admin-only features."""
    if not st.session_state.is_admin:
        return
    
    st.markdown("---")
    st.subheader("🔐 Admin Features")
    
    user_mapping = st.session_state.user_mapping
    
    # Search users
    search_query = st.text_input("Search users:")
    
    if search_query:
        results = []
        for hash_val, real_user in user_mapping.items():
            if search_query.lower() in hash_val.lower() or search_query.lower() in real_user.lower():
                results.append((hash_val, real_user))
        
        if results:
            st.success(f"Found {len(results)} users:")
            for hash_val, real_user in results[:10]:
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.write(f"**{real_user}** (hash: {hash_val[:8]}...)")
                with col2:
                    if st.button("Reveal", key=f"reveal_{hash_val}"):
                        st.success(f"Identity: {real_user}")
        else:
            st.warning("No users found")


def main() -> None:
    """Main Clean Dashboard"""
    st.set_page_config(
        page_title="Clean Insider Threat Dashboard",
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
        st.title("🛡️ Clean Insider Threat Dashboard - Login")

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
        st.session_state.authenticated = False
        st.session_state.user_role = None
        st.session_state.username = None
        st.session_state.is_admin = False
        st.rerun()

    _init_state()

    st.title("🛡️ Clean Insider Threat Detection System")
    st.caption(f"Data from: `{LOG_FILE_PATH}`")

    # Process events
    _process_events()

    # Show training status
    if not st.session_state.models_trained:
        collected = len(st.session_state.baseline_features)
        st.info(f"⏳ Training models... ({collected}/{BASELINE_MIN_SAMPLES} baseline samples)")

    # Build exact 6-section structure
    _build_section_1_overview()
    _build_section_2_activity()
    _build_section_3_features()
    _build_section_4_models()
    _build_section_5_security_decisions()
    
    # NEW SECTIONS: Top Risk Users and Suspicious Activities
    _build_top_risk_users()
    _build_suspicious_activities()
    
    # Section 6 and Admin features
    _build_section_6_investigation()
    _build_admin_features()


if __name__ == "__main__":
    main()
