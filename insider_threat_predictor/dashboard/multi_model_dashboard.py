from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import base64
import json
import logging
from datetime import datetime, timezone
from typing import Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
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
from insider_threat_predictor.models.masquerading_explanation import MasqueradingExplanationEngine
from insider_threat_predictor.models.risk_engine import RiskEngine, RiskScore
from insider_threat_predictor.privacy.report_signing import maybe_sign, verify_bytes

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

BASELINE_MIN_SAMPLES = 100


def _apply_ui_theme() -> None:
    st.markdown(
        """
<style>
  .block-container { padding-top: 2rem; }
  .stMetric { background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.08); padding: 12px; border-radius: 12px; }
  .section-card { background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.08); padding: 16px; border-radius: 14px; }
  .muted { color: rgba(255,255,255,0.65); }
  .model-card { background: rgba(255,255,255,0.02); border: 1px solid rgba(255,255,255,0.06); padding: 12px; border-radius: 8px; margin: 8px 0; }
</style>
""",
        unsafe_allow_html=True,
    )


def _init_state() -> None:
    """Initialize Streamlit session_state objects for multi-model dashboard."""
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

    # Multi-model manager
    if "model_manager" not in st.session_state:
        st.session_state.model_manager = ModelManager(
            contamination=0.05,
            anomaly_threshold=0.7,
            enable_models=[
                'isolation_forest',
                'one_class_svm', 
                'local_outlier_factor',
                'elliptic_envelope',
                'kmeans',
                'dbscan',
                'pca'
            ]
        )
        st.session_state.models_trained = False

    # Evaluation engine
    if "evaluation_engine" not in st.session_state:
        st.session_state.evaluation_engine = EvaluationEngine()
    
    # Explanation engine
    if "explanation_engine" not in st.session_state:
        st.session_state.explanation_engine = MasqueradingExplanationEngine()

    # Legacy risk engine for comparison
    if "risk_engine" not in st.session_state:
        st.session_state.risk_engine = RiskEngine(
            contamination=0.05,
            risk_threshold=0.7,
        )
        st.session_state.risk_trained = False

    if "baseline_features" not in st.session_state:
        st.session_state.baseline_features: List[UserFeatures] = []

    if "history" not in st.session_state:
        st.session_state.history: Dict[str, List[UserFeatures]] = {}

    if "latest_risks" not in st.session_state:
        st.session_state.latest_risks: Dict[str, RiskScore] = {}

    if "latest_ensemble_results" not in st.session_state:
        st.session_state.latest_ensemble_results: Dict[str, EnsembleResult] = {}

    if "processed_event_count" not in st.session_state:
        st.session_state.processed_event_count = 0


def _validate_features(features: UserFeatures) -> bool:
    """Basic input validation for model features."""
    MAX_ACCESS_FREQUENCY = 5_000
    MAX_RESOURCE_DIVERSITY = 1_000

    if features.access_frequency < 0 or features.access_frequency > MAX_ACCESS_FREQUENCY:
        return False
    if features.resource_diversity < 0 or features.resource_diversity > MAX_RESOURCE_DIVERSITY:
        return False
    if features.resource_entropy < 0.0:
        return False
    return True


def _process_new_events() -> None:
    """Process new events with multi-model scoring."""
    listener = st.session_state.listener
    feature_engine = st.session_state.feature_engine
    model_manager = st.session_state.model_manager
    risk_engine = st.session_state.risk_engine
    evaluation_engine = st.session_state.evaluation_engine

    events = list(listener.events)
    start_idx = st.session_state.processed_event_count

    if start_idx >= len(events):
        return

    for event in events[start_idx:]:
        if "user_identity_map" in st.session_state:
            identity_map = st.session_state.user_identity_map
            identity_map.setdefault(event.user_hash, event.user_id)

        features = feature_engine.ingest_event(event)

        if not _validate_features(features):
            continue

        # Track per-user feature history
        history = st.session_state.history
        history.setdefault(features.user_id, []).append(features)

        # Training phase
        if not st.session_state.models_trained:
            st.session_state.baseline_features.append(features)
            if len(st.session_state.baseline_features) >= BASELINE_MIN_SAMPLES:
                try:
                    # Train multi-model manager
                    model_manager.fit(st.session_state.baseline_features)
                    st.session_state.models_trained = True
                    
                    # Train legacy risk engine for comparison
                    risk_engine.fit(st.session_state.baseline_features)
                    st.session_state.risk_trained = True
                    
                except Exception as exc:
                    logger.exception(f"Failed to train models: {exc}")
        else:
            # Real-time scoring with all models
            try:
                # Multi-model ensemble scoring
                ensemble_result = model_manager.score(features)
                st.session_state.latest_ensemble_results[features.user_id] = ensemble_result
                
                # Legacy risk engine scoring for comparison
                risk_score = risk_engine.score(features)
                st.session_state.latest_risks[features.user_id] = risk_score
                
                # Add to evaluation engine (assuming benign for now)
                evaluation_engine.add_result(ensemble_result, is_malicious=False)
                
            except Exception as exc:
                logger.exception(f"Failed to score features: {exc}")

    st.session_state.processed_event_count = len(events)


def _build_multi_model_overview() -> None:
    """Build dashboard with 5 required sections."""
    
    # SECTION 1: RAW LOG TABLE
    st.markdown("---")
    st.subheader("📋 Section 1: Raw Log Events")
    _build_raw_log_table()
    
    # SECTION 2: FEATURE TABLE
    st.markdown("---")
    st.subheader("📊 Section 2: Computed Features")
    _build_feature_table()
    
    # SECTION 3: MODEL COMPARISON TABLE
    st.markdown("---")
    st.subheader("🤖 Section 3: Model Comparison")
    _build_model_comparison_table()
    
    # SECTION 4: FINAL DECISION
    st.markdown("---")
    st.subheader("🎯 Section 4: Final Model Decision")
    _build_final_decision()
    
    # SECTION 5: USER RISK TABLE
    st.markdown("---")
    st.subheader("⚠️ Section 5: User Risk Assessment")
    _build_user_risk_table()


def _filter_and_sort_results(results: Dict, risk_filter: str, max_users: int) -> Dict:
    """Filter and sort results based on risk level and limit."""
    filtered = {}
    
    for user_id, result in results.items():
        risk_score = result.ensemble_score
        
        # Apply risk filter
        if risk_filter == "High" and risk_score < 0.7:
            continue
        elif risk_filter == "Medium" and (risk_score < 0.3 or risk_score >= 0.7):
            continue
        elif risk_filter == "Low" and risk_score >= 0.3:
            continue
        
        filtered[user_id] = result
    
    # Sort by risk score (highest first)
    sorted_filtered = dict(sorted(filtered.items(), key=lambda x: x[1].ensemble_score, reverse=True))
    
    # Limit number of users
    return dict(list(sorted_filtered.items())[:max_users])


def _get_risk_level(score: float) -> str:
    """Get risk level and color for a score."""
    if score >= 0.7:
        return "HIGH", "#ef4444"  # red
    elif score >= 0.3:
        return "MEDIUM", "#f59e0b"  # amber
    else:
        return "LOW", "#22c55e"  # green


def _display_user_cards(results: Dict, show_best_only: bool) -> None:
    """Display user cards in a clean grid layout."""
    if not results:
        st.info("No users match the current filters.")
        return
    
    # Create grid layout (3 columns)
    cols = st.columns(3)
    
    for i, (user_id, result) in enumerate(results.items()):
        with cols[i % 3]:
            _create_user_card(user_id, result, show_best_only)


def _create_user_card(user_id: str, result, show_best_only: bool) -> None:
    """Create a single user card."""
    risk_score = result.ensemble_score
    risk_level, color = _get_risk_level(risk_score)
    
    # Hash user ID for privacy
    user_hash = user_id[:8] + "..." if len(user_id) > 8 else user_id
    
    # Card styling
    card_html = f"""
    <div style="
        background: rgba(255,255,255,0.05);
        border: 2px solid {color};
        border-radius: 12px;
        padding: 16px;
        margin: 8px 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    ">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
            <h4 style="margin: 0; color: white; font-size: 14px;">{user_hash}</h4>
            <span style="
                background: {color};
                color: white;
                padding: 4px 8px;
                border-radius: 6px;
                font-size: 12px;
                font-weight: bold;
            ">{risk_level}</span>
        </div>
        
        <div style="text-align: center; margin: 16px 0;">
            <div style="font-size: 24px; font-weight: bold; color: white;">
                {risk_score:.3f}
            </div>
            <div style="font-size: 12px; color: rgba(255,255,255,0.7);">Risk Score</div>
        </div>
    """
    
    # Add best model info if enabled
    if show_best_only and result.individual_scores:
        best_model_name, best_score = max(
            result.individual_scores.items(), 
            key=lambda x: x[1].normalized_score
        )
        best_model_display = best_model_name.replace('_', ' ').title()
        card_html += f"""
        <div style="
            background: rgba(255,255,255,0.1);
            padding: 8px;
            border-radius: 6px;
            margin-top: 12px;
        ">
            <div style="font-size: 11px; color: rgba(255,255,255,0.7);">Best Model</div>
            <div style="font-size: 13px; color: white; font-weight: bold;">{best_model_display}</div>
            <div style="font-size: 12px; color: {color};">{best_score.normalized_score:.3f}</div>
        </div>
        """
    
    card_html += "</div>"
    st.markdown(card_html, unsafe_allow_html=True)
    
    # Expandable details section
    with st.expander(f"📊 Details for {user_hash}", expanded=False):
        _display_user_details(user_id, result, show_best_only)


def _display_user_details(user_id: str, result, show_best_only: bool) -> None:
    """Display detailed user information in expandable section."""
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🎯 Risk Analysis")
        st.write(f"**Ensemble Score:** {result.ensemble_score:.3f}")
        st.write(f"**Majority Vote:** {'⚠️ Anomaly' if result.majority_vote else '✅ Normal'}")
        st.write(f"**Alert Status:** {'🚨 Alert' if result.is_anomaly else '✅ Normal'}")
        
        if result.weighted_score:
            st.write(f"**Weighted Score:** {result.weighted_score:.3f}")
    
    with col2:
        st.subheader("📈 Model Breakdown")
        
        if show_best_only and result.individual_scores:
            # Show only best model
            best_model_name, best_score = max(
                result.individual_scores.items(), 
                key=lambda x: x[1].normalized_score
            )
            st.write(f"**{best_model_name.replace('_', ' ').title()}:** {best_score.normalized_score:.3f}")
        else:
            # Show all models in clean table
            model_data = []
            for model_name, score in result.individual_scores.items():
                model_data.append({
                    'Model': model_name.replace('_', ' ').title(),
                    'Score': f"{score.normalized_score:.3f}",
                    'Status': '⚠️' if score.is_anomaly else '✅'
                })
        return
    
    feature_data = []
    for user_id, user_history in history.items():
        if not user_history:
            continue
        latest = user_history[-1]
        feature_data.append({
            'User': user_id[:8] + "..." if len(user_id) > 8 else user_id,
            'Access Freq': latest.access_frequency,
            'Resource Div': latest.resource_diversity,
            'Entropy': round(latest.resource_entropy, 3),
            'Priv Drift': round(latest.privilege_drift_index, 3),
        })
    
    if not feature_data:
        st.info("No feature data available.")
        return
    
    df = pd.DataFrame(feature_data)
    
    # Style with color coding
    def style_features(row):
        styles = [''] * len(row)
        # Color code high values
        if row['Access Freq'] > 20:
            styles[1] = 'color: #ef4444; font-weight: bold;'
        if row['Resource Div'] > 10:
            styles[2] = 'color: #ef4444; font-weight: bold;'
        if row['Entropy'] > 2.0:
            styles[3] = 'color: #ef4444; font-weight: bold;'
        if row['Priv Drift'] > 1.0:
            styles[4] = 'color: #ef4444; font-weight: bold;'
        return styles
    
    styled_df = df.style.apply(style_features, axis=1)
    st.dataframe(styled_df, use_container_width=True, hide_index=True)


def _build_model_comparison_table() -> None:
    """SECTION 3: Model Comparison Table - Show model performance metrics."""
    latest_results = st.session_state.latest_ensemble_results
    
    if not latest_results:
        st.info("No model results available yet.")
        return
    
    # Compute model performance metrics
    model_names = st.session_state.model_manager.get_model_names()
    model_stats = {name: {'scores': [], 'variances': []} for name in model_names}
    
    # Collect scores from all users
    for user_id, result in latest_results.items():
        for model_name, score in result.individual_scores.items():
            if model_name in model_stats:
                model_stats[model_name]['scores'].append(score.normalized_score)
    
    # Compute performance metrics
    comparison_data = []
    for model_name, stats in model_stats.items():
        scores = stats['scores']
        if len(scores) < 2:
            continue
            
        avg_score = np.mean(scores)
        variance = np.var(scores)
        
        # Compute stability (coefficient of variation)
        if avg_score > 0:
            stability = 1.0 / (1.0 + np.std(scores) / avg_score)
        else:
            stability = 0.0
        
        comparison_data.append({
            'Model': model_name.replace('_', ' ').title(),
            'Avg Score': round(avg_score, 3),
            'Variance': round(variance, 4),
            'Stability': round(stability, 3),
            'Score': round(variance * stability, 4),  # Combined metric
        })
    
    if not comparison_data:
        st.info("Insufficient data for model comparison.")
        return
    
    # Sort by combined score (variance * stability) descending
    comparison_data.sort(key=lambda x: x['Score'], reverse=True)
    
    # Mark best model
    if comparison_data:
        comparison_data[0]['Selected'] = '✅ BEST'
        for item in comparison_data[1:]:
            item['Selected'] = ''
    
    df = pd.DataFrame(comparison_data)
    
    # Highlight best model
    def highlight_best(row):
        if row['Selected'] == '✅ BEST':
            return ['background-color: rgba(34, 197, 94, 0.3)'] * len(row)
        return [''] * len(row)
    
    styled_df = df.style.apply(highlight_best, axis=1)
    st.dataframe(styled_df, use_container_width=True, hide_index=True)
    
    # Show selection criteria
    st.markdown("""
    **Selection Criteria:** Best model = highest (variance × stability)
    - High variance = better separation between users
    - High stability = consistent scoring
    """)


def _build_final_decision() -> None:
    """SECTION 4: Final Decision - Display best model selected."""
    latest_results = st.session_state.latest_ensemble_results
    model_manager = st.session_state.model_manager
    
    if not latest_results or not model_manager.is_trained():
        st.info("No decision available yet.")
        return
    
    # Get best model based on comparison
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
        
        # Display decision in prominent box
        st.markdown(f"""
        <div style="
            background: rgba(34, 197, 94, 0.1);
            border: 2px solid #22c55e;
            border-radius: 12px;
            padding: 20px;
            margin: 16px 0;
        ">
            <h3 style="margin: 0 0 12px 0; color: #22c55e;">✅ Model Selected: {best_display}</h3>
            <p style="margin: 0; color: white; font-size: 16px;">
                <b>Reason:</b> {best_display} selected due to highest variance and stable anomaly detection performance.
            </p>
            <p style="margin: 8px 0 0 0; color: rgba(255,255,255,0.7); font-size: 14px;">
                Variance score: {model_scores[best_model]:.4f} (highest among {len(model_scores)} models)
            </p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.info("Unable to determine best model - insufficient data")


def _build_evaluation_metrics() -> None:
    """Build evaluation metrics section."""
    evaluation_engine = st.session_state.evaluation_engine
    
    if not st.session_state.latest_ensemble_results:
        st.info("No data available for evaluation metrics.")
        return

    st.subheader("🔍 Evaluation Metrics")
    
    # Compute comprehensive metrics
    metrics = evaluation_engine.compute_comprehensive_metrics()
    
    # Display metrics in columns
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Score Variance", f"{metrics.score_variance:.4f}")
    
    with col2:
        st.metric("Model Agreement", f"{metrics.model_agreement:.3f}")
    
    with col3:
        st.metric("Detection Rate", f"{metrics.detection_rate:.3f}")
    
    with col4:
        st.metric("False Positive Rate", f"{metrics.false_positive_rate:.3f}")
    
    # Ensemble performance
    if metrics.ensemble_performance:
        st.markdown("### Ensemble Method Performance")
        ensemble_df = pd.DataFrame([
            {'Method': method, 'Accuracy': f"{accuracy:.3f}"}
            for method, accuracy in metrics.ensemble_performance.items()
        ])
        st.dataframe(ensemble_df, use_container_width=True)
    
    # User stability
    if metrics.stability:
        st.markdown("### User Score Stability")
        stability_data = [
            {'User': user_id, 'Stability': f"{stability:.3f}"}
            for user_id, stability in metrics.stability.items()
        ]
        stability_df = pd.DataFrame(stability_data)
        st.dataframe(stability_df, use_container_width=True)


def _build_model_trends() -> None:
    """Build clean timeline visualization for selected user."""
    evaluation_engine = st.session_state.evaluation_engine
    model_names = st.session_state.model_manager.get_model_names()
    
    if not st.session_state.history:
        st.info("No user activity observed yet.")
        return

    st.subheader("📉 Risk Timeline")
    
    users = sorted(st.session_state.history.keys())
    selected_user = st.selectbox("Select user for timeline analysis", users)
    
    if selected_user:
        # Get trend data for ensemble
        ensemble_trends = evaluation_engine.get_user_score_trends(selected_user)
        
        if ensemble_trends['timestamps'] and ensemble_trends['scores']:
            # Create timeline data
            timeline_df = pd.DataFrame({
                'Timestamp': ensemble_trends['timestamps'],
                'Risk Score': ensemble_trends['scores']
            })
            
            # Add color coding based on risk level
            colors = []
            for score in ensemble_trends['scores']:
                if score >= 0.7:
                    colors.append('#ef4444')  # red
                elif score >= 0.3:
                    colors.append('#f59e0b')  # amber
                else:
                    colors.append('#22c55e')  # green
            
            # Create clean timeline chart
            fig = go.Figure()
            
            fig.add_trace(go.Scatter(
                x=timeline_df['Timestamp'],
                y=timeline_df['Risk Score'],
                mode='lines+markers',
                name='Risk Score',
                line=dict(color='#6366f1', width=2),
                marker=dict(
                    color=colors,
                    size=8,
                    line=dict(color='white', width=1)
                ),
                hovertemplate='<b>Time:</b> %{x}<br><b>Risk Score:</b> %{y:.3f}<extra></extra>'
            ))
            
            # Add risk level zones
            fig.add_hline(y=0.7, line_dash="dash", line_color="#ef4444", annotation_text="High Risk")
            fig.add_hline(y=0.3, line_dash="dash", line_color="#f59e0b", annotation_text="Medium Risk")
            
            fig.update_layout(
                title=f'Risk Timeline - {selected_user[:8]}...' if len(selected_user) > 8 else f'Risk Timeline - {selected_user}',
                xaxis_title='Time',
                yaxis_title='Risk Score',
                yaxis=dict(range=[0, 1]),
                height=400,
                showlegend=True,
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color='white')
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Add explanation panel below timeline
            _build_explanation_panel(selected_user)
            
        else:
            st.info(f"No timeline data available for {selected_user}")


def _build_explanation_panel(user_id: str) -> None:
    """Build explanation panel showing entropy, privilege drift, and anomaly reasons."""
    st.subheader("🔍 Anomaly Explanation")
    
    # Get user features from history
    user_history = st.session_state.history.get(user_id, [])
    if not user_history:
        st.info("No feature data available for explanation.")
        return
    
    latest_features = user_history[-1]
    
    # Get latest ensemble result
    latest_result = st.session_state.latest_ensemble_results.get(user_id)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📊 Current Features")
        
        # Feature display with color coding
        features_data = {
            'Access Frequency': latest_features.access_frequency,
            'Resource Diversity': latest_features.resource_diversity,
            'Resource Entropy': round(latest_features.resource_entropy, 3),
            'Privilege Drift': round(latest_features.privilege_drift_index, 3)
        }
        
        for feature, value in features_data.items():
            # Color code based on thresholds
            if 'Frequency' in feature and value > 20:
                color = '#ef4444'
            elif 'Diversity' in feature and value > 10:
                color = '#ef4444'
            elif 'Entropy' in feature and value > 2.0:
                color = '#ef4444'
            elif 'Drift' in feature and value > 1.0:
                color = '#ef4444'
            elif 'Frequency' in feature and value > 10:
                color = '#f59e0b'
            elif 'Diversity' in feature and value > 6:
                color = '#f59e0b'
            elif 'Entropy' in feature and value > 1.5:
                color = '#f59e0b'
            elif 'Drift' in feature and value > 0.5:
                color = '#f59e0b'
            else:
                color = '#22c55e'
            
            st.markdown(f"""
            <div style="
                display: flex;
                justify-content: space-between;
                align-items: center;
                background: rgba(255,255,255,0.05);
                padding: 8px 12px;
                border-radius: 6px;
                margin: 4px 0;
                border-left: 4px solid {color};
            ">
                <span style="color: rgba(255,255,255,0.8); font-size: 13px;">{feature}</span>
                <span style="color: white; font-weight: bold; font-size: 14px;">{value}</span>
            </div>
            """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("### ⚠️ Anomaly Analysis")
        
        if latest_result:
            # Generate explanation if available
            if hasattr(st.session_state, 'explanation_engine'):
                try:
                    explanation = st.session_state.explanation_engine.explain_anomaly(
                        latest_features, latest_result, user_history
                    )
                    
                    st.markdown(f"**Anomaly Type:** {explanation.anomaly_type.replace('_', ' ').title()}")
                    st.markdown(f"**Severity:** {explanation.severity.upper()}")
                    st.markdown(f"**Confidence:** {explanation.confidence:.1%}")
                    
                    # Show top contributing factors
                    if explanation.contributing_factors:
                        st.markdown("**Key Factors:**")
                        for factor in explanation.contributing_factors[:3]:  # Show top 3
                            st.markdown(f"• {factor}")
                    
                    # Show top recommendations
                    if explanation.recommended_actions:
                        st.markdown("**Recommended Actions:**")
                        for action in explanation.recommended_actions[:2]:  # Show top 2
                            st.markdown(f"🔸 {action}")
                            
                except Exception as e:
                    logger.error(f"Explanation generation failed: {e}")
                    st.info("Explanation generation temporarily unavailable")
            else:
                # Basic analysis without explanation engine
                risk_score = latest_result.ensemble_score
                if risk_score >= 0.7:
                    st.markdown("🚨 **High Risk Detected**")
                    st.markdown("Multiple anomaly indicators present")
                elif risk_score >= 0.3:
                    st.markdown("⚠️ **Medium Risk**")
                    st.markdown("Some behavioral deviations observed")
                else:
                    st.markdown("✅ **Low Risk**")
                    st.markdown("Behavior within normal parameters")
                
                # Show model consensus
                anomaly_votes = sum(1 for score in latest_result.individual_scores.values() if score.is_anomaly)
                total_models = len(latest_result.individual_scores)
                consensus_ratio = anomaly_votes / total_models if total_models > 0 else 0
                
                st.markdown(f"**Model Consensus:** {anomaly_votes}/{total_models} models detect anomaly")
                st.markdown(f"**Agreement Level:** {consensus_ratio:.1%}")
        else:
            st.info("No anomaly analysis available")


def _build_model_configuration() -> None:
    """Build model configuration interface."""
    st.subheader("⚙️ Model Configuration")
    
    model_manager = st.session_state.model_manager
    
    # Display current configuration
    st.markdown("### Current Model Settings")
    
    config_data = {
        'Setting': ['Contamination', 'Anomaly Threshold', 'Active Models'],
        'Value': [
            model_manager.contamination,
            model_manager.anomaly_threshold,
            len(model_manager.get_model_names())
        ]
    }
    config_df = pd.DataFrame(config_data)
    st.dataframe(config_df, use_container_width=True)
    
    # Display active models
    st.markdown("### Active Models")
    for model_name in model_manager.get_model_names():
        st.markdown(f"- {model_name.replace('_', ' ').title()}")
    
    # Model weights (if configured)
    if model_manager.model_weights:
        st.markdown("### Model Weights")
        weights_df = pd.DataFrame([
            {'Model': model, 'Weight': weight}
            for model, weight in model_manager.model_weights.items()
        ])
        st.dataframe(weights_df, use_container_width=True)


def main() -> None:
    """Main function for multi-model dashboard."""
    st.set_page_config(
        page_title="Multi-Model Insider Threat Dashboard",
        layout="wide",
    )

    _apply_ui_theme()

    # Authentication
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False
        st.session_state.user_role = None
        st.session_state.username = None

    if not st.session_state.authenticated:
        st.title("🔐 Multi-Model Insider Threat Monitor - Login")
        
        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submit = st.form_submit_button("Login")
            
            if submit:
                user_list = DEFAULT_USERS.split(",")
                auth_success = False
                for user_entry in user_list:
                    try:
                        u, h, r = user_entry.split(":")
                        if u == username and verify_password(password, h):
                            st.session_state.authenticated = True
                            st.session_state.user_role = r
                            st.session_state.username = u
                            auth_success = True
                            break
                    except ValueError:
                        continue
                
                if auth_success:
                    st.success(f"Logged in as {username} ({st.session_state.user_role})")
                    st.rerun()
                else:
                    st.error("Invalid username or password")
        return

    # Sidebar
    if st.sidebar.button("Logout"):
        st.session_state.authenticated = False
        st.session_state.user_role = None
        st.session_state.username = None
        st.rerun()

    _init_state()

    if "user_identity_map" not in st.session_state:
        st.session_state.user_identity_map = {}

    st.title("🤖 Multi-Model Real-Time Insider Threat Monitoring")
    st.caption(f"Streaming from log file: `{LOG_FILE_PATH}`")
    
    page = st.sidebar.radio(
        "Navigation",
        options=["🎯 Risk Dashboard", "📈 Timeline Analysis", "⚙️ Configuration"],
        index=0,
    )

    # Process events
    _process_new_events()

    # Risk Dashboard page
    if page == "🎯 Risk Dashboard":
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        col_a, col_b, col_c, col_d = st.columns(4)
        with col_a:
            st.metric("Events processed", int(st.session_state.processed_event_count))
        with col_b:
            st.metric("Users tracked", len(st.session_state.history))
        with col_c:
            st.metric("Models trained", "Yes" if st.session_state.models_trained else "No")
        with col_d:
            alerts = sum(1 for result in st.session_state.latest_ensemble_results.values() if result.is_anomaly)
            st.metric("Active alerts", int(alerts))
        st.markdown('</div>', unsafe_allow_html=True)

        if not st.session_state.models_trained:
            collected = len(st.session_state.baseline_features)
            st.info(
                f"🔄 Training multi-model system "
                f"({collected}/{BASELINE_MIN_SAMPLES} feature snapshots)..."
            )
        
        _build_multi_model_overview()

    # Timeline Analysis page
    elif page == "📈 Timeline Analysis":
        _build_model_trends()

    # Configuration page
    elif page == "⚙️ Configuration":
        _build_model_configuration()


if __name__ == "__main__":
    main()
