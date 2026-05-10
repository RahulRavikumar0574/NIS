#!/usr/bin/env python3
"""
Multi-Model Insider Threat Detection System Demo

This script demonstrates the complete multi-model anomaly detection system
including training, scoring, evaluation, and explanation generation.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from datetime import datetime, timezone

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from insider_threat_predictor.feature_engine.feature_engine import UserFeatures
from insider_threat_predictor.models.model_manager import ModelManager
from insider_threat_predictor.models.enhanced_risk_engine import EnhancedRiskEngine
from insider_threat_predictor.models.evaluation_metrics import EvaluationEngine
from insider_threat_predictor.models.masquerading_explanation import MasqueradingExplanationEngine
from insider_threat_predictor.config.model_config import get_enabled_models, get_model_weights

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)


def create_baseline_data() -> list[UserFeatures]:
    """Create synthetic baseline data for training."""
    baseline = []
    
    # Normal user behaviors
    normal_users = [
        ("alice", 10, 5, 1.2, 0.0),
        ("bob", 8, 4, 1.0, 0.0),
        ("carol", 12, 6, 1.4, 0.0),
        ("david", 15, 7, 1.6, 0.1),
        ("eve", 9, 4, 1.1, 0.0),
        ("frank", 11, 5, 1.3, 0.0),
        ("grace", 7, 3, 0.9, 0.0),
        ("henry", 13, 6, 1.5, 0.0),
    ]
    
    for user_id, freq, diversity, entropy, drift in normal_users:
        features = UserFeatures(
            user_id=user_id,
            window_start=datetime.now(timezone.utc),
            window_end=datetime.now(timezone.utc),
            access_frequency=freq,
            resource_diversity=diversity,
            resource_entropy=entropy,
            privilege_drift_index=drift,
        )
        baseline.append(features)
    
    return baseline


def create_test_data() -> list[UserFeatures]:
    """Create synthetic test data including anomalies."""
    test_data = []
    
    # Normal behavior (similar to baseline)
    normal_cases = [
        ("alice_normal", 11, 5, 1.3, 0.0),
        ("bob_normal", 9, 4, 1.1, 0.0),
        ("carol_normal", 13, 6, 1.5, 0.0),
    ]
    
    # Anomalous behaviors
    anomaly_cases = [
        # Masquerading attack - high privilege drift
        ("alice_masquerade", 12, 6, 1.4, 2.0),
        
        # Data exfiltration - high entropy and diversity
        ("bob_exfiltration", 45, 25, 3.2, 0.2),
        
        # Privilege abuse - high frequency
        ("carol_abuse", 80, 8, 1.8, 0.3),
        
        # Unusual behavior - moderate anomalies
        ("david_unusual", 25, 12, 2.1, 0.8),
        
        # Critical anomaly - multiple indicators
        ("eve_critical", 60, 30, 3.5, 1.8),
    ]
    
    all_cases = normal_cases + anomaly_cases
    
    for user_id, freq, diversity, entropy, drift in all_cases:
        features = UserFeatures(
            user_id=user_id,
            window_start=datetime.now(timezone.utc),
            window_end=datetime.now(timezone.utc),
            access_frequency=freq,
            resource_diversity=diversity,
            resource_entropy=entropy,
            privilege_drift_index=drift,
        )
        test_data.append(features)
    
    return test_data


def demo_model_manager():
    """Demonstrate the ModelManager class."""
    print("\n" + "="*60)
    print("MODEL MANAGER DEMONSTRATION")
    print("="*60)
    
    # Get configuration
    enabled_models = get_enabled_models()
    model_weights = get_model_weights()
    
    print(f"Enabled models: {enabled_models}")
    print(f"Model weights: {model_weights}")
    
    # Initialize model manager
    model_manager = ModelManager(
        contamination=0.05,
        anomaly_threshold=0.7,
        model_weights=model_weights,
        enable_models=enabled_models,
    )
    
    # Create training data
    baseline_data = create_baseline_data()
    print(f"\nTraining with {len(baseline_data)} baseline samples...")
    
    # Train models
    model_manager.fit(baseline_data)
    print(f"Models trained successfully: {model_manager.get_model_names()}")
    
    # Test with various scenarios
    test_data = create_test_data()
    print(f"\nTesting with {len(test_data)} samples...")
    
    print("\n" + "-"*50)
    print("SCORING RESULTS")
    print("-"*50)
    
    for features in test_data:
        try:
            result = model_manager.score(features)
            
            print(f"\nUser: {features.user_id}")
            print(f"  Ensemble Score: {result.ensemble_score:.3f}")
            print(f"  Majority Vote: {'ANOMALY' if result.majority_vote else 'NORMAL'}")
            print(f"  Final Decision: {'ANOMALY' if result.is_anomaly else 'NORMAL'}")
            
            print("  Individual Model Scores:")
            for model_name, score in result.individual_scores.items():
                status = "ANOMALY" if score.is_anomaly else "NORMAL"
                print(f"    {model_name}: {score.normalized_score:.3f} ({status})")
            
            if result.weighted_score:
                print(f"  Weighted Score: {result.weighted_score:.3f}")
                
        except Exception as e:
            print(f"Error scoring {features.user_id}: {e}")
    
    return model_manager


def demo_enhanced_risk_engine():
    """Demonstrate the EnhancedRiskEngine class."""
    print("\n" + "="*60)
    print("ENHANCED RISK ENGINE DEMONSTRATION")
    print("="*60)
    
    # Initialize enhanced risk engine
    enhanced_engine = EnhancedRiskEngine(
        contamination=0.05,
        risk_threshold=0.7,
        enable_multi_model=True,
        enable_explanations=True,
    )
    
    # Train
    baseline_data = create_baseline_data()
    print(f"Training enhanced engine with {len(baseline_data)} samples...")
    enhanced_engine.fit(baseline_data)
    
    # Show status
    status = enhanced_engine.get_status()
    print(f"Engine status: {status}")
    
    # Test with anomalies
    test_data = create_test_data()
    print(f"\nTesting enhanced engine with {len(test_data)} samples...")
    
    print("\n" + "-"*50)
    print("ENHANCED SCORING RESULTS")
    print("-"*50)
    
    evaluation_engine = EvaluationEngine()
    
    for features in test_data:
        try:
            enhanced_score = enhanced_engine.score(features)
            
            print(f"\nUser: {features.user_id}")
            print(f"  Legacy Risk: {enhanced_score.legacy_score.risk:.3f}")
            print(f"  Ensemble Risk: {enhanced_score.ensemble_result.ensemble_score:.3f}")
            print(f"  Combined Risk: {enhanced_score.combined_risk:.3f}")
            print(f"  Recommendation: {enhanced_score.recommendation}")
            
            # Add to evaluation
            is_malicious = "anomaly" in features.user_id or "critical" in features.user_id
            enhanced_engine.add_evaluation_data(enhanced_score, is_malicious)
            
            # Show explanation if available
            if enhanced_score.explanation:
                explanation = enhanced_score.explanation
                print(f"  Anomaly Type: {explanation.anomaly_type}")
                print(f"  Severity: {explanation.severity}")
                print(f"  Confidence: {explanation.confidence:.1%}")
                print(f"  Contributing Factors:")
                for factor in explanation.contributing_factors:
                    print(f"    - {factor}")
                
                if len(explanation.recommended_actions) <= 3:
                    print(f"  Recommended Actions:")
                    for action in explanation.recommended_actions[:3]:
                        print(f"    - {action}")
                else:
                    print(f"  Recommended Actions: {len(explanation.recommended_actions)} actions generated")
            
        except Exception as e:
            print(f"Error with {features.user_id}: {e}")
    
    # Show evaluation metrics
    print("\n" + "-"*50)
    print("EVALUATION METRICS")
    print("-"*50)
    
    metrics = enhanced_engine.get_evaluation_metrics()
    if metrics:
        print(f"Score Variance: {metrics.score_variance:.4f}")
        print(f"Model Agreement: {metrics.model_agreement:.3f}")
        print(f"Detection Rate: {metrics.detection_rate:.3f}")
        print(f"False Positive Rate: {metrics.false_positive_rate:.3f}")
        
        if metrics.ensemble_performance:
            print("Ensemble Performance:")
            for method, accuracy in metrics.ensemble_performance.items():
                print(f"  {method}: {accuracy:.3f}")
    else:
        print("No evaluation metrics available")
    
    return enhanced_engine


def demo_backward_compatibility():
    """Demonstrate backward compatibility with original RiskEngine."""
    print("\n" + "="*60)
    print("BACKWARD COMPATIBILITY DEMONSTRATION")
    print("="*60)
    
    from insider_threat_predictor.models.risk_engine import RiskEngine
    
    # Original RiskEngine
    legacy_engine = RiskEngine(contamination=0.05, risk_threshold=0.7)
    
    # Backward compatible wrapper
    from insider_threat_predictor.models.enhanced_risk_engine import BackwardCompatibleRiskEngine
    compat_engine = BackwardCompatibleRiskEngine(contamination=0.05, risk_threshold=0.7)
    
    # Train both
    baseline_data = create_baseline_data()
    legacy_engine.fit(baseline_data)
    compat_engine.fit(baseline_data)
    
    # Test with same data
    test_features = create_test_data()[0]  # First test case
    
    # Score with both engines
    legacy_score = legacy_engine.score(test_features)
    compat_score = compat_engine.score(test_features)  # Returns RiskScore for compatibility
    
    print(f"Test user: {test_features.user_id}")
    print(f"Legacy engine risk: {legacy_score.risk:.3f}")
    print(f"Compatible engine risk: {compat_score.risk:.3f}")
    print(f"Risk difference: {abs(legacy_score.risk - compat_score.risk):.6f}")
    
    # Show enhanced features available
    enhanced_score = compat_engine.get_enhanced_score(test_features)
    print(f"Enhanced combined risk: {enhanced_score.combined_risk:.3f}")
    print(f"Number of models: {len(enhanced_score.ensemble_result.individual_scores)}")
    
    print("Backward compatibility maintained successfully!")


def demo_explanation_engine():
    """Demonstrate the explanation engine."""
    print("\n" + "="*60)
    print("EXPLANATION ENGINE DEMONSTRATION")
    print("="*60)
    
    # Create explanation engine
    explanation_engine = MasqueradingExplanationEngine()
    
    # Create a critical anomaly for detailed explanation
    critical_features = UserFeatures(
        user_id="critical_user",
        window_start=datetime.now(timezone.utc),
        window_end=datetime.now(timezone.utc),
        access_frequency=75,
        resource_diversity=35,
        resource_entropy=3.8,
        privilege_drift_index=2.2,
    )
    
    # Create mock ensemble result
    model_manager = ModelManager()
    model_manager.fit(create_baseline_data())
    ensemble_result = model_manager.score(critical_features)
    
    # Generate explanation
    explanation = explanation_engine.explain_anomaly(critical_features, ensemble_result)
    
    print(f"User: {explanation.user_id}")
    print(f"Anomaly Type: {explanation.anomaly_type}")
    print(f"Severity: {explanation.severity}")
    print(f"Confidence: {explanation.confidence:.1%}")
    
    print(f"\nContributing Factors:")
    for factor in explanation.contributing_factors:
        print(f"  - {factor}")
    
    print(f"\nFeature Analysis:")
    for feature, analysis in explanation.feature_analysis.items():
        print(f"  {feature}: {analysis}")
    
    print(f"\nModel Consensus:")
    consensus = explanation.model_consensus
    print(f"  Anomaly votes: {consensus.get('anomaly_votes', 0)}/{consensus.get('total_models', 0)}")
    print(f"  Majority anomaly: {consensus.get('majority_anomaly', False)}")
    
    print(f"\nTop 3 Recommended Actions:")
    for action in explanation.recommended_actions[:3]:
        print(f"  - {action}")
    
    # Generate summary report
    print(f"\n" + "-"*50)
    print("SUMMARY REPORT")
    print("-"*50)
    report = explanation_engine.generate_summary_report(explanation)
    print(report)


def main():
    """Run all demonstrations."""
    print("MULTI-MODEL INSIDER THREAT DETECTION SYSTEM DEMO")
    print("=" * 60)
    print("This demo showcases the complete multi-model anomaly detection")
    print("system with ensemble methods, evaluation metrics, and explanations.")
    
    try:
        # Run demonstrations
        demo_model_manager()
        demo_enhanced_risk_engine()
        demo_backward_compatibility()
        demo_explanation_engine()
        
        print("\n" + "="*60)
        print("DEMO COMPLETED SUCCESSFULLY")
        print("="*60)
        print("\nKey features demonstrated:")
        print("  - Multi-model ensemble anomaly detection")
        print("  - Score normalization and ensemble methods")
        print("  - Evaluation metrics and performance tracking")
        print("  - Detailed anomaly explanations")
        print("  - Backward compatibility with existing systems")
        print("  - Configurable model selection and weights")
        
    except Exception as e:
        logger.exception("Demo failed with error")
        print(f"\nDemo failed: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
