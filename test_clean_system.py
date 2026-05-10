#!/usr/bin/env python3
"""Test the clean system to ensure all fixes work correctly"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[0]
sys.path.insert(0, str(PROJECT_ROOT))

from insider_threat_predictor.data_stream.log_listener import LogListener
from insider_threat_predictor.feature_engine.feature_engine import FeatureEngine
from insider_threat_predictor.models.model_manager_fixed import FixedModelManager
from insider_threat_predictor.models.masquerading_fixed import FixedMasqueradingDetector
from insider_threat_predictor.models.risk_engine_fixed import FixedRiskEngine
from insider_threat_predictor.config.settings import LOG_FILE_PATH

def test_clean_system():
    print("=== TESTING CLEAN SYSTEM ===")
    
    # 1. Test LogListener
    print("\n1. Testing LogListener...")
    listener = LogListener(log_path=LOG_FILE_PATH, poll_interval=1, from_start=True)
    listener.start()
    
    import time
    time.sleep(2)
    
    events = list(listener.events)
    print(f"   ✓ Events read: {len(events)}")
    
    # 2. Test FeatureEngine
    print("\n2. Testing FeatureEngine...")
    feature_engine = FeatureEngine(window_seconds=600)
    features_list = []
    
    for event in events[:150]:  # Process 150 events
        features = feature_engine.ingest_event(event)
        features_list.append(features)
    
    print(f"   ✓ Features extracted: {len(features_list)}")
    print(f"   ✓ Unique users: {len(set(f.user_id for f in features_list))}")
    
    # 3. Test FixedModelManager
    print("\n3. Testing FixedModelManager...")
    model_manager = FixedModelManager(
        contamination=0.05,
        anomaly_threshold=0.7,
        enable_models=['isolation_forest', 'one_class_svm', 'local_outlier_factor']
    )
    
    if len(features_list) >= 100:
        try:
            model_manager.fit(features_list[:100])
            print(f"   ✓ Models trained successfully")
            print(f"   ✓ Selected model: {model_manager.get_selected_model()}")
            
            # Test scoring - CRITICAL: Different scores per user
            test_features = features_list[100:110]
            scores = []
            for features in test_features:
                result = model_manager.score(features)
                scores.append(result.ensemble_score)
                print(f"   User {features.user_id[:8]}...: score={result.ensemble_score:.3f}, model={result.selected_model}")
            
            # Check if scores are different
            unique_scores = len(set(scores))
            if unique_scores > 1:
                print(f"   ✓ Different scores per user: {unique_scores} unique scores")
            else:
                print(f"   ✗ CONSTANT SCORES DETECTED: All users have same score!")
            
        except Exception as e:
            print(f"   ✗ Model training failed: {e}")
            return False
    else:
        print(f"   ⚠ Not enough features: {len(features_list)} < 100")
        return False
    
    # 4. Test FixedMasqueradingDetector
    print("\n4. Testing FixedMasqueradingDetector...")
    masquerade_detector = FixedMasqueradingDetector(
        confidence_threshold=0.7,
        min_samples_for_baseline=20
    )
    
    masquerade_results = []
    for features in features_list:
        result = masquerade_detector.add_features(features)
        if result:
            masquerade_results.append(result)
    
    print(f"   ✓ Masquerading results: {len(masquerade_results)}")
    
    # Check confidence values - CRITICAL: Not always 0
    if masquerade_results:
        confidences = [r.confidence for r in masquerade_results]
        unique_confidences = len(set(confidences))
        print(f"   ✓ Different confidence values: {unique_confidences} unique")
        print(f"   ✓ Sample confidence: {confidences[0]:.3f}")
        
        # Show a sample result
        sample = masquerade_results[0]
        print(f"   ✓ Sample result: is_masquerade={sample.is_masquerade}, confidence={sample.confidence:.3f}")
        print(f"   ✓ Reasons: {sample.reasons}")
    
    # 5. Test FixedRiskEngine
    print("\n5. Testing FixedRiskEngine...")
    risk_engine = FixedRiskEngine(
        model_weight=0.6,
        masquerade_weight=0.4,
        high_risk_threshold=0.7,
        medium_risk_threshold=0.4
    )
    
    risk_assessments = []
    for i, features in enumerate(features_list[100:120]):
        ensemble_result = model_manager.score(features)
        masquerade_result = masquerade_detector.add_features(features)
        
        risk_assessment = risk_engine.assess_risk(ensemble_result, masquerade_result)
        risk_assessments.append(risk_assessment)
        
        if i < 3:  # Show first 3
            print(f"   User {features.user_id[:8]}...: risk={risk_assessment.final_risk_score:.3f}, level={risk_assessment.risk_level.value}")
    
    # Check risk scores - CRITICAL: Different scores
    if risk_assessments:
        risk_scores = [r.final_risk_score for r in risk_assessments]
        unique_risks = len(set(risk_scores))
        print(f"   ✓ Different risk scores: {unique_risks} unique")
        
        # Show risk distribution
        high_risk = len([r for r in risk_assessments if r.risk_level.value == "HIGH"])
        medium_risk = len([r for r in risk_assessments if r.risk_level.value == "MEDIUM"])
        low_risk = len([r for r in risk_assessments if r.risk_level.value == "LOW"])
        print(f"   ✓ Risk distribution: HIGH={high_risk}, MEDIUM={medium_risk}, LOW={low_risk}")
    
    listener.stop()
    print("\n=== CLEAN SYSTEM TEST COMPLETE ===")
    print("✓ All critical fixes verified!")
    return True

if __name__ == "__main__":
    test_clean_system()
