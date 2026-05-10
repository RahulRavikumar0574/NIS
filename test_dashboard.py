#!/usr/bin/env python3
"""Quick test to check if dashboard components are working"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[0]
sys.path.insert(0, str(PROJECT_ROOT))

from insider_threat_predictor.data_stream.log_listener import LogListener
from insider_threat_predictor.feature_engine.feature_engine import FeatureEngine
from insider_threat_predictor.models.model_manager import ModelManager
from insider_threat_predictor.models.risk_engine import RiskEngine
from insider_threat_predictor.config.settings import LOG_FILE_PATH

def test_pipeline():
    print("=== Testing Security Pipeline ===")
    
    # 1. Test LogListener
    print("\n1. Testing LogListener...")
    listener = LogListener(log_path=LOG_FILE_PATH, poll_interval=1, from_start=True)
    listener.start()
    
    import time
    time.sleep(2)  # Give it time to read
    
    events = list(listener.events)
    print(f"   ✓ Events read: {len(events)}")
    
    # 2. Test FeatureEngine
    print("\n2. Testing FeatureEngine...")
    feature_engine = FeatureEngine(window_seconds=600)
    features_list = []
    
    for i, event in enumerate(events[:100]):  # Process first 100 events
        features = feature_engine.ingest_event(event)
        features_list.append(features)
        if i % 20 == 0:
            print(f"   Processed {i+1} events...")
    
    print(f"   ✓ Features extracted: {len(features_list)}")
    
    # 3. Check unique users
    unique_users = set(f.user_id for f in features_list)
    print(f"   ✓ Unique users: {len(unique_users)}")
    
    # 4. Test ModelManager training
    print("\n3. Testing ModelManager training...")
    model_manager = ModelManager(
        contamination=0.05,
        anomaly_threshold=0.7,
        enable_models=['isolation_forest', 'one_class_svm', 'local_outlier_factor']
    )
    
    if len(features_list) >= 100:
        try:
            model_manager.fit(features_list[:100])  # Use first 100 for training
            print(f"   ✓ Models trained successfully")
            print(f"   ✓ Active models: {model_manager.get_model_names()}")
        except Exception as e:
            print(f"   ✗ Model training failed: {e}")
            return False
    else:
        print(f"   ⚠ Not enough features for training (need 100, have {len(features_list)})")
        return False
    
    # 5. Test scoring
    print("\n4. Testing model scoring...")
    if len(features_list) > 100:
        test_features = features_list[100:110]  # Test on next 10
        for i, features in enumerate(test_features):
            try:
                result = model_manager.score(features)
                print(f"   ✓ User {features.user_id}: score={result.ensemble_score:.3f}")
            except Exception as e:
                print(f"   ✗ Scoring failed for user {features.user_id}: {e}")
    
    # 6. Test RiskEngine
    print("\n5. Testing RiskEngine...")
    risk_engine = RiskEngine(contamination=0.05, risk_threshold=0.7)
    
    if len(features_list) >= 100:
        try:
            risk_engine.fit(features_list[:100])
            print(f"   ✓ RiskEngine trained")
            
            # Test scoring
            test_features = features_list[100:105]
            for features in test_features:
                risk_score = risk_engine.score(features)
                print(f"   ✓ User {features.user_id}: risk={risk_score.risk:.3f}")
        except Exception as e:
            print(f"   ✗ RiskEngine failed: {e}")
    
    listener.stop()
    print("\n=== Pipeline Test Complete ===")
    return True

if __name__ == "__main__":
    test_pipeline()
