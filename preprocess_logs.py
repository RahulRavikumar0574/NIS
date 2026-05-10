#!/usr/bin/env python3
"""Pre-process logs to get data into the dashboard faster"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[0]
sys.path.insert(0, str(PROJECT_ROOT))

from insider_threat_predictor.data_stream.log_listener import LogListener
from insider_threat_predictor.feature_engine.feature_engine import FeatureEngine
from insider_threat_predictor.models.model_manager import ModelManager
from insider_threat_predictor.models.risk_engine import RiskEngine
from insider_threat_predictor.models.behavioral_profiler import BehavioralProfiler
from insider_threat_predictor.security.decision_engine import SecurityDecisionEngine
from insider_threat_predictor.security.risk_auth import RiskBasedAuth
from insider_threat_predictor.config.settings import LOG_FILE_PATH

def main():
    print("=== Pre-processing logs for dashboard ===")
    
    # Initialize components
    listener = LogListener(log_path=LOG_FILE_PATH, poll_interval=1, from_start=True)
    feature_engine = FeatureEngine(window_seconds=600)
    model_manager = ModelManager(
        contamination=0.05,
        anomaly_threshold=0.7,
        enable_models=['isolation_forest', 'one_class_svm', 'local_outlier_factor']
    )
    risk_engine = RiskEngine(contamination=0.05, risk_threshold=0.7)
    behavioral_profiler = BehavioralProfiler(
        profile_store_path=Path("behavioral_profiles.json"),
        min_samples_for_profile=20,
        deviation_threshold=2.0,
        masquerade_threshold=0.7
    )
    
    listener.start()
    
    import time
    time.sleep(2)  # Give it time to read
    
    events = list(listener.events)
    print(f"Read {len(events)} events")
    
    # Process events and extract features
    features_list = []
    for i, event in enumerate(events):
        features = feature_engine.ingest_event(event)
        features_list.append(features)
        
        # Add to behavioral profiler
        behavioral_profiler.add_features(features)
        
        if i % 50 == 0:
            print(f"Processed {i+1}/{len(events)} events...")
    
    print(f"Extracted {len(features_list)} features")
    
    # Train models if we have enough data
    if len(features_list) >= 100:
        print("\nTraining models...")
        
        # Train ModelManager
        model_manager.fit(features_list[:100])
        print(f"✓ ModelManager trained with {len(model_manager.get_model_names())} models")
        
        # Train RiskEngine  
        risk_engine.fit(features_list[:100])
        print("✓ RiskEngine trained")
        
        # Save behavioral profiles
        behavioral_profiler.save_profiles()
        print("✓ Behavioral profiles saved")
        
        # Test scoring on remaining data
        print("\nTesting scoring...")
        risk_auth = RiskBasedAuth(
            risk_threshold=0.7,
            high_risk_threshold=0.85,
            audit_log_path=Path("risk_auth.log")
        )
        decision_engine = SecurityDecisionEngine(
            model_manager=model_manager,
            risk_engine=risk_engine,
            behavioral_profiler=behavioral_profiler,
            risk_auth=risk_auth
        )
        
        for i, features in enumerate(features_list[100:120]):  # Test on 20 samples
            decision = decision_engine.evaluate_user(features.user_id, features)
            if i < 5:  # Show first 5
                print(f"User {features.user_id}: risk={decision.final_risk_score:.3f}, action={decision.security_action.value}")
        
        print(f"\n✓ Generated {len(decision_engine.decisions)} security decisions")
        
        print("\n=== Pre-processing complete! ===")
        print("Dashboard should now show data.")
        print("Access it at: http://localhost:8502")
        
    else:
        print(f"Need at least 100 features, only have {len(features_list)}")
    
    listener.stop()

if __name__ == "__main__":
    main()
