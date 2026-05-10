import asyncio
import json
import logging
import os
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, List, Any

# Cryptography for encrypting IDs
from cryptography.fernet import Fernet
import base64

from insider_threat_predictor.data_stream.log_listener import LogListener
from insider_threat_predictor.feature_engine.feature_engine import FeatureEngine, UserFeatures
from insider_threat_predictor.models.model_manager import ModelManager, EnsembleResult
from insider_threat_predictor.models.evaluation_metrics import EvaluationEngine
from insider_threat_predictor.models.masquerading_explanation import MasqueradingExplanationEngine

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

# Enable CORS for all
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Setup Fernet for reversible encryption
SECRET_KEY = Fernet.generate_key()
fernet = Fernet(SECRET_KEY)

# Global State
SYSTEM_LOG = "system.log"
POLL_INTERVAL = 1.0
BASELINE_MIN = 50

state = {
    "listener": None,
    "feature_engine": FeatureEngine(window_seconds=600),
    "model_manager": ModelManager(contamination=0.05, anomaly_threshold=0.7, enable_models=['isolation_forest', 'one_class_svm', 'local_outlier_factor']),
    "evaluation_engine": EvaluationEngine(),
    "explanation_engine": MasqueradingExplanationEngine(),
    "baseline_features": [],
    "models_trained": False,
    "history": {},
    "latest_results": {},
    "processed_count": 0,
    "encrypted_map": {}, # clear -> encrypted
    "decrypted_map": {}, # encrypted -> clear
}

@app.on_event("startup")
async def startup_event():
    # Ensure system.log exists to prevent LogListener crash
    if not os.path.exists(SYSTEM_LOG):
        open(SYSTEM_LOG, 'w').close()
    
    # Start log listener
    state["listener"] = LogListener(log_path=SYSTEM_LOG, poll_interval=POLL_INTERVAL, from_start=True)
    state["listener"].start()
    asyncio.create_task(process_logs_task())

async def process_logs_task():
    while True:
        await asyncio.sleep(1.0)
        try:
            await process_new_events()
        except Exception as e:
            logger.error(f"Error processing events: {e}")

async def process_new_events():
    listener = state["listener"]
    events = []
    while True:
        try:
            events.append(listener.events.popleft())
        except IndexError:
            break
            
    if not events:
        return
    
    for i, event in enumerate(events):
        if i % 100 == 0:
            await asyncio.sleep(0)  # Yield control to unblock UI HTTP requests
            
        features = state["feature_engine"].ingest_event(event)
        
        # Validations
        if features.access_frequency < 0 or features.resource_entropy < 0:
            continue
            
        real_user_id = event.real_user_id
        hash_id = features.user_id
        
        if real_user_id not in state["encrypted_map"]:
            # Encrypt once
            enc_id = fernet.encrypt(real_user_id.encode()).decode()
            state["encrypted_map"][real_user_id] = enc_id
            state["decrypted_map"][enc_id] = real_user_id
            
        enc_id = state["encrypted_map"][real_user_id]
        
        if enc_id not in state["history"]:
            state["history"][enc_id] = []
        state["history"][enc_id].append(features)
        
        if not state["models_trained"]:
            state["baseline_features"].append(features)
            if len(state["baseline_features"]) >= BASELINE_MIN:
                state["model_manager"].fit(state["baseline_features"])
                state["models_trained"] = True
                logger.info("Models trained!")
        else:
            result = state["model_manager"].score(features)
            
            # Explanation
            explanation = None
            try:
                explanation = state["explanation_engine"].explain_anomaly(features, result, state["history"][enc_id])
            except Exception:
                pass
                
            state["latest_results"][enc_id] = {
                "features": {
                    "access_frequency": features.access_frequency,
                    "resource_diversity": features.resource_diversity,
                    "resource_entropy": features.resource_entropy,
                    "privilege_drift_index": features.privilege_drift_index
                },
                "ensemble_score": result.ensemble_score,
                "individual_scores": {k: v.normalized_score for k,v in result.individual_scores.items()},
                "majority_vote": result.majority_vote,
                "is_anomaly": result.is_anomaly,
                "is_masquerade": explanation.anomaly_type == "masquerading" if explanation else False,
                "confidence": explanation.confidence if explanation else 0.0,
                "reasons": explanation.contributing_factors if explanation else [],
                "severity": explanation.severity if explanation else "low"
            }
            
            # Add to evaluation
            state["evaluation_engine"].add_result(result, is_malicious=False)

class DecryptRequest(BaseModel):
    encrypted_id: str
    password: str

@app.post("/api/admin/decrypt")
def decrypt_user(req: DecryptRequest):
    if req.password != "admin123":
        raise HTTPException(status_code=401, detail="Invalid admin password")
    if req.encrypted_id not in state["decrypted_map"]:
        raise HTTPException(status_code=404, detail="Unknown encrypted ID")
    return {"user_id": f"CERT Identity: {state['decrypted_map'][req.encrypted_id]}"}

@app.get("/api/dashboard")
def get_dashboard():
    dashboard_data = []
    for enc_id, res in state["latest_results"].items():
        score = res["ensemble_score"]
        level = "HIGH" if score >= 0.7 else ("MEDIUM" if score >= 0.3 else "LOW")
        
        is_masq = res.get("is_masquerade", False)
        is_alert = res.get("is_anomaly", False) or is_masq or level == "HIGH"
        
        if is_alert:
            status_text = "ALERT - " + res.get("severity", "high").upper()
        elif level == "MEDIUM":
            status_text = "WARNING"
        else:
            status_text = "NORMAL"
            
        dashboard_data.append({
            "user_id": enc_id,
            "risk_score": round(score, 3),
            "level": level,
            "status": status_text,
            "is_masquerade": is_masq,
            "reasons": res.get("reasons", [])
        })
    # sort by risk desc
    dashboard_data.sort(key=lambda x: x["risk_score"], reverse=True)
    return dashboard_data

@app.get("/api/models")
def get_models():
    # Model comparison
    if not state["latest_results"] or not state["models_trained"]:
        return {"models": [], "best_model": None}
        
    model_names = state["model_manager"].get_model_names()
    model_stats = {name: {'scores': []} for name in model_names}
    
    for enc_id, res in state["latest_results"].items():
        for mn, score in res["individual_scores"].items():
            if mn in model_stats:
                model_stats[mn]['scores'].append(score)
    
    import numpy as np
    comparison = []
    for mn, stats in model_stats.items():
        scores = stats['scores']
        if len(scores) < 2:
            continue
        avg_score = float(np.mean(scores))
        variance = float(np.var(scores))
        stability = float(1.0 / (1.0 + np.std(scores) / (avg_score + 1e-10)))
        
        comparison.append({
            "model_name": mn,
            "avg_score": round(avg_score, 3),
            "variance": round(variance, 4),
            "stability": round(stability, 3),
            "score": variance * stability
        })
        
    comparison.sort(key=lambda x: x["score"], reverse=True)
    if comparison:
        comparison[0]["selected"] = True
        return {"models": comparison, "best_model": comparison[0]["model_name"]}
    
    return {"models": [], "best_model": None}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
