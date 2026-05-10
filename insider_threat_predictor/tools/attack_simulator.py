import json
import random
import time
import logging
from datetime import datetime, timezone
from pathlib import Path
from insider_threat_predictor.config import settings
from insider_threat_predictor.privacy.security_utils import encrypt_payload, compute_hmac

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AttackSimulator:
    """
    Simulates normal and malicious insider behavior for NIS project testing.
    """
    
    def __init__(self, log_path: Path):
        self.log_path = log_path
        self.users = ["alice", "bob", "charlie", "dave", "eve"]
        self.resources = ["file:/shared/docs", "db:finance", "pc:workstation", "file:/admin/secrets", "srv:backup"]
        self.actions = ["LOGIN", "READ", "WRITE", "DELETE", "LOGOUT"]

    def generate_event(self, user: str, action: str, resource: str, privilege: str, tag: str) -> str:
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "user_id": user,
            "action_type": action,
            "resource": resource,
            "privilege_level": privilege,
            "tag": tag
        }
        raw_json = json.dumps(event)
        
        # Phase 2: Add HMAC
        hmac_val = compute_hmac(raw_json, settings.INSIDER_HMAC_KEY)
        event["hmac"] = hmac_val
        final_payload = json.dumps(event)
        
        # Phase 3: Optional Encryption
        if settings.ENCRYPT_LOG_PAYLOADS:
            try:
                final_payload = encrypt_payload(final_payload, str(settings.RSA_PUBLIC_KEY_PATH))
            except Exception as e:
                logger.error(f"Encryption failed: {e}")
                
        return final_payload

    def run(self):
        logger.info(f"Starting attack simulation. Writing to {self.log_path}")
        try:
            while True:
                # 80% Normal behavior
                if random.random() < 0.8:
                    user = random.choice(self.users)
                    action = random.choice(["READ", "LOGIN", "LOGOUT"])
                    resource = random.choice(self.resources[:3])
                    payload = self.generate_event(user, action, resource, "user", "normal")
                else:
                    # 20% Malicious/Suspicious behavior
                    attack_type = random.choice(["escalation", "exfiltration", "recon"])
                    user = "malicious_actor" if attack_type == "exfiltration" else random.choice(self.users)
                    
                    if attack_type == "escalation":
                        payload = self.generate_event(user, "WRITE", "file:/admin/secrets", "admin", "suspicious")
                    elif attack_type == "exfiltration":
                        payload = self.generate_event(user, "READ", "db:finance", "user", "malicious")
                    else: # recon
                        payload = self.generate_event(user, "READ", random.choice(self.resources), "user", "suspicious")
                
                with open(self.log_path, "a") as f:
                    f.write(payload + "\n")
                
                time.sleep(random.uniform(1, 5))
        except KeyboardInterrupt:
            logger.info("Simulation stopped.")

if __name__ == "__main__":
    simulator = AttackSimulator(settings.LOG_FILE_PATH)
    simulator.run()
