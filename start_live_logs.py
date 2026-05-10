import time
import json
import random
from datetime import datetime, timezone
import os

users = ["AAA000", "BBB111", "CCC222", "DDD333", "EEE444", "FFF555", "GGG666", "HHH777", "III888", "JJJ999"]
logon_activities = ["Logon", "Logoff"]
file_activities = ["File Open", "File Write", "File Delete", "File Copy", "Database Query", "Config Change"]
pc_list = ["PC-01", "PC-02", "PC-03", "PC-04", "PC-05", "SRV-01", "DB-01"]
file_list = [
    "/home/docs/report.docx", "/home/data/analysis.xlsx", "/admin/config/settings.ini",
    "/shared/presentation.pptx", "/temp/backup.zip", "/opt/db/customers.sql", "/etc/shadow"
]

def generate_event():
    ts = datetime.now(timezone.utc)
    user = random.choice(users)
    
    # Introduce masquerading or anomalies occasionally
    is_anomaly = random.random() > 0.95
    if is_anomaly:
        activity = "File Delete" if random.random() > 0.5 else "Config Change"
        file_path = random.choice(["/etc/shadow", "/admin/config/settings.ini", "/opt/db/customers.sql"])
        priv = "admin"
        # Spikes user access freq by picking same user multiple times in short burst usually,
        # but here we just return a high privilege weird event.
    else:
        if random.random() > 0.6:
            activity = random.choice(logon_activities)
            file_path = f"pc:{random.choice(pc_list)}"
            priv = "user" if activity == "Logon" else None
        else:
            activity = random.choice(file_activities[:4])
            file_path = random.choice(file_list[:5])
            priv = "admin" if "/admin/" in file_path and random.random() > 0.7 else "user"
            
    return {
        "timestamp": ts.isoformat(),
        "user_id": user,
        "action_type": activity,
        "resource": file_path,
        "privilege_level": priv
    }

def main():
    print("Starting continuous log generation to system.log...")
    # Clear file
    open("system.log", "w").close()
    
    # Start burst (to quickly train model)
    print("Generating baseline...")
    with open("system.log", "a") as f:
        for _ in range(150):
            event = generate_event()
            # force normal
            event["privilege_level"] = "user"
            event["resource"] = "/home/docs/report.docx"
            f.write(json.dumps(event) + "\n")
            
    print("Baseline generated! Now streaming slowly...")
    while True:
        event = generate_event()
        with open("system.log", "a") as f:
            f.write(json.dumps(event) + "\n")
        time.sleep(random.uniform(0.1, 1.0))

if __name__ == "__main__":
    main()
