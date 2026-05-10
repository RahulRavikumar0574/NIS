#!/usr/bin/env python3
"""Generate sample system.log from CERT-like data structure"""

from datetime import datetime, timezone
import json
import random

# Sample users and activities based on typical CERT dataset
users = [
    "AAA000", "BBB111", "CCC222", "DDD333", "EEE444",
    "FFF555", "GGG666", "HHH777", "III888", "JJJ999"
]

# CERT-like activities
logon_activities = ["Logon", "Logoff"]
file_activities = ["File Open", "File Write", "File Delete", "File Copy"]
pc_list = ["PC-01", "PC-02", "PC-03", "PC-04", "PC-05"]
file_list = [
    "/home/docs/report.docx",
    "/home/data/analysis.xlsx",
    "/admin/config/settings.ini",
    "/shared/presentation.pptx",
    "/temp/backup.zip"
]

def generate_cert_like_logs(num_events=500):
    """Generate CERT-like log entries"""
    events = []
    base_time = datetime.now(timezone.utc)
    
    # Generate logon events (40%)
    for i in range(int(num_events * 0.4)):
        ts = base_time.replace(
            hour=random.randint(8, 18),
            minute=random.randint(0, 59),
            second=random.randint(0, 59)
        )
        user = random.choice(users)
        activity = random.choice(logon_activities)
        pc = random.choice(pc_list)
        
        event = {
            "timestamp": ts.isoformat(),
            "user_id": user,
            "action_type": activity,
            "resource": f"pc:{pc}",
            "privilege_level": "user" if activity == "Logon" else None
        }
        events.append(event)
    
    # Generate file events (60%)
    for i in range(int(num_events * 0.6)):
        ts = base_time.replace(
            hour=random.randint(8, 18),
            minute=random.randint(0, 59),
            second=random.randint(0, 59)
        )
        user = random.choice(users)
        activity = random.choice(file_activities)
        file_path = random.choice(file_list)
        
        # Some users get admin privileges on certain files
        priv = "admin" if "/admin/" in file_path and random.random() > 0.7 else "user"
        
        event = {
            "timestamp": ts.isoformat(),
            "user_id": user,
            "action_type": activity,
            "resource": file_path,
            "privilege_level": priv
        }
        events.append(event)
    
    # Sort by timestamp
    events.sort(key=lambda x: x["timestamp"])
    return events

def main():
    print("Generating CERT-like system.log...")
    
    events = generate_cert_like_logs(500)
    
    with open("system.log", "w") as f:
        for event in events:
            f.write(json.dumps(event) + "\n")
    
    print(f"Generated {len(events)} log entries in system.log")
    print("Log format: JSON lines (CERT simulator compatible)")
    print("\nSample entries:")
    for i, event in enumerate(events[:3]):
        print(f"  {i+1}: {json.dumps(event)}")

if __name__ == "__main__":
    main()
