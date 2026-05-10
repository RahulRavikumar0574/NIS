# Insider Threat Predictor

Real-time insider threat detection system that monitors user activity logs and identifies anomalous behavior using machine learning.

## Features

- Real-time log ingestion and parsing
- Privacy-preserving user hashing
- Feature extraction (access frequency, resource diversity/entropy, privilege drift)
- Anomaly detection using Isolation Forest
- Interactive Streamlit dashboard with risk scoring
- CERT dataset simulation for testing

## Prerequisites

- Python 3.8+
- Virtual environment (recommended)

## Installation

1. Clone and navigate to the project:
```bash
cd d:\Projects\NIS_Project
```

2. Create and activate virtual environment:
```bash
python -m venv .venv
.venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Option 1: Run with Live Log Monitoring (Production)

1. Start the log ingestion service:
```bash
python -m insider_threat_predictor.main
```

2. In a new terminal, start the dashboard:
```bash
streamlit run insider_threat_predictor/dashboard/app.py
```

The dashboard will be available at `http://localhost:8501`

### Option 2: Run with CERT Dataset Simulation (Demo)

1. Ensure CERT dataset is available at `data/CERT/` (or set `CERT_DATASET_ROOT` env var)

2. Start the simulator to generate log events:
```bash
python -m insider_threat_predictor.data_stream.cert_simulator
```

3. In a new terminal, start the dashboard:
```bash
streamlit run insider_threat_predictor/dashboard/app.py
```

### Option 3: Run Both Services Together

```bash
# Terminal 1: Start log listener
python -m insider_threat_predictor.main

# Terminal 2: Start dashboard
streamlit run insider_threat_predictor/dashboard/app.py

# Terminal 3 (optional): Generate test data
python -m insider_threat_predictor.data_stream.cert_simulator
```

## Configuration

Environment variables (optional):
- `INSIDER_ADMIN_PASSWORD`: Password to protect dashboard access
- `INSIDER_USER_HASH_SALT`: Salt for user ID hashing (default: "insider-default-salt")
- `CERT_DATASET_ROOT`: Path to CERT dataset directory

## Project Structure

```
NIS_Project/
├── insider_threat_predictor/
│   ├── main.py                 # Log ingestion service entry point
│   ├── data_stream/
│   │   ├── log_listener.py     # Real-time log file tailing
│   │   ├── log_parser.py       # JSON/delimited log parsing
│   │   └── cert_simulator.py   # CERT dataset replay simulator
│   ├── feature_engine/
│   │   └── feature_engine.py   # User behavior feature extraction
│   ├── models/
│   │   └── risk_engine.py      # Isolation Forest anomaly detection
│   ├── dashboard/
│   │   └── app.py              # Streamlit dashboard UI
│   ├── privacy/
│   │   └── security_utils.py   # Hashing and integrity utilities
│   └── config/
│       └── settings.py         # Configuration settings
├── data/
│   └── CERT/                   # CERT dataset (logon.csv, file.csv)
├── system.log                  # Main log file (JSON lines)
└── requirements.txt
```

## Risk Scoring

- **Risk Score (0-1)**: 0 = normal behavior, 1 = highly anomalous
- **Threat Level**: "Safe" (risk < 0.7), "Threat" (risk >= 0.7)
- **Features**: access frequency, resource diversity, resource entropy, privilege drift
- **Model**: Isolation Forest trained on baseline behavior

## Dashboard Features

- Live user risk scores table
- Per-user activity trends (entropy, privilege drift)
- Risk explanations with feature details
- Real-time updates from log stream

## Data Format

Logs expected as JSON lines in `system.log`:
```json
{"timestamp": "2024-01-01T10:00:00Z", "user_id": "alice", "action_type": "LOGIN", "resource": "pc:workstation1", "privilege_level": "user"}
```

Or pipe/comma delimited:
```
2024-01-01T10:00:00Z|alice|LOGIN|pc:workstation1|user
```

## Development

Run tests (if available):
```bash
python -m pytest
```

## License

Internal project - proprietary use only.
