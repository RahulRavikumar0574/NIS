from flask import Flask, request, jsonify
import logging
from functools import wraps
from insider_threat_predictor.config import settings

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def require_token(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        token = request.headers.get('X-API-Token')
        if not token or token != settings.API_TOKEN:
            return jsonify({"error": "Unauthorized"}), 401
        return f(*args, **kwargs)
    return decorated

@app.route('/ingest', methods=['POST'])
@require_token
def ingest_logs():
    data = request.json
    if not data or 'logs' not in data:
        return jsonify({"error": "No logs provided"}), 400
    
    # In Phase 6, we just simulate the handoff
    # In a full implementation, this would push to a message queue or processing engine
    logger.info(f"API received {len(data['logs'])} logs for processing")
    return jsonify({"status": "success", "received": len(data['logs'])}), 200

if __name__ == '__main__':
    # For a real project, use adhoc for self-signed certs
    app.run(host=settings.API_HOST, port=settings.API_PORT, ssl_context='adhoc')
