import bcrypt
from insider_threat_predictor.privacy.security_utils import hash_password

def generate_test_hashes():
    passwords = {
        "admin": "password123",
        "analyst": "analyst123"
    }
    
    for user, pwd in passwords.items():
        hashed = hash_password(pwd)
        print(f"{user} hashed password: {hashed}")
        # Verify it immediately
        is_valid = bcrypt.checkpw(pwd.encode('utf-8'), hashed.encode('utf-8'))
        print(f"Verification test for {user}: {'SUCCESS' if is_valid else 'FAILED'}")

if __name__ == "__main__":
    generate_test_hashes()
