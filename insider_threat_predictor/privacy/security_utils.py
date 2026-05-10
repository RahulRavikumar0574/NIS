from __future__ import annotations

import base64
import hashlib
import hmac
import os
import bcrypt
from typing import Iterable, List, Optional
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa, padding
from cryptography.hazmat.backends import default_backend


def _get_user_hash_salt() -> str:
    """
    Return the salt used for user identifier hashing.

    The salt is sourced from the INSIDER_USER_HASH_SALT environment variable
    when present, falling back to a static default for development use.
    """
    return os.getenv("INSIDER_USER_HASH_SALT", "insider-default-salt")


def hash_user_id(user_id: str) -> str:
    """
    Hash a user identifier using SHA-256 with a configurable salt.

    This provides privacy-preserving analytics while keeping user identity
    pseudonymous in all downstream components (feature engine, risk engine,
    dashboard).
    """
    salt = _get_user_hash_salt()
    data = (salt + user_id).encode("utf-8", errors="ignore")
    return hashlib.sha256(data).hexdigest()


def compute_log_hash(previous_hash: str, raw_event: str) -> str:
    """
    Compute a chained hash for a log event.

    The chain is defined as:

        h_0 = "0" * 64  (genesis)
        h_i = SHA256(h_{i-1} + raw_event_i)

    where raw_event_i is the original raw log line as ingested.
    """
    data = (previous_hash + raw_event).encode("utf-8", errors="ignore")
    return hashlib.sha256(data).hexdigest()


def verify_log_chain(events: List[LogEvent], initial_hash: str = "0" * 64) -> bool:
    """
    Verify a hash chain over a sequence of LogEvent objects.

    Returns True if recomputing the chain matches the stored hashes, 
    otherwise False.
    """
    current = initial_hash
    for event in events:
        expected = compute_log_hash(current, event.raw)
        if event.integrity_hash != expected:
            return False
        current = expected
    return True


def compute_hmac(data: str, key: str) -> str:
    """
    Compute HMAC-SHA256 for the given data using the secret key.
    """
    return hmac.new(
        key.encode("utf-8"), data.encode("utf-8"), hashlib.sha256
    ).hexdigest()


def verify_hmac(data: str, hmac_value: str, key: str) -> bool:
    """
    Verify if the provided HMAC matches the computed HMAC for the data.
    """
    expected = compute_hmac(data, key)
    return hmac.compare_digest(expected, hmac_value)


def generate_rsa_keys(private_key_path: str, public_key_path: str):
    """
    Generate RSA public/private key pair and save to disk.
    """
    private_key = rsa.generate_private_key(
        public_exponent=65537,
        key_size=2048,
        backend=default_backend()
    )
    public_key = private_key.public_key()

    # Save private key
    os.makedirs(os.path.dirname(private_key_path), exist_ok=True)
    with open(private_key_path, "wb") as f:
        f.write(private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption()
        ))

    # Save public key
    with open(public_key_path, "wb") as f:
        f.write(public_key.public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo
        ))


def encrypt_payload(payload: str, public_key_path: str) -> str:
    """
    Encrypt a payload using an RSA public key.
    """
    with open(public_key_path, "rb") as key_file:
        public_key = serialization.load_pem_public_key(
            key_file.read(),
            backend=default_backend()
        )

    encrypted = public_key.encrypt(
        payload.encode("utf-8"),
        padding.OAEP(
            mgf=padding.MGF1(algorithm=hashes.SHA256()),
            algorithm=hashes.SHA256(),
            label=None
        )
    )
    return base64.b64encode(encrypted).decode("utf-8")


def decrypt_payload(encrypted_payload: str, private_key_path: str) -> str:
    """
    Decrypt an RSA-encrypted payload.
    """
    with open(private_key_path, "rb") as key_file:
        private_key = serialization.load_pem_private_key(
            key_file.read(),
            password=None,
            backend=default_backend()
        )

    decoded_payload = base64.b64decode(encrypted_payload)
    decrypted = private_key.decrypt(
        decoded_payload,
        padding.OAEP(
            mgf=padding.MGF1(algorithm=hashes.SHA256()),
            algorithm=hashes.SHA256(),
            label=None
        )
    )
    return decrypted.decode("utf-8")


def sign_payload(payload: str, private_key_path: str) -> str:
    """
    Sign a payload using an RSA private key.
    """
    with open(private_key_path, "rb") as key_file:
        private_key = serialization.load_pem_private_key(
            key_file.read(),
            password=None,
            backend=default_backend()
        )

    signature = private_key.sign(
        payload.encode("utf-8"),
        padding.PSS(
            mgf=padding.MGF1(hashes.SHA256()),
            salt_length=padding.PSS.MAX_LENGTH
        ),
        hashes.SHA256()
    )
    return base64.b64encode(signature).decode("utf-8")


def verify_signature(payload: str, signature: str, public_key_path: str) -> bool:
    """
    Verify an RSA signature for a payload.
    """
    with open(public_key_path, "rb") as key_file:
        public_key = serialization.load_pem_public_key(
            key_file.read(),
            backend=default_backend()
        )

    try:
        public_key.verify(
            base64.b64decode(signature),
            payload.encode("utf-8"),
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=padding.PSS.MAX_LENGTH
            ),
            hashes.SHA256()
        )
        return True
    except Exception:
        return False


def hash_password(password: str) -> str:
    """
    Hash a password using bcrypt.
    """
    salt = bcrypt.gensalt()
    return bcrypt.hashpw(password.encode("utf-8"), salt).decode("utf-8")


def verify_password(password: str, hashed_password: str) -> bool:
    """
    Verify a password against a bcrypt hash.
    """
    return bcrypt.checkpw(password.encode("utf-8"), hashed_password.encode("utf-8"))

