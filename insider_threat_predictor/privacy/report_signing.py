from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa


@dataclass(frozen=True)
class SignatureResult:
    signature: bytes
    algorithm: str = "RSA-PSS-SHA256"


def generate_rsa_keypair(private_key_path: Path, public_key_path: Path, key_size: int = 2048) -> None:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=key_size)
    private_bytes = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    public_bytes = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )

    private_key_path.write_bytes(private_bytes)
    public_key_path.write_bytes(public_bytes)


def _load_private_key(path: Path):
    key_bytes = path.read_bytes()
    return serialization.load_pem_private_key(key_bytes, password=None)


def _load_public_key(path: Path):
    key_bytes = path.read_bytes()
    return serialization.load_pem_public_key(key_bytes)


def sign_bytes(payload: bytes, private_key_path: Path) -> SignatureResult:
    private_key = _load_private_key(private_key_path)
    signature = private_key.sign(
        payload,
        padding.PSS(
            mgf=padding.MGF1(hashes.SHA256()),
            salt_length=padding.PSS.MAX_LENGTH,
        ),
        hashes.SHA256(),
    )
    return SignatureResult(signature=signature)


def verify_bytes(payload: bytes, signature: bytes, public_key_path: Path) -> bool:
    public_key = _load_public_key(public_key_path)
    try:
        public_key.verify(
            signature,
            payload,
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=padding.PSS.MAX_LENGTH,
            ),
            hashes.SHA256(),
        )
        return True
    except InvalidSignature:
        return False


def maybe_sign(payload: bytes, private_key_path: Optional[Path]) -> Optional[SignatureResult]:
    if private_key_path is None:
        return None
    return sign_bytes(payload, private_key_path)
