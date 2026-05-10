from __future__ import annotations

import os
from dataclasses import dataclass

from cryptography.fernet import Fernet, InvalidToken


@dataclass(frozen=True)
class FernetIdCipher:
    fernet: Fernet

    @staticmethod
    def from_env(var_name: str = "INSIDER_FERNET_KEY") -> "FernetIdCipher":
        """
        Create a cipher from an env var (base64 urlsafe key).
        If missing, generate a key (demo-friendly) and keep it process-local.
        """
        key = os.getenv(var_name)
        if not key:
            key = Fernet.generate_key().decode("ascii")
        return FernetIdCipher(Fernet(key.encode("ascii")))

    def encrypt_user_id(self, user_id: str) -> str:
        return self.fernet.encrypt(user_id.encode("utf-8")).decode("ascii")

    def decrypt_user_id(self, token: str) -> str:
        try:
            return self.fernet.decrypt(token.encode("ascii")).decode("utf-8")
        except InvalidToken as exc:
            raise ValueError("Invalid or wrong Fernet token/key") from exc

