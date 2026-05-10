from __future__ import annotations

import argparse
from pathlib import Path

from insider_threat_predictor.privacy.report_signing import generate_rsa_keypair


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate RSA keypair for signed report exports")
    parser.add_argument(
        "--out",
        default="keys",
        help="Output directory for keys (default: keys)",
    )
    parser.add_argument(
        "--key-size",
        type=int,
        default=2048,
        help="RSA key size in bits (default: 2048)",
    )
    args = parser.parse_args()

    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    private_key_path = out_dir / "rsa_private_key.pem"
    public_key_path = out_dir / "rsa_public_key.pem"

    generate_rsa_keypair(private_key_path, public_key_path, key_size=args.key_size)

    print(f"Wrote private key: {private_key_path}")
    print(f"Wrote public key:  {public_key_path}")


if __name__ == "__main__":
    main()
