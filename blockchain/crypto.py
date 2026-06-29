"""
FLoBC Blockchain — Cryptographic Primitives  (Algorand Testnet Edition)
=======================================================================
Wallet is now backed by an Algorand account.
Algorand uses Ed25519 natively — the same primitive as the original design,
so signing logic is unchanged; only the address format differs.

  Original address : 64-char hex of raw Ed25519 public key
  Algorand address : 58-char base32 (Algorand encoding of the same key)

SHA-256 helpers and MerkleTree are completely unchanged.
"""

import hashlib
import base64
from typing import List


# ── SHA-256 helpers (unchanged) ──────────────────────────────────────────────

def sha256(data: str) -> str:
    return hashlib.sha256(data.encode("utf-8")).hexdigest()

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def double_sha256(data: str) -> str:
    first = hashlib.sha256(data.encode("utf-8")).digest()
    return hashlib.sha256(first).hexdigest()


# ── Merkle Tree (unchanged) ───────────────────────────────────────────────────

class MerkleTree:
    """Binary SHA-256 Merkle tree — unchanged from original implementation."""

    def __init__(self, tx_hashes: List[str]):
        self.leaves = list(tx_hashes) if tx_hashes else ["0" * 64]
        self.root   = self._build(self.leaves)

    def _build(self, hashes: List[str]) -> str:
        if len(hashes) == 1:
            return hashes[0]
        if len(hashes) % 2 == 1:
            hashes = hashes + [hashes[-1]]
        parents = [sha256(hashes[i] + hashes[i + 1])
                   for i in range(0, len(hashes), 2)]
        return self._build(parents)

    def verify(self, tx_hash: str) -> bool:
        return tx_hash in self.leaves


# ── Algorand-backed Ed25519 Wallet ───────────────────────────────────────────

class Wallet:
    """
    Ed25519 wallet backed by an Algorand account.

    .address   — Algorand base32 address (58 chars), the node's on-chain identity
    ._algo_key — base64 private key for signing real Algorand transactions
    .sign()    — Ed25519-sign any UTF-8 string (payload hashes, tx_hash, etc.)
    """

    CRYPTO = "Ed25519-Algorand"

    def __init__(self):
        self._ok = False
        try:
            from algosdk.account import generate_account          # noqa: F401
            from cryptography.hazmat.primitives.asymmetric.ed25519 import (
                Ed25519PrivateKey)                                 # noqa: F401
            self._ok = True
        except ImportError:
            pass

        if self._ok:
            from algosdk.account import generate_account
            from cryptography.hazmat.primitives.asymmetric.ed25519 import (
                Ed25519PrivateKey)
            from cryptography.hazmat.primitives import serialization

            # Generate a fresh Algorand keypair (Ed25519 under the hood)
            self._algo_key, self.address = generate_account()

            # algosdk private key = base64( 32-byte seed || 32-byte pubkey )
            seed = base64.b64decode(self._algo_key)[:32]

            # Load seed into the cryptography library for arbitrary-message signing
            self._priv = Ed25519PrivateKey.from_private_bytes(seed)
            self._pub  = self._priv.public_key()

            pub_raw = self._pub.public_bytes(
                serialization.Encoding.Raw,
                serialization.PublicFormat.Raw,
            )
            self._pub_hex = pub_raw.hex()   # 64-char hex embedded in note payloads
            self.curve    = self.CRYPTO

        else:
            import secrets, warnings
            warnings.warn(
                "algosdk or cryptography not installed.\n"
                "  Run: pip install py-algorand-sdk cryptography",
                RuntimeWarning, stacklevel=2,
            )
            self._secret   = secrets.token_bytes(32)
            self.address   = self._secret.hex()
            self._pub_hex  = self.address
            self.curve     = "hmac-fallback"
            self._algo_key = None

    # ── Signing ───────────────────────────────────────────────────────────────

    def sign(self, message: str) -> str:
        """Ed25519-sign an arbitrary UTF-8 string. Returns 128-char hex."""
        if self._ok:
            return self._priv.sign(message.encode("utf-8")).hex()
        import hmac, hashlib
        return hmac.new(self._secret, message.encode("utf-8"),
                        hashlib.sha256).hexdigest()

    def verify_own(self, message: str, signature: str) -> bool:
        """Verify a signature produced by THIS wallet."""
        if self._ok:
            try:
                self._pub.verify(bytes.fromhex(signature),
                                 message.encode("utf-8"))
                return True
            except Exception:
                return False
        return self.sign(message) == signature

    @staticmethod
    def verify_with_pubkey(pub_hex: str, message: str, signature: str) -> bool:
        """
        Verify an Ed25519 signature given only the signer's public key hex.
        Used by validators to verify trainer transactions without the private key.
        """
        try:
            from cryptography.hazmat.primitives.asymmetric.ed25519 import (
                Ed25519PublicKey)
            pub = Ed25519PublicKey.from_public_bytes(bytes.fromhex(pub_hex))
            pub.verify(bytes.fromhex(signature), message.encode("utf-8"))
            return True
        except Exception:
            return False

    # ── Identity export ───────────────────────────────────────────────────────

    @property
    def public_pem(self) -> str:
        return self._pub_hex

    def to_dict(self) -> dict:
        return {
            "public_key": self._pub_hex,
            "address":    self.address,
            "crypto":     self.CRYPTO,
        }
