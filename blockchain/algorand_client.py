"""
Algorand Testnet Client  (AlgoNode — no API key, no signup)
============================================================
Public endpoints:
  Node    : https://testnet-api.algonode.cloud
  Indexer : https://testnet-idx.algonode.cloud

Faucet (fund payer account here — free test ALGO):
  https://bank.testnet.algorand.network/

Block explorer (paste any TxID or address here to inspect):
  https://testnet.algoexplorer.io
"""

import json
import base64
from typing import Optional

ALGOD_URL    = "https://testnet-api.algonode.cloud"
INDEXER_URL  = "https://testnet-idx.algonode.cloud"
TOKEN        = ""                   # AlgoNode requires no token
NOTE_PREFIX  = b"flobc:"           # 6-byte tag that marks every FLoBC transaction
FAUCET_URL   = "https://bank.testnet.algorand.network/"
EXPLORER_URL = "https://testnet.algoexplorer.io"


def get_algod():
    """Return an AlgodClient connected to Algorand testnet (no API key)."""
    from algosdk.v2client import algod
    return algod.AlgodClient(TOKEN, ALGOD_URL)


def get_indexer():
    """Return an IndexerClient for querying Algorand testnet (no API key)."""
    from algosdk.v2client import indexer
    return indexer.IndexerClient(TOKEN, INDEXER_URL)


def encode_note(data: dict) -> bytes:
    """
    Encode a FL transaction payload as Algorand note-field bytes.
    Format: b'flobc:' + compact UTF-8 JSON
    Always stays under 1 024 bytes for all 8 FLoBC transaction types.
    """
    body = json.dumps(data, separators=(",", ":"), default=str).encode("utf-8")
    note = NOTE_PREFIX + body
    if len(note) > 1024:
        raise ValueError(
            f"Note field too large ({len(note)} bytes > 1024). "
            f"Reduce payload size."
        )
    return note


def decode_note(note_b64: str) -> Optional[dict]:
    """
    Decode a base64-encoded Algorand note field back to a FL payload dict.
    Returns None if the note is not a FLoBC transaction.
    """
    try:
        raw = base64.b64decode(note_b64)
        if raw.startswith(NOTE_PREFIX):
            return json.loads(raw[len(NOTE_PREFIX):].decode("utf-8"))
    except Exception:
        pass
    return None


def wait_for_confirmation(algod_client, txid: str, max_rounds: int = 10) -> dict:
    """
    Poll the node until txid is confirmed on Algorand.
    Returns the pending transaction info dict (includes confirmed-round).
    Raises TimeoutError after max_rounds Algorand blocks.
    """
    last_round = algod_client.status()["last-round"]
    deadline   = last_round + max_rounds
    while last_round <= deadline:
        info = algod_client.pending_transaction_info(txid)
        if info.get("confirmed-round", 0) > 0:
            return info
        if info.get("pool-error"):
            raise RuntimeError(
                f"Transaction {txid} rejected by pool: {info['pool-error']}\n"
                f"Check: {EXPLORER_URL}/tx/{txid}"
            )
        last_round += 1
        algod_client.status_after_block(last_round)
    raise TimeoutError(
        f"Transaction {txid} was not confirmed within {max_rounds} Algorand rounds.\n"
        f"Check: {EXPLORER_URL}/tx/{txid}"
    )


def explorer_tx_url(txid: str) -> str:
    return f"{EXPLORER_URL}/tx/{txid}"


def explorer_addr_url(address: str) -> str:
    return f"{EXPLORER_URL}/address/{address}"
