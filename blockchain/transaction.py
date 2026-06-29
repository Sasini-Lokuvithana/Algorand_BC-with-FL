"""
FLoBC Blockchain — Transaction Layer  (Algorand Testnet Edition)
================================================================
Each FLoBC transaction is:
  1. Created and signed locally with Ed25519 (same as before)
  2. Submitted to Algorand testnet inside the 'note' field of a PaymentTxn
  3. Given an Algorand TxID (algorand_txid) once confirmed on-chain

Note field format (always < 1 024 bytes):
  b'flobc:' + compact JSON {
      "app":"flobc", "v":1, "blk":<fl_block_index>,
      "type":<tx_type>, "svc":<service_id>, "msg":<message_id>,
      "by":<author_address>, "data":<payload>,
      "hash":<tx_hash>, "sig":<signature>, "ts":<timestamp>
  }

PAYLOAD CHANGE vs previous version
-----------------------------------
make_global_model_tx() no longer includes 'trust_scores' in its payload.
Trust scores are already recorded individually in TRUST_UPDATE transactions,
so storing them again in GLOBAL_MODEL was redundant AND caused the note field
to exceed 1 KB for networks with 33+ hospitals.  Removing it makes the
GLOBAL_MODEL note constant-size regardless of hospital count.
"""

import json
import time
from dataclasses import dataclass, field
from typing import Dict, Any

from blockchain.crypto import sha256, Wallet


# ── Exonum service registry (unchanged) ──────────────────────────────────────
EXONUM_SERVICE_ID   = 1
EXONUM_SERVICE_NAME = "flobc"

MESSAGE_ID = {
    "MODEL_UPDATE":         0,
    "VALIDATION":           1,
    "TRUST_UPDATE":         2,
    "GLOBAL_MODEL":         3,
    "PREDICTION_PROPOSAL":  4,
    "VOTE":                 5,
    "WINNER_SELECTION":     6,
    "REWARD":               7,
}
MESSAGE_NAME = {v: k for k, v in MESSAGE_ID.items()}

TX_MODEL_UPDATE  = "MODEL_UPDATE"
TX_VALIDATION    = "VALIDATION"
TX_TRUST_UPDATE  = "TRUST_UPDATE"
TX_GLOBAL_MODEL  = "GLOBAL_MODEL"
TX_PREDICTION    = "PREDICTION_PROPOSAL"
TX_VOTE          = "VOTE"
TX_WINNER        = "WINNER_SELECTION"
TX_REWARD        = "REWARD"


# ── Transaction dataclass ─────────────────────────────────────────────────────

@dataclass
class Transaction:
    """
    Locally-signed FL transaction.  After submission to Algorand, the
    algorand_txid field is populated with the confirmed on-chain TxID.
    """
    tx_type:       str
    author:        str                          # Algorand address of sender
    payload:       Dict[str, Any]
    timestamp:     float = field(default_factory=time.time)
    tx_hash:       str   = field(default="")
    signature:     str   = field(default="")
    service_id:    int   = EXONUM_SERVICE_ID
    message_id:    int   = field(default=0)
    algorand_txid: str   = field(default="")   # filled after Algorand confirmation

    def __post_init__(self):
        self.message_id = MESSAGE_ID.get(self.tx_type, 0)

    @property
    def sender(self) -> str:
        return self.author

    def _canonical(self) -> str:
        return json.dumps({
            "service_id": self.service_id,
            "message_id": self.message_id,
            "author":     self.author,
            "payload":    self.payload,
            "timestamp":  self.timestamp,
        }, sort_keys=True, separators=(",", ":"))

    def compute_hash(self) -> str:
        return sha256(self._canonical())

    def sign(self, wallet: Wallet) -> "Transaction":
        self.tx_hash  = self.compute_hash()
        self.signature = wallet.sign(self.tx_hash)
        return self

    def is_valid(self) -> bool:
        return self.tx_hash == self.compute_hash()

    def to_note_dict(self, fl_block_index: int = 0) -> dict:
        """
        Compact dict for embedding in the Algorand note field.
        Key names are abbreviated to stay well under 1 024 bytes.
        """
        return {
            "app":  "flobc",
            "v":    1,
            "blk":  fl_block_index,
            "type": self.tx_type,
            "svc":  self.service_id,
            "msg":  self.message_id,
            "by":   self.author,
            "data": self.payload,
            "hash": self.tx_hash,
            "sig":  self.signature,
            "ts":   self.timestamp,
        }

    def to_dict(self) -> dict:
        return {
            "service_id":    self.service_id,
            "message_id":    self.message_id,
            "tx_type":       self.tx_type,
            "author":        self.author,
            "sender":        self.author,
            "payload":       self.payload,
            "timestamp":     self.timestamp,
            "tx_hash":       self.tx_hash,
            "signature":     self.signature,
            "algorand_txid": self.algorand_txid,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Transaction":
        tx = cls(
            tx_type   = d.get("tx_type",
                               MESSAGE_NAME.get(d.get("message_id", 0), "?")),
            author    = d.get("author", d.get("sender", "")),
            payload   = d["payload"],
            timestamp = d["timestamp"],
            tx_hash   = d["tx_hash"],
            signature = d["signature"],
        )
        tx.service_id    = d.get("service_id", EXONUM_SERVICE_ID)
        tx.message_id    = d.get("message_id", MESSAGE_ID.get(tx.tx_type, 0))
        tx.algorand_txid = d.get("algorand_txid", "")
        return tx


# ── Transaction factory helpers ───────────────────────────────────────────────

def make_model_update_tx(wallet: Wallet, trainer_id: int, round_num: int,
                          weights_hash: str, noise_level: float = 0.0) -> Transaction:
    return Transaction(
        tx_type = TX_MODEL_UPDATE,
        author  = wallet.address,
        payload = {"trainer_id": trainer_id, "round_num": round_num,
                   "weights_hash": weights_hash, "noise_level": noise_level},
    ).sign(wallet)


def make_validation_tx(wallet: Wallet, validator_id: int, trainer_id: int,
                        round_num: int, accepted: bool, score: float) -> Transaction:
    return Transaction(
        tx_type = TX_VALIDATION,
        author  = wallet.address,
        payload = {"validator_id": validator_id, "trainer_id": trainer_id,
                   "round_num": round_num, "accepted": accepted,
                   "score": round(score, 6)},
    ).sign(wallet)


def make_trust_update_tx(wallet: Wallet, trainer_id: int, old_score: float,
                          new_score: float, round_num: int) -> Transaction:
    return Transaction(
        tx_type = TX_TRUST_UPDATE,
        author  = wallet.address,
        payload = {"trainer_id": trainer_id, "old_score": round(old_score, 6),
                   "new_score": round(new_score, 6), "round_num": round_num},
    ).sign(wallet)


def make_global_model_tx(wallet: Wallet, round_num: int, weights_hash: str,
                          accuracy: float, accepted_trainers: list) -> Transaction:
    """
    GLOBAL_MODEL transaction — records the aggregated model hash for this round.

    NOTE: trust_scores removed from this payload (was redundant with TRUST_UPDATE
    transactions and caused note-field overflow for 33+ hospitals).
    Individual trust scores are already on-chain in their TRUST_UPDATE transactions.
    """
    return Transaction(
        tx_type = TX_GLOBAL_MODEL,
        author  = wallet.address,
        payload = {"round_num":         round_num,
                   "weights_hash":      weights_hash,
                   "accuracy":          round(accuracy, 6),
                   "accepted_trainers": accepted_trainers,
                   "accepted_count":    len(accepted_trainers)},
    ).sign(wallet)


def make_prediction_tx(wallet: Wallet, trainer_id: int, round_num: int,
                        predictions_hash: str, submit_elapsed: float) -> Transaction:
    return Transaction(
        tx_type = TX_PREDICTION,
        author  = wallet.address,
        payload = {"trainer_id": trainer_id, "round_num": round_num,
                   "predictions_hash": predictions_hash,
                   "submit_elapsed_s": round(submit_elapsed, 4)},
    ).sign(wallet)


def make_vote_tx(wallet: Wallet, voter_id: int, trainer_id: int, round_num: int,
                  accuracy_score: float, timeliness_score: float,
                  vote_score: float) -> Transaction:
    return Transaction(
        tx_type = TX_VOTE,
        author  = wallet.address,
        payload = {"voter_id": voter_id, "trainer_id": trainer_id,
                   "round_num": round_num,
                   "accuracy_score":    round(accuracy_score, 6),
                   "timeliness_score":  round(timeliness_score, 6),
                   "vote_score":        round(vote_score, 6)},
    ).sign(wallet)


def make_winner_tx(wallet: Wallet, round_num: int, winners: list,
                    vote_scores: dict) -> Transaction:
    return Transaction(
        tx_type = TX_WINNER,
        author  = wallet.address,
        payload = {"round_num": round_num, "winners": winners,
                   "vote_scores": {str(k): round(v, 6)
                                   for k, v in vote_scores.items()}},
    ).sign(wallet)


def make_reward_tx(wallet: Wallet, trainer_id: int, round_num: int,
                    contribution: float) -> Transaction:
    return Transaction(
        tx_type = TX_REWARD,
        author  = wallet.address,
        payload = {"trainer_id": trainer_id, "round_num": round_num,
                   "contribution": round(contribution, 6)},
    ).sign(wallet)
