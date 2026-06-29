"""
FLoBC Real Blockchain — Algorand Testnet Edition
=================================================
Every FL training round now submits its transactions to the LIVE Algorand
testnet (AlgoNode public endpoint — no API key, no signup required).

Architecture
------------
  Local layer  : Block dataclass + ProofOfStake (same pBFT-style voting as before)
  On-chain layer: Each FL transaction → one Algorand PaymentTxn (0 ALGO to self)
                  with the FL payload encoded in the 'note' field (≤ 1 024 bytes)

Each committed Block carries:
  algorand_txids  — list of Algorand TxIDs (one per FL transaction in the block)
  algorand_round  — the Algorand block number where the last tx was confirmed

Payer account
-------------
One "payer" Algorand account pays the testnet transaction fees on behalf of all
trainers and validators.  On first run, the payer account is generated and saved
to blockchain/payer_account.json.  Fund it from the faucet before running:
  https://bank.testnet.algorand.network/

Fees: 0.001 ALGO per FL transaction.  A 30-round experiment with 7 trainers
and 3 validators submits ~1 080 transactions = 1.08 ALGO needed.
The testnet faucet dispenses 10 ALGO — more than enough.
"""

import json
import os
import time
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

from blockchain.crypto       import sha256, MerkleTree
from blockchain.transaction  import Transaction
from blockchain.algorand_client import (
    get_algod, encode_note, wait_for_confirmation,
    explorer_tx_url, explorer_addr_url,
    FAUCET_URL, EXPLORER_URL,
)

PAYER_FILE = os.path.join(os.path.dirname(__file__), "payer_account.json")


# ── Block dataclass ───────────────────────────────────────────────────────────

@dataclass
class Block:
    index:          int
    previous_hash:  str
    transactions:   List[Transaction]
    validator:      str
    stake_votes:    Dict[str, float]
    timestamp:      float      = field(default_factory=time.time)
    nonce:          int        = 0
    block_hash:     str        = field(default="")
    merkle_root:    str        = field(default="")
    algorand_txids: List[str]  = field(default_factory=list)
    algorand_round: int        = 0

    def _compute_merkle(self) -> str:
        return MerkleTree([tx.tx_hash for tx in self.transactions]).root

    def _header_string(self) -> str:
        return json.dumps({
            "index":         self.index,
            "previous_hash": self.previous_hash,
            "merkle_root":   self.merkle_root,
            "validator":     self.validator,
            "stake_votes":   self.stake_votes,
            "timestamp":     self.timestamp,
            "nonce":         self.nonce,
        }, sort_keys=True, separators=(",", ":"))

    def compute_hash(self) -> str:
        return sha256(self._header_string())

    def finalise(self) -> "Block":
        self.merkle_root = self._compute_merkle()
        self.block_hash  = self.compute_hash()
        return self

    def is_valid(self, previous_hash: str) -> bool:
        if self.previous_hash != previous_hash:
            return False
        if self.block_hash != self.compute_hash():
            return False
        if self.merkle_root != self._compute_merkle():
            return False
        for tx in self.transactions:
            if not tx.is_valid():
                return False
        return True

    def to_dict(self) -> dict:
        links = [explorer_tx_url(txid) for txid in self.algorand_txids]
        return {
            "index":           self.index,
            "previous_hash":   self.previous_hash,
            "merkle_root":     self.merkle_root,
            "validator":       self.validator,
            "stake_votes":     self.stake_votes,
            "timestamp":       self.timestamp,
            "nonce":           self.nonce,
            "block_hash":      self.block_hash,
            "algorand_txids":  self.algorand_txids,
            "algorand_round":  self.algorand_round,
            "algorand_links":  links,
            "transactions":    [tx.to_dict() for tx in self.transactions],
        }

    def summary(self) -> str:
        return (f"Block #{self.index} | hash={self.block_hash[:12]}... | "
                f"txs={len(self.transactions)} | "
                f"algo_round={self.algorand_round} | "
                f"validator={self.validator[:12]}...")


# ── Proof-of-Stake (unchanged local logic) ────────────────────────────────────

class ProofOfStake:
    """
    Lightweight pBFT-style PoS — unchanged from original.
    Provides FL-level Byzantine fault tolerance on top of Algorand's consensus.
    """

    def __init__(self, validators: Dict[str, float]):
        self.validators = dict(validators)

    def total_stake(self) -> float:
        return sum(self.validators.values()) or 1.0

    def select_proposer(self) -> str:
        return max(self.validators, key=lambda a: self.validators[a])

    def vote(self, voter_address: str, agree: bool,
             votes: Dict[str, float]) -> Dict[str, float]:
        if agree and voter_address in self.validators:
            votes[voter_address] = self.validators[voter_address]
        return votes

    def has_consensus(self, votes: Dict[str, float]) -> bool:
        return sum(votes.values()) > self.total_stake() * (2 / 3)

    def update_stake(self, address: str, new_stake: float):
        if address in self.validators:
            self.validators[address] = max(0.001, new_stake)


# ── Real Blockchain (Algorand-backed) ────────────────────────────────────────

class RealBlockchain:
    """
    Cryptographically linked chain of Blocks submitted to Algorand testnet.

    Public API (same as before)
    ---------------------------
    propose_block(transactions, validator_address, pos, all_validator_addresses)
        → Run local PoS, submit to Algorand, return committed Block.
    get_chain() / get_block(index) / is_chain_valid() / export_json() / print_chain()

    First-run setup
    ---------------
    A payer account is generated and saved to blockchain/payer_account.json.
    Fund it at https://bank.testnet.algorand.network/ before running experiments.
    """

    GENESIS_HASH = "0" * 64

    def __init__(self):
        self._chain:   List[Block] = []
        self._pending: List[Transaction] = []
        self._algod    = None
        self._payer_address = ""
        self._payer_key     = ""
        self._init_algorand()
        self._create_genesis()

    # ── Algorand setup ────────────────────────────────────────────────────────

    def _init_algorand(self):
        """Connect to Algorand testnet and load or create the payer account."""
        try:
            self._algod = get_algod()
            status = self._algod.status()
            print(f"  [Algorand] Connected to testnet  "
                  f"(last round: {status['last-round']})")
        except Exception as e:
            raise RuntimeError(
                f"Cannot connect to Algorand testnet: {e}\n"
                f"Check your internet connection. AlgoNode URL: "
                f"https://testnet-api.algonode.cloud"
            ) from e

        self._load_or_create_payer()

    def _load_or_create_payer(self):
        """Load existing payer account or generate a new one."""
        if os.path.exists(PAYER_FILE):
            with open(PAYER_FILE) as f:
                data = json.load(f)
            self._payer_address = data["address"]
            self._payer_key     = data["private_key"]
            print(f"  [Algorand] Payer account loaded: {self._payer_address}")
        else:
            from algosdk.account import generate_account
            pk, addr = generate_account()
            os.makedirs(os.path.dirname(PAYER_FILE), exist_ok=True)
            with open(PAYER_FILE, "w") as f:
                json.dump({"address": addr, "private_key": pk}, f, indent=2)
            self._payer_address = addr
            self._payer_key     = pk
            print(f"\n  [Algorand] NEW payer account created and saved.")
            print(f"  [Algorand] Address : {addr}")
            print(f"  [Algorand] Fund at : {FAUCET_URL}")
            print(f"  [Algorand] Then re-run your experiment.\n")

        self._check_balance()

    def _check_balance(self):
        """Warn or abort if the payer account has insufficient ALGO."""
        try:
            info    = self._algod.account_info(self._payer_address)
            balance = info.get("amount", 0)
            algo    = balance / 1_000_000
            print(f"  [Algorand] Payer balance: {algo:.4f} ALGO  "
                  f"({explorer_addr_url(self._payer_address)})")
            if balance < 500_000:           # < 0.5 ALGO
                print(f"\n  *** PAYER ACCOUNT NEEDS FUNDING ***")
                print(f"  Address : {self._payer_address}")
                print(f"  Faucet  : {FAUCET_URL}")
                if balance < 100_000:       # < 0.1 ALGO (below minimum balance)
                    raise ValueError(
                        f"Payer account has only {algo:.4f} ALGO.\n"
                        f"Fund it at {FAUCET_URL} then re-run."
                    )
                print(f"  Warning : balance low — fund before running large experiments.\n")
        except ValueError:
            raise
        except Exception as e:
            print(f"  [Algorand] Could not check balance: {e}")

    # ── Genesis block (local only — no Algorand submission) ───────────────────

    def _create_genesis(self):
        genesis = Block(
            index=0,
            previous_hash=self.GENESIS_HASH,
            transactions=[],
            validator="GENESIS",
            stake_votes={"GENESIS": 1.0},
            timestamp=0.0,
        ).finalise()
        self._chain.append(genesis)
        print(f"  [Blockchain] Genesis block  hash={genesis.block_hash[:16]}...")

    # ── Transaction pool ───────────────────────────────────────────────────────

    def add_transaction(self, tx: Transaction):
        if not tx.is_valid():
            raise ValueError(f"Invalid transaction: {tx.tx_hash}")
        self._pending.append(tx)

    def pending_count(self) -> int:
        return len(self._pending)

    # ── Block proposal ─────────────────────────────────────────────────────────

    def propose_block(self,
                      transactions: List[Transaction],
                      validator_address: str,
                      pos: ProofOfStake,
                      all_validator_addresses: List[str]) -> Optional[Block]:
        """
        1. Build candidate Block locally.
        2. Run pBFT-style PoS voting (same as before).
        3. If consensus reached → submit all transactions to Algorand testnet.
        4. Wait for confirmation, record Algorand TxIDs and round in the Block.
        5. Commit Block to local chain.
        """
        if not transactions:
            return None

        candidate = Block(
            index=len(self._chain),
            previous_hash=self._chain[-1].block_hash,
            transactions=transactions,
            validator=validator_address,
            stake_votes={},
        )
        candidate.finalise()

        # ── Local PoS voting ──────────────────────────────────────────────────
        votes: Dict[str, float] = {}
        for addr in all_validator_addresses:
            block_ok = candidate.is_valid(self._chain[-1].block_hash)
            votes    = pos.vote(addr, block_ok, votes)

        if not pos.has_consensus(votes):
            print(f"  [Blockchain] ! Consensus FAILED for block #{candidate.index}")
            return None

        candidate.stake_votes = votes
        candidate.block_hash  = candidate.compute_hash()

        # ── Submit to Algorand testnet ────────────────────────────────────────
        print(f"  [Algorand] Submitting {len(transactions)} txs "
              f"for FL block #{candidate.index}...")
        try:
            txids, algo_round = self._submit_to_algorand(
                transactions, candidate.index
            )
            candidate.algorand_txids = txids
            candidate.algorand_round = algo_round

            # Write Algorand TxIDs back into individual Transaction objects
            for tx, txid in zip(transactions, txids):
                tx.algorand_txid = txid

            print(f"  [Algorand] Block #{candidate.index} confirmed "
                  f"at Algorand round {algo_round}")
            print(f"  [Algorand] Last tx: {explorer_tx_url(txids[-1])}")

        except Exception as exc:
            print(f"  [Algorand] ERROR: {exc}")
            print(f"  [Blockchain] Block #{candidate.index} recorded locally only.")

        self._chain.append(candidate)
        self._pending.clear()
        return candidate

    # ── Algorand transaction submission ───────────────────────────────────────

    def _submit_to_algorand(self,
                            fl_txs: List[Transaction],
                            block_index: int):
        """
        Submit each FL transaction as an Algorand PaymentTxn (0 ALGO to self)
        with the FL payload in the note field.

        Strategy: broadcast all txs without waiting, then wait once for the
        last tx to confirm.  Total wait time per FL round ≈ 4–8 seconds
        regardless of transaction count.
        """
        from algosdk import transaction as algo_txn

        params           = self._algod.suggested_params()
        params.flat_fee  = True
        params.fee       = 1000          # 0.001 ALGO per tx

        submitted_txids = []

        for fl_tx in fl_txs:
            note = encode_note(fl_tx.to_note_dict(block_index))

            txn = algo_txn.PaymentTxn(
                sender   = self._payer_address,
                sp       = params,
                receiver = self._payer_address,
                amt      = 0,
                note     = note,
            )
            signed = txn.sign(self._payer_key)
            txid   = self._algod.send_transaction(signed)
            submitted_txids.append(txid)

        # Wait for the last transaction to be confirmed
        info          = wait_for_confirmation(self._algod, submitted_txids[-1],
                                              max_rounds=15)
        confirmed_round = info.get("confirmed-round", 0)
        return submitted_txids, confirmed_round

    # ── Query ─────────────────────────────────────────────────────────────────

    def latest_block(self) -> Block:
        return self._chain[-1]

    def get_block(self, index: int) -> Optional[Block]:
        if 0 <= index < len(self._chain):
            return self._chain[index]
        return None

    def get_chain(self) -> List[Block]:
        return list(self._chain)

    def length(self) -> int:
        return len(self._chain)

    # ── Validation ─────────────────────────────────────────────────────────────

    def is_chain_valid(self) -> bool:
        """Verify local hash chain integrity (fast local check)."""
        for i in range(1, len(self._chain)):
            curr = self._chain[i]
            prev = self._chain[i - 1]
            if not curr.is_valid(prev.block_hash):
                print(f"  [Blockchain] Block #{i} INVALID")
                return False
        return True

    def verify_on_algorand(self) -> bool:
        """
        Deep verification: confirm every stored TxID exists on Algorand testnet.
        Slow (one indexer call per block) — use after experiments for audit.
        """
        from blockchain.algorand_client import get_indexer
        idx = get_indexer()
        all_ok = True
        for blk in self._chain[1:]:           # skip genesis (no txids)
            for txid in blk.algorand_txids:
                try:
                    info = idx.transaction(txid)
                    cr   = info.get("transaction", {}).get("confirmed-round", 0)
                    if not cr:
                        print(f"  [Algorand] TxID {txid[:16]}... NOT confirmed")
                        all_ok = False
                except Exception as e:
                    print(f"  [Algorand] TxID {txid[:16]}... ERROR: {e}")
                    all_ok = False
        return all_ok

    # ── Export ─────────────────────────────────────────────────────────────────

    def export_json(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        data = {
            "network":            "Algorand Testnet (AlgoNode)",
            "payer_address":      self._payer_address,
            "payer_explorer":     explorer_addr_url(self._payer_address),
            "chain_length":       len(self._chain),
            "is_valid":           self.is_chain_valid(),
            "blocks":             [b.to_dict() for b in self._chain],
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2, default=str)
        print(f"  [Blockchain] Chain exported → {path}")
        print(f"  [Algorand]   Payer explorer → "
              f"{explorer_addr_url(self._payer_address)}")

    # ── Pretty print ───────────────────────────────────────────────────────────

    def print_chain(self, max_blocks: int = 10):
        print(f"\n  {'='*70}")
        print(f"  BLOCKCHAIN  |  length={len(self._chain)}  "
              f"|  valid={self.is_chain_valid()}  "
              f"|  network=Algorand Testnet")
        print(f"  Payer: {self._payer_address}")
        print(f"  {'='*70}")
        for blk in self._chain[:max_blocks]:
            print(f"  Block #{blk.index:3d} | "
                  f"hash={blk.block_hash[:14]}... | "
                  f"txs={len(blk.transactions):2d} | "
                  f"algo_round={blk.algorand_round}")
            for tx in blk.transactions:
                algo = f"  algo={tx.algorand_txid[:10]}..." \
                       if tx.algorand_txid else ""
                print(f"    -> [{tx.tx_type:<22}] "
                      f"by={tx.author[:12]}...{algo}")
        if len(self._chain) > max_blocks:
            print(f"  ... ({len(self._chain) - max_blocks} more blocks)")
        print(f"  {'='*70}\n")
