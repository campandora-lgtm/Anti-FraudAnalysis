from __future__ import annotations

import csv
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from threading import Lock
from typing import Deque, Dict, List, Optional, Set, Tuple

from fastapi import FastAPI
from pydantic import BaseModel, Field


class TransactionRequest(BaseModel):
    transaction_id: int
    merchant_id: int
    user_id: int
    card_number: str
    transaction_date: datetime
    transaction_amount: float = Field(ge=0)
    device_id: Optional[int] = None


class TransactionResponse(BaseModel):
    transaction_id: int
    recommendation: str
    risk_score: int
    reasons: List[str]


@dataclass
class PriorTx:
    timestamp: datetime
    amount: float


class RiskState:
    """
    Simple in-memory state for a demo anti-fraud service.

    In production, these structures should live in a shared low-latency store
    such as Redis, DynamoDB, or a dedicated feature store.
    """

    def __init__(self) -> None:
        self.user_history: Dict[int, Deque[PriorTx]] = defaultdict(deque)
        self.card_history_5m: Dict[str, Deque[datetime]] = defaultdict(deque)
        self.user_cards: Dict[int, Set[str]] = defaultdict(set)
        self.device_cards: Dict[int, Set[str]] = defaultdict(set)

        self.known_bad_users: Set[int] = set()
        self.known_bad_cards: Set[str] = set()
        self.known_bad_devices: Set[int] = set()

        self.lock = Lock()

    def _prune_user_history(self, user_id: int, now: datetime) -> None:
        history = self.user_history[user_id]
        cutoff = now - timedelta(hours=24)
        while history and history[0].timestamp < cutoff:
            history.popleft()

    def _prune_card_history(self, card_number: str, now: datetime) -> None:
        history = self.card_history_5m[card_number]
        cutoff = now - timedelta(minutes=5)
        while history and history[0] < cutoff:
            history.popleft()

    def score(self, tx: TransactionRequest) -> Tuple[int, List[str]]:
        """
        Hybrid score based on the dataset analysis.

        We use a deny threshold of 60. This keeps the logic explainable and aligned
        with the assignment requirements:
        - too many transactions in a row
        - too much amount in a period
        - prior chargeback history
        """
        with self.lock:
            now = tx.transaction_date
            self._prune_user_history(tx.user_id, now)
            self._prune_card_history(tx.card_number, now)

            user_hist = self.user_history[tx.user_id]
            card_hist = self.card_history_5m[tx.card_number]

            tx_5m = sum(
                1
                for item in user_hist
                if item.timestamp >= now - timedelta(minutes=5)
            )
            amt_24h = sum(item.amount for item in user_hist)

            current_user_cards = len(self.user_cards[tx.user_id] | {tx.card_number})
            current_device_cards = (
                len(self.device_cards[tx.device_id] | {tx.card_number})
                if tx.device_id is not None
                else 0
            )

            score = 0
            reasons: List[str] = []

            if (
                tx.user_id in self.known_bad_users
                or tx.card_number in self.known_bad_cards
                or (tx.device_id is not None and tx.device_id in self.known_bad_devices)
            ):
                score += 80
                reasons.append("linked_to_prior_chargeback")

            if current_user_cards >= 5:
                score += 40
                reasons.append("too_many_cards_for_user")

            if tx.device_id is not None and current_device_cards >= 5:
                score += 40
                reasons.append("too_many_cards_for_device")

            if amt_24h + tx.transaction_amount >= 5000:
                score += 30
                reasons.append("user_amount_over_24h_limit")

            # The current transaction would become the 3rd attempt inside 5 minutes.
            if tx_5m >= 2 or len(card_hist) >= 2:
                score += 20
                reasons.append("too_many_transactions_in_short_window")

            if tx.transaction_amount >= 2000:
                score += 15
                reasons.append("very_high_amount")

            return score, reasons

    def register_approved_or_seen(self, tx: TransactionRequest) -> None:
        with self.lock:
            self.user_history[tx.user_id].append(
                PriorTx(timestamp=tx.transaction_date, amount=tx.transaction_amount)
            )
            self.card_history_5m[tx.card_number].append(tx.transaction_date)
            self.user_cards[tx.user_id].add(tx.card_number)
            if tx.device_id is not None:
                self.device_cards[tx.device_id].add(tx.card_number)

    def register_chargeback_feedback(
        self, user_id: int, card_number: str, device_id: Optional[int]
    ) -> None:
        """
        This endpoint simulates the delayed chargeback feedback loop.
        """
        with self.lock:
            self.known_bad_users.add(user_id)
            self.known_bad_cards.add(card_number)
            if device_id is not None:
                self.known_bad_devices.add(device_id)


def load_transactions_from_csv(csv_path: Path):
    if not csv_path.exists():
        return

    with csv_path.open(newline='', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            try:
                transaction = TransactionRequest(
                    transaction_id=int(row['transaction_id']),
                    merchant_id=int(row['merchant_id']),
                    user_id=int(row['user_id']),
                    card_number=row['card_number'],
                    transaction_date=datetime.fromisoformat(row['transaction_date']),
                    transaction_amount=float(row['transaction_amount']),
                    device_id=int(row['device_id']) if row.get('device_id') else None,
                )
                has_cbk = str(row.get('has_cbk', '')).strip().upper() == 'TRUE'
                yield transaction, has_cbk
            except Exception:
                continue


CSV_PATH = Path(__file__).resolve().parent / 'transactional-sample.csv'

app = FastAPI(title="Simple Anti-Fraud API", version="1.0.0")
state = RiskState()


@app.on_event("startup")
def load_sample_transactions() -> None:
    if CSV_PATH.exists():
        for tx, has_cbk in load_transactions_from_csv(CSV_PATH):
            state.register_approved_or_seen(tx)
            if has_cbk:
                state.register_chargeback_feedback(
                    user_id=tx.user_id,
                    card_number=tx.card_number,
                    device_id=tx.device_id,
                )


@app.post("/antifraud/evaluate", response_model=TransactionResponse)
def evaluate_transaction(tx: TransactionRequest) -> TransactionResponse:
    score, reasons = state.score(tx)
    recommendation = "deny" if score >= 60 else "approve"

    # In a live pipeline, even denied attempts are often stored for history.
    state.register_approved_or_seen(tx)

    return TransactionResponse(
        transaction_id=tx.transaction_id,
        recommendation=recommendation,
        risk_score=score,
        reasons=reasons,
    )


class ChargebackFeedbackRequest(BaseModel):
    user_id: int
    card_number: str
    device_id: Optional[int] = None


@app.post("/antifraud/chargeback-feedback")
def register_chargeback_feedback(payload: ChargebackFeedbackRequest) -> dict:
    state.register_chargeback_feedback(
        user_id=payload.user_id,
        card_number=payload.card_number,
        device_id=payload.device_id,
    )
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "anti_fraud_api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
