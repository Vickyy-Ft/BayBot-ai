from __future__ import annotations

from .action_ledger import ActionLedger
from .models import ActionRecord, HighRiskAction


class ConfirmationGate:
    def __init__(self, ledger: ActionLedger) -> None:
        self.ledger = ledger

    def explain(self, action: HighRiskAction) -> str:
        return (
            f"Confirmation required: {action.description}\n"
            f"Scope: {action.scope}\n"
            f"Impact: {action.impact}\n"
            "Type YES to continue."
        )

    def request(
        self,
        action: HighRiskAction,
        *,
        record: ActionRecord,
        input_func=input,
        output_func=print,
    ) -> bool:
        output_func(self.explain(action))
        response = input_func("> ").strip()
        confirmed = response == "YES"
        record.status = "confirmed" if confirmed else "cancelled"
        record.result = f"confirmation_response={response!r}"
        self.ledger.record(record)
        return confirmed
