"""Simulated money movement: double-entry ledger + payment state timeline.

No real money, bank, or Razorpay API is touched. This models what execution
*would* do after the firewall returns PASS, so the demo can show balances
changing step by step, and, just as importantly, show zero movement on
BLOCK / ESCALATE.

All amounts are integer paise. Every journal balances: total debits equal
total credits, enforced at posting time.
"""
from dataclasses import asdict, dataclass, field

# Simulated platform fee, stated as an assumption, not a Razorpay quote.
PLATFORM_FEE_BPS = 200  # 2.00%


@dataclass
class LedgerEntry:
    account: str
    debit_paise: int = 0
    credit_paise: int = 0
    memo: str = ""


@dataclass
class Journal:
    journal_id: str
    event_id: str
    kind: str  # capture | settlement | refund
    entries: list[LedgerEntry] = field(default_factory=list)

    def balanced(self) -> bool:
        return (sum(e.debit_paise for e in self.entries)
                == sum(e.credit_paise for e in self.entries))


class SimulatedLedger:
    """Accounts: customer:<id>, merchant:<id>, platform_fees, settlement_bank."""

    def __init__(self):
        self.journals: list[Journal] = []
        self.balances: dict[str, int] = {}  # net credit-positive paise
        self._seq = 0

    def _post(self, event_id: str, kind: str, entries: list[LedgerEntry]) -> Journal:
        self._seq += 1
        journal = Journal(f"jrn_{self._seq:04d}", event_id, kind, entries)
        if not journal.balanced():
            raise ValueError(f"unbalanced journal for {event_id}")
        for e in entries:
            self.balances[e.account] = (self.balances.get(e.account, 0)
                                        + e.credit_paise - e.debit_paise)
        self.journals.append(journal)
        return journal

    def capture_and_settle(self, event_id: str, customer_id: str,
                           merchant_id: str, amount_paise: int) -> list[Journal]:
        """Retry succeeds: customer is debited, merchant credited net of fee."""
        fee = amount_paise * PLATFORM_FEE_BPS // 10000
        capture = self._post(event_id, "capture", [
            LedgerEntry(f"customer:{customer_id}", debit_paise=amount_paise,
                        memo="retry captured from customer"),
            LedgerEntry("settlement_bank", credit_paise=amount_paise,
                        memo="funds held for settlement"),
        ])
        settle = self._post(event_id, "settlement", [
            LedgerEntry("settlement_bank", debit_paise=amount_paise,
                        memo="settlement released"),
            LedgerEntry(f"merchant:{merchant_id}",
                        credit_paise=amount_paise - fee,
                        memo="merchant payout, net of simulated 2% fee"),
            LedgerEntry("platform_fees", credit_paise=fee,
                        memo="simulated platform fee"),
        ])
        return [capture, settle]

    def snapshot(self) -> dict:
        return {
            "simulated": True,
            "platform_fee_bps_assumption": PLATFORM_FEE_BPS,
            "balances_paise": dict(sorted(self.balances.items())),
            "journals": [asdict(j) for j in self.journals],
            "all_journals_balanced": all(j.balanced() for j in self.journals),
            "total_moved_paise": sum(
                e.credit_paise for j in self.journals for e in j.entries
                if j.kind == "capture"),
        }


def execution_timeline(verdict_status: str, action: str, recovered: bool,
                       amount_paise: int, reasons: list[str]) -> list[dict]:
    """Webhook-style state steps the demo renders as money moving, or not."""
    steps = [{"state": "payment.failed", "money_moved_paise": 0,
              "note": "original attempt failed, no capture"}]
    if verdict_status == "BLOCK":
        steps.append({"state": "firewall.blocked", "money_moved_paise": 0,
                      "note": "execution halted before any debit: "
                              + ("; ".join(reasons) or "policy check failed")})
        steps.append({"state": "payment.unchanged", "money_moved_paise": 0,
                      "note": "customer and merchant balances untouched"})
        return steps
    if verdict_status == "ESCALATE":
        steps.append({"state": "firewall.escalated", "money_moved_paise": 0,
                      "note": "held for human review, no debit while waiting"})
        return steps
    steps.append({"state": "firewall.passed", "money_moved_paise": 0,
                  "note": f"all checks passed, action '{action}' authorised"})
    if recovered:
        steps += [
            {"state": "retry.authorized", "money_moved_paise": 0,
             "note": "issuer authorised the retry"},
            {"state": "payment.captured", "money_moved_paise": amount_paise,
             "note": "customer debited, funds in settlement"},
            {"state": "settlement.completed", "money_moved_paise": amount_paise,
             "note": "merchant credited net of simulated 2% fee"},
        ]
    else:
        steps.append({"state": "retry.attempted", "money_moved_paise": 0,
                      "note": "authorised attempt did not recover, no capture"})
    return steps
