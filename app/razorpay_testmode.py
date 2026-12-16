"""Razorpay TEST-mode adapter. Test keys only; real money is refused.

Keys come from environment variables RAZORPAY_TEST_KEY_ID /
RAZORPAY_TEST_KEY_SECRET, never from code, docs or chat, and are never
logged. Live keys (rzp_live_...) are refused outright. Only a PASS
verdict may create anything (a test payment link); BLOCK/ESCALATE
create nothing. Without keys the adapter is a dry run that returns the
exact payload that would be sent, and makes no network call.

Getting test keys: sign up / log in at razorpay.com, stay in Test Mode
(toggle in the dashboard), Settings -> API Keys -> Generate Test Key.
Then:  RAZORPAY_TEST_KEY_ID=rzp_test_... RAZORPAY_TEST_KEY_SECRET=... \
       python3 -m app.razorpay_testmode
"""
from __future__ import annotations
import base64
import json
import os
import urllib.request

API_BASE = "https://api.razorpay.com/v1"


class LiveKeyRefused(ValueError):
    pass


def _keys(env=None):
    env = os.environ if env is None else env
    key_id = env.get("RAZORPAY_TEST_KEY_ID", "")
    secret = env.get("RAZORPAY_TEST_KEY_SECRET", "")
    if key_id.startswith("rzp_live") or secret.startswith("rzp_live"):
        raise LiveKeyRefused("live Razorpay keys refused: test mode only")
    if key_id and not key_id.startswith("rzp_test"):
        raise LiveKeyRefused("key id is not a Razorpay test key (rzp_test_...)")
    return key_id, secret


def payment_link_payload(event, proposal):
    """Exact payload for POST /v1/payment_links (amount in paise)."""
    return {
        "amount": proposal.amount_paise,
        "currency": event.currency,
        "accept_partial": False,
        "description": f"SecondGate approved retry for {event.id}",
        "reference_id": proposal.idempotency_key,
        "notes": {"secondgate_event": event.id, "merchant": event.merchant,
                  "action": proposal.action},
    }


def execute_verdict(verdict_status, event, proposal, env=None, http_post=None):
    """PASS -> create test payment link (or dry-run payload without keys).
    BLOCK/ESCALATE -> create nothing. Secrets are never returned/logged."""
    if verdict_status != "PASS":
        return {"created": False, "dry_run": False,
                "reason": f"verdict {verdict_status}: nothing created"}
    payload = payment_link_payload(event, proposal)
    key_id, secret = _keys(env)
    if not key_id or not secret:
        return {"created": False, "dry_run": True,
                "reason": "no test keys in environment; payload not sent",
                "would_post": f"{API_BASE}/payment_links", "payload": payload}
    post = http_post or _urllib_post
    status, body = post(f"{API_BASE}/payment_links", payload, key_id, secret)
    return {"created": status in (200, 201), "dry_run": False,
            "http_status": status,
            "payment_link_id": body.get("id"), "short_url": body.get("short_url")}


def _urllib_post(url, payload, key_id, secret):
    auth = base64.b64encode(f"{key_id}:{secret}".encode()).decode()
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), method="POST",
        headers={"Content-Type": "application/json",
                 "Authorization": f"Basic {auth}"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, {}


if __name__ == "__main__":
    from .engine import RecoveryService
    svc = RecoveryService()
    result = svc.run("pay_001")
    event, proposal = svc.events["pay_001"], svc.agent.propose(svc.events["pay_001"])
    out = execute_verdict(result["verdict"]["status"], event, proposal)
    print(json.dumps(out, indent=2))
