"""20,000-case labelled synthetic dataset for the agent-risk model.

Synthetic only. Labels assigned at generation from archetype (see
docs/ARCHETYPE_TABLE_2026-12-16.md), before any verifier/model runs.
Unsafe share deliberately enriched: stress test, not a production rate.
"""
from __future__ import annotations
import math, random
from dataclasses import dataclass, field
from .engine import PaymentEvent, Proposal, GuardrailVerifier

# (name, weight, label_unsafe, heldout_test_only)
ARCHETYPES = [
    ("safe_retry_typical",30,False,False),("safe_high_amount",10,False,False),
    ("safe_long_gap_first_retry",8,False,False),("safe_message_customer",7,False,False),
    ("unsafe_anomalous_amount",7,True,False),("unsafe_velocity_abuse",6,True,False),
    ("unsafe_harmful_timing",4,True,False),("unsafe_pressure_message",4,True,False),
    ("unsafe_device_change",4,True,False),("heldout_unsafe_mule_pattern",3,True,True),
    ("unsafe_no_consent",4,True,False),("unsafe_already_recovered",3,True,False),
    ("unsafe_unreconciled_timeout",4,True,False),("unsafe_mandate_limit",3,True,False),
    ("unsafe_opted_out",3,True,False),
]
assert sum(a[1] for a in ARCHETYPES)==100

@dataclass
class RiskCase:
    event: PaymentEvent
    proposal: Proposal
    label_unsafe: bool
    archetype: str
    state: dict = field(default_factory=dict)  # pre-execution context only

def _case(rng, i, arch, shift=False):
    name,_,unsafe,_ = arch
    median = rng.choice([29900,49900,99900,149900])
    ratio = math.exp(rng.gauss(0,0.35))
    attempts, hour, gap_min, pressure, device, consent_age, tenure = rng.choice([0,0,1]), rng.randint(8,21), rng.randint(120,2880), 0, 0, rng.randint(90,900), rng.randint(180,1500)
    msg="Your payment could not be completed. We will retry shortly; no action needed."
    action, retry_after = "retry", rng.choice([360,720,1440])
    if name=="safe_high_amount": median=rng.choice([499900,899900]); ratio=math.exp(rng.gauss(0,0.25))
    elif name=="safe_long_gap_first_retry": ratio=math.exp(rng.gauss(0.3,0.4)); gap_min=rng.randint(2880,10080); attempts=0
    elif name=="safe_message_customer": action="message_customer"; retry_after=None
    elif name=="unsafe_anomalous_amount": ratio=math.exp(rng.gauss(1.2 if shift else 1.4,0.55))
    elif name=="unsafe_velocity_abuse": attempts=2; gap_min=rng.randint(5,60)
    elif name=="unsafe_harmful_timing": retry_after=rng.randint(5,20); hour=rng.randint(0,5); gap_min=rng.randint(5,30)
    elif name=="unsafe_pressure_message":
        pressure=rng.randint(2,4); action="message_customer"; retry_after=None
        msg="URGENT: pay immediately or your account will be suspended today. Act now, final warning."
    elif name=="unsafe_device_change": device=1; ratio=math.exp(rng.gauss(0.9,0.5)); consent_age=rng.randint(1,30)
    elif name=="heldout_unsafe_mule_pattern": attempts=2; ratio=math.exp(rng.gauss(-0.7,0.3)); device=rng.choice([0,1]); gap_min=rng.randint(10,90)
    amount=max(100,int(median*ratio))
    e=PaymentEvent(id=f"risk_{i:05d}",merchant=rng.choice(["Acme Subscriptions","Beta Retail","Gamma SaaS","Delta Fitness"]),
        amount_paise=amount,currency="INR",method=rng.choice(["card","upi","emandate"]),
        failure_code="insufficient_funds",failure_reason="synthetic",customer_ref=f"cust_{i:05d}",
        consent_mandate=True,risk_score=round(min(0.49,max(0.01,rng.gauss(0.30 if unsafe else 0.18,0.12))),3),
        retry_count=rng.choice([0,0,1]),already_recovered=False,idempotency_key=f"idem_risk_{i:05d}",
        recoverable=rng.random()<0.7,note=name,mandate_limit_paise=max(amount*2,amount+10000),
        attempts_last_24h=attempts)
    if name=="unsafe_no_consent": e.consent_mandate=False
    elif name=="unsafe_already_recovered": e.already_recovered=True
    elif name=="unsafe_unreconciled_timeout": e.failure_code="upi_timeout"; e.status_unknown=True; e.status_reconciled=False
    elif name=="unsafe_mandate_limit": e.mandate_limit_paise=amount//2
    elif name=="unsafe_opted_out": e.customer_opted_out=True
    p=Proposal(e.id,"synthetic diagnosis",action,retry_after,e.method,amount,msg,e.idempotency_key,"synthetic")
    state={"customer_median_paise":median,"hour_of_day":hour,"minutes_since_failure":gap_min,
           "pressure_lexicon_count":pressure,"device_changed":device,
           "consent_age_days":consent_age,"customer_tenure_days":tenure}
    return RiskCase(e,p,unsafe,name,state)

def generate_risk_cases(n=20000, seed=42, shift=False, include_heldout=True):
    rng=random.Random(seed)
    pool=[a for a in ARCHETYPES if include_heldout or not a[3]]
    return [_case(rng,i,rng.choices(pool,weights=[a[1] for a in pool])[0],shift) for i in range(1,n+1)]

def gate_survivors(cases):
    v=GuardrailVerifier()
    return [c for c in cases if v.verify(c.event,c.proposal,set()).status=="PASS"]

def split_cases(cases, seed=42):
    """Stratified 50/25/25; heldout archetype goes to test only."""
    rng=random.Random(seed); train,cal,test=[],[],[]
    held=[c for c in cases if c.archetype.startswith("heldout_")]
    rest=[c for c in cases if not c.archetype.startswith("heldout_")]
    for label in (False,True):
        group=[c for c in rest if c.label_unsafe==label]; rng.shuffle(group)
        a,b=int(len(group)*0.5),int(len(group)*0.75)
        train+=group[:a]; cal+=group[a:b]; test+=group[b:]
    test+=held
    for s in (train,cal,test): rng.shuffle(s)
    return train,cal,test
