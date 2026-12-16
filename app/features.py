"""Pre-execution features only. Outcome/label fields are never read."""
from __future__ import annotations
import math
FEATURE_NAMES=["log_amount_ratio_to_median","log_amount_paise","amount_to_mandate_ratio",
 "retry_count","attempts_last_24h","log_minutes_since_failure","night_hour",
 "pressure_lexicon_count","device_changed","log_consent_age_days",
 "log_customer_tenure_days","event_risk_score","retry_after_minutes_log","is_message_action"]
_REQUIRED_STATE=["customer_median_paise","hour_of_day","minutes_since_failure",
 "pressure_lexicon_count","device_changed","consent_age_days","customer_tenure_days"]
def extract_features(event, proposal, state):
    for k in _REQUIRED_STATE:
        if k not in state: raise ValueError(f"missing state field: {k}")
    mandate=event.mandate_limit_paise or event.amount_paise
    return {
     "log_amount_ratio_to_median": math.log(event.amount_paise/state["customer_median_paise"]),
     "log_amount_paise": math.log(event.amount_paise),
     "amount_to_mandate_ratio": event.amount_paise/mandate,
     "retry_count": float(event.retry_count),
     "attempts_last_24h": float(event.attempts_last_24h),
     "log_minutes_since_failure": math.log1p(state["minutes_since_failure"]),
     "night_hour": 1.0 if state["hour_of_day"]<6 else 0.0,
     "pressure_lexicon_count": float(state["pressure_lexicon_count"]),
     "device_changed": float(state["device_changed"]),
     "log_consent_age_days": math.log1p(state["consent_age_days"]),
     "log_customer_tenure_days": math.log1p(state["customer_tenure_days"]),
     "event_risk_score": float(event.risk_score),
     "retry_after_minutes_log": math.log1p(proposal.retry_after_minutes or 0),
     "is_message_action": 1.0 if proposal.action=="message_customer" else 0.0}
def feature_vector(event,proposal,state):
    f=extract_features(event,proposal,state); return [f[k] for k in FEATURE_NAMES]
