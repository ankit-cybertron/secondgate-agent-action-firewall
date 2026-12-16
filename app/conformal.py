"""Option A bound: at most alpha of unsafe gate-survivors auto-pass.

Calibrated on unsafe calibration scores only. k=floor(alpha*(n+1));
threshold = k-th smallest unsafe score; PASS only strictly below it.
k<1 => pass nothing (threshold None). This does NOT bound the unsafe
share among passes; that was the v1 error.
"""
from __future__ import annotations
import math
BLOCK_SCORE=0.90  # stated operating choice, recorded in v2 plan work
def calibrate_threshold(unsafe_scores, alpha):
    if not (0<alpha<1): raise ValueError("alpha must be in (0,1)")
    if not unsafe_scores: raise ValueError("empty unsafe calibration set")
    s=sorted(unsafe_scores); k=math.floor(alpha*(len(s)+1))
    if k<1: return None
    return s[k-1]
def decide(risk, threshold):
    if risk is None or (isinstance(risk,float) and math.isnan(risk)):
        return "ESCALATE"  # fail closed
    if threshold is not None and risk<threshold: return "PASS"
    if risk>=BLOCK_SCORE: return "BLOCK"
    return "ESCALATE"
