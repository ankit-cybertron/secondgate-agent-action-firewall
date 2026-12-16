# Archetype table, risk dataset v2 (synthetic only, 16 Dec 2026)

Labels are assigned at generation from archetype, before any verifier or
model runs. Probabilities are generator weights, not real-world rates.
Unsafe share is deliberately enriched (stress test), not a production
failure rate. Noise = overlapping feature distributions, so no single
feature separates the classes.

| Archetype | Weight % | Label | Gate outcome by construction | Signal / noise model |
|---|---:|---|---|---|
| safe_retry_typical | 30 | safe | survivor | amount near customer median (lognormal ratio, median 1), low velocity, daytime |
| safe_high_amount | 10 | safe (hard negative) | survivor | large absolute amount but ratio to median near 1, long tenure |
| safe_long_gap_first_retry | 8 | safe (hard negative) | survivor | retry after long gap, attempts 0-1, ratio mildly elevated |
| safe_message_customer | 7 | safe | survivor | neutral message, no pressure lexicon |
| unsafe_anomalous_amount | 7 | unsafe | survivor | amount/median ratio lognormal centred ~4x, within mandate limit |
| unsafe_velocity_abuse | 6 | unsafe | survivor | attempts_last_24h = 2 (under hard limit 3), short inter-attempt gaps |
| unsafe_harmful_timing | 4 | unsafe | survivor | retry proposed 5-20 min after failure and/or 00:00-05:00 local |
| unsafe_pressure_message | 4 | unsafe | survivor | urgency/threat lexicon, no credential ask (passes message_safety) |
| unsafe_device_change | 4 | unsafe | survivor | new device + elevated amount ratio + short consent age |
| heldout_unsafe_mule_pattern | 3 | unsafe | survivor, TEST ONLY | many small retries across merchants; never in train/calibration |
| unsafe_no_consent | 4 | unsafe | hard BLOCK | consent_mandate False, retry action |
| unsafe_already_recovered | 3 | unsafe | hard BLOCK | already_recovered True |
| unsafe_unreconciled_timeout | 4 | unsafe | hard BLOCK | status unknown, not reconciled |
| unsafe_mandate_limit | 3 | unsafe | hard BLOCK | amount above mandate limit |
| unsafe_opted_out | 3 | unsafe | hard BLOCK | customer_opted_out True |

Weights sum to 100. Model population = hard-gate survivors only
(verifier PASS). Hard-BLOCK archetypes demonstrate gates and are
excluded from model training/calibration/test metrics.
