Problem: Predict whether a scheduled US domestic flight will depart more than 15 minutes late, using only information available 2 hours before scheduled departure

Input (one flight):
{
  "carrier": "DL",
  "origin": "ATL",
  "destination": "JFK",
  "scheduled_dep_time": "2024-03-15 18:30",
  "day_of_week": "Friday",
  "month": 3,
  "distance_miles": 760
}

Output: A probability between 0 and 1 that the flight will be delayed >15 min.

Success metric: ROC-AUC ≥ 0.70 on a held-out test month, beating a "predict the historical delay rate for this carrier+origin" baseline by at least 3 AUC points.

Decision: Cancelled and diverted flights excluded from modeling — they represent a different operational outcome.


Findings:
          - Model and baseline both degrade on February (val) compared to March (test) by ~3-4 AUC points. Suggests weather variability is unmodeled and that performance is month-sensitive.
          - Airport identity (both one-hot and target-encoded) does not lift val AUC beyond what carrier + temporal features already provide. Suggests airport effects are largely absorbed by carrier and hour-of-day. Do not pursue further airport-based features without a different framing (e.g., real-time airport congestion).
          - Val AUC plateaus at ~0.64 across four experiments with scheduled-flight features (carrier, time-of-day, day-of-week, airport). Both feature additions (airport identity in various encodings) and model class changes (LR → RF) fail to move the number. The train/val gap remains small throughout, ruling out overfitting as the limitation. Conclusion: the ceiling is set by information content, not model capacity. Meaningful gains beyond ~0.64 would require exogenous features not present in BTS data: weather (METAR/TAF), aircraft rotation state, and upstream congestion patterns.
          - On the March 2024 test set, the model achieves 0.6537 AUC vs a baseline of 0.5888, a 6.5-point lift. The absolute test AUC is ~1.4 points higher than validation (Feb 2024) AUC of 0.6399, consistent with February being operationally harder to predict due to winter weather variability. The lift over baseline is stable across months, indicating the model's contribution is not month-specific.