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
