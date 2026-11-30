"""Business rules used by the pipeline - the kind of thing you find in an airport's
baggage operations manual. Kept in one place so every check and every derived column
refers to the same definitions.
"""
from __future__ import annotations

# Position of each scan in the bag journey (two entry points share position 0).
STAGE_ORDER = {
    "CHECKIN": 0, "INBOUND_UNLOAD": 0, "TRANSFER_INPUT": 1, "SCREENING": 2, "SORTER": 3,
    "EBS_STORE": 4, "MAKEUP": 5, "LOADED": 6, "OFFLOADED": 7,
}
STAGE_DESCRIPTION = {
    "CHECKIN": "Bag dropped by the passenger at a counter or self bag drop",
    "INBOUND_UNLOAD": "Transfer bag unloaded from the inbound aircraft",
    "TRANSFER_INPUT": "Transfer bag inducted into the baggage system",
    "SCREENING": "Hold-baggage security screening cleared (L1 auto / L2 operator / L3 manual)",
    "SORTER": "Bag tag read on the sorter (automatic or manual encoding)",
    "EBS_STORE": "Bag parked in early bag storage before its make-up opened",
    "MAKEUP": "Bag arrived at a make-up chute",
    "LOADED": "Bag loaded into the aircraft",
    "OFFLOADED": "Bag removed from the aircraft",
}

# Make-up cut-off before the actual departure (minutes): (narrow/regional, wide-body)
CUTOFF_LOCAL = {"NARROW": 25, "WIDE": 35}
CUTOFF_TRANSFER = {"NARROW": 15, "WIDE": 25}

# A bag without a LOADED scan that reached its make-up at least this long before the cut-off
# was almost certainly loaded - the handheld scan was simply missed.
UNSCANNED_LOAD_MARGIN_MIN = 5

# Plausible checked-bag weight (kg). Airlines cap at 32 kg for handling-safety reasons.
WEIGHT_MIN_KG, WEIGHT_MAX_KG = 1.0, 32.0

# Two scans of the same bag, event type and location closer than this are one physical scan.
DUPLICATE_WINDOW_S = 5

# A tag reader is considered to have a clock problem in an hour where more than this share of
# its scans are later than the bag's next scan.
CLOCK_VIOLATION_THRESHOLD = 0.5
# Hours around a detected window where only provably wrong scans are corrected.
CLOCK_EDGE_MARGIN_H = 6

HOLIDAY_PEAK = ("12-19", "12-31")   # MM-DD range of the Christmas peak
