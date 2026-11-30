"""Reference (master) data: airports, airlines, aircraft types and the route network.

The hub is a synthetic mid-size European hub (parameters loosely inspired by Prague, PRG).
Destination airports are real IATA codes with approximate great-circle distances.
Airlines are FICTIONAL - they only exist to give the network a realistic structure
(hub carrier with connecting banks, alliance partners, low-cost and leisure carriers).
"""
from __future__ import annotations

import pandas as pd

HUB = "PRG"

# --------------------------------------------------------------------------------------
# Airports
# one_stop_security: bags arriving from these airports were screened to EU standards and
# do NOT need to be re-screened on transfer (EU "one-stop security"). Simplified list.
# --------------------------------------------------------------------------------------
_AIRPORTS = [
    # iata, city, country, schengen, one_stop_security, distance_km
    ("AMS", "Amsterdam", "Netherlands", True, True, 710),
    ("CDG", "Paris", "France", True, True, 885),
    ("FRA", "Frankfurt", "Germany", True, True, 410),
    ("MUC", "Munich", "Germany", True, True, 270),
    ("BER", "Berlin", "Germany", True, True, 280),
    ("HAM", "Hamburg", "Germany", True, True, 490),
    ("VIE", "Vienna", "Austria", True, True, 250),
    ("ZRH", "Zurich", "Switzerland", True, True, 520),
    ("BRU", "Brussels", "Belgium", True, True, 720),
    ("WAW", "Warsaw", "Poland", True, True, 520),
    ("CPH", "Copenhagen", "Denmark", True, True, 640),
    ("ARN", "Stockholm", "Sweden", True, True, 1060),
    ("OSL", "Oslo", "Norway", True, True, 1050),
    ("HEL", "Helsinki", "Finland", True, True, 1320),
    ("BCN", "Barcelona", "Spain", True, True, 1350),
    ("MAD", "Madrid", "Spain", True, True, 1775),
    ("FCO", "Rome", "Italy", True, True, 920),
    ("BGY", "Milan Bergamo", "Italy", True, True, 640),
    ("MXP", "Milan Malpensa", "Italy", True, True, 650),
    ("ATH", "Athens", "Greece", True, True, 1520),
    ("LIS", "Lisbon", "Portugal", True, True, 2200),
    ("TFE", "Tenerife", "Spain", True, True, 3600),
    ("KEF", "Reykjavik", "Iceland", True, True, 2600),
    ("LHR", "London Heathrow", "United Kingdom", False, True, 1040),
    ("STN", "London Stansted", "United Kingdom", False, True, 1000),
    ("MAN", "Manchester", "United Kingdom", False, True, 1290),
    ("DUB", "Dublin", "Ireland", False, True, 1460),
    ("IST", "Istanbul", "Turkey", False, False, 1500),
    ("TLV", "Tel Aviv", "Israel", False, False, 2500),
    ("EVN", "Yerevan", "Armenia", False, False, 2600),
    ("TBS", "Tbilisi", "Georgia", False, False, 2500),
    ("HRG", "Hurghada", "Egypt", False, False, 2700),
    ("DXB", "Dubai", "United Arab Emirates", False, False, 4400),
    ("DOH", "Doha", "Qatar", False, False, 4300),
    ("JFK", "New York", "United States", False, True, 6600),
    ("YYZ", "Toronto", "Canada", False, False, 6800),
    ("ICN", "Seoul", "South Korea", False, False, 8300),
]


def airports() -> pd.DataFrame:
    df = pd.DataFrame(
        _AIRPORTS,
        columns=["iata_code", "city", "country", "is_schengen", "one_stop_security", "distance_km"],
    )
    df["haul"] = pd.cut(
        df["distance_km"], bins=[0, 1500, 3500, 99_999], labels=["SHORT", "MEDIUM", "LONG"]
    ).astype(str)
    hub = pd.DataFrame(
        [{"iata_code": HUB, "city": "Hub (synthetic)", "country": "Czech Republic",
          "is_schengen": True, "one_stop_security": True, "distance_km": 0, "haul": "HUB"}]
    )
    return pd.concat([hub, df], ignore_index=True)


# --------------------------------------------------------------------------------------
# Airlines (fictional)
# numeric_code: 3-digit code printed in the 10-digit IATA bag tag ("license plate").
# transfer_share: share of a flight's checked bags that are connecting bags.
# --------------------------------------------------------------------------------------
_AIRLINES = [
    # code, name, business_model, alliance_member, numeric_code, transfer_share
    ("VL", "Vltava Air", "NETWORK", True, "812", 0.35),        # hub carrier
    ("EA", "EuroAlliance Airlines", "NETWORK", True, "655", 0.15),
    ("NS", "Nordic Sky", "NETWORK", True, "471", 0.12),
    ("MA", "Meridian Atlantic", "NETWORK", True, "538", 0.30),  # long-haul
    ("GC", "Gulf Crescent Airways", "NETWORK", True, "917", 0.25),
    ("BW", "Bohemia Wings", "LOW_COST", False, "233", 0.0),     # point-to-point, no transfers
    ("AJ", "AtlasJet", "LOW_COST", False, "344", 0.0),
    ("SL", "SunLine Charter", "LEISURE", False, "766", 0.0),
]


def airlines() -> pd.DataFrame:
    return pd.DataFrame(
        _AIRLINES,
        columns=["airline_code", "airline_name", "business_model", "alliance_member",
                 "numeric_code", "transfer_share"],
    )


# --------------------------------------------------------------------------------------
# Aircraft types
# turn_min: scheduled turnaround (arrival -> next departure); min_turn_min: fastest possible.
# The difference is the "slack" that can absorb a late inbound aircraft.
# --------------------------------------------------------------------------------------
_AIRCRAFT = [
    # type, seats, body, turn_min, min_turn_min
    ("ATR72", 70, "REGIONAL", 35, 25),
    ("E195", 120, "REGIONAL", 40, 30),
    ("A220", 140, "NARROW", 45, 35),
    ("A320", 180, "NARROW", 50, 35),
    ("B737", 189, "NARROW", 50, 35),
    ("A321", 220, "NARROW", 55, 40),
    ("B787", 290, "WIDE", 105, 75),
    ("A330", 300, "WIDE", 110, 80),
]


def aircraft_types() -> pd.DataFrame:
    return pd.DataFrame(
        _AIRCRAFT, columns=["aircraft_type", "seats", "body", "turn_min", "min_turn_min"]
    )


# --------------------------------------------------------------------------------------
# Route network
# Hub carrier VL operates in 5 "banks" (waves): many flights arrive, passengers and bags
# transfer, then many flights depart. This is what makes short connections possible -
# and what creates the baggage peaks we want to study.
# Other carriers use explicit departure times. `arr_times` (if given) are explicit inbound
# arrival times; otherwise the inbound arrival = departure - turnaround.
# `days` uses ISO weekdays (1 = Monday ... 7 = Sunday).
# --------------------------------------------------------------------------------------
BANK_TIMES = {1: "07:00", 2: "10:30", 3: "14:00", 4: "17:30", 5: "21:00"}

ROUTES: list[dict] = [
    # ---- VL hub carrier (bank structure) ----
    {"airline": "VL", "dest": "AMS", "aircraft": "A320", "banks": (1, 3, 5)},
    {"airline": "VL", "dest": "CDG", "aircraft": "A320", "banks": (1, 3, 5)},
    {"airline": "VL", "dest": "FRA", "aircraft": "A220", "banks": (1, 2, 4)},
    {"airline": "VL", "dest": "LHR", "aircraft": "A320", "banks": (1, 3, 5)},
    {"airline": "VL", "dest": "MUC", "aircraft": "E195", "banks": (2, 4)},
    {"airline": "VL", "dest": "VIE", "aircraft": "ATR72", "banks": (1, 4)},
    {"airline": "VL", "dest": "BER", "aircraft": "ATR72", "banks": (1, 4)},
    {"airline": "VL", "dest": "HAM", "aircraft": "ATR72", "banks": (2,)},
    {"airline": "VL", "dest": "BCN", "aircraft": "A320", "banks": (2, 4)},
    {"airline": "VL", "dest": "MAD", "aircraft": "A321", "banks": (3,)},
    {"airline": "VL", "dest": "FCO", "aircraft": "A320", "banks": (1, 4)},
    {"airline": "VL", "dest": "MXP", "aircraft": "A220", "banks": (2, 5)},
    {"airline": "VL", "dest": "CPH", "aircraft": "A220", "banks": (1, 4)},
    {"airline": "VL", "dest": "ARN", "aircraft": "A220", "banks": (2,)},
    {"airline": "VL", "dest": "OSL", "aircraft": "A220", "banks": (2, 4)},
    {"airline": "VL", "dest": "HEL", "aircraft": "A220", "banks": (3,)},
    {"airline": "VL", "dest": "ZRH", "aircraft": "E195", "banks": (1, 4)},
    {"airline": "VL", "dest": "WAW", "aircraft": "ATR72", "banks": (2, 5)},
    {"airline": "VL", "dest": "BRU", "aircraft": "A220", "banks": (1, 4)},
    {"airline": "VL", "dest": "ATH", "aircraft": "A320", "banks": (3,)},
    {"airline": "VL", "dest": "LIS", "aircraft": "A321", "banks": (2,)},
    {"airline": "VL", "dest": "MAN", "aircraft": "A220", "banks": (2,)},
    {"airline": "VL", "dest": "DUB", "aircraft": "A220", "banks": (3,)},
    {"airline": "VL", "dest": "IST", "aircraft": "A320", "banks": (2,)},
    {"airline": "VL", "dest": "TLV", "aircraft": "A321", "banks": (4,)},
    {"airline": "VL", "dest": "EVN", "aircraft": "A320", "banks": (5,), "days": "1357"},
    {"airline": "VL", "dest": "TBS", "aircraft": "A320", "banks": (5,), "days": "246"},
    {"airline": "VL", "dest": "KEF", "aircraft": "A321", "banks": (3,), "days": "157"},
    # ---- alliance partners ----
    {"airline": "EA", "dest": "AMS", "aircraft": "B737", "times": ("08:15", "15:40")},
    {"airline": "EA", "dest": "CDG", "aircraft": "A320", "times": ("09:05", "18:20")},
    {"airline": "EA", "dest": "FRA", "aircraft": "A320", "times": ("06:50", "12:10", "19:35")},
    {"airline": "EA", "dest": "MUC", "aircraft": "A220", "times": ("11:25", "16:50")},
    {"airline": "NS", "dest": "CPH", "aircraft": "A320", "times": ("08:40", "17:05")},
    {"airline": "NS", "dest": "ARN", "aircraft": "A320", "times": ("12:30",)},
    {"airline": "NS", "dest": "HEL", "aircraft": "E195", "times": ("15:15",)},
    {"airline": "NS", "dest": "OSL", "aircraft": "A320", "times": ("10:10",), "days": "12345"},
    # ---- long haul (overnight inbound flights arrive in the morning) ----
    {"airline": "MA", "dest": "JFK", "aircraft": "B787", "times": ("13:10",), "arr_times": ("08:05",)},
    {"airline": "MA", "dest": "YYZ", "aircraft": "B787", "times": ("14:20",), "arr_times": ("09:15",), "days": "1357"},
    {"airline": "MA", "dest": "ICN", "aircraft": "A330", "times": ("19:50",), "arr_times": ("15:30",), "days": "246"},
    {"airline": "GC", "dest": "DXB", "aircraft": "B787", "times": ("15:05",), "arr_times": ("06:40",)},
    {"airline": "GC", "dest": "DOH", "aircraft": "A330", "times": ("16:40",), "arr_times": ("07:20",)},
    # ---- low cost (aircraft based at the hub overnight) ----
    {"airline": "BW", "dest": "STN", "aircraft": "B737", "times": ("06:30", "13:45", "20:10")},
    {"airline": "BW", "dest": "BGY", "aircraft": "B737", "times": ("07:10", "17:30")},
    {"airline": "BW", "dest": "BCN", "aircraft": "B737", "times": ("09:20",)},
    {"airline": "BW", "dest": "ATH", "aircraft": "B737", "times": ("11:05",), "days": "1357"},
    {"airline": "BW", "dest": "LIS", "aircraft": "B737", "times": ("12:40",), "days": "246"},
    {"airline": "BW", "dest": "TFE", "aircraft": "A321", "times": ("08:30",), "days": "36"},
    {"airline": "AJ", "dest": "IST", "aircraft": "A321", "times": ("10:45", "18:55")},
    {"airline": "AJ", "dest": "TLV", "aircraft": "A320", "times": ("22:15",)},
    # ---- leisure charter ----
    {"airline": "SL", "dest": "HRG", "aircraft": "B737", "times": ("06:45",)},
    {"airline": "SL", "dest": "TFE", "aircraft": "A321", "times": ("09:50",), "days": "47"},
]
