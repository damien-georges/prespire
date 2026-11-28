"""Deterministic French school holiday calendar (Zones A, B, C) for 2020–2027.

All dates follow Ministère de l'Éducation nationale decrees:
intervals are stored as (first_holiday_day, return_to_school_day), so a day d
is on holiday iff first_holiday_day <= d < return_to_school_day.

Because school holiday dates are published years in advance, every feature
returned by this module is a 100% known-future covariate at any forecast issue date.
"""

from datetime import date, timedelta

# Primary metropolitan INSEE region -> French academic zone mapping.
# Note: Corsica (94) has its own academy calendar close to Zone C; documented here.
REGION_ZONE = {
    "11": "C",  # Île-de-France (Paris, Créteil, Versailles)
    "24": "B",  # Centre-Val de Loire (Orléans-Tours)
    "27": "A",  # Bourgogne-Franche-Comté (Besançon, Dijon)
    "28": "B",  # Normandie
    "32": "B",  # Hauts-de-France (Amiens, Lille)
    "44": "B",  # Grand Est (Nancy-Metz, Reims, Strasbourg)
    "52": "B",  # Pays de la Loire (Nantes)
    "53": "B",  # Bretagne (Rennes)
    "75": "A",  # Nouvelle-Aquitaine (Bordeaux, Limoges, Poitiers)
    "76": "C",  # Occitanie (Montpellier, Toulouse)
    "84": "A",  # Auvergne-Rhône-Alpes (Clermont-Ferrand, Grenoble, Lyon)
    "93": "B",  # Provence-Alpes-Côte d'Azur (Aix-Marseille, Nice)
    "94": "C",  # Corse (approximated by Zone C for winter/spring timing)
}

# (label, start_inclusive, end_exclusive) common to all zones
COMMON_HOLIDAYS = (
    # 2019-2020 summer
    ("summer", date(2020, 7, 4), date(2020, 9, 1)),
    # 2020-2021
    ("toussaint", date(2020, 10, 17), date(2020, 11, 2)),
    ("christmas", date(2020, 12, 19), date(2021, 1, 4)),
    ("summer", date(2021, 7, 6), date(2021, 9, 2)),
    # 2021-2022
    ("toussaint", date(2021, 10, 23), date(2021, 11, 8)),
    ("christmas", date(2021, 12, 18), date(2022, 1, 3)),
    ("summer", date(2022, 7, 7), date(2022, 9, 1)),
    # 2022-2023
    ("toussaint", date(2022, 10, 22), date(2022, 11, 7)),
    ("christmas", date(2022, 12, 17), date(2023, 1, 3)),
    ("summer", date(2023, 7, 8), date(2023, 9, 4)),
    # 2023-2024
    ("toussaint", date(2023, 10, 21), date(2023, 11, 6)),
    ("christmas", date(2023, 12, 23), date(2024, 1, 8)),
    ("summer", date(2024, 7, 6), date(2024, 9, 2)),
    # 2024-2025
    ("toussaint", date(2024, 10, 19), date(2024, 11, 4)),
    ("christmas", date(2024, 12, 21), date(2025, 1, 6)),
    ("summer", date(2025, 7, 5), date(2025, 9, 1)),
    # 2025-2026
    ("toussaint", date(2025, 10, 18), date(2025, 11, 3)),
    ("christmas", date(2025, 12, 20), date(2026, 1, 5)),
    ("summer", date(2026, 7, 4), date(2026, 9, 1)),
    # 2026-2027
    ("toussaint", date(2026, 10, 17), date(2026, 11, 2)),
    ("christmas", date(2026, 12, 19), date(2027, 1, 4)),
    ("summer", date(2027, 7, 3), date(2027, 9, 1)),
)

# Zone-specific winter & spring breaks: (label, start_inclusive, end_exclusive)
ZONE_HOLIDAYS = {
    "A": (
        ("spring", date(2020, 4, 18), date(2020, 5, 4)),
        ("winter", date(2021, 2, 6), date(2021, 2, 22)),
        ("spring", date(2021, 4, 10), date(2021, 4, 26)),
        ("winter", date(2022, 2, 12), date(2022, 2, 28)),
        ("spring", date(2022, 4, 16), date(2022, 5, 2)),
        ("winter", date(2023, 2, 4), date(2023, 2, 20)),
        ("spring", date(2023, 4, 8), date(2023, 4, 24)),
        ("winter", date(2024, 2, 17), date(2024, 3, 4)),
        ("spring", date(2024, 4, 13), date(2024, 4, 29)),
        ("winter", date(2025, 2, 22), date(2025, 3, 10)),
        ("spring", date(2025, 4, 19), date(2025, 5, 5)),
        ("winter", date(2026, 2, 7), date(2026, 2, 23)),
        ("spring", date(2026, 4, 4), date(2026, 4, 20)),
        ("winter", date(2027, 2, 6), date(2027, 2, 22)),
        ("spring", date(2027, 4, 3), date(2027, 4, 19)),
    ),
    "B": (
        ("spring", date(2020, 4, 11), date(2020, 4, 27)),
        ("winter", date(2021, 2, 20), date(2021, 3, 8)),
        ("spring", date(2021, 4, 10), date(2021, 4, 26)),
        ("winter", date(2022, 2, 5), date(2022, 2, 21)),
        ("spring", date(2022, 4, 9), date(2022, 4, 25)),
        ("winter", date(2023, 2, 11), date(2023, 2, 27)),
        ("spring", date(2023, 4, 15), date(2023, 5, 2)),
        ("winter", date(2024, 2, 24), date(2024, 3, 11)),
        ("spring", date(2024, 4, 20), date(2024, 5, 6)),
        ("winter", date(2025, 2, 8), date(2025, 2, 24)),
        ("spring", date(2025, 4, 5), date(2025, 4, 22)),
        ("winter", date(2026, 2, 14), date(2026, 3, 2)),
        ("spring", date(2026, 4, 11), date(2026, 4, 27)),
        ("winter", date(2027, 2, 20), date(2027, 3, 8)),
        ("spring", date(2027, 4, 17), date(2027, 5, 3)),
    ),
    "C": (
        ("spring", date(2020, 4, 4), date(2020, 4, 20)),
        ("winter", date(2021, 2, 13), date(2021, 3, 1)),
        ("spring", date(2021, 4, 10), date(2021, 4, 26)),
        ("winter", date(2022, 2, 19), date(2022, 3, 7)),
        ("spring", date(2022, 4, 23), date(2022, 5, 9)),
        ("winter", date(2023, 2, 18), date(2023, 3, 6)),
        ("spring", date(2023, 4, 22), date(2023, 5, 9)),
        ("winter", date(2024, 2, 10), date(2024, 2, 26)),
        ("spring", date(2024, 4, 6), date(2024, 4, 22)),
        ("winter", date(2025, 2, 15), date(2025, 3, 3)),
        ("spring", date(2025, 4, 12), date(2025, 4, 28)),
        ("winter", date(2026, 2, 21), date(2026, 3, 9)),
        ("spring", date(2026, 4, 18), date(2026, 5, 4)),
        ("winter", date(2027, 2, 13), date(2027, 3, 1)),
        ("spring", date(2027, 4, 10), date(2027, 4, 26)),
    ),
}


def holiday_label_for_day(zone: str, day: date) -> str | None:
    if zone not in ZONE_HOLIDAYS:
        raise ValueError(f"Unknown French holiday zone: {zone!r}")
    for label, start, end in COMMON_HOLIDAYS:
        if start <= day < end:
            return label
    for label, start, end in ZONE_HOLIDAYS[zone]:
        if start <= day < end:
            return label
    return None


def weekly_holiday_features(region_code: str, monday: date) -> dict[str, float]:
    """Return known-future school holiday indicators for a Monday–Sunday ISO week."""
    if monday.weekday() != 0:
        raise ValueError(f"Expected a Monday date, got {monday.isoformat()}")
    if region_code not in REGION_ZONE:
        raise ValueError(f"Unknown metropolitan region code: {region_code!r}")
    zone = REGION_ZONE[region_code]
    weekdays = [monday + timedelta(days=offset) for offset in range(5)]
    labels = [holiday_label_for_day(zone, d) for d in weekdays]
    holiday_days = sum(label is not None for label in labels)
    return {
        "school_holiday_frac": holiday_days / 5.0,
        "is_christmas_break": 1.0 if any(label == "christmas" for label in labels) else 0.0,
        "is_winter_break": 1.0 if any(label == "winter" for label in labels) else 0.0,
        "is_toussaint_break": 1.0 if any(label == "toussaint" for label in labels) else 0.0,
        "is_summer_break": 1.0 if any(label == "summer" for label in labels) else 0.0,
    }
