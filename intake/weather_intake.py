#!/usr/bin/env python3
"""Archive and validate daily/ISO-week regional weather via Open-Meteo.

Python 3.10+, standard library only. Uses Open-Meteo's historical reanalysis
archive (typically ~2-day lag, avoiding raw ERA5's multi-month lag) with an
explicitly tagged fallback to operational past_days ONLY for trailing completed
days if the archive lags behind the last finished Sunday.
"""

import argparse
import hashlib
import json
import math
import sqlite3
import sys
import time
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import mkdtemp
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from intake.sentinelles_intake import week_start

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
DAILY_VARS = (
    "temperature_2m_mean",
    "temperature_2m_min",
    "temperature_2m_max",
    "relative_humidity_2m_mean",
    "dew_point_2m_mean",
    "precipitation_sum",
)

# Representative regional urban/population centers (INSEE region code -> metadata)
# Population weights (millions, INSEE ~2024) are used only to form the FR aggregate.
REGION_POINTS = {
    "11": {"name": "Île-de-France (Paris)", "lat": 48.8566, "lon": 2.3522, "pop_m": 12.4},
    "24": {"name": "Centre-Val de Loire (Orléans)", "lat": 47.9029, "lon": 1.9093, "pop_m": 2.58},
    "27": {"name": "Bourgogne-Franche-Comté (Dijon)", "lat": 47.3220, "lon": 5.0415, "pop_m": 2.80},
    "28": {"name": "Normandie (Rouen)", "lat": 49.4432, "lon": 1.0999, "pop_m": 3.33},
    "32": {"name": "Hauts-de-France (Lille)", "lat": 50.6292, "lon": 3.0573, "pop_m": 5.99},
    "44": {"name": "Grand Est (Strasbourg)", "lat": 48.5734, "lon": 7.7521, "pop_m": 5.56},
    "52": {"name": "Pays de la Loire (Nantes)", "lat": 47.2184, "lon": -1.5536, "pop_m": 3.90},
    "53": {"name": "Bretagne (Rennes)", "lat": 48.1173, "lon": -1.6778, "pop_m": 3.43},
    "75": {"name": "Nouvelle-Aquitaine (Bordeaux)", "lat": 44.8378, "lon": -0.5792, "pop_m": 6.11},
    "76": {"name": "Occitanie (Toulouse)", "lat": 43.6047, "lon": 1.4442, "pop_m": 6.08},
    "84": {"name": "Auvergne-Rhône-Alpes (Lyon)", "lat": 45.7640, "lon": 4.8357, "pop_m": 8.16},
    "93": {"name": "PACA (Marseille)", "lat": 43.2965, "lon": 5.3698, "pop_m": 5.17},
    "94": {"name": "Corse (Ajaccio)", "lat": 41.9192, "lon": 8.7386, "pop_m": 0.35},
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS releases (
    release_id INTEGER PRIMARY KEY,
    source TEXT NOT NULL,
    publication_version TEXT NOT NULL,
    retrieved_at TEXT NOT NULL,
    raw_directory TEXT NOT NULL,
    manifest_sha256 TEXT NOT NULL,
    UNIQUE(source, publication_version)
);
CREATE TABLE IF NOT EXISTS weather_daily (
    release_id INTEGER NOT NULL REFERENCES releases(release_id),
    region_code TEXT NOT NULL,
    obs_date TEXT NOT NULL,
    iso_week TEXT NOT NULL,
    temp_mean_c REAL,
    temp_min_c REAL,
    temp_max_c REAL,
    rh_mean_pct REAL,
    dew_point_mean_c REAL,
    abs_humidity_gm3 REAL,
    precip_sum_mm REAL,
    source_tier TEXT NOT NULL,
    PRIMARY KEY (release_id, region_code, obs_date)
);
CREATE TABLE IF NOT EXISTS weather_weekly (
    release_id INTEGER NOT NULL REFERENCES releases(release_id),
    region_code TEXT NOT NULL,
    iso_week TEXT NOT NULL,
    week_start TEXT NOT NULL,
    valid_days INTEGER NOT NULL,
    operational_tail_days INTEGER NOT NULL,
    temp_mean_c REAL,
    temp_min_c REAL,
    temp_max_c REAL,
    rh_mean_pct REAL,
    dew_point_mean_c REAL,
    abs_humidity_gm3 REAL,
    precip_sum_mm REAL,
    PRIMARY KEY (release_id, region_code, iso_week)
);
CREATE INDEX IF NOT EXISTS idx_weather_weekly_lookup
    ON weather_weekly (release_id, region_code, week_start);
CREATE VIEW IF NOT EXISTS latest_weather_weekly AS
SELECT w.*, r.source, r.publication_version, r.retrieved_at
FROM weather_weekly w JOIN releases r USING (release_id)
WHERE r.release_id = (
    SELECT MAX(r2.release_id) FROM releases r2 WHERE r2.source = r.source
);
"""


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def json_bytes(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def absolute_humidity_gm3(temp_c: float | None, rh_pct: float | None) -> float | None:
    """Compute absolute humidity (g/m^3) from air temperature (C) and RH (%).

    Uses Magnus-Tetens saturation vapor pressure (hPa) and the ideal gas law
    for water vapor (100 * M_w / R = 216.674 g*K / (m^3*hPa)).
    """
    if temp_c is None or rh_pct is None:
        return None
    if not (math.isfinite(temp_c) and math.isfinite(rh_pct)):
        return None
    rh_clamped = max(0.0, min(100.0, rh_pct))
    es_hpa = 6.112 * math.exp((17.67 * temp_c) / (temp_c + 243.5))
    e_hpa = es_hpa * (rh_clamped / 100.0)
    return (e_hpa * 216.674) / (273.15 + temp_c)


def iso_week_code(day: date) -> str:
    iso = day.isocalendar()
    return f"{iso.year}{iso.week:02d}"


def last_completed_sunday(today: date | None = None) -> date:
    """Return the Sunday ending the most recent complete Monday–Sunday ISO week."""
    today = today or datetime.now(timezone.utc).date()
    # Monday=0..Sunday=6. On Monday(0), yesterday was Sunday -> offset=1.
    # On Sunday(6), that Sunday is still underway -> previous Sunday was 7 days ago.
    return today - timedelta(days=today.weekday() + 1)


def coverage_window(sentinelles_db: Path, today: date | None = None) -> tuple[date, date]:
    """Read earliest Monday from Sentinelles DB and cover through latest complete Sunday."""
    if not sentinelles_db.exists():
        raise FileNotFoundError(f"Sentinelles database not found: {sentinelles_db}")
    with closing(sqlite3.connect(sentinelles_db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        rows = conn.execute("SELECT DISTINCT iso_week FROM observations").fetchall()
    if not rows:
        raise ValueError("Sentinelles observations table is empty")
    starts = sorted(week_start(str(r[0])) for r in rows)
    first_monday = starts[0]
    end_sunday = last_completed_sunday(today=today)
    if end_sunday < first_monday + timedelta(days=6):
        raise ValueError("Coverage window has fewer than 7 days")
    return first_monday, end_sunday


class OpenMeteoAPI:
    def __init__(self, delay: float = 0.2):
        self.delay = delay
        self.next_request_at = 0.0

    def _get(self, base_url: str, params: dict):
        url = base_url + "?" + urlencode(params)
        for attempt in range(4):
            wait = max(0.0, self.next_request_at - time.monotonic())
            if wait:
                time.sleep(wait)
            try:
                req = Request(url, headers={"User-Agent": "Prespire/0.1 (respiratory forecasting research)"})
                with urlopen(req, timeout=45) as resp:
                    payload = resp.read()
                    headers = dict(resp.headers.items())
                    self.next_request_at = time.monotonic() + self.delay
                    return json.loads(payload.decode("utf-8")), payload, headers, url
            except HTTPError as error:
                if error.code == 429 and attempt < 3:
                    time.sleep(2 ** (attempt + 1))
                    continue
                if error.code not in (500, 502, 503, 504) or attempt == 3:
                    raise
            except (URLError, TimeoutError):
                if attempt == 3:
                    raise
            time.sleep(2 ** attempt)
        raise RuntimeError("Open-Meteo request failed")

    def archive_daily_batch(self, coords: list[tuple[float, float]], start_date: date, end_date: date):
        return self._get(
            ARCHIVE_URL,
            {
                "latitude": ",".join(f"{lat:.4f}" for lat, _ in coords),
                "longitude": ",".join(f"{lon:.4f}" for _, lon in coords),
                "start_date": start_date.isoformat(),
                "end_date": end_date.isoformat(),
                "daily": ",".join(DAILY_VARS),
                "timezone": "UTC",
            },
        )

    def operational_tail_daily_batch(self, coords: list[tuple[float, float]], past_days: int = 14):
        return self._get(
            FORECAST_URL,
            {
                "latitude": ",".join(f"{lat:.4f}" for lat, _ in coords),
                "longitude": ",".join(f"{lon:.4f}" for _, lon in coords),
                "past_days": str(past_days),
                "forecast_days": "1",
                "daily": ",".join(DAILY_VARS),
                "timezone": "UTC",
            },
        )


def _finite_or_none(val) -> float | None:
    if val is None:
        return None
    num = float(val)
    if not math.isfinite(num):
        raise ValueError(f"Non-finite weather value: {val!r}")
    return num


def parse_daily_payload(payload: dict, expected_start: date | None = None, expected_end: date | None = None):
    daily = payload.get("daily")
    if not isinstance(daily, dict) or "time" not in daily:
        raise ValueError("Missing daily block in Open-Meteo response")
    times = daily["time"]
    n = len(times)
    if n == 0:
        raise ValueError("Empty daily series from Open-Meteo")
    for var in DAILY_VARS:
        if var not in daily or len(daily[var]) != n:
            raise ValueError(f"Missing or mismatched daily variable {var!r}")

    records: dict[date, dict[str, float | None]] = {}
    for idx, day_str in enumerate(times):
        d = date.fromisoformat(day_str)
        if d in records:
            raise ValueError(f"Duplicate weather date: {day_str}")
        temp_mean = _finite_or_none(daily["temperature_2m_mean"][idx])
        temp_min = _finite_or_none(daily["temperature_2m_min"][idx])
        temp_max = _finite_or_none(daily["temperature_2m_max"][idx])
        rh_mean = _finite_or_none(daily["relative_humidity_2m_mean"][idx])
        dew_mean = _finite_or_none(daily["dew_point_2m_mean"][idx])
        precip = _finite_or_none(daily["precipitation_sum"][idx])
        if rh_mean is not None and not (0.0 <= rh_mean <= 105.0):
            raise ValueError(f"Impossible RH value {rh_mean} on {day_str}")
        if precip is not None and precip < -0.01:
            raise ValueError(f"Negative precipitation {precip} on {day_str}")
        records[d] = {
            "temp_mean_c": temp_mean,
            "temp_min_c": temp_min,
            "temp_max_c": temp_max,
            "rh_mean_pct": rh_mean,
            "dew_point_mean_c": dew_mean,
            "abs_humidity_gm3": absolute_humidity_gm3(temp_mean, rh_mean),
            "precip_sum_mm": max(0.0, precip) if precip is not None else None,
        }

    if expected_start is not None and expected_end is not None:
        ordered = sorted(records)
        if ordered[0] != expected_start or ordered[-1] != expected_end:
            raise ValueError(
                f"Weather response range {ordered[0]}..{ordered[-1]} != expected {expected_start}..{expected_end}"
            )
        if any((b - a).days != 1 for a, b in zip(ordered, ordered[1:])):
            raise ValueError("Non-consecutive dates in Open-Meteo response")
    return records


def aggregate_weekly(region_code: str, daily_by_date: dict[date, tuple[dict, str]], start_monday: date, end_sunday: date):
    """Aggregate complete 7-day Monday–Sunday ISO weeks; never emit partial weeks."""
    weekly_rows = []
    cur = start_monday
    while cur + timedelta(days=6) <= end_sunday:
        days = [cur + timedelta(days=offset) for offset in range(7)]
        iso_wk = iso_week_code(cur)
        vals = [daily_by_date.get(d) for d in days]
        valid = [v for v in vals if v is not None and v[0]["temp_mean_c"] is not None and v[0]["rh_mean_pct"] is not None]
        tail_days = sum(1 for v in vals if v is not None and v[1] == "operational_tail")

        if len(valid) == 7:
            t_mean = sum(v[0]["temp_mean_c"] for v in valid) / 7.0
            t_min = min(v[0]["temp_min_c"] for v in valid if v[0]["temp_min_c"] is not None)
            t_max = max(v[0]["temp_max_c"] for v in valid if v[0]["temp_max_c"] is not None)
            rh_mean = sum(v[0]["rh_mean_pct"] for v in valid) / 7.0
            dew_vals = [v[0]["dew_point_mean_c"] for v in valid if v[0]["dew_point_mean_c"] is not None]
            dew_mean = sum(dew_vals) / len(dew_vals) if len(dew_vals) == 7 else None
            ah_vals = [v[0]["abs_humidity_gm3"] for v in valid if v[0]["abs_humidity_gm3"] is not None]
            ah_mean = sum(ah_vals) / len(ah_vals) if len(ah_vals) == 7 else None
            pr_vals = [v[0]["precip_sum_mm"] for v in valid if v[0]["precip_sum_mm"] is not None]
            pr_sum = sum(pr_vals) if len(pr_vals) == 7 else None
        else:
            t_mean = t_min = t_max = rh_mean = dew_mean = ah_mean = pr_sum = None

        weekly_rows.append(
            (
                region_code,
                iso_wk,
                cur.isoformat(),
                len(valid),
                tail_days,
                t_mean,
                t_min,
                t_max,
                rh_mean,
                dew_mean,
                ah_mean,
                pr_sum,
            )
        )
        cur += timedelta(days=7)
    return weekly_rows


def build_national_weekly(regional_weekly: list[tuple]) -> list[tuple]:
    """Population-weighted metropolitan France ('FR') weekly weather aggregate."""
    by_week: dict[tuple[str, str], dict[str, tuple]] = {}
    for row in regional_weekly:
        reg, iso_wk, wk_start = row[0], row[1], row[2]
        by_week.setdefault((iso_wk, wk_start), {})[reg] = row

    fr_rows = []
    total_pop = sum(info["pop_m"] for info in REGION_POINTS.values())
    for (iso_wk, wk_start), reg_map in sorted(by_week.items(), key=lambda x: x[0][1]):
        if set(reg_map) != set(REGION_POINTS) or any(reg_map[r][3] != 7 for r in REGION_POINTS):
            fr_rows.append(("FR", iso_wk, wk_start, 0, 0, None, None, None, None, None, None, None))
            continue

        def wavg(col_idx: int) -> float | None:
            if any(reg_map[r][col_idx] is None for r in REGION_POINTS):
                return None
            return sum(reg_map[r][col_idx] * REGION_POINTS[r]["pop_m"] for r in REGION_POINTS) / total_pop

        max_tail = max(reg_map[r][4] for r in REGION_POINTS)
        fr_rows.append(
            (
                "FR",
                iso_wk,
                wk_start,
                7,
                max_tail,
                wavg(5),
                wavg(6),
                wavg(7),
                wavg(8),
                wavg(9),
                wavg(10),
                wavg(11),
            )
        )
    return fr_rows


def ingest(data_dir: Path, sentinelles_db: Path | None = None, api: OpenMeteoAPI | None = None, today: date | None = None):
    api = api or OpenMeteoAPI()
    data_dir = Path(data_dir).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    sentinelles_db = sentinelles_db or (data_dir / "sentinelles.sqlite3")
    database = data_dir / "weather.sqlite3"
    source = "open_meteo_regional"

    start_monday, end_sunday = coverage_window(sentinelles_db, today=today)
    version = f"{start_monday.isoformat()}_{end_sunday.isoformat()}"

    with closing(sqlite3.connect(database, timeout=10)) as connection, connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.executescript(SCHEMA)
        connection.execute("BEGIN IMMEDIATE")

        if connection.execute(
            "SELECT 1 FROM releases WHERE source=? AND publication_version=?",
            (source, version),
        ).fetchone():
            return {"status": "unchanged", "source": source, "version": version, "database": str(database)}

        raw_root = data_dir / "raw_weather"
        raw_root.mkdir(exist_ok=True)
        snapshot = Path(mkdtemp(prefix=f"{source}_{version}_", dir=raw_root))
        manifest = {
            "source": source,
            "publication_version": version,
            "coverage_start": start_monday.isoformat(),
            "coverage_end": end_sunday.isoformat(),
            "retrieved_at": datetime.now(timezone.utc).isoformat(),
            "regions": REGION_POINTS,
            "files": [],
        }

        def archive(name: str, payload: bytes, headers: dict, url: str):
            (snapshot / name).write_bytes(payload)
            manifest["files"].append(
                {
                    "file": name,
                    "url": url,
                    "sha256": digest(payload),
                    "retrieved_at": datetime.now(timezone.utc).isoformat(),
                    "response_headers": headers,
                }
            )

        try:
            daily_rows = []
            regional_weekly = []
            tail_usage = {}
            missing_weekly_by_region = {}

            reg_codes = sorted(REGION_POINTS)
            coords = [(REGION_POINTS[r]["lat"], REGION_POINTS[r]["lon"]) for r in reg_codes]
            arch_json, arch_bytes, arch_headers, arch_url = api.archive_daily_batch(
                coords, start_monday, end_sunday
            )
            archive("archive_all_regions.json", arch_bytes, arch_headers, arch_url)
            arch_items = arch_json if isinstance(arch_json, list) else [arch_json]
            if len(arch_items) != len(reg_codes):
                raise ValueError(
                    f"Expected {len(reg_codes)} regional weather series, got {len(arch_items)}"
                )

            arch_by_reg = {
                reg: parse_daily_payload(item, start_monday, end_sunday)
                for reg, item in zip(reg_codes, arch_items)
            }
            regs_needing_tail = [
                reg
                for reg in reg_codes
                if any(
                    rec["temp_mean_c"] is None or rec["rh_mean_pct"] is None
                    for rec in arch_by_reg[reg].values()
                )
            ]
            tail_by_reg: dict[str, dict[date, dict]] = {}
            if regs_needing_tail:
                tail_coords = [(REGION_POINTS[r]["lat"], REGION_POINTS[r]["lon"]) for r in regs_needing_tail]
                tail_json, tail_bytes, tail_headers, tail_url = api.operational_tail_daily_batch(
                    tail_coords, past_days=14
                )
                archive("operational_tail_regions.json", tail_bytes, tail_headers, tail_url)
                tail_items = tail_json if isinstance(tail_json, list) else [tail_json]
                if len(tail_items) != len(regs_needing_tail):
                    raise ValueError(
                        f"Expected {len(regs_needing_tail)} operational tail series, got {len(tail_items)}"
                    )
                tail_by_reg = {
                    reg: parse_daily_payload(item)
                    for reg, item in zip(regs_needing_tail, tail_items)
                }

            for reg_code in reg_codes:
                arch_days = arch_by_reg[reg_code]
                merged: dict[date, tuple[dict, str]] = {
                    d: (rec, "archive") for d, rec in arch_days.items()
                }
                used_tail = 0
                if reg_code in tail_by_reg:
                    t_days = tail_by_reg[reg_code]
                    for d, rec in arch_days.items():
                        if (rec["temp_mean_c"] is None or rec["rh_mean_pct"] is None) and d in t_days:
                            cand = t_days[d]
                            if cand["temp_mean_c"] is not None and cand["rh_mean_pct"] is not None:
                                merged[d] = (cand, "operational_tail")
                                used_tail += 1

                tail_usage[reg_code] = used_tail
                for d in sorted(merged):
                    rec, tier = merged[d]
                    daily_rows.append(
                        (
                            reg_code,
                            d.isoformat(),
                            iso_week_code(d),
                            rec["temp_mean_c"],
                            rec["temp_min_c"],
                            rec["temp_max_c"],
                            rec["rh_mean_pct"],
                            rec["dew_point_mean_c"],
                            rec["abs_humidity_gm3"],
                            rec["precip_sum_mm"],
                            tier,
                        )
                    )

                wk_rows = aggregate_weekly(reg_code, merged, start_monday, end_sunday)
                missing_wks = [r[1] for r in wk_rows if r[3] != 7]
                if missing_wks:
                    missing_weekly_by_region[reg_code] = missing_wks
                regional_weekly.extend(wk_rows)

            fr_weekly = build_national_weekly(regional_weekly)
            all_weekly = regional_weekly + fr_weekly

            # Require complete latest Île-de-France week.
            idf_weeks = [r for r in regional_weekly if r[0] == "11"]
            if not idf_weeks or idf_weeks[-1][3] != 7:
                raise ValueError("Latest complete Île-de-France weather week is incomplete")

            quality = {
                "coverage_start": start_monday.isoformat(),
                "coverage_end": end_sunday.isoformat(),
                "distinct_weeks": len(idf_weeks),
                "daily_rows": len(daily_rows),
                "weekly_rows": len(all_weekly),
                "operational_tail_days_by_region": tail_usage,
                "incomplete_weeks_by_region": missing_weekly_by_region,
            }
            manifest["status"] = "validated"
            (snapshot / "quality.json").write_bytes(json_bytes(quality))
            manifest_payload = json_bytes(manifest)
            (snapshot / "manifest.json").write_bytes(manifest_payload)

            cursor = connection.execute(
                "INSERT INTO releases(source,publication_version,retrieved_at,raw_directory,manifest_sha256) "
                "VALUES(?,?,?,?,?)",
                (
                    source,
                    version,
                    manifest["retrieved_at"],
                    str(snapshot.relative_to(data_dir)),
                    digest(manifest_payload),
                ),
            )
            rid = cursor.lastrowid
            connection.executemany(
                "INSERT INTO weather_daily VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                [(rid, *row) for row in daily_rows],
            )
            connection.executemany(
                "INSERT INTO weather_weekly VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [(rid, *row) for row in all_weekly],
            )
        except Exception as error:
            manifest.update(status="failed", error=str(error))
            (snapshot / "manifest.json").write_bytes(json_bytes(manifest))
            raise

    return {
        "status": "imported",
        "source": source,
        "version": version,
        "database": str(database),
        "snapshot": str(snapshot),
        "quality": quality,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent.parent / "data")
    parser.add_argument("--sentinelles-db", type=Path, default=None)
    args = parser.parse_args()
    try:
        print(json.dumps(ingest(args.data_dir, args.sentinelles_db), ensure_ascii=False, indent=2))
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, sqlite3.Error) as error:
        print(f"Weather intake failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
