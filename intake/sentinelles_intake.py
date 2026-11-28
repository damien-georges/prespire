#!/usr/bin/env python3
"""Archive and validate weekly IRA releases. Python 3.10+, standard library only."""

import argparse
import csv
import hashlib
import io
import json
import math
import re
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

BASE_URL = "https://www.sentiweb.fr/api/v1/datasets/rest/"
INDICATOR = "25"
GEOGRAPHIES = ("RDD", "PAY")
REGIONS = {"11", "24", "27", "28", "32", "44", "52", "53", "75", "76", "84", "93", "94"}
REQUIRED_COLUMNS = {"week", "indicator", "geo_insee", "inc100", "inc100_low", "inc100_up"}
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
CREATE TABLE IF NOT EXISTS observations (
    release_id INTEGER NOT NULL REFERENCES releases(release_id),
    dataset_id TEXT NOT NULL,
    geography TEXT NOT NULL,
    region_code TEXT NOT NULL,
    iso_week TEXT NOT NULL,
    week_start TEXT NOT NULL,
    incidence_per_100k REAL,
    incidence_lower REAL,
    incidence_upper REAL,
    PRIMARY KEY (release_id, dataset_id, region_code, iso_week)
);
CREATE VIEW IF NOT EXISTS latest_observations AS
SELECT o.*, r.source, r.publication_version, r.retrieved_at
FROM observations o JOIN releases r USING (release_id)
WHERE r.release_id = (
    SELECT MAX(r2.release_id) FROM releases r2 WHERE r2.source = r.source
);
"""


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


class API:
    def __init__(self):
        self.next_request_at = 0.0

    def get(self, endpoint, params=None, accept="application/json"):
        url = BASE_URL + endpoint
        if params:
            url += "?" + urlencode(params)
        for attempt in range(3):
            delay = max(0, self.next_request_at - time.monotonic())
            if delay > 60:
                raise RuntimeError(f"API rate limit: retry after at least {math.ceil(delay)} seconds")
            time.sleep(delay)
            try:
                request = Request(url, headers={"Accept": accept, "User-Agent": "Prespire/0.1 (respiratory forecasting research)"})
                with urlopen(request, timeout=30) as response:
                    headers = dict(response.headers.items())
                    if response.headers.get("X-RateLimit-Remaining") == "0":
                        reset = float(response.headers.get("X-RateLimit-Reset", "60"))
                        self.next_request_at = time.monotonic() + max(0, reset) + 1
                    return response.read(), headers, url
            except HTTPError as error:
                if error.code == 429:
                    reset = error.headers.get("X-RateLimit-Reset", error.headers.get("Retry-After", "unknown"))
                    raise RuntimeError(f"Sentinelles rate limit (429); retry after {reset} seconds") from error
                if error.code not in (500, 502, 503, 504) or attempt == 2:
                    raise
            except (URLError, TimeoutError):
                if attempt == 2:
                    raise
            time.sleep(2 ** attempt)
        raise RuntimeError("API request failed")

    def version(self):
        payload, headers, url = self.get("version")
        version = payload.decode("utf-8-sig").strip().strip('"')
        if not re.fullmatch(r"[A-Za-z0-9]{1,128}", version):
            raise ValueError("Unexpected /version response")
        return version, payload, headers, url


def week_start(value):
    value = str(value).strip()
    if not re.fullmatch(r"\d{6}", value):
        raise ValueError(f"Invalid ISO week: {value!r}")
    return date.fromisocalendar(int(value[:4]), int(value[4:]), 1)


def select_datasets(metadata, source):
    if not isinstance(metadata, list):
        raise ValueError("Expected a list from /indicators")
    matches = [item for item in metadata if str(item.get("id")) == INDICATOR]
    if len(matches) != 1:
        raise ValueError("Expected exactly one IRA indicator (25)")
    indicator = matches[0]
    # A changed case definition needs human review rather than silent continuation.
    if "respiratoire" not in indicator.get("name", "").lower():
        raise ValueError("Indicator 25 no longer identifies respiratory surveillance")
    selected = []
    for geo in GEOGRAPHIES:
        datasets = [d for d in indicator["datasets"] if
                    d.get("datasource") == source and d.get("geo") == geo and
                    d.get("time_scale") == "week"]
        if len(datasets) != 1:
            raise ValueError(f"Expected one weekly IRA dataset for {source}/{geo}")
        dataset = datasets[0]
        if "csv" not in dataset.get("formats", []) or "all" not in dataset.get("spans", []):
            raise ValueError(f"Full CSV history unavailable for {dataset['id']}")
        selected.append(dataset)
    return indicator, selected


def number(value):
    if value is None:
        raise ValueError("Truncated CSV row")
    if value.strip() in ("", "NA", "NaN", "null", "NULL"):
        return None
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"Invalid incidence or confidence bound: {value!r}")
    return result


def parse_dataset(payload, dataset, version, today=None):
    lines = payload.decode("utf-8-sig").splitlines()
    if not lines or not lines[0].startswith("#"):
        raise ValueError("Missing Sentinelles CSV metadata comment")
    metadata = json.loads(lines[0][1:].strip())
    # Combined-source CSVs omit bundle; ingest also checks /version after download.
    if "bundle" in metadata and str(metadata["bundle"]) != version:
        raise ValueError("CSV bundle does not match /version; publication may be changing")
    reader = csv.DictReader(io.StringIO("\n".join(lines[1:])))
    columns = set(reader.fieldnames or [])
    if not REQUIRED_COLUMNS <= columns or len(reader.fieldnames or []) != len(columns):
        raise ValueError(f"CSV schema mismatch: {reader.fieldnames}")
    known_columns = REQUIRED_COLUMNS | {"inc", "inc_low", "inc_up", "geo_name"}
    extra_columns = sorted(columns - known_columns)
    if extra_columns:
        raise ValueError(f"Unreviewed CSV columns: {extra_columns}")
    expected_regions = REGIONS if dataset["geo"] == "RDD" else {"FR"}
    period = dataset["time_period"]
    start, end = week_start(period["start"]), week_start(period["end"])
    if end < start:
        raise ValueError("Metadata coverage ends before it starts")
    today = today or datetime.now(timezone.utc).date()
    if end + timedelta(days=6) >= today:
        raise ValueError("Metadata includes a surveillance week that is not complete")
    rows, seen, weeks_by_region = [], set(), {}
    for record in reader:
        if None in record or any(value is None for value in record.values()):
            raise ValueError("Malformed CSV row")
        if record["indicator"] != INDICATOR:
            raise ValueError("CSV contains a different indicator")
        region, week = record["geo_insee"], record["week"]
        monday = week_start(week)
        if region not in expected_regions or not start <= monday <= end:
            raise ValueError(f"Unexpected region or week: {region}/{week}")
        key = (region, week)
        if key in seen:
            raise ValueError(f"Duplicate region/week: {key}")
        seen.add(key)
        value, lower, upper = (number(record[column]) for column in ("inc100", "inc100_low", "inc100_up"))
        if lower is not None and upper is not None and lower > upper:
            raise ValueError(f"Reversed confidence bounds: {key}")
        if value is not None and ((lower is not None and lower > value) or (upper is not None and upper < value)):
            raise ValueError(f"Incidence outside source confidence bounds: {key}")
        rows.append((dataset["id"], dataset["geo"], region, week, monday.isoformat(), value, lower, upper))
        weeks_by_region.setdefault(region, set()).add(monday)
    if not rows or set(weeks_by_region) != expected_regions:
        raise ValueError("Empty data or unexpected regional coverage")
    expected_weeks = {start + timedelta(days=offset) for offset in range(0, (end-start).days+1, 7)}
    gaps = {region: [day.isoformat() for day in sorted(expected_weeks-weeks)]
            for region, weeks in sorted(weeks_by_region.items()) if expected_weeks-weeks}
    # Gaps remain missing; they are reported, never filled with zeros.
    report = {"dataset_id": dataset["id"], "source": dataset["datasource"],
              "units": "consultations per 100,000 inhabitants", "rows": len(rows),
              "first_week": start.isoformat(), "last_week": end.isoformat(),
              "regions": sorted(weeks_by_region), "missing_weeks": gaps,
              "missing_incidence": sum(row[5] is None for row in rows),
              "missing_confidence_bounds": sum(row[6] is None or row[7] is None for row in rows),
              "stale": (today - (end + timedelta(days=6))).days > 14,
              "csv_columns": reader.fieldnames, "source_metadata": metadata}
    if not any(row[2] == ("11" if dataset["geo"] == "RDD" else "FR") and
               row[4] == end.isoformat() and row[5] is not None for row in rows):
        raise ValueError("Latest Île-de-France/national incidence is absent")
    return rows, report


def ingest(data_dir, source="rs_iqvia", api=None):
    api = api or API()
    data_dir = Path(data_dir).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    database = data_dir / "sentinelles.sqlite3"
    with closing(sqlite3.connect(database, timeout=5)) as connection, connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.executescript(SCHEMA)
        # Serialise runs and commit both datasets together; failures roll back SQL.
        connection.execute("BEGIN IMMEDIATE")
        version, version_payload, version_headers, version_url = api.version()
        if connection.execute("SELECT 1 FROM releases WHERE source=? AND publication_version=?", (source, version)).fetchone():
            return {"status": "unchanged", "source": source, "version": version}
        raw_root = data_dir / "raw"
        raw_root.mkdir(exist_ok=True)
        snapshot = Path(mkdtemp(prefix=f"{source}_{version}_", dir=raw_root))
        manifest = {"source": source, "publication_version": version, "indicator": INDICATOR,
                    "retrieved_at": datetime.now(timezone.utc).isoformat(), "files": []}

        def archive(name, payload, headers, url):
            (snapshot / name).write_bytes(payload)
            manifest["files"].append({"file": name, "url": url, "sha256": digest(payload),
                                      "retrieved_at": datetime.now(timezone.utc).isoformat(),
                                      "response_headers": headers})

        archive("version.txt", version_payload, version_headers, version_url)
        try:
            payload, headers, url = api.get("indicators")
            archive("indicators.json", payload, headers, url)
            indicator, datasets = select_datasets(json.loads(payload), source)
            prior = connection.execute("SELECT raw_directory FROM releases WHERE source=? ORDER BY release_id DESC LIMIT 1", (source,)).fetchone()
            if prior:
                old_metadata = json.loads((data_dir / prior[0] / "indicators.json").read_bytes())
                old_indicator, old_datasets = select_datasets(old_metadata, source)
                if old_indicator.get("case_definition") != indicator.get("case_definition") or [d["id"] for d in old_datasets] != [d["id"] for d in datasets]:
                    raise ValueError("Case definition or dataset identity changed; review before ingesting")
            observations, reports = [], []
            for index, dataset in enumerate(datasets):
                payload, headers, url = api.get("dataset", {"id": dataset["id"], "span": "all", "$format": "csv"}, "text/csv")
                archive(f"dataset_{index}.csv", payload, headers, url)
                rows, report = parse_dataset(payload, dataset, version)
                observations.extend(rows)
                reports.append(report)
            final_version, payload, headers, url = api.version()
            archive("version_after.txt", payload, headers, url)
            if final_version != version:
                raise ValueError("Release changed during download; rerun to obtain a consistent snapshot")
            manifest["datasets"] = datasets
            manifest["status"] = "validated"
            (snapshot / "quality.json").write_bytes(json_bytes(reports))
            manifest_payload = json_bytes(manifest)
            (snapshot / "manifest.json").write_bytes(manifest_payload)
            cursor = connection.execute("INSERT INTO releases(source,publication_version,retrieved_at,raw_directory,manifest_sha256) VALUES(?,?,?,?,?)",
                                        (source, version, manifest["retrieved_at"], str(snapshot.relative_to(data_dir)), digest(manifest_payload)))
            connection.executemany("INSERT INTO observations VALUES(?,?,?,?,?,?,?,?,?)", [(cursor.lastrowid, *row) for row in observations])
        except Exception as error:
            manifest.update(status="failed", error=str(error))
            (snapshot / "manifest.json").write_bytes(json_bytes(manifest))
            raise
    return {"status": "imported", "source": source, "version": version,
            "database": str(database), "snapshot": str(snapshot), "quality": reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent.parent / "data")
    parser.add_argument("--source", choices=("rs_iqvia", "rs"), default="rs_iqvia",
                        help="Pinned source; sources are stored separately and never merged")
    args = parser.parse_args()
    try:
        print(json.dumps(ingest(args.data_dir, args.source), ensure_ascii=False, indent=2))
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, sqlite3.Error) as error:
        print(f"Intake failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
