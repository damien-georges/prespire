#!/usr/bin/env python3
"""Archive and validate weekly Odissé SurSaUD (SOS Médecins & OSCOUR) releases.

Python 3.10+, standard library only. Follows the same append-only snapshot,
checksum, and SQLite versioning discipline as sentinelles_intake.py.
"""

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
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import mkdtemp
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from intake.sentinelles_intake import REGIONS, week_start

BASE_URL = "https://odisse.santepubliquefrance.fr/api/explore/v2.1/catalog/datasets/"

AGE_GROUPS = {
    "Tous âges": "all",
    "00-04 ans": "00_04",
    "05-14 ans": "05_14",
    "00-14 ans": "00_14",
    "15-64 ans": "15_64",
    "65 ans ou plus": "65p",
}


@dataclass(frozen=True)
class DatasetSpec:
    dataset_id: str
    indicator: str  # "ira" or "grippe"
    geography: str  # "RDD" or "PAY"
    sau_col: str
    hosp_col: str
    sos_col: str


DATASET_SPECS = (
    DatasetSpec(
        dataset_id="infections-respiratoires-aigues-ira-passages-aux-urgences-et-actes-sos-medecins-region",
        indicator="ira",
        geography="RDD",
        sau_col="taux_passages_ira_sau",
        hosp_col="taux_hospit_ira_sau",
        sos_col="taux_actes_ira_sos",
    ),
    DatasetSpec(
        dataset_id="infections-respiratoires-aigues-ira-passages-aux-urgences-et-actes-sos-medecins-france",
        indicator="ira",
        geography="PAY",
        sau_col="taux_passages_ira_sau",
        hosp_col="taux_hospit_ira_sau",
        sos_col="taux_actes_ira_sos",
    ),
    DatasetSpec(
        dataset_id="grippe-passages-urgences-et-actes-sos-medecin_reg",
        indicator="grippe",
        geography="RDD",
        sau_col="taux_passages_grippe_sau",
        hosp_col="taux_hospit_grippe_sau",
        sos_col="taux_actes_grippe_sos",
    ),
    DatasetSpec(
        dataset_id="grippe-passages-aux-urgences-et-actes-sos-medecins-france",
        indicator="grippe",
        geography="PAY",
        sau_col="taux_passages_grippe_sau",
        hosp_col="taux_hospit_grippe_sau",
        sos_col="taux_actes_grippe_sos",
    ),
)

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
CREATE TABLE IF NOT EXISTS sursaud_observations (
    release_id INTEGER NOT NULL REFERENCES releases(release_id),
    dataset_id TEXT NOT NULL,
    indicator TEXT NOT NULL,
    geography TEXT NOT NULL,
    region_code TEXT NOT NULL,
    age_group TEXT NOT NULL,
    iso_week TEXT NOT NULL,
    week_start TEXT NOT NULL,
    sos_rate REAL,
    sau_rate REAL,
    hosp_rate REAL,
    PRIMARY KEY (release_id, indicator, geography, region_code, age_group, iso_week)
);
CREATE INDEX IF NOT EXISTS idx_sursaud_lookup
    ON sursaud_observations (release_id, indicator, region_code, age_group, week_start);
CREATE VIEW IF NOT EXISTS latest_sursaud_observations AS
SELECT o.*, r.source, r.publication_version, r.retrieved_at
FROM sursaud_observations o JOIN releases r USING (release_id)
WHERE r.release_id = (
    SELECT MAX(r2.release_id) FROM releases r2 WHERE r2.source = r.source
);
"""


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def json_bytes(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def parse_sursaud_week(semaine: str, date_complet: str) -> tuple[str, date]:
    """Normalize 'YYYY-SWW' to 'YYYYWW' and verify consistency with Monday date_complet."""
    raw_week = str(semaine).strip()
    match = re.fullmatch(r"(\d{4})-S(\d{2})", raw_week)
    if not match:
        raise ValueError(f"Invalid Odissé ISO week format: {semaine!r}")
    iso_week = f"{match.group(1)}{match.group(2)}"
    monday = week_start(iso_week)
    parsed_date = date.fromisoformat(str(date_complet).strip()[:10])
    if parsed_date != monday:
        raise ValueError(
            f"Odissé week/date mismatch: semaine={semaine!r} -> {monday.isoformat()}, "
            f"but date_complet={date_complet!r}"
        )
    return iso_week, monday


def parse_nonneg_float(value) -> float | None:
    if value is None:
        raise ValueError("Truncated CSV row")
    text = value.strip()
    if text in ("", "NA", "NaN", "null", "NULL"):
        return None
    num = float(text)
    if not math.isfinite(num) or num < 0:
        raise ValueError(f"Invalid SurSaUD rate: {value!r}")
    return num


class OdisseAPI:
    def __init__(self, delay: float = 0.25):
        self.delay = delay
        self.next_request_at = 0.0

    def get(self, path: str, params: dict | None = None, accept: str = "application/json"):
        url = BASE_URL + path
        if params:
            url += "?" + urlencode(params)
        for attempt in range(3):
            wait = max(0.0, self.next_request_at - time.monotonic())
            if wait:
                time.sleep(wait)
            try:
                request = Request(
                    url,
                    headers={
                        "Accept": accept,
                        "User-Agent": "Prespire/0.1 (respiratory forecasting research)",
                    },
                )
                with urlopen(request, timeout=60) as response:
                    payload = response.read()
                    headers = dict(response.headers.items())
                    self.next_request_at = time.monotonic() + self.delay
                    return payload, headers, url
            except HTTPError as error:
                if error.code == 429:
                    retry_after = error.headers.get("Retry-After", "unknown")
                    raise RuntimeError(f"Odissé rate limit (429); retry after {retry_after}s") from error
                if error.code not in (500, 502, 503, 504) or attempt == 2:
                    raise
            except (URLError, TimeoutError):
                if attempt == 2:
                    raise
            time.sleep(2 ** attempt)
        raise RuntimeError("Odissé API request failed")

    def dataset_metadata(self, dataset_id: str):
        payload, headers, url = self.get(dataset_id)
        return json.loads(payload.decode("utf-8")), payload, headers, url

    def export_csv(self, dataset_id: str):
        return self.get(
            f"{dataset_id}/exports/csv",
            params={"delimiter": ";", "use_labels": "false"},
            accept="text/csv",
        )


def parse_sursaud_csv(payload: bytes, spec: DatasetSpec, today: date | None = None):
    text = payload.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text), delimiter=";")
    columns = set(reader.fieldnames or [])
    required = {"date_complet", "semaine", "sursaud_cl_age_gene", spec.sau_col, spec.hosp_col, spec.sos_col}
    if spec.geography == "RDD":
        required |= {"region"}
    if not required <= columns or len(reader.fieldnames or []) != len(columns):
        raise ValueError(f"CSV schema mismatch for {spec.dataset_id}: {reader.fieldnames}")
    allowed = required | ({"reglib"} if spec.geography == "RDD" else set())
    extra = sorted(columns - allowed)
    if extra:
        raise ValueError(f"Unreviewed CSV columns in {spec.dataset_id}: {extra}")

    today = today or datetime.now(timezone.utc).date()
    expected_regions = REGIONS if spec.geography == "RDD" else {"FR"}
    rows = []
    seen = set()
    weeks_by_region: dict[str, set[date]] = {}
    skipped_overseas = 0
    skipped_incomplete_weeks: set[str] = set()
    null_sos_by_region: dict[str, int] = {}

    for record in reader:
        if None in record or any(v is None for v in record.values()):
            raise ValueError(f"Malformed CSV row in {spec.dataset_id}")
        if spec.geography == "RDD":
            region = str(record["region"]).strip().zfill(2)
            if region not in REGIONS:
                # Overseas territories (DROM: 01, 02, 03, 04, 06) are explicitly excluded.
                skipped_overseas += 1
                continue
        else:
            region = "FR"

        raw_age = str(record["sursaud_cl_age_gene"]).strip()
        if raw_age not in AGE_GROUPS:
            raise ValueError(f"Unexpected age group in {spec.dataset_id}: {raw_age!r}")
        age_code = AGE_GROUPS[raw_age]

        iso_week, monday = parse_sursaud_week(record["semaine"], record["date_complet"])
        if monday + timedelta(days=6) >= today:
            # Never ingest an unfinished partial week.
            skipped_incomplete_weeks.add(iso_week)
            continue

        key = (region, age_code, iso_week)
        if key in seen:
            raise ValueError(f"Duplicate row in {spec.dataset_id}: {key}")
        seen.add(key)

        sos_rate = parse_nonneg_float(record[spec.sos_col])
        sau_rate = parse_nonneg_float(record[spec.sau_col])
        hosp_rate = parse_nonneg_float(record[spec.hosp_col])
        if sos_rate is None:
            null_sos_by_region[region] = null_sos_by_region.get(region, 0) + 1

        rows.append(
            (
                spec.dataset_id,
                spec.indicator,
                spec.geography,
                region,
                age_code,
                iso_week,
                monday.isoformat(),
                sos_rate,
                sau_rate,
                hosp_rate,
            )
        )
        weeks_by_region.setdefault(region, set()).add(monday)

    if not rows or set(weeks_by_region) != expected_regions:
        raise ValueError(
            f"Empty data or incomplete regional coverage for {spec.dataset_id}: "
            f"got {sorted(weeks_by_region)}"
        )

    all_dates = sorted({d for ds in weeks_by_region.values() for d in ds})
    start, end = all_dates[0], all_dates[-1]
    expected_weeks = {start + timedelta(days=offset) for offset in range(0, (end - start).days + 1, 7)}
    gaps = {
        reg: [day.isoformat() for day in sorted(expected_weeks - wks)]
        for reg, wks in sorted(weeks_by_region.items())
        if expected_weeks - wks
    }

    target_region = "11" if spec.geography == "RDD" else "FR"
    if not any(
        r[3] == target_region and r[4] == "all" and r[6] == end.isoformat() and r[7] is not None
        for r in rows
    ):
        raise ValueError(
            f"Latest {target_region} all-ages SOS Médecins value is missing in {spec.dataset_id} ({end.isoformat()})"
        )

    report = {
        "dataset_id": spec.dataset_id,
        "indicator": spec.indicator,
        "geography": spec.geography,
        "units": "coded acts per 100,000 total coded acts (SurSaUD)",
        "rows": len(rows),
        "skipped_overseas_rows": skipped_overseas,
        "skipped_incomplete_weeks": sorted(skipped_incomplete_weeks),
        "first_week": start.isoformat(),
        "last_week": end.isoformat(),
        "distinct_weeks": len(all_dates),
        "regions": sorted(weeks_by_region),
        "age_groups": sorted(AGE_GROUPS.values()),
        "missing_weeks": gaps,
        "missing_sos_rows": sum(r[7] is None for r in rows),
        "missing_sos_by_region": dict(sorted(null_sos_by_region.items())),
        "missing_sau_rows": sum(r[8] is None for r in rows),
        "missing_hosp_rows": sum(r[9] is None for r in rows),
        "stale": (today - (end + timedelta(days=6))).days > 14,
    }
    return rows, report


def compute_version(metadata_by_id: dict[str, dict]) -> str:
    """Deterministic publication version built from Odissé dataset modified timestamps."""
    parts = [
        f"{did}={metadata_by_id[did].get('metas', {}).get('default', {}).get('modified', '')}"
        for did in sorted(metadata_by_id)
    ]
    raw = "|".join(parts).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def ingest(data_dir: Path, api: OdisseAPI | None = None, today: date | None = None):
    api = api or OdisseAPI()
    data_dir = Path(data_dir).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    database = data_dir / "sursaud.sqlite3"
    source = "odisse_sursaud"

    with closing(sqlite3.connect(database, timeout=10)) as connection, connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.executescript(SCHEMA)
        connection.execute("BEGIN IMMEDIATE")

        meta_map: dict[str, dict] = {}
        meta_raw: dict[str, tuple[bytes, dict, str]] = {}
        for spec in DATASET_SPECS:
            meta_json, payload, headers, url = api.dataset_metadata(spec.dataset_id)
            meta_map[spec.dataset_id] = meta_json
            meta_raw[spec.dataset_id] = (payload, headers, url)

        version = compute_version(meta_map)
        if connection.execute(
            "SELECT 1 FROM releases WHERE source=? AND publication_version=?",
            (source, version),
        ).fetchone():
            return {"status": "unchanged", "source": source, "version": version, "database": str(database)}

        raw_root = data_dir / "raw_sursaud"
        raw_root.mkdir(exist_ok=True)
        snapshot = Path(mkdtemp(prefix=f"{source}_{version}_", dir=raw_root))
        manifest = {
            "source": source,
            "publication_version": version,
            "retrieved_at": datetime.now(timezone.utc).isoformat(),
            "datasets": [s.dataset_id for s in DATASET_SPECS],
            "modified_timestamps": {
                did: meta_map[did].get("metas", {}).get("default", {}).get("modified")
                for did in sorted(meta_map)
            },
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
            observations = []
            reports = []
            for idx, spec in enumerate(DATASET_SPECS):
                m_payload, m_headers, m_url = meta_raw[spec.dataset_id]
                archive(f"meta_{idx}_{spec.indicator}_{spec.geography.lower()}.json", m_payload, m_headers, m_url)

                csv_payload, csv_headers, csv_url = api.export_csv(spec.dataset_id)
                archive(f"data_{idx}_{spec.indicator}_{spec.geography.lower()}.csv", csv_payload, csv_headers, csv_url)

                rows, report = parse_sursaud_csv(csv_payload, spec, today=today)
                observations.extend(rows)
                reports.append(report)

            # Re-check metadata after CSV download to detect mid-export publication races.
            after_meta = {}
            for spec in DATASET_SPECS:
                m_after, _, _, _ = api.dataset_metadata(spec.dataset_id)
                after_meta[spec.dataset_id] = m_after
            if compute_version(after_meta) != version:
                raise ValueError("Odissé dataset version changed during download; rerun for a consistent snapshot")

            manifest["status"] = "validated"
            (snapshot / "quality.json").write_bytes(json_bytes(reports))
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
            connection.executemany(
                "INSERT INTO sursaud_observations VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                [(cursor.lastrowid, *row) for row in observations],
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
        "total_rows": len(observations),
        "quality": reports,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent.parent / "data")
    args = parser.parse_args()
    try:
        print(json.dumps(ingest(args.data_dir), ensure_ascii=False, indent=2))
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, sqlite3.Error) as error:
        print(f"SurSaUD intake failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
