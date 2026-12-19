#!/usr/bin/env python3
"""
Stage1_xc_fetch_bird_metadata.py

Fetch Xeno-Canto v3 metadata for the MyBAD positive set:

  1. Species scope: every bird taxon (gen + sp) with at least one XC recording in
     config.SPECIES_COUNTRY (Malaysia). Written to STAGE1_SPECIES_CSV.
  2. Pool: every recording of those taxa worldwide, minus ND-licensed recordings
     (licence URL contains config.EXCLUDED_LICENSE_TOKEN) and recordings shorter
     than config.MIN_DURATION_SEC. Each record is assigned a source tier:
        1 = recorded in Malaysia (cnt == SPECIES_COUNTRY)
        2 = regional: lon in [REGION_LON_MIN, REGION_LON_MAX] and
            lat in [REGION_LAT_MIN, REGION_LAT_MAX]; or, when the recording has
            no coordinates, cnt in ASEAN_COUNTRIES
        3 = anywhere else
     Written to STAGE1_POOL_CSV.
     Records uploaded to XC after config.MAX_UPLOAD_DATE are ignored throughout,
     so a re-run after that date reproduces the frozen snapshot.
  3. Selection: per species, sort by (tier, quality A>B>C>D>E>no score, newest XC id)
     and keep the first MAX_RECORDINGS_PER_SPECIES. Written to STAGE1_OUTPUT_CSV,
     which Stage3 downloads.

Requirements:
  - requests
  - pandas

Set XENO_API_KEY environment variable before running:
  export XENO_API_KEY="your_api_key_here"

Usage examples:

# Full run: species list -> worldwide pool -> capped selection
python Stage1_xc_fetch_bird_metadata.py

# Re-run only the tiering + cap from an existing pool (no API calls),
# e.g. after changing the region box or the cap in config.py
python Stage1_xc_fetch_bird_metadata.py --reselect

# Override the cap without editing config.py
python Stage1_xc_fetch_bird_metadata.py --reselect --cap 150
"""

import os
import re
import sys
import time
import logging
from typing import List, Dict, Optional, Tuple
import requests
import pandas as pd
import argparse

# ------------ CONFIG -------------
# Import centralized config
try:
    import config
except ImportError:
    print("ERROR: config.py not found. Please ensure config.py is in the same directory.")
    sys.exit(1)

BASE_URL = config.BASE_URL
RATE_LIMIT_DELAY = 0.2
MAX_RETRIES = 4
REQUEST_TIMEOUT = 60
PER_PAGE = 500
MAX_YEAR = config.MAX_YEAR
QUALITY_RANK = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}  # anything else (no score) -> 5
# ----------------------------------

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("xc_mybad")


class RedactApiKey(logging.Filter):
    """Request URLs in retry warnings carry the API key; mask it before it reaches the log."""
    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = re.sub(r"key=[^&\s'\"]+", "key=REDACTED", record.getMessage())
        record.args = None
        return True


logger.addFilter(RedactApiKey())


def request_with_retries(url: str, params: Dict[str, str], headers: Dict[str, str], retries: int = 0) -> Optional[requests.Response]:
    """GET with retries and exponential backoff for transient errors."""
    try:
        time.sleep(RATE_LIMIT_DELAY)
        r = requests.get(url, params=params, headers=headers, timeout=REQUEST_TIMEOUT)
        if r.status_code == 200:
            return r
        if 400 <= r.status_code < 500:
            logger.warning(f"Client error {r.status_code} for URL {r.url} - response start: {r.text[:200]!r}")
            return None
        if 500 <= r.status_code < 600:
            raise requests.exceptions.HTTPError(f"Server error {r.status_code}")
        return None
    except requests.exceptions.RequestException as e:
        if retries < MAX_RETRIES:
            backoff = 2 ** retries
            logger.warning(f"Request failed (attempt {retries+1}) -> retrying in {backoff}s: {e}")
            time.sleep(backoff)
            return request_with_retries(url, params, headers, retries + 1)
        else:
            logger.error(f"Request failed after {MAX_RETRIES} retries: {e}")
            return None


def fetch_all_pages(api_key: str, query: str) -> List[Dict]:
    """Fetch every page of an XC v3 query. Raises on network/parse failure so a
    partial species is never silently written."""
    headers = {"User-Agent": "xc_mybad_fetcher/1.0", "Accept": "application/json"}
    page = 1
    records: List[Dict] = []
    while True:
        params = {"key": api_key, "query": query, "page": page, "per_page": PER_PAGE}
        resp = request_with_retries(BASE_URL, params=params, headers=headers)
        if resp is None:
            raise RuntimeError(f"Failed fetching page {page} for query {query!r}")
        data = resp.json()
        recordings = data.get("recordings", [])
        for rec in recordings:
            for drop in ("sono", "osci"):
                rec.pop(drop, None)
        records.extend(recordings)
        num_pages = int(data.get("numPages", 1) or 1)
        if not recordings or page >= num_pages:
            break
        page += 1
    return records


def parse_length_to_seconds(length) -> float:
    """XC length 'M:SS' or 'H:MM:SS' -> seconds (0.0 if unparseable)."""
    try:
        secs = 0.0
        for part in str(length).strip().split(":"):
            secs = secs * 60 + float(part)
        return secs
    except ValueError:
        return 0.0


def uploaded_by_cutoff(df: pd.DataFrame) -> pd.Series:
    """True for records uploaded on or before config.MAX_UPLOAD_DATE."""
    uploaded = pd.to_datetime(df["uploaded"], errors="coerce")
    return uploaded.notna() & (uploaded <= pd.Timestamp(config.MAX_UPLOAD_DATE))


def is_nd_licence(lic) -> bool:
    return config.EXCLUDED_LICENSE_TOKEN in str(lic).lower()


def fetch_species_scope(api_key: str) -> pd.DataFrame:
    """All bird taxa (gen, sp) with at least one XC recording in SPECIES_COUNTRY."""
    query = f'grp:birds cnt:"{config.SPECIES_COUNTRY}" year:"<{MAX_YEAR + 1}"'
    logger.info(f"Fetching species scope: {query}")
    recs = pd.DataFrame(fetch_all_pages(api_key, query))
    logger.info(f"{len(recs):,} {config.SPECIES_COUNTRY} recordings")
    recs = recs[uploaded_by_cutoff(recs)]
    logger.info(f"{len(recs):,} uploaded on or before {config.MAX_UPLOAD_DATE}")
    recs = recs[~recs["en"].isin(config.EXCLUDE_SPECIES)]
    recs = recs[recs["gen"].astype(str).str.strip().ne("") & recs["sp"].astype(str).str.strip().ne("")]
    recs["nd"] = recs["lic"].map(is_nd_licence)
    species = (recs.groupby(["gen", "sp", "en"])
                   .agg(n_country=("id", "size"), n_country_non_nd=("nd", lambda x: int((~x).sum())))
                   .reset_index()
                   .sort_values(["gen", "sp"]))
    logger.info(f"{len(species)} species in scope "
                f"({(species.n_country_non_nd == 0).sum()} have no non-ND {config.SPECIES_COUNTRY} recording)")
    return species


def fetch_pool(api_key: str, species: pd.DataFrame) -> pd.DataFrame:
    """All worldwide recordings of the in-scope species, ND and <MIN_DURATION_SEC removed."""
    all_records: List[Dict] = []
    n_nd = n_short = 0
    for i, (gen, sp) in enumerate(zip(species["gen"], species["sp"]), 1):
        query = f'grp:birds gen:{gen} sp:{sp} year:"<{MAX_YEAR + 1}"'
        recs = fetch_all_pages(api_key, query)
        # XC tag matching is not guaranteed exact; keep only the requested taxon
        recs = [r for r in recs if str(r.get("gen", "")).lower() == gen.lower()
                and str(r.get("sp", "")).lower() == sp.lower()]
        kept = []
        for r in recs:
            if is_nd_licence(r.get("lic", "")):
                n_nd += 1
            elif parse_length_to_seconds(r.get("length", "")) < config.MIN_DURATION_SEC:
                n_short += 1
            else:
                kept.append(r)
        all_records.extend(kept)
        logger.info(f"[{i}/{len(species)}] {gen} {sp}: {len(recs)} recordings, {len(kept)} kept")

    logger.info(f"Pool: {len(all_records):,} records kept; removed {n_nd:,} ND-licensed, "
                f"{n_short:,} shorter than {config.MIN_DURATION_SEC}s")
    pool = pd.DataFrame(all_records).drop_duplicates(subset=["id"], keep="first")
    return pool


def assign_tier(pool: pd.DataFrame) -> pd.Series:
    lat = pd.to_numeric(pool["lat"], errors="coerce")
    lon = pd.to_numeric(pool["lon"], errors="coerce")
    has_pos = lat.notna() & lon.notna()
    in_box = (has_pos
              & lon.between(config.REGION_LON_MIN, config.REGION_LON_MAX)
              & lat.between(config.REGION_LAT_MIN, config.REGION_LAT_MAX))
    asean_no_pos = ~has_pos & pool["cnt"].isin(config.ASEAN_COUNTRIES)

    tier = pd.Series(3, index=pool.index)
    tier[in_box | asean_no_pos] = 2
    tier[pool["cnt"] == config.SPECIES_COUNTRY] = 1
    return tier


def select_capped(pool: pd.DataFrame, cap: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Per species: tier, then quality, then newest XC id; keep the first `cap`.
    Returns (tiered pool, selection)."""
    pool = pool.copy()
    pool["tier"] = assign_tier(pool)
    pool["q_rank"] = pool["q"].astype(str).str.strip().str.upper().map(QUALITY_RANK).fillna(5).astype(int)
    pool["id_num"] = pd.to_numeric(pool["id"], errors="coerce")
    pool = pool.sort_values(["gen", "sp", "tier", "q_rank", "id_num"],
                            ascending=[True, True, True, True, False])
    pool["species_rank"] = pool.groupby(["gen", "sp"]).cumcount() + 1
    selected = pool[pool["species_rank"] <= cap].drop(columns=["q_rank", "id_num"])
    return pool.drop(columns=["q_rank", "id_num"]), selected


def report_selection(pool: pd.DataFrame, selected: pd.DataFrame, cap: int) -> None:
    per_sp = selected.groupby(["gen", "sp"]).size()
    logger.info(f"\nSelection (cap {cap}/species): {len(selected):,} of {len(pool):,} pool records, "
                f"{per_sp.size} species")
    logger.info(f"  species at cap: {(per_sp >= cap).sum()}, below cap: {(per_sp < cap).sum()}, "
                f"<10 recordings: {(per_sp < 10).sum()}")
    for t, label in ((1, config.SPECIES_COUNTRY), (2, "region"), (3, "elsewhere")):
        n = (selected["tier"] == t).sum()
        logger.info(f"  tier {t} ({label}): {n:,} ({n / max(len(selected), 1):.1%})")
    logger.info(f"  licences: {selected['lic'].value_counts().to_dict()}")
    assert not selected["lic"].map(is_nd_licence).any(), "ND licence leaked into selection"


def main():
    parser = argparse.ArgumentParser(
        description="Fetch Xeno-Canto metadata for Malaysian bird species (worldwide, non-ND), tier and cap per species",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--reselect", action="store_true",
                        help=f"Skip API calls; re-tier and re-cap from existing {config.STAGE1_POOL_CSV}")
    parser.add_argument("--cap", type=int, default=config.MAX_RECORDINGS_PER_SPECIES,
                        help=f"Max recordings per species (default: {config.MAX_RECORDINGS_PER_SPECIES})")
    parser.add_argument("--output-csv", default=config.STAGE1_OUTPUT_CSV, metavar="FILE",
                        help="Capped selection CSV read by Stage3")
    args = parser.parse_args()

    os.makedirs(config.METADATA_DIR, exist_ok=True)

    if args.reselect:
        if not os.path.exists(config.STAGE1_POOL_CSV):
            logger.error(f"No pool CSV at {config.STAGE1_POOL_CSV}; run without --reselect first.")
            sys.exit(2)
        pool = pd.read_csv(config.STAGE1_POOL_CSV, dtype=object)
        logger.info(f"Loaded {len(pool):,} pool records from {config.STAGE1_POOL_CSV}")
    else:
        api_key = os.environ.get("XENO_API_KEY")
        if not api_key:
            logger.error("No XENO_API_KEY found. Set environment variable XENO_API_KEY and retry.")
            sys.exit(2)

        species = fetch_species_scope(api_key)
        species.to_csv(config.STAGE1_SPECIES_CSV, index=False)
        logger.info(f"Wrote species scope to {config.STAGE1_SPECIES_CSV}")

        pool = fetch_pool(api_key, species)

    late = ~uploaded_by_cutoff(pool)
    if late.any():
        logger.info(f"Dropping {late.sum():,} pool records uploaded after {config.MAX_UPLOAD_DATE}")
        pool = pool[~late]

    # XC hides the download URL for restricted (trade-sensitive) species; they cannot be fetched
    no_url = pool["file"].isna() | pool["file"].astype(str).str.strip().eq("")
    if no_url.any():
        downloadable = pool[~no_url].groupby(["gen", "sp"]).size()
        restricted = (pool[no_url].groupby(["gen", "sp", "en"]).size().rename("n_records").reset_index())
        restricted = restricted[~restricted.set_index(["gen", "sp"]).index.isin(downloadable.index)]
        restricted.to_csv(config.STAGE1_RESTRICTED_CSV, index=False)
        logger.info(f"Dropping {no_url.sum():,} records with no download URL; "
                    f"{len(restricted)} species have no downloadable recording at all "
                    f"(listed in {config.STAGE1_RESTRICTED_CSV})")
    pool_no_url = pool[no_url].assign(tier=assign_tier(pool[no_url]) if no_url.any() else None,
                                      species_rank=pd.NA)

    pool, selected = select_capped(pool[~no_url], args.cap)
    pool_out = pd.concat([pool, pool_no_url], ignore_index=True)
    pool_out.to_csv(config.STAGE1_POOL_CSV, index=False)
    logger.info(f"Wrote {len(pool_out):,} tiered pool records ({len(pool_no_url):,} without URL, unranked) "
                f"to {config.STAGE1_POOL_CSV}")

    report_selection(pool, selected, args.cap)
    selected.to_csv(args.output_csv, index=False)
    logger.info(f"Wrote {len(selected):,} selected records to {args.output_csv}")
    logger.info("\nDone.")


if __name__ == "__main__":
    main()
