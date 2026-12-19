"""Step 1: download raw JSON from OpenLigaDB and save it in data/raw."""
import argparse
import json
import time

import requests

from src.config import BASE_URL, LAST_SEASON, LEAGUES, RAW_DIR, SEASONS


def get_json(path, retries=3):
    """Call one endpoint. Wait 1 second after every call to be kind to the API."""
    for attempt in range(1, retries + 1):
        try:
            response = requests.get(f"{BASE_URL}/{path}", timeout=30)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as error:
            print(f"Failed ({attempt}/{retries}): {path} -> {error}")
            time.sleep(2 * attempt)
        finally:
            time.sleep(1)
    return None


def fetch_one(endpoint, league, season, prefix, force=False):
    """Save one league-season file. Skip it if it already exists."""
    target = RAW_DIR / f"{prefix}{league}_{season}.json"
    if target.exists() and not force:
        return True
    data = get_json(f"{endpoint}/{league}/{season}")
    if not data:
        return False
    target.write_text(json.dumps(data), encoding="utf-8")
    print(f"saved {target.name} ({len(data)} rows)")
    return True


def fetch_all(refresh_latest=False):
    """Download matches and official tables for every league and season."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    failed = []
    for league in LEAGUES:
        for season in SEASONS:
            force = refresh_latest and season == LAST_SEASON
            if not fetch_one("getmatchdata", league, season, "", force):
                failed.append(f"matches {league} {season}")
            if not fetch_one("getbltable", league, season, "table_", force):
                failed.append(f"table {league} {season}")
    if failed:
        print("These downloads failed, run the command again:", failed)
    return failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh-latest", action="store_true", help="download the latest season again")
    fetch_all(parser.parse_args().refresh_latest)
