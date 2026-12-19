"""Project settings kept in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
DOCS_DIR = ROOT / "docs"

BASE_URL = "https://api.openligadb.de"
LEAGUES = ["bl1", "bl2"]
FIRST_SEASON, LAST_SEASON = 2010, 2025
SEASONS = list(range(FIRST_SEASON, LAST_SEASON + 1))

# Time based split: fit on 2010-2018, test on 2019-2025
TRAIN_LAST_SEASON = 2018
TEST_FIRST_SEASON = 2019
BURN_IN_SEASON = 2010          # ratings warm up here, so it is not scored

# Matches played mostly without fans (approximate window)
GHOST_START = "2020-05-16"
GHOST_END = "2021-06-30"

# Result type ids seen in the API: 1 = half time, 2 = final score
HALF_TIME_TYPE_ID = 1
FULL_TIME_TYPE_ID = 2

MATCHES_PER_SEASON = 306
N_SIMS = 10_000
RANDOM_SEED = 42
