"""Loads the small CSV files once and keeps them in memory (the app never calls the API)."""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis import all_final_tables, season_summary, team_match_table  # noqa: E402

DATA = ROOT / "data" / "processed"
DATE_COLUMNS = {"matches": ["kickoff_utc"], "elo_history": ["kickoff_utc"], "match_predictions": ["kickoff_utc"], "goals": []}


def data_ready():
    return (DATA / "matches.csv").exists() and (DATA / "elo_history.csv").exists()


@st.cache_data(show_spinner=False)
def read_csv(name):
    """Read one processed CSV file."""
    frame = pd.read_csv(DATA / f"{name}.csv", parse_dates=DATE_COLUMNS.get(name, []))
    for column in frame.columns:
        if column.startswith("is_") or column in ("has_result", "behind_closed_doors", "complete", "season_complete"):
            frame[column] = frame[column].astype(bool)
    return frame


@st.cache_data(show_spinner=False)
def read_json(name):
    path = DATA / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else {}


@st.cache_data(show_spinner="Preparing tables...")
def derived():
    """Tables that other pages reuse."""
    matches = read_csv("matches")
    return {"team_matches": team_match_table(matches), "final_tables": all_final_tables(matches), "summary": season_summary(matches)}


def load_all():
    """One dictionary with everything the pages need."""
    data = {name: read_csv(name) for name in ["matches", "goals", "teams", "elo_history", "match_predictions", "sim_results",
                                               "backtest", "calibration", "season_checks", "table_validation", "grid_search"]}
    data["params"], data["quality"] = read_json("model_params"), read_json("quality_report")
    data.update(derived())
    return data
