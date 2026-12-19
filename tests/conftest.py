"""Small hand made data used by the tests."""
import pandas as pd
import pytest

from src.build_dataset import clean_matches


def make_matches(rows):
    """rows: (match_id, season, matchday, day, home, away, home_goals, away_goals)"""
    raw = pd.DataFrame([{
        "match_id": m, "league": "bl1", "season": s, "matchday": md, "kickoff_utc": f"{d}T15:30:00Z", "kickoff_local": None,
        "home_team_id": h, "away_team_id": a, "home_goals_ht": None, "away_goals_ht": None, "home_goals_ft": hg, "away_goals_ft": ag,
        "is_finished": True, "attendance": None, "venue_id": None, "city": None, "stadium": None, "last_update_utc": None}
        for m, s, md, d, h, a, hg, ag in rows])
    teams = pd.DataFrame({"team_id": [1, 2, 3], "short_name": ["Alpha", "Beta", "Gamma"]})
    return clean_matches(raw, teams)


@pytest.fixture
def small_league():
    """Three teams (1 Alpha, 2 Beta, 3 Gamma), six matches, results known by hand."""
    return make_matches([
        (1, 2020, 1, "2020-09-01", 1, 2, 2, 0), (2, 2020, 2, "2020-09-08", 2, 3, 1, 1),
        (3, 2020, 3, "2020-09-15", 3, 1, 0, 3), (4, 2020, 4, "2020-09-22", 2, 1, 0, 1),
        (5, 2020, 5, "2020-09-29", 3, 2, 4, 0), (6, 2020, 6, "2020-10-06", 1, 3, 1, 1)])
