import numpy as np
import pandas as pd

from src.analysis import league_table, longest_unbeaten, team_match_table
from src.build_dataset import get_score, parse_goals, parse_match
from src.simulation import simulate_one


def test_get_score_uses_result_type_id():
    results = [{"resultTypeID": 1, "pointsTeam1": 0, "pointsTeam2": 2}, {"resultTypeID": 2, "pointsTeam1": 2, "pointsTeam2": 3}]
    assert get_score(results, 1) == (0, 2)
    assert get_score(results, 2) == (2, 3)
    assert get_score([], 2) == (None, None)


def test_parse_match_keeps_match_with_missing_values():
    raw = {"matchID": 7, "matchDateTimeUTC": "2024-08-23T18:30:00Z", "matchDateTime": "2024-08-23T20:30:00", "group": {"groupOrderID": 1},
           "team1": {"teamId": 1}, "team2": {"teamId": 2}, "matchIsFinished": False, "matchResults": [], "location": None, "numberOfViewers": None}
    row = parse_match(raw, "bl1", 2024)
    assert row["match_id"] == 7 and row["home_goals_ft"] is None and row["stadium"] is None


def test_parse_goals_flattens_fields():
    raw = {"matchID": 5, "goals": [{"goalID": 1, "scoreTeam1": 1, "scoreTeam2": 0, "matchMinute": 12, "goalGetterID": 9,
                                    "goalGetterName": "A. Player", "isPenalty": True, "isOwnGoal": False, "isOvertime": False}]}
    rows = parse_goals(raw)
    assert rows[0]["is_penalty"] is True and rows[0]["minute"] == 12


def test_league_table_matches_hand_calculation(small_league):
    table = league_table(small_league, "bl1", 2020).set_index("team")
    # Alpha: W, W, W, D = 10 points, goal difference 2 + 3 + 1 + 0 = 6
    assert table.loc["Alpha", "points"] == 10 and table.loc["Alpha", "goal_diff"] == 6
    assert table.loc["Gamma", "points"] == 5 and table.loc["Beta", "points"] == 1
    assert table["played"].sum() == 12


def test_table_rank_order(small_league):
    table = league_table(small_league, "bl1", 2020)
    assert table["team"].tolist() == ["Alpha", "Gamma", "Beta"]


def test_team_match_table_has_two_rows_per_match(small_league):
    assert len(team_match_table(small_league)) == 2 * len(small_league)


def test_longest_unbeaten_streak(small_league):
    streaks = longest_unbeaten(team_match_table(small_league)).set_index("team")
    assert streaks.loc["Alpha", "length"] == 4


def test_simulation_probabilities_sum_to_one(small_league):
    history = pd.DataFrame(columns=["league", "season", "team_id", "matchday", "kickoff_utc", "rating_before", "rating_after"])
    params = {"home_bonus": 60}
    goal_params = {"log_g_home": 0.3, "log_g_away": 0.2, "goal_slope": 0.5}
    result = simulate_one(small_league, history, 2020, 3, params, goal_params, n_sims=2000, seed=1)
    assert abs(result["p_title"].sum() - 1) < 1e-9
    assert result["p_relegation"].sum() == 3 * 1 or abs(result["p_relegation"].sum() - 3) < 1e-9
