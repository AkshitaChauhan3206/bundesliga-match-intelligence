"""Features for the machine learning models. Every feature only uses matches played BEFORE the kickoff."""
import numpy as np
import pandas as pd

from src.analysis import team_match_table

FEATURE_COLUMNS = ["elo_diff", "home_elo", "away_elo", "form_diff", "goals_for_diff", "goals_against_diff", "rest_diff", "home_form", "away_form"]


def team_rolling_features(matches, window=5):
    """Form, goals and rest days of each team before each match (shift(1) keeps the current match out)."""
    tm = team_match_table(matches).sort_values(["team_id", "kickoff_utc"])
    by_team = tm.groupby("team_id")
    for name, column in [("form", "points"), ("gf", "goals_for"), ("ga", "goals_against")]:
        tm[name] = by_team[column].transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
    tm["rest_days"] = by_team["kickoff_utc"].diff().dt.total_seconds() / 86400
    tm["rest_days"] = tm["rest_days"].clip(upper=14)
    return tm[["match_id", "is_home", "form", "gf", "ga", "rest_days"]]


def build_feature_table(predictions, matches, window=5):
    """One row per finished Bundesliga match with features and the target (H, D, A)."""
    rolling = team_rolling_features(matches, window)
    home = rolling[rolling["is_home"]].drop(columns="is_home").add_prefix("home_").rename(columns={"home_match_id": "match_id"})
    away = rolling[~rolling["is_home"]].drop(columns="is_home").add_prefix("away_").rename(columns={"away_match_id": "match_id"})
    table = predictions.merge(home, on="match_id").merge(away, on="match_id")
    table["home_elo"] = table["home_rating_before"]
    table["away_elo"] = table["away_rating_before"]
    table["form_diff"] = table["home_form"] - table["away_form"]
    table["goals_for_diff"] = table["home_gf"] - table["away_gf"]
    table["goals_against_diff"] = table["home_ga"] - table["away_ga"]
    table["rest_diff"] = table["home_rest_days"] - table["away_rest_days"]
    table = table[table["has_result"]].copy()
    table[FEATURE_COLUMNS] = table[FEATURE_COLUMNS].apply(pd.to_numeric)
    return table.sort_values("kickoff_utc").reset_index(drop=True)
