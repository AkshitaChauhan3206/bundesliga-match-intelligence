"""Monte Carlo season simulation with Poisson goals (fully vectorised with numpy)."""
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.config import N_SIMS, RANDOM_SEED
from src.elo_model import expected_goals


def ratings_as_of(team_history, season, matchday, team_ids):
    """Rating of every team after the given matchday (before its first match if matchday is 0)."""
    part = team_history[(team_history["league"] == "bl1") & (team_history["season"] == season)].sort_values("kickoff_utc")
    result = {}
    for team in team_ids:
        rows = part[part["team_id"] == team]
        played = rows[rows["matchday"] <= matchday]
        if len(played):
            result[team] = played["rating_after"].iloc[-1]
        elif len(rows):
            result[team] = rows["rating_before"].iloc[0]
    fallback = np.mean(list(result.values())) if result else 1500.0
    return {team: result.get(team, fallback) for team in team_ids}


def simulate_one(season_matches, team_history, season, matchday, params, goal_params, n_sims, seed):
    """Simulate the remaining fixtures n_sims times and return one row per team."""
    teams = sorted(set(season_matches["home_team_id"]) | set(season_matches["away_team_id"]))
    index = {team: i for i, team in enumerate(teams)}
    played_mask = season_matches["has_result"] & (season_matches["matchday"] <= matchday)
    played, remaining = season_matches[played_mask], season_matches[~played_mask]
    if remaining.empty:
        return pd.DataFrame()

    n_teams = len(teams)
    base_points, base_gd, base_gf = np.zeros(n_teams), np.zeros(n_teams), np.zeros(n_teams)
    for row in played.itertuples():
        h, a = index[row.home_team_id], index[row.away_team_id]
        hg, ag = row.home_goals_ft, row.away_goals_ft
        base_points[h] += 3 if hg > ag else 1 if hg == ag else 0
        base_points[a] += 3 if ag > hg else 1 if hg == ag else 0
        base_gd[h] += hg - ag
        base_gd[a] += ag - hg
        base_gf[h] += hg
        base_gf[a] += ag

    ratings = ratings_as_of(team_history, season, matchday, teams)
    home_idx = remaining["home_team_id"].map(index).values
    away_idx = remaining["away_team_id"].map(index).values
    diff = np.array([ratings[t] for t in remaining["home_team_id"]]) + params["home_bonus"] - np.array([ratings[t] for t in remaining["away_team_id"]])
    mu_home, mu_away = expected_goals(diff, goal_params)

    rng = np.random.default_rng(seed)
    home_goals = rng.poisson(mu_home, size=(n_sims, len(remaining)))
    away_goals = rng.poisson(mu_away, size=(n_sims, len(remaining)))
    home_points = 3 * (home_goals > away_goals) + (home_goals == away_goals)
    away_points = 3 * (away_goals > home_goals) + (home_goals == away_goals)

    to_home = np.eye(n_teams)[home_idx]      # fixtures x teams
    to_away = np.eye(n_teams)[away_idx]
    points = base_points + home_points @ to_home + away_points @ to_away
    goal_diff = base_gd + (home_goals - away_goals) @ to_home + (away_goals - home_goals) @ to_away
    goals_for = base_gf + home_goals @ to_home + away_goals @ to_away

    key = points * 1e6 + (goal_diff + 1000) * 1e3 + goals_for + rng.random(points.shape) * 1e-3
    position = np.argsort(np.argsort(-key, axis=1), axis=1)       # 0 = champion
    return pd.DataFrame({
        "season_start_year": season, "as_of_matchday": matchday, "team_id": teams,
        "expected_points": points.mean(axis=0).round(1), "p_title": (position == 0).mean(axis=0),
        "p_top4": (position < 4).mean(axis=0), "p_relegation": (position >= n_teams - 3).mean(axis=0), "n_sims": n_sims})


def run_simulations(matches, team_history, params, goal_params, seasons, n_sims=N_SIMS, matchdays=range(0, 34)):
    """Simulate every chosen season at every matchday."""
    parts = []
    bl1 = matches[matches["league"] == "bl1"]
    for season in seasons:
        season_matches = bl1[bl1["season"] == season]
        for matchday in matchdays:
            seed = RANDOM_SEED + season * 100 + matchday
            result = simulate_one(season_matches, team_history, season, matchday, params, goal_params, n_sims, seed)
            if not result.empty:
                parts.append(result)
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    out.insert(0, "league", "bl1")
    out["run_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return out
