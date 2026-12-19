"""Elo rating model, outcome probabilities, goal model and backtest tools."""
import itertools

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import poisson

from src.config import BURN_IN_SEASON, TEST_FIRST_SEASON, TRAIN_LAST_SEASON

LN10_OVER_400 = np.log(10) / 400
OUTCOMES = ["H", "D", "A"]


# ---------- basic formulas ----------
def goal_multiplier(goal_diff):
    """Bigger wins move the rating more."""
    gd = abs(goal_diff)
    if gd <= 1:
        return 1.0
    if gd == 2:
        return 1.5
    return (11 + gd) / 8


def expected_home_score(rating_diff):
    """Classic Elo expected score of the home team (win = 1, draw = 0.5)."""
    return 1 / (1 + 10 ** (-rating_diff / 400))


def outcome_probabilities(rating_diff, draw_width):
    """Home, draw and away probabilities from the rating difference (ordered logit)."""
    x = LN10_OVER_400 * np.asarray(rating_diff, dtype=float)
    p_home = 1 / (1 + np.exp(-(x - draw_width)))
    p_away = 1 / (1 + np.exp(x + draw_width))
    return np.column_stack([p_home, 1 - p_home - p_away, p_away])


# ---------- rating engine ----------
def run_league(matches, k, home_bonus, start_rating=1500):
    """Run Elo for one league. Matches are processed in kickoff order."""
    ratings, match_rows, team_rows, previous_teams = {}, [], [], set()
    for season, season_matches in matches.groupby("season"):
        teams_now = set(season_matches["home_team_id"]) | set(season_matches["away_team_id"])
        if previous_teams:
            average = np.mean([ratings[t] for t in previous_teams])
            for team in teams_now - previous_teams:
                ratings[team] = average      # a team entering the league starts at the league average
        for team in teams_now:
            ratings.setdefault(team, start_rating)
        previous_teams = teams_now

        for row in season_matches.sort_values(["kickoff_utc", "match_id"]).itertuples():
            home, away = row.home_team_id, row.away_team_id
            home_before, away_before = ratings[home], ratings[away]
            diff = home_before + home_bonus - away_before
            record = {"match_id": row.match_id, "league": row.league, "season": season, "matchday": row.matchday,
                      "kickoff_utc": row.kickoff_utc, "home_team_id": home, "away_team_id": away,
                      "home_rating_before": home_before, "away_rating_before": away_before, "elo_diff": diff}
            if row.has_result:
                score = 1.0 if row.home_goals_ft > row.away_goals_ft else 0.5 if row.home_goals_ft == row.away_goals_ft else 0.0
                k_effective = k * goal_multiplier(row.home_goals_ft - row.away_goals_ft)
                change = k_effective * (score - expected_home_score(diff))
                ratings[home], ratings[away] = home_before + change, away_before - change
                for team, before, after, is_home in [(home, home_before, ratings[home], True), (away, away_before, ratings[away], False)]:
                    team_rows.append({"team_id": team, "match_id": row.match_id, "league": row.league, "season": season,
                                      "matchday": row.matchday, "kickoff_utc": row.kickoff_utc, "is_home": is_home,
                                      "rating_before": before, "rating_after": after, "k_factor": k_effective})
            match_rows.append(record)
    return pd.DataFrame(match_rows), pd.DataFrame(team_rows)


def run_elo(matches, k, home_bonus):
    """Run Elo separately for each league. Returns (match level table, team level history)."""
    match_parts, team_parts = [], []
    for _, league_matches in matches.groupby("league"):
        match_level, team_level = run_league(league_matches, k, home_bonus)
        match_parts.append(match_level)
        team_parts.append(team_level)
    team_history = pd.concat(team_parts, ignore_index=True).sort_values(["kickoff_utc", "match_id"]).reset_index(drop=True)
    return pd.concat(match_parts, ignore_index=True), team_history


# ---------- scoring ----------
def outcome_matrix(results):
    """One hot encoding of H, D, A."""
    return np.column_stack([(np.asarray(results) == o).astype(float) for o in OUTCOMES])


def multiclass_brier(probabilities, results):
    """Mean of the squared error over the three outcomes (lower is better)."""
    return float(np.mean(np.sum((probabilities - outcome_matrix(results)) ** 2, axis=1)))


def log_loss_score(probabilities, results):
    """Average negative log of the probability given to what really happened."""
    chosen = np.sum(np.clip(probabilities, 1e-9, 1) * outcome_matrix(results), axis=1)
    return float(-np.mean(np.log(chosen)))


def accuracy_score(probabilities, results):
    """Share of matches where the most likely outcome happened."""
    picks = np.array(OUTCOMES)[np.argmax(probabilities, axis=1)]
    return float(np.mean(picks == np.asarray(results)))


def baseline_probabilities(train_results, size):
    """Naive model: always the historical home, draw and away rates."""
    rates = np.array([(np.asarray(train_results) == o).mean() for o in OUTCOMES])
    return np.tile(rates, (size, 1)), rates


# ---------- fitting ----------
def best_draw_width(diffs, results, grid=np.arange(0.1, 1.2, 0.02)):
    """Pick the draw width with the lowest Brier score."""
    scores = [multiclass_brier(outcome_probabilities(diffs, c), results) for c in grid]
    return float(grid[int(np.argmin(scores))]), float(min(scores))


def fit_elo_parameters(matches, k_grid=(10, 15, 20, 25, 30, 40, 50), home_grid=(0, 30, 45, 60, 75, 90, 110, 130)):
    """Grid search for K and the home bonus on the training seasons only."""
    train = matches[(matches["league"] == "bl1") & (matches["season"] <= TRAIN_LAST_SEASON)]
    rows = []
    for k, home_bonus in itertools.product(k_grid, home_grid):
        match_level, _ = run_elo(train, k, home_bonus)
        scored = match_level.merge(train[["match_id", "result", "has_result"]], on="match_id")
        scored = scored[scored["has_result"] & (scored["season"] > BURN_IN_SEASON)]
        width, brier = best_draw_width(scored["elo_diff"].values, scored["result"].values)
        rows.append({"k": k, "home_bonus": home_bonus, "draw_width": width, "train_brier": brier})
    grid = pd.DataFrame(rows).sort_values("train_brier").reset_index(drop=True)
    best = grid.iloc[0]
    return {"k": float(best["k"]), "home_bonus": float(best["home_bonus"]), "draw_width": float(best["draw_width"])}, grid


def fit_goal_model(match_level, matches):
    """Poisson goals: home mean = g_home * exp(a * d), away mean = g_away * exp(-a * d), d in units of 400 points."""
    train = match_level.merge(matches[["match_id", "home_goals_ft", "away_goals_ft", "has_result"]], on="match_id")
    train = train[(train["league"] == "bl1") & train["has_result"] & (train["season"] <= TRAIN_LAST_SEASON) & (train["season"] > BURN_IN_SEASON)]
    d = train["elo_diff"].values / 400
    hg, ag = train["home_goals_ft"].astype(float).values, train["away_goals_ft"].astype(float).values

    def negative_log_likelihood(p):
        mu_h, mu_a = np.exp(p[0] + p[2] * d), np.exp(p[1] - p[2] * d)
        return -(np.sum(hg * np.log(mu_h) - mu_h - gammaln(hg + 1)) + np.sum(ag * np.log(mu_a) - mu_a - gammaln(ag + 1)))

    fit = minimize(negative_log_likelihood, x0=[np.log(1.5), np.log(1.2), 0.3], method="Nelder-Mead")
    return {"log_g_home": float(fit.x[0]), "log_g_away": float(fit.x[1]), "goal_slope": float(fit.x[2])}


def expected_goals(elo_diff, params):
    """Mean goals of the home and away team for a given rating difference."""
    d = np.asarray(elo_diff, dtype=float) / 400
    return np.exp(params["log_g_home"] + params["goal_slope"] * d), np.exp(params["log_g_away"] - params["goal_slope"] * d)


def scoreline_matrix(mu_home, mu_away, max_goals=6):
    """Probability of every scoreline from 0-0 up to max_goals."""
    goals = np.arange(max_goals + 1)
    return np.outer(poisson.pmf(goals, mu_home), poisson.pmf(goals, mu_away))


def poisson_outcome_probabilities(mu_home, mu_away, max_goals=10):
    """Home, draw, away probabilities from the Poisson scoreline grid (vectorised)."""
    goals = np.arange(max_goals + 1)
    ph, pa = poisson.pmf(goals[None, :], np.asarray(mu_home)[:, None]), poisson.pmf(goals[None, :], np.asarray(mu_away)[:, None])
    joint = ph[:, :, None] * pa[:, None, :]
    home_win = np.tril(np.ones((max_goals + 1,) * 2), -1).astype(bool)   # home goals > away goals
    p_home = (joint * home_win).sum(axis=(1, 2))
    p_draw = np.einsum("nii->n", joint)
    return np.column_stack([p_home, p_draw, 1 - p_home - p_draw])


# ---------- predictions and backtest ----------
def build_predictions(match_level, matches, params, goal_params):
    """Pre-match probabilities for every Bundesliga match (Elo and Poisson) plus the baseline."""
    cols = ["match_id", "home_team", "away_team", "result", "home_points", "away_points", "has_result", "home_goals_ft", "away_goals_ft"]
    p = match_level[match_level["league"] == "bl1"].merge(matches[cols], on="match_id")
    probs = outcome_probabilities(p["elo_diff"].values, params["draw_width"])
    p[["p_home", "p_draw", "p_away"]] = probs
    mu_h, mu_a = expected_goals(p["elo_diff"].values, goal_params)
    p[["mu_home", "mu_away"]] = np.column_stack([mu_h, mu_a])
    p[["pp_home", "pp_draw", "pp_away"]] = poisson_outcome_probabilities(mu_h, mu_a)
    train = p[p["has_result"] & (p["season"] <= TRAIN_LAST_SEASON) & (p["season"] > BURN_IN_SEASON)]
    _, rates = baseline_probabilities(train["result"], 1)
    p[["pb_home", "pb_draw", "pb_away"]] = rates
    p["favourite"] = np.where(p["p_home"] >= p["p_away"], "H", "A")
    p["split"] = np.where(p["season"] <= TRAIN_LAST_SEASON, "train", "test")
    return p.sort_values("kickoff_utc").reset_index(drop=True)


def backtest_table(predictions):
    """Brier score, log loss and accuracy for the three models on train and test seasons."""
    models = {"Baseline (historical rates)": ["pb_home", "pb_draw", "pb_away"], "Elo model": ["p_home", "p_draw", "p_away"],
              "Elo + Poisson goals": ["pp_home", "pp_draw", "pp_away"]}
    done = predictions[predictions["has_result"] & (predictions["season"] > BURN_IN_SEASON)]
    rows = []
    for split, part in done.groupby("split"):
        for name, cols in models.items():
            probs = part[cols].values
            rows.append({"split": split, "model": name, "matches": len(part), "brier": multiclass_brier(probs, part["result"]),
                         "log_loss": log_loss_score(probs, part["result"]), "accuracy": accuracy_score(probs, part["result"])})
    return pd.DataFrame(rows)


def calibration_table(predictions, split="test", bins=10):
    """Predicted probability buckets against how often the outcome really happened."""
    part = predictions[predictions["has_result"] & (predictions["split"] == split)]
    frames = []
    for outcome, column in zip(OUTCOMES, ["p_home", "p_draw", "p_away"]):
        frame = pd.DataFrame({"predicted": part[column].values, "happened": (part["result"] == outcome).astype(int).values, "outcome": outcome})
        frames.append(frame)
    both = pd.concat(frames)
    both["bucket"] = pd.cut(both["predicted"], np.linspace(0, 1, bins + 1), include_lowest=True)
    table = both.groupby("bucket", observed=True).agg(avg_predicted=("predicted", "mean"), actual_rate=("happened", "mean"), n=("happened", "size")).reset_index()
    table["bucket"] = table["bucket"].astype(str)
    return table
