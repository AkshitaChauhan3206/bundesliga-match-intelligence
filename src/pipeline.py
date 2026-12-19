"""One command runs everything: python -m src.pipeline"""
import argparse
import json
import time

import pandas as pd

from src.build_dataset import build_all, save_tables
from src.config import N_SIMS, PROCESSED_DIR, SEASONS, TEST_FIRST_SEASON
from src.elo_model import (backtest_table, build_predictions, calibration_table, fit_elo_parameters, fit_goal_model, run_elo)
from src.fetch_data import fetch_all
from src.simulation import run_simulations


def folder_size_mb(folder):
    """Total size of the processed files (GitHub needs the repo to stay small)."""
    return sum(p.stat().st_size for p in folder.glob("*")) / 1e6


def round_numeric(frame, digits):
    """Round only the number columns (keeps the files small)."""
    numbers = frame.select_dtypes("number").columns
    return frame.assign(**{c: frame[c].round(digits) for c in numbers})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-fetch", action="store_true", help="use the raw files already saved")
    parser.add_argument("--refresh-latest", action="store_true", help="download the latest season again")
    parser.add_argument("--sims", type=int, default=N_SIMS, help="number of Monte Carlo simulations")
    parser.add_argument("--sim-seasons", type=int, nargs="*", default=None, help="seasons to simulate (default: all)")
    args = parser.parse_args()
    start = time.time()

    if not args.skip_fetch:
        print("1/5 Fetching raw data (skips files that already exist)")
        fetch_all(args.refresh_latest)

    print("2/5 Building clean tables")
    tables = build_all()
    save_tables(tables)
    matches, goals = tables["matches"], tables["goals"]

    print("3/5 Fitting Elo on 2010-2018 (grid search)")
    params, grid = fit_elo_parameters(matches)
    match_level, team_history = run_elo(matches, params["k"], params["home_bonus"])
    goal_params = fit_goal_model(match_level, matches)
    predictions = build_predictions(match_level, matches, params, goal_params)
    backtest, calibration = backtest_table(predictions), calibration_table(predictions)

    print("4/5 Running Monte Carlo simulations")
    seasons = args.sim_seasons or sorted(matches.loc[matches["league"] == "bl1", "season"].unique())
    sims = run_simulations(matches, team_history, params, goal_params, seasons, n_sims=args.sims)

    print("5/5 Saving model outputs")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    round_numeric(team_history, 2).to_csv(PROCESSED_DIR / "elo_history.csv", index=False)
    round_numeric(predictions, 5).to_csv(PROCESSED_DIR / "match_predictions.csv", index=False)
    grid.to_csv(PROCESSED_DIR / "grid_search.csv", index=False)
    backtest.to_csv(PROCESSED_DIR / "backtest.csv", index=False)
    calibration.to_csv(PROCESSED_DIR / "calibration.csv", index=False)
    round_numeric(sims, 5).to_csv(PROCESSED_DIR / "sim_results.csv", index=False)
    (PROCESSED_DIR / "model_params.json").write_text(json.dumps({**params, **goal_params, "train_last_season": 2018,
                                                                 "test_first_season": TEST_FIRST_SEASON, "n_sims": args.sims}, indent=2))
    print(f"Done in {time.time() - start:.0f}s. Processed data size: {folder_size_mb(PROCESSED_DIR):.1f} MB (GitHub limit idea: keep under 25 MB)")


if __name__ == "__main__":
    main()
