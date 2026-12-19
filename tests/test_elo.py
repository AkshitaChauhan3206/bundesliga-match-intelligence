import numpy as np
import pandas as pd

from src.elo_model import (backtest_table, expected_home_score, goal_multiplier, multiclass_brier, outcome_probabilities,
                           poisson_outcome_probabilities, run_elo)


def test_goal_multiplier_grows_with_margin():
    assert goal_multiplier(1) == 1.0
    assert goal_multiplier(2) == 1.5
    assert goal_multiplier(4) > goal_multiplier(3) > goal_multiplier(2)


def test_equal_teams_expect_half():
    assert expected_home_score(0) == 0.5


def test_probabilities_sum_to_one_and_follow_strength():
    probs = outcome_probabilities([-200, 0, 200], draw_width=0.5)
    assert np.allclose(probs.sum(axis=1), 1)
    assert probs[2, 0] > probs[1, 0] > probs[0, 0]
    assert (probs >= 0).all()


def test_poisson_probabilities_sum_to_one():
    probs = poisson_outcome_probabilities(np.array([1.5, 2.2]), np.array([1.1, 0.8]))
    assert np.allclose(probs.sum(axis=1), 1)


def test_elo_is_zero_sum_inside_a_league(small_league):
    _, history = run_elo(small_league, k=20, home_bonus=50)
    change = history.groupby("match_id").apply(lambda g: (g["rating_after"] - g["rating_before"]).sum(), include_groups=False)
    assert np.allclose(change, 0)


def test_no_leakage_rating_before_uses_only_earlier_matches(small_league):
    """Rebuild the rating before every match from only the earlier matches and compare."""
    _, full = run_elo(small_league, k=20, home_bonus=50)
    for row in full.itertuples():
        earlier = small_league[small_league["kickoff_utc"] < row.kickoff_utc]
        if earlier.empty:
            assert row.rating_before == 1500
            continue
        _, partial = run_elo(earlier, k=20, home_bonus=50)
        last = partial[partial["team_id"] == row.team_id]
        expected = last["rating_after"].iloc[-1] if len(last) else 1500
        assert abs(row.rating_before - expected) < 1e-9


def test_changing_a_future_result_does_not_change_past_ratings(small_league):
    changed = small_league.copy()
    last = changed.index[-1]
    changed.loc[last, ["home_goals_ft", "away_goals_ft"]] = [5, 0]
    _, original = run_elo(small_league, k=20, home_bonus=50)
    _, altered = run_elo(changed, k=20, home_bonus=50)
    last_match = small_league.loc[last, "match_id"]
    past = original["match_id"] != last_match
    assert np.allclose(original.loc[past, "rating_before"], altered.loc[altered["match_id"] != last_match, "rating_before"])


def test_brier_is_zero_for_perfect_forecast():
    assert multiclass_brier(np.array([[1.0, 0, 0], [0, 0, 1.0]]), ["H", "A"]) == 0


def test_brier_value_by_hand():
    # one match, forecast 0.5/0.3/0.2, home won: 0.25 + 0.09 + 0.04 = 0.38
    assert abs(multiclass_brier(np.array([[0.5, 0.3, 0.2]]), ["H"]) - 0.38) < 1e-12
