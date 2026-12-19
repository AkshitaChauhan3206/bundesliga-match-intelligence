"""Reusable analysis functions. The dashboard, the notebook and the report all use these."""
import numpy as np
import pandas as pd

GOAL_BINS = [-1, 15, 30, 45, 60, 75, 90, 200]
GOAL_LABELS = ["1-15", "16-30", "31-45", "46-60", "61-75", "76-90", "90+"]


def team_match_table(matches):
    """Two rows per finished match, one for each team (the fact_team_match view)."""
    done = matches[matches["has_result"]]
    keep = ["match_id", "league", "season", "matchday", "kickoff_utc"]
    home = done[keep].assign(
        team_id=done["home_team_id"], team=done["home_team"],
        opponent_id=done["away_team_id"], opponent=done["away_team"],
        is_home=True, goals_for=done["home_goals_ft"], goals_against=done["away_goals_ft"])
    away = done[keep].assign(
        team_id=done["away_team_id"], team=done["away_team"],
        opponent_id=done["home_team_id"], opponent=done["home_team"],
        is_home=False, goals_for=done["away_goals_ft"], goals_against=done["home_goals_ft"])
    tm = pd.concat([home, away], ignore_index=True)
    tm["goals_for"] = tm["goals_for"].astype(int)
    tm["goals_against"] = tm["goals_against"].astype(int)
    tm["outcome"] = np.select([tm["goals_for"] > tm["goals_against"], tm["goals_for"] == tm["goals_against"]], ["W", "D"], "L")
    tm["points"] = tm["outcome"].map({"W": 3, "D": 1, "L": 0})
    return tm.sort_values(["team_id", "kickoff_utc"]).reset_index(drop=True)


def league_table(matches, league, season, up_to_matchday=None):
    """Rebuild the table from matches only. Rank by points, goal difference, goals scored."""
    games = matches[(matches["league"] == league) & (matches["season"] == season)]
    tm = team_match_table(games)
    if up_to_matchday is not None:
        tm = tm[tm["matchday"] <= up_to_matchday]
    if tm.empty:
        return pd.DataFrame()
    tm = tm.assign(won=(tm["outcome"] == "W").astype(int), drawn=(tm["outcome"] == "D").astype(int),
                   lost=(tm["outcome"] == "L").astype(int))
    table = tm.groupby("team_id").agg(
        team=("team", "first"), played=("match_id", "count"), won=("won", "sum"), drawn=("drawn", "sum"),
        lost=("lost", "sum"), goals_for=("goals_for", "sum"), goals_against=("goals_against", "sum"),
        points=("points", "sum")).reset_index()
    table["goal_diff"] = table["goals_for"] - table["goals_against"]
    form = tm.groupby("team_id")["outcome"].apply(lambda s: "".join(s.tail(5)))
    table["form"] = table["team_id"].map(form)
    table = table.sort_values(["points", "goal_diff", "goals_for", "team"], ascending=[False, False, False, True])
    table.insert(0, "rank", np.arange(1, len(table) + 1))
    return table.reset_index(drop=True)


def all_final_tables(matches):
    """Final table of every league and season."""
    parts = []
    for (league, season), _ in matches.groupby(["league", "season"]):
        table = league_table(matches, league, season)
        if not table.empty:
            parts.append(table.assign(league=league, season=season))
    return pd.concat(parts, ignore_index=True)


def position_by_matchday(matches, league, season):
    """Table position of every team after every matchday."""
    games = matches[(matches["league"] == league) & (matches["season"] == season)]
    tm = team_match_table(games).sort_values(["team_id", "matchday"])
    tm["goal_diff"] = tm["goals_for"] - tm["goals_against"]
    for column in ["points", "goal_diff", "goals_for"]:
        tm[f"cum_{column}"] = tm.groupby("team_id")[column].cumsum()
    key = tm["cum_points"] * 1e6 + (tm["cum_goal_diff"] + 1000) * 1e3 + tm["cum_goals_for"]
    tm["position"] = key.groupby(tm["matchday"]).rank(ascending=False, method="first").astype(int)
    return tm[["team", "matchday", "position", "cum_points"]]


def season_summary(matches):
    """Home win, draw and away win share plus goals per match for every season."""
    done = matches[matches["has_result"]]
    grouped = done.groupby(["league", "season"])
    summary = grouped.agg(matches=("match_id", "count"), home_goals=("home_goals_ft", "mean"),
                          away_goals=("away_goals_ft", "mean")).reset_index()
    shares = grouped["result"].value_counts(normalize=True).unstack(fill_value=0).reset_index()
    summary = summary.merge(shares, on=["league", "season"])
    summary = summary.rename(columns={"H": "home_win_pct", "D": "draw_pct", "A": "away_win_pct"})
    for column in ["home_win_pct", "draw_pct", "away_win_pct"]:
        summary[column] = summary[column] * 100
    summary["goals_per_match"] = summary["home_goals"] + summary["away_goals"]
    summary["season_label"] = summary["season"].astype(str) + "/" + (summary["season"] + 1).astype(str).str[-2:]
    return summary


def era_summary(matches, league="bl1"):
    """Compare matches with fans and matches behind closed doors."""
    done = matches[matches["has_result"] & (matches["league"] == league)]
    done = done.assign(setting=np.where(done["behind_closed_doors"], "Empty stadiums", "With fans"))
    result = done.groupby("setting").agg(matches=("match_id", "count"), home_win_pct=("result", lambda s: (s == "H").mean() * 100),
                                         draw_pct=("result", lambda s: (s == "D").mean() * 100),
                                         away_win_pct=("result", lambda s: (s == "A").mean() * 100),
                                         home_goals=("home_goals_ft", "mean"), away_goals=("away_goals_ft", "mean"))
    return result.reset_index()


def team_home_advantage(tm, league="bl1", min_games=100):
    """Points per game at home minus points per game away for every team."""
    part = tm[tm["league"] == league]
    ppg = part.groupby(["team", "is_home"])["points"].agg(["mean", "count"]).unstack()
    out = pd.DataFrame({"home_ppg": ppg[("mean", True)], "away_ppg": ppg[("mean", False)],
                        "games": ppg[("count", True)] + ppg[("count", False)]})
    out["home_edge"] = out["home_ppg"] - out["away_ppg"]
    return out[out["games"] >= min_games].sort_values("home_edge", ascending=False).reset_index()


def halftime_summary(matches, league="bl1"):
    """What happens to teams that lead or trail at half time."""
    m = matches[matches["has_result"] & matches["home_goals_ht"].notna() & (matches["league"] == league)]
    ht = m["home_goals_ht"] - m["away_goals_ht"]
    ft = m["home_goals_ft"] - m["away_goals_ft"]
    leading = ht != 0
    lead_sign = np.sign(ht[leading])
    final_sign = np.sign(ft[leading])
    out = {"matches_with_leader": int(leading.sum()),
           "p_leader_wins": float((lead_sign == final_sign).mean()),
           "p_leader_draws": float((final_sign == 0).mean()),
           "p_leader_loses": float((lead_sign == -final_sign).mean())}
    behind_won = m[leading & (np.sign(ht) == -np.sign(ft)) & (ft != 0)]
    return out, behind_won


def comebacks(goals, matches, min_deficit=2):
    """Matches where the winner was at least `min_deficit` goals behind at some point."""
    spread = goals.groupby("match_id")["goal_diff_after"].agg(min_diff="min", max_diff="max").reset_index()
    m = matches[matches["has_result"]].merge(spread, on="match_id")
    home_back = (m["result"] == "H") & (m["min_diff"] <= -min_deficit)
    away_back = (m["result"] == "A") & (m["max_diff"] >= min_deficit)
    out = m[home_back | away_back].copy()
    out["winner"] = np.where(out["result"] == "H", out["home_team"], out["away_team"])
    out["deficit"] = np.where(out["result"] == "H", -out["min_diff"], out["max_diff"])
    out["total_goals"] = out["home_goals_ft"] + out["away_goals_ft"]
    return out.sort_values(["deficit", "total_goals"], ascending=False)


def late_goals(goals, matches, after_minute=85):
    """Goals after the given minute that changed the result (equaliser or go-ahead goal)."""
    g = goals[goals["minute"] > after_minute].copy()
    sign = np.where(g["side"] == "home", 1, -1)
    before = g["prev_diff"] * sign
    after = g["goal_diff_after"] * sign
    g["impact"] = np.select([(before == -1) & (after == 0), (before == 0) & (after == 1)], ["Late equaliser", "Late winner"], "No change")
    g = g[g["impact"] != "No change"]
    info = matches[["match_id", "home_team", "away_team", "home_goals_ft", "away_goals_ft"]]
    return g.merge(info, on="match_id")


def goals_by_bucket(goals):
    """Goals per 15 minute bucket. Added time after minute 90 gets its own bucket."""
    g = goals.dropna(subset=["minute"]).copy()
    g["bucket"] = pd.cut(g["minute"], GOAL_BINS, labels=GOAL_LABELS)
    g["bucket"] = g["bucket"].astype(object).where(~(g["is_overtime"] & (g["minute"] >= 90)), "90+")
    return g.groupby("bucket").size().reindex(GOAL_LABELS, fill_value=0).rename("goals").reset_index()


def top_scorers(goals, league="bl1", season=None, top_n=10):
    """Top scorers (own goals excluded) with the share of penalties."""
    g = goals[(goals["league"] == league) & (~goals["is_own_goal"])]
    if season is not None:
        g = g[g["season"] == season]
    names = g.sort_values("season").groupby("scorer_id")["scorer_name"].last()
    table = g.groupby("scorer_id").agg(goals=("goal_id", "count"), penalties=("is_penalty", "sum")).reset_index()
    table["player"] = table["scorer_id"].map(names)
    table["penalty_share_pct"] = table["penalties"] / table["goals"] * 100
    return table.sort_values("goals", ascending=False).head(top_n)[["player", "goals", "penalties", "penalty_share_pct"]]


def goals_per_matchday(matches):
    """Total goals of every matchday of every season."""
    done = matches[matches["has_result"]]
    out = done.groupby(["league", "season", "matchday"]).agg(goals=("total_goals", "sum"), matches=("match_id", "count")).reset_index()
    return out.sort_values("goals", ascending=False)


def longest_unbeaten(tm, league="bl1"):
    """Longest unbeaten run per team using the gaps and islands idea."""
    part = tm[tm["league"] == league].sort_values(["team_id", "kickoff_utc"]).copy()
    part["unbeaten"] = part["outcome"] != "L"
    part["island"] = (~part["unbeaten"]).groupby(part["team_id"]).cumsum()
    runs = part[part["unbeaten"]].groupby(["team_id", "island"]).agg(
        team=("team", "first"), length=("match_id", "count"), start=("kickoff_utc", "min"), end=("kickoff_utc", "max")).reset_index()
    best = runs.sort_values("length", ascending=False).groupby("team_id").head(1)
    return best.sort_values("length", ascending=False)[["team", "length", "start", "end"]].reset_index(drop=True)


def add_rolling_form(tm, window=5):
    """Points in the last `window` matches for every team."""
    tm = tm.sort_values(["team_id", "kickoff_utc"]).copy()
    tm["points_last_n"] = tm.groupby("team_id")["points"].transform(lambda s: s.rolling(window, min_periods=1).sum())
    return tm


def attendance_summary(matches, league="bl1"):
    """Average attendance per stadium and the link between attendance and home points."""
    m = matches[(matches["league"] == league) & matches["has_result"]]
    known = m[m["attendance"].fillna(0) > 0]
    coverage = len(known) / max(len(m), 1) * 100
    per_stadium = known.groupby("stadium").agg(avg_attendance=("attendance", "mean"), matches=("match_id", "count"))
    per_stadium = per_stadium[per_stadium["matches"] >= 20].sort_values("avg_attendance", ascending=False).reset_index()
    corr = known["attendance"].corr(known["home_points"]) if len(known) > 30 else np.nan
    return per_stadium, coverage, corr


def luck_table(predictions, season):
    """Expected points from the model compared with real points (lucky and unlucky teams)."""
    p = predictions[predictions["season"] == season]
    home = pd.DataFrame({"team": p["home_team"], "expected": 3 * p["p_home"] + p["p_draw"], "actual": p["home_points"]})
    away = pd.DataFrame({"team": p["away_team"], "expected": 3 * p["p_away"] + p["p_draw"], "actual": p["away_points"]})
    both = pd.concat([home, away]).groupby("team").sum().reset_index()
    both["luck"] = both["actual"] - both["expected"]
    return both.sort_values("luck", ascending=False)
