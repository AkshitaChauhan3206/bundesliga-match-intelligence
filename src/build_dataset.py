"""Step 2: flatten the raw JSON, clean it, check it and save small CSV files."""
import json

import numpy as np
import pandas as pd

from src.analysis import team_match_table
from src.config import (FULL_TIME_TYPE_ID, GHOST_END, GHOST_START, HALF_TIME_TYPE_ID, LEAGUES, MATCHES_PER_SEASON,
                        PROCESSED_DIR, RAW_DIR, SEASONS)


# ---------- reading and flattening ----------
def read_raw(prefix=""):
    """Read every raw file. Returns {(league, season): json}."""
    data = {}
    for league in LEAGUES:
        for season in SEASONS:
            path = RAW_DIR / f"{prefix}{league}_{season}.json"
            if path.exists():
                data[(league, season)] = json.loads(path.read_text(encoding="utf-8"))
    return data


def get_score(results, type_id):
    """Pick a score from matchResults by resultTypeID (1 = half time, 2 = final)."""
    for result in results or []:
        if result.get("resultTypeID") == type_id:
            return result.get("pointsTeam1"), result.get("pointsTeam2")
    return None, None


def parse_match(match, league, season):
    """One match object becomes one flat row."""
    ht_home, ht_away = get_score(match.get("matchResults"), HALF_TIME_TYPE_ID)
    ft_home, ft_away = get_score(match.get("matchResults"), FULL_TIME_TYPE_ID)
    place = match.get("location") or {}
    return {
        "match_id": match["matchID"], "league": league, "season": season,
        "matchday": (match.get("group") or {}).get("groupOrderID"),
        "kickoff_utc": match.get("matchDateTimeUTC"), "kickoff_local": match.get("matchDateTime"),
        "home_team_id": match["team1"]["teamId"], "away_team_id": match["team2"]["teamId"],
        "home_goals_ht": ht_home, "away_goals_ht": ht_away, "home_goals_ft": ft_home, "away_goals_ft": ft_away,
        "is_finished": bool(match.get("matchIsFinished")), "attendance": match.get("numberOfViewers"),
        "venue_id": place.get("locationID"), "city": place.get("locationCity"), "stadium": place.get("locationStadium"),
        "last_update_utc": match.get("lastUpdateDateTime"),
    }


def parse_goals(match):
    """The goal list of one match becomes flat rows."""
    rows = []
    for goal in match.get("goals") or []:
        rows.append({
            "goal_id": goal["goalID"], "match_id": match["matchID"], "minute": goal.get("matchMinute"),
            "scorer_id": goal.get("goalGetterID"), "scorer_name": goal.get("goalGetterName"),
            "score_home_after": goal.get("scoreTeam1"), "score_away_after": goal.get("scoreTeam2"),
            "is_penalty": bool(goal.get("isPenalty")), "is_own_goal": bool(goal.get("isOwnGoal")),
            "is_overtime": bool(goal.get("isOvertime")),
        })
    return rows


def parse_teams(match, season):
    """Both teams of a match (used to keep the latest name of each club)."""
    return [{"team_id": t["teamId"], "team_name": t["teamName"], "short_name": t.get("shortName") or t["teamName"],
             "icon_url": t.get("teamIconUrl"), "season": season} for t in (match["team1"], match["team2"])]


# ---------- cleaning ----------
def clean_matches(raw_matches, teams):
    """Fix types, kickoff time and add helper columns."""
    df = raw_matches.copy()
    local = pd.to_datetime(df.pop("kickoff_local"), errors="coerce").dt.tz_localize("Europe/Berlin", ambiguous="NaT", nonexistent="NaT")
    df["kickoff_utc"] = pd.to_datetime(df["kickoff_utc"], utc=True, errors="coerce").fillna(local.dt.tz_convert("UTC"))
    df["last_update_utc"] = pd.to_datetime(df["last_update_utc"], errors="coerce")
    for column in ["home_goals_ht", "away_goals_ht", "home_goals_ft", "away_goals_ft", "attendance", "venue_id", "matchday"]:
        df[column] = pd.to_numeric(df[column], errors="coerce").astype("Int64")
    df = df.drop_duplicates("match_id").sort_values(["kickoff_utc", "match_id"]).reset_index(drop=True)

    names = teams.set_index("team_id")["short_name"]
    df["home_team"] = df["home_team_id"].map(names)
    df["away_team"] = df["away_team_id"].map(names)

    df["has_result"] = df["is_finished"] & df["home_goals_ft"].notna() & df["away_goals_ft"].notna()
    diff = (df["home_goals_ft"] - df["away_goals_ft"]).astype("float")
    df["result"] = np.select([diff > 0, diff == 0, diff < 0], ["H", "D", "A"], None)
    df.loc[~df["has_result"], "result"] = None
    df["home_points"] = df["result"].map({"H": 3, "D": 1, "A": 0})
    df["away_points"] = df["result"].map({"H": 0, "D": 1, "A": 3})
    df["total_goals"] = df["home_goals_ft"] + df["away_goals_ft"]
    df["goal_diff"] = df["home_goals_ft"] - df["away_goals_ft"]
    start, end = pd.Timestamp(GHOST_START, tz="UTC"), pd.Timestamp(GHOST_END, tz="UTC")
    df["behind_closed_doors"] = (df["kickoff_utc"] >= start) & (df["kickoff_utc"] <= end)
    return df


def clean_goals(raw_goals, matches):
    """Remove placeholder rows and add the scoring side, previous score and goal difference."""
    g = raw_goals.drop_duplicates("goal_id").copy()
    g = g[g["match_id"].isin(matches["match_id"])]
    for column in ["minute", "scorer_id", "score_home_after", "score_away_after"]:
        g[column] = pd.to_numeric(g[column], errors="coerce")
    g = g.dropna(subset=["score_home_after", "score_away_after"])
    g = g[(g["score_home_after"] + g["score_away_after"]) > 0]
    g = g.assign(total_after=g["score_home_after"] + g["score_away_after"]).sort_values(["match_id", "total_after", "goal_id"])
    previous_home = g.groupby("match_id")["score_home_after"].shift(1).fillna(0)
    g["side"] = np.where(g["score_home_after"] > previous_home, "home", "away")
    g["goal_diff_after"] = g["score_home_after"] - g["score_away_after"]
    g["prev_diff"] = g.groupby("match_id")["goal_diff_after"].shift(1).fillna(0)
    info = matches[["match_id", "league", "season", "matchday", "home_team_id", "away_team_id"]]
    g = g.merge(info, on="match_id")
    g["scoring_team_id"] = np.where(g["side"] == "home", g["home_team_id"], g["away_team_id"])
    return g.drop(columns=["total_after"]).reset_index(drop=True)


# ---------- checks ----------
def build_season_checks(matches):
    """A season is complete only with 306 finished matches and 34 games for every team."""
    rows = []
    for league in LEAGUES:
        for season in SEASONS:
            g = matches[(matches["league"] == league) & (matches["season"] == season)]
            games = pd.concat([g["home_team_id"], g["away_team_id"]]).value_counts()
            finished = int(g["has_result"].sum())
            complete = len(g) == MATCHES_PER_SEASON and finished == MATCHES_PER_SEASON and games.min() == games.max() == 34 if len(g) else False
            rows.append({"league": league, "season": season, "matches": len(g), "finished": finished,
                         "teams": len(games), "min_games": int(games.min()) if len(g) else 0,
                         "max_games": int(games.max()) if len(g) else 0, "complete": bool(complete)})
    return pd.DataFrame(rows)


def explain_difference(row, season_ok):
    """A simple first guess for every points difference. Check the real reason by hand."""
    if row["points_diff"] == 0:
        return ""
    if row["official_played"] != row["computed_played"] or not season_ok:
        return "Matches missing or not finished in our data"
    if row["points_diff"] > 0:
        return "Official table has fewer points: likely a points deduction by the league"
    return "Official table has more points: a result is missing or wrong in our data"


def build_validation(matches, raw_tables, teams, checks):
    """Compare the points rebuilt from matches with the official API table."""
    tm = team_match_table(matches)
    computed = tm.groupby(["league", "season", "team_id"]).agg(computed_points=("points", "sum"), computed_played=("match_id", "count")).reset_index()
    rows = []
    for (league, season), table in raw_tables.items():
        for entry in table or []:
            team_id = entry.get("teamInfoId", entry.get("teamId"))
            rows.append({"league": league, "season": season, "team_id": team_id,
                         "official_points": entry.get("points"), "official_played": entry.get("matches")})
    if not rows:
        return pd.DataFrame()
    official = pd.DataFrame(rows)
    out = official.merge(computed, on=["league", "season", "team_id"], how="outer")
    out[["computed_points", "computed_played"]] = out[["computed_points", "computed_played"]].fillna(0)
    out["official_points"] = out["official_points"].fillna(0)
    out["official_played"] = out["official_played"].fillna(0)
    out["points_diff"] = out["computed_points"] - out["official_points"]
    ok = checks.set_index(["league", "season"])["complete"]
    out["season_complete"] = [bool(ok.get((a, b), False)) for a, b in zip(out["league"], out["season"])]
    out["likely_reason"] = out.apply(lambda r: explain_difference(r, r["season_complete"]), axis=1)
    out["team"] = out["team_id"].map(teams.set_index("team_id")["short_name"])
    return out.sort_values(["league", "season", "team"]).reset_index(drop=True)


def build_quality_report(matches, goals_raw, goals_clean):
    """Numbers for the data health page (goal rows against final score and more)."""
    done = matches[matches["has_result"]].copy()
    done["ft_total"] = done["home_goals_ft"] + done["away_goals_ft"]

    def mismatch(goal_rows):
        counts = goal_rows.groupby("match_id").size()
        gap = done["match_id"].map(counts).fillna(0) - done["ft_total"]
        return gap

    gap_raw, gap_clean = mismatch(goals_raw), mismatch(goals_clean)
    return {
        "finished_matches": int(len(done)),
        "goal_rows_raw": int(len(goals_raw)), "goal_rows_clean": int(len(goals_clean)),
        "placeholder_rows_removed": int(len(goals_raw) - len(goals_clean)),
        "pct_matches_goal_mismatch_raw": round(float((gap_raw != 0).mean() * 100), 2),
        "pct_matches_goal_mismatch_clean": round(float((gap_clean != 0).mean() * 100), 2),
        "pct_matches_missing_goal_rows": round(float((gap_clean < 0).mean() * 100), 2),
        "pct_matches_extra_goal_rows": round(float((gap_clean > 0).mean() * 100), 2),
        "pct_missing_halftime": round(float(done["home_goals_ht"].isna().mean() * 100), 2),
        "pct_missing_attendance": round(float((done["attendance"].fillna(0) <= 0).mean() * 100), 2),
        "pct_missing_venue": round(float(done["venue_id"].isna().mean() * 100), 2),
        "negative_scores": int(((done["home_goals_ft"] < 0) | (done["away_goals_ft"] < 0)).sum()),
        "same_team_matches": int((done["home_team_id"] == done["away_team_id"]).sum()),
    }


# ---------- main ----------
def build_all():
    """Raw JSON in, clean tables out."""
    raw = read_raw()
    if not raw:
        raise SystemExit("No raw files found. Run: python -m src.fetch_data")
    match_rows, goal_rows, team_rows = [], [], []
    for (league, season), matches in raw.items():
        for match in matches:
            match_rows.append(parse_match(match, league, season))
            goal_rows.extend(parse_goals(match))
            team_rows.extend(parse_teams(match, season))

    teams = pd.DataFrame(team_rows).sort_values("season").groupby("team_id").last().reset_index().drop(columns="season")
    matches = clean_matches(pd.DataFrame(match_rows), teams)
    goals_raw = pd.DataFrame(goal_rows)
    goals = clean_goals(goals_raw, matches)
    checks = build_season_checks(matches)
    validation = build_validation(matches, read_raw("table_"), teams, checks)
    quality = build_quality_report(matches, goals_raw, goals)
    return {"matches": matches, "goals": goals, "teams": teams, "season_checks": checks,
            "table_validation": validation, "quality": quality}


def save_tables(tables):
    """Write CSV files to data/processed."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        if name == "quality":
            (PROCESSED_DIR / "quality_report.json").write_text(json.dumps(frame, indent=2))
        else:
            frame.to_csv(PROCESSED_DIR / f"{name}.csv", index=False)


if __name__ == "__main__":
    save_tables(build_all())
    print("Clean tables saved in", PROCESSED_DIR)
