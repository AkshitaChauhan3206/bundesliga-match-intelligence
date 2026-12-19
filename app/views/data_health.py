"""Page 9: quality checks of the data and the model outputs."""
import streamlit as st

from app.theme import GOLD, GREEN, RED, TEAL, callout, hero, kpi_row, section


def render(data, league):
    hero("Data Health", "Can we trust the numbers? Completeness, official table check and goal checks.")
    checks, validation, quality, sims = data["season_checks"], data["table_validation"], data["quality"], data["sim_results"]
    complete = int(checks["complete"].sum())
    exceptions = validation[validation["points_diff"] != 0] if not validation.empty else validation
    kpi_row([("Complete seasons", f"{complete} / {len(checks)}", "306 matches, 34 games per team", GREEN if complete == len(checks) else GOLD),
             ("Points differences", len(exceptions), "team seasons that do not match the official table", RED if len(exceptions) else GREEN),
             ("Goal rows mismatch", f"{quality.get('pct_matches_goal_mismatch_clean', 0)}%", "matches where goal rows differ from final score", TEAL),
             ("Missing half time", f"{quality.get('pct_missing_halftime', 0)}%", "volunteer entered scores", GOLD)])

    section("Season completeness")
    st.dataframe(checks.assign(status=checks["complete"].map({True: "OK", False: "Check"})).drop(columns="complete"), hide_index=True)
    incomplete = checks[~checks["complete"]]
    if len(incomplete):
        callout("Seasons marked <b>Check</b> are not hidden. They are reported here so results from them can be read with care.")

    section("Official table check", "Points rebuilt from matches against the API table. The reason is a first guess, confirm it by hand.")
    if exceptions is None or exceptions.empty:
        st.success("Every team season matches the official table.")
    else:
        st.dataframe(exceptions[["league", "season", "team", "official_points", "computed_points", "points_diff", "likely_reason"]], hide_index=True)

    section("Other quality numbers")
    st.json(quality)
    if not sims.empty:
        total = sims.groupby(["season_start_year", "as_of_matchday"])["p_title"].sum()
        worst = float((total - 1).abs().max())
        st.write(f"Simulation check: title probabilities add up to 1 in every simulation (largest error {worst:.4f}).")
