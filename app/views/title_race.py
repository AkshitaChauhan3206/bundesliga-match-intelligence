"""Page 6: Monte Carlo title, top 4 and relegation chances."""
import plotly.express as px
import streamlit as st

from app.theme import GOLD, GREEN, RED, TEAL, callout, hero, kpi_row, section, season_label, style_chart


def render(data, league):
    hero("Title and Relegation Race", "After every matchday the rest of the season is played 10,000 times with Elo based goals.")
    sims = data["sim_results"]
    if sims.empty:
        st.info("No simulation results found. Run the pipeline first.")
        return
    names = data["team_matches"].drop_duplicates("team_id").set_index("team_id")["team"]
    sims = sims.assign(team=sims["team_id"].map(names))
    seasons = sorted(sims["season_start_year"].unique(), reverse=True)
    c1, c2 = st.columns([1, 3])
    season = c1.selectbox("Season", seasons, format_func=season_label)
    part = sims[sims["season_start_year"] == season]
    days = sorted(part["as_of_matchday"].unique())
    day = c2.select_slider("Simulation made after matchday", options=days, value=days[min(len(days) - 1, 10)] if len(days) > 10 else days[-1])

    snap = part[part["as_of_matchday"] == day].sort_values("p_title", ascending=False)
    favourite = snap.iloc[0]
    most_at_risk = snap.sort_values("p_relegation", ascending=False).iloc[0]
    kpi_row([("Title favourite", favourite["team"], f"{favourite['p_title'] * 100:.0f}% title chance", GOLD),
             ("Most likely to go down", most_at_risk["team"], f"{most_at_risk['p_relegation'] * 100:.0f}% relegation chance", RED),
             ("Simulations", f"{int(snap['n_sims'].iloc[0]):,}", f"after matchday {day}", TEAL)])

    section("Snapshot", "Final points and finishing chances")
    show = snap[["team", "expected_points", "p_title", "p_top4", "p_relegation"]].rename(columns={"team": "Team", "expected_points": "Expected points"})
    st.dataframe(show, hide_index=True, column_config={
        "p_title": st.column_config.ProgressColumn("Title", min_value=0, max_value=1, format="percent"),
        "p_top4": st.column_config.ProgressColumn("Top 4", min_value=0, max_value=1, format="percent"),
        "p_relegation": st.column_config.ProgressColumn("Relegation", min_value=0, max_value=1, format="percent")})

    section("How the chances changed during the season")
    metric = st.radio("Show", ["p_title", "p_top4", "p_relegation"], horizontal=True, format_func=lambda m: {"p_title": "Title", "p_top4": "Top 4", "p_relegation": "Relegation"}[m])
    final_view = part[part["as_of_matchday"] == part["as_of_matchday"].max()].sort_values(metric, ascending=False)
    chosen = st.multiselect("Teams", sorted(part["team"].unique()), default=final_view["team"].head(5).tolist())
    fig = px.line(part[part["team"].isin(chosen)], x="as_of_matchday", y=metric, color="team", markers=True)
    fig.update_yaxes(tickformat=".0%", title="Probability").update_xaxes(title="After matchday")
    st.plotly_chart(style_chart(fig, 400), config={"displayModeBar": False})
    callout("Probabilities are model estimates, not promises. A team with 90% still fails once in ten seasons.")
