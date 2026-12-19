"""Page 5: pick two teams and see win, draw and loss probabilities."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from app.theme import BLUE, GOLD, GREY, RED, callout, hero, kpi_row, section, style_chart
from src.elo_model import expected_goals, outcome_probabilities, scoreline_matrix


def current_ratings(data):
    """Latest rating of every club that played in the latest Bundesliga season."""
    history = data["elo_history"]
    latest = history[history["league"] == "bl1"]["season"].max()
    last = history[history["season"] == latest].sort_values("kickoff_utc").groupby("team_id").last()
    names = data["team_matches"].drop_duplicates("team_id").set_index("team_id")["team"]
    return {names[t]: float(r) for t, r in last["rating_after"].items() if t in names.index}, latest


def render(data, league):
    hero("Match Predictor", "Choose a home team and an away team. The model gives probabilities and likely scores.")
    ratings, latest = current_ratings(data)
    params = data["params"]
    teams = sorted(ratings, key=ratings.get, reverse=True)
    c1, c2 = st.columns(2)
    home = c1.selectbox("Home team", teams, index=0)
    away = c2.selectbox("Away team", teams, index=1)
    if home == away:
        st.warning("Please choose two different teams.")
        return

    diff = ratings[home] + params["home_bonus"] - ratings[away]
    p_home, p_draw, p_away = outcome_probabilities([diff], params["draw_width"])[0]
    kpi_row([(f"{home} win", f"{p_home * 100:.0f}%", f"Elo {ratings[home]:.0f} (+{params['home_bonus']:.0f} home bonus)", RED),
             ("Draw", f"{p_draw * 100:.0f}%", "", GREY), (f"{away} win", f"{p_away * 100:.0f}%", f"Elo {ratings[away]:.0f}", BLUE)])

    bar = go.Figure()
    for value, name, colour in [(p_home, home, RED), (p_draw, "Draw", GREY), (p_away, away, BLUE)]:
        bar.add_trace(go.Bar(x=[value * 100], y=[""], orientation="h", name=name, marker_color=colour, text=f"{value * 100:.0f}%", textposition="inside"))
    bar.update_layout(barmode="stack")
    st.plotly_chart(style_chart(bar, 120).update_xaxes(visible=False).update_yaxes(visible=False), config={"displayModeBar": False})

    left, right = st.columns([3, 2])
    mu_home, mu_away = expected_goals([diff], params)
    grid = scoreline_matrix(float(mu_home[0]), float(mu_away[0]), 5)
    with left:
        section("Scoreline heatmap", f"Expected goals: {home} {mu_home[0]:.2f} - {mu_away[0]:.2f} {away}")
        fig = go.Figure(go.Heatmap(z=grid * 100, x=list(range(6)), y=list(range(6)), colorscale=[[0, "#0E162C"], [1, RED]],
                                   text=np.round(grid * 100, 1), texttemplate="%{text}%", showscale=False))
        fig.update_xaxes(title=f"{away} goals").update_yaxes(title=f"{home} goals", autorange="reversed")
        st.plotly_chart(style_chart(fig, 420, False), config={"displayModeBar": False})
    with right:
        section("Most likely scores")
        top = sorted(((grid[i, j], i, j) for i in range(6) for j in range(6)), reverse=True)[:5]
        for p, i, j in top:
            st.markdown(f'<div class="result-chip"><span>{home} {i} - {j} {away}</span><b style="color:{GOLD}">{p * 100:.1f}%</b></div>', unsafe_allow_html=True)
        section("Head to head (Bundesliga)")
        m = data["matches"]
        h2h = m[(m["league"] == "bl1") & m["has_result"] & (((m["home_team"] == home) & (m["away_team"] == away)) | ((m["home_team"] == away) & (m["away_team"] == home)))]
        wins_home = int((((h2h["home_team"] == home) & (h2h["result"] == "H")) | ((h2h["away_team"] == home) & (h2h["result"] == "A"))).sum())
        wins_away = int((((h2h["home_team"] == away) & (h2h["result"] == "H")) | ((h2h["away_team"] == away) & (h2h["result"] == "A"))).sum())
        st.write(f"{len(h2h)} meetings: {home} {wins_home} wins, {away} {wins_away} wins, {len(h2h) - wins_home - wins_away} draws.")
    callout(f"Ratings are from the end of the {latest}/{str(latest + 1)[-2:]} data. A big rating gap still leaves room for surprises: football has many draws.")
