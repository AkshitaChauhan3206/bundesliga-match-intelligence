"""Page 2: the league table as of any matchday."""
import html

import plotly.express as px
import streamlit as st

from app.theme import form_pills, hero, section, season_label, style_chart
from src.analysis import league_table, position_by_matchday

ZONES = {"bl1": {1: "#2ECC71", 2: "#2ECC71", 3: "#2ECC71", 4: "#2ECC71", 5: "#4C8DFF", 6: "#4C8DFF", 16: "#F5C518", 17: "#E4002B", 18: "#E4002B"},
         "bl2": {1: "#2ECC71", 2: "#2ECC71", 3: "#F5C518", 16: "#F5C518", 17: "#E4002B", 18: "#E4002B"}}


def table_html(table, league):
    """Draw the table as HTML with coloured zones and form circles."""
    zones = ZONES[league]
    rows = ""
    for r in table.itertuples():
        colour = zones.get(r.rank, "transparent")
        rows += (f'<tr><td class="zone" style="background:{colour}"></td><td>{r.rank}</td><td class="team">{html.escape(r.team)}</td>'
                 f'<td>{r.played}</td><td>{r.won}</td><td>{r.drawn}</td><td>{r.lost}</td><td>{r.goals_for}:{r.goals_against}</td>'
                 f'<td>{r.goal_diff:+d}</td><td class="pts">{r.points}</td><td>{form_pills(r.form)}</td></tr>')
    head = "<tr><th></th><th>#</th><th style='text-align:left'>Team</th><th>P</th><th>W</th><th>D</th><th>L</th><th>Goals</th><th>GD</th><th>Pts</th><th>Form</th></tr>"
    return f'<table class="league">{head}{rows}</table>'


def render(data, league):
    hero("Time Machine Table", "Pick any season and any matchday. The table is rebuilt from match results only.")
    matches = data["matches"]
    seasons = sorted(matches.loc[matches["league"] == league, "season"].unique(), reverse=True)
    c1, c2 = st.columns([1, 3])
    season = c1.selectbox("Season", seasons, format_func=season_label)
    last_day = int(matches[(matches["league"] == league) & (matches["season"] == season) & matches["has_result"]]["matchday"].max())
    matchday = c2.slider("Matchday", 1, last_day, last_day)

    table = league_table(matches, league, season, matchday)
    left, right = st.columns([3, 2])
    with left:
        section(f"{league.upper()} {season_label(season)} after matchday {matchday}")
        st.markdown(table_html(table, league), unsafe_allow_html=True)
        legend = ("Champions League", "#2ECC71"), ("Europa places", "#4C8DFF"), ("Play-off", "#F5C518"), ("Relegation", "#E4002B")
        st.markdown(" ".join(f'<span class="legend-dot" style="background:{c}"></span><small>{n}</small>&nbsp;&nbsp;' for n, c in legend), unsafe_allow_html=True)
    with right:
        section("Position race", "Every line is one team across the season.")
        race = position_by_matchday(matches, league, season)
        race = race[race["matchday"] <= matchday]
        chosen = st.multiselect("Teams", sorted(race["team"].unique()), default=table["team"].head(4).tolist())
        fig = px.line(race[race["team"].isin(chosen)], x="matchday", y="position", color="team", markers=True)
        fig.update_yaxes(autorange="reversed", dtick=2, title="Position")
        st.plotly_chart(style_chart(fig, 520), config={"displayModeBar": False})
