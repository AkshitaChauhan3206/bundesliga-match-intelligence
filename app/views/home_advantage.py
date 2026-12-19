"""Page 4: how big is home advantage, and what happened without fans?"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.theme import BLUE, GOLD, GREY, RED, TEAL, callout, hero, kpi_row, section, style_chart
from src.analysis import era_summary, team_home_advantage


def render(data, league):
    hero("Home Advantage Lab", "How often does the home team win, and what happened when stadiums were empty?")
    summary = data["summary"]
    s = summary[summary["league"] == league].reset_index(drop=True)
    ghost = s["season"].isin([2019, 2020])
    low = s.loc[s["home_win_pct"].idxmin()]
    high = s.loc[s["home_win_pct"].idxmax()]
    kpi_row([("Average home win rate", f"{s['home_win_pct'].mean():.1f}%", "all seasons", RED),
             ("Lowest season", low["season_label"], f"{low['home_win_pct']:.1f}% home wins", GOLD),
             ("Highest season", high["season_label"], f"{high['home_win_pct']:.1f}% home wins", TEAL),
             ("Home goals minus away goals", f"{(s['home_goals'] - s['away_goals']).mean():+.2f}", "per match", BLUE)])

    section("Home, draw and away results by season", "Gold outline = seasons that were played partly or fully without fans (2019/20 and 2020/21).")
    fig = go.Figure()
    for column, name, colour in [("home_win_pct", "Home win", RED), ("draw_pct", "Draw", GREY), ("away_win_pct", "Away win", BLUE)]:
        fig.add_trace(go.Bar(x=s["season_label"], y=s[column], name=name, marker=dict(color=colour, line=dict(color=[GOLD if g else "rgba(0,0,0,0)" for g in ghost], width=3))))
    fig.update_layout(barmode="stack")
    st.plotly_chart(style_chart(fig, 380).update_yaxes(title="% of matches"), config={"displayModeBar": False})

    left, right = st.columns(2)
    with left:
        section("With fans vs empty stadiums", "Matches played from May 2020 to June 2021 (approximate window).")
        era = era_summary(data["matches"], league)
        st.dataframe(era.rename(columns={"setting": "Setting", "matches": "Matches", "home_win_pct": "Home win %", "draw_pct": "Draw %",
                                          "away_win_pct": "Away win %", "home_goals": "Home goals", "away_goals": "Away goals"}).round(2), hide_index=True)
        if len(era) == 2:
            fans, empty = era.set_index("setting").loc["With fans"], era.set_index("setting").loc["Empty stadiums"]
            callout(f"Without fans the home win rate moved from <b>{fans['home_win_pct']:.1f}%</b> to <b>{empty['home_win_pct']:.1f}%</b>.")
    with right:
        section("Goals at home and away", "The gap between the lines is the home advantage in goals.")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=s["season_label"], y=s["home_goals"], name="Home goals", line=dict(color=RED), mode="lines+markers"))
        fig.add_trace(go.Scatter(x=s["season_label"], y=s["away_goals"], name="Away goals", line=dict(color=BLUE), mode="lines+markers"))
        st.plotly_chart(style_chart(fig, 300), config={"displayModeBar": False})

    section("Which clubs gain most from their own stadium?", "Points per game at home minus points per game away (clubs with 100+ games).")
    edge = team_home_advantage(data["team_matches"], league)
    pick = pd.concat([edge.head(8), edge.tail(8)]).drop_duplicates("team")
    fig = go.Figure(go.Bar(x=pick["home_edge"], y=pick["team"], orientation="h", marker_color=[TEAL if v >= edge["home_edge"].median() else GREY for v in pick["home_edge"]]))
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(style_chart(fig, 460, False).update_xaxes(title="Extra points per game at home"), config={"displayModeBar": False})
