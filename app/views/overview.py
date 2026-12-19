"""Page 1: the big picture."""
import plotly.express as px
import streamlit as st

from app.theme import BLUE, GOLD, GREEN, RED, TEAL, hero, kpi_row, section, season_label, style_chart
from src.analysis import comebacks, goals_per_matchday, longest_unbeaten


def render(data, league):
    hero("Bundesliga Match Intelligence", "16 seasons of German football turned into ratings, probabilities and simple answers.")
    matches, summary, tables = data["matches"], data["summary"], data["final_tables"]
    done = matches[(matches["league"] == league) & matches["has_result"]]
    seasons = summary[summary["league"] == league]

    champions = tables[(tables["league"] == league) & (tables["rank"] == 1)]
    most_titles = champions["team"].value_counts()
    kpi_row([
        ("Matches analysed", f"{len(done):,}", f"{done['season'].nunique()} seasons", RED),
        ("Goals scored", f"{int(done['total_goals'].sum()):,}", f"{done['total_goals'].mean():.2f} per match", GOLD),
        ("Home win rate", f"{(done['result'] == 'H').mean() * 100:.1f}%", f"draws {(done['result'] == 'D').mean() * 100:.1f}%", TEAL),
        ("Most titles", most_titles.index[0] if len(most_titles) else "-", f"{most_titles.iloc[0] if len(most_titles) else 0} titles in the data", BLUE),
        ("Highest scoring season", season_label(int(seasons.loc[seasons['goals_per_match'].idxmax(), 'season'])),
         f"{seasons['goals_per_match'].max():.2f} goals per match", GREEN)])

    left, right = st.columns(2)
    with left:
        section("Goals per match", "Are matches getting more exciting?")
        fig = px.line(seasons, x="season_label", y="goals_per_match", markers=True)
        fig.update_traces(line_color=GOLD, marker_color=GOLD)
        st.plotly_chart(style_chart(fig, 320, False).update_xaxes(title=""), config={"displayModeBar": False})
    with right:
        section("Home win rate", "The home team wins less often than it used to.")
        fig = px.line(seasons, x="season_label", y="home_win_pct", markers=True)
        fig.update_traces(line_color=RED, marker_color=RED)
        st.plotly_chart(style_chart(fig, 320, False).update_xaxes(title="").update_yaxes(title="%"), config={"displayModeBar": False})

    section("Hall of fame", "Champion of every season, rebuilt from match results.")
    runner = tables[(tables["league"] == league) & (tables["rank"] == 2)].set_index("season")["team"]
    hall = champions.assign(season_label=champions["season"].map(season_label), runner_up=champions["season"].map(runner))
    hall = hall[["season_label", "team", "points", "goal_diff", "runner_up"]].rename(
        columns={"season_label": "Season", "team": "Champion", "points": "Points", "goal_diff": "Goal diff", "runner_up": "Runner-up"})
    st.dataframe(hall.iloc[::-1], hide_index=True)

    section("Headlines", "Records found in the data.")
    biggest = done.loc[done["goal_diff"].abs().idxmax()]
    wild = done.loc[done["total_goals"].idxmax()]
    best_day = goals_per_matchday(matches[matches["league"] == league]).iloc[0]
    streak = longest_unbeaten(data["team_matches"], league).iloc[0]
    a, b, c, d = st.columns(4)
    a.metric("Biggest win", f"{biggest['home_team']} {biggest['home_goals_ft']}-{biggest['away_goals_ft']} {biggest['away_team']}", season_label(int(biggest["season"])))
    b.metric("Most goals in one match", f"{wild['home_team']} {wild['home_goals_ft']}-{wild['away_goals_ft']} {wild['away_team']}", f"{int(wild['total_goals'])} goals")
    c.metric("Most goals on one matchday", f"{int(best_day['goals'])} goals", f"{season_label(int(best_day['season']))}, matchday {int(best_day['matchday'])}")
    d.metric("Longest unbeaten run", f"{streak['team']}: {int(streak['length'])}", "matches in a row")
