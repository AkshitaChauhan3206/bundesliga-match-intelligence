"""Page 3: one club in detail."""
import html

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.theme import BLUE, GOLD, GREY, RED, TEAL, hero, kpi_row, section, season_label, style_chart


def render(data, league):
    hero("Team Profile", "Strength over 16 years, home versus away form and the latest results.")
    tm, history, tables = data["team_matches"], data["elo_history"], data["final_tables"]
    teams = sorted(tm.loc[tm["league"] == "bl1", "team"].unique())
    team = st.selectbox("Choose a club", teams, index=teams.index("Bayern") if "Bayern" in teams else 0)
    team_id = int(tm.loc[tm["team"] == team, "team_id"].iloc[0])
    games = tm[tm["team_id"] == team_id]
    elo = history[history["team_id"] == team_id].sort_values("kickoff_utc")

    peak = elo.loc[elo["rating_after"].idxmax()]
    titles = int(((tables["team"] == team) & (tables["rank"] == 1) & (tables["league"] == "bl1")).sum())
    kpi_row([("Current Elo", f"{elo['rating_after'].iloc[-1]:.0f}", season_label(int(elo['season'].iloc[-1])), RED),
             ("Peak Elo", f"{peak['rating_after']:.0f}", peak["kickoff_utc"].strftime("%b %Y"), GOLD),
             ("Bundesliga titles", titles, "in the data", TEAL),
             ("Seasons in Bundesliga", games[games["league"] == "bl1"]["season"].nunique(), "out of 16", BLUE)])

    section("Elo rating over time", "Red line = Bundesliga, grey line = 2. Bundesliga. 1500 is the starting level.")
    fig = go.Figure()
    for league_code, colour in [("bl1", RED), ("bl2", GREY)]:
        part = elo[elo["league"] == league_code]
        fig.add_trace(go.Scatter(x=part["kickoff_utc"], y=part["rating_after"], mode="markers", name=league_code.upper(), marker=dict(size=4, color=colour)))
    fig.add_trace(go.Scatter(x=elo["kickoff_utc"], y=elo["rating_after"], mode="lines", line=dict(color="rgba(255,255,255,.25)", width=1.5), showlegend=False))
    fig.add_hline(y=1500, line_dash="dot", line_color="#4A5880")
    st.plotly_chart(style_chart(fig, 360), config={"displayModeBar": False})

    left, right = st.columns([3, 2])
    with left:
        section("Points per game: home vs away")
        ppg = games[games["league"] == "bl1"].groupby(["season", "is_home"])["points"].mean().reset_index()
        ppg["Where"] = ppg["is_home"].map({True: "Home", False: "Away"})
        ppg["Season"] = ppg["season"].map(season_label)
        fig = px.bar(ppg, x="Season", y="points", color="Where", barmode="group", color_discrete_map={"Home": RED, "Away": BLUE})
        st.plotly_chart(style_chart(fig, 340).update_yaxes(title="Points per game"), config={"displayModeBar": False})
    with right:
        section("Last 10 results")
        for r in games.tail(10).iloc[::-1].itertuples():
            colour = {"W": "#2ECC71", "D": "#F5C518", "L": "#E4002B"}[r.outcome]
            venue = "H" if r.is_home else "A"
            st.markdown(f'<div class="result-chip"><span>{venue} &nbsp;{html.escape(r.opponent)}</span>'
                        f'<b style="color:{colour}">{r.goals_for}-{r.goals_against}</b></div>', unsafe_allow_html=True)
